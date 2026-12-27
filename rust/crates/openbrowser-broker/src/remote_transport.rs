use crate::tls::{pinned_tls_connector, TLS_SPKI_PIN_MISMATCH_CODE};
use async_tungstenite::tokio::connect_async_with_tls_connector;
use futures_util::StreamExt;
use openbrowser_broker_core::protocol::{canonical_json, is_loopback_host, PROTOCOL_VERSION};
use openbrowser_broker_core::remote_policy::{
    normalize_tls_pin_sha256, remote_proof, verify_remote_proof, RemoteAuthParams,
    REMOTE_PROTOCOL_VERSION,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, Mutex};
use tungstenite::Message;
use url::Url;
use uuid::Uuid;

pub enum RemoteAuth<'a> {
    Pairing {
        pairing_code: &'a str,
        requested_permission_ceiling: &'a str,
    },
    Device {
        device_id: &'a str,
        device_secret: &'a str,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteAuthOutcome {
    pub auth_kind: String,
    pub server_host_id: String,
    pub permission_ceiling: String,
    pub device_id: String,
    pub device_secret: Option<String>,
}

#[derive(Debug, Clone)]
pub enum RemoteRequestFailure {
    Remote { code: String, message: String },
    Disconnected(String),
    Timeout,
}

impl fmt::Display for RemoteRequestFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Remote { code, message } => write!(f, "{code}: {message}"),
            Self::Disconnected(message) => write!(f, "{message}"),
            Self::Timeout => write!(f, "remote request timed out"),
        }
    }
}

#[derive(Clone)]
pub struct RemoteRequestHandle {
    tx: mpsc::UnboundedSender<Message>,
    pending: Arc<Mutex<HashMap<String, oneshot::Sender<Result<Value, RemoteRequestFailure>>>>>,
}

impl RemoteRequestHandle {
    pub async fn request(
        &self,
        method: &str,
        payload: Value,
        timeout: Duration,
    ) -> Result<Value, RemoteRequestFailure> {
        let id = Uuid::new_v4().to_string();
        let (waiter_tx, waiter_rx) = oneshot::channel();
        self.pending.lock().await.insert(id.clone(), waiter_tx);
        let frame = json!({
            "v": PROTOCOL_VERSION,
            "type": "remote.request",
            "id": id,
            "payload": {
                "method": method,
                "payload": payload,
            }
        });
        if self
            .tx
            .send(Message::Text(canonical_json(&frame).into()))
            .is_err()
        {
            self.pending.lock().await.remove(&id);
            return Err(RemoteRequestFailure::Disconnected(
                "remote connection is closed".into(),
            ));
        }
        match tokio::time::timeout(timeout, waiter_rx).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(RemoteRequestFailure::Disconnected(
                "remote connection closed before the response arrived".into(),
            )),
            Err(_) => {
                self.pending.lock().await.remove(&id);
                Err(RemoteRequestFailure::Timeout)
            }
        }
    }
}

pub struct RemoteClient {
    request: RemoteRequestHandle,
    shutdown: Option<oneshot::Sender<()>>,
}

impl RemoteClient {
    pub fn request_handle(&self) -> RemoteRequestHandle {
        self.request.clone()
    }

    pub async fn close(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

fn remote_endpoint_url(route_url: &str) -> Result<String, String> {
    let mut url = Url::parse(route_url).map_err(|_| "invalid remote route URL".to_string())?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err("route URL must not carry credentials, query, or fragment".into());
    }
    let host = url
        .host_str()
        .ok_or_else(|| "route URL missing host".to_string())?;
    if !is_loopback_host(host) && url.scheme() != "wss" {
        return Err("non-loopback remote routes must use wss://".into());
    }
    if url.scheme() != "ws" && url.scheme() != "wss" {
        return Err("remote route must use ws or wss".into());
    }
    let base = url.path().trim_end_matches('/');
    url.set_path(&format!("{base}/remote"));
    Ok(url.to_string())
}

async fn read_frame<R>(read: &mut R, timeout: Duration, label: &str) -> Result<Value, String>
where
    R: futures_util::Stream<Item = Result<Message, tungstenite::Error>> + Unpin,
{
    let deadline = tokio::time::timeout(timeout, read.next())
        .await
        .map_err(|_| format!("remote handshake timed out waiting for {label}"))?;
    let frame = deadline
        .ok_or_else(|| format!("remote closed before {label}"))?
        .map_err(|_| format!("remote transport failed during {label}"))?;
    match frame {
        Message::Text(text) => serde_json::from_str::<Value>(&text)
            .map_err(|_| format!("remote sent invalid JSON during {label}")),
        Message::Close(_) => Err(format!("remote closed before {label}")),
        _ => Err(format!("remote sent an unexpected frame during {label}")),
    }
}

fn remote_connect_error(endpoint: &str, error: &tungstenite::Error) -> String {
    let rendered = error.to_string();
    if rendered.contains(TLS_SPKI_PIN_MISMATCH_CODE) {
        return "tls_spki_pin_mismatch: peer certificate SPKI does not match the configured SHA-256 pin"
            .to_string();
    }
    if endpoint.starts_with("wss://") {
        format!("remote TLS handshake failed: {error}")
    } else {
        format!("remote connect failed: {error}")
    }
}

pub async fn open_remote_client(
    route_url: &str,
    tls_pin_sha256: Option<&str>,
    client_host_id: &str,
    auth: RemoteAuth<'_>,
) -> Result<
    (
        RemoteClient,
        RemoteAuthOutcome,
        mpsc::UnboundedReceiver<Value>,
    ),
    String,
> {
    let endpoint = remote_endpoint_url(route_url)?;
    let normalized_pin = normalize_tls_pin_sha256(tls_pin_sha256)?;
    let is_wss = endpoint.starts_with("wss://");
    if is_wss && normalized_pin.is_none() {
        return Err(
            "tls_pin_required: wss:// routes require a 64-character hex SHA-256 SPKI pin".into(),
        );
    }
    if !is_wss && normalized_pin.is_some() {
        return Err("tls_pin_requires_wss: a TLS SPKI pin is only valid for wss:// routes".into());
    }
    let connector = match normalized_pin.as_deref() {
        Some(pin) => Some(pinned_tls_connector(pin)?),
        None => None,
    };
    let connect = tokio::time::timeout(
        Duration::from_secs(10),
        connect_async_with_tls_connector(endpoint.as_str(), connector),
    )
    .await
    .map_err(|_| "remote connect timed out".to_string())?;
    let (ws_stream, _) = connect.map_err(|e| remote_connect_error(&endpoint, &e))?;
    let (mut sink, mut read) = ws_stream.split();

    let (auth_kind, device_id, secret, requested_ceiling) = match &auth {
        RemoteAuth::Pairing {
            pairing_code,
            requested_permission_ceiling,
        } => {
            if pairing_code.trim().is_empty() {
                return Err("pairing code is required".into());
            }
            (
                "pairing",
                None,
                *pairing_code,
                *requested_permission_ceiling,
            )
        }
        RemoteAuth::Device {
            device_id,
            device_secret,
        } => {
            if device_id.trim().is_empty() || device_secret.trim().is_empty() {
                return Err("stored remote device credential is incomplete".into());
            }
            ("device", Some(*device_id), *device_secret, "supervised")
        }
    };

    let hello_id = Uuid::new_v4().to_string();
    let mut hello_payload = json!({
        "protocol": REMOTE_PROTOCOL_VERSION,
        "client_host_id": client_host_id,
        "auth_kind": auth_kind,
    });
    if let Some(device_id) = device_id {
        hello_payload["device_id"] = json!(device_id);
    }
    if auth_kind == "pairing" {
        hello_payload["requested_permission_ceiling"] = json!(requested_ceiling);
    }
    let hello = json!({
        "v": PROTOCOL_VERSION,
        "type": "remote.hello",
        "id": hello_id,
        "payload": hello_payload,
    });
    sink.send(Message::Text(canonical_json(&hello).into()))
        .await
        .map_err(|_| "failed to send remote hello".to_string())?;

    let challenge_frame =
        read_frame(&mut read, Duration::from_secs(15), "remote challenge").await?;
    if challenge_frame.get("type").and_then(Value::as_str) != Some("remote.challenge") {
        return Err(remote_error_message(
            &challenge_frame,
            "remote refused the handshake",
        ));
    }
    let challenge_payload = challenge_frame
        .get("payload")
        .and_then(Value::as_object)
        .ok_or_else(|| "remote challenge payload is missing".to_string())?;
    if challenge_payload.get("protocol").and_then(Value::as_u64)
        != Some(REMOTE_PROTOCOL_VERSION as u64)
    {
        return Err("remote protocol version mismatch".into());
    }
    let handshake_id = challenge_payload
        .get("handshake_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "remote challenge is missing handshake_id".to_string())?
        .to_string();
    let challenge = challenge_payload
        .get("challenge")
        .and_then(Value::as_str)
        .ok_or_else(|| "remote challenge is missing nonce".to_string())?
        .to_string();
    let server_host_id = challenge_payload
        .get("server_host_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "remote challenge is missing server_host_id".to_string())?
        .to_string();
    let permission_ceiling = challenge_payload
        .get("permission_ceiling")
        .and_then(Value::as_str)
        .ok_or_else(|| "remote challenge is missing permission_ceiling".to_string())?
        .to_string();
    if challenge_payload.get("auth_kind").and_then(Value::as_str) != Some(auth_kind) {
        return Err("remote auth kind mismatch".into());
    }
    let params = RemoteAuthParams {
        protocol: REMOTE_PROTOCOL_VERSION,
        client_host_id: client_host_id.to_string(),
        server_host_id: server_host_id.clone(),
        auth_kind: auth_kind.to_string(),
        handshake_id: handshake_id.clone(),
        challenge,
        permission_ceiling: permission_ceiling.clone(),
    };
    let client_mac = remote_proof(secret, "client", &params)?;
    let mut authenticate_payload = json!({
        "handshake_id": handshake_id,
        "client_host_id": client_host_id,
        "client_mac": client_mac,
    });
    if let Some(device_id) = device_id {
        authenticate_payload["device_id"] = json!(device_id);
    }
    let authenticate = json!({
        "v": PROTOCOL_VERSION,
        "type": "remote.authenticate",
        "id": Uuid::new_v4().to_string(),
        "payload": authenticate_payload,
    });
    sink.send(Message::Text(canonical_json(&authenticate).into()))
        .await
        .map_err(|_| "failed to send remote authentication".to_string())?;

    let ready_frame = read_frame(&mut read, Duration::from_secs(15), "remote ready").await?;
    if ready_frame.get("type").and_then(Value::as_str) != Some("remote.ready") {
        return Err(remote_error_message(
            &ready_frame,
            "remote authentication denied",
        ));
    }
    let ready = ready_frame
        .get("payload")
        .and_then(Value::as_object)
        .ok_or_else(|| "remote ready payload is missing".to_string())?;
    if ready.get("server_host_id").and_then(Value::as_str) != Some(server_host_id.as_str()) {
        return Err("remote host identity changed during authentication".into());
    }
    if ready.get("permission_ceiling").and_then(Value::as_str) != Some(permission_ceiling.as_str())
    {
        return Err("remote permission ceiling changed during authentication".into());
    }
    let server_mac = ready
        .get("server_mac")
        .and_then(Value::as_str)
        .ok_or_else(|| "remote ready frame is missing server proof".to_string())?;
    verify_remote_proof(secret, "server", &params, server_mac)?;
    let authenticated_device_id = ready
        .get("device_id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "remote ready frame is missing device_id".to_string())?
        .to_string();
    if let Some(expected_device) = device_id {
        if authenticated_device_id != expected_device {
            return Err("remote authenticated a different device_id".into());
        }
    }
    let device_secret = ready
        .get("device_secret")
        .and_then(Value::as_str)
        .map(str::to_string);
    if auth_kind == "pairing" && device_secret.as_deref().unwrap_or("").is_empty() {
        return Err("remote pairing response did not include a device credential".into());
    }
    let outcome = RemoteAuthOutcome {
        auth_kind: auth_kind.to_string(),
        server_host_id,
        permission_ceiling,
        device_id: authenticated_device_id,
        device_secret,
    };

    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Message>();
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    let pending: Arc<Mutex<HashMap<String, oneshot::Sender<Result<Value, RemoteRequestFailure>>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let writer_pending = pending.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    let _ = sink.close(None).await;
                    break;
                }
                message = out_rx.recv() => {
                    let Some(message) = message else { break; };
                    if sink.send(message).await.is_err() {
                        break;
                    }
                }
            }
        }
        let mut map = writer_pending.lock().await;
        for (_, waiter) in map.drain() {
            let _ = waiter.send(Err(RemoteRequestFailure::Disconnected(
                "remote connection closed".into(),
            )));
        }
    });

    let reader_pending = pending.clone();
    let reader_tx = out_tx.clone();
    let (event_tx, event_rx) = mpsc::unbounded_channel::<Value>();
    tokio::spawn(async move {
        loop {
            match read.next().await {
                Some(Ok(Message::Text(text))) => {
                    let Ok(frame) = serde_json::from_str::<Value>(&text) else {
                        continue;
                    };
                    match frame.get("type").and_then(Value::as_str) {
                        Some("remote.response") => {
                            let Some(id) = frame.get("id").and_then(Value::as_str) else {
                                continue;
                            };
                            let waiter = reader_pending.lock().await.remove(id);
                            if let Some(waiter) = waiter {
                                let payload =
                                    frame.get("payload").cloned().unwrap_or_else(|| json!({}));
                                let result = if payload.get("ok").and_then(Value::as_bool)
                                    == Some(true)
                                {
                                    Ok(payload.get("payload").cloned().unwrap_or(Value::Null))
                                } else {
                                    let err =
                                        payload.get("error").cloned().unwrap_or_else(|| json!({}));
                                    Err(RemoteRequestFailure::Remote {
                                        code: err
                                            .get("code")
                                            .and_then(Value::as_str)
                                            .unwrap_or("remote_error")
                                            .to_string(),
                                        message: err
                                            .get("message")
                                            .and_then(Value::as_str)
                                            .unwrap_or("remote request failed")
                                            .to_string(),
                                    })
                                };
                                let _ = waiter.send(result);
                            }
                        }
                        Some("remote.event") => {
                            if let Some(event) = frame.get("payload").and_then(|p| p.get("event")) {
                                let _ = event_tx.send(event.clone());
                            }
                        }
                        Some("remote.ping") => {
                            let _ = reader_tx.send(Message::Text(
                                canonical_json(
                                    &json!({"v": PROTOCOL_VERSION, "type": "remote.pong"}),
                                )
                                .into(),
                            ));
                        }
                        Some("remote.close") => break,
                        _ => {}
                    }
                }
                Some(Ok(Message::Ping(payload))) => {
                    let _ = reader_tx.send(Message::Pong(payload));
                }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                _ => {}
            }
        }
        let mut map = reader_pending.lock().await;
        for (_, waiter) in map.drain() {
            let _ = waiter.send(Err(RemoteRequestFailure::Disconnected(
                "remote connection closed before response".into(),
            )));
        }
    });

    let client = RemoteClient {
        request: RemoteRequestHandle {
            tx: out_tx,
            pending,
        },
        shutdown: Some(shutdown_tx),
    };
    Ok((client, outcome, event_rx))
}

fn remote_error_message(frame: &Value, fallback: &str) -> String {
    frame
        .get("payload")
        .and_then(|payload| {
            payload
                .get("message")
                .or_else(|| payload.get("error"))
                .and_then(Value::as_str)
        })
        .or_else(|| frame.get("error").and_then(Value::as_str))
        .unwrap_or(fallback)
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_pairing_auth() -> RemoteAuth<'static> {
        RemoteAuth::Pairing {
            pairing_code: "unused-pairing-code",
            requested_permission_ceiling: "supervised",
        }
    }

    #[tokio::test]
    async fn rejects_wss_without_pin_before_connecting() {
        let err = open_remote_client(
            "wss://127.0.0.1:1",
            None,
            "client-host",
            dummy_pairing_auth(),
        )
        .await
        .err()
        .expect("wss without pin must fail");
        assert!(err.contains("tls_pin_required"), "{err}");
    }

    #[tokio::test]
    async fn rejects_pin_on_plaintext_ws_before_connecting() {
        let pin = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let err = open_remote_client(
            "ws://127.0.0.1:1",
            Some(pin),
            "client-host",
            dummy_pairing_auth(),
        )
        .await
        .err()
        .expect("plaintext ws with pin must fail");
        assert!(err.contains("tls_pin_requires_wss"), "{err}");
    }
}
