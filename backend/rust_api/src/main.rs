//! Static Rust edge for the OpenBrowser backend.
//!
//! The edge owns the public HTTP and WebSocket listener. It forwards requests
//! to the Python browser worker, which remains the authority for authentication,
//! task ownership, and browser execution. The edge is intentionally packaged
//! on `scratch`: no shell, no package manager, no Python.

use std::env;
use std::time::Duration;

use axum::body::Body;
use axum::extract::ws::{Message as ClientMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{Request, State};
use axum::http::header::{CONNECTION, CONTENT_LENGTH, HOST, TRANSFER_ENCODING, UPGRADE};
use axum::http::{HeaderName, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message as WorkerMessage;

#[derive(Clone)]
struct AppState {
    worker_url: String,
    client: reqwest::Client,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let bind = env::var("OPENBROWSER_API_BIND").unwrap_or_else(|_| "127.0.0.1:8000".to_string());
    let worker_url =
        env::var("OPENBROWSER_WORKER_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".to_string());

    let state = AppState {
        worker_url: worker_url.trim_end_matches('/').to_string(),
        client: reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()?,
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/ws", get(ws_proxy))
        .route("/ws/{client_id}", get(ws_proxy))
        .route("/ws/extension", get(ws_proxy))
        .route("/ws/extension/{extension_id}", get(ws_proxy))
        .route("/api/v1/vnc/ws", get(ws_proxy))
        .fallback(proxy)
        .with_state(state);

    let listener = TcpListener::bind(&bind).await?;
    tracing::info!(%bind, %worker_url, "openbrowser-api listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn health(State(state): State<AppState>) -> Response {
    let url = format!("{}/health", state.worker_url);
    match state
        .client
        .get(url)
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        Ok(response) if response.status().is_success() => (
            StatusCode::OK,
            Json(json!({"status": "ok", "worker": "ok"})),
        )
            .into_response(),
        Ok(response) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "worker_unhealthy",
                "worker_status": response.status().as_u16(),
            })),
        )
            .into_response(),
        Err(error) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "worker_unavailable", "error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn proxy(State(state): State<AppState>, request: Request) -> Response {
    let path = request.uri().path();
    let query = request
        .uri()
        .query()
        .map(|query| format!("?{query}"))
        .unwrap_or_default();
    let url = format!("{}{path}{query}", state.worker_url);
    let method = request.method().clone();

    let mut upstream = state.client.request(method, url);
    for (name, value) in request.headers() {
        if should_forward_request_header(name) {
            upstream = upstream.header(name, value);
        }
    }

    let body = request.into_body();
    let upstream = upstream
        .body(reqwest::Body::wrap_stream(body.into_data_stream()))
        .send()
        .await;

    let upstream = match upstream {
        Ok(response) => response,
        Err(error) => {
            tracing::warn!(%error, "worker request failed");
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"detail": "worker unavailable"})),
            )
                .into_response();
        }
    };

    let status = upstream.status();
    let mut response = Response::builder().status(status);
    for (name, value) in upstream.headers() {
        if should_forward_response_header(name) {
            response = response.header(name, value);
        }
    }

    let stream = upstream.bytes_stream();
    response
        .body(Body::from_stream(stream))
        .unwrap_or_else(|error| {
            tracing::error!(%error, "failed to build worker response");
            StatusCode::BAD_GATEWAY.into_response()
        })
}

async fn ws_proxy(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    request: Request,
) -> Response {
    let path = request.uri().path().to_string();
    let query = request
        .uri()
        .query()
        .map(|query| format!("?{query}"))
        .unwrap_or_default();
    let worker_url = state.worker_url.clone();

    ws.protocols(["binary"])
        .on_upgrade(move |socket| async move {
            let url = format!("{worker_url}{path}{query}");
            let url = websocket_url(&url);
            match tokio_tungstenite::connect_async(url).await {
                Ok((worker, _)) => bridge_websocket(socket, worker).await,
                Err(error) => {
                    tracing::warn!(%error, "worker websocket connect failed");
                }
            }
        })
}

async fn bridge_websocket(
    client: WebSocket,
    worker: tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) {
    let (mut client_tx, mut client_rx) = client.split();
    let (mut worker_tx, mut worker_rx) = worker.split();

    let client_to_worker = async {
        while let Some(Ok(message)) = client_rx.next().await {
            if let Some(message) = to_worker_message(message) {
                if worker_tx.send(message).await.is_err() {
                    break;
                }
            }
        }
        let _ = worker_tx.close().await;
    };

    let worker_to_client = async {
        while let Some(Ok(message)) = worker_rx.next().await {
            if let Some(message) = to_client_message(message) {
                if client_tx.send(message).await.is_err() {
                    break;
                }
            }
        }
        let _ = client_tx.close().await;
    };

    tokio::select! {
        _ = client_to_worker => {}
        _ = worker_to_client => {}
    }
}

fn to_worker_message(message: ClientMessage) -> Option<WorkerMessage> {
    match message {
        ClientMessage::Text(text) => Some(WorkerMessage::Text(text.to_string().into())),
        ClientMessage::Binary(bytes) => Some(WorkerMessage::Binary(bytes)),
        ClientMessage::Ping(bytes) => Some(WorkerMessage::Ping(bytes)),
        ClientMessage::Pong(bytes) => Some(WorkerMessage::Pong(bytes)),
        ClientMessage::Close(_) => Some(WorkerMessage::Close(None)),
    }
}

fn to_client_message(message: WorkerMessage) -> Option<ClientMessage> {
    match message {
        WorkerMessage::Text(text) => Some(ClientMessage::Text(text.to_string().into())),
        WorkerMessage::Binary(bytes) => Some(ClientMessage::Binary(bytes)),
        WorkerMessage::Ping(bytes) => Some(ClientMessage::Ping(bytes)),
        WorkerMessage::Pong(bytes) => Some(ClientMessage::Pong(bytes)),
        WorkerMessage::Close(_) => Some(ClientMessage::Close(None)),
        WorkerMessage::Frame(_) => None,
    }
}

fn should_forward_request_header(name: &HeaderName) -> bool {
    !matches!(
        name,
        &HOST | &CONNECTION | &CONTENT_LENGTH | &TRANSFER_ENCODING | &UPGRADE
    ) && !name.as_str().eq_ignore_ascii_case("keep-alive")
        && !name.as_str().eq_ignore_ascii_case("proxy-connection")
}

fn should_forward_response_header(name: &HeaderName) -> bool {
    !matches!(
        name,
        &CONNECTION | &CONTENT_LENGTH | &TRANSFER_ENCODING | &UPGRADE
    ) && !name.as_str().eq_ignore_ascii_case("keep-alive")
        && !name.as_str().eq_ignore_ascii_case("proxy-connection")
}

fn websocket_url(http_url: &str) -> String {
    if let Some(rest) = http_url.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = http_url.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        http_url.to_string()
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        else {
            return;
        };
        signal.recv().await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use axum::http::HeaderValue;
    use tower::ServiceExt;

    #[test]
    fn websocket_url_rewrites_schemes() {
        assert_eq!(websocket_url("http://worker:8000"), "ws://worker:8000");
        assert_eq!(websocket_url("https://worker:8000"), "wss://worker:8000");
        assert_eq!(websocket_url("ws://worker:8000"), "ws://worker:8000");
    }

    #[test]
    fn hop_by_hop_headers_are_not_forwarded() {
        assert!(!should_forward_request_header(&HOST));
        assert!(!should_forward_request_header(&CONNECTION));
        assert!(!should_forward_response_header(&CONTENT_LENGTH));
        assert!(should_forward_request_header(&HeaderName::from_static(
            "authorization"
        )));
        assert!(should_forward_response_header(&HeaderName::from_static(
            "content-type"
        )));
    }

    #[tokio::test]
    async fn health_reports_worker_status() {
        let worker = Router::new().route(
            "/health",
            get(|| async { (StatusCode::OK, Json(json!({"status": "ok"}))) }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, worker).await.unwrap();
        });

        let state = AppState {
            worker_url: format!("http://{address}"),
            client: reqwest::Client::new(),
        };
        let response = Router::new()
            .route("/health", get(health))
            .with_state(state)
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("\"worker\":\"ok\""));
    }

    #[tokio::test]
    async fn health_reports_unavailable_worker() {
        let state = AppState {
            worker_url: "http://127.0.0.1:1".to_string(),
            client: reqwest::Client::new(),
        };
        let response = Router::new()
            .route("/health", get(health))
            .with_state(state)
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn websocket_proxy_echoes() {
        let worker_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker_address = worker_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = worker_listener.accept().await.unwrap();
            let mut worker = tokio_tungstenite::accept_async(stream).await.unwrap();
            while let Some(Ok(message)) = worker.next().await {
                if worker.send(message).await.is_err() {
                    break;
                }
            }
        });

        let state = AppState {
            worker_url: format!("http://{worker_address}"),
            client: reqwest::Client::new(),
        };
        let app = Router::new().route("/ws", get(ws_proxy)).with_state(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let (mut client, _) = tokio_tungstenite::connect_async(format!("ws://{address}/ws"))
            .await
            .unwrap();
        client
            .send(WorkerMessage::Text("hello".to_string().into()))
            .await
            .unwrap();
        let reply = tokio::time::timeout(Duration::from_secs(5), client.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(reply, WorkerMessage::Text("hello".to_string().into()));
    }

    #[tokio::test]
    async fn proxy_forwards_path_query_and_body() {
        let worker = Router::new().fallback(|| async {
            (
                StatusCode::CREATED,
                [(
                    HeaderName::from_static("x-worker"),
                    HeaderValue::from_static("yes"),
                )],
                Json(json!({"ok": true})),
            )
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, worker).await.unwrap();
        });

        let state = AppState {
            worker_url: format!("http://{address}"),
            client: reqwest::Client::new(),
        };
        let response = Router::new()
            .fallback(proxy)
            .with_state(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/tasks/start?x=1")
                    .header("authorization", "Bearer test")
                    .body(Body::from("{\"task\":\"x\"}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CREATED);
        assert_eq!(response.headers().get("x-worker").unwrap(), "yes");
    }
}
