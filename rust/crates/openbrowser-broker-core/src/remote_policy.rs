use crate::capabilities::{intersect_permission_mode, permission_rank};
use crate::protocol::{canonical_json, is_loopback_host};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use url::Url;

pub const SESSION_ROTATION_GRACE_MS: i64 = 30_000;
pub const REMOTE_PROTOCOL_VERSION: u32 = 1;
pub const REMOTE_TRANSPORT_IDENTITY: &str = "application_hmac_challenge_v1";
pub const REMOTE_TRANSPORT_IDENTITY_WSS_PINNED: &str =
    "application_hmac_challenge_v1+tls_spki_sha256_pin_v1";

/// EX13: Remote host and paired device state.
/// Invariants:
/// - Environment identity is stable and independent of route URL.
/// - Non-loopback routes require wss:// and explicit remote opt-in.
/// - Every wss:// route requires a normalized 64-hex SHA-256 SPKI pin; every TLS
///   handshake verifies the leaf certificate SPKI against that pin.
/// - Plaintext ws:// is permitted only for loopback routes and rejects a pin.
/// - A route change invalidates the previous identity verification and active link.
/// - Pairing requires explicit consent and mutual application-layer proof before a device exists.
/// - Offline remote routes never silently fall back to loopback.
/// - A device is bound to exactly one host and route generation.
/// - Revoked hosts cascade revocation to every bound device and route.
/// - Revoked hosts and devices cannot reconnect.
/// - Remote permission ceilings only narrow.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RemoteHostRecord {
    pub host_id: String,
    pub environment_id: String,
    pub name: String,
    #[serde(default)]
    pub route_id: String,
    pub route_url: String,
    #[serde(default)]
    pub tls_pin_sha256: Option<String>,
    #[serde(default)]
    pub identity_verified: bool,
    #[serde(default)]
    pub verified_at_ms: Option<i64>,
    #[serde(default)]
    pub remote_host_id: Option<String>,
    #[serde(default)]
    pub transport_identity: String,
    pub permission_ceiling: String,
    pub state: String, // unpaired | pairing | paired | disconnected | connecting | connected | degraded | reconnecting | revoked | failed
    pub updated_at_ms: i64,
    #[serde(default)]
    pub last_connected_at_ms: Option<i64>,
    #[serde(default)]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PairedDeviceRecord {
    pub device_id: String,
    pub host_id: String,
    pub environment_id: String,
    #[serde(default)]
    pub route_id: String,
    #[serde(default)]
    pub remote_device_id: Option<String>,
    pub client_id: String,
    pub label: String,
    pub permission_ceiling: String,
    pub revoked: bool,
    #[serde(default)]
    pub peer_revoke_pending: bool,
    pub created_at_ms: i64,
    pub last_seen_ms: i64,
    #[serde(default)]
    pub verified_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RemoteRouteRecord {
    pub route_id: String,
    pub host_id: String,
    pub route_url: String,
    pub transport: String, // wss | ws-loopback
    pub state: String,     // configured | paired | active | disconnected | revoked | failed
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RemotePeerRecord {
    pub device_id: String,
    pub peer_host_id: String,
    pub permission_ceiling: String,
    pub revoked: bool,
    pub created_at_ms: i64,
    pub last_seen_ms: i64,
    #[serde(default)]
    pub revoked_at_ms: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RemoteRevocationResult {
    pub revoked: bool,
    pub host_ids: Vec<String>,
    pub device_ids: Vec<String>,
    pub route_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RemoteAuthParams {
    pub protocol: u32,
    pub client_host_id: String,
    pub server_host_id: String,
    pub auth_kind: String,
    pub handshake_id: String,
    pub challenge: String,
    pub permission_ceiling: String,
}

pub fn validate_remote_permission_mode(mode: &str) -> Result<String, String> {
    permission_rank(mode)
        .map(|_| mode.to_string())
        .ok_or_else(|| format!("invalid_remote_permission_mode: unknown mode {mode}"))
}

pub fn normalize_tls_pin_sha256(tls_pin_sha256: Option<&str>) -> Result<Option<String>, String> {
    match tls_pin_sha256
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(pin) => {
            if pin.len() != 64 || !pin.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err("tls_pin_sha256 must be a 64-character hex SHA-256 SPKI digest".into());
            }
            Ok(Some(pin.to_ascii_lowercase()))
        }
        None => Ok(None),
    }
}

pub fn validate_remote_route(
    route_url: &str,
    tls_pin_sha256: Option<&str>,
    remote_opt_in: bool,
    fallback_to_loopback_requested: bool,
) -> Result<String, String> {
    if fallback_to_loopback_requested {
        return Err(
            "offline_remote_falls_back_to_loopback: silent loopback fallback from a remote route is forbidden"
                .into(),
        );
    }
    let parsed = Url::parse(route_url).map_err(|_| "invalid route URL".to_string())?;
    let host = parsed
        .host_str()
        .ok_or_else(|| "route URL missing host".to_string())?;
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("route URL must not carry credentials, query, or fragment".into());
    }
    if !is_loopback_host(host) {
        if !remote_opt_in {
            return Err(
                "remote hosts are disabled until remote_opt_in is explicitly enabled".into(),
            );
        }
        if parsed.scheme() != "wss" {
            return Err(
                "https_to_http_downgrade: non-loopback remote routes must use wss://".into(),
            );
        }
    } else if parsed.scheme() != "ws" && parsed.scheme() != "wss" {
        return Err("loopback route must use ws or wss".into());
    }
    let normalized_pin = normalize_tls_pin_sha256(tls_pin_sha256)?;
    if parsed.scheme() == "wss" && normalized_pin.is_none() {
        return Err(
            "tls_pin_required: wss:// routes require a 64-character hex SHA-256 SPKI pin".into(),
        );
    }
    if parsed.scheme() == "ws" && normalized_pin.is_some() {
        return Err("tls_pin_requires_wss: a TLS SPKI pin is only valid for wss:// routes".into());
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

pub fn remote_transport_identity(route_url: &str) -> &'static str {
    match Url::parse(route_url) {
        Ok(url) if url.scheme() == "wss" => REMOTE_TRANSPORT_IDENTITY_WSS_PINNED,
        _ => REMOTE_TRANSPORT_IDENTITY,
    }
}

pub fn remote_route_transport(route_url: &str) -> Result<&'static str, String> {
    let parsed = Url::parse(route_url).map_err(|_| "invalid route URL".to_string())?;
    let host = parsed
        .host_str()
        .ok_or_else(|| "route URL missing host".to_string())?;
    if parsed.scheme() == "wss" {
        Ok("wss")
    } else if is_loopback_host(host) && parsed.scheme() == "ws" {
        Ok("ws-loopback")
    } else {
        Err("remote route must use wss:// or loopback ws://".into())
    }
}

impl RemoteHostRecord {
    pub fn clear_verification_for_route(
        &mut self,
        route_id: String,
        route_url: String,
        tls_pin_sha256: Option<String>,
        now: i64,
    ) {
        self.route_id = route_id;
        self.route_url = route_url;
        self.transport_identity = remote_transport_identity(&self.route_url).to_string();
        self.tls_pin_sha256 = tls_pin_sha256;
        self.identity_verified = false;
        self.verified_at_ms = None;
        self.state = "paired".into();
        self.last_error = None;
        self.updated_at_ms = now;
    }

    pub fn mark_verified(&mut self, server_host_id: &str, now: i64) {
        self.identity_verified = true;
        self.verified_at_ms = Some(now);
        self.remote_host_id = Some(server_host_id.to_string());
        self.environment_id = server_host_id.to_string();
        self.transport_identity = remote_transport_identity(&self.route_url).to_string();
        self.updated_at_ms = now;
    }
}

pub fn verify_remote_server_binding(
    host: &RemoteHostRecord,
    route_id: &str,
    server_host_id: &str,
) -> Result<(), String> {
    if host.route_id != route_id {
        return Err(
            "route_substitution: route changed while the remote handshake was in flight".into(),
        );
    }
    match host.remote_host_id.as_deref() {
        Some(expected) if expected == server_host_id => Ok(()),
        Some(_) => {
            Err("route_substitution: remote host identity does not match the paired host".into())
        }
        None => Err("route_substitution: paired host has no verified remote identity".into()),
    }
}

pub fn verify_remote_device_reconnect(
    host: &RemoteHostRecord,
    device: &PairedDeviceRecord,
    requested_mode: &str,
    route_id: &str,
) -> Result<String, String> {
    if host.state == "revoked" {
        return Err("revoked_host_reconnects: remote host has been revoked".into());
    }
    if device.revoked {
        return Err("revoked_device_reconnects: device has been revoked".into());
    }
    if !matches!(
        host.state.as_str(),
        "paired" | "disconnected" | "degraded" | "failed" | "reconnecting"
    ) {
        return Err(format!(
            "invalid_remote_state: cannot connect while host is '{}'",
            host.state
        ));
    }
    if device.host_id != host.host_id {
        return Err("device_cross_host_connect: device is bound to a different host".into());
    }
    if device.environment_id != host.environment_id {
        return Err("route_substitution: device environment_id does not match host".into());
    }
    if device.route_id != route_id || route_id != host.route_id {
        return Err("route_substitution: device is bound to a different route generation".into());
    }
    let ceiling = intersect_permission_mode(&host.permission_ceiling, &device.permission_ceiling)?;
    intersect_permission_mode(&ceiling, requested_mode)
}

pub fn verify_device_reconnect(
    device: &PairedDeviceRecord,
    expected_environment_id: &str,
    requested_mode: &str,
) -> Result<String, String> {
    if device.revoked {
        return Err("revoked_device_reconnects: device has been revoked".into());
    }
    if device.environment_id != expected_environment_id {
        return Err("route_substitution: device environment_id does not match host".into());
    }
    intersect_permission_mode(&device.permission_ceiling, requested_mode)
}

pub fn hmac_sha256_hex(key: &[u8], message: &[u8]) -> String {
    const BLOCK: usize = 64;
    let mut key_block = [0u8; BLOCK];
    if key.len() > BLOCK {
        let digest = Sha256::digest(key);
        key_block[..32].copy_from_slice(&digest);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }
    let mut inner_pad = [0x36u8; BLOCK];
    let mut outer_pad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        inner_pad[i] ^= key_block[i];
        outer_pad[i] ^= key_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(inner_pad);
    inner.update(message);
    let inner_digest = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(outer_pad);
    outer.update(inner_digest);
    hex::encode(outer.finalize())
}

pub fn remote_proof(secret: &str, role: &str, params: &RemoteAuthParams) -> Result<String, String> {
    if role != "client" && role != "server" {
        return Err("invalid remote proof role".into());
    }
    let payload = json!({
        "protocol": params.protocol,
        "role": role,
        "client_host_id": params.client_host_id,
        "server_host_id": params.server_host_id,
        "auth_kind": params.auth_kind,
        "handshake_id": params.handshake_id,
        "challenge": params.challenge,
        "permission_ceiling": params.permission_ceiling,
    });
    Ok(hmac_sha256_hex(
        secret.as_bytes(),
        canonical_json(&payload).as_bytes(),
    ))
}

pub fn verify_remote_proof(
    secret: &str,
    role: &str,
    params: &RemoteAuthParams,
    supplied_hex: &str,
) -> Result<(), String> {
    let expected = remote_proof(secret, role, params)?;
    let expected_bytes = hex::decode(expected).map_err(|_| "invalid expected proof".to_string())?;
    let supplied_bytes =
        hex::decode(supplied_hex.trim()).map_err(|_| "remote authentication denied".to_string())?;
    if expected_bytes.len() != supplied_bytes.len() {
        return Err("remote authentication denied".into());
    }
    let mut diff = 0u8;
    for (a, b) in expected_bytes.iter().zip(supplied_bytes.iter()) {
        diff |= a ^ b;
    }
    if diff != 0 {
        return Err("remote authentication denied".into());
    }
    Ok(())
}

pub const REMOTE_ALLOWED_METHODS: &[&str] = &[
    "capabilities.get",
    "terminal.request",
    "approval.decide",
    "approval.list",
    "terminal.start",
    "terminal.stop",
    "terminal.list",
    "worktree.create",
    "worktree.cleanup",
    "project.list",
    "project.environment",
    "project.files",
    "project.read",
    "project.diff",
    "project.pull_request",
    "git.status",
    "git.pr.checks",
    "checks.list",
    "ports.list",
    "run.start",
    "run.stop",
    "run.get",
    "run.list",
    "thread.list",
    "thread.get",
    "thread.search",
    "receipt.get",
    "events.since",
];

pub fn authorize_remote_rpc(
    method: &str,
    ceiling: &str,
    payload: &mut Value,
) -> Result<String, String> {
    if !REMOTE_ALLOWED_METHODS.contains(&method) {
        return Err(format!(
            "remote_method_denied: method '{method}' is not allowed on a paired remote host"
        ));
    }
    let ceiling = validate_remote_permission_mode(ceiling)?;
    let requested = payload.get("permission_mode").and_then(Value::as_str);
    let effective = match requested {
        Some(mode) => intersect_permission_mode(&ceiling, mode)?,
        None => ceiling.clone(),
    };
    if matches!(
        method,
        "terminal.request"
            | "run.start"
            | "thread.message"
            | "thread.queue.add"
            | "thread.queue.steer"
    ) {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("permission_mode".into(), Value::String(effective.clone()));
        }
    }
    Ok(effective)
}

/// EX19: Resume-token grace window check.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResumeGraceState {
    pub current_token_hash: String,
    pub previous_token_hash: Option<String>,
    pub previous_expires_at_ms: Option<i64>,
    pub previous_used: bool,
}

impl ResumeGraceState {
    pub fn verify_and_consume(
        &mut self,
        presented_hash: &str,
        now_ms: i64,
    ) -> Result<bool, String> {
        if presented_hash == self.current_token_hash {
            return Ok(false);
        }
        if let (Some(prev), Some(exp)) = (&self.previous_token_hash, self.previous_expires_at_ms) {
            if presented_hash == prev {
                if self.previous_used {
                    return Err(
                        "previous_token_replayed_after_recovery: previous grace token was already consumed"
                            .into(),
                    );
                }
                if now_ms > exp {
                    return Err(
                        "expired_previous_token_accepted: previous grace token expired".into(),
                    );
                }
                self.previous_used = true;
                return Ok(true);
            }
        }
        Err("resume token denied".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host() -> RemoteHostRecord {
        RemoteHostRecord {
            host_id: "host-1".into(),
            environment_id: "remote-host".into(),
            name: "gpu".into(),
            route_id: "route-1".into(),
            route_url: "wss://gpu.example.com:8765".into(),
            tls_pin_sha256: Some(
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            ),
            identity_verified: true,
            verified_at_ms: Some(10),
            remote_host_id: Some("remote-host".into()),
            transport_identity: REMOTE_TRANSPORT_IDENTITY.into(),
            permission_ceiling: "auto".into(),
            state: "paired".into(),
            updated_at_ms: 10,
            last_connected_at_ms: None,
            last_error: None,
        }
    }

    fn device() -> PairedDeviceRecord {
        PairedDeviceRecord {
            device_id: "device-1".into(),
            host_id: "host-1".into(),
            environment_id: "remote-host".into(),
            route_id: "route-1".into(),
            remote_device_id: Some("device-1".into()),
            client_id: "client-1".into(),
            label: "Mac".into(),
            permission_ceiling: "auto".into(),
            revoked: false,
            peer_revoke_pending: false,
            created_at_ms: 10,
            last_seen_ms: 10,
            verified_at_ms: 10,
        }
    }

    #[test]
    fn enforces_wss_opt_in_pin_presence_and_no_loopback_fallback() {
        let pin = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert!(
            validate_remote_route("ws://remote.example.com:8765", Some(pin), true, false).is_err()
        );
        assert!(
            validate_remote_route("wss://remote.example.com:8765", None, false, false).is_err()
        );
        assert!(validate_remote_route("wss://remote.example.com:8765", None, true, true).is_err());
        assert!(validate_remote_route("wss://remote.example.com:8765", None, true, false).is_err());
        assert!(
            validate_remote_route("wss://remote.example.com:8765", Some(pin), true, false).is_ok()
        );
        assert!(validate_remote_route("ws://127.0.0.1:8765", None, false, false).is_ok());
        assert!(validate_remote_route("ws://127.0.0.1:8765", Some(pin), false, false).is_err());
        assert!(validate_remote_route("wss://127.0.0.1:8765", None, false, false).is_err());
        assert!(validate_remote_route("wss://127.0.0.1:8765", Some(pin), false, false).is_ok());
        assert!(validate_remote_route(
            "wss://user:secret@remote.example.com",
            Some(pin),
            true,
            false
        )
        .is_err());
    }

    #[test]
    fn normalizes_tls_pin_and_rejects_malformed_pins() {
        let upper = "ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789";
        assert_eq!(
            normalize_tls_pin_sha256(Some(&format!("  {upper}  "))).unwrap(),
            Some(upper.to_ascii_lowercase())
        );
        assert_eq!(normalize_tls_pin_sha256(None).unwrap(), None);
        assert_eq!(normalize_tls_pin_sha256(Some("   ")).unwrap(), None);
        assert!(normalize_tls_pin_sha256(Some("abc")).is_err());
        assert!(normalize_tls_pin_sha256(Some(&"g".repeat(64))).is_err());
        assert_eq!(
            remote_transport_identity("wss://gpu.example.com:8765"),
            REMOTE_TRANSPORT_IDENTITY_WSS_PINNED
        );
        assert_eq!(
            remote_transport_identity("ws://127.0.0.1:8765"),
            REMOTE_TRANSPORT_IDENTITY
        );
    }

    #[test]
    fn mutual_proofs_bind_every_handshake_field() {
        let params = RemoteAuthParams {
            protocol: REMOTE_PROTOCOL_VERSION,
            client_host_id: "client-host".into(),
            server_host_id: "server-host".into(),
            auth_kind: "pairing".into(),
            handshake_id: "h-1".into(),
            challenge: "nonce-1".into(),
            permission_ceiling: "supervised".into(),
        };
        let client = remote_proof("pairing-code", "client", &params).unwrap();
        assert!(verify_remote_proof("pairing-code", "client", &params, &client).is_ok());
        assert!(verify_remote_proof("pairing-code", "server", &params, &client).is_err());
        let mut tampered = params.clone();
        tampered.permission_ceiling = "full-access".into();
        assert!(verify_remote_proof("pairing-code", "client", &tampered, &client).is_err());
    }

    #[test]
    fn device_reconnect_rejects_cross_host_revoked_and_stale_route() {
        let h = host();
        let d = device();
        assert_eq!(
            verify_remote_device_reconnect(&h, &d, "full-access", "route-1").unwrap(),
            "auto"
        );
        let mut cross = d.clone();
        cross.host_id = "host-2".into();
        assert!(verify_remote_device_reconnect(&h, &cross, "supervised", "route-1").is_err());
        let mut revoked = d.clone();
        revoked.revoked = true;
        assert!(verify_remote_device_reconnect(&h, &revoked, "supervised", "route-1").is_err());
        assert!(verify_remote_device_reconnect(&h, &d, "supervised", "route-2").is_err());
        let mut h2 = h.clone();
        h2.state = "revoked".into();
        assert!(verify_remote_device_reconnect(&h2, &d, "supervised", "route-1").is_err());
    }

    #[test]
    fn remote_rpc_is_allowlisted_and_permission_clamped() {
        let mut payload = json!({"permission_mode": "full-access", "argv": ["/bin/echo", "ok"]});
        let effective = authorize_remote_rpc("terminal.request", "auto", &mut payload).unwrap();
        assert_eq!(effective, "auto");
        assert_eq!(payload["permission_mode"], "auto");
        assert!(authorize_remote_rpc("settings.patch", "auto", &mut json!({})).is_err());
        assert!(authorize_remote_rpc(
            "terminal.request",
            "auto",
            &mut json!({"permission_mode": "root"})
        )
        .is_err());
    }

    #[test]
    fn resume_grace_is_single_use_and_expires() {
        let mut g = ResumeGraceState {
            current_token_hash: "cur".into(),
            previous_token_hash: Some("prev".into()),
            previous_expires_at_ms: Some(1000 + SESSION_ROTATION_GRACE_MS),
            previous_used: false,
        };
        assert_eq!(g.verify_and_consume("prev", 2000).unwrap(), true);
        assert!(g.verify_and_consume("prev", 2001).is_err());
    }
}
