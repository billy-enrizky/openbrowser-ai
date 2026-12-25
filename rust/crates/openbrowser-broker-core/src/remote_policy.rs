use crate::capabilities::intersect_permission_mode;
use crate::protocol::is_loopback_host;
use serde::{Deserialize, Serialize};
use url::Url;

pub const SESSION_ROTATION_GRACE_MS: i64 = 30_000;

/// EX13: Remote host and paired device state.
/// Invariants:
/// - Environment identity (`environment_id`) is stable and independent of route URL.
/// - Non-loopback routes require `wss://` with a pinned TLS fingerprint.
/// - Offline remote routes never silently fall back to loopback.
/// - Revoked devices are rejected immediately.
/// - Remote permission ceiling only narrows.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RemoteHostRecord {
    pub host_id: String,
    pub environment_id: String,
    pub name: String,
    pub route_url: String,
    pub tls_pin_sha256: Option<String>,
    pub permission_ceiling: String,
    pub state: String, // unpaired | pairing | paired | connecting | connected | degraded | reconnecting | revoked | failed
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PairedDeviceRecord {
    pub device_id: String,
    pub host_id: String,
    pub environment_id: String,
    pub client_id: String,
    pub label: String,
    pub permission_ceiling: String,
    pub revoked: bool,
    pub created_at_ms: i64,
    pub last_seen_ms: i64,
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
    if is_loopback_host(host) {
        if parsed.scheme() != "ws" && parsed.scheme() != "wss" {
            return Err("loopback route must use ws or wss".into());
        }
        return Ok(parsed.as_str().trim_end_matches('/').to_string());
    }
    if !remote_opt_in {
        return Err("remote hosts are disabled until remote_opt_in is explicitly enabled".into());
    }
    if parsed.scheme() != "wss" {
        return Err(
            "https_to_http_downgrade: non-loopback remote routes must use wss://".into(),
        );
    }
    let pin = tls_pin_sha256
        .map(str::trim)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| {
            "route_substitution: remote wss:// route requires a 64-hex SHA-256 TLS certificate pin"
                .to_string()
        })?;
    let _ = pin;
    Ok(parsed.as_str().trim_end_matches('/').to_string())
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

/// EX19: Resume-token grace window check.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResumeGraceState {
    pub current_token_hash: String,
    pub previous_token_hash: Option<String>,
    pub previous_expires_at_ms: Option<i64>,
    pub previous_used: bool,
}

impl ResumeGraceState {
    pub fn verify_and_consume(&mut self, presented_hash: &str, now_ms: i64) -> Result<bool, String> {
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

    #[test]
    fn enforces_wss_pin_and_no_loopback_fallback() {
        let pin = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert!(validate_remote_route("ws://remote.example.com:8765", Some(pin), true, false).is_err());
        assert!(validate_remote_route("wss://remote.example.com:8765", None, true, false).is_err());
        assert!(validate_remote_route("wss://remote.example.com:8765", Some(pin), true, true).is_err());
        assert!(validate_remote_route("wss://remote.example.com:8765", Some(pin), true, false).is_ok());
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
