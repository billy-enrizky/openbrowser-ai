use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use url::Url;

pub const PROTOCOL_VERSION: u32 = 1;
pub const SCHEMA_VERSION: u32 = 1;
pub const MAX_MESSAGE_BYTES: usize = 1024 * 1024;
pub const EVENT_PAGE_BYTES: usize = MAX_MESSAGE_BYTES - 65_536;
pub const MAX_EVENT_BYTES: usize = EVENT_PAGE_BYTES - 4_096;

/// Recursively sort all JSON object keys to produce deterministic canonical JSON
/// matching Python's `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
pub fn canonicalize_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut ordered = Map::with_capacity(map.len());
            for key in keys {
                if let Some(v) = map.get(key) {
                    ordered.insert(key.clone(), canonicalize_value(v));
                }
            }
            Value::Object(ordered)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_value).collect()),
        other => other.clone(),
    }
}

pub fn canonical_json(value: &Value) -> String {
    let ordered = canonicalize_value(value);
    serde_json::to_string(&ordered).unwrap_or_else(|_| "null".to_string())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

pub fn digest_value(value: &Value) -> String {
    sha256_hex(canonical_json(value).as_bytes())
}

pub fn valid_extension_id(value: &str) -> bool {
    value.len() == 32 && value.bytes().all(|b| (b'a'..=b'p').contains(&b))
}

pub fn ok_response(message_type: &str, request_id: Option<&str>, payload: Value) -> Value {
    serde_json::json!({
        "v": PROTOCOL_VERSION,
        "type": format!("{message_type}.ok"),
        "id": request_id,
        "payload": payload,
    })
}

pub fn error_response(
    message_type: &str,
    request_id: Option<&str>,
    error: &str,
    code: &str,
    retry_after_ms: Option<u64>,
) -> Value {
    let truncated: String = error.chars().take(2000).collect();
    let mut map = Map::new();
    map.insert("v".into(), Value::from(PROTOCOL_VERSION));
    map.insert("type".into(), Value::from(format!("{message_type}.error")));
    map.insert(
        "id".into(),
        request_id.map(Value::from).unwrap_or(Value::Null),
    );
    map.insert("error".into(), Value::from(truncated));
    map.insert("code".into(), Value::from(code));
    if let Some(ms) = retry_after_ms {
        map.insert("retry_after_ms".into(), Value::from(ms));
    }
    Value::Object(map)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorGuidance {
    pub message: String,
    pub action: String,
}

pub fn broker_error_guidance(code: &str) -> ErrorGuidance {
    match code {
        "permission_denied" => ErrorGuidance {
            message: "The runtime denied permission for this operation.".into(),
            action: "Review the request and grant only the access you intend to allow.".into(),
        },
        "invalid_request" => ErrorGuidance {
            message: "The runtime rejected the request as invalid.".into(),
            action: "Review the inputs and protocol version, then try again.".into(),
        },
        "folder_missing" => ErrorGuidance {
            message: "OpenBrowser cannot find this folder.".into(),
            action: "Put it back, or add the project again.".into(),
        },
        "hidden_keys" => ErrorGuidance {
            message: "OpenBrowser hides a key in this file.".into(),
            action: "Change it in another program.".into(),
        },
        "retryable" => ErrorGuidance {
            message: "The runtime could not complete the operation yet.".into(),
            action: "Retry the same operation with the same idempotency key.".into(),
        },
        "internal_error" => ErrorGuidance {
            message: "The runtime encountered an internal error.".into(),
            action: "Retry once, then inspect the runtime logs if the problem continues.".into(),
        },
        _ => ErrorGuidance {
            message: "The runtime could not complete the request.".into(),
            action: "Review the runtime audit log before trying again.".into(),
        },
    }
}

pub fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]")
}

/// Validates a broker WebSocket URL. Never permits credentials, query parameters,
/// or fragments. Loopback permits ws:// or wss://; remote hosts require wss://
/// and explicit opt-in (`allow_remote_wss == true`).
pub fn validate_broker_url(raw: &str, allow_remote_wss: bool) -> Result<String, String> {
    let parsed = Url::parse(raw).map_err(|_| "Broker URL is invalid.".to_string())?;
    let scheme = parsed.scheme();
    if scheme != "ws" && scheme != "wss" {
        return Err("Broker URL must use ws or wss.".into());
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("Broker URL must not contain credentials, query, or fragment data.".into());
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| "Broker URL must include a host.".to_string())?;
    if !is_loopback_host(host) {
        if !allow_remote_wss {
            return Err("Only loopback broker URLs are supported unless remote WSS mode is explicitly enabled.".into());
        }
        if scheme != "wss" {
            return Err("Remote broker URLs must use wss:// with TLS identity pinning.".into());
        }
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_folder_is_explained_in_plain_words() {
        let guidance = broker_error_guidance("folder_missing");
        assert_eq!(guidance.message, "OpenBrowser cannot find this folder.");
        assert_eq!(guidance.action, "Put it back, or add the project again.");
    }

    #[test]
    fn a_hidden_key_is_explained_in_plain_words() {
        let guidance = broker_error_guidance("hidden_keys");
        assert_eq!(guidance.message, "OpenBrowser hides a key in this file.");
        assert_eq!(guidance.action, "Change it in another program.");
    }

    #[test]
    fn canonical_sorts_nested_keys() {
        let v = serde_json::json!({"b": 1, "a": {"z": 2, "m": 3}});
        assert_eq!(canonical_json(&v), r#"{"a":{"m":3,"z":2},"b":1}"#);
    }

    #[test]
    fn url_rejects_query_and_non_loopback_by_default() {
        assert_eq!(
            validate_broker_url("ws://127.0.0.1:8765/", false).unwrap(),
            "ws://127.0.0.1:8765"
        );
        assert!(validate_broker_url("ws://127.0.0.1:8765/?token=abc", false).is_err());
        assert!(validate_broker_url("wss://remote.example.com:8765", false).is_err());
        assert!(validate_broker_url("ws://remote.example.com:8765", true).is_err());
        assert_eq!(
            validate_broker_url("wss://remote.example.com:8765/", true).unwrap(),
            "wss://remote.example.com:8765"
        );
    }

    #[test]
    fn extension_id_validation() {
        assert!(valid_extension_id("abcdefghijklmnopabcdefghijklmnop"));
        assert!(!valid_extension_id("abcdefghijklmnopabcdefghijklmnoq"));
        assert!(!valid_extension_id("short"));
    }
}
