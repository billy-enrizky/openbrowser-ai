use crate::protocol::{canonical_json, digest_value};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::OnceLock;
use url::Url;

pub const MAX_TARGETS: usize = 32;
pub const MAX_RECORD_BYTES: usize = 8_192;
pub const MAX_PENDING_AUDIT_ROWS: usize = 2_000;
pub const CLOCK_SKEW_MS: i64 = 5 * 60 * 1000;

pub const TAB_ACTION_INTENTS: &[&str] = &[
    "open_url",
    "open_search",
    "navigate_tab",
    "rename_tab",
    "close_tab",
    "close_tabs_matching",
    "move_tab",
    "group_tabs",
    "pin_tab",
    "mute_tab",
    "reload_tab",
    "discard_tab",
    "duplicate_tab",
    "restore_closed_tab",
];

pub const TAB_ACTION_APPROVALS: &[&str] = &["user_confirmed", "same_turn_empty_tab", "declined"];
pub const TAB_ACTION_OUTCOMES: &[&str] = &["ok", "declined", "failed"];
pub const TAB_ACTION_UNDO_STATES: &[&str] = &[
    "sessions_restore_available",
    "unavailable_with_reason",
    "not_applicable",
];
pub const TAB_ACTION_ERROR_CODES: &[&str] = &[
    "user_declined",
    "outside_scope",
    "tab_changed",
    "tab_not_found",
    "window_not_found",
    "permission_denied",
    "group_unavailable",
    "chrome_action_failed",
    "result_unknown_after_interruption",
];

fn op_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$").unwrap())
}

fn turn_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$").unwrap())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TabGrantTuple {
    pub tab_id: i64,
    pub window_id: i64,
    pub origin: Option<String>,
    pub document_id: Option<String>,
}

/// EX07: Tab scope verification requires all four bindings (tab_id, window_id, origin,
/// and document_id when present) to match without cross-window or cross-origin drift.
pub fn validate_tab_scope(grant: &TabGrantTuple, current: &TabGrantTuple) -> Result<(), String> {
    if grant.tab_id != current.tab_id {
        return Err("tab_id mismatch".into());
    }
    if grant.window_id != current.window_id {
        return Err("cross-window target confusion: window_id mismatch".into());
    }
    if grant.origin != current.origin {
        return Err("cross-origin navigation invalidated tab grant".into());
    }
    if let (Some(gdoc), Some(cdoc)) = (&grant.document_id, &current.document_id) {
        if gdoc != cdoc {
            return Err("same-origin document replacement invalidated tab grant".into());
        }
    }
    Ok(())
}

/// Extracts only HTTP/HTTPS scheme + host + optional port from a raw URL.
/// Strips credentials, path, query, and fragment so no secrets enter audit logs.
pub fn sanitize_url_to_origin(raw_url: Option<&str>) -> Option<String> {
    let raw = raw_url?.trim();
    if raw.is_empty() {
        return None;
    }
    let parsed = Url::parse(raw).ok()?;
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let host = parsed.host_str()?;
    match parsed.port() {
        Some(port) => Some(format!("{scheme}://{host}:{port}")),
        None => Some(format!("{scheme}://{host}")),
    }
}

pub fn validate_target_origin(value: Option<&str>) -> Result<Option<String>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    if raw.is_empty() || raw.len() > 256 {
        return Err("target origin must be null or a bounded HTTP(S) origin".into());
    }
    if raw
        .bytes()
        .any(|b| b < 32 || b == 127 || b.is_ascii_whitespace())
    {
        return Err("target origin contains control or whitespace characters".into());
    }
    let parsed = Url::parse(raw).map_err(|_| {
        "target origin must contain only scheme, host, and optional port".to_string()
    })?;
    let scheme = parsed.scheme();
    if (scheme != "http" && scheme != "https")
        || parsed.host_str().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || (parsed.path() != "" && parsed.path() != "/")
        || raw.ends_with('/')
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("target origin must contain only scheme, host, and optional port".into());
    }
    Ok(Some(raw.to_string()))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TabAuditTarget {
    pub tab_id: i64,
    pub window_id: i64,
    pub origin: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CommandSource {
    pub kind: String,
    pub turn_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TabActionRecord {
    pub operation_id: String,
    pub intent: String,
    pub browser_surface: String,
    pub origin: String,
    pub targets: Vec<TabAuditTarget>,
    pub approval: String,
    pub command_source: CommandSource,
    pub started_at_ms: i64,
    pub finished_at_ms: i64,
    pub outcome: String,
    pub error_code: Option<String>,
    pub undo: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ValidatedTabAction {
    #[serde(flatten)]
    pub record: TabActionRecord,
    pub recorded_at_ms: i64,
    pub request_sha256: String,
    pub event_type: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TabAuditValidationError {
    Permission(String),
    Invalid(String),
}

impl std::fmt::Display for TabAuditValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Permission(m) | Self::Invalid(m) => write!(f, "{m}"),
        }
    }
}

/// EX28 exact contract validation matching `src/openbrowser/broker/browser_audit.py`.
pub fn validate_tab_action_record(
    payload: &Value,
    connection_origin: &str,
    current_ms: i64,
) -> Result<ValidatedTabAction, TabAuditValidationError> {
    let obj = payload.as_object().ok_or_else(|| {
        TabAuditValidationError::Invalid("browser.tab.record payload must be an object".into())
    })?;
    const EXPECTED_KEYS: &[&str] = &[
        "approval",
        "browser_surface",
        "command_source",
        "error_code",
        "finished_at_ms",
        "intent",
        "operation_id",
        "origin",
        "outcome",
        "started_at_ms",
        "targets",
        "undo",
    ];
    let actual_keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    let expected_set: BTreeSet<&str> = EXPECTED_KEYS.iter().copied().collect();
    if actual_keys != expected_set {
        return Err(TabAuditValidationError::Invalid(
            "browser.tab.record payload fields do not match the contract".into(),
        ));
    }

    let operation_id = obj["operation_id"]
        .as_str()
        .filter(|s| op_id_re().is_match(s))
        .ok_or_else(|| {
            TabAuditValidationError::Invalid(
                "operation_id must be 8 to 128 bounded identifier characters".into(),
            )
        })?
        .to_string();

    let intent = obj["intent"]
        .as_str()
        .filter(|s| TAB_ACTION_INTENTS.contains(s))
        .ok_or_else(|| TabAuditValidationError::Invalid("unsupported tab action intent".into()))?
        .to_string();

    if obj["browser_surface"].as_str() != Some("user_chrome") {
        return Err(TabAuditValidationError::Invalid(
            "browser_surface must be user_chrome".into(),
        ));
    }

    let origin = obj["origin"]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() <= 256)
        .ok_or_else(|| {
            TabAuditValidationError::Invalid("origin must be a bounded extension origin".into())
        })?
        .trim_end_matches('/')
        .to_string();
    if origin != connection_origin.trim_end_matches('/') {
        return Err(TabAuditValidationError::Permission(
            "tab action origin does not match the authenticated extension connection".into(),
        ));
    }
    if !origin.starts_with("chrome-extension://") {
        return Err(TabAuditValidationError::Permission(
            "tab action origin must be the Chrome extension origin".into(),
        ));
    }

    let raw_targets = obj["targets"].as_array().ok_or_else(|| {
        TabAuditValidationError::Invalid(format!(
            "targets must be a list of at most {MAX_TARGETS} entries"
        ))
    })?;
    if raw_targets.len() > MAX_TARGETS {
        return Err(TabAuditValidationError::Invalid(format!(
            "targets must be a list of at most {MAX_TARGETS} entries"
        )));
    }
    let mut targets = Vec::with_capacity(raw_targets.len());
    let mut seen = BTreeSet::new();
    for (idx, raw_t) in raw_targets.iter().enumerate() {
        let t_obj = raw_t.as_object().ok_or_else(|| {
            TabAuditValidationError::Invalid(format!(
                "targets[{idx}] must contain tab_id, window_id, and origin"
            ))
        })?;
        if t_obj.len() != 3
            || !t_obj.contains_key("tab_id")
            || !t_obj.contains_key("window_id")
            || !t_obj.contains_key("origin")
        {
            return Err(TabAuditValidationError::Invalid(format!(
                "targets[{idx}] must contain tab_id, window_id, and origin"
            )));
        }
        let tab_id = t_obj["tab_id"]
            .as_i64()
            .filter(|v| *v >= 1 && *v <= i32::MAX as i64)
            .ok_or_else(|| {
                TabAuditValidationError::Invalid(format!("targets[{idx}].tab_id out of range"))
            })?;
        let window_id = t_obj["window_id"]
            .as_i64()
            .filter(|v| *v >= 1 && *v <= i32::MAX as i64)
            .ok_or_else(|| {
                TabAuditValidationError::Invalid(format!("targets[{idx}].window_id out of range"))
            })?;
        if !seen.insert((tab_id, window_id)) {
            return Err(TabAuditValidationError::Invalid(
                "targets must not repeat the same tab and window".into(),
            ));
        }
        let t_origin = match &t_obj["origin"] {
            Value::Null => None,
            Value::String(s) => {
                validate_target_origin(Some(s)).map_err(TabAuditValidationError::Invalid)?
            }
            _ => {
                return Err(TabAuditValidationError::Invalid(
                    "target origin must be null or a bounded HTTP(S) origin".into(),
                ))
            }
        };
        targets.push(TabAuditTarget {
            tab_id,
            window_id,
            origin: t_origin,
        });
    }

    let approval = obj["approval"]
        .as_str()
        .filter(|s| TAB_ACTION_APPROVALS.contains(s))
        .ok_or_else(|| TabAuditValidationError::Invalid("unsupported tab action approval".into()))?
        .to_string();
    if approval == "same_turn_empty_tab" && intent != "close_tab" {
        return Err(TabAuditValidationError::Invalid(
            "same_turn_empty_tab approval is valid only for close_tab".into(),
        ));
    }

    let cs_obj = obj["command_source"].as_object().ok_or_else(|| {
        TabAuditValidationError::Invalid("command_source must contain kind and turn_id".into())
    })?;
    if cs_obj.len() != 2 || !cs_obj.contains_key("kind") || !cs_obj.contains_key("turn_id") {
        return Err(TabAuditValidationError::Invalid(
            "command_source must contain kind and turn_id".into(),
        ));
    }
    let command_source = match cs_obj["kind"].as_str() {
        Some("user_command") => {
            if !cs_obj["turn_id"].is_null() {
                return Err(TabAuditValidationError::Invalid(
                    "user_command command_source cannot include turn_id".into(),
                ));
            }
            CommandSource {
                kind: "user_command".into(),
                turn_id: None,
            }
        }
        Some("turn") => {
            let tid = cs_obj["turn_id"]
                .as_str()
                .filter(|s| turn_id_re().is_match(s))
                .ok_or_else(|| {
                    TabAuditValidationError::Invalid(
                        "turn command_source requires a bounded turn_id".into(),
                    )
                })?;
            CommandSource {
                kind: "turn".into(),
                turn_id: Some(tid.into()),
            }
        }
        _ => {
            return Err(TabAuditValidationError::Invalid(
                "command_source kind must be user_command or turn".into(),
            ))
        }
    };

    let started_at_ms = obj["started_at_ms"]
        .as_i64()
        .filter(|v| *v >= 0)
        .ok_or_else(|| TabAuditValidationError::Invalid("started_at_ms invalid".into()))?;
    let finished_at_ms = obj["finished_at_ms"]
        .as_i64()
        .filter(|v| *v >= started_at_ms)
        .ok_or_else(|| TabAuditValidationError::Invalid("finished_at_ms invalid".into()))?;
    if finished_at_ms > current_ms.saturating_add(CLOCK_SKEW_MS) {
        return Err(TabAuditValidationError::Invalid(
            "finished_at_ms cannot be more than five minutes in the future".into(),
        ));
    }

    let outcome = obj["outcome"]
        .as_str()
        .filter(|s| TAB_ACTION_OUTCOMES.contains(s))
        .ok_or_else(|| TabAuditValidationError::Invalid("unsupported tab action outcome".into()))?
        .to_string();

    let error_code = match &obj["error_code"] {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        _ => {
            return Err(TabAuditValidationError::Invalid(
                "error_code must be null or a typed string".into(),
            ))
        }
    };

    if outcome == "ok" {
        if error_code.is_some() {
            return Err(TabAuditValidationError::Invalid(
                "successful tab actions cannot include error_code".into(),
            ));
        }
    } else {
        let code = error_code
            .as_deref()
            .filter(|s| TAB_ACTION_ERROR_CODES.contains(s))
            .ok_or_else(|| {
                TabAuditValidationError::Invalid(
                    "failed or declined tab actions require a typed error_code".into(),
                )
            })?;
        if outcome == "declined" && (approval != "declined" || code != "user_declined") {
            return Err(TabAuditValidationError::Invalid(
                "declined tab actions must record declined approval and user_declined".into(),
            ));
        }
        if outcome == "failed" && approval == "declined" {
            return Err(TabAuditValidationError::Invalid(
                "declined approval cannot record a failed outcome".into(),
            ));
        }
    }
    if approval == "declined" && outcome != "declined" {
        return Err(TabAuditValidationError::Invalid(
            "declined approval requires a declined outcome".into(),
        ));
    }

    let undo = obj["undo"]
        .as_str()
        .filter(|s| TAB_ACTION_UNDO_STATES.contains(s))
        .ok_or_else(|| {
            TabAuditValidationError::Invalid("unsupported tab action undo state".into())
        })?
        .to_string();

    if outcome == "ok" && intent != "restore_closed_tab" && targets.is_empty() {
        return Err(TabAuditValidationError::Invalid(
            "successful tab actions require at least one bounded target".into(),
        ));
    }

    let record = TabActionRecord {
        operation_id,
        intent,
        browser_surface: "user_chrome".into(),
        origin,
        targets,
        approval,
        command_source,
        started_at_ms,
        finished_at_ms,
        outcome: outcome.clone(),
        error_code,
        undo,
    };
    let clean_val = serde_json::to_value(&record).unwrap();
    if canonical_json(&clean_val).len() > MAX_RECORD_BYTES {
        return Err(TabAuditValidationError::Invalid(format!(
            "tab action record exceeds the {MAX_RECORD_BYTES}-byte limit"
        )));
    }
    let request_sha256 = digest_value(&clean_val);
    let event_type = if outcome == "ok" {
        "browser.tab.action_recorded".into()
    } else {
        "browser.tab.action_rejected".into()
    };

    Ok(ValidatedTabAction {
        record,
        recorded_at_ms: current_ms,
        request_sha256,
        event_type,
    })
}

/// EX28 close confirmation rule: closing a user tab always requires confirmation
/// unless the tab was created in the same turn and is empty/loading.
pub fn close_requires_confirmation(created_in_same_turn: bool, is_empty_or_loading: bool) -> bool {
    !(created_in_same_turn && is_empty_or_loading)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_secret_query_and_path() {
        assert_eq!(
            sanitize_url_to_origin(Some(
                "https://user:pass@example.com:8443/secret?token=abc#frag"
            )),
            Some("https://example.com:8443".into())
        );
        assert_eq!(sanitize_url_to_origin(Some("chrome://settings")), None);
    }

    #[test]
    fn rejects_origin_confusion_and_url_query() {
        let payload = serde_json::json!({
            "operation_id": "op-12345678",
            "intent": "close_tab",
            "browser_surface": "user_chrome",
            "origin": "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "targets": [{"tab_id": 1, "window_id": 1, "origin": "https://example.com/secret?q=1"}],
            "approval": "user_confirmed",
            "command_source": {"kind": "user_command", "turn_id": null},
            "started_at_ms": 1000,
            "finished_at_ms": 1010,
            "outcome": "ok",
            "error_code": null,
            "undo": "unavailable_with_reason"
        });
        assert!(validate_tab_action_record(
            &payload,
            "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            2000
        )
        .is_err());
        assert!(matches!(
            validate_tab_action_record(
                &payload,
                "chrome-extension://bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                2000
            ),
            Err(TabAuditValidationError::Permission(_))
        ));
    }
}
