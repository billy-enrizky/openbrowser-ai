use crate::protocol::{canonical_json, sha256_hex};
use crate::redaction::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// EX37: Versioned non-secret workspace preferences (`settings.json` schema v1).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrokerPreferences {
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_density")]
    pub density: String,
    #[serde(default)]
    pub reduced_motion: bool,
    #[serde(default = "default_harness")]
    pub default_harness: String,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub default_effort: Option<String>,
    #[serde(default = "default_permission")]
    pub default_permission_mode: String,
    #[serde(default = "default_followup")]
    pub followup_mode: String,
    #[serde(default = "default_subagent_surface")]
    pub subagent_surface: String,
    #[serde(default = "default_true")]
    pub agent_browser_access: bool,
    #[serde(default = "default_profile")]
    pub browser_profile: String,
    #[serde(default = "default_true")]
    pub auto_show_preview: bool,
    #[serde(default = "default_search_engine")]
    pub search_engine: String,
    #[serde(default = "default_open_links_behavior")]
    pub open_links_behavior: String,
    #[serde(default = "default_max_workers")]
    pub max_parallel_workers: u32,
    #[serde(default)]
    pub snapshots_enabled: bool,
    #[serde(default)]
    pub remote_opt_in: bool,
    #[serde(default)]
    pub keybindings: BTreeMap<String, String>,
    #[serde(default)]
    pub diff_defaults: BTreeMap<String, Value>,
    #[serde(default = "default_voice_status")]
    pub voice_status: String,
    #[serde(default = "default_people_status")]
    pub people_sharing_status: String,
    #[serde(default = "default_mcp_allowlist")]
    pub mcp_target_allowlist: Vec<String>,
}

fn default_theme() -> String {
    "system".into()
}
fn default_density() -> String {
    "comfortable".into()
}
fn default_harness() -> String {
    "codex".into()
}
fn default_permission() -> String {
    "supervised".into()
}
fn default_followup() -> String {
    "steer".into()
}
fn default_subagent_surface() -> String {
    "side-panel".into()
}
fn default_true() -> bool {
    true
}
fn default_profile() -> String {
    "Default".into()
}
fn default_search_engine() -> String {
    "DuckDuckGo".into()
}
fn default_open_links_behavior() -> String {
    "new-tab".into()
}
fn default_max_workers() -> u32 {
    4
}
fn default_voice_status() -> String {
    "not_applicable_no_microphone_permission".into()
}
fn default_people_status() -> String {
    "not_applicable_single_user_local_broker".into()
}
fn default_mcp_allowlist() -> Vec<String> {
    vec![
        "codex:.codex/config.toml".into(),
        "claude-code:.claude.json".into(),
        "claude-code:.claude/settings.json".into(),
        "opencode:.config/opencode/opencode.json".into(),
        "cursor:.cursor/mcp.json".into(),
        "antigravity:.gemini/antigravity/mcp_config.json".into(),
    ]
}

impl Default for BrokerPreferences {
    fn default() -> Self {
        Self {
            theme: default_theme(),
            density: default_density(),
            reduced_motion: false,
            default_harness: default_harness(),
            default_model: None,
            default_effort: None,
            default_permission_mode: default_permission(),
            followup_mode: default_followup(),
            subagent_surface: default_subagent_surface(),
            agent_browser_access: true,
            browser_profile: default_profile(),
            auto_show_preview: true,
            search_engine: default_search_engine(),
            open_links_behavior: default_open_links_behavior(),
            max_parallel_workers: default_max_workers(),
            snapshots_enabled: false,
            remote_opt_in: false,
            keybindings: BTreeMap::new(),
            diff_defaults: BTreeMap::new(),
            voice_status: default_voice_status(),
            people_sharing_status: default_people_status(),
            mcp_target_allowlist: default_mcp_allowlist(),
        }
    }
}

impl BrokerPreferences {
    /// Applies a validated partial patch. Refuses unknown themes/modes or secret keys.
    pub fn apply_patch(&mut self, patch: &Value) -> Result<(), String> {
        let obj = patch
            .as_object()
            .ok_or_else(|| "settings.patch payload must be an object".to_string())?;
        for (k, _) in obj {
            if Redactor::is_secret_key_name(k) {
                return Err(format!(
                    "secret-like key '{k}' must be stored in the broker secret store, not settings.json"
                ));
            }
        }
        if let Some(v) = obj.get("theme").and_then(Value::as_str) {
            if !matches!(v, "system" | "light" | "dark") {
                return Err("theme must be system, light, or dark".into());
            }
            self.theme = v.into();
        }
        if let Some(v) = obj.get("density").and_then(Value::as_str) {
            if !matches!(v, "compact" | "comfortable") {
                return Err("density must be compact or comfortable".into());
            }
            self.density = v.into();
        }
        if let Some(v) = obj.get("reduced_motion").and_then(Value::as_bool) {
            self.reduced_motion = v;
        }
        if let Some(v) = obj.get("default_harness").and_then(Value::as_str) {
            if v.trim().is_empty() || v.len() > 64 {
                return Err("invalid default_harness".into());
            }
            self.default_harness = v.trim().into();
        }
        if let Some(v) = obj.get("default_model") {
            self.default_model = v.as_str().map(str::to_string);
        }
        if let Some(v) = obj.get("default_effort") {
            self.default_effort = v.as_str().map(str::to_string);
        }
        if let Some(v) = obj.get("default_permission_mode").and_then(Value::as_str) {
            if !matches!(v, "supervised" | "auto-accept-edits" | "auto" | "full-access") {
                return Err("invalid default_permission_mode".into());
            }
            self.default_permission_mode = v.into();
        }
        if let Some(v) = obj.get("followup_mode").and_then(Value::as_str) {
            if !matches!(v, "steer" | "queue") {
                return Err("followup_mode must be steer or queue".into());
            }
            self.followup_mode = v.into();
        }
        if let Some(v) = obj.get("subagent_surface").and_then(Value::as_str) {
            if !matches!(v, "side-panel" | "inline") {
                return Err("subagent_surface must be side-panel or inline".into());
            }
            self.subagent_surface = v.into();
        }
        if let Some(v) = obj.get("agent_browser_access").and_then(Value::as_bool) {
            self.agent_browser_access = v;
        }
        if let Some(v) = obj.get("browser_profile").and_then(Value::as_str) {
            if v.trim().is_empty() || v.len() > 128 {
                return Err("invalid browser_profile".into());
            }
            self.browser_profile = v.trim().into();
        }
        if let Some(v) = obj.get("auto_show_preview").and_then(Value::as_bool) {
            self.auto_show_preview = v;
        }
        if let Some(v) = obj.get("search_engine").and_then(Value::as_str) {
            if v.trim().is_empty() || v.len() > 64 {
                return Err("invalid search_engine".into());
            }
            self.search_engine = v.trim().into();
        }
        if let Some(v) = obj.get("open_links_behavior").and_then(Value::as_str) {
            if !matches!(v, "new-tab" | "same-tab" | "ask") {
                return Err("open_links_behavior must be new-tab, same-tab, or ask".into());
            }
            self.open_links_behavior = v.into();
        }
        if let Some(v) = obj.get("max_parallel_workers").and_then(Value::as_u64) {
            if !(1..=16).contains(&v) {
                return Err("max_parallel_workers must be between 1 and 16".into());
            }
            self.max_parallel_workers = v as u32;
        }
        if let Some(v) = obj.get("snapshots_enabled").and_then(Value::as_bool) {
            self.snapshots_enabled = v;
        }
        if let Some(v) = obj.get("remote_opt_in").and_then(Value::as_bool) {
            self.remote_opt_in = v;
        }
        if let Some(value) = obj.get("keybindings") {
            let kb = value
                .as_object()
                .ok_or_else(|| "keybindings must be an object".to_string())?;
            if kb.len() > 128 {
                return Err("keybindings map exceeds limit".into());
            }
            for (action, chord) in kb {
                if !KEYBINDING_ACTIONS.contains(&action.as_str()) {
                    return Err(format!("unknown keybinding action '{action}'"));
                }
                if chord.is_null() {
                    self.keybindings.remove(action);
                    continue;
                }
                let raw = chord
                    .as_str()
                    .ok_or_else(|| format!("keybinding '{action}' must be a chord string or null"))?;
                let normalized = normalize_keybinding_chord(raw)?;
                self.keybindings.insert(action.clone(), normalized);
            }
        }
        if let Some(value) = obj.get("diff_defaults") {
            let diff = value
                .as_object()
                .ok_or_else(|| "diff_defaults must be an object".to_string())?;
            if diff.len() > 16 {
                return Err("diff_defaults map exceeds limit".into());
            }
            for (key, value) in diff {
                match key.as_str() {
                    "layout" => {
                        let layout = value
                            .as_str()
                            .ok_or_else(|| "diff_defaults.layout must be unified or split".to_string())?;
                        if !matches!(layout, "unified" | "split") {
                            return Err("diff_defaults.layout must be unified or split".into());
                        }
                        self.diff_defaults.insert(key.clone(), value.clone());
                    }
                    "word_wrap" => {
                        if !value.is_boolean() {
                            return Err("diff_defaults.word_wrap must be a boolean".into());
                        }
                        self.diff_defaults.insert(key.clone(), value.clone());
                    }
                    _ => return Err(format!("unknown diff_defaults key '{key}'")),
                }
            }
        }
        Ok(())
    }
}

/// EX37: Keybinding actions accepted by `settings.patch`. Mirrors extension/src/lib/keybindings.ts.
pub const KEYBINDING_ACTIONS: [&str; 8] = [
    "newThread",
    "newTerminal",
    "newBrowserTab",
    "reviewApproval",
    "stopActive",
    "searchWorkspace",
    "openSettings",
    "commandPalette",
];

/// EX37: Normalizes a keybinding chord to canonical `Modifiers+Key` form.
/// Mirrors extension/src/lib/keybindings.ts so server and UI accept the same chords.
pub fn normalize_keybinding_chord(raw: &str) -> Result<String, String> {
    let value = raw.trim();
    if value.is_empty() || value.len() > 64 || !value.is_ascii() {
        return Err("keybinding chord must be 1 to 64 ASCII characters".into());
    }
    let mut modifiers: Vec<&str> = Vec::new();
    let mut key: Option<String> = None;
    let mut count = 0usize;
    for piece in value.split('+') {
        let token = piece.trim();
        if token.is_empty() {
            return Err("keybinding chord contains an empty token".into());
        }
        count += 1;
        if count > 5 {
            return Err("keybinding chord has too many tokens".into());
        }
        if key.is_some() {
            return Err("keybinding chord must end with a single key".into());
        }
        let lower = token.to_ascii_lowercase();
        let modifier = match lower.as_str() {
            "mod" | "commandorcontrol" => Some("Mod"),
            "ctrl" | "control" => Some("Ctrl"),
            "meta" | "cmd" | "command" => Some("Meta"),
            "alt" | "option" => Some("Alt"),
            "shift" => Some("Shift"),
            _ => None,
        };
        if let Some(m) = modifier {
            if !modifiers.contains(&m) {
                modifiers.push(m);
            }
            continue;
        }
        key = Some(normalize_keybinding_key(token)?);
    }
    let key = key.ok_or_else(|| "keybinding chord must include a key".to_string())?;
    if modifiers.contains(&"Mod") && (modifiers.contains(&"Ctrl") || modifiers.contains(&"Meta")) {
        return Err("keybinding chord cannot combine Mod with Ctrl or Meta".into());
    }
    let order = ["Mod", "Ctrl", "Meta", "Alt", "Shift"];
    let mut parts: Vec<String> = order
        .iter()
        .filter(|m| modifiers.contains(m))
        .map(|m| (*m).to_string())
        .collect();
    parts.push(key);
    Ok(parts.join("+"))
}

fn normalize_keybinding_key(token: &str) -> Result<String, String> {
    let lower = token.to_ascii_lowercase();
    if (2..=3).contains(&lower.len()) && lower.starts_with('f') {
        if let Ok(n) = lower[1..].parse::<u8>() {
            if (1..=12).contains(&n) {
                return Ok(format!("F{n}"));
            }
        }
    }
    let named = match lower.as_str() {
        "space" => Some("Space"),
        "comma" => Some(","),
        "period" => Some("."),
        "slash" => Some("/"),
        "plus" => Some("+"),
        "minus" => Some("-"),
        "equals" => Some("="),
        "enter" | "return" => Some("Enter"),
        _ => None,
    };
    if let Some(named) = named {
        return Ok(named.into());
    }
    if token.chars().count() == 1 && !token.chars().next().unwrap().is_control() {
        return Ok(token.to_ascii_uppercase());
    }
    Err(format!("unsupported keybinding key '{token}'"))
}

/// EX37: Allowlisted MCP config targets per harness. Refuses path traversal or unknown targets.
pub fn allowlisted_mcp_relative_path(harness_id: &str, relative_path: &str) -> Result<String, String> {
    if relative_path.contains("..") || relative_path.starts_with('/') || relative_path.contains('\\') {
        return Err("config_path_escape: MCP target path must be a relative allowlisted path".into());
    }
    let key = format!("{harness_id}:{relative_path}");
    if default_mcp_allowlist().iter().any(|allowed| allowed == &key) {
        Ok(relative_path.to_string())
    } else {
        Err(format!(
            "config_path_escape: '{relative_path}' is not allowlisted for harness '{harness_id}'"
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct McpDiffPreview {
    pub harness_id: String,
    pub relative_path: String,
    pub base_sha256: String,
    pub next_sha256: String,
    pub added_servers: Vec<String>,
    pub updated_servers: Vec<String>,
    pub removed_servers: Vec<String>,
    pub preserved_unknown_keys: Vec<String>,
    pub redacted_before: Value,
    pub redacted_after: Value,
    pub changed: bool,
}

fn redact_mcp_value(redactor: &Redactor, value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut next = Map::new();
            for (k, v) in map {
                if Redactor::is_secret_key_name(k) {
                    next.insert(k.clone(), Value::String("[REDACTED]".into()));
                } else {
                    next.insert(k.clone(), redact_mcp_value(redactor, v));
                }
            }
            Value::Object(next)
        }
        Value::Array(items) => Value::Array(items.iter().map(|v| redact_mcp_value(redactor, v)).collect()),
        Value::String(s) => Value::String(redactor.redact_text(s)),
        other => other.clone(),
    }
}

/// Computes an EX37 MCP config diff that preserves all unknown top-level keys
/// and redacts every secret-shaped value before display.
pub fn compute_mcp_json_diff(
    harness_id: &str,
    relative_path: &str,
    existing_doc: &Value,
    server_updates: &Map<String, Value>,
    remove_servers: &[String],
    redactor: &Redactor,
) -> Result<(McpDiffPreview, Value), String> {
    allowlisted_mcp_relative_path(harness_id, relative_path)?;
    let mut base_obj = existing_doc
        .as_object()
        .cloned()
        .unwrap_or_default();
    let base_sha256 = sha256_hex(canonical_json(&Value::Object(base_obj.clone())).as_bytes());

    let preserved_unknown_keys: Vec<String> = base_obj
        .keys()
        .filter(|k| k.as_str() != "mcpServers" && k.as_str() != "mcp_servers")
        .cloned()
        .collect();

    let servers_key = if base_obj.contains_key("mcp_servers") {
        "mcp_servers"
    } else {
        "mcpServers"
    };
    let mut next_servers = base_obj
        .get(servers_key)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    let mut added_servers = Vec::new();
    let mut updated_servers = Vec::new();
    let mut removed_servers = Vec::new();

    for name in remove_servers {
        if next_servers.remove(name).is_some() {
            removed_servers.push(name.clone());
        }
    }
    for (name, spec) in server_updates {
        if name.trim().is_empty() || name.len() > 128 {
            return Err("invalid MCP server name".into());
        }
        if !spec.is_object() {
            return Err(format!("MCP server '{name}' spec must be a JSON object"));
        }
        if let Some(prev) = next_servers.get(name) {
            if prev != spec {
                updated_servers.push(name.clone());
            }
        } else {
            added_servers.push(name.clone());
        }
        next_servers.insert(name.clone(), spec.clone());
    }

    let before_val = Value::Object(base_obj.clone());
    base_obj.insert(servers_key.into(), Value::Object(next_servers));
    let after_val = Value::Object(base_obj);
    let next_sha256 = sha256_hex(canonical_json(&after_val).as_bytes());

    let preview = McpDiffPreview {
        harness_id: harness_id.into(),
        relative_path: relative_path.into(),
        base_sha256: base_sha256.clone(),
        next_sha256: next_sha256.clone(),
        added_servers,
        updated_servers,
        removed_servers,
        preserved_unknown_keys,
        redacted_before: redact_mcp_value(redactor, &before_val),
        redacted_after: redact_mcp_value(redactor, &after_val),
        changed: base_sha256 != next_sha256,
    };
    Ok((preview, after_val))
}

/// EX37 apply guard: enforces explicit consent, diff hash binding, and detects concurrent edits.
pub fn verify_mcp_apply(
    confirmed: bool,
    expected_base_sha256: &str,
    current_base_sha256: &str,
    expected_next_sha256: &str,
    computed_next_sha256: &str,
) -> Result<(), String> {
    if !confirmed {
        return Err("apply_without_consent: explicit user confirmation is required after reviewing MCP diff".into());
    }
    if expected_base_sha256 != current_base_sha256 {
        return Err("conflict: target MCP config changed on disk since diff was computed".into());
    }
    if expected_next_sha256 != computed_next_sha256 {
        return Err("write_without_diff: MCP patch does not match the reviewed diff digest".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_diff_preserves_unknown_keys_and_redacts_secrets() {
        let mut r = Redactor::new();
        r.add_secret("sk-supersecret1234567890");
        let existing = serde_json::json!({
            "customUnknownKey": {"keep": true},
            "mcpServers": {
                "existing": {"command": "node", "env": {"API_KEY": "sk-supersecret1234567890"}}
            }
        });
        let mut updates = Map::new();
        updates.insert(
            "openbrowser".into(),
            serde_json::json!({"command": "openbrowser-ai", "args": ["--mcp"], "env": {"GITHUB_TOKEN": "ghp_123456789012345678901234"}}),
        );
        let (preview, merged) = compute_mcp_json_diff(
            "claude-code",
            ".claude.json",
            &existing,
            &updates,
            &[],
            &r,
        )
        .unwrap();
        assert_eq!(preview.preserved_unknown_keys, vec!["customUnknownKey"]);
        assert_eq!(merged["customUnknownKey"]["keep"], Value::Bool(true));
        let preview_json = serde_json::to_string(&preview).unwrap();
        assert!(!preview_json.contains("sk-supersecret1234567890"));
        assert!(!preview_json.contains("ghp_123456789012345678901234"));
        assert!(allowlisted_mcp_relative_path("claude-code", "../.ssh/id_rsa").is_err());
    }

    #[test]
    fn settings_patch_normalizes_keybindings_and_supports_removal() {
        let mut prefs = BrokerPreferences::default();
        prefs
            .apply_patch(&serde_json::json!({
                "keybindings": {"newThread": "shift+mod+p", "commandPalette": "Mod+K"},
                "open_links_behavior": "ask"
            }))
            .unwrap();
        assert_eq!(prefs.keybindings.get("newThread").unwrap(), "Mod+Shift+P");
        assert_eq!(prefs.keybindings.get("commandPalette").unwrap(), "Mod+K");
        assert_eq!(prefs.open_links_behavior, "ask");

        prefs
            .apply_patch(&serde_json::json!({"keybindings": {"newThread": null}}))
            .unwrap();
        assert!(prefs.keybindings.get("newThread").is_none());
        assert!(prefs.keybindings.contains_key("commandPalette"));

        assert!(prefs
            .apply_patch(&serde_json::json!({"keybindings": {"unknownAction": "Mod+K"}}))
            .is_err());
        assert!(prefs
            .apply_patch(&serde_json::json!({"keybindings": {"newThread": "Mod+Mod"}}))
            .is_err());
        assert!(prefs
            .apply_patch(&serde_json::json!({"keybindings": {"newThread": "Mod+Ctrl+P"}}))
            .is_err());
        assert!(prefs
            .apply_patch(&serde_json::json!({"keybindings": {"newThread": "Escape"}}))
            .is_err());
        assert!(prefs
            .apply_patch(&serde_json::json!({"keybindings": {"newThread": 42}}))
            .is_err());
        assert!(prefs
            .apply_patch(&serde_json::json!({"open_links_behavior": "popup"}))
            .is_err());
        assert!(prefs
            .apply_patch(&serde_json::json!({"diff_defaults": []}))
            .is_err());
    }

    #[test]
    fn keybinding_chord_normalization_matches_ui_rules() {
        assert_eq!(normalize_keybinding_chord("mod+,").unwrap(), "Mod+,");
        assert_eq!(normalize_keybinding_chord("Alt+Shift+f5").unwrap(), "Alt+Shift+F5");
        assert_eq!(normalize_keybinding_chord("space").unwrap(), "Space");
        assert_eq!(normalize_keybinding_chord("option+enter").unwrap(), "Alt+Enter");
        assert!(normalize_keybinding_chord("").is_err());
        assert!(normalize_keybinding_chord("Mod+").is_err());
        assert!(normalize_keybinding_chord("Mod+A+B").is_err());
        assert!(normalize_keybinding_chord("Mod+Tab").is_err());
        assert!(normalize_keybinding_chord("Mod+PageDown").is_err());
    }

    #[test]
    fn settings_patch_validates_diff_defaults_and_keybindings() {
        let mut prefs = BrokerPreferences::default();
        prefs
            .apply_patch(&serde_json::json!({
                "keybindings": {"newThread": "Mod+Shift+U"},
                "diff_defaults": {"layout": "split", "word_wrap": false}
            }))
            .unwrap();
        assert_eq!(prefs.keybindings.get("newThread").unwrap(), "Mod+Shift+U");
        assert_eq!(prefs.diff_defaults.get("layout"), Some(&serde_json::json!("split")));
        assert_eq!(prefs.diff_defaults.get("word_wrap"), Some(&serde_json::json!(false)));
        assert!(prefs.apply_patch(&serde_json::json!({"diff_defaults": {"layout": "grid"}})).is_err());
        assert!(prefs.apply_patch(&serde_json::json!({"diff_defaults": {"unknown": true}})).is_err());
        assert!(prefs.apply_patch(&serde_json::json!({"diff_defaults": {"word_wrap": "yes"}})).is_err());
    }
}
