use crate::protocol::{canonical_json, sha256_hex};
use crate::redaction::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use url::Url;

/// EX37: Versioned non-secret workspace preferences (`settings.json` schema v1).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrokerPreferences {
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_density")]
    pub density: String,
    #[serde(default = "default_harness")]
    pub default_harness: String,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub default_effort: Option<String>,
    #[serde(default)]
    pub default_profile: Option<String>,
    #[serde(default)]
    pub fallback_model: Option<String>,
    #[serde(default = "default_permission")]
    pub default_permission_mode: String,
    #[serde(default = "default_subagent_surface")]
    pub subagent_surface: String,
    #[serde(default = "default_true")]
    pub agent_browser_access: bool,
    /// Sites that agents may never read or change through the tab tools. Not saved yet means the page
    /// uses its own default list of dangerous sites. A saved list, even an empty one, is the person's choice.
    #[serde(default)]
    pub blocked_sites: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub auto_show_preview: bool,
    #[serde(default = "default_search_engine")]
    pub search_engine: String,
    #[serde(default = "default_open_links_behavior")]
    pub open_links_behavior: String,
    #[serde(default = "default_max_workers")]
    pub max_parallel_workers: u32,
    #[serde(default)]
    pub remote_opt_in: bool,
    #[serde(default = "default_remote_permission_ceiling")]
    pub remote_permission_ceiling: String,
    #[serde(default)]
    pub keybindings: BTreeMap<String, String>,
    #[serde(default)]
    pub diff_defaults: BTreeMap<String, Value>,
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
fn default_subagent_surface() -> String {
    "side-panel".into()
}
fn default_true() -> bool {
    true
}
const MAX_BLOCKED_SITES: usize = 500;
const MAX_SITE_CHARS: usize = 253;

/// `null` brings the default list back. A list holds site names: no spaces, at most 253 characters,
/// at most 500 entries.
fn parse_blocked_sites(value: &Value) -> Result<Option<Vec<String>>, String> {
    if value.is_null() {
        return Ok(None);
    }
    let list = value
        .as_array()
        .ok_or_else(|| "blocked_sites must be a list of site names".to_string())?;
    if list.len() > MAX_BLOCKED_SITES {
        return Err(format!(
            "blocked_sites holds at most {MAX_BLOCKED_SITES} sites"
        ));
    }
    let mut sites = Vec::with_capacity(list.len());
    for item in list {
        let site = item
            .as_str()
            .ok_or_else(|| "blocked_sites must be a list of site names".to_string())?;
        if site.is_empty()
            || site.chars().count() > MAX_SITE_CHARS
            || site.chars().any(char::is_whitespace)
        {
            return Err("every entry of blocked_sites must be a site name without spaces".into());
        }
        sites.push(site.to_string());
    }
    Ok(Some(sites))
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
fn default_remote_permission_ceiling() -> String {
    "supervised".into()
}
fn default_mcp_allowlist() -> Vec<String> {
    mcp_target_allowlist()
}

impl Default for BrokerPreferences {
    fn default() -> Self {
        Self {
            theme: default_theme(),
            density: default_density(),
            default_harness: default_harness(),
            default_model: None,
            default_effort: None,
            default_profile: None,
            fallback_model: None,
            default_permission_mode: default_permission(),
            subagent_surface: default_subagent_surface(),
            agent_browser_access: true,
            blocked_sites: None,
            auto_show_preview: true,
            search_engine: default_search_engine(),
            open_links_behavior: default_open_links_behavior(),
            max_parallel_workers: default_max_workers(),
            remote_opt_in: false,
            remote_permission_ceiling: default_remote_permission_ceiling(),
            keybindings: BTreeMap::new(),
            diff_defaults: BTreeMap::new(),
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
        if let Some(v) = obj.get("default_profile") {
            self.default_profile = v.as_str().map(str::to_string);
        }
        if let Some(v) = obj.get("fallback_model") {
            self.fallback_model = v.as_str().map(str::to_string);
        }
        if let Some(v) = obj.get("default_permission_mode").and_then(Value::as_str) {
            if !matches!(
                v,
                "supervised" | "auto-accept-edits" | "auto" | "full-access"
            ) {
                return Err("invalid default_permission_mode".into());
            }
            self.default_permission_mode = v.into();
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
        if let Some(v) = obj.get("blocked_sites") {
            self.blocked_sites = parse_blocked_sites(v)?;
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
        if let Some(v) = obj.get("remote_opt_in").and_then(Value::as_bool) {
            self.remote_opt_in = v;
        }
        if let Some(v) = obj.get("remote_permission_ceiling").and_then(Value::as_str) {
            if crate::capabilities::permission_rank(v).is_none() {
                return Err("invalid remote_permission_ceiling".into());
            }
            self.remote_permission_ceiling = v.into();
        }
        if let Some(value) = obj.get("keybindings") {
            let kb = value
                .as_object()
                .ok_or_else(|| "keybindings must be an object".to_string())?;
            if kb.len() > 128 {
                return Err("keybindings map exceeds limit".into());
            }
            // An older version saved shortcuts for screens that are gone.
            self.keybindings
                .retain(|action, _| KEYBINDING_ACTIONS.contains(&action.as_str()));
            for (action, chord) in kb {
                if !KEYBINDING_ACTIONS.contains(&action.as_str()) {
                    return Err(format!("unknown keybinding action '{action}'"));
                }
                if chord.is_null() {
                    self.keybindings.remove(action);
                    continue;
                }
                let raw = chord.as_str().ok_or_else(|| {
                    format!("keybinding '{action}' must be a chord string or null")
                })?;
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
                        let layout = value.as_str().ok_or_else(|| {
                            "diff_defaults.layout must be unified or split".to_string()
                        })?;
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
pub const KEYBINDING_ACTIONS: [&str; 5] = [
    "commandPalette",
    "newThread",
    "openSettings",
    "toggleThreads",
    "showShortcuts",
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

const MAX_MCP_SERVERS: usize = 128;
const MAX_MCP_SPEC_BYTES: usize = 64 * 1024;
const MAX_MCP_SUMMARY_KEYS: usize = 20;

#[derive(Debug, Clone, Copy)]
struct McpTargetSpec {
    harness_id: &'static str,
    relative_path: &'static str,
    label: &'static str,
    format: &'static str,
    servers_key: &'static str,
    command_style: &'static str,
    env_field: &'static str,
    headers_field: &'static str,
    remote_url_field: &'static str,
    supports_remote: bool,
    supports_enabled_toggle: bool,
}

const MCP_TARGET_SPECS: &[McpTargetSpec] = &[
    McpTargetSpec {
        harness_id: "codex",
        relative_path: ".codex/config.toml",
        label: "Codex",
        format: "toml",
        servers_key: "mcp_servers",
        command_style: "string_args",
        env_field: "env",
        headers_field: "headers",
        remote_url_field: "url",
        supports_remote: true,
        supports_enabled_toggle: false,
    },
    McpTargetSpec {
        harness_id: "claude-code",
        relative_path: ".claude.json",
        label: "Claude Code",
        format: "json",
        servers_key: "mcpServers",
        command_style: "string_args",
        env_field: "env",
        headers_field: "headers",
        remote_url_field: "url",
        supports_remote: true,
        supports_enabled_toggle: false,
    },
    McpTargetSpec {
        harness_id: "claude-code",
        relative_path: ".claude/settings.json",
        label: "Claude Code settings",
        format: "json",
        servers_key: "mcpServers",
        command_style: "string_args",
        env_field: "env",
        headers_field: "headers",
        remote_url_field: "url",
        supports_remote: true,
        supports_enabled_toggle: false,
    },
    McpTargetSpec {
        harness_id: "antigravity",
        relative_path: ".gemini/config/mcp_config.json",
        label: "Antigravity MCP config",
        format: "json",
        servers_key: "mcpServers",
        command_style: "string_args",
        env_field: "env",
        headers_field: "headers",
        remote_url_field: "serverUrl",
        supports_remote: true,
        supports_enabled_toggle: false,
    },
    McpTargetSpec {
        harness_id: "antigravity",
        relative_path: ".gemini/antigravity-cli/settings.json",
        label: "Antigravity CLI settings",
        format: "json",
        servers_key: "mcpServers",
        command_style: "string_args",
        env_field: "env",
        headers_field: "headers",
        remote_url_field: "serverUrl",
        supports_remote: true,
        supports_enabled_toggle: false,
    },
    McpTargetSpec {
        harness_id: "antigravity",
        relative_path: ".gemini/settings.json",
        label: "Gemini and Antigravity settings",
        format: "json",
        servers_key: "mcpServers",
        command_style: "string_args",
        env_field: "env",
        headers_field: "headers",
        remote_url_field: "serverUrl",
        supports_remote: true,
        supports_enabled_toggle: false,
    },
    McpTargetSpec {
        harness_id: "opencode",
        relative_path: ".config/opencode/opencode.json",
        label: "OpenCode",
        format: "json",
        servers_key: "mcp",
        command_style: "argv_array",
        env_field: "environment",
        headers_field: "http_headers",
        remote_url_field: "url",
        supports_remote: true,
        supports_enabled_toggle: true,
    },
    McpTargetSpec {
        harness_id: "cursor",
        relative_path: ".cursor/mcp.json",
        label: "Cursor",
        format: "json",
        servers_key: "mcpServers",
        command_style: "string_args",
        env_field: "env",
        headers_field: "headers",
        remote_url_field: "url",
        supports_remote: true,
        supports_enabled_toggle: false,
    },
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct McpTargetDescriptor {
    pub harness_id: String,
    pub relative_path: String,
    pub label: String,
    pub format: String,
    pub servers_key: String,
    pub command_style: String,
    pub env_field: String,
    pub headers_field: String,
    pub remote_url_field: String,
    pub supports_remote: bool,
    pub supports_enabled_toggle: bool,
}

fn descriptor_from_spec(spec: &McpTargetSpec) -> McpTargetDescriptor {
    McpTargetDescriptor {
        harness_id: spec.harness_id.into(),
        relative_path: spec.relative_path.into(),
        label: spec.label.into(),
        format: spec.format.into(),
        servers_key: spec.servers_key.into(),
        command_style: spec.command_style.into(),
        env_field: spec.env_field.into(),
        headers_field: spec.headers_field.into(),
        remote_url_field: spec.remote_url_field.into(),
        supports_remote: spec.supports_remote,
        supports_enabled_toggle: spec.supports_enabled_toggle,
    }
}

/// Canonical MCP config targets. This registry is the only editable allowlist.
pub fn mcp_target_descriptors() -> Vec<McpTargetDescriptor> {
    MCP_TARGET_SPECS.iter().map(descriptor_from_spec).collect()
}

pub fn mcp_target_allowlist() -> Vec<String> {
    MCP_TARGET_SPECS
        .iter()
        .map(|spec| format!("{}:{}", spec.harness_id, spec.relative_path))
        .collect()
}

fn mcp_target_descriptor(harness_id: &str, relative_path: &str) -> Option<McpTargetDescriptor> {
    MCP_TARGET_SPECS
        .iter()
        .find(|spec| spec.harness_id == harness_id && spec.relative_path == relative_path)
        .map(descriptor_from_spec)
}

/// EX37: Allowlisted MCP config targets per harness. Refuses path traversal or unknown targets.
pub fn allowlisted_mcp_relative_path(
    harness_id: &str,
    relative_path: &str,
) -> Result<String, String> {
    if relative_path.is_empty()
        || relative_path.contains("..")
        || relative_path.starts_with('/')
        || relative_path.contains('\\')
        || relative_path.contains('\0')
    {
        return Err(
            "config_path_escape: MCP target path must be a relative allowlisted path".into(),
        );
    }
    if mcp_target_descriptor(harness_id, relative_path).is_some() {
        Ok(relative_path.to_string())
    } else {
        Err(format!(
            "config_path_escape: '{relative_path}' is not allowlisted for harness '{harness_id}'"
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct McpServerSummary {
    pub name: String,
    pub transport: String,
    pub enabled: bool,
    pub command: String,
    pub args: Vec<String>,
    pub url: Option<String>,
    pub url_field: Option<String>,
    pub env_keys: Vec<String>,
    pub header_keys: Vec<String>,
    pub redacted_config: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct McpDiffPreview {
    pub harness_id: String,
    pub relative_path: String,
    pub servers_key: String,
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

fn truncate_chars(value: &str, limit: usize) -> String {
    value.chars().take(limit).collect()
}

fn mcp_safe_url(raw: &str) -> Option<String> {
    let parsed = Url::parse(raw).ok()?;
    if !matches!(parsed.scheme(), "http" | "https" | "ws" | "wss") {
        return None;
    }
    let host = parsed.host_str()?;
    if host.is_empty() {
        return None;
    }
    let mut out = format!("{}://{}", parsed.scheme(), host);
    if let Some(port) = parsed.port() {
        out.push(':');
        out.push_str(&port.to_string());
    }
    out.push_str(parsed.path());
    Some(out)
}

fn is_url_field(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "url" | "serverurl" | "server_url" | "httpurl" | "http_url"
    )
}

fn is_secret_container_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "env" | "environment" | "headers" | "http_headers" | "env_http_headers"
    )
}

fn redact_mcp_text(redactor: &Redactor, raw: &str) -> String {
    let mut out = redactor.redact_text(raw);
    if let Some(safe) = mcp_safe_url(&out) {
        out = redactor.redact_text(&safe);
    }
    truncate_chars(&out, 1000)
}

fn is_secret_flag(raw: &str) -> bool {
    let lower = raw.trim_start_matches('-').to_ascii_lowercase();
    if lower.is_empty() || lower.contains(' ') {
        return false;
    }
    [
        "api_key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "credential",
        "auth",
        "signature",
        "cookie",
        "bearer",
        "header",
        "key",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn redact_mcp_args(redactor: &Redactor, args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut redact_next = false;
    for raw in args {
        if redact_next {
            out.push("[REDACTED]".into());
            redact_next = false;
            continue;
        }
        let text = redact_mcp_text(redactor, raw);
        if let Some((name, _)) = text.split_once('=') {
            if is_secret_flag(name) {
                out.push(format!("{name}=[REDACTED]"));
                continue;
            }
        }
        if is_secret_flag(&text) {
            redact_next = true;
            out.push(text);
            continue;
        }
        out.push(text);
    }
    out
}

fn redact_mcp_command_string(redactor: &Redactor, raw: &str) -> String {
    let parts: Vec<String> = raw.split_whitespace().map(str::to_string).collect();
    if parts.len() <= 1 {
        return redact_mcp_text(redactor, raw);
    }
    truncate_chars(&redact_mcp_args(redactor, &parts).join(" "), 500)
}

fn redact_secret_container(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.keys()
                .map(|key| (key.clone(), Value::String("[REDACTED]".into())))
                .collect(),
        ),
        _ => Value::String("[REDACTED]".into()),
    }
}

fn redact_mcp_value(redactor: &Redactor, value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut next = Map::new();
            for (key, item) in map {
                let lower = key.to_ascii_lowercase();
                if is_secret_container_key(key) {
                    next.insert(key.clone(), redact_secret_container(item));
                } else if is_url_field(key) {
                    let safe = item
                        .as_str()
                        .and_then(mcp_safe_url)
                        .map(|url| Value::String(redactor.redact_text(&url)))
                        .unwrap_or_else(|| Value::String("[REDACTED_URL]".into()));
                    next.insert(key.clone(), safe);
                } else if Redactor::is_secret_key_name(key) {
                    next.insert(key.clone(), Value::String("[REDACTED]".into()));
                } else if lower == "args" && item.is_array() {
                    let args: Vec<String> = item
                        .as_array()
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(|part| part.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    next.insert(
                        key.clone(),
                        serde_json::json!(redact_mcp_args(redactor, &args)),
                    );
                } else if lower == "command" && item.is_array() {
                    let args: Vec<String> = item
                        .as_array()
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(|part| part.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    next.insert(
                        key.clone(),
                        serde_json::json!(redact_mcp_args(redactor, &args)),
                    );
                } else if lower == "command" && item.is_string() {
                    next.insert(
                        key.clone(),
                        Value::String(redact_mcp_command_string(
                            redactor,
                            item.as_str().unwrap_or_default(),
                        )),
                    );
                } else {
                    next.insert(key.clone(), redact_mcp_value(redactor, item));
                }
            }
            Value::Object(next)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| redact_mcp_value(redactor, item))
                .collect(),
        ),
        Value::String(text) => Value::String(redact_mcp_text(redactor, text)),
        other => other.clone(),
    }
}

fn mcp_key_names(redactor: &Redactor, value: Option<&Value>) -> Vec<String> {
    let mut keys: Vec<String> = value
        .and_then(Value::as_object)
        .map(|map| map.keys().cloned().collect())
        .unwrap_or_default();
    keys.sort();
    keys.dedup();
    keys.into_iter()
        .take(MAX_MCP_SUMMARY_KEYS)
        .map(|key| truncate_chars(&redactor.redact_text(&key), 100))
        .collect()
}

fn find_mcp_url<'a>(
    object: &'a Map<String, Value>,
    descriptor: &McpTargetDescriptor,
) -> Option<(String, &'a str)> {
    let mut candidates = vec![
        descriptor.remote_url_field.as_str(),
        "url",
        "serverUrl",
        "server_url",
        "httpUrl",
        "http_url",
    ];
    let mut seen = BTreeSet::new();
    for candidate in candidates.drain(..) {
        if !seen.insert(candidate) {
            continue;
        }
        if let Some(raw) = object.get(candidate).and_then(Value::as_str) {
            return Some((candidate.to_string(), raw));
        }
    }
    None
}

/// Builds a secret-safe server summary for MCP discovery and editing.
pub fn inspect_mcp_server(
    name: &str,
    spec: &Value,
    descriptor: &McpTargetDescriptor,
    redactor: &Redactor,
) -> McpServerSummary {
    let empty = Map::new();
    let object = spec.as_object().unwrap_or(&empty);
    let mut command = String::new();
    let mut args = Vec::new();
    match object.get("command") {
        Some(Value::Array(items)) => {
            let values: Vec<String> = items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect();
            let clean = redact_mcp_args(redactor, &values);
            if let Some((first, rest)) = clean.split_first() {
                command = truncate_chars(first, 500);
                args = rest.iter().take(8).cloned().collect();
            }
        }
        Some(Value::String(raw)) => {
            command = redact_mcp_command_string(redactor, raw);
            if let Some(Value::Array(items)) = object.get("args") {
                let values: Vec<String> = items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_string))
                    .collect();
                let mut clean = redact_mcp_args(redactor, &values);
                clean.truncate(8);
                args = clean;
            }
        }
        _ => {}
    }
    let url_match = find_mcp_url(object, descriptor);
    let url = url_match
        .as_ref()
        .and_then(|(_, raw)| mcp_safe_url(raw))
        .map(|safe| redactor.redact_text(&safe));
    let declared_type = object
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let transport = if declared_type.eq_ignore_ascii_case("remote") || url.is_some() {
        "http"
    } else if !command.is_empty() {
        "stdio"
    } else {
        "unknown"
    };
    let enabled = object
        .get("enabled")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| {
            !object
                .get("disabled")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        });
    let env_keys = mcp_key_names(
        redactor,
        object
            .get(&descriptor.env_field)
            .or_else(|| object.get("env"))
            .or_else(|| object.get("environment")),
    );
    let header_keys = mcp_key_names(
        redactor,
        object
            .get(&descriptor.headers_field)
            .or_else(|| object.get("headers"))
            .or_else(|| object.get("http_headers")),
    );
    McpServerSummary {
        name: truncate_chars(&redactor.redact_text(name), 128),
        transport: transport.into(),
        enabled,
        command,
        args,
        url,
        url_field: url_match.map(|(field, _)| field),
        env_keys,
        header_keys,
        redacted_config: redact_mcp_value(redactor, spec),
    }
}

/// Reads only the allowlisted server container and returns secret-safe summaries.
pub fn inspect_mcp_document(
    harness_id: &str,
    relative_path: &str,
    document: &Value,
    redactor: &Redactor,
) -> Result<(McpTargetDescriptor, Vec<McpServerSummary>), String> {
    allowlisted_mcp_relative_path(harness_id, relative_path)?;
    let descriptor = mcp_target_descriptor(harness_id, relative_path)
        .ok_or_else(|| "config_path_escape: unknown MCP target".to_string())?;
    let root = document.as_object().ok_or_else(|| {
        "unsupported_mcp_structure: MCP config root must be an object".to_string()
    })?;
    let servers = match root.get(&descriptor.servers_key) {
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            return Err(format!(
                "unsupported_mcp_structure: '{}' must be an object",
                descriptor.servers_key
            ))
        }
        None => Map::new(),
    };
    let mut names: Vec<String> = servers.keys().cloned().collect();
    names.sort();
    names.truncate(MAX_MCP_SERVERS);
    let summaries = names
        .iter()
        .filter_map(|name| {
            servers
                .get(name)
                .map(|spec| inspect_mcp_server(name, spec, &descriptor, redactor))
        })
        .collect();
    Ok((descriptor, summaries))
}

fn validate_mcp_server_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name != name.trim()
        || name.chars().count() > 128
        || name.chars().any(char::is_control)
    {
        return Err("invalid_mcp_server_name: server name must be 1 to 128 trimmed characters without control characters".into());
    }
    Ok(())
}

fn validate_scalar_map(value: &Value, field: &str) -> Result<(), String> {
    let map = value
        .as_object()
        .ok_or_else(|| format!("invalid_mcp_server_spec: '{field}' must be an object"))?;
    if map.len() > 128 {
        return Err(format!(
            "invalid_mcp_server_spec: '{field}' exceeds 128 entries"
        ));
    }
    for (key, item) in map {
        if key.is_empty() || key.chars().count() > 128 || key.chars().any(char::is_control) {
            return Err(format!(
                "invalid_mcp_server_spec: '{field}' contains an invalid key"
            ));
        }
        if !(item.is_string() || item.is_number() || item.is_boolean()) {
            return Err(format!(
                "invalid_mcp_server_spec: '{field}.{key}' must be a string, number, or boolean"
            ));
        }
    }
    Ok(())
}

fn validate_mcp_spec_fields(
    object: &Map<String, Value>,
    require_endpoint: bool,
) -> Result<(), String> {
    let size = canonical_json(&Value::Object(object.clone())).len();
    if size > MAX_MCP_SPEC_BYTES {
        return Err("invalid_mcp_server_spec: spec exceeds 64 KiB".into());
    }
    if require_endpoint {
        let has_command = match object.get("command") {
            Some(Value::String(command)) => !command.trim().is_empty(),
            Some(Value::Array(parts)) => {
                !parts.is_empty() && parts.iter().all(|part| part.as_str().is_some())
            }
            _ => false,
        };
        let has_url = object.iter().any(|(key, value)| {
            is_url_field(key) && value.as_str().and_then(mcp_safe_url).is_some()
        });
        if !has_command && !has_url {
            return Err("invalid_mcp_server_spec: command or url is required".into());
        }
    }
    for (key, value) in object {
        let lower = key.to_ascii_lowercase();
        match lower.as_str() {
            "command" => {
                match value {
                    Value::String(command) if command.trim().is_empty() => {
                        return Err("invalid_mcp_server_spec: command cannot be empty".into())
                    }
                    Value::String(_) => {}
                    Value::Array(parts) => {
                        if parts.is_empty()
                            || parts.iter().any(|part| {
                                part.as_str().map(str::trim).unwrap_or_default().is_empty()
                            })
                        {
                            return Err("invalid_mcp_server_spec: command array must contain non-empty strings".into());
                        }
                    }
                    _ => {
                        return Err(
                            "invalid_mcp_server_spec: command must be a string or string array"
                                .into(),
                        )
                    }
                }
            }
            "args" => {
                let parts = value
                    .as_array()
                    .ok_or_else(|| "invalid_mcp_server_spec: args must be an array".to_string())?;
                if parts.len() > 64 || parts.iter().any(|part| part.as_str().is_none()) {
                    return Err(
                        "invalid_mcp_server_spec: args must contain at most 64 strings".into(),
                    );
                }
            }
            "env" | "environment" | "headers" | "http_headers" | "env_http_headers" => {
                validate_scalar_map(value, key)?;
            }
            "enabled" | "disabled" => {
                if !value.is_boolean() {
                    return Err(format!(
                        "invalid_mcp_server_spec: '{key}' must be a boolean"
                    ));
                }
            }
            "type" => {
                if value.as_str().map(str::trim).unwrap_or_default().is_empty() {
                    return Err("invalid_mcp_server_spec: type must be a non-empty string".into());
                }
            }
            _ if is_url_field(key) && value.as_str().and_then(mcp_safe_url).is_none() => {
                return Err("invalid_mcp_server_spec: url must be http, https, ws, or wss".into());
            }
            _ => {}
        }
    }
    Ok(())
}

fn redacted_server_snapshot(
    redactor: &Redactor,
    servers_key: &str,
    servers: &Map<String, Value>,
    preserved_unknown_keys: &[String],
) -> Value {
    serde_json::json!({
        "servers_key": servers_key,
        "servers": redact_mcp_value(redactor, &Value::Object(servers.clone())),
        "preserved_unknown_keys": preserved_unknown_keys,
    })
}

fn sorted_unique(mut values: Vec<String>) -> Vec<String> {
    values.sort();
    values.dedup();
    values
}

/// Computes an EX37 MCP config diff that preserves unknown keys and returns only
/// redacted MCP server containers plus preserved key names.
pub fn compute_mcp_json_diff(
    harness_id: &str,
    relative_path: &str,
    existing_doc: &Value,
    server_updates: &Map<String, Value>,
    remove_servers: &[String],
    redactor: &Redactor,
) -> Result<(McpDiffPreview, Value), String> {
    compute_mcp_json_diff_with_patches(
        harness_id,
        relative_path,
        existing_doc,
        server_updates,
        &Map::new(),
        remove_servers,
        redactor,
    )
}

/// Computes an EX37 diff with shallow server patches. Unspecified fields such as
/// hidden env and headers remain untouched in the merged config.
pub fn compute_mcp_json_diff_with_patches(
    harness_id: &str,
    relative_path: &str,
    existing_doc: &Value,
    server_updates: &Map<String, Value>,
    server_patches: &Map<String, Value>,
    remove_servers: &[String],
    redactor: &Redactor,
) -> Result<(McpDiffPreview, Value), String> {
    allowlisted_mcp_relative_path(harness_id, relative_path)?;
    let descriptor = mcp_target_descriptor(harness_id, relative_path)
        .ok_or_else(|| "config_path_escape: unknown MCP target".to_string())?;
    let base_obj = existing_doc.as_object().cloned().ok_or_else(|| {
        "unsupported_mcp_structure: MCP config root must be an object".to_string()
    })?;
    let base_sha256 = sha256_hex(canonical_json(&Value::Object(base_obj.clone())).as_bytes());
    let preserved_unknown_keys = sorted_unique(
        base_obj
            .keys()
            .filter(|key| key.as_str() != descriptor.servers_key.as_str())
            .cloned()
            .collect(),
    );
    let original_servers = match base_obj.get(&descriptor.servers_key) {
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            return Err(format!(
                "unsupported_mcp_structure: '{}' must be an object",
                descriptor.servers_key
            ))
        }
        None => Map::new(),
    };
    let mut next_servers = original_servers.clone();

    let mut remove_names = BTreeSet::new();
    for name in remove_servers {
        validate_mcp_server_name(name)?;
        remove_names.insert(name.clone());
    }
    for name in server_updates.keys().chain(server_patches.keys()) {
        if remove_names.contains(name) {
            return Err(format!(
                "conflicting_mcp_server_operations: server '{name}' cannot be removed and changed together"
            ));
        }
    }

    let mut added_servers = Vec::new();
    let mut updated_servers = Vec::new();
    let mut removed_servers = Vec::new();

    for name in &remove_names {
        if next_servers.remove(name).is_some() {
            removed_servers.push(name.clone());
        }
    }

    for (name, patch_value) in server_patches {
        validate_mcp_server_name(name)?;
        let patch = patch_value.as_object().ok_or_else(|| {
            format!("invalid_mcp_server_spec: patch for '{name}' must be an object")
        })?;
        let previous = next_servers
            .get(name)
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| format!("missing_mcp_server: server '{name}' does not exist"))?;
        if patch.is_empty() {
            continue;
        }
        let mut merged = previous.clone();
        for (field, value) in patch {
            if field.is_empty()
                || field.chars().count() > 128
                || field.chars().any(char::is_control)
            {
                return Err(format!(
                    "invalid_mcp_server_spec: invalid field name for '{name}'"
                ));
            }
            if value.is_null() {
                merged.remove(field);
            } else {
                merged.insert(field.clone(), value.clone());
            }
        }
        validate_mcp_spec_fields(&merged, true)?;
        let merged_value = Value::Object(merged);
        if Value::Object(previous) != merged_value {
            updated_servers.push(name.clone());
        }
        next_servers.insert(name.clone(), merged_value);
    }

    for (name, spec) in server_updates {
        validate_mcp_server_name(name)?;
        let object = spec.as_object().ok_or_else(|| {
            format!("invalid_mcp_server_spec: server '{name}' spec must be an object")
        })?;
        validate_mcp_spec_fields(object, true)?;
        if let Some(previous) = next_servers.get(name) {
            if previous != spec {
                updated_servers.push(name.clone());
            }
        } else {
            added_servers.push(name.clone());
        }
        next_servers.insert(name.clone(), spec.clone());
    }

    if next_servers.len() > MAX_MCP_SERVERS {
        return Err(format!(
            "invalid_mcp_server_spec: config exceeds {MAX_MCP_SERVERS} servers"
        ));
    }

    let mut after_obj = base_obj.clone();
    if !next_servers.is_empty() || base_obj.contains_key(&descriptor.servers_key) {
        after_obj.insert(
            descriptor.servers_key.clone(),
            Value::Object(next_servers.clone()),
        );
    }
    let after_val = Value::Object(after_obj);
    let next_sha256 = sha256_hex(canonical_json(&after_val).as_bytes());
    let preview = McpDiffPreview {
        harness_id: harness_id.into(),
        relative_path: relative_path.into(),
        servers_key: descriptor.servers_key.clone(),
        base_sha256: base_sha256.clone(),
        next_sha256: next_sha256.clone(),
        added_servers: sorted_unique(added_servers),
        updated_servers: sorted_unique(updated_servers),
        removed_servers: sorted_unique(removed_servers),
        preserved_unknown_keys: preserved_unknown_keys.clone(),
        redacted_before: redacted_server_snapshot(
            redactor,
            &descriptor.servers_key,
            &original_servers,
            &preserved_unknown_keys,
        ),
        redacted_after: redacted_server_snapshot(
            redactor,
            &descriptor.servers_key,
            &next_servers,
            &preserved_unknown_keys,
        ),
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
    fn blocked_sites_start_unsaved_so_the_page_uses_its_default_list() {
        let prefs = BrokerPreferences::default();
        assert_eq!(prefs.blocked_sites, None);
        let saved = serde_json::to_value(&prefs).unwrap();
        assert!(saved["blocked_sites"].is_null(), "{saved}");
    }

    #[test]
    fn a_saved_list_of_blocked_sites_is_kept_even_when_it_is_empty() {
        let mut prefs = BrokerPreferences::default();
        prefs
            .apply_patch(&serde_json::json!({"blocked_sites": ["bank.example", "pay.example"]}))
            .unwrap();
        assert_eq!(
            prefs.blocked_sites,
            Some(vec!["bank.example".to_string(), "pay.example".to_string()])
        );
        prefs
            .apply_patch(&serde_json::json!({"blocked_sites": []}))
            .unwrap();
        assert_eq!(prefs.blocked_sites, Some(Vec::new()));
        prefs
            .apply_patch(&serde_json::json!({"blocked_sites": null}))
            .unwrap();
        assert_eq!(
            prefs.blocked_sites, None,
            "null brings the default list back"
        );
    }

    #[test]
    fn a_list_of_blocked_sites_that_is_not_a_list_of_site_names_is_refused() {
        let mut prefs = BrokerPreferences::default();
        for bad in [
            serde_json::json!({"blocked_sites": "paypal.com"}),
            serde_json::json!({"blocked_sites": [1, 2]}),
            serde_json::json!({"blocked_sites": [""]}),
            serde_json::json!({"blocked_sites": ["two words.com"]}),
            serde_json::json!({"blocked_sites": ["a".repeat(254)]}),
            serde_json::json!({"blocked_sites": (0..501).map(|i| format!("s{i}.example")).collect::<Vec<_>>()}),
        ] {
            assert!(prefs.apply_patch(&bad).is_err(), "{bad}");
        }
        assert_eq!(prefs.blocked_sites, None, "a refused patch changes nothing");
    }

    #[test]
    fn an_old_settings_file_without_blocked_sites_loads_as_unsaved() {
        let prefs: BrokerPreferences =
            serde_json::from_value(serde_json::json!({"theme": "dark"})).unwrap();
        assert_eq!(prefs.blocked_sites, None);
    }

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
        let (preview, merged) =
            compute_mcp_json_diff("claude-code", ".claude.json", &existing, &updates, &[], &r)
                .unwrap();
        assert_eq!(preview.preserved_unknown_keys, vec!["customUnknownKey"]);
        assert_eq!(merged["customUnknownKey"]["keep"], Value::Bool(true));
        let preview_json = serde_json::to_string(&preview).unwrap();
        assert!(!preview_json.contains("sk-supersecret1234567890"));
        assert!(!preview_json.contains("ghp_123456789012345678901234"));
        assert!(allowlisted_mcp_relative_path("claude-code", "../.ssh/id_rsa").is_err());
    }

    #[test]
    fn mcp_registry_matches_canonical_harness_paths_and_refuses_escape() {
        let targets = mcp_target_descriptors();
        let antigravity = targets
            .iter()
            .find(|target| target.relative_path == ".gemini/config/mcp_config.json")
            .expect("antigravity target");
        assert_eq!(antigravity.harness_id, "antigravity");
        assert_eq!(antigravity.remote_url_field, "serverUrl");
        let opencode = targets
            .iter()
            .find(|target| target.relative_path == ".config/opencode/opencode.json")
            .expect("opencode target");
        assert_eq!(opencode.servers_key, "mcp");
        assert_eq!(opencode.command_style, "argv_array");
        assert_eq!(opencode.env_field, "environment");
        assert!(opencode.supports_enabled_toggle);
        assert!(allowlisted_mcp_relative_path("claude-code", "../.ssh/id_rsa").is_err());
        assert!(allowlisted_mcp_relative_path("unknown", ".claude.json").is_err());
        assert!(allowlisted_mcp_relative_path(
            "antigravity",
            ".gemini/antigravity/mcp_config.json"
        )
        .is_err());
    }

    #[test]
    fn mcp_inspect_redacts_env_args_and_urls_across_formats() {
        let mut redactor = Redactor::new();
        redactor.add_secret("opaque-secret-value");
        let opencode = mcp_target_descriptor("opencode", ".config/opencode/opencode.json").unwrap();
        let summary = inspect_mcp_server(
            "local",
            &serde_json::json!({
                "type": "local",
                "command": ["npx", "--api-key", "opaque-secret-value", "--token=sk-inline-1234567890abcdef"],
                "environment": {"API_KEY": "opaque-secret-value", "OPAQUE": "plain-value"},
                "enabled": false
            }),
            &opencode,
            &redactor,
        );
        assert_eq!(summary.transport, "stdio");
        assert!(!summary.enabled);
        assert_eq!(summary.command, "npx");
        assert_eq!(summary.env_keys, vec!["API_KEY", "OPAQUE"]);
        let summary_json = serde_json::to_string(&summary).unwrap();
        assert!(!summary_json.contains("opaque-secret-value"));
        assert!(!summary_json.contains("sk-inline-1234567890abcdef"));
        assert!(!summary_json.contains("plain-value"));

        let antigravity =
            mcp_target_descriptor("antigravity", ".gemini/config/mcp_config.json").unwrap();
        let remote = inspect_mcp_server(
            "remote",
            &serde_json::json!({
                "serverUrl": "https://user:pass@example.com/mcp?api_key=opaque-secret-value#fragment",
                "headers": {"Authorization": "Bearer opaque-secret-value"}
            }),
            &antigravity,
            &redactor,
        );
        assert_eq!(remote.transport, "http");
        assert_eq!(remote.url.as_deref(), Some("https://example.com/mcp"));
        assert_eq!(remote.url_field.as_deref(), Some("serverUrl"));
        assert_eq!(remote.header_keys, vec!["Authorization"]);
        let remote_json = serde_json::to_string(&remote).unwrap();
        assert!(!remote_json.contains("user:pass"));
        assert!(!remote_json.contains("api_key"));
        assert!(!remote_json.contains("opaque-secret-value"));
    }

    #[test]
    fn mcp_diff_patch_preserves_hidden_env_and_unknown_keys() {
        let mut redactor = Redactor::new();
        redactor.add_secret("sk-supersecret1234567890");
        let existing = serde_json::json!({
            "customUnknownKey": {"keep": true},
            "privateUserID": "private-user-value",
            "mcpServers": {
                "existing": {
                    "command": "node",
                    "args": ["old.js"],
                    "env": {"API_KEY": "sk-supersecret1234567890"}
                }
            }
        });
        let mut patches = Map::new();
        patches.insert(
            "existing".into(),
            serde_json::json!({"command": "node-v2", "args": ["new.js"]}),
        );
        let (preview, merged) = compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &Map::new(),
            &patches,
            &[],
            &redactor,
        )
        .unwrap();
        assert_eq!(preview.updated_servers, vec!["existing"]);
        assert_eq!(
            preview.preserved_unknown_keys,
            vec!["customUnknownKey", "privateUserID"]
        );
        assert_eq!(merged["mcpServers"]["existing"]["command"], "node-v2");
        assert_eq!(
            merged["mcpServers"]["existing"]["env"]["API_KEY"],
            "sk-supersecret1234567890"
        );
        assert_eq!(merged["customUnknownKey"]["keep"], Value::Bool(true));
        assert_eq!(merged["privateUserID"], "private-user-value");
        assert_eq!(
            preview.redacted_after["servers"]["existing"]["env"]["API_KEY"],
            Value::String("[REDACTED]".into())
        );
        let preview_json = serde_json::to_string(&preview).unwrap();
        assert!(!preview_json.contains("sk-supersecret1234567890"));
        assert!(!preview_json.contains("private-user-value"));
    }

    #[test]
    fn mcp_diff_remove_guards_conflict_and_apply_binding() {
        let redactor = Redactor::new();
        let existing = serde_json::json!({
            "mcpServers": {
                "a": {"command": "node"},
                "b": {"command": "python"}
            }
        });
        let (removed, merged) = compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &Map::new(),
            &Map::new(),
            &["a".to_string()],
            &redactor,
        )
        .unwrap();
        assert_eq!(removed.removed_servers, vec!["a"]);
        assert_eq!(removed.added_servers, Vec::<String>::new());
        assert!(merged["mcpServers"].get("a").is_none());
        assert!(merged["mcpServers"].get("b").is_some());

        let (unchanged, _) = compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &Map::new(),
            &Map::new(),
            &["missing".to_string()],
            &redactor,
        )
        .unwrap();
        assert!(!unchanged.changed);

        let mut updates = Map::new();
        updates.insert("a".into(), serde_json::json!({"command": "node"}));
        assert!(compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &updates,
            &Map::new(),
            &["a".to_string()],
            &redactor,
        )
        .unwrap_err()
        .contains("conflicting_mcp_server_operations"));

        let mut missing_patch = Map::new();
        missing_patch.insert("missing".into(), serde_json::json!({"command": "node"}));
        assert!(compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &Map::new(),
            &missing_patch,
            &[],
            &redactor,
        )
        .unwrap_err()
        .contains("missing_mcp_server"));

        assert!(verify_mcp_apply(false, "a", "a", "b", "b")
            .unwrap_err()
            .starts_with("apply_without_consent"));
        assert!(verify_mcp_apply(true, "a", "x", "b", "b")
            .unwrap_err()
            .starts_with("conflict"));
        assert!(verify_mcp_apply(true, "a", "a", "b", "x")
            .unwrap_err()
            .starts_with("write_without_diff"));
        assert!(verify_mcp_apply(true, "a", "a", "b", "b").is_ok());
    }

    #[test]
    fn mcp_diff_validation_rejects_malformed_specs() {
        let redactor = Redactor::new();
        let existing = serde_json::json!({"mcpServers": {}});
        let mut updates = Map::new();
        updates.insert("bad".into(), serde_json::json!("not-an-object"));
        assert!(compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &updates,
            &Map::new(),
            &[],
            &redactor,
        )
        .is_err());

        let mut bad_url = Map::new();
        bad_url.insert(
            "bad".into(),
            serde_json::json!({"url": "file:///etc/passwd"}),
        );
        assert!(compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &bad_url,
            &Map::new(),
            &[],
            &redactor,
        )
        .is_err());

        let mut bad_env = Map::new();
        bad_env.insert(
            "bad".into(),
            serde_json::json!({"command": "node", "env": {"API_KEY": {"nested": true}}}),
        );
        assert!(compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &bad_env,
            &Map::new(),
            &[],
            &redactor,
        )
        .is_err());

        let mut bad_name = Map::new();
        bad_name.insert("bad\nname".into(), serde_json::json!({"command": "node"}));
        assert!(compute_mcp_json_diff_with_patches(
            "claude-code",
            ".claude.json",
            &existing,
            &bad_name,
            &Map::new(),
            &[],
            &redactor,
        )
        .is_err());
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
        assert!(!prefs.keybindings.contains_key("newThread"));
        assert!(prefs.keybindings.contains_key("commandPalette"));

        // Every action of the extension is accepted, so changing a shortcut never fails.
        for action in KEYBINDING_ACTIONS {
            prefs
                .apply_patch(&serde_json::json!({"keybindings": {action: "Mod+Shift+U"}}))
                .unwrap();
        }
        for refused in [
            serde_json::json!({"keybindings": {"openBoards": "Mod+G"}}),
            serde_json::json!({"keybindings": {"toggleTerminal": "Mod+J"}}),
            serde_json::json!({"keybindings": {"newThread": "Mod+Mod"}}),
            serde_json::json!({"keybindings": {"newThread": "Mod+Ctrl+P"}}),
            serde_json::json!({"keybindings": {"newThread": "Escape"}}),
            serde_json::json!({"keybindings": {"newThread": 42}}),
            serde_json::json!({"open_links_behavior": "popup"}),
            serde_json::json!({"diff_defaults": []}),
        ] {
            assert!(prefs.apply_patch(&refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn settings_patch_forgets_shortcuts_of_removed_actions() {
        let mut prefs = BrokerPreferences::default();
        prefs
            .keybindings
            .insert("openBoards".into(), "Alt+G".into());
        prefs
            .keybindings
            .insert("toggleTerminal".into(), "Mod+J".into());
        prefs.keybindings.insert("newThread".into(), "Mod+U".into());
        prefs
            .apply_patch(&serde_json::json!({"keybindings": {"openSettings": "Mod+Shift+S"}}))
            .unwrap();
        assert_eq!(
            prefs.keybindings.keys().collect::<Vec<_>>(),
            ["newThread", "openSettings"]
        );
    }

    #[test]
    fn keybinding_chord_normalization_matches_ui_rules() {
        assert_eq!(normalize_keybinding_chord("mod+,").unwrap(), "Mod+,");
        assert_eq!(
            normalize_keybinding_chord("Alt+Shift+f5").unwrap(),
            "Alt+Shift+F5"
        );
        assert_eq!(normalize_keybinding_chord("space").unwrap(), "Space");
        assert_eq!(
            normalize_keybinding_chord("option+enter").unwrap(),
            "Alt+Enter"
        );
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
        assert_eq!(
            prefs.diff_defaults.get("layout"),
            Some(&serde_json::json!("split"))
        );
        assert_eq!(
            prefs.diff_defaults.get("word_wrap"),
            Some(&serde_json::json!(false))
        );
        assert!(prefs
            .apply_patch(&serde_json::json!({"diff_defaults": {"layout": "grid"}}))
            .is_err());
        assert!(prefs
            .apply_patch(&serde_json::json!({"diff_defaults": {"unknown": true}}))
            .is_err());
        assert!(prefs
            .apply_patch(&serde_json::json!({"diff_defaults": {"word_wrap": "yes"}}))
            .is_err());
    }

    #[test]
    fn settings_patch_persists_new_thread_defaults_and_fallback_model() {
        let mut prefs = BrokerPreferences::default();
        assert_eq!(prefs.default_profile, None);
        assert_eq!(prefs.fallback_model, None);
        prefs
            .apply_patch(&serde_json::json!({
                "default_harness": "codex",
                "default_profile": "litellm-team",
                "default_model": "team/example-large",
                "default_effort": "max",
                "fallback_model": "gpt-5.6-luna"
            }))
            .unwrap();
        assert_eq!(prefs.default_harness, "codex");
        assert_eq!(prefs.default_profile.as_deref(), Some("litellm-team"));
        assert_eq!(prefs.default_model.as_deref(), Some("team/example-large"));
        assert_eq!(prefs.default_effort.as_deref(), Some("max"));
        assert_eq!(prefs.fallback_model.as_deref(), Some("gpt-5.6-luna"));
        let serialized = serde_json::to_value(&prefs).unwrap();
        assert_eq!(
            serialized["default_profile"],
            serde_json::json!("litellm-team")
        );
        assert_eq!(
            serialized["fallback_model"],
            serde_json::json!("gpt-5.6-luna")
        );

        prefs
            .apply_patch(&serde_json::json!({
                "default_profile": null,
                "default_model": null,
                "default_effort": null,
                "fallback_model": null
            }))
            .unwrap();
        assert_eq!(prefs.default_profile, None);
        assert_eq!(prefs.default_model, None);
        assert_eq!(prefs.default_effort, None);
        assert_eq!(prefs.fallback_model, None);
    }
}
