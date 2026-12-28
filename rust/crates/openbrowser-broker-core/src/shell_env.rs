//! Cross-platform user shell and OS configuration environment loader.
//!
//! Parses macOS (`~/.zshenv`, `~/.zprofile`, `~/.profile`, `~/.bash_profile`, `~/.bashrc`, `~/.zshrc`),
//! Linux (`/etc/environment`, `~/.config/environment.d/*.conf`, bash/zsh/fish configs),
//! and Windows (Registry HKLM/HKCU Environment, PowerShell 5.1/7+ profiles, AppData/.openbrowser `.env`,
//! and Git Bash dotfiles). Classifies and redacts secret values automatically.

use crate::redaction::Redactor;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MAX_CONFIG_FILE_BYTES: u64 = 512 * 1024;
const MAX_SOURCE_DEPTH: usize = 3;

pub const PROVIDER_ENV_VARS: &[(&str, &[&str])] = &[
    ("openai", &["OPENAI_API_KEY"]),
    ("anthropic", &["ANTHROPIC_API_KEY"]),
    ("google", &["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
    ("openrouter", &["OPENROUTER_API_KEY"]),
    ("azure", &["AZURE_OPENAI_API_KEY"]),
];

const TOOL_CONFIG_PREFIXES: &[&str] = &[
    "CODEX_",
    "CLAUDE_",
    "CURSOR_",
    "OPENCODE_",
    "OPENBROWSER_",
    "HOMEBREW_",
    "NVM_",
    "FNM_",
    "VOLTA_",
    "CARGO_",
    "RUSTUP_",
    "PYENV_",
    "UV_",
    "CONDA_",
    "VIRTUAL_ENV",
    "GOPATH",
    "GOROOT",
    "NODE_",
    "NPM_",
    "PNPM_",
    "BUN_",
    "XDG_",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "SSL_CERT_",
    "REQUESTS_CA_BUNDLE",
    "AWS_PROFILE",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "GOOGLE_CLOUD_",
    "ANTHROPIC_BASE_URL",
    "OPENAI_BASE_URL",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT",
];

const SECRET_VALUE_PREFIXES: &[&str] = &[
    "sk-",
    "sk-ant-",
    "AIza",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "xapp-",
    "AKIA",
    "ASIA",
    "eyJ",
];

fn secret_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|_)(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_?KEY|ACCESS_?KEY|AUTH_?KEY|CLIENT_?SECRET|CREDENTIAL|BEARER|COOKIE|SIGNING_?KEY|SESSION_?SECRET)(?:$|_)")
            .unwrap()
    })
}

fn non_secret_suffix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)_(?:BACKEND|MODE|PATH|DIR|FILE|ENABLED|DISABLED|URL|HOST|PORT|TYPE|FORMAT|STRATEGY|STORE|PROVIDER|COUNT|LIMIT|TIMEOUT)$")
            .unwrap()
    })
}

fn posix_assign_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*(?:(?:export|typeset\s+-[a-zA-Z]*x[a-zA-Z]*|declare\s+-[a-zA-Z]*x[a-zA-Z]*)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
            .unwrap()
    })
}

fn posix_unset_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*unset\s+([A-Za-z_][A-Za-z0-9_\s]*)$").unwrap())
}

fn posix_source_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*(?:source|\.)\s+(.+?)\s*$").unwrap())
}

fn zsh_path_array_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*path\s*(\+?=)\s*\(([^)]*)\)\s*$").unwrap())
}

fn fish_set_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*set\s+(?:-[a-zA-Z]+\s+)*([A-Za-z_][A-Za-z0-9_]*)\s+(.+?)\s*$").unwrap()
    })
}

fn fish_add_path_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*fish_add_path\s+(?:-[a-zA-Z]+\s+)*(.+?)\s*$").unwrap())
}

fn ps_env_assign_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^\s*\$env:([A-Za-z_][A-Za-z0-9_]*)\s*(\+?=)\s*(.+?)\s*$").unwrap()
    })
}

fn ps_set_env_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?i)^\s*\[(?:System\.)?Environment\]::SetEnvironmentVariable\(\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*,\s*['"]([^'"]*)['"](?:\s*,.*)?\)\s*$"#)
            .unwrap()
    })
}

fn var_expansion_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")
            .unwrap()
    })
}

fn win_var_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"%([A-Za-z_][A-Za-z0-9_]*)%").unwrap())
}

fn ps_inline_var_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\$env:([A-Za-z_][A-Za-z0-9_]*)").unwrap())
}

pub fn normalize_platform(raw: Option<&str>) -> String {
    let val = raw.unwrap_or(std::env::consts::OS).to_ascii_lowercase();
    if val.starts_with("darwin") || val == "macos" {
        "darwin".into()
    } else if val.starts_with("win") || val == "nt" {
        "windows".into()
    } else {
        "linux".into()
    }
}

pub fn is_secret_var(key: &str, value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.len() >= 12 && SECRET_VALUE_PREFIXES.iter().any(|p| trimmed.starts_with(p)) {
        return true;
    }
    if non_secret_suffix_re().is_match(key) {
        return false;
    }
    secret_name_re().is_match(key)
}

pub fn classify_var(key: &str, value: &str) -> &'static str {
    let upper = key.to_ascii_uppercase();
    if upper == "PATH" {
        return "path";
    }
    for (_, keys) in PROVIDER_ENV_VARS {
        if keys.contains(&key) {
            return "provider_credential";
        }
    }
    if is_secret_var(key, value) {
        return "secret";
    }
    if TOOL_CONFIG_PREFIXES
        .iter()
        .any(|p| upper.starts_with(&p.to_ascii_uppercase()))
    {
        return "tool_config";
    }
    "custom"
}

fn strip_inline_comment(raw: &str) -> String {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let chars: Vec<char> = raw.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && !in_single {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if ch == '#' && !in_single && !in_double && (idx == 0 || chars[idx - 1].is_whitespace()) {
            return chars[..idx]
                .iter()
                .collect::<String>()
                .trim_end()
                .to_string();
        }
    }
    raw.trim().to_string()
}

fn lookup_var(
    name: &str,
    env: &BTreeMap<String, String>,
    home: &Path,
    windows: bool,
) -> Option<String> {
    if name == "HOME" {
        return Some(
            env.get("HOME")
                .cloned()
                .unwrap_or_else(|| home.to_string_lossy().to_string()),
        );
    }
    if name == "USERPROFILE" {
        return Some(
            env.get("USERPROFILE")
                .cloned()
                .unwrap_or_else(|| home.to_string_lossy().to_string()),
        );
    }
    if let Some(v) = env.get(name) {
        return Some(v.clone());
    }
    if windows {
        let lower = name.to_ascii_lowercase();
        for (k, v) in env {
            if k.to_ascii_lowercase() == lower {
                return Some(v.clone());
            }
        }
    }
    None
}

fn expand_vars(text: &str, env: &BTreeMap<String, String>, home: &Path, windows: bool) -> String {
    let mut expanded = var_expansion_re()
        .replace_all(text, |caps: &regex::Captures| {
            if let Some(name) = caps.get(1) {
                let default = caps.get(2).map(|m| m.as_str()).unwrap_or("");
                let val = lookup_var(name.as_str(), env, home, windows).unwrap_or_default();
                if val.is_empty() {
                    default.to_string()
                } else {
                    val
                }
            } else if let Some(name) = caps.get(3) {
                lookup_var(name.as_str(), env, home, windows).unwrap_or_default()
            } else {
                String::new()
            }
        })
        .into_owned();

    if windows {
        expanded = ps_inline_var_re()
            .replace_all(&expanded, |caps: &regex::Captures| {
                lookup_var(&caps[1], env, home, true).unwrap_or_default()
            })
            .into_owned();
        expanded = win_var_re()
            .replace_all(&expanded, |caps: &regex::Captures| {
                lookup_var(&caps[1], env, home, true).unwrap_or_else(|| caps[0].to_string())
            })
            .into_owned();
    }

    if expanded == "~" {
        expanded = home.to_string_lossy().to_string();
    } else if expanded.starts_with("~/") || (windows && expanded.starts_with("~\\")) {
        expanded = format!("{}{}", home.to_string_lossy(), &expanded[1..]);
    }
    expanded
}

fn unquote_value(
    raw: &str,
    env: &BTreeMap<String, String>,
    home: &Path,
    windows: bool,
) -> Option<String> {
    let cleaned = strip_inline_comment(raw)
        .trim_end_matches(';')
        .trim()
        .to_string();
    if cleaned.is_empty() {
        return Some(String::new());
    }
    if cleaned.len() >= 2 && cleaned.starts_with('\'') && cleaned.ends_with('\'') {
        return Some(cleaned[1..cleaned.len() - 1].to_string());
    }
    if cleaned.len() >= 2 && cleaned.starts_with('"') && cleaned.ends_with('"') {
        let inner = &cleaned[1..cleaned.len() - 1];
        if inner.contains("$(") || inner.contains('`') {
            return None;
        }
        let unescaped = inner
            .replace("\\\"", "\"")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\");
        return Some(expand_vars(&unescaped, env, home, windows));
    }
    if cleaned.contains("$(") || cleaned.contains('`') {
        return None;
    }
    Some(expand_vars(&cleaned, env, home, windows))
}

fn dedupe_path(path_value: &str, sep: char) -> String {
    let mut seen = BTreeSet::new();
    let mut parts = Vec::new();
    for item in path_value.split(sep) {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = if sep == ';' {
            trimmed.to_ascii_lowercase()
        } else {
            trimmed.to_string()
        };
        if seen.insert(key) {
            parts.push(trimmed.to_string());
        }
    }
    parts.join(&sep.to_string())
}

fn display_source(path: &Path, home: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(home) {
        return format!("~/{}", rel.to_string_lossy().replace('\\', "/"));
    }
    path.to_string_lossy().to_string()
}

fn read_bounded_lines(path: &Path) -> Option<Vec<String>> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_CONFIG_FILE_BYTES {
        return None;
    }
    let text = fs::read_to_string(path).ok()?;
    Some(text.lines().map(str::to_string).collect())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShellEnvSnapshot {
    pub platform: String,
    pub shell: String,
    pub home: PathBuf,
    pub env: BTreeMap<String, String>,
    pub user_vars: BTreeMap<String, String>,
    pub sources: BTreeMap<String, String>,
    pub sources_loaded: Vec<String>,
    pub probed_shell: bool,
}

impl ShellEnvSnapshot {
    pub fn path_sep(&self) -> char {
        if self.platform == "windows" {
            ';'
        } else {
            ':'
        }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        if let Some(v) = self.env.get(key) {
            return Some(v.as_str());
        }
        if self.platform == "windows" {
            let lower = key.to_ascii_lowercase();
            for (k, v) in &self.env {
                if k.to_ascii_lowercase() == lower {
                    return Some(v.as_str());
                }
            }
        }
        None
    }

    pub fn resolved_path(&self) -> String {
        let sep = self.path_sep();
        let mut parts = Vec::new();
        if let Some(p) = self.get("PATH") {
            if !p.is_empty() {
                parts.push(p.to_string());
            }
        }
        if let Ok(proc_path) = std::env::var("PATH") {
            if !proc_path.is_empty() {
                parts.push(proc_path);
            }
        }
        if parts.is_empty() {
            return if self.platform == "windows" {
                String::new()
            } else {
                "/usr/bin:/bin".into()
            };
        }
        dedupe_path(&parts.join(&sep.to_string()), sep)
    }

    pub fn provider_api_key(&self, provider: &str) -> Option<(String, String, String)> {
        let (_, keys) = PROVIDER_ENV_VARS.iter().find(|(p, _)| *p == provider)?;
        for key in *keys {
            if let Some(val) = self.get(key) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    let source = self
                        .sources
                        .get(*key)
                        .cloned()
                        .unwrap_or_else(|| "process-env".into());
                    return Some(((*key).to_string(), trimmed.to_string(), source));
                }
            }
        }
        None
    }

    pub fn register_secrets(&self, redactor: &mut Redactor) -> usize {
        let mut count = 0;
        for (k, v) in &self.env {
            let trimmed = v.trim();
            if trimmed.len() >= 8 && is_secret_var(k, trimmed) {
                redactor.add_secret(trimmed);
                count += 1;
            }
        }
        count
    }

    pub fn provider_keys_summary(&self) -> Value {
        let mut map = serde_json::Map::new();
        for (provider, keys) in PROVIDER_ENV_VARS {
            if let Some((env_var, _, source)) = self.provider_api_key(provider) {
                map.insert(
                    (*provider).to_string(),
                    json!({
                        "detected": true,
                        "env_var": env_var,
                        "source": source,
                    }),
                );
            } else {
                map.insert(
                    (*provider).to_string(),
                    json!({
                        "detected": false,
                        "env_var": keys[0],
                        "source": Value::Null,
                    }),
                );
            }
        }
        Value::Object(map)
    }

    pub fn sanitized_summary(&self) -> Value {
        let sep = self.path_sep();
        let path_val = self.resolved_path();
        let path_entries_count = path_val.split(sep).filter(|s| !s.is_empty()).count();
        let detected_providers: Vec<&str> = PROVIDER_ENV_VARS
            .iter()
            .filter_map(|(p, _)| self.provider_api_key(p).map(|_| *p))
            .collect();
        json!({
            "platform": self.platform,
            "shell": self.shell,
            "sources_loaded": self.sources_loaded,
            "probed_shell": self.probed_shell,
            "variable_count": self.user_vars.len(),
            "path_entries_count": path_entries_count,
            "provider_keys": detected_providers,
        })
    }

    pub fn sanitized_payload(&self, limit: usize) -> Value {
        let mut vars = Vec::new();
        for (key, value) in self.user_vars.iter().take(limit) {
            let secret = is_secret_var(key, value);
            let preview = if secret {
                "[REDACTED]".to_string()
            } else {
                value.chars().take(512).collect()
            };
            vars.push(json!({
                "key": key,
                "source": self.sources.get(key).map(String::as_str).unwrap_or("config"),
                "category": classify_var(key, value),
                "is_secret": secret,
                "value_preview": preview,
            }));
        }
        let mut summary = self.sanitized_summary();
        if let Some(obj) = summary.as_object_mut() {
            obj.insert(
                "provider_keys_detected".into(),
                self.provider_keys_summary(),
            );
            obj.insert("variables".into(), Value::Array(vars));
        }
        summary
    }
}

pub struct ShellEnvLoader {
    pub platform: String,
    pub home: PathBuf,
    pub probe_shell: bool,
    pub include_system: bool,
    pub base_env: BTreeMap<String, String>,
    pub windows_registry_env: Option<BTreeMap<String, BTreeMap<String, String>>>,
}

impl ShellEnvLoader {
    pub fn for_home(home: PathBuf, is_real_home: bool) -> Self {
        let env_flag = std::env::var("OPENBROWSER_BROKER_SHELL_PROBE")
            .unwrap_or_else(|_| "1".into())
            .to_ascii_lowercase();
        let probe_shell = is_real_home && !matches!(env_flag.as_str(), "0" | "false" | "no");
        Self {
            platform: normalize_platform(None),
            home,
            probe_shell,
            include_system: is_real_home,
            base_env: std::env::vars().collect(),
            windows_registry_env: None,
        }
    }

    pub fn load(&self) -> ShellEnvSnapshot {
        let windows = self.platform == "windows";
        let sep = if windows { ';' } else { ':' };
        let mut working = self.base_env.clone();
        if self.include_system {
            working
                .entry("HOME".into())
                .or_insert_with(|| self.home.to_string_lossy().to_string());
            if windows {
                working
                    .entry("USERPROFILE".into())
                    .or_insert_with(|| self.home.to_string_lossy().to_string());
            }
        } else {
            working.insert("HOME".into(), self.home.to_string_lossy().to_string());
            if windows {
                working.insert(
                    "USERPROFILE".into(),
                    self.home.to_string_lossy().to_string(),
                );
            }
        }
        let mut user_vars = BTreeMap::new();
        let mut sources = BTreeMap::new();
        let mut sources_loaded = Vec::new();
        let mut visited = BTreeSet::new();

        match self.platform.as_str() {
            "darwin" => {
                let files = vec![
                    self.home.join(".zshenv"),
                    self.home.join(".zprofile"),
                    self.home.join(".profile"),
                    self.home.join(".bash_profile"),
                    self.home.join(".bashrc"),
                    self.home.join(".zshrc"),
                    self.home.join(".openbrowser/.env"),
                ];
                self.load_posix_files(
                    &files,
                    &mut working,
                    &mut user_vars,
                    &mut sources,
                    &mut sources_loaded,
                    false,
                    0,
                    &mut visited,
                );
                self.append_standard_unix_bins(&mut working);
            }
            "linux" => {
                let mut files = Vec::new();
                if self.include_system {
                    files.push(PathBuf::from("/etc/environment"));
                }
                let env_d = self.home.join(".config/environment.d");
                if let Ok(rd) = fs::read_dir(&env_d) {
                    let mut confs: Vec<PathBuf> = rd
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("conf"))
                        .collect();
                    confs.sort();
                    files.extend(confs);
                }
                files.extend([
                    self.home.join(".profile"),
                    self.home.join(".bash_profile"),
                    self.home.join(".bashrc"),
                    self.home.join(".zshenv"),
                    self.home.join(".zprofile"),
                    self.home.join(".zshrc"),
                    self.home.join(".openbrowser/.env"),
                ]);
                self.load_posix_files(
                    &files,
                    &mut working,
                    &mut user_vars,
                    &mut sources,
                    &mut sources_loaded,
                    false,
                    0,
                    &mut visited,
                );
                let fish_cfg = self.home.join(".config/fish/config.fish");
                self.load_fish_file(
                    &fish_cfg,
                    &mut working,
                    &mut user_vars,
                    &mut sources,
                    &mut sources_loaded,
                );
                self.append_standard_unix_bins(&mut working);
            }
            _ => {
                self.load_windows_registry(
                    &mut working,
                    &mut user_vars,
                    &mut sources,
                    &mut sources_loaded,
                );
                for ps in [
                    self.home.join("Documents/PowerShell/profile.ps1"),
                    self.home
                        .join("Documents/PowerShell/Microsoft.PowerShell_profile.ps1"),
                    self.home.join("Documents/WindowsPowerShell/profile.ps1"),
                    self.home
                        .join("Documents/WindowsPowerShell/Microsoft.PowerShell_profile.ps1"),
                ] {
                    self.load_powershell_file(
                        &ps,
                        &mut working,
                        &mut user_vars,
                        &mut sources,
                        &mut sources_loaded,
                    );
                }
                let win_files = vec![
                    self.home.join("AppData/Roaming/openbrowser/.env"),
                    self.home.join("AppData/Local/openbrowser/.env"),
                    self.home.join(".profile"),
                    self.home.join(".bash_profile"),
                    self.home.join(".bashrc"),
                    self.home.join(".zshrc"),
                    self.home.join(".openbrowser/.env"),
                ];
                self.load_posix_files(
                    &win_files,
                    &mut working,
                    &mut user_vars,
                    &mut sources,
                    &mut sources_loaded,
                    true,
                    0,
                    &mut visited,
                );
                self.append_standard_windows_bins(&mut working);
            }
        }

        let shell = if windows {
            working
                .get("COMSPEC")
                .cloned()
                .unwrap_or_else(|| "powershell.exe".into())
        } else {
            working.get("SHELL").cloned().unwrap_or_else(|| {
                if self.platform == "darwin" {
                    "/bin/zsh".into()
                } else {
                    "/bin/bash".into()
                }
            })
        };

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut probed_shell = false;
        #[cfg(unix)]
        if self.probe_shell && !windows {
            if let Some(probed_map) = self.probe_unix_shell(&shell) {
                probed_shell = true;
                let probe_source = format!(
                    "shell:{}",
                    Path::new(&shell)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("sh")
                );
                if !sources_loaded.contains(&probe_source) {
                    sources_loaded.push(probe_source.clone());
                }
                for (k, v) in probed_map {
                    if k.starts_with("OPENBROWSER_BROKER_") && self.base_env.contains_key(&k) {
                        continue;
                    }
                    if k == "PATH" {
                        let existing = working.get("PATH").cloned().unwrap_or_default();
                        let merged = dedupe_path(&format!("{v}:{existing}"), ':');
                        working.insert("PATH".into(), merged.clone());
                        user_vars.insert("PATH".into(), merged);
                        sources
                            .entry("PATH".into())
                            .or_insert_with(|| probe_source.clone());
                    } else if self.base_env.get(&k) != Some(&v) {
                        working.insert(k.clone(), v.clone());
                        user_vars.insert(k.clone(), v);
                        sources.entry(k).or_insert_with(|| probe_source.clone());
                    }
                }
            }
        }

        for (k, v) in &self.base_env {
            if k.starts_with("OPENBROWSER_BROKER_") {
                working.insert(k.clone(), v.clone());
            }
        }

        if let Some(path_val) = working.get("PATH").cloned() {
            working.insert("PATH".into(), dedupe_path(&path_val, sep));
        }

        ShellEnvSnapshot {
            platform: self.platform.clone(),
            shell,
            home: self.home.clone(),
            env: working,
            user_vars,
            sources,
            sources_loaded,
            probed_shell,
        }
    }

    fn record_var(
        key: &str,
        value: String,
        source: &str,
        sep: char,
        working: &mut BTreeMap<String, String>,
        user_vars: &mut BTreeMap<String, String>,
        sources: &mut BTreeMap<String, String>,
    ) {
        if key.is_empty() {
            return;
        }
        let canon = if key.eq_ignore_ascii_case("PATH") {
            "PATH".to_string()
        } else {
            key.to_string()
        };
        let final_val = if canon == "PATH" {
            dedupe_path(&value, sep)
        } else {
            value
        };
        working.insert(canon.clone(), final_val.clone());
        user_vars.insert(canon.clone(), final_val);
        sources.insert(canon, source.to_string());
    }

    #[allow(clippy::too_many_arguments)]
    fn load_posix_files(
        &self,
        paths: &[PathBuf],
        working: &mut BTreeMap<String, String>,
        user_vars: &mut BTreeMap<String, String>,
        sources: &mut BTreeMap<String, String>,
        sources_loaded: &mut Vec<String>,
        windows: bool,
        depth: usize,
        visited: &mut BTreeSet<PathBuf>,
    ) {
        if depth > MAX_SOURCE_DEPTH {
            return;
        }
        let sep = if windows { ';' } else { ':' };
        for path in paths {
            // Only compared with itself, so the Windows form is fine here.
            #[allow(clippy::disallowed_methods)]
            let canon = path.canonicalize().unwrap_or_else(|_| path.clone());
            if visited.contains(&canon) {
                continue;
            }
            let Some(lines) = read_bounded_lines(path) else {
                continue;
            };
            visited.insert(canon);
            let label = display_source(path, &self.home);
            if !sources_loaded.contains(&label) {
                sources_loaded.push(label.clone());
            }
            for raw_line in lines {
                let line = raw_line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if let Some(caps) = posix_source_re().captures(line) {
                    if depth < MAX_SOURCE_DEPTH {
                        if let Some(val) = unquote_value(&caps[1], working, &self.home, windows) {
                            if let Some(token) = val.split_whitespace().next() {
                                let mut target = PathBuf::from(token);
                                if !target.is_absolute() {
                                    target = path.parent().unwrap_or(&self.home).join(target);
                                }
                                self.load_posix_files(
                                    &[target],
                                    working,
                                    user_vars,
                                    sources,
                                    sources_loaded,
                                    windows,
                                    depth + 1,
                                    visited,
                                );
                            }
                        }
                    }
                    continue;
                }
                if let Some(caps) = posix_unset_re().captures(line) {
                    for key in caps[1].split_whitespace() {
                        working.remove(key);
                        user_vars.remove(key);
                        sources.remove(key);
                    }
                    continue;
                }
                if let Some(caps) = zsh_path_array_re().captures(line) {
                    let op = &caps[1];
                    let body = &caps[2];
                    let mut items = Vec::new();
                    if op == "+=" {
                        if let Some(existing) = working.get("PATH") {
                            items.push(existing.clone());
                        }
                    }
                    for tok in body.split_whitespace() {
                        if tok == "$path" || tok == "${path}" {
                            if let Some(existing) = working.get("PATH") {
                                items.push(existing.clone());
                            }
                        } else if let Some(val) = unquote_value(tok, working, &self.home, windows) {
                            if !val.is_empty() {
                                items.push(val);
                            }
                        }
                    }
                    if !items.is_empty() {
                        Self::record_var(
                            "PATH",
                            items.join(&sep.to_string()),
                            &label,
                            sep,
                            working,
                            user_vars,
                            sources,
                        );
                    }
                    continue;
                }
                if let Some(caps) = posix_assign_re().captures(line) {
                    let key = &caps[1];
                    if let Some(val) = unquote_value(&caps[2], working, &self.home, windows) {
                        Self::record_var(key, val, &label, sep, working, user_vars, sources);
                    }
                }
            }
        }
    }

    fn load_fish_file(
        &self,
        path: &Path,
        working: &mut BTreeMap<String, String>,
        user_vars: &mut BTreeMap<String, String>,
        sources: &mut BTreeMap<String, String>,
        sources_loaded: &mut Vec<String>,
    ) {
        let Some(lines) = read_bounded_lines(path) else {
            return;
        };
        let label = display_source(path, &self.home);
        if !sources_loaded.contains(&label) {
            sources_loaded.push(label.clone());
        }
        for raw_line in lines {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(caps) = fish_add_path_re().captures(line) {
                if let Some(val) = unquote_value(&caps[1], working, &self.home, false) {
                    let cur = working.get("PATH").cloned().unwrap_or_default();
                    let next = if cur.is_empty() {
                        val
                    } else {
                        format!("{val}:{cur}")
                    };
                    Self::record_var("PATH", next, &label, ':', working, user_vars, sources);
                }
                continue;
            }
            if (line.contains("-x") || line.contains("-gx") || line.contains("-xg"))
                && fish_set_re().is_match(line)
            {
                if let Some(caps) = fish_set_re().captures(line) {
                    if let Some(val) = unquote_value(&caps[2], working, &self.home, false) {
                        Self::record_var(&caps[1], val, &label, ':', working, user_vars, sources);
                    }
                }
            }
        }
    }

    pub fn parse_reg_query_output(stdout: &str) -> BTreeMap<String, String> {
        let mut entries = BTreeMap::new();
        for line in stdout.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with("HKEY_")
                || trimmed.starts_with("End of search")
            {
                continue;
            }
            for reg_type in ["REG_EXPAND_SZ", "REG_SZ"] {
                if let Some(pos) = trimmed.find(reg_type) {
                    let key = trimmed[..pos].trim();
                    let val = trimmed[pos + reg_type.len()..].trim();
                    if !key.is_empty() && key != "(Default)" {
                        entries.insert(key.to_string(), val.to_string());
                    }
                    break;
                }
            }
        }
        entries
    }

    #[cfg(windows)]
    fn read_live_windows_registry() -> BTreeMap<String, BTreeMap<String, String>> {
        use std::process::{Command, Stdio};
        let mut out = BTreeMap::new();
        for (label, key_path) in [
            (
                "HKLM\\Environment",
                r"HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
            ("HKCU\\Environment", r"HKCU\Environment"),
        ] {
            if let Ok(output) = Command::new("reg")
                .args(["query", key_path])
                .stdin(Stdio::null())
                .output()
            {
                if output.status.success() {
                    let parsed =
                        Self::parse_reg_query_output(&String::from_utf8_lossy(&output.stdout));
                    if !parsed.is_empty() {
                        out.insert(label.to_string(), parsed);
                    }
                }
            }
        }
        out
    }

    fn load_windows_registry(
        &self,
        working: &mut BTreeMap<String, String>,
        user_vars: &mut BTreeMap<String, String>,
        sources: &mut BTreeMap<String, String>,
        sources_loaded: &mut Vec<String>,
    ) {
        let live_maps: Option<BTreeMap<String, BTreeMap<String, String>>> = {
            #[cfg(windows)]
            {
                if self.windows_registry_env.is_none() {
                    Some(Self::read_live_windows_registry())
                } else {
                    None
                }
            }
            #[cfg(not(windows))]
            {
                None
            }
        };
        let Some(reg_maps) = self.windows_registry_env.as_ref().or(live_maps.as_ref()) else {
            return;
        };
        let mut order: Vec<(&String, &BTreeMap<String, String>)> = Vec::new();
        for key in ["HKLM\\Environment", "HKCU\\Environment"] {
            if let Some((k, v)) = reg_maps.get_key_value(key) {
                order.push((k, v));
            }
        }
        for (k, v) in reg_maps {
            if k != "HKLM\\Environment" && k != "HKCU\\Environment" {
                order.push((k, v));
            }
        }
        let mut path_parts = Vec::new();
        let mut last_hive = None;
        for (hive, entries) in order {
            if entries.is_empty() {
                continue;
            }
            if !sources_loaded.contains(hive) {
                sources_loaded.push(hive.clone());
            }
            last_hive = Some(hive.as_str());
            for (k, v) in entries {
                let expanded = expand_vars(v, working, &self.home, true);
                if k.eq_ignore_ascii_case("PATH") {
                    if !expanded.is_empty() {
                        path_parts.push(expanded);
                    }
                } else {
                    Self::record_var(k, expanded, hive, ';', working, user_vars, sources);
                }
            }
        }
        if !path_parts.is_empty() {
            if let Some(existing) = working.get("PATH") {
                if !existing.is_empty() {
                    path_parts.push(existing.clone());
                }
            }
            Self::record_var(
                "PATH",
                path_parts.join(";"),
                last_hive.unwrap_or("HKCU\\Environment"),
                ';',
                working,
                user_vars,
                sources,
            );
        }
    }

    fn load_powershell_file(
        &self,
        path: &Path,
        working: &mut BTreeMap<String, String>,
        user_vars: &mut BTreeMap<String, String>,
        sources: &mut BTreeMap<String, String>,
        sources_loaded: &mut Vec<String>,
    ) {
        let Some(lines) = read_bounded_lines(path) else {
            return;
        };
        let label = display_source(path, &self.home);
        if !sources_loaded.contains(&label) {
            sources_loaded.push(label.clone());
        }
        for raw_line in lines {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(caps) = ps_set_env_re().captures(line) {
                let val = expand_vars(&caps[2], working, &self.home, true);
                Self::record_var(&caps[1], val, &label, ';', working, user_vars, sources);
                continue;
            }
            if let Some(caps) = ps_env_assign_re().captures(line) {
                let key = &caps[1];
                let op = &caps[2];
                if let Some(val) = unquote_value(&caps[3], working, &self.home, true) {
                    let final_val = if op == "+=" && key.eq_ignore_ascii_case("PATH") {
                        let existing = working.get("PATH").cloned().unwrap_or_default();
                        if val.starts_with(';') {
                            format!("{existing}{val}")
                        } else {
                            format!("{existing};{val}")
                        }
                    } else if op == "+=" {
                        let existing = working.get(key).cloned().unwrap_or_default();
                        format!("{existing}{val}")
                    } else {
                        val
                    };
                    Self::record_var(key, final_val, &label, ';', working, user_vars, sources);
                }
            }
        }
    }

    fn append_standard_unix_bins(&self, working: &mut BTreeMap<String, String>) {
        let mut cands = vec![
            self.home.join(".local/bin"),
            self.home.join(".cargo/bin"),
            self.home.join(".bun/bin"),
            self.home.join("bin"),
        ];
        if self.platform == "darwin" {
            cands.push(PathBuf::from("/opt/homebrew/bin"));
            cands.push(PathBuf::from("/opt/homebrew/sbin"));
            cands.push(PathBuf::from("/usr/local/bin"));
        } else {
            cands.push(PathBuf::from("/usr/local/bin"));
            cands.push(PathBuf::from("/snap/bin"));
        }
        let extras: Vec<String> = cands
            .into_iter()
            .filter(|p| p.is_dir())
            .map(|p| p.to_string_lossy().to_string())
            .collect();
        if !extras.is_empty() {
            let cur = working.get("PATH").cloned().unwrap_or_default();
            let combined = if cur.is_empty() {
                extras.join(":")
            } else {
                format!("{cur}:{}", extras.join(":"))
            };
            working.insert("PATH".into(), dedupe_path(&combined, ':'));
        }
    }

    fn append_standard_windows_bins(&self, working: &mut BTreeMap<String, String>) {
        let cands = [
            self.home.join(".local/bin"),
            self.home.join(".cargo/bin"),
            self.home.join("AppData/Roaming/npm"),
            self.home.join("scoop/shims"),
        ];
        let extras: Vec<String> = cands
            .into_iter()
            .filter(|p| p.is_dir())
            .map(|p| p.to_string_lossy().to_string())
            .collect();
        if !extras.is_empty() {
            let cur = working.get("PATH").cloned().unwrap_or_default();
            let combined = if cur.is_empty() {
                extras.join(";")
            } else {
                format!("{cur};{}", extras.join(";"))
            };
            working.insert("PATH".into(), dedupe_path(&combined, ';'));
        }
    }

    #[cfg(unix)]
    fn probe_unix_shell(&self, shell_path: &str) -> Option<BTreeMap<String, String>> {
        use std::io::Read;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};

        const MARKER: &str = "__OPENBROWSER_SHELL_ENV_BEGIN_9F3A__";
        if !Path::new(shell_path).is_file() {
            return None;
        }
        let name = Path::new(shell_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("sh");
        let cmd_str = format!("printf '{MARKER}\\0'; env -0");
        let mut cmd = Command::new(shell_path);
        match name {
            "zsh" | "bash" => {
                cmd.args(["-l", "-i", "-c", &cmd_str]);
            }
            _ => {
                cmd.args(["-l", "-c", &cmd_str]);
            }
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .env("HOME", &self.home)
            .env("TERM", "dumb")
            .env("NONINTERACTIVE", "1")
            .env("ZSH_DISABLE_COMPFIX", "true")
            .env("CI", "1");
        let mut child = cmd.spawn().ok()?;
        let deadline = Instant::now() + Duration::from_millis(2500);
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(_) => return None,
            }
        }
        let mut raw = Vec::new();
        if let Some(mut stdout) = child.stdout.take() {
            let _ = stdout.read_to_end(&mut raw);
        }
        let marker_bytes = format!("{MARKER}\0").into_bytes();
        let pos = raw
            .windows(marker_bytes.len())
            .position(|w| w == marker_bytes.as_slice())?;
        let slice = &raw[pos + marker_bytes.len()..];
        let mut out = BTreeMap::new();
        for entry in slice.split(|&b| b == 0) {
            if let Some(eq) = entry.iter().position(|&b| b == b'=') {
                let k = String::from_utf8_lossy(&entry[..eq]).to_string();
                if k.is_empty()
                    || matches!(
                        k.as_str(),
                        "_" | "SHLVL" | "OLDPWD" | "PWD" | "PS1" | "PS2" | "PROMPT"
                    )
                {
                    continue;
                }
                let v = String::from_utf8_lossy(&entry[eq + 1..]).to_string();
                out.insert(k, v);
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn loads_macos_zshrc_and_redacts_secrets() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join(".zprofile"),
            "export PATH=\"/opt/homebrew/bin:$PATH\"\nexport CUSTOM_STAGE=from-zprofile\n",
        )
        .unwrap();
        fs::write(
            dir.path().join(".zshrc"),
            "export CUSTOM_STAGE=from-zshrc\nexport OPENAI_API_KEY=\"sk-test-1234567890abcdef\"\npath=($HOME/.custom-bin $path)\n",
        )
        .unwrap();
        let loader = ShellEnvLoader {
            platform: "darwin".into(),
            home: dir.path().to_path_buf(),
            probe_shell: false,
            include_system: false,
            base_env: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
            windows_registry_env: None,
        };
        let snap = loader.load();
        assert_eq!(snap.get("CUSTOM_STAGE"), Some("from-zshrc"));
        assert_eq!(snap.get("OPENAI_API_KEY"), Some("sk-test-1234567890abcdef"));
        assert!(snap.resolved_path().contains(".custom-bin"));
        assert!(snap.resolved_path().contains("/opt/homebrew/bin"));
        let payload = snap.sanitized_payload(50);
        let serialized = payload.to_string();
        assert!(!serialized.contains("sk-test-1234567890abcdef"));
        assert_eq!(
            payload["provider_keys_detected"]["openai"]["detected"],
            true
        );
        assert_eq!(
            payload["provider_keys_detected"]["openai"]["source"],
            "~/.zshrc"
        );
    }

    #[test]
    fn loads_linux_environment_d_bashrc_and_fish() {
        let dir = tempdir().unwrap();
        fs::create_dir_all(dir.path().join(".config/environment.d")).unwrap();
        fs::create_dir_all(dir.path().join(".config/fish")).unwrap();
        fs::write(
            dir.path().join(".config/environment.d/10-openbrowser.conf"),
            "ANTHROPIC_API_KEY=sk-ant-linux-secret-12345\nLINUX_SYS_VAR=from-systemd\n",
        )
        .unwrap();
        fs::write(
            dir.path().join(".bashrc"),
            "export LINUX_BASH_VAR=\"hello-linux\"\nexport PATH=\"$HOME/.linux-tools:$PATH\"\n",
        )
        .unwrap();
        fs::write(
            dir.path().join(".config/fish/config.fish"),
            "set -gx FISH_VAR fish-ok\nfish_add_path ~/.fish-bin\n",
        )
        .unwrap();
        let loader = ShellEnvLoader {
            platform: "linux".into(),
            home: dir.path().to_path_buf(),
            probe_shell: false,
            include_system: false,
            base_env: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
            windows_registry_env: None,
        };
        let snap = loader.load();
        assert_eq!(snap.get("LINUX_SYS_VAR"), Some("from-systemd"));
        assert_eq!(snap.get("LINUX_BASH_VAR"), Some("hello-linux"));
        assert_eq!(snap.get("FISH_VAR"), Some("fish-ok"));
        assert!(snap.resolved_path().contains(".linux-tools"));
        assert!(snap.resolved_path().contains(".fish-bin"));
        assert_eq!(
            snap.provider_api_key("anthropic").map(|x| x.0),
            Some("ANTHROPIC_API_KEY".into())
        );
    }

    #[test]
    fn loads_windows_registry_and_powershell_profile() {
        let dir = tempdir().unwrap();
        let ps_dir = dir.path().join("Documents/PowerShell");
        fs::create_dir_all(&ps_dir).unwrap();
        fs::write(
            ps_dir.join("Microsoft.PowerShell_profile.ps1"),
            "$env:GEMINI_API_KEY = \"AIzaSyWindowsSecretKey123456\"\n$env:PATH += \";C:\\Tools\\OpenBrowser\"\n[Environment]::SetEnvironmentVariable(\"WIN_PS_VAR\", \"from-ps1\", \"User\")\n",
        )
        .unwrap();
        let mut reg = BTreeMap::new();
        reg.insert(
            "HKLM\\Environment".into(),
            BTreeMap::from([
                ("Path".into(), "C:\\Windows\\System32".into()),
                ("WIN_MACHINE".into(), "machine-val".into()),
            ]),
        );
        reg.insert(
            "HKCU\\Environment".into(),
            BTreeMap::from([
                ("Path".into(), "%USERPROFILE%\\bin".into()),
                ("WIN_USER".into(), "user-val".into()),
            ]),
        );
        let loader = ShellEnvLoader {
            platform: "windows".into(),
            home: dir.path().to_path_buf(),
            probe_shell: false,
            include_system: false,
            base_env: BTreeMap::new(),
            windows_registry_env: Some(reg),
        };
        let snap = loader.load();
        assert_eq!(snap.get("WIN_MACHINE"), Some("machine-val"));
        assert_eq!(snap.get("WIN_USER"), Some("user-val"));
        assert_eq!(snap.get("WIN_PS_VAR"), Some("from-ps1"));
        assert!(snap.resolved_path().contains("C:\\Tools\\OpenBrowser"));
        assert!(snap.resolved_path().contains("C:\\Windows\\System32"));
        assert_eq!(
            snap.provider_api_key("google").map(|x| x.0),
            Some("GEMINI_API_KEY".into())
        );
        let payload = snap.sanitized_payload(50);
        assert!(!payload.to_string().contains("AIzaSyWindowsSecretKey123456"));

        let parsed = ShellEnvLoader::parse_reg_query_output(
            "HKEY_CURRENT_USER\\Environment\n    Path    REG_EXPAND_SZ    %USERPROFILE%\\bin;C:\\Tools\n    OPENAI_API_KEY    REG_SZ    sk-win-reg-1234567890\n",
        );
        assert_eq!(
            parsed.get("Path").map(String::as_str),
            Some("%USERPROFILE%\\bin;C:\\Tools")
        );
        assert_eq!(
            parsed.get("OPENAI_API_KEY").map(String::as_str),
            Some("sk-win-reg-1234567890")
        );
    }
}
