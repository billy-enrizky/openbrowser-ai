use crate::history::without_comments;
use crate::platform;
use openbrowser_broker_core::capabilities::{
    resolve_selection_with_profile, validate_run_prompt, AtomicHarnessSwitchResult, Effort,
    HarnessCapability, ModelCapability, PermissionMode, ProfileCapability, ProviderCapability,
};
use openbrowser_broker_core::response_contract::compose_harness_prompt_with_mention_block;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_CONFIGURED_MODELS: usize = 40;
pub const ORCA_REFERENCE: &str = "orca@b53df22043f375832ffdddb5fee9483dcb5bcf39";

fn model_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._:/+\-\[\]]{0,119}$").unwrap())
}

fn profile_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$").unwrap())
}

fn efforts(ids: &[&str]) -> Vec<Effort> {
    ids.iter()
        .map(|id| {
            let name = match *id {
                "none" => "None",
                "minimal" => "Minimal",
                "low" => "Low",
                "medium" => "Medium",
                "high" => "High",
                "xhigh" => "Extra high",
                "max" => "Max",
                "ultra" => "Ultra",
                "persistent" => "Persistent",
                "default" => "Default",
                "provider-default" => "Provider default",
                "fixed" => "Fixed",
                other => other,
            };
            Effort {
                id: (*id).to_string(),
                name: name.to_string(),
            }
        })
        .collect()
}

fn model(
    id: &str,
    name: &str,
    provider: &str,
    effort_ids: &[&str],
    image_support: bool,
) -> ModelCapability {
    ModelCapability {
        id: id.into(),
        name: name.into(),
        provider: provider.into(),
        efforts: efforts(effort_ids),
        image_support,
    }
}

/// One agent start: its command, the command shown to people, and what it reads.
#[derive(Debug)]
pub struct HarnessInvocation {
    pub argv: Vec<String>,
    pub display_argv: Vec<String>,
    pub stdin: Option<String>,
}

/// Decides how the prompt, which is the last argument of `argv`, reaches the agent.
///
/// npm installs agents on Windows as `.cmd` files. The command processor reads their
/// arguments again, so line breaks, quotes and `%` in a prompt would change it. Codex and
/// Claude Code read the prompt from standard input there.
fn deliver_prompt(
    harness_id: &str,
    mut argv: Vec<String>,
    windows: bool,
) -> Result<HarnessInvocation, String> {
    let mut stdin = None;
    if windows {
        let program = argv[0].to_ascii_lowercase();
        match harness_id {
            "codex" | "claude-code" => {
                stdin = argv.pop();
                argv.pop(); // the "--" in front of the prompt
            }
            _ if program.ends_with(".cmd") || program.ends_with(".bat") => {
                return Err(
                    "OpenBrowser cannot start this agent from its current installation. \
                     Install its Windows version and try again."
                        .into(),
                );
            }
            _ => {}
        }
    }
    let mut display_argv = argv.clone();
    if stdin.is_none() {
        display_argv.pop();
    } else if harness_id == "codex" {
        argv.push("-".into());
    }
    display_argv.push("<prompt>".into());
    Ok(HarnessInvocation {
        argv,
        display_argv,
        stdin,
    })
}

#[derive(Clone)]
pub struct HarnessRegistry {
    pub home: PathBuf,
    pub discover_local: bool,
    pub provider_config: Value,
    pub shell_path: Option<String>,
    pub env_keys_present: BTreeSet<String>,
}

/// Cursor has no option for the effort. It is a part of the model name.
fn cursor_model(model_id: &str, effort_id: &str) -> String {
    let suffix = format!("-{effort_id}");
    let without = model_id == "auto" || matches!(effort_id, "" | "default" | "provider-default");
    if without || model_id.ends_with(&suffix) {
        model_id.into()
    } else if model_id.starts_with("claude-") {
        format!("{model_id}-thinking{suffix}")
    } else {
        format!("{model_id}{suffix}")
    }
}

/// The program that a setting names. Only a full path counts.
fn chosen_program(setting: &str) -> Option<String> {
    let path = Path::new(setting.trim());
    let usable = path.is_absolute() && platform::is_executable(path);
    usable.then(|| path.to_string_lossy().into_owned())
}

/// OpenCode 2 names its provider table `providers`; earlier versions name it `provider`.
pub fn opencode_providers(config: &Value) -> Vec<(String, Value)> {
    let mut out: Vec<(String, Value)> = Vec::new();
    for key in ["providers", "provider"] {
        for (name, val) in config
            .get(key)
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            if !out.iter().any(|(existing, _)| existing == name) {
                out.push((name.clone(), val.clone()));
            }
        }
    }
    out
}

impl HarnessRegistry {
    pub fn new(config_path: Option<PathBuf>, home: PathBuf, discover_local: bool) -> Self {
        let provider_config = config_path
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({}));
        Self {
            home,
            discover_local,
            provider_config,
            shell_path: None,
            env_keys_present: BTreeSet::new(),
        }
    }

    pub fn set_shell_path(&mut self, path: Option<String>) {
        self.shell_path = path;
    }

    pub fn set_env_keys(&mut self, keys: BTreeSet<String>) {
        self.env_keys_present = keys;
    }

    pub fn has_env_key(&self, key: Option<&str>) -> bool {
        let Some(k) = key.filter(|s| !s.trim().is_empty()) else {
            return false;
        };
        if self.env_keys_present.contains(k) {
            return true;
        }
        std::env::var(k)
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
    }

    fn read_abs_json_file(&self, raw_path: &str) -> Option<Value> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return None;
        }
        let path = if let Some(rest) = trimmed.strip_prefix("~/") {
            self.home.join(rest)
        } else {
            PathBuf::from(trimmed)
        };
        let meta = fs::metadata(&path).ok()?;
        if !meta.is_file() || meta.len() > MAX_CONFIG_BYTES {
            return None;
        }
        let text = fs::read_to_string(&path).ok()?;
        serde_json::from_str(&text).ok()
    }

    fn load_codex_catalog(&self, raw_path: &str) -> Vec<ModelCapability> {
        let Some(val) = self.read_abs_json_file(raw_path) else {
            return Vec::new();
        };
        let Some(items) = val.get("models").and_then(Value::as_array) else {
            return Vec::new();
        };
        let default_eff = &["minimal", "low", "medium", "high", "xhigh", "max"];
        let mut out = Vec::new();
        for item in items.iter().take(60) {
            let Some(slug) = item.get("slug").and_then(Value::as_str).map(str::trim) else {
                continue;
            };
            if slug.is_empty() || !model_id_re().is_match(slug) {
                continue;
            }
            if out.iter().any(|m: &ModelCapability| m.id == slug) {
                continue;
            }
            let display = item
                .get("display_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(slug);
            let mut eff_ids: Vec<String> = item
                .get("supported_reasoning_levels")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|lvl| lvl.get("effort").and_then(Value::as_str))
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if eff_ids.is_empty() {
                eff_ids = default_eff.iter().map(|s| (*s).to_string()).collect();
            }
            let eff_refs: Vec<&str> = eff_ids.iter().map(String::as_str).collect();
            out.push(model(slug, display, "codex", &eff_refs, false));
        }
        out
    }

    fn extract_provider_env_keys(cfg: &Value) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        if let Some(providers) = cfg.get("model_providers").and_then(Value::as_object) {
            for (name, val) in providers {
                if let Some(ek) = val.get("env_key").and_then(Value::as_str) {
                    let trimmed = ek.trim();
                    if !trimmed.is_empty() {
                        map.insert(name.clone(), trimmed.to_string());
                    }
                }
            }
        }
        map
    }

    fn ensure_model_first(
        models: &mut Vec<ModelCapability>,
        model_id: &str,
        provider: &str,
        eff: &[&str],
    ) {
        if model_id.trim().is_empty() || !model_id_re().is_match(model_id.trim()) {
            return;
        }
        let target = model_id.trim();
        if let Some(pos) = models.iter().position(|m| m.id == target) {
            let item = models.remove(pos);
            models.insert(0, item);
        } else {
            models.insert(0, model(target, target, provider, eff, false));
        }
    }

    fn discover_codex_profiles(
        &self,
        fallback_models: &[ModelCapability],
    ) -> Vec<ProfileCapability> {
        let codex_eff = &[
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
            "ultra",
            "persistent",
        ];
        let base_cfg = self.read_config_file(".codex/config.toml");
        let base_env_keys = base_cfg
            .as_ref()
            .map(Self::extract_provider_env_keys)
            .unwrap_or_default();
        let base_provider = base_cfg
            .as_ref()
            .and_then(|c| c.get("model_provider").and_then(Value::as_str))
            .map(str::to_string);
        let base_model = base_cfg
            .as_ref()
            .and_then(|c| c.get("model").and_then(Value::as_str))
            .map(str::to_string);
        let base_effort = base_cfg
            .as_ref()
            .and_then(|c| c.get("model_reasoning_effort").and_then(Value::as_str))
            .map(str::to_string);
        let base_catalog_path = base_cfg
            .as_ref()
            .and_then(|c| c.get("model_catalog_json").and_then(Value::as_str))
            .map(str::to_string);
        let base_catalog_models = base_catalog_path
            .as_deref()
            .map(|p| self.load_codex_catalog(p))
            .unwrap_or_default();

        let build_profile = |id: String,
                             name: String,
                             cfg_opt: Option<&Value>,
                             is_default: bool,
                             source: Option<String>|
         -> ProfileCapability {
            let mut prov_keys = base_env_keys.clone();
            if let Some(cfg) = cfg_opt {
                for (k, v) in Self::extract_provider_env_keys(cfg) {
                    prov_keys.insert(k, v);
                }
            }
            let model_provider = cfg_opt
                .and_then(|c| c.get("model_provider").and_then(Value::as_str))
                .map(str::to_string)
                .or_else(|| base_provider.clone());
            let env_key = model_provider
                .as_deref()
                .and_then(|p| prov_keys.get(p).cloned())
                .or_else(|| {
                    if model_provider.is_none() || model_provider.as_deref() == Some("openai") {
                        Some("OPENAI_API_KEY".to_string())
                    } else {
                        None
                    }
                });
            let default_model = cfg_opt
                .and_then(|c| c.get("model").and_then(Value::as_str))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty() && model_id_re().is_match(s))
                .or_else(|| if is_default { base_model.clone() } else { None });
            let default_effort = cfg_opt
                .and_then(|c| c.get("model_reasoning_effort").and_then(Value::as_str))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    if is_default {
                        base_effort.clone()
                    } else {
                        None
                    }
                });
            let catalog_path =
                cfg_opt.and_then(|c| c.get("model_catalog_json").and_then(Value::as_str));
            let mut models = if let Some(cp) = catalog_path {
                let loaded = self.load_codex_catalog(cp);
                if loaded.is_empty() {
                    if !base_catalog_models.is_empty() {
                        base_catalog_models.clone()
                    } else {
                        fallback_models.to_vec()
                    }
                } else {
                    loaded
                }
            } else if !base_catalog_models.is_empty() {
                base_catalog_models.clone()
            } else {
                fallback_models.to_vec()
            };
            if let Some(ref dm) = default_model {
                Self::ensure_model_first(&mut models, dm, "codex", codex_eff);
            }
            let resolved_default_model =
                default_model.or_else(|| models.first().map(|m| m.id.clone()));
            let resolved_default_effort = resolved_default_model.as_deref().and_then(|mid| {
                let target_model = models.iter().find(|m| m.id == mid)?;
                default_effort
                    .as_deref()
                    .filter(|eid| target_model.efforts.iter().any(|e| e.id == *eid))
                    .map(str::to_string)
                    .or_else(|| target_model.efforts.first().map(|e| e.id.clone()))
            });
            ProfileCapability {
                id,
                name,
                model_provider,
                env_key_detected: self.has_env_key(env_key.as_deref()),
                env_key,
                default_model: resolved_default_model,
                default_effort: resolved_default_effort,
                models,
                is_default,
                source,
            }
        };

        let mut profiles = Vec::new();
        let default_label = match base_provider.as_deref() {
            Some(p) if !p.is_empty() => format!("Default ({p})"),
            _ => "Default".to_string(),
        };
        profiles.push(build_profile(
            "default".into(),
            default_label,
            base_cfg.as_ref(),
            true,
            base_cfg
                .as_ref()
                .map(|_| "~/.codex/config.toml".to_string()),
        ));

        let mut seen: BTreeSet<String> = BTreeSet::from(["default".to_string()]);
        let codex_dir = self.home.join(".codex");
        if let Ok(entries) = fs::read_dir(&codex_dir) {
            let mut profile_files: Vec<(String, PathBuf)> = entries
                .flatten()
                .filter_map(|e| {
                    let path = e.path();
                    if !path.is_file() {
                        return None;
                    }
                    let fname = path.file_name()?.to_str()?;
                    let stem = fname.strip_suffix(".config.toml")?;
                    if stem.is_empty() || stem == "default" || !profile_id_re().is_match(stem) {
                        return None;
                    }
                    Some((stem.to_string(), path))
                })
                .collect();
            profile_files.sort_by(|a, b| a.0.cmp(&b.0));
            for (stem, path) in profile_files.into_iter().take(50) {
                let rel = format!(".codex/{stem}.config.toml");
                if let Some(parsed) = self.read_config_file(&rel) {
                    seen.insert(stem.clone());
                    profiles.push(build_profile(
                        stem.clone(),
                        stem,
                        Some(&parsed),
                        false,
                        Some(format!("~/{rel}")),
                    ));
                }
                let _ = path;
            }
        }
        if let Some(inline_profiles) = base_cfg
            .as_ref()
            .and_then(|c| c.get("profiles"))
            .and_then(Value::as_object)
        {
            for (name, val) in inline_profiles {
                if seen.contains(name) || !profile_id_re().is_match(name) || !val.is_object() {
                    continue;
                }
                seen.insert(name.clone());
                profiles.push(build_profile(
                    name.clone(),
                    name.clone(),
                    Some(val),
                    false,
                    Some("~/.codex/config.toml".into()),
                ));
            }
        }
        profiles
    }

    fn discover_profiles(
        &self,
        harness_id: &str,
        fallback_models: &[ModelCapability],
    ) -> Vec<ProfileCapability> {
        match harness_id {
            "codex" => self.discover_codex_profiles(fallback_models),
            "claude-code" => {
                let default_model = fallback_models.first().map(|m| m.id.clone());
                let default_effort = fallback_models
                    .first()
                    .and_then(|m| m.efforts.first())
                    .map(|e| e.id.clone());
                let env_key = Some("ANTHROPIC_API_KEY".to_string());
                vec![ProfileCapability {
                    id: "default".into(),
                    name: "Default".into(),
                    model_provider: Some("anthropic".into()),
                    env_key_detected: self.has_env_key(env_key.as_deref()),
                    env_key,
                    default_model,
                    default_effort,
                    models: fallback_models.to_vec(),
                    is_default: true,
                    source: Some("~/.claude/settings.json".into()),
                }]
            }
            "opencode" => {
                let mut profiles = vec![ProfileCapability {
                    id: "default".into(),
                    name: "Default".into(),
                    model_provider: None,
                    env_key: None,
                    env_key_detected: false,
                    default_model: fallback_models.first().map(|m| m.id.clone()),
                    default_effort: fallback_models
                        .first()
                        .and_then(|m| m.efforts.first())
                        .map(|e| e.id.clone()),
                    models: fallback_models.to_vec(),
                    is_default: true,
                    source: Some("~/.config/opencode/opencode.json".into()),
                }];
                if let Some(cfg) = self.opencode_config() {
                    let providers = opencode_providers(&cfg);
                    if !providers.is_empty() {
                        for (prov_id, _) in providers {
                            if prov_id == "default" || !profile_id_re().is_match(&prov_id) {
                                continue;
                            }
                            let prefix = format!("{prov_id}/");
                            let scoped: Vec<ModelCapability> = fallback_models
                                .iter()
                                .filter(|m| m.id.starts_with(&prefix))
                                .cloned()
                                .collect();
                            let models = if scoped.is_empty() {
                                fallback_models.to_vec()
                            } else {
                                scoped
                            };
                            profiles.push(ProfileCapability {
                                id: prov_id.clone(),
                                name: prov_id.clone(),
                                model_provider: Some(prov_id.clone()),
                                env_key: None,
                                env_key_detected: false,
                                default_model: models.first().map(|m| m.id.clone()),
                                default_effort: models
                                    .first()
                                    .and_then(|m| m.efforts.first())
                                    .map(|e| e.id.clone()),
                                models,
                                is_default: false,
                                source: Some("~/.config/opencode/opencode.json".into()),
                            });
                        }
                    }
                }
                profiles
            }
            _ => vec![ProfileCapability {
                id: "default".into(),
                name: "Default".into(),
                model_provider: None,
                env_key: None,
                env_key_detected: false,
                default_model: fallback_models.first().map(|m| m.id.clone()),
                default_effort: fallback_models
                    .first()
                    .and_then(|m| m.efforts.first())
                    .map(|e| e.id.clone()),
                models: fallback_models.to_vec(),
                is_default: true,
                source: None,
            }],
        }
    }

    fn oauth_desc(&self, provider: &str) -> Value {
        let oauth = self
            .provider_config
            .get(provider)
            .and_then(|p| p.get("oauth"))
            .and_then(Value::as_object);
        let get_str = |k: &str| {
            oauth
                .and_then(|o| o.get(k))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        };
        let configured = get_str("client_id").is_some()
            && get_str("authorization_endpoint").is_some()
            && get_str("token_endpoint").is_some()
            && get_str("redirect_uri").is_some();
        json!({
            "supported": true,
            "configured": configured,
            "pkce": "S256",
            "client_id": if configured { get_str("client_id") } else { None },
            "authorization_endpoint": if configured { get_str("authorization_endpoint") } else { None },
            "token_endpoint": if configured { get_str("token_endpoint") } else { None },
            "revocation_endpoint": get_str("revocation_endpoint"),
            "redirect_uri": if configured { get_str("redirect_uri") } else { None },
            "scopes": if configured { oauth.and_then(|o| o.get("scopes")).cloned().unwrap_or_else(|| json!([])) } else { json!([]) },
            "issuer": if configured { get_str("issuer") } else { None },
            "jwks_uri": if configured { get_str("jwks_uri") } else { None },
        })
    }

    fn api_desc(&self, provider: &str) -> Value {
        let default_url = match provider {
            "openai" => Some("https://api.openai.com/v1/models"),
            "anthropic" => Some("https://api.anthropic.com/v1/models"),
            "google" => Some("https://generativelanguage.googleapis.com/v1beta/models"),
            _ => None,
        };
        let url = self
            .provider_config
            .get(provider)
            .and_then(|p| p.get("validation_url"))
            .and_then(Value::as_str)
            .or(default_url);
        json!({
            "supported": true,
            "validation_url": url,
            "storage": "os-keychain",
        })
    }

    fn provider_cap(&self, id: &str, name: &str) -> ProviderCapability {
        ProviderCapability {
            id: id.into(),
            name: name.into(),
            auth: json!({
                "oauth": self.oauth_desc(id),
                "api_key": self.api_desc(id),
                "native": {"supported": false},
            }),
        }
    }

    fn native_provider_cap(id: &str, name: &str) -> ProviderCapability {
        ProviderCapability {
            id: id.into(),
            name: name.into(),
            auth: json!({
                "oauth": {"supported": false, "configured": false},
                "api_key": {"supported": false},
                "native": {
                    "supported": true,
                    "description": "Uses the harness CLI's existing local sign-in. OpenBrowser does not copy or store its tokens."
                },
            }),
        }
    }

    pub fn read_config_file(&self, relative: &str) -> Option<Value> {
        let path = self.home.join(relative);
        let meta = fs::metadata(&path).ok()?;
        if !meta.is_file() || meta.len() > MAX_CONFIG_BYTES {
            return None;
        }
        let text = fs::read_to_string(&path).ok()?;
        if relative.ends_with(".toml") {
            let parsed: toml::Value = toml::from_str(&text).ok()?;
            serde_json::to_value(parsed).ok()
        } else {
            serde_json::from_str(&text)
                .or_else(|_| serde_json::from_str(&without_comments(&text)))
                .ok()
        }
    }

    /// The configuration of OpenCode, which may be a file with comments.
    pub fn opencode_config(&self) -> Option<Value> {
        ["opencode.json", "opencode.jsonc"]
            .iter()
            .find_map(|name| self.read_config_file(&format!(".config/opencode/{name}")))
    }

    fn configured_models(&self, harness_id: &str) -> Vec<String> {
        let mut found = Vec::new();
        let mut add = |val: Option<&str>| {
            if let Some(raw) = val {
                let t = raw.trim();
                if !t.is_empty()
                    && model_id_re().is_match(t)
                    && !found.iter().any(|x| x == t)
                    && found.len() < MAX_CONFIGURED_MODELS
                {
                    found.push(t.to_string());
                }
            }
        };
        match harness_id {
            "codex" => {
                if let Some(cfg) = self.read_config_file(".codex/config.toml") {
                    add(cfg.get("model").and_then(Value::as_str));
                    if let Some(profiles) = cfg.get("profiles").and_then(Value::as_object) {
                        for profile in profiles.values().take(50) {
                            add(profile.get("model").and_then(Value::as_str));
                        }
                    }
                }
            }
            "claude-code" => {
                for rel in [
                    ".claude/settings.json",
                    ".claude/settings.local.json",
                    ".claude.json",
                ] {
                    if let Some(cfg) = self.read_config_file(rel) {
                        add(cfg.get("model").and_then(Value::as_str));
                        add(cfg
                            .get("env")
                            .and_then(|e| e.get("ANTHROPIC_MODEL"))
                            .and_then(Value::as_str));
                    }
                }
            }
            "opencode" => {
                let config = self.opencode_config().unwrap_or_default();
                add(config["model"].as_str());
                for (name, provider) in opencode_providers(&config) {
                    let listed = provider["models"].as_object().into_iter().flatten();
                    let models = listed.map(|(id, _)| id.as_str());
                    for id in provider["model"].as_str().into_iter().chain(models) {
                        let prefix = format!("{name}/");
                        match id.starts_with(&prefix) {
                            true => add(Some(id)),
                            false => add(Some(&(prefix + id))),
                        }
                    }
                }
            }
            "cursor" => {
                for rel in [".cursor/cli-config.json", ".cursor/config.json"] {
                    if let Some(cfg) = self.read_config_file(rel) {
                        add(cfg.get("model").and_then(Value::as_str));
                    }
                }
            }
            _ => {}
        }
        found
    }

    pub fn find_executable(&self, harness_id: &str, command: &str) -> Option<String> {
        let env_key = format!(
            "OPENBROWSER_BROKER_{}_BIN",
            harness_id.to_ascii_uppercase().replace('-', "_")
        );
        if let Ok(override_val) = std::env::var(&env_key) {
            return chosen_program(&override_val);
        }
        let mut dirs = vec![
            self.home.join(".local/bin"),
            self.home.join(".cargo/bin"),
            self.home.join("bin"),
            self.home.join(".opencode/bin"),
            self.home.join(".codex/packages/standalone/current/bin"),
        ];
        // A broker told not to discover the computer's agents looks only inside its own home.
        if self.discover_local {
            dirs.extend(platform::common_program_dirs());
            if let Some(path) = &self.shell_path {
                dirs.extend(platform::path_dirs(path));
            }
            if let Ok(path) = std::env::var("PATH") {
                dirs.extend(platform::path_dirs(&path));
            }
        }
        platform::find_program(command, &dirs).map(|path| path.to_string_lossy().to_string())
    }

    fn local_catalog(&self, harness_id: &str) -> Vec<ModelCapability> {
        let configured = self.configured_models(harness_id);
        let mut models = Vec::new();
        match harness_id {
            "codex" => {
                let eff = &[
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                    "max",
                    "ultra",
                    "persistent",
                ];
                for cid in &configured {
                    models.push(model(cid, cid, "codex", eff, false));
                }
                for (id, label, e) in [
                    (
                        "gpt-5.6-sol",
                        "GPT-5.6 Sol",
                        &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"][..],
                    ),
                    (
                        "gpt-5.6-terra",
                        "GPT-5.6 Terra",
                        &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"][..],
                    ),
                    (
                        "gpt-5.6-luna",
                        "GPT-5.6 Luna",
                        &["minimal", "low", "medium", "high", "xhigh", "max"][..],
                    ),
                    (
                        "gpt-5.5",
                        "GPT-5.5",
                        &["minimal", "low", "medium", "high", "xhigh"][..],
                    ),
                    (
                        "gpt-5.2-codex",
                        "GPT-5.2 Codex",
                        &["minimal", "low", "medium", "high", "xhigh"][..],
                    ),
                ] {
                    if !configured.iter().any(|c| c == id) {
                        models.push(model(id, label, "codex", e, false));
                    }
                }
            }
            "claude-code" => {
                let eff = &["low", "medium", "high", "xhigh", "max"];
                for cid in &configured {
                    models.push(model(cid, cid, "claude-code", eff, false));
                }
                for (id, label) in [
                    ("fable", "Fable"),
                    ("opus", "Opus"),
                    ("sonnet", "Sonnet"),
                    ("haiku", "Haiku"),
                ] {
                    if !configured.iter().any(|c| c == id) {
                        models.push(model(id, label, "claude-code", eff, false));
                    }
                }
            }
            "opencode" => {
                let eff = &[
                    "default", "none", "minimal", "low", "medium", "high", "xhigh", "max",
                ];
                for cid in &configured {
                    models.push(model(cid, cid, "opencode", eff, false));
                }
                if !configured.iter().any(|c| c == "default") {
                    models.insert(
                        0,
                        model("default", "OpenCode default", "opencode", eff, false),
                    );
                }
            }
            "cursor" => {
                let eff = &["low", "medium", "high"];
                for cid in &configured {
                    models.push(model(cid, cid, "cursor", eff, false));
                }
                for (id, label, e) in [
                    ("auto", "Auto", &["provider-default"][..]),
                    ("gpt-5.3-codex", "GPT-5.3 Codex", eff),
                    ("claude-opus-4-8", "Claude Opus 4.8", eff),
                ] {
                    if !configured.iter().any(|c| c == id) {
                        models.push(model(id, label, "cursor", e, false));
                    }
                }
            }
            _ => {}
        }
        models
    }

    fn permission_modes(harness_id: &str) -> Vec<PermissionMode> {
        let full = PermissionMode {
            id: "full-access".into(),
            name: "Full access".into(),
            terminal: "no-approval".into(),
        };
        match harness_id {
            "codex" => vec![
                PermissionMode {
                    id: "supervised".into(),
                    name: "Read-only".into(),
                    terminal: "cli-read-only".into(),
                },
                PermissionMode {
                    id: "auto-accept-edits".into(),
                    name: "Workspace write".into(),
                    terminal: "cli-workspace-write".into(),
                },
                PermissionMode {
                    id: "auto".into(),
                    name: "Auto review".into(),
                    terminal: "cli-auto-review".into(),
                },
                full,
            ],
            "claude-code" => vec![
                PermissionMode {
                    id: "supervised".into(),
                    name: "Manual".into(),
                    terminal: "cli-permission-prompts-denied".into(),
                },
                PermissionMode {
                    id: "auto-accept-edits".into(),
                    name: "Accept edits".into(),
                    terminal: "cli-accept-edits".into(),
                },
                PermissionMode {
                    id: "auto".into(),
                    name: "Auto".into(),
                    terminal: "cli-auto".into(),
                },
                full,
            ],
            "cursor" => vec![
                PermissionMode {
                    id: "supervised".into(),
                    name: "Sandboxed".into(),
                    terminal: "cli-sandbox".into(),
                },
                PermissionMode {
                    id: "auto".into(),
                    name: "Auto-review".into(),
                    terminal: "cli-auto-review".into(),
                },
                full,
            ],
            _ => vec![
                PermissionMode {
                    id: "supervised".into(),
                    name: "CLI policy".into(),
                    terminal: "cli-default-policy".into(),
                },
                full,
            ],
        }
    }

    fn discover_one(&self, id: &str, name: &str, cmd: &str) -> Option<(HarnessCapability, String)> {
        let exe = self.find_executable(id, cmd)?;
        let base_models = self.local_catalog(id);
        if base_models.is_empty() {
            return None;
        }
        let profiles = self.discover_profiles(id, &base_models);
        let mut models = Vec::new();
        for p in &profiles {
            for m in &p.models {
                if !models
                    .iter()
                    .any(|existing: &ModelCapability| existing.id == m.id)
                {
                    models.push(m.clone());
                }
            }
        }
        for m in base_models {
            if !models
                .iter()
                .any(|existing: &ModelCapability| existing.id == m.id)
            {
                models.push(m);
            }
        }
        let mut supports = BTreeMap::new();
        for (k, v) in [
            ("streaming", true),
            ("terminal_streaming", true),
            ("tools", true),
            ("approvals", false),
            ("native_permission_flags", true),
            ("subagents", id == "codex" || id == "claude-code"),
            ("images", false),
            ("terminal", true),
            ("worktrees", true),
            ("agent_run", true),
            ("native_auth", true),
            ("profiles", profiles.len() > 1),
        ] {
            supports.insert(k.into(), v);
        }
        let capability = HarnessCapability {
            id: id.into(),
            name: name.into(),
            kind: "local-code-agent".into(),
            available: true,
            experimental: id != "codex",
            verification: Some(json!({
                "adapter": if id == "codex" { "fixture-run-verified" } else { "cli-help-and-parser-verified" },
                "authenticated_run_verified": false,
            })),
            profiles,
            models,
            permission_modes: Self::permission_modes(id),
            supports,
            rate_limits: BTreeMap::from([(
                "source".into(),
                "harness-json-events-if-reported".into(),
            )]),
            execution: Some(BTreeMap::from([
                ("adapter".into(), format!("{id}-json-stream")),
                ("prompt_transport".into(), "argv".into()),
            ])),
            catalog: Some(json!({
                "source": "local-config-and-orca-reference",
                "reference": ORCA_REFERENCE,
                "configured_models": self.configured_models(id),
            })),
        };
        Some((capability, exe))
    }

    /// One agent's capability and program, even when local discovery is off: the setup account
    /// check must reach the agent the person just installed inside its own home folder.
    pub fn harness_capability(&self, harness_id: &str) -> Option<(HarnessCapability, String)> {
        let (name, cmd) = match harness_id {
            "codex" => ("Codex", "codex"),
            "claude-code" => ("Claude Code", "claude"),
            "opencode" => ("OpenCode", "opencode"),
            "cursor" => ("Cursor", "cursor-agent"),
            _ => return None,
        };
        self.discover_one(harness_id, name, cmd)
    }

    pub fn discover(&self) -> (Vec<HarnessCapability>, BTreeMap<String, String>) {
        let mut harnesses = Vec::new();
        let mut binaries = BTreeMap::new();
        for (id, name, cmd) in [
            ("codex", "Codex", "codex"),
            ("claude-code", "Claude Code", "claude"),
            ("opencode", "OpenCode", "opencode"),
            ("cursor", "Cursor", "cursor-agent"),
        ] {
            if let Some((capability, exe)) = self.discover_one(id, name, cmd) {
                harnesses.push(capability);
                binaries.insert(id.into(), exe);
            }
        }
        (harnesses, binaries)
    }

    pub fn capabilities_parts(
        &self,
    ) -> (Vec<HarnessCapability>, BTreeMap<String, ProviderCapability>) {
        let mut providers = BTreeMap::new();
        providers.insert("google".into(), self.provider_cap("google", "Google"));
        providers.insert("openai".into(), self.provider_cap("openai", "OpenAI"));
        providers.insert(
            "anthropic".into(),
            self.provider_cap("anthropic", "Anthropic"),
        );

        let (local, _) = self.discover();
        for h in &local {
            providers.insert(h.id.clone(), Self::native_provider_cap(&h.id, &h.name));
        }

        let ob_models = vec![
            model(
                "gemini-2.5-flash",
                "Gemini 2.5 Flash",
                "google",
                &["provider-default"],
                true,
            ),
            model(
                "gpt-5-mini",
                "GPT-5 mini",
                "openai",
                &["low", "medium", "high"],
                true,
            ),
            model(
                "claude-3-5-sonnet-latest",
                "Claude 3.5 Sonnet",
                "anthropic",
                &["provider-default"],
                true,
            ),
        ];
        let term_models = vec![model("none", "No model", "none", &["fixed"], false)];
        let fallback = vec![
            HarnessCapability {
                id: "openbrowser-code".into(),
                name: "OpenBrowser Code".into(),
                kind: "control-plane-adapter".into(),
                available: true,
                experimental: false,
                verification: None,
                profiles: self.discover_profiles("openbrowser-code", &ob_models),
                models: ob_models,
                permission_modes: vec![
                    PermissionMode {
                        id: "supervised".into(),
                        name: "Supervised".into(),
                        terminal: "approval-required".into(),
                    },
                    PermissionMode {
                        id: "auto-accept-edits".into(),
                        name: "Auto-accept edits".into(),
                        terminal: "approval-required".into(),
                    },
                    PermissionMode {
                        id: "auto".into(),
                        name: "Auto".into(),
                        terminal: "approval-required-no-provider-review".into(),
                    },
                    PermissionMode {
                        id: "full-access".into(),
                        name: "Full access".into(),
                        terminal: "no-approval".into(),
                    },
                ],
                supports: BTreeMap::from([
                    ("streaming".into(), false),
                    ("terminal_streaming".into(), true),
                    ("tools".into(), true),
                    ("approvals".into(), true),
                    ("subagents".into(), false),
                    ("images".into(), true),
                    ("terminal".into(), true),
                    ("worktrees".into(), true),
                    ("agent_run".into(), false),
                    ("native_auth".into(), false),
                ]),
                rate_limits: BTreeMap::from([(
                    "source".into(),
                    "provider-response-headers".into(),
                )]),
                execution: None,
                catalog: None,
            },
            HarnessCapability {
                id: "local-terminal".into(),
                name: "Local terminal".into(),
                kind: "terminal-only".into(),
                available: true,
                experimental: false,
                verification: None,
                profiles: self.discover_profiles("local-terminal", &term_models),
                models: term_models,
                permission_modes: vec![
                    PermissionMode {
                        id: "supervised".into(),
                        name: "Supervised".into(),
                        terminal: "approval-required".into(),
                    },
                    PermissionMode {
                        id: "full-access".into(),
                        name: "Full access".into(),
                        terminal: "no-approval".into(),
                    },
                ],
                supports: BTreeMap::from([
                    ("streaming".into(), false),
                    ("terminal_streaming".into(), true),
                    ("tools".into(), false),
                    ("approvals".into(), true),
                    ("subagents".into(), false),
                    ("images".into(), false),
                    ("terminal".into(), true),
                    ("worktrees".into(), false),
                    ("agent_run".into(), false),
                    ("native_auth".into(), false),
                ]),
                rate_limits: BTreeMap::from([("source".into(), "not-applicable".into())]),
                execution: None,
                catalog: None,
            },
        ];

        let mut all = local;
        all.extend(fallback);
        (all, providers)
    }

    pub fn resolve(
        &self,
        harness_id: &str,
        model_id: &str,
        effort_id: &str,
        permission_mode: &str,
    ) -> Result<AtomicHarnessSwitchResult, String> {
        self.resolve_with_profile(harness_id, None, model_id, effort_id, permission_mode)
    }

    pub fn resolve_with_profile(
        &self,
        harness_id: &str,
        profile_id: Option<&str>,
        model_id: &str,
        effort_id: &str,
        permission_mode: &str,
    ) -> Result<AtomicHarnessSwitchResult, String> {
        let (harnesses, providers) = self.capabilities_parts();
        resolve_selection_with_profile(
            &harnesses,
            &providers,
            harness_id,
            profile_id,
            model_id,
            effort_id,
            permission_mode,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn build_run_argv_with_profile(
        &self,
        harness_id: &str,
        profile_id: Option<&str>,
        model_id: &str,
        effort_id: &str,
        permission_mode: &str,
        prompt: &str,
        continue_session: Option<&str>,
        several_agents: bool,
    ) -> Result<HarnessInvocation, String> {
        self.build_run_argv_with_profile_and_mention_block(
            harness_id,
            profile_id,
            model_id,
            effort_id,
            permission_mode,
            prompt,
            None,
            continue_session,
            several_agents,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_run_argv_with_profile_and_mention_block(
        &self,
        harness_id: &str,
        profile_id: Option<&str>,
        model_id: &str,
        effort_id: &str,
        permission_mode: &str,
        prompt: &str,
        mention_block: Option<&str>,
        continue_session: Option<&str>,
        several_agents: bool,
    ) -> Result<HarnessInvocation, String> {
        validate_run_prompt(prompt)?;
        let harness_prompt = compose_harness_prompt_with_mention_block(prompt, mention_block)?;
        let resolved = self.resolve_with_profile(
            harness_id,
            profile_id,
            model_id,
            effort_id,
            permission_mode,
        )?;
        if !resolved
            .harness
            .supports
            .get("agent_run")
            .copied()
            .unwrap_or(false)
        {
            return Err("selected harness does not support agent runs".into());
        }
        let (_, binaries) = self.discover();
        let exe = binaries
            .get(harness_id)
            .ok_or_else(|| "selected local harness is not installed".to_string())?
            .clone();
        self.run_argv(
            exe,
            harness_id,
            model_id,
            effort_id,
            permission_mode,
            resolved.selection.profile_id.as_deref(),
            &harness_prompt,
            continue_session,
            false,
            several_agents,
        )
    }

    /// Builds the run arguments for a harness the caller already found, so the setup account
    /// check can reach an agent even when local discovery is off.
    #[allow(clippy::too_many_arguments)]
    pub fn build_run_argv_with_exe(
        &self,
        capability: &HarnessCapability,
        exe: &str,
        model_id: &str,
        effort_id: &str,
        permission_mode: &str,
        prompt: &str,
        continue_session: Option<&str>,
    ) -> Result<HarnessInvocation, String> {
        validate_run_prompt(prompt)?;
        let harness_prompt = compose_harness_prompt_with_mention_block(prompt, None)?;
        let providers = BTreeMap::new();
        let resolved = openbrowser_broker_core::capabilities::resolve_selection_with_profile(
            std::slice::from_ref(capability),
            &providers,
            &capability.id,
            None,
            model_id,
            effort_id,
            permission_mode,
        )?;
        if !resolved
            .harness
            .supports
            .get("agent_run")
            .copied()
            .unwrap_or(false)
        {
            return Err("selected harness does not support agent runs".into());
        }
        self.run_argv(
            exe.to_string(),
            &capability.id,
            model_id,
            effort_id,
            permission_mode,
            resolved.selection.profile_id.as_deref(),
            &harness_prompt,
            continue_session,
            true,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_argv(
        &self,
        exe: String,
        harness_id: &str,
        model_id: &str,
        effort_id: &str,
        permission_mode: &str,
        profile_id: Option<&str>,
        harness_prompt: &str,
        continue_session: Option<&str>,
        ephemeral: bool,
        several_agents: bool,
    ) -> Result<HarnessInvocation, String> {
        let active_profile =
            profile_id.filter(|p| !p.is_empty() && *p != "default" && profile_id_re().is_match(p));
        let argv: Vec<String> = match harness_id {
            "codex" => {
                let mut v = vec![exe, "exec".into()];
                if let Some(prof) = active_profile {
                    v.extend(["-p".into(), prof.into()]);
                }
                // `codex exec resume` rejects --color, so exec-level output flags stay
                // before the resume subcommand.
                v.extend(["--json".into(), "--color".into(), "never".into()]);
                if let Some(session) = continue_session {
                    // `codex exec resume` has no --sandbox or --approve-for-me flag of its
                    // own; the exec-level choice is inherited by the resumed thread.
                    match permission_mode {
                        "supervised" => v.extend(["-s".into(), "read-only".into()]),
                        "auto-accept-edits" => v.extend(["-s".into(), "workspace-write".into()]),
                        "auto" => v.push("--approve-for-me".into()),
                        "full-access" => {
                            v.push("--dangerously-bypass-approvals-and-sandbox".into())
                        }
                        _ => {}
                    }
                    v.extend(["resume".into(), session.to_string()]);
                }
                if ephemeral {
                    v.push("--ephemeral".into());
                }
                v.push("--skip-git-repo-check".into());
                if continue_session.is_none() {
                    // `codex exec resume` refuses both flags, so a resumed session keeps the
                    // choice it was created with and a changed switch starts a fresh one.
                    v.push(
                        if several_agents {
                            "--subagents"
                        } else {
                            "--no-subagents"
                        }
                        .into(),
                    );
                }
                if model_id != "default" {
                    v.extend(["-m".into(), model_id.into()]);
                }
                if !matches!(effort_id, "default" | "provider-default") {
                    v.extend(["-c".into(), format!("model_reasoning_effort={effort_id}")]);
                }
                if continue_session.is_none() {
                    match permission_mode {
                        "supervised" => v.extend(["-s".into(), "read-only".into()]),
                        "auto-accept-edits" => v.extend(["-s".into(), "workspace-write".into()]),
                        "auto" => v.push("--approve-for-me".into()),
                        "full-access" => {
                            v.push("--dangerously-bypass-approvals-and-sandbox".into())
                        }
                        _ => {}
                    }
                }
                v.extend(["--".to_string(), harness_prompt.to_string()]);
                v
            }
            "claude-code" => {
                let mut v = vec![
                    exe,
                    "-p".into(),
                    "--output-format".into(),
                    "stream-json".into(),
                    "--verbose".into(),
                    "--include-partial-messages".into(),
                ];
                if ephemeral {
                    v.push("--no-session-persistence".into());
                }
                if let Some(session) = continue_session {
                    v.extend(["--resume".into(), session.to_string()]);
                }
                v.extend(["--model".into(), model_id.into()]);
                if !matches!(effort_id, "default" | "provider-default") {
                    v.extend(["--effort".into(), effort_id.into()]);
                }
                match permission_mode {
                    "supervised" => v.extend([
                        "--permission-mode".into(),
                        "manual".into(),
                        "--permission-prompts".into(),
                        "none".into(),
                    ]),
                    "auto-accept-edits" => v.extend([
                        "--permission-mode".into(),
                        "acceptEdits".into(),
                        "--permission-prompts".into(),
                        "none".into(),
                    ]),
                    "auto" => v.extend([
                        "--permission-mode".into(),
                        "auto".into(),
                        "--permission-prompts".into(),
                        "none".into(),
                    ]),
                    "full-access" => v.push("--dangerously-skip-permissions".into()),
                    _ => {}
                }
                v.extend(["--".to_string(), harness_prompt.to_string()]);
                v
            }
            "opencode" => {
                let mut v = vec![exe, "run".into(), "--format".into(), "json".into()];
                if let Some(session) = continue_session {
                    v.extend(["--session".into(), session.to_string()]);
                }
                if model_id != "default" {
                    v.extend(["-m".into(), model_id.into()]);
                }
                if !matches!(effort_id, "default" | "provider-default") {
                    v.extend(["--variant".into(), effort_id.into()]);
                }
                if permission_mode == "full-access" {
                    v.push("--auto".into());
                }
                v.extend(["--".to_string(), harness_prompt.to_string()]);
                v
            }
            "cursor" => {
                let mut v = vec![
                    exe,
                    "-p".into(),
                    "--output-format".into(),
                    "stream-json".into(),
                    "--stream-partial-output".into(),
                ];
                if let Some(session) = continue_session {
                    v.extend(["--resume".into(), session.to_string()]);
                }
                v.extend(["--model".into(), cursor_model(model_id, effort_id)]);
                match permission_mode {
                    "supervised" => v.extend(["--sandbox".into(), "enabled".into()]),
                    "auto" => v.push("--auto-review".into()),
                    "full-access" => v.push("--yolo".into()),
                    _ => {}
                }
                v.extend(["--".to_string(), harness_prompt.to_string()]);
                v
            }
            _ => return Err("selected harness has no run adapter".into()),
        };
        deliver_prompt(harness_id, argv, cfg!(windows))
    }
}

#[cfg(test)]
#[path = "harnesses_tests.rs"]
mod agent_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use openbrowser_broker_core::response_contract::RESPONSE_FORMAT_CONTRACT_MARKER;
    use tempfile::TempDir;

    #[test]
    fn all_harness_adapters_deliver_same_response_contract_and_mask_display() {
        let home = TempDir::new().unwrap();
        let bin = home.path().join(".local/bin");
        fs::create_dir_all(&bin).unwrap();
        for name in ["codex", "claude", "opencode", "cursor-agent"] {
            let path = bin.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
            fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
            platform::make_executable(&path);
        }
        let registry = HarnessRegistry::new(None, home.path().to_path_buf(), true);
        let raw = "Summarize the checkout failures.";
        let expected = compose_harness_prompt_with_mention_block(raw, None).unwrap();
        let cases = [
            ("codex", "gpt-5.6-luna", "high", "supervised"),
            ("claude-code", "opus", "xhigh", "auto-accept-edits"),
            ("opencode", "default", "default", "full-access"),
            ("cursor", "claude-opus-4-8", "high", "auto"),
        ];
        for (harness_id, model_id, effort_id, permission_mode) in cases {
            let HarnessInvocation {
                argv,
                display_argv: display,
                stdin,
            } = registry
                .build_run_argv_with_profile(
                    harness_id,
                    None,
                    model_id,
                    effort_id,
                    permission_mode,
                    raw,
                    None,
                    false,
                )
                .expect(harness_id);
            let delivered = stdin.as_ref().unwrap_or(argv.last().unwrap());
            assert_eq!(delivered, &expected, "{harness_id}");
            assert_eq!(
                stdin.is_some(),
                cfg!(windows) && matches!(harness_id, "codex" | "claude-code"),
                "{harness_id}"
            );
            assert_eq!(
                display.last().map(String::as_str),
                Some("<prompt>"),
                "{harness_id}"
            );
            let rendered = display.join(" ");
            assert!(!rendered.contains(raw), "{harness_id}");
            assert!(
                !rendered.contains(RESPONSE_FORMAT_CONTRACT_MARKER),
                "{harness_id}"
            );
        }
    }

    fn built(program: &str) -> Vec<String> {
        [program, "exec", "--json", "--", "one\n\"two\" %PATH%"]
            .map(str::to_string)
            .to_vec()
    }

    #[test]
    fn windows_agents_read_the_prompt_from_standard_input() {
        let prompt = "one\n\"two\" %PATH%";
        for (harness_id, argv, display) in [
            (
                "codex",
                vec!["codex.cmd", "exec", "--json", "-"],
                vec!["codex.cmd", "exec", "--json", "<prompt>"],
            ),
            (
                "claude-code",
                vec!["codex.cmd", "exec", "--json"],
                vec!["codex.cmd", "exec", "--json", "<prompt>"],
            ),
        ] {
            let invocation = deliver_prompt(harness_id, built("codex.cmd"), true).unwrap();
            assert_eq!(invocation.argv, argv, "{harness_id}");
            assert_eq!(invocation.display_argv, display, "{harness_id}");
            assert_eq!(invocation.stdin.as_deref(), Some(prompt), "{harness_id}");
        }
    }

    #[test]
    fn windows_script_agents_without_standard_input_are_refused() {
        for harness_id in ["opencode", "cursor"] {
            for program in ["C:\\npm\\agent.cmd", "C:\\npm\\agent.BAT"] {
                let error = deliver_prompt(harness_id, built(program), true).unwrap_err();
                assert_eq!(
                    error,
                    "OpenBrowser cannot start this agent from its current installation. \
                     Install its Windows version and try again."
                );
            }
            let exe = deliver_prompt(harness_id, built("C:\\bin\\agent.exe"), true).unwrap();
            assert_eq!(exe.argv, built("C:\\bin\\agent.exe"));
            assert_eq!(exe.stdin, None);
        }
    }

    #[test]
    fn mac_and_linux_argv_is_unchanged() {
        let invocation = deliver_prompt("codex", built("codex"), false).unwrap();
        assert_eq!(invocation.argv, built("codex"));
        assert_eq!(invocation.stdin, None);
    }
}
