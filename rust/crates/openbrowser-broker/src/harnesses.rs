use openbrowser_broker_core::capabilities::{
    resolve_selection, validate_run_prompt, AtomicHarnessSwitchResult, Effort, HarnessCapability,
    ModelCapability, PermissionMode, ProviderCapability,
};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_CONFIGURED_MODELS: usize = 40;
pub const ORCA_REFERENCE: &str = "orca@b53df22043f375832ffdddb5fee9483dcb5bcf39";

fn model_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._:/+\-\[\]]{0,119}$").unwrap())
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

fn model(id: &str, name: &str, provider: &str, effort_ids: &[&str], image_support: bool) -> ModelCapability {
    ModelCapability {
        id: id.into(),
        name: name.into(),
        provider: provider.into(),
        efforts: efforts(effort_ids),
        image_support,
    }
}

pub struct HarnessRegistry {
    #[allow(dead_code)]
    pub config_path: Option<PathBuf>,
    pub home: PathBuf,
    pub discover_local: bool,
    pub provider_config: Value,
    pub shell_path: Option<String>,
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
            config_path,
            home,
            discover_local,
            provider_config,
            shell_path: None,
        }
    }

    pub fn set_shell_path(&mut self, path: Option<String>) {
        self.shell_path = path;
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

    fn read_config_file(&self, relative: &str) -> Option<Value> {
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
            serde_json::from_str(&text).ok()
        }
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
                for rel in [".claude/settings.json", ".claude/settings.local.json", ".claude.json"] {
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
                if let Some(cfg) = self.read_config_file(".config/opencode/opencode.json") {
                    add(cfg.get("model").and_then(Value::as_str));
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

    fn is_executable(path: &Path) -> bool {
        fs::metadata(path)
            .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
            .unwrap_or(false)
    }

    pub fn find_executable(&self, harness_id: &str, command: &str) -> Option<String> {
        let env_key = format!(
            "OPENBROWSER_BROKER_{}_BIN",
            harness_id.to_ascii_uppercase().replace('-', "_")
        );
        if let Ok(override_val) = std::env::var(&env_key) {
            let trimmed = override_val.trim();
            if trimmed.is_empty() {
                return None;
            }
            let p = PathBuf::from(trimmed);
            if p.is_absolute() && Self::is_executable(&p) {
                return Some(p.to_string_lossy().to_string());
            }
            return None;
        }
        let mut dirs = vec![
            self.home.join(".local/bin"),
            self.home.join(".cargo/bin"),
            self.home.join("bin"),
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/usr/local/bin"),
        ];
        if let Some(ref sp) = self.shell_path {
            for seg in sp.split(':') {
                if !seg.trim().is_empty() {
                    dirs.push(PathBuf::from(seg));
                }
            }
        }
        if let Ok(path_env) = std::env::var("PATH") {
            for seg in path_env.split(':') {
                if !seg.trim().is_empty() {
                    dirs.push(PathBuf::from(seg));
                }
            }
        }
        for dir in dirs {
            let cand = dir.join(command);
            if Self::is_executable(&cand) {
                return Some(cand.to_string_lossy().to_string());
            }
        }
        None
    }

    fn local_catalog(&self, harness_id: &str) -> Vec<ModelCapability> {
        let configured = self.configured_models(harness_id);
        let mut models = Vec::new();
        match harness_id {
            "codex" => {
                let eff = &["minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent"];
                for cid in &configured {
                    models.push(model(cid, cid, "codex", eff, false));
                }
                for (id, label, e) in [
                    ("gpt-5.6-sol", "GPT-5.6 Sol", &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"][..]),
                    ("gpt-5.6-terra", "GPT-5.6 Terra", &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"][..]),
                    ("gpt-5.6-luna", "GPT-5.6 Luna", &["minimal", "low", "medium", "high", "xhigh", "max"][..]),
                    ("gpt-5.5", "GPT-5.5", &["minimal", "low", "medium", "high", "xhigh"][..]),
                    ("gpt-5.2-codex", "GPT-5.2 Codex", &["minimal", "low", "medium", "high", "xhigh"][..]),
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
                for (id, label) in [("fable", "Fable"), ("opus", "Opus"), ("sonnet", "Sonnet"), ("haiku", "Haiku")] {
                    if !configured.iter().any(|c| c == id) {
                        models.push(model(id, label, "claude-code", eff, false));
                    }
                }
            }
            "opencode" => {
                let eff = &["default", "none", "minimal", "low", "medium", "high", "xhigh", "max"];
                for cid in &configured {
                    models.push(model(cid, cid, "opencode", eff, false));
                }
                if !configured.iter().any(|c| c == "default") {
                    models.insert(0, model("default", "OpenCode default", "opencode", eff, false));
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
                PermissionMode { id: "supervised".into(), name: "Read-only".into(), terminal: "cli-read-only".into() },
                PermissionMode { id: "auto-accept-edits".into(), name: "Workspace write".into(), terminal: "cli-workspace-write".into() },
                PermissionMode { id: "auto".into(), name: "Auto review".into(), terminal: "cli-auto-review".into() },
                full,
            ],
            "claude-code" => vec![
                PermissionMode { id: "supervised".into(), name: "Manual".into(), terminal: "cli-permission-prompts-denied".into() },
                PermissionMode { id: "auto-accept-edits".into(), name: "Accept edits".into(), terminal: "cli-accept-edits".into() },
                PermissionMode { id: "auto".into(), name: "Auto".into(), terminal: "cli-auto".into() },
                full,
            ],
            "cursor" => vec![
                PermissionMode { id: "supervised".into(), name: "Sandboxed".into(), terminal: "cli-sandbox".into() },
                PermissionMode { id: "auto".into(), name: "Auto-review".into(), terminal: "cli-auto-review".into() },
                full,
            ],
            _ => vec![
                PermissionMode { id: "supervised".into(), name: "CLI policy".into(), terminal: "cli-default-policy".into() },
                full,
            ],
        }
    }

    pub fn discover(&self) -> (Vec<HarnessCapability>, BTreeMap<String, String>) {
        if !self.discover_local {
            return (Vec::new(), BTreeMap::new());
        }
        let mut harnesses = Vec::new();
        let mut binaries = BTreeMap::new();
        for (id, name, cmd) in [
            ("codex", "Codex", "codex"),
            ("claude-code", "Claude Code", "claude"),
            ("opencode", "OpenCode", "opencode"),
            ("cursor", "Cursor", "cursor-agent"),
        ] {
            if let Some(exe) = self.find_executable(id, cmd) {
                let models = self.local_catalog(id);
                if models.is_empty() {
                    continue;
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
                ] {
                    supports.insert(k.into(), v);
                }
                harnesses.push(HarnessCapability {
                    id: id.into(),
                    name: name.into(),
                    kind: "local-code-agent".into(),
                    available: true,
                    experimental: id != "codex",
                    verification: Some(json!({
                        "adapter": if id == "codex" { "fixture-run-verified" } else { "cli-help-and-parser-verified" },
                        "authenticated_run_verified": false,
                    })),
                    models,
                    permission_modes: Self::permission_modes(id),
                    supports,
                    rate_limits: BTreeMap::from([("source".into(), "harness-json-events-if-reported".into())]),
                    execution: Some(BTreeMap::from([
                        ("adapter".into(), format!("{id}-json-stream")),
                        ("prompt_transport".into(), "argv".into()),
                    ])),
                    catalog: Some(json!({
                        "source": "local-config-and-orca-reference",
                        "reference": ORCA_REFERENCE,
                        "configured_models": self.configured_models(id),
                    })),
                });
                binaries.insert(id.into(), exe);
            }
        }
        (harnesses, binaries)
    }

    pub fn capabilities_parts(&self) -> (Vec<HarnessCapability>, BTreeMap<String, ProviderCapability>) {
        let mut providers = BTreeMap::new();
        providers.insert("google".into(), self.provider_cap("google", "Google"));
        providers.insert("openai".into(), self.provider_cap("openai", "OpenAI"));
        providers.insert("anthropic".into(), self.provider_cap("anthropic", "Anthropic"));

        let (local, _) = self.discover();
        for h in &local {
            providers.insert(h.id.clone(), Self::native_provider_cap(&h.id, &h.name));
        }

        let fallback = vec![
            HarnessCapability {
                id: "openbrowser-code".into(),
                name: "OpenBrowser Code".into(),
                kind: "control-plane-adapter".into(),
                available: true,
                experimental: false,
                verification: None,
                models: vec![
                    model("gemini-2.5-flash", "Gemini 2.5 Flash", "google", &["provider-default"], true),
                    model("gpt-5-mini", "GPT-5 mini", "openai", &["low", "medium", "high"], true),
                    model("claude-3-5-sonnet-latest", "Claude 3.5 Sonnet", "anthropic", &["provider-default"], true),
                ],
                permission_modes: vec![
                    PermissionMode { id: "supervised".into(), name: "Supervised".into(), terminal: "approval-required".into() },
                    PermissionMode { id: "auto-accept-edits".into(), name: "Auto-accept edits".into(), terminal: "approval-required".into() },
                    PermissionMode { id: "auto".into(), name: "Auto".into(), terminal: "approval-required-no-provider-review".into() },
                    PermissionMode { id: "full-access".into(), name: "Full access".into(), terminal: "no-approval".into() },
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
                rate_limits: BTreeMap::from([("source".into(), "provider-response-headers".into())]),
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
                models: vec![model("none", "No model", "none", &["fixed"], false)],
                permission_modes: vec![
                    PermissionMode { id: "supervised".into(), name: "Supervised".into(), terminal: "approval-required".into() },
                    PermissionMode { id: "full-access".into(), name: "Full access".into(), terminal: "no-approval".into() },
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
        let (harnesses, providers) = self.capabilities_parts();
        resolve_selection(
            &harnesses,
            &providers,
            harness_id,
            model_id,
            effort_id,
            permission_mode,
        )
    }

    pub fn build_run_argv(
        &self,
        harness_id: &str,
        model_id: &str,
        effort_id: &str,
        permission_mode: &str,
        prompt: &str,
    ) -> Result<(Vec<String>, Vec<String>), String> {
        validate_run_prompt(prompt)?;
        let resolved = self.resolve(harness_id, model_id, effort_id, permission_mode)?;
        if !resolved.harness.supports.get("agent_run").copied().unwrap_or(false) {
            return Err("selected harness does not support agent runs".into());
        }
        let (_, binaries) = self.discover();
        let exe = binaries
            .get(harness_id)
            .ok_or_else(|| "selected local harness is not installed".to_string())?
            .clone();
        let argv: Vec<String> = match harness_id {
            "codex" => {
                let mut v = vec![exe, "exec".into(), "--json".into(), "--color".into(), "never".into(), "--ephemeral".into()];
                if permission_mode != "full-access" {
                    v.push("--no-subagents".into());
                }
                if model_id != "default" {
                    v.extend(["-m".into(), model_id.into()]);
                }
                if !matches!(effort_id, "default" | "provider-default") {
                    v.extend(["-c".into(), format!("model_reasoning_effort={effort_id}")]);
                }
                match permission_mode {
                    "supervised" => v.extend(["-s".into(), "read-only".into()]),
                    "auto-accept-edits" => v.extend(["-s".into(), "workspace-write".into()]),
                    "auto" => v.push("--approve-for-me".into()),
                    "full-access" => v.push("--dangerously-bypass-approvals-and-sandbox".into()),
                    _ => {}
                }
                v.extend(["--".into(), prompt.into()]);
                v
            }
            "claude-code" => {
                let mut v = vec![
                    exe, "-p".into(), "--output-format".into(), "stream-json".into(),
                    "--verbose".into(), "--include-partial-messages".into(),
                    "--no-session-persistence".into(), "--model".into(), model_id.into(),
                ];
                if !matches!(effort_id, "default" | "provider-default") {
                    v.extend(["--effort".into(), effort_id.into()]);
                }
                match permission_mode {
                    "supervised" => v.extend(["--permission-mode".into(), "manual".into(), "--permission-prompts".into(), "none".into()]),
                    "auto-accept-edits" => v.extend(["--permission-mode".into(), "acceptEdits".into(), "--permission-prompts".into(), "none".into()]),
                    "auto" => v.extend(["--permission-mode".into(), "auto".into(), "--permission-prompts".into(), "none".into()]),
                    "full-access" => v.push("--dangerously-skip-permissions".into()),
                    _ => {}
                }
                v.extend(["--".into(), prompt.into()]);
                v
            }
            "opencode" => {
                let mut v = vec![exe, "run".into(), "--format".into(), "json".into()];
                if model_id != "default" {
                    v.extend(["-m".into(), model_id.into()]);
                }
                if !matches!(effort_id, "default" | "provider-default") {
                    v.extend(["--variant".into(), effort_id.into()]);
                }
                if permission_mode == "full-access" {
                    v.push("--auto".into());
                }
                v.extend(["--".into(), prompt.into()]);
                v
            }
            "cursor" => {
                let mut v = vec![
                    exe, "-p".into(), "--output-format".into(), "stream-json".into(),
                    "--stream-partial-output".into(), "--model".into(), model_id.into(),
                ];
                match permission_mode {
                    "supervised" => v.extend(["--sandbox".into(), "enabled".into()]),
                    "auto" => v.push("--auto-review".into()),
                    "full-access" => v.push("--yolo".into()),
                    _ => {}
                }
                v.extend(["--".into(), prompt.into()]);
                v
            }
            _ => return Err("selected harness has no run adapter".into()),
        };
        let mut display = argv.clone();
        if let Some(last) = display.last_mut() {
            *last = "<prompt>".into();
        }
        Ok((argv, display))
    }
}
