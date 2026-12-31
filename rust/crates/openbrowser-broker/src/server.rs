use crate::accounts::{self, Account};
use crate::auth::{self, AuthManager};
use crate::connectors::{self, ConfigureRequest, ConnectorStore, KeyCheck};
use crate::harnesses::HarnessRegistry;
use crate::imports::HarnessImportManager;
use crate::platform;
use crate::projects::{ProjectManager, FOLDER_MISSING, MAX_SNAPSHOTS_PER_PROJECT};
use crate::remote_transport::{open_remote_client, RemoteAuth, RemoteClient, RemoteRequestFailure};
use crate::secrets::{default_secret_store, SecretStore};
use crate::skills::{pinned_digest, SkillInstaller};
use crate::state_stores::{
    forget_old_runs, run_record_active, ContinuedSession, ParityDomainStore, SettingsAndMcpStore,
    TabActionAuditLedger, ThreadAndQueueStore,
};
use crate::store::{
    constant_time_eq, ensure_private_dir, load_or_create_host_id, new_id, now_ms, read_versioned,
    token_urlsafe, write_atomic_0600, write_versioned, BrokerLock, EventStore, OutboxStore,
    SessionStore, DEFAULT_MAX_JOURNAL_BYTES,
};
use crate::terminal::{
    check_program, normalize_timeout_seconds, Launch, OnExit, OnOutput, TerminalManager,
    SAFE_RUN_ENV_KEYS,
};
use crate::tls::TlsServerMaterial;
use async_tungstenite::tokio::accept_hdr_async;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use futures_util::StreamExt;
use openbrowser_broker_core::capabilities::{
    atomic_switch_harness, atomic_switch_harness_with_profile, default_selection_for_harness,
    intersect_permission_mode, resolve_selection, Selection, MAX_RUN_PROMPT_BYTES,
};
use openbrowser_broker_core::mention_context::{
    compose_mention_context_block, mention_context_summary, mention_context_to_value,
    parse_mention_context, pick_mention_nonce, redact_mention_context, scan_mention_tab_ids,
    MentionContextEntry, MentionScope,
};
use openbrowser_broker_core::output::Format;
use openbrowser_broker_core::protocol::{
    canonical_json, error_response, is_loopback_host, ok_response, sha256_hex, EVENT_PAGE_BYTES,
    MAX_MESSAGE_BYTES, PROTOCOL_VERSION, SCHEMA_VERSION,
};
use openbrowser_broker_core::queue::ThreadDraft;
use openbrowser_broker_core::redaction::Redactor;
use openbrowser_broker_core::remote_policy::{
    authorize_remote_rpc, remote_proof, validate_remote_permission_mode, verify_remote_proof,
    RemoteAuthParams, REMOTE_PROTOCOL_VERSION,
};
use openbrowser_broker_core::response_contract::RESPONSE_FORMAT_CONTRACT_SEPARATOR;
use openbrowser_broker_core::shell_env::{ShellEnvLoader, ShellEnvSnapshot};
use openbrowser_broker_core::stream_parser::{
    bounded_json_text, json_char_bytes, json_string_bytes, normalise_subagent_status, tail_chars,
    truncate_chars, ErrorText, HarnessStreamParser, MAX_RUN_ASSISTANT_BYTES,
    MAX_RUN_ASSISTANT_CHARS, MAX_RUN_ASSISTANT_JSON_BYTES, MAX_RUN_SUBAGENTS,
    MAX_RUN_SUBAGENTS_JSON_BYTES, MAX_RUN_SUBAGENT_STEPS_JSON_BYTES, MAX_RUN_TOOLS,
    MAX_RUN_TOOLS_JSON_BYTES, MAX_SUBAGENT_STEPS, MAX_SUBAGENT_STEP_TEXT_CHARS,
    MAX_SUBAGENT_STEP_TOOL_CALLS, MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS, MAX_TOOL_SUMMARY_CHARS,
};
use openbrowser_broker_core::tab_audit::TabAuditValidationError;
use openbrowser_broker_core::workspace_stores::{BoardMoveCommand, BoardState, PluginManifest};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, Mutex, Notify};
use tokio_rustls::TlsAcceptor;
use tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tungstenite::protocol::frame::coding::CloseCode;
use tungstenite::protocol::CloseFrame;
use tungstenite::Message;

/// The broker's own home counts as the person's real home only when nobody named a home
/// folder for it. A check or another sandbox names one with `OPENBROWSER_BROKER_HOME`, and
/// the native host then sets `HOME` to that same folder for the broker and its programs.
pub fn home_is_real(os_home: Option<PathBuf>, harness_home: &Path, named_home: bool) -> bool {
    !named_home && os_home.is_some_and(|home| home == harness_home)
}

pub const PAIRING_RENEWAL_FILENAME: &str = "pairing-renew.json";
pub const MAX_PAIRING_TTL_MS: i64 = 15 * 60 * 1000;

pub fn write_pairing_renewal(data_dir: &Path, ttl_seconds: i64) -> Result<Value, String> {
    ensure_private_dir(data_dir)?;
    let ttl_ms = ttl_seconds.clamp(30, MAX_PAIRING_TTL_MS / 1000) * 1000;
    let created = now_ms();
    let data = json!({
        "request_id": new_id(),
        "pairing_code": token_urlsafe(18),
        "created_at_ms": created,
        "expires_at_ms": created + ttl_ms,
    });
    write_versioned(&data_dir.join(PAIRING_RENEWAL_FILENAME), &data)?;
    Ok(data)
}

pub struct BrokerConfig {
    pub data_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub extension_id: String,
    pub pairing_secret: String,
    pub provider_config: Option<PathBuf>,
    pub harness_home: PathBuf,
    pub discover_local_harnesses: bool,
    pub skill_source_root: PathBuf,
    pub skill_target_roots: Vec<PathBuf>,
    pub pairing_ttl_seconds: i64,
    pub auto_import: Option<bool>,
    pub tls: Option<TlsServerMaterial>,
}

struct ClientHandle {
    /// Tells apart two connections of the same page.
    connection: String,
    tx: mpsc::UnboundedSender<Message>,
}

struct RemoteLink {
    host_id: String,
    route_id: String,
    device_id: String,
    permission_ceiling: String,
    client: RemoteClient,
}

struct RemotePeerConnection {
    device_id: String,
    tx: mpsc::UnboundedSender<Message>,
}

type SharedState = Arc<Mutex<BrokerState>>;
const MAX_LISTED_TOOLS_BYTES: usize = 512 * 1024;
/// Leaves room for the response envelope and for replaced secrets.
const AGENT_SESSIONS_PAYLOAD_BYTES: usize = MAX_MESSAGE_BYTES - 65_536;
/// How much output of one command is sent while it runs.
const MAX_LIVE_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

type SharedTerminals = Arc<Mutex<TerminalManager>>;
type RpcFuture = Pin<Box<dyn Future<Output = Result<Value, (String, String)>> + Send>>;

pub struct BrokerState {
    pub config: BrokerConfig,
    _lock: BrokerLock,
    pub host_id: String,
    pub pairing_secret: String,
    pub pairing_generation: i64,
    pub pairing_expires_at_ms: i64,
    pub pairing_request_id: Option<String>,
    pub allowed_origins: BTreeSet<String>,
    pub allowed_hosts: BTreeSet<String>,
    pub redactor: Redactor,
    pub events: EventStore,
    pub outbox: OutboxStore,
    pub sessions: SessionStore,
    pub secrets: Box<dyn SecretStore>,
    pub accounts: BTreeMap<String, Account>,
    pub shell_env: ShellEnvSnapshot,
    pub is_real_home: bool,
    pub auto_prepare: bool,
    pub registry: HarnessRegistry,
    pub auth: AuthManager,
    pub tab_audits: TabActionAuditLedger,
    pub threads: ThreadAndQueueStore,
    pub projects: ProjectManager,
    pub imports: HarnessImportManager,
    pub settings: SettingsAndMcpStore,
    pub skills: SkillInstaller,
    pub domain: ParityDomainStore,
    pub connectors: ConnectorStore,
    pub selections: HashMap<String, Selection>,
    clients: HashMap<String, ClientHandle>,
    remote_links: HashMap<String, RemoteLink>,
    remote_peer_connections: HashMap<String, RemotePeerConnection>,
    browser_waiters: HashMap<String, oneshot::Sender<Value>>,
    auth_failures: HashMap<String, Vec<i64>>,
    prepare_in_flight: bool,
    last_auto_prepare_ms: Option<i64>,
    /// Agents whose installer is running right now, so a second click starts nothing.
    pub installs: BTreeSet<String>,
    /// Agents whose sign-in command is running right now. Cancel wakes the waiting task.
    pub sign_ins: HashMap<String, Arc<Notify>>,
}

impl BrokerState {
    pub fn open(config: BrokerConfig) -> Result<(SharedState, SharedTerminals), String> {
        if !is_loopback_host(&config.host) && config.tls.is_none() {
            return Err("non-loopback broker binding requires --tls-cert and --tls-key".into());
        }
        ensure_private_dir(&config.data_dir)?;
        let lock = BrokerLock::acquire(&config.data_dir)?;
        let stopped_installs = crate::setup::reconcile_installs(&config.data_dir);
        if !stopped_installs.is_empty() {
            eprintln!(
                "ended installers left by an earlier broker: {}",
                stopped_installs.join(", ")
            );
        }
        let host_id = load_or_create_host_id(&config.data_dir.join("host.json"))?;

        let mut redactor = Redactor::new();
        redactor.add_secret(&config.pairing_secret);

        let max_journal_bytes = std::env::var("OPENBROWSER_BROKER_MAX_JOURNAL_BYTES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_JOURNAL_BYTES);

        let mut events = EventStore::open(config.data_dir.join("events.jsonl"), max_journal_bytes)?;
        crate::python_data::upgrade(&config.data_dir, &events)?;
        let mut outbox = OutboxStore::rebuild(&events);
        if let Err(reason) = outbox.fail_interrupted(&mut events) {
            eprintln!("interrupted actions stay marked as running: {reason}");
        }
        let tab_audits = TabActionAuditLedger::rebuild(&events);
        let sessions = SessionStore::open(config.data_dir.join("sessions.json"))?;
        let secrets = default_secret_store(&config.data_dir)?;
        let accounts = accounts::load_accounts(&config.data_dir);
        accounts::reconcile_runtime(&config.data_dir);
        let is_real_home = home_is_real(
            dirs::home_dir(),
            &config.harness_home,
            std::env::var_os("OPENBROWSER_BROKER_HOME").is_some(),
        );
        let auto_prepare = std::env::var("OPENBROWSER_BROKER_AUTO_PREPARE")
            .map(|value| {
                !matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(is_real_home);
        let shell_env = ShellEnvLoader::for_home(config.harness_home.clone(), is_real_home).load();
        shell_env.register_secrets(&mut redactor);
        let mut registry = HarnessRegistry::new(
            config.provider_config.clone(),
            config.harness_home.clone(),
            config.discover_local_harnesses,
        );
        registry.set_shell_path(Some(shell_env.resolved_path()));
        registry.set_env_keys(shell_env.env.keys().cloned().collect());

        // Preload stored secrets into redactor before any event append.
        for agent in crate::setup::AGENTS {
            if let Ok(Some(value)) = secrets.get(&accounts::secret_account(agent.id)) {
                redactor.add_secret(&value);
                if let Ok(fields) = serde_json::from_str::<BTreeMap<String, String>>(&value) {
                    for secret in fields.values() {
                        redactor.add_secret(secret);
                    }
                }
            }
        }
        for provider in ["google", "openai", "anthropic"] {
            for acc in [
                format!("api-key:{provider}"),
                format!("oauth:{provider}:tokens"),
            ] {
                if let Ok(Some(val)) = secrets.get(&acc) {
                    redactor.add_secret(&val);
                    if let Ok(parsed) = serde_json::from_str::<Value>(&val) {
                        if let Some(at) = parsed.get("access_token").and_then(Value::as_str) {
                            redactor.add_secret(at);
                        }
                        if let Some(rt) = parsed.get("refresh_token").and_then(Value::as_str) {
                            redactor.add_secret(rt);
                        }
                    }
                }
            }
        }

        let (connectors, repair) = ConnectorStore::open(
            config.data_dir.join("connectors.json"),
            secrets.as_ref(),
            &mut redactor,
        )?;
        for id in &repair.moved {
            eprintln!("connector {id}: moved its saved key to the secret store");
        }
        for id in &repair.dropped {
            eprintln!("connector {id}: its saved key could not be moved and was removed");
        }

        let mut terminals = TerminalManager::open(config.data_dir.join("terminals.json"))?;
        for record in terminals.reconcile()? {
            let record = redactor.redact_value(&json!(record));
            if let Err(reason) = events.append("terminal.reconciled", record) {
                eprintln!("an interrupted command was not recorded: {reason}");
            }
        }
        if let Err(reason) = cancel_unresolved_approvals(&mut events, &terminals) {
            eprintln!("old approval requests stay open: {reason}");
        }

        let mut threads = ThreadAndQueueStore::open(&config.data_dir)?;
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let projects = ProjectManager::open(cwd, &config.data_dir)?;
        let imports = HarnessImportManager::open(
            config.data_dir.join("imports"),
            config.harness_home.clone(),
            config.auto_import,
        )?;
        let settings = SettingsAndMcpStore::open(&config.data_dir, config.harness_home.clone())?;
        let skills = SkillInstaller::new(
            config.skill_source_root.clone(),
            config.data_dir.join("receipts"),
            config.skill_target_roots.clone(),
            pinned_digest(|name| std::env::var(name).ok()),
        );
        if is_real_home {
            let _ = skills.ensure_installed();
        }
        let mut domain = ParityDomainStore::open(&config.data_dir)?;
        // EX32 restart reconciliation: an orchestrator worker left active at broker
        // shutdown must not keep a child run active or a child thread working.
        let reconcile_now = now_ms();
        let mut reconciled_run_ids: Vec<String> = Vec::new();
        for orch in domain.orchestrators.values() {
            for worker in &orch.workers {
                if worker.error.as_deref() != Some("broker restarted before worker completed") {
                    continue;
                }
                if let Some(run_id) = worker.run_id.as_deref() {
                    let active = domain
                        .runs
                        .get(run_id)
                        .map(run_record_active)
                        .unwrap_or(false);
                    if active {
                        let prior = domain
                            .runs
                            .get(run_id)
                            .cloned()
                            .unwrap_or_else(|| json!({}));
                        let terminal_snapshot = worker
                            .terminal_id
                            .as_deref()
                            .and_then(|tid| terminals.records.get(tid));
                        let mut rec = finalize_run_record(&prior, terminal_snapshot, "failed");
                        rec["error"] = json!("broker restarted before worker completed");
                        rec["updated_at_ms"] = json!(reconcile_now);
                        domain.runs.insert(run_id.to_string(), rec);
                        reconciled_run_ids.push(run_id.to_string());
                    }
                }
                if let Some(thread) = threads.threads.get_mut(&worker.thread_id) {
                    if matches!(thread.status.as_str(), "active" | "working") {
                        thread.status = "settled".into();
                        thread.updated_at_ms = reconcile_now;
                    }
                }
            }
        }
        if !reconciled_run_ids.is_empty() {
            let ids: Vec<&str> = reconciled_run_ids.iter().map(String::as_str).collect();
            let _ = domain.save_runs(&ids);
        }
        if !reconciled_run_ids.is_empty() || !domain.orchestrators.is_empty() {
            let _ = threads.save();
        }

        let interrupted = fail_interrupted_runs(&mut domain, &mut threads, &terminals, &mut events);
        if let Err(reason) = interrupted {
            eprintln!("interrupted agent runs were not all recorded: {reason}");
        }

        let pairing_ttl_ms = config.pairing_ttl_seconds.clamp(30, 900) * 1000;
        let pairing_path = config.data_dir.join("pairing.json");
        let mut pairing_secret = config.pairing_secret.clone();
        let mut pairing_generation = 0i64;
        let mut pairing_expires_at_ms = now_ms() + pairing_ttl_ms;
        let mut pairing_request_id: Option<String> = None;

        if let Ok((_, Some(saved))) = read_versioned(&pairing_path) {
            if let Some(exp) = saved.get("expires_at_ms").and_then(Value::as_i64) {
                pairing_expires_at_ms = exp;
            }
            if let Some(gen) = saved.get("generation").and_then(Value::as_i64) {
                pairing_generation = gen;
            }
            pairing_request_id = saved
                .get("request_id")
                .and_then(Value::as_str)
                .map(str::to_string);
            if let Some(sec) = saved
                .get("secret")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                pairing_secret = sec.to_string();
                redactor.add_secret(sec);
            }
        } else {
            let _ = write_versioned(
                &pairing_path,
                &json!({
                    "expires_at_ms": pairing_expires_at_ms,
                    "generation": pairing_generation,
                    "request_id": pairing_request_id,
                    "secret": pairing_secret,
                }),
            );
        }

        let mut allowed_origins = BTreeSet::new();
        allowed_origins.insert(format!("chrome-extension://{}", config.extension_id));
        let mut allowed_hosts = BTreeSet::new();
        allowed_hosts.insert(format!("{}:{}", config.host, config.port));
        allowed_hosts.insert(format!("localhost:{}", config.port));

        let state = BrokerState {
            config,
            _lock: lock,
            host_id,
            pairing_secret,
            pairing_generation,
            pairing_expires_at_ms,
            pairing_request_id,
            allowed_origins,
            allowed_hosts,
            redactor,
            events,
            outbox,
            sessions,
            secrets,
            accounts,
            shell_env,
            is_real_home,
            auto_prepare,
            registry,
            auth: AuthManager::new(),
            tab_audits,
            threads,
            projects,
            imports,
            settings,
            skills,
            domain,
            connectors,
            selections: HashMap::new(),
            clients: HashMap::new(),
            remote_links: HashMap::new(),
            remote_peer_connections: HashMap::new(),
            browser_waiters: HashMap::new(),
            auth_failures: HashMap::new(),
            prepare_in_flight: false,
            last_auto_prepare_ms: None,
            installs: BTreeSet::new(),
            sign_ins: HashMap::new(),
        };

        Ok((Arc::new(Mutex::new(state)), Arc::new(Mutex::new(terminals))))
    }

    pub fn refresh_pairing_renewal(&mut self) {
        let path = self.config.data_dir.join(PAIRING_RENEWAL_FILENAME);
        if !path.exists() || path.is_symlink() {
            return;
        }
        let Ok((_, Some(data))) = read_versioned(&path) else {
            return;
        };
        let Some(req_id) = data.get("request_id").and_then(Value::as_str) else {
            return;
        };
        if self.pairing_request_id.as_deref() == Some(req_id) {
            return;
        }
        let Some(code) = data
            .get("pairing_code")
            .and_then(Value::as_str)
            .filter(|s| s.len() >= 20)
        else {
            return;
        };
        let created = data
            .get("created_at_ms")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let expires = data
            .get("expires_at_ms")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let now = now_ms();
        if created > now
            || expires <= now
            || expires <= created
            || expires - created > MAX_PAIRING_TTL_MS
        {
            return;
        }
        self.pairing_request_id = Some(req_id.to_string());
        self.pairing_secret = code.to_string();
        self.pairing_expires_at_ms = expires;
        self.pairing_generation += 1;
        self.redactor.add_secret(code);
        let _ = write_versioned(
            &self.config.data_dir.join("pairing.json"),
            &json!({
                "expires_at_ms": self.pairing_expires_at_ms,
                "generation": self.pairing_generation,
                "request_id": self.pairing_request_id,
                "secret": self.pairing_secret,
            }),
        );
    }

    pub fn emit_event(&mut self, event_type: &str, payload: Value) -> Result<Value, String> {
        let redacted = self.redactor.redact_value(&payload);
        let ev = self.events.append(event_type, redacted)?;
        let encoded = canonical_json(&ev);
        for handle in self.clients.values() {
            let _ = handle.tx.send(Message::Text(encoded.clone().into()));
        }
        if !self.remote_peer_connections.is_empty() {
            let remote = json!({
                "v": PROTOCOL_VERSION,
                "schema": SCHEMA_VERSION,
                "type": "remote.event",
                "payload": {"event": ev},
            });
            let remote_encoded = canonical_json(&remote);
            if remote_encoded.len() <= MAX_MESSAGE_BYTES {
                for connection in self.remote_peer_connections.values() {
                    let _ = connection
                        .tx
                        .send(Message::Text(remote_encoded.clone().into()));
                }
            }
        }
        Ok(ev)
    }

    /// Records that an effect is about to happen. When this fails, it must not happen. Returns
    /// the earlier result when the same effect already happened.
    fn begin_effect(
        &mut self,
        effect_type: &str,
        key: &str,
        payload: Value,
    ) -> Result<Option<Value>, (String, String)> {
        if self.outbox.started_with_other_values(key, &payload) {
            return Err((
                "invalid_request".into(),
                "this action was started with other values".into(),
            ));
        }
        let entry = self
            .outbox
            .next_start(effect_type, key, payload)
            .map_err(|reason| ("retryable".to_string(), reason))?;
        let Some(entry) = entry else {
            return Ok(self.outbox.finished(key));
        };
        let event = self.emit_event("effect.started", entry).map_err(map_err)?;
        self.outbox.apply(&event["payload"]);
        Ok(None)
    }

    fn provider_settings(&self, provider: &str) -> Result<Value, (String, String)> {
        let settings = self.capabilities_payload()["providers"][provider].take();
        match settings.is_null() {
            true => Err(("invalid_request".into(), "unknown provider".into())),
            false => Ok(settings),
        }
    }

    /// Records how an effect ended and passes its result on.
    fn end_effect(
        &mut self,
        key: &str,
        result: Result<Value, (String, String)>,
    ) -> Result<Value, (String, String)> {
        let (name, reason) = match &result {
            Ok(_) => ("effect.succeeded", None),
            Err((_, reason)) => ("effect.failed", Some(reason.as_str())),
        };
        let end = match (&result, reason) {
            (Ok(value), _) => self.outbox.next_end(key, Ok(value)),
            (Err(_), reason) => self.outbox.next_end(key, Err(reason.unwrap_or(""))),
        };
        if let Some(entry) = end {
            let event = self.emit_event(name, entry).map_err(map_err)?;
            self.outbox.apply(&event["payload"]);
        }
        result
    }

    pub fn host_payload(&self) -> Value {
        let hostname = std::env::var("HOSTNAME").unwrap_or_else(|_| {
            std::process::Command::new("hostname")
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "localhost".into())
        });
        let cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".into());
        json!({
            "id": self.host_id,
            "name": hostname,
            "platform": std::env::consts::OS,
            "release": std::env::consts::ARCH,
            "pid": std::process::id(),
            "default_cwd": cwd,
            "broker_rss_bytes": platform::resident_memory_bytes(),
            "engine": "openbrowser-broker-rust",
        })
    }

    pub fn capabilities_payload(&self) -> Value {
        let (harnesses, providers) = self.registry.capabilities_parts();
        json!({
            "protocol": PROTOCOL_VERSION,
            "host": self.host_payload(),
            "environment": self.shell_env.sanitized_summary(),
            "harnesses": harnesses,
            "providers": providers,
        })
    }

    pub fn refresh_shell_env(&mut self) -> Value {
        let next =
            ShellEnvLoader::for_home(self.config.harness_home.clone(), self.is_real_home).load();
        next.register_secrets(&mut self.redactor);
        self.registry.set_shell_path(Some(next.resolved_path()));
        self.registry
            .set_env_keys(next.env.keys().cloned().collect());
        self.shell_env = next;
        self.shell_env.sanitized_payload(200)
    }

    fn record_auth_failure(&mut self, key: &str) -> bool {
        let now = now_ms();
        let entry = self.auth_failures.entry(key.to_string()).or_default();
        entry.retain(|t| now - *t < 60_000);
        entry.push(now);
        entry.len() >= 10
    }
}

/// Cancels requests that were waiting when the broker stopped.
///
/// Approvals live in memory, so nobody can answer them after a restart. Without this event
/// the extension keeps showing a prompt that no longer does anything.
fn cancel_unresolved_approvals(
    events: &mut EventStore,
    terminals: &TerminalManager,
) -> Result<usize, String> {
    let kinds = BTreeSet::from([
        "approval.requested",
        "approval.cancelled",
        "approval.decided",
        "terminal.started",
    ]);
    let mut waiting: Vec<(String, Value)> = Vec::new();
    let mut finished: BTreeSet<String> = terminals
        .records
        .values()
        .filter_map(|record| record.request_id.clone())
        .collect();
    for event in events.iter_events(Some(&kinds)) {
        let payload = &event["payload"];
        let Some(request_id) = payload["request_id"].as_str() else {
            continue;
        };
        match event["event"].as_str() {
            Some("approval.requested") => {
                waiting.push((request_id.to_string(), payload["command_hash"].clone()));
            }
            Some("approval.decided") if payload["status"] != "declined" => {}
            _ => {
                finished.insert(request_id.to_string());
            }
        }
    }
    waiting.retain(|(request_id, _)| !finished.contains(request_id));
    for (request_id, command_hash) in &waiting {
        events.append(
            "approval.cancelled",
            json!({
                "request_id": request_id,
                "command_hash": command_hash,
                "reason": "broker_restarted",
                "cancelled_at_ms": now_ms(),
            }),
        )?;
    }
    Ok(waiting.len())
}

pub async fn run_server(
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
    ready_file: Option<PathBuf>,
) -> Result<(), String> {
    let (bind_addr, host_id, data_dir, extension_id, tls) = {
        let s = state.lock().await;
        let addr = format!("{}:{}", s.config.host, s.config.port);
        (
            addr,
            s.host_id.clone(),
            s.config.data_dir.clone(),
            s.config.extension_id.clone(),
            s.config.tls.clone(),
        )
    };
    let scheme = if tls.is_some() { "wss" } else { "ws" };
    let tls_pin_sha256 = tls.as_ref().map(|material| material.pin_sha256.clone());
    let tls_acceptor = tls
        .as_ref()
        .map(|material| TlsAcceptor::from(material.config.clone()));
    let listener = TcpListener::bind(&bind_addr)
        .await
        .map_err(|e| format!("bind {bind_addr}: {e}"))?;
    let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
    let actual_url = format!("{scheme}://{}:{}", local_addr.ip(), local_addr.port());
    let runtime_path = data_dir.join("runtime.json");
    let _ = write_versioned(
        &runtime_path,
        &json!({
            "pid": std::process::id(),
            "host": local_addr.ip().to_string(),
            "port": local_addr.port(),
            "url": actual_url,
            "extension_id": extension_id,
            "host_id": host_id,
            "engine": "openbrowser-broker-rust",
            "tls_enabled": tls_pin_sha256.is_some(),
            "tls_pin_sha256": tls_pin_sha256,
            "started_at_ms": now_ms(),
        }),
    );

    if let Some(rf) = ready_file {
        let body = serde_json::to_string(&json!({
            "url": actual_url,
            "host_id": host_id,
            "pid": std::process::id(),
            "engine": "openbrowser-broker-rust",
            "tls_enabled": tls_pin_sha256.is_some(),
            "tls_pin_sha256": tls_pin_sha256,
        }))
        .map_err(|e| e.to_string())?;
        write_atomic_0600(&rf, &body)?;
    }

    // Durable offline revocation: retry any remote peer revocation that could not
    // reach the remote host while it was offline. Bounded single pass per start.
    {
        let st = state.clone();
        tokio::spawn(async move {
            retry_pending_remote_revocations(st).await;
        });
    }
    tokio::spawn(refresh_imports_regularly(state.clone()));
    tokio::spawn(crate::automations::run_when_due(
        state.clone(),
        terminals.clone(),
    ));

    loop {
        tokio::select! {
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((stream, peer)) => {
                        let st = state.clone();
                        let tm = terminals.clone();
                        let acceptor = tls_acceptor.clone();
                        tokio::spawn(async move {
                            match acceptor {
                                Some(acceptor) => {
                                    if let Ok(Ok(tls_stream)) = tokio::time::timeout(
                                        std::time::Duration::from_secs(10),
                                        acceptor.accept(stream),
                                    )
                                    .await
                                    {
                                        handle_connection(tls_stream, peer, st, tm).await;
                                    }
                                }
                                None => handle_connection(stream, peer, st, tm).await,
                            }
                        });
                    }
                    Err(_) => break,
                }
            }
            _ = tokio::signal::ctrl_c() => {
                break;
            }
        }
    }
    let _ = std::fs::remove_file(&runtime_path);
    Ok(())
}

const IMPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(900);

async fn refresh_imports_regularly(state: Arc<Mutex<BrokerState>>) {
    loop {
        if state.lock().await.imports.auto_import() {
            let _ = refresh_imports(&state, None, false).await;
        }
        tokio::time::sleep(IMPORT_EVERY).await;
    }
}

/// Updates the list of agent sessions. The files are read while other requests continue.
async fn refresh_imports(
    state: &Arc<Mutex<BrokerState>>,
    only: Option<&[String]>,
    reimport: bool,
) -> Result<Value, String> {
    let (scan, redactor) = {
        let mut s = state.lock().await;
        (s.imports.scan(only, reimport), s.redactor.clone())
    };
    let scanned = tokio::task::spawn_blocking(move || scan.run(&redactor));
    let scanned = scanned.await.map_err(|e| e.to_string())?;
    let mut s = state.lock().await;
    let result = s.imports.apply(scanned)?;
    if result["newly_imported"] != 0 || result["changed"] != 0 {
        let _ = s.emit_event(
            "imports.completed",
            json!({"newly_imported": result["newly_imported"], "total": result["total_imported"]}),
        );
    }
    Ok(result)
}

async fn handle_connection<S>(
    stream: S,
    peer: SocketAddr,
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let (allowed_origins, allowed_hosts) = {
        let s = state.lock().await;
        (s.allowed_origins.clone(), s.allowed_hosts.clone())
    };
    let mut captured_origin = String::new();
    let mut remote_endpoint = false;

    let ws_res = accept_hdr_async(stream, |req: &Request, response: Response| {
        if req.uri().path() == "/remote" {
            remote_endpoint = true;
            captured_origin = "openbrowser-remote-peer".to_string();
            return Ok(response);
        }
        let origin = req
            .headers()
            .get("Origin")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .trim_end_matches('/')
            .to_string();
        let host = req
            .headers()
            .get("Host")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let origin_ok = allowed_origins
            .iter()
            .any(|o| o.trim_end_matches('/') == origin);
        let host_ok = allowed_hosts.contains(&host)
            || host.starts_with("127.0.0.1:")
            || host.starts_with("localhost:");
        if !origin_ok || !host_ok {
            let err = http::Response::builder()
                .status(403)
                .body(Some("Forbidden\n".into()))
                .unwrap();
            return Err(ErrorResponse::from(err));
        }
        captured_origin = origin;
        Ok(response)
    })
    .await;

    let Ok(ws_stream) = ws_res else {
        return;
    };

    if remote_endpoint {
        handle_remote_peer_connection(ws_stream, peer, state, terminals).await;
        return;
    }

    let (mut ws_sink, mut ws_read) = ws_stream.split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            if ws_sink.send(msg).await.is_err() {
                break;
            }
        }
    });

    // First message authentication (EX02): must be `pair` or `resume` within 15 seconds.
    let first_msg =
        match tokio::time::timeout(std::time::Duration::from_secs(15), ws_read.next()).await {
            Ok(Some(Ok(Message::Text(text)))) => text.to_string(),
            _ => {
                return;
            }
        };
    let first: Value = match serde_json::from_str::<Value>(&first_msg) {
        Ok(v) if v.is_object() => v,
        _ => {
            let _ = tx.send(Message::Close(Some(CloseFrame {
                code: CloseCode::Unsupported,
                reason: "invalid JSON".into(),
            })));
            return;
        }
    };
    let req_id = first.get("id").and_then(Value::as_str);
    let first_type = first.get("type").and_then(Value::as_str).unwrap_or("");
    if first.get("v").and_then(Value::as_u64) != Some(PROTOCOL_VERSION as u64) {
        let err = error_response(
            first_type,
            req_id,
            "protocol version mismatch",
            "invalid_request",
            None,
        );
        let _ = tx.send(Message::Text(canonical_json(&err).into()));
        let _ = tx.send(Message::Close(Some(CloseFrame {
            code: CloseCode::Library(4400),
            reason: "protocol version mismatch".into(),
        })));
        return;
    }

    let payload = first.get("payload").cloned().unwrap_or_else(|| json!({}));
    let connection = new_id();
    let handle = || ClientHandle {
        connection: connection.clone(),
        tx: tx.clone(),
    };
    let client_id = match first_type {
        "pair" => {
            let mut s = state.lock().await;
            s.refresh_pairing_renewal();
            if now_ms() > s.pairing_expires_at_ms {
                let _ = tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4403),
                    reason: "pairing code expired".into(),
                })));
                return;
            }
            let supplied = payload.get("secret").and_then(Value::as_str).unwrap_or("");
            if !constant_time_eq(supplied, &s.pairing_secret) {
                let throttled = s.record_auth_failure(&peer.ip().to_string());
                let code = if throttled { 4429 } else { 4403 };
                let _ = tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(code),
                    reason: "pairing denied".into(),
                })));
                return;
            }
            let cid = new_id();
            let host_id = s.host_id.clone();
            let Ok(resume_token) = s.sessions.create(&cid, &host_id) else {
                return;
            };
            s.redactor.add_secret(&resume_token);
            s.clients.insert(cid.clone(), handle());
            let resp = ok_response(
                "pair",
                req_id,
                json!({
                    "client_id": cid,
                    "resume_token": resume_token,
                    "host_id": host_id,
                    "protocol": PROTOCOL_VERSION,
                    "next_seq": s.events.sequence,
                }),
            );
            let _ = tx.send(Message::Text(canonical_json(&resp).into()));
            cid
        }
        "resume" => {
            let cid = payload
                .get("client_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let tok = payload
                .get("resume_token")
                .and_then(Value::as_str)
                .unwrap_or("");
            let since = payload.get("since").and_then(Value::as_u64).unwrap_or(0);
            let mut s = state.lock().await;
            if cid.is_empty() {
                let _ = tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4403),
                    reason: "resume denied".into(),
                })));
                return;
            }
            let rotated = match s.sessions.verify_and_rotate(&cid, tok) {
                Ok(t) => t,
                Err(_) => {
                    let throttled = s.record_auth_failure(&peer.ip().to_string());
                    let code = if throttled { 4429 } else { 4403 };
                    let _ = tx.send(Message::Close(Some(CloseFrame {
                        code: CloseCode::Library(code),
                        reason: "resume denied".into(),
                    })));
                    return;
                }
            };
            if since > s.events.sequence {
                let err = error_response(
                    "resume",
                    req_id,
                    "since is outside the broker event log",
                    "invalid_request",
                    None,
                );
                let _ = tx.send(Message::Text(canonical_json(&err).into()));
                let _ = tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4400),
                    reason: "invalid resume cursor".into(),
                })));
                return;
            }
            s.redactor.add_secret(tok);
            s.redactor.add_secret(&rotated);
            if let Some(old) = s.clients.insert(cid.clone(), handle()) {
                let _ = old.tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4000),
                    reason: "replaced by a newer connection".into(),
                })));
            }
            let (batch, next_since, has_more) = s.events.page(since, 500, EVENT_PAGE_BYTES);
            let resp = ok_response(
                "resume",
                req_id,
                json!({
                    "client_id": cid,
                    "resume_token": rotated,
                    "host_id": s.host_id,
                    "protocol": PROTOCOL_VERSION,
                    "events": batch,
                    "next_seq": s.events.sequence,
                    "next_since": next_since,
                    "has_more": has_more,
                }),
            );
            let _ = tx.send(Message::Text(canonical_json(&resp).into()));
            cid
        }
        _ => {
            let _ = tx.send(Message::Close(Some(CloseFrame {
                code: CloseCode::Library(4401),
                reason: "authentication required".into(),
            })));
            return;
        }
    };

    // Main authenticated RPC loop.
    while let Some(frame) = ws_read.next().await {
        let text = match frame {
            Ok(Message::Text(t)) => t.to_string(),
            Ok(Message::Ping(p)) => {
                let _ = tx.send(Message::Pong(p));
                continue;
            }
            Ok(Message::Close(_)) | Err(_) => break,
            _ => continue,
        };
        if text.len() > MAX_MESSAGE_BYTES {
            let _ = tx.send(Message::Close(Some(CloseFrame {
                code: CloseCode::Size,
                reason: "message too large".into(),
            })));
            break;
        }
        let msg: Value = match serde_json::from_str::<Value>(&text) {
            Ok(v) if v.is_object() => v,
            _ => {
                let _ = tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Unsupported,
                    reason: "invalid JSON".into(),
                })));
                break;
            }
        };
        let msg_type = msg
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let req_id = msg.get("id").and_then(Value::as_str).map(str::to_string);
        if msg.get("v").and_then(Value::as_u64) != Some(PROTOCOL_VERSION as u64) {
            let err = error_response(
                &msg_type,
                req_id.as_deref(),
                "protocol version mismatch",
                "invalid_request",
                None,
            );
            let _ = tx.send(Message::Text(canonical_json(&err).into()));
            let _ = tx.send(Message::Close(Some(CloseFrame {
                code: CloseCode::Library(4400),
                reason: "protocol version mismatch".into(),
            })));
            break;
        }
        if msg_type == "browser.response" {
            if let Some(id) = req_id {
                let mut s = state.lock().await;
                if let Some(waiter) = s.browser_waiters.remove(&id) {
                    let _ = waiter.send(msg);
                }
            }
            continue;
        }

        // A revoked or replaced connection may stay open, but it can do nothing any more.
        if !is_current(&*state.lock().await, &client_id, &connection) {
            break;
        }
        let st = state.clone();
        let tm = terminals.clone();
        let tx_c = tx.clone();
        let cid_c = client_id.clone();
        let orig_c = captured_origin.clone();
        tokio::spawn(async move {
            let result = dispatch_rpc(
                st.clone(),
                tm,
                &cid_c,
                &orig_c,
                &msg_type,
                msg.get("payload").cloned().unwrap_or_else(|| json!({})),
            )
            .await;
            let outgoing = match result {
                Ok(payload) => {
                    let s = st.lock().await;
                    let safe = if matches!(
                        msg_type.as_str(),
                        "events.since" | "audit.list" | "outbox.list"
                    ) {
                        payload
                    } else {
                        s.redactor.redact_value(&payload)
                    };
                    ok_response(&msg_type, req_id.as_deref(), safe)
                }
                Err((code, err_msg)) => {
                    error_response(&msg_type, req_id.as_deref(), &err_msg, &code, None)
                }
            };
            let encoded = encode_reply(&msg_type, req_id.as_deref(), &outgoing);
            let _ = tx_c.send(Message::Text(encoded.into()));
        });
    }

    let mut s = state.lock().await;
    if is_current(&s, &client_id, &connection) {
        s.clients.remove(&client_id);
        s.selections.remove(&client_id);
    }
}

/// Chrome cannot receive a larger message, so the page gets a reason in its place.
fn encode_reply(msg_type: &str, req_id: Option<&str>, reply: &Value) -> String {
    let encoded = canonical_json(reply);
    if encoded.len() <= MAX_MESSAGE_BYTES {
        return encoded;
    }
    canonical_json(&error_response(
        msg_type,
        req_id,
        "response exceeds the 1 MiB budget; narrow the request",
        "invalid_request",
        None,
    ))
}

fn is_current(state: &BrokerState, client_id: &str, connection: &str) -> bool {
    let current = state.clients.get(client_id);
    current.is_some_and(|handle| handle.connection == connection)
}

type AcceptedWs<S> = async_tungstenite::WebSocketStream<async_tungstenite::tokio::TokioAdapter<S>>;

fn send_ws_json(tx: &mpsc::UnboundedSender<Message>, value: &Value) -> bool {
    let encoded = canonical_json(value);
    if encoded.len() > MAX_MESSAGE_BYTES {
        return false;
    }
    tx.send(Message::Text(encoded.into())).is_ok()
}

fn remote_device_secret_account(device_id: &str) -> String {
    format!("remote-device:{device_id}")
}

fn remote_peer_secret_account(device_id: &str) -> String {
    format!("remote-peer:{device_id}")
}

fn remote_error_frame(id: Option<&str>, code: &str, message: &str) -> Value {
    json!({
        "v": PROTOCOL_VERSION,
        "schema": SCHEMA_VERSION,
        "type": "remote.error",
        "id": id,
        "payload": {"code": code, "message": message},
    })
}

async fn read_remote_ws_json<R>(
    read: &mut R,
    tx: &mpsc::UnboundedSender<Message>,
    timeout: Option<std::time::Duration>,
) -> Result<Value, String>
where
    R: futures_util::Stream<Item = Result<Message, tungstenite::Error>> + Unpin,
{
    loop {
        let next = match timeout {
            Some(duration) => tokio::time::timeout(duration, read.next())
                .await
                .map_err(|_| "timed out waiting for remote peer frame".to_string())?,
            None => read.next().await,
        };
        let frame = next
            .ok_or_else(|| "remote peer closed the connection".to_string())?
            .map_err(|_| "remote peer transport failed".to_string())?;
        match frame {
            Message::Text(text) => {
                if text.len() > MAX_MESSAGE_BYTES {
                    return Err("remote peer frame exceeds message budget".into());
                }
                return serde_json::from_str::<Value>(&text)
                    .map_err(|_| "remote peer sent invalid JSON".to_string());
            }
            Message::Ping(payload) => {
                let _ = tx.send(Message::Pong(payload));
            }
            Message::Pong(_) => {}
            Message::Close(_) => return Err("remote peer closed the connection".into()),
            _ => {}
        }
    }
}

fn valid_remote_identifier(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 200 && !value.chars().any(char::is_control)
}

async fn attempt_offline_remote_revocation(
    state: &Arc<Mutex<BrokerState>>,
    device_id: &str,
) -> bool {
    let (route_url, tls_pin_sha256, device_secret, client_host_id, secret_account) = {
        let s = state.lock().await;
        let Some(device) = s.domain.paired_devices.get(device_id).cloned() else {
            return false;
        };
        if !device.revoked || !device.peer_revoke_pending {
            return false;
        }
        let Some(host) = s.domain.remote_hosts.get(&device.host_id).cloned() else {
            return false;
        };
        let Ok(Some(secret)) = s.secrets.get(&remote_device_secret_account(device_id)) else {
            return false;
        };
        (
            host.route_url,
            host.tls_pin_sha256,
            secret,
            s.host_id.clone(),
            remote_device_secret_account(device_id),
        )
    };
    let attempt = tokio::time::timeout(std::time::Duration::from_secs(4), async {
        let (client, outcome, _events) = open_remote_client(
            &route_url,
            tls_pin_sha256.as_deref(),
            &client_host_id,
            RemoteAuth::Device {
                device_id,
                device_secret: &device_secret,
            },
        )
        .await
        .map_err(|e| e.to_string())?;
        if outcome.device_id != device_id {
            client.close().await;
            return Err("remote authenticated a different device".to_string());
        }
        let handle = client.request_handle();
        let result = handle
            .request(
                "remote.peer.revoke",
                json!({}),
                std::time::Duration::from_secs(2),
            )
            .await
            .map_err(|e| e.to_string());
        client.close().await;
        result.map(|_| ())
    })
    .await;
    let delivered = match &attempt {
        Ok(Ok(())) => true,
        Ok(Err(err)) if err.contains("already revoked") => true,
        _ => false,
    };
    if delivered {
        let mut s = state.lock().await;
        let _ = s.secrets.delete(&secret_account);
        let _ = s.domain.remote_peer_revocation_delivered(device_id);
    }
    delivered
}

async fn retry_pending_remote_revocations(state: Arc<Mutex<BrokerState>>) {
    let pending = {
        let s = state.lock().await;
        s.domain.remote_pending_revocations()
    };
    for device_id in pending {
        let _ = attempt_offline_remote_revocation(&state, &device_id).await;
    }
}

async fn handle_remote_peer_connection<S>(
    ws_stream: AcceptedWs<S>,
    peer: SocketAddr,
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let (mut sink, mut read) = ws_stream.split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
    let writer_task = tokio::spawn(async move {
        while let Some(message) = rx.recv().await {
            if sink.send(message).await.is_err() {
                break;
            }
        }
    });

    let hello =
        match read_remote_ws_json(&mut read, &tx, Some(std::time::Duration::from_secs(15))).await {
            Ok(frame) => frame,
            Err(_) => {
                return;
            }
        };
    let hello_id = hello.get("id").and_then(Value::as_str);
    if hello.get("v").and_then(Value::as_u64) != Some(PROTOCOL_VERSION as u64)
        || hello.get("type").and_then(Value::as_str) != Some("remote.hello")
    {
        let _ = send_ws_json(
            &tx,
            &remote_error_frame(hello_id, "invalid_request", "remote.hello is required"),
        );
        return;
    }
    let hello_payload = hello.get("payload").cloned().unwrap_or_else(|| json!({}));
    if hello_payload.get("protocol").and_then(Value::as_u64) != Some(REMOTE_PROTOCOL_VERSION as u64)
    {
        let _ = send_ws_json(
            &tx,
            &remote_error_frame(hello_id, "invalid_request", "remote protocol mismatch"),
        );
        return;
    }
    let client_host_id = hello_payload
        .get("client_host_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let auth_kind = hello_payload
        .get("auth_kind")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if !valid_remote_identifier(&client_host_id)
        || !matches!(auth_kind.as_str(), "pairing" | "device")
    {
        let _ = send_ws_json(
            &tx,
            &remote_error_frame(hello_id, "invalid_request", "invalid remote peer identity"),
        );
        return;
    }

    let requested_ceiling = match validate_remote_permission_mode(
        hello_payload
            .get("requested_permission_ceiling")
            .and_then(Value::as_str)
            .unwrap_or("supervised"),
    ) {
        Ok(mode) => mode,
        Err(err) => {
            let _ = send_ws_json(
                &tx,
                &remote_error_frame(hello_id, "permission_denied", &err),
            );
            return;
        }
    };

    let (secret, permission_ceiling, authenticated_device_id, peer_already_revoked) = {
        let mut s = state.lock().await;
        let server_ceiling =
            validate_remote_permission_mode(&s.settings.preferences.remote_permission_ceiling)
                .unwrap_or_else(|_| "supervised".to_string());
        if auth_kind == "pairing" {
            s.refresh_pairing_renewal();
            if now_ms() > s.pairing_expires_at_ms {
                let _ = send_ws_json(
                    &tx,
                    &remote_error_frame(hello_id, "permission_denied", "pairing code expired"),
                );
                return;
            }
            let effective = match intersect_permission_mode(&server_ceiling, &requested_ceiling) {
                Ok(mode) => mode,
                Err(err) => {
                    let _ = send_ws_json(
                        &tx,
                        &remote_error_frame(hello_id, "permission_denied", &err),
                    );
                    return;
                }
            };
            (s.pairing_secret.clone(), effective, None, false)
        } else {
            let device_id = hello_payload
                .get("device_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let Some(record) = s.domain.remote_peer_get(&device_id) else {
                let _ = send_ws_json(
                    &tx,
                    &remote_error_frame(
                        hello_id,
                        "permission_denied",
                        "remote authentication denied",
                    ),
                );
                return;
            };
            if record.peer_host_id != client_host_id {
                let _ = send_ws_json(
                    &tx,
                    &remote_error_frame(
                        hello_id,
                        "permission_denied",
                        "remote authentication denied",
                    ),
                );
                return;
            }
            let secret = match s.secrets.get(&remote_peer_secret_account(&device_id)) {
                Ok(Some(value)) => value,
                _ => {
                    let _ = send_ws_json(
                        &tx,
                        &remote_error_frame(
                            hello_id,
                            "permission_denied",
                            "remote authentication denied",
                        ),
                    );
                    writer_task.abort();
                    return;
                }
            };
            s.redactor.add_secret(&secret);
            let effective =
                match intersect_permission_mode(&server_ceiling, &record.permission_ceiling) {
                    Ok(mode) => mode,
                    Err(err) => {
                        let _ = send_ws_json(
                            &tx,
                            &remote_error_frame(hello_id, "permission_denied", &err),
                        );
                        return;
                    }
                };
            (secret, effective, Some(device_id), record.revoked)
        }
    };

    let server_host_id = state.lock().await.host_id.clone();
    let handshake_id = new_id();
    let challenge = token_urlsafe(32);
    let challenge_frame = json!({
        "v": PROTOCOL_VERSION,
        "schema": SCHEMA_VERSION,
        "type": "remote.challenge",
        "id": handshake_id,
        "payload": {
            "protocol": REMOTE_PROTOCOL_VERSION,
            "handshake_id": handshake_id,
            "challenge": challenge,
            "server_host_id": server_host_id,
            "permission_ceiling": permission_ceiling,
            "auth_kind": auth_kind,
            "expires_in_ms": 15_000,
        }
    });
    if !send_ws_json(&tx, &challenge_frame) {
        return;
    }

    let authenticate =
        match read_remote_ws_json(&mut read, &tx, Some(std::time::Duration::from_secs(15))).await {
            Ok(frame) => frame,
            Err(_) => {
                return;
            }
        };
    let auth_id = authenticate.get("id").and_then(Value::as_str);
    if authenticate.get("type").and_then(Value::as_str) != Some("remote.authenticate") {
        let _ = send_ws_json(
            &tx,
            &remote_error_frame(auth_id, "permission_denied", "remote authentication denied"),
        );
        return;
    }
    let auth_payload = authenticate
        .get("payload")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let supplied_mac = auth_payload
        .get("client_mac")
        .and_then(Value::as_str)
        .unwrap_or("");
    let params = RemoteAuthParams {
        protocol: REMOTE_PROTOCOL_VERSION,
        client_host_id: client_host_id.clone(),
        server_host_id: server_host_id.clone(),
        auth_kind: auth_kind.clone(),
        handshake_id: handshake_id.clone(),
        challenge,
        permission_ceiling: permission_ceiling.clone(),
    };
    let hello_ids_match = auth_payload.get("handshake_id").and_then(Value::as_str)
        == Some(handshake_id.as_str())
        && auth_payload.get("client_host_id").and_then(Value::as_str)
            == Some(client_host_id.as_str())
        && (auth_kind == "pairing"
            || auth_payload.get("device_id").and_then(Value::as_str)
                == authenticated_device_id.as_deref());
    if !hello_ids_match || verify_remote_proof(&secret, "client", &params, supplied_mac).is_err() {
        let mut s = state.lock().await;
        let _ = s.record_auth_failure(&peer.ip().to_string());
        drop(s);
        let _ = send_ws_json(
            &tx,
            &remote_error_frame(auth_id, "permission_denied", "remote authentication denied"),
        );
        return;
    }
    if peer_already_revoked {
        let _ = send_ws_json(
            &tx,
            &remote_error_frame(auth_id, "peer_revoked", "remote peer is already revoked"),
        );
        return;
    }

    let (device_id, device_secret, server_mac, connection_id, permission_ceiling) = {
        let mut s = state.lock().await;
        let (device_id, new_secret, ceiling) = if auth_kind == "pairing" {
            let device_id = new_id();
            let new_secret = token_urlsafe(32);
            if let Err(err) =
                s.domain
                    .remote_peer_create(&device_id, &client_host_id, &permission_ceiling)
            {
                drop(s);
                let _ = send_ws_json(&tx, &remote_error_frame(auth_id, "internal_error", &err));
                return;
            }
            if let Err(err) = s
                .secrets
                .set(&remote_peer_secret_account(&device_id), &new_secret)
            {
                let _ = s.domain.remote_peer_revoke(&device_id);
                drop(s);
                let _ = send_ws_json(&tx, &remote_error_frame(auth_id, "internal_error", &err));
                return;
            }
            s.redactor.add_secret(&new_secret);
            (device_id, Some(new_secret), permission_ceiling.clone())
        } else {
            let device_id = authenticated_device_id.clone().unwrap_or_default();
            let _ = s.domain.remote_peer_touch(&device_id);
            (device_id, None, permission_ceiling.clone())
        };
        let server_mac = match remote_proof(&secret, "server", &params) {
            Ok(value) => value,
            Err(err) => {
                drop(s);
                let _ = send_ws_json(&tx, &remote_error_frame(auth_id, "internal_error", &err));
                return;
            }
        };
        let connection_id = new_id();
        s.remote_peer_connections.insert(
            connection_id.clone(),
            RemotePeerConnection {
                device_id: device_id.clone(),
                tx: tx.clone(),
            },
        );
        (device_id, new_secret, server_mac, connection_id, ceiling)
    };

    let mut ready_payload = json!({
        "protocol": REMOTE_PROTOCOL_VERSION,
        "server_host_id": server_host_id,
        "device_id": device_id,
        "permission_ceiling": permission_ceiling,
        "server_mac": server_mac,
        "auth_kind": auth_kind,
    });
    if let Some(secret) = device_secret {
        ready_payload["device_secret"] = json!(secret);
    }
    let ready = json!({
        "v": PROTOCOL_VERSION,
        "schema": SCHEMA_VERSION,
        "type": "remote.ready",
        "payload": ready_payload,
    });
    if !send_ws_json(&tx, &ready) {
        let mut s = state.lock().await;
        s.remote_peer_connections.remove(&connection_id);
        return;
    }

    let peer_client_id = format!("remote-peer:{device_id}");
    loop {
        let frame = match read_remote_ws_json(&mut read, &tx, None).await {
            Ok(frame) => frame,
            Err(_) => break,
        };
        if frame.get("v").and_then(Value::as_u64) != Some(PROTOCOL_VERSION as u64) {
            let _ = send_ws_json(
                &tx,
                &remote_error_frame(None, "invalid_request", "protocol version mismatch"),
            );
            break;
        }
        let frame_type = frame.get("type").and_then(Value::as_str).unwrap_or("");
        match frame_type {
            "remote.ping" => {
                let _ = send_ws_json(&tx, &json!({"v": PROTOCOL_VERSION, "type": "remote.pong"}));
            }
            "remote.peer.revoke" => {
                let request_id = frame.get("id").and_then(Value::as_str);
                let revoked = {
                    // The peer secret is retained as a revocation tombstone so a
                    // retrying client can complete mutual proof and receive a
                    // definitive peer_revoked response. Revoked records never
                    // enter the request loop.
                    let mut s = state.lock().await;
                    s.domain.remote_peer_revoke(&device_id).unwrap_or(false)
                };
                let _ = send_ws_json(
                    &tx,
                    &json!({
                        "v": PROTOCOL_VERSION,
                        "schema": SCHEMA_VERSION,
                        "type": "remote.response",
                        "id": request_id,
                        "payload": {"ok": true, "payload": {"revoked": revoked}},
                    }),
                );
                break;
            }
            "remote.request" => {
                let request_id = frame
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let request_payload = frame.get("payload").cloned().unwrap_or_else(|| json!({}));
                let method = request_payload
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let mut payload = request_payload
                    .get("payload")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if method == "remote.peer.revoke" {
                    let revoked = {
                        let mut s = state.lock().await;
                        s.domain.remote_peer_revoke(&device_id).unwrap_or(false)
                    };
                    let _ = send_ws_json(
                        &tx,
                        &json!({
                            "v": PROTOCOL_VERSION,
                            "schema": SCHEMA_VERSION,
                            "type": "remote.response",
                            "id": request_id,
                            "payload": {"ok": true, "payload": {"revoked": revoked}},
                        }),
                    );
                    break;
                }
                let effective = match authorize_remote_rpc(
                    &method,
                    &permission_ceiling,
                    &mut payload,
                ) {
                    Ok(value) => value,
                    Err(err) => {
                        let _ = send_ws_json(
                            &tx,
                            &json!({
                                "v": PROTOCOL_VERSION,
                                "schema": SCHEMA_VERSION,
                                "type": "remote.response",
                                "id": request_id,
                                "payload": {"ok": false, "error": {"code": "permission_denied", "message": err}},
                            }),
                        );
                        continue;
                    }
                };
                let state_task = state.clone();
                let terminals_task = terminals.clone();
                let tx_task = tx.clone();
                let peer_client_id_task = peer_client_id.clone();
                let method_task = method.clone();
                tokio::spawn(async move {
                    let result = dispatch_rpc(
                        state_task.clone(),
                        terminals_task,
                        &peer_client_id_task,
                        "openbrowser-remote-peer",
                        &method_task,
                        payload,
                    )
                    .await;
                    let response = match result {
                        Ok(value) => {
                            let s = state_task.lock().await;
                            json!({
                                "v": PROTOCOL_VERSION,
                                "schema": SCHEMA_VERSION,
                                "type": "remote.response",
                                "id": request_id,
                                "payload": {
                                    "ok": true,
                                    "payload": s.redactor.redact_value(&value),
                                    "effective_permission_mode": effective,
                                },
                            })
                        }
                        Err((code, message)) => json!({
                            "v": PROTOCOL_VERSION,
                            "schema": SCHEMA_VERSION,
                            "type": "remote.response",
                            "id": request_id,
                            "payload": {
                                "ok": false,
                                "error": {"code": code, "message": message},
                            },
                        }),
                    };
                    let encoded = canonical_json(&response);
                    if encoded.len() <= MAX_MESSAGE_BYTES {
                        let _ = tx_task.send(Message::Text(encoded.into()));
                    } else {
                        let _ = send_ws_json(
                            &tx_task,
                            &json!({
                                "v": PROTOCOL_VERSION,
                                "schema": SCHEMA_VERSION,
                                "type": "remote.response",
                                "id": request_id,
                                "payload": {
                                    "ok": false,
                                    "error": {"code": "invalid_request", "message": "remote response exceeded message budget"},
                                },
                            }),
                        );
                    }
                });
            }
            _ => {}
        }
    }

    {
        let mut s = state.lock().await;
        if s.remote_peer_connections
            .get(&connection_id)
            .map(|connection| connection.device_id == device_id)
            .unwrap_or(false)
        {
            s.remote_peer_connections.remove(&connection_id);
        }
    }
}

async fn request_browser_rpc(
    state: Arc<Mutex<BrokerState>>,
    client_id: &str,
    method: &str,
    params: Value,
) -> Result<Value, (String, String)> {
    let req_id = new_id();
    let (tx_waiter, rx_waiter) = oneshot::channel();
    {
        let mut s = state.lock().await;
        let Some(handle) = s.clients.get(client_id) else {
            return Err(("invalid_request".into(), "client not connected".into()));
        };
        let req = json!({
            "v": PROTOCOL_VERSION,
            "type": "browser.request",
            "id": req_id,
            "method": method,
            "params": params,
        });
        handle
            .tx
            .send(Message::Text(canonical_json(&req).into()))
            .map_err(|_| ("retryable".into(), "failed to send browser.request".into()))?;
        s.browser_waiters.insert(req_id.clone(), tx_waiter);
    }
    let reply = tokio::time::timeout(std::time::Duration::from_secs(10), rx_waiter)
        .await
        .map_err(|_| ("retryable".into(), "browser request timed out".into()))?
        .map_err(|_| ("retryable".into(), "browser request cancelled".into()))?;
    if let Some(err) = reply.get("error").and_then(Value::as_str) {
        return Err(("permission_denied".into(), err.to_string()));
    }
    Ok(reply.get("payload").cloned().unwrap_or_else(|| json!({})))
}

fn map_err(err: String) -> (String, String) {
    let code = ["permission_denied", "folder_missing"]
        .into_iter()
        .find(|code| err.starts_with(&format!("{code}:")))
        .unwrap_or("invalid_request");
    (code.into(), err)
}

/// Lists runs, newest first, without their texts. `run.get` returns a whole run. The tools of the
/// newest runs are included while they fit in one message.
fn list_runs(
    runs: &BTreeMap<String, Value>,
    thread_id: Option<&str>,
    offset: usize,
    limit: usize,
) -> Value {
    let mut found: Vec<&Value> = runs
        .values()
        .filter(|run| thread_id.is_none_or(|id| run["thread_id"] == id))
        .collect();
    found.sort_by_key(|run| std::cmp::Reverse(run["created_at_ms"].as_i64().unwrap_or(0)));
    let mut room = MAX_LISTED_TOOLS_BYTES;
    let page: Vec<Value> = found
        .iter()
        .skip(offset)
        .take(limit)
        .map(|run| {
            let mut summary = (*run).clone();
            if let Some(fields) = summary.as_object_mut() {
                for long in ["assistant_text", "raw_output", "subagents", "provenance"] {
                    fields.remove(long);
                }
                let size = json_bytes(&run["tools"]);
                match room.checked_sub(size) {
                    Some(left) => room = left,
                    None => _ = fields.remove("tools"),
                }
            }
            summary
        })
        .collect();
    let next = offset.min(found.len()) + page.len();
    json!({"runs": page, "next_offset": next, "has_more": next < found.len()})
}

/// Keeps the sessions of one page while the whole reply fits in one Chrome message. When some
/// sessions do not fit, the page ends at the last one that does and `has_more` asks for the rest.
fn trim_agent_sessions_reply(
    reply: &mut Value,
    offset: usize,
    store_has_more: bool,
    store_next_offset: usize,
) {
    let sessions = reply["imported_sessions"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let requested = sessions.len();
    let mut has_more = store_has_more;
    let mut next_offset = store_next_offset;
    if json_bytes(reply) > AGENT_SESSIONS_PAYLOAD_BYTES && requested > 0 {
        reply["imported_sessions"] = json!([]);
        let base = json_bytes(reply);
        let room = AGENT_SESSIONS_PAYLOAD_BYTES.saturating_sub(base);
        let mut used = 0usize;
        let mut kept: Vec<Value> = Vec::new();
        for session in &sessions {
            let add = json_bytes(session) + usize::from(!kept.is_empty());
            if used + add > room {
                break;
            }
            used += add;
            kept.push(session.clone());
        }
        if kept.len() < requested {
            has_more = true;
            next_offset = offset + kept.len();
        }
        reply["imported_sessions"] = json!(kept);
    }
    reply["has_more"] = json!(has_more);
    reply["next_offset"] = json!(next_offset);
    if let Some(vault) = reply.get_mut("vault").and_then(Value::as_object_mut) {
        vault.insert("has_more".into(), json!(has_more));
        vault.insert("next_offset".into(), json!(next_offset));
    }
}

/// Marks runs that were active when the broker stopped, and frees their threads.
fn fail_interrupted_runs(
    domain: &mut ParityDomainStore,
    threads: &mut ThreadAndQueueStore,
    terminals: &TerminalManager,
    events: &mut EventStore,
) -> Result<(), String> {
    let active = domain.runs.iter().filter(|(_, run)| run_record_active(run));
    let active: Vec<String> = active.map(|(id, _)| id.clone()).collect();
    if active.is_empty() {
        return Ok(());
    }
    for id in &active {
        let prior = domain.runs[id].clone();
        let terminal = prior["terminal_id"].as_str();
        let terminal = terminal.and_then(|id| terminals.records.get(id));
        let mut run = finalize_run_record(&prior, terminal, "failed");
        run["error"] = json!("OpenBrowser was restarted while this agent was working.");
        if terminal.is_none() {
            run["receipt"] = not_started_receipt("OpenBrowser was restarted");
        }
        let thread = prior["thread_id"].as_str();
        if let Some(thread) = thread.and_then(|id| threads.threads.get_mut(id)) {
            if thread.status == "working" {
                thread.status = "active".into();
                thread.updated_at_ms = now_ms();
            }
        }
        domain.runs.insert(id.clone(), run);
    }
    threads.save()?;
    let ids: Vec<&str> = active.iter().map(String::as_str).collect();
    domain.save_runs(&ids)?;
    for id in &active {
        events.append("run.failed", domain.runs[id].clone())?;
    }
    Ok(())
}

/// The receipt of a run whose program never ran.
fn not_started_receipt(reason: &str) -> Value {
    json!({
        "terminal_status": "not_started",
        "process_tree_gone": true,
        "process_group_alive": false,
        "leader_alive": false,
        "exit_code": null,
        "error": reason,
    })
}

/// Waits until the end of a stopped program is recorded, so the reply holds its last words.
async fn run_after_stop(state: &Arc<Mutex<BrokerState>>, run_id: &str) -> Option<Value> {
    for _ in 0..500 {
        {
            let s = state.lock().await;
            let run = s.domain.runs.get(run_id)?;
            if !run_record_active(run) {
                return Some(run.clone());
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    None
}

fn thread_has_active_run(runs: &BTreeMap<String, Value>, thread_id: &str) -> bool {
    runs.values().any(|run| {
        run.get("thread_id").and_then(Value::as_str) == Some(thread_id) && run_record_active(run)
    })
}

fn thread_has_active_side_run(runs: &BTreeMap<String, Value>, thread_id: &str) -> bool {
    runs.values().any(|run| {
        run.get("thread_id").and_then(Value::as_str) == Some(thread_id)
            && run.get("surface").and_then(Value::as_str) == Some("side")
            && run_record_active(run)
    })
}

fn active_run_references_session(runs: &BTreeMap<String, Value>, session_id: &str) -> bool {
    runs.values().any(|run| {
        run_record_active(run)
            && run.get("harness_session_id").and_then(Value::as_str) == Some(session_id)
    })
}

fn project_ref(payload: &Value) -> Option<&str> {
    payload
        .get("project_id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            payload
                .get("root")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
        })
}

fn worktree_ref(payload: &Value) -> Option<&str> {
    payload
        .get("worktree_id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
}

fn linked_thread_items(
    threads: &crate::state_stores::ThreadAndQueueStore,
    project: Option<&crate::projects::ProjectRecord>,
) -> Vec<Value> {
    threads
        .threads
        .values()
        .filter(|thread| match project {
            None => true,
            Some(project) => {
                let project_match = thread
                    .project
                    .as_deref()
                    .map(|value| value == project.path || value == project.name)
                    .unwrap_or(false);
                let worktree_match = thread
                    .worktree
                    .as_deref()
                    .map(|value| project.worktrees.iter().any(|w| w.path == value))
                    .unwrap_or(false);
                let branch_match = thread.branch.as_deref() == Some(project.branch.as_str());
                let pr_match = thread
                    .pr_url
                    .as_deref()
                    .map(|url| {
                        project
                            .worktrees
                            .iter()
                            .any(|w| w.pr_url.as_deref() == Some(url))
                    })
                    .unwrap_or(false);
                project_match || worktree_match || branch_match || pr_match
            }
        })
        .take(200)
        .map(|thread| {
            json!({
                "id": thread.thread_id,
                "kind": "thread",
                "title": thread.title,
                "status": thread.status,
                "branch": thread.branch,
                "worktree": thread.worktree,
                "pr_url": thread.pr_url,
                "updated_at_ms": thread.updated_at_ms,
            })
        })
        .collect()
}

const MAX_RUN_PROVENANCE_KEYS: usize = 16;
const MAX_RUN_PROVENANCE_BYTES: usize = 4096;
const MAX_RUN_PROVENANCE_KEY_CHARS: usize = 64;
const MAX_RUN_PROVENANCE_VALUE_CHARS: usize = 512;

fn validate_run_provenance(raw: Option<&Value>) -> Result<Value, (String, String)> {
    let Some(raw) = raw else {
        return Ok(json!({"kind": "user"}));
    };
    let Some(map) = raw.as_object() else {
        return Err((
            "invalid_request".into(),
            "provenance must be an object".into(),
        ));
    };
    if map.len() > MAX_RUN_PROVENANCE_KEYS {
        return Err((
            "invalid_request".into(),
            "provenance has too many keys".into(),
        ));
    }
    let mut clean = serde_json::Map::new();
    for (key, value) in map {
        if key.is_empty()
            || key.chars().count() > MAX_RUN_PROVENANCE_KEY_CHARS
            || !key.chars().all(|character| {
                character.is_alphanumeric() || matches!(character, '.' | '_' | '-')
            })
        {
            return Err((
                "invalid_request".into(),
                "provenance contains an invalid key".into(),
            ));
        }
        let valid = match value {
            Value::String(text) => {
                if text.chars().count() > MAX_RUN_PROVENANCE_VALUE_CHARS {
                    return Err((
                        "invalid_request".into(),
                        "provenance value exceeds the character limit".into(),
                    ));
                }
                true
            }
            Value::Null | Value::Bool(_) => true,
            Value::Number(number) => number.as_f64().map(f64::is_finite).unwrap_or(false),
            _ => false,
        };
        if !valid {
            return Err((
                "invalid_request".into(),
                "provenance values must be flat scalars".into(),
            ));
        }
        clean.insert(key.clone(), value.clone());
    }
    let kind = clean.get("kind").and_then(Value::as_str).unwrap_or("");
    if !matches!(
        kind,
        "user" | "automation" | "page" | "attachment" | "account-test"
    ) {
        return Err(("invalid_request".into(), "invalid run provenance".into()));
    }
    if matches!(kind, "page" | "attachment") {
        return Err((
            "permission_denied".into(),
            "page and attachment provenance are disabled for harness runs".into(),
        ));
    }
    let value = Value::Object(clean);
    if canonical_json(&value).len() > MAX_RUN_PROVENANCE_BYTES {
        return Err((
            "invalid_request".into(),
            format!("provenance exceeds the {MAX_RUN_PROVENANCE_BYTES}-byte limit"),
        ));
    }
    Ok(value)
}

struct RunStartSpec {
    thread_id: String,
    prompt: String,
    harness_id: Option<String>,
    profile_id: Option<String>,
    model_id: Option<String>,
    effort_id: Option<String>,
    permission_mode: Option<String>,
    cwd: Option<String>,
    timeout_seconds: f64,
    client_id: Option<String>,
    queued_queue_id: Option<String>,
    orchestrator_id: Option<String>,
    worker_id: Option<String>,
    surface: Option<String>,
    provenance: Option<Value>,
    /// Set when a resumed run ended without an answer: the same message starts again
    /// without a session, so the earlier messages go before the new text.
    retry_of_run_id: Option<String>,
    /// The thread's "Several agents" switch, when the page sends it with the request.
    several_agents: Option<bool>,
    /// Broker-validated page data for tabs mentioned with @tab:<id> in the prompt.
    mention_context: Option<Value>,
}

/// The agents named in a request, or nothing for all of them. A wrong list must not mean all.
fn chosen_agents(payload: &Value) -> Result<Option<Vec<String>>, (String, String)> {
    let Some(list) = payload.get("harnesses") else {
        return Ok(None);
    };
    let ids = serde_json::from_value::<Vec<String>>(list.clone()).unwrap_or_default();
    if ids.is_empty() {
        return Err(map_err(
            "harnesses must be a non-empty list of strings".into(),
        ));
    }
    if let Some(unknown) = ids.iter().find(|id| crate::history::agent(id).is_none()) {
        return Err(map_err(format!("unknown harness: {unknown}")));
    }
    Ok(Some(ids))
}

fn mention_context_block(entries: &mut [MentionContextEntry], prompt_ids: &[u64]) -> String {
    let mut nonce = String::new();
    for _ in 0..8 {
        let candidate: String = new_id()
            .chars()
            .filter(|ch| ch.is_ascii_alphanumeric())
            .collect();
        if let Some(found) = pick_mention_nonce(entries, &[candidate.as_str()]) {
            nonce.push_str(found);
            break;
        }
    }
    if nonce.is_empty() {
        // Page data that cannot be isolated behind a fresh boundary is never shared.
        for entry in entries.iter_mut() {
            if entry.scope == MentionScope::InScope {
                entry.title = None;
                entry.url = None;
                entry.text = None;
                entry.truncated = false;
            }
        }
        nonce = new_id()
            .chars()
            .filter(|ch| ch.is_ascii_alphanumeric())
            .collect();
    }
    compose_mention_context_block(entries, prompt_ids, &nonce)
}

fn optional_bool(payload: &Value, key: &str) -> Result<Option<bool>, (String, String)> {
    match payload.get(key) {
        None => Ok(None),
        Some(value) => value
            .as_bool()
            .map(Some)
            .ok_or_else(|| map_err(format!("{key} must be a boolean"))),
    }
}

fn required_bool(payload: &Value, key: &str) -> Result<bool, (String, String)> {
    optional_bool(payload, key)?.ok_or_else(|| map_err(format!("{key} must be a boolean")))
}

/// An unknown value must not be ignored: the agent would then work with another setting than the
/// one that was asked for.
fn optional_text(payload: &Value, key: &str) -> Result<Option<String>, (String, String)> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(text.clone())),
        Some(_) => Err(map_err(format!("{key} must be a non-empty text"))),
    }
}

/// The folder for a run: the requested one, the worktree of the thread, or its project. A run
/// never starts in another folder because the project was moved or deleted.
fn run_folder(
    s: &BrokerState,
    thread_id: &str,
    requested: Option<String>,
) -> Result<String, (String, String)> {
    let exists = |path: &str| Path::new(path).is_dir();
    if let Some(folder) = requested {
        return if exists(&folder) {
            Ok(folder)
        } else {
            Err(map_err(FOLDER_MISSING.into()))
        };
    }
    let thread = s.threads.threads.get(thread_id);
    if let Some(folder) = thread
        .and_then(|thread| thread.worktree.as_deref())
        .map(str::trim)
        .filter(|folder| !folder.is_empty())
    {
        return if exists(folder) {
            Ok(folder.to_string())
        } else {
            Err(map_err(FOLDER_MISSING.into()))
        };
    }
    let named = thread.and_then(|thread| thread.project.as_deref());
    let Some(named) = named.map(str::trim).filter(|named| !named.is_empty()) else {
        return Ok(s.projects.default_root.to_string_lossy().into_owned());
    };
    let folder = match s.projects.resolve_project(Some(named)) {
        Ok(project) => project.path.clone(),
        Err(_) if Path::new(named).is_absolute() => named.to_string(),
        Err(_) => s.projects.default_root.to_string_lossy().into_owned(),
    };
    match exists(&folder) {
        true => Ok(folder),
        false => Err(map_err(FOLDER_MISSING.into())),
    }
}

/// The folder an agent was asked to work in.
fn requested_folder(payload: &Value) -> Result<Option<String>, (String, String)> {
    let folder = optional_text(payload, "cwd")?;
    match folder {
        Some(path) if !Path::new(&path).is_dir() => {
            Err(map_err(format!("cwd must be an existing folder: {path}")))
        }
        folder => Ok(folder),
    }
}

fn page_number(
    payload: &Value,
    key: &str,
    default: usize,
    allowed: std::ops::RangeInclusive<usize>,
) -> Result<usize, (String, String)> {
    let Some(value) = payload.get(key) else {
        return Ok(default);
    };
    let number = value.as_u64().and_then(|n| usize::try_from(n).ok());
    number
        .filter(|n| allowed.contains(n))
        .ok_or_else(|| map_err(format!("{key} is outside the allowed range")))
}

/// No timeout means no limit, so a value that is not a number must not count as none.
fn requested_timeout(payload: &Value) -> Result<f64, (String, String)> {
    match payload.get("timeout_seconds") {
        None | Some(Value::Null) => Ok(0.0),
        Some(value) => value
            .as_f64()
            .ok_or_else(|| map_err("timeout_seconds must be a finite number".into())),
    }
}

/// A reply with the fields of `record` and a copy of it under `name`. The extension reads the
/// fields, and remote callers read the copy.
fn named_reply(name: &str, record: &impl serde::Serialize) -> Result<Value, (String, String)> {
    let record =
        serde_json::to_value(record).map_err(|e| ("internal_error".into(), e.to_string()))?;
    let mut reply = record.clone();
    reply[name] = record;
    Ok(reply)
}

/// A thread without its messages, which have their own pages.
fn thread_payload(threads: &ThreadAndQueueStore, id: &str) -> Result<Value, (String, String)> {
    let mut out = named_reply("thread", &threads.row(id))?;
    if let Some(queue) = threads.queues.get(id) {
        out["queue"] = queue.public_view();
    }
    Ok(out)
}

fn json_bytes<T: serde::Serialize + ?Sized>(value: &T) -> usize {
    serde_json::to_vec(value)
        .map(|bytes| bytes.len())
        .unwrap_or(usize::MAX)
}

fn normalise_usage(usage: &Value, cost_usd: Option<&Value>) -> Value {
    let mut result = serde_json::Map::new();
    let Some(obj) = usage.as_object() else {
        return Value::Object(result);
    };
    let input_tokens = obj
        .get("input_tokens")
        .or_else(|| obj.get("input"))
        .and_then(Value::as_u64);
    let output_tokens = obj
        .get("output_tokens")
        .or_else(|| obj.get("output"))
        .and_then(Value::as_u64);
    let total_tokens = obj.get("total_tokens").and_then(Value::as_u64);
    if let Some(value) = input_tokens {
        result.insert("input_tokens".into(), json!(value));
    }
    if let Some(value) = output_tokens {
        result.insert("output_tokens".into(), json!(value));
    }
    if let Some(value) = total_tokens {
        result.insert("total_tokens".into(), json!(value));
    }
    if !result.contains_key("total_tokens") {
        if let (Some(input), Some(output)) = (input_tokens, output_tokens) {
            result.insert("total_tokens".into(), json!(input + output));
        }
    }
    if let Some(cost) = cost_usd.and_then(Value::as_f64) {
        if cost.is_finite() {
            result.insert("cost_usd".into(), json!(cost));
        }
    }
    Value::Object(result)
}

fn build_usage_summary(runs: &BTreeMap<String, Value>) -> Value {
    let measured_runs = runs.len();
    let mut runs_with_reported_usage = 0usize;
    let mut input_tokens = 0u64;
    let mut output_tokens = 0u64;
    let mut total_tokens = 0u64;
    let mut cost_usd = 0f64;
    let mut cost_reported = false;
    let mut prompt_chars = 0u64;
    let mut assistant_chars = 0u64;
    for run in runs.values() {
        prompt_chars += run.get("prompt_chars").and_then(Value::as_u64).unwrap_or(0);
        assistant_chars += run
            .get("assistant_chars")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let usage = run.get("usage").cloned().unwrap_or(Value::Null);
        let run_input = usage.get("input_tokens").and_then(Value::as_u64);
        let run_output = usage.get("output_tokens").and_then(Value::as_u64);
        let run_total = usage.get("total_tokens").and_then(Value::as_u64);
        if run_input.is_none() && run_output.is_none() && run_total.is_none() {
            continue;
        }
        runs_with_reported_usage += 1;
        input_tokens += run_input.unwrap_or(0);
        output_tokens += run_output.unwrap_or(0);
        total_tokens +=
            run_total.unwrap_or_else(|| run_input.unwrap_or(0) + run_output.unwrap_or(0));
        if let Some(cost) = usage.get("cost_usd").and_then(Value::as_f64) {
            if cost.is_finite() {
                cost_usd += cost;
                cost_reported = true;
            }
        }
    }
    let token_usage_status = if runs_with_reported_usage > 0 {
        "measured_from_run_records"
    } else {
        "unavailable_no_provider_usage_reported"
    };
    json!({
        "measured_runs": measured_runs,
        "runs_with_reported_usage": runs_with_reported_usage,
        "token_usage_status": token_usage_status,
        "input_tokens": if runs_with_reported_usage > 0 { json!(input_tokens) } else { Value::Null },
        "output_tokens": if runs_with_reported_usage > 0 { json!(output_tokens) } else { Value::Null },
        "total_tokens": if runs_with_reported_usage > 0 { json!(total_tokens) } else { Value::Null },
        "cost_usd": if cost_reported { json!(cost_usd) } else { Value::Null },
        "prompt_chars": prompt_chars,
        "assistant_chars": assistant_chars,
        "billing_api_status": "unavailable_no_provider_billing_api",
        "credit_balance_status": "unavailable_no_provider_billing_api",
    })
}

fn parse_delta_accept(current: &str, text: &str) -> (String, bool) {
    let remaining_chars = MAX_RUN_ASSISTANT_CHARS.saturating_sub(current.chars().count());
    let remaining_bytes = MAX_RUN_ASSISTANT_BYTES.saturating_sub(current.len());
    let remaining_json = MAX_RUN_ASSISTANT_JSON_BYTES.saturating_sub(json_string_bytes(current));
    let text_chars = text.chars().count();
    let mut accepted = String::new();
    let mut accepted_chars = 0usize;
    let mut used_bytes = 0usize;
    let mut used_json = 0usize;
    for ch in text.chars().take(remaining_chars) {
        let size = ch.len_utf8();
        let json_size = json_char_bytes(ch);
        if used_bytes + size > remaining_bytes || used_json + json_size > remaining_json {
            break;
        }
        accepted.push(ch);
        accepted_chars += 1;
        used_bytes += size;
        used_json += json_size;
    }
    (accepted, accepted_chars < text_chars)
}

fn next_revision(previous: Option<i64>, now: i64) -> i64 {
    now.max(previous.unwrap_or(0).saturating_add(1))
}

fn apply_tool_event(run: &mut Value, item: &Value, now: i64) -> Value {
    let mut entry = json!({
        "name": truncate_chars(
            item.get("name").and_then(Value::as_str).unwrap_or("tool"),
            100,
        ),
        "status": truncate_chars(
            item.get("status").and_then(Value::as_str).unwrap_or("completed"),
            40,
        ),
        "call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
        "summary": bounded_json_text(
            item.get("summary").and_then(Value::as_str).unwrap_or(""),
            MAX_TOOL_SUMMARY_CHARS,
            1_024,
        ),
        "ts": now,
    });
    let mut tools = run
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if tools.len() >= MAX_RUN_TOOLS {
        let excess = tools.len() + 1 - MAX_RUN_TOOLS;
        tools.drain(..excess);
        run["tools_truncated"] = json!(true);
    }
    let call_id = entry
        .get("call_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut replaced = false;
    if let Some(cid) = call_id.as_deref() {
        for existing in tools.iter_mut() {
            if existing.get("call_id").and_then(Value::as_str) == Some(cid) {
                let stamp = next_revision(existing.get("ts").and_then(Value::as_i64), now);
                entry["ts"] = json!(stamp);
                *existing = entry.clone();
                replaced = true;
                break;
            }
        }
    }
    if !replaced {
        tools.push(entry.clone());
    }
    while tools.len() > 1 && json_bytes(&tools) > MAX_RUN_TOOLS_JSON_BYTES {
        tools.remove(0);
        run["tools_truncated"] = json!(true);
    }
    if json_bytes(&tools) > MAX_RUN_TOOLS_JSON_BYTES {
        let summary = entry
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let shrunk = bounded_json_text(&summary, MAX_TOOL_SUMMARY_CHARS, 512);
        if let Some(obj) = entry.as_object_mut() {
            obj.insert("summary".into(), json!(shrunk));
        }
        if let Some(last) = tools.last_mut() {
            *last = entry.clone();
        }
        run["tools_truncated"] = json!(true);
    }
    run["tools"] = Value::Array(tools);
    entry
}

fn subagents_json_bytes(subagents: &[Value]) -> usize {
    json_bytes(subagents)
}

fn merge_subagent(run: &mut Value, item: &Value, now: i64) -> Option<Value> {
    let raw_agent_id = item.get("agent_id").and_then(Value::as_str)?.trim();
    if raw_agent_id.is_empty() {
        return None;
    }
    let agent_id = truncate_chars(raw_agent_id, 160);
    let mut subagents = run
        .get("subagents")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let existing_index = subagents
        .iter()
        .position(|entry| entry.get("agent_id").and_then(Value::as_str) == Some(agent_id.as_str()));
    let existing = existing_index
        .map(|index| subagents[index].clone())
        .unwrap_or(Value::Null);
    let incoming_action =
        truncate_chars(item.get("action").and_then(Value::as_str).unwrap_or(""), 60);
    let action = if !incoming_action.is_empty() {
        incoming_action
    } else {
        existing
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("subagent")
            .to_string()
    };
    let active = ["starting", "working"];
    let terminal = ["completed", "failed", "interrupted", "stopped"];
    let all = [
        "starting",
        "working",
        "completed",
        "failed",
        "interrupted",
        "stopped",
    ];
    let incoming_status = normalise_subagent_status(item.get("status")).map(str::to_string);
    let incoming_was_active = incoming_status
        .as_deref()
        .map(|value| active.contains(&value))
        .unwrap_or(false);
    let existing_status = existing
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut status = incoming_status
        .filter(|value| !value.is_empty())
        .or_else(|| {
            if existing_status.is_empty() {
                None
            } else {
                Some(existing_status.clone())
            }
        })
        .unwrap_or_else(|| "starting".to_string());
    let run_status = run
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if terminal.contains(&run_status.as_str()) && active.contains(&status.as_str()) {
        status = match run_status.as_str() {
            "stopped" => "stopped".to_string(),
            "failed" => "failed".to_string(),
            _ => "interrupted".to_string(),
        };
    }
    if terminal.contains(&existing_status.as_str())
        && incoming_was_active
        && action != "resume_agent"
    {
        return None;
    }
    if !all.contains(&status.as_str()) {
        status = if all.contains(&existing_status.as_str()) {
            existing_status.clone()
        } else {
            "starting".to_string()
        };
    }
    let incoming_name = bounded_json_text(
        item.get("name").and_then(Value::as_str).unwrap_or(""),
        80,
        320,
    );
    let incoming_task = bounded_json_text(
        item.get("task").and_then(Value::as_str).unwrap_or(""),
        500,
        2_000,
    );
    let incoming_summary = bounded_json_text(
        item.get("summary").and_then(Value::as_str).unwrap_or(""),
        500,
        2_000,
    );
    let incoming_model = bounded_json_text(
        item.get("model_id").and_then(Value::as_str).unwrap_or(""),
        120,
        480,
    );
    let incoming_harness = bounded_json_text(
        item.get("harness_id").and_then(Value::as_str).unwrap_or(""),
        80,
        320,
    );
    let existing_model = truncate_chars(
        existing
            .get("model_id")
            .and_then(Value::as_str)
            .unwrap_or(""),
        120,
    );
    let name = if !incoming_name.is_empty() {
        incoming_name
    } else {
        let existing_name = existing.get("name").and_then(Value::as_str).unwrap_or("");
        if !existing_name.is_empty() {
            truncate_chars(existing_name, 80)
        } else {
            format!("worker-{}", subagents.len() + 1)
        }
    };
    let harness_source = if !incoming_harness.is_empty() {
        incoming_harness
    } else if let Some(existing_harness) = existing.get("harness_id").and_then(Value::as_str) {
        truncate_chars(existing_harness, 80)
    } else {
        truncate_chars(
            run.get("harness_id").and_then(Value::as_str).unwrap_or(""),
            80,
        )
    };
    let model_id = if !incoming_model.is_empty() {
        json!(incoming_model)
    } else if !existing_model.is_empty() {
        json!(existing_model)
    } else {
        Value::Null
    };
    let task = if !incoming_task.is_empty() {
        incoming_task
    } else {
        truncate_chars(
            existing.get("task").and_then(Value::as_str).unwrap_or(""),
            500,
        )
    };
    let summary = if !incoming_summary.is_empty() {
        incoming_summary
    } else {
        truncate_chars(
            existing
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or(""),
            500,
        )
    };
    let call_id = match item.get("call_id") {
        Some(Value::Null) | None => existing.get("call_id").cloned().unwrap_or(Value::Null),
        Some(value) => {
            let text = match value {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            json!(truncate_chars(&text, 200))
        }
    };
    let started_at_ms = existing
        .get("started_at_ms")
        .and_then(Value::as_i64)
        .unwrap_or(now);
    let finished_value = if terminal.contains(&status.as_str()) {
        json!(existing
            .get("finished_at_ms")
            .and_then(Value::as_i64)
            .filter(|value| *value != 0)
            .unwrap_or(now))
    } else {
        Value::Null
    };
    let permission_mode = run.get("permission_mode").cloned().unwrap_or(Value::Null);
    let updated_at_ms = next_revision(existing.get("updated_at_ms").and_then(Value::as_i64), now);
    let mut entry = json!({
        "agent_id": agent_id,
        "name": name,
        "harness_id": harness_source,
        "model_id": model_id,
        "task": task,
        "status": status,
        "summary": summary,
        "action": action,
        "call_id": call_id,
        "permission_mode": permission_mode,
        "started_at_ms": started_at_ms,
        "updated_at_ms": updated_at_ms,
        "finished_at_ms": finished_value,
    });
    if let Some(steps) = existing.get("steps").and_then(Value::as_array) {
        if !steps.is_empty() {
            entry["steps"] = Value::Array(steps.clone());
        }
    }
    if existing.get("steps_truncated").and_then(Value::as_bool) == Some(true) {
        entry["steps_truncated"] = json!(true);
    }
    let entry_index = if let Some(index) = existing_index {
        subagents[index] = entry.clone();
        index
    } else {
        subagents.push(entry.clone());
        subagents.len() - 1
    };
    while subagents.len() > MAX_RUN_SUBAGENTS {
        subagents.remove(0);
        run["subagents_truncated"] = json!(true);
    }
    while subagents.len() > 1 && subagents_json_bytes(&subagents) > MAX_RUN_SUBAGENTS_JSON_BYTES {
        subagents.remove(0);
        run["subagents_truncated"] = json!(true);
    }
    if subagents_json_bytes(&subagents) > MAX_RUN_SUBAGENTS_JSON_BYTES {
        let mut shrunk_entry = entry.clone();
        if let Some(obj) = shrunk_entry.as_object_mut() {
            let task = obj
                .get("task")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            obj.insert("task".into(), json!(bounded_json_text(&task, 250, 512)));
            let summary = obj
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            obj.insert(
                "summary".into(),
                json!(bounded_json_text(&summary, 250, 512)),
            );
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            obj.insert("name".into(), json!(bounded_json_text(&name, 40, 128)));
        }
        let target = entry_index.min(subagents.len().saturating_sub(1));
        if let Some(slot) = subagents.get_mut(target) {
            *slot = shrunk_entry.clone();
        }
        run["subagents_truncated"] = json!(true);
        run["subagents"] = Value::Array(subagents);
        return Some(shrunk_entry);
    }
    run["subagents"] = Value::Array(subagents);
    Some(entry)
}

fn subagent_steps_json_bytes(subagents: &[Value]) -> usize {
    subagents
        .iter()
        .filter_map(|entry| entry.get("steps"))
        .map(json_bytes)
        .sum()
}

fn trim_oldest_step(subagents: &mut [Value]) -> bool {
    for slot in subagents.iter_mut() {
        let Some(list) = slot.get("steps").and_then(Value::as_array) else {
            continue;
        };
        if list.is_empty() {
            continue;
        }
        let mut list = list.clone();
        list.remove(0);
        if list.is_empty() {
            if let Some(obj) = slot.as_object_mut() {
                obj.remove("steps");
            }
        } else {
            slot["steps"] = Value::Array(list);
        }
        slot["steps_truncated"] = json!(true);
        return true;
    }
    false
}

fn append_subagent_step(run: &mut Value, item: &Value, now: i64) -> Option<Value> {
    let raw_agent_id = item.get("agent_id").and_then(Value::as_str)?.trim();
    if raw_agent_id.is_empty() {
        return None;
    }
    let agent_id = truncate_chars(raw_agent_id, 160);
    let mut subagents = run
        .get("subagents")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let index = subagents.iter().position(|entry| {
        entry.get("agent_id").and_then(Value::as_str) == Some(agent_id.as_str())
    })?;
    let raw_type = item
        .get("step_type")
        .and_then(Value::as_str)
        .unwrap_or("step")
        .trim();
    let step_type = if raw_type.is_empty() {
        "step".to_string()
    } else {
        truncate_chars(raw_type, 40)
    };
    let status = item
        .get("status")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| truncate_chars(value, 40));
    let text = item
        .get("text")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(|value| {
            bounded_json_text(
                value,
                MAX_SUBAGENT_STEP_TEXT_CHARS,
                MAX_SUBAGENT_STEP_TEXT_CHARS * 4,
            )
        });
    let tool_calls: Vec<Value> = item
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .filter_map(Value::as_object)
                .take(MAX_SUBAGENT_STEP_TOOL_CALLS)
                .map(|call| {
                    let name = truncate_chars(
                        call.get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("tool")
                            .trim(),
                        100,
                    );
                    let input = call.get("input").and_then(Value::as_str).unwrap_or("");
                    json!({
                        "name": if name.is_empty() { "tool".to_string() } else { name },
                        "input": bounded_json_text(
                            input,
                            MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS,
                            MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS * 4,
                        ),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    if text.is_none() && tool_calls.is_empty() {
        return None;
    }
    let mut entry = subagents[index].clone();
    let mut steps = entry
        .get("steps")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let next_index = steps
        .last()
        .and_then(|step| step.get("index").and_then(Value::as_u64))
        .map(|value| value + 1)
        .unwrap_or(0);
    let step = json!({
        "index": next_index,
        "type": step_type,
        "status": status,
        "text": text,
        "tool_calls": tool_calls,
    });
    if let Some(last) = steps.last() {
        let duplicate = last.get("type") == step.get("type")
            && last.get("status") == step.get("status")
            && last.get("text") == step.get("text")
            && last.get("tool_calls") == step.get("tool_calls");
        if duplicate {
            return None;
        }
    }
    steps.push(step);
    let mut truncated = entry
        .get("steps_truncated")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    while steps.len() > MAX_SUBAGENT_STEPS {
        steps.remove(0);
        truncated = true;
    }
    entry["steps"] = Value::Array(steps);
    if truncated {
        entry["steps_truncated"] = json!(true);
    }
    let updated_at_ms = next_revision(entry.get("updated_at_ms").and_then(Value::as_i64), now);
    entry["updated_at_ms"] = json!(updated_at_ms);
    subagents[index] = entry;
    let mut guard = 0usize;
    while subagent_steps_json_bytes(&subagents) > MAX_RUN_SUBAGENT_STEPS_JSON_BYTES
        && guard < 10_000
    {
        guard += 1;
        if !trim_oldest_step(&mut subagents) {
            break;
        }
    }
    while subagents_json_bytes(&subagents) > MAX_RUN_SUBAGENTS_JSON_BYTES {
        if !trim_oldest_step(&mut subagents) {
            break;
        }
    }
    let updated = subagents[index].clone();
    run["subagents"] = Value::Array(subagents);
    Some(updated)
}

fn finalize_subagents(run: &mut Value, final_status: &str) {
    let Some(subagents) = run.get_mut("subagents").and_then(Value::as_array_mut) else {
        return;
    };
    let now = now_ms();
    let worker_status = match final_status {
        "stopped" => "stopped",
        "failed" => "failed",
        _ => "interrupted",
    };
    for entry in subagents.iter_mut() {
        let active = entry
            .get("status")
            .and_then(Value::as_str)
            .map(|status| status == "starting" || status == "working")
            .unwrap_or(false);
        if active {
            entry["status"] = json!(worker_status);
            entry["finished_at_ms"] = json!(now);
            let updated_at_ms =
                next_revision(entry.get("updated_at_ms").and_then(Value::as_i64), now);
            entry["updated_at_ms"] = json!(updated_at_ms);
        }
    }
}

fn apply_parser_events(
    runs: &mut BTreeMap<String, Value>,
    run_id: &str,
    events: &[Value],
) -> Vec<(String, Value)> {
    let mut outgoing = Vec::new();
    let Some(run) = runs.get_mut(run_id) else {
        return outgoing;
    };
    if !run.is_object() {
        return outgoing;
    }
    let thread_id = run.get("thread_id").cloned().unwrap_or(Value::Null);
    let surface = run.get("surface").cloned().unwrap_or(Value::Null);
    for item in events {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "delta" => {
                let text = item.get("text").and_then(Value::as_str).unwrap_or("");
                if text.is_empty() {
                    continue;
                }
                let current = run
                    .get("assistant_text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let offset = current.chars().count();
                let (accepted, truncated) = parse_delta_accept(&current, text);
                if truncated {
                    run["output_truncated"] = json!(true);
                }
                if accepted.is_empty() {
                    continue;
                }
                let accepted_chars = accepted.chars().count();
                run["assistant_text"] = json!(format!("{current}{accepted}"));
                run["assistant_chars"] = json!(offset + accepted_chars);
                if run.get("status").and_then(Value::as_str) == Some("running") {
                    run["status"] = json!("streaming");
                }
                outgoing.push((
                    "run.delta".into(),
                    json!({
                        "run_id": run_id,
                        "thread_id": thread_id,
                        "surface": surface,
                        "text": accepted,
                        "offset": offset,
                    }),
                ));
            }
            "tool" => {
                let now = now_ms();
                let entry = apply_tool_event(run, item, now);
                outgoing.push((
                    "run.tool".into(),
                    json!({
                        "run_id": run_id,
                        "thread_id": thread_id,
                        "surface": surface,
                        "tool": entry,
                    }),
                ));
            }
            "subagent" => {
                let now = now_ms();
                if let Some(entry) = merge_subagent(run, item, now) {
                    outgoing.push((
                        "run.subagent".into(),
                        json!({
                            "run_id": run_id,
                            "thread_id": thread_id,
                            "surface": surface,
                            "subagent": entry,
                        }),
                    ));
                }
            }
            "subagent_step" => {
                let now = now_ms();
                if let Some(entry) = append_subagent_step(run, item, now) {
                    outgoing.push((
                        "run.subagent".into(),
                        json!({
                            "run_id": run_id,
                            "thread_id": thread_id,
                            "surface": surface,
                            "subagent": entry,
                        }),
                    ));
                }
            }
            "usage" => {
                let Some(usage) = item.get("usage") else {
                    continue;
                };
                if !usage.is_object() {
                    continue;
                }
                let normalized = normalise_usage(usage, item.get("cost_usd"));
                let mut merged = run
                    .get("usage")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                if let Some(map) = normalized.as_object() {
                    for (key, value) in map {
                        merged.insert(key.clone(), value.clone());
                    }
                }
                let merged_val = Value::Object(merged);
                run["usage"] = merged_val.clone();
                outgoing.push((
                    "run.usage".into(),
                    json!({
                        "run_id": run_id,
                        "thread_id": thread_id,
                        "surface": surface,
                        "usage": merged_val,
                    }),
                ));
            }
            "session" => {
                if let Some(session_id) = item.get("session_id").and_then(Value::as_str) {
                    if !session_id.is_empty() {
                        let bounded = truncate_chars(session_id, 200);
                        run["harness_session_id"] = json!(bounded);
                        outgoing.push((
                            "run.session".into(),
                            json!({
                                "run_id": run_id,
                                "thread_id": thread_id,
                                "surface": surface,
                                "session_id": bounded,
                            }),
                        ));
                    }
                }
            }
            "recovered" => run["error"] = Value::Null,
            "error" => {
                let message = truncate_chars(
                    item.get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("Harness reported an error"),
                    1_000,
                );
                run["error"] = json!(message);
                outgoing.push((
                    "run.error".into(),
                    json!({
                        "run_id": run_id,
                        "thread_id": thread_id,
                        "surface": surface,
                        "message": message,
                    }),
                ));
            }
            _ => {}
        }
    }
    let updated_at_ms = next_revision(run.get("updated_at_ms").and_then(Value::as_i64), now_ms());
    run["updated_at_ms"] = json!(updated_at_ms);
    outgoing
}

fn process_exit_message(exit_code: Option<i32>) -> String {
    match exit_code {
        Some(code) if cfg!(unix) && code < 0 => {
            format!("process was terminated by signal {}", -code)
        }
        Some(code) => format!("process exited with code {code}"),
        None => "process terminated without an exit code".to_string(),
    }
}

fn worker_exit_message(exit_code: Option<i32>) -> String {
    match exit_code {
        Some(code) if cfg!(unix) && code < 0 => {
            format!("worker was terminated by signal {}", -code)
        }
        Some(code) => format!("worker exited with code {code}"),
        None => "worker exited without an exit code".to_string(),
    }
}

fn finalize_run_record(
    prior: &Value,
    terminal: Option<&crate::terminal::TerminalRecord>,
    status: &str,
) -> Value {
    let mut out = prior.clone();
    if !out.is_object() {
        out = json!({});
    }
    let assistant_text = prior
        .get("assistant_text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let assistant_chars = prior
        .get("assistant_chars")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| assistant_text.chars().count() as u64);
    let finished = now_ms();
    let updated_at_ms = next_revision(prior.get("updated_at_ms").and_then(Value::as_i64), finished);
    out["status"] = json!(status);
    out["finished_at_ms"] = json!(finished);
    out["updated_at_ms"] = json!(updated_at_ms);
    out["assistant_chars"] = json!(assistant_chars);
    out["assistant_sha256"] = if assistant_text.is_empty() {
        Value::Null
    } else {
        json!(sha256_hex(assistant_text.as_bytes()))
    };
    if let Some(t) = terminal {
        let was_timed_out = prior
            .get("timed_out")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out["terminal_id"] = json!(t.terminal_id);
        out["pid"] = json!(t.pid);
        out["pgid"] = json!(t.pgid);
        out["exit_code"] = json!(t.exit_code);
        out["timed_out"] = json!(was_timed_out || t.timed_out);
        out["raw_output"] = json!(tail_chars(&t.output, 65_536));
        out["receipt"] = json!({
            "terminal_id": t.terminal_id,
            "terminal_status": t.status,
            "exit_code": t.exit_code,
            "timed_out": t.timed_out,
            "process_tree_gone": t.process_tree_gone,
            "process_group_alive": platform::recorded_group_alive(t.pgid),
            "leader_alive": t.pid.map(platform::process_alive).unwrap_or(false),
        });
        if status == "failed"
            && out.get("error").map(Value::is_null).unwrap_or(true)
            && !was_timed_out
            && !t.timed_out
        {
            out["error"] = json!(process_exit_message(t.exit_code));
        }
    }
    finalize_subagents(&mut out, status);
    out
}

/// The newest session of this thread with this agent, so the next message continues the
/// same conversation. Side chats and helper runs never join the main session.
fn thread_session_to_continue(
    runs: &BTreeMap<String, Value>,
    thread_id: &str,
    harness_id: &str,
) -> Option<String> {
    runs.values()
        .filter(|run| run.get("thread_id").and_then(Value::as_str) == Some(thread_id))
        .filter(|run| run.get("harness_id").and_then(Value::as_str) == Some(harness_id))
        .filter(|run| run.get("surface").and_then(Value::as_str) != Some("side"))
        .filter(|run| run.get("worker_id").is_none_or(Value::is_null))
        .filter(|run| run.get("orchestrator_id").is_none_or(Value::is_null))
        .filter_map(|run| {
            let session = run.get("harness_session_id").and_then(Value::as_str)?;
            if session.is_empty() {
                return None;
            }
            let created = run
                .get("created_at_ms")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            Some((created, session.to_string()))
        })
        .max_by_key(|(created, _)| *created)
        .map(|(_, session)| session)
}

/// What the agent is told when the Several agents switch is on for a fresh session.
const SEVERAL_AGENTS_INSTRUCTION: &str = "Split this task into parts that can be done at the same time. Start one subagent for each part, at most 4. When all parts are finished, join the results and give one answer.";

/// Whether the run that created this session had the Several agents switch on.
fn session_several_agents(runs: &BTreeMap<String, Value>, thread_id: &str, session: &str) -> bool {
    runs.values()
        .filter(|run| run.get("thread_id").and_then(Value::as_str) == Some(thread_id))
        .filter(|run| run.get("harness_session_id").and_then(Value::as_str) == Some(session))
        .filter(|run| run.get("resumed_session_id").is_none_or(Value::is_null))
        .find_map(|run| run.get("several_agents").and_then(Value::as_bool))
        .unwrap_or(false)
}

/// The most of the earlier conversation a fresh start carries.
const MAX_REMEMBERED_CHARS: usize = 16_384;

/// Puts the newest earlier chat messages, at most 16,384 characters, before the new text,
/// so an agent that has no session to continue can still pick up the conversation.
fn prompt_with_earlier_messages(
    messages: &[crate::state_stores::ThreadMessage],
    prompt: &str,
    skip_run_id: Option<&str>,
    reserved_bytes: usize,
) -> String {
    let wrapper = "Earlier messages in this conversation:\n\n\n\nNew message from the user:\n";
    let fixed_overhead = prompt
        .len()
        .saturating_add(wrapper.len())
        .saturating_add(reserved_bytes);
    if fixed_overhead >= MAX_RUN_PROMPT_BYTES {
        return prompt.to_string();
    }
    let room_bytes = MAX_RUN_PROMPT_BYTES
        .saturating_sub(prompt.len())
        .saturating_sub(wrapper.len())
        .saturating_sub(reserved_bytes);
    let mut lines: Vec<String> = Vec::new();
    let mut chars_used = 0usize;
    let mut bytes_used = 0usize;
    for message in messages.iter().rev() {
        if message.kind != "chat" {
            continue;
        }
        if let Some(run_id) = skip_run_id {
            if message.metadata.get("run_id").and_then(Value::as_str) == Some(run_id) {
                continue;
            }
        }
        let text = message.content.trim();
        if text.is_empty() {
            continue;
        }
        let speaker = if message.role == "assistant" {
            "Assistant"
        } else {
            "User"
        };
        let line = format!("{speaker}: {text}");
        let count = line.chars().count();
        let bytes = line.len();
        if chars_used + count > MAX_REMEMBERED_CHARS || bytes_used + bytes > room_bytes {
            if lines.is_empty() {
                let head = format!("{speaker}: ");
                let max_chars = MAX_REMEMBERED_CHARS.saturating_sub(head.chars().count());
                let max_bytes = room_bytes.saturating_sub(head.len());
                let mut clipped = String::new();
                let mut used_bytes = 0usize;
                for (used_chars, ch) in text.chars().enumerate() {
                    let size = ch.len_utf8();
                    if used_chars + 1 > max_chars || used_bytes + size > max_bytes {
                        break;
                    }
                    clipped.push(ch);
                    used_bytes += size;
                }
                lines.push(format!("{head}{clipped}"));
            }
            break;
        }
        chars_used += count;
        bytes_used += bytes + 2;
        lines.push(line);
    }
    if lines.is_empty() {
        return prompt.to_string();
    }
    lines.reverse();
    format!(
        "Earlier messages in this conversation:\n\n{}\n\nNew message from the user:\n{prompt}",
        lines.join("\n\n")
    )
}

fn spawn_thread_run(
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
    spec: RunStartSpec,
) -> RpcFuture {
    Box::pin(async move {
        let tid = spec.thread_id.clone();
        let prompt = spec.prompt.clone();
        let prompt_ids = scan_mention_tab_ids(&prompt);
        let parsed_mention_entries = parse_mention_context(spec.mention_context.as_ref())?;
        let worker_orchestrator = spec.orchestrator_id.clone();
        let worker_id = spec.worker_id.clone();
        if prompt.trim().is_empty() {
            return Err(("invalid_request".into(), "prompt is required".into()));
        }
        let timeout_seconds = normalize_timeout_seconds(spec.timeout_seconds)
            .map_err(|message| ("invalid_request".to_string(), message))?;
        let side = spec.surface.as_deref() == Some("side");
        let retry = spec.retry_of_run_id.is_some();
        let retry_of_run_id = spec.retry_of_run_id.clone();
        let run_provenance = if side {
            json!({"kind": "side-chat-run"})
        } else {
            validate_run_provenance(spec.provenance.as_ref())?
        };

        // Validate and resolve before mutating run or queue state.
        let (
            mut invocation,
            sel,
            profile_env_key,
            cwd,
            run_id,
            terminal_id,
            saved_account,
            account_home,
            account_data_dir,
            continue_session,
            several_agents,
            mention_summary,
            retry_mention_context,
        ) = {
            let s = state.lock().await;
            if !s.threads.threads.contains_key(&tid) {
                return Err(("invalid_request".into(), "unknown thread".into()));
            }
            if side {
                if thread_has_active_side_run(&s.domain.runs, &tid) {
                    return Err((
                        "invalid_request".into(),
                        "thread already has an active side chat run".into(),
                    ));
                }
            } else if let Some(q) = s.threads.queues.get(&tid) {
                if q.active_run_id.is_some() {
                    return Err((
                        "invalid_request".into(),
                        "thread already has an active run".into(),
                    ));
                }
                if !retry && spec.queued_queue_id.is_none() && q.state == "draining" {
                    return Err((
                        "invalid_request".into(),
                        "thread queue is draining; wait for the next queued run".into(),
                    ));
                }
                if !retry && spec.queued_queue_id.is_none() && q.paused {
                    return Err((
                        "invalid_request".into(),
                        "thread queue is paused after stop; resume or cancel queued messages before starting a new run".into(),
                    ));
                }
            }
            let base_selection = spec
                .client_id
                .as_deref()
                .and_then(|cid| s.selections.get(cid))
                .cloned();
            let harness_id = spec
                .harness_id
                .clone()
                .or_else(|| base_selection.as_ref().map(|x| x.harness_id.clone()))
                .unwrap_or_else(|| "codex".to_string());
            let (harnesses, providers) = s.registry.capabilities_parts();
            let switched = atomic_switch_harness_with_profile(
                &harnesses,
                &providers,
                base_selection.as_ref(),
                &harness_id,
                spec.profile_id.as_deref(),
                spec.model_id.as_deref(),
                spec.effort_id.as_deref(),
                spec.permission_mode.as_deref(),
                None,
            )
            .map_err(map_err)?;
            let profile_env_key = switched.profile.as_ref().and_then(|p| p.env_key.clone());
            let sel = switched.selection;
            let supports_subagents = harnesses.iter().any(|item| {
                item.id == sel.harness_id
                    && item.supports.get("subagents").copied().unwrap_or(false)
            });
            let several_agents = !side
                && supports_subagents
                && spec
                    .several_agents
                    .or_else(|| {
                        s.threads
                            .threads
                            .get(&tid)
                            .map(|thread| thread.several_agents)
                    })
                    .unwrap_or(false);
            // A thread message continues the agent's own session of this thread, so the
            // agent remembers the earlier messages. A side chat or a helper never joins it.
            let mut continue_session = if side || retry {
                None
            } else {
                let earlier = s.threads.threads.get(&tid);
                let earlier = earlier.and_then(|thread| thread.continues.as_ref());
                thread_session_to_continue(&s.domain.runs, &tid, &sel.harness_id).or_else(|| {
                    earlier
                        .filter(|session| session.harness_id == sel.harness_id)
                        .map(|session| session.session_id.clone())
                })
            };
            if let Some(session) = continue_session.as_deref() {
                // Codex refuses `--subagents` and `--no-subagents` on resume, so a changed
                // switch starts a fresh session with the earlier messages, like a changed
                // agent does.
                if session_several_agents(&s.domain.runs, &tid, session) != several_agents {
                    continue_session = None;
                }
            }
            let mut mention_entries = parsed_mention_entries.clone();
            redact_mention_context(&mut mention_entries, &s.redactor);
            let mention_block = if mention_entries.is_empty() && prompt_ids.is_empty() {
                None
            } else {
                Some(mention_context_block(&mut mention_entries, &prompt_ids))
            };
            let mention_summary = if mention_entries.is_empty() {
                Value::Null
            } else {
                mention_context_summary(&mention_entries)
            };
            let retry_mention_context = if mention_entries.is_empty() {
                None
            } else {
                Some(mention_context_to_value(&mention_entries))
            };
            let mention_reserved = mention_block.as_ref().map_or(0, |block| {
                block.len() + 2 * RESPONSE_FORMAT_CONTRACT_SEPARATOR.len()
            });
            if prompt.len().saturating_add(mention_reserved) > MAX_RUN_PROMPT_BYTES {
                return Err((
                    "invalid_request".into(),
                    format!(
                        "prompt and mention context exceed the {MAX_RUN_PROMPT_BYTES}-byte run budget"
                    ),
                ));
            }
            let mut turn_prompt = if continue_session.is_some() || side {
                prompt.clone()
            } else {
                let messages = s
                    .threads
                    .threads
                    .get(&tid)
                    .map(|thread| thread.messages.as_slice())
                    .unwrap_or(&[]);
                let skip = if retry {
                    retry_of_run_id.as_deref()
                } else {
                    None
                };
                prompt_with_earlier_messages(messages, &prompt, skip, mention_reserved)
            };
            if several_agents && continue_session.is_none() {
                turn_prompt.push_str("\n\n");
                turn_prompt.push_str(SEVERAL_AGENTS_INSTRUCTION);
            }
            if turn_prompt.len().saturating_add(mention_reserved) > MAX_RUN_PROMPT_BYTES {
                return Err((
                    "invalid_request".into(),
                    format!(
                        "prompt and mention context exceed the {MAX_RUN_PROMPT_BYTES}-byte run budget"
                    ),
                ));
            }
            let invocation = s
                .registry
                .build_run_argv_with_profile_and_mention_block(
                    &sel.harness_id,
                    sel.profile_id.as_deref(),
                    &sel.model_id,
                    &sel.effort_id,
                    &sel.permission_mode,
                    &turn_prompt,
                    mention_block.as_deref(),
                    continue_session.as_deref(),
                    several_agents,
                )
                .map_err(map_err)?;
            let cwd = run_folder(&s, &tid, spec.cwd.clone())?;
            (
                invocation,
                sel,
                profile_env_key,
                cwd,
                new_id(),
                new_id(),
                s.accounts.get(&harness_id).cloned(),
                s.registry.home.clone(),
                s.config.data_dir.clone(),
                continue_session,
                several_agents,
                mention_summary,
                retry_mention_context,
            )
        };

        let sel_harness = sel.harness_id.clone();
        let sel_profile = sel.profile_id.clone();
        let sel_model = sel.model_id.clone();
        let sel_effort = sel.effort_id.clone();
        let sel_permission = sel.permission_mode.clone();

        let mut account_for_run: Option<Account> = None;
        let mut runtime_key_file: Option<accounts::RuntimeKeyFile> = None;
        if let Some(stored) = saved_account.as_ref() {
            let secret_json = {
                let s = state.lock().await;
                s.secrets
                    .get(&accounts::secret_account(&sel_harness))
                    .map_err(map_err)?
                    .ok_or_else(|| {
                        (
                            "invalid_request".to_string(),
                            "The saved account could not be read. Enter it again.".to_string(),
                        )
                    })?
            };
            let mut complete = accounts::merge_secrets(stored, &secret_json).map_err(map_err)?;
            if complete.kind == crate::setup::AccountKind::Vertex {
                if let Some(key_content) = complete.fields.get("key_file").cloned() {
                    let runtime = accounts::materialize_key_file(
                        &account_data_dir,
                        &sel_harness,
                        &key_content,
                    )
                    .map_err(map_err)?;
                    complete.fields.insert(
                        "credential_file".into(),
                        runtime.path().to_string_lossy().into_owned(),
                    );
                    runtime_key_file = Some(runtime);
                }
            }
            let profile_name =
                if sel_harness == "codex" && complete.kind != crate::setup::AccountKind::ApiKey {
                    accounts::write_codex_profile(
                        &account_home,
                        &complete,
                        accounts::CODEX_PROFILE_NAME,
                    )
                    .map_err(map_err)?;
                    Some(accounts::CODEX_PROFILE_NAME)
                } else {
                    None
                };
            accounts::apply_to_invocation(&mut invocation, &sel_harness, &complete, profile_name);
            account_for_run = Some(complete);
        }

        let req = {
            let mut tm = terminals.lock().await;
            let mut r = tm
                .request_command(
                    invocation.argv,
                    cwd.clone(),
                    SAFE_RUN_ENV_KEYS.iter().map(|k| (*k).to_string()).collect(),
                    sel_permission.clone(),
                    json!({"kind": "agent-run", "run_id": run_id}),
                    timeout_seconds,
                    Some(tid.clone()),
                )
                .map_err(map_err)?;
            r.display_argv = invocation.display_argv.clone();
            r.status = "consumed".into();
            tm.approvals.remove(&r.request_id);
            r
        };

        let started_item = {
            let mut s = state.lock().await;
            if !s.threads.threads.contains_key(&tid) {
                return Err(("invalid_request".into(), "unknown thread".into()));
            }
            let started_item = if side {
                if thread_has_active_side_run(&s.domain.runs, &tid) {
                    return Err((
                        "invalid_request".into(),
                        "thread already has an active side chat run".into(),
                    ));
                }
                None
            } else {
                let q =
                    s.threads.queues.entry(tid.clone()).or_insert_with(|| {
                        openbrowser_broker_core::queue::ThreadQueueState::new(&tid)
                    });
                if q.active_run_id.is_some() {
                    return Err((
                        "invalid_request".into(),
                        "thread already has an active run".into(),
                    ));
                }
                if let Some(queue_id) = spec.queued_queue_id.as_deref() {
                    Some(q.start_drained(queue_id, run_id.clone()).map_err(map_err)?)
                } else {
                    if !retry && q.state == "draining" {
                        return Err((
                            "invalid_request".into(),
                            "thread queue is draining; wait for the next queued run".into(),
                        ));
                    }
                    if !retry && q.paused {
                        return Err((
                            "invalid_request".into(),
                            "thread queue is paused after stop; resume or cancel queued messages before starting a new run".into(),
                        ));
                    }
                    q.active_run_id = Some(run_id.clone());
                    q.active_permission_mode = Some(sel.permission_mode.clone());
                    q.state = "running".into();
                    None
                }
            };
            let now = now_ms();
            let mut run_rec = json!({
                "run_id": run_id,
                "thread_id": tid,
                "harness_id": sel_harness,
                "profile_id": sel_profile,
                "model_id": sel_model,
                "effort_id": sel_effort,
                "permission_mode": sel_permission,
                "provider_id": Value::Null,
                "cwd": cwd,
                "display_argv": invocation.display_argv,
                "command_preview": invocation.display_argv,
                "prompt_sha256": sha256_hex(prompt.as_bytes()),
                "prompt_chars": prompt.chars().count(),
                "provenance": run_provenance.clone(),
                "surface": if side { json!("side") } else { Value::Null },
                "status": "starting",
                "created_at_ms": now,
                "updated_at_ms": now,
                "started_at_ms": now,
                "finished_at_ms": Value::Null,
                "terminal_id": terminal_id,
                "pid": Value::Null,
                "pgid": Value::Null,
                "exit_code": Value::Null,
                "assistant_text": "",
                "assistant_chars": 0,
                "assistant_sha256": Value::Null,
                "raw_output": "",
                "output_truncated": false,
                "tools": [],
                "subagents": [],
                "usage": {},
                "harness_session_id": Value::Null,
                "timed_out": false,
                "timeout_seconds": timeout_seconds,
                "error": Value::Null,
                "receipt": Value::Null,
                "assistant_message_id": Value::Null,
                "orchestrator_id": worker_orchestrator.clone(),
                "worker_id": worker_id.clone(),
            });
            // Outside the json! literal, whose breadth is already at the macro limit.
            if let Some(obj) = run_rec.as_object_mut() {
                obj.insert("resumed_session_id".into(), json!(continue_session));
                obj.insert("session_retry".into(), json!(retry));
                obj.insert("retry_of_run_id".into(), json!(retry_of_run_id));
                obj.insert("several_agents".into(), json!(several_agents));
                obj.insert("mention_context".into(), mention_summary);
            }
            s.domain.runs.insert(run_id.clone(), run_rec.clone());
            let forgotten = forget_old_runs(&mut s.domain.runs);
            let redactor = s.redactor.clone();
            let metadata = json!({
                "run_id": run_id,
                "harness_id": sel_harness,
                "profile_id": sel_profile,
                "model_id": sel_model,
                "effort_id": sel_effort,
                "permission_mode": sel_permission,
                "provenance": run_provenance.clone(),
            });
            if !retry {
                match s.threads.append_message(
                    &tid,
                    "user",
                    if side { "side" } else { "chat" },
                    &prompt,
                    metadata,
                    &redactor,
                ) {
                    Ok(msg) => {
                        let _ = s.emit_event(
                            "thread.message",
                            json!({"thread_id": tid, "message": msg}),
                        );
                    }
                    Err(err) => {
                        let _ = s.emit_event(
                            "run.error",
                            json!({"run_id": run_id, "thread_id": tid, "message": err, "surface": if side { json!("side") } else { Value::Null }}),
                        );
                    }
                }
            }
            if !side {
                if let Some(thread) = s.threads.threads.get_mut(&tid) {
                    thread.status = "working".into();
                    if let Some(flag) = spec.several_agents {
                        thread.several_agents = flag;
                    }
                    thread.harness_id = Some(sel_harness.clone());
                    thread.profile_id = sel_profile.clone();
                    thread.model_id = Some(sel_model.clone());
                    thread.effort_id = Some(sel_effort.clone());
                    thread.permission_mode = Some(sel_permission.clone());
                    thread.updated_at_ms = now;
                }
            }
            let _ = s.threads.save();
            let _ = s.domain.save_run(&run_id);
            for old in &forgotten {
                let _ = s.domain.save_run(old);
            }
            let _ = s.emit_event("run.requested", run_rec);
            started_item
        };

        let (redactor, shell_env) = {
            let s = state.lock().await;
            (s.redactor.clone(), s.shell_env.clone())
        };
        let account_env = account_for_run
            .as_ref()
            .map(|account| {
                accounts::environment(
                    &sel_harness,
                    account,
                    runtime_key_file
                        .as_ref()
                        .map(accounts::RuntimeKeyFile::path),
                )
            })
            .unwrap_or_default();
        let mut extra_env = shell_env.user_vars.clone();
        if account_for_run.is_some() {
            for name in accounts::cleared(&sel_harness) {
                extra_env.remove(*name);
            }
            extra_env.extend(account_env);
        }
        if let Some(ref ek) = profile_env_key {
            if !extra_env.contains_key(ek) {
                if let Some(val) = shell_env.env.get(ek) {
                    extra_env.insert(ek.clone(), val.clone());
                } else if let Ok(val) = std::env::var(ek) {
                    if !val.trim().is_empty() {
                        extra_env.insert(ek.clone(), val);
                    }
                }
            }
        }

        let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel::<String>();
        let pending_chunks = Arc::new(AtomicUsize::new(0));
        let parser = Arc::new(std::sync::Mutex::new(HarnessStreamParser::new(
            &sel_harness,
        )));
        {
            let st_w = state.clone();
            let r_w = run_id.clone();
            let parser_w = parser.clone();
            let pending_w = pending_chunks.clone();
            tokio::spawn(async move {
                let mut last_checkpoint_chars = 0u64;
                let mut last_checkpoint_ms = 0i64;
                while let Some(chunk) = chunk_rx.recv().await {
                    let events = match parser_w.lock() {
                        Ok(mut guard) => guard.feed(&chunk),
                        Err(_) => Vec::new(),
                    };
                    let mut s = st_w.lock().await;
                    let now = now_ms();
                    let outgoing = apply_parser_events(&mut s.domain.runs, &r_w, &events);
                    let current_chars = s
                        .domain
                        .runs
                        .get(&r_w)
                        .and_then(|rec| rec.get("assistant_chars"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let non_delta = outgoing.iter().any(|(kind, _)| kind != "run.delta");
                    let checkpoint = !outgoing.is_empty()
                        && (non_delta
                            || current_chars / 16_384 > last_checkpoint_chars / 16_384
                            || now.saturating_sub(last_checkpoint_ms) >= 250);
                    if checkpoint {
                        last_checkpoint_chars = current_chars;
                        last_checkpoint_ms = now;
                        let _ = s.domain.save_run(&r_w);
                    }
                    let mut lost = false;
                    for (event_type, payload) in outgoing {
                        lost |= s.emit_event(&event_type, payload).is_err();
                    }
                    if let Some(run) = s.domain.runs.get_mut(&r_w).filter(|_| lost) {
                        run["error"] = json!("The activity journal could not record this run.");
                    }
                    drop(s);
                    pending_w.fetch_sub(1, Ordering::SeqCst);
                }
            });
        }
        let structured_jsonl_harness =
            matches!(sel_harness.as_str(), "codex" | "claude-code" | "opencode");
        let stderr_text = Arc::new(std::sync::Mutex::new(ErrorText::default()));
        let on_output: OnOutput = {
            let tx = chunk_tx;
            let pending_c = pending_chunks.clone();
            let stderr_c = stderr_text.clone();
            let harness_c = sel_harness.clone();
            Arc::new(move |text, is_stderr| {
                if is_stderr && structured_jsonl_harness {
                    if let Ok(mut kept) = stderr_c.lock() {
                        kept.push(&harness_c, &text);
                    }
                } else {
                    pending_c.fetch_add(1, Ordering::SeqCst);
                    if tx.send(text).is_err() {
                        pending_c.fetch_sub(1, Ordering::SeqCst);
                    }
                }
                Box::pin(std::future::ready(Ok(())))
            })
        };

        let rid_e = run_id.clone();
        let tid_e = tid.clone();
        let st_e = state.clone();
        let tm_e = terminals.clone();
        let parser_x = parser.clone();
        let stderr_e = stderr_text.clone();
        let harness_e = sel_harness.clone();
        let orch_e = worker_orchestrator.clone();
        let wid_e = worker_id.clone();
        let key_cleanup = Arc::new(std::sync::Mutex::new(runtime_key_file.take()));
        let retry_prompt = prompt.clone();
        let retry_timeout = timeout_seconds;
        let on_exit: OnExit = {
            let cleanup = key_cleanup.clone();
            let retry_prompt_x = retry_prompt.clone();
            let retry_mention_context_x = retry_mention_context.clone();
            Arc::new(move |rec| {
                let st2 = st_e.clone();
                let tm2 = tm_e.clone();
                let r2 = rid_e.clone();
                let t2 = tid_e.clone();
                let pending_x = pending_chunks.clone();
                let parser_x = parser_x.clone();
                let stderr_x = stderr_e.clone();
                let harness_x = harness_e.clone();
                let orch_x = orch_e.clone();
                let wid_x = wid_e.clone();
                let cleanup_x = cleanup.clone();
                let retry_prompt = retry_prompt_x.clone();
                let retry_mention_context = retry_mention_context_x.clone();
                tokio::spawn(async move {
                    if let Ok(mut guard) = cleanup_x.lock() {
                        drop(guard.take());
                    }
                    let orch_e = orch_x;
                    let wid_e = wid_x;
                    while pending_x.load(Ordering::SeqCst) > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                    }
                    let flush_events = match parser_x.lock() {
                        Ok(mut guard) => guard.flush(),
                        Err(_) => Vec::new(),
                    };
                    let (next, retry_next) = {
                        let mut s = st2.lock().await;
                        let flush_out = apply_parser_events(&mut s.domain.runs, &r2, &flush_events);
                        for (event_type, payload) in flush_out {
                            let _ = s.emit_event(&event_type, payload);
                        }
                        let prior = s.domain.runs.get(&r2).cloned().unwrap_or_else(|| json!({}));
                        let was_stopping =
                            prior.get("status").and_then(Value::as_str) == Some("stopping");
                        let was_stopped =
                            prior.get("status").and_then(Value::as_str) == Some("stopped");
                        let timed_out = rec.timed_out
                            || prior
                                .get("timed_out")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                        let stop_path = was_stopping || was_stopped || rec.stopped || timed_out;
                        let side_run = prior.get("surface").and_then(Value::as_str) == Some("side");
                        let mut next = if side_run {
                            None
                        } else if let Some(q) = s.threads.queues.get_mut(&t2) {
                            if stop_path {
                                let _ = q.stop_active_run(&r2);
                                None
                            } else {
                                q.complete_active()
                            }
                        } else {
                            None
                        };
                        if prior["run_id"].is_string() && !run_record_active(&prior) {
                            let _ = s.emit_event("terminal.exited", json!(rec));
                            return;
                        }
                        // Agents can report an error and still end with exit code 0.
                        let mut status = if stop_path {
                            "stopped"
                        } else if rec.exit_code == Some(0) && prior["error"].is_null() {
                            "completed"
                        } else {
                            "failed"
                        };
                        let mut final_rec = finalize_run_record(&prior, Some(&rec), status);
                        if status == "failed" {
                            let existing_err =
                                prior.get("error").and_then(Value::as_str).unwrap_or("");
                            if existing_err.trim().is_empty() {
                                if let Ok(mut kept) = stderr_x.lock() {
                                    let text = kept.finish(&harness_x);
                                    let trimmed = text.trim();
                                    if !trimmed.is_empty() {
                                        let summary: String = trimmed.chars().take(1_000).collect();
                                        final_rec["error"] = json!(summary);
                                    }
                                }
                            }
                        }
                        let assistant_text = prior
                            .get("assistant_text")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let has_message = prior
                            .get("assistant_message_id")
                            .and_then(Value::as_str)
                            .is_some();
                        if !has_message && !assistant_text.trim().is_empty() {
                            let redactor = s.redactor.clone();
                            let metadata = json!({
                                "run_id": r2,
                                "harness_id": prior.get("harness_id").cloned().unwrap_or(Value::Null),
                                "model_id": prior.get("model_id").cloned().unwrap_or(Value::Null),
                                "effort_id": prior.get("effort_id").cloned().unwrap_or(Value::Null),
                                "permission_mode": prior.get("permission_mode").cloned().unwrap_or(Value::Null),
                                "status": status,
                                "partial": status == "stopped",
                            });
                            match s.threads.append_message(
                                &t2,
                                "assistant",
                                if side_run { "side" } else { "chat" },
                                &assistant_text,
                                metadata,
                                &redactor,
                            ) {
                                Ok(msg) => {
                                    if let Some(obj) = final_rec.as_object_mut() {
                                        obj.insert(
                                            "assistant_message_id".into(),
                                            json!(msg.message_id),
                                        );
                                    }
                                    let _ = s.emit_event(
                                        "thread.message",
                                        json!({"thread_id": t2, "message": msg}),
                                    );
                                }
                                Err(reason) => {
                                    if status == "completed" {
                                        status = "failed";
                                    }
                                    final_rec["status"] = json!(status);
                                    final_rec["error"] =
                                        json!(format!("the answer could not be saved: {reason}"));
                                }
                            }
                        }
                        if !side_run {
                            if let Some(thread) = s.threads.threads.get_mut(&t2) {
                                thread.status = if status == "stopped" {
                                    "settled".into()
                                } else {
                                    "active".into()
                                };
                                thread.updated_at_ms = now_ms();
                            }
                        }
                        // A session can be gone (cleared disk, another machine). The message
                        // then starts once more without the session, with the earlier messages.
                        let retry_this = !side_run
                            && status == "failed"
                            && !stop_path
                            && orch_e.is_none()
                            && prior
                                .get("resumed_session_id")
                                .and_then(Value::as_str)
                                .is_some()
                            && prior.get("session_retry").and_then(Value::as_bool) != Some(true)
                            && prior
                                .get("assistant_text")
                                .and_then(Value::as_str)
                                .is_none_or(|text| text.trim().is_empty());
                        let mut retry_next: Option<RunStartSpec> = None;
                        if retry_this {
                            next = None;
                            final_rec["superseded_by_retry"] = json!(true);
                            retry_next = Some(RunStartSpec {
                                thread_id: t2.clone(),
                                prompt: retry_prompt.clone(),
                                harness_id: prior
                                    .get("harness_id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string),
                                profile_id: prior
                                    .get("profile_id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string),
                                model_id: prior
                                    .get("model_id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string),
                                effort_id: prior
                                    .get("effort_id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string),
                                permission_mode: prior
                                    .get("permission_mode")
                                    .and_then(Value::as_str)
                                    .map(str::to_string),
                                cwd: prior.get("cwd").and_then(Value::as_str).map(str::to_string),
                                timeout_seconds: retry_timeout,
                                client_id: None,
                                queued_queue_id: None,
                                orchestrator_id: None,
                                worker_id: None,
                                surface: None,
                                provenance: prior.get("provenance").cloned(),
                                retry_of_run_id: Some(r2.clone()),
                                several_agents: prior
                                    .get("several_agents")
                                    .and_then(Value::as_bool),
                                mention_context: retry_mention_context,
                            });
                        }
                        s.domain.runs.insert(r2.clone(), final_rec.clone());
                        let _ = s.threads.save();
                        let _ = s.domain.save_run(&r2);
                        let mut worker_event: Option<Value> = None;
                        let mut orchestrator_event: Option<Value> = None;
                        let mut worker_error: Option<String> = None;
                        if let (Some(oid), Some(_wid)) = (orch_e.as_deref(), wid_e.as_deref()) {
                            let outcome_error = if status == "failed" {
                                prior
                                    .get("error")
                                    .and_then(Value::as_str)
                                    .map(str::to_string)
                                    .or_else(|| Some(worker_exit_message(rec.exit_code)))
                            } else {
                                None
                            };
                            let sync_now = now_ms();
                            if let Some(orch) = s.domain.orchestrators.get_mut(oid) {
                                match orch.apply_run_outcome(
                                    &r2,
                                    status,
                                    outcome_error.as_deref(),
                                    rec.exit_code,
                                    Some(rec.process_tree_gone),
                                    sync_now,
                                ) {
                                    Ok(Some(sync)) => {
                                        worker_event = Some(
                                            serde_json::to_value(&sync.worker)
                                                .unwrap_or(Value::Null),
                                        );
                                        if sync.orchestrator_transition.is_some() {
                                            orchestrator_event = Some(
                                                serde_json::to_value(&*orch).unwrap_or(Value::Null),
                                            );
                                        }
                                    }
                                    Ok(None) => {}
                                    Err(err) => worker_error = Some(err),
                                }
                            }
                            if worker_event.is_some() {
                                let _ = s.domain.save_orchestrators();
                            }
                        }
                        if let Some(message) = worker_error {
                            let _ = s.emit_event(
                            "worker.error",
                            json!({"orchestrator_id": orch_e, "worker_id": wid_e, "message": message}),
                        );
                        }
                        let _ = s.emit_event(
                            "terminal.exited",
                            serde_json::to_value(&rec).unwrap_or(Value::Null),
                        );
                        if !was_stopped && !retry_this {
                            let event = if status == "stopped" {
                                "run.stopped"
                            } else if status == "completed" {
                                "run.completed"
                            } else {
                                "run.failed"
                            };
                            let _ = s.emit_event(event, final_rec);
                        }
                        if let Some(worker) = worker_event {
                            let _ = s.emit_event("worker.updated", worker);
                        }
                        if let Some(orch) = orchestrator_event {
                            let _ = s.emit_event("orchestrator.updated", orch);
                        }
                        (next, retry_next)
                    };
                    if let Some(spec) = retry_next {
                        if let Err((_, message)) =
                            spawn_thread_run(st2.clone(), tm2.clone(), spec).await
                        {
                            let mut s = st2.lock().await;
                            if let Some(rec) = s.domain.runs.get_mut(&r2) {
                                rec["status"] = json!("failed");
                                rec["error"] = json!(message.clone());
                            }
                            let rec = s.domain.runs.get(&r2).cloned().unwrap_or(Value::Null);
                            let _ = s.domain.save_run(&r2);
                            if let Some(thread) = s.threads.threads.get_mut(&t2) {
                                thread.status = "active".into();
                                thread.updated_at_ms = now_ms();
                            }
                            if let Some(q) = s.threads.queues.get_mut(&t2) {
                                if q.state == "draining" {
                                    if let Some(front) = q.queue.front() {
                                        let queue_id = front.queue_id.clone();
                                        q.drain_failed(&queue_id);
                                    }
                                } else if q.state == "running" {
                                    q.fail_active(None);
                                }
                            }
                            let _ = s.threads.save();
                            let _ = s.emit_event("run.failed", rec);
                            let _ = s.emit_event(
                                "thread.queue.failed",
                                json!({"thread_id": t2, "message": message}),
                            );
                        }
                    } else if let Some(item) = next {
                        let (harness_id, profile_id, model_id, effort_id) = {
                            let s = st2.lock().await;
                            match s.threads.threads.get(&t2) {
                                Some(thread) => (
                                    thread.harness_id.clone(),
                                    thread.profile_id.clone(),
                                    thread.model_id.clone(),
                                    thread.effort_id.clone(),
                                ),
                                None => (None, None, None, None),
                            }
                        };
                        let spawned = spawn_thread_run(
                            st2.clone(),
                            tm2,
                            RunStartSpec {
                                thread_id: t2.clone(),
                                prompt: item.prompt.clone(),
                                harness_id,
                                profile_id,
                                model_id,
                                effort_id,
                                permission_mode: Some(item.permission_mode.clone()),
                                cwd: None,
                                timeout_seconds: 0.0,
                                client_id: None,
                                queued_queue_id: Some(item.queue_id.clone()),
                                orchestrator_id: None,
                                worker_id: None,
                                surface: None,
                                provenance: item.provenance.clone(),
                                retry_of_run_id: None,
                                several_agents: None,
                                mention_context: item.mention_context.clone(),
                            },
                        )
                        .await;
                        if let Err((_, message)) = spawned {
                            let mut s = st2.lock().await;
                            if let Some(q) = s.threads.queues.get_mut(&t2) {
                                q.drain_failed(&item.queue_id);
                            }
                            let _ = s.threads.save();
                            let _ = s.emit_event(
                                "thread.queue.failed",
                                json!({"thread_id": t2, "message": message}),
                            );
                        }
                    }
                });
                Box::pin(std::future::ready(Ok(())))
            })
        };

        let launch = Launch {
            terminal_id: terminal_id.clone(),
            request: req,
            redactor,
            shell_env: Some(shell_env),
            extra_env,
            stdin: invocation.stdin,
            format: if structured_jsonl_harness || sel_harness == "cursor" {
                Format::JsonLines
            } else {
                Format::Text
            },
        };
        let started = TerminalManager::start(terminals.clone(), launch, on_output, on_exit).await;
        if let Ok(term) = &started {
            let run = state.lock().await.domain.runs.get(&run_id).cloned();
            if run.is_none_or(|run| run["status"] == "stopping" || !run_record_active(&run)) {
                let _ = TerminalManager::stop(&terminals, &term.terminal_id).await;
            }
        }
        match started {
            Ok(term) => {
                let mut s = state.lock().await;
                let mut started_rec = Value::Null;
                let mut still_active = false;
                if let Some(rec) = s.domain.runs.get_mut(&run_id) {
                    let current_status = rec
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("starting")
                        .to_string();
                    rec["terminal_id"] = json!(term.terminal_id);
                    rec["pid"] = json!(term.pid);
                    rec["pgid"] = json!(term.pgid);
                    rec["started_at_ms"] = json!(term.started_at_ms);
                    rec["updated_at_ms"] = json!(now_ms());
                    if matches!(
                        current_status.as_str(),
                        "starting" | "running" | "streaming"
                    ) {
                        rec["status"] = json!("running");
                        still_active = true;
                    }
                    started_rec = rec.clone();
                }
                let _ = s.domain.save_run(&run_id);
                let mut worker_attached: Option<Value> = None;
                let mut worker_attach_error: Option<String> = None;
                if let (Some(oid), Some(wid)) =
                    (worker_orchestrator.as_deref(), worker_id.as_deref())
                {
                    let attach_now = now_ms();
                    if let Some(orch) = s.domain.orchestrators.get_mut(oid) {
                        match orch.attach_run(
                            wid,
                            run_id.clone(),
                            term.terminal_id.clone(),
                            term.pid,
                            term.pgid,
                            attach_now,
                        ) {
                            Ok(worker) => {
                                worker_attached =
                                    Some(serde_json::to_value(&worker).unwrap_or(Value::Null));
                            }
                            Err(err) => worker_attach_error = Some(err),
                        }
                    }
                    if worker_attached.is_some() {
                        let _ = s.domain.save_orchestrators();
                    }
                }
                if let Some(worker) = worker_attached {
                    let _ = s.emit_event("worker.updated", worker);
                }
                if let Some(message) = worker_attach_error {
                    let _ = s.emit_event(
                        "worker.error",
                        json!({"orchestrator_id": worker_orchestrator, "worker_id": worker_id, "message": message}),
                    );
                }
                if !started_rec.is_null() {
                    if still_active {
                        let _ = s.emit_event("run.started", started_rec.clone());
                    }
                    Ok(started_rec)
                } else {
                    Ok(json!({
                        "run_id": run_id,
                        "terminal_id": term.terminal_id,
                        "status": "running"
                    }))
                }
            }
            Err(err) => {
                let mut s = state.lock().await;
                let now = now_ms();
                if let Some(rec) = s.domain.runs.get_mut(&run_id) {
                    rec["status"] = json!("failed");
                    rec["error"] = json!(err);
                    rec["receipt"] = not_started_receipt(&err);
                    rec["finished_at_ms"] = json!(now);
                    rec["updated_at_ms"] = json!(now);
                }
                if !side {
                    if let Some(q) = s.threads.queues.get_mut(&tid) {
                        q.fail_active(started_item);
                    }
                    if let Some(thread) = s.threads.threads.get_mut(&tid) {
                        thread.status = "active".into();
                        thread.updated_at_ms = now;
                    }
                }
                let _ = s.threads.save();
                let _ = s.domain.save_run(&run_id);
                let _ = s.emit_event(
                    "run.error",
                    json!({"run_id": run_id, "thread_id": tid, "message": err, "surface": if side { json!("side") } else { Value::Null }}),
                );
                if !side {
                    let _ = s.emit_event(
                        "thread.queue.failed",
                        json!({"thread_id": tid, "message": err}),
                    );
                }
                let mut failed_worker: Option<Value> = None;
                if let (Some(oid), Some(wid)) =
                    (worker_orchestrator.as_deref(), worker_id.as_deref())
                {
                    if let Some(orch) = s.domain.orchestrators.get_mut(oid) {
                        if let Ok(worker) = orch.record_launch_failure(wid, err.clone(), now) {
                            failed_worker =
                                Some(serde_json::to_value(&worker).unwrap_or(Value::Null));
                        }
                    }
                    if failed_worker.is_some() {
                        let _ = s.domain.save_orchestrators();
                    }
                }
                if let Some(worker) = failed_worker {
                    let _ = s.emit_event("worker.updated", worker);
                }
                Err(("internal_error".into(), err))
            }
        }
    })
}

struct OrchestratorStopRequest {
    orchestrator_id: String,
    only_run_id: Option<String>,
    cancel_orchestrator: bool,
}

struct OrchestratorStopTarget {
    worker_id: String,
    run_id: Option<String>,
    thread_id: String,
    terminal_id: Option<String>,
}

/// EX32 / EX38: stops every active worker terminal for the requested orchestrators,
/// finalizes child runs with receipts, settles child threads, and never widens permissions.
async fn stop_orchestrator_targets(
    state: &Arc<Mutex<BrokerState>>,
    terminals: &Arc<Mutex<TerminalManager>>,
    requests: Vec<OrchestratorStopRequest>,
) -> Vec<String> {
    let mut plans: Vec<(String, bool, Vec<OrchestratorStopTarget>)> = Vec::new();
    {
        let mut s = state.lock().await;
        let now = now_ms();
        let mut dirty = false;
        for req in &requests {
            let Some(orch) = s.domain.orchestrators.get_mut(&req.orchestrator_id) else {
                continue;
            };
            if orch.is_terminal() {
                continue;
            }
            if req.cancel_orchestrator {
                orch.begin_stop(now);
                dirty = true;
            }
            let targets: Vec<OrchestratorStopTarget> = orch
                .workers
                .iter()
                .filter(|w| !w.is_terminal())
                .filter(|w| {
                    req.only_run_id
                        .as_deref()
                        .map(|rid| w.run_id.as_deref() == Some(rid))
                        .unwrap_or(true)
                })
                .map(|w| OrchestratorStopTarget {
                    worker_id: w.worker_id.clone(),
                    run_id: w.run_id.clone(),
                    thread_id: w.thread_id.clone(),
                    terminal_id: w.terminal_id.clone(),
                })
                .collect();
            if !targets.is_empty() || req.cancel_orchestrator {
                plans.push((
                    req.orchestrator_id.clone(),
                    req.cancel_orchestrator,
                    targets,
                ));
            }
        }
        if dirty {
            let _ = s.domain.save_orchestrators();
        }
    }
    if plans.is_empty() {
        return Vec::new();
    }

    let mut stopped_terminals: HashMap<String, crate::terminal::TerminalRecord> = HashMap::new();
    let mut terminal_errors: HashMap<String, String> = HashMap::new();
    {
        for (_, _, targets) in &plans {
            for t in targets {
                let Some(tid) = t.terminal_id.as_deref() else {
                    continue;
                };
                if stopped_terminals.contains_key(tid) || terminal_errors.contains_key(tid) {
                    continue;
                }
                match TerminalManager::stop(terminals, tid).await {
                    Ok(rec) => {
                        stopped_terminals.insert(tid.to_string(), rec);
                    }
                    Err(err) => {
                        // A terminal that was never registered has no process tree to kill.
                        if !err.contains("unknown terminal_id") {
                            terminal_errors.insert(tid.to_string(), err);
                        }
                    }
                }
            }
        }
    }

    let mut stopped_workers = Vec::new();
    let mut events: Vec<(String, Value)> = Vec::new();
    {
        let mut s = state.lock().await;
        let mut runs_dirty: Vec<String> = Vec::new();
        let mut threads_dirty = false;
        for (oid, cancel, targets) in &plans {
            let now = now_ms();
            for t in targets {
                stopped_workers.push(t.worker_id.clone());
                let terminal_rec = t
                    .terminal_id
                    .as_deref()
                    .and_then(|tid| stopped_terminals.get(tid).cloned());
                let terminal_err = t
                    .terminal_id
                    .as_deref()
                    .and_then(|tid| terminal_errors.get(tid).cloned());
                let exit_code = terminal_rec.as_ref().and_then(|r| r.exit_code);
                let gone = terminal_rec
                    .as_ref()
                    .map(|r| r.process_tree_gone)
                    .unwrap_or(true);
                if let Some(run_id) = t.run_id.as_deref() {
                    let prior = s.domain.runs.get(run_id).cloned();
                    let mut outcome_status = "stopped".to_string();
                    if let Some(prior) = prior {
                        let prior_status = prior
                            .get("status")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if matches!(prior_status.as_str(), "completed" | "failed" | "stopped") {
                            outcome_status = prior_status;
                        } else {
                            let mut rec =
                                finalize_run_record(&prior, terminal_rec.as_ref(), "stopped");
                            if let Some(err) = terminal_err.as_deref() {
                                rec["error"] = json!(err);
                                rec["receipt"] = json!({
                                    "terminal_id": t.terminal_id,
                                    "process_tree_gone": false,
                                    "process_group_alive": Value::Null,
                                    "leader_alive": Value::Null,
                                    "error": err,
                                });
                            }
                            s.domain.runs.insert(run_id.to_string(), rec.clone());
                            runs_dirty.push(run_id.to_string());
                            events.push(("run.stopped".into(), rec));
                        }
                    }
                    let mut worker_snapshot = None;
                    let mut outcome_error = None;
                    if let Some(orch) = s.domain.orchestrators.get_mut(oid) {
                        match orch.apply_run_outcome(
                            run_id,
                            &outcome_status,
                            terminal_err.as_deref(),
                            exit_code,
                            Some(gone),
                            now,
                        ) {
                            Ok(Some(sync)) => worker_snapshot = Some(sync.worker),
                            Ok(None) => {}
                            Err(err) => outcome_error = Some(err),
                        }
                    }
                    if let Some(err) = outcome_error {
                        events.push((
                            "worker.error".into(),
                            json!({"orchestrator_id": oid, "worker_id": t.worker_id, "message": err}),
                        ));
                    }
                    if let Some(w) = worker_snapshot {
                        if let Ok(v) = serde_json::to_value(&w) {
                            events.push(("worker.updated".into(), v));
                        }
                    }
                    if let Some(thread) = s.threads.threads.get_mut(&t.thread_id) {
                        if thread.status != "settled" {
                            thread.status = "settled".into();
                            thread.updated_at_ms = now;
                            threads_dirty = true;
                        }
                    }
                    if let Some(q) = s.threads.queues.get_mut(&t.thread_id) {
                        let _ = q.stop_active_run(run_id);
                    }
                } else {
                    let mut worker_snapshot = None;
                    if let Some(orch) = s.domain.orchestrators.get_mut(oid) {
                        if orch
                            .update_worker_status(&t.worker_id, "stopped", false, now)
                            .is_ok()
                        {
                            worker_snapshot = orch
                                .workers
                                .iter()
                                .find(|w| w.worker_id == t.worker_id)
                                .cloned();
                        }
                    }
                    if let Some(w) = worker_snapshot {
                        if let Ok(v) = serde_json::to_value(&w) {
                            events.push(("worker.updated".into(), v));
                        }
                    }
                }
                if let Some(rec) = terminal_rec {
                    events.push((
                        "terminal.stopped".into(),
                        serde_json::to_value(&rec).unwrap_or(Value::Null),
                    ));
                }
            }
            if *cancel {
                if let Some(orch) = s.domain.orchestrators.get_mut(oid) {
                    let _ = orch.stop_parent(now);
                }
            }
            if let Some(orch) = s.domain.orchestrators.get(oid) {
                if let Ok(value) = serde_json::to_value(orch) {
                    events.push(("orchestrator.updated".into(), value));
                }
            }
        }
        let _ = s.domain.save_orchestrators();
        if !runs_dirty.is_empty() {
            let ids: Vec<&str> = runs_dirty.iter().map(String::as_str).collect();
            let _ = s.domain.save_runs(&ids);
        }
        if threads_dirty || !plans.is_empty() {
            let _ = s.threads.save();
        }
        for (event_type, payload) in events {
            let _ = s.emit_event(&event_type, payload);
        }
    }
    stopped_workers
}

fn worker_project_ref(
    s: &BrokerState,
    explicit: Option<&str>,
    thread_project: Option<&str>,
) -> Option<String> {
    let raw = explicit
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .or_else(|| thread_project.map(str::trim).filter(|v| !v.is_empty()))?;
    if let Some(found) = s
        .projects
        .projects
        .values()
        .find(|p| p.id == raw || p.path == raw || p.name == raw)
    {
        return Some(found.id.clone());
    }
    Some(raw.to_string())
}

struct WorkerLaunchPlan {
    worker_id: String,
    thread_id: String,
    worktree_slug: String,
    harness_id: String,
    model_id: String,
    effort_id: String,
    permission_mode: String,
    summary: String,
    prompt: String,
    project_ref: Option<String>,
    timeout_seconds: f64,
}

async fn start_orchestrator(
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
    payload: Value,
) -> Result<Value, (String, String)> {
    let oid = payload["orchestrator_id"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    if oid.is_empty() {
        return Err((
            "invalid_request".into(),
            "orchestrator_id is required".into(),
        ));
    }
    let workers_spec = payload
        .get("workers")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if workers_spec.is_empty() {
        return Err((
            "invalid_request".into(),
            "at least one worker spec is required".into(),
        ));
    }
    let top_project = payload
        .get("project_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    let base_ref = payload
        .get("base")
        .and_then(Value::as_str)
        .map(str::to_string);

    // Phase A: validate everything and persist the launching worker records before
    // any worktree, thread, or process side effect begins.
    let mut launches: Vec<WorkerLaunchPlan> = Vec::new();
    let parent_thread_project: Option<String>;
    {
        let mut s = state.lock().await;
        let orch_snapshot = s
            .domain
            .orchestrators
            .get(&oid)
            .cloned()
            .ok_or_else(|| ("invalid_request".into(), "unknown orchestrator_id".into()))?;
        if orch_snapshot.is_terminal() {
            return Err((
                "invalid_request".into(),
                "orchestrator is already terminal".into(),
            ));
        }
        let parent_thread = s
            .threads
            .threads
            .get(&orch_snapshot.parent_thread_id)
            .cloned()
            .ok_or_else(|| ("invalid_request".into(), "unknown parent thread".into()))?;
        parent_thread_project = parent_thread.project.clone();
        let ceiling = match parent_thread.permission_mode.as_deref() {
            Some(current) => {
                intersect_permission_mode(current, &orch_snapshot.parent_permission_mode)
                    .map_err(map_err)?
            }
            None => orch_snapshot.parent_permission_mode.clone(),
        };
        let (harnesses, providers) = s.registry.capabilities_parts();
        let parent_harness = parent_thread.harness_id.clone();
        let now = now_ms();
        let mut planned: Vec<WorkerLaunchPlan> = Vec::new();
        for spec in workers_spec {
            let prompt = spec
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if prompt.is_empty() {
                return Err((
                    "invalid_request".into(),
                    "worker prompt is required; workers are launched from typed specs, not page content"
                        .into(),
                ));
            }
            openbrowser_broker_core::capabilities::validate_run_prompt(&prompt).map_err(map_err)?;
            let worker_id = spec
                .get("worker_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(new_id);
            let thread_id = spec
                .get("thread_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(new_id);
            let worktree_slug = spec
                .get("worktree_slug")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("worker-{}", &new_id()[..8]));
            let harness_id = spec
                .get("harness_id")
                .and_then(Value::as_str)
                .filter(|v| !v.trim().is_empty())
                .map(str::to_string)
                .or_else(|| parent_harness.clone())
                .unwrap_or_else(|| "codex".to_string());
            let requested_permission = spec
                .get("permission_mode")
                .and_then(Value::as_str)
                .unwrap_or("supervised");
            let switched = atomic_switch_harness(
                &harnesses,
                &providers,
                None,
                &harness_id,
                spec.get("model_id").and_then(Value::as_str),
                spec.get("effort_id").and_then(Value::as_str),
                Some(requested_permission),
                Some(&ceiling),
            )
            .map_err(map_err)?;
            let sel = switched.selection;
            let verified =
                intersect_permission_mode(&ceiling, &sel.permission_mode).map_err(map_err)?;
            if verified != sel.permission_mode {
                return Err((
                    "permission_denied".into(),
                    "worker_escalates_permission: worker permission exceeds the parent ceiling"
                        .into(),
                ));
            }
            let summary = spec
                .get("summary")
                .and_then(Value::as_str)
                .filter(|v| !v.trim().is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    let first_line = prompt.lines().next().unwrap_or("worker task").trim();
                    truncate_chars(first_line, 80)
                });
            let project_ref = worker_project_ref(
                &s,
                spec.get("project_id")
                    .and_then(Value::as_str)
                    .or(top_project.as_deref()),
                parent_thread_project.as_deref(),
            );
            let timeout_seconds = normalize_timeout_seconds(
                spec.get("timeout_seconds")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
            )
            .map_err(map_err)?;
            let plan = WorkerLaunchPlan {
                worker_id: worker_id.clone(),
                thread_id: thread_id.clone(),
                worktree_slug: worktree_slug.clone(),
                harness_id: sel.harness_id.clone(),
                model_id: sel.model_id.clone(),
                effort_id: sel.effort_id.clone(),
                permission_mode: sel.permission_mode.clone(),
                summary: summary.clone(),
                prompt,
                project_ref,
                timeout_seconds,
            };
            planned.push(plan);
            let _ = (worker_id, thread_id, worktree_slug, harness_id);
        }
        let orch = s
            .domain
            .orchestrators
            .get_mut(&oid)
            .ok_or_else(|| ("invalid_request".into(), "unknown orchestrator_id".into()))?;
        // Tighten the stored ceiling to the current parent thread permission so the
        // persisted invariant `parent_permission ∩ worker_permission == worker_permission` holds.
        orch.parent_permission_mode = ceiling.clone();
        orch.mark_launching(now);
        let mut added_workers = Vec::new();
        for plan in planned {
            let _ = orch
                .add_worker(
                    plan.worker_id.clone(),
                    plan.thread_id.clone(),
                    plan.worktree_slug.clone(),
                    plan.harness_id.clone(),
                    plan.model_id.clone(),
                    &plan.permission_mode,
                    plan.summary.clone(),
                    now,
                )
                .map_err(map_err)?;
            if let Some(w) = orch
                .workers
                .iter_mut()
                .find(|w| w.worker_id == plan.worker_id)
            {
                w.effort_id = Some(plan.effort_id.clone());
                added_workers.push(w.clone());
            }
            launches.push(plan);
        }
        s.domain.save_orchestrators().map_err(map_err)?;
        for worker in &added_workers {
            let _ = s.emit_event(
                "worker.started",
                serde_json::to_value(worker).unwrap_or(Value::Null),
            );
        }
    }

    // Phase B: create the real worktree, child thread, and harness run for each worker.
    for launch in &launches {
        let worktree_result = {
            let mut s = state.lock().await;
            let create = s.projects.create_worktree(
                launch.project_ref.as_deref(),
                &launch.worktree_slug,
                None,
                base_ref.as_deref(),
            );
            let mut failure: Option<String> = None;
            let outcome = match create {
                Ok(wt) => {
                    let mut attached = None;
                    let mut attach_err = None;
                    if let Some(orch) = s.domain.orchestrators.get_mut(&oid) {
                        match orch.attach_worktree(
                            &launch.worker_id,
                            wt.id.clone(),
                            wt.path.clone(),
                            wt.branch.clone(),
                            wt.slug.clone(),
                            now_ms(),
                        ) {
                            Ok(w) => attached = Some(w),
                            Err(err) => attach_err = Some(err),
                        }
                    }
                    if let Some(w) = attached {
                        let _ = s.domain.save_orchestrators();
                        let _ = s.emit_event(
                            "worker.updated",
                            serde_json::to_value(&w).unwrap_or(Value::Null),
                        );
                        Ok(wt)
                    } else {
                        let msg = attach_err.unwrap_or_else(|| "worktree attach failed".into());
                        failure = Some(msg.clone());
                        Err(msg)
                    }
                }
                Err(err) => {
                    failure = Some(err.clone());
                    Err(err)
                }
            };
            if let Some(msg) = failure {
                let redacted = match s.redactor.redact_value(&json!(msg)) {
                    Value::String(text) => text,
                    other => other.to_string(),
                };
                let mut failed_worker = None;
                if let Some(orch) = s.domain.orchestrators.get_mut(&oid) {
                    if let Ok(w) = orch.record_launch_failure(&launch.worker_id, redacted, now_ms())
                    {
                        failed_worker = Some(w);
                    }
                }
                if failed_worker.is_some() {
                    let _ = s.domain.save_orchestrators();
                }
                if let Some(w) = failed_worker {
                    let _ = s.emit_event(
                        "worker.updated",
                        serde_json::to_value(&w).unwrap_or(Value::Null),
                    );
                }
            }
            outcome
        };
        let worktree = match worktree_result {
            Ok(wt) => wt,
            Err(_) => continue,
        };

        let thread_created = {
            let mut s = state.lock().await;
            let thread_payload_value = json!({
                "title": launch.summary,
                "status": "active",
                "project": parent_thread_project,
                "branch": worktree.branch,
                "worktree": worktree.path,
                "harness_id": launch.harness_id,
                "model_id": launch.model_id,
                "effort_id": launch.effort_id,
                "permission_mode": launch.permission_mode,
            });
            match s
                .threads
                .create_with_thread_id(&launch.thread_id, &thread_payload_value)
            {
                Ok(rec) => {
                    let _ = s.emit_event(
                        "thread.created",
                        serde_json::to_value(&rec).unwrap_or(Value::Null),
                    );
                    Ok(())
                }
                Err(err) => {
                    let redacted = match s.redactor.redact_value(&json!(err)) {
                        Value::String(text) => text,
                        other => other.to_string(),
                    };
                    let mut failed_worker = None;
                    if let Some(orch) = s.domain.orchestrators.get_mut(&oid) {
                        if let Ok(w) =
                            orch.record_launch_failure(&launch.worker_id, redacted, now_ms())
                        {
                            failed_worker = Some(w);
                        }
                    }
                    if failed_worker.is_some() {
                        let _ = s.domain.save_orchestrators();
                    }
                    if let Some(w) = failed_worker {
                        let _ = s.emit_event(
                            "worker.updated",
                            serde_json::to_value(&w).unwrap_or(Value::Null),
                        );
                    }
                    Err(err)
                }
            }
        };
        if thread_created.is_err() {
            continue;
        }

        let spawn_result = spawn_thread_run(
            state.clone(),
            terminals.clone(),
            RunStartSpec {
                thread_id: launch.thread_id.clone(),
                prompt: launch.prompt.clone(),
                harness_id: Some(launch.harness_id.clone()),
                profile_id: None,
                model_id: Some(launch.model_id.clone()),
                effort_id: Some(launch.effort_id.clone()),
                permission_mode: Some(launch.permission_mode.clone()),
                cwd: Some(worktree.path.clone()),
                timeout_seconds: launch.timeout_seconds,
                client_id: None,
                queued_queue_id: None,
                orchestrator_id: Some(oid.clone()),
                worker_id: Some(launch.worker_id.clone()),
                surface: None,
                provenance: None,
                retry_of_run_id: None,
                several_agents: None,
                mention_context: None,
            },
        )
        .await;
        if let Err((_code, message)) = spawn_result {
            let mut s = state.lock().await;
            let redacted = match s.redactor.redact_value(&json!(message)) {
                Value::String(text) => text,
                other => other.to_string(),
            };
            let mut failed_worker = None;
            if let Some(orch) = s.domain.orchestrators.get_mut(&oid) {
                if let Some(existing) = orch
                    .workers
                    .iter()
                    .find(|w| w.worker_id == launch.worker_id)
                {
                    if !existing.is_terminal() {
                        if let Ok(w) =
                            orch.record_launch_failure(&launch.worker_id, redacted, now_ms())
                        {
                            failed_worker = Some(w);
                        }
                    }
                }
            }
            if let Some(thread) = s.threads.threads.get_mut(&launch.thread_id) {
                thread.status = "settled".into();
                thread.updated_at_ms = now_ms();
            }
            if failed_worker.is_some() {
                let _ = s.domain.save_orchestrators();
            }
            let _ = s.threads.save();
            if let Some(w) = failed_worker {
                let _ = s.emit_event(
                    "worker.updated",
                    serde_json::to_value(&w).unwrap_or(Value::Null),
                );
            }
        }
    }

    // Phase C: publish the aggregate state.
    let mut s = state.lock().await;
    if let Some(orch) = s.domain.orchestrators.get_mut(&oid) {
        if orch.active_worker_count() > 0 {
            orch.mark_running(now_ms());
        }
    }
    let _ = s.domain.save_orchestrators();
    let orch_value = s
        .domain
        .orchestrators
        .get(&oid)
        .and_then(|o| serde_json::to_value(o).ok())
        .unwrap_or(Value::Null);
    let worker_count = orch_value
        .get("workers")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    let _ = s.emit_event(
        "orchestrator.started",
        json!({"orchestrator_id": oid, "workers": worker_count, "state": orch_value.get("state")}),
    );
    let _ = s.emit_event("orchestrator.updated", orch_value.clone());
    Ok(json!({"orchestrator": orch_value}))
}

async fn stop_orchestrator(
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
    payload: Value,
) -> Result<Value, (String, String)> {
    let oid = payload["orchestrator_id"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    if oid.is_empty() {
        return Err((
            "invalid_request".into(),
            "orchestrator_id is required".into(),
        ));
    }
    {
        let s = state.lock().await;
        if !s.domain.orchestrators.contains_key(&oid) {
            return Err(("invalid_request".into(), "unknown orchestrator_id".into()));
        }
    }
    let stopped = stop_orchestrator_targets(
        &state,
        &terminals,
        vec![OrchestratorStopRequest {
            orchestrator_id: oid.clone(),
            only_run_id: None,
            cancel_orchestrator: true,
        }],
    )
    .await;
    let mut s = state.lock().await;
    let orch = s.domain.orchestrators.get(&oid).cloned();
    if let Some(value) = orch.as_ref().and_then(|o| serde_json::to_value(o).ok()) {
        let _ = s.emit_event(
            "orchestrator.stopped",
            json!({"orchestrator_id": oid, "state": value.get("state"), "orchestrator": value}),
        );
    }
    Ok(json!({"orchestrator": orch, "stopped_workers": stopped}))
}

const AUTO_PREPARE_COOLDOWN_MS: i64 = 5 * 60 * 1000;

async fn run_environment_prepare(
    state: Arc<Mutex<BrokerState>>,
    trigger: &'static str,
    allow_cli_install: bool,
    configure_mcp: bool,
    install_skills: bool,
) -> Result<Value, (String, String)> {
    let (home, shell_path, is_real_home) = {
        let s = state.lock().await;
        (
            s.config.harness_home.clone(),
            s.shell_env.resolved_path(),
            s.is_real_home,
        )
    };
    let cli_home = home.clone();
    let cli = tokio::task::spawn_blocking(move || {
        crate::preinstall::ensure_cli(&cli_home, &shell_path, is_real_home, allow_cli_install)
    })
    .await
    .map_err(|err| {
        (
            "internal_error".to_string(),
            format!("environment.prepare: {err}"),
        )
    })?;

    let mut s = state.lock().await;
    let skills = if install_skills {
        match s.skills.install() {
            Ok(receipt) => json!({
                "status": "installed",
                "receipt_path": receipt.get("receipt_path").cloned().unwrap_or(Value::Null),
                "targets": receipt.get("targets").cloned().unwrap_or_else(|| json!([])),
            }),
            Err(err) => json!({
                "status": "failed",
                "error": crate::preinstall::sanitize_error(&err, &home),
            }),
        }
    } else {
        json!({"status": "skipped"})
    };
    let mcp = if configure_mcp {
        let installed = crate::preinstall::installed_harnesses(&s.registry);
        crate::preinstall::ensure_mcp_installed(&s.settings, &s.redactor, &cli, &installed, &home)
    } else {
        json!({"status": "skipped"})
    };
    let prepared_at_ms = now_ms();
    let receipts_dir = s.config.data_dir.join("receipts");
    let receipt_path = receipts_dir.join(format!("environment-prepare-{prepared_at_ms}.json"));
    let mut receipt = json!({
        "prepared_at_ms": prepared_at_ms,
        "trigger": trigger,
        "cli": cli,
        "mcp": mcp,
        "skills": skills,
    });
    let _ = ensure_private_dir(&receipts_dir);
    let _ = write_versioned(&receipt_path, &receipt);
    receipt["receipt_path"] = json!(receipt_path.to_string_lossy());
    let _ = s.emit_event("environment.prepared", receipt.clone());
    s.last_auto_prepare_ms = Some(prepared_at_ms);
    s.prepare_in_flight = false;
    Ok(receipt)
}

/// Starts an approved command and sends its output to the extension.
async fn start_command(
    state: &Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
    request_id: &str,
    hash: Option<&str>,
) -> Result<Value, (String, String)> {
    let approved = {
        let mut tm = terminals.lock().await;
        tm.consume_approved(request_id, hash).map_err(map_err)?
    };
    let terminal_id = new_id();
    let launch = {
        let s = state.lock().await;
        Launch {
            terminal_id: terminal_id.clone(),
            request: approved,
            redactor: s.redactor.clone(),
            shell_env: Some(s.shell_env.clone()),
            extra_env: BTreeMap::new(),
            stdin: None,
            format: Format::Text,
        }
    };
    let on_output: OnOutput = {
        let state = state.clone();
        let sent = Arc::new(AtomicUsize::new(0));
        Arc::new(move |chunk, _| {
            // One endless command must not fill the journal, which would stop every
            // later action. The end of the output is in the record of the command.
            if sent.fetch_add(chunk.len(), Ordering::Relaxed) > MAX_LIVE_OUTPUT_BYTES {
                return Box::pin(std::future::ready(Ok(())));
            }
            let state = state.clone();
            let event = json!({"terminal_id": terminal_id, "chunk": chunk});
            Box::pin(async move {
                let mut s = state.lock().await;
                s.emit_event("terminal.output", event).map(|_| ())
            })
        })
    };
    let on_exit: OnExit = {
        let state = state.clone();
        Arc::new(move |record| {
            let state = state.clone();
            Box::pin(async move {
                let mut s = state.lock().await;
                s.emit_event("terminal.exited", json!(record)).map(|_| ())
            })
        })
    };
    let rec = TerminalManager::start(terminals, launch, on_output, on_exit)
        .await
        .map_err(map_err)?;
    let mut s = state.lock().await;
    let _ = s.emit_event("terminal.started", serde_json::to_value(&rec).unwrap());
    named_reply("terminal", &rec)
}

/// Asks the extension for a browser action. The journal knows about it before and after.
async fn browser_action(
    state: Arc<Mutex<BrokerState>>,
    client_id: &str,
    method: &str,
    payload: Value,
) -> Result<Value, (String, String)> {
    let mut audit = json!({"method": method.strip_prefix("tab.").unwrap_or(method)});
    for key in ["tab_id", "window_id"] {
        if let Some(value) = payload.get(key) {
            audit[key] = value.clone();
        }
    }
    let mut requested = audit.clone();
    requested["operation_id"] = json!(new_id());
    state
        .lock()
        .await
        .emit_event("browser.action.requested", requested)
        .map_err(map_err)?;
    let result = request_browser_rpc(state.clone(), client_id, method, payload).await?;
    let mut name = "browser.action";
    match method {
        "tabs.list" => {
            let count = |key: &str| result[key].as_array().map_or(0, Vec::len);
            name = "browser.tabs.listed";
            audit = json!({"count": count("tabs"), "window_count": count("windows")});
        }
        "tab.read" => {
            audit["title"] = result["title"].clone();
            audit["url"] = result["url"].clone();
        }
        "tab.screenshot" => {
            let encoded = result["base64"].as_str().unwrap_or("");
            let picture = STANDARD.decode(encoded).unwrap_or_default();
            audit["mime"] = result["mime"].clone();
            audit["bytes"] = json!(picture.len());
            audit["sha256"] = json!((!picture.is_empty()).then(|| sha256_hex(&picture)));
        }
        _ => {}
    }
    let mut s = state.lock().await;
    s.emit_event(name, audit).map_err(map_err)?;
    Ok(result)
}

/// Requests that only read, or that stop something. Every other request changes something, so it
/// is refused while the journal cannot record it.
const WORKS_WITHOUT_JOURNAL: &[&str] = &[
    "ping",
    "terminal.stop",
    "run.stop",
    "orchestrator.stop",
    "sessions.revoke",
    "capabilities.get",
    "setup.status",
    "env.get",
    "env.refresh",
    "selection.resolve",
    "auth.status",
    "approval.list",
    "terminal.list",
    "events.since",
    "audit.list",
    "outbox.list",
    "receipt.get",
    "thread.list",
    "thread.get",
    "thread.search",
    "thread.queue.list",
    "run.get",
    "run.list",
    "project.list",
    "project.environment",
    "project.pick_folder",
    "project.add_source.preview",
    "project.files",
    "project.read",
    "project.diff",
    "project.pull_request",
    "git.status",
    "git.pr.checks",
    "links.list",
    "issues.list",
    "workflow_runs.list",
    "checks.list",
    "ports.list",
    "notes.list",
    "snapshots.list",
    "artifacts.list",
    "artifacts.inspect",
    "artifacts.read",
    "plugins.list",
    "plugins.receipts",
    "plugins.manifest_digest",
    "boards.get",
    "agent_sessions.list",
    "agent_sessions.open",
    "agent_sessions.get",
    "agent_sessions.retention.get",
    "settings.get",
    "mcp.inspect",
    "mcp.diff",
    "remote.hosts.list",
    "orchestrator.get",
    "orchestrator.list",
    "worker.list",
    "skills.inventory",
    "imports.discover",
    "imports.status",
    "imports.sessions",
    "sessions.list",
    "automation.list",
    "connector.list",
    "search.query",
];

/// Runs one very small agent request with the account the person just typed in. The account
/// is only kept when the agent, the account and the model all work together.
async fn check_saved_account(
    state: &Arc<Mutex<BrokerState>>,
    agent_id: &str,
    kind: crate::setup::AccountKind,
    complete: &Account,
) -> Result<(), String> {
    let name = accounts::agent_display_name(agent_id).unwrap_or(agent_id);
    let (registry, shell_env, home, data_dir) = {
        let s = state.lock().await;
        (
            s.registry.clone(),
            s.shell_env.clone(),
            s.registry.home.clone(),
            s.config.data_dir.clone(),
        )
    };
    let Some(def) = crate::setup::AGENTS
        .iter()
        .find(|agent| agent.id == agent_id)
    else {
        return Err("unknown agent".into());
    };
    if registry.find_executable(agent_id, def.command).is_none() {
        return Err(format!(
            "{name} is not installed yet. Install it and try again."
        ));
    }
    let Some((harness, exe)) = registry.harness_capability(agent_id) else {
        return Err(format!("{name} cannot start a run."));
    };
    let sel = default_selection_for_harness(&harness)
        .map_err(|_| format!("{name} cannot start a run."))?;
    let mut invocation = registry
        .build_run_argv_with_exe(
            &harness,
            &exe,
            &sel.model_id,
            &sel.effort_id,
            &sel.permission_mode,
            "Reply with OK.",
            None,
        )
        .map_err(|_| format!("{name} cannot start a run."))?;

    let mut complete = complete.clone();
    let mut runtime_key_file: Option<accounts::RuntimeKeyFile> = None;
    if kind == crate::setup::AccountKind::Vertex {
        if let Some(key_content) = complete.fields.get("key_file").cloned() {
            let runtime = accounts::materialize_key_file(&data_dir, agent_id, &key_content)?;
            complete.fields.insert(
                "credential_file".into(),
                runtime.path().to_string_lossy().into_owned(),
            );
            runtime_key_file = Some(runtime);
        }
    }
    let profile_name = if agent_id == "codex" && kind != crate::setup::AccountKind::ApiKey {
        accounts::write_codex_profile(&home, &complete, accounts::CODEX_PROFILE_NAME)?;
        Some(accounts::CODEX_PROFILE_NAME)
    } else {
        None
    };
    accounts::apply_to_invocation(&mut invocation, agent_id, &complete, profile_name);

    let mut env = crate::setup::command_env(&shell_env, &registry);
    for cleared in accounts::cleared(agent_id) {
        env.remove(*cleared);
    }
    env.extend(accounts::environment(
        agent_id,
        &complete,
        runtime_key_file
            .as_ref()
            .map(accounts::RuntimeKeyFile::path),
    ));
    let outcome = accounts::check_account(
        agent_id,
        &invocation,
        &env,
        &home,
        accounts::account_test_limit(),
    )
    .await;
    match accounts::failure_sentence(kind, &outcome, name) {
        Some(sentence) => Err(sentence),
        None => Ok(()),
    }
}

async fn dispatch_rpc(
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
    client_id: &str,
    connection_origin: &str,
    msg_type: &str,
    payload: Value,
) -> Result<Value, (String, String)> {
    if !payload.is_object() {
        return Err(map_err("payload must be an object".into()));
    }
    if !WORKS_WITHOUT_JOURNAL.contains(&msg_type) {
        let s = state.lock().await;
        s.events.ensure_writable().map_err(map_err)?;
    }
    match msg_type {
        "ping" => Ok(json!({"pong": true, "ts": now_ms(), "engine": "openbrowser-broker-rust"})),

        "capabilities.get" => {
            let (payload, auto_prepare) = {
                let mut s = state.lock().await;
                let payload = s.capabilities_payload();
                let now = now_ms();
                let due = s.auto_prepare
                    && !s.prepare_in_flight
                    && s.last_auto_prepare_ms
                        .map(|ts| now.saturating_sub(ts) >= AUTO_PREPARE_COOLDOWN_MS)
                        .unwrap_or(true);
                if due {
                    s.prepare_in_flight = true;
                }
                (payload, due)
            };
            if auto_prepare {
                let st = state.clone();
                tokio::spawn(async move {
                    if run_environment_prepare(st.clone(), "extension-connect", true, true, true)
                        .await
                        .is_err()
                    {
                        let mut s = st.lock().await;
                        s.prepare_in_flight = false;
                        s.last_auto_prepare_ms = Some(now_ms());
                    }
                });
            }
            Ok(payload)
        }

        "setup.status" => {
            let (registry, shell_env, saved_accounts, has_project, has_finished_run) = {
                let s = state.lock().await;
                let saved_accounts: BTreeSet<String> = crate::setup::AGENTS
                    .iter()
                    .filter(|agent| {
                        s.accounts.contains_key(agent.id)
                            && s.secrets.has(&accounts::secret_account(agent.id))
                    })
                    .map(|agent| agent.id.to_string())
                    .collect();
                let has_finished_run = s.domain.runs.values().any(|run| {
                    !run_record_active(run)
                        && run
                            .get("provenance")
                            .and_then(|p| p.get("kind"))
                            .and_then(Value::as_str)
                            != Some("account-test")
                });
                (
                    s.registry.clone(),
                    s.shell_env.clone(),
                    saved_accounts,
                    s.projects.has_user_project(),
                    has_finished_run,
                )
            };
            let git = tokio::task::spawn_blocking(crate::projects::git_available)
                .await
                .unwrap_or(false);
            Ok(crate::setup::status(crate::setup::ProbeInput {
                registry,
                shell_env,
                saved_accounts,
                has_project,
                has_finished_run,
                git,
            })
            .await)
        }

        "agent.install" => {
            let agent_id = payload["agent_id"].as_str().unwrap_or("").to_string();
            if crate::setup::agent_name(&agent_id).is_none() {
                return Err(("invalid_request".into(), "unknown agent".into()));
            }
            let ctx = {
                let mut s = state.lock().await;
                if !s.installs.insert(agent_id.clone()) {
                    return Ok(json!({"agent_id": agent_id, "started": false}));
                }
                crate::setup::InstallContext {
                    home: s.registry.home.clone(),
                    data_dir: s.config.data_dir.clone(),
                    is_real_home: s.is_real_home,
                    env: crate::setup::command_env(&s.shell_env, &s.registry),
                    redactor: s.redactor.clone(),
                }
            };
            let st = state.clone();
            let id = agent_id.clone();
            let sink: crate::setup::ProgressSink = Arc::new(move |progress| {
                let st = st.clone();
                let id = id.clone();
                Box::pin(async move {
                    let mut s = st.lock().await;
                    if matches!(progress.state, "done" | "failed") {
                        s.installs.remove(&id);
                    }
                    let _ = s.emit_event(
                        "agent.install.progress",
                        json!({
                            "agent_id": id,
                            "state": progress.state,
                            "error": progress.error,
                        }),
                    );
                })
            });
            let id = agent_id.clone();
            tokio::spawn(async move {
                let _ = crate::setup::install(&id, ctx, sink).await;
            });
            Ok(json!({"agent_id": agent_id, "started": true}))
        }

        "agent.sign_in" => {
            let agent_id = payload["agent_id"].as_str().unwrap_or("").to_string();
            let Some(def) = crate::setup::AGENTS
                .iter()
                .find(|agent| agent.id == agent_id)
            else {
                return Err(("invalid_request".into(), "unknown agent".into()));
            };
            if def.sign_in_args.is_empty() {
                return Err((
                    "invalid_request".into(),
                    "this agent signs in with a key".into(),
                ));
            }
            let (exe, env, cancel) = {
                let mut s = state.lock().await;
                if s.sign_ins.contains_key(&agent_id) {
                    return Ok(json!({"agent_id": agent_id, "started": false}));
                }
                let Some(exe) = s.registry.find_executable(&agent_id, def.command) else {
                    return Err(("invalid_request".into(), "agent is not installed".into()));
                };
                let env = crate::setup::command_env(&s.shell_env, &s.registry);
                let cancel = Arc::new(Notify::new());
                s.sign_ins.insert(agent_id.clone(), cancel.clone());
                (exe, env, cancel)
            };
            let ctx = crate::setup::SignInContext { exe, env, cancel };
            let st = state.clone();
            let id = agent_id.clone();
            let sink: crate::setup::SignInSink = Arc::new(move |progress| {
                let st = st.clone();
                let id = id.clone();
                Box::pin(async move {
                    let mut s = st.lock().await;
                    if matches!(progress.state, "done" | "failed" | "cancelled") {
                        s.sign_ins.remove(&id);
                    }
                    let _ = s.emit_event(
                        "agent.sign_in.progress",
                        json!({
                            "agent_id": id,
                            "state": progress.state,
                            "url": progress.url,
                            "error": progress.error,
                        }),
                    );
                })
            });
            let id = agent_id.clone();
            tokio::spawn(async move {
                let _ = crate::setup::sign_in(&id, ctx, sink).await;
            });
            Ok(json!({"agent_id": agent_id, "started": true}))
        }

        "agent.sign_in.cancel" => {
            let agent_id = payload["agent_id"].as_str().unwrap_or("").to_string();
            let s = state.lock().await;
            let cancelled = match s.sign_ins.get(&agent_id) {
                Some(cancel) => {
                    cancel.notify_one();
                    true
                }
                None => false,
            };
            Ok(json!({"agent_id": agent_id, "cancelled": cancelled}))
        }

        "agent.account.save" => {
            let agent_ids: Vec<String> = match payload.get("agent_ids") {
                Some(Value::Array(items)) => {
                    let mut ids = Vec::with_capacity(items.len());
                    for item in items {
                        let Some(id) = item.as_str() else {
                            return Err((
                                "invalid_request".into(),
                                "agent_ids must be a list of names".into(),
                            ));
                        };
                        ids.push(id.to_string());
                    }
                    ids
                }
                _ => {
                    return Err((
                        "invalid_request".into(),
                        "agent_ids must be a list of names".into(),
                    ))
                }
            };
            if agent_ids.is_empty() {
                return Err(("invalid_request".into(), "choose an agent".into()));
            }
            if let Some(unknown) = agent_ids.iter().find(|id| !accounts::is_known_agent(id)) {
                return Err((
                    "invalid_request".into(),
                    format!("unknown agent: {unknown}"),
                ));
            }
            let kind: crate::setup::AccountKind = match payload.get("kind").and_then(Value::as_str)
            {
                Some("api_key") => crate::setup::AccountKind::ApiKey,
                Some("bedrock") => crate::setup::AccountKind::Bedrock,
                Some("vertex") => crate::setup::AccountKind::Vertex,
                Some("azure") => crate::setup::AccountKind::Azure,
                Some("litellm") => crate::setup::AccountKind::Litellm,
                _ => return Err(("invalid_request".into(), "unknown account kind".into())),
            };
            let raw_fields: BTreeMap<String, String> = match payload.get("fields") {
                None | Some(Value::Null) => BTreeMap::new(),
                Some(Value::Object(map)) => {
                    let mut fields = BTreeMap::new();
                    for (name, value) in map {
                        let Some(text) = value.as_str() else {
                            return Err((
                                "invalid_request".into(),
                                "account fields must be text".into(),
                            ));
                        };
                        fields.insert(name.clone(), text.to_string());
                    }
                    fields
                }
                _ => {
                    return Err((
                        "invalid_request".into(),
                        "account fields must be an object".into(),
                    ))
                }
            };
            let mut model: Option<String> = match payload.get("model") {
                None | Some(Value::Null) => None,
                Some(Value::String(text)) => Some(text.trim().to_string()),
                _ => return Err(("invalid_request".into(), "the model must be text".into())),
            };

            let failed_all = |sentence: &str, models: &Option<Vec<String>>| {
                let mut results: Vec<Value> = agent_ids
                    .iter()
                    .map(|agent_id| json!({"agent_id": agent_id, "ok": false, "error": sentence}))
                    .collect();
                if let Some(list) = models {
                    for item in &mut results {
                        item["models"] = json!(list);
                    }
                }
                json!({"results": results})
            };

            let mut prepared = match accounts::prepare_account(kind, &raw_fields, model.as_deref())
            {
                Ok(prepared) => prepared,
                Err(sentence) => return Ok(failed_all(&sentence, &None)),
            };
            let mut models: Option<Vec<String>> = None;
            if kind == crate::setup::AccountKind::Litellm {
                let address = prepared
                    .complete
                    .fields
                    .get("address")
                    .cloned()
                    .unwrap_or_default();
                let key = prepared
                    .complete
                    .fields
                    .get("key")
                    .cloned()
                    .unwrap_or_default();
                match accounts::litellm_models(&address, &key).await {
                    Ok(list) => {
                        if model.as_deref().is_none_or(str::is_empty) {
                            if let Some(first) = list.first() {
                                model = Some(first.clone());
                                prepared = match accounts::prepare_account(
                                    kind,
                                    &raw_fields,
                                    model.as_deref(),
                                ) {
                                    Ok(prepared) => prepared,
                                    Err(sentence) => return Ok(failed_all(&sentence, &Some(list))),
                                };
                            }
                        }
                        models = Some(list);
                    }
                    Err(sentence) => return Ok(failed_all(&sentence, &None)),
                }
            }

            let gcloud = {
                let s = state.lock().await;
                s.registry.find_executable("gcloud", "gcloud").is_some()
            };
            let secret_json = match accounts::serialize_secrets(&prepared) {
                Ok(text) => text,
                Err(_) => {
                    return Ok(failed_all(
                        "The account could not be saved. Try again.",
                        &models,
                    ))
                }
            };
            let mut results: Vec<Value> = Vec::new();
            for agent_id in &agent_ids {
                let name = accounts::agent_display_name(agent_id).unwrap_or(agent_id);
                let mut entry = json!({"agent_id": agent_id, "ok": false});
                if let Some(list) = &models {
                    entry["models"] = json!(list);
                }
                if !accounts::supports(agent_id, kind, gcloud) {
                    entry["error"] = json!(format!("{name} does not use this kind of account."));
                    results.push(entry);
                    continue;
                }
                if let Err(sentence) =
                    check_saved_account(&state, agent_id, kind, &prepared.complete).await
                {
                    entry["error"] = json!(sentence);
                    results.push(entry);
                    continue;
                }
                let saved = {
                    let mut s = state.lock().await;
                    let secret_key = accounts::secret_account(agent_id);
                    let data_dir = s.config.data_dir.clone();
                    let home = s.registry.home.clone();
                    match s.secrets.set(&secret_key, &secret_json) {
                        Ok(()) => {
                            let previous =
                                s.accounts.insert(agent_id.clone(), prepared.stored.clone());
                            if accounts::save_accounts(&data_dir, &s.accounts).is_err() {
                                match previous {
                                    Some(old) => {
                                        s.accounts.insert(agent_id.clone(), old);
                                    }
                                    None => {
                                        s.accounts.remove(agent_id);
                                    }
                                }
                                let _ = s.secrets.delete(&secret_key);
                                None
                            } else {
                                for value in accounts::secret_values(&prepared) {
                                    s.redactor.add_secret(&value);
                                }
                                if agent_id == "codex" && kind != crate::setup::AccountKind::ApiKey
                                {
                                    let _ = accounts::write_codex_profile(
                                        &home,
                                        &prepared.stored,
                                        accounts::CODEX_PROFILE_NAME,
                                    );
                                }
                                let _ = s.emit_event(
                                    "agent.account.saved",
                                    json!({
                                        "agent_id": agent_id,
                                        "kind": kind,
                                        "model": prepared.stored.model,
                                    }),
                                );
                                Some(())
                            }
                        }
                        Err(_) => None,
                    }
                };
                match saved {
                    Some(()) => {
                        entry["ok"] = json!(true);
                    }
                    None => {
                        entry["error"] = json!("The account could not be saved. Try again.");
                    }
                }
                results.push(entry);
            }
            Ok(json!({"results": results}))
        }

        "agent.account.clear" => {
            let agent_id = payload["agent_id"].as_str().unwrap_or("").to_string();
            if !accounts::is_known_agent(&agent_id) {
                return Err(("invalid_request".into(), "unknown agent".into()));
            }
            let mut s = state.lock().await;
            let data_dir = s.config.data_dir.clone();
            let home = s.registry.home.clone();
            let removed = s.accounts.remove(&agent_id).is_some();
            if removed {
                accounts::save_accounts(&data_dir, &s.accounts).map_err(map_err)?;
            }
            let _ = s.secrets.delete(&accounts::secret_account(&agent_id));
            if agent_id == "codex" {
                accounts::remove_codex_profile(&home, accounts::CODEX_PROFILE_NAME);
            }
            accounts::remove_runtime_for_agent(&data_dir, &agent_id);
            let _ = s.emit_event("agent.account.cleared", json!({"agent_id": agent_id}));
            Ok(json!({"agent_id": agent_id, "cleared": removed}))
        }

        "env.get" => {
            let s = state.lock().await;
            Ok(s.shell_env.sanitized_payload(200))
        }

        "env.refresh" => {
            let mut s = state.lock().await;
            let payload = s.refresh_shell_env();
            let summary = s.shell_env.sanitized_summary();
            let _ = s.emit_event("env.refreshed", summary);
            Ok(payload)
        }

        "selection.resolve" => {
            let s = state.lock().await;
            let res = s
                .registry
                .resolve(
                    payload["harness_id"].as_str().unwrap_or(""),
                    payload["model_id"].as_str().unwrap_or(""),
                    payload["effort_id"].as_str().unwrap_or(""),
                    payload["permission_mode"].as_str().unwrap_or(""),
                )
                .map_err(map_err)?;
            serde_json::to_value(res).map_err(|e| ("internal_error".into(), e.to_string()))
        }

        "selection.set" => {
            let mut s = state.lock().await;
            let (harnesses, providers) = s.registry.capabilities_parts();
            let prev = s.selections.get(client_id).cloned();
            let target = payload["harness_id"].as_str().unwrap_or("");
            let switched = atomic_switch_harness_with_profile(
                &harnesses,
                &providers,
                prev.as_ref(),
                target,
                payload.get("profile_id").and_then(Value::as_str),
                payload.get("model_id").and_then(Value::as_str),
                payload.get("effort_id").and_then(Value::as_str),
                payload.get("permission_mode").and_then(Value::as_str),
                None,
            )
            .map_err(map_err)?;
            let sel = switched.selection.clone();
            s.selections.insert(client_id.to_string(), sel.clone());
            let _ = s.emit_event(
                "selection.changed",
                json!({
                    "client_id": client_id,
                    "harness_id": sel.harness_id,
                    "profile_id": sel.profile_id,
                    "model_id": sel.model_id,
                    "effort_id": sel.effort_id,
                    "permission_mode": sel.permission_mode,
                    "provider_id": sel.provider_id,
                    "stale_fields_cleared": switched.stale_fields_cleared,
                }),
            );
            Ok(json!({
                "selection": sel,
                "profile": switched.profile,
                "stale_fields_cleared": switched.stale_fields_cleared,
                "provider": switched.provider,
            }))
        }

        // --- Auth (EX03 / EX04) ---
        "auth.status" => {
            let s = state.lock().await;
            let provider = payload["provider"].as_str().unwrap_or("");
            let secrets = s.secrets.as_ref();
            Ok(json!({
                "oauth": auth::oauth_status(provider, secrets),
                "api_key": auth::api_key_status(provider, secrets, Some(&s.shell_env)),
            }))
        }
        "auth.api_key.validate" => {
            let provider = payload["provider"].as_str().unwrap_or("");
            let key = payload["api_key"].as_str().unwrap_or("").trim();
            let settings = {
                let mut s = state.lock().await;
                let settings = s.provider_settings(provider)?;
                if key.is_empty() {
                    return Err(("invalid_request".into(), "API key is required".into()));
                }
                s.redactor.add_secret(key);
                let asked = json!({"provider": provider});
                let _ = s.emit_event("auth.api_key.validation_requested", asked);
                settings
            };
            let mut answer = auth::check_api_key(provider, key, &settings)
                .await
                .map_err(map_err)?;
            let mut s = state.lock().await;
            let valid = answer["valid"] == true;
            if valid {
                auth::save_api_key(provider, key, s.secrets.as_ref()).map_err(map_err)?;
                answer["stored"] = json!(true);
            }
            let result = json!({"provider": provider, "valid": valid, "stored": valid});
            let _ = s.emit_event("auth.api_key.validated", result);
            Ok(answer)
        }
        "auth.api_key.clear" => {
            let mut s = state.lock().await;
            let provider = payload["provider"].as_str().unwrap_or("");
            let _ = s.emit_event(
                "auth.api_key.clear_requested",
                json!({"provider": provider}),
            );
            auth::clear_api_key(provider, s.secrets.as_ref()).map_err(map_err)
        }
        "auth.oauth.start" => {
            let mut s = state.lock().await;
            let provider = payload["provider"].as_str().unwrap_or("");
            let settings = s.provider_settings(provider)?;
            s.auth.oauth_start(provider, &settings).map_err(map_err)
        }
        "auth.oauth.complete" => {
            let provider = payload["provider"].as_str().unwrap_or("");
            let callback_url = payload["callback_url"].as_str().unwrap_or("");
            let exchange = {
                let mut s = state.lock().await;
                let settings = s.provider_settings(provider)?;
                let asked = json!({"provider": provider});
                let _ = s.emit_event("auth.oauth.complete_requested", asked);
                s.auth
                    .take_exchange(provider, callback_url, &settings)
                    .map_err(map_err)?
            };
            let tokens = exchange.run().await.map_err(map_err)?;
            let s = &mut *state.lock().await;
            auth::save_tokens(provider, tokens, s.secrets.as_ref(), &mut s.redactor)
                .map_err(map_err)
        }
        "auth.oauth.refresh" => {
            let provider = payload["provider"].as_str().unwrap_or("");
            let (settings, renewal) = {
                let mut s = state.lock().await;
                let settings = s.provider_settings(provider)?;
                let asked = json!({"provider": provider});
                let _ = s.emit_event("auth.oauth.refresh_requested", asked);
                (settings, s.auth.renewal(provider))
            };
            let _one_at_a_time = renewal.lock().await;
            let saved = {
                let s = state.lock().await;
                auth::saved_tokens(provider, s.secrets.as_ref()).map_err(map_err)?
            };
            let tokens = auth::renew_tokens(&settings, saved)
                .await
                .map_err(map_err)?;
            let s = &mut *state.lock().await;
            auth::save_tokens(provider, tokens, s.secrets.as_ref(), &mut s.redactor)
                .map_err(map_err)
        }
        "auth.oauth.revoke" => {
            let provider = payload["provider"].as_str().unwrap_or("");
            let (settings, saved) = {
                let mut s = state.lock().await;
                let settings = s.provider_settings(provider)?;
                let asked = json!({"provider": provider});
                let _ = s.emit_event("auth.oauth.revoke_requested", asked);
                (settings, auth::saved_tokens(provider, s.secrets.as_ref()))
            };
            if let Ok(saved) = saved {
                auth::revoke_tokens(&settings, &saved).await;
            }
            let s = state.lock().await;
            auth::clear_tokens(provider, s.secrets.as_ref()).map_err(map_err)
        }

        // --- Terminal & Approvals (EX09 / EX10 / EX18) ---
        "terminal.request" => {
            let argv: Vec<String> = payload
                .get("argv")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let cwd = payload
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| {
                    std::env::current_dir()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_else(|_| ".".into())
                });
            let env_keys: Vec<String> = payload
                .get("env_keys")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_else(|| SAFE_RUN_ENV_KEYS.iter().map(|s| (*s).to_string()).collect());
            let permission_mode = {
                let s = state.lock().await;
                let program = argv.first().map_or("", String::as_str);
                check_program(program, &s.shell_env.resolved_path()).map_err(map_err)?;
                payload
                    .get("permission_mode")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| {
                        s.selections
                            .get(client_id)
                            .map(|sel| sel.permission_mode.clone())
                    })
                    .unwrap_or_else(|| "supervised".into())
            };
            let provenance = payload
                .get("provenance")
                .cloned()
                .unwrap_or_else(|| json!({"kind": "user"}));
            let timeout = payload
                .get("timeout_seconds")
                .and_then(Value::as_f64)
                .unwrap_or(60.0);
            let thread_id = payload
                .get("thread_id")
                .and_then(Value::as_str)
                .map(str::to_string);

            let req = {
                let mut tm = terminals.lock().await;
                tm.request_command(
                    argv,
                    cwd,
                    env_keys,
                    permission_mode,
                    provenance,
                    timeout,
                    thread_id,
                )
                .map_err(map_err)?
            };
            let mut s = state.lock().await;
            let _ = s.emit_event("approval.requested", serde_json::to_value(&req).unwrap());
            named_reply("request", &req)
        }
        "approval.decide" => {
            let request_id = payload["request_id"].as_str().unwrap_or("");
            let decision = payload["decision"].as_str().unwrap_or("");
            let hash = payload.get("command_hash").and_then(Value::as_str);
            let req = {
                let mut tm = terminals.lock().await;
                tm.decide_approval(request_id, decision, hash)
                    .map_err(map_err)?
            };
            let mut s = state.lock().await;
            let _ = s.emit_event("approval.decided", serde_json::to_value(&req).unwrap());
            named_reply("request", &req)
        }
        "terminal.start" => {
            let request_id = payload["request_id"].as_str().unwrap_or("");
            let hash = payload.get("command_hash").and_then(Value::as_str);
            let key = format!("terminal.start:{request_id}");
            let intent = json!({"request_id": request_id});
            let earlier = state
                .lock()
                .await
                .begin_effect("terminal.start", &key, intent)?;
            if let Some(earlier) = earlier {
                return Ok(earlier);
            }
            let started = start_command(&state, terminals, request_id, hash).await;
            state.lock().await.end_effect(&key, started)
        }
        "terminal.stop" => {
            let terminal_id = payload["terminal_id"].as_str().unwrap_or("");
            let rec = TerminalManager::stop(&terminals, terminal_id)
                .await
                .map_err(map_err)?;
            let mut s = state.lock().await;
            let _ = s.emit_event("terminal.stopped", serde_json::to_value(&rec).unwrap());
            let mut reply = named_reply("terminal", &rec)?;
            reply["process_group_alive"] = json!(!rec.process_tree_gone);
            reply["leader_alive"] = json!(!rec.process_tree_gone);
            Ok(reply)
        }
        "approval.list" => {
            let tm = terminals.lock().await;
            Ok(json!({"approvals": tm.list_approvals()}))
        }
        "terminal.list" => {
            let tm = terminals.lock().await;
            Ok(json!({"terminals": tm.list_records()}))
        }

        // --- Browser tab action audit (EX28) & reverse RPC ---
        "browser.tab.record" => {
            let mut s = state.lock().await;
            let (row, duplicate) =
                s.tab_audits
                    .prepare(&payload, connection_origin)
                    .map_err(|e| match e {
                        TabAuditValidationError::Permission(m) => ("permission_denied".into(), m),
                        TabAuditValidationError::Invalid(m) => ("invalid_request".into(), m),
                    })?;
            if !duplicate {
                let ev_type = row.event_type.clone();
                let _ = s.emit_event(&ev_type, serde_json::to_value(&row).unwrap());
                s.tab_audits.remember(row.clone());
            }
            Ok(json!({"row": row, "duplicate": duplicate}))
        }
        "browser.tabs.list" => browser_action(state, client_id, "tabs.list", json!({})).await,
        "browser.tab.focus" => browser_action(state, client_id, "tab.focus", payload).await,
        "browser.tab.read" => browser_action(state, client_id, "tab.read", payload).await,
        "browser.tab.screenshot" => {
            browser_action(state, client_id, "tab.screenshot", payload).await
        }

        // --- Events / Audit / Outbox / Receipt ---
        "events.since" => {
            let s = state.lock().await;
            // An empty page for a later number would hide every new event from the caller.
            let since = match payload.get("since") {
                None => Some(0),
                Some(value) => value.as_u64().filter(|since| *since <= s.events.sequence),
            };
            let since =
                since.ok_or_else(|| map_err("since is outside the broker event log".into()))?;
            let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(500) as usize;
            let (events, next_since, has_more) =
                s.events.page(since, limit.clamp(1, 500), EVENT_PAGE_BYTES);
            Ok(json!({
                "events": events,
                "next_since": next_since,
                "next_seq": s.events.sequence,
                "has_more": has_more,
            }))
        }
        "audit.list" => {
            let s = state.lock().await;
            let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(200) as usize;
            let before = payload
                .get("before_seq")
                .and_then(Value::as_u64)
                .unwrap_or(s.events.sequence + 1);
            let (events, next_since, next_before_seq, has_more) =
                s.events.audit_slice(before, limit);
            Ok(json!({
                "events": events,
                "next_since": next_since,
                "next_before_seq": next_before_seq,
                "has_more": has_more,
            }))
        }
        "outbox.list" => {
            let s = state.lock().await;
            let effects = s.outbox.list();
            let limit = payload
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(200)
                .clamp(1, 500) as usize;
            let offset = payload.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
            let end = (offset + limit).min(effects.len());
            let page = if offset < effects.len() {
                effects[offset..end].to_vec()
            } else {
                vec![]
            };
            Ok(json!({
                "effects": page,
                "sha256": s.outbox.sha256(),
                "schema_version": SCHEMA_VERSION,
                "next_offset": end,
                "has_more": end < effects.len(),
            }))
        }
        "receipt.get" => {
            let s = state.lock().await;
            Ok(json!({
                "host": s.host_payload(),
                "state_machine_version": "EX01-EX40",
                "event_sequence": s.events.sequence,
                "chain_hash": s.events.chain_hash,
                "outbox_sha256": s.outbox.sha256(),
                "domain_sha256": s.domain.canonical_summary_sha(),
                "journal_bytes": s.events.current_bytes,
                "journal_quota_bytes": s.events.max_bytes,
                "generated_at_ms": now_ms(),
            }))
        }

        // --- Threads, Drafts, Queue & Steer (EX29) ---
        "thread.create" => {
            let mut s = state.lock().await;
            let fields = s.redactor.redact_value(&payload);
            let rec = s.threads.create(&fields).map_err(map_err)?;
            let out = thread_payload(&s.threads, &rec.thread_id)?;
            let _ = s.emit_event("thread.created", out["thread"].clone());
            Ok(out)
        }
        "thread.list" | "thread.search" => {
            let s = state.lock().await;
            let number = |name: &str| payload[name].as_u64().map(|value| value as usize);
            let (limit, offset) = (number("limit"), number("offset"));
            let query = match msg_type {
                "thread.search" => payload["query"].as_str().unwrap_or(""),
                _ => "",
            };
            Ok(s.threads
                .list(query, limit.unwrap_or(500), offset.unwrap_or(0)))
        }
        "thread.get" => {
            let s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let number = |name: &str| payload[name].as_u64().map(|value| value as usize);
            let limit = number("message_limit").unwrap_or(500);
            let before = number("before_index");
            let side = payload["side"].as_bool();
            let mut reply = thread_payload(&s.threads, tid)?;
            let page = s.threads.page(tid, limit, before, side).map_err(map_err)?;
            for name in ["messages", "has_more", "next_before_index"] {
                reply[name] = page[name].clone();
            }
            Ok(reply)
        }
        "thread.update" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("").to_string();
            let mut patch = payload
                .get("patch")
                .cloned()
                .unwrap_or_else(|| payload.clone());
            if !patch.is_object() {
                return Err(("invalid_request".into(), "patch must be an object".into()));
            }
            let selection_fields = ["harness_id", "model_id", "effort_id", "permission_mode"];
            if selection_fields
                .iter()
                .any(|field| patch.get(*field).is_some())
            {
                let current = s
                    .threads
                    .threads
                    .get(&tid)
                    .cloned()
                    .ok_or_else(|| ("invalid_request".into(), "unknown thread".into()))?;
                let harness_id = patch
                    .get("harness_id")
                    .and_then(Value::as_str)
                    .or(current.harness_id.as_deref())
                    .unwrap_or("");
                let model_id = patch
                    .get("model_id")
                    .and_then(Value::as_str)
                    .or(current.model_id.as_deref())
                    .unwrap_or("");
                let effort_id = patch
                    .get("effort_id")
                    .and_then(Value::as_str)
                    .or(current.effort_id.as_deref())
                    .unwrap_or("");
                let permission_mode = patch
                    .get("permission_mode")
                    .and_then(Value::as_str)
                    .or(current.permission_mode.as_deref())
                    .unwrap_or("");
                let (harnesses, providers) = s.registry.capabilities_parts();
                let resolved = resolve_selection(
                    &harnesses,
                    &providers,
                    harness_id,
                    model_id,
                    effort_id,
                    permission_mode,
                )
                .map_err(map_err)?;
                let sel = resolved.selection;
                if let Some(obj) = patch.as_object_mut() {
                    obj.insert("harness_id".into(), json!(sel.harness_id));
                    obj.insert("model_id".into(), json!(sel.model_id));
                    obj.insert("effort_id".into(), json!(sel.effort_id));
                    obj.insert("permission_mode".into(), json!(sel.permission_mode));
                }
            }
            let patch = s.redactor.redact_value(&patch);
            let rec = s.threads.update(&tid, &patch).map_err(map_err)?;
            let out = thread_payload(&s.threads, &rec.thread_id)?;
            let _ = s.emit_event("thread.updated", out["thread"].clone());
            Ok(out)
        }
        "thread.message" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let role = payload
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            let kind = payload
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("chat");
            let content = payload.get("content").and_then(Value::as_str).unwrap_or("");
            if content.trim().is_empty() {
                return Err(map_err("message content is required".into()));
            }
            let meta = payload
                .get("metadata")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let redactor = s.redactor.clone();
            let msg = s
                .threads
                .append_message(tid, role, kind, content, meta, &redactor)
                .map_err(map_err)?;
            let _ = s.emit_event("thread.message", json!({"thread_id": tid, "message": msg}));
            Ok(json!({"message": msg}))
        }
        "thread.draft.save" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let draft = ThreadDraft {
                thread_id: tid.to_string(),
                content: payload["content"].as_str().unwrap_or("").to_string(),
                harness_id: payload
                    .get("harness_id")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                model_id: payload
                    .get("model_id")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                effort_id: payload
                    .get("effort_id")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                permission_mode: payload
                    .get("permission_mode")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                updated_at_ms: now_ms(),
            };
            let saved = s.threads.save_draft(tid, draft).map_err(map_err)?;
            let _ = s.emit_event("thread.draft.saved", serde_json::to_value(&saved).unwrap());
            Ok(json!({"draft": saved}))
        }
        "thread.draft.discard" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let discarded = s.threads.discard_draft(tid).map_err(map_err)?;
            let _ = s.emit_event(
                "thread.draft.discarded",
                json!({"thread_id": tid, "discarded": discarded}),
            );
            Ok(json!({"discarded": discarded}))
        }
        "thread.queue.add" => {
            let tid = payload["thread_id"].as_str().unwrap_or("").to_string();
            let prompt = payload["prompt"].as_str().unwrap_or("").to_string();
            let perm = payload
                .get("permission_mode")
                .and_then(Value::as_str)
                .unwrap_or("supervised")
                .to_string();
            let mut mention_entries = parse_mention_context(payload.get("mention_context"))?;
            let provenance = match payload.get("provenance") {
                Some(value) => Some(validate_run_provenance(Some(value))?),
                None => None,
            };
            let mut s = state.lock().await;
            redact_mention_context(&mut mention_entries, &s.redactor);
            let mention_context =
                (!mention_entries.is_empty()).then(|| mention_context_to_value(&mention_entries));
            let thread = s
                .threads
                .threads
                .get_mut(&tid)
                .ok_or_else(|| ("invalid_request".into(), "unknown thread".into()))?;
            if let Some(v) = payload.get("harness_id").and_then(Value::as_str) {
                thread.harness_id = Some(v.to_string());
            }
            if let Some(v) = payload.get("model_id").and_then(Value::as_str) {
                thread.model_id = Some(v.to_string());
            }
            if let Some(v) = payload.get("effort_id").and_then(Value::as_str) {
                thread.effort_id = Some(v.to_string());
            }
            if let Some(v) = payload.get("permission_mode").and_then(Value::as_str) {
                thread.permission_mode = Some(v.to_string());
            }
            thread.updated_at_ms = now_ms();
            let q = s
                .threads
                .queues
                .entry(tid.clone())
                .or_insert_with(|| openbrowser_broker_core::queue::ThreadQueueState::new(&tid));
            let item = q
                .enqueue_with_metadata(
                    new_id(),
                    prompt,
                    perm,
                    mention_context,
                    provenance,
                    now_ms(),
                )
                .map_err(map_err)?;
            let public_item = item.public_view();
            s.threads.save().map_err(map_err)?;
            let _ = s.emit_event("thread.queued", public_item.clone());
            Ok(json!({"queued": public_item}))
        }
        "thread.queue.steer" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let instruction = payload["instruction"].as_str().unwrap_or("").to_string();
            let req_perm = payload
                .get("permission_mode")
                .and_then(Value::as_str)
                .unwrap_or("supervised");
            let q = s
                .threads
                .queues
                .get_mut(tid)
                .ok_or_else(|| ("invalid_request".into(), "unknown thread queue".into()))?;
            let steer = q
                .steer_active(new_id(), instruction, req_perm, now_ms())
                .map_err(map_err)?;
            s.threads.save().map_err(map_err)?;
            let _ = s.emit_event("thread.steered", serde_json::to_value(&steer).unwrap());
            Ok(json!({"steer": steer}))
        }
        "thread.queue.cancel" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let qid = payload["queue_id"].as_str().unwrap_or("");
            let q = s
                .threads
                .queues
                .get_mut(tid)
                .ok_or_else(|| ("invalid_request".into(), "unknown thread queue".into()))?;
            let removed = q.cancel_queued(qid).map_err(map_err)?;
            let public_removed = removed.public_view();
            s.threads.save().map_err(map_err)?;
            let _ = s.emit_event("thread.queue.cancelled", public_removed.clone());
            Ok(json!({"cancelled": public_removed}))
        }
        "thread.queue.list" => {
            let s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let q = s.threads.queues.get(tid);
            Ok(json!({"queue": q.map(|queue| queue.public_view())}))
        }
        "thread.queue.resume" => {
            let tid = payload["thread_id"].as_str().unwrap_or("").to_string();
            let (resumed, front) = {
                let mut s = state.lock().await;
                if !s.threads.threads.contains_key(&tid) {
                    return Err(("invalid_request".into(), "unknown thread".into()));
                }
                let resumed = s
                    .threads
                    .queues
                    .get_mut(&tid)
                    .map(|q| q.resume_pending())
                    .unwrap_or(false);
                if resumed {
                    let _ = s.threads.save();
                    let _ = s.emit_event("thread.queue.resumed", json!({"thread_id": tid}));
                }
                let front = s
                    .threads
                    .queues
                    .get(&tid)
                    .and_then(|q| q.queue.front().cloned());
                (resumed, front)
            };
            if !resumed {
                return Ok(json!({"resumed": false, "run": Value::Null}));
            }
            let Some(item) = front else {
                return Ok(json!({"resumed": true, "run": Value::Null}));
            };
            let (harness_id, profile_id, model_id, effort_id) = {
                let s = state.lock().await;
                match s.threads.threads.get(&tid) {
                    Some(thread) => (
                        thread.harness_id.clone(),
                        thread.profile_id.clone(),
                        thread.model_id.clone(),
                        thread.effort_id.clone(),
                    ),
                    None => (None, None, None, None),
                }
            };
            let run = spawn_thread_run(
                state.clone(),
                terminals.clone(),
                RunStartSpec {
                    thread_id: tid.clone(),
                    prompt: item.prompt.clone(),
                    harness_id,
                    profile_id,
                    model_id,
                    effort_id,
                    permission_mode: Some(item.permission_mode.clone()),
                    cwd: None,
                    timeout_seconds: 0.0,
                    client_id: None,
                    queued_queue_id: Some(item.queue_id.clone()),
                    orchestrator_id: None,
                    worker_id: None,
                    surface: None,
                    provenance: item.provenance.clone(),
                    retry_of_run_id: None,
                    several_agents: None,
                    mention_context: item.mention_context.clone(),
                },
            )
            .await?;
            Ok(json!({"resumed": true, "run": run}))
        }

        // --- Agent Runs (EX08 / EX26) ---
        "thread.side.start" => {
            let tid = payload["thread_id"].as_str().unwrap_or("").to_string();
            let thread_defaults = {
                let s = state.lock().await;
                let thread =
                    s.threads.threads.get(&tid).ok_or_else(|| {
                        ("invalid_request".to_string(), "unknown thread".to_string())
                    })?;
                (
                    thread.harness_id.clone(),
                    thread.profile_id.clone(),
                    thread.model_id.clone(),
                    thread.effort_id.clone(),
                    thread.permission_mode.clone(),
                )
            };
            spawn_thread_run(
                state.clone(),
                terminals.clone(),
                RunStartSpec {
                    thread_id: tid,
                    prompt: payload
                        .get("prompt")
                        .and_then(Value::as_str)
                        .or_else(|| payload.get("content").and_then(Value::as_str))
                        .unwrap_or("")
                        .to_string(),
                    harness_id: payload
                        .get("harness_id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or(thread_defaults.0),
                    profile_id: payload
                        .get("profile_id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or(thread_defaults.1),
                    model_id: payload
                        .get("model_id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or(thread_defaults.2),
                    effort_id: payload
                        .get("effort_id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or(thread_defaults.3),
                    permission_mode: payload
                        .get("permission_mode")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or(thread_defaults.4),
                    cwd: payload
                        .get("cwd")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    timeout_seconds: requested_timeout(&payload)?,
                    client_id: Some(client_id.to_string()),
                    queued_queue_id: None,
                    orchestrator_id: None,
                    worker_id: None,
                    surface: Some("side".to_string()),
                    provenance: None,
                    retry_of_run_id: None,
                    several_agents: None,
                    mention_context: payload.get("mention_context").cloned(),
                },
            )
            .await
        }
        "run.start" => {
            spawn_thread_run(
                state.clone(),
                terminals.clone(),
                RunStartSpec {
                    thread_id: payload["thread_id"].as_str().unwrap_or("").to_string(),
                    prompt: payload["prompt"].as_str().unwrap_or("").to_string(),
                    harness_id: optional_text(&payload, "harness_id")?,
                    profile_id: optional_text(&payload, "profile_id")?,
                    model_id: optional_text(&payload, "model_id")?,
                    effort_id: optional_text(&payload, "effort_id")?,
                    permission_mode: optional_text(&payload, "permission_mode")?,
                    cwd: requested_folder(&payload)?,
                    timeout_seconds: requested_timeout(&payload)?,
                    client_id: Some(client_id.to_string()),
                    queued_queue_id: None,
                    orchestrator_id: None,
                    worker_id: None,
                    surface: None,
                    provenance: payload.get("provenance").cloned(),
                    retry_of_run_id: None,
                    several_agents: optional_bool(&payload, "several_agents")?,
                    mention_context: payload.get("mention_context").cloned(),
                },
            )
            .await
        }
        "run.stop" => {
            let run_id = payload["run_id"].as_str().unwrap_or("").to_string();
            let (tid_opt, terminal_id) = {
                let mut s = state.lock().await;
                let (status, tid, terminal_id) = match s.domain.runs.get(&run_id) {
                    Some(rec) => (
                        rec.get("status")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        rec.get("thread_id")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        rec.get("terminal_id")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                    ),
                    None => {
                        return Err(("invalid_request".into(), "unknown run_id".into()));
                    }
                };
                if matches!(status.as_str(), "completed" | "failed" | "stopped") {
                    return Ok(s.domain.runs.get(&run_id).cloned().unwrap_or(Value::Null));
                }
                let now = now_ms();
                if let Some(rec) = s.domain.runs.get_mut(&run_id) {
                    rec["status"] = json!("stopping");
                    rec["updated_at_ms"] = json!(now);
                }
                if let Some(tid) = tid.as_deref() {
                    if let Some(q) = s.threads.queues.get_mut(tid) {
                        q.stop_active_run(&run_id);
                    }
                }
                let _ = s.threads.save();
                let _ = s.domain.save_run(&run_id);
                (tid, terminal_id)
            };
            let stop_result = if let Some(terminal_id) = terminal_id.as_deref() {
                Some(TerminalManager::stop(&terminals, terminal_id).await)
            } else {
                None
            };
            // EX32: stopping a parent run propagates to every active orchestrator worker
            // before the parent run is finalized; stopping a worker run directly updates
            // that worker's record.
            let mut stop_requests: Vec<OrchestratorStopRequest> = Vec::new();
            {
                let s_plan = state.lock().await;
                let linked_orch = s_plan
                    .domain
                    .runs
                    .get(&run_id)
                    .and_then(|r| r.get("orchestrator_id"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                for orch in s_plan.domain.orchestrators.values() {
                    if orch.is_terminal() {
                        continue;
                    }
                    if tid_opt.as_deref() == Some(orch.parent_thread_id.as_str()) {
                        stop_requests.push(OrchestratorStopRequest {
                            orchestrator_id: orch.orchestrator_id.clone(),
                            only_run_id: None,
                            cancel_orchestrator: true,
                        });
                    } else if linked_orch.as_deref() == Some(orch.orchestrator_id.as_str()) {
                        stop_requests.push(OrchestratorStopRequest {
                            orchestrator_id: orch.orchestrator_id.clone(),
                            only_run_id: Some(run_id.clone()),
                            cancel_orchestrator: false,
                        });
                    }
                }
            }
            if !stop_requests.is_empty() {
                let _ = stop_orchestrator_targets(&state, &terminals, stop_requests).await;
            }
            if let Some(Ok(rec)) = &stop_result {
                let ended = run_after_stop(&state, &run_id).await;
                let mut s = state.lock().await;
                let _ = s.emit_event("terminal.stopped", json!(rec));
                if let Some(run) = ended {
                    return Ok(run);
                }
            }
            let mut s = state.lock().await;
            let prior = s
                .domain
                .runs
                .get(&run_id)
                .cloned()
                .ok_or_else(|| ("invalid_request".into(), "unknown run_id".into()))?;
            if matches!(
                prior.get("status").and_then(Value::as_str),
                Some("completed" | "failed" | "stopped")
            ) {
                return Ok(prior);
            }
            let terminal_snapshot = match &stop_result {
                Some(Ok(rec)) => Some(rec),
                _ => None,
            };
            let mut final_rec = finalize_run_record(&prior, terminal_snapshot, "stopped");
            if !matches!(stop_result, Some(Ok(_))) {
                // The program is not started yet. It is ended as soon as it is attached.
                final_rec["receipt"] = not_started_receipt("stopped before the agent started");
            }
            let assistant_text = prior
                .get("assistant_text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let has_message = prior
                .get("assistant_message_id")
                .and_then(Value::as_str)
                .is_some();
            if !has_message && !assistant_text.trim().is_empty() {
                let redactor = s.redactor.clone();
                let metadata = json!({
                    "run_id": run_id,
                    "harness_id": prior.get("harness_id").cloned().unwrap_or(Value::Null),
                    "model_id": prior.get("model_id").cloned().unwrap_or(Value::Null),
                    "effort_id": prior.get("effort_id").cloned().unwrap_or(Value::Null),
                    "permission_mode": prior.get("permission_mode").cloned().unwrap_or(Value::Null),
                    "status": "stopped",
                    "partial": true,
                });
                if let Some(tid) = tid_opt.as_deref() {
                    if let Ok(msg) = s.threads.append_message(
                        tid,
                        "assistant",
                        "chat",
                        &assistant_text,
                        metadata,
                        &redactor,
                    ) {
                        if let Some(obj) = final_rec.as_object_mut() {
                            obj.insert("assistant_message_id".into(), json!(msg.message_id));
                        }
                        let _ = s.emit_event(
                            "thread.message",
                            json!({"thread_id": tid, "message": msg}),
                        );
                    }
                }
            }
            if let Some(tid) = tid_opt.as_deref() {
                if let Some(thread) = s.threads.threads.get_mut(tid) {
                    thread.status = "settled".into();
                    thread.updated_at_ms = now_ms();
                }
            }
            s.domain.runs.insert(run_id.clone(), final_rec.clone());
            let _ = s.threads.save();
            let _ = s.domain.save_run(&run_id);
            let _ = s.emit_event("run.stopped", final_rec.clone());
            Ok(final_rec)
        }
        "run.get" => {
            let s = state.lock().await;
            let run_id = payload["run_id"].as_str().unwrap_or("");
            s.domain
                .runs
                .get(run_id)
                .cloned()
                .map(|r| json!({"run": r}))
                .ok_or_else(|| ("invalid_request".into(), "unknown run_id".into()))
        }
        "run.list" => {
            let thread_id = optional_text(&payload, "thread_id")?;
            let limit = page_number(&payload, "limit", 200, 1..=500)?;
            let offset = page_number(&payload, "offset", 0, 0..=usize::MAX)?;
            let s = state.lock().await;
            Ok(list_runs(
                &s.domain.runs,
                thread_id.as_deref(),
                offset,
                limit,
            ))
        }

        // --- Projects, Environment, Source Sheet, Worktrees, Git Writes, Checks, Ports, Editor, Notes, Snapshots ---
        "project.list" => {
            let (default_root, items) = {
                let s = state.lock().await;
                let items: Vec<_> = s.projects.projects.values().cloned().collect();
                (s.projects.default_root.clone(), items)
            };
            let projects = tokio::task::spawn_blocking(move || {
                ProjectManager::list_projects_from(&default_root, &items)
            })
            .await
            .map_err(|e| ("internal_error".into(), format!("project.list failed: {e}")))?;
            Ok(json!({"projects": projects}))
        }
        "project.environment" => {
            let s = state.lock().await;
            let host = s.host_payload()["name"]
                .as_str()
                .unwrap_or("localhost")
                .to_string();
            let shell_path = s.shell_env.resolved_path();
            s.projects
                .project_environment(
                    project_ref(&payload),
                    worktree_ref(&payload),
                    &host,
                    &shell_path,
                )
                .map_err(map_err)
        }
        "project.open_editor" => {
            let mut s = state.lock().await;
            let editor = payload.get("editor").and_then(Value::as_str).unwrap_or("");
            let shell_path = s.shell_env.resolved_path();
            let res = s
                .projects
                .open_editor(
                    project_ref(&payload),
                    worktree_ref(&payload),
                    editor,
                    &shell_path,
                )
                .map_err(map_err)?;
            let _ = s.emit_event("editor.opened", res.clone());
            Ok(res)
        }
        "project.pick_folder" => {
            let initial_dir = payload
                .get("initial_dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            let prompt = payload
                .get("prompt")
                .and_then(Value::as_str)
                .map(str::to_string);
            let fallback_dir = {
                let s = state.lock().await;
                s.projects.default_root.clone()
            };
            let res = tokio::task::spawn_blocking(move || {
                let start = initial_dir.as_deref().or(Some(fallback_dir.as_path()));
                crate::projects::pick_local_folder_dialog(start, prompt.as_deref())
            })
            .await
            .map_err(|e| {
                (
                    "internal_error".into(),
                    format!("folder picker task failed: {e}"),
                )
            })?
            .map_err(map_err)?;
            Ok(res)
        }
        "project.add_source.preview" => {
            let mut s = state.lock().await;
            let res = s.projects.add_source_preview(&payload).map_err(map_err)?;
            let _ = s.emit_event("project.source.previewed", res.clone());
            Ok(res)
        }
        "project.add_source.commit" => {
            if !payload
                .get("confirmed")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                return Err((
                    "invalid_request".into(),
                    "explicit confirmation is required to register a project source".into(),
                ));
            }
            let default_root = {
                let s = state.lock().await;
                s.projects.default_root.clone()
            };
            let clone_plan =
                crate::projects::clone_plan_for_source(&payload, &default_root).map_err(map_err)?;
            if let Some((url, dest)) = clone_plan {
                tokio::task::spawn_blocking(move || {
                    crate::projects::clone_source_repo(&url, &dest)
                })
                .await
                .map_err(|e| ("internal_error".into(), format!("clone task failed: {e}")))?
                .map_err(map_err)?;
            }
            let mut s = state.lock().await;
            let rec = s.projects.add_source_commit(&payload).map_err(map_err)?;
            let _ = s.emit_event("project.source.added", serde_json::to_value(&rec).unwrap());
            Ok(json!({"project": rec}))
        }
        "project.files" => {
            let s = state.lock().await;
            s.projects
                .list_files_entries(
                    project_ref(&payload),
                    worktree_ref(&payload),
                    payload["path"].as_str().unwrap_or(""),
                )
                .map_err(map_err)
        }
        "project.read" => {
            let s = state.lock().await;
            let mut res = s
                .projects
                .read_file(
                    project_ref(&payload),
                    worktree_ref(&payload),
                    payload["path"].as_str().unwrap_or(""),
                )
                .map_err(map_err)?;
            let hidden = res
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|content| s.redactor.redact_text(content) != content);
            res["hidden_keys"] = Value::Bool(hidden);
            Ok(res)
        }
        "project.write" => {
            let mut s = state.lock().await;
            let path = payload["path"].as_str().unwrap_or("");
            if let Ok(opened) =
                s.projects
                    .read_file(project_ref(&payload), worktree_ref(&payload), path)
            {
                let hidden = opened
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|content| s.redactor.redact_text(content) != content);
                if hidden {
                    return Err((
                        "hidden_keys".into(),
                        "OpenBrowser hides a key in this file. Change it in another program."
                            .into(),
                    ));
                }
            }
            let res = s
                .projects
                .write_file(
                    project_ref(&payload),
                    worktree_ref(&payload),
                    payload["path"].as_str().unwrap_or(""),
                    payload["content"].as_str().unwrap_or(""),
                    payload["base_sha256"].as_str().unwrap_or(""),
                    payload
                        .get("approved")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("editor.file_saved", res.clone());
            Ok(res)
        }
        "project.create" => {
            let mut s = state.lock().await;
            let content = payload["content"].as_str().unwrap_or("");
            if s.redactor.redact_text(content) != content {
                return Err((
                    "hidden_keys".into(),
                    "OpenBrowser hides a key in this text. Change it in another program.".into(),
                ));
            }
            let res = s
                .projects
                .create_file(
                    project_ref(&payload),
                    worktree_ref(&payload),
                    payload["path"].as_str().unwrap_or(""),
                    payload["content"].as_str().unwrap_or(""),
                    payload
                        .get("approved")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("editor.file_created", res.clone());
            Ok(res)
        }
        "project.delete" => {
            let mut s = state.lock().await;
            let res = s
                .projects
                .delete_file(
                    project_ref(&payload),
                    worktree_ref(&payload),
                    payload["path"].as_str().unwrap_or(""),
                    payload["base_sha256"].as_str().unwrap_or(""),
                    payload
                        .get("approved")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("editor.file_deleted", res.clone());
            Ok(res)
        }
        "project.diff" => {
            let s = state.lock().await;
            s.projects
                .diff(project_ref(&payload), worktree_ref(&payload))
                .map_err(map_err)
        }
        "project.pull_request" => {
            let cwd = {
                let s = state.lock().await;
                s.projects
                    .resolve_target_cwd(project_ref(&payload), worktree_ref(&payload))
            };
            let cwd = match cwd {
                Ok(cwd) => cwd,
                Err(err) => {
                    return Ok(
                        json!({"available": false, "reason": crate::projects::gh_reason(err)}),
                    )
                }
            };
            let result =
                tokio::task::spawn_blocking(move || crate::projects::fetch_pull_request(&cwd))
                    .await
                    .map_err(|e| {
                        (
                            "internal_error".into(),
                            format!("pull request task failed: {e}"),
                        )
                    })?;
            Ok(result)
        }
        "worktree.create" => {
            let mut s = state.lock().await;
            let rec = s
                .projects
                .create_worktree(
                    project_ref(&payload),
                    payload["name"].as_str().unwrap_or(""),
                    payload.get("branch").and_then(Value::as_str),
                    payload.get("base").and_then(Value::as_str),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("worktree.created", serde_json::to_value(&rec).unwrap());
            Ok(json!({"worktree": rec}))
        }
        "worktree.cleanup" => {
            let operation_id = payload
                .get("operation_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if operation_id.is_empty() || operation_id.len() > 128 {
                return Err((
                    "invalid_request".into(),
                    "worktree.cleanup requires a caller-stable operation_id".into(),
                ));
            }
            let target_raw = payload
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if target_raw.trim().is_empty() {
                return Err((
                    "invalid_request".into(),
                    "worktree cleanup path is required".into(),
                ));
            }
            let key = format!("worktree.cleanup:{operation_id}");
            let intent = json!({"operation_id": operation_id, "path": target_raw});
            let mut s = state.lock().await;
            let project = s.projects.resolve_project(project_ref(&payload));
            let target = Path::new(&project.map_err(map_err)?.path).join(target_raw.trim());
            let active_terminal = terminals.lock().await.has_active_in_path(&target);
            if let Some(earlier) = s.begin_effect("worktree.cleanup", &key, intent)? {
                return Ok(earlier);
            }
            let result =
                s.projects
                    .cleanup_worktree(project_ref(&payload), &target_raw, active_terminal);
            let (name, event) = match &result {
                Ok(res) => (
                    "worktree.cleaned",
                    json!({"operation_id": operation_id, "result": res}),
                ),
                Err(err) => (
                    "worktree.cleanup_failed",
                    json!({"operation_id": operation_id, "error": err}),
                ),
            };
            let _ = s.emit_event(name, event);
            s.end_effect(&key, result.map_err(map_err))
        }
        "git.status" => {
            let s = state.lock().await;
            s.projects
                .git_status(project_ref(&payload), worktree_ref(&payload))
                .map_err(map_err)
        }
        "git.stage" | "git.commit" | "git.push" | "git.pr.create" => {
            let action = match msg_type {
                "git.stage" => "stage",
                "git.commit" => "commit",
                "git.push" => "push",
                _ => "pr_create",
            };
            let wt_id = payload["worktree_id"].as_str().unwrap_or("");
            let operation_id = payload
                .get("operation_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let active_terminal = {
                let s = state.lock().await;
                if let Some((_, wt)) = s.projects.find_worktree(wt_id) {
                    terminals
                        .lock()
                        .await
                        .has_active_in_path(Path::new(&wt.path))
                } else {
                    false
                }
            };
            let paths: Vec<String> = payload
                .get("paths")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let (key, plan) = {
                let mut s = state.lock().await;
                // Without an id every request is a new action.
                let key = match operation_id.as_str() {
                    "" => format!("git.{action}:{}", new_id()),
                    id => format!("git.{action}:{id}"),
                };
                let intent = json!({
                    "action": action,
                    "worktree_id": wt_id,
                    "operation_id": operation_id,
                    "paths": paths,
                });
                if let Some(earlier) =
                    s.begin_effect(&format!("git.{action}"), &key, intent.clone())?
                {
                    return Ok(earlier);
                }
                let _ = s.emit_event("git.action_requested", intent);
                match s.projects.plan_git_write(
                    wt_id,
                    action,
                    payload
                        .get("approved")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    payload
                        .get("force")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    active_terminal,
                    paths,
                    payload.get("message").and_then(Value::as_str),
                    payload.get("title").and_then(Value::as_str),
                    payload.get("body").and_then(Value::as_str),
                ) {
                    Ok(plan) => (key, plan),
                    Err(err) => {
                        let _ = s.emit_event(
                            "git.action_failed",
                            json!({"action": action, "worktree_id": wt_id, "error": err}),
                        );
                        return s.end_effect(&key, Err(map_err(err)));
                    }
                }
            };
            let (plan, result) = tokio::task::spawn_blocking(move || {
                let result = crate::projects::run_git_write(&plan);
                (plan, result)
            })
            .await
            .map_err(|e| {
                (
                    "internal_error".into(),
                    format!("git action task failed: {e}"),
                )
            })?;
            let mut s = state.lock().await;
            let (name, event) = match &result {
                Ok(res) => ("git.action_completed", res.clone()),
                Err(err) => (
                    "git.action_failed",
                    json!({"action": action, "worktree_id": wt_id, "error": err}),
                ),
            };
            let _ = s.emit_event(name, event);
            let result = result.and_then(|res| {
                s.projects
                    .finish_git_write(&plan, &Ok(res.clone()))
                    .map(|_| res)
            });
            s.end_effect(&key, result.map_err(map_err))
        }
        "links.list" => {
            let mut s = state.lock().await;
            let project = s
                .projects
                .resolve_project(project_ref(&payload))
                .ok()
                .cloned();
            let items = linked_thread_items(&s.threads, project.as_ref());
            s.projects.cache_success("links", items).map_err(map_err)
        }
        "issues.list" => {
            let cwd = {
                let s = state.lock().await;
                s.projects
                    .resolve_target_cwd(project_ref(&payload), worktree_ref(&payload))
            };
            let fetched = match cwd {
                Err(err) => Err(err),
                Ok(cwd) => tokio::task::spawn_blocking(move || crate::projects::fetch_issues(&cwd))
                    .await
                    .unwrap_or_else(|e| Err(format!("issues task failed: {e}"))),
            };
            let mut s = state.lock().await;
            Ok(match fetched {
                Ok(items) => match s.projects.cache_success("issues", items) {
                    Ok(envelope) => envelope,
                    Err(err) => s.projects.cache_failure("issues", err),
                },
                Err(err) => s.projects.cache_failure("issues", err),
            })
        }
        "workflow_runs.list" => {
            let cwd = {
                let s = state.lock().await;
                s.projects
                    .resolve_target_cwd(project_ref(&payload), worktree_ref(&payload))
            };
            let fetched = match cwd {
                Err(err) => Err(err),
                Ok(cwd) => {
                    tokio::task::spawn_blocking(move || crate::projects::fetch_workflow_runs(&cwd))
                        .await
                        .unwrap_or_else(|e| Err(format!("workflow runs task failed: {e}")))
                }
            };
            let mut s = state.lock().await;
            Ok(match fetched {
                Ok(runs) => match s.projects.cache_success("workflow_runs", runs) {
                    Ok(envelope) => envelope,
                    Err(err) => s.projects.cache_failure("workflow_runs", err),
                },
                Err(err) => s.projects.cache_failure("workflow_runs", err),
            })
        }
        "checks.list" | "git.pr.checks" => {
            let cwd = {
                let s = state.lock().await;
                s.projects
                    .resolve_target_cwd(project_ref(&payload), worktree_ref(&payload))
            };
            let fetched = match cwd {
                Err(err) => Err(err),
                Ok(cwd) => tokio::task::spawn_blocking(move || crate::projects::fetch_checks(&cwd))
                    .await
                    .unwrap_or_else(|e| Err(format!("checks task failed: {e}"))),
            };
            let mut s = state.lock().await;
            Ok(match fetched {
                Ok(checks) => match s.projects.cache_success("checks", checks) {
                    Ok(envelope) => envelope,
                    Err(err) => s.projects.cache_failure("checks", err),
                },
                Err(err) => s.projects.cache_failure("checks", err),
            })
        }
        "ports.list" => {
            let s = state.lock().await;
            Ok(s.projects.list_local_ports())
        }
        "notes.list" => {
            let s = state.lock().await;
            let notes = s
                .projects
                .list_notes(project_ref(&payload))
                .map_err(map_err)?;
            Ok(json!({"notes": notes}))
        }
        "notes.save" => {
            let mut s = state.lock().await;
            let rec = s
                .projects
                .save_note(
                    payload
                        .get("note_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    project_ref(&payload).map(str::to_string),
                    payload["title"].as_str().unwrap_or("").to_string(),
                    payload["body"].as_str().unwrap_or("").to_string(),
                )
                .map_err(map_err)?;
            let _ = s.emit_event(
                "notes.saved",
                json!({
                    "note_id": rec.note_id,
                    "project_id": rec.project_id,
                    "sha256": rec.sha256,
                }),
            );
            Ok(json!({"note": rec}))
        }
        "notes.delete" => {
            let mut s = state.lock().await;
            let res = s
                .projects
                .delete_note(
                    payload["note_id"].as_str().unwrap_or(""),
                    project_ref(&payload),
                    payload
                        .get("approved")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("notes.deleted", res.clone());
            Ok(res)
        }
        "snapshots.create" => {
            let mut s = state.lock().await;
            let enabled = s.settings.preferences.snapshots_enabled;
            let (snap, pruned) = s
                .projects
                .create_snapshot(
                    project_ref(&payload),
                    payload["label"].as_str().unwrap_or("Snapshot"),
                    enabled,
                )
                .map_err(map_err)?;
            let file_count = snap.files.len();
            let snapshot_summary = json!({
                "snapshot_id": snap.snapshot_id,
                "project_id": snap.project_id,
                "label": snap.label,
                "file_count": file_count,
                "digest_sha256": snap.digest_sha256,
                "created_at_ms": snap.created_at_ms,
            });
            let event = json!({
                "snapshot_id": snap.snapshot_id,
                "project_id": snap.project_id,
                "label": snap.label,
                "file_count": file_count,
                "digest_sha256": snap.digest_sha256,
                "pruned_count": pruned.len(),
            });
            if !pruned.is_empty() {
                let _ = s.emit_event(
                    "snapshot.retention_pruned",
                    json!({
                        "project_id": snap.project_id,
                        "pruned_snapshot_ids": pruned,
                        "limit": MAX_SNAPSHOTS_PER_PROJECT,
                    }),
                );
            }
            let _ = s.emit_event("snapshot.created", event);
            Ok(json!({
                "snapshot": snapshot_summary,
                "pruned_snapshot_ids": pruned,
                "retention_limit": MAX_SNAPSHOTS_PER_PROJECT,
            }))
        }
        "snapshots.list" => {
            let s = state.lock().await;
            let snapshots = s
                .projects
                .list_snapshots(project_ref(&payload))
                .map_err(map_err)?;
            Ok(json!({
                "snapshots": snapshots,
                "retention_limit": MAX_SNAPSHOTS_PER_PROJECT,
            }))
        }
        "snapshots.delete" => {
            let mut s = state.lock().await;
            let res = s
                .projects
                .delete_snapshot(
                    payload["snapshot_id"].as_str().unwrap_or(""),
                    project_ref(&payload),
                    payload
                        .get("approved")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("snapshot.deleted", res.clone());
            Ok(res)
        }
        "snapshots.restore" => {
            let mut s = state.lock().await;
            let snapshot_id = payload["snapshot_id"].as_str().unwrap_or("");
            let approved = payload
                .get("approved")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let snapshots_enabled = s.settings.preferences.snapshots_enabled;
            if !snapshots_enabled {
                return Err(map_err(
                    "snapshots_disabled: enable snapshots in Settings before restoring one".into(),
                ));
            }
            if !approved {
                return Err(map_err(
                    "save_without_approval: restoring a snapshot requires write approval".into(),
                ));
            }
            let requested_project = match project_ref(&payload) {
                Some(raw) => Some(
                    s.projects
                        .resolve_project(Some(raw))
                        .map_err(map_err)?
                        .id
                        .clone(),
                ),
                None => None,
            };
            if let Some(snap) = s.projects.snapshots.get(snapshot_id).cloned() {
                if requested_project.as_deref() == Some(snap.project_id.as_str()) {
                    s.emit_event(
                        "snapshot.restore_requested",
                        json!({
                            "snapshot_id": snap.snapshot_id,
                            "project_id": snap.project_id,
                            "file_count": snap.files.len(),
                            "digest_sha256": snap.digest_sha256,
                        }),
                    )
                    .map_err(map_err)?;
                }
            }
            let res = s
                .projects
                .restore_snapshot(
                    snapshot_id,
                    project_ref(&payload),
                    approved,
                    snapshots_enabled,
                )
                .map_err(map_err)?;
            let _ = s.emit_event("snapshot.restored", res.clone());
            Ok(res)
        }

        // --- Artifacts (EX34), Plugins (EX35), Boards (EX36), Session Vault ---
        "artifacts.list" => {
            let s = state.lock().await;
            Ok(json!({"artifacts": s.domain.list_artifacts()}))
        }
        "artifacts.ingest" => {
            let mut s = state.lock().await;
            let redactor = s.redactor.clone();
            let rec = s
                .domain
                .ingest_artifact(
                    payload["name"].as_str().unwrap_or("artifact.txt"),
                    payload
                        .get("mime_type")
                        .and_then(Value::as_str)
                        .unwrap_or("text/plain"),
                    payload
                        .get("source_kind")
                        .and_then(Value::as_str)
                        .unwrap_or("run"),
                    payload
                        .get("source_id")
                        .and_then(Value::as_str)
                        .unwrap_or("local"),
                    payload["content"].as_str().unwrap_or(""),
                    &redactor,
                )
                .map_err(map_err)?;
            let _ = s.emit_event("artifact.ingested", serde_json::to_value(&rec).unwrap());
            Ok(json!({"artifact": rec}))
        }
        "artifacts.inspect" => {
            let s = state.lock().await;
            s.domain
                .inspect_artifact(payload["artifact_id"].as_str().unwrap_or(""), &s.redactor)
                .map_err(map_err)
        }
        "artifacts.read" => {
            let s = state.lock().await;
            let offset = match payload.get("offset") {
                None => 0usize,
                Some(value) => value.as_u64().ok_or_else(|| {
                    (
                        "invalid_request".to_string(),
                        "offset must be a nonnegative integer".to_string(),
                    )
                })? as usize,
            };
            let max_bytes = match payload.get("max_bytes") {
                None => 65_536usize,
                Some(value) => value.as_u64().ok_or_else(|| {
                    (
                        "invalid_request".to_string(),
                        "max_bytes must be a nonnegative integer".to_string(),
                    )
                })? as usize,
            };
            s.domain
                .read_artifact_chunk(
                    payload["artifact_id"].as_str().unwrap_or(""),
                    offset,
                    max_bytes,
                    &s.redactor,
                )
                .map_err(map_err)
        }
        "artifacts.provenance.update" => {
            let mut s = state.lock().await;
            let redactor = s.redactor.clone();
            let rec = s
                .domain
                .update_artifact_provenance(
                    payload["artifact_id"].as_str().unwrap_or(""),
                    payload["name"].as_str().unwrap_or(""),
                    payload["mime_type"].as_str().unwrap_or(""),
                    payload["source_kind"].as_str().unwrap_or(""),
                    payload["source_id"].as_str().unwrap_or(""),
                    &redactor,
                )
                .map_err(map_err)?;
            let _ = s.emit_event(
                "artifact.provenance_updated",
                json!({
                    "artifact_id": rec.artifact_id,
                    "name": rec.name,
                    "mime_type": rec.mime_type,
                    "source_kind": rec.source_kind,
                    "source_id": rec.source_id,
                    "sha256": rec.sha256,
                }),
            );
            Ok(json!({"artifact": rec}))
        }
        "plugins.list" => {
            let s = state.lock().await;
            let mut plugins: Vec<PluginManifest> = s.domain.plugins.values().cloned().collect();
            plugins.sort_by(|a, b| a.plugin_id.cmp(&b.plugin_id));
            Ok(json!({"plugins": plugins}))
        }
        "plugins.receipts" => {
            let s = state.lock().await;
            let plugin_id = payload.get("plugin_id").and_then(Value::as_str);
            let limit = payload
                .get("limit")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .unwrap_or(20);
            Ok(json!({
                "receipts": s.domain.list_plugin_receipts(plugin_id, limit),
                "issuer": "openbrowser-broker",
            }))
        }
        "plugins.manifest_digest" => {
            let manifest: PluginManifest = serde_json::from_value(payload).map_err(|e| {
                (
                    "invalid_request".into(),
                    format!("invalid plugin manifest: {e}"),
                )
            })?;
            let s = state.lock().await;
            let digest = s
                .domain
                .preview_plugin_manifest_digest(&manifest, &s.redactor)
                .map_err(map_err)?;
            Ok(json!({
                "manifest_sha256": digest,
                "algorithm": "sha256",
                "canonicalization": "openbrowser-plugin-manifest-v1",
            }))
        }
        "plugins.install" => {
            let manifest: PluginManifest = serde_json::from_value(payload).map_err(|e| {
                (
                    "invalid_request".into(),
                    format!("invalid plugin manifest: {e}"),
                )
            })?;
            let mut s = state.lock().await;
            let redactor = s.redactor.clone();
            let (installed, receipt) = s
                .domain
                .install_plugin(manifest, &redactor)
                .map_err(map_err)?;
            let _ = s.emit_event(
                "plugin.installed",
                json!({"plugin": installed, "receipt_id": receipt.receipt_id}),
            );
            Ok(json!({"plugin": installed, "receipt": receipt}))
        }
        "plugins.enable" => {
            let mut s = state.lock().await;
            let redactor = s.redactor.clone();
            let (p, receipt) = s
                .domain
                .enable_plugin(
                    payload["plugin_id"].as_str().unwrap_or(""),
                    payload["verified_sha256"].as_str().unwrap_or(""),
                    &redactor,
                )
                .map_err(map_err)?;
            let _ = s.emit_event(
                "plugin.enabled",
                json!({"plugin": p, "receipt_id": receipt.receipt_id}),
            );
            Ok(json!({"plugin": p, "receipt": receipt}))
        }
        "plugins.disable" => {
            let mut s = state.lock().await;
            let (p, receipt) = s
                .domain
                .disable_plugin(payload["plugin_id"].as_str().unwrap_or(""))
                .map_err(map_err)?;
            let _ = s.emit_event(
                "plugin.disabled",
                json!({"plugin": p, "receipt_id": receipt.receipt_id}),
            );
            Ok(json!({"plugin": p, "receipt": receipt}))
        }
        "plugins.remove" => {
            let mut s = state.lock().await;
            let (removed, receipt) = s
                .domain
                .remove_plugin(payload["plugin_id"].as_str().unwrap_or(""))
                .map_err(map_err)?;
            if let Some(receipt) = &receipt {
                let _ = s.emit_event(
                    "plugin.removed",
                    json!({"plugin_id": receipt.plugin_id, "receipt_id": receipt.receipt_id}),
                );
            }
            Ok(json!({"removed": removed, "receipt": receipt}))
        }
        "boards.get" => {
            let s = state.lock().await;
            let ws = payload
                .get("workspace_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            Ok(json!({"board": s.domain.get_board(ws)}))
        }
        "boards.layout.set" => {
            let ws = payload
                .get("workspace_id")
                .and_then(Value::as_str)
                .unwrap_or("default")
                .to_string();
            let move_cmd: Option<BoardMoveCommand> = payload
                .get("move")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .map_err(|e| ("invalid_request".into(), format!("invalid board move: {e}")))?;
            let direct: Option<BoardState> = payload
                .get("board")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .map_err(|e| {
                    (
                        "invalid_request".into(),
                        format!("invalid board layout: {e}"),
                    )
                })?;
            let mut s = state.lock().await;
            let next = s
                .domain
                .set_board_layout(&ws, move_cmd, direct)
                .map_err(map_err)?;
            let _ = s.emit_event("board.updated", serde_json::to_value(&next).unwrap());
            Ok(json!({"board": next}))
        }
        "agent_sessions.list" => {
            let s = state.lock().await;
            let query = payload.get("query").and_then(Value::as_str).unwrap_or("");
            let source = payload.get("source").and_then(Value::as_str);
            let limit = payload
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(100)
                .clamp(1, 500) as usize;
            let offset = payload.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
            let mut vault = s.imports.list_sessions(query, source, limit, offset);
            let store_has_more = vault["has_more"].as_bool().unwrap_or(false);
            let store_next_offset = vault["next_offset"].as_u64().unwrap_or(0) as usize;
            let sessions = vault
                .as_object_mut()
                .and_then(|fields| fields.remove("sessions"))
                .unwrap_or_else(|| json!([]));
            let mut runs = list_runs(&s.domain.runs, None, 0, 200)["runs"].take();
            for run in runs.as_array_mut().into_iter().flatten() {
                if let Some(fields) = run.as_object_mut() {
                    fields.remove("tools");
                    fields.remove("assistant_text");
                    fields.remove("raw_output");
                }
            }
            let mut reply = json!({
                "threads": s.threads.list("", 500, 0)["threads"],
                "imported_sessions": sessions,
                "runs": runs,
                "vault": vault,
                "retention": s.imports.vault_retention(),
                "tombstone_count": s.imports.state.session_tombstones.len(),
                "source_files_changed": false,
                "has_more": store_has_more,
                "next_offset": store_next_offset,
            });
            trim_agent_sessions_reply(&mut reply, offset, store_has_more, store_next_offset);
            Ok(reply)
        }
        "agent_sessions.open" | "agent_sessions.get" => {
            let source = payload.get("source").and_then(Value::as_str).unwrap_or("");
            let session_id = payload
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            if !source.is_empty() || !session_id.is_empty() {
                let (read, redactor) = {
                    let s = state.lock().await;
                    let read = s.imports.session_reader(source, session_id);
                    (read.map_err(map_err)?, s.redactor.clone())
                };
                let read = tokio::task::spawn_blocking(move || read(&redactor));
                let detail = read
                    .await
                    .map_err(|e| ("internal_error".into(), e.to_string()))?;
                detail.map_err(map_err)
            } else {
                let s = state.lock().await;
                let thread_id = payload
                    .get("thread_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let limit = payload
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(50)
                    .clamp(1, 200) as usize;
                s.threads.detail(thread_id, limit).map_err(map_err)
            }
        }
        "agent_sessions.delete" => {
            let mut s = state.lock().await;
            let approved = payload
                .get("approved")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let kind = payload
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("session");
            match kind {
                "session" => {
                    let source = payload
                        .get("source")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let session_id = payload
                        .get("session_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if active_run_references_session(&s.domain.runs, &session_id) {
                        return Err((
                            "session_has_active_run".into(),
                            "stop the active run before removing this session from the vault"
                                .into(),
                        ));
                    }
                    let receipt = s
                        .imports
                        .delete_session(&source, &session_id, approved)
                        .map_err(map_err)?;
                    let _ = s.emit_event("agent_session.removed", receipt.clone());
                    Ok(receipt)
                }
                "run" => {
                    let run_id = payload
                        .get("run_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let Some(existing) = s.domain.runs.get(&run_id).cloned() else {
                        return Err(("unknown_run".into(), "unknown run_id".into()));
                    };
                    if run_record_active(&existing) {
                        return Err((
                            "run_active".into(),
                            "stop the active run before removing it from the vault".into(),
                        ));
                    }
                    if !approved {
                        return Err((
                            "run_delete_requires_approval".into(),
                            "run removal requires explicit approval".into(),
                        ));
                    }
                    s.domain.runs.remove(&run_id);
                    s.domain.save_run(&run_id).map_err(map_err)?;
                    let receipt = json!({
                        "receipt_id": new_id(),
                        "issuer": "openbrowser-broker",
                        "action": "agent_run.removed",
                        "run_id": run_id,
                        "removed_at_ms": now_ms(),
                        "source_files_changed": false,
                        "run": existing,
                    });
                    let _ = s.emit_event("agent_run.removed", receipt.clone());
                    Ok(receipt)
                }
                "thread" => Err((
                    "thread_delete_refused".into(),
                    "threads are archived instead of deleted from the vault".into(),
                )),
                _ => Err((
                    "invalid_request".into(),
                    "kind must be session, run, or thread".into(),
                )),
            }
        }
        "agent_sessions.retention.get" => {
            let s = state.lock().await;
            Ok(json!({
                "retention": s.imports.vault_retention(),
                "tombstone_count": s.imports.state.session_tombstones.len(),
            }))
        }
        "agent_sessions.retention.set" => {
            let mut s = state.lock().await;
            let max_age_days = payload
                .get("max_age_days")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let max_count = payload
                .get("max_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if max_age_days > u64::from(u32::MAX) || max_count > u64::from(u32::MAX) {
                return Err((
                    "invalid_request".into(),
                    "retention limits are out of range".into(),
                ));
            }
            let retention = s
                .imports
                .set_vault_retention(max_age_days as u32, max_count as u32)
                .map_err(map_err)?;
            let _ = s.emit_event("agent_sessions.retention.updated", retention.clone());
            Ok(json!({"retention": retention}))
        }
        "agent_sessions.prune" => {
            let mut s = state.lock().await;
            let approved = payload
                .get("approved")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let protected: BTreeSet<(String, String)> = s
                .imports
                .state
                .sessions
                .iter()
                .filter_map(|record| {
                    let source = record
                        .get("source")
                        .and_then(Value::as_str)
                        .or_else(|| record.get("harness_id").and_then(Value::as_str))
                        .unwrap_or("")
                        .to_string();
                    let session_id = record
                        .get("session_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let linked_active = record
                        .get("thread_id")
                        .and_then(Value::as_str)
                        .map(|thread_id| thread_has_active_run(&s.domain.runs, thread_id))
                        .unwrap_or(false);
                    (linked_active || active_run_references_session(&s.domain.runs, &session_id))
                        .then_some((source, session_id))
                })
                .collect();
            let receipt = s
                .imports
                .prune_sessions(approved, &protected)
                .map_err(map_err)?;
            let _ = s.emit_event("agent_session.pruned", receipt.clone());
            Ok(receipt)
        }

        // --- Settings & MCP Config (EX37) ---
        "settings.get" => {
            let s = state.lock().await;
            Ok(json!({
                "host": s.host_payload(),
                "extension_id": s.config.extension_id,
                "data_dir": s.config.data_dir.to_string_lossy(),
                "provider_config": s.config.provider_config.as_ref().map(|p| p.to_string_lossy()),
                "protocol": PROTOCOL_VERSION,
                "imports": s.imports.settings_summary(),
                "preferences": s.settings.preferences,
                "usage": build_usage_summary(&s.domain.runs),
                "remote_hosts_count": s.domain.remote_hosts.len(),
            }))
        }
        "settings.patch" => {
            let mut s = state.lock().await;
            let prefs = s.settings.patch(&payload).map_err(map_err)?;
            let _ = s.emit_event("settings.updated", serde_json::to_value(&prefs).unwrap());
            Ok(json!({"preferences": prefs}))
        }
        "settings.reset" => {
            let mut s = state.lock().await;
            let prefs = s.settings.reset().map_err(map_err)?;
            let _ = s.emit_event("settings.updated", serde_json::to_value(&prefs).unwrap());
            Ok(json!({"preferences": prefs}))
        }
        "mcp.inspect" => {
            let s = state.lock().await;
            Ok(s.settings.mcp_inspect(&s.redactor))
        }
        "mcp.diff" => {
            let mut s = state.lock().await;
            match s.settings.mcp_diff(&payload, &s.redactor) {
                Ok(preview) => {
                    let _ = s.emit_event("mcp.config.diffed", preview.clone());
                    Ok(preview)
                }
                Err(err) => {
                    let code = err
                        .split(':')
                        .next()
                        .unwrap_or("mcp_diff_failed")
                        .trim()
                        .to_string();
                    let harness_id = payload
                        .get("harness_id")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let relative_path = payload
                        .get("relative_path")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let _ = s.emit_event(
                        "mcp.config.failed",
                        json!({
                            "operation": "diff",
                            "code": code,
                            "harness_id": harness_id,
                            "relative_path": relative_path,
                        }),
                    );
                    Err(map_err(err))
                }
            }
        }
        "mcp.apply" => {
            let mut s = state.lock().await;
            match s.settings.mcp_apply(&payload, &s.redactor) {
                Ok(res) => {
                    let _ = s.emit_event("mcp.config.applied", res.clone());
                    Ok(res)
                }
                Err(err) => {
                    let code = err
                        .split(':')
                        .next()
                        .unwrap_or("mcp_apply_failed")
                        .trim()
                        .to_string();
                    let harness_id = payload
                        .get("harness_id")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let relative_path = payload
                        .get("relative_path")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let _ = s.emit_event(
                        "mcp.config.failed",
                        json!({
                            "operation": "apply",
                            "code": code,
                            "harness_id": harness_id,
                            "relative_path": relative_path,
                        }),
                    );
                    Err(map_err(err))
                }
            }
        }

        // --- Remote Hosts, Routes, Devices, and Authenticated Execution (EX13) ---
        "remote.hosts.list" => {
            let s = state.lock().await;
            Ok(json!({
                "remote_opt_in": s.settings.preferences.remote_opt_in,
                "remote_permission_ceiling": s.settings.preferences.remote_permission_ceiling,
                "hosts": s.domain.remote_hosts.values().cloned().collect::<Vec<_>>(),
                "devices": s.domain.paired_devices.values().cloned().collect::<Vec<_>>(),
                "routes": s.domain.remote_routes.values().cloned().collect::<Vec<_>>(),
            }))
        }
        "remote.pair.start" => {
            let mut s = state.lock().await;
            let opt_in = s.settings.preferences.remote_opt_in;
            let (host, route) = s
                .domain
                .remote_pair_start(
                    payload["name"].as_str().unwrap_or("Remote host"),
                    payload["route_url"].as_str().unwrap_or(""),
                    payload.get("tls_pin_sha256").and_then(Value::as_str),
                    payload
                        .get("permission_ceiling")
                        .and_then(Value::as_str)
                        .unwrap_or("supervised"),
                    opt_in,
                )
                .map_err(map_err)?;
            let _ = s.emit_event(
                "remote.pairing_started",
                json!({"host": host, "route": route}),
            );
            Ok(json!({"host": host, "route": route}))
        }
        "remote.pair.complete" => {
            let host_id = payload["host_id"].as_str().unwrap_or("").to_string();
            let label = payload
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("Browser client")
                .to_string();
            let pairing_code = payload
                .get("pairing_code")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let consent = payload
                .get("consent")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !consent {
                return Err(map_err(
                    "explicit_consent_required: explicit user consent is required to pair a remote device".into(),
                ));
            }
            if pairing_code.trim().is_empty() {
                return Err(map_err(
                    "pairing_code_required: enter the pairing code shown by the remote host".into(),
                ));
            }
            let (host, client_host_id) = {
                let mut s = state.lock().await;
                s.redactor.add_secret(&pairing_code);
                let host = s
                    .domain
                    .remote_hosts
                    .get(&host_id)
                    .cloned()
                    .ok_or_else(|| map_err("unknown remote host_id".into()))?;
                if host.state != "pairing" {
                    return Err(map_err(format!(
                        "invalid_remote_state: pairing cannot complete while host is '{}'",
                        host.state
                    )));
                }
                (host, s.host_id.clone())
            };
            let (client, outcome, _event_rx) = match open_remote_client(
                &host.route_url,
                host.tls_pin_sha256.as_deref(),
                &client_host_id,
                RemoteAuth::Pairing {
                    pairing_code: &pairing_code,
                    requested_permission_ceiling: &host.permission_ceiling,
                },
            )
            .await
            {
                Ok(value) => value,
                Err(err) => {
                    let mut s = state.lock().await;
                    let _ = s.domain.remote_pair_failed(&host_id, &err);
                    return Err(map_err(err));
                }
            };
            let device_secret = match outcome.device_secret.clone() {
                Some(secret) if !secret.is_empty() => secret,
                _ => {
                    client.close().await;
                    return Err(map_err(
                        "remote pairing response did not include a device credential".into(),
                    ));
                }
            };
            let finalized = {
                let mut s = state.lock().await;
                match s.domain.remote_pair_finalize(
                    &host_id,
                    &label,
                    client_id,
                    consent,
                    &outcome.device_id,
                    &outcome.server_host_id,
                    &outcome.permission_ceiling,
                ) {
                    Ok((host_snapshot, device, route)) => {
                        if let Err(err) = s.secrets.set(
                            &remote_device_secret_account(&outcome.device_id),
                            &device_secret,
                        ) {
                            let _ = s
                                .domain
                                .remote_revoke_host_or_device(&host_snapshot.host_id);
                            Err(err)
                        } else {
                            s.redactor.add_secret(&device_secret);
                            Ok((host_snapshot, device, route))
                        }
                    }
                    Err(err) => Err(err),
                }
            };
            client.close().await;
            let (host, device, route) = finalized.map_err(map_err)?;
            let mut s = state.lock().await;
            let _ = s.emit_event(
                "remote.device_paired",
                json!({"host": host, "device": device, "route": route}),
            );
            Ok(json!({"host": host, "device": device, "route": route}))
        }
        "remote.host.connect" => {
            let host_id = payload["host_id"].as_str().unwrap_or("").to_string();
            let pending_devices = {
                let s = state.lock().await;
                s.domain
                    .paired_devices
                    .values()
                    .filter(|d| d.host_id == host_id && d.revoked && d.peer_revoke_pending)
                    .map(|d| d.device_id.clone())
                    .collect::<Vec<_>>()
            };
            for pending_device in pending_devices {
                let _ = attempt_offline_remote_revocation(&state, &pending_device).await;
            }
            let device_id = payload["device_id"].as_str().unwrap_or("").to_string();
            let requested_mode = payload
                .get("permission_mode")
                .and_then(Value::as_str)
                .unwrap_or("supervised")
                .to_string();
            let fallback = payload
                .get("fallback_to_loopback")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let (host, device, device_secret, client_host_id, previous_link) = {
                let mut s = state.lock().await;
                let opt_in = s.settings.preferences.remote_opt_in;
                let (host, device, _pre_effective) = s
                    .domain
                    .remote_connect_prepare(&host_id, &device_id, &requested_mode, fallback, opt_in)
                    .map_err(map_err)?;
                let Some(device_secret) = s
                    .secrets
                    .get(&remote_device_secret_account(&device_id))
                    .map_err(map_err)?
                else {
                    return Err(map_err(
                        "remote_device_credential_missing: pair this device again".into(),
                    ));
                };
                let previous_link = s.remote_links.remove(&host.host_id);
                (
                    host,
                    device,
                    device_secret,
                    s.host_id.clone(),
                    previous_link,
                )
            };
            if let Some(link) = previous_link {
                link.client.close().await;
            }
            let (client, outcome, event_rx) = match open_remote_client(
                &host.route_url,
                host.tls_pin_sha256.as_deref(),
                &client_host_id,
                RemoteAuth::Device {
                    device_id: &device.device_id,
                    device_secret: &device_secret,
                },
            )
            .await
            {
                Ok(value) => value,
                Err(err) => {
                    let mut s = state.lock().await;
                    let _ = s.domain.remote_connect_failed(&host.host_id, &err);
                    return Err(map_err(err));
                }
            };
            if outcome.device_id != device.device_id {
                client.close().await;
                let mut s = state.lock().await;
                let _ = s.domain.remote_connect_failed(
                    &host.host_id,
                    "remote authenticated a different device",
                );
                return Err(map_err(
                    "route_substitution: remote authenticated a different device".into(),
                ));
            }
            let completed = {
                let mut s = state.lock().await;
                match s.domain.remote_connect_complete(
                    &host.host_id,
                    &device.device_id,
                    &host.route_id,
                    &outcome.server_host_id,
                    &outcome.permission_ceiling,
                    &requested_mode,
                ) {
                    Ok((host_after, device_after, route_after, effective)) => {
                        let link = RemoteLink {
                            host_id: host.host_id.clone(),
                            route_id: host.route_id.clone(),
                            device_id: device.device_id.clone(),
                            permission_ceiling: effective.clone(),
                            client,
                        };
                        let previous = s.remote_links.insert(host.host_id.clone(), link);
                        Ok((host_after, device_after, route_after, effective, previous))
                    }
                    Err(err) => Err(err),
                }
            };
            let (host_after, device_after, route_after, effective, previous_link) = match completed
            {
                Ok(value) => value,
                Err(err) => {
                    let mut s = state.lock().await;
                    let _ = s.domain.remote_connect_failed(&host.host_id, &err);
                    // The client is dropped here, which closes its tasks and transport.
                    return Err(map_err(err));
                }
            };
            if let Some(link) = previous_link {
                link.client.close().await;
            }
            let state_weak = Arc::downgrade(&state);
            let event_host_id = host.host_id.clone();
            tokio::spawn(async move {
                let mut event_rx = event_rx;
                while let Some(event) = event_rx.recv().await {
                    let Some(st) = state_weak.upgrade() else {
                        break;
                    };
                    let mut s = st.lock().await;
                    let _ = s.emit_event(
                        "remote.event",
                        json!({"host_id": event_host_id, "event": event}),
                    );
                }
            });
            let response = json!({
                "host": host_after,
                "device_id": device_after.device_id,
                "route": route_after,
                "effective_permission_mode": effective,
                "remote_host_id": outcome.server_host_id,
            });
            let mut s = state.lock().await;
            let _ = s.emit_event("remote.host_connected", response.clone());
            Ok(response)
        }
        "remote.host.disconnect" => {
            let host_id = payload["host_id"].as_str().unwrap_or("").to_string();
            let (host, route, link) = {
                let mut s = state.lock().await;
                let link = s.remote_links.remove(&host_id);
                let (host, route) = match s.domain.remote_disconnect(&host_id) {
                    Ok(value) => value,
                    Err(err) => {
                        if let Some(link) = link {
                            s.remote_links.insert(host_id.clone(), link);
                        }
                        return Err(map_err(err));
                    }
                };
                (host, route, link)
            };
            if let Some(link) = link {
                link.client.close().await;
            }
            let response = json!({"host": host, "route": route});
            let mut s = state.lock().await;
            let _ = s.emit_event("remote.host_disconnected", response.clone());
            Ok(response)
        }
        "remote.route.set" => {
            let host_id = payload["host_id"].as_str().unwrap_or("").to_string();
            let (host, route, link) = {
                let mut s = state.lock().await;
                let opt_in = s.settings.preferences.remote_opt_in;
                let (host, route) = s
                    .domain
                    .remote_set_route(
                        &host_id,
                        payload["route_url"].as_str().unwrap_or(""),
                        payload.get("tls_pin_sha256").and_then(Value::as_str),
                        opt_in,
                    )
                    .map_err(map_err)?;
                let link = s.remote_links.remove(&host_id);
                (host, route, link)
            };
            if let Some(link) = link {
                link.client.close().await;
            }
            let response = json!({"host": host, "route": route});
            let mut s = state.lock().await;
            let _ = s.emit_event("remote.route_updated", response.clone());
            Ok(response)
        }
        "remote.host.revoke" => {
            let id = payload
                .get("host_id")
                .or_else(|| payload.get("device_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let (revocation, links) = {
                let mut s = state.lock().await;
                let revocation = s
                    .domain
                    .remote_revoke_host_or_device(&id)
                    .map_err(map_err)?;
                let keys: Vec<String> = s
                    .remote_links
                    .iter()
                    .filter(|(_, link)| {
                        revocation.host_ids.contains(&link.host_id)
                            || revocation.device_ids.contains(&link.device_id)
                    })
                    .map(|(host_id, _)| host_id.clone())
                    .collect();
                let links = keys
                    .into_iter()
                    .filter_map(|key| s.remote_links.remove(&key))
                    .collect::<Vec<_>>();
                (revocation, links)
            };
            let mut delivered: Vec<String> = Vec::new();
            for link in links {
                let handle = link.client.request_handle();
                let ok = tokio::time::timeout(
                    std::time::Duration::from_secs(2),
                    handle.request(
                        "remote.peer.revoke",
                        json!({}),
                        std::time::Duration::from_secs(2),
                    ),
                )
                .await
                .map(|res| res.is_ok())
                .unwrap_or(false);
                link.client.close().await;
                if ok {
                    delivered.push(link.device_id.clone());
                }
            }
            for device_id in &delivered {
                let mut s = state.lock().await;
                let _ = s.secrets.delete(&remote_device_secret_account(device_id));
                let _ = s.domain.remote_peer_revocation_delivered(device_id);
            }
            for device_id in &revocation.device_ids {
                if delivered.contains(device_id) {
                    continue;
                }
                let _ = attempt_offline_remote_revocation(&state, device_id).await;
            }
            let mut s = state.lock().await;
            let pending = s.domain.remote_pending_revocations();
            let _ = s.emit_event(
                "remote.host_revoked",
                json!({
                    "id": id,
                    "revocation": revocation,
                    "pending_peer_revocations": pending,
                }),
            );
            Ok(json!({
                "revoked": revocation.revoked,
                "revocation": revocation,
                "pending_peer_revocations": pending,
            }))
        }
        "remote.rpc" => {
            let host_id = payload["host_id"].as_str().unwrap_or("").to_string();
            let method = payload
                .get("method")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let mut forwarded = payload.get("payload").cloned().unwrap_or_else(|| json!({}));
            let (handle, ceiling) = {
                let s = state.lock().await;
                let host = s
                    .domain
                    .remote_hosts
                    .get(&host_id)
                    .ok_or_else(|| map_err("unknown remote host_id".into()))?;
                if host.state == "revoked" {
                    return Err(map_err(
                        "revoked_host_reconnects: remote host has been revoked".into(),
                    ));
                }
                if host.state != "connected" {
                    return Err(map_err(format!(
                        "remote_host_not_connected: connect the host before routing work (state '{}')",
                        host.state
                    )));
                }
                let link = s.remote_links.get(&host_id).ok_or_else(|| {
                    map_err("remote host has no active authenticated link".into())
                })?;
                if link.route_id != host.route_id {
                    return Err(map_err(
                        "route_substitution: active remote link belongs to a stale route".into(),
                    ));
                }
                (
                    link.client.request_handle(),
                    link.permission_ceiling.clone(),
                )
            };
            let effective =
                authorize_remote_rpc(&method, &ceiling, &mut forwarded).map_err(map_err)?;
            match handle
                .request(&method, forwarded, std::time::Duration::from_secs(30))
                .await
            {
                Ok(value) => Ok(json!({
                    "host_id": host_id,
                    "method": method,
                    "effective_permission_mode": effective,
                    "result": value,
                })),
                Err(RemoteRequestFailure::Remote { code, message }) => Err((code, message)),
                Err(other) => {
                    let error_text = other.to_string();
                    let failed_link = {
                        let mut s = state.lock().await;
                        let _ = s.domain.remote_connect_failed(&host_id, &error_text);
                        s.remote_links.remove(&host_id)
                    };
                    if let Some(link) = failed_link {
                        link.client.close().await;
                    }
                    Err((
                        "retryable".into(),
                        format!("remote transport failed: {error_text}"),
                    ))
                }
            }
        }

        // --- Orchestrator & Parallel Workers (EX32 / EX38) ---
        "orchestrator.plan" => {
            let mut s = state.lock().await;
            let max_w = s.settings.preferences.max_parallel_workers as usize;
            let run = s
                .domain
                .plan_orchestrator(
                    payload["parent_thread_id"]
                        .as_str()
                        .unwrap_or("root")
                        .to_string(),
                    payload
                        .get("permission_mode")
                        .and_then(Value::as_str)
                        .unwrap_or("supervised")
                        .to_string(),
                    max_w,
                )
                .map_err(map_err)?;
            let _ = s.emit_event("orchestrator.planned", serde_json::to_value(&run).unwrap());
            Ok(json!({"orchestrator": run}))
        }
        "orchestrator.start" => start_orchestrator(state.clone(), terminals.clone(), payload).await,
        "orchestrator.stop" => stop_orchestrator(state.clone(), terminals.clone(), payload).await,
        "orchestrator.get" => {
            let s = state.lock().await;
            let oid = payload["orchestrator_id"].as_str().unwrap_or("");
            let orch = s
                .domain
                .orchestrators
                .get(oid)
                .ok_or_else(|| ("invalid_request".into(), "unknown orchestrator_id".into()))?;
            Ok(json!({"orchestrator": orch}))
        }
        "orchestrator.worker.steer" => {
            let mut s = state.lock().await;
            let worker_id = payload["worker_id"]
                .as_str()
                .unwrap_or("")
                .trim()
                .to_string();
            if worker_id.is_empty() {
                return Err(("invalid_request".into(), "worker_id is required".into()));
            }
            let instruction = payload["instruction"]
                .as_str()
                .unwrap_or("")
                .trim()
                .to_string();
            let requested_permission = payload
                .get("permission_mode")
                .and_then(Value::as_str)
                .unwrap_or("supervised")
                .to_string();
            let orchestrator_id = match payload.get("orchestrator_id").and_then(Value::as_str) {
                Some(id) if !id.trim().is_empty() => id.to_string(),
                _ => s
                    .domain
                    .orchestrators
                    .values()
                    .find(|o| o.workers.iter().any(|w| w.worker_id == worker_id))
                    .map(|o| o.orchestrator_id.clone())
                    .ok_or_else(|| ("invalid_request".into(), "unknown worker_id".into()))?,
            };
            let orch = s
                .domain
                .orchestrators
                .get_mut(&orchestrator_id)
                .ok_or_else(|| ("invalid_request".into(), "unknown orchestrator_id".into()))?;
            let steer = orch
                .steer_worker(
                    &worker_id,
                    new_id(),
                    instruction,
                    &requested_permission,
                    now_ms(),
                )
                .map_err(map_err)?;
            s.domain.save_orchestrators().map_err(map_err)?;
            let steer_value = serde_json::to_value(&steer).unwrap_or(Value::Null);
            let _ = s.emit_event(
                "worker.steered",
                json!({"orchestrator_id": orchestrator_id, "worker_id": worker_id, "steer": steer_value}),
            );
            Ok(json!({"steer": steer}))
        }
        "orchestrator.list" => {
            let s = state.lock().await;
            let parent_thread_id = payload
                .get("parent_thread_id")
                .and_then(Value::as_str)
                .filter(|v| !v.trim().is_empty());
            let mut items: Vec<&openbrowser_broker_core::orchestrator::OrchestratorRun> = s
                .domain
                .orchestrators
                .values()
                .filter(|o| {
                    parent_thread_id
                        .map(|tid| o.parent_thread_id == tid)
                        .unwrap_or(true)
                })
                .collect();
            items.sort_by_key(|o| std::cmp::Reverse(o.created_at_ms));
            Ok(json!({"orchestrators": items}))
        }
        "worker.list" => {
            let s = state.lock().await;
            let parent_thread_id = payload
                .get("parent_thread_id")
                .and_then(Value::as_str)
                .filter(|v| !v.trim().is_empty());
            let orchestrator_id = payload
                .get("orchestrator_id")
                .and_then(Value::as_str)
                .filter(|v| !v.trim().is_empty());
            let mut workers: Vec<Value> = Vec::new();
            for orch in s.domain.orchestrators.values() {
                if orchestrator_id
                    .map(|oid| orch.orchestrator_id != oid)
                    .unwrap_or(false)
                {
                    continue;
                }
                if parent_thread_id
                    .map(|tid| orch.parent_thread_id != tid)
                    .unwrap_or(false)
                {
                    continue;
                }
                for w in &orch.workers {
                    let mut row = serde_json::to_value(w).unwrap_or_else(|_| json!({}));
                    if let Some(obj) = row.as_object_mut() {
                        obj.insert("orchestrator_id".into(), json!(orch.orchestrator_id));
                        obj.insert("parent_thread_id".into(), json!(orch.parent_thread_id));
                        obj.insert("orchestrator_state".into(), json!(orch.state));
                        obj.insert(
                            "parent_permission_mode".into(),
                            json!(orch.parent_permission_mode),
                        );
                    }
                    workers.push(row);
                }
            }
            workers.sort_by_key(|w| {
                std::cmp::Reverse(w.get("started_at_ms").and_then(Value::as_i64).unwrap_or(0))
            });
            Ok(json!({"workers": workers}))
        }

        // --- Skills (EX12), Imports (EX23/24), Sessions, Automations, Connectors, Search ---
        "environment.prepare" => {
            let allow_cli_install = payload
                .get("install_cli")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let configure_mcp = payload.get("mcp").and_then(Value::as_bool).unwrap_or(true);
            let install_skills = payload
                .get("skills")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            run_environment_prepare(
                state.clone(),
                "rpc",
                allow_cli_install,
                configure_mcp,
                install_skills,
            )
            .await
        }
        "skills.inventory" => Ok(state.lock().await.skills.inventory()),
        "skills.install" => {
            let mut s = state.lock().await;
            let res = s.skills.install().map_err(map_err)?;
            let _ = s.emit_event("skills.installed", res.clone());
            Ok(res)
        }
        "imports.discover" => {
            let s = state.lock().await;
            Ok(s.imports.discover(&s.redactor))
        }
        "imports.status" => Ok(state.lock().await.imports.status()),
        "imports.run" => {
            let only = chosen_agents(&payload)?;
            let reimport = optional_bool(&payload, "reimport")?.unwrap_or(false);
            let result = refresh_imports(&state, only.as_deref(), reimport).await;
            result.map_err(map_err)
        }
        "imports.sessions" => {
            let limit = page_number(&payload, "limit", 100, 1..=500)?;
            let offset = page_number(&payload, "offset", 0, 0..=usize::MAX)?;
            Ok(state.lock().await.imports.list_sessions(
                payload["query"].as_str().unwrap_or(""),
                payload["source"].as_str(),
                limit,
                offset,
            ))
        }
        "history.continue" => {
            let source = payload["source"].as_str().unwrap_or("").to_string();
            let session_id = payload["session_id"].as_str().unwrap_or("");
            let (read, redactor) = {
                let s = state.lock().await;
                let read = s.imports.earlier_reader(&source, session_id);
                (read.map_err(map_err)?, s.redactor.clone())
            };
            let earlier = tokio::task::spawn_blocking(move || read(&redactor))
                .await
                .map_err(|e| ("internal_error".into(), e.to_string()))?
                .map_err(map_err)?;
            if !Path::new(&earlier.folder).is_dir() {
                return Err((
                    "folder_not_found".into(),
                    "The folder of this conversation is no longer on this computer.".into(),
                ));
            }
            let session = ContinuedSession {
                harness_id: source,
                session_id: earlier.agent_session_id,
            };
            let mut s = state.lock().await;
            let threads = &s.threads.threads;
            let known = threads
                .values()
                .find(|item| item.continues.as_ref() == Some(&session));
            if let Some(known) = known {
                return thread_payload(&s.threads, &known.thread_id);
            }
            let folder =
                json!({"confirmed": true, "source_kind": "local_folder", "target": earlier.folder});
            let project = s.projects.add_source_commit(&folder).map_err(map_err)?;
            let _ = s.emit_event("project.source.added", json!(project));
            let fields = json!({
                "title": earlier.title, "project": project.path, "branch": project.branch,
                "harness_id": session.harness_id,
            });
            let thread = s
                .threads
                .continue_session(session, &fields, &earlier.messages)
                .map_err(map_err)?;
            let out = thread_payload(&s.threads, &thread.thread_id)?;
            let _ = s.emit_event("thread.created", out["thread"].clone());
            Ok(out)
        }
        "imports.purge" => {
            let only = chosen_agents(&payload)?;
            let mut s = state.lock().await;
            let res = s.imports.purge(only.as_deref()).map_err(map_err)?;
            let _ = s.emit_event("imports.purged", res.clone());
            Ok(res)
        }
        "imports.auto.set" => {
            let enabled = required_bool(&payload, "enabled")?;
            let mut s = state.lock().await;
            s.imports.set_auto(enabled).map_err(map_err)
        }
        "imports.harness.set" => {
            let enabled = required_bool(&payload, "enabled")?;
            let id = payload["harness_id"].as_str().unwrap_or("");
            let mut s = state.lock().await;
            s.imports.set_harness_enabled(id, enabled).map_err(map_err)
        }
        "sessions.list" => {
            let s = state.lock().await;
            let mut sessions = s.sessions.list_public();
            for session in &mut sessions {
                let id = session["client_id"].as_str().unwrap_or("");
                session["connected"] = json!(s.clients.contains_key(id));
            }
            Ok(json!({"sessions": sessions}))
        }
        "sessions.revoke" => {
            let mut s = state.lock().await;
            let target = payload["client_id"].as_str().unwrap_or("");
            // Shutting a page out must also work while the journal cannot be written.
            let _ = s.emit_event("session.revoke_requested", json!({"client_id": target}));
            let revoked = s.sessions.revoke(target).map_err(map_err)?;
            if let Some(handle) = s.clients.remove(target) {
                let _ = handle.tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4403),
                    reason: "session revoked".into(),
                })));
            }
            let _ = s.emit_event(
                "session.revoked",
                json!({"client_id": target, "revoked": revoked}),
            );
            Ok(json!({"client_id": target, "revoked": revoked}))
        }
        "automation.list" => {
            let s = state.lock().await;
            let mut automations: Vec<Value> = s.domain.automations.values().cloned().collect();
            automations.sort_by_key(|item| {
                item.get("next_run_at_ms")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
            });
            Ok(json!({"automations": automations}))
        }
        "automation.create" => {
            let mut s = state.lock().await;
            let name = payload
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .chars()
                .take(120)
                .collect::<String>();
            if name.is_empty() {
                return Err(map_err("automation name is required".into()));
            }
            let interval = payload
                .get("interval_seconds")
                .and_then(Value::as_i64)
                .unwrap_or(3600);
            if !(5..=31_536_000).contains(&interval) {
                return Err(map_err(
                    "interval_seconds must be between 5 and 31536000".into(),
                ));
            }
            let argv = payload.get("argv").cloned().unwrap_or(Value::Null);
            if !argv.is_null() {
                let valid = argv
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .all(|item| item.as_str().map(|s| !s.is_empty()).unwrap_or(false))
                    })
                    .unwrap_or(false);
                if !valid {
                    return Err(map_err("argv must be a string array".into()));
                }
            }
            let id = new_id();
            let now = now_ms();
            let rec = json!({
                "automation_id": id,
                "name": name,
                "prompt": payload
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .chars()
                    .take(10_000)
                    .collect::<String>(),
                "argv": argv,
                "cwd": payload.get("cwd").and_then(Value::as_str).unwrap_or(""),
                "interval_seconds": interval,
                "enabled": payload.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                "created_at_ms": now,
                "last_run_at_ms": Value::Null,
                "next_run_at_ms": now + interval * 1000,
            });
            s.domain.automations.insert(id.clone(), rec.clone());
            s.domain.save_automations().map_err(map_err)?;
            let _ = s.emit_event("automation.created", json!({"automation": rec}));
            Ok(json!({"automation": rec}))
        }
        "automation.update" => {
            let mut s = state.lock().await;
            let id = payload
                .get("automation_id")
                .or_else(|| payload.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let patch = payload
                .get("patch")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let Some(rec) = s.domain.automations.get(id).cloned() else {
                return Err(map_err("unknown automation".into()));
            };
            let Some(obj) = rec.as_object() else {
                return Err(map_err("unknown automation".into()));
            };
            let mut next = obj.clone();
            if let Some(enabled) = patch.get("enabled") {
                let Some(flag) = enabled.as_bool() else {
                    return Err(map_err("enabled must be a boolean".into()));
                };
                next.insert("enabled".into(), Value::Bool(flag));
            }
            if let Some(interval) = patch.get("interval_seconds") {
                let Some(secs) = interval.as_i64() else {
                    return Err(map_err("invalid interval_seconds".into()));
                };
                if !(5..=31_536_000).contains(&secs) {
                    return Err(map_err("invalid interval_seconds".into()));
                }
                next.insert("interval_seconds".into(), json!(secs));
                next.insert("next_run_at_ms".into(), json!(now_ms() + secs * 1000));
            }
            if let Some(name) = patch.get("name").and_then(Value::as_str) {
                let clean: String = name.trim().chars().take(120).collect();
                if clean.is_empty() {
                    return Err(map_err("automation name is required".into()));
                }
                next.insert("name".into(), json!(clean));
            }
            let updated = Value::Object(next);
            s.domain.automations.insert(id.to_string(), updated.clone());
            s.domain.save_automations().map_err(map_err)?;
            let _ = s.emit_event("automation.updated", json!({"automation": updated}));
            Ok(json!({"automation": updated}))
        }
        "automation.delete" => {
            let mut s = state.lock().await;
            let id = payload
                .get("automation_id")
                .or_else(|| payload.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if s.domain.automations.remove(id).is_none() {
                return Err(map_err("unknown automation".into()));
            }
            s.domain.save_automations().map_err(map_err)?;
            let _ = s.emit_event("automation.deleted", json!({"automation_id": id}));
            Ok(json!({"automation_id": id, "deleted": true}))
        }
        "connector.list" => {
            let s = state.lock().await;
            Ok(json!({"connectors": s.connectors.list(s.secrets.as_ref())}))
        }
        "connector.configure" => {
            let request = connectors::parse_configure(&payload).map_err(map_err)?;
            let named = json!({"connector_id": payload["connector_id"]});
            state
                .lock()
                .await
                .emit_event("connector.configure_requested", named)
                .map_err(map_err)?;
            match request {
                ConfigureRequest::Webhook { url, secret } => {
                    let mut guard = state.lock().await;
                    let s = &mut *guard;
                    s.connectors
                        .save_webhook(&url, secret.as_deref(), s.secrets.as_ref(), &mut s.redactor)
                        .map_err(map_err)
                }
                ConfigureRequest::Key { id, key } => {
                    let github_api = {
                        let mut s = state.lock().await;
                        s.redactor.add_secret(&key);
                        s.connectors.github_api()
                    };
                    let verified = match connectors::check_key(&id, &key, &github_api)
                        .await
                        .map_err(map_err)?
                    {
                        KeyCheck::Verified => true,
                        KeyCheck::NotChecked => false,
                        KeyCheck::TryAgain(reason) => {
                            return Ok(connectors::try_again_reply(&id, &reason));
                        }
                    };
                    let mut guard = state.lock().await;
                    let s = &mut *guard;
                    s.connectors
                        .save_api_key(&id, &key, verified, s.secrets.as_ref(), &mut s.redactor)
                        .map_err(map_err)
                }
            }
        }
        "connector.clear" => {
            let id = payload["connector_id"].as_str().unwrap_or("").to_string();
            let mut guard = state.lock().await;
            let s = &mut *guard;
            s.emit_event("connector.clear_requested", json!({"connector_id": id}))
                .map_err(map_err)?;
            s.connectors.clear(&id, s.secrets.as_ref()).map_err(map_err)
        }
        "connector.test_webhook" => {
            let operation_id = payload["operation_id"].as_str().unwrap_or("");
            if operation_id.is_empty() || operation_id.len() > 128 {
                return Err((
                    "invalid_request".into(),
                    "connector.test_webhook requires a caller-stable operation_id".into(),
                ));
            }
            let key = format!("connector.test_webhook:{operation_id}");
            let delivery = {
                let mut s = state.lock().await;
                let intent = json!({"connector_id": "webhooks", "operation_id": operation_id});
                if let Some(earlier) = s.begin_effect("connector.test_webhook", &key, intent)? {
                    return Ok(earlier);
                }
                s.connectors.webhook_delivery(s.secrets.as_ref())
            };
            let result = match delivery {
                Ok(delivery) => connectors::deliver(delivery)
                    .await
                    .map_err(|message| ("retryable".to_string(), message)),
                Err(message) => Err(map_err(message)),
            };
            state.lock().await.end_effect(&key, result)
        }
        "search.query" => {
            let s = state.lock().await;
            let q = payload.get("query").and_then(Value::as_str).unwrap_or("");
            let q_lower = q.to_ascii_lowercase();
            let projects: Vec<Value> = s
                .projects
                .list_projects()
                .into_iter()
                .filter(|p| {
                    q_lower.is_empty()
                        || p["name"]
                            .as_str()
                            .unwrap_or("")
                            .to_ascii_lowercase()
                            .contains(&q_lower)
                        || p["path"]
                            .as_str()
                            .unwrap_or("")
                            .to_ascii_lowercase()
                            .contains(&q_lower)
                })
                .collect();
            let skills: Vec<Value> = s
                .skills
                .inventory()
                .get("skills")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|sk| {
                    q_lower.is_empty()
                        || sk["name"]
                            .as_str()
                            .unwrap_or("")
                            .to_ascii_lowercase()
                            .contains(&q_lower)
                        || sk["path"]
                            .as_str()
                            .unwrap_or("")
                            .to_ascii_lowercase()
                            .contains(&q_lower)
                })
                .collect();
            Ok(json!({
                "threads": s.threads.list(q, 100, 0)["threads"],
                "projects": projects,
                "skills": skills,
            }))
        }
        _ => Err((
            "invalid_request".into(),
            format!("unsupported message type: {msg_type}"),
        )),
    }
}

#[cfg(test)]
mod reply_tests {
    use super::*;

    #[test]
    fn a_full_session_vault_cut_sends_whole_sessions_and_a_next_offset() {
        let sessions: Vec<Value> = (0..500)
            .map(|number| {
                json!({
                    "source": "codex",
                    "session_id": format!("s-{number}"),
                    "first_prompt": "x".repeat(3000),
                })
            })
            .collect();
        let mut reply = json!({
            "imported_sessions": sessions,
            "vault": {"total": 500, "has_more": false, "next_offset": 500},
            "has_more": false,
            "next_offset": 500,
        });
        trim_agent_sessions_reply(&mut reply, 100, false, 600);
        let kept = reply["imported_sessions"].as_array().unwrap();
        assert!(!kept.is_empty() && kept.len() < 500, "{}", kept.len());
        assert!(kept
            .iter()
            .all(|session| { session["first_prompt"].as_str().unwrap().len() == 3000 }));
        assert_eq!(reply["has_more"], true);
        assert_eq!(reply["next_offset"], json!(100 + kept.len()));
        assert_eq!(reply["vault"]["has_more"], true);
        assert_eq!(reply["vault"]["next_offset"], json!(100 + kept.len()));
        assert!(json_bytes(&reply) <= AGENT_SESSIONS_PAYLOAD_BYTES);
    }

    #[test]
    fn a_reply_too_large_for_chrome_becomes_a_reason() {
        let small = ok_response("test", Some("1"), json!({"text": "ok"}));
        assert_eq!(
            encode_reply("test", Some("1"), &small),
            canonical_json(&small)
        );
        let large = ok_response("test", Some("1"), json!({"text": "x".repeat(1_100_000)}));
        let reply: Value = serde_json::from_str(&encode_reply("test", Some("1"), &large)).unwrap();
        assert_eq!(
            (&reply["type"], &reply["id"]),
            (&json!("test.error"), &json!("1"))
        );
        assert_eq!(reply["code"], "invalid_request");
    }
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod run_tests;

#[cfg(test)]
mod subagent_step_tests {
    use super::*;

    fn run_with_worker() -> Value {
        let mut run = json!({
            "run_id": "r1",
            "harness_id": "codex",
            "permission_mode": "supervised",
            "status": "running",
            "subagents": [],
            "subagents_truncated": false,
        });
        merge_subagent(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "name": "tax-rules",
                "action": "spawn_agent",
                "status": "working",
                "task": "Fix EU tax",
            }),
            1,
        );
        run
    }

    #[test]
    fn subagent_steps_append_dedupe_and_survive_merge() {
        let mut run = run_with_worker();
        let first = append_subagent_step(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "step_type": "status",
                "status": "working",
                "text": "Inspecting",
                "tool_calls": [],
            }),
            2,
        )
        .unwrap();
        assert_eq!(first["steps"][0]["index"], 0);
        assert!(append_subagent_step(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "step_type": "status",
                "status": "working",
                "text": "Inspecting",
                "tool_calls": [],
            }),
            3,
        )
        .is_none());
        assert!(append_subagent_step(
            &mut run,
            &json!({"agent_id": "missing", "step_type": "status", "text": "x"}),
            3,
        )
        .is_none());
        let merged = merge_subagent(
            &mut run,
            &json!({"agent_id": "agent-1", "action": "wait", "status": "completed"}),
            4,
        )
        .unwrap();
        assert_eq!(merged["steps"][0]["text"], "Inspecting");
        assert_eq!(merged["status"], "completed");
    }

    #[test]
    fn stale_active_worker_does_not_replace_terminal_summary() {
        let mut run = run_with_worker();
        let completed = merge_subagent(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "action": "wait",
                "status": "completed",
                "summary": "Done. Sent the result to the coordinator.",
            }),
            2,
        )
        .unwrap();
        assert_eq!(completed["status"], "completed");
        assert_eq!(
            completed["summary"],
            "Done. Sent the result to the coordinator."
        );
        assert!(merge_subagent(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "action": "spawn_agent",
                "status": "working",
                "summary": "Inspecting checkout tax rules",
            }),
            3,
        )
        .is_none());
        let entry = &run["subagents"][0];
        assert_eq!(entry["status"], "completed");
        assert_eq!(entry["action"], "wait");
        assert_eq!(
            entry["summary"],
            "Done. Sent the result to the coordinator."
        );
    }

    #[test]
    fn same_millisecond_worker_updates_get_distinct_revisions() {
        let mut run = run_with_worker();
        merge_subagent(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "action": "spawn_agent",
                "status": "working",
                "summary": "Writing regression tests",
            }),
            500,
        )
        .unwrap();
        let earlier = run["subagents"][0].clone();
        let latest = merge_subagent(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "action": "wait",
                "status": "working",
                "summary": "Running promo regression tests",
            }),
            500,
        )
        .unwrap();
        assert_eq!(earlier["updated_at_ms"], json!(500));
        assert_eq!(latest["updated_at_ms"], json!(501));
        assert_eq!(
            run["subagents"][0]["summary"],
            "Running promo regression tests"
        );
        let step = append_subagent_step(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "step_type": "status",
                "status": "working",
                "text": "Running promo regression tests",
                "tool_calls": [],
            }),
            501,
        )
        .unwrap();
        assert_eq!(step["updated_at_ms"], json!(502));
        assert_eq!(run["subagents"][0]["updated_at_ms"], json!(502));
    }

    #[test]
    fn subagent_steps_cap_and_truncate_oldest() {
        let mut run = run_with_worker();
        for i in 0..40 {
            append_subagent_step(
                &mut run,
                &json!({
                    "agent_id": "agent-1",
                    "step_type": "assistant",
                    "text": format!("step {i}"),
                    "tool_calls": [],
                }),
                10 + i as i64,
            );
        }
        let entry = &run["subagents"][0];
        let steps = entry["steps"].as_array().unwrap();
        assert_eq!(steps.len(), MAX_SUBAGENT_STEPS);
        assert_eq!(entry["steps_truncated"], json!(true));
        assert_eq!(steps.last().unwrap()["text"], "step 39");
        assert!(json_bytes(&entry["steps"]) <= MAX_RUN_SUBAGENT_STEPS_JSON_BYTES);

        let long_calls: Vec<Value> = (0..12)
            .map(|i| json!({"name": format!("tool-{i}"), "input": "z".repeat(900)}))
            .collect();
        let capped = append_subagent_step(
            &mut run,
            &json!({
                "agent_id": "agent-1",
                "step_type": "assistant",
                "text": "t".repeat(5000),
                "tool_calls": long_calls,
            }),
            99,
        )
        .unwrap();
        let last = capped["steps"].as_array().unwrap().last().unwrap().clone();
        assert_eq!(
            last["text"].as_str().unwrap().chars().count(),
            MAX_SUBAGENT_STEP_TEXT_CHARS
        );
        assert_eq!(
            last["tool_calls"].as_array().unwrap().len(),
            MAX_SUBAGENT_STEP_TOOL_CALLS
        );
        assert_eq!(
            last["tool_calls"][0]["input"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS
        );
    }

    #[test]
    fn subagent_step_budget_trims_oldest_worker_first() {
        let mut run = run_with_worker();
        merge_subagent(
            &mut run,
            &json!({
                "agent_id": "agent-2",
                "name": "promo",
                "action": "spawn_agent",
                "status": "working",
            }),
            1,
        );
        for i in 0..MAX_SUBAGENT_STEPS {
            append_subagent_step(
                &mut run,
                &json!({
                    "agent_id": "agent-1",
                    "step_type": "assistant",
                    "text": format!("{i} {}", "a".repeat(1800)),
                    "tool_calls": [],
                }),
                100 + i as i64,
            );
        }
        for i in 0..MAX_SUBAGENT_STEPS {
            append_subagent_step(
                &mut run,
                &json!({
                    "agent_id": "agent-2",
                    "step_type": "assistant",
                    "text": format!("{i} {}", "b".repeat(1800)),
                    "tool_calls": [],
                }),
                200 + i as i64,
            );
        }
        let subagents = run["subagents"].as_array().unwrap();
        assert!(subagent_steps_json_bytes(subagents) <= MAX_RUN_SUBAGENT_STEPS_JSON_BYTES);
        assert_eq!(run["subagents"][0]["steps_truncated"], json!(true));
        let newest = run["subagents"][1]["steps"].as_array().unwrap();
        assert!(newest.last().unwrap()["text"]
            .as_str()
            .unwrap()
            .contains("bbb"));
    }
}

#[cfg(test)]
mod run_finalize_tests {
    use super::*;

    fn terminal_record(
        exit_code: Option<i32>,
        timed_out: bool,
        status: &str,
    ) -> crate::terminal::TerminalRecord {
        serde_json::from_value(json!({
            "terminal_id": "term-1",
            "request_id": "req-1",
            "argv": ["/bin/sh", "-c", "exit 2"],
            "display_argv": ["/bin/sh", "-c", "exit 2"],
            "cwd": "/tmp",
            "permission_mode": "supervised",
            "provenance": {"kind": "agent-run"},
            "pid": null,
            "pgid": null,
            "status": status,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "output": "",
            "started_at_ms": 1,
            "finished_at_ms": 2,
            "process_tree_gone": true
        }))
        .expect("terminal record")
    }

    fn failed_run() -> Value {
        json!({
            "run_id": "run-1",
            "status": "running",
            "assistant_text": "",
            "error": null,
            "timed_out": false
        })
    }

    #[test]
    fn failed_run_uses_readable_exit_message_without_debug_formatting() {
        let rec = terminal_record(Some(2), false, "exited");
        let out = finalize_run_record(&failed_run(), Some(&rec), "failed");
        assert_eq!(out["error"], "process exited with code 2");
        assert_eq!(out["receipt"]["timed_out"], false);
        assert!(!out["error"].as_str().unwrap().contains("Some("));

        let missing = terminal_record(None, false, "failed");
        let out = finalize_run_record(&failed_run(), Some(&missing), "failed");
        assert_eq!(out["error"], "process terminated without an exit code");
        assert!(!out["error"].as_str().unwrap().contains("Some("));

        let sighed = terminal_record(Some(-1), false, "failed");
        let out = finalize_run_record(&failed_run(), Some(&sighed), "failed");
        if cfg!(unix) {
            assert_eq!(out["error"], "process was terminated by signal 1");
        } else {
            assert_eq!(out["error"], "process exited with code -1");
        }
        assert!(!out["error"].as_str().unwrap().contains("Some("));
    }

    #[test]
    fn worker_signal_exit_uses_signal_wording() {
        if cfg!(unix) {
            assert_eq!(
                worker_exit_message(Some(-15)),
                "worker was terminated by signal 15"
            );
        } else {
            assert_eq!(
                worker_exit_message(Some(-15)),
                "worker exited with code -15"
            );
        }
        assert_eq!(
            worker_exit_message(None),
            "worker exited without an exit code"
        );
    }

    #[test]
    fn timed_out_run_records_flag_and_receipt_without_synthetic_error() {
        let rec = terminal_record(None, true, "exited");
        let out = finalize_run_record(&failed_run(), Some(&rec), "stopped");
        assert_eq!(out["status"], "stopped");
        assert_eq!(out["timed_out"], true);
        assert_eq!(out["receipt"]["timed_out"], true);
        assert!(out["error"].is_null());
        assert!(!out.to_string().contains("Some(-1)"));
    }
}

#[cfg(test)]
mod home_tests {
    use super::*;

    #[test]
    fn a_named_home_folder_is_never_the_real_home() {
        let home = PathBuf::from("/Users/test/.openbrowser/check/home");
        assert!(home_is_real(Some(home.clone()), &home, false));
        assert!(!home_is_real(Some(home.clone()), &home, true));
        assert!(!home_is_real(
            Some(PathBuf::from("/Users/test")),
            &home,
            false
        ));
        assert!(!home_is_real(None, &home, false));
    }
}
