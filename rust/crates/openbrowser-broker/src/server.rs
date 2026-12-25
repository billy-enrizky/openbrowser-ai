use crate::auth::AuthManager;
use crate::harnesses::HarnessRegistry;
use crate::imports::HarnessImportManager;
use crate::projects::ProjectManager;
use crate::secrets::{default_secret_store, SecretStore};
use crate::state_stores::{
    ParityDomainStore, SettingsAndMcpStore, SkillInstaller, TabActionAuditLedger,
    ThreadAndQueueStore,
};
use crate::store::{
    constant_time_eq, ensure_private_dir, load_or_create_host_id, new_id, now_ms, read_versioned,
    token_urlsafe, write_atomic_0600, write_versioned, BrokerLock, EventStore, OutboxStore,
    SessionStore,
};
use crate::terminal::{TerminalManager, SAFE_RUN_ENV_KEYS};
use async_tungstenite::tokio::accept_hdr_async;
use futures_util::StreamExt;
use openbrowser_broker_core::capabilities::{atomic_switch_harness, Selection};
use openbrowser_broker_core::protocol::{
    canonical_json, error_response, is_loopback_host, ok_response, EVENT_PAGE_BYTES,
    MAX_MESSAGE_BYTES, PROTOCOL_VERSION, SCHEMA_VERSION,
};
use openbrowser_broker_core::queue::ThreadDraft;
use openbrowser_broker_core::redaction::Redactor;
use openbrowser_broker_core::shell_env::{ShellEnvLoader, ShellEnvSnapshot};
use openbrowser_broker_core::tab_audit::TabAuditValidationError;
use openbrowser_broker_core::workspace_stores::{BoardMoveCommand, BoardState, PluginManifest};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot, Mutex};
use tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tungstenite::protocol::frame::coding::CloseCode;
use tungstenite::protocol::CloseFrame;
use tungstenite::Message;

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
    pub auto_import: bool,
}

struct ClientHandle {
    tx: mpsc::UnboundedSender<Message>,
    #[allow(dead_code)]
    origin: String,
}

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
    pub shell_env: ShellEnvSnapshot,
    pub is_real_home: bool,
    pub registry: HarnessRegistry,
    pub auth: AuthManager,
    pub tab_audits: TabActionAuditLedger,
    pub threads: ThreadAndQueueStore,
    pub projects: ProjectManager,
    pub imports: HarnessImportManager,
    pub settings: SettingsAndMcpStore,
    pub skills: SkillInstaller,
    pub domain: ParityDomainStore,
    pub selections: HashMap<String, Selection>,
    clients: HashMap<String, ClientHandle>,
    browser_waiters: HashMap<String, oneshot::Sender<Value>>,
    auth_failures: HashMap<String, Vec<i64>>,
}

impl BrokerState {
    pub fn open(config: BrokerConfig) -> Result<(Arc<Mutex<Self>>, Arc<Mutex<TerminalManager>>), String> {
        if !is_loopback_host(&config.host) {
            return Err("non-loopback broker binding requires TLS control plane opt-in".into());
        }
        ensure_private_dir(&config.data_dir)?;
        let lock = BrokerLock::acquire(&config.data_dir)?;
        let host_id = load_or_create_host_id(&config.data_dir.join("host.json"))?;

        let mut redactor = Redactor::new();
        redactor.add_secret(&config.pairing_secret);

        let max_journal_bytes = std::env::var("OPENBROWSER_BROKER_MAX_JOURNAL_BYTES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1024 * 1024 * 1024);

        let events = EventStore::open(config.data_dir.join("events.jsonl"), max_journal_bytes)?;
        let outbox = OutboxStore::rebuild(&events);
        let tab_audits = TabActionAuditLedger::rebuild(&events);
        let sessions = SessionStore::open(config.data_dir.join("sessions.json"))?;
        let secrets = default_secret_store(&config.data_dir)?;
        let is_real_home = dirs::home_dir()
            .map(|h| h == config.harness_home)
            .unwrap_or(false);
        let shell_env = ShellEnvLoader::for_home(config.harness_home.clone(), is_real_home).load();
        shell_env.register_secrets(&mut redactor);
        let mut registry = HarnessRegistry::new(
            config.provider_config.clone(),
            config.harness_home.clone(),
            config.discover_local_harnesses,
        );
        registry.set_shell_path(Some(shell_env.resolved_path()));

        // Preload stored secrets into redactor before any event append.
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

        let mut terminals = TerminalManager::open(config.data_dir.join("terminals.json"))?;
        let _ = terminals.reconcile()?;

        let threads = ThreadAndQueueStore::open(&config.data_dir)?;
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
        );
        let domain = ParityDomainStore::open(&config.data_dir)?;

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
            shell_env,
            is_real_home,
            registry,
            auth: AuthManager::new(),
            tab_audits,
            threads,
            projects,
            imports,
            settings,
            skills,
            domain,
            selections: HashMap::new(),
            clients: HashMap::new(),
            browser_waiters: HashMap::new(),
            auth_failures: HashMap::new(),
        };

        Ok((
            Arc::new(Mutex::new(state)),
            Arc::new(Mutex::new(terminals)),
        ))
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
        let created = data.get("created_at_ms").and_then(Value::as_i64).unwrap_or(0);
        let expires = data.get("expires_at_ms").and_then(Value::as_i64).unwrap_or(0);
        let now = now_ms();
        if created > now || expires <= now || expires <= created || expires - created > MAX_PAIRING_TTL_MS {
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
        Ok(ev)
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
            "broker_rss_bytes": current_rss_bytes(),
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
        let next = ShellEnvLoader::for_home(self.config.harness_home.clone(), self.is_real_home).load();
        next.register_secrets(&mut self.redactor);
        self.registry.set_shell_path(Some(next.resolved_path()));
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

fn current_rss_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } == 0 {
            return usage.ru_maxrss as u64;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            if let Some(pages) = statm.split_whitespace().nth(1).and_then(|s| s.parse::<u64>().ok()) {
                return pages * 4096;
            }
        }
    }
    0
}

pub async fn run_server(
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
    ready_file: Option<PathBuf>,
) -> Result<(), String> {
    let (bind_addr, host_id, url, data_dir, extension_id) = {
        let s = state.lock().await;
        let addr = format!("{}:{}", s.config.host, s.config.port);
        let url = format!("ws://{}:{}", s.config.host, s.config.port);
        (
            addr,
            s.host_id.clone(),
            url,
            s.config.data_dir.clone(),
            s.config.extension_id.clone(),
        )
    };
    let listener = TcpListener::bind(&bind_addr)
        .await
        .map_err(|e| format!("bind {bind_addr}: {e}"))?;
    let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
    let actual_url = format!("ws://{}:{}", local_addr.ip(), local_addr.port());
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
            "started_at_ms": now_ms(),
        }),
    );

    // Auto-import on startup if configured (local-only, secret-redacted).
    {
        let mut s = state.lock().await;
        if s.config.auto_import {
            let redactor = s.redactor.clone();
            let _ = s.imports.run_import(None, &redactor);
        }
    }

    if let Some(rf) = ready_file {
        let body = serde_json::to_string(&json!({
            "url": actual_url,
            "host_id": host_id,
            "pid": std::process::id(),
            "engine": "openbrowser-broker-rust",
        }))
        .map_err(|e| e.to_string())?;
        write_atomic_0600(&rf, &body)?;
    } else {
        let _ = url;
    }

    loop {
        tokio::select! {
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((stream, peer)) => {
                        let st = state.clone();
                        let tm = terminals.clone();
                        tokio::spawn(async move {
                            handle_connection(stream, peer, st, tm).await;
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

async fn handle_connection(
    stream: TcpStream,
    peer: SocketAddr,
    state: Arc<Mutex<BrokerState>>,
    terminals: Arc<Mutex<TerminalManager>>,
) {
    let (allowed_origins, allowed_hosts) = {
        let s = state.lock().await;
        (s.allowed_origins.clone(), s.allowed_hosts.clone())
    };
    let mut captured_origin = String::new();

    let ws_res = accept_hdr_async(stream, |req: &Request, response: Response| {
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
        let host_ok = allowed_hosts.contains(&host) || host.starts_with("127.0.0.1:") || host.starts_with("localhost:");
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

    let (mut ws_sink, mut ws_read) = ws_stream.split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
    let writer_task = tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            if ws_sink.send(msg).await.is_err() {
                break;
            }
        }
    });

    // First message authentication (EX02): must be `pair` or `resume` within 15 seconds.
    let first_msg = match tokio::time::timeout(std::time::Duration::from_secs(15), ws_read.next()).await {
        Ok(Some(Ok(Message::Text(text)))) => text.to_string(),
        _ => {
            writer_task.abort();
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
            writer_task.abort();
            return;
        }
    };
    let req_id = first.get("id").and_then(Value::as_str);
    let first_type = first.get("type").and_then(Value::as_str).unwrap_or("");
    if first.get("v").and_then(Value::as_u64) != Some(PROTOCOL_VERSION as u64) {
        let err = error_response(first_type, req_id, "protocol version mismatch", "invalid_request", None);
        let _ = tx.send(Message::Text(canonical_json(&err).into()));
        let _ = tx.send(Message::Close(Some(CloseFrame {
            code: CloseCode::Library(4400),
            reason: "protocol version mismatch".into(),
        })));
        writer_task.abort();
        return;
    }

    let payload = first.get("payload").cloned().unwrap_or_else(|| json!({}));
    let client_id = match first_type {
        "pair" => {
            let mut s = state.lock().await;
            s.refresh_pairing_renewal();
            if now_ms() > s.pairing_expires_at_ms {
                let _ = tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4403),
                    reason: "pairing code expired".into(),
                })));
                writer_task.abort();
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
                writer_task.abort();
                return;
            }
            let cid = new_id();
            let host_id = s.host_id.clone();
            let Ok(resume_token) = s.sessions.create(&cid, &host_id) else {
                writer_task.abort();
                return;
            };
            s.redactor.add_secret(&resume_token);
            s.clients.insert(
                cid.clone(),
                ClientHandle {
                    tx: tx.clone(),
                    origin: captured_origin.clone(),
                },
            );
            let resp = ok_response(
                "pair",
                req_id,
                json!({
                    "client_id": cid,
                    "resume_token": resume_token,
                    "host_id": host_id,
                    "protocol": PROTOCOL_VERSION,
                }),
            );
            let _ = tx.send(Message::Text(canonical_json(&resp).into()));
            cid
        }
        "resume" => {
            let cid = payload.get("client_id").and_then(Value::as_str).unwrap_or("").to_string();
            let tok = payload.get("resume_token").and_then(Value::as_str).unwrap_or("");
            let since = payload.get("since").and_then(Value::as_u64).unwrap_or(0);
            let mut s = state.lock().await;
            if cid.is_empty() {
                let _ = tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4403),
                    reason: "resume denied".into(),
                })));
                writer_task.abort();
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
                    writer_task.abort();
                    return;
                }
            };
            if since > s.events.sequence {
                let err = error_response("resume", req_id, "since is outside the broker event log", "invalid_request", None);
                let _ = tx.send(Message::Text(canonical_json(&err).into()));
                let _ = tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4400),
                    reason: "invalid resume cursor".into(),
                })));
                writer_task.abort();
                return;
            }
            s.redactor.add_secret(tok);
            s.redactor.add_secret(&rotated);
            if let Some(old) = s.clients.insert(
                cid.clone(),
                ClientHandle {
                    tx: tx.clone(),
                    origin: captured_origin.clone(),
                },
            ) {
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
            writer_task.abort();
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
        let msg_type = msg.get("type").and_then(Value::as_str).unwrap_or("").to_string();
        let req_id = msg.get("id").and_then(Value::as_str).map(str::to_string);
        if msg.get("v").and_then(Value::as_u64) != Some(PROTOCOL_VERSION as u64) {
            let err = error_response(&msg_type, req_id.as_deref(), "protocol version mismatch", "invalid_request", None);
            let _ = tx.send(Message::Text(canonical_json(&err).into()));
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

        let st = state.clone();
        let tm = terminals.clone();
        let tx_c = tx.clone();
        let cid_c = client_id.clone();
        let orig_c = captured_origin.clone();
        tokio::spawn(async move {
            let result = dispatch_rpc(st.clone(), tm, &cid_c, &orig_c, &msg_type, msg.get("payload").cloned().unwrap_or_else(|| json!({}))).await;
            let outgoing = match result {
                Ok(payload) => {
                    let s = st.lock().await;
                    let safe = if matches!(msg_type.as_str(), "events.since" | "audit.list" | "outbox.list") {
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
            let encoded = canonical_json(&outgoing);
            if encoded.len() > MAX_MESSAGE_BYTES {
                let err = error_response(
                    &msg_type,
                    req_id.as_deref(),
                    "response exceeds the 1 MiB budget; narrow the request",
                    "invalid_request",
                    None,
                );
                let _ = tx_c.send(Message::Text(canonical_json(&err).into()));
            } else {
                let _ = tx_c.send(Message::Text(encoded.into()));
            }
        });
    }

    let mut s = state.lock().await;
    s.clients.remove(&client_id);
    s.selections.remove(&client_id);
    writer_task.abort();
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
    if err.starts_with("permission_denied:") {
        ("permission_denied".into(), err)
    } else {
        ("invalid_request".into(), err)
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
    match msg_type {
        "ping" => Ok(json!({"pong": true, "ts": now_ms(), "engine": "openbrowser-broker-rust"})),

        "capabilities.get" => {
            let s = state.lock().await;
            Ok(s.capabilities_payload())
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
            let switched = atomic_switch_harness(
                &harnesses,
                &providers,
                prev.as_ref(),
                target,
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
                    "model_id": sel.model_id,
                    "effort_id": sel.effort_id,
                    "permission_mode": sel.permission_mode,
                    "provider_id": sel.provider_id,
                    "stale_fields_cleared": switched.stale_fields_cleared,
                }),
            );
            Ok(json!({
                "selection": sel,
                "stale_fields_cleared": switched.stale_fields_cleared,
                "provider": switched.provider,
            }))
        }

        // --- Auth (EX03 / EX04) ---
        "auth.status" => {
            let s = state.lock().await;
            let provider = payload["provider"].as_str().unwrap_or("");
            Ok(json!({
                "oauth": s.auth.oauth_status(provider, s.secrets.as_ref()),
                "api_key": s.auth.api_key_status(provider, s.secrets.as_ref(), Some(&s.shell_env)),
            }))
        }
        "auth.api_key.validate" => {
            let provider = payload["provider"].as_str().unwrap_or("").to_string();
            let api_key = payload["api_key"].as_str().unwrap_or("").to_string();
            let mut s = state.lock().await;
            let caps = s.capabilities_payload();
            let desc = caps["providers"]
                .get(&provider)
                .cloned()
                .ok_or_else(|| ("invalid_request".into(), "unknown provider".into()))?;
            let _ = s.emit_event("auth.api_key.validation_requested", json!({"provider": provider}));
            let mut redactor = s.redactor.clone();
            let res = s
                .auth
                .api_key_validate(&provider, &api_key, &desc, s.secrets.as_ref(), &mut redactor)
                .await
                .map_err(map_err)?;
            s.redactor = redactor;
            let _ = s.emit_event(
                "auth.api_key.validated",
                json!({"provider": provider, "valid": res["valid"], "stored": res.get("stored").and_then(Value::as_bool).unwrap_or(false)}),
            );
            Ok(res)
        }
        "auth.api_key.clear" => {
            let mut s = state.lock().await;
            let provider = payload["provider"].as_str().unwrap_or("");
            let _ = s.emit_event("auth.api_key.clear_requested", json!({"provider": provider}));
            Ok(s.auth.api_key_clear(provider, s.secrets.as_ref()))
        }
        "auth.oauth.start" => {
            let mut s = state.lock().await;
            let provider = payload["provider"].as_str().unwrap_or("").to_string();
            let caps = s.capabilities_payload();
            let desc = caps["providers"]
                .get(&provider)
                .cloned()
                .ok_or_else(|| ("invalid_request".into(), "unknown provider".into()))?;
            s.auth.oauth_start(&provider, &desc).map_err(map_err)
        }
        "auth.oauth.complete" => {
            let provider = payload["provider"].as_str().unwrap_or("").to_string();
            let callback_url = payload["callback_url"].as_str().unwrap_or("").to_string();
            let mut s = state.lock().await;
            let caps = s.capabilities_payload();
            let desc = caps["providers"]
                .get(&provider)
                .cloned()
                .ok_or_else(|| ("invalid_request".into(), "unknown provider".into()))?;
            let _ = s.emit_event("auth.oauth.complete_requested", json!({"provider": provider}));
            let res = {
                let BrokerState { auth, secrets, redactor, .. } = &mut *s;
                auth.oauth_complete(&provider, &callback_url, &desc, secrets.as_ref(), redactor)
                    .await
                    .map_err(map_err)?
            };
            Ok(res)
        }
        "auth.oauth.refresh" => {
            let provider = payload["provider"].as_str().unwrap_or("").to_string();
            let mut s = state.lock().await;
            let caps = s.capabilities_payload();
            let desc = caps["providers"]
                .get(&provider)
                .cloned()
                .ok_or_else(|| ("invalid_request".into(), "unknown provider".into()))?;
            let _ = s.emit_event("auth.oauth.refresh_requested", json!({"provider": provider}));
            let res = {
                let BrokerState { auth, secrets, redactor, .. } = &mut *s;
                auth.oauth_refresh(&provider, &desc, secrets.as_ref(), redactor)
                    .await
                    .map_err(map_err)?
            };
            Ok(res)
        }
        "auth.oauth.revoke" => {
            let provider = payload["provider"].as_str().unwrap_or("").to_string();
            let mut s = state.lock().await;
            let caps = s.capabilities_payload();
            let desc = caps["providers"]
                .get(&provider)
                .cloned()
                .ok_or_else(|| ("invalid_request".into(), "unknown provider".into()))?;
            let _ = s.emit_event("auth.oauth.revoke_requested", json!({"provider": provider}));
            s.auth
                .oauth_revoke(&provider, &desc, s.secrets.as_ref())
                .await
                .map_err(map_err)
        }

        // --- Terminal & Approvals (EX09 / EX10 / EX18) ---
        "terminal.request" => {
            let argv: Vec<String> = payload
                .get("argv")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_str).map(str::to_string).collect())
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
                .map(|arr| arr.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_else(|| SAFE_RUN_ENV_KEYS.iter().map(|s| (*s).to_string()).collect());
            let permission_mode = {
                let s = state.lock().await;
                payload
                    .get("permission_mode")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| s.selections.get(client_id).map(|sel| sel.permission_mode.clone()))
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
                tm.request_command(argv, cwd, env_keys, permission_mode, provenance, timeout, thread_id)
                    .map_err(map_err)?
            };
            let mut s = state.lock().await;
            let _ = s.emit_event("approval.requested", serde_json::to_value(&req).unwrap());
            Ok(json!({"request": req}))
        }
        "approval.decide" => {
            let request_id = payload["request_id"].as_str().unwrap_or("");
            let decision = payload["decision"].as_str().unwrap_or("");
            let hash = payload.get("command_hash").and_then(Value::as_str);
            let req = {
                let mut tm = terminals.lock().await;
                tm.decide_approval(request_id, decision, hash).map_err(map_err)?
            };
            let mut s = state.lock().await;
            let _ = s.emit_event("approval.decided", serde_json::to_value(&req).unwrap());
            Ok(json!({"request": req}))
        }
        "terminal.start" => {
            let request_id = payload["request_id"].as_str().unwrap_or("");
            let hash = payload.get("command_hash").and_then(Value::as_str);
            let approved = {
                let mut tm = terminals.lock().await;
                tm.consume_approved(request_id, hash).map_err(map_err)?
            };
            let (redactor, shell_env) = {
                let s = state.lock().await;
                (s.redactor.clone(), s.shell_env.clone())
            };
            let st_chunk = state.clone();
            let st_exit = state.clone();
            let on_chunk = Arc::new(move |terminal_id: String, chunk: String| {
                let st_c = st_chunk.clone();
                tokio::spawn(async move {
                    let mut s = st_c.lock().await;
                    let _ = s.emit_event("terminal.output", json!({"terminal_id": terminal_id, "chunk": chunk}));
                });
            });
            let on_exit = Arc::new(move |rec: crate::terminal::TerminalRecord| {
                let st_e = st_exit.clone();
                tokio::spawn(async move {
                    let mut s = st_e.lock().await;
                    let _ = s.emit_event("terminal.exited", serde_json::to_value(&rec).unwrap());
                });
            });
            let rec = TerminalManager::spawn_terminal(
                terminals,
                approved,
                redactor,
                Some(shell_env),
                None,
                on_chunk,
                on_exit,
            )
                .await
                .map_err(map_err)?;
            let mut s = state.lock().await;
            let _ = s.emit_event("terminal.started", serde_json::to_value(&rec).unwrap());
            Ok(json!({"terminal": rec}))
        }
        "terminal.stop" => {
            let terminal_id = payload["terminal_id"].as_str().unwrap_or("");
            let rec = {
                let mut tm = terminals.lock().await;
                tm.stop_terminal(terminal_id).map_err(map_err)?
            };
            let mut s = state.lock().await;
            let _ = s.emit_event("terminal.stopped", serde_json::to_value(&rec).unwrap());
            Ok(json!({"terminal": rec}))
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
            let (row, duplicate) = s
                .tab_audits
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
            Ok(json!({"record": row, "duplicate": duplicate}))
        }
        "browser.tabs.list" => request_browser_rpc(state, client_id, "tabs.list", json!({})).await,
        "browser.tab.focus" => request_browser_rpc(state, client_id, "tab.focus", payload).await,
        "browser.tab.read" => request_browser_rpc(state, client_id, "tab.read", payload).await,
        "browser.tab.screenshot" => request_browser_rpc(state, client_id, "tab.screenshot", payload).await,

        // --- Events / Audit / Outbox / Receipt ---
        "events.since" => {
            let s = state.lock().await;
            let since = payload.get("since").and_then(Value::as_u64).unwrap_or(0);
            let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(500) as usize;
            let (events, next_since, has_more) = s.events.page(since, limit.clamp(1, 500), EVENT_PAGE_BYTES);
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
            let (events, next_since, next_before_seq, has_more) = s.events.audit_slice(before, limit);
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
            let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(200).clamp(1, 500) as usize;
            let offset = payload.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
            let end = (offset + limit).min(effects.len());
            let page = if offset < effects.len() { effects[offset..end].to_vec() } else { vec![] };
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
                "state_machine_version": "EX01-EX38",
                "event_sequence": s.events.sequence,
                "chain_hash": s.events.chain_hash,
                "outbox_sha256": s.outbox.sha256(),
                "domain_sha256": s.domain.canonical_summary_sha(),
                "generated_at_ms": now_ms(),
            }))
        }

        // --- Threads, Drafts, Queue & Steer (EX29) ---
        "thread.create" => {
            let mut s = state.lock().await;
            let rec = s.threads.create(&payload).map_err(map_err)?;
            let _ = s.emit_event("thread.created", serde_json::to_value(&rec).unwrap());
            Ok(json!({"thread": rec}))
        }
        "thread.list" => {
            let s = state.lock().await;
            Ok(json!({"threads": s.threads.list_rows()}))
        }
        "thread.get" => {
            let s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let rec = s
                .threads
                .threads
                .get(tid)
                .ok_or_else(|| ("invalid_request".into(), "unknown thread".into()))?;
            let queue = s.threads.queues.get(tid);
            Ok(json!({"thread": rec, "queue": queue}))
        }
        "thread.update" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let rec = s.threads.update(tid, &payload).map_err(map_err)?;
            let _ = s.emit_event("thread.updated", serde_json::to_value(&rec).unwrap());
            Ok(json!({"thread": rec}))
        }
        "thread.message" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let role = payload.get("role").and_then(Value::as_str).unwrap_or("user");
            let kind = payload.get("kind").and_then(Value::as_str).unwrap_or("chat");
            let content = payload.get("content").and_then(Value::as_str).unwrap_or("");
            let meta = payload.get("metadata").cloned().unwrap_or_else(|| json!({}));
            let redactor = s.redactor.clone();
            let msg = s
                .threads
                .append_message(tid, role, kind, content, meta, &redactor)
                .map_err(map_err)?;
            let _ = s.emit_event("thread.message_appended", json!({"thread_id": tid, "message": msg}));
            Ok(json!({"message": msg}))
        }
        "thread.search" => {
            let s = state.lock().await;
            let q = payload.get("query").and_then(Value::as_str).unwrap_or("");
            Ok(json!({"threads": s.threads.search(q)}))
        }
        "thread.draft.save" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let draft = ThreadDraft {
                thread_id: tid.to_string(),
                content: payload["content"].as_str().unwrap_or("").to_string(),
                harness_id: payload.get("harness_id").and_then(Value::as_str).map(str::to_string),
                model_id: payload.get("model_id").and_then(Value::as_str).map(str::to_string),
                effort_id: payload.get("effort_id").and_then(Value::as_str).map(str::to_string),
                permission_mode: payload.get("permission_mode").and_then(Value::as_str).map(str::to_string),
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
            let _ = s.emit_event("thread.draft.discarded", json!({"thread_id": tid, "discarded": discarded}));
            Ok(json!({"discarded": discarded}))
        }
        "thread.queue.add" => {
            let mut s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("").to_string();
            if !s.threads.threads.contains_key(&tid) {
                return Err(("invalid_request".into(), "unknown thread".into()));
            }
            let prompt = payload["prompt"].as_str().unwrap_or("").to_string();
            let perm = payload
                .get("permission_mode")
                .and_then(Value::as_str)
                .unwrap_or("supervised")
                .to_string();
            let q = s
                .threads
                .queues
                .entry(tid.clone())
                .or_insert_with(|| openbrowser_broker_core::queue::ThreadQueueState::new(&tid));
            let item = q.enqueue(new_id(), prompt, perm, now_ms()).map_err(map_err)?;
            s.threads.save().map_err(map_err)?;
            let _ = s.emit_event("thread.queued", serde_json::to_value(&item).unwrap());
            Ok(json!({"queued": item}))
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
            s.threads.save().map_err(map_err)?;
            let _ = s.emit_event("thread.queue.cancelled", serde_json::to_value(&removed).unwrap());
            Ok(json!({"cancelled": removed}))
        }
        "thread.queue.list" => {
            let s = state.lock().await;
            let tid = payload["thread_id"].as_str().unwrap_or("");
            let q = s.threads.queues.get(tid);
            Ok(json!({"queue": q}))
        }

        // --- Agent Runs (EX08 / EX26) ---
        "run.start" => {
            let tid = payload["thread_id"].as_str().unwrap_or("").to_string();
            let prompt = payload["prompt"].as_str().unwrap_or("").to_string();
            let (argv, display_argv, run_id, sel, cwd) = {
                let mut s = state.lock().await;
                if !s.threads.threads.contains_key(&tid) {
                    return Err(("invalid_request".into(), "unknown thread".into()));
                }
                if let Some(q) = s.threads.queues.get(&tid) {
                    if q.active_run_id.is_some() {
                        return Err(("invalid_request".into(), "thread already has an active run".into()));
                    }
                }
                let harness_id = payload
                    .get("harness_id")
                    .and_then(Value::as_str)
                    .or_else(|| s.selections.get(client_id).map(|x| x.harness_id.as_str()))
                    .unwrap_or("codex")
                    .to_string();
                let (harnesses, providers) = s.registry.capabilities_parts();
                let switched = atomic_switch_harness(
                    &harnesses,
                    &providers,
                    s.selections.get(client_id),
                    &harness_id,
                    payload.get("model_id").and_then(Value::as_str),
                    payload.get("effort_id").and_then(Value::as_str),
                    payload.get("permission_mode").and_then(Value::as_str),
                    None,
                )
                .map_err(map_err)?;
                let sel = switched.selection;
                let (argv, display_argv) = s
                    .registry
                    .build_run_argv(
                        &sel.harness_id,
                        &sel.model_id,
                        &sel.effort_id,
                        &sel.permission_mode,
                        &prompt,
                    )
                    .map_err(map_err)?;
                let run_id = new_id();
                let cwd = payload
                    .get("cwd")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| s.projects.default_root.to_string_lossy().into_owned());
                let q = s
                    .threads
                    .queues
                    .entry(tid.clone())
                    .or_insert_with(|| openbrowser_broker_core::queue::ThreadQueueState::new(&tid));
                q.active_run_id = Some(run_id.clone());
                q.active_permission_mode = Some(sel.permission_mode.clone());
                q.state = "running".into();
                s.threads.save().map_err(map_err)?;
                let run_rec = json!({
                    "run_id": run_id,
                    "thread_id": tid,
                    "harness_id": sel.harness_id,
                    "model_id": sel.model_id,
                    "effort_id": sel.effort_id,
                    "permission_mode": sel.permission_mode,
                    "display_argv": display_argv,
                    "status": "running",
                    "started_at_ms": now_ms(),
                });
                s.domain.runs.insert(run_id.clone(), run_rec.clone());
                let _ = s.domain.save_runs();
                let _ = s.emit_event("run.started", run_rec);
                (argv, display_argv, run_id, sel, cwd)
            };

            let req = {
                let mut tm = terminals.lock().await;
                let mut r = tm
                    .request_command(
                        argv,
                        cwd,
                        SAFE_RUN_ENV_KEYS.iter().map(|k| (*k).to_string()).collect(),
                        sel.permission_mode.clone(),
                        json!({"kind": "agent-run", "run_id": run_id}),
                        900.0,
                        Some(tid.clone()),
                    )
                    .map_err(map_err)?;
                r.display_argv = display_argv;
                r.status = "consumed".into();
                r
            };
            let (redactor, shell_env) = {
                let s = state.lock().await;
                (s.redactor.clone(), s.shell_env.clone())
            };
            let extra_env = shell_env.user_vars.clone();
            let rid_c = run_id.clone();
            let tid_c = tid.clone();
            let st_c = state.clone();
            let on_chunk = Arc::new(move |_t: String, chunk: String| {
                let st2 = st_c.clone();
                let r2 = rid_c.clone();
                let t2 = tid_c.clone();
                tokio::spawn(async move {
                    let mut s = st2.lock().await;
                    let _ = s.emit_event("run.delta", json!({"run_id": r2, "thread_id": t2, "chunk": chunk}));
                });
            });
            let rid_e = run_id.clone();
            let tid_e = tid.clone();
            let st_e = state.clone();
            let on_exit = Arc::new(move |rec: crate::terminal::TerminalRecord| {
                let st2 = st_e.clone();
                let r2 = rid_e.clone();
                let t2 = tid_e.clone();
                tokio::spawn(async move {
                    let mut s = st2.lock().await;
                    if let Some(q) = s.threads.queues.get_mut(&t2) {
                        let _ = q.complete_active();
                    }
                    let _ = s.threads.save();
                    let status = if rec.exit_code == Some(0) { "completed" } else { "failed" };
                    let final_rec = json!({
                        "run_id": r2,
                        "thread_id": t2,
                        "status": status,
                        "exit_code": rec.exit_code,
                        "finished_at_ms": now_ms(),
                        "receipt": {"terminal_id": rec.terminal_id, "process_tree_gone": rec.process_tree_gone},
                    });
                    s.domain.runs.insert(r2.clone(), final_rec.clone());
                    let _ = s.domain.save_runs();
                    let _ = s.emit_event("run.completed", final_rec);
                });
            });
            let term = TerminalManager::spawn_terminal(
                terminals,
                req,
                redactor,
                Some(shell_env),
                Some(extra_env),
                on_chunk,
                on_exit,
            )
                .await
                .map_err(map_err)?;
            Ok(json!({"run_id": run_id, "terminal_id": term.terminal_id, "status": "running"}))
        }
        "run.stop" => {
            let run_id = payload["run_id"].as_str().unwrap_or("");
            let mut s = state.lock().await;
            let (tid_opt, cloned) = if let Some(rec) = s.domain.runs.get_mut(run_id) {
                let tid = rec.get("thread_id").and_then(Value::as_str).map(str::to_string);
                if let Some(obj) = rec.as_object_mut() {
                    obj.insert("status".into(), json!("stopped"));
                    obj.insert("finished_at_ms".into(), json!(now_ms()));
                }
                (tid, Some(rec.clone()))
            } else {
                (None, None)
            };
            if let Some(cloned) = cloned {
                if let Some(tid) = tid_opt {
                    if let Some(q) = s.threads.queues.get_mut(&tid) {
                        q.stop_active();
                    }
                }
                let _ = s.threads.save();
                let _ = s.domain.save_runs();
                let _ = s.emit_event("run.stopped", cloned.clone());
                Ok(json!({"run": cloned}))
            } else {
                Err(("invalid_request".into(), "unknown run_id".into()))
            }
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
            let s = state.lock().await;
            Ok(json!({"runs": s.domain.runs.values().cloned().collect::<Vec<_>>()}))
        }

        // --- Projects, Environment, Source Sheet, Worktrees, Git Writes, Checks, Ports, Editor, Notes, Snapshots ---
        "project.list" => {
            let s = state.lock().await;
            Ok(json!({"projects": s.projects.projects.values().cloned().collect::<Vec<_>>()}))
        }
        "project.environment" => {
            let s = state.lock().await;
            let host = s.host_payload()["name"].as_str().unwrap_or("localhost").to_string();
            s.projects
                .project_environment(payload.get("project_id").and_then(Value::as_str), &host)
                .map_err(map_err)
        }
        "project.open_editor" => {
            let mut s = state.lock().await;
            let editor = payload.get("editor").and_then(Value::as_str).unwrap_or("");
            let res = s
                .projects
                .open_editor(payload.get("project_id").and_then(Value::as_str), editor)
                .map_err(map_err)?;
            let _ = s.emit_event("editor.opened", res.clone());
            Ok(res)
        }
        "project.add_source.preview" => {
            let mut s = state.lock().await;
            let res = s.projects.add_source_preview(&payload).map_err(map_err)?;
            let _ = s.emit_event("project.source.previewed", res.clone());
            Ok(res)
        }
        "project.add_source.commit" => {
            let mut s = state.lock().await;
            let rec = s.projects.add_source_commit(&payload).map_err(map_err)?;
            let _ = s.emit_event("project.source.added", serde_json::to_value(&rec).unwrap());
            Ok(json!({"project": rec}))
        }
        "project.files" => {
            let s = state.lock().await;
            let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(500) as usize;
            let files = s
                .projects
                .list_files(payload.get("project_id").and_then(Value::as_str), limit)
                .map_err(map_err)?;
            Ok(json!({"files": files}))
        }
        "project.read" => {
            let s = state.lock().await;
            s.projects
                .read_file(
                    payload.get("project_id").and_then(Value::as_str),
                    payload["path"].as_str().unwrap_or(""),
                )
                .map_err(map_err)
        }
        "project.write" => {
            let mut s = state.lock().await;
            let res = s
                .projects
                .write_file(
                    payload.get("project_id").and_then(Value::as_str),
                    payload["path"].as_str().unwrap_or(""),
                    payload["content"].as_str().unwrap_or(""),
                    payload["base_sha256"].as_str().unwrap_or(""),
                    payload.get("approved").and_then(Value::as_bool).unwrap_or(false),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("editor.file_saved", res.clone());
            Ok(res)
        }
        "project.diff" => {
            let s = state.lock().await;
            s.projects
                .diff(payload.get("project_id").and_then(Value::as_str))
                .map_err(map_err)
        }
        "project.pull_request" | "git.pr.checks" => {
            let s = state.lock().await;
            Ok(json!({"checks": [], "links": s.projects.links_cache}))
        }
        "worktree.create" => {
            let mut s = state.lock().await;
            let rec = s
                .projects
                .create_worktree(
                    payload.get("project_id").and_then(Value::as_str),
                    payload["name"].as_str().unwrap_or(""),
                    payload.get("branch").and_then(Value::as_str),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("worktree.created", serde_json::to_value(&rec).unwrap());
            Ok(json!({"worktree": rec}))
        }
        "git.status" => {
            let s = state.lock().await;
            s.projects
                .git_status(payload.get("project_id").and_then(Value::as_str))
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
            let active_terminal = {
                let s = state.lock().await;
                let wt_path = s
                    .projects
                    .projects
                    .values()
                    .flat_map(|p| p.worktrees.iter())
                    .find(|w| w.id == wt_id)
                    .map(|w| PathBuf::from(&w.path));
                if let Some(p) = wt_path {
                    terminals.lock().await.has_active_in_path(&p)
                } else {
                    false
                }
            };
            let paths: Vec<String> = payload
                .get("paths")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_default();
            let mut s = state.lock().await;
            let res = s
                .projects
                .execute_git_write(
                    wt_id,
                    action,
                    payload.get("approved").and_then(Value::as_bool).unwrap_or(false),
                    payload.get("force").and_then(Value::as_bool).unwrap_or(false),
                    active_terminal,
                    paths,
                    payload.get("message").and_then(Value::as_str),
                    payload.get("title").and_then(Value::as_str),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("git.action_completed", res.clone());
            Ok(res)
        }
        "links.list" | "issues.list" | "workflow_runs.list" | "checks.list" => {
            let s = state.lock().await;
            Ok(json!({
                "kind": msg_type,
                "cache": s.projects.links_cache,
            }))
        }
        "ports.list" => {
            let s = state.lock().await;
            Ok(s.projects.list_local_ports())
        }
        "notes.list" => {
            let s = state.lock().await;
            Ok(json!({"notes": s.projects.list_notes()}))
        }
        "notes.save" => {
            let mut s = state.lock().await;
            let rec = s
                .projects
                .save_note(
                    payload.get("note_id").and_then(Value::as_str).map(str::to_string),
                    payload.get("project_id").and_then(Value::as_str).map(str::to_string),
                    payload["title"].as_str().unwrap_or("Untitled note").to_string(),
                    payload["body"].as_str().unwrap_or("").to_string(),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("notes.saved", json!({"note_id": rec.note_id, "sha256": rec.sha256}));
            Ok(json!({"note": rec}))
        }
        "snapshots.create" => {
            let mut s = state.lock().await;
            let snap = s
                .projects
                .create_snapshot(
                    payload.get("project_id").and_then(Value::as_str),
                    payload.get("label").and_then(Value::as_str).unwrap_or("Snapshot"),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("snapshot.created", json!({"snapshot_id": snap.snapshot_id, "digest_sha256": snap.digest_sha256}));
            Ok(json!({"snapshot": snap}))
        }
        "snapshots.list" => {
            let s = state.lock().await;
            Ok(json!({"snapshots": s.projects.list_snapshots()}))
        }
        "snapshots.restore" => {
            let mut s = state.lock().await;
            let snapshot_id = payload["snapshot_id"].as_str().unwrap_or("");
            let approved = payload.get("approved").and_then(Value::as_bool).unwrap_or(false);
            if !approved {
                return Err(map_err(
                    "save_without_approval: restoring a snapshot requires write approval".into(),
                ));
            }
            if let Some(snap) = s.projects.snapshots.get(snapshot_id).cloned() {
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
            let res = s
                .projects
                .restore_snapshot(snapshot_id, approved)
                .map_err(map_err)?;
            let _ = s.emit_event("snapshot.restored", res.clone());
            Ok(res)
        }

        // --- Artifacts (EX34), Plugins (EX35), Boards (EX36), Session Vault ---
        "artifacts.list" => {
            let s = state.lock().await;
            Ok(json!({"artifacts": s.domain.artifacts.values().cloned().collect::<Vec<_>>()}))
        }
        "artifacts.ingest" => {
            let mut s = state.lock().await;
            let redactor = s.redactor.clone();
            let rec = s
                .domain
                .ingest_artifact(
                    payload["name"].as_str().unwrap_or("artifact.txt"),
                    payload.get("mime_type").and_then(Value::as_str).unwrap_or("text/plain"),
                    payload.get("source_kind").and_then(Value::as_str).unwrap_or("run"),
                    payload.get("source_id").and_then(Value::as_str).unwrap_or("local"),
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
        "plugins.list" => {
            let s = state.lock().await;
            Ok(json!({"plugins": s.domain.plugins.values().cloned().collect::<Vec<_>>()}))
        }
        "plugins.install" => {
            let manifest: PluginManifest = serde_json::from_value(payload)
                .map_err(|e| ("invalid_request".into(), format!("invalid plugin manifest: {e}")))?;
            let mut s = state.lock().await;
            let installed = s.domain.install_plugin(manifest).map_err(map_err)?;
            let _ = s.emit_event("plugin.installed", serde_json::to_value(&installed).unwrap());
            Ok(json!({"plugin": installed}))
        }
        "plugins.enable" => {
            let mut s = state.lock().await;
            let p = s
                .domain
                .enable_plugin(
                    payload["plugin_id"].as_str().unwrap_or(""),
                    payload["verified_sha256"].as_str().unwrap_or(""),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("plugin.enabled", serde_json::to_value(&p).unwrap());
            Ok(json!({"plugin": p}))
        }
        "plugins.disable" => {
            let mut s = state.lock().await;
            let p = s
                .domain
                .disable_plugin(payload["plugin_id"].as_str().unwrap_or(""))
                .map_err(map_err)?;
            let _ = s.emit_event("plugin.disabled", serde_json::to_value(&p).unwrap());
            Ok(json!({"plugin": p}))
        }
        "plugins.remove" => {
            let mut s = state.lock().await;
            let removed = s
                .domain
                .remove_plugin(payload["plugin_id"].as_str().unwrap_or(""))
                .map_err(map_err)?;
            Ok(json!({"removed": removed}))
        }
        "boards.get" => {
            let s = state.lock().await;
            let ws = payload.get("workspace_id").and_then(Value::as_str).unwrap_or("default");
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
                .map_err(|e| ("invalid_request".into(), format!("invalid board layout: {e}")))?;
            let mut s = state.lock().await;
            let next = s.domain.set_board_layout(&ws, move_cmd, direct).map_err(map_err)?;
            let _ = s.emit_event("board.updated", serde_json::to_value(&next).unwrap());
            Ok(json!({"board": next}))
        }
        "agent_sessions.list" => {
            let s = state.lock().await;
            Ok(json!({
                "threads": s.threads.list_rows(),
                "imported_sessions": s.imports.state.sessions,
                "runs": s.domain.runs.values().cloned().collect::<Vec<_>>(),
            }))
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
                "usage": {
                    "measured_runs": s.domain.runs.len(),
                    "billing_api_status": "unavailable_no_provider_billing_api",
                },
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
            let preview = s.settings.mcp_diff(&payload, &s.redactor).map_err(map_err)?;
            let _ = s.emit_event("mcp.config.diffed", preview.clone());
            Ok(preview)
        }
        "mcp.apply" => {
            let mut s = state.lock().await;
            let res = s.settings.mcp_apply(&payload, &s.redactor).map_err(map_err)?;
            let _ = s.emit_event("mcp.config.applied", res.clone());
            Ok(res)
        }

        // --- Remote Hosts & Paired Devices (EX13) ---
        "remote.hosts.list" => {
            let s = state.lock().await;
            Ok(json!({
                "remote_opt_in": s.settings.preferences.remote_opt_in,
                "hosts": s.domain.remote_hosts.values().cloned().collect::<Vec<_>>(),
                "devices": s.domain.paired_devices.values().cloned().collect::<Vec<_>>(),
            }))
        }
        "remote.pair.start" => {
            let mut s = state.lock().await;
            let opt_in = s.settings.preferences.remote_opt_in;
            let rec = s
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
            let _ = s.emit_event("remote.pairing_started", serde_json::to_value(&rec).unwrap());
            Ok(json!({"host": rec}))
        }
        "remote.pair.complete" => {
            let mut s = state.lock().await;
            let dev = s
                .domain
                .remote_pair_complete(
                    payload["host_id"].as_str().unwrap_or(""),
                    payload.get("label").and_then(Value::as_str).unwrap_or("Browser client"),
                    client_id,
                    payload.get("consent").and_then(Value::as_bool).unwrap_or(false),
                )
                .map_err(map_err)?;
            let _ = s.emit_event("remote.device_paired", serde_json::to_value(&dev).unwrap());
            Ok(json!({"device": dev}))
        }
        "remote.host.connect" => {
            let mut s = state.lock().await;
            let opt_in = s.settings.preferences.remote_opt_in;
            let res = s
                .domain
                .remote_connect(
                    payload["host_id"].as_str().unwrap_or(""),
                    payload["device_id"].as_str().unwrap_or(""),
                    payload
                        .get("permission_mode")
                        .and_then(Value::as_str)
                        .unwrap_or("supervised"),
                    payload
                        .get("fallback_to_loopback")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    opt_in,
                )
                .map_err(map_err)?;
            let _ = s.emit_event("remote.host_connected", res.clone());
            Ok(res)
        }
        "remote.host.revoke" => {
            let mut s = state.lock().await;
            let id = payload
                .get("host_id")
                .or_else(|| payload.get("device_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let revoked = s.domain.remote_revoke_host_or_device(id).map_err(map_err)?;
            let _ = s.emit_event("remote.host_revoked", json!({"id": id, "revoked": revoked}));
            Ok(json!({"revoked": revoked}))
        }

        // --- Orchestrator & Parallel Workers (EX32 / EX38) ---
        "orchestrator.plan" => {
            let mut s = state.lock().await;
            let max_w = s.settings.preferences.max_parallel_workers as usize;
            let run = s
                .domain
                .plan_orchestrator(
                    payload["parent_thread_id"].as_str().unwrap_or("root").to_string(),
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
        "orchestrator.start" => {
            let mut s = state.lock().await;
            let oid = payload["orchestrator_id"].as_str().unwrap_or("").to_string();
            let workers_spec = payload
                .get("workers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut added = Vec::new();
            {
                let orch = s
                    .domain
                    .orchestrators
                    .get_mut(&oid)
                    .ok_or_else(|| ("invalid_request".into(), "unknown orchestrator_id".into()))?;
                for spec in workers_spec {
                    let w = orch
                        .add_worker(
                            spec.get("worker_id")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .unwrap_or_else(new_id),
                            spec.get("thread_id")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .unwrap_or_else(new_id),
                            spec.get("worktree_slug")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .unwrap_or_else(|| format!("worker-{}", &new_id()[..8])),
                            spec.get("harness_id")
                                .and_then(Value::as_str)
                                .unwrap_or("codex")
                                .to_string(),
                            spec.get("model_id")
                                .and_then(Value::as_str)
                                .unwrap_or("gpt-5.6-luna")
                                .to_string(),
                            spec.get("permission_mode")
                                .and_then(Value::as_str)
                                .unwrap_or("supervised"),
                            spec.get("summary")
                                .and_then(Value::as_str)
                                .unwrap_or("worker task")
                                .to_string(),
                            now_ms(),
                        )
                        .map_err(map_err)?;
                    added.push(w);
                }
            }
            s.domain.save_orchestrators().map_err(map_err)?;
            for w in &added {
                let _ = s.emit_event("worker.started", serde_json::to_value(w).unwrap());
            }
            let orch = s.domain.orchestrators.get(&oid).cloned();
            let _ = s.emit_event("orchestrator.started", json!({"orchestrator_id": oid, "workers": added.len()}));
            Ok(json!({"orchestrator": orch}))
        }
        "orchestrator.stop" => {
            let mut s = state.lock().await;
            let oid = payload["orchestrator_id"].as_str().unwrap_or("").to_string();
            let stopped = {
                let orch = s
                    .domain
                    .orchestrators
                    .get_mut(&oid)
                    .ok_or_else(|| ("invalid_request".into(), "unknown orchestrator_id".into()))?;
                orch.stop_parent(now_ms())
            };
            s.domain.save_orchestrators().map_err(map_err)?;
            let orch = s.domain.orchestrators.get(&oid).cloned();
            let _ = s.emit_event("orchestrator.stopped", json!({"orchestrator_id": oid, "stopped_workers": stopped}));
            Ok(json!({"orchestrator": orch, "stopped_workers": stopped}))
        }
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
        "worker.list" => {
            let s = state.lock().await;
            let workers: Vec<Value> = s
                .domain
                .orchestrators
                .values()
                .flat_map(|o| o.workers.iter().map(|w| serde_json::to_value(w).unwrap()))
                .collect();
            Ok(json!({"workers": workers}))
        }

        // --- Skills (EX12), Imports (EX23/24), Sessions, Automations, Connectors, Search ---
        "skills.inventory" => Ok(state.lock().await.skills.inventory()),
        "skills.install" => {
            let mut s = state.lock().await;
            let res = s.skills.install().map_err(map_err)?;
            let _ = s.emit_event("skills.installed", res.clone());
            Ok(res)
        }
        "imports.discover" => Ok(state.lock().await.imports.discover()),
        "imports.status" => Ok(state.lock().await.imports.status()),
        "imports.run" => {
            let harnesses: Option<Vec<String>> = payload
                .get("harnesses")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect());
            let mut s = state.lock().await;
            let redactor = s.redactor.clone();
            let res = s
                .imports
                .run_import(harnesses.as_deref(), &redactor)
                .map_err(map_err)?;
            let _ = s.emit_event("imports.completed", json!({"newly_imported": res["newly_imported"], "total": res["total_imported"]}));
            Ok(res)
        }
        "imports.sessions" => {
            let s = state.lock().await;
            Ok(json!({"sessions": s.imports.state.sessions}))
        }
        "imports.purge" => {
            let mut s = state.lock().await;
            let res = s
                .imports
                .purge(payload.get("harness_id").and_then(Value::as_str))
                .map_err(map_err)?;
            let _ = s.emit_event("imports.purged", res.clone());
            Ok(res)
        }
        "imports.auto.set" => {
            let mut s = state.lock().await;
            s.imports
                .set_auto(payload.get("enabled").and_then(Value::as_bool).unwrap_or(true))
                .map_err(map_err)
        }
        "imports.harness.set" => {
            let mut s = state.lock().await;
            s.imports
                .set_harness_enabled(
                    payload["harness_id"].as_str().unwrap_or(""),
                    payload.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                )
                .map_err(map_err)
        }
        "sessions.list" => {
            let s = state.lock().await;
            Ok(json!({"sessions": s.sessions.list_public()}))
        }
        "sessions.revoke" => {
            let mut s = state.lock().await;
            let target = payload["client_id"].as_str().unwrap_or("");
            let revoked = s.sessions.revoke(target).map_err(map_err)?;
            if let Some(handle) = s.clients.remove(target) {
                let _ = handle.tx.send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Library(4403),
                    reason: "session revoked".into(),
                })));
            }
            let _ = s.emit_event("session.revoked", json!({"client_id": target, "revoked": revoked}));
            Ok(json!({"revoked": revoked}))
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
                        items.iter().all(|item| {
                            item.as_str().map(|s| !s.is_empty()).unwrap_or(false)
                        })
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
            Ok(json!({"connectors": s.domain.connectors.values().cloned().collect::<Vec<_>>()}))
        }
        "connector.configure" => {
            let mut s = state.lock().await;
            let id = payload["id"].as_str().unwrap_or("").to_string();
            if id.is_empty() {
                return Err(("invalid_request".into(), "connector id required".into()));
            }
            let safe = s.redactor.redact_value(&payload);
            s.domain.connectors.insert(id, safe.clone());
            s.domain.save_connectors().map_err(map_err)?;
            Ok(json!({"connector": safe}))
        }
        "search.query" => {
            let s = state.lock().await;
            let q = payload.get("query").and_then(Value::as_str).unwrap_or("");
            Ok(json!({
                "threads": s.threads.search(q),
                "notes": s.projects.list_notes().into_iter().filter(|n| n.title.to_ascii_lowercase().contains(&q.to_ascii_lowercase()) || n.body.to_ascii_lowercase().contains(&q.to_ascii_lowercase())).collect::<Vec<_>>(),
            }))
        }
        _ => Err((
            "invalid_request".into(),
            format!("unsupported message type: {msg_type}"),
        )),
    }
}
