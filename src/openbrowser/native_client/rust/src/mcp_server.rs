//! Native MCP stdio server for the cold measured surface (M3).
//!
//! Lean-parity wire for the modern 2026-07-28 protocol with the five measured
//! tools. One lazy context owns the native service; the service is stopped by
//! close_context, stdin EOF, or the parent-death pipe.

use std::io::{BufRead, Write};
use std::os::fd::FromRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex as StdMutex;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::Mutex;

use crate::actions::{binary_sha256, marker_path, LaunchSpec};
use crate::canonical::canonical_sha256;

pub const MODERN_VERSION: &str = "2026-07-28";
const PROTOCOL_VERSION_META: &str = "io.modelcontextprotocol/protocolVersion";
const CLIENT_CAPABILITIES_META: &str = "io.modelcontextprotocol/clientCapabilities";
const SERVER_INFO_META: &str = "io.modelcontextprotocol/serverInfo";
const SERVER_NAME: &str = "openbrowser";
const CACHE_TTL_MS: u64 = 60_000;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const IDENTITY_TIMEOUT: Duration = Duration::from_secs(5);
const EXECUTE_TIMEOUT: Duration = Duration::from_secs(110);
const STATUS_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(8);
const RESPONSE_LIMIT: usize = 8 * 1024 * 1024;
const REQUEST_LINE_LIMIT: usize = 4 * 1024 * 1024;
const CODE_LIMIT: usize = 1024 * 1024;

pub fn catalog() -> Value {
    serde_json::from_str(include_str!("mcp_catalog.json")).expect("embedded catalog")
}

pub fn catalog_hash() -> String {
    canonical_sha256(&catalog())
}

pub fn is_known_tool(name: &str) -> bool {
    matches!(
        name,
        "create_context" | "execute_code" | "get_status" | "reset_browser" | "close_context"
    )
}

struct RpcError {
    code: i64,
    message: String,
}

impl RpcError {
    fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

struct Service {
    child: Child,
    _parent_guard: std::fs::File,
    socket: PathBuf,
}

struct Context {
    id: String,
    service: Option<Service>,
    closed: bool,
}

#[derive(Default)]
struct Shared {
    context: Option<Context>,
}

type SharedState = std::sync::Arc<Mutex<Shared>>;

struct Inflight {
    id: Value,
    handle: tokio::task::JoinHandle<()>,
}

pub async fn run() -> Result<(), String> {
    let spec_path = std::env::var_os("OPENBROWSER_NATIVE_SPEC")
        .map(PathBuf::from)
        .ok_or_else(|| "OPENBROWSER_NATIVE_SPEC is required for native MCP".to_string())?;
    let spec = LaunchSpec::load(&spec_path)?;
    if spec.surface.as_deref() != Some("mcp") {
        return Err("native MCP requires a surface=mcp spec".to_string());
    }
    let server_version = spec
        .server_version
        .clone()
        .unwrap_or_else(|| "unknown".to_string());
    let socket = std::env::var_os("OPENBROWSER_SOCKET")
        .map(PathBuf::from)
        .ok_or_else(|| "OPENBROWSER_SOCKET is required for native MCP".to_string())?;

    let (line_tx, mut line_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
    std::thread::Builder::new()
        .name("mcp-stdin".to_string())
        .spawn(move || {
            let stdin = std::io::stdin();
            let mut reader = stdin.lock();
            loop {
                let mut buffer = Vec::new();
                match reader.read_until(b'\n', &mut buffer) {
                    Ok(0) => break,
                    Ok(_) => {
                        if line_tx.send(buffer).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        })
        .map_err(|error| format!("stdin thread: {error}"))?;

    let state: SharedState = std::sync::Arc::new(Mutex::new(Shared::default()));
    let tool_lock = std::sync::Arc::new(Mutex::new(()));
    let (reply_tx, mut reply_rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    let mut inflight: Vec<Inflight> = Vec::new();
    let mut era: Option<&'static str> = None;

    loop {
        tokio::select! {
            line = line_rx.recv() => {
                let Some(line) = line else { break };
                if line.len() > REQUEST_LINE_LIMIT {
                    write_message(&error_response(Value::Null, -32700, "Parse error"));
                    continue;
                }
                let text = String::from_utf8_lossy(&line).to_string();
                let message: Value = match serde_json::from_str(text.trim()) {
                    Ok(message) => message,
                    Err(_) => {
                        write_message(&error_response(Value::Null, -32700, "Parse error"));
                        continue;
                    }
                };
                if message.get("jsonrpc").and_then(|item| item.as_str()) != Some("2.0") {
                    write_message(&error_response(
                        message.get("id").cloned().unwrap_or(Value::Null),
                        -32600,
                        "Invalid Request",
                    ));
                    continue;
                }
                let method = message.get("method").and_then(|item| item.as_str());
                let Some(method) = method else {
                    if message.get("id").is_some() {
                        write_message(&error_response(
                            message.get("id").cloned().unwrap_or(Value::Null),
                            -32600,
                            "Invalid Request",
                        ));
                    }
                    continue;
                };
                let params = message.get("params").cloned().unwrap_or_else(|| json!({}));
                let request_id = message.get("id").cloned();
                if request_id.is_none() {
                    if method == "notifications/cancelled" {
                        if let Some(target) = params.get("requestId").cloned() {
                            if let Some(index) = inflight.iter().position(|entry| entry.id == target) {
                                let entry = inflight.remove(index);
                                entry.handle.abort();
                            }
                        }
                    }
                    continue;
                }
                let request_id = request_id.unwrap();
                match method {
                    "initialize" => {
                        write_message(&error_response(
                            request_id,
                            -32022,
                            "initialize is not allowed on a modern connection",
                        ));
                    }
                    "server/discover" => match activate_strict(&mut era, &params) {
                        Ok(()) => write_message(&result_response(
                            request_id,
                            &discover_result(&server_version),
                        )),
                        Err(error) => {
                            write_message(&error_response(request_id, error.code, &error.message))
                        }
                    },
                    "ping" => {
                        if era.is_none() {
                            write_message(&result_response(request_id, &json!({})));
                        } else {
                            match activate(&mut era, &params) {
                                Ok(()) => write_message(&result_response(
                                    request_id,
                                    &json!({"resultType": "complete", "_meta": meta(&server_version)}),
                                )),
                                Err(error) => write_message(&error_response(
                                    request_id,
                                    error.code,
                                    &error.message,
                                )),
                            }
                        }
                    }
                    "tools/list" => match activate(&mut era, &params) {
                        Ok(()) => write_message(&result_response(
                            request_id,
                            &json!({
                                "tools": catalog(),
                                "ttlMs": CACHE_TTL_MS,
                                "cacheScope": "private",
                                "resultType": "complete",
                                "_meta": meta(&server_version),
                            }),
                        )),
                        Err(error) => {
                            write_message(&error_response(request_id, error.code, &error.message))
                        }
                    },
                    "resources/list" => match activate(&mut era, &params) {
                        Ok(()) => write_message(&result_response(
                            request_id,
                            &json!({
                                "resources": [],
                                "ttlMs": CACHE_TTL_MS,
                                "cacheScope": "private",
                                "resultType": "complete",
                                "_meta": meta(&server_version),
                            }),
                        )),
                        Err(error) => {
                            write_message(&error_response(request_id, error.code, &error.message))
                        }
                    },
                    "resources/templates/list" => match activate(&mut era, &params) {
                        Ok(()) => write_message(&result_response(
                            request_id,
                            &json!({
                                "resourceTemplates": [],
                                "ttlMs": CACHE_TTL_MS,
                                "cacheScope": "private",
                                "resultType": "complete",
                                "_meta": meta(&server_version),
                            }),
                        )),
                        Err(error) => {
                            write_message(&error_response(request_id, error.code, &error.message))
                        }
                    },
                    "prompts/list" => match activate(&mut era, &params) {
                        Ok(()) => write_message(&result_response(
                            request_id,
                            &json!({
                                "prompts": [],
                                "ttlMs": CACHE_TTL_MS,
                                "cacheScope": "private",
                                "resultType": "complete",
                                "_meta": meta(&server_version),
                            }),
                        )),
                        Err(error) => {
                            write_message(&error_response(request_id, error.code, &error.message))
                        }
                    },
                    "tools/call" => {
                        if let Err(error) = activate(&mut era, &params) {
                            write_message(&error_response(request_id, error.code, &error.message));
                            continue;
                        }
                        let Some(name) = params.get("name").and_then(|item| item.as_str()) else {
                            write_message(&error_response(
                                request_id,
                                -32602,
                                "Tool name must be a string",
                            ));
                            continue;
                        };
                        let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                        if !arguments.is_object() {
                            write_message(&error_response(
                                request_id,
                                -32602,
                                "Tool arguments must be an object",
                            ));
                            continue;
                        }
                        if !is_known_tool(name) {
                            write_message(&error_response(
                                request_id,
                                -32602,
                                &format!("Unknown tool: {name}"),
                            ));
                            continue;
                        }
                        let state = state.clone();
                        let lock = tool_lock.clone();
                        let reply_tx = reply_tx.clone();
                        let server_version = server_version.clone();
                        let socket = socket.clone();
                        let spec_path = spec_path.clone();
                        let spec = spec.clone();
                        let name = name.to_string();
                        let id = request_id.clone();
                        let handle = tokio::spawn(async move {
                            let _permit = lock.lock().await;
                            let (text, is_error, structured) = dispatch_tool(
                                &name,
                                &arguments,
                                state,
                                &socket,
                                &spec_path,
                                &spec,
                            )
                            .await;
                            let reply = tool_result(&id, &text, is_error, structured, &server_version);
                            let _ = reply_tx.send(reply);
                        });
                        inflight.push(Inflight {
                            id: request_id,
                            handle,
                        });
                    }
                    other => {
                        write_message(&error_response(
                            request_id,
                            -32601,
                            &format!("Method not found: {other}"),
                        ));
                    }
                }
            }
            Some(reply) = reply_rx.recv() => {
                write_message(&reply);
                inflight.retain(|entry| !entry.handle.is_finished());
            }
        }
    }
    for entry in inflight.drain(..) {
        entry.handle.abort();
    }
    let mut guard = state.lock().await;
    if let Some(context) = guard.context.as_mut() {
        if let Some(service) = context.service.take() {
            let _ = stop_service(service).await;
        }
    }
    Ok(())
}

fn activate_strict(era: &mut Option<&'static str>, params: &Value) -> Result<(), RpcError> {
    if params.get("_meta").is_none() {
        return Err(RpcError::new(
            -32602,
            "Modern requests require a _meta envelope",
        ));
    }
    activate(era, params)
}

fn activate(era: &mut Option<&'static str>, params: &Value) -> Result<(), RpcError> {
    let meta = params.get("_meta");
    if era.is_none() && meta.is_none() {
        return Err(RpcError::new(-32600, "Session is not initialized"));
    }
    let Some(meta) = meta.and_then(|item| item.as_object()) else {
        return Err(RpcError::new(
            -32602,
            "Modern requests require a _meta envelope",
        ));
    };
    let version = meta
        .get(PROTOCOL_VERSION_META)
        .and_then(|item| item.as_str());
    let Some(version) = version.filter(|value| !value.is_empty()) else {
        return Err(RpcError::new(
            -32602,
            "Modern _meta requires a protocolVersion string",
        ));
    };
    if !meta
        .get(CLIENT_CAPABILITIES_META)
        .map(|item| item.is_object())
        .unwrap_or(false)
    {
        return Err(RpcError::new(
            -32602,
            "Modern _meta requires clientCapabilities as an object",
        ));
    }
    if version != MODERN_VERSION {
        return Err(RpcError::new(
            -32022,
            format!("Unsupported protocol version: {version}"),
        ));
    }
    *era = Some("modern");
    Ok(())
}

fn meta(server_version: &str) -> Value {
    json!({SERVER_INFO_META: {"name": SERVER_NAME, "version": server_version}})
}

fn discover_result(server_version: &str) -> Value {
    json!({
        "supportedVersions": [MODERN_VERSION],
        "capabilities": {
            "tools": {"listChanged": false},
            "resources": {"listChanged": false, "subscribe": false},
            "prompts": {"listChanged": false},
        },
        "ttlMs": 0,
        "cacheScope": "private",
        "resultType": "complete",
        "_meta": meta(server_version),
    })
}

fn result_response(id: Value, result: &Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn tool_result(
    id: &Value,
    text: &str,
    is_error: bool,
    structured: Option<Value>,
    server_version: &str,
) -> Value {
    let mut result = json!({
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
        "resultType": "complete",
        "_meta": meta(server_version),
    });
    if let Some(structured) = structured {
        result["structuredContent"] = structured;
    }
    result_response(id.clone(), &result)
}

fn write_message(message: &Value) {
    static WRITE: StdMutex<()> = StdMutex::new(());
    let _guard = WRITE.lock().unwrap_or_else(|error| error.into_inner());
    let mut stdout = std::io::stdout();
    let _ = serde_json::to_writer(&mut stdout, message);
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
}

async fn dispatch_tool(
    name: &str,
    arguments: &Value,
    state: SharedState,
    socket: &Path,
    spec_path: &Path,
    spec: &LaunchSpec,
) -> (String, bool, Option<Value>) {
    match name {
        "create_context" => {
            let mut guard = state.lock().await;
            if guard
                .context
                .as_ref()
                .is_some_and(|context| !context.closed)
            {
                return ("context_limit_reached".to_string(), true, None);
            }
            let id = random_hex(16);
            guard.context = Some(Context {
                id: id.clone(),
                service: None,
                closed: false,
            });
            let structured = json!({"context_id": id});
            (
                serde_json::to_string(&structured).unwrap_or_default(),
                false,
                Some(structured),
            )
        }
        "execute_code" => {
            let code = arguments
                .get("code")
                .and_then(|item| item.as_str())
                .unwrap_or("");
            if code.trim().is_empty() {
                return ("Error: No code provided".to_string(), true, None);
            }
            if code.len() > CODE_LIMIT {
                return ("Error: code exceeds 1 MiB".to_string(), true, None);
            }
            let reset_before = arguments
                .get("reset_before")
                .and_then(|item| item.as_bool())
                .unwrap_or(false);
            let context_id = match context_id_of(arguments, &state).await {
                Ok(id) => id,
                Err(error) => return (error, true, None),
            };
            if let Some((text, is_error)) = lightweight_execute(code, &context_id, spec) {
                return (text, is_error, None);
            }
            match ensure_service(&state, socket, spec_path, spec).await {
                Ok(()) => {}
                Err(error) => return (format!("Error: {error}"), true, None),
            }
            if code.trim() == "pass" {
                if reset_before {
                    match service_request(
                        socket,
                        &json!({"action": "reset", "prewarm": false}),
                        SHUTDOWN_TIMEOUT,
                    )
                    .await
                    {
                        Ok(_) => {}
                        Err(error) => return (format!("Error: {error}"), true, None),
                    }
                }
                // Warmup parity: a no-op program still starts the browser.
                match service_request(socket, &json!({"action": "warm"}), EXECUTE_TIMEOUT).await {
                    Ok(_) => return (String::new(), false, None),
                    Err(error) => return (format!("Error: {error}"), true, None),
                }
            }
            match service_request(
                socket,
                &execute_payload(code, &context_id, reset_before),
                EXECUTE_TIMEOUT,
            )
            .await
            {
                Ok(output) => (output, false, None),
                Err(error) => (format!("Error: {error}"), true, None),
            }
        }
        "get_status" => {
            let context_id = match context_id_of(arguments, &state).await {
                Ok(id) => id,
                Err(error) => return (error, true, None),
            };
            let service_live = {
                let guard = state.lock().await;
                guard
                    .context
                    .as_ref()
                    .and_then(|context| context.service.as_ref())
                    .is_some()
            };
            let mut payload = if service_live {
                match service_request(socket, &json!({"action": "status"}), STATUS_TIMEOUT).await {
                    Ok(output) => serde_json::from_str::<Value>(&output).unwrap_or_else(|_| {
                        json!({
                            "service": {"state": "running"},
                            "browser": {"phase": "unknown"},
                            "raw_status": output,
                        })
                    }),
                    Err(error) => return (format!("Error: {error}"), true, None),
                }
            } else {
                json!({
                    "browser": {"phase": "stopped"},
                    "service": {"state": "not_started"},
                })
            };
            if payload.get("server").is_none() {
                payload["server"] = json!({
                    "name": SERVER_NAME,
                    "version": spec.server_version.clone().unwrap_or_else(|| "unknown".to_string()),
                    "transport": "native-stdio",
                    "protocolVersion": MODERN_VERSION,
                });
            }
            payload["context_id"] = json!(context_id);
            payload["transport"] = json!("native-stdio");
            payload["service"] = json!({"state": if service_live {"running"} else {"not_started"}});
            let structured = payload.clone();
            (
                serde_json::to_string_pretty(&payload).unwrap_or_default(),
                false,
                Some(structured),
            )
        }
        "reset_browser" => {
            if let Err(error) = context_id_of(arguments, &state).await {
                return (error, true, None);
            }
            if let Err(error) = ensure_service(&state, socket, spec_path, spec).await {
                return (format!("Error: {error}"), true, None);
            }
            match service_request(
                socket,
                &json!({"action": "reset", "prewarm": false}),
                SHUTDOWN_TIMEOUT,
            )
            .await
            {
                Ok(_) => {
                    let payload = json!({
                        "ok": true,
                        "message": "Browser reset",
                        "preserved_variables": 0,
                        "namespace_transfer": {"count": 0, "names": []},
                        "browser": {"phase": "stopped"},
                    });
                    (
                        serde_json::to_string(&payload).unwrap_or_default(),
                        false,
                        None,
                    )
                }
                Err(error) => {
                    let payload = json!({
                        "ok": false,
                        "message": error,
                        "browser": {"phase": "stopped", "error": error},
                    });
                    (
                        serde_json::to_string(&payload).unwrap_or_default(),
                        true,
                        None,
                    )
                }
            }
        }
        "close_context" => {
            let requested = arguments
                .get("context_id")
                .and_then(|item| item.as_str())
                .unwrap_or("");
            let mut guard = state.lock().await;
            let context = match guard.context.as_mut() {
                Some(context) if context.id == requested => context,
                _ => return ("context_not_found".to_string(), true, None),
            };
            if context.closed {
                let structured = closed_payload(requested);
                return (
                    serde_json::to_string(&structured).unwrap_or_default(),
                    false,
                    Some(structured),
                );
            }
            context.closed = true;
            let service = context.service.take();
            drop(guard);
            if let Some(service) = service {
                if let Err(error) = stop_service(service).await {
                    let structured = json!({
                        "context_id": requested,
                        "status": "close_failed",
                        "error_code": "close_failed",
                        "retryable": true,
                    });
                    return (format!("{} ({error})", structured), true, Some(structured));
                }
            } else {
                remove_service_files(socket);
            }
            let structured = closed_payload(requested);
            (
                serde_json::to_string(&structured).unwrap_or_default(),
                false,
                Some(structured),
            )
        }
        other => (format!("unknown tool: {other}"), true, None),
    }
}

fn lightweight_execute(code: &str, context_id: &str, spec: &LaunchSpec) -> Option<(String, bool)> {
    if !matches!(
        std::env::var("OPENBROWSER_LIGHTWEIGHT_INTERACTIVE")
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("1" | "true" | "yes" | "on")
    ) {
        return None;
    }
    let program = crate::ir::recognize_program(code).ok()?;
    let result = crate::lightweight_runtime::run_planned(code, &program)?;
    let outcome = match result {
        Ok(outcome) => outcome,
        Err(error) => return Some((format!("Error: {error}"), true)),
    };
    let template_sha256 = crate::ir::program_template_sha256(&program.ir);
    if program.structured_output {
        let reported = outcome
            .output
            .iter()
            .rev()
            .find_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
            .unwrap_or_else(|| json!({}));
        let value = crate::lightweight_runtime::attach_receipt(
            reported,
            &program.sha256,
            &template_sha256,
            Some(&spec.spec_sha256),
            Some(context_id),
        );
        Some((
            serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string()),
            false,
        ))
    } else {
        Some((outcome.output.join("\n"), false))
    }
}

fn closed_payload(context_id: &str) -> Value {
    json!({
        "context_id": context_id,
        "status": "closed",
        "error_code": null,
        "retryable": false,
    })
}

fn execute_payload(code: &str, context_id: &str, reset_before: bool) -> Value {
    let mut payload = json!({
        "action": "execute",
        "code": code,
        "context_id": context_id,
    });
    if reset_before {
        payload["reset_before"] = json!(true);
    }
    payload
}

async fn context_id_of(arguments: &Value, state: &SharedState) -> Result<String, String> {
    let requested = arguments
        .get("context_id")
        .and_then(|item| item.as_str())
        .unwrap_or("");
    let guard = state.lock().await;
    match guard.context.as_ref() {
        Some(context) if !context.closed && context.id == requested => Ok(context.id.clone()),
        _ => Err("context_not_found".to_string()),
    }
}

async fn ensure_service(
    state: &SharedState,
    socket: &Path,
    spec_path: &Path,
    spec: &LaunchSpec,
) -> Result<(), String> {
    {
        let guard = state.lock().await;
        let has_service = guard
            .context
            .as_ref()
            .and_then(|context| context.service.as_ref())
            .is_some();
        if has_service {
            return Ok(());
        }
    }
    let service = spawn_service(spec_path, socket)?;
    {
        let mut guard = state.lock().await;
        let Some(context) = guard.context.as_mut() else {
            return Err("context_not_found".to_string());
        };
        context.service = Some(service);
    }
    let deadline = Instant::now() + STARTUP_TIMEOUT;
    while Instant::now() < deadline {
        if service_identity(socket, spec).await {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let mut guard = state.lock().await;
    if let Some(context) = guard.context.as_mut() {
        if let Some(service) = context.service.take() {
            let _ = stop_service(service).await;
        }
    }
    Err("native service did not start".to_string())
}

async fn service_identity(socket: &Path, spec: &LaunchSpec) -> bool {
    let Ok(mut stream) = UnixStream::connect(socket).await else {
        return false;
    };
    let payload = "{\"id\":0,\"action\":\"identity\"}\n";
    if stream.write_all(payload.as_bytes()).await.is_err() {
        return false;
    }
    let mut chunk = [0u8; 4096];
    let read = match tokio::time::timeout(IDENTITY_TIMEOUT, stream.read(&mut chunk)).await {
        Ok(Ok(read)) => read,
        _ => return false,
    };
    let Ok(response) = serde_json::from_slice::<Value>(trim_line(&chunk[..read])) else {
        return false;
    };
    let output = response
        .get("output")
        .and_then(|item| item.as_str())
        .unwrap_or("");
    let Ok(identity) = serde_json::from_str::<Value>(output) else {
        return false;
    };
    identity.get("binary_sha256").and_then(|item| item.as_str()) == Some(binary_sha256().as_str())
        && identity.get("spec_sha256").and_then(|item| item.as_str())
            == Some(spec.spec_sha256.as_str())
}

async fn service_request(
    socket: &Path,
    payload: &Value,
    timeout: Duration,
) -> Result<String, String> {
    let deadline = Instant::now() + timeout;
    let mut stream = UnixStream::connect(socket)
        .await
        .map_err(|error| format!("service connect: {error}"))?;
    let mut message = payload.clone();
    message["id"] = json!(1);
    let mut text = serde_json::to_string(&message).map_err(|error| error.to_string())?;
    text.push('\n');
    tokio::time::timeout(
        deadline.saturating_duration_since(Instant::now()),
        stream.write_all(text.as_bytes()),
    )
    .await
    .map_err(|_| "service write timeout".to_string())?
    .map_err(|error| error.to_string())?;
    let mut buffer = Vec::new();
    loop {
        let mut chunk = [0u8; 8192];
        let read = tokio::time::timeout(
            deadline.saturating_duration_since(Instant::now()),
            stream.read(&mut chunk),
        )
        .await
        .map_err(|_| "service read timeout".to_string())?
        .map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.len() > RESPONSE_LIMIT {
            return Err("service response too large".to_string());
        }
        if buffer.contains(&b'\n') {
            break;
        }
    }
    let response: Value = serde_json::from_slice(trim_line(&buffer))
        .map_err(|error| format!("service response parse: {error}"))?;
    if response.get("success").and_then(|item| item.as_bool()) != Some(true) {
        let error = response
            .get("error")
            .and_then(|item| item.as_str())
            .unwrap_or("service failure");
        let code = response
            .get("error_code")
            .and_then(|item| item.as_str())
            .unwrap_or("");
        return Err(if code.is_empty() {
            error.to_string()
        } else {
            format!("{code}: {error}")
        });
    }
    Ok(response
        .get("output")
        .and_then(|item| item.as_str())
        .unwrap_or("")
        .to_string())
}

fn trim_line(buffer: &[u8]) -> &[u8] {
    match buffer.iter().position(|byte| *byte == b'\n') {
        Some(index) => &buffer[..index],
        None => buffer,
    }
}

fn spawn_service(spec_path: &Path, socket: &Path) -> Result<Service, String> {
    use std::os::unix::process::CommandExt;
    let executable = std::env::current_exe().map_err(|error| error.to_string())?;
    let config_dir = spec_path
        .parent()
        .map(|parent| parent.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let log_path = config_dir.join("native-mcp-service.log");
    let log = std::fs::File::create(&log_path).map_err(|error| error.to_string())?;
    let log_err = log.try_clone().map_err(|error| error.to_string())?;
    let mut fds = [0i32; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err("parent-death pipe".to_string());
    }
    let (read_fd, write_fd) = (fds[0], fds[1]);
    // Both ends must not leak into the child exec: the child keeps only the
    // dup2'ed read end at fd 9, so the write end closes with the server and
    // the service sees EOF even after SIGKILL.
    unsafe {
        libc::fcntl(read_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        libc::fcntl(write_fd, libc::F_SETFD, libc::FD_CLOEXEC);
    }
    let mut command = Command::new(executable);
    command
        .arg("__native-serve")
        .env("OPENBROWSER_NATIVE_SPEC", spec_path)
        .env("OPENBROWSER_PARENT_FD", "9")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err));
    unsafe {
        command.pre_exec(move || {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::dup2(read_fd, 9) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if read_fd != 9 {
                libc::close(read_fd);
            }
            libc::close(write_fd);
            Ok(())
        });
    }
    let child = command.spawn().map_err(|error| error.to_string())?;
    unsafe {
        libc::close(read_fd);
    }
    let parent_guard = unsafe { std::fs::File::from_raw_fd(write_fd) };
    Ok(Service {
        child,
        _parent_guard: parent_guard,
        socket: socket.to_path_buf(),
    })
}

async fn stop_service(mut service: Service) -> Result<(), String> {
    let mut stop_error = None;
    if service_request(
        &service.socket,
        &json!({"action": "stop"}),
        SHUTDOWN_TIMEOUT,
    )
    .await
    .is_err()
    {
        stop_error = Some("stop request failed".to_string());
    }
    // The stop response is written before the service exits; wait bounded.
    let deadline = Instant::now() + SHUTDOWN_TIMEOUT;
    loop {
        match service.child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {}
            Err(_) => break,
        }
        if Instant::now() >= deadline {
            unsafe {
                libc::kill(service.child.id() as i32, libc::SIGTERM);
            }
            let force = Instant::now() + Duration::from_secs(2);
            while Instant::now() < force {
                if let Ok(Some(_)) = service.child.try_wait() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            if let Ok(None) = service.child.try_wait() {
                unsafe {
                    libc::kill(service.child.id() as i32, libc::SIGKILL);
                }
            }
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let _ = service.child.wait();
    remove_service_files(&service.socket);
    match stop_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

fn remove_service_files(socket: &Path) {
    let _ = std::fs::remove_file(socket);
    let _ = std::fs::remove_file(marker_path(socket));
    let _ = std::fs::remove_file(socket.with_file_name("daemon.pid"));
}

fn random_hex(bytes: usize) -> String {
    use std::io::Read as StdRead;
    let mut data = vec![0u8; bytes];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        let _ = file.read_exact(&mut data);
    }
    hex::encode(data)
}

#[cfg(test)]
mod tests {
    use super::execute_payload;

    #[test]
    fn execute_payload_marks_reset_before_only_when_requested() {
        let plain = execute_payload("print(1)", "abc", false);
        assert_eq!(plain["action"], "execute");
        assert_eq!(plain["context_id"], "abc");
        assert!(plain.get("reset_before").is_none());

        let reset = execute_payload("print(1)", "abc", true);
        assert_eq!(reset["reset_before"], true);
    }
}
