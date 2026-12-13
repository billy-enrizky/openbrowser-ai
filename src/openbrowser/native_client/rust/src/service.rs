//! Detached native service: owns Chrome, speaks the existing daemon JSON
//! protocol on the existing Unix socket, and keeps Chrome alive after a
//! response so the harness launch proofs remain valid.

use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::Mutex;

use crate::actions::{
    attach_native_receipt, binary_sha256, marker_path, Browser, LaunchSpec, MARKER_SCHEMA,
};
use crate::ir;
use crate::program;

const REQUEST_LIMIT: usize = 4 * 1024 * 1024;

struct ServiceState {
    spec: LaunchSpec,
    browser: Option<Browser>,
    nonce: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExecuteOutputMode {
    PlainText,
    Structured { include_context: bool },
}

impl ExecuteOutputMode {
    fn from_program(structured_output: bool, surface_mcp: bool) -> Self {
        if structured_output {
            Self::Structured {
                include_context: surface_mcp,
            }
        } else {
            Self::PlainText
        }
    }

    fn receipt_context<'a>(self, context_id: Option<&'a str>) -> Option<&'a str> {
        match self {
            Self::Structured {
                include_context: true,
            } => context_id,
            _ => None,
        }
    }
}

enum Outcome {
    Continue,
    Stop,
}

pub async fn run() -> Result<(), String> {
    let spec_path = std::env::var_os("OPENBROWSER_NATIVE_SPEC")
        .map(PathBuf::from)
        .ok_or_else(|| "OPENBROWSER_NATIVE_SPEC is required for the native service".to_string())?;
    let spec = LaunchSpec::load(&spec_path)?;
    let socket = socket_path()?;
    let pid_file = pid_path(&socket);
    let marker = marker_path(&socket);
    let lock_path = lock_path(&socket);
    let _ = std::fs::create_dir_all(socket.parent().unwrap_or_else(|| Path::new(".")));

    // One owner lock per socket; a concurrent start fails instead of racing.
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|error| format!("owner lock: {error}"))?;
    let rc = unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        return Err("another native service owns this socket".to_string());
    }

    if socket.exists() {
        // Give a daemon that is mid-bind a short grace period; never unlink a
        // socket while its owner is alive.
        let mut connected = false;
        for _ in 0..40 {
            if UnixStream::connect(&socket).await.is_ok() {
                connected = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        if connected {
            return Err("a daemon is already listening on this socket".to_string());
        }
        if marker_owner_alive(&marker) {
            return Err("socket is owned by a live native service".to_string());
        }
        let _ = std::fs::remove_file(&socket);
    }

    let listener = UnixListener::bind(&socket).map_err(|error| format!("bind socket: {error}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o600));
    }
    write_atomic(&pid_file, std::process::id().to_string().as_bytes())?;
    let nonce = random_nonce();
    let mut marker_value = spec.service_marker(&socket);
    if marker_value.get("schema").and_then(|item| item.as_str()) != Some(MARKER_SCHEMA) {
        return Err("invalid service marker".to_string());
    }
    marker_value["nonce"] = json!(nonce);
    write_atomic(&marker, marker_value.to_string().as_bytes())?;

    let state = Arc::new(Mutex::new(ServiceState {
        spec: spec.clone(),
        browser: None,
        nonce: nonce.clone(),
    }));
    let stopping = Arc::new(AtomicBool::new(false));

    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|error| format!("signal handler: {error}"))?;
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
        .map_err(|error| format!("signal handler: {error}"))?;

    let (parent_tx, parent_rx) = tokio::sync::watch::channel(false);
    let parent_watch = match std::env::var("OPENBROWSER_PARENT_FD")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
    {
        Some(fd) => {
            tokio::task::spawn_blocking(move || {
                let mut buffer = [0u8; 1];
                loop {
                    let read =
                        unsafe { libc::read(fd, buffer.as_mut_ptr() as *mut libc::c_void, 1) };
                    if read <= 0 {
                        break;
                    }
                }
                let _ = parent_tx.send(true);
            });
            Some(parent_rx)
        }
        None => None,
    };

    loop {
        let mut parent_check = parent_watch.clone();
        let accepted = tokio::select! {
            biased;
            _ = terminate.recv() => break,
            _ = interrupt.recv() => break,
            _ = wait_parent(&mut parent_check) => break,
            accepted = listener.accept() => accepted,
        };
        let (stream, _) = match accepted {
            Ok(value) => value,
            Err(_) => continue,
        };
        let state = state.clone();
        let mut handling = tokio::spawn(async move { handle_connection(stream, state).await });
        let mut parent_check = parent_watch.clone();
        let stop_requested = tokio::select! {
            biased;
            _ = terminate.recv() => { handling.abort(); true }
            _ = interrupt.recv() => { handling.abort(); true }
            _ = wait_parent(&mut parent_check) => { handling.abort(); true }
            result = &mut handling => matches!(result, Ok(Ok(Outcome::Stop))),
        };
        if stop_requested {
            stopping.store(true, Ordering::SeqCst);
            break;
        }
    }

    let _ = stopping;
    shutdown(&state).await;
    let _ = std::fs::remove_file(&lock_path);
    drop(lock);
    Ok(())
}

async fn wait_parent(watch: &mut Option<tokio::sync::watch::Receiver<bool>>) {
    match watch {
        Some(receiver) => {
            let _ = receiver.changed().await;
        }
        None => std::future::pending::<()>().await,
    }
}

async fn shutdown(state: &Arc<Mutex<ServiceState>>) {
    let mut guard = state.lock().await;
    if let Some(mut browser) = guard.browser.take() {
        browser.close().await;
    }
    drop(guard);
    let socket = match socket_path() {
        Ok(socket) => socket,
        Err(_) => return,
    };
    let _ = std::fs::remove_file(&socket);
    let _ = std::fs::remove_file(pid_path(&socket));
    let _ = std::fs::remove_file(marker_path(&socket));
}

async fn handle_connection(
    stream: UnixStream,
    state: Arc<Mutex<ServiceState>>,
) -> Result<Outcome, String> {
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader);
    let mut buffer = Vec::new();
    let read = tokio::time::timeout(
        std::time::Duration::from_secs(300),
        reader.read_until(b'\n', &mut buffer),
    )
    .await
    .map_err(|_| "request timeout".to_string())?
    .map_err(|error| format!("read request: {error}"))?;
    if read == 0 {
        return Ok(Outcome::Continue);
    }
    if buffer.len() > REQUEST_LIMIT {
        return Err("request too large".to_string());
    }
    let text = String::from_utf8_lossy(&buffer);
    let request: Value =
        serde_json::from_str(text.trim()).map_err(|error| format!("parse request: {error}"))?;
    let id = request
        .get("id")
        .and_then(|item| item.as_u64())
        .unwrap_or(1);
    let action = request
        .get("action")
        .and_then(|item| item.as_str())
        .unwrap_or("")
        .to_string();

    let (response, outcome) = match action.as_str() {
        "execute" => (
            execute_request(&request, id, &state).await,
            Outcome::Continue,
        ),
        "reset" => (reset_request(&request, id, &state).await, Outcome::Continue),
        "status" => (status_request(&state, id).await, Outcome::Continue),
        "warm" => (warm_request(&state, id).await, Outcome::Continue),
        "identity" => {
            let guard = state.lock().await;
            let value = json!({
                "pid": std::process::id(),
                "nonce": guard.nonce,
                "binary_sha256": binary_sha256(),
                "spec_sha256": guard.spec.spec_sha256,
            });
            (success(id, &value.to_string()), Outcome::Continue)
        }
        "stop" => {
            let mut guard = state.lock().await;
            if let Some(mut browser) = guard.browser.take() {
                browser.close().await;
            }
            drop(guard);
            (success(id, ""), Outcome::Stop)
        }
        other => (
            failure(
                id,
                "unsupported_action",
                &format!("the native service does not implement action {other:?}"),
                "Run `openbrowser-ai daemon stop` to leave the native session.",
            ),
            Outcome::Continue,
        ),
    };
    let _ = write_response(&mut writer, &response).await;
    Ok(outcome)
}

async fn status_request(state: &Arc<Mutex<ServiceState>>, id: u64) -> Value {
    let guard = state.lock().await;
    let initialized = guard.browser.is_some();
    let value = json!({
        "pid": std::process::id(),
        "state": if initialized { "ready" } else { "idle" },
        "initialized": initialized,
        "browser": {"phase": if initialized { "ready" } else { "stopped" }},
        "service": {"state": "running"},
        "version": guard.spec.server_version,
        "spec_sha256": guard.spec.spec_sha256,
    });
    success(id, &value.to_string())
}

async fn execute_request(request: &Value, id: u64, state: &Arc<Mutex<ServiceState>>) -> Value {
    let code = match request.get("code").and_then(|item| item.as_str()) {
        Some(code) => code,
        None => return failure(id, "native_request", "execute requires code", ""),
    };
    let reset_before = request
        .get("reset_before")
        .and_then(|item| item.as_bool())
        .unwrap_or(false);
    let context_id = request
        .get("context_id")
        .and_then(|item| item.as_str())
        .map(str::to_string);
    let surface_mcp = {
        let guard = state.lock().await;
        guard.spec.surface.as_deref() == Some("mcp")
    };
    let program = match ir::recognize_program(code) {
        Ok(program) => program,
        Err(reason) => {
            if !surface_mcp {
                return failure(
                    id,
                    "native_unsupported",
                    &reason,
                    "Run `openbrowser-ai daemon stop` and retry to use the Python runtime.",
                );
            }
            match ir::recognize_mcp_program(code) {
                Ok(program) => program,
                Err(_) => {
                    return failure(
                        id,
                        "native_unsupported",
                        &reason,
                        "Run `openbrowser-ai daemon stop` and retry to use the Python runtime.",
                    )
                }
            }
        }
    };
    let template_sha256 = ir::program_template_sha256(&program.ir);
    let output_mode = ExecuteOutputMode::from_program(program.structured_output, surface_mcp);
    let mut guard = state.lock().await;
    let receipt_context = output_mode.receipt_context(context_id.as_deref());
    if reset_before {
        if let Some(mut browser) = guard.browser.take() {
            browser.close().await;
        }
    }
    if guard.browser.is_none() {
        let spec = guard.spec.clone();
        match Browser::launch(&spec).await {
            Ok(browser) => guard.browser = Some(browser),
            Err(error) => {
                return failure(
                    id,
                    "native_launch_failed",
                    &format!("failed to launch Chrome: {error}"),
                    "Check the launch spec and Chrome permissions.",
                )
            }
        }
    }
    let Some(browser) = guard.browser.as_mut() else {
        return failure(id, "native_launch_failed", "browser unavailable", "");
    };
    match program::run_program(browser, code, program.reachable.clone()).await {
        Ok(outcome) => {
            if matches!(output_mode, ExecuteOutputMode::Structured { .. }) {
                let reported = outcome
                    .output
                    .iter()
                    .rev()
                    .find_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
                    .unwrap_or_else(|| json!({}));
                let value = attach_native_receipt(
                    reported,
                    &program.sha256,
                    &template_sha256,
                    ir::RECOGNIZER_VERSION,
                    browser,
                    receipt_context,
                );
                success(
                    id,
                    &serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string()),
                )
            } else {
                success(id, &outcome.output.join("\n"))
            }
        }
        Err(error) => failure(id, "native_execution_failed", &error, ""),
    }
}

async fn warm_request(state: &Arc<Mutex<ServiceState>>, id: u64) -> Value {
    let mut guard = state.lock().await;
    if guard.browser.is_none() {
        let spec = guard.spec.clone();
        match Browser::launch(&spec).await {
            Ok(browser) => guard.browser = Some(browser),
            Err(error) => {
                return failure(
                    id,
                    "native_launch_failed",
                    &format!("failed to launch Chrome: {error}"),
                    "Check the launch spec and Chrome permissions.",
                )
            }
        }
    }
    let url = match guard.browser.as_ref() {
        Some(browser) => browser
            .current_url()
            .await
            .unwrap_or_else(|| "about:blank".to_string()),
        None => "about:blank".to_string(),
    };
    success(id, &json!({"ok": true, "url": url}).to_string())
}

async fn reset_request(request: &Value, id: u64, state: &Arc<Mutex<ServiceState>>) -> Value {
    let prewarm = request
        .get("prewarm")
        .and_then(|item| item.as_bool())
        .unwrap_or(false);
    let mut guard = state.lock().await;
    if let Some(mut browser) = guard.browser.take() {
        browser.close().await;
    }
    if prewarm {
        let spec = guard.spec.clone();
        if let Ok(browser) = Browser::launch(&spec).await {
            guard.browser = Some(browser);
        }
    }
    success(id, r#"{"browser":{"phase":"stopped"}}"#)
}

fn success(id: u64, output: &str) -> Value {
    json!({"id": id, "success": true, "output": output})
}

fn failure(id: u64, code: &str, error: &str, hint: &str) -> Value {
    json!({
        "id": id,
        "success": false,
        "output": "",
        "error": error,
        "error_code": code,
        "hint": hint,
    })
}

async fn write_response(
    writer: &mut tokio::net::unix::OwnedWriteHalf,
    value: &Value,
) -> Result<(), String> {
    let mut bytes = value.to_string().into_bytes();
    bytes.push(b'\n');
    writer
        .write_all(&bytes)
        .await
        .map_err(|error| format!("write response: {error}"))?;
    writer
        .flush()
        .await
        .map_err(|error| format!("flush response: {error}"))?;
    Ok(())
}

fn marker_owner_alive(marker: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(marker) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let pid = value.get("pid").and_then(|item| item.as_i64()).unwrap_or(0);
    if pid <= 0 || pid > i32::MAX as i64 {
        return false;
    }
    let recorded = value
        .get("owner_start_time")
        .and_then(|item| item.as_f64())
        .or_else(|| value.get("created_at").and_then(|item| item.as_f64()));
    match recorded.zip(crate::actions::process_start_time(pid as i32)) {
        Some((left, right)) => (left - right).abs() < 1e-6,
        None => unsafe { libc::kill(pid as i32, 0) == 0 },
    }
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let temporary = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&temporary, data)
        .map_err(|error| format!("write {}: {error}", temporary.display()))?;
    std::fs::rename(&temporary, path)
        .map_err(|error| format!("rename {}: {error}", path.display()))?;
    Ok(())
}

fn random_nonce() -> String {
    let mut bytes = [0u8; 16];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        if file.read_exact(&mut bytes).is_ok() {
            return hex::encode(bytes);
        }
    }
    format!(
        "{:016x}{:08x}",
        (crate::actions::created_at_secs() * 1e6) as u64,
        std::process::id()
    )
}

fn socket_path() -> Result<PathBuf, String> {
    match std::env::var_os("OPENBROWSER_SOCKET") {
        Some(raw) => {
            let text = raw.to_string_lossy().to_string();
            if text == "~" {
                return home_dir();
            }
            if let Some(rest) = text.strip_prefix("~/") {
                return home_dir().map(|home| home.join(rest));
            }
            if text.starts_with('~') {
                return Err("unsupported socket path".to_string());
            }
            Ok(PathBuf::from(text))
        }
        None => home_dir().map(|home| home.join(".openbrowser").join("daemon.sock")),
    }
}

fn home_dir() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| "HOME is required".to_string())
}

fn socket_stem(socket: &Path) -> String {
    let name = socket
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "daemon.sock".to_string());
    name.rsplit_once('.')
        .map(|(stem, _)| stem.to_string())
        .unwrap_or(name)
}

fn pid_path(socket: &Path) -> PathBuf {
    socket
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{}.pid", socket_stem(socket)))
}

fn lock_path(socket: &Path) -> PathBuf {
    socket
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{}.native.lock", socket_stem(socket)))
}

#[cfg(test)]
mod tests {
    use super::ExecuteOutputMode;

    #[test]
    fn structured_mcp_program_keeps_receipt_and_context() {
        let mode = ExecuteOutputMode::from_program(true, true);
        assert_eq!(
            mode,
            ExecuteOutputMode::Structured {
                include_context: true
            }
        );
        assert_eq!(
            mode.receipt_context(Some("context-123")),
            Some("context-123")
        );
    }

    #[test]
    fn structured_cli_program_keeps_receipt_without_context() {
        let mode = ExecuteOutputMode::from_program(true, false);
        assert_eq!(
            mode,
            ExecuteOutputMode::Structured {
                include_context: false
            }
        );
        assert_eq!(mode.receipt_context(Some("context-123")), None);
    }

    #[test]
    fn raw_mcp_program_returns_plain_text() {
        let mode = ExecuteOutputMode::from_program(false, true);
        assert_eq!(mode, ExecuteOutputMode::PlainText);
        assert_eq!(mode.receipt_context(Some("context-123")), None);
    }

    #[test]
    fn raw_cli_program_returns_plain_text() {
        let mode = ExecuteOutputMode::from_program(false, false);
        assert_eq!(mode, ExecuteOutputMode::PlainText);
        assert_eq!(mode.receipt_context(Some("context-123")), None);
    }
}
