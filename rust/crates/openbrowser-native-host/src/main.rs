//! Chrome Native Messaging Host binary for OpenBrowser (`com.openbrowser.broker`).
//!
//! Speaks Chrome's 4-byte little-endian length-prefixed JSON framing over stdin/stdout
//! (bounded to Chrome's 1 MiB host->extension message cap), validates extension origins,
//! loads the user's cross-platform shell/OS environment (`~/.zshrc` on macOS, Linux configs,
//! Windows Registry/PowerShell), auto-starts or attaches to the local OpenBrowser broker,
//! and returns short-lived pairing bootstrap credentials strictly over the origin-pinned pipe.

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use clap::Parser;
use openbrowser_broker_core::native_manifest::{
    build_native_manifest_for_ids, install_user_manifests, NATIVE_HOST_NAME,
};
use openbrowser_broker_core::protocol::{
    canonical_json, error_response, is_loopback_host, ok_response, valid_extension_id,
    MAX_MESSAGE_BYTES, PROTOCOL_VERSION, SCHEMA_VERSION,
};
use openbrowser_broker_core::shell_env::{ShellEnvLoader, ShellEnvSnapshot};
use rand::RngCore;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use uuid::Uuid;

const PAIRING_RENEWAL_FILENAME: &str = "pairing-renew.json";

#[derive(Parser, Debug)]
#[command(
    name = "openbrowser-native-host",
    about = "Chrome Native Messaging host for OpenBrowser"
)]
struct Args {
    /// Emit a Chrome Native Messaging host manifest JSON pinned to one extension ID and exit.
    #[arg(long)]
    print_manifest: bool,

    /// Write the Chrome Native Messaging host manifest JSON to a specific file path and exit.
    #[arg(long)]
    install_manifest: Option<PathBuf>,

    /// Install the native host manifest into standard browser NativeMessagingHosts locations for this OS.
    #[arg(long)]
    install_user: bool,

    /// Browser target for --install-user: all, chrome, chrome-for-testing, chromium, brave, edge.
    #[arg(long, default_value = "all")]
    browser: String,

    /// Optional explicit directory where com.openbrowser.broker.json should be written (e.g. test profile).
    #[arg(long)]
    manifest_dir: Option<PathBuf>,

    /// 32-character Chrome extension ID (characters a-p). May be repeated so one manifest
    /// allows every installed copy of the extension.
    #[arg(long = "extension-id")]
    extension_id: Vec<String>,

    /// Absolute path to this binary written into the generated manifest.
    #[arg(long)]
    binary_path: Option<PathBuf>,

    /// Extra positional args passed by Chrome (e.g. chrome-extension://<id>/).
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    caller_args: Vec<String>,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn token_urlsafe(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    rand::rngs::OsRng.fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(buf)
}

fn write_atomic_0600(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp)
        .map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
    }
    file.write_all(content.as_bytes())
        .map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

fn write_pairing_renewal(data_dir: &Path, ttl_seconds: i64) -> Result<Value, String> {
    let ttl_ms = ttl_seconds.clamp(30, 900) * 1000;
    let created = now_ms();
    let data = json!({
        "request_id": Uuid::new_v4().to_string(),
        "pairing_code": token_urlsafe(18),
        "created_at_ms": created,
        "expires_at_ms": created + ttl_ms,
    });
    let body = serde_json::to_string_pretty(&json!({
        "schema_version": SCHEMA_VERSION,
        "data": data,
    }))
    .map_err(|e| e.to_string())?;
    write_atomic_0600(&data_dir.join(PAIRING_RENEWAL_FILENAME), &body)?;
    Ok(data)
}

fn extract_extension_id_from_args(args: &[String]) -> Option<String> {
    for arg in args {
        if let Some(rest) = arg.strip_prefix("chrome-extension://") {
            let id = rest.trim_end_matches('/');
            if valid_extension_id(id) {
                return Some(id.to_string());
            }
        }
        if valid_extension_id(arg) {
            return Some(arg.clone());
        }
    }
    None
}

pub fn read_native_message<R: Read>(reader: &mut R) -> io::Result<Option<Value>> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("native message length {len} outside 1..={MAX_MESSAGE_BYTES}"),
        ));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    let value: Value = serde_json::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(Some(value))
}

pub fn write_native_message<W: Write>(writer: &mut W, value: &Value) -> io::Result<()> {
    let encoded = canonical_json(value);
    let bytes = encoded.as_bytes();
    if bytes.len() > MAX_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "outbound native message exceeds Chrome 1 MiB host limit",
        ));
    }
    let len = (bytes.len() as u32).to_le_bytes();
    writer.write_all(&len)?;
    writer.write_all(bytes)?;
    writer.flush()
}

fn tcp_loopback_listening(host: &str, port: u16) -> bool {
    let addr_host = if host == "localhost" {
        "127.0.0.1"
    } else {
        host
    };
    let Ok(addr) = format!("{addr_host}:{port}").parse::<SocketAddr>() else {
        return false;
    };
    TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(windows)]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

/// Finds the broker beside this program, in the usual folders, or on `PATH`.
fn find_broker(home: &Path, shell_env: &ShellEnvSnapshot) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("OPENBROWSER_BROKER_BIN") {
        let path = PathBuf::from(explicit.trim());
        if is_executable_file(&path) {
            return Some(path);
        }
    }
    let name = format!("openbrowser-broker{}", std::env::consts::EXE_SUFFIX);
    let beside = std::env::current_exe()
        .ok()
        .and_then(|program| program.parent().map(Path::to_path_buf));
    let usual = [".openbrowser/bin", ".cargo/bin", ".local/bin"].map(|dir| home.join(dir));
    let resolved_path = shell_env.resolved_path();
    beside
        .into_iter()
        .chain(usual)
        .chain(std::env::split_paths(&resolved_path))
        .filter(|dir| !dir.as_os_str().is_empty())
        .map(|dir| dir.join(&name))
        .find(|path| is_executable_file(path))
}

/// A failure with the code the extension acts on.
struct RuntimeError {
    code: &'static str,
    message: String,
}

impl From<String> for RuntimeError {
    fn from(message: String) -> Self {
        Self {
            code: "internal_error",
            message,
        }
    }
}

impl From<&str> for RuntimeError {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

/// The broker's last message, when another broker already uses the folder.
fn log_reports_running_broker(log_path: &Path) -> bool {
    fs::read_to_string(log_path).is_ok_and(|log| {
        log.lines()
            .next_back()
            .is_some_and(|line| line.contains("another broker is already using"))
    })
}

fn read_runtime_json(data_dir: &Path) -> Option<Value> {
    let raw = fs::read_to_string(data_dir.join("runtime.json")).ok()?;
    let parsed: Value = serde_json::from_str(&raw).ok()?;
    parsed.get("data").cloned().or(Some(parsed))
}

/// True when the pid recorded in `runtime.json` is still our broker binary, so a recycled
/// pid is never signalled.
fn pid_is_openbrowser_broker(pid: u32) -> bool {
    #[cfg(unix)]
    {
        let Ok(output) = Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "command="])
            .output()
        else {
            return false;
        };
        let command = String::from_utf8_lossy(&output.stdout).to_lowercase();
        command.contains("openbrowser-broker")
    }
    #[cfg(windows)]
    {
        let Ok(output) = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .output()
        else {
            return false;
        };
        String::from_utf8_lossy(&output.stdout)
            .to_lowercase()
            .contains("openbrowser-broker")
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

fn signal_broker_stop(pid: u32) {
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as i32, libc::SIGTERM);
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status();
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
    }
}

fn signal_broker_kill(pid: u32) {
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as i32, libc::SIGKILL);
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status();
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
    }
}

/// Stops a broker that was started for a different Chrome extension id. Its WebSocket
/// origin allowlist rejects this extension with 403, so reusing it would keep the setup
/// page on "OpenBrowser could not start." after the extension id changed (new unpacked
/// folder path or a reinstalled extension). Returns true once the port is free.
fn stop_stale_broker(runtime: &Value, host: &str, port: u16) -> bool {
    let Some(pid) = runtime
        .get("pid")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
    else {
        return false;
    };
    if !pid_is_openbrowser_broker(pid) {
        return false;
    }
    signal_broker_stop(pid);
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if !tcp_loopback_listening(host, port) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    signal_broker_kill(pid);
    let deadline = Instant::now() + Duration::from_secs(1);
    while Instant::now() < deadline {
        if !tcp_loopback_listening(host, port) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

fn ensure_runtime(payload: &Value, caller_ext_id: Option<&str>) -> Result<Value, RuntimeError> {
    let home = std::env::var("OPENBROWSER_BROKER_HOME")
        .ok()
        .map(PathBuf::from)
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    let is_real_home = dirs::home_dir().map(|h| h == home).unwrap_or(false);
    let shell_env = ShellEnvLoader::for_home(home.clone(), is_real_home).load();

    let requested_ext = payload
        .get("extension_id")
        .and_then(Value::as_str)
        .or(caller_ext_id)
        .map(str::to_string)
        .or_else(|| std::env::var("OPENBROWSER_EXTENSION_ID").ok());
    let Some(ext_id) = requested_ext.filter(|s| valid_extension_id(s)) else {
        return Err("extension_id must be 32 characters in the range a-p".into());
    };
    // If Chrome supplied an extension origin on argv, require the payload to match it.
    if let Some(caller_id) = caller_ext_id {
        if caller_id != ext_id {
            return Err("extension_id does not match the native messaging caller origin".into());
        }
    }

    let mut host = payload
        .get("host")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1")
        .to_string();
    let mut port = payload
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .unwrap_or(8765);
    if let Some(raw_url) = payload.get("url").and_then(Value::as_str) {
        if let Ok(parsed) = url::Url::parse(raw_url) {
            if let Some(h) = parsed.host_str() {
                host = h.to_string();
            }
            if let Some(p) = parsed.port() {
                port = p;
            }
        }
    }
    if !is_loopback_host(&host) {
        return Err("only loopback broker hosts are allowed".into());
    }

    let data_dir = payload
        .get("data_dir")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("OPENBROWSER_BROKER_DATA_DIR")
                .ok()
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| home.join(".openbrowser").join("broker"));
    fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;

    // Check if an existing broker is already listening for this extension.
    if let Some(rt) = read_runtime_json(&data_dir) {
        let rt_port = rt
            .get("port")
            .and_then(Value::as_u64)
            .and_then(|p| u16::try_from(p).ok());
        let rt_host = rt
            .get("host")
            .and_then(Value::as_str)
            .unwrap_or("127.0.0.1");
        let rt_ext = rt.get("extension_id").and_then(Value::as_str).unwrap_or("");
        if let Some(p) = rt_port {
            if rt_ext == ext_id && is_loopback_host(rt_host) && tcp_loopback_listening(rt_host, p) {
                let grant = write_pairing_renewal(&data_dir, 120)?;
                return Ok(json!({
                    "url": format!("ws://{rt_host}:{p}"),
                    "pairing_code": grant["pairing_code"],
                    "host_id": rt.get("host_id").cloned().unwrap_or(Value::Null),
                    "started": false,
                    "engine": rt.get("engine").and_then(Value::as_str).unwrap_or("openbrowser-broker"),
                    "env_summary": shell_env.sanitized_summary(),
                }));
            }
        }
    }

    // A broker kept running from another extension id still owns the data folder and
    // rejects this extension's WebSocket origin. Stop it and start a broker for this id.
    if let Some(rt) = read_runtime_json(&data_dir) {
        let rt_ext = rt.get("extension_id").and_then(Value::as_str).unwrap_or("");
        let rt_host = rt
            .get("host")
            .and_then(Value::as_str)
            .unwrap_or("127.0.0.1");
        let rt_port = rt
            .get("port")
            .and_then(Value::as_u64)
            .and_then(|value| u16::try_from(value).ok());
        if rt_ext != ext_id && is_loopback_host(rt_host) {
            if let Some(p) = rt_port {
                if tcp_loopback_listening(rt_host, p) && !stop_stale_broker(&rt, rt_host, p) {
                    return Err(RuntimeError {
                        code: "broker_extension_mismatch",
                        message: "OpenBrowser is running for a different extension. Quit it and try again."
                            .into(),
                    });
                }
            }
        }
    }

    if tcp_loopback_listening(&host, port) {
        let grant = write_pairing_renewal(&data_dir, 120)?;
        return Ok(json!({
            "url": format!("ws://{host}:{port}"),
            "pairing_code": grant["pairing_code"],
            "host_id": Value::Null,
            "started": false,
            "engine": "detected",
            "env_summary": shell_env.sanitized_summary(),
        }));
    }

    // Spawn the local broker detached with the resolved cross-platform shell environment.
    let program = find_broker(&home, &shell_env).ok_or_else(|| RuntimeError {
        code: "runtime_not_installed",
        message: "OpenBrowser needs to be installed.".into(),
    })?;

    let ready_file = data_dir.join(format!("ready-{}.json", Uuid::new_v4()));
    let log_path = data_dir.join("broker-autostart.log");
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| format!("failed to open broker log: {e}"))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("failed to clone broker log handle: {e}"))?;

    let mut cmd = Command::new(&program);
    cmd.args([
        "--host",
        &host,
        "--port",
        &port.to_string(),
        "--data-dir",
        &data_dir.to_string_lossy(),
        "--extension-id",
        &ext_id,
        "--ready-file",
        &ready_file.to_string_lossy(),
    ]);
    if !is_real_home {
        cmd.args(["--harness-home", &home.to_string_lossy()]);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));

    // Propagate the resolved shell/OS environment (macOS ~/.zshrc, Linux configs, Windows Registry/PS).
    cmd.env_clear();
    for (k, v) in &shell_env.env {
        cmd.env(k, v);
    }
    cmd.env("PATH", shell_env.resolved_path());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        // A hidden console. Programs the broker starts share it, so no window flashes up.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch local broker {}: {e}", program.display()))?;

    let deadline = Instant::now() + Duration::from_secs(8);
    let mut ready_payload: Option<Value> = None;
    while Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            break;
        }
        if ready_file.exists() {
            if let Ok(text) = fs::read_to_string(&ready_file) {
                if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
                    ready_payload = Some(parsed);
                    break;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    let _ = fs::remove_file(&ready_file);

    if ready_payload.is_none() && log_reports_running_broker(&log_path) {
        return Err("OpenBrowser is already running.".into());
    }
    let ready = ready_payload.ok_or_else(|| {
        format!(
            "local broker did not become ready within 8s; inspect {}",
            log_path.display()
        )
    })?;
    let grant = write_pairing_renewal(&data_dir, 120)?;
    let ready_url = ready
        .get("url")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("ws://{host}:{port}"));

    Ok(json!({
        "url": ready_url,
        "pairing_code": grant["pairing_code"],
        "host_id": ready.get("host_id").cloned().unwrap_or(Value::Null),
        "pid": ready.get("pid").cloned().unwrap_or(Value::Null),
        "started": true,
        "engine": ready.get("engine").and_then(Value::as_str).unwrap_or("openbrowser-broker-rust"),
        "env_summary": shell_env.sanitized_summary(),
    }))
}

pub fn handle_native_request_with_caller(msg: &Value, caller_ext_id: Option<&str>) -> Value {
    let id = msg.get("id").and_then(Value::as_str);
    let msg_type = msg.get("type").and_then(Value::as_str).unwrap_or("");
    if msg.get("v").and_then(Value::as_u64) != Some(PROTOCOL_VERSION as u64) {
        return error_response(
            msg_type,
            id,
            "protocol version mismatch",
            "invalid_request",
            None,
        );
    }
    let payload = msg.get("payload").cloned().unwrap_or_else(|| json!({}));
    match msg_type {
        "native.ping" | "ping" => ok_response(
            msg_type,
            id,
            json!({
                "pong": true,
                "host": NATIVE_HOST_NAME,
                "engine": "openbrowser-native-host-rust",
                "protocol": PROTOCOL_VERSION,
                "pid": std::process::id(),
            }),
        ),
        "native.capabilities" => ok_response(
            msg_type,
            id,
            json!({
                "host": NATIVE_HOST_NAME,
                "framing": "chrome-native-messaging-4byte-le",
                "max_message_bytes": MAX_MESSAGE_BYTES,
                "protocol": PROTOCOL_VERSION,
                "supports": {
                    "broker_discovery": true,
                    "broker_autostart": true,
                    "shell_env_loader": true,
                    "origin_pinned_manifest": true,
                    "terminal_delegation": true,
                }
            }),
        ),
        "native.env_info" => {
            let home = std::env::var("OPENBROWSER_BROKER_HOME")
                .ok()
                .map(PathBuf::from)
                .or_else(dirs::home_dir)
                .unwrap_or_else(|| PathBuf::from("."));
            let is_real_home = dirs::home_dir().map(|h| h == home).unwrap_or(false);
            let snap = ShellEnvLoader::for_home(home, is_real_home).load();
            ok_response(msg_type, id, snap.sanitized_payload(200))
        }
        "native.ensure_runtime" => match ensure_runtime(&payload, caller_ext_id) {
            Ok(result) => ok_response(msg_type, id, result),
            Err(err) => error_response(msg_type, id, &err.message, err.code, None),
        },
        _ => error_response(
            msg_type,
            id,
            &format!("unsupported native host message type: {msg_type}"),
            "invalid_request",
            None,
        ),
    }
}

pub fn handle_native_request(msg: &Value) -> Value {
    handle_native_request_with_caller(msg, None)
}

fn main() {
    let args = Args::parse();
    if args.print_manifest
        || args.install_manifest.is_some()
        || args.install_user
        || args.manifest_dir.is_some()
    {
        let ext_ids = args.extension_id;
        if ext_ids.is_empty() {
            eprintln!("--extension-id is required to generate a native messaging manifest");
            std::process::exit(2);
        }
        let bin = args
            .binary_path
            .or_else(|| std::env::current_exe().ok())
            .unwrap_or_else(|| PathBuf::from("/usr/local/bin/openbrowser-native-host"));
        let manifest = build_native_manifest_for_ids(&ext_ids, &bin.to_string_lossy())
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            });
        let text = serde_json::to_string_pretty(&manifest).unwrap() + "\n";
        let mut installed_paths: Vec<String> = Vec::new();
        if let Some(target) = args.install_manifest {
            if let Some(parent) = target.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(e) = fs::write(&target, &text) {
                eprintln!("failed to write manifest to {}: {e}", target.display());
                std::process::exit(1);
            }
            installed_paths.push(target.to_string_lossy().to_string());
        }
        if let Some(dir) = args.manifest_dir {
            let target = dir.join(format!("{NATIVE_HOST_NAME}.json"));
            let _ = fs::create_dir_all(&dir);
            if let Err(e) = fs::write(&target, &text) {
                eprintln!("failed to write manifest to {}: {e}", target.display());
                std::process::exit(1);
            }
            installed_paths.push(target.to_string_lossy().to_string());
        }
        if args.install_user {
            let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
            match install_user_manifests(
                &ext_ids,
                &bin.to_string_lossy(),
                &home,
                std::env::consts::OS,
                &args.browser,
            ) {
                Ok(paths) => installed_paths.extend(paths),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            }
        }
        if args.print_manifest {
            print!("{text}");
        } else if !installed_paths.is_empty() {
            println!(
                "{}",
                json!({
                    "ok": true,
                    "host": NATIVE_HOST_NAME,
                    "extension_ids": ext_ids,
                    "binary": bin.to_string_lossy(),
                    "manifests": installed_paths,
                })
            );
        }
        return;
    }

    let caller_ext_id = extract_extension_id_from_args(&args.caller_args);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    loop {
        match read_native_message(&mut reader) {
            Ok(Some(msg)) => {
                let resp = handle_native_request_with_caller(&msg, caller_ext_id.as_deref());
                if write_native_message(&mut writer, &resp).is_err() {
                    break;
                }
            }
            Ok(None) => break,
            Err(err) => {
                let resp =
                    error_response("native", None, &err.to_string(), "invalid_request", None);
                let _ = write_native_message(&mut writer, &resp);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openbrowser_broker_core::native_manifest::native_manifest_dirs;
    use std::io::Cursor;

    #[test]
    fn roundtrip_4byte_le_framing() {
        let mut buf = Vec::new();
        let req = json!({"v": 1, "type": "native.ping", "id": "req-1"});
        write_native_message(&mut buf, &req).unwrap();
        let mut cursor = Cursor::new(buf);
        let decoded = read_native_message(&mut cursor).unwrap().unwrap();
        assert_eq!(decoded["type"], "native.ping");
        let resp = handle_native_request(&decoded);
        assert_eq!(resp["type"], "native.ping.ok");
        assert_eq!(resp["payload"]["pong"], true);
    }

    #[test]
    fn manifest_pins_every_extension_origin() {
        let ids = vec![
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(),
        ];
        let m =
            build_native_manifest_for_ids(&ids, "/usr/local/bin/openbrowser-native-host").unwrap();
        assert_eq!(
            m["allowed_origins"],
            json!([
                "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/",
                "chrome-extension://bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/"
            ])
        );
        let bad = vec!["bad-id".to_string()];
        assert!(
            build_native_manifest_for_ids(&bad, "/usr/local/bin/openbrowser-native-host").is_err()
        );
    }

    #[test]
    fn pid_check_rejects_a_foreign_process() {
        assert!(!pid_is_openbrowser_broker(std::process::id()));
    }

    #[cfg(unix)]
    #[test]
    fn pid_check_matches_a_broker_command_line() {
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("openbrowser-broker");
        // Run the fake pathname through sh so no file is executed right after a
        // write (ETXTBSY under a multithreaded test runner) and the command line
        // keeps the broker pathname on Linux and macOS alike.
        fs::write(&fake, "while true; do sleep 1; done\n").unwrap();
        let mut child = Command::new("/bin/sh").arg(&fake).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let matched = pid_is_openbrowser_broker(child.id());
        let _ = child.kill();
        let _ = child.wait();
        assert!(matched);
    }

    #[test]
    fn resolves_platform_manifest_dirs() {
        let home = PathBuf::from("/Users/test");
        let mac = native_manifest_dirs(&home, "macos", "all");
        assert!(mac
            .iter()
            .any(|p| p.ends_with("Google/Chrome/NativeMessagingHosts")));
        let lin = native_manifest_dirs(&home, "linux", "all");
        assert!(lin
            .iter()
            .any(|p| p.ends_with("google-chrome/NativeMessagingHosts")));
        let win = native_manifest_dirs(&home, "windows", "all");
        assert!(win
            .iter()
            .any(|p| p.ends_with("OpenBrowser/NativeMessagingHosts")));
    }
}
