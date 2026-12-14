#![cfg(unix)]

use serde_json::{json, Value};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

const RESPONSE_LIMIT: usize = 8 * 1024 * 1024;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = Path::new("/tmp").join(format!(
            "ob-native-{}-{}-{}",
            tag,
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_openbrowser-ai"))
}

fn installed_binary(dir: &Path) -> PathBuf {
    let destination = dir.join("openbrowser-ai");
    fs::copy(binary(), &destination).unwrap();
    fs::set_permissions(&destination, fs::Permissions::from_mode(0o755)).unwrap();
    destination
}

fn write_backend(dir: &Path) -> PathBuf {
    let backend = dir.join("openbrowser-ai-py");
    let script = r#"#!/usr/bin/env python3
import json, os, sys
data = {
    "argv": [os.fsencode(arg).hex() for arg in sys.argv],
    "stdin": sys.stdin.buffer.read().hex(),
    "cwd": os.getcwd(),
    "test_env": os.environ.get("OB_TEST"),
}
with open(os.environ["OB_MARKER"], "w", encoding="utf-8") as handle:
    json.dump(data, handle)
sys.exit(int(os.environ.get("OB_EXIT", "0")))
"#;
    fs::write(&backend, script).unwrap();
    fs::set_permissions(&backend, fs::Permissions::from_mode(0o755)).unwrap();
    backend
}

fn args(values: &[&str]) -> Vec<OsString> {
    values.iter().map(OsString::from).collect()
}

fn line(value: Value) -> Vec<u8> {
    let mut bytes = value.to_string().into_bytes();
    bytes.push(b'\n');
    bytes
}

struct Peer {
    count: Arc<AtomicUsize>,
    handle: JoinHandle<Vec<u8>>,
}

fn serve_once(socket: &Path, response: Option<Vec<u8>>, delay: Duration) -> Peer {
    let listener = UnixListener::bind(socket).unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let accepted = count.clone();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        accepted.fetch_add(1, Ordering::SeqCst);
        let mut request = Vec::new();
        let mut buffer = [0_u8; 4096];
        loop {
            let read = stream.read(&mut buffer).unwrap();
            if read == 0 {
                break;
            }
            request.extend_from_slice(&buffer[..read]);
            if request.contains(&b'\n') {
                break;
            }
        }
        if !delay.is_zero() {
            thread::sleep(delay);
        }
        if let Some(bytes) = response {
            let _ = stream.write_all(&bytes);
            let _ = stream.flush();
            // Keep the stream open while the client reads. Dropping it immediately
            // can surface EINVAL on macOS x86_64 under load.
            thread::sleep(Duration::from_millis(10));
        }
        request
    });
    Peer { count, handle }
}

fn listener(socket: &Path) -> UnixListener {
    UnixListener::bind(socket).unwrap()
}

fn assert_no_connection(listener: &UnixListener) {
    listener.set_nonblocking(true).unwrap();
    match listener.accept() {
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
        other => panic!("unexpected socket connection: {other:?}"),
    }
}

fn retry_busy<T>(mut action: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    for attempt in 0..20 {
        match action() {
            Err(error)
                if error.kind() == std::io::ErrorKind::ExecutableFileBusy && attempt < 19 =>
            {
                thread::sleep(Duration::from_millis(10));
            }
            result => return result,
        }
    }
    unreachable!("the retry loop returns on the final attempt")
}

fn run_native(
    executable: &Path,
    home: &Path,
    socket: Option<&Path>,
    arguments: &[OsString],
    stdin: Option<&[u8]>,
    extra_env: &[(&str, &str)],
) -> Output {
    let mut command = Command::new(executable);
    command
        .current_dir(home)
        .env("HOME", home)
        .env_remove("OPENBROWSER_SOCKET")
        .env("OPENBROWSER_CONNECT_TIMEOUT", "0.2")
        .env("OPENBROWSER_READ_TIMEOUT", "1.0")
        .env_remove("OPENBROWSER_DAEMON_START_TIMEOUT")
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONSTARTUP")
        .env_remove("PYTHONEXECUTABLE")
        .env_remove("PYTHONSAFEPATH")
        .env_remove("PYTHONUSERBASE");
    if let Some(path) = socket {
        command.env("OPENBROWSER_SOCKET", path);
    }
    for (key, value) in extra_env {
        command.env(key, value);
    }
    command.args(arguments);
    match stdin {
        Some(bytes) => {
            let mut child = retry_busy(|| {
                command
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
            })
            .unwrap();
            child.stdin.take().unwrap().write_all(bytes).unwrap();
            child.wait_with_output().unwrap()
        }
        None => retry_busy(|| {
            command
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
        })
        .unwrap(),
    }
}

fn marker(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn fast_success_sends_exact_request_and_prints_output() {
    let temp = TempDir::new("success");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let code = "print(\"café\\t雪\")\nprint('line2')";
    let peer = serve_once(
        &socket,
        Some(line(json!({
            "id": 1,
            "success": true,
            "output": "雪\nline2"
        }))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", code]),
        None,
        &[],
    );

    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "雪\nline2\n");
    assert!(output.stderr.is_empty(), "{output:?}");
    let request = peer.handle.join().unwrap();
    assert!(request.ends_with(b"\n"));
    let value: Value = serde_json::from_slice(&request).unwrap();
    assert_eq!(value["id"], 1);
    assert_eq!(value["action"], "execute");
    assert_eq!(value["code"], code);
    assert_eq!(peer.count.load(Ordering::SeqCst), 1);
}

#[test]
fn empty_output_prints_nothing() {
    let temp = TempDir::new("empty");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({"id": 1, "success": true, "output": ""}))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[],
    );

    assert!(output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let _ = peer.handle.join().unwrap();
}

#[test]
fn daemon_failure_preserves_output_code_and_hint() {
    let temp = TempDir::new("failure");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({
            "id": 1,
            "success": false,
            "output": "partial",
            "error": "failed",
            "error_code": "x",
            "hint": "inspect"
        }))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "raise SystemExit(1)"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "partial\nError code: x\nHint: inspect\n"
    );
    let _ = peer.handle.join().unwrap();
}

#[test]
fn daemon_failure_with_null_code_omits_error_code_line() {
    let temp = TempDir::new("null-code");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({
            "id": 1,
            "success": false,
            "output": "partial",
            "error": "failed",
            "error_code": null
        }))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "raise SystemExit(1)"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stderr), "partial\n");
    let _ = peer.handle.join().unwrap();
}

#[test]
fn id_zero_daemon_failure_is_typed_not_invalid() {
    let temp = TempDir::new("id-zero");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({
            "id": 0,
            "success": false,
            "output": "",
            "error": "boom",
            "error_code": "daemon_request_failed",
            "hint": null
        }))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "boom\nError code: daemon_request_failed\n"
    );
    let _ = peer.handle.join().unwrap();
}

#[test]
fn malformed_response_fails_closed() {
    let temp = TempDir::new("malformed");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(&socket, Some(b"not-json\n".to_vec()), Duration::ZERO);

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("Error code: daemon_invalid_response"));
    let _ = peer.handle.join().unwrap();
}

#[test]
fn partial_json_without_newline_is_accepted() {
    let temp = TempDir::new("partial-eof");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(br#"{"id":1,"success":true,"output":"ok"}"#.to_vec()),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "print('ok')"]),
        None,
        &[],
    );

    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "ok\n");
    let _ = peer.handle.join().unwrap();
}

#[test]
fn read_timeout_matches_python_message() {
    let temp = TempDir::new("timeout");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({"id": 1, "success": true, "output": "late"}))),
        Duration::from_millis(300),
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[("OPENBROWSER_READ_TIMEOUT", "0.1")],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Daemon did not respond within 0.1s"),
        "{stderr}"
    );
    assert!(stderr.contains("Error code: daemon_timeout"), "{stderr}");
    assert!(stderr.contains("The code may still be running"), "{stderr}");
    let _ = peer.handle.join().unwrap();
}

#[test]
fn connection_lost_after_write_is_terminal_and_never_falls_back() {
    let temp = TempDir::new("lost");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(&socket, None, Duration::ZERO);

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("Error code: daemon_connection_lost"));
    assert!(
        !marker_path.exists(),
        "native fell back after a write attempt"
    );
    let _ = peer.handle.join().unwrap();
    assert_eq!(peer.count.load(Ordering::SeqCst), 1);
}

fn python_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(python) = std::env::var_os("OPENBROWSER_TEST_PYTHON") {
        candidates.push(PathBuf::from(python));
    }
    if let Some(venv) = std::env::var_os("VIRTUAL_ENV") {
        candidates.push(PathBuf::from(venv).join("bin").join("python"));
    }
    if let Ok(output) = Command::new("uv").args(["python", "dir"]).output() {
        if output.status.success() {
            let root = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
            if let Ok(entries) = fs::read_dir(root) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if name.starts_with("cpython-3.12") {
                        candidates.push(entry.path().join("bin").join("python3.12"));
                    }
                }
            }
        }
    }
    if let Some(root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(4) {
        candidates.push(root.join(".venv").join("bin").join("python"));
    }
    for candidate in ["python3.12", "python3.11", "python3"] {
        candidates.push(PathBuf::from(candidate));
    }
    candidates
}

fn make_fake_venv(temp: &Path) -> PathBuf {
    for python in python_candidates() {
        let venv = temp.join("venv");
        let _ = fs::remove_dir_all(&venv);
        let output = Command::new(&python)
            .arg("-m")
            .arg("venv")
            .arg("--without-pip")
            .arg(&venv)
            .output();
        let Ok(output) = output else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let interpreter = venv.join("bin").join("python3");
        let supported = Command::new(&interpreter)
            .args([
                "-c",
                "import site, sys; print(site.getsitepackages()[0]); raise SystemExit(0 if sys.version_info >= (3, 11) else 1)",
            ])
            .output();
        let Ok(supported) = supported else {
            continue;
        };
        if !supported.status.success() {
            continue;
        }
        let site = String::from_utf8_lossy(&supported.stdout)
            .trim()
            .to_string();
        let probe = PathBuf::from(&site).join("openbrowser_probe.py");
        if fs::write(&probe, "").is_err() {
            continue;
        }
        let imported = Command::new(&interpreter)
            .args(["-P", "-c", "import openbrowser_probe"])
            .output();
        let _ = fs::remove_file(&probe);
        if !imported
            .map(|output| output.status.success())
            .unwrap_or(false)
        {
            continue;
        }
        let package = PathBuf::from(site).join("openbrowser");
        fs::create_dir_all(package.join("daemon")).unwrap();
        fs::write(package.join("__init__.py"), "").unwrap();
        fs::write(package.join("daemon").join("__init__.py"), "").unwrap();
        fs::write(
            package.join("daemon").join("server.py"),
            r#"import json, os, socket, time
path = os.environ["OPENBROWSER_SOCKET"]
try:
    os.unlink(path)
except FileNotFoundError:
    pass
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(path)
server.listen(1)
prewarm_marker = os.environ.get("OB_PREWARM_MARKER")
if prewarm_marker:
    with open(prewarm_marker, "w", encoding="utf-8") as handle:
        handle.write(os.environ.get("OPENBROWSER_DAEMON_PREWARM", ""))
conn, _ = server.accept()
data = b""
while not data.endswith(b"\n"):
    chunk = conn.recv(4096)
    if not chunk:
        break
    data += chunk
conn.sendall(json.dumps({"id": 1, "success": True, "output": "bootstrapped"}).encode() + b"\n")
# Keep the stream open while the native client reads. Closing immediately can
# surface EINVAL on macOS x86_64 under load, the same race documented in serve_once.
time.sleep(0.02)
conn.close()
server.close()
"#,
        )
        .unwrap();
        return interpreter;
    }
    panic!(
        "no working Python >=3.11 found for the native bootstrap test; set OPENBROWSER_TEST_PYTHON"
    );
}

fn write_venv_backend(dir: &Path, interpreter: &Path, marker: &Path) {
    let backend = dir.join("openbrowser-ai-py");
    let script = format!(
        "#!{}\nimport os\nopen({:?}, 'w').write('fallback')\n",
        interpreter.display(),
        marker.display()
    );
    fs::write(&backend, script).unwrap();
    fs::set_permissions(&backend, fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn cold_connect_failure_bootstraps_absolute_python_and_executes_once() {
    let temp = TempDir::new("bootstrap-ok");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    let interpreter = make_fake_venv(temp.path());
    write_venv_backend(temp.path(), &interpreter, &marker_path);
    let socket = temp.path().join("daemon.sock");

    let prewarm_marker = temp.path().join("prewarm.txt");
    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "print(1)"]),
        None,
        &[
            ("OB_MARKER", marker_path.to_str().unwrap()),
            ("OB_PREWARM_MARKER", prewarm_marker.to_str().unwrap()),
        ],
    );

    let log = temp.path().join("daemon.log");
    let log_text = fs::read_to_string(&log).unwrap_or_default();
    assert!(
        output.status.success(),
        "{output:?} marker={} log={log_text}",
        marker_path.exists()
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("bootstrapped"),
        "{output:?} marker={} log={log_text}",
        marker_path.exists()
    );
    assert!(!marker_path.exists(), "native used the Python fallback");
    assert_eq!(
        fs::read_to_string(&prewarm_marker).unwrap_or_default(),
        "1",
        "bootstrap daemon must run with OPENBROWSER_DAEMON_PREWARM=1"
    );
    assert!(log.exists());
    assert_eq!(
        fs::metadata(&log).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn bootstrap_excludes_cwd_modules_from_python_imports() {
    let temp = TempDir::new("bootstrap-safe-path");
    let executable = installed_binary(temp.path());
    let fallback = temp.path().join("backend.json");
    let poison = temp.path().join("cwd-module-ran");
    let interpreter = make_fake_venv(temp.path());
    write_venv_backend(temp.path(), &interpreter, &fallback);
    fs::write(
        temp.path().join("json.py"),
        format!(
            "open({:?}, 'w').write('untrusted cwd import')\nraise RuntimeError('cwd json imported')\n",
            poison.display()
        ),
    )
    .unwrap();
    let socket = temp.path().join("daemon.sock");

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[],
    );

    assert!(!poison.exists(), "bootstrap executed a cwd module");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "bootstrapped\n");
    assert!(!fallback.exists(), "bootstrap used the Python fallback");
}

#[test]
fn cwd_openbrowser_shadow_delegates_before_bootstrap() {
    let temp = TempDir::new("bootstrap-shadow");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    let interpreter = make_fake_venv(temp.path());
    write_venv_backend(temp.path(), &interpreter, &marker_path);
    let shadow = temp.path().join("openbrowser");
    fs::create_dir_all(&shadow).unwrap();
    fs::write(shadow.join("__init__.py"), "").unwrap();
    let socket = temp.path().join("daemon.sock");

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "print(1)"]),
        None,
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    assert!(output.status.success(), "{output:?}");
    assert!(
        marker_path.exists(),
        "native bypassed the cwd shadow fallback"
    );
    assert!(!socket.exists(), "bootstrap spawned despite cwd shadow");
}

#[test]
fn connect_failure_delegates_before_sending() {
    let temp = TempDir::new("connect-fail");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let missing = temp.path().join("missing.sock");

    let output = run_native(
        &executable,
        temp.path(),
        Some(&missing),
        &args(&["-c", "print(1)"]),
        None,
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    assert!(output.status.success(), "{output:?}");
    let data = marker(&marker_path);
    let argv: Vec<String> = data["argv"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap().to_string())
        .collect();
    assert_eq!(argv[1], hex("-c"));
    assert_eq!(argv[2], hex("print(1)"));
}

#[test]
fn unsupported_argv_delegates_before_connect() {
    let temp = TempDir::new("unsupported");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let socket = temp.path().join("daemon.sock");
    let socket_listener = listener(&socket);

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["--version"]),
        None,
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    assert!(output.status.success(), "{output:?}");
    assert!(marker_path.exists());
    assert_no_connection(&socket_listener);
}

#[test]
fn dash_stdin_delegates_untouched_before_read_or_connect() {
    let temp = TempDir::new("stdin");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let socket = temp.path().join("daemon.sock");
    let socket_listener = listener(&socket);
    let stdin = b"  print('stdin')\n\xc3\xa9  ";

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "-"]),
        Some(stdin),
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    assert!(output.status.success(), "{output:?}");
    let data = marker(&marker_path);
    assert_eq!(data["stdin"], hex_bytes(stdin));
    assert_no_connection(&socket_listener);
}

#[test]
fn non_utf8_argv_delegates_untouched() {
    let temp = TempDir::new("non-utf8");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let socket = temp.path().join("daemon.sock");
    let socket_listener = listener(&socket);
    let arguments = vec![
        OsString::from("-c"),
        OsString::from(OsStr::from_bytes(b"print('\xff')")),
    ];

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &arguments,
        None,
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    assert!(output.status.success(), "{output:?}");
    let data = marker(&marker_path);
    let argv: Vec<String> = data["argv"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap().to_string())
        .collect();
    assert!(argv[2].contains("ff"));
    assert_no_connection(&socket_listener);
}

#[test]
fn dash_mcp_and_extra_arguments_delegate_untouched() {
    let temp = TempDir::new("delegate-shapes");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let socket = temp.path().join("daemon.sock");
    let socket_listener = listener(&socket);

    for arguments in [
        args(&["-c", "--mcp"]),
        args(&["-c", "print(1)", "extra"]),
        args(&["--prompt", "-c", "print(1)"]),
    ] {
        let output = run_native(
            &executable,
            temp.path(),
            Some(&socket),
            &arguments,
            None,
            &[("OB_MARKER", marker_path.to_str().unwrap())],
        );
        assert!(output.status.success(), "{output:?}");
        assert!(marker_path.exists());
        let _ = fs::remove_file(&marker_path);
    }

    assert_no_connection(&socket_listener);
}

#[test]
fn missing_backend_does_not_search_path() {
    let temp = TempDir::new("missing-backend");
    let executable = installed_binary(temp.path());
    let path_dir = temp.path().join("path");
    fs::create_dir(&path_dir).unwrap();
    let fake_marker = temp.path().join("path-backend.json");
    let fake = path_dir.join("openbrowser-ai-py");
    fs::write(
        &fake,
        format!(
            "#!/bin/sh\nprintf 'executed' > '{}'\nexit 0\n",
            fake_marker.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&fake, fs::Permissions::from_mode(0o755)).unwrap();
    let existing_path = std::env::var("PATH").unwrap_or_default();

    let output = run_native(
        &executable,
        temp.path(),
        None,
        &args(&["--version"]),
        None,
        &[("PATH", &format!("{}:{}", path_dir.display(), existing_path))],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("openbrowser-ai-py"));
    assert!(
        !fake_marker.exists(),
        "native searched PATH for the backend"
    );
}

#[test]
fn fallback_preserves_arguments_environment_cwd_and_exit_status() {
    let temp = TempDir::new("fallback-env");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());

    let output = run_native(
        &executable,
        temp.path(),
        None,
        &args(&["--version", "extra"]),
        None,
        &[
            ("OB_MARKER", marker_path.to_str().unwrap()),
            ("OB_TEST", "value"),
            ("OB_EXIT", "7"),
        ],
    );

    assert_eq!(output.status.code(), Some(7), "{output:?}");
    let data = marker(&marker_path);
    assert_eq!(data["test_env"], "value");
    let expected_cwd = temp.path().canonicalize().unwrap();
    assert_eq!(data["cwd"], expected_cwd.to_str().unwrap());
    let argv: Vec<String> = data["argv"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap().to_string())
        .collect();
    assert_eq!(argv[1], hex("--version"));
    assert_eq!(argv[2], hex("extra"));
}

#[test]
fn oversized_response_fails_closed() {
    let temp = TempDir::new("oversized");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let output_text = "x".repeat(RESPONSE_LIMIT + 1);
    let peer = serve_once(
        &socket,
        Some(line(
            json!({"id": 1, "success": true, "output": output_text}),
        )),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("daemon_response_too_large"));
    let _ = peer.handle.join().unwrap();
}

#[test]
fn default_socket_and_tilde_expansion_work() {
    let temp = TempDir::new("default-socket");
    let executable = installed_binary(temp.path());
    let daemon_dir = temp.path().join(".openbrowser");
    fs::create_dir(&daemon_dir).unwrap();
    let default_socket = daemon_dir.join("daemon.sock");
    let peer = serve_once(
        &default_socket,
        Some(line(json!({"id": 1, "success": true, "output": "default"}))),
        Duration::ZERO,
    );
    let output = run_native(
        &executable,
        temp.path(),
        None,
        &args(&["-c", "pass"]),
        None,
        &[],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "default\n");
    let _ = peer.handle.join().unwrap();

    let tilde_socket = temp.path().join("tilde.sock");
    let peer = serve_once(
        &tilde_socket,
        Some(line(json!({"id": 1, "success": true, "output": "tilde"}))),
        Duration::ZERO,
    );
    let output = run_native(
        &executable,
        temp.path(),
        Some(Path::new("~/tilde.sock")),
        &args(&["-c", "pass"]),
        None,
        &[],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "tilde\n");
    let _ = peer.handle.join().unwrap();
}

#[test]
fn nan_read_timeout_clamps_to_minimum() {
    let temp = TempDir::new("nan-timeout");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({"id": 1, "success": true, "output": "late"}))),
        Duration::from_millis(250),
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[("OPENBROWSER_READ_TIMEOUT", "nan")],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("within 0.05s"));
    let _ = peer.handle.join().unwrap();
}

#[test]
fn unsupported_timeout_parsing_delegates() {
    let temp = TempDir::new("timeout-delegate");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let socket = temp.path().join("daemon.sock");
    let socket_listener = listener(&socket);

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[
            ("OB_MARKER", marker_path.to_str().unwrap()),
            ("OPENBROWSER_READ_TIMEOUT", "1_0"),
        ],
    );

    assert!(output.status.success(), "{output:?}");
    assert!(marker_path.exists());
    assert_no_connection(&socket_listener);
}

#[test]
fn invalid_timeout_uses_default_without_fallback() {
    let temp = TempDir::new("timeout-default");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({"id": 1, "success": true, "output": "ok"}))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[
            ("OB_MARKER", marker_path.to_str().unwrap()),
            ("OPENBROWSER_READ_TIMEOUT", "invalid"),
        ],
    );

    assert!(output.status.success(), "{output:?}");
    assert!(!marker_path.exists(), "invalid timeout should not delegate");
    let _ = peer.handle.join().unwrap();
}

#[test]
fn recursion_guard_rejects_backend_that_is_the_native_binary() {
    let temp = TempDir::new("recursion");
    let executable = installed_binary(temp.path());
    let backend = temp.path().join("openbrowser-ai-py");
    std::os::unix::fs::symlink(&executable, &backend).unwrap();

    let output = run_native(
        &executable,
        temp.path(),
        None,
        &args(&["--version"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("fallback"));
}

fn hex(value: &str) -> String {
    hex_bytes(value.as_bytes())
}

fn hex_bytes(value: &[u8]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn success_with_mismatched_id_is_invalid() {
    let temp = TempDir::new("id-mismatch");
    let executable = installed_binary(temp.path());
    for response_id in [0, 2] {
        let socket = temp.path().join(format!("daemon-{response_id}.sock"));
        let peer = serve_once(
            &socket,
            Some(line(json!({
                "id": response_id,
                "success": true,
                "output": "unexpected"
            }))),
            Duration::ZERO,
        );
        let output = run_native(
            &executable,
            temp.path(),
            Some(&socket),
            &args(&["-c", "pass"]),
            None,
            &[],
        );
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("daemon_invalid_response"));
        let _ = peer.handle.join().unwrap();
    }
}

#[test]
fn failure_with_mismatched_id_is_invalid() {
    let temp = TempDir::new("failure-id-mismatch");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({
            "id": 2,
            "success": false,
            "output": "partial",
            "error": "failed"
        }))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["-c", "pass"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("daemon_invalid_response"));
    let _ = peer.handle.join().unwrap();
}

#[test]
fn copied_native_backend_is_rejected_before_exec() {
    let temp = TempDir::new("copied-backend");
    let executable = installed_binary(temp.path());
    let backend = temp.path().join("openbrowser-ai-py");
    fs::copy(&executable, &backend).unwrap();
    fs::set_permissions(&backend, fs::Permissions::from_mode(0o755)).unwrap();

    let output = run_native(
        &executable,
        temp.path(),
        None,
        &args(&["--version"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("script"), "{stderr}");
}

#[test]
fn hardlinked_native_backend_is_rejected_before_exec() {
    let temp = TempDir::new("hardlink-backend");
    let executable = installed_binary(temp.path());
    let backend = temp.path().join("openbrowser-ai-py");
    fs::hard_link(&executable, &backend).unwrap();

    let output = run_native(
        &executable,
        temp.path(),
        None,
        &args(&["--version"]),
        None,
        &[],
    );

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("same file"), "{stderr}");
}

#[test]
fn macho_and_elf_backend_magic_are_rejected() {
    let temp = TempDir::new("native-magic");
    let executable = installed_binary(temp.path());
    for (name, magic) in [
        ("macho", vec![0xcf, 0xfa, 0xed, 0xfe, 0x00]),
        ("elf", vec![0x7f, 0x45, 0x4c, 0x46, 0x00]),
    ] {
        let backend = temp.path().join("openbrowser-ai-py");
        write_executable(&backend, &magic);
        let output = run_native(
            &executable,
            temp.path(),
            None,
            &args(&["--version"]),
            None,
            &[],
        );
        assert_eq!(output.status.code(), Some(1), "{name}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("script"),
            "{name}: {output:?}"
        );
        fs::remove_file(&backend).unwrap();
    }
}

#[test]
fn shell_shebang_with_spaces_is_accepted() {
    let temp = TempDir::new("shell-shebang");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("shell-marker");
    let backend = temp.path().join("openbrowser-ai-py");
    write_executable(
        &backend,
        b"#!/bin/sh -e\nprintf 'executed' > \"$OB_MARKER\"\nexit 0\n",
    );

    let output = run_native(
        &executable,
        temp.path(),
        None,
        &args(&["--version"]),
        None,
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    assert!(output.status.success(), "{output:?}");
    assert!(marker_path.exists());
    assert_eq!(fs::read_to_string(marker_path).unwrap(), "executed");
}

#[test]
fn daemon_reset_sends_reset_request_and_prints_output() {
    let temp = TempDir::new("daemon-reset-ok");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let socket = temp.path().join("daemon.sock");
    let expected = r#"{"message":"Session reset","browser":{"phase":"stopped"}}"#;
    let peer = serve_once(
        &socket,
        Some(line(json!({
            "id": 1,
            "success": true,
            "output": expected,
            "error": null
        }))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["daemon", "reset"]),
        None,
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    let request = peer.handle.join().unwrap();
    let value: Value = serde_json::from_slice(&request).unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        format!("{expected}\n")
    );
    assert_eq!(value["action"], "reset");
    assert_eq!(value["id"], 1);
    assert!(!marker_path.exists());
}

#[test]
fn daemon_reset_empty_output_prints_default_session_reset() {
    let temp = TempDir::new("daemon-reset-empty");
    let executable = installed_binary(temp.path());
    let socket = temp.path().join("daemon.sock");
    let peer = serve_once(
        &socket,
        Some(line(json!({
            "id": 1,
            "success": true,
            "output": "",
            "error": null
        }))),
        Duration::ZERO,
    );

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["daemon", "reset"]),
        None,
        &[],
    );

    let request = peer.handle.join().unwrap();
    let value: Value = serde_json::from_slice(&request).unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "Session reset\n");
    assert_eq!(value["action"], "reset");
}

#[test]
fn cold_daemon_reset_does_not_bootstrap_a_new_daemon() {
    let temp = TempDir::new("reset-no-bootstrap");
    let executable = installed_binary(temp.path());
    let fallback = temp.path().join("backend.json");
    let interpreter = make_fake_venv(temp.path());
    write_venv_backend(temp.path(), &interpreter, &fallback);
    let socket = temp.path().join("daemon.sock");

    let output = run_native(
        &executable,
        temp.path(),
        Some(&socket),
        &args(&["daemon", "reset"]),
        None,
        &[],
    );

    assert!(output.status.success(), "{output:?}");
    assert!(fallback.exists(), "cold reset started a new native daemon");
    assert!(!socket.exists(), "cold reset created a daemon socket");
    assert!(!temp.path().join("daemon.log").exists());
}

#[test]
fn daemon_reset_connect_failure_delegates_to_python() {
    let temp = TempDir::new("daemon-reset-fallback");
    let executable = installed_binary(temp.path());
    let marker_path = temp.path().join("backend.json");
    write_backend(temp.path());
    let missing_socket = temp.path().join("missing.sock");

    let output = run_native(
        &executable,
        temp.path(),
        Some(&missing_socket),
        &args(&["daemon", "reset"]),
        None,
        &[("OB_MARKER", marker_path.to_str().unwrap())],
    );

    assert!(output.status.success(), "{output:?}");
    assert!(marker_path.exists());
    let data = marker(&marker_path);
    let argv: Vec<String> = data["argv"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            let hex = item.as_str().unwrap();
            let bytes: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect();
            String::from_utf8(bytes).unwrap()
        })
        .collect();
    assert_eq!(argv[1], "daemon");
    assert_eq!(argv[2], "reset");
}

fn write_executable(path: &Path, contents: &[u8]) {
    fs::write(path, contents).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}
