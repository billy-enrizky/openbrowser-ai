#![cfg(unix)]

use openbrowser_native_client::actions::{process_start_time, MARKER_SCHEMA};
use openbrowser_native_client::canonical::canonical_sha256;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_openbrowser-ai"))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = Path::new("/tmp").join(format!(
            "ob-dispatch-{}-{}-{}",
            tag,
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_line(stream: &mut UnixStream, value: &Value) {
    let mut bytes = value.to_string().into_bytes();
    bytes.push(b'\n');
    let _ = stream.write_all(&bytes);
    let _ = stream.flush();
}

fn read_request<R: Read>(stream: &mut R) -> Option<Value> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let read = match stream.read(&mut chunk) {
            Ok(read) => read,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.contains(&b'\n') {
            let text = String::from_utf8_lossy(&buffer);
            return serde_json::from_str(text.trim()).ok();
        }
    }
}

struct InterruptOnceReader {
    frame: Vec<u8>,
    offset: usize,
    interrupted: bool,
}

impl Read for InterruptOnceReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if !self.interrupted {
            self.interrupted = true;
            return Err(std::io::Error::from(ErrorKind::Interrupted));
        }
        let remaining = &self.frame[self.offset..];
        if remaining.is_empty() {
            return Ok(0);
        }
        let count = remaining.len().min(buffer.len());
        buffer[..count].copy_from_slice(&remaining[..count]);
        self.offset += count;
        Ok(count)
    }
}

#[test]
fn read_request_retries_interrupted_reads() {
    let mut reader = InterruptOnceReader {
        frame: b"{\"id\":1,\"action\":\"execute\"}\n".to_vec(),
        offset: 0,
        interrupted: false,
    };
    let request = read_request(&mut reader).expect("request after EINTR");
    assert_eq!(request["action"], "execute");
}

#[test]
fn accepted_connection_waits_for_request_bytes() {
    let temp = TempDir::new("slow-request");
    let socket = temp.path().join("daemon.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut client = UnixStream::connect(&socket).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let (accepted, _) = listener.accept().unwrap();
    let responder = FakeResponder {
        count: Arc::new(AtomicUsize::new(0)),
        nonce: "slow-request".to_string(),
        delay: Duration::ZERO,
        identity_delay: Duration::ZERO,
        pid: std::process::id(),
        binary_sha: binary_sha(),
        spec_sha: "a".repeat(64),
    };
    let server = thread::spawn(move || handle_connection(accepted, &responder));
    thread::sleep(Duration::from_millis(50));
    write_line(&mut client, &json!({"id": 0, "action": "identity"}));
    let mut line = String::new();
    BufReader::new(&mut client).read_line(&mut line).unwrap();
    server.join().unwrap();
    let response: Value = serde_json::from_str(line.trim()).expect("identity response");
    assert_eq!(response["success"], true);
    let output: Value =
        serde_json::from_str(response["output"].as_str().unwrap()).expect("identity output");
    assert_eq!(output["pid"], std::process::id());
    assert_eq!(output["nonce"], "slow-request");
}

fn handle_connection(mut stream: UnixStream, responder: &FakeResponder) {
    if stream.set_nonblocking(false).is_err() {
        return;
    }
    let Some(request) = read_request(&mut stream) else {
        return;
    };
    let action = request
        .get("action")
        .and_then(|item| item.as_str())
        .unwrap_or("");
    match action {
        "identity" => {
            if !responder.identity_delay.is_zero() {
                thread::sleep(responder.identity_delay);
            }
            let output = json!({
                "pid": responder.pid,
                "nonce": responder.nonce,
                "binary_sha256": responder.binary_sha,
                "spec_sha256": responder.spec_sha,
            });
            write_line(
                &mut stream,
                &json!({"id": 0, "success": true, "output": output.to_string()}),
            );
        }
        "execute" => {
            responder.count.fetch_add(1, Ordering::SeqCst);
            if !responder.delay.is_zero() {
                thread::sleep(responder.delay);
            }
            let output = json!({"ok": true, "download": {"phase": "completed"}});
            write_line(
                &mut stream,
                &json!({"id": 1, "success": true, "output": output.to_string()}),
            );
        }
        _ => {
            write_line(
                &mut stream,
                &json!({"id": 1, "success": false, "output": ""}),
            );
        }
    }
}

struct FakeResponder {
    count: Arc<AtomicUsize>,
    nonce: String,
    delay: Duration,
    identity_delay: Duration,
    pid: u32,
    binary_sha: String,
    spec_sha: String,
}

struct FakeService {
    socket: PathBuf,
    marker: PathBuf,
    count: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl FakeService {
    fn start(root: &Path, binary_sha: &str, spec_sha: &str, delay: Duration, native: bool) -> Self {
        Self::start_with_delays(root, binary_sha, spec_sha, delay, Duration::ZERO, native)
    }

    fn start_with_delays(
        root: &Path,
        binary_sha: &str,
        spec_sha: &str,
        delay: Duration,
        identity_delay: Duration,
        native: bool,
    ) -> Self {
        let socket = root.join("daemon.sock");
        let marker = root.join("daemon.native.json");
        let listener = UnixListener::bind(&socket).unwrap();
        let count = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let ready = Arc::new(AtomicBool::new(false));
        let ready_flag = ready.clone();
        let nonce = "test-nonce-0123456789".to_string();
        let pid = std::process::id();
        let started = process_start_time(pid as i32).unwrap_or(0.0);
        if native {
            fs::write(
                &marker,
                json!({
                    "schema": MARKER_SCHEMA,
                    "pid": pid,
                    "created_at": started,
                    "owner_start_time": started,
                    "nonce": nonce,
                    "binary_sha256": binary_sha,
                    "spec_sha256": spec_sha,
                    "socket": socket.to_string_lossy(),
                })
                .to_string(),
            )
            .unwrap();
        }
        let responder = FakeResponder {
            count: count.clone(),
            nonce,
            delay,
            identity_delay,
            pid,
            binary_sha: binary_sha.to_string(),
            spec_sha: spec_sha.to_string(),
        };
        let stopping = stop.clone();
        let socket_path = socket.clone();
        let handle = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            ready_flag.store(true, Ordering::SeqCst);
            while !stopping.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => handle_connection(stream, &responder),
                    Err(ref error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            let _ = fs::remove_file(&socket_path);
        });
        while !ready.load(Ordering::SeqCst) {
            thread::yield_now();
        }
        Self {
            socket,
            marker,
            count,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for FakeService {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.marker);
    }
}

fn build_spec(root: &Path, corrupt: bool) -> (PathBuf, String) {
    let profile = root.join("profile");
    let downloads = root.join("downloads");
    fs::create_dir_all(&profile).unwrap();
    fs::create_dir_all(&downloads).unwrap();
    let chrome = PathBuf::from("/bin/sh");
    let mut value = json!({
        "schema": "openbrowser-native-spec-v1",
        "chrome_executable": chrome,
        "argv": [
            "--headless=new",
            "--use-mock-keychain",
            format!("--user-data-dir={}", profile.to_string_lossy()),
        ],
        "profile_dir": profile.to_string_lossy(),
        "downloads_dir": downloads.to_string_lossy(),
        "config_dir": root.join("config").to_string_lossy(),
        "cwd": root.to_string_lossy(),
        "engine_pin": {"CHROME_BIN": "/bin/sh"},
        "ownership_marker": "--openbrowser-instance-id=dispatch-test-01",
        "blank_page": true,
    });
    let mut sha = canonical_sha256(&value);
    if corrupt {
        sha = "0".repeat(64);
    }
    value["spec_sha256"] = json!(sha);
    let path = root.join("native-spec.json");
    fs::write(&path, value.to_string()).unwrap();
    (path, sha)
}

fn download_program() -> String {
    "await navigate('http://127.0.0.1:1/download')\nwaiter = asyncio.create_task(wait_for_download(timeout=90))\nawait click_selector('#download-report')\noutcome = await waiter\nprint(_json.dumps({'download': outcome}))\n".to_string()
}

fn run_client(
    root: &Path,
    spec: &Path,
    socket: &Path,
    code: &str,
    extra: &[(&str, &str)],
) -> Output {
    let mut command = Command::new(binary());
    command
        .current_dir(root)
        .env("HOME", root)
        .env("OPENBROWSER_SOCKET", socket)
        .env("OPENBROWSER_NATIVE_SPEC", spec)
        .env("OPENBROWSER_CONNECT_TIMEOUT", "0.2")
        .env("OPENBROWSER_READ_TIMEOUT", "2.0")
        .env("CHROME_BIN", "/bin/sh");
    for (key, value) in extra {
        command.env(key, value);
    }
    command.args(["-c", code]).output().unwrap()
}

fn binary_sha() -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(fs::read(binary()).unwrap()))
}

// Native service identity uses macOS process start time; other targets fall back to Python.
#[cfg(target_os = "macos")]
#[test]
fn disabled_activation_refuses_a_live_native_service() {
    let temp = TempDir::new("disabled");
    let (spec, spec_sha) = build_spec(temp.path(), false);
    let service = FakeService::start(temp.path(), &binary_sha(), &spec_sha, Duration::ZERO, true);
    let output = run_client(
        temp.path(),
        &spec,
        &service.socket,
        &download_program(),
        &[("OPENBROWSER_NATIVE_DISABLE", "1")],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("native_deactivated"));
    assert_eq!(
        service.count.load(Ordering::SeqCst),
        0,
        "no execute may reach the native socket"
    );
}

// Native service identity uses macOS process start time; other targets fall back to Python.
#[cfg(target_os = "macos")]
#[test]
fn invalid_spec_refuses_a_live_native_service() {
    let temp = TempDir::new("invalid");
    let (spec, _) = build_spec(temp.path(), true);
    let service = FakeService::start(
        temp.path(),
        &binary_sha(),
        &"a".repeat(64),
        Duration::ZERO,
        true,
    );
    let output = run_client(
        temp.path(),
        &spec,
        &service.socket,
        &download_program(),
        &[],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("native_deactivated"));
    assert_eq!(service.count.load(Ordering::SeqCst), 0);
}

#[test]
fn unsupported_program_refuses_a_live_native_service() {
    let temp = TempDir::new("unsupported");
    let (spec, spec_sha) = build_spec(temp.path(), false);
    let service = FakeService::start(temp.path(), &binary_sha(), &spec_sha, Duration::ZERO, true);
    let output = run_client(
        temp.path(),
        &spec,
        &service.socket,
        "await go_back()\nprint(_json.dumps({'x': 1}))",
        &[],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("native_unsupported"));
    assert_eq!(service.count.load(Ordering::SeqCst), 0);
}

#[test]
fn recognized_program_executes_once_on_the_native_service() {
    let temp = TempDir::new("execute");
    let (spec, spec_sha) = build_spec(temp.path(), false);
    let service = FakeService::start(temp.path(), &binary_sha(), &spec_sha, Duration::ZERO, true);
    let output = run_client(
        temp.path(),
        &spec,
        &service.socket,
        &download_program(),
        &[],
    );
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("\"ok\":true"));
    assert_eq!(service.count.load(Ordering::SeqCst), 1);
}

#[test]
fn python_daemon_socket_keeps_the_session_python() {
    let temp = TempDir::new("python");
    let (spec, _) = build_spec(temp.path(), false);
    let service = FakeService::start(
        temp.path(),
        &binary_sha(),
        &"b".repeat(64),
        Duration::ZERO,
        false,
    );
    let output = run_client(
        temp.path(),
        &spec,
        &service.socket,
        &download_program(),
        &[("OPENBROWSER_CONNECT_TIMEOUT", "2.0")],
    );
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("completed"));
    assert_eq!(service.count.load(Ordering::SeqCst), 1);
}

#[test]
fn identity_response_within_five_seconds_uses_native_service() {
    let temp = TempDir::new("identity-delay");
    let (spec, spec_sha) = build_spec(temp.path(), false);
    let service = FakeService::start_with_delays(
        temp.path(),
        &binary_sha(),
        &spec_sha,
        Duration::ZERO,
        Duration::from_millis(1500),
        true,
    );
    let output = run_client(
        temp.path(),
        &spec,
        &service.socket,
        &download_program(),
        &[],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        service.count.load(Ordering::SeqCst),
        1,
        "native service should be selected after a 1500 ms identity response"
    );
}

#[test]
fn late_response_fails_once_without_python_replay() {
    let temp = TempDir::new("late");
    let (spec, spec_sha) = build_spec(temp.path(), false);
    let service = FakeService::start(
        temp.path(),
        &binary_sha(),
        &spec_sha,
        Duration::from_secs(2),
        true,
    );
    let backend_marker = temp.path().join("backend.json");
    let backend = temp.path().join("openbrowser-ai-py");
    fs::write(
        &backend,
        format!("#!/bin/sh\ntouch {}\n", backend_marker.display()),
    )
    .unwrap();
    fs::set_permissions(&backend, fs::Permissions::from_mode(0o755)).unwrap();
    let output = run_client(
        temp.path(),
        &spec,
        &service.socket,
        &download_program(),
        &[("OPENBROWSER_READ_TIMEOUT", "0.5")],
    );
    assert!(!output.status.success());
    let deadline = Instant::now() + Duration::from_secs(5);
    while service.count.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        service.count.load(Ordering::SeqCst),
        1,
        "exactly one execution; output={output:?}"
    );
    thread::sleep(Duration::from_millis(200));
    assert_eq!(
        service.count.load(Ordering::SeqCst),
        1,
        "no duplicate execution"
    );
    assert!(
        !backend_marker.exists(),
        "no Python replay after a native send"
    );
}
