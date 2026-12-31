#![cfg(unix)]

use openbrowser_native_client::canonical::canonical_sha256;
use serde_json::{json, Value};
use std::fs;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const CLIENT_READ_TIMEOUT: Duration = Duration::from_secs(10);
const SERVICE_START_TIMEOUT: Duration = Duration::from_secs(15);
const SERVICE_EXIT_TIMEOUT: Duration = Duration::from_secs(20);

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_openbrowser-ai"))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = Path::new("/tmp").join(format!(
            "ob-service-{}-{}-{}",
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

fn build_spec(root: &Path) -> PathBuf {
    let profile = root.join("profile");
    let downloads = root.join("downloads");
    fs::create_dir_all(&profile).unwrap();
    fs::create_dir_all(&downloads).unwrap();
    let mut value = json!({
        "schema": "openbrowser-native-spec-v1",
        "chrome_executable": "/bin/sh",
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
        "ownership_marker": "--openbrowser-instance-id=service-test-01",
        "blank_page": true,
    });
    value["spec_sha256"] = json!(canonical_sha256(&value));
    let path = root.join("native-spec.json");
    fs::write(&path, value.to_string()).unwrap();
    path
}

fn spawn_service(root: &Path, socket: &Path, spec: &Path) -> Child {
    Command::new(binary())
        .arg("__native-serve")
        .current_dir(root)
        .env("HOME", root)
        .env("OPENBROWSER_SOCKET", socket)
        .env("OPENBROWSER_NATIVE_SPEC", spec)
        .env("CHROME_BIN", "/bin/sh")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

fn wait_for<T>(mut probe: impl FnMut() -> Option<T>, timeout: Duration, label: &str) -> T {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(value) = probe() {
            return value;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("timeout waiting for {label}");
}

fn identity(socket: &Path) -> Value {
    let mut stream = UnixStream::connect(socket).unwrap();
    stream.set_read_timeout(Some(CLIENT_READ_TIMEOUT)).unwrap();
    stream
        .write_all(b"{\"id\":0,\"action\":\"identity\"}\n")
        .unwrap();
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let read = stream.read(&mut chunk).unwrap();
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.contains(&b'\n') {
            break;
        }
    }
    let response: Value = serde_json::from_slice(&buffer).unwrap();
    assert_eq!(response["success"], json!(true));
    serde_json::from_str(response["output"].as_str().unwrap()).unwrap()
}

fn request(socket: &Path, payload: Value) -> Value {
    let mut stream = UnixStream::connect(socket).unwrap();
    stream.set_read_timeout(Some(CLIENT_READ_TIMEOUT)).unwrap();
    stream
        .write_all((payload.to_string() + "\n").as_bytes())
        .unwrap();
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let read = stream.read(&mut chunk).unwrap();
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.contains(&b'\n') {
            break;
        }
    }
    serde_json::from_slice(&buffer).unwrap()
}

#[test]
fn status_reports_idle_service_without_starting_a_browser() {
    let temp = TempDir::new("status");
    let spec = build_spec(temp.path());
    let socket = temp.path().join("daemon.sock");
    let mut service = spawn_service(temp.path(), &socket, &spec);
    wait_for(
        || UnixStream::connect(&socket).ok(),
        SERVICE_START_TIMEOUT,
        "service socket",
    );
    let response = request(&socket, json!({"id": 7, "action": "status"}));
    assert_eq!(response["success"], json!(true));
    let status: Value = serde_json::from_str(response["output"].as_str().unwrap()).unwrap();
    assert_eq!(status["initialized"], json!(false));
    assert_eq!(status["browser"]["phase"], "stopped");
    assert_eq!(status["service"]["state"], "running");

    unsafe {
        libc::kill(service.id() as i32, libc::SIGTERM);
    }
    let status = wait_for(
        || service.try_wait().ok().flatten(),
        SERVICE_EXIT_TIMEOUT,
        "service exit",
    );
    assert!(status.success(), "SIGTERM shutdown must exit cleanly");
}

#[test]
fn second_service_fails_the_owner_lock_and_the_first_serves_identity() {
    let temp = TempDir::new("owner");
    let spec = build_spec(temp.path());
    let socket = temp.path().join("daemon.sock");
    let marker = temp.path().join("daemon.native.json");
    let pid_file = temp.path().join("daemon.pid");
    let mut first = spawn_service(temp.path(), &socket, &spec);
    let first_pid = first.id();
    let marker_value = wait_for(
        || {
            fs::read_to_string(&marker)
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        },
        SERVICE_START_TIMEOUT,
        "service marker",
    );
    assert_eq!(marker_value["pid"], json!(first_pid));
    assert!(marker_value["nonce"].as_str().unwrap().len() >= 16);
    assert!(pid_file.exists(), "daemon.pid must exist for the sampler");

    let mut second = spawn_service(temp.path(), &socket, &spec);
    let status = wait_for(
        || second.try_wait().ok().flatten(),
        SERVICE_START_TIMEOUT,
        "second service exit",
    );
    assert!(
        !status.success(),
        "the owner lock must reject a concurrent start"
    );

    let identity_value = identity(&socket);
    assert_eq!(identity_value["pid"], json!(first_pid));
    assert_eq!(identity_value["nonce"], marker_value["nonce"]);

    unsafe {
        libc::kill(first_pid as i32, libc::SIGTERM);
    }
    wait_for(
        || (!socket.exists() && !marker.exists() && !pid_file.exists()).then_some(()),
        SERVICE_EXIT_TIMEOUT,
        "sigterm cleanup",
    );
    let status = wait_for(
        || first.try_wait().ok().flatten(),
        SERVICE_EXIT_TIMEOUT,
        "service exit",
    );
    assert!(status.success(), "SIGTERM shutdown must exit cleanly");
}
