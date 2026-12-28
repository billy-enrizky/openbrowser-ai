//! Starts, pairs with and calls a real broker process.
#![allow(dead_code)]

use async_tungstenite::tokio::connect_async;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::fs;
use std::io::Read;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::Duration;
use tempfile::TempDir;
use tungstenite::client::IntoClientRequest;
use tungstenite::Message;

pub const EXT_ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub const EXT_ORIGIN: &str = "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

pub type Ws = async_tungstenite::WebSocketStream<async_tungstenite::tokio::ConnectStream>;

/// Hands out ports that no other test and no outgoing connection can take.
///
/// Binding port 0 and releasing it let a parallel test receive the same port, and the
/// broker then failed with "Address already in use". The range sits below the automatic
/// port ranges of Linux, macOS and Windows.
pub fn free_port() -> u16 {
    static NEXT: AtomicU16 = AtomicU16::new(0);
    const FIRST: u16 = 20_000;
    const COUNT: u16 = 12_000;
    // Test processes started together have neighboring ids, so space their ranges apart.
    let start = (std::process::id().wrapping_mul(257) % u32::from(COUNT)) as u16;
    for _ in 0..COUNT {
        let step = NEXT.fetch_add(1, Ordering::Relaxed);
        let port = FIRST + (start + step % COUNT) % COUNT;
        // Binding to test the port would hold it: a program started by another test at that
        // moment inherits the socket for an instant.
        let address = SocketAddr::from(([127, 0, 0, 1], port));
        if TcpStream::connect_timeout(&address, Duration::from_millis(100)).is_err() {
            return port;
        }
    }
    panic!("no free test port");
}

pub struct SpawnedBroker {
    pub child: Child,
    pub port: u16,
    pub secret: String,
    pub host_id: String,
    pub home: PathBuf,
    pub secret_file: PathBuf,
    pub ready_file: PathBuf,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub tls_pin: Option<String>,
    pub data: PathBuf,
    pub _dir: TempDir,
}

impl SpawnedBroker {
    pub fn data_dir(&self) -> PathBuf {
        self.data.clone()
    }

    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_file(&self.ready_file);
    }

    pub async fn restart(&mut self) {
        self.stop();
        self.start().await;
    }

    pub async fn start(&mut self) {
        self.start_with(&[]).await;
    }

    pub async fn start_with(&mut self, extra_env: &[(&str, &str)]) {
        self.child = spawn_broker_child(
            &self.home,
            &self.data_dir(),
            self.port,
            &self.secret_file,
            &self.ready_file,
            None,
            self.tls_cert.as_deref(),
            self.tls_key.as_deref(),
            extra_env,
        );
        let (host_id, _) = wait_for_ready(&mut self.child, &self.ready_file).await;
        self.host_id = host_id;
    }
}

impl Drop for SpawnedBroker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_broker_child(
    home: &Path,
    data_dir: &Path,
    port: u16,
    secret_file: &Path,
    ready: &Path,
    path_prefix: Option<&Path>,
    tls_cert: Option<&Path>,
    tls_key: Option<&Path>,
    extra_env: &[(&str, &str)],
) -> Child {
    spawn_broker_child_with_args(
        home,
        data_dir,
        port,
        secret_file,
        ready,
        path_prefix,
        tls_cert,
        tls_key,
        extra_env,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_broker_child_with_args(
    home: &Path,
    data_dir: &Path,
    port: u16,
    secret_file: &Path,
    ready: &Path,
    path_prefix: Option<&Path>,
    tls_cert: Option<&Path>,
    tls_key: Option<&Path>,
    extra_env: &[(&str, &str)],
    extra_args: &[&str],
) -> Child {
    let bin = env!("CARGO_BIN_EXE_openbrowser-broker");
    let mut command = Command::new(bin);
    command
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--data-dir",
            &data_dir.to_string_lossy(),
            "--extension-id",
            EXT_ID,
            "--pairing-secret-file",
            &secret_file.to_string_lossy(),
            "--harness-home",
            &home.to_string_lossy(),
            "--no-auto-import",
            "--ready-file",
            &ready.to_string_lossy(),
        ])
        .args(extra_args)
        .env("OPENBROWSER_BROKER_SECRET_BACKEND", "file")
        .env_remove("OPENBROWSER_CLI_BIN")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // A test that needs its own sign-in or key addresses puts this file into the home.
    let providers = home.join("providers.json");
    if providers.is_file() {
        command.arg("--provider-config").arg(providers);
    }
    if let (Some(cert), Some(key)) = (tls_cert, tls_key) {
        command
            .arg("--tls-cert")
            .arg(cert)
            .arg("--tls-key")
            .arg(key);
    }
    if let Some(prefix) = path_prefix {
        let existing = std::env::var("PATH").unwrap_or_default();
        command.env("PATH", format!("{}:{existing}", prefix.display()));
    }
    for (key, value) in extra_env {
        command.env(key, value);
    }
    command.spawn().expect("spawn openbrowser-broker")
}

pub async fn wait_for_ready(child: &mut Child, ready: &Path) -> (String, Value) {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while !ready.exists() {
        let exited = child.try_wait().expect("poll broker");
        let late = std::time::Instant::now() >= deadline;
        if exited.is_some() || late {
            let _ = child.kill();
            let mut log = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut log);
            }
            panic!("broker did not write its ready file (exit {exited:?}): {log}");
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let ready_body = fs::read_to_string(ready).expect("read ready file");
    let ready_json: Value = serde_json::from_str(&ready_body).expect("parse ready file");
    let host_id = ready_json["host_id"]
        .as_str()
        .expect("ready file host_id")
        .to_string();
    (host_id, ready_json)
}

pub async fn start_broker(home: &Path) -> SpawnedBroker {
    start_broker_with_path(home, None).await
}

pub async fn start_broker_with_path(home: &Path, path_prefix: Option<&Path>) -> SpawnedBroker {
    let dir = TempDir::new().unwrap();
    let data = dir.path().join("data");
    launch(home, path_prefix, dir, data).await
}

/// Starts a broker that keeps its data in `data`.
pub async fn start_broker_in(home: &Path, data: &Path) -> SpawnedBroker {
    launch(home, None, TempDir::new().unwrap(), data.to_path_buf()).await
}

async fn launch(
    home: &Path,
    path_prefix: Option<&Path>,
    dir: TempDir,
    data: PathBuf,
) -> SpawnedBroker {
    let port = free_port();
    let ready = dir.path().join("ready.json");
    let secret_file = dir.path().join("pairing-secret");
    let secret = "test-pairing-secret-0123456789abcdef".to_string();
    fs::write(&secret_file, format!("{secret}\n")).unwrap();
    let mut child = spawn_broker_child(
        home,
        &data,
        port,
        &secret_file,
        &ready,
        path_prefix,
        None,
        None,
        &[],
    );
    let (host_id, _) = wait_for_ready(&mut child, &ready).await;
    SpawnedBroker {
        child,
        port,
        secret,
        host_id,
        home: home.to_path_buf(),
        secret_file,
        ready_file: ready,
        tls_cert: None,
        tls_key: None,
        tls_pin: None,
        data,
        _dir: dir,
    }
}

pub fn read_versioned_data(path: &Path) -> Value {
    let body = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let envelope: Value = serde_json::from_str(&body).expect("versioned json");
    envelope["data"].clone()
}

pub async fn rpc(ws: &mut Ws, msg_type: &str, payload: Value) -> Value {
    let id = uuid::Uuid::new_v4().to_string();
    let frame = json!({"v": 1, "type": msg_type, "id": id, "payload": payload});
    ws.send(Message::Text(frame.to_string().into()))
        .await
        .unwrap();
    loop {
        let next = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("rpc timeout")
            .expect("stream closed")
            .expect("ws frame");
        if let Message::Text(t) = next {
            let v: Value = serde_json::from_str(&t).unwrap();
            if v.get("type").and_then(Value::as_str) == Some("event") {
                continue;
            }
            if v.get("id").and_then(Value::as_str) == Some(id.as_str()) {
                return v;
            }
        }
    }
}

pub async fn rpc_with_events(ws: &mut Ws, msg_type: &str, payload: Value) -> (Value, Vec<Value>) {
    let id = uuid::Uuid::new_v4().to_string();
    let frame = json!({"v": 1, "type": msg_type, "id": id, "payload": payload});
    ws.send(Message::Text(frame.to_string().into()))
        .await
        .unwrap();
    let mut events = Vec::new();
    loop {
        let next = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("rpc timeout")
            .expect("stream closed")
            .expect("ws frame");
        if let Message::Text(t) = next {
            let v: Value = serde_json::from_str(&t).unwrap();
            if v.get("type").and_then(Value::as_str) == Some("event") {
                events.push(v);
                continue;
            }
            if v.get("id").and_then(Value::as_str) == Some(id.as_str()) {
                return (v, events);
            }
        }
    }
}

/// Connects as the extension and pairs with the first message.
pub async fn pair(broker: &SpawnedBroker) -> Ws {
    let mut request = format!("ws://127.0.0.1:{}", broker.port)
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("Origin", EXT_ORIGIN.parse().unwrap());
    let (mut ws, _) = connect_async(request).await.expect("connect to broker");
    let paired = rpc(&mut ws, "pair", json!({"secret": broker.secret})).await;
    assert_eq!(paired["type"], "pair.ok", "{paired}");
    ws
}

/// Every file below `root`, at any depth. Windows refuses to read the locked `broker.lock`.
pub fn files_under(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in fs::read_dir(root).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(files_under(&path));
        } else if path.file_name() != Some("broker.lock".as_ref()) {
            found.push(path);
        }
    }
    found
}

/// A loopback web server that records each request and answers with a fixed response.
pub struct HookServer {
    pub port: u16,
    requests: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl HookServer {
    pub fn start(response: &'static str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = requests.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let request = read_http_request(&mut stream);
                seen.lock().unwrap().push(request);
                let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
            }
        });
        Self { port, requests }
    }

    pub fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

fn read_http_request(stream: &mut TcpStream) -> String {
    let mut data = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let read = stream.read(&mut chunk).unwrap_or(0);
        data.extend_from_slice(&chunk[..read]);
        let text = String::from_utf8_lossy(&data).to_string();
        let done = text.split_once("\r\n\r\n").is_some_and(|(head, body)| {
            let expected = head
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.trim().parse::<usize>().ok())
                .unwrap_or(0);
            body.len() >= expected
        });
        if done || read == 0 {
            return text;
        }
    }
}

/// The compiled `stand_in_agent` example. Cargo does not build examples when a single test
/// file is selected, so build it here once.
pub fn stand_in_agent() -> PathBuf {
    static BUILT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BUILT
        .get_or_init(|| {
            let output = Command::new(env!("CARGO"))
                .args(["build", "--locked", "--example", "stand_in_agent"])
                .args(["--message-format", "json"])
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .output()
                .expect("run cargo");
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let built = String::from_utf8_lossy(&output.stdout)
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .filter(|message| message["target"]["name"] == "stand_in_agent")
                .find_map(|message| message["executable"].as_str().map(PathBuf::from))
                .expect("cargo reports the example path");
            // Another test process can rebuild the file while this one uses it.
            let copy = TempDir::new()
                .unwrap()
                .keep()
                .join(built.file_name().unwrap());
            for _ in 0..50 {
                if fs::copy(&built, &copy).is_ok() {
                    return copy;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            panic!("could not copy {}", built.display());
        })
        .clone()
}

pub fn process_running(pid: u32) -> bool {
    if cfg!(windows) {
        let output = Command::new("tasklist")
            .args(["/NH", "/FI", &format!("PID eq {pid}")])
            .output()
            .unwrap();
        String::from_utf8_lossy(&output.stdout)
            .split_whitespace()
            .any(|word| word == pid.to_string())
    } else {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
    }
}

/// Polls until `check` returns a value, and fails after `seconds`.
pub async fn wait_until<T, F>(seconds: u64, what: &str, mut check: F) -> T
where
    F: AsyncFnMut() -> Option<T>,
{
    let deadline = std::time::Instant::now() + Duration::from_secs(seconds);
    loop {
        if let Some(value) = check().await {
            return value;
        }
        assert!(std::time::Instant::now() < deadline, "timed out: {what}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}
