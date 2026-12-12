use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use openbrowser_native_client::mcp_server::{catalog, is_known_tool};

const MODERN: &str = "2026-07-28";

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_openbrowser-ai"))
}

fn fixture() -> (PathBuf, PathBuf) {
    let base = std::env::temp_dir().join(format!(
        "mcp-wire-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let owner = "0123456789abcdef";
    let profile = base.join("profiles").join(format!("mcp-{owner}"));
    let config = base.join("config");
    let downloads = base.join("downloads");
    for path in [&profile, &config, &downloads] {
        std::fs::create_dir_all(path).expect("dirs");
    }
    let spec = json!({
        "schema": "openbrowser-native-spec-v2",
        "chrome_executable": "/usr/bin/true",
        "argv": [format!("--user-data-dir={}", profile.display()), "--use-mock-keychain"],
        "profile_dir": profile.to_string_lossy(),
        "downloads_dir": downloads.to_string_lossy(),
        "config_dir": config.to_string_lossy(),
        "cwd": base.to_string_lossy(),
        "engine_pin": {"CHROME_BIN": "/usr/bin/true"},
        "ownership_marker": format!("--openbrowser-instance-id={owner}"),
        "blank_page_policy": "pristine",
        "surface": "mcp",
        "owner_id": owner,
        "server_version": "0.1.64",
    });
    let mut unsigned = spec.as_object().unwrap().clone();
    unsigned.remove("spec_sha256");
    let canonical = serde_json::to_string(&Value::Object(unsigned)).unwrap();
    // Canonical form: sorted keys, compact separators.
    let mut sorted: std::collections::BTreeMap<String, Value> =
        serde_json::from_str(&canonical).unwrap();
    let canonical = {
        fn render(value: &Value) -> String {
            match value {
                Value::Null => "null".to_string(),
                Value::Bool(value) => value.to_string(),
                Value::Number(value) => value.to_string(),
                Value::String(value) => serde_json::to_string(value).unwrap(),
                Value::Array(items) => format!(
                    "[{}]",
                    items.iter().map(render).collect::<Vec<_>>().join(",")
                ),
                Value::Object(map) => {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    format!(
                        "{{{}}}",
                        keys.iter()
                            .map(|key| format!(
                                "{}:{}",
                                serde_json::to_string(key).unwrap(),
                                render(&map[*key])
                            ))
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                }
            }
        }
        let _ = sorted.remove("");
        render(&Value::Object(sorted.into_iter().collect()))
    };
    let mut spec = spec;
    spec["spec_sha256"] = json!(hex::encode(Sha256::digest(canonical.as_bytes())));
    let spec_path = base.join("spec.json");
    std::fs::write(&spec_path, serde_json::to_string_pretty(&spec).unwrap()).unwrap();
    (base, spec_path)
}

struct Server {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Server {
    fn start(base: &Path, spec_path: &Path) -> Server {
        let mut command = Command::new(binary());
        command
            .arg("--mcp")
            .env("CHROME_BIN", "/usr/bin/true")
            .env("OPENBROWSER_NATIVE_SPEC", spec_path)
            .env("OPENBROWSER_SOCKET", base.join("daemon.sock"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = command.spawn().expect("spawn mcp");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Server {
            child,
            stdin,
            stdout,
        }
    }

    fn send(&mut self, message: &Value) {
        serde_json::to_writer(&mut self.stdin, message).unwrap();
        self.stdin.write_all(b"\n").unwrap();
        self.stdin.flush().unwrap();
    }

    fn request(&mut self, id: i64, method: &str, params: Value) -> Value {
        let mut params = params;
        if params.get("_meta").is_none() {
            params["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion": MODERN,
                "io.modelcontextprotocol/clientCapabilities": {},
            });
        }
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        self.read()
    }

    fn read(&mut self) -> Value {
        let mut line = String::new();
        self.stdout.read_line(&mut line).expect("read response");
        serde_json::from_str(line.trim()).expect("parse response")
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn discover_and_catalog_match_the_pinned_hash() {
    let (base, spec) = fixture();
    let mut server = Server::start(&base, &spec);
    let discovered = server.request(1, "server/discover", json!({}));
    assert_eq!(discovered["result"]["supportedVersions"][0], MODERN);
    assert_eq!(discovered["result"]["ttlMs"], 0);
    assert_eq!(discovered["result"]["resultType"], "complete");
    assert_eq!(
        discovered["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
        "openbrowser"
    );
    let listed = server.request(2, "tools/list", json!({}));
    let names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec![
            "create_context",
            "execute_code",
            "get_status",
            "reset_browser",
            "close_context"
        ]
    );
    let catalog = Command::new(binary())
        .arg("__mcp-catalog")
        .output()
        .expect("catalog");
    let catalog: Value = serde_json::from_slice(&catalog.stdout).unwrap();
    let tools = serde_json::to_string(&listed["result"]["tools"]).unwrap();
    let expected = serde_json::to_string(&catalog["tools"]).unwrap();
    assert_eq!(tools, expected);
    assert_eq!(catalog["hash"].as_str().unwrap().len(), 64);
    let execute = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "execute_code")
        .unwrap();
    assert_eq!(
        execute["inputSchema"]["properties"]["reset_before"]["type"],
        "boolean"
    );
}

#[test]
fn era_and_envelope_errors_match_lean() {
    let (base, spec) = fixture();
    let mut server = Server::start(&base, &spec);
    server.send(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}));
    let error = server.read();
    assert_eq!(error["error"]["code"], -32600);
    server.send(&json!({"jsonrpc": "2.0", "id": 9, "method": "server/discover", "params": {}}));
    assert_eq!(server.read()["error"]["code"], -32602);
    let mut bad_version = json!({"_meta": {
        "io.modelcontextprotocol/protocolVersion": "1999-01-01",
        "io.modelcontextprotocol/clientCapabilities": {},
    }});
    server.send(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": bad_version}));
    assert_eq!(server.read()["error"]["code"], -32022);
    let ping = json!({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": {}});
    server.send(&ping);
    assert_eq!(server.read()["result"], json!({}));
    server.send(&json!({"jsonrpc": "2.0", "id": 4, "method": "server/discover", "params": bad_version.clone()}));
    assert_eq!(server.read()["error"]["code"], -32022);
    bad_version["_meta"]["io.modelcontextprotocol/protocolVersion"] = json!(MODERN);
    server.send(
        &json!({"jsonrpc": "2.0", "id": 5, "method": "initialize", "params": bad_version.clone()}),
    );
    assert_eq!(server.read()["error"]["code"], -32022);
    server
        .send(&json!({"jsonrpc": "2.0", "id": 6, "method": "nope", "params": bad_version.clone()}));
    assert_eq!(server.read()["error"]["code"], -32601);
    server.send(
        &json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
            "name": "not_a_tool", "arguments": {},
            "_meta": bad_version["_meta"].clone(),
        }}),
    );
    assert_eq!(server.read()["error"]["code"], -32602);
}

#[test]
fn catalog_names_are_dispatchable() {
    for tool in catalog().as_array().unwrap() {
        let name = tool["name"].as_str().unwrap();
        assert!(
            is_known_tool(name),
            "catalog tool is not dispatchable: {name}"
        );
    }
}

#[test]
fn get_status_reports_context_without_starting_service() {
    let (base, spec) = fixture();
    let mut server = Server::start(&base, &spec);
    let created = server.request(
        1,
        "tools/call",
        json!({"name": "create_context", "arguments": {}}),
    );
    let context_id = created["result"]["structuredContent"]["context_id"]
        .as_str()
        .unwrap()
        .to_string();

    let status = server.request(
        2,
        "tools/call",
        json!({"name": "get_status", "arguments": {"context_id": context_id}}),
    );

    assert_eq!(status["result"]["isError"], false);
    let structured = &status["result"]["structuredContent"];
    assert_eq!(structured["context_id"], context_id);
    assert_eq!(structured["browser"]["phase"], "stopped");
    assert_eq!(structured["service"]["state"], "not_started");
    assert_eq!(structured["transport"], "native-stdio");
    assert_eq!(structured["server"]["transport"], "native-stdio");
    assert!(
        !base.join("daemon.sock").exists(),
        "get_status started a service"
    );
}

#[test]
fn context_lifecycle_and_noop_execute() {
    let (base, spec) = fixture();
    let mut server = Server::start(&base, &spec);
    let created = server.request(
        1,
        "tools/call",
        json!({"name": "create_context", "arguments": {}}),
    );
    let structured = &created["result"]["structuredContent"];
    assert_eq!(structured.as_object().unwrap().len(), 1);
    let context_id = structured["context_id"].as_str().unwrap().to_string();
    assert_eq!(context_id.len(), 32);
    let second = server.request(
        2,
        "tools/call",
        json!({"name": "create_context", "arguments": {}}),
    );
    assert_eq!(second["result"]["isError"], true);
    let huge = "x".repeat(1024 * 1024 + 1);
    let oversized = server.request(
        8,
        "tools/call",
        json!({"name": "execute_code", "arguments": {"context_id": context_id, "code": huge}}),
    );
    assert_eq!(oversized["result"]["isError"], true);
    assert!(oversized["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("exceeds 1 MiB"));
    let empty = server.request(
        3,
        "tools/call",
        json!({"name": "execute_code", "arguments": {"context_id": context_id, "code": ""}}),
    );
    assert_eq!(empty["result"]["isError"], true);
    assert!(empty["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("No code provided"));
    let unknown = server.request(
        5,
        "tools/call",
        json!({"name": "close_context", "arguments": {"context_id": "deadbeef"}}),
    );
    assert_eq!(unknown["result"]["isError"], true);
    let closed = server.request(
        6,
        "tools/call",
        json!({"name": "close_context", "arguments": {"context_id": context_id}}),
    );
    assert_eq!(closed["result"]["structuredContent"]["status"], "closed");
    assert_eq!(closed["result"]["structuredContent"]["retryable"], false);
    let again = server.request(
        7,
        "tools/call",
        json!({"name": "close_context", "arguments": {"context_id": context_id}}),
    );
    assert_eq!(again["result"]["structuredContent"]["status"], "closed");
}

#[test]
fn cancellation_without_inflight_is_ignored() {
    let (base, spec) = fixture();
    let mut server = Server::start(&base, &spec);
    server.send(&json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}}));
    let pong = server.request(1, "ping", json!({}));
    assert_eq!(pong["result"], json!({}));
}

#[test]
fn missing_spec_delegates_to_python() {
    // Without a spec the native server must not start; the binary execs the
    // Python backend, which exits nonzero here because no module is installed
    // in the test environment. Assert only that the process is not our server.
    let base = std::env::temp_dir().join(format!("mcp-delegate-{}", std::process::id()));
    std::fs::create_dir_all(&base).expect("dir");
    let mut command = Command::new(binary());
    command
        .arg("--mcp")
        .env_remove("OPENBROWSER_NATIVE_SPEC")
        .env("OPENBROWSER_SOCKET", base.join("daemon.sock"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = command.output().expect("run");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("native mcp:"),
        "native server started without a spec: {stderr}"
    );
}
