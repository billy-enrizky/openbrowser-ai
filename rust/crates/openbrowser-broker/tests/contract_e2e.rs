//! Broker behavior seen by the extension. Every test here runs on macOS, Linux and Windows.

mod support;

use serde_json::{json, Value};
use std::fs;
use std::net::TcpListener;
use std::path::Path;
use std::time::Duration;
use support::*;
use tempfile::TempDir;
use tungstenite::Message;

const LINEAR_KEY: &str = "lin_demo_not_a_real_key_12345";
const HOOK_SECRET: &str = "demo-hook-secret-98765";
const OK_REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const REDIRECT_REPLY: &str =
    "HTTP/1.1 302 Found\r\nLocation: /elsewhere\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

fn assert_absent_outside_secret_store(data_dir: &Path, value: &str) {
    for file in files_under(data_dir) {
        if file.starts_with(data_dir.join("secrets")) {
            continue;
        }
        let content = fs::read(&file).unwrap();
        assert!(
            !String::from_utf8_lossy(&content).contains(value),
            "{} holds a saved key",
            file.display()
        );
    }
}

fn connector<'a>(listed: &'a Value, id: &str) -> &'a Value {
    listed["payload"]["connectors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == id)
        .unwrap_or_else(|| panic!("connector {id} is not listed: {listed}"))
}

async fn configure_webhook(ws: &mut Ws, port: u16) -> Value {
    rpc(
        ws,
        "connector.configure",
        json!({
            "connector_id": "webhooks",
            "webhook_url": format!("http://127.0.0.1:{port}/hook"),
            "secret": HOOK_SECRET,
        }),
    )
    .await
}

#[tokio::test]
async fn connector_key_goes_only_to_the_secret_store() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;

    let saved = rpc(
        &mut ws,
        "connector.configure",
        json!({"connector_id": "linear", "api_key": LINEAR_KEY}),
    )
    .await;
    assert_eq!(
        saved["payload"],
        json!({"connector_id": "linear", "configured": true, "verified": false}),
        "{saved}"
    );

    let listed = rpc(&mut ws, "connector.list", json!({})).await;
    let ids: Vec<&str> = listed["payload"]["connectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        [
            "slack", "linear", "github", "gmail", "calendar", "sentry", "vercel", "notion",
            "webhooks"
        ]
    );
    assert_eq!(connector(&listed, "linear")["configured"], true);
    assert_eq!(connector(&listed, "slack")["configured"], false);
    assert!(!listed.to_string().contains(LINEAR_KEY));
    assert_absent_outside_secret_store(&broker.data_dir(), LINEAR_KEY);
}

#[tokio::test]
async fn unknown_connector_is_rejected() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let reply = rpc(
        &mut ws,
        "connector.configure",
        json!({"connector_id": "nope", "api_key": LINEAR_KEY}),
    )
    .await;
    assert_eq!(reply["code"], "invalid_request", "{reply}");
    assert_absent_outside_secret_store(&broker.data_dir(), LINEAR_KEY);
}

#[tokio::test]
async fn webhook_test_sends_saved_token() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let hook = HookServer::start(OK_REPLY);
    let saved = configure_webhook(&mut ws, hook.port).await;
    assert_eq!(saved["payload"]["configured"], true, "{saved}");

    let reply = rpc(
        &mut ws,
        "connector.test_webhook",
        json!({"operation_id": "op-1"}),
    )
    .await;
    assert_eq!(
        reply["payload"],
        json!({"delivered": true, "status": 200}),
        "{reply}"
    );
    let requests = hook.requests();
    assert_eq!(requests.len(), 1);
    let (head, body) = requests[0].split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("POST /hook HTTP/1.1"), "{head}");
    assert!(head.lines().any(|line| {
        line.to_ascii_lowercase()
            == format!("x-openbrowser-token: {}", HOOK_SECRET.to_ascii_lowercase())
    }));
    let body: Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["type"], "openbrowser.connector.test");
    assert!(body["ts"].is_i64());
    assert_absent_outside_secret_store(&broker.data_dir(), HOOK_SECRET);
}

#[tokio::test]
async fn webhook_test_does_not_follow_redirects() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let hook = HookServer::start(REDIRECT_REPLY);
    configure_webhook(&mut ws, hook.port).await;
    let reply = rpc(
        &mut ws,
        "connector.test_webhook",
        json!({"operation_id": "op-1"}),
    )
    .await;
    assert_eq!(
        reply["payload"],
        json!({"delivered": false, "status": 302}),
        "{reply}"
    );
    assert_eq!(hook.requests().len(), 1);
}

#[tokio::test]
async fn webhook_test_runs_once_per_operation_id() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let hook = HookServer::start(OK_REPLY);
    configure_webhook(&mut ws, hook.port).await;
    for payload in [
        json!({}),
        json!({"operation_id": ""}),
        json!({"operation_id": "x".repeat(129)}),
    ] {
        let reply = rpc(&mut ws, "connector.test_webhook", payload).await;
        assert_eq!(reply["code"], "invalid_request", "{reply}");
        assert!(reply["error"].as_str().unwrap().contains("operation_id"));
    }
    let first = rpc(
        &mut ws,
        "connector.test_webhook",
        json!({"operation_id": "op-1"}),
    )
    .await;
    let again = rpc(
        &mut ws,
        "connector.test_webhook",
        json!({"operation_id": "op-1"}),
    )
    .await;
    assert_eq!(first["payload"], again["payload"]);
    assert_eq!(first["payload"]["delivered"], true, "{first}");
    assert_eq!(hook.requests().len(), 1);
}

#[tokio::test]
async fn remote_and_plain_http_webhooks_are_refused() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    for (url, code) in [
        ("https://example.com/h", "permission_denied"),
        ("http://example.com/h", "invalid_request"),
        ("ftp://127.0.0.1/h", "invalid_request"),
        ("not a url", "invalid_request"),
    ] {
        let reply = rpc(
            &mut ws,
            "connector.configure",
            json!({"connector_id": "webhooks", "webhook_url": url, "secret": HOOK_SECRET}),
        )
        .await;
        assert_eq!(reply["code"], code, "{url}: {reply}");
    }
    let listed = rpc(&mut ws, "connector.list", json!({})).await;
    assert_eq!(connector(&listed, "webhooks")["configured"], false);
}

#[tokio::test]
async fn connector_clear_removes_key() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    rpc(
        &mut ws,
        "connector.configure",
        json!({"connector_id": "linear", "api_key": LINEAR_KEY}),
    )
    .await;
    let cleared = rpc(
        &mut ws,
        "connector.clear",
        json!({"connector_id": "linear"}),
    )
    .await;
    assert_eq!(
        cleared["payload"],
        json!({"connector_id": "linear", "configured": false}),
        "{cleared}"
    );
    let listed = rpc(&mut ws, "connector.list", json!({})).await;
    assert_eq!(connector(&listed, "linear")["configured"], false);
    for file in files_under(&broker.data_dir()) {
        let content = fs::read(&file).unwrap();
        assert!(!String::from_utf8_lossy(&content).contains(LINEAR_KEY));
    }
}

fn old_connector_file() -> String {
    json!({"schema_version": 1, "data": {
        "linear": {"connector_id": "linear", "api_key": LINEAR_KEY},
        "webhooks": {"connector_id": "webhooks", "webhook_url": "http://127.0.0.1:9/hook", "secret": HOOK_SECRET},
    }})
    .to_string()
}

#[tokio::test]
async fn old_plain_keys_move_at_startup() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    broker.stop();
    fs::write(
        broker.data_dir().join("connectors.json"),
        old_connector_file(),
    )
    .unwrap();
    broker.start().await;

    let mut ws = pair(&broker).await;
    let listed = rpc(&mut ws, "connector.list", json!({})).await;
    assert_eq!(connector(&listed, "linear")["configured"], true);
    assert_eq!(
        connector(&listed, "webhooks")["config"]["url"],
        "http://127.0.0.1:9/hook"
    );
    for key in [LINEAR_KEY, HOOK_SECRET] {
        assert!(!listed.to_string().contains(key));
        assert_absent_outside_secret_store(&broker.data_dir(), key);
    }
}

#[tokio::test]
async fn interrupted_move_finishes_next_start() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    rpc(
        &mut ws,
        "connector.configure",
        json!({"connector_id": "linear", "api_key": LINEAR_KEY}),
    )
    .await;
    drop(ws);
    broker.stop();
    fs::write(
        broker.data_dir().join("connectors.json"),
        old_connector_file(),
    )
    .unwrap();
    broker.start().await;

    let mut ws = pair(&broker).await;
    let listed = rpc(&mut ws, "connector.list", json!({})).await;
    assert_eq!(connector(&listed, "linear")["configured"], true);
    assert_absent_outside_secret_store(&broker.data_dir(), LINEAR_KEY);
}

#[tokio::test]
async fn damaged_connector_file_does_not_stop_the_broker() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    broker.stop();
    let file = broker.data_dir().join("connectors.json");
    fs::write(&file, "{\"data\": [").unwrap();
    broker.start().await;

    let mut ws = pair(&broker).await;
    let listed = rpc(&mut ws, "connector.list", json!({})).await;
    let items = listed["payload"]["connectors"].as_array().unwrap();
    assert_eq!(items.len(), 9);
    assert!(items.iter().all(|item| item["configured"] == false));
    assert_eq!(
        fs::read_to_string(broker.data_dir().join("connectors.json.damaged")).unwrap(),
        "{\"data\": ["
    );
}

async fn request_command(ws: &mut Ws, cwd: &Path) -> Value {
    let reply = rpc(
        ws,
        "terminal.request",
        json!({
            "argv": [env!("CARGO_BIN_EXE_openbrowser-broker"), "--help"],
            "cwd": cwd,
            "permission_mode": "supervised",
            "provenance": {"kind": "user"},
        }),
    )
    .await;
    assert_eq!(reply["type"], "terminal.request.ok", "{reply}");
    reply["payload"]["request"].clone()
}

async fn decide(ws: &mut Ws, request: &Value, decision: &str) {
    let reply = rpc(
        ws,
        "approval.decide",
        json!({
            "request_id": request["request_id"],
            "command_hash": request["command_hash"],
            "decision": decision,
        }),
    )
    .await;
    assert_eq!(reply["type"], "approval.decide.ok", "{reply}");
}

async fn cancellations(ws: &mut Ws) -> Vec<Value> {
    let reply = rpc(ws, "events.since", json!({"since": 0})).await;
    assert_eq!(reply["payload"]["has_more"], false);
    reply["payload"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|event| event["event"] == "approval.cancelled")
        .map(|event| event["payload"].clone())
        .collect()
}

#[tokio::test]
async fn unanswered_approval_is_cancelled_once() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let waiting = request_command(&mut ws, home.path()).await;
    let approved = request_command(&mut ws, home.path()).await;
    decide(&mut ws, &approved, "approved").await;
    assert!(cancellations(&mut ws).await.is_empty());

    for _ in 0..2 {
        broker.restart().await;
        let mut ws = pair(&broker).await;
        let cancelled = cancellations(&mut ws).await;
        assert_eq!(cancelled.len(), 2, "{cancelled:?}");
        for (event, request) in cancelled.iter().zip([&waiting, &approved]) {
            assert_eq!(event["request_id"], request["request_id"]);
            assert_eq!(event["command_hash"], request["command_hash"]);
            assert_eq!(event["reason"], "broker_restarted");
            assert!(event["cancelled_at_ms"].is_i64());
        }
    }
}

#[tokio::test]
async fn declined_and_started_approvals_are_left_alone() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let declined = request_command(&mut ws, home.path()).await;
    decide(&mut ws, &declined, "declined").await;
    let started = request_command(&mut ws, home.path()).await;
    decide(&mut ws, &started, "approved").await;
    let reply = rpc(
        &mut ws,
        "terminal.start",
        json!({"request_id": started["request_id"], "command_hash": started["command_hash"]}),
    )
    .await;
    assert_eq!(reply["type"], "terminal.start.ok", "{reply}");

    broker.restart().await;
    let mut ws = pair(&broker).await;
    assert_eq!(cancellations(&mut ws).await, Vec::<Value>::new());
}

async fn start_agent(ws: &mut Ws, home: &Path, extra: &[&str]) -> (String, Vec<u32>) {
    let pid_file = home.join("pids.txt");
    let mut argv = vec![
        stand_in_agent().to_string_lossy().into_owned(),
        "--pid-file".into(),
        pid_file.to_string_lossy().into_owned(),
    ];
    argv.extend(extra.iter().map(|arg| arg.to_string()));
    let reply = rpc(
        ws,
        "terminal.request",
        json!({"argv": argv, "cwd": home, "permission_mode": "full-access", "timeout_seconds": 0}),
    )
    .await;
    let request = &reply["payload"]["request"];
    let started = rpc(
        ws,
        "terminal.start",
        json!({"request_id": request["request_id"], "command_hash": request["command_hash"]}),
    )
    .await;
    assert_eq!(started["type"], "terminal.start.ok", "{started}");
    let pids = wait_until(20, "agent and child start", async || {
        let text = fs::read_to_string(&pid_file).unwrap_or_default();
        let pids: Vec<u32> = text.lines().filter_map(|line| line.parse().ok()).collect();
        (pids.len() == 2).then_some(pids)
    })
    .await;
    let id = started["payload"]["terminal"]["terminal_id"]
        .as_str()
        .unwrap()
        .to_string();
    (id, pids)
}

async fn assert_all_gone(pids: &[u32]) {
    wait_until(5, "agent processes end", async || {
        (!pids.iter().any(|pid| process_running(*pid))).then_some(())
    })
    .await;
}

#[tokio::test]
async fn stopping_an_agent_ends_its_child() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let (id, pids) = start_agent(&mut ws, home.path(), &[]).await;
    assert!(pids.iter().all(|pid| process_running(*pid)));

    let stopped = rpc(&mut ws, "terminal.stop", json!({"terminal_id": id})).await;
    let record = &stopped["payload"]["terminal"];
    assert_eq!(record["process_tree_gone"], true, "{stopped}");
    assert_eq!(record["status"], "exited");
    assert_all_gone(&pids).await;
}

#[tokio::test]
async fn finished_agent_leaves_no_child() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let (id, pids) = start_agent(&mut ws, home.path(), &["--exit-now"]).await;
    let record = wait_until(15, "agent record finishes", async || {
        let listed = rpc(&mut ws, "terminal.list", json!({})).await;
        listed["payload"]["terminals"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["terminal_id"] == id.as_str() && item["status"] != "running")
            .cloned()
    })
    .await;
    assert_eq!(record["status"], "exited", "{record}");
    assert_eq!(record["exit_code"], 0);
    assert_eq!(record["process_tree_gone"], true);
    assert!(record["output"]
        .as_str()
        .unwrap()
        .contains("stand-in reply"));
    assert_all_gone(&pids).await;
}

#[tokio::test]
async fn second_broker_on_same_folder_is_refused() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_openbrowser-broker"))
        .args(["--port", &free_port().to_string(), "--extension-id", EXT_ID])
        .arg("--data-dir")
        .arg(broker.data_dir())
        .arg("--harness-home")
        .arg(home.path())
        .env("OPENBROWSER_BROKER_SECRET_BACKEND", "file")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(
        message.contains("another broker is already using"),
        "{message}"
    );
}

/// Installs a `codex` that records the prompt it received. On Windows it is a `.cmd` file,
/// the form npm installs.
fn install_recording_codex(home: &Path) {
    let bin = home.join(".local").join("bin");
    fs::create_dir_all(&bin).unwrap();
    let agent = bin.join(if cfg!(windows) { "agent.exe" } else { "agent" });
    fs::copy(stand_in_agent(), agent).unwrap();
    if cfg!(windows) {
        let script = "@\"%~dp0agent.exe\" --echo-stdin \"%~dp0prompt.txt\" -- %*\r\n";
        fs::write(bin.join("codex.cmd"), script).unwrap();
    } else {
        let script = "#!/bin/sh\nhere=$(dirname \"$0\")\n\
                      exec \"$here/agent\" --echo-args \"$here/args.json\" -- \"$@\"\n";
        fs::write(bin.join("codex"), script).unwrap();
        std::process::Command::new("chmod")
            .arg("+x")
            .arg(bin.join("codex"))
            .status()
            .unwrap();
    }
}

fn received_prompt(home: &Path) -> Option<String> {
    let bin = home.join(".local").join("bin");
    if cfg!(windows) {
        return fs::read_to_string(bin.join("prompt.txt")).ok();
    }
    let args = fs::read_to_string(bin.join("args.json")).ok()?;
    let args: Vec<String> = serde_json::from_str(&args).ok()?;
    args.last().cloned()
}

/// Sends `prompt` through the fake Codex and returns what arrived and the finished run.
async fn run_prompt(home: &Path, prompt: &str) -> (String, Value) {
    install_recording_codex(home);
    let broker = start_broker(home).await;
    let mut ws = pair(&broker).await;
    let thread = rpc(&mut ws, "thread.create", json!({"title": "Prompt"})).await;
    let thread_id = thread["payload"]["thread"]["thread_id"].clone();
    let caps = rpc(&mut ws, "capabilities.get", json!({})).await;
    let codex = caps["payload"]["harnesses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == "codex")
        .unwrap_or_else(|| panic!("Codex was not found: {caps}"))
        .clone();
    let model = &codex["models"][0];
    let started = rpc(
        &mut ws,
        "run.start",
        json!({
            "thread_id": thread_id,
            "prompt": prompt,
            "harness_id": "codex",
            "model_id": model["id"],
            "effort_id": model["efforts"][0]["id"],
            "permission_mode": "supervised",
        }),
    )
    .await;
    assert_eq!(started["type"], "run.start.ok", "{started}");
    let run_id = started["payload"]["run_id"].clone();
    let run = wait_until(20, "the run finishes", async || {
        let reply = rpc(&mut ws, "run.get", json!({"run_id": run_id})).await;
        let run = reply["payload"]["run"].clone();
        let finished = ["completed", "failed", "stopped", "cancelled"];
        finished
            .iter()
            .any(|status| run["status"] == *status)
            .then_some(run)
    })
    .await;
    let received = received_prompt(home)
        .unwrap_or_else(|| panic!("the agent never received the prompt: {run}"));
    (received, run)
}

#[tokio::test]
async fn special_characters_in_a_prompt_reach_the_agent_unchanged() {
    let home = TempDir::new().unwrap();
    let prompt = "first line\nsecond \"quoted\" %PATH% & echo hacked\n^caret | pipe > file";
    let (received, run) = run_prompt(home.path(), prompt).await;
    assert!(
        received.starts_with(&format!("{prompt}\n\n")),
        "{received:?}"
    );
    assert_eq!(run["status"], "completed", "{run}");
    let output = run["raw_output"].as_str().unwrap();
    assert!(
        output.lines().all(|line| line.trim() != "hacked"),
        "{output}"
    );
}

#[tokio::test]
async fn long_prompt_reaches_agent() {
    let home = TempDir::new().unwrap();
    let prompt = "long prompt ".repeat(3_334);
    assert!(prompt.len() > 40_000);
    let (received, _) = run_prompt(home.path(), prompt.trim_end()).await;
    assert!(received.starts_with(prompt.trim_end()));
}

#[tokio::test]
async fn home_with_spaces_and_accents_works() {
    let root = TempDir::new().unwrap();
    let home = root.path().join("José Núñez");
    fs::create_dir_all(&home).unwrap();
    let (received, run) = run_prompt(&home, "hello").await;
    assert!(received.starts_with("hello\n\n"));
    assert_eq!(run["status"], "completed", "{run}");

    let mut broker = start_broker_in(&home, &home.join("data folder")).await;
    let mut ws = pair(&broker).await;
    let created = rpc(&mut ws, "thread.create", json!({"title": "Año nuevo"})).await;
    let id = created["payload"]["thread"]["thread_id"].clone();
    broker.restart().await;
    let mut ws = pair(&broker).await;
    let listed = rpc(&mut ws, "thread.list", json!({})).await;
    let threads = listed["payload"]["threads"].as_array().unwrap();
    assert!(threads
        .iter()
        .any(|thread| thread["thread_id"] == id && thread["title"] == "Año nuevo"));
}

#[tokio::test]
async fn terminal_replies_have_the_fields_the_terminal_page_reads() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let argv = json!([stand_in_agent(), "--pid-file", home.path().join("pids.txt")]);
    let request = rpc(
        &mut ws,
        "terminal.request",
        json!({"argv": argv, "cwd": home.path(), "permission_mode": "supervised"}),
    )
    .await["payload"]
        .clone();
    assert_eq!(request["argv"], argv, "{request}");
    let id = request["request_id"].as_str().expect("request_id");
    let answer = json!({
        "request_id": id,
        "command_hash": request["command_hash"].as_str().expect("command_hash"),
        "decision": "approved",
    });
    let decided = rpc(&mut ws, "approval.decide", answer).await;
    assert_eq!(decided["payload"]["request_id"], id, "{decided}");

    let started = rpc(&mut ws, "terminal.start", json!({"request_id": id})).await;
    let terminal = started["payload"]["terminal_id"]
        .as_str()
        .expect("terminal_id");
    assert!(started["payload"]["pid"].is_u64(), "{started}");

    let stopped = rpc(&mut ws, "terminal.stop", json!({"terminal_id": terminal})).await;
    let stop = &stopped["payload"];
    assert_eq!(stop["terminal_id"], terminal, "{stopped}");
    assert_eq!(stop["process_group_alive"], false, "{stopped}");
    assert_eq!(stop["leader_alive"], false, "{stopped}");
}

fn edit_automations(broker: &SpawnedBroker, change: impl Fn(&mut Value)) {
    let path = broker.data_dir().join("automations.json");
    let mut saved: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    for automation in saved["data"].as_object_mut().unwrap().values_mut() {
        change(automation);
    }
    fs::write(&path, saved.to_string()).unwrap();
}

async fn events_named(ws: &mut Ws, name: &str) -> Vec<Value> {
    let reply = rpc(ws, "events.since", json!({"since": 0})).await;
    assert_eq!(reply["payload"]["has_more"], false);
    let events = reply["payload"]["events"].as_array().unwrap();
    let named = events.iter().filter(|event| event["event"] == name);
    named.map(|event| event["payload"].clone()).collect()
}

#[tokio::test]
async fn automation_restart_runs_past_due_automation_once() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let created = rpc(
        &mut ws,
        "automation.create",
        json!({
            "name": "Daily",
            "prompt": "Say hello",
            "argv": ["echo", "hello"],
            "cwd": home.path(),
            "interval_seconds": 3600,
        }),
    )
    .await;
    let id = created["payload"]["automation"]["automation_id"].clone();
    assert!(id.is_string(), "{created}");

    broker.stop();
    edit_automations(&broker, |automation| {
        automation["next_run_at_ms"] = json!(1)
    });
    broker.start().await;
    let mut ws = pair(&broker).await;
    let fired = wait_until(10, "the automation runs", async || {
        events_named(&mut ws, "automation.fired").await.pop()
    })
    .await;
    assert_eq!(fired["automation_id"], id);
    assert_eq!(fired["requires_approval"], true);

    let thread = rpc(
        &mut ws,
        "thread.get",
        json!({"thread_id": fired["thread_id"]}),
    )
    .await;
    assert_eq!(thread["payload"]["title"], "Automation: Daily", "{thread}");
    let message = &thread["payload"]["messages"][0];
    assert_eq!(message["content"], "Say hello", "{thread}");
    assert_eq!(message["kind"], "automation");

    let waiting = rpc(&mut ws, "approval.list", json!({})).await;
    let request = &waiting["payload"]["approvals"][0];
    assert_eq!(request["request_id"], fired["request_id"], "{waiting}");
    assert_eq!(request["status"], "pending");
    assert_eq!(request["thread_id"], fired["thread_id"]);
    assert_eq!(request["provenance"]["automation_id"], id);

    let listed = rpc(&mut ws, "automation.list", json!({})).await;
    let automation = &listed["payload"]["automations"][0];
    assert_eq!(automation["run_state"], "completed", "{listed}");
    let last_run = automation["last_run_at_ms"].as_i64().unwrap();
    assert!(automation["next_run_at_ms"].as_i64().unwrap() >= last_run + 3_600_000);
    tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
    assert_eq!(events_named(&mut ws, "automation.fired").await.len(), 1);
}

#[tokio::test]
async fn automation_waits_for_its_pending_approval_before_running_again() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let created = rpc(
        &mut ws,
        "automation.create",
        json!({
            "name": "Frequent",
            "prompt": "Say hello",
            "argv": ["echo", "hello"],
            "cwd": home.path(),
            "interval_seconds": 5,
        }),
    )
    .await;
    let id = created["payload"]["automation"]["automation_id"].clone();
    assert!(id.is_string(), "{created}");

    let first = wait_until(15, "the automation asks once", async || {
        events_named(&mut ws, "automation.fired").await.pop()
    })
    .await;
    assert_eq!(first["automation_id"], id, "{first}");
    assert_eq!(first["requires_approval"], true, "{first}");
    let listed = rpc(&mut ws, "automation.list", json!({})).await;
    let first_next = listed["payload"]["automations"][0]["next_run_at_ms"]
        .as_i64()
        .unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let fires = events_named(&mut ws, "automation.fired").await;
        assert_eq!(
            fires.len(),
            1,
            "another run started while the approval was pending: {fires:?}"
        );
        let listed = rpc(&mut ws, "automation.list", json!({})).await;
        let next = listed["payload"]["automations"][0]["next_run_at_ms"]
            .as_i64()
            .unwrap();
        if next > first_next {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the automation did not move to a later slot: {listed}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    let waiting = rpc(&mut ws, "approval.list", json!({})).await;
    let approvals = waiting["payload"]["approvals"].as_array().unwrap();
    assert_eq!(approvals.len(), 1, "{waiting}");
    assert_eq!(approvals[0]["status"], "pending", "{waiting}");
    let request_id = approvals[0]["request_id"].as_str().unwrap();
    let decided = rpc(
        &mut ws,
        "approval.decide",
        json!({"request_id": request_id, "decision": "declined"}),
    )
    .await;
    assert_eq!(decided["payload"]["status"], "declined", "{decided}");

    let second = wait_until(15, "the automation runs after its approval", async || {
        events_named(&mut ws, "automation.fired")
            .await
            .into_iter()
            .nth(1)
    })
    .await;
    assert_eq!(second["automation_id"], id, "{second}");
    assert_ne!(second["thread_id"], first["thread_id"], "{second}");
}

#[tokio::test]
async fn paused_automation_does_not_run() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let payload = json!({"name": "Paused", "prompt": "x", "enabled": false});
    rpc(&mut ws, "automation.create", payload).await;
    broker.stop();
    edit_automations(&broker, |automation| {
        automation["next_run_at_ms"] = json!(1)
    });
    broker.start().await;
    let mut ws = pair(&broker).await;
    tokio::time::sleep(std::time::Duration::from_millis(2500)).await;
    assert!(events_named(&mut ws, "automation.fired").await.is_empty());
}

#[tokio::test]
async fn automation_run_intent_is_marked_in_doubt_after_restart() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    rpc(&mut ws, "automation.create", json!({"name": "Daily"})).await;
    broker.stop();
    edit_automations(&broker, |automation| {
        automation["run_state"] = json!("running")
    });
    broker.start().await;
    let mut ws = pair(&broker).await;
    let listed = rpc(&mut ws, "automation.list", json!({})).await;
    let automation = &listed["payload"]["automations"][0];
    assert_eq!(automation["run_state"], "in_doubt", "{listed}");
}

#[tokio::test]
async fn an_operation_id_with_other_values_is_refused() {
    let home = TempDir::new().unwrap();
    let folder = home.path().join("project");
    fs::create_dir_all(&folder).unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let added = rpc(
        &mut ws,
        "project.add_source.commit",
        json!({
            "source_kind": "local_folder",
            "target": folder.to_string_lossy(),
            "confirmed": true,
        }),
    )
    .await;
    assert_eq!(added["type"], "project.add_source.commit.ok", "{added}");
    let first = rpc(
        &mut ws,
        "worktree.cleanup",
        json!({"operation_id": "op-stable", "path": "one"}),
    )
    .await;
    assert_eq!(first["type"], "worktree.cleanup.error", "{first}");
    let second = rpc(
        &mut ws,
        "worktree.cleanup",
        json!({"operation_id": "op-stable", "path": "two"}),
    )
    .await;
    assert_eq!(second["code"], "invalid_request", "{second}");
    assert_eq!(
        second["error"], "this action was started with other values",
        "{second}"
    );
}

#[tokio::test]
async fn unusable_requests_are_refused() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let created = rpc(&mut ws, "thread.create", json!({"title": "First"})).await;
    let thread = created["payload"]["thread_id"].clone();
    for (kind, payload) in [
        ("ping", json!("text")),
        ("settings.get", json!([])),
        (
            "thread.message",
            json!({"thread_id": thread, "content": "  "}),
        ),
        ("thread.message", json!({"thread_id": thread})),
        (
            "run.start",
            json!({"thread_id": thread, "prompt": "x", "timeout_seconds": "soon"}),
        ),
        ("events.since", json!({"since": -1})),
        ("events.since", json!({"since": 1_000_000_000})),
    ] {
        let reply = rpc(&mut ws, kind, payload.clone()).await;
        assert_eq!(
            reply["code"], "invalid_request",
            "{kind} {payload}: {reply}"
        );
    }
}

fn copy_folder(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_folder(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[tokio::test]
async fn opens_data_made_by_the_python_broker() {
    let home = TempDir::new().unwrap();
    let folder = TempDir::new().unwrap();
    let data = folder.path().join("data");
    let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/python-broker-data");
    copy_folder(&sample, &data);
    let project = dunce::canonicalize(home.path()).unwrap().join("sample");
    fs::create_dir(&project).unwrap();
    let registered = json!([project]).to_string();
    fs::write(data.join("projects.json"), &registered).unwrap();

    let mut broker = start_broker_in(home.path(), &data).await;
    // The second start reads what the first one saved.
    for _ in 0..2 {
        let mut ws = pair(&broker).await;
        let listed = rpc(&mut ws, "thread.list", json!({})).await;
        let threads = listed["payload"]["threads"].as_array().unwrap();
        let titles: Vec<_> = threads.iter().map(|thread| &thread["title"]).collect();
        assert_eq!(
            titles,
            ["Fix the login page", "Write the guide"],
            "{listed}"
        );
        let first = &threads[0]["thread_id"];
        assert_eq!(first, "6056e382-441d-42fa-b64e-186472604596");
        assert_eq!(threads[0]["status"], "active", "{listed}");
        assert_eq!(threads[0]["model_id"], "gpt-5.5", "{listed}");

        let opened = rpc(&mut ws, "thread.get", json!({"thread_id": first})).await;
        let messages = opened["payload"]["messages"].as_array().unwrap();
        let texts: Vec<_> = messages
            .iter()
            .map(|m| (&m["role"], &m["content"]))
            .collect();
        assert_eq!(
            json!(texts),
            json!([
                ["user", "Where is the login page?"],
                ["user", "Say hello"],
                ["assistant", "stand-in reply"],
            ]),
            "{opened}"
        );
        assert!(messages[0]["created_at_ms"].as_i64().unwrap() > 1_700_000_000_000);

        let runs = rpc(&mut ws, "run.list", json!({})).await;
        assert_eq!(
            runs["payload"]["runs"].as_array().unwrap().len(),
            1,
            "{runs}"
        );
        let run = &runs["payload"]["runs"][0];
        assert_eq!(run["run_id"], "44f1d661-1652-47fb-a3eb-9ca1c27b28ef");
        assert_eq!(run["thread_id"], *first);
        assert_eq!(run["status"], "completed");

        let automations = rpc(&mut ws, "automation.list", json!({})).await;
        let automation = &automations["payload"]["automations"][0];
        assert_eq!(automation["name"], "Daily", "{automations}");
        // 2100-01-01T00:00:00Z keeps the imported fixture automation from firing during this test.
        assert_eq!(
            automation["next_run_at_ms"].as_i64(),
            Some(4_102_444_800_000),
            "{automations}"
        );

        let projects = rpc(&mut ws, "project.list", json!({})).await;
        let paths = projects["payload"]["projects"].as_array().unwrap();
        assert!(
            paths.iter().any(|p| p["path"] == json!(project)),
            "{projects}"
        );
        broker.restart().await;
    }
    let kept = data.join("before-upgrade");
    assert_eq!(
        fs::read_to_string(kept.join("projects.json")).unwrap(),
        registered
    );
    for name in ["runs.json", "automations.json", "terminals.json"] {
        assert_eq!(
            fs::read(kept.join(name)).unwrap(),
            fs::read(sample.join(name)).unwrap()
        );
    }
}

#[tokio::test]
async fn session_list_shows_who_is_connected_and_drops_revoked_sessions() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let other = pair(&broker).await;
    let listed = rpc(&mut ws, "sessions.list", json!({})).await;
    let sessions = listed["payload"]["sessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 2, "{listed}");
    assert!(sessions.iter().all(|s| s["connected"] == true), "{listed}");

    drop(other);
    let offline = wait_until(5, "one session is offline", async || {
        let listed = rpc(&mut ws, "sessions.list", json!({})).await;
        let sessions = listed["payload"]["sessions"].as_array().unwrap().clone();
        let gone = sessions.into_iter().find(|s| s["connected"] == false)?;
        Some(gone["client_id"].clone())
    })
    .await;
    rpc(&mut ws, "sessions.revoke", json!({"client_id": offline})).await;
    let listed = rpc(&mut ws, "sessions.list", json!({})).await;
    let sessions = listed["payload"]["sessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 1, "{listed}");
    assert_ne!(sessions[0]["client_id"], offline);
}

#[tokio::test]
async fn a_typed_command_runs_in_the_shell_of_the_system() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    // The Terminal page sends these arguments and asks for no variables.
    let shell: &[&str] = if cfg!(windows) {
        &["powershell.exe", "-NoProfile", "-Command"]
    } else {
        &["/bin/sh", "-c"]
    };
    let mut argv = shell.to_vec();
    argv.push("echo \"one two\"");
    let request = rpc(
        &mut ws,
        "terminal.request",
        json!({"argv": argv, "cwd": home.path(), "env_keys": [], "permission_mode": "supervised"}),
    )
    .await["payload"]
        .clone();
    decide(&mut ws, &request, "approved").await;
    let start = json!({"request_id": request["request_id"]});
    let started = rpc(&mut ws, "terminal.start", start).await;
    assert_eq!(started["type"], "terminal.start.ok", "{started}");
    // PowerShell needs 22 seconds when it cannot find its saved list of commands.
    let ended = wait_until(15, "the command ends", async || {
        let listed = rpc(&mut ws, "terminal.list", json!({})).await;
        let terminal = listed["payload"]["terminals"][0].clone();
        (terminal["status"] == "exited" || terminal["status"] == "failed").then_some(terminal)
    })
    .await;
    assert_eq!(ended["exit_code"], 0, "{ended}");
    assert_eq!(ended["output"].as_str().unwrap().trim(), "one two");
}

fn save_codex_session(home: &Path, name: &str, question: &str) {
    let folder = home.join(".codex/sessions/2026");
    fs::create_dir_all(&folder).unwrap();
    let meta = json!({"type": "session_meta", "payload": {"id": name, "cwd": "/work/sample"}});
    let message = json!({"type": "message", "role": "user", "content": question});
    let message = json!({"type": "response_item", "payload": message});
    fs::write(
        folder.join(format!("{name}.jsonl")),
        format!("{meta}\n{message}\n"),
    )
    .unwrap();
}

#[tokio::test]
async fn import_replies_have_the_fields_the_imports_page_reads() {
    let home = TempDir::new().unwrap();
    for number in 1..=3 {
        save_codex_session(
            home.path(),
            &format!("s{number}"),
            &format!("Question {number}"),
        );
    }
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let found = rpc(&mut ws, "imports.discover", json!({})).await;
    let codex = &found["payload"]["harnesses"][0];
    assert_eq!(codex["id"], "codex", "{found}");
    for field in ["installed", "enabled", "suppressed"] {
        assert!(codex[field].is_boolean(), "{field}: {found}");
    }
    assert!(codex["mcp_servers"].is_array() && codex["skills"].is_array());

    let ran = rpc(
        &mut ws,
        "imports.run",
        json!({"harnesses": ["codex"], "reimport": true}),
    )
    .await;
    assert_eq!(ran["payload"]["newly_imported"], 3, "{ran}");
    assert_eq!(ran["payload"]["error"], Value::Null);
    let first = rpc(&mut ws, "imports.sessions", json!({"limit": 2})).await["payload"].clone();
    assert_eq!(first["sessions"].as_array().unwrap().len(), 2, "{first}");
    assert_eq!(
        (&first["has_more"], &first["next_offset"]),
        (&json!(true), &json!(2))
    );
    let last = rpc(
        &mut ws,
        "imports.sessions",
        json!({"limit": 2, "offset": 2}),
    )
    .await;
    assert_eq!(last["payload"]["has_more"], false, "{last}");
    let session = &last["payload"]["sessions"][0];
    let target = json!({"source": session["source"], "session_id": session["session_id"]});
    let opened = rpc(&mut ws, "agent_sessions.open", target).await;
    assert_eq!(
        opened["payload"]["messages"][0]["content"], session["title"],
        "{opened}"
    );
    assert_eq!(opened["payload"]["has_earlier"], false);

    let purged = rpc(&mut ws, "imports.purge", json!({})).await;
    assert_eq!(purged["payload"]["deleted"], 3, "{purged}");
    let set = rpc(&mut ws, "imports.auto.set", json!({"enabled": true})).await;
    assert_eq!(set["payload"]["auto_import"], true, "{set}");
    broker.restart().await;
    let mut ws = pair(&broker).await;
    let status = rpc(&mut ws, "imports.status", json!({})).await["payload"].clone();
    assert_eq!(status["sessions_count"], 0, "{status}");
    let run = &status["last_run"]["sessions"];
    assert_eq!(run["session_files_truncated"], false, "{status}");
}

#[tokio::test]
async fn session_vault_list_fits_chrome_with_many_sessions() {
    let home = TempDir::new().unwrap();
    for number in 0..500 {
        let question = format!("{number:03} {}", "q".repeat(296));
        save_codex_session(home.path(), &format!("bulk-{number:03}"), &question);
    }
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let ran = rpc(&mut ws, "imports.run", json!({"harnesses": ["codex"]})).await;
    assert_eq!(ran["payload"]["newly_imported"], 500, "{ran}");

    let listed = rpc(&mut ws, "agent_sessions.list", json!({"limit": 500})).await;
    assert_eq!(listed["type"], "agent_sessions.list.ok", "{listed}");
    let bytes = serde_json::to_vec(&listed).unwrap().len();
    assert!(bytes < 1_048_576, "vault reply is {bytes} bytes");
    let payload = &listed["payload"];
    let sessions = payload["imported_sessions"].as_array().unwrap();
    assert!(!sessions.is_empty(), "{payload}");
    assert!(
        payload["vault"].get("sessions").is_none(),
        "sessions were sent twice"
    );
    if sessions.len() < 500 {
        assert_eq!(payload["has_more"], true, "{payload}");
        assert_eq!(payload["next_offset"], json!(sessions.len()), "{payload}");
    } else {
        assert_eq!(payload["has_more"], false, "{payload}");
    }
}

#[tokio::test]
async fn import_rpc_rejects_invalid_and_empty_payloads() {
    let home = TempDir::new().unwrap();
    save_codex_session(home.path(), "s1", "Question");
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    rpc(&mut ws, "imports.run", json!({})).await;
    for (kind, payload) in [
        ("imports.run", json!({"harnesses": []})),
        ("imports.run", json!({"harnesses": null})),
        ("imports.run", json!({"harnesses": ["unknown"]})),
        ("imports.run", json!({"reimport": "yes"})),
        ("imports.purge", json!({"harnesses": []})),
        ("imports.purge", json!({"harnesses": "codex"})),
        ("imports.purge", json!(null)),
        ("imports.sessions", json!({"limit": 0})),
        ("imports.sessions", json!({"limit": 501})),
        ("imports.sessions", json!({"offset": -1})),
        ("imports.auto.set", json!({"enabled": "yes"})),
        ("imports.auto.set", json!({})),
        ("imports.harness.set", json!({"harness_id": "codex"})),
        (
            "imports.harness.set",
            json!({"harness_id": "", "enabled": true}),
        ),
        (
            "imports.harness.set",
            json!({"harness_id": "unknown", "enabled": true}),
        ),
    ] {
        let reply = rpc(&mut ws, kind, payload.clone()).await;
        assert_eq!(
            reply["code"], "invalid_request",
            "{kind} {payload}: {reply}"
        );
    }
    let kept = rpc(&mut ws, "imports.sessions", json!({})).await;
    assert_eq!(
        kept["payload"]["total"], 1,
        "a wrong request removes nothing: {kept}"
    );
}

/// Tests and second profiles name another home for the agents. The real one stays untouched.
#[tokio::test]
async fn skills_are_linked_only_into_the_home_of_the_agents() {
    let home = TempDir::new().unwrap();
    let account = TempDir::new().unwrap();
    for root in [home.path(), account.path()] {
        fs::create_dir(root.join(".codex")).unwrap();
    }
    let account_home = account.path().to_string_lossy().into_owned();
    let mut broker = start_broker(home.path()).await;
    broker.stop();
    broker.start_with(&[("HOME", &account_home)]).await;
    let mut ws = pair(&broker).await;
    let reply = rpc(&mut ws, "skills.install", json!({})).await;
    assert_eq!(reply["type"], "skills.install.ok", "{reply}");
    let skill = ".codex/skills/openbrowser/setup/SKILL.md";
    assert!(home.path().join(skill).is_file(), "{reply}");
    assert!(!account.path().join(".codex/skills").exists(), "{reply}");
}

/// A slow sign-in service must not hold up anything else that the page asks for.
#[tokio::test]
async fn the_broker_answers_while_a_key_is_checked() {
    let silent = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}/models", silent.local_addr().unwrap());
    let home = TempDir::new().unwrap();
    let providers = json!({"openai": {"validation_url": address}});
    fs::write(home.path().join("providers.json"), providers.to_string()).unwrap();
    let broker = start_broker(home.path()).await;
    let mut checking = pair(&broker).await;
    let frame = json!({"v": 1, "type": "auth.api_key.validate", "id": "check",
        "payload": {"provider": "openai", "api_key": "any text"}});
    checking
        .send(Message::Text(frame.to_string().into()))
        .await
        .unwrap();
    let (_asked, _) = silent.accept().unwrap();
    let answer = rpc(&mut checking, "thread.list", json!({}));
    let answer = tokio::time::timeout(Duration::from_secs(5), answer).await;
    assert_eq!(answer.expect("the broker waits")["type"], "thread.list.ok");
}

/// A key and a program folder that a user set up in the shell count without any further step.
#[cfg(unix)]
#[tokio::test]
async fn the_shell_file_of_the_user_is_read_and_its_key_is_never_shown() {
    let home = TempDir::new().unwrap();
    let key = "sk-proj-shell-file-demo-4242";
    let shell_file = |note: &str| {
        let text = format!(
            "export PATH=\"$HOME/.custom-agent-bin:$PATH\"\nexport OPENAI_API_KEY=\"{key}\"\nexport MY_NOTE=\"{note}\"\n"
        );
        fs::write(home.path().join(".zshrc"), text).unwrap();
    };
    shell_file("before");
    let agents = home.path().join(".custom-agent-bin");
    fs::create_dir(&agents).unwrap();
    fs::copy(stand_in_agent(), agents.join("cursor-agent")).unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let ask = async |ws: &mut Ws, method: &str, payload: Value| {
        let reply = rpc(ws, method, payload).await;
        assert_eq!(reply["type"], format!("{method}.ok"), "{reply}");
        assert!(!reply.to_string().contains(key), "{method} shows the key");
        reply["payload"].clone()
    };
    let found = ask(&mut ws, "capabilities.get", json!({})).await;
    let harnesses = found["harnesses"].as_array().unwrap();
    assert!(harnesses.iter().any(|agent| agent["id"] == "cursor"));
    let environment = &found["environment"];
    let listed =
        |list: &Value, name: &str| list.as_array().unwrap().iter().any(|item| item == name);
    assert!(
        listed(&environment["sources_loaded"], "~/.zshrc"),
        "{environment}"
    );
    assert!(
        listed(&environment["provider_keys"], "openai"),
        "{environment}"
    );

    let status =
        ask(&mut ws, "auth.status", json!({"provider": "openai"})).await["api_key"].clone();
    assert_eq!(
        (&status["authenticated"], &status["method"]),
        (&json!(true), &json!("env"))
    );
    assert_eq!(
        (&status["env_var"], &status["source"]),
        (&json!("OPENAI_API_KEY"), &json!("~/.zshrc"))
    );

    let note = |shown: &Value| {
        let variables = shown["variables"].as_array().unwrap().iter();
        let mut notes = variables.filter(|variable| variable["key"] == "MY_NOTE");
        notes.next().unwrap()["value_preview"].clone()
    };
    assert_eq!(note(&ask(&mut ws, "env.get", json!({})).await), "before");
    shell_file("after");
    assert_eq!(note(&ask(&mut ws, "env.refresh", json!({})).await), "after");
    let title = json!({"title": format!("my key is {key}")});
    let thread = ask(&mut ws, "thread.create", title.clone()).await["thread_id"].clone();
    let change = json!({"thread_id": thread, "patch": title});
    ask(&mut ws, "thread.update", change).await;
    assert_absent_outside_secret_store(&broker.data_dir(), key);
}

#[cfg(unix)]
#[tokio::test]
async fn only_the_user_can_read_what_the_broker_keeps() {
    use std::os::unix::fs::PermissionsExt;
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    broker.stop();
    let journal = broker.data_dir().join("events.jsonl");
    for (path, mode) in [(broker.data_dir(), 0o755), (journal, 0o644)] {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }
    broker.start().await;
    let mut ws = pair(&broker).await;
    rpc(&mut ws, "thread.create", json!({"title": "private"})).await;
    let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&broker.data_dir()), 0o700);
    for file in files_under(&broker.data_dir()) {
        assert_eq!(mode(&file) & 0o077, 0, "{}", file.display());
    }
}

#[tokio::test]
async fn a_hidden_key_is_never_saved_over_and_a_folder_keeps_its_name() {
    let home = TempDir::new().unwrap();
    let folder = home.path().join("desk-booking-application");
    fs::create_dir(&folder).unwrap();
    let folder = dunce::canonicalize(folder).unwrap();
    let with_key = "key = sk-abcdefghijklmnop1234\nname = a\n";
    fs::write(folder.join("settings.txt"), with_key).unwrap();
    fs::write(folder.join("notes.txt"), "task-scheduler-service\n").unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let request = json!({"source_kind": "local_folder", "target": folder, "confirmed": true});
    let added = rpc(&mut ws, "project.add_source.commit", request).await;
    let project = &added["payload"]["project"];
    assert_eq!(project["path"], json!(folder), "{added}");
    let request = json!({"title": "Work", "project": folder});
    let thread = rpc(&mut ws, "thread.create", request).await;
    assert_eq!(
        thread["payload"]["thread"]["project"],
        json!(folder),
        "{thread}"
    );

    for (name, hidden) in [("settings.txt", true), ("notes.txt", false)] {
        let place = json!({"project_id": project["id"], "path": name});
        let before = fs::read_to_string(folder.join(name)).unwrap();
        let opened = rpc(&mut ws, "project.read", place.clone()).await["payload"].clone();
        assert_eq!(opened["hidden_keys"], hidden, "{opened}");
        let shown = opened["content"].as_str().unwrap();
        assert_eq!(shown == before, !hidden, "{opened}");

        let mut save = place;
        save["content"] = json!(format!("{shown}more\n"));
        save["base_sha256"] = opened["sha256"].clone();
        save["approved"] = json!(true);
        let saved = rpc(&mut ws, "project.write", save).await;
        let after = fs::read_to_string(folder.join(name)).unwrap();
        if hidden {
            assert_eq!(saved["code"], "hidden_keys", "{saved}");
            assert_eq!(after, before);
        } else {
            assert_eq!(after, format!("{before}more\n"), "{saved}");
        }
    }
}

#[cfg(unix)]
fn write_shell_program(dir: &Path, name: &str, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    fs::write(&path, body).unwrap();
    let mut perms = fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms).unwrap();
}

#[cfg(unix)]
fn real_program(name: &str) -> String {
    let out = std::process::Command::new("sh")
        .args(["-c", &format!("command -v {name}")])
        .output()
        .unwrap();
    assert!(out.status.success(), "test needs {name} on PATH");
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[cfg(unix)]
async fn start_broker_with_path_and_env(
    home: &Path,
    path_prefix: &Path,
    extra_env: &[(&str, &str)],
) -> SpawnedBroker {
    start_broker_with_path_and_args(home, path_prefix, extra_env, &[]).await
}

#[cfg(unix)]
async fn start_broker_with_path_and_args(
    home: &Path,
    path_prefix: &Path,
    extra_env: &[(&str, &str)],
    extra_args: &[&str],
) -> SpawnedBroker {
    let dir = TempDir::new().unwrap();
    let data = dir.path().join("data");
    let port = free_port();
    let ready_file = dir.path().join("ready");
    let secret_file = dir.path().join("secret");
    let secret = "test-pairing-secret-0123456789abcdef".to_string();
    fs::write(&secret_file, format!("{secret}\n")).unwrap();
    let mut child = spawn_broker_child_with_args(
        home,
        &data,
        port,
        &secret_file,
        &ready_file,
        Some(path_prefix),
        None,
        None,
        extra_env,
        extra_args,
    );
    let (host_id, _) = wait_for_ready(&mut child, &ready_file).await;
    SpawnedBroker {
        child,
        port,
        secret,
        host_id,
        home: home.to_path_buf(),
        secret_file,
        ready_file,
        tls_cert: None,
        tls_key: None,
        tls_pin: None,
        data,
        _dir: dir,
    }
}

#[cfg(unix)]
async fn thread_list_within_a_second(probe: &mut Ws, during: &str) {
    let started = std::time::Instant::now();
    let listed = rpc(probe, "thread.list", json!({})).await;
    let elapsed = started.elapsed();
    assert_eq!(listed["type"], "thread.list.ok", "{listed}");
    assert!(
        elapsed < Duration::from_secs(1),
        "thread.list waited {elapsed:?} while {during} was running"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn slow_clone_push_and_github_calls_do_not_block_the_broker() {
    let fake_home = TempDir::new().unwrap();
    let bin = TempDir::new().unwrap();
    let real_git = real_program("git");
    write_shell_program(
        bin.path(),
        "git",
        &format!(
            "#!/bin/sh\n\nsub=\"\"\nskip=\"\"\nfor a in \"$@\"; do\n  if [ -n \"$skip\" ]; then skip=\"\"; continue; fi\n  if [ \"$a\" = \"-c\" ]; then skip=1; continue; fi\n  case \"$a\" in -*) continue ;; esac\n  sub=\"$a\"\n  break\ndone\nif [ \"$sub\" = \"clone\" ]; then\n  sleep 3\n  dest=\"\"\n  for a in \"$@\"; do dest=\"$a\"; done\n  mkdir -p \"$dest\"\n  exit 0\nfi\nif [ \"$sub\" = \"push\" ]; then\n  sleep 3\n  exit 0\nfi\nexec {real_git} \"$@\"\n"
        ),
    );
    write_shell_program(
        bin.path(),
        "gh",
        "#!/bin/sh\n\nsleep 3\nif [ \"$2\" = \"view\" ]; then\n  printf '{\"statusCheckRollup\":[]}'\n  exit 0\nfi\nif [ \"$2\" = \"create\" ]; then\n  printf 'https://github.com/example/repo/pull/3\\n'\n  exit 0\nfi\nprintf '[]'\n",
    );

    let broker = start_broker_with_path_and_env(
        fake_home.path(),
        bin.path(),
        &[("HOME", fake_home.path().to_str().unwrap())],
    )
    .await;
    let mut ws = pair(&broker).await;
    let mut probe = pair(&broker).await;

    let repo = fake_home.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    let run_git = |args: &[&str]| {
        let out = std::process::Command::new(&real_git)
            .args(args)
            .current_dir(&repo)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run_git(&["init", "-q", "-b", "main"]);
    run_git(&["config", "user.email", "test@openbrowser.invalid"]);
    run_git(&["config", "user.name", "OpenBrowser Test"]);
    fs::write(repo.join("README.md"), "slow broker fixture\n").unwrap();
    run_git(&["add", "README.md"]);
    run_git(&["commit", "-q", "-m", "seed"]);

    let added = rpc(
        &mut ws,
        "project.add_source.commit",
        json!({
            "source_kind": "local_folder",
            "target": repo.to_string_lossy(),
            "name": "slow-repo",
            "confirmed": true,
        }),
    )
    .await;
    assert_eq!(added["type"], "project.add_source.commit.ok", "{added}");
    let project_id = added["payload"]["project"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let created = rpc(
        &mut ws,
        "worktree.create",
        json!({
            "project_id": project_id,
            "name": "slow-wt",
            "branch": "agent/slow-wt",
            "base": "HEAD",
        }),
    )
    .await;
    assert_eq!(created["type"], "worktree.create.ok", "{created}");
    let wt_id = created["payload"]["worktree"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // A slow gh call must not hold up other connections.
    let (issues, ()) = tokio::join!(
        rpc(&mut ws, "issues.list", json!({"project_id": project_id})),
        async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            thread_list_within_a_second(&mut probe, "issues.list").await;
        }
    );
    assert_eq!(issues["type"], "issues.list.ok", "{issues}");

    // A slow push must not hold up other connections either.
    let (pushed, ()) = tokio::join!(
        rpc(
            &mut ws,
            "git.push",
            json!({"worktree_id": wt_id, "approved": true, "operation_id": "op-slow-push-1"}),
        ),
        async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            thread_list_within_a_second(&mut probe, "git.push").await;
        }
    );
    assert_eq!(pushed["type"], "git.push.ok", "{pushed}");

    // A slow clone must not hold up other connections while it runs.
    let (cloned, ()) = tokio::join!(
        rpc(
            &mut ws,
            "project.add_source.commit",
            json!({
                "source_kind": "github_repo",
                "target": "example/slow-clone",
                "confirmed": true,
            }),
        ),
        async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            thread_list_within_a_second(&mut probe, "project.add_source.commit clone").await;
        }
    );
    assert_eq!(cloned["type"], "project.add_source.commit.ok", "{cloned}");
    assert_eq!(
        cloned["payload"]["project"]["name"], "slow-clone",
        "{cloned}"
    );
}

#[tokio::test]
async fn a_broker_starts_when_a_state_file_is_not_text() {
    let home = TempDir::new().unwrap();
    let data = TempDir::new().unwrap();
    let bytes = [0xff_u8, 0xfe];
    fs::write(data.path().join("connectors.json"), bytes).unwrap();
    let broker = start_broker_in(home.path(), data.path()).await;
    let mut ws = pair(&broker).await;
    let listed = rpc(&mut ws, "connector.list", json!({})).await;
    assert_eq!(listed["type"], "connector.list.ok", "{listed}");
    assert_eq!(
        fs::read(data.path().join("connectors.json.damaged")).unwrap(),
        bytes
    );
    assert!(!data.path().join("connectors.json").exists());
}

#[tokio::test]
async fn snapshots_leave_out_images_and_restore_only_text() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;

    let repo = home.path().join("snap-repo");
    fs::create_dir_all(&repo).unwrap();
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(&repo)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?}: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    git(&["init", "-q", "-b", "main"]);
    git(&["config", "user.email", "test@openbrowser.invalid"]);
    git(&["config", "user.name", "OpenBrowser Test"]);
    let png: Vec<u8> = vec![
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0xff, 0xfe, 0x00, 0x01,
    ];
    fs::write(repo.join("notes.md"), "first\n").unwrap();
    fs::write(repo.join("pixel.png"), &png).unwrap();
    git(&["add", "notes.md", "pixel.png"]);
    git(&["commit", "-q", "-m", "seed"]);

    let added = rpc(
        &mut ws,
        "project.add_source.commit",
        json!({
            "source_kind": "local_folder",
            "target": repo.to_string_lossy(),
            "confirmed": true,
        }),
    )
    .await;
    assert_eq!(added["type"], "project.add_source.commit.ok", "{added}");
    let project_id = added["payload"]["project"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let patched = rpc(
        &mut ws,
        "settings.patch",
        json!({"snapshots_enabled": true}),
    )
    .await;
    assert_eq!(patched["type"], "settings.patch.ok", "{patched}");

    let created = rpc(
        &mut ws,
        "snapshots.create",
        json!({"project_id": project_id, "label": "before"}),
    )
    .await;
    assert_eq!(created["type"], "snapshots.create.ok", "{created}");
    assert_eq!(created["payload"]["snapshot"]["file_count"], 1, "{created}");
    let snapshot_id = created["payload"]["snapshot"]["snapshot_id"]
        .as_str()
        .unwrap()
        .to_string();

    fs::write(repo.join("notes.md"), "changed\n").unwrap();
    let restored = rpc(
        &mut ws,
        "snapshots.restore",
        json!({
            "snapshot_id": snapshot_id,
            "project_id": project_id,
            "approved": true,
        }),
    )
    .await;
    assert_eq!(restored["type"], "snapshots.restore.ok", "{restored}");
    assert_eq!(restored["payload"]["restored_files"], 1, "{restored}");
    assert_eq!(
        fs::read_to_string(repo.join("notes.md")).unwrap(),
        "first\n"
    );
    assert_eq!(fs::read(repo.join("pixel.png")).unwrap(), png);

    // An old snapshot that stored through a lossy decode never overwrites a file that is no text.
    broker.stop();
    let snapshots_path = broker.data_dir().join("snapshots.json");
    let mut saved: Value =
        serde_json::from_str(&fs::read_to_string(&snapshots_path).unwrap()).unwrap();
    let files = saved["data"][snapshot_id.as_str()]["files"]
        .as_object_mut()
        .unwrap();
    files.insert(
        "pixel.png".to_string(),
        json!(String::from_utf8_lossy(&png)),
    );
    fs::write(&snapshots_path, serde_json::to_string(&saved).unwrap()).unwrap();
    broker.start().await;
    let mut ws = pair(&broker).await;
    let restored = rpc(
        &mut ws,
        "snapshots.restore",
        json!({
            "snapshot_id": snapshot_id,
            "project_id": project_id,
            "approved": true,
        }),
    )
    .await;
    assert_eq!(restored["type"], "snapshots.restore.ok", "{restored}");
    assert_eq!(restored["payload"]["restored_files"], 1, "{restored}");
    assert_eq!(fs::read(repo.join("pixel.png")).unwrap(), png);
}

#[cfg(target_os = "macos")]
#[tokio::test]
async fn a_mac_without_developer_tools_is_never_asked_to_install_them() {
    let home = TempDir::new().unwrap();
    let bin = TempDir::new().unwrap();
    let marker = bin.path().join("git-started.txt");
    write_shell_program(bin.path(), "xcode-select", "#!/bin/sh\nexit 1\n");
    write_shell_program(
        bin.path(),
        "git",
        &format!("#!/bin/sh\necho \"$*\" >> '{}'\nexit 1\n", marker.display()),
    );
    let broker = start_broker_with_path_and_args(
        home.path(),
        bin.path(),
        &[],
        &["--no-local-harness-discovery"],
    )
    .await;
    let mut ws = pair(&broker).await;
    let status = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(status["payload"]["git"], false, "{status}");

    let folder = home.path().join("new-app");
    let added = rpc(
        &mut ws,
        "project.add_source.commit",
        json!({
            "source_kind": "new_project",
            "target": folder.to_string_lossy(),
            "confirmed": true,
        }),
    )
    .await;
    assert_eq!(added["type"], "project.add_source.commit.ok", "{added}");
    assert!(folder.is_dir(), "the folder must still be created");
    assert!(
        !folder.join(".git").exists(),
        "no git repo without developer tools"
    );
    let listed = rpc(&mut ws, "project.list", json!({})).await;
    assert_eq!(listed["type"], "project.list.ok", "{listed}");
    let started = fs::read_to_string(&marker).unwrap_or_default();
    assert!(
        !marker.exists(),
        "git must never be started when the developer tools are missing: {started:?}"
    );
}
