//! Broker behavior seen by the extension. Every test here runs on macOS, Linux and Windows.

mod support;

use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use support::*;
use tempfile::TempDir;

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
