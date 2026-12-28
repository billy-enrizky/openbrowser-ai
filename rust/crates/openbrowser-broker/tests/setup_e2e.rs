//! The setup status of the broker: from an empty home folder to a ready agent. Runs on macOS,
//! Linux and Windows.

mod support;

use futures_util::StreamExt;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use support::*;
use tempfile::TempDir;
use tungstenite::Message;

/// A broker that looks for agents only inside its own home folder, so the computer's own
/// agents never change a test.
async fn start_setup_broker(home: &Path, extra_env: &[(&str, &str)]) -> SpawnedBroker {
    let dir = TempDir::new().unwrap();
    let data = dir.path().join("data");
    let port = free_port();
    let ready = dir.path().join("ready.json");
    let secret_file = dir.path().join("pairing-secret");
    let secret = "test-pairing-secret-0123456789abcdef".to_string();
    fs::write(&secret_file, format!("{secret}\n")).unwrap();
    let mut child = spawn_broker_child_with_args(
        home,
        &data,
        port,
        &secret_file,
        &ready,
        None,
        None,
        None,
        extra_env,
        &["--no-local-harness-discovery"],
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

/// Copies the stand-in agent into the home under the name a real agent installs with.
fn install_fake_agent(home: &Path, name: &str) -> PathBuf {
    let bin = home.join(".local/bin");
    fs::create_dir_all(&bin).unwrap();
    let file = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let dest = bin.join(file);
    fs::copy(stand_in_agent(), &dest).unwrap();
    dest
}

fn agent<'a>(status: &'a Value, id: &str) -> &'a Value {
    status["agents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["id"] == id)
        .unwrap_or_else(|| panic!("no agent {id} in {status}"))
}

async fn next_reply(ws: &mut Ws, id: &str) -> Value {
    loop {
        let next = tokio::time::timeout(Duration::from_secs(20), ws.next())
            .await
            .expect("reply timeout")
            .expect("stream closed")
            .expect("ws frame");
        if let Message::Text(text) = next {
            let value: Value = serde_json::from_str(&text).unwrap();
            if value.get("id").and_then(Value::as_str) == Some(id) {
                return value;
            }
        }
    }
}

#[tokio::test]
async fn status_names_all_four_agents_when_nothing_is_installed() {
    let home = TempDir::new().unwrap();
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;
    let reply = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(reply["type"], "setup.status.ok", "{reply}");
    let status = &reply["payload"];
    let agents = status["agents"].as_array().unwrap();
    assert_eq!(agents.len(), 4);
    let ids: Vec<&str> = agents.iter().map(|a| a["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["codex", "claude-code", "cursor", "opencode"]);
    for a in agents {
        assert_eq!(a["installed"], false, "{a}");
        assert_eq!(a["ready"], false, "{a}");
        assert!(a["version"].is_null(), "{a}");
        assert!(
            a["install"].as_str().unwrap().starts_with("https://"),
            "{a}"
        );
    }
    assert_eq!(agent(status, "codex")["sign_in"], "login");
    assert_eq!(agent(status, "claude-code")["sign_in"], "auth login");
    assert_eq!(agent(status, "cursor")["sign_in"], "login");
    assert_eq!(agent(status, "opencode")["sign_in"], "");
    assert_eq!(status["next"], "agents");
    assert_eq!(status["project"], false);
    assert!(status["git"].is_boolean());
}

#[tokio::test]
async fn an_agent_that_works_through_its_own_settings_is_ready() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let codex_dir = home.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(
        codex_dir.join("config.toml"),
        "model_provider = \"my-provider\"\n\n[model_providers.my-provider]\nenv_key = \"OPENBROWSER_TEST_PROVIDER_KEY\"\n",
    )
    .unwrap();
    let broker = start_setup_broker(
        home.path(),
        &[("OPENBROWSER_TEST_PROVIDER_KEY", "test-value")],
    )
    .await;
    let mut ws = pair(&broker).await;
    let reply = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(reply["type"], "setup.status.ok", "{reply}");
    let codex = agent(&reply["payload"], "codex");
    assert_eq!(codex["installed"], true, "{codex}");
    assert_eq!(codex["version"], "codex-cli 0.180.0", "{codex}");
    // The status command answers "Not logged in"; the person's own settings decide.
    assert_eq!(codex["ready"], true, "{codex}");
    assert_eq!(codex["method"], "settings", "{codex}");
    assert_eq!(agent(&reply["payload"], "claude-code")["installed"], false);
}

#[tokio::test]
async fn a_slow_status_command_does_not_block_other_requests() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let broker =
        start_setup_broker(home.path(), &[("OPENBROWSER_STAND_IN_STATUS_MS", "5000")]).await;
    let mut slow = pair(&broker).await;
    let mut probe = pair(&broker).await;

    let id = uuid::Uuid::new_v4().to_string();
    let frame = json!({"v": 1, "type": "setup.status", "id": id, "payload": {}});
    slow.send(Message::Text(frame.to_string().into()))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let started = Instant::now();
    let pong = rpc(&mut probe, "ping", json!({})).await;
    assert_eq!(pong["type"], "ping.ok", "{pong}");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "ping waited {:?} while the status command ran",
        started.elapsed()
    );

    let reply = next_reply(&mut slow, &id).await;
    assert_eq!(reply["type"], "setup.status.ok", "{reply}");
    let codex = agent(&reply["payload"], "codex");
    assert_eq!(codex["installed"], true, "{codex}");
    assert_eq!(codex["ready"], false, "{codex}");
}

#[tokio::test]
async fn opencode_two_settings_are_read() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "opencode");
    let config_dir = home.path().join(".config/opencode");
    fs::create_dir_all(&config_dir).unwrap();
    fs::write(
        config_dir.join("opencode.json"),
        "{\"providers\": {\"my-provider\": {\"options\": {\"apiKey\": \"test-value\"}}}}",
    )
    .unwrap();
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;
    let reply = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(reply["type"], "setup.status.ok", "{reply}");
    let opencode = agent(&reply["payload"], "opencode");
    assert_eq!(opencode["installed"], true, "{opencode}");
    assert_eq!(opencode["version"], "opencode v2.6.7", "{opencode}");
    assert_eq!(opencode["ready"], true, "{opencode}");
    assert_eq!(opencode["method"], "settings", "{opencode}");
    assert_eq!(opencode["sign_in"], "");
    let accounts: Vec<&str> = opencode["accounts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_str().unwrap())
        .collect();
    assert_eq!(
        accounts,
        ["api_key", "bedrock", "vertex", "azure", "litellm"]
    );
}

#[test]
fn a_paired_remote_device_cannot_ask_for_the_setup() {
    let mut payload = json!({});
    let denied = openbrowser_broker_core::remote_policy::authorize_remote_rpc(
        "setup.status",
        "supervised",
        &mut payload,
    )
    .expect_err("a remote device must not read the setup");
    assert!(denied.contains("remote_method_denied"), "{denied}");
    for method in [
        "agent.install",
        "agent.sign_in",
        "agent.sign_in.cancel",
        "agent.account.save",
        "agent.account.clear",
    ] {
        let mut payload = json!({});
        let denied = openbrowser_broker_core::remote_policy::authorize_remote_rpc(
            method,
            "full-access",
            &mut payload,
        )
        .expect_err("a remote device must not change an agent");
        assert!(
            denied.contains("remote_method_denied"),
            "{method}: {denied}"
        );
    }
}
