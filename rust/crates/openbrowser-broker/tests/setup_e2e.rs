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
async fn start_setup_broker_with_args(
    home: &Path,
    extra_env: &[(&str, &str)],
    extra_args: &[&str],
) -> SpawnedBroker {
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
        extra_args,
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

async fn start_setup_broker(home: &Path, extra_env: &[(&str, &str)]) -> SpawnedBroker {
    start_setup_broker_with_args(home, extra_env, &["--no-local-harness-discovery"]).await
}

/// A broker that can start runs of the stand-in agents, for the tests that check what a run
/// receives and what it leaves behind.
async fn start_run_broker(home: &Path, extra_env: &[(&str, &str)]) -> SpawnedBroker {
    start_setup_broker_with_args(home, extra_env, &[]).await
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

fn command_for(agent_id: &str) -> &'static str {
    match agent_id {
        "codex" => "codex",
        "claude-code" => "claude",
        "cursor" => "cursor-agent",
        "opencode" => "opencode",
        other => panic!("no command for {other}"),
    }
}

fn sh_quote(path: &Path) -> String {
    path.to_string_lossy().replace('\'', "'\\''")
}

fn ps_quote(path: &Path) -> String {
    path.to_string_lossy().replace('\'', "''")
}

/// Writes the made-up installer of an agent into the folder a broker with a made-up home
/// accepts and the person's own broker never reads.
fn write_installer_script(home: &Path, agent_id: &str, body: &str) {
    let dir = home.join(".openbrowser/test-installers");
    fs::create_dir_all(&dir).unwrap();
    if cfg!(windows) {
        fs::write(
            dir.join(format!("{agent_id}.ps1")),
            format!("$ErrorActionPreference = 'Stop'\n{body}\n"),
        )
        .unwrap();
    } else {
        fs::write(
            dir.join(format!("{agent_id}.sh")),
            format!("#!/usr/bin/env bash\nset -e\n{body}\n"),
        )
        .unwrap();
    }
}

/// The body of a made-up installer that puts the stand-in agent where the broker looks.
fn stand_in_install_body(agent_id: &str) -> String {
    let command = command_for(agent_id);
    let source = stand_in_agent().to_string_lossy().into_owned();
    if cfg!(windows) {
        format!(
            "New-Item -ItemType Directory -Force -Path (Join-Path $HOME '.local\\bin') | Out-Null\nCopy-Item -LiteralPath '{}' -Destination (Join-Path $HOME '.local\\bin\\{command}.exe') -Force",
            ps_quote(Path::new(&source))
        )
    } else {
        format!(
            "mkdir -p \"$HOME/.local/bin\"\ncp '{}' \"$HOME/.local/bin/{command}\"\nchmod +x \"$HOME/.local/bin/{command}\"",
            sh_quote(Path::new(&source))
        )
    }
}

fn append_ran(path: &Path) -> String {
    if cfg!(windows) {
        format!("Add-Content -LiteralPath '{}' -Value 'ran'", ps_quote(path))
    } else {
        format!("echo ran >> '{}'", sh_quote(path))
    }
}

fn sleep_seconds(seconds: u32) -> String {
    if cfg!(windows) {
        format!("Start-Sleep -Seconds {seconds}")
    } else {
        format!("sleep {seconds}")
    }
}

/// Waits for one progress event of an install. Events that arrive before the reply are read
/// and dropped by `rpc`, so callers wait for the final state and never for "downloading".
async fn wait_for_install_progress(ws: &mut Ws, agent_id: &str, state: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for {agent_id} to reach {state}"
        );
        let next = tokio::time::timeout(remaining, ws.next())
            .await
            .expect("progress timeout")
            .expect("stream closed")
            .expect("ws frame");
        if let Message::Text(text) = next {
            let value: Value = serde_json::from_str(&text).unwrap();
            if value["type"] == "event"
                && value["event"] == "agent.install.progress"
                && value["payload"]["agent_id"] == agent_id
                && value["payload"]["state"] == state
            {
                return value;
            }
        }
    }
}

async fn restart_setup_broker(broker: &mut SpawnedBroker) {
    broker.stop();
    broker.child = spawn_broker_child_with_args(
        &broker.home,
        &broker.data_dir(),
        broker.port,
        &broker.secret_file,
        &broker.ready_file,
        None,
        None,
        None,
        &[],
        &["--no-local-harness-discovery"],
    );
    let (host_id, _) = wait_for_ready(&mut broker.child, &broker.ready_file).await;
    broker.host_id = host_id;
}

fn progress_matches(value: &Value, event: &str, agent_id: &str, state: &str) -> bool {
    value["type"] == "event"
        && value["event"] == event
        && value["payload"]["agent_id"] == agent_id
        && value["payload"]["state"] == state
}

/// Waits for a progress event, taking into account the ones that arrived before the reply.
async fn expect_progress(
    ws: &mut Ws,
    early: &[Value],
    event: &str,
    agent_id: &str,
    state: &str,
) -> Value {
    if let Some(found) = early
        .iter()
        .find(|value| progress_matches(value, event, agent_id, state))
    {
        return found.clone();
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for {event} {agent_id} {state}"
        );
        let next = tokio::time::timeout(remaining, ws.next())
            .await
            .expect("progress timeout")
            .expect("stream closed")
            .expect("ws frame");
        if let Message::Text(text) = next {
            let value: Value = serde_json::from_str(&text).unwrap();
            if progress_matches(&value, event, agent_id, state) {
                return value;
            }
        }
    }
}

async fn expect_sign_in_url(ws: &mut Ws, early: &[Value]) -> Value {
    let matches = |value: &Value| {
        value["type"] == "event"
            && value["event"] == "agent.sign_in.progress"
            && value["payload"]["state"] == "waiting"
            && value["payload"]["url"].is_string()
    };
    if let Some(found) = early.iter().find(|value| matches(value)) {
        return found.clone();
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for the sign-in url"
        );
        let next = tokio::time::timeout(remaining, ws.next())
            .await
            .expect("url timeout")
            .expect("stream closed")
            .expect("ws frame");
        if let Message::Text(text) = next {
            let value: Value = serde_json::from_str(&text).unwrap();
            if matches(&value) {
                return value;
            }
        }
    }
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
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

#[tokio::test]
async fn installing_makes_the_agent_available_without_a_restart() {
    let home = TempDir::new().unwrap();
    write_installer_script(home.path(), "codex", &stand_in_install_body("codex"));
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;

    let before = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(before["type"], "setup.status.ok", "{before}");
    assert_eq!(agent(&before["payload"], "codex")["installed"], false);
    assert_eq!(before["payload"]["next"], "agents");

    let reply = rpc(&mut ws, "agent.install", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["type"], "agent.install.ok", "{reply}");
    assert_eq!(reply["payload"]["agent_id"], "codex");
    assert_eq!(reply["payload"]["started"], true, "{reply}");

    let done = wait_for_install_progress(&mut ws, "codex", "done").await;
    assert!(done["payload"]["error"].is_null(), "{done}");

    let after = rpc(&mut ws, "setup.status", json!({})).await;
    let codex = agent(&after["payload"], "codex");
    assert_eq!(codex["installed"], true, "{codex}");
    assert_eq!(codex["version"], "codex-cli 0.180.0", "{codex}");
    assert_eq!(after["payload"]["next"], "sign_in");
}

#[tokio::test]
async fn a_failed_installer_says_so_and_can_be_tried_again() {
    let home = TempDir::new().unwrap();
    let counter = home.path().join("install-count.txt");
    write_installer_script(
        home.path(),
        "codex",
        &format!("{}\nexit 1", append_ran(&counter)),
    );
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;

    let reply = rpc(&mut ws, "agent.install", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["payload"]["started"], true, "{reply}");
    let failed = wait_for_install_progress(&mut ws, "codex", "failed").await;
    assert_eq!(
        failed["payload"]["error"], "Codex could not be installed. Try again.",
        "{failed}"
    );

    let after_failure = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(
        agent(&after_failure["payload"], "codex")["installed"],
        false
    );

    write_installer_script(
        home.path(),
        "codex",
        &format!(
            "{}\n{}",
            append_ran(&counter),
            stand_in_install_body("codex")
        ),
    );
    let retry = rpc(&mut ws, "agent.install", json!({"agent_id": "codex"})).await;
    assert_eq!(retry["payload"]["started"], true, "{retry}");
    let done = wait_for_install_progress(&mut ws, "codex", "done").await;
    assert!(done["payload"]["error"].is_null(), "{done}");

    let after = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(agent(&after["payload"], "codex")["installed"], true);
    assert_eq!(fs::read_to_string(&counter).unwrap().lines().count(), 2);
}

#[tokio::test]
async fn two_clicks_start_one_installer() {
    let home = TempDir::new().unwrap();
    let counter = home.path().join("install-count.txt");
    write_installer_script(
        home.path(),
        "codex",
        &format!(
            "{}\n{}\n{}",
            append_ran(&counter),
            sleep_seconds(1),
            stand_in_install_body("codex")
        ),
    );
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;

    let first = rpc(&mut ws, "agent.install", json!({"agent_id": "codex"})).await;
    assert_eq!(first["payload"]["started"], true, "{first}");
    let second = rpc(&mut ws, "agent.install", json!({"agent_id": "codex"})).await;
    assert_eq!(second["payload"]["started"], false, "{second}");

    wait_for_install_progress(&mut ws, "codex", "done").await;
    assert_eq!(fs::read_to_string(&counter).unwrap().lines().count(), 1);
    let status = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(agent(&status["payload"], "codex")["installed"], true);
}

#[tokio::test]
async fn an_unknown_agent_is_refused() {
    let home = TempDir::new().unwrap();
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;
    let reply = rpc(
        &mut ws,
        "agent.install",
        json!({"agent_id": "not-an-agent"}),
    )
    .await;
    assert_eq!(reply["type"], "agent.install.error", "{reply}");
    assert_eq!(reply["code"], "invalid_request", "{reply}");
    assert_eq!(reply["error"], "unknown agent", "{reply}");
}

#[tokio::test]
async fn an_address_in_the_request_is_ignored() {
    let home = TempDir::new().unwrap();
    write_installer_script(home.path(), "codex", &stand_in_install_body("codex"));
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;
    let reply = rpc(
        &mut ws,
        "agent.install",
        json!({
            "agent_id": "codex",
            "url": "http://127.0.0.1:9/evil.sh",
            "address": "http://127.0.0.1:9/evil.sh",
            "command": "echo should not run",
        }),
    )
    .await;
    assert_eq!(reply["payload"]["started"], true, "{reply}");
    wait_for_install_progress(&mut ws, "codex", "done").await;
    let status = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(agent(&status["payload"], "codex")["installed"], true);
}

#[tokio::test]
async fn a_restart_in_the_middle_leaves_no_running_installer_and_offers_it_again() {
    let home = TempDir::new().unwrap();
    let pidfile = home.path().join("installer.pid");
    let body = if cfg!(windows) {
        format!(
            "$PID | Set-Content -LiteralPath '{}'\nStart-Sleep -Seconds 120",
            ps_quote(&pidfile)
        )
    } else {
        format!("echo $$ > '{}'\nsleep 120", sh_quote(&pidfile))
    };
    write_installer_script(home.path(), "codex", &body);
    let mut broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;

    let reply = rpc(&mut ws, "agent.install", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["payload"]["started"], true, "{reply}");
    let pid: u32 = wait_until(20, "the installer writes its pid", || async {
        fs::read_to_string(&pidfile)
            .ok()
            .and_then(|text| text.trim().parse().ok())
    })
    .await;
    assert!(process_running(pid));
    drop(ws);

    restart_setup_broker(&mut broker).await;
    wait_until(20, "the restarted broker ends the installer", || async {
        (!process_running(pid)).then_some(())
    })
    .await;

    let mut ws = pair(&broker).await;
    let status = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(agent(&status["payload"], "codex")["installed"], false);
    assert_eq!(status["payload"]["next"], "agents");

    write_installer_script(home.path(), "codex", &stand_in_install_body("codex"));
    let retry = rpc(&mut ws, "agent.install", json!({"agent_id": "codex"})).await;
    assert_eq!(retry["payload"]["started"], true, "{retry}");
    wait_for_install_progress(&mut ws, "codex", "done").await;
    let after = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(agent(&after["payload"], "codex")["installed"], true);
}

#[tokio::test]
async fn signing_in_finishes_when_the_status_command_says_so() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let signed_in_file = home.path().join("signed-in.flag");
    let broker = start_setup_broker(
        home.path(),
        &[(
            "OPENBROWSER_STAND_IN_SIGNED_IN_FILE",
            signed_in_file.to_str().unwrap(),
        )],
    )
    .await;
    let mut ws = pair(&broker).await;
    let before = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(
        agent(&before["payload"], "codex")["ready"],
        false,
        "{before}"
    );
    assert_eq!(before["payload"]["next"], "sign_in");

    let (reply, early) =
        rpc_with_events(&mut ws, "agent.sign_in", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["type"], "agent.sign_in.ok", "{reply}");
    assert_eq!(reply["payload"]["started"], true, "{reply}");
    expect_progress(
        &mut ws,
        &early,
        "agent.sign_in.progress",
        "codex",
        "waiting",
    )
    .await;

    fs::write(&signed_in_file, "1").unwrap();
    let done = expect_progress(&mut ws, &early, "agent.sign_in.progress", "codex", "done").await;
    assert!(done["payload"]["error"].is_null(), "{done}");

    let after = rpc(&mut ws, "setup.status", json!({})).await;
    let codex = agent(&after["payload"], "codex");
    assert_eq!(codex["ready"], true, "{codex}");
    assert_eq!(codex["method"], "sign_in", "{codex}");
}

#[tokio::test]
async fn cancel_ends_the_sign_in_program_and_its_children() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let pid_file = home.path().join("sign-in.pids");
    let broker = start_setup_broker(
        home.path(),
        &[("OPENBROWSER_STAND_IN_PID_FILE", pid_file.to_str().unwrap())],
    )
    .await;
    let mut ws = pair(&broker).await;
    let (reply, early) =
        rpc_with_events(&mut ws, "agent.sign_in", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["payload"]["started"], true, "{reply}");
    expect_progress(
        &mut ws,
        &early,
        "agent.sign_in.progress",
        "codex",
        "waiting",
    )
    .await;

    let pids: Vec<u32> = wait_until(20, "the sign-in program writes two pids", || async {
        let text = fs::read_to_string(&pid_file).ok()?;
        let pids: Vec<u32> = text
            .lines()
            .filter_map(|line| line.trim().parse().ok())
            .collect();
        (pids.len() >= 2).then_some(pids)
    })
    .await;
    assert!(pids.iter().all(|pid| process_running(*pid)), "{pids:?}");

    let (cancel, early_cancel) = rpc_with_events(
        &mut ws,
        "agent.sign_in.cancel",
        json!({"agent_id": "codex"}),
    )
    .await;
    assert_eq!(cancel["type"], "agent.sign_in.cancel.ok", "{cancel}");
    assert_eq!(cancel["payload"]["cancelled"], true, "{cancel}");
    expect_progress(
        &mut ws,
        &early_cancel,
        "agent.sign_in.progress",
        "codex",
        "cancelled",
    )
    .await;

    wait_until(20, "the sign-in program and its child are gone", || async {
        pids.iter().all(|pid| !process_running(*pid)).then_some(())
    })
    .await;

    let again = rpc(
        &mut ws,
        "agent.sign_in.cancel",
        json!({"agent_id": "codex"}),
    )
    .await;
    assert_eq!(again["payload"]["cancelled"], false, "{again}");
}

#[tokio::test]
async fn a_sign_in_that_nobody_finishes_ends() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let broker = start_setup_broker(
        home.path(),
        &[("OPENBROWSER_BROKER_SIGN_IN_LIMIT_MS", "2000")],
    )
    .await;
    let mut ws = pair(&broker).await;
    let (reply, early) =
        rpc_with_events(&mut ws, "agent.sign_in", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["payload"]["started"], true, "{reply}");
    let started = Instant::now();
    let failed =
        expect_progress(&mut ws, &early, "agent.sign_in.progress", "codex", "failed").await;
    assert!(
        started.elapsed() >= Duration::from_secs(1),
        "sign-in ended before its limit: {:?}",
        started.elapsed()
    );
    assert_eq!(
        failed["payload"]["error"], "Codex did not finish signing in. Try again.",
        "{failed}"
    );

    let again = rpc(&mut ws, "agent.sign_in", json!({"agent_id": "codex"})).await;
    assert_eq!(again["payload"]["started"], true, "{again}");
    let (cancel, early_cancel) = rpc_with_events(
        &mut ws,
        "agent.sign_in.cancel",
        json!({"agent_id": "codex"}),
    )
    .await;
    assert_eq!(cancel["payload"]["cancelled"], true, "{cancel}");
    expect_progress(
        &mut ws,
        &early_cancel,
        "agent.sign_in.progress",
        "codex",
        "cancelled",
    )
    .await;
}

#[tokio::test]
async fn the_page_gets_the_address_when_no_browser_opens() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let broker = start_setup_broker(
        home.path(),
        &[(
            "OPENBROWSER_STAND_IN_SIGN_IN_URL",
            "https://auth.openai.com/oauth/authorize?test=1",
        )],
    )
    .await;
    let mut ws = pair(&broker).await;
    let (reply, early) =
        rpc_with_events(&mut ws, "agent.sign_in", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["payload"]["started"], true, "{reply}");

    let waiting = expect_sign_in_url(&mut ws, &early).await;
    assert_eq!(
        waiting["payload"]["url"], "https://auth.openai.com/oauth/authorize?test=1",
        "{waiting}"
    );
    for event in &early {
        if let Some(url) = event["payload"]["url"].as_str() {
            assert!(!url.contains("evil.example"), "{event}");
            assert!(!url.contains("insecure"), "{event}");
        }
    }

    let (cancel, early_cancel) = rpc_with_events(
        &mut ws,
        "agent.sign_in.cancel",
        json!({"agent_id": "codex"}),
    )
    .await;
    assert_eq!(cancel["payload"]["cancelled"], true, "{cancel}");
    expect_progress(
        &mut ws,
        &early_cancel,
        "agent.sign_in.progress",
        "codex",
        "cancelled",
    )
    .await;
}

#[tokio::test]
async fn nothing_the_program_prints_is_kept() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let mark = "made-up-sign-in-mark-7f3a9c";
    let mut broker = start_setup_broker(
        home.path(),
        &[
            ("OPENBROWSER_STAND_IN_MARK", mark),
            ("OPENBROWSER_BROKER_SIGN_IN_LIMIT_MS", "4000"),
        ],
    )
    .await;
    let stderr = broker.child.stderr.take().expect("broker stderr");
    let log = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let log_writer = log.clone();
    let log_reader = std::thread::spawn(move || {
        use std::io::Read;
        let mut text = String::new();
        let mut stderr = stderr;
        let _ = stderr.read_to_string(&mut text);
        *log_writer.lock().unwrap() = text;
    });

    let mut ws = pair(&broker).await;
    let (reply, early) =
        rpc_with_events(&mut ws, "agent.sign_in", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["payload"]["started"], true, "{reply}");
    let failed =
        expect_progress(&mut ws, &early, "agent.sign_in.progress", "codex", "failed").await;
    assert!(
        !failed["payload"]["error"]
            .as_str()
            .unwrap_or("")
            .contains(mark),
        "{failed}"
    );
    assert!(!serde_json::to_string(&early).unwrap().contains(mark));

    broker.stop();
    log_reader.join().expect("broker log reader");
    let broker_log = log.lock().unwrap().clone();
    assert!(
        !broker_log.contains(mark),
        "mark kept in broker log: {broker_log}"
    );

    for path in files_under(&broker.data_dir()) {
        let bytes = fs::read(&path).unwrap();
        assert!(
            !contains_bytes(&bytes, mark.as_bytes()),
            "mark kept in {}",
            path.display()
        );
    }
}

fn account_results(reply: &Value) -> &Vec<Value> {
    reply["payload"]["results"]
        .as_array()
        .unwrap_or_else(|| panic!("no results in {reply}"))
}

async fn save_account(
    ws: &mut Ws,
    agent_ids: &[&str],
    kind: &str,
    fields: Value,
    model: Option<&str>,
) -> Value {
    rpc(
        ws,
        "agent.account.save",
        json!({"agent_ids": agent_ids, "kind": kind, "fields": fields, "model": model}),
    )
    .await
}

async fn create_thread(ws: &mut Ws) -> Value {
    let reply = rpc(ws, "thread.create", json!({"title": "Account"})).await;
    assert_eq!(reply["type"], "thread.create.ok", "{reply}");
    reply["payload"]["thread_id"].clone()
}

async fn start_run(ws: &mut Ws, thread_id: &Value, prompt: &str) -> Value {
    let caps = rpc(ws, "capabilities.get", json!({})).await;
    let harnesses = caps["payload"]["harnesses"].as_array().unwrap();
    let codex = harnesses.iter().find(|item| item["id"] == "codex").unwrap();
    let model = &codex["models"][0];
    let reply = rpc(
        ws,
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
    assert_eq!(reply["type"], "run.start.ok", "{reply}");
    reply["payload"]["run_id"].clone()
}

async fn wait_run_end(ws: &mut Ws, run_id: &Value) -> Value {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let reply = rpc(ws, "run.get", json!({"run_id": run_id})).await;
        let run = reply["payload"]["run"].clone();
        let status = run["status"].as_str().unwrap_or("");
        if matches!(status, "completed" | "failed" | "stopped") {
            return run;
        }
        assert!(Instant::now() < deadline, "run did not end: {run}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn all_events(ws: &mut Ws) -> Vec<Value> {
    let reply = rpc(ws, "events.since", json!({"since": 0, "limit": 1000})).await;
    assert_eq!(reply["type"], "events.since.ok", "{reply}");
    reply["payload"]["events"].as_array().unwrap().clone()
}

#[tokio::test]
async fn a_saved_account_replaces_variables_of_the_shell() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let env_file = home.path().join("agent-env.json");
    let env_file_str = env_file.to_string_lossy().into_owned();
    // The `.openbrowser/.env` shell file is read on every system, unlike `.zshenv`.
    fs::create_dir_all(home.path().join(".openbrowser")).unwrap();
    fs::write(
        home.path().join(".openbrowser/.env"),
        format!(
            "export CODEX_API_KEY=\"old-shell-key\"\nexport OPENBROWSER_ACCOUNT_KEY=\"old-account-key\"\nexport KEEP_ME=\"yes\"\nexport OPENBROWSER_STAND_IN_ENV_FILE=\"{env_file_str}\"\n"
        ),
    )
    .unwrap();
    let broker = start_run_broker(
        home.path(),
        &[("OPENBROWSER_STAND_IN_ENV_FILE", env_file_str.as_str())],
    )
    .await;
    let mut ws = pair(&broker).await;
    let reply = save_account(
        &mut ws,
        &["codex"],
        "api_key",
        json!({"key": "new-account-key"}),
        None,
    )
    .await;
    assert_eq!(account_results(&reply)[0]["ok"], true, "{reply}");
    let _ = fs::remove_file(&env_file);

    let thread = create_thread(&mut ws).await;
    let run_id = start_run(&mut ws, &thread, "Hi").await;
    let run = wait_run_end(&mut ws, &run_id).await;
    assert_eq!(run["status"], "completed", "{run}");
    let received: std::collections::BTreeMap<String, String> =
        serde_json::from_str(&fs::read_to_string(&env_file).unwrap()).unwrap();
    assert_eq!(
        received.get("CODEX_API_KEY").map(String::as_str),
        Some("new-account-key")
    );
    assert!(
        !received.contains_key("OPENBROWSER_ACCOUNT_KEY"),
        "{received:?}"
    );
    assert_eq!(received.get("KEEP_ME").map(String::as_str), Some("yes"));
}

#[tokio::test]
async fn the_codex_profile_holds_no_key_and_leaves_config_toml_untouched() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let codex_dir = home.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config = codex_dir.join("config.toml");
    let own_config = "model = \"person-own-model\"\nmodel_provider = \"openai\"\n";
    fs::write(&config, own_config).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&codex_dir, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let key = "made-up-azure-key-value-1";
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;
    let reply = save_account(
        &mut ws,
        &["codex"],
        "azure",
        json!({"key": key, "resource": "res-1"}),
        Some("gpt-4.1"),
    )
    .await;
    assert_eq!(account_results(&reply)[0]["ok"], true, "{reply}");
    assert_eq!(fs::read_to_string(&config).unwrap(), own_config);
    let profile = fs::read_to_string(codex_dir.join("openbrowser.config.toml")).unwrap();
    assert!(
        profile.contains("model_provider = \"openbrowser\""),
        "{profile}"
    );
    assert!(
        profile.contains("base_url = \"https://res-1.openai.azure.com/openai\""),
        "{profile}"
    );
    assert!(profile.contains("model = \"gpt-4.1\""), "{profile}");
    assert!(
        profile.contains("env_key = \"OPENBROWSER_ACCOUNT_KEY\""),
        "{profile}"
    );
    assert!(!profile.contains(key), "{profile}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&codex_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o755,
            "the person's own .codex folder must keep its permissions"
        );
    }
}

#[tokio::test]
async fn the_vertex_key_file_exists_only_while_a_run_uses_it() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    install_fake_agent(home.path(), "gcloud");
    // A run only receives the safe variables and the person's shell variables, so the
    // stand-in agent is told to wait from the shell file rather than from the broker.
    fs::create_dir_all(home.path().join(".openbrowser")).unwrap();
    fs::write(
        home.path().join(".openbrowser/.env"),
        "OPENBROWSER_STAND_IN_HOLD_MS=3000\n",
    )
    .unwrap();
    let broker = start_run_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;
    let key_content = "{\"type\":\"service_account\",\"project_id\":\"proj-1\"}";
    let reply = save_account(
        &mut ws,
        &["codex"],
        "vertex",
        json!({"project": "proj-1", "region": "us-east5", "key_file": key_content}),
        Some("vertex-model"),
    )
    .await;
    assert_eq!(account_results(&reply)[0]["ok"], true, "{reply}");
    let runtime = broker.data_dir().join("accounts").join("runtime");
    let has_runtime_file = |dir: &Path| -> bool {
        fs::read_dir(dir)
            .map(|entries| entries.flatten().any(|entry| entry.path().is_file()))
            .unwrap_or(false)
    };
    assert!(
        !has_runtime_file(&runtime),
        "the key file must not stay after the check"
    );

    let thread = create_thread(&mut ws).await;
    let run_id = start_run(&mut ws, &thread, "Hi").await;
    let credential = wait_until(10, "the key file appears while the run uses it", || async {
        let profile =
            fs::read_to_string(home.path().join(".codex/openbrowser.config.toml")).ok()?;
        let credential_line = profile
            .lines()
            .find(|line| line.starts_with("credential_file = "))?;
        let path_text = credential_line
            .trim_start_matches("credential_file = ")
            .trim()
            .trim_matches('"');
        let credential = PathBuf::from(path_text);
        (credential.exists() && has_runtime_file(&runtime)).then_some(credential)
    })
    .await;
    assert_eq!(fs::read_to_string(&credential).unwrap(), key_content);

    let run = wait_run_end(&mut ws, &run_id).await;
    assert_eq!(run["status"], "completed", "{run}");
    wait_until(10, "the runtime key file is gone", async || {
        (!credential.exists()).then_some(())
    })
    .await;
    assert!(
        !has_runtime_file(&runtime),
        "the key file must not stay after the run"
    );
}

#[tokio::test]
async fn a_wrong_key_a_wrong_region_and_a_missing_model_get_their_own_sentence() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let fail_file = home.path().join("account-fail.txt");
    let fail_file_str = fail_file.to_string_lossy().into_owned();
    let broker = start_setup_broker(
        home.path(),
        &[(
            "OPENBROWSER_STAND_IN_ACCOUNT_FAIL_FILE",
            fail_file_str.as_str(),
        )],
    )
    .await;
    let mut ws = pair(&broker).await;

    let mut sentences = Vec::new();
    for (fail, expected) in [
        ("key", "The key was not accepted. Check it and try again."),
        (
            "region",
            "The region was not accepted. Check it and try again.",
        ),
        (
            "model",
            "The model is not available. Check the model name and try again.",
        ),
    ] {
        fs::write(&fail_file, fail).unwrap();
        let reply = save_account(
            &mut ws,
            &["codex"],
            "api_key",
            json!({"key": "some-key-value"}),
            Some("some-model"),
        )
        .await;
        let result = &account_results(&reply)[0];
        assert_eq!(result["ok"], false, "{reply}");
        assert_eq!(result["error"], expected, "{reply}");
        sentences.push(expected.to_string());
    }
    assert_ne!(sentences[0], sentences[1]);
    assert_ne!(sentences[1], sentences[2]);
    assert_ne!(sentences[0], sentences[2]);
    let accounts = broker.data_dir().join("accounts.json");
    assert!(
        !accounts.exists() || !fs::read_to_string(&accounts).unwrap().contains("codex"),
        "a failed check must not save the account"
    );

    fs::remove_file(&fail_file).unwrap();
    let reply = save_account(
        &mut ws,
        &["codex"],
        "api_key",
        json!({"key": "some-key-value"}),
        Some("some-model"),
    )
    .await;
    assert_eq!(account_results(&reply)[0]["ok"], true, "{reply}");
}

#[tokio::test]
async fn one_form_serves_several_agents_and_reports_each() {
    let home = TempDir::new().unwrap();
    for agent_id in ["codex", "claude-code", "cursor", "opencode"] {
        install_fake_agent(home.path(), command_for(agent_id));
    }
    let broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;
    let key = "made-up-shared-key-value";
    let (reply, early) = rpc_with_events(
        &mut ws,
        "agent.account.save",
        json!({
            "agent_ids": ["codex", "claude-code", "cursor", "opencode"],
            "kind": "api_key",
            "fields": {"key": key},
        }),
    )
    .await;
    let results = account_results(&reply);
    assert_eq!(results.len(), 4, "{reply}");
    for result in results {
        assert_eq!(result["ok"], true, "{reply}");
    }
    let saved: Vec<&str> = results
        .iter()
        .filter_map(|item| item["agent_id"].as_str())
        .collect();
    assert_eq!(saved, ["codex", "claude-code", "cursor", "opencode"]);
    assert!(!serde_json::to_string(&early).unwrap().contains(key));
    let saved_events = early
        .iter()
        .filter(|event| event["event"] == "agent.account.saved")
        .count();
    assert_eq!(saved_events, 4, "one saved event per agent: {early:?}");
    let status = rpc(&mut ws, "setup.status", json!({})).await;
    for agent_id in ["codex", "claude-code", "cursor", "opencode"] {
        assert_eq!(
            agent(&status["payload"], agent_id)["ready"],
            true,
            "{status}"
        );
        assert_eq!(
            agent(&status["payload"], agent_id)["method"],
            "account",
            "{status}"
        );
    }
}

#[tokio::test]
async fn a_key_never_appears_in_a_reply_an_event_or_a_log() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let mark = "made-up-account-key-9c4f7a2e";
    let mut broker = start_setup_broker(home.path(), &[]).await;
    let stderr = broker.child.stderr.take().expect("broker stderr");
    let log = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let log_writer = log.clone();
    let log_reader = std::thread::spawn(move || {
        use std::io::Read;
        let mut text = String::new();
        let mut stderr = stderr;
        let _ = stderr.read_to_string(&mut text);
        *log_writer.lock().unwrap() = text;
    });
    let mut ws = pair(&broker).await;
    let (reply, early) = rpc_with_events(
        &mut ws,
        "agent.account.save",
        json!({"agent_ids": ["codex"], "kind": "api_key", "fields": {"key": mark}}),
    )
    .await;
    assert_eq!(account_results(&reply)[0]["ok"], true, "{reply}");
    assert!(
        !reply.to_string().contains(mark),
        "reply kept the key: {reply}"
    );
    assert!(
        !serde_json::to_string(&early).unwrap().contains(mark),
        "event kept the key"
    );
    let events = all_events(&mut ws).await;
    assert!(
        !serde_json::to_string(&events).unwrap().contains(mark),
        "events kept the key"
    );
    let accounts = fs::read_to_string(broker.data_dir().join("accounts.json")).unwrap();
    assert!(
        !accounts.contains(mark),
        "accounts.json kept the key: {accounts}"
    );
    broker.stop();
    log_reader.join().expect("broker log reader");
    let broker_log = log.lock().unwrap().clone();
    assert!(
        !broker_log.contains(mark),
        "broker log kept the key: {broker_log}"
    );
}

#[tokio::test]
async fn removing_an_account_removes_every_trace() {
    let home = TempDir::new().unwrap();
    install_fake_agent(home.path(), "codex");
    let mut broker = start_setup_broker(home.path(), &[]).await;
    let mut ws = pair(&broker).await;
    let reply = save_account(
        &mut ws,
        &["codex"],
        "azure",
        json!({"key": "made-up-azure-key-2b7d", "resource": "res-1"}),
        Some("gpt-4.1"),
    )
    .await;
    assert_eq!(account_results(&reply)[0]["ok"], true, "{reply}");
    let profile = home.path().join(".codex/openbrowser.config.toml");
    assert!(
        profile.exists(),
        "the codex profile should exist after saving"
    );
    let secret = broker.data_dir().join("secrets/agent-account_codex.json");
    assert!(secret.exists(), "the secret should be in the secret store");

    let reply = rpc(&mut ws, "agent.account.clear", json!({"agent_id": "codex"})).await;
    assert_eq!(reply["type"], "agent.account.clear.ok", "{reply}");
    assert_eq!(reply["payload"]["cleared"], true, "{reply}");
    assert!(!profile.exists(), "the codex profile must be removed");
    assert!(!secret.exists(), "the secret must be removed");
    let accounts = fs::read_to_string(broker.data_dir().join("accounts.json")).unwrap();
    assert!(
        !accounts.contains("codex"),
        "accounts.json must not name the agent: {accounts}"
    );
    let events = all_events(&mut ws).await;
    let cleared = events
        .iter()
        .find(|event| event["event"] == "agent.account.cleared")
        .expect("agent.account.cleared event");
    assert_eq!(cleared["payload"]["agent_id"], "codex", "{cleared}");

    let again = rpc(&mut ws, "agent.account.clear", json!({"agent_id": "codex"})).await;
    assert_eq!(again["payload"]["cleared"], false, "{again}");

    restart_setup_broker(&mut broker).await;
    let mut ws = pair(&broker).await;
    let status = rpc(&mut ws, "setup.status", json!({})).await;
    assert_eq!(
        agent(&status["payload"], "codex")["ready"],
        false,
        "{status}"
    );
}
