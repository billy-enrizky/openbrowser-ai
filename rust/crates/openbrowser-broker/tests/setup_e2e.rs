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
