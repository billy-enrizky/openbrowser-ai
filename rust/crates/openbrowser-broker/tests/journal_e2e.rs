//! The journal knows every action before it happens. These run on macOS, Linux and Windows.

mod support;

use futures_util::StreamExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use support::*;
use tempfile::TempDir;
use tungstenite::Message;

/// Takes the journal away, as a full or unplugged disk does, and puts it back.
struct BrokenJournal {
    path: PathBuf,
    kept: PathBuf,
}

impl BrokenJournal {
    fn new(broker: &SpawnedBroker) -> Self {
        let path = broker.data_dir().join("events.jsonl");
        let kept = broker.data_dir().join("events.kept");
        // A running command appends to the journal, which recreates the file between the
        // rename and the directory, so retry until the directory is really in place.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if path.is_file() {
                if kept.exists() {
                    fs::remove_file(&kept).unwrap();
                }
                fs::rename(&path, &kept).unwrap();
            }
            match fs::create_dir(&path) {
                Ok(()) => return Self { path, kept },
                Err(error)
                    if error.kind() == std::io::ErrorKind::AlreadyExists
                        && Instant::now() < deadline => {}
                Err(error) => panic!("could not take the journal away: {error}"),
            }
        }
    }

    fn repair(self) {
        fs::remove_dir(&self.path).unwrap();
        fs::rename(&self.kept, &self.path).unwrap();
    }
}

async fn ok(ws: &mut Ws, method: &str, payload: Value) -> Value {
    let reply = rpc(ws, method, payload).await;
    assert_eq!(reply["type"], format!("{method}.ok"), "{reply}");
    reply["payload"].clone()
}

async fn refused(ws: &mut Ws, method: &str, payload: Value) -> String {
    let reply = rpc(ws, method, payload).await;
    assert_eq!(reply["type"], format!("{method}.error"), "{reply}");
    reply["error"].as_str().unwrap().to_string()
}

async fn approved_command(ws: &mut Ws, broker: &SpawnedBroker) -> Value {
    let argv = json!([stand_in_agent()]);
    let request = json!({"argv": argv, "cwd": broker.data_dir(), "env_keys": [], "permission_mode": "supervised"});
    let request = ok(ws, "terminal.request", request).await;
    let decision = json!({
        "request_id": request["request_id"], "command_hash": request["command_hash"],
        "decision": "approved",
    });
    ok(ws, "approval.decide", decision).await;
    json!({"request_id": request["request_id"]})
}

/// Adds a new Git repository with one version as a project and returns its id.
async fn add_repository(ws: &mut Ws, repo: &Path) -> Value {
    for args in [
        vec!["init", "-q", "-b", "main"],
        vec!["config", "user.name", "Test"],
        vec!["config", "user.email", "test@openbrowser.invalid"],
        vec!["commit", "-q", "--allow-empty", "-m", "seed"],
    ] {
        let git = std::process::Command::new("git")
            .args(args)
            .current_dir(repo)
            .status();
        assert!(git.unwrap().success());
    }
    let source = json!({"source_kind": "local_folder", "target": repo, "confirmed": true});
    let project = ok(ws, "project.add_source.commit", source).await;
    project["project"]["id"].clone()
}

fn names(events: &Value) -> Vec<&str> {
    let events = events["events"].as_array().unwrap();
    events
        .iter()
        .map(|e| e["event"].as_str().unwrap())
        .collect()
}

async fn events(ws: &mut Ws) -> Value {
    ok(ws, "events.since", json!({"since": 0, "limit": 1000})).await
}

/// Sends a browser action, answers it as the extension does and returns the reply.
async fn browser(ws: &mut Ws, method: &str, payload: Value, answer: Value) -> Value {
    let frame = json!({"v": 1, "type": method, "id": "action", "payload": payload});
    ws.send(Message::Text(frame.to_string().into()))
        .await
        .unwrap();
    loop {
        let next = tokio::time::timeout(Duration::from_secs(10), ws.next()).await;
        let Message::Text(text) = next.unwrap().unwrap().unwrap() else {
            continue;
        };
        let message: Value = serde_json::from_str(&text).unwrap();
        if message["type"] == "browser.request" {
            let answer =
                json!({"v": 1, "type": "browser.response", "id": message["id"], "payload": answer});
            ws.send(Message::Text(answer.to_string().into()))
                .await
                .unwrap();
        } else if message["id"] == "action" {
            return message;
        }
    }
}

#[tokio::test]
async fn nothing_happens_when_it_cannot_be_recorded() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let start = approved_command(&mut ws, &broker).await;
    let repo = TempDir::new().unwrap();
    let project = add_repository(&mut ws, repo.path()).await;
    let create = json!({"project_id": project, "name": "kept"});
    let made = ok(&mut ws, "worktree.create", create).await["worktree"].clone();
    let folder = PathBuf::from(made["path"].as_str().unwrap());
    let cleanup = json!({"project_id": project, "path": folder, "operation_id": "op-1"});
    let before = [
        ok(&mut ws, "approval.list", json!({})).await,
        ok(&mut ws, "settings.get", json!({})).await["preferences"].clone(),
        ok(&mut ws, "outbox.list", json!({})).await,
        ok(&mut ws, "thread.list", json!({})).await,
        ok(&mut ws, "automation.list", json!({})).await,
        ok(&mut ws, "terminal.list", json!({})).await,
    ];

    let auto_show = !before[1]["auto_show_preview"].as_bool().unwrap();

    let journal = BrokenJournal::new(&broker);
    let selection = json!({
        "harness_id": "local-terminal", "model_id": "none", "effort_id": "fixed", "permission_mode": "supervised",
    });
    let command = json!({"argv": [stand_in_agent()], "cwd": broker.data_dir(), "env_keys": []});
    for (method, payload) in [
        ("selection.set", selection.clone()),
        ("terminal.request", command),
        ("terminal.start", start.clone()),
        ("settings.patch", json!({"auto_show_preview": auto_show})),
        ("worktree.cleanup", cleanup.clone()),
        ("thread.create", json!({"title": "phantom"})),
        (
            "automation.create",
            json!({"name": "phantom", "prompt": "Say hello", "interval_seconds": 60}),
        ),
    ] {
        let error = refused(&mut ws, method, payload).await;
        assert!(error.contains("journal"), "{method}: {error}");
    }
    let action = browser(
        &mut ws,
        "browser.tabs.list",
        json!({}),
        json!({"tabs": ["seen"]}),
    )
    .await;
    assert_eq!(action["type"], "browser.tabs.list.error", "{action}");
    let after = [
        ok(&mut ws, "approval.list", json!({})).await,
        ok(&mut ws, "settings.get", json!({})).await["preferences"].clone(),
        ok(&mut ws, "outbox.list", json!({})).await,
        ok(&mut ws, "thread.list", json!({})).await,
        ok(&mut ws, "automation.list", json!({})).await,
        ok(&mut ws, "terminal.list", json!({})).await,
    ];
    assert_eq!(before, after, "nothing changed and reading still works");
    assert!(folder.is_dir());

    journal.repair();
    let cleaned = ok(&mut ws, "worktree.cleanup", cleanup).await;
    assert_eq!(cleaned["removed"], true, "the same request works later");
    ok(&mut ws, "selection.set", selection).await;
    let started = ok(&mut ws, "terminal.start", start).await;
    let stop = json!({"terminal_id": started["terminal_id"]});
    let journal = BrokenJournal::new(&broker);
    let stopped = ok(&mut ws, "terminal.stop", stop.clone()).await;
    assert_eq!(stopped["process_group_alive"], false, "a stop always works");
    assert_eq!(stopped["leader_alive"], false);
    assert!(["exited", "failed"].contains(&stopped["status"].as_str().unwrap()));
    assert_eq!(ok(&mut ws, "terminal.stop", stop).await, stopped);
    journal.repair();
}

#[tokio::test]
async fn a_full_journal_does_not_stop_the_broker_from_starting() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let request = json!({"argv": [stand_in_agent()], "cwd": broker.data_dir(), "env_keys": [], "permission_mode": "supervised"});
    ok(&mut ws, "terminal.request", request).await;
    let receipt = ok(&mut ws, "receipt.get", json!({})).await;
    assert_eq!(receipt["journal_quota_bytes"], 64 * 1024 * 1024);
    let size = fs::metadata(broker.data_dir().join("events.jsonl"))
        .unwrap()
        .len();
    assert_eq!(receipt["journal_bytes"], size);
    drop(ws);

    // A disk with no room for another line: the journal can be read and not written.
    broker.stop();
    let journal = broker.data_dir().join("events.jsonl");
    let mut permissions = fs::metadata(&journal).unwrap().permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&journal, permissions).unwrap();
    broker.start().await;
    let mut ws = pair(&broker).await;
    let receipt = ok(&mut ws, "receipt.get", json!({})).await;
    assert_eq!(receipt["journal_bytes"], size);
    ok(&mut ws, "approval.list", json!({})).await;
    let selection = json!({
        "harness_id": "local-terminal", "model_id": "none", "effort_id": "fixed", "permission_mode": "supervised",
    });
    let error = refused(&mut ws, "selection.set", selection).await;
    assert!(error.contains("journal"), "{error}");
}

#[tokio::test]
async fn a_broker_at_its_journal_limit_still_starts_work() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    {
        let mut ws = pair(&broker).await;
        ok(&mut ws, "thread.create", json!({"title": "before"})).await;
    }
    broker.stop();
    broker
        .start_with(&[("OPENBROWSER_BROKER_MAX_JOURNAL_BYTES", "1")])
        .await;
    let mut ws = pair(&broker).await;
    let receipt = ok(&mut ws, "receipt.get", json!({})).await;
    assert_eq!(receipt["journal_quota_bytes"], 1);
    let selection = json!({
        "harness_id": "local-terminal", "model_id": "none", "effort_id": "fixed", "permission_mode": "supervised",
    });
    ok(&mut ws, "selection.set", selection).await;
    let made = ok(&mut ws, "thread.create", json!({"title": "after"})).await;
    assert!(made["thread_id"].is_string(), "{made}");
    let archived = fs::read_dir(broker.data_dir().join("journal"))
        .unwrap()
        .count();
    assert!(archived > 0, "the old file was set aside");
}

#[tokio::test]
async fn browser_actions_are_recorded_before_and_after() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let tabs = json!({"tabs": [{"id": 1}, {"id": 2}], "windows": [{"id": 1}]});
    let listed = browser(&mut ws, "browser.tabs.list", json!({}), tabs.clone()).await;
    assert_eq!(listed["payload"], tabs);
    let png = b"\x89PNG\r\n\x1a\nruntime";
    let encoded = {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(png)
    };
    let tab = json!({"tab_id": 1, "window_id": 1});
    let shot = json!({"mime": "image/png", "base64": encoded});
    let reply = browser(&mut ws, "browser.tab.screenshot", tab.clone(), shot).await;
    assert_eq!(reply["type"], "browser.tab.screenshot.ok");
    let page = json!({"title": "Example", "url": "https://example.com/", "text": "page text"});
    browser(&mut ws, "browser.tab.read", tab, page).await;

    let recorded = events(&mut ws).await;
    let browser_events: Vec<&Value> = recorded["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|event| event["event"].as_str().unwrap().starts_with("browser."))
        .collect();
    let kinds: Vec<&str> = browser_events
        .iter()
        .map(|e| e["event"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "browser.action.requested",
            "browser.tabs.listed",
            "browser.action.requested",
            "browser.action",
            "browser.action.requested",
            "browser.action",
        ]
    );
    assert_eq!(browser_events[0]["payload"]["method"], "tabs.list");
    assert_eq!(
        browser_events[1]["payload"],
        json!({"count": 2, "window_count": 1})
    );
    let picture = &browser_events[3]["payload"];
    assert_eq!(picture["sha256"], format!("{:x}", Sha256::digest(png)));
    assert_eq!(picture["bytes"], png.len());
    assert_eq!(picture["tab_id"], 1);
    let read = &browser_events[5]["payload"];
    assert_eq!(read["url"], "https://example.com/");
    let text = fs::read_to_string(broker.data_dir().join("events.jsonl")).unwrap();
    assert!(
        !text.contains("page text") && !text.contains(&encoded),
        "content is not recorded"
    );
}

#[tokio::test]
async fn starting_a_command_twice_starts_it_once() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let request = json!({"argv": [stand_in_agent()], "cwd": broker.data_dir(), "env_keys": [], "permission_mode": "supervised"});
    let waiting = ok(&mut ws, "terminal.request", request).await;
    let start = json!({"request_id": waiting["request_id"]});
    let error = refused(&mut ws, "terminal.start", start).await;
    assert!(error.contains("approval"), "{error}");

    let start = approved_command(&mut ws, &broker).await;
    let started = ok(&mut ws, "terminal.start", start.clone()).await;
    let again = ok(&mut ws, "terminal.start", start.clone()).await;
    assert_eq!(again["terminal_id"], started["terminal_id"]);
    let listed = ok(&mut ws, "terminal.list", json!({})).await;
    assert_eq!(listed["terminals"].as_array().unwrap().len(), 1);
    ok(
        &mut ws,
        "terminal.stop",
        json!({"terminal_id": started["terminal_id"]}),
    )
    .await;

    broker.restart().await;
    let mut ws = pair(&broker).await;
    let again = ok(&mut ws, "terminal.start", start.clone()).await;
    assert_eq!(
        again["terminal_id"], started["terminal_id"],
        "also after a restart"
    );
    let effects = ok(&mut ws, "outbox.list", json!({})).await;
    let effects = effects["effects"].as_array().unwrap();
    let key = format!("terminal.start:{}", start["request_id"].as_str().unwrap());
    let effect = effects
        .iter()
        .find(|e| e["idempotency_key"] == key)
        .unwrap();
    assert_eq!(effect["status"], "succeeded");
    assert_eq!(effect["effect_type"], "terminal.start");
    let recorded = events(&mut ws).await;
    let order = names(&recorded);
    let first = |name: &str| order.iter().position(|n| *n == name).unwrap();
    assert!(first("effect.started") < first("terminal.started"));
}

#[tokio::test]
async fn a_worktree_is_cleaned_once_and_never_while_a_program_runs_in_it() {
    let home = TempDir::new().unwrap();
    let repo = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let id = add_repository(&mut ws, repo.path()).await;
    let create = json!({"project_id": id, "name": "busy"});
    let made = ok(&mut ws, "worktree.create", create).await["worktree"].clone();
    let folder = PathBuf::from(made["path"].as_str().unwrap());

    let command = json!({"argv": [stand_in_agent(), "--child"], "cwd": folder, "env_keys": [], "permission_mode": "supervised"});
    let request = ok(&mut ws, "terminal.request", command).await;
    let decision = json!({
        "request_id": request["request_id"], "command_hash": request["command_hash"],
        "decision": "approved",
    });
    ok(&mut ws, "approval.decide", decision).await;
    let start = json!({"request_id": request["request_id"]});
    let running = ok(&mut ws, "terminal.start", start).await;

    let nameless = json!({"project_id": id, "path": folder});
    let reason = refused(&mut ws, "worktree.cleanup", nameless).await;
    assert!(reason.contains("operation_id"), "{reason}");
    for (path, operation) in [
        (folder.clone(), "cleanup-1"),
        (PathBuf::from(".worktrees/busy"), "cleanup-2"),
    ] {
        let cleanup = json!({"project_id": id, "path": path, "operation_id": operation});
        let reason = refused(&mut ws, "worktree.cleanup", cleanup).await;
        assert!(reason.contains("active terminal"), "{reason}");
        assert!(folder.is_dir());
    }
    let stop = json!({"terminal_id": running["terminal_id"]});
    ok(&mut ws, "terminal.stop", stop).await;

    // The refusal does not use up the id, and a repeated request changes nothing.
    let cleanup = json!({"project_id": id, "path": folder, "operation_id": "cleanup-1"});
    let first = ok(&mut ws, "worktree.cleanup", cleanup.clone()).await;
    assert_eq!(first["removed"], true);
    assert!(!folder.exists());
    let again = json!({"project_id": id, "name": "busy"});
    ok(&mut ws, "worktree.create", again).await;
    assert_eq!(ok(&mut ws, "worktree.cleanup", cleanup).await, first);
    assert!(folder.is_dir(), "a repeated request must not clean again");
    let effects = ok(&mut ws, "outbox.list", json!({})).await["effects"].clone();
    let effects = effects.as_array().unwrap().iter();
    let mut cleanups = effects.filter(|effect| {
        effect["effect_type"] == "worktree.cleanup"
            && effect["payload"]["operation_id"] == "cleanup-1"
    });
    let entry = cleanups.next().unwrap();
    assert_eq!(entry["payload"]["operation_id"], "cleanup-1");
    assert_eq!(
        (&entry["status"], cleanups.count()),
        (&json!("succeeded"), 0)
    );
}
