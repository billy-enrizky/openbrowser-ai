use async_tungstenite::tokio::connect_async;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::fs;
use std::net::TcpListener;
use std::os::unix::fs as unix_fs;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use tempfile::TempDir;
use tungstenite::client::IntoClientRequest;
use tungstenite::Message;

const EXT_ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const EXT_ORIGIN: &str = "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

struct SpawnedBroker {
    child: Child,
    port: u16,
    secret: String,
    _dir: TempDir,
}

impl Drop for SpawnedBroker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

async fn start_broker(home: &PathBuf) -> SpawnedBroker {
    let dir = TempDir::new().unwrap();
    let port = free_port();
    let ready = dir.path().join("ready.json");
    let secret_file = dir.path().join("pairing-secret");
    let secret = "test-pairing-secret-0123456789abcdef".to_string();
    fs::write(&secret_file, format!("{secret}\n")).unwrap();

    let bin = env!("CARGO_BIN_EXE_openbrowser-broker");
    let child = Command::new(bin)
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--data-dir",
            &dir.path().join("data").to_string_lossy(),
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
        .env("OPENBROWSER_BROKER_SECRET_BACKEND", "file")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn openbrowser-broker");

    for _ in 0..100 {
        if ready.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(ready.exists(), "broker did not write ready file");
    SpawnedBroker {
        child,
        port,
        secret,
        _dir: dir,
    }
}

async fn rpc(
    ws: &mut async_tungstenite::WebSocketStream<async_tungstenite::tokio::ConnectStream>,
    msg_type: &str,
    payload: Value,
) -> Value {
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

#[tokio::test]
async fn rust_broker_end_to_end_security_and_parity_rpcs() {
    let fake_home = TempDir::new().unwrap();
    // Seed a local Codex session with a secret and a symlink escape to verify EX23 importer
    let codex_sessions = fake_home.path().join(".codex/sessions");
    fs::create_dir_all(&codex_sessions).unwrap();
    fs::write(
        codex_sessions.join("rollout-test.jsonl"),
        "{\"type\":\"message\",\"text\":\"hello sk-1234567890abcdef123456\"}\n",
    )
    .unwrap();
    // Seed a credential file that MUST be skipped
    fs::write(fake_home.path().join(".codex/auth.json"), "{\"token\":\"secret\"}").unwrap();
    // Seed an outside file + symlink escape that MUST be refused
    let outside = TempDir::new().unwrap();
    let outside_file = outside.path().join("escape.jsonl");
    fs::write(&outside_file, "{\"escape\":true}\n").unwrap();
    let _ = unix_fs::symlink(&outside_file, codex_sessions.join("escape-link.jsonl"));
    // Seed Claude MCP config with an unknown key to verify EX37 preservation + secret redaction
    fs::write(
        fake_home.path().join(".claude.json"),
        serde_json::to_string(&json!({
            "keepMyUnknownKey": 42,
            "mcpServers": {
                "existing": {"command": "node", "env": {"API_KEY": "sk-existingsecret1234567890"}}
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let broker = start_broker(&fake_home.path().to_path_buf()).await;
    let url = format!("ws://127.0.0.1:{}", broker.port);

    // 1. Evil Origin MUST be rejected with 403
    let mut evil_req = url.as_str().into_client_request().unwrap();
    evil_req
        .headers_mut()
        .insert("Origin", "https://evil.example.com".parse().unwrap());
    assert!(
        connect_async(evil_req).await.is_err(),
        "evil Origin must be rejected"
    );

    // 2. Legitimate extension Origin connects and pairs with first-message auth
    let mut req = url.as_str().into_client_request().unwrap();
    req.headers_mut()
        .insert("Origin", EXT_ORIGIN.parse().unwrap());
    let (mut ws, _) = connect_async(req).await.expect("connect valid origin");

    let pair = rpc(&mut ws, "pair", json!({"secret": broker.secret})).await;
    assert_eq!(pair["type"], "pair.ok");
    let client_id = pair["payload"]["client_id"].as_str().unwrap().to_string();
    let resume_token = pair["payload"]["resume_token"].as_str().unwrap().to_string();
    assert_eq!(pair["payload"]["protocol"], 1);

    // 3. Capabilities & atomic harness switch (EX05/EX06/EX27)
    let caps = rpc(&mut ws, "capabilities.get", json!({})).await;
    assert_eq!(caps["type"], "capabilities.get.ok");
    assert_eq!(caps["payload"]["host"]["engine"], "openbrowser-broker-rust");

    let sel1 = rpc(
        &mut ws,
        "selection.set",
        json!({"harness_id": "openbrowser-code", "model_id": "gpt-5-mini", "effort_id": "high", "permission_mode": "supervised"}),
    )
    .await;
    assert_eq!(sel1["type"], "selection.set.ok");
    assert_eq!(sel1["payload"]["selection"]["model_id"], "gpt-5-mini");

    let sel2 = rpc(&mut ws, "selection.set", json!({"harness_id": "local-terminal"})).await;
    assert_eq!(sel2["type"], "selection.set.ok");
    assert_eq!(sel2["payload"]["selection"]["model_id"], "none");
    assert_eq!(sel2["payload"]["selection"]["effort_id"], "fixed");

    // 4. Terminal approval, start, output, stop & process-tree-gone proof (EX09/EX10/EX18)
    let treq = rpc(
        &mut ws,
        "terminal.request",
        json!({"argv": ["/bin/echo", "rust-broker-ok"], "permission_mode": "supervised", "provenance": {"kind": "user"}}),
    )
    .await;
    assert_eq!(treq["type"], "terminal.request.ok");
    let req_id = treq["payload"]["request"]["request_id"].as_str().unwrap().to_string();
    let cmd_hash = treq["payload"]["request"]["command_hash"].as_str().unwrap().to_string();

    // Unapproved start must fail
    let unapproved = rpc(&mut ws, "terminal.start", json!({"request_id": req_id})).await;
    assert_eq!(unapproved["type"], "terminal.start.error");

    // Approve with matching hash, start, then stop
    let decided = rpc(
        &mut ws,
        "approval.decide",
        json!({"request_id": req_id, "decision": "approve", "command_hash": cmd_hash}),
    )
    .await;
    assert_eq!(decided["type"], "approval.decide.ok");

    let started = rpc(
        &mut ws,
        "terminal.start",
        json!({"request_id": req_id, "command_hash": cmd_hash}),
    )
    .await;
    assert_eq!(started["type"], "terminal.start.ok");
    let terminal_id = started["payload"]["terminal"]["terminal_id"].as_str().unwrap().to_string();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let stopped = rpc(&mut ws, "terminal.stop", json!({"terminal_id": terminal_id})).await;
    assert_eq!(stopped["type"], "terminal.stop.ok");
    assert_eq!(stopped["payload"]["terminal"]["process_tree_gone"], true);

    // 5. EX28 tab action audit idempotence & secret query rejection
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    let audit_payload = json!({
        "operation_id": "op-rust-e2e-0001",
        "intent": "open_url",
        "browser_surface": "user_chrome",
        "origin": EXT_ORIGIN,
        "targets": [{"tab_id": 10, "window_id": 1, "origin": "https://example.com"}],
        "approval": "user_confirmed",
        "command_source": {"kind": "user_command", "turn_id": null},
        "started_at_ms": now - 10,
        "finished_at_ms": now,
        "outcome": "ok",
        "error_code": null,
        "undo": "not_applicable"
    });
    let r1 = rpc(&mut ws, "browser.tab.record", audit_payload.clone()).await;
    assert_eq!(r1["type"], "browser.tab.record.ok");
    assert_eq!(r1["payload"]["duplicate"], false);
    let r2 = rpc(&mut ws, "browser.tab.record", audit_payload).await;
    assert_eq!(r2["type"], "browser.tab.record.ok");
    assert_eq!(r2["payload"]["duplicate"], true);

    // 6. EX37 Settings patch + MCP diff/apply preserving unknown keys and redacting secrets
    let patched = rpc(
        &mut ws,
        "settings.patch",
        json!({"theme": "dark", "remote_opt_in": true, "max_parallel_workers": 4}),
    )
    .await;
    assert_eq!(patched["type"], "settings.patch.ok");
    assert_eq!(patched["payload"]["preferences"]["theme"], "dark");

    let diff = rpc(
        &mut ws,
        "mcp.diff",
        json!({
            "harness_id": "claude-code",
            "relative_path": ".claude.json",
            "servers": {"openbrowser": {"command": "openbrowser-ai", "args": ["--mcp"]}}
        }),
    )
    .await;
    assert_eq!(diff["type"], "mcp.diff.ok");
    assert!(!diff.to_string().contains("sk-existingsecret1234567890"));
    assert_eq!(diff["payload"]["preserved_unknown_keys"][0], "keepMyUnknownKey");

    let base_sha = diff["payload"]["base_sha256"].as_str().unwrap().to_string();
    let next_sha = diff["payload"]["next_sha256"].as_str().unwrap().to_string();
    // Apply without confirmation must fail
    let unconfirmed = rpc(
        &mut ws,
        "mcp.apply",
        json!({
            "harness_id": "claude-code",
            "relative_path": ".claude.json",
            "confirmed": false,
            "base_sha256": base_sha,
            "next_sha256": next_sha,
            "servers": {"openbrowser": {"command": "openbrowser-ai", "args": ["--mcp"]}}
        }),
    )
    .await;
    assert_eq!(unconfirmed["type"], "mcp.apply.error");

    let applied = rpc(
        &mut ws,
        "mcp.apply",
        json!({
            "harness_id": "claude-code",
            "relative_path": ".claude.json",
            "confirmed": true,
            "base_sha256": base_sha,
            "next_sha256": next_sha,
            "servers": {"openbrowser": {"command": "openbrowser-ai", "args": ["--mcp"]}}
        }),
    )
    .await;
    assert_eq!(applied["type"], "mcp.apply.ok");
    let on_disk: Value =
        serde_json::from_str(&fs::read_to_string(fake_home.path().join(".claude.json")).unwrap())
            .unwrap();
    assert_eq!(on_disk["keepMyUnknownKey"], 42);
    assert_eq!(on_disk["mcpServers"]["openbrowser"]["command"], "openbrowser-ai");

    // 7. EX29 Thread draft, queue, and steer
    let th = rpc(&mut ws, "thread.create", json!({"title": "Parity thread", "draft": true})).await;
    let tid = th["payload"]["thread"]["thread_id"].as_str().unwrap().to_string();
    let q = rpc(&mut ws, "thread.queue.add", json!({"thread_id": tid, "prompt": "step 1"})).await;
    assert_eq!(q["type"], "thread.queue.add.ok");
    let d = rpc(&mut ws, "thread.draft.save", json!({"thread_id": tid, "content": "wip draft"})).await;
    assert_eq!(d["type"], "thread.draft.save.ok");

    // 8. EX32 Orchestrator worker permission ceiling & parent stop propagation
    let orch = rpc(&mut ws, "orchestrator.plan", json!({"parent_thread_id": tid, "permission_mode": "supervised"})).await;
    let oid = orch["payload"]["orchestrator"]["orchestrator_id"].as_str().unwrap().to_string();
    let ostart = rpc(
        &mut ws,
        "orchestrator.start",
        json!({
            "orchestrator_id": oid,
            "workers": [{"worktree_slug": "wt-a", "permission_mode": "full-access", "summary": "run tests"}]
        }),
    )
    .await;
    assert_eq!(ostart["type"], "orchestrator.start.ok");
    assert_eq!(ostart["payload"]["orchestrator"]["workers"][0]["permission_mode"], "supervised");
    let ostop = rpc(&mut ws, "orchestrator.stop", json!({"orchestrator_id": oid})).await;
    assert_eq!(ostop["type"], "orchestrator.stop.ok");
    assert_eq!(ostop["payload"]["orchestrator"]["workers"][0]["status"], "stopped");

    // 9. EX34/EX35/EX36 Artifacts, Plugins, Boards
    let art = rpc(&mut ws, "artifacts.ingest", json!({"name": "report.txt", "content": "clean artifact"})).await;
    assert_eq!(art["type"], "artifacts.ingest.ok");
    let plug = rpc(
        &mut ws,
        "plugins.install",
        json!({
            "plugin_id": "p1",
            "name": "DiffFmt",
            "version": "1.0.0",
            "pinned_sha256": "deadbeef",
            "capabilities": ["format_diff"],
            "remote_code_url": null,
            "state": "verifying",
            "worker_capabilities_active": false
        }),
    )
    .await;
    assert_eq!(plug["type"], "plugins.install.ok");
    assert_eq!(
        rpc(&mut ws, "plugins.enable", json!({"plugin_id": "p1", "verified_sha256": "wrong"}))
            .await["type"],
        "plugins.enable.error"
    );
    assert_eq!(
        rpc(&mut ws, "plugins.enable", json!({"plugin_id": "p1", "verified_sha256": "deadbeef"}))
            .await["type"],
        "plugins.enable.ok"
    );

    // 10. EX13 Remote host pairing, WSS pin, no loopback fallback, device revocation
    let pin = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let rh = rpc(
        &mut ws,
        "remote.pair.start",
        json!({"name": "gpu-box", "route_url": "wss://gpu.example.com:8765", "tls_pin_sha256": pin, "permission_ceiling": "supervised"}),
    )
    .await;
    assert_eq!(rh["type"], "remote.pair.start.ok");
    let rh_id = rh["payload"]["host"]["host_id"].as_str().unwrap().to_string();
    let dev = rpc(&mut ws, "remote.pair.complete", json!({"host_id": rh_id, "label": "Mac", "consent": true})).await;
    let dev_id = dev["payload"]["device"]["device_id"].as_str().unwrap().to_string();
    let fallback_err = rpc(&mut ws, "remote.host.connect", json!({"host_id": rh_id, "device_id": dev_id, "fallback_to_loopback": true})).await;
    assert_eq!(fallback_err["type"], "remote.host.connect.error");
    let revoked = rpc(&mut ws, "remote.host.revoke", json!({"device_id": dev_id})).await;
    assert_eq!(revoked["payload"]["revoked"], true);
    let reconnect_revoked = rpc(&mut ws, "remote.host.connect", json!({"host_id": rh_id, "device_id": dev_id})).await;
    assert_eq!(reconnect_revoked["type"], "remote.host.connect.error");

    // 11. EX23 Local harness import: redacts secret, skips auth.json & symlink escape, rolls back
    let imp = rpc(&mut ws, "imports.run", json!({"harnesses": ["codex"]})).await;
    assert_eq!(imp["type"], "imports.run.ok");
    assert_eq!(imp["payload"]["newly_imported"], 1);
    assert!(!imp.to_string().contains("sk-1234567890abcdef123456"));
    let skipped = imp["payload"]["skipped"].as_array().unwrap();
    assert!(skipped.iter().any(|s| s["reason"] == "credential_file_excluded"));
    assert!(skipped.iter().any(|s| s["reason"] == "symlink_refused"));
    let purged = rpc(&mut ws, "imports.purge", json!({"harness_id": "codex"})).await;
    assert_eq!(purged["payload"]["purged"], 1);

    // 12. EX19 Resume token reconnect & rotation
    drop(ws);
    let mut req2 = url.as_str().into_client_request().unwrap();
    req2.headers_mut()
        .insert("Origin", EXT_ORIGIN.parse().unwrap());
    let (mut ws2, _) = connect_async(req2).await.expect("reconnect");
    let resumed = rpc(
        &mut ws2,
        "resume",
        json!({"client_id": client_id, "resume_token": resume_token, "since": 0}),
    )
    .await;
    assert_eq!(resumed["type"], "resume.ok");
    assert_ne!(resumed["payload"]["resume_token"], resume_token);
    assert!(resumed["payload"]["events"].as_array().unwrap().len() >= 5);
}
