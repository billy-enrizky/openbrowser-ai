//! Agent runs from the first request to the last record. These run on macOS, Linux and Windows.

mod support;

use futures_util::StreamExt;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use support::*;
use tempfile::TempDir;
use tungstenite::Message;

const TOKEN: &str = "sk-abcdefghijklmnop1234";

/// A home folder with a `codex` that plays a script.
struct Home {
    dir: TempDir,
}

impl Home {
    fn new(script: &[Value]) -> Self {
        let home = Self {
            dir: TempDir::new().unwrap(),
        };
        let bin = home.bin();
        fs::create_dir_all(&bin).unwrap();
        fs::copy(
            stand_in_agent(),
            bin.join(if cfg!(windows) { "agent.exe" } else { "agent" }),
        )
        .unwrap();
        home.install("codex");
        home.play(script);
        home
    }

    /// Writes the wrapper for one agent command. `codex` keeps the plain file names.
    fn install(&self, name: &str) {
        let bin = self.bin();
        let suffix = if name == "codex" {
            String::new()
        } else {
            format!("-{name}")
        };
        if cfg!(windows) {
            let wrapper = format!(
                "@\"%~dp0agent.exe\" --echo-stdin \"%~dp0prompt{suffix}.txt\" --echo-args \"%~dp0args{suffix}.json\" --echo-env \"%~dp0env{suffix}.json\" --play \"%~dp0script{suffix}.txt\" {extra}-- %*\r\n",
                extra = self.extra_flags()
            );
            fs::write(bin.join(format!("{name}.cmd")), wrapper).unwrap();
        } else {
            let wrapper = format!(
                "#!/bin/sh\nhere=$(dirname \"$0\")\n\
                exec \"$here/agent\" --echo-args \"$here/args{suffix}.json\" --echo-env \"$here/env{suffix}.json\" --play \"$here/script{suffix}.txt\" {extra}-- \"$@\"\n",
                extra = self.extra_flags()
            );
            fs::write(bin.join(name), wrapper).unwrap();
            let status = std::process::Command::new("chmod")
                .arg("+x")
                .arg(bin.join(name))
                .status();
            assert!(status.unwrap().success());
        }
    }

    fn extra_flags(&self) -> &'static str {
        if self.fails_on_resume() {
            "--fail-on-resume "
        } else {
            ""
        }
    }

    fn fails_on_resume(&self) -> bool {
        self.path().join("fail-on-resume").exists()
    }

    /// The agent rejects every resume, the way a lost session does.
    fn fail_on_resume(&self) {
        fs::write(self.path().join("fail-on-resume"), "").unwrap();
        self.install("codex");
    }

    fn play(&self, script: &[Value]) {
        self.play_for("codex", script);
    }

    fn play_for(&self, name: &str, script: &[Value]) {
        let suffix = if name == "codex" {
            String::new()
        } else {
            format!("-{name}")
        };
        let lines: Vec<String> = script
            .iter()
            .map(|line| {
                line.as_str()
                    .map_or_else(|| line.to_string(), str::to_string)
            })
            .collect();
        fs::write(
            self.bin().join(format!("script{suffix}.txt")),
            lines.join("\n"),
        )
        .unwrap();
    }

    fn args_for(&self, name: &str) -> Vec<String> {
        let suffix = if name == "codex" {
            String::new()
        } else {
            format!("-{name}")
        };
        let text =
            fs::read_to_string(self.bin().join(format!("args{suffix}.json"))).unwrap_or_default();
        serde_json::from_str(&text).unwrap_or_default()
    }

    /// The prompt the agent received: last argument on Unix, standard input on Windows.
    fn prompt_for(&self, name: &str) -> String {
        let suffix = if name == "codex" {
            String::new()
        } else {
            format!("-{name}")
        };
        match cfg!(windows) {
            true => fs::read_to_string(self.bin().join(format!("prompt{suffix}.txt")))
                .unwrap_or_default(),
            false => self.args_for(name).last().cloned().unwrap_or_default(),
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn bin(&self) -> PathBuf {
        self.path().join(".local").join("bin")
    }

    async fn until_file(&self, name: &str) {
        let path = self.bin().join(name);
        wait_until(20, name, async || path.exists().then_some(())).await;
    }
}

fn says(text: &str) -> Value {
    json!({"type": "item.completed", "item": {"id": format!("m{}", text.len()), "type": "agent_message", "text": text}})
}

async fn ok(ws: &mut Ws, method: &str, payload: Value) -> Value {
    let reply = rpc(ws, method, payload).await;
    assert_eq!(reply["type"], format!("{method}.ok"), "{reply}");
    reply["payload"].clone()
}

async fn new_thread(ws: &mut Ws) -> Value {
    ok(ws, "thread.create", json!({"title": "Run"})).await["thread_id"].clone()
}

/// The request that the thread page sends for a prompt.
async fn request(ws: &mut Ws, thread_id: &Value, prompt: &str) -> Value {
    let caps = ok(ws, "capabilities.get", json!({})).await;
    let harnesses = caps["harnesses"].as_array().unwrap();
    let codex = harnesses.iter().find(|item| item["id"] == "codex").unwrap();
    let model = &codex["models"][0];
    json!({
        "thread_id": thread_id, "prompt": prompt, "harness_id": "codex", "model_id": model["id"],
        "effort_id": model["efforts"][0]["id"], "permission_mode": "supervised",
    })
}

/// The request a thread page sends when another agent is chosen.
async fn request_for(ws: &mut Ws, thread_id: &Value, prompt: &str, harness_id: &str) -> Value {
    let caps = ok(ws, "capabilities.get", json!({})).await;
    let harnesses = caps["harnesses"].as_array().unwrap();
    let harness = harnesses
        .iter()
        .find(|item| item["id"] == harness_id)
        .unwrap_or_else(|| panic!("{harness_id} is not installed: {caps}"));
    let model = &harness["models"][0];
    json!({
        "thread_id": thread_id, "prompt": prompt, "harness_id": harness_id, "model_id": model["id"],
        "effort_id": model["efforts"][0]["id"], "permission_mode": "supervised",
    })
}

async fn start(ws: &mut Ws, thread_id: &Value, prompt: &str) -> Value {
    let request = request(ws, thread_id, prompt).await;
    ok(ws, "run.start", request).await["run_id"].clone()
}

async fn end(ws: &mut Ws, run_id: &Value) -> Value {
    wait_until(20, "the run ends", async || {
        let run = ok(ws, "run.get", json!({"run_id": run_id})).await["run"].clone();
        let ended = ["completed", "failed", "stopped"];
        ended
            .contains(&run["status"].as_str().unwrap())
            .then_some(run)
    })
    .await
}

async fn events(ws: &mut Ws) -> Vec<Value> {
    let page = ok(ws, "events.since", json!({"since": 0, "limit": 1000})).await;
    page["events"].as_array().unwrap().clone()
}

#[tokio::test]
async fn a_run_is_streamed_cleaned_and_keeps_its_prompt_private() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "agent-session"}),
        json!({"type": "item.started", "item": {"id": "c1", "type": "command_execution", "command": "printf safe"}}),
        json!({"type": "item.completed", "item": {"id": "c1", "type": "command_execution", "command": "printf safe", "exit_code": 0, "aggregated_output": "safe"}}),
        says(&format!("Done. Token {TOKEN}.")),
        json!({"type": "turn.completed", "usage": {"input_tokens": 12, "output_tokens": 7}}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let note = json!({
        "thread_id": thread, "role": "user", "kind": "attachment",
        "content": "ATTACHMENT-ONLY-CONTENT", "metadata": {"filename": "notes.txt"},
    });
    ok(&mut ws, "thread.message", note).await;
    let prompt = "\"; touch should-not-exist; $(printf pwned)";
    let run_id = start(&mut ws, &thread, prompt).await;
    let run = end(&mut ws, &run_id).await;

    assert_eq!(run["status"], "completed", "{run}");
    assert_eq!(
        (&run["exit_code"], &run["error"]),
        (&json!(0), &Value::Null)
    );
    assert_eq!(run["harness_session_id"], "agent-session");
    let text = run["assistant_text"].as_str().unwrap();
    assert!(text.contains("Done. Token [REDACTED_API_KEY]."), "{text}");
    assert_eq!(
        run["usage"],
        json!({"input_tokens": 12, "output_tokens": 7, "total_tokens": 19})
    );
    let receipt = &run["receipt"];
    assert_eq!(receipt["process_group_alive"], false);
    assert_eq!(receipt["leader_alive"], false);
    assert_eq!(receipt["exit_code"], 0);
    assert_eq!(run["provenance"], json!({"kind": "user"}));
    assert_eq!(
        run["command_preview"].as_array().unwrap().last().unwrap(),
        "<prompt>"
    );

    let received = match cfg!(windows) {
        true => fs::read_to_string(home.bin().join("prompt.txt")).unwrap(),
        false => fs::read_to_string(home.bin().join("args.json")).unwrap(),
    };
    assert!(!received.contains("ATTACHMENT-ONLY-CONTENT"), "{received}");
    let variables = fs::read_to_string(home.bin().join("env.json")).unwrap();
    let variables: Value = serde_json::from_str(&variables).unwrap();
    assert_eq!(variables["NO_COLOR"], "1");
    assert_eq!(variables["TERM"], "xterm-256color");
    assert!(
        variables["OPENBROWSER_BROKER_SECRET_BACKEND"].is_null(),
        "only listed variables pass"
    );

    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(detail["status"], "active");
    let messages = detail["messages"].as_array().unwrap();
    let chat: Vec<&Value> = messages.iter().filter(|m| m["kind"] == "chat").collect();
    assert_eq!(chat.len(), 2);
    assert_eq!(
        (&chat[0]["role"], &chat[0]["content"]),
        (&json!("user"), &json!(prompt))
    );
    assert_eq!(chat[1]["role"], "assistant");
    assert_eq!(chat[1]["metadata"]["run_id"], run_id);
    assert!(messages.iter().any(|m| m["kind"] == "attachment"));

    let recorded = events(&mut ws).await;
    let kinds: Vec<&str> = recorded
        .iter()
        .map(|e| e["event"].as_str().unwrap())
        .collect();
    for expected in [
        "run.requested",
        "run.started",
        "run.session",
        "run.delta",
        "run.tool",
        "run.usage",
        "run.completed",
        "terminal.exited",
    ] {
        assert!(kinds.contains(&expected), "{expected}");
    }
    let of_run = recorded.iter().filter(|e| {
        let kind = e["event"].as_str().unwrap();
        kind.starts_with("run.") || kind.starts_with("terminal.")
    });
    let of_run: String = of_run.map(Value::to_string).collect();
    let listed = ok(&mut ws, "terminal.list", json!({})).await.to_string();
    let mut saved = fs::read_to_string(broker.data_dir().join("terminals.json")).unwrap();
    for entry in fs::read_dir(broker.data_dir().join("runs")).unwrap() {
        saved.push_str(&fs::read_to_string(entry.unwrap().path()).unwrap());
    }
    for (place, text) in [("events", of_run), ("the list", listed), ("files", saved)] {
        assert!(
            !text.contains("should-not-exist"),
            "the prompt is in {place}: {text}"
        );
        assert!(!text.contains(TOKEN), "the token is in {place}");
        assert!(text.contains("<prompt>"), "{place}");
    }
}

#[tokio::test]
async fn a_long_reply_is_cut_and_still_read_as_a_reply() {
    let home = Home::new(&[says("Done."), says(&"x".repeat(140_000))]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let run_id = start(&mut ws, &thread, "large reply").await;
    let run = end(&mut ws, &run_id).await;
    assert_eq!(run["status"], "completed");
    assert_eq!(run["assistant_chars"], 131_072);
    assert_eq!(run["output_truncated"], true);
    let text = run["assistant_text"].as_str().unwrap();
    assert!(text.starts_with("Done.") && text.ends_with("xxx"));
    assert!(!text.contains("item.completed"));
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(detail["messages"][1]["content"], run["assistant_text"]);
    let listed = ok(&mut ws, "run.list", json!({})).await["runs"][0].clone();
    assert_eq!(listed["run_id"], run["run_id"]);
    assert_eq!(
        (&listed["assistant_text"], &listed["raw_output"]),
        (&Value::Null, &Value::Null)
    );
}

#[tokio::test]
async fn a_stopped_run_keeps_what_the_agent_said() {
    let home = Home::new(&[
        says("Half an answer."),
        json!("@touch said"),
        json!("@sleep 60000"),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let run_id = start(&mut ws, &thread, "slow").await;
    home.until_file("said").await;
    wait_until(10, "the text arrives", async || {
        let run = ok(&mut ws, "run.get", json!({"run_id": run_id})).await["run"].clone();
        run["assistant_text"]
            .as_str()
            .unwrap()
            .contains("Half")
            .then_some(())
    })
    .await;
    let second = request(&mut ws, &thread, "a second one").await;
    let refused = rpc(&mut ws, "run.start", second).await;
    assert_eq!(refused["code"], "invalid_request", "{refused}");

    let stop = json!({"run_id": run_id});
    let stopped = ok(&mut ws, "run.stop", stop.clone()).await;
    assert_eq!(stopped["status"], "stopped");
    assert_eq!(stopped["receipt"]["process_group_alive"], false);
    assert_eq!(stopped["receipt"]["leader_alive"], false);
    assert!(stopped["assistant_text"]
        .as_str()
        .unwrap()
        .contains("Half an answer."));
    assert_eq!(
        ok(&mut ws, "run.stop", stop).await,
        stopped,
        "a second stop changes nothing"
    );
    tokio::time::sleep(Duration::from_millis(300)).await;
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(detail["status"], "settled");
    let messages = detail["messages"].as_array().unwrap();
    let answers: Vec<&Value> = messages
        .iter()
        .filter(|m| m["role"] == "assistant")
        .collect();
    assert_eq!(answers.len(), 1, "{messages:?}");
    assert_eq!(answers[0]["metadata"]["partial"], true);
}

#[tokio::test]
async fn stopping_a_run_before_its_program_starts_leaves_nothing_running() {
    let home = Home::new(&[json!("@sleep 60000")]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let mut other = pair(&broker).await;
    for round in 0..8 {
        let thread = new_thread(&mut ws).await;
        let request = request(&mut ws, &thread, "stop me").await;
        let stop = async {
            // The event arrives before the program is started.
            let run_id = loop {
                let next = tokio::time::timeout(Duration::from_secs(10), other.next()).await;
                let Message::Text(text) = next.unwrap().unwrap().unwrap() else {
                    continue;
                };
                let event: Value = serde_json::from_str(&text).unwrap();
                if event["event"] == "run.requested" && event["payload"]["thread_id"] == thread {
                    break event["payload"]["run_id"].clone();
                }
            };
            ok(&mut other, "run.stop", json!({"run_id": run_id})).await
        };
        let (_, stopped) = tokio::join!(rpc(&mut ws, "run.start", request), stop);
        assert_eq!(stopped["status"], "stopped", "round {round}");
        let run = ok(&mut ws, "run.get", json!({"run_id": stopped["run_id"]})).await["run"].clone();
        assert_eq!(run["status"], "stopped", "round {round}");
        wait_until(10, "no program is left", async || {
            let listed = ok(&mut ws, "terminal.list", json!({})).await;
            let terminals = listed["terminals"].as_array().unwrap();
            terminals
                .iter()
                .all(|t| t["status"] == "exited")
                .then_some(())
        })
        .await;
    }
}

#[tokio::test]
async fn an_error_of_the_agent_fails_the_run_even_with_exit_code_zero() {
    let home = Home::new(&[json!({"type": "error", "message": "no credit left"})]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let run_id = start(&mut ws, &thread, "fail").await;
    let run = end(&mut ws, &run_id).await;
    assert_eq!(
        (&run["status"], &run["exit_code"]),
        (&json!("failed"), &json!(0))
    );
    assert!(run["error"].as_str().unwrap().contains("no credit left"));
    assert_eq!(run["receipt"]["process_tree_gone"], true);

    home.play(&[
        json!("@stderr 2026-01-01T00:00:00.1Z  WARN noise"),
        json!("@stderr Error: key is not valid"),
        json!("@exit 3"),
    ]);
    let run_id = start(&mut ws, &thread, "fail again").await;
    let run = end(&mut ws, &run_id).await;
    assert_eq!(
        (&run["status"], &run["exit_code"]),
        (&json!("failed"), &json!(3))
    );
    assert_eq!(run["error"], "Error: key is not valid");
}

#[tokio::test]
async fn an_agent_that_recovers_from_a_lost_connection_completes() {
    let home = Home::new(&[
        json!({"type": "error", "message": "Reconnecting... 1/5"}),
        says("The answer."),
        json!({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 2}}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let run_id = start(&mut ws, &thread, "answer").await;
    let run = end(&mut ws, &run_id).await;
    assert_eq!(
        (&run["status"], &run["error"]),
        (&json!("completed"), &Value::Null)
    );
}

#[tokio::test]
async fn an_agent_that_cannot_start_is_reported_and_frees_the_thread() {
    let home = Home::new(&[says("ok")]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let request = request(&mut ws, &thread, "will fail").await;
    // Keep the name and take the program away.
    let agent = home
        .bin()
        .join(if cfg!(windows) { "codex.cmd" } else { "codex" });
    let working = fs::read(&agent).unwrap();
    fs::write(
        &agent,
        if cfg!(windows) {
            "@exit 9\r\n"
        } else {
            "#!/missing/interpreter\n"
        },
    )
    .unwrap();
    let reply = rpc(&mut ws, "run.start", request.clone()).await;
    let runs = ok(&mut ws, "run.list", json!({"thread_id": thread})).await;
    let run_id = runs["runs"][0]["run_id"].clone();
    let run = end(&mut ws, &run_id).await;
    assert_eq!(run["status"], "failed", "{reply}");
    assert!(!run["error"].as_str().unwrap().is_empty());
    if cfg!(unix) {
        assert_eq!(reply["type"], "run.start.error");
        assert_eq!(run["receipt"]["terminal_status"], "not_started");
        assert_eq!(run["receipt"]["process_tree_gone"], true);
    }
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(detail["status"], "active");
    fs::write(&agent, working).unwrap();
    let run_id = ok(&mut ws, "run.start", request).await["run_id"].clone();
    assert_eq!(end(&mut ws, &run_id).await["status"], "completed");
}

#[tokio::test]
async fn unusable_run_requests_are_refused_and_leave_no_run() {
    let home = Home::new(&[says("ok")]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let base = request(&mut ws, &thread, "check").await;
    for (change, code) in [
        (json!({"timeout_seconds": "900"}), "invalid_request"),
        (json!({"timeout_seconds": true}), "invalid_request"),
        (json!({"cwd": 123}), "invalid_request"),
        (json!({"cwd": "  "}), "invalid_request"),
        (
            json!({"cwd": home.path().join("missing")}),
            "invalid_request",
        ),
        (json!({"harness_id": 5}), "invalid_request"),
        (json!({"harness_id": ""}), "invalid_request"),
        (json!({"model_id": {"id": "x"}}), "invalid_request"),
        (json!({"permission_mode": 2}), "invalid_request"),
        (json!({"prompt": "   "}), "invalid_request"),
        (
            json!({"prompt": "\u{1}".repeat(131_072)}),
            "invalid_request",
        ),
        (json!({"provenance": "user"}), "invalid_request"),
        (
            json!({"provenance": {"kind": "user", "padding": "x".repeat(5000)}}),
            "invalid_request",
        ),
        (
            json!({"provenance": {"kind": "user", "surface": "x".repeat(600)}}),
            "invalid_request",
        ),
        (
            json!({"provenance": {"kind": "user", "nested": {"x": "y"}}}),
            "invalid_request",
        ),
        (
            json!({"provenance": {"kind": "page", "tab_id": 7}, "confirmed": true}),
            "permission_denied",
        ),
        (
            json!({"provenance": {"kind": "attachment", "name": "a.txt"}}),
            "permission_denied",
        ),
    ] {
        let mut wrong = base.clone();
        wrong
            .as_object_mut()
            .unwrap()
            .extend(change.as_object().unwrap().clone());
        let reply = rpc(&mut ws, "run.start", wrong).await;
        assert_eq!(reply["type"], "run.start.error", "{change}");
        assert_eq!(reply["code"], code, "{change}: {reply}");
    }
    for (method, payload) in [
        ("run.list", json!({"limit": "5"})),
        ("run.list", json!({"limit": true})),
        ("run.list", json!({"offset": "1"})),
        ("run.list", json!({"thread_id": 7})),
        ("run.get", json!({"run_id": 9})),
        ("run.stop", json!({"run_id": 9})),
    ] {
        let reply = rpc(&mut ws, method, payload.clone()).await;
        assert_eq!(reply["type"], format!("{method}.error"), "{payload}");
    }
    let listed = ok(&mut ws, "run.list", json!({"limit": 5, "offset": 0})).await;
    assert_eq!(
        listed,
        json!({"runs": [], "next_offset": 0, "has_more": false})
    );
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(detail["messages"], json!([]));
}

#[tokio::test]
async fn a_run_works_in_the_chosen_folder_then_the_worktree_then_the_project() {
    let home = Home::new(&[says("ok")]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let folder = |name: &str| {
        let path = home.path().join(name);
        fs::create_dir_all(&path).unwrap();
        path.to_string_lossy().into_owned()
    };
    let (explicit, worktree, project) = (folder("explicit"), folder("worktree"), folder("project"));
    let missing = home.path().join("missing").to_string_lossy().into_owned();
    let empty = String::new();
    for (cwd, tree, root, expected) in [
        (
            Some(&explicit),
            Some(&worktree),
            Some(&project),
            Some(&explicit),
        ),
        (None, Some(&worktree), Some(&project), Some(&worktree)),
        // The work of this thread is in its own copy. The project itself stays as it is.
        (None, Some(&missing), Some(&project), None),
        (None, None, Some(&missing), None),
        (None, Some(&missing), Some(&missing), None),
        // New thread from the page sends an empty worktree; it means the project folder.
        (None, Some(&empty), Some(&project), Some(&project)),
    ] {
        let thread = json!({"title": "Folder", "worktree": tree, "project": root});
        let thread = ok(&mut ws, "thread.create", thread).await["thread_id"].clone();
        let mut request = request(&mut ws, &thread, "where").await;
        if let Some(cwd) = cwd {
            request["cwd"] = json!(cwd);
        }
        let Some(expected) = expected else {
            let refused = rpc(&mut ws, "run.start", request).await;
            assert_eq!(refused["code"], "folder_missing");
            continue;
        };
        let run_id = ok(&mut ws, "run.start", request).await["run_id"].clone();
        let run = end(&mut ws, &run_id).await;
        assert_eq!(run["cwd"], json!(expected));
    }
}

/// A command typed in a thread (the `!` in the message box) runs in the folder where an agent of
/// that thread would run, asks for approval there, and never starts by itself.
#[tokio::test]
async fn a_command_typed_in_a_thread_runs_in_the_folder_of_that_thread() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let project = home.path().join("project");
    let worktree = home.path().join("worktree");
    let explicit = home.path().join("explicit");
    for folder in [&project, &worktree, &explicit] {
        fs::create_dir_all(folder).unwrap();
    }
    let missing = home.path().join("missing");
    let shell = if cfg!(windows) { "cmd.exe" } else { "/bin/sh" };
    for (tree, root, cwd, expected) in [
        (Some(&worktree), &project, None, Some(&worktree)),
        (None, &project, None, Some(&project)),
        (Some(&worktree), &project, Some(&explicit), Some(&explicit)),
        (Some(&missing), &project, None, None),
    ] {
        let thread = json!({"title": "Typed", "worktree": tree, "project": root});
        let thread = ok(&mut ws, "thread.create", thread).await["thread_id"].clone();
        let mut payload = json!({
            "argv": [shell], "env_keys": [], "thread_id": thread,
            "permission_mode": "supervised",
            "provenance": {"kind": "user", "surface": "thread-composer"},
        });
        if let Some(cwd) = cwd {
            payload["cwd"] = json!(cwd);
        }
        let Some(expected) = expected else {
            let refused = rpc(&mut ws, "terminal.request", payload).await;
            assert_eq!(refused["code"], "folder_missing", "{refused}");
            continue;
        };
        let asked = ok(&mut ws, "terminal.request", payload).await["request"].clone();
        assert_eq!(asked["cwd"], json!(expected), "{asked}");
        assert_eq!(asked["requires_approval"], true, "{asked}");
        assert_eq!(asked["status"], "pending", "{asked}");
        let started = rpc(
            &mut ws,
            "terminal.start",
            json!({"request_id": asked["request_id"], "command_hash": asked["command_hash"]}),
        )
        .await;
        assert_ne!(
            started["type"], "terminal.start.ok",
            "no start without approval: {started}"
        );
    }
}

#[tokio::test]
async fn a_run_ends_as_failed_when_the_journal_is_lost() {
    let home = Home::new(&[json!("@touch started"), json!("@wait go"), says("Done.")]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let run_id = start(&mut ws, &thread, "finish").await;
    home.until_file("started").await;
    let journal = broker.data_dir().join("events.jsonl");
    fs::rename(&journal, broker.data_dir().join("events.kept")).unwrap();
    fs::create_dir(&journal).unwrap();
    fs::write(home.bin().join("go"), "").unwrap();
    let run = end(&mut ws, &run_id).await;
    assert_eq!(run["status"], "failed");
    assert!(run["error"].as_str().unwrap().contains("journal"), "{run}");
    assert_eq!(run["receipt"]["process_group_alive"], false);
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(detail["status"], "active");
}

#[tokio::test]
async fn a_run_that_was_active_during_a_crash_is_failed_and_frees_the_thread() {
    let home = Home::new(&[
        says("Half."),
        json!("@touch started"),
        json!("@sleep 60000"),
    ]);
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let run_id = start(&mut ws, &thread, "crash").await;
    home.until_file("started").await;
    let run = ok(&mut ws, "run.get", json!({"run_id": run_id})).await["run"].clone();
    let pid = run["pid"].as_u64().unwrap() as u32;
    let waiting = json!({"thread_id": thread, "prompt": "next", "permission_mode": "supervised"});
    ok(&mut ws, "thread.queue.add", waiting).await;

    home.play(&[says("Fresh start.")]);
    broker.restart().await;
    let mut ws = pair(&broker).await;
    let run = ok(&mut ws, "run.get", json!({"run_id": run_id})).await["run"].clone();
    assert_eq!(run["status"], "failed", "{run}");
    assert!(
        run["error"].as_str().unwrap().contains("restarted"),
        "{run}"
    );
    assert_eq!(run["receipt"]["process_tree_gone"], true);
    assert!(!process_running(pid));
    let failed = events(&mut ws).await;
    let failed: Vec<&Value> = failed
        .iter()
        .filter(|e| e["event"] == "run.failed")
        .collect();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["payload"]["run_id"], run_id);
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(detail["status"], "active");
    assert_eq!(detail["queue"]["active_run_id"], Value::Null);
    let queued = detail["queue"]["queue"].as_array().unwrap();
    assert_eq!(
        queued.len(),
        1,
        "a waiting message is kept: {}",
        detail["queue"]
    );

    broker.restart().await;
    let mut ws = pair(&broker).await;
    let again = events(&mut ws).await;
    let again = again.iter().filter(|e| e["event"] == "run.failed").count();
    assert_eq!(again, 1, "reported once");
}

#[tokio::test]
async fn a_queued_message_that_cannot_start_does_not_block_the_thread() {
    let home = Home::new(&[json!("@touch started"), json!("@wait go"), says("First.")]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let run_id = start(&mut ws, &thread, "first").await;
    home.until_file("started").await;
    let huge = "x".repeat(140_000);
    ok(
        &mut ws,
        "thread.queue.add",
        json!({"thread_id": thread, "prompt": huge, "permission_mode": "supervised"}),
    )
    .await;
    fs::write(home.bin().join("go"), "").unwrap();
    let first = end(&mut ws, &run_id).await;
    assert_eq!(first["status"], "completed");

    let queue = wait_until(20, "the queued message fails to start", async || {
        let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
        let queue = detail["queue"].clone();
        let failed = queue["queue"]
            .as_array()
            .and_then(|items| items.first())
            .is_some_and(|item| item["status"] == "failed");
        failed.then_some(queue)
    })
    .await;
    assert_eq!(queue["paused"], true, "{queue}");
    assert_eq!(queue["state"], "queued", "{queue}");
    let seen = events(&mut ws).await;
    let failed = seen
        .iter()
        .find(|event| event["event"] == "thread.queue.failed")
        .expect("thread.queue.failed is recorded");
    assert_eq!(failed["payload"]["thread_id"], thread);
    assert!(
        failed["payload"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("prompt"),
        "{failed}"
    );

    // Without cancelling, an explicit resume skips the failed record and starts
    // the next waiting message.
    home.play(&[says("After the failure.")]);
    ok(
        &mut ws,
        "thread.queue.add",
        json!({"thread_id": thread, "prompt": "after the failure", "permission_mode": "supervised"}),
    )
    .await;
    let resumed = ok(&mut ws, "thread.queue.resume", json!({"thread_id": thread})).await;
    assert_eq!(resumed["resumed"], true, "{resumed}");
    let followed = end(&mut ws, &resumed["run"]["run_id"]).await;
    assert_eq!(followed["status"], "completed");
    assert_eq!(followed["assistant_text"], "After the failure.");

    // After cancelling the failed message the thread takes a new message directly.
    let thread2 = new_thread(&mut ws).await;
    home.play(&[
        json!("@touch second-started"),
        json!("@wait second-go"),
        says("Second thread."),
    ]);
    let second_run = start(&mut ws, &thread2, "second thread first").await;
    home.until_file("second-started").await;
    ok(
        &mut ws,
        "thread.queue.add",
        json!({"thread_id": thread2, "prompt": "y".repeat(140_000), "permission_mode": "supervised"}),
    )
    .await;
    fs::write(home.bin().join("second-go"), "").unwrap();
    assert_eq!(end(&mut ws, &second_run).await["status"], "completed");
    let failed2 = wait_until(20, "the second queued message fails to start", async || {
        let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread2})).await;
        let queue = detail["queue"].clone();
        let failed = queue["queue"]
            .as_array()
            .and_then(|items| items.first())
            .is_some_and(|item| item["status"] == "failed");
        failed.then_some(queue)
    })
    .await;
    let failed_id = failed2["queue"][0]["queue_id"]
        .as_str()
        .unwrap()
        .to_string();
    ok(
        &mut ws,
        "thread.queue.cancel",
        json!({"thread_id": thread2, "queue_id": failed_id}),
    )
    .await;
    home.play(&[says("Fresh after cancel.")]);
    let direct = start(&mut ws, &thread2, "fresh after cancel").await;
    let done = end(&mut ws, &direct).await;
    assert_eq!(done["status"], "completed");
    assert_eq!(done["assistant_text"], "Fresh after cancel.");
}

#[tokio::test]
async fn a_run_continues_while_the_page_is_closed() {
    let home = Home::new(&[json!("@touch started"), json!("@wait go"), says("Done.")]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let mut request = request(&mut ws, &thread, "go on").await;
    request["model_id"] = json!("a-model-that-is-gone");
    let run_id = ok(&mut ws, "run.start", request.clone()).await["run_id"].clone();
    home.until_file("started").await;
    drop(ws);
    fs::write(home.bin().join("go"), "").unwrap();
    let mut ws = pair(&broker).await;
    let run = end(&mut ws, &run_id).await;
    assert_eq!(run["status"], "completed");
    assert_ne!(
        run["model_id"], request["model_id"],
        "a model that exists is used"
    );
    assert!(run["assistant_text"].as_str().unwrap().contains("Done."));
    let recorded = events(&mut ws).await;
    assert!(recorded.iter().any(|e| e["event"] == "run.completed"));
}

#[tokio::test]
async fn a_changing_run_writes_only_its_own_file() {
    let home = Home::new(&[says("First.")]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let first_run = start(&mut ws, &thread, "first").await;
    assert_eq!(end(&mut ws, &first_run).await["status"], "completed");
    home.play(&[says("Second.")]);
    let second_run = start(&mut ws, &thread, "second").await;
    assert_eq!(end(&mut ws, &second_run).await["status"], "completed");

    home.play(&[says("One."), json!("@sleep 1200"), says("Two.")]);
    let running = start(&mut ws, &thread, "third").await;
    wait_until(20, "the answer starts", async || {
        let run = ok(&mut ws, "run.get", json!({"run_id": running})).await["run"].clone();
        run["assistant_text"]
            .as_str()
            .is_some_and(|text| text.contains("One."))
            .then_some(())
    })
    .await;

    let runs_dir = broker.data_dir().join("runs");
    let file = |id: &Value| runs_dir.join(format!("{}.json", id.as_str().unwrap()));
    let first_before = fs::metadata(file(&first_run)).unwrap().modified().unwrap();
    let second_before = fs::metadata(file(&second_run)).unwrap().modified().unwrap();
    let running_before = fs::metadata(file(&running)).unwrap().modified().unwrap();

    let done = end(&mut ws, &running).await;
    assert_eq!(done["status"], "completed");
    assert!(done["assistant_text"].as_str().unwrap().contains("Two."));
    assert_eq!(
        fs::metadata(file(&first_run)).unwrap().modified().unwrap(),
        first_before,
        "the first run did not change"
    );
    assert_eq!(
        fs::metadata(file(&second_run)).unwrap().modified().unwrap(),
        second_before,
        "the second run did not change"
    );
    assert_ne!(
        fs::metadata(file(&running)).unwrap().modified().unwrap(),
        running_before,
        "the run that answered was saved"
    );
}

#[tokio::test]
async fn an_old_runs_file_is_read_once_and_kept_as_moved() {
    let home = Home::new(&[says("Done.")]);
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    let run_id = start(&mut ws, &thread, "hello").await;
    end(&mut ws, &run_id).await;
    broker.stop();

    // Put what the broker saved into the old single-list layout.
    let runs_dir = broker.data_dir().join("runs");
    let mut map = serde_json::Map::new();
    for entry in fs::read_dir(&runs_dir).unwrap() {
        let path = entry.unwrap().path();
        let envelope: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let id = path.file_stem().unwrap().to_string_lossy().to_string();
        map.insert(id, envelope["data"].clone());
    }
    let legacy = serde_json::to_string(&json!({"schema_version": 1, "data": map})).unwrap();
    fs::remove_dir_all(&runs_dir).unwrap();
    fs::write(broker.data_dir().join("runs.json"), &legacy).unwrap();

    broker.start().await;
    let mut ws = pair(&broker).await;
    let run = ok(&mut ws, "run.get", json!({"run_id": run_id})).await["run"].clone();
    assert_eq!(run["status"], "completed");
    assert!(!broker.data_dir().join("runs.json").exists());
    assert_eq!(
        fs::read_to_string(broker.data_dir().join("runs.json.moved")).unwrap(),
        legacy
    );
    assert!(runs_dir
        .join(format!("{}.json", run_id.as_str().unwrap()))
        .is_file());

    // A restart reads the runs folder and does not ask for the old file again.
    broker.restart().await;
    let mut ws = pair(&broker).await;
    let run = ok(&mut ws, "run.get", json!({"run_id": run_id})).await["run"].clone();
    assert_eq!(run["status"], "completed");
    assert!(!broker.data_dir().join("runs.json").exists());
    assert!(broker.data_dir().join("runs.json.moved").is_file());
}

#[tokio::test]
async fn two_hundred_and_one_runs_leave_two_hundred_files() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    broker.stop();
    let runs_dir = broker.data_dir().join("runs");
    fs::create_dir_all(&runs_dir).unwrap();
    for at in 0..201i64 {
        let record = json!({
            "run_id": format!("run-{at:03}"), "thread_id": "t1", "harness_id": "codex",
            "permission_mode": "supervised", "status": "completed",
            "created_at_ms": 1_700_000_000_000i64 + at,
            "assistant_text": "", "assistant_chars": 0, "raw_output": "", "tools": [],
            "subagents": [], "usage": {}, "error": null, "provenance": {"kind": "user"},
        });
        let envelope = json!({"schema_version": 1, "data": record});
        fs::write(
            runs_dir.join(format!("run-{at:03}.json")),
            envelope.to_string(),
        )
        .unwrap();
    }
    broker.start().await;
    let mut ws = pair(&broker).await;
    let listed = ok(&mut ws, "run.list", json!({})).await;
    assert_eq!(listed["runs"].as_array().unwrap().len(), 200);
    assert_eq!(fs::read_dir(&runs_dir).unwrap().count(), 200);
    let missing = rpc(&mut ws, "run.get", json!({"run_id": "run-000"})).await;
    assert_eq!(missing["type"], "run.get.error", "{missing}");
}

#[tokio::test]
async fn the_second_message_continues_the_session() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "session-one"}),
        says("First answer."),
        json!({"type": "turn.completed"}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;

    let first = start(&mut ws, &thread, "first message").await;
    let first_run = end(&mut ws, &first).await;
    assert_eq!(first_run["status"], "completed", "{first_run}");
    assert_eq!(first_run["harness_session_id"], "session-one");
    let first_args = home.args_for("codex");
    assert!(
        !first_args.iter().any(|part| part == "--ephemeral"),
        "a thread message keeps its session: {first_args:?}"
    );

    let second = start(&mut ws, &thread, "second message").await;
    let second_run = end(&mut ws, &second).await;
    assert_eq!(second_run["status"], "completed", "{second_run}");
    assert_eq!(second_run["harness_session_id"], "session-one");
    let args = home.args_for("codex");
    let resumed = args
        .windows(2)
        .any(|pair| pair[0] == "resume" && pair[1] == "session-one");
    assert!(resumed, "{args:?}");
    assert!(!args.iter().any(|part| part == "--ephemeral"), "{args:?}");
    assert!(
        !args.iter().any(|part| part == "--no-subagents"),
        "{args:?}"
    );
    let prompt = home.prompt_for("codex");
    assert!(prompt.starts_with("second message"), "{prompt}");
    assert!(!prompt.contains("First answer."), "{prompt}");
}

#[tokio::test]
async fn another_agent_in_the_same_thread_starts_fresh_with_the_earlier_messages() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "codex-session"}),
        says("Codex remembers the word alpha."),
        json!({"type": "turn.completed"}),
    ]);
    home.install("claude");
    home.play_for(
        "claude",
        &[
            json!({"type": "system", "subtype": "init", "session_id": "claude-session"}),
            json!({"type": "assistant", "message": {"content": [{"type": "text", "text": "Claude saw it."}]}}),
            json!({"type": "result", "subtype": "success", "result": "Claude saw it.", "session_id": "claude-session"}),
        ],
    );
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;

    let first = start(&mut ws, &thread, "Remember the word alpha.").await;
    let first_run = end(&mut ws, &first).await;
    assert_eq!(first_run["status"], "completed", "{first_run}");
    assert_eq!(first_run["harness_session_id"], "codex-session");

    let request = request_for(&mut ws, &thread, "What was the word?", "claude-code").await;
    let second = ok(&mut ws, "run.start", request).await["run_id"].clone();
    let second_run = end(&mut ws, &second).await;
    assert_eq!(second_run["status"], "completed", "{second_run}");
    assert_eq!(second_run["harness_session_id"], "claude-session");

    let args = home.args_for("claude");
    assert!(
        !args
            .iter()
            .any(|part| part == "--resume" || part == "resume" || part == "--session"),
        "{args:?}"
    );
    let prompt = home.prompt_for("claude");
    assert!(prompt.contains("Remember the word alpha."), "{prompt}");
    assert!(
        prompt.contains("Codex remembers the word alpha."),
        "{prompt}"
    );
    let earlier = prompt.find("Remember the word alpha.").unwrap();
    let answer = prompt.find("Codex remembers the word alpha.").unwrap();
    let fresh = prompt.find("What was the word?").unwrap();
    assert!(earlier < answer && answer < fresh, "{prompt}");
    assert!(
        prompt.contains("New message from the user:\nWhat was the word?"),
        "{prompt}"
    );
}

#[tokio::test]
async fn a_lost_session_starts_fresh_and_the_answer_still_arrives() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "session-one"}),
        says("Answer after a fresh start."),
        json!({"type": "turn.completed"}),
    ]);
    home.fail_on_resume();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;

    let first = start(&mut ws, &thread, "first message").await;
    let first_run = end(&mut ws, &first).await;
    assert_eq!(first_run["status"], "completed", "{first_run}");
    assert_eq!(first_run["harness_session_id"], "session-one");

    let failed = start(&mut ws, &thread, "second message").await;
    // The resumed attempt fails, so the same message starts again without the session.
    let answer = wait_until(20, "the answer arrives", async || {
        let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
        detail["messages"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .find(|message| {
                message["role"] == "assistant"
                    && message["content"] == "Answer after a fresh start."
                    && message["metadata"]["run_id"] != first_run["run_id"]
            })
            .cloned()
    })
    .await;
    let second = answer["metadata"]["run_id"].clone();
    assert!(second.is_string(), "{answer}");
    assert_ne!(second, failed, "{answer}");

    let retry_run = end(&mut ws, &second).await;
    assert_eq!(retry_run["status"], "completed", "{retry_run}");
    assert_eq!(retry_run["session_retry"], true);
    assert_eq!(retry_run["retry_of_run_id"], failed, "{retry_run}");
    let args = home.args_for("codex");
    assert!(
        !args
            .iter()
            .any(|part| part == "resume" || part == "--resume" || part == "--session"),
        "{args:?}"
    );
    let prompt = home.prompt_for("codex");
    assert!(prompt.contains("first message"), "{prompt}");
    assert!(prompt.contains("Answer after a fresh start."), "{prompt}");
    assert!(
        prompt.contains("New message from the user:\nsecond message"),
        "{prompt}"
    );

    // The user message is not stored twice, and the failed try is marked.
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    let second_messages = detail["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "user" && message["content"] == "second message")
        .count();
    assert_eq!(second_messages, 1, "{detail}");
    let listed = ok(&mut ws, "run.list", json!({"thread_id": thread})).await;
    let superseded = listed["runs"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|run| run["superseded_by_retry"] == true)
        .count();
    assert_eq!(superseded, 1, "{listed}");
}

#[tokio::test]
async fn a_lost_session_retry_keeps_the_mention_context() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "session-one"}),
        says("Answer after a fresh start."),
        json!({"type": "turn.completed"}),
    ]);
    home.fail_on_resume();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;

    let first = start(&mut ws, &thread, "first message").await;
    let first_run = end(&mut ws, &first).await;
    assert_eq!(first_run["status"], "completed", "{first_run}");
    assert_eq!(first_run["harness_session_id"], "session-one");

    let mut request = request(&mut ws, &thread, "read @tab:42").await;
    request["mention_context"] = json!([{
        "tab_id": 42,
        "scope": "in-scope",
        "title": "Guide",
        "url": "https://docs.example.com",
        "text": "Visible page text",
        "truncated": false
    }]);
    let failed = ok(&mut ws, "run.start", request).await["run_id"].clone();
    let answer = wait_until(20, "the answer arrives", async || {
        let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
        detail["messages"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .find(|message| {
                message["role"] == "assistant"
                    && message["content"] == "Answer after a fresh start."
                    && message["metadata"]["run_id"] != first_run["run_id"]
            })
            .cloned()
    })
    .await;
    let second = answer["metadata"]["run_id"].clone();
    assert_ne!(second, failed, "{answer}");
    let retry_run = end(&mut ws, &second).await;
    assert_eq!(retry_run["status"], "completed", "{retry_run}");
    assert_eq!(retry_run["session_retry"], true);
    assert_eq!(retry_run["retry_of_run_id"], failed, "{retry_run}");

    let prompt = home.prompt_for("codex");
    assert!(
        prompt.contains("New message from the user:\nread @tab:42"),
        "{prompt}"
    );
    assert!(
        prompt.contains("Tab 42 (in scope for this message):"),
        "{prompt}"
    );
    assert!(prompt.contains("Title: Guide"), "{prompt}");
    assert!(prompt.contains("URL: https://docs.example.com"), "{prompt}");
    assert!(prompt.contains("Visible page text"), "{prompt}");
    assert!(!prompt.contains("no page context is included"), "{prompt}");

    let summary = retry_run["mention_context"]
        .as_array()
        .expect("the retry run keeps a mention summary");
    assert_eq!(summary.len(), 1, "{retry_run}");
    assert_eq!(summary[0]["tab_id"], 42);
    assert_eq!(summary[0]["scope"], "in-scope");
    assert_eq!(
        summary[0]["text_chars"],
        json!("Visible page text".chars().count())
    );
    assert_eq!(summary[0]["truncated"], false);
    assert!(
        !retry_run.to_string().contains("Visible page text"),
        "{retry_run}"
    );
}

#[tokio::test]
async fn helpers_and_side_chats_do_not_continue_the_main_session() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "main-session"}),
        says("Main answer."),
        json!({"type": "turn.completed"}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;

    let first = start(&mut ws, &thread, "main question").await;
    let first_run = end(&mut ws, &first).await;
    assert_eq!(first_run["harness_session_id"], "main-session");

    // A side chat in the same thread starts fresh.
    home.play(&[
        json!({"type": "thread.started", "thread_id": "side-session"}),
        says("Side answer."),
        json!({"type": "turn.completed"}),
    ]);
    let side = ok(
        &mut ws,
        "thread.side.start",
        json!({"thread_id": thread, "prompt": "a quick side question"}),
    )
    .await["run_id"]
        .clone();
    let side_run = end(&mut ws, &side).await;
    assert_eq!(side_run["status"], "completed", "{side_run}");
    assert_eq!(side_run["harness_session_id"], "side-session");
    let side_args = home.args_for("codex");
    assert!(
        !side_args
            .iter()
            .any(|part| part == "resume" || part == "--resume"),
        "{side_args:?}"
    );

    // The next main message still continues the main session, never the side chat's.
    home.play(&[
        json!({"type": "thread.started", "thread_id": "main-session"}),
        says("Main answer two."),
        json!({"type": "turn.completed"}),
    ]);
    let third = start(&mut ws, &thread, "second main question").await;
    let third_run = end(&mut ws, &third).await;
    assert_eq!(third_run["status"], "completed", "{third_run}");
    let args = home.args_for("codex");
    let resumed = args
        .windows(2)
        .any(|pair| pair[0] == "resume" && pair[1] == "main-session");
    assert!(resumed, "{args:?}");
}

const SEVERAL_AGENTS_INSTRUCTION: &str = "Split this task into parts that can be done at the same time. Start one subagent for each part, at most 4. When all parts are finished, join the results and give one answer.";

#[tokio::test]
async fn the_several_agents_switch_is_remembered_per_thread_and_the_instruction_is_not_shown() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "session-one"}),
        says("First answer."),
        json!({"type": "turn.completed"}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;

    // A new thread has the switch off.
    let thread = new_thread(&mut ws).await;
    let fresh = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(fresh["thread"]["several_agents"], false, "{fresh}");

    // The page turns it on and the broker keeps it on the thread.
    ok(
        &mut ws,
        "thread.update",
        json!({"thread_id": thread, "patch": {"several_agents": true}}),
    )
    .await;
    let updated = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(updated["thread"]["several_agents"], true, "{updated}");

    // A run.start without the field takes the switch of the thread.
    let first = start(&mut ws, &thread, "first message").await;
    let first_run = end(&mut ws, &first).await;
    assert_eq!(first_run["status"], "completed", "{first_run}");
    assert_eq!(first_run["several_agents"], true, "{first_run}");
    let args = home.args_for("codex");
    assert!(args.iter().any(|part| part == "--subagents"), "{args:?}");
    assert!(
        !args.iter().any(|part| part == "--no-subagents"),
        "{args:?}"
    );
    // The instruction reached the agent once.
    let prompt = home.prompt_for("codex");
    assert_eq!(
        prompt.matches(SEVERAL_AGENTS_INSTRUCTION).count(),
        1,
        "{prompt}"
    );
    assert!(prompt.contains(SEVERAL_AGENTS_INSTRUCTION), "{prompt}");
    // The message shown in the thread is only the person's words.
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    let shown = detail["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "user")
        .unwrap()
        .clone();
    assert_eq!(shown["content"], "first message", "{shown}");
    assert!(!shown.to_string().contains("Split this task"), "{shown}");

    // A second message continues the session: no switch and no instruction again.
    let second = start(&mut ws, &thread, "second message").await;
    let second_run = end(&mut ws, &second).await;
    assert_eq!(second_run["status"], "completed", "{second_run}");
    let resumed_args = home.args_for("codex");
    assert!(
        resumed_args
            .windows(2)
            .any(|pair| pair[0] == "resume" && pair[1] == "session-one"),
        "{resumed_args:?}"
    );
    for flag in ["--subagents", "--no-subagents"] {
        assert!(
            !resumed_args.iter().any(|part| part == flag),
            "{resumed_args:?}"
        );
    }
    assert!(!home.prompt_for("codex").contains("Split this task"));

    // A run.start that names the switch saves it on the thread.
    let other = new_thread(&mut ws).await;
    let mut request = request(&mut ws, &other, "with the switch").await;
    request["several_agents"] = json!(true);
    let other_run = ok(&mut ws, "run.start", request).await["run_id"].clone();
    let other_run = end(&mut ws, &other_run).await;
    assert_eq!(other_run["several_agents"], true, "{other_run}");
    let saved = ok(&mut ws, "thread.get", json!({"thread_id": other})).await;
    assert_eq!(saved["thread"]["several_agents"], true, "{saved}");
    assert!(home
        .args_for("codex")
        .iter()
        .any(|part| part == "--subagents"));

    // A different new thread starts with the switch off again.
    let third = new_thread(&mut ws).await;
    let third_row = ok(&mut ws, "thread.get", json!({"thread_id": third})).await;
    assert_eq!(third_row["thread"]["several_agents"], false, "{third_row}");
    let third_run = start(&mut ws, &third, "plain message").await;
    let third_run = end(&mut ws, &third_run).await;
    assert_eq!(third_run["status"], "completed", "{third_run}");
    assert_eq!(third_run["several_agents"], false, "{third_run}");
    let plain_args = home.args_for("codex");
    assert!(
        plain_args.iter().any(|part| part == "--no-subagents"),
        "{plain_args:?}"
    );
    assert!(!home
        .prompt_for("codex")
        .contains(SEVERAL_AGENTS_INSTRUCTION));
}

#[tokio::test]
async fn changing_the_several_agents_switch_starts_a_fresh_session_with_the_earlier_messages() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "session-one"}),
        says("First answer."),
        json!({"type": "turn.completed"}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;
    ok(
        &mut ws,
        "thread.update",
        json!({"thread_id": thread, "patch": {"several_agents": true}}),
    )
    .await;

    let first = start(&mut ws, &thread, "Remember the word alpha.").await;
    let first_run = end(&mut ws, &first).await;
    assert_eq!(first_run["status"], "completed", "{first_run}");
    assert_eq!(first_run["harness_session_id"], "session-one");

    // Turning the switch off cannot be said to a resumed Codex session, so the next
    // message starts a session of its own and carries the earlier messages.
    ok(
        &mut ws,
        "thread.update",
        json!({"thread_id": thread, "patch": {"several_agents": false}}),
    )
    .await;
    home.play(&[
        json!({"type": "thread.started", "thread_id": "session-two"}),
        says("Second answer."),
        json!({"type": "turn.completed"}),
    ]);
    let second = start(&mut ws, &thread, "What was the word?").await;
    let second_run = end(&mut ws, &second).await;
    assert_eq!(second_run["status"], "completed", "{second_run}");
    assert_eq!(second_run["harness_session_id"], "session-two");
    let args = home.args_for("codex");
    assert!(
        !args
            .iter()
            .any(|part| part == "resume" || part == "--resume"),
        "{args:?}"
    );
    assert!(args.iter().any(|part| part == "--no-subagents"), "{args:?}");
    assert!(!args.iter().any(|part| part == "--subagents"), "{args:?}");
    let prompt = home.prompt_for("codex");
    assert!(prompt.contains("Remember the word alpha."), "{prompt}");
    assert!(prompt.contains("What was the word?"), "{prompt}");
    assert!(!prompt.contains(SEVERAL_AGENTS_INSTRUCTION), "{prompt}");
}

/// A conversation that Codex saved earlier, before OpenBrowser was used.
fn earlier_codex_session(home: &Home, folder: &Path) {
    let file = home
        .path()
        .join(".codex/sessions/2026/01/01/rollout-old.jsonl");
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    let said = |role: &str, kind: &str, text: &str| {
        json!({"type": "response_item", "payload": {"type": "message", "role": role,
            "content": [{"type": kind, "text": text}]}})
    };
    let lines = [
        json!({"type": "session_meta", "payload": {"id": "old-session", "cwd": folder}}),
        said("user", "input_text", "Plan the trip."),
        said("assistant", "output_text", "Three days in Kyoto."),
    ];
    let text: Vec<String> = lines.iter().map(Value::to_string).collect();
    fs::write(file, text.join("\n") + "\n").unwrap();
}

#[tokio::test]
async fn an_earlier_conversation_goes_on_in_a_thread() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "old-session"}),
        says("Day one: temples."),
        json!({"type": "turn.completed"}),
    ]);
    let folder = home.path().join("trip");
    fs::create_dir_all(&folder).unwrap();
    earlier_codex_session(&home, &folder);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    ok(&mut ws, "imports.run", json!({"reimport": true})).await;
    let found = ok(&mut ws, "imports.sessions", json!({"query": "TRIP"})).await;
    let session = &found["sessions"][0];
    assert_eq!(session["can_continue"], true, "{found}");
    let none = ok(
        &mut ws,
        "imports.sessions",
        json!({"query": "TRIP", "source": "cursor"}),
    )
    .await;
    assert_eq!(none["total"], 0, "{none}");

    let which = json!({"source": session["source"], "session_id": session["session_id"]});
    let made = ok(&mut ws, "history.continue", which.clone()).await;
    let thread = made["thread_id"].clone();
    assert_eq!(made["thread"]["title"], "Plan the trip.");
    assert_eq!(made["thread"]["harness_id"], "codex");
    let page = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    let texts: Vec<_> = page["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| (message["role"].clone(), message["content"].clone()))
        .collect();
    assert_eq!(
        texts,
        [
            (json!("user"), json!("Plan the trip.")),
            (json!("assistant"), json!("Three days in Kyoto.")),
        ]
    );
    let again = ok(&mut ws, "history.continue", which).await;
    assert_eq!(
        again["thread_id"], thread,
        "one conversation has one thread"
    );

    let run = start(&mut ws, &thread, "And day one?").await;
    let run = end(&mut ws, &run).await;
    assert_eq!(run["status"], "completed", "{run}");
    let real = |path: &str| dunce::canonicalize(path).unwrap();
    assert_eq!(
        real(run["cwd"].as_str().unwrap()),
        dunce::canonicalize(&folder).unwrap()
    );
    let args = home.args_for("codex");
    let resumed = args
        .windows(2)
        .any(|pair| pair[0] == "resume" && pair[1] == "old-session");
    assert!(resumed, "{args:?}");
    let prompt = home.prompt_for("codex");
    assert!(prompt.starts_with("And day one?"), "{prompt}");
}

#[tokio::test]
async fn a_conversation_whose_folder_is_gone_says_so() {
    let home = Home::new(&[]);
    earlier_codex_session(&home, &home.path().join("deleted"));
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    ok(&mut ws, "imports.run", json!({"reimport": true})).await;
    let reply = rpc(
        &mut ws,
        "history.continue",
        json!({"source": "codex", "session_id": "old-session"}),
    )
    .await;
    assert_eq!(reply["type"], "history.continue.error", "{reply}");
    assert_eq!(
        reply["error"], "The folder of this conversation is no longer on this computer.",
        "{reply}"
    );
    let threads = ok(&mut ws, "thread.list", json!({})).await;
    assert_eq!(threads["threads"], json!([]), "nothing is left behind");
}

// Automations: a prompt starts a real agent, with no page connected.

const EVERY_MINUTE: i64 = 60;

async fn make_automation(ws: &mut Ws, extra: Value) -> Value {
    let mut payload = json!({
        "name": "Morning notes",
        "prompt": "Summarize what changed yesterday",
        "interval_seconds": EVERY_MINUTE,
    });
    for (key, value) in extra.as_object().unwrap() {
        payload[key] = value.clone();
    }
    let reply = rpc(ws, "automation.create", payload).await;
    assert_eq!(reply["type"], "automation.create.ok", "{reply}");
    reply["payload"]["automation"].clone()
}

async fn listed(ws: &mut Ws, id: &Value) -> Value {
    let all = ok(ws, "automation.list", json!({})).await;
    let found = all["automations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["automation_id"] == *id);
    found.cloned().expect("the automation is listed")
}

#[tokio::test]
async fn run_now_starts_a_real_agent_with_the_prompt_and_shows_the_result() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "auto-session"}),
        says("Three files changed."),
        json!({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 4}}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let made = make_automation(&mut ws, json!({"harness_id": "codex"})).await;
    let id = made["automation_id"].clone();

    let reply = rpc(&mut ws, "automation.run_now", json!({"automation_id": id})).await;
    assert_eq!(reply["type"], "automation.run_now.ok", "{reply}");

    let done = wait_until(20, "the result is shown", async || {
        let item = listed(&mut ws, &id).await;
        (item["last_result"] == "done").then_some(item)
    })
    .await;
    let recent = done["recent"].as_array().unwrap();
    assert_eq!(recent.len(), 1, "{done}");
    let thread = &recent[0]["thread_id"];
    let run = ok(&mut ws, "run.get", json!({"run_id": recent[0]["run_id"]})).await["run"].clone();
    assert_eq!(run["status"], "completed", "{run}");
    assert_eq!(run["harness_id"], "codex");
    assert_eq!(run["permission_mode"], "supervised", "read-only by default");
    assert_eq!(run["provenance"]["kind"], "automation");
    assert_eq!(run["provenance"]["automation_id"], id);
    assert!(
        home.prompt_for("codex")
            .contains("Summarize what changed yesterday"),
        "the agent got the automation prompt"
    );

    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(detail["title"], "Morning notes", "{detail}");
    let chat: Vec<&Value> = detail["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["kind"] == "chat")
        .collect();
    assert_eq!(chat.len(), 2, "{detail}");
    assert_eq!(chat[0]["content"], "Summarize what changed yesterday");
    assert_eq!(chat[1]["content"], "Three files changed.");
    assert!(events(&mut ws).await.iter().any(|event| {
        event["event"] == "automation.fired" && event["payload"]["run_id"] == run["run_id"]
    }));
}

#[tokio::test]
async fn an_automation_that_may_change_files_runs_with_the_edit_mode() {
    let home = Home::new(&[
        says("Done."),
        json!({"type": "turn.completed", "usage": {}}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let made = make_automation(&mut ws, json!({"can_change_files": true})).await;
    let id = made["automation_id"].clone();
    ok(&mut ws, "automation.run_now", json!({"automation_id": id})).await;
    let done = wait_until(20, "the result is shown", async || {
        let item = listed(&mut ws, &id).await;
        (item["last_result"] == "done").then_some(item)
    })
    .await;
    let run_id = done["recent"][0]["run_id"].clone();
    let run = ok(&mut ws, "run.get", json!({"run_id": run_id})).await["run"].clone();
    assert_eq!(run["permission_mode"], "auto-accept-edits", "{run}");
}

#[tokio::test]
async fn run_now_refuses_a_second_run_while_the_agent_still_works() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "slow"}),
        json!("@wait release"),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let made = make_automation(&mut ws, json!({})).await;
    let id = made["automation_id"].clone();
    ok(&mut ws, "automation.run_now", json!({"automation_id": id})).await;
    let working = wait_until(20, "the agent works", async || {
        let item = listed(&mut ws, &id).await;
        (item["last_result"] == "working").then_some(item)
    })
    .await;
    assert_eq!(working["recent"].as_array().unwrap().len(), 1);

    let second = rpc(&mut ws, "automation.run_now", json!({"automation_id": id})).await;
    assert_eq!(second["type"], "automation.run_now.error", "{second}");
    assert_eq!(
        second["error"], "The agent is still working on the last run.",
        "{second}"
    );
    assert_eq!(
        listed(&mut ws, &id).await["recent"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    fs::write(home.bin().join("release"), "").unwrap();
    wait_until(20, "the run ends", async || {
        (listed(&mut ws, &id).await["last_result"] != "working").then_some(())
    })
    .await;
}

#[tokio::test]
async fn a_run_that_was_missed_while_the_computer_slept_runs_once_inside_twelve_hours() {
    let home = Home::new(&[
        says("Morning."),
        json!({"type": "turn.completed", "usage": {}}),
    ]);
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let made = make_automation(
        &mut ws,
        json!({"interval_seconds": null, "schedule": {"kind": "daily", "time": "09:00"}}),
    )
    .await;
    let id = made["automation_id"].clone();
    assert_eq!(made["schedule"], json!({"kind": "daily", "time": "09:00"}));
    assert!(made["next_run_at_ms"].as_i64().unwrap() > 0, "{made}");
    broker.stop();
    let eleven_hours_ago = now_ms() - 11 * 3_600_000;
    edit_automations(&broker, |automation| {
        automation["next_run_at_ms"] = json!(eleven_hours_ago)
    });
    broker.start().await;
    let mut ws = pair(&broker).await;
    let done = wait_until(20, "the missed run happens", async || {
        let item = listed(&mut ws, &id).await;
        (item["last_result"] == "done").then_some(item)
    })
    .await;
    assert_eq!(done["recent"].as_array().unwrap().len(), 1, "{done}");
    assert!(
        done["next_run_at_ms"].as_i64().unwrap() > now_ms(),
        "the next run is in the future: {done}"
    );
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert_eq!(
        listed(&mut ws, &id).await["recent"]
            .as_array()
            .unwrap()
            .len(),
        1,
        "it ran once"
    );
}

#[tokio::test]
async fn a_run_that_is_older_than_twelve_hours_is_skipped_and_waits_for_the_next_time() {
    let home = Home::new(&[says("No."), json!({"type": "turn.completed", "usage": {}})]);
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let made = make_automation(
        &mut ws,
        json!({"interval_seconds": null, "schedule": {"kind": "weekdays", "time": "09:00"}}),
    )
    .await;
    let id = made["automation_id"].clone();
    broker.stop();
    let thirteen_hours_ago = now_ms() - 13 * 3_600_000;
    edit_automations(&broker, |automation| {
        automation["next_run_at_ms"] = json!(thirteen_hours_ago)
    });
    broker.start().await;
    let mut ws = pair(&broker).await;
    let moved = wait_until(20, "the next time is set", async || {
        let item = listed(&mut ws, &id).await;
        (item["next_run_at_ms"].as_i64().unwrap() > now_ms()).then_some(item)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert_eq!(moved["recent"], json!([]), "it did not run: {moved}");
    assert_eq!(listed(&mut ws, &id).await["recent"], json!([]));
}

#[tokio::test]
async fn an_automation_with_an_agent_that_is_not_installed_fails_in_plain_words() {
    let home = Home::new(&[]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let made = make_automation(&mut ws, json!({"harness_id": "no-such-agent"})).await;
    let id = made["automation_id"].clone();
    let reply = rpc(&mut ws, "automation.run_now", json!({"automation_id": id})).await;
    assert_eq!(reply["type"], "automation.run_now.error", "{reply}");
    let item = listed(&mut ws, &id).await;
    assert_eq!(item["run_state"], "failed", "{item}");
    assert!(
        item["last_error"]
            .as_str()
            .unwrap()
            .contains("no-such-agent"),
        "{item}"
    );
    assert_eq!(item["last_result"], "failed", "{item}");
    let thread = &item["recent"][0]["thread_id"];
    let detail = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    let note = detail["messages"][0]["content"].as_str().unwrap();
    assert!(
        note.starts_with("This automation could not start."),
        "{note}"
    );
}

#[tokio::test]
async fn an_automation_without_words_or_a_command_is_refused_and_a_bad_time_says_how_to_write_it() {
    let home = Home::new(&[]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    for (payload, words) in [
        (json!({"name": "Empty"}), "Write what the agent should do."),
        (
            json!({"name": "", "prompt": "x"}),
            "Write a name for this automation.",
        ),
        (
            json!({"name": "A", "prompt": "x", "schedule": {"kind": "daily", "time": "9am"}}),
            "Write the time like 09:00.",
        ),
        (
            json!({"name": "A", "prompt": "x", "schedule": {"kind": "days", "days": [], "time": "09:00"}}),
            "Choose at least one day.",
        ),
        (
            json!({"name": "A", "prompt": "x", "schedule": {"kind": "every_hours", "hours": 0}}),
            "Hours must be from 1 to 168.",
        ),
        (
            json!({"name": "A", "prompt": "x", "cwd": "/no/such/folder/anywhere"}),
            "That folder does not exist",
        ),
        (
            json!({"name": "A", "prompt": "x", "schedule": {"kind": "once", "at_ms": now_ms() - 60_000}}),
            "That time has already passed. Choose a time that is still to come.",
        ),
    ] {
        let reply = rpc(&mut ws, "automation.create", payload).await;
        assert_eq!(reply["type"], "automation.create.error", "{reply}");
        assert!(reply["error"].as_str().unwrap().contains(words), "{reply}");
    }
    let all = ok(&mut ws, "automation.list", json!({})).await;
    assert_eq!(all["automations"], json!([]), "nothing was saved");
}

#[tokio::test]
async fn changing_the_time_moves_the_next_run_and_turning_it_on_again_sets_a_new_one() {
    let home = Home::new(&[]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let made = make_automation(
        &mut ws,
        json!({"interval_seconds": null, "schedule": {"kind": "daily", "time": "09:00"}}),
    )
    .await;
    let id = made["automation_id"].clone();
    let before = made["next_run_at_ms"].as_i64().unwrap();
    let changed = ok(
        &mut ws,
        "automation.update",
        json!({"automation_id": id, "patch": {"schedule": {"kind": "every_hours", "hours": 2}}}),
    )
    .await;
    let after = changed["automation"]["next_run_at_ms"].as_i64().unwrap();
    assert_ne!(after, before);
    assert!(
        after - now_ms() > 119 * 60_000 && after - now_ms() <= 120 * 60_000,
        "{changed}"
    );
    assert_eq!(
        changed["automation"]["schedule"],
        json!({"kind": "every_hours", "hours": 2})
    );
    assert_eq!(changed["automation"]["interval_seconds"], Value::Null);
    let bad = rpc(
        &mut ws,
        "automation.update",
        json!({"automation_id": id, "patch": {"prompt": "  "}}),
    )
    .await;
    assert_eq!(bad["type"], "automation.update.error", "{bad}");
    assert_eq!(bad["error"], "Write what the agent should do.");
}

#[tokio::test]
async fn a_one_time_run_turns_itself_off_after_it_ran() {
    let home = Home::new(&[
        says("Once."),
        json!({"type": "turn.completed", "usage": {}}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let soon = now_ms() + 2000;
    let made = make_automation(
        &mut ws,
        json!({"interval_seconds": null, "schedule": {"kind": "once", "at_ms": soon}}),
    )
    .await;
    let id = made["automation_id"].clone();
    assert_eq!(made["next_run_at_ms"], json!(soon));
    let done = wait_until(20, "the one time run ends", async || {
        let item = listed(&mut ws, &id).await;
        (item["last_result"] == "done").then_some(item)
    })
    .await;
    assert_eq!(done["enabled"], false, "{done}");
    assert_eq!(done["next_run_at_ms"], Value::Null, "{done}");
}

/// Sends a command typed after "!" and waits for its result message.
async fn typed(ws: &mut Ws, thread: &Value, operation: &str, command: &str) {
    let payload = json!({"thread_id": thread, "operation_id": operation, "command": command});
    ok(ws, "thread.command", payload).await;
    wait_until(20, "the command result", async || {
        let got = ok(ws, "thread.get", json!({"thread_id": thread})).await;
        let messages = got["messages"].as_array().unwrap();
        let done = messages
            .iter()
            .any(|m| m["kind"] == "command_output" && m["metadata"]["command_id"] != Value::Null);
        let all_done = messages.iter().filter(|m| m["kind"] == "command").count()
            == messages
                .iter()
                .filter(|m| m["kind"] == "command_output")
                .count();
        (done && all_done).then_some(())
    })
    .await;
}

fn word_command(word: &str, code: u32) -> String {
    format!("echo {word}; exit {code}")
}

#[tokio::test]
async fn a_session_that_continues_reads_the_commands_typed_since_its_last_reply() {
    let home = Home::new(&[
        json!({"type": "thread.started", "thread_id": "session-two"}),
        says("Answer."),
        json!({"type": "turn.completed"}),
    ]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;

    // A command typed before the first message belongs to the first message.
    typed(&mut ws, &thread, "c0", &word_command("before-first", 0)).await;
    let first = start(&mut ws, &thread, "first message").await;
    end(&mut ws, &first).await;
    let prompt = home.prompt_for("codex");
    assert!(
        prompt.starts_with("Earlier messages in this conversation:"),
        "{prompt}"
    );
    assert!(
        prompt.contains("The person ran a command on their computer: echo before-first"),
        "{prompt}"
    );
    assert!(
        prompt.contains("Result of that command (exit code 0):\nbefore-first"),
        "{prompt}"
    );
    assert!(
        prompt.contains("New message from the user:\nfirst message"),
        "{prompt}"
    );

    typed(&mut ws, &thread, "c1", &word_command("after-first", 7)).await;
    typed(&mut ws, &thread, "c2", &word_command("second-command", 0)).await;
    let second = start(&mut ws, &thread, "second message").await;
    let second_run = end(&mut ws, &second).await;
    assert_eq!(second_run["harness_session_id"], "session-two");
    let args = home.args_for("codex");
    assert!(
        args.windows(2)
            .any(|pair| pair[0] == "resume" && pair[1] == "session-two"),
        "{args:?}"
    );
    let prompt = home.prompt_for("codex");
    assert!(
        prompt.starts_with("The person ran these commands since your last reply:"),
        "{prompt}"
    );
    assert!(prompt.contains(&word_command("after-first", 7)), "{prompt}");
    assert!(prompt.contains("exit code 7"), "{prompt}");
    assert!(prompt.contains("second-command"), "{prompt}");
    assert!(
        prompt.contains("New message from the person:\nsecond message"),
        "{prompt}"
    );
    // The agent saw the first command already, so it is not sent again.
    assert!(!prompt.contains("before-first"), "{prompt}");

    // With no new command the message goes as typed.
    let third = start(&mut ws, &thread, "third message").await;
    end(&mut ws, &third).await;
    assert!(
        home.prompt_for("codex").starts_with("third message"),
        "{}",
        home.prompt_for("codex")
    );
    assert!(!home.prompt_for("codex").contains("second-command"));
}

#[tokio::test]
async fn an_agent_without_a_session_reads_the_earlier_commands_with_the_chat() {
    let home = Home::new(&[says("Answer."), json!({"type": "turn.completed"})]);
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws).await;

    typed(&mut ws, &thread, "c1", &word_command("earlier-output", 0)).await;
    let run = start(&mut ws, &thread, "what did that print?").await;
    end(&mut ws, &run).await;
    let prompt = home.prompt_for("codex");
    assert!(
        prompt.starts_with("Earlier messages in this conversation:"),
        "{prompt}"
    );
    assert!(
        prompt.contains("The person ran a command on their computer: echo earlier-output"),
        "{prompt}"
    );
    assert!(
        prompt.contains("Result of that command (exit code 0):\nearlier-output"),
        "{prompt}"
    );
    assert!(
        prompt.contains("New message from the user:\nwhat did that print?"),
        "{prompt}"
    );
}
