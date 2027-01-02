//! A command typed after "!" in a thread: it runs at once, the thread keeps the command and its
//! result, and the agent of the next message reads both. These run on macOS, Linux and Windows.

mod support;

use serde_json::{json, Value};
use support::*;
use tempfile::TempDir;

/// A program that prints a word and ends with a code, in the shell of every platform.
fn print_and_exit(word: &str, code: u32) -> String {
    format!("echo {word}; exit {code}")
}

async fn new_thread(ws: &mut Ws, home: &std::path::Path) -> String {
    let created = ok(
        ws,
        "thread.create",
        json!({"title": "commands", "project": home}),
    )
    .await;
    created["thread"]["thread_id"].as_str().unwrap().to_string()
}

async fn ok(ws: &mut Ws, msg_type: &str, payload: Value) -> Value {
    let reply = rpc(ws, msg_type, payload).await;
    assert_eq!(reply["type"], format!("{msg_type}.ok"), "{reply}");
    reply["payload"].clone()
}

async fn send(ws: &mut Ws, thread_id: &str, operation: &str, command: &str) -> Value {
    rpc(
        ws,
        "thread.command",
        json!({"thread_id": thread_id, "operation_id": operation, "command": command}),
    )
    .await
}

async fn messages(ws: &mut Ws, thread_id: &str) -> Vec<Value> {
    let got = ok(ws, "thread.get", json!({"thread_id": thread_id})).await;
    got["messages"].as_array().unwrap().clone()
}

async fn wait_for_result(ws: &mut Ws, thread_id: &str, count: usize) -> Vec<Value> {
    for _ in 0..200 {
        let all = messages(ws, thread_id).await;
        let results = all.iter().filter(|m| m["kind"] == "command_output").count();
        if results >= count {
            return all;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("no result message for {count} commands");
}

#[tokio::test]
async fn a_typed_command_runs_at_once_and_the_thread_keeps_both_messages() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;

    let started = send(&mut ws, &thread, "op-1", &print_and_exit("hello-thread", 3)).await;
    assert_eq!(started["type"], "thread.command.ok", "{started}");
    let reply = &started["payload"];
    assert_eq!(reply["message"]["kind"], "command");
    assert_eq!(
        reply["message"]["content"],
        print_and_exit("hello-thread", 3)
    );

    let all = wait_for_result(&mut ws, &thread, 1).await;
    let kinds: Vec<&str> = all.iter().map(|m| m["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["command", "command_output"]);
    let result = &all[1];
    assert!(
        result["content"].as_str().unwrap().contains("hello-thread"),
        "{result}"
    );
    assert_eq!(result["metadata"]["exit_code"], 3);
    assert_eq!(
        result["metadata"]["command_id"],
        all[0]["metadata"]["command_id"]
    );
    assert_eq!(result["metadata"]["stopped"], false);
    // Nothing waited for an approval.
    let pending = ok(&mut ws, "approval.list", json!({})).await;
    assert!(pending["approvals"]
        .as_array()
        .unwrap()
        .iter()
        .all(|a| a["status"] != "pending"));
}

#[tokio::test]
async fn a_repeated_send_runs_the_command_once() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;
    let command = print_and_exit("once", 0);

    let first = send(&mut ws, &thread, "same-op", &command).await;
    assert_eq!(first["type"], "thread.command.ok", "{first}");
    wait_for_result(&mut ws, &thread, 1).await;
    let again = send(&mut ws, &thread, "same-op", &command).await;
    assert_eq!(again["type"], "thread.command.ok", "{again}");
    assert_eq!(
        again["payload"]["command_id"],
        first["payload"]["command_id"]
    );
    let other = send(&mut ws, &thread, "same-op", "echo something-else").await;
    assert_eq!(other["type"], "thread.command.error", "{other}");

    let all = messages(&mut ws, &thread).await;
    let ran = all.iter().filter(|m| m["kind"] == "command").count();
    assert_eq!(ran, 1, "{all:?}");
}

#[tokio::test]
async fn one_command_runs_at_a_time_and_stop_ends_it() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;
    let other_thread = new_thread(&mut ws, home.path()).await;
    let long = if cfg!(windows) {
        "Start-Sleep -Seconds 60"
    } else {
        "sleep 60"
    };

    let running = send(&mut ws, &thread, "op-long", long).await;
    assert_eq!(running["type"], "thread.command.ok", "{running}");
    let got = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(got["command_running"], true);

    let refused = send(&mut ws, &thread, "op-second", "echo no").await;
    assert_eq!(refused["type"], "thread.command.error", "{refused}");
    assert!(
        refused["error"]
            .as_str()
            .unwrap()
            .contains("already running"),
        "{refused}"
    );
    // Another thread is free.
    let free = send(
        &mut ws,
        &other_thread,
        "op-other",
        &print_and_exit("free", 0),
    )
    .await;
    assert_eq!(free["type"], "thread.command.ok", "{free}");

    ok(&mut ws, "thread.command.stop", json!({"thread_id": thread})).await;
    let all = wait_for_result(&mut ws, &thread, 1).await;
    let result = all.iter().find(|m| m["kind"] == "command_output").unwrap();
    assert_eq!(result["metadata"]["stopped"], true, "{result}");
    let after = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(after["command_running"], false);
    let nothing = rpc(&mut ws, "thread.command.stop", json!({"thread_id": thread})).await;
    assert_eq!(nothing["type"], "thread.command.stop.error", "{nothing}");
    assert!(
        nothing["error"].as_str().unwrap().contains("No command"),
        "{nothing}"
    );
    // The thread is free again.
    let next = send(&mut ws, &thread, "op-third", &print_and_exit("again", 0)).await;
    assert_eq!(next["type"], "thread.command.ok", "{next}");
}

#[tokio::test]
async fn a_bad_command_is_refused_before_anything_is_saved() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;

    for (operation, command) in [("e1", "   "), ("e2", "echo a\u{0}b")] {
        let refused = send(&mut ws, &thread, operation, command).await;
        assert_eq!(refused["type"], "thread.command.error", "{refused}");
    }
    let no_operation = rpc(
        &mut ws,
        "thread.command",
        json!({"thread_id": thread, "command": "echo x"}),
    )
    .await;
    assert_eq!(
        no_operation["type"], "thread.command.error",
        "{no_operation}"
    );
    let unknown = send(&mut ws, "no-such-thread", "e3", "echo x").await;
    assert_eq!(unknown["type"], "thread.command.error", "{unknown}");
    assert!(messages(&mut ws, &thread).await.is_empty());
}

#[tokio::test]
async fn a_secret_in_the_output_never_reaches_the_thread() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;
    let secret = "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

    send(&mut ws, &thread, "op-secret", &format!("echo {secret}")).await;
    let all = wait_for_result(&mut ws, &thread, 1).await;
    for message in &all {
        assert!(
            !message["content"].as_str().unwrap().contains(secret),
            "{message}"
        );
    }
    let saved = std::fs::read_to_string(broker.data.join("threads.json")).unwrap_or_default();
    assert!(!saved.contains(secret));
}

#[tokio::test]
async fn a_paired_remote_page_cannot_use_the_command_without_approval() {
    use openbrowser_broker_core::remote_policy::authorize_remote_rpc;
    for method in ["thread.command", "thread.command.stop"] {
        let denied = authorize_remote_rpc(method, "full-access", &mut json!({})).unwrap_err();
        assert!(
            denied.contains("remote_method_denied"),
            "{method}: {denied}"
        );
    }
}

#[tokio::test]
async fn a_command_that_was_running_at_a_restart_gets_a_result_that_says_so() {
    let home = TempDir::new().unwrap();
    let mut broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;
    let long = if cfg!(windows) {
        "Start-Sleep -Seconds 60"
    } else {
        "sleep 60"
    };
    send(&mut ws, &thread, "op-restart", long).await;
    drop(ws);

    broker.restart().await;
    let mut ws = pair(&broker).await;
    let all = wait_for_result(&mut ws, &thread, 1).await;
    let kinds: Vec<&str> = all.iter().map(|m| m["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["command", "command_output"]);
    let result = &all[1];
    assert_eq!(
        result["metadata"]["command_id"],
        all[0]["metadata"]["command_id"]
    );
    assert!(
        result["metadata"]["error"]
            .as_str()
            .unwrap()
            .contains("restarted"),
        "{result}"
    );
    assert!(result["metadata"]["exit_code"].is_null(), "{result}");
    let got = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(got["command_running"], false);

    // The thread is free, and a second restart adds nothing.
    let next = send(
        &mut ws,
        &thread,
        "op-after",
        &print_and_exit("free-again", 0),
    )
    .await;
    assert_eq!(next["type"], "thread.command.ok", "{next}");
    wait_for_result(&mut ws, &thread, 2).await;
    drop(ws);
    broker.restart().await;
    let mut ws = pair(&broker).await;
    let after = messages(&mut ws, &thread).await;
    assert_eq!(after.len(), 4, "{after:?}");
}

/// A command that asks first, the way the Terminal box, an automation or a paired phone ask.
async fn ask(ws: &mut Ws, thread_id: Option<&str>, cwd: &std::path::Path, command: &str) -> Value {
    let argv = if cfg!(windows) {
        json!(["powershell.exe", "-NoProfile", "-Command", command])
    } else {
        json!(["/bin/sh", "-c", command])
    };
    let mut payload = json!({
        "argv": argv,
        "cwd": cwd,
        "env_keys": [],
        "provenance": {"kind": "automation", "automation_id": "a1"},
        "timeout_seconds": 60,
        "permission_mode": "supervised",
    });
    if let Some(thread_id) = thread_id {
        payload["thread_id"] = json!(thread_id);
    }
    ok(ws, "terminal.request", payload).await["request"].clone()
}

async fn approve_and_start(ws: &mut Ws, request: &Value) -> Value {
    let which =
        json!({"request_id": request["request_id"], "command_hash": request["command_hash"]});
    let mut decide = which.clone();
    decide["decision"] = json!("approved");
    ok(ws, "approval.decide", decide).await;
    rpc(ws, "terminal.start", which).await
}

#[tokio::test]
async fn an_approved_command_of_a_chat_leaves_its_command_and_its_result_in_that_chat() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;

    let request = ask(
        &mut ws,
        Some(&thread),
        home.path(),
        &print_and_exit("approved-word", 2),
    )
    .await;
    assert_eq!(request["status"], "pending");
    assert!(
        messages(&mut ws, &thread).await.is_empty(),
        "nothing is saved before the person agrees"
    );
    let started = approve_and_start(&mut ws, &request).await;
    assert_eq!(started["type"], "terminal.start.ok", "{started}");

    let all = wait_for_result(&mut ws, &thread, 1).await;
    let kinds: Vec<&str> = all.iter().map(|m| m["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["command", "command_output"]);
    assert_eq!(all[0]["content"], print_and_exit("approved-word", 2));
    assert!(
        all[1]["content"]
            .as_str()
            .unwrap()
            .contains("approved-word"),
        "{}",
        all[1]
    );
    assert_eq!(all[1]["metadata"]["exit_code"], 2);
    assert_eq!(
        all[1]["metadata"]["command_id"],
        all[0]["metadata"]["command_id"]
    );
    let got = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(got["command_running"], false);
}

#[tokio::test]
async fn a_request_with_no_chat_leaves_no_message() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;

    let request = ask(&mut ws, None, home.path(), &print_and_exit("loose-word", 0)).await;
    let started = approve_and_start(&mut ws, &request).await;
    assert_eq!(started["type"], "terminal.start.ok", "{started}");
    tokio::time::sleep(std::time::Duration::from_millis(800)).await;
    assert!(messages(&mut ws, &thread).await.is_empty());
}

#[tokio::test]
async fn a_busy_chat_puts_the_command_back_to_waiting_so_the_person_can_run_it_later() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;
    let long = if cfg!(windows) {
        "Start-Sleep -Seconds 60"
    } else {
        "sleep 60"
    };

    send(&mut ws, &thread, "op-busy", long).await;
    let request = ask(
        &mut ws,
        Some(&thread),
        home.path(),
        &print_and_exit("later-word", 0),
    )
    .await;
    let refused = approve_and_start(&mut ws, &request).await;
    assert_eq!(refused["type"], "terminal.start.error", "{refused}");
    assert!(
        refused["error"]
            .as_str()
            .unwrap()
            .contains("already running"),
        "{refused}"
    );
    // The approval was not spent and is not left approved with nothing to use it: the command waits
    // for the person again, and one message pair exists.
    let listed = ok(&mut ws, "approval.list", json!({})).await;
    let kept = listed["approvals"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["request_id"] == request["request_id"])
        .unwrap()
        .clone();
    assert_eq!(kept["status"], "pending", "{kept}");
    assert_eq!(
        messages(&mut ws, &thread)
            .await
            .iter()
            .filter(|m| m["kind"] == "command")
            .count(),
        1
    );

    ok(&mut ws, "thread.command.stop", json!({"thread_id": thread})).await;
    wait_for_result(&mut ws, &thread, 1).await;
    let again = approve_and_start(&mut ws, &request).await;
    assert_eq!(again["type"], "terminal.start.ok", "{again}");
    let all = wait_for_result(&mut ws, &thread, 2).await;
    assert!(all
        .iter()
        .any(|m| m["content"].as_str().unwrap_or("").contains("later-word")));
}

#[tokio::test]
async fn an_approved_command_that_cannot_start_leaves_a_result_with_the_reason() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;
    let gone = home.path().join("gone-folder");
    std::fs::create_dir(&gone).unwrap();

    let request = ask(&mut ws, Some(&thread), &gone, &print_and_exit("never", 0)).await;
    std::fs::remove_dir(&gone).unwrap();
    let refused = approve_and_start(&mut ws, &request).await;
    assert_eq!(refused["type"], "terminal.start.error", "{refused}");

    let all = wait_for_result(&mut ws, &thread, 1).await;
    let kinds: Vec<&str> = all.iter().map(|m| m["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["command", "command_output"]);
    assert!(
        !all[1]["metadata"]["error"].as_str().unwrap().is_empty(),
        "{}",
        all[1]
    );
    assert!(all[1]["metadata"]["exit_code"].is_null());
    // The chat is free again.
    let got = ok(&mut ws, "thread.get", json!({"thread_id": thread})).await;
    assert_eq!(got["command_running"], false);
    let next = send(
        &mut ws,
        &thread,
        "op-after-fail",
        &print_and_exit("free", 0),
    )
    .await;
    assert_eq!(next["type"], "thread.command.ok", "{next}");
}

#[tokio::test]
async fn a_repeated_start_of_an_approved_command_runs_it_once() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;

    let request = ask(
        &mut ws,
        Some(&thread),
        home.path(),
        &print_and_exit("once-word", 0),
    )
    .await;
    approve_and_start(&mut ws, &request).await;
    wait_for_result(&mut ws, &thread, 1).await;
    let which =
        json!({"request_id": request["request_id"], "command_hash": request["command_hash"]});
    rpc(&mut ws, "terminal.start", which).await;
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let all = messages(&mut ws, &thread).await;
    assert_eq!(
        all.iter().filter(|m| m["kind"] == "command").count(),
        1,
        "{all:?}"
    );
    assert_eq!(
        all.iter().filter(|m| m["kind"] == "command_output").count(),
        1,
        "{all:?}"
    );
}

#[tokio::test]
async fn a_command_that_went_back_to_waiting_can_be_declined() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;
    let long = if cfg!(windows) {
        "Start-Sleep -Seconds 60"
    } else {
        "sleep 60"
    };
    send(&mut ws, &thread, "op-busy-decline", long).await;
    let request = ask(
        &mut ws,
        Some(&thread),
        home.path(),
        &print_and_exit("declined-word", 0),
    )
    .await;
    let refused = approve_and_start(&mut ws, &request).await;
    assert_eq!(refused["type"], "terminal.start.error", "{refused}");

    let mut decline =
        json!({"request_id": request["request_id"], "command_hash": request["command_hash"]});
    decline["decision"] = json!("declined");
    let declined = rpc(&mut ws, "approval.decide", decline).await;
    assert_eq!(declined["type"], "approval.decide.ok", "{declined}");
    ok(&mut ws, "thread.command.stop", json!({"thread_id": thread})).await;
    wait_for_result(&mut ws, &thread, 1).await;
    let all = messages(&mut ws, &thread).await;
    assert!(
        !all.iter().any(|m| m["content"]
            .as_str()
            .unwrap_or("")
            .contains("declined-word")),
        "a declined command never runs"
    );
}

/// True when the program runs typed commands in bash on this machine: a `bash` is on the PATH, and
/// the machine is not Windows (Windows always uses PowerShell).
fn bash_is_here() -> bool {
    !cfg!(windows)
        && std::env::var_os("PATH").is_some_and(|path| {
            std::env::split_paths(&path)
                .any(|dir| dir.join("bash").is_file() || dir.join("bash.exe").is_file())
        })
}

#[tokio::test]
async fn a_command_with_bash_only_words_runs_in_bash_when_bash_is_here() {
    if !bash_is_here() {
        return;
    }
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;

    // An array, `[[ ]]` and a brace list: dash and PowerShell cannot read this, bash can.
    let command = "items=(one two three); [[ ${#items[@]} -eq 3 ]] && echo count-${items[1]}";
    let started = send(&mut ws, &thread, "op-bash", command).await;
    assert_eq!(started["type"], "thread.command.ok", "{started}");

    let all = wait_for_result(&mut ws, &thread, 1).await;
    let result = &all[1];
    assert_eq!(result["metadata"]["exit_code"], 0, "{result}");
    assert!(
        result["content"].as_str().unwrap().contains("count-two"),
        "{result}"
    );
    // The chat shows what the person typed, not the shell in front of it.
    assert_eq!(all[0]["content"], command);
}

#[tokio::test]
async fn a_program_on_the_path_runs_from_the_folder_of_the_thread() {
    let home = TempDir::new().unwrap();
    std::fs::write(home.path().join("found-me.txt"), "x").unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;
    let thread = new_thread(&mut ws, home.path()).await;

    let listing = if cfg!(windows) { "dir" } else { "ls" };
    let started = send(&mut ws, &thread, "op-ls", listing).await;
    assert_eq!(started["type"], "thread.command.ok", "{started}");

    let all = wait_for_result(&mut ws, &thread, 1).await;
    let result = &all[1];
    assert_eq!(result["metadata"]["exit_code"], 0, "{result}");
    assert!(
        result["content"].as_str().unwrap().contains("found-me.txt"),
        "{result}"
    );
}
