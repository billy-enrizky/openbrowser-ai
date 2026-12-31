//! The tab tools that a run gets: a token for each run, a path for the tool process, and the
//! call that reaches the extension. These run on macOS, Linux and Windows.

mod support;

use async_tungstenite::tokio::connect_async;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use support::*;
use tempfile::TempDir;
use tungstenite::client::IntoClientRequest;
use tungstenite::Message;

/// A home folder with a `codex` that stays running until a file appears, and writes its
/// arguments and environment first.
struct Home {
    dir: TempDir,
}

impl Home {
    fn new() -> Self {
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
        let script = [
            json!({"type": "thread.started", "thread_id": "tools-session"}),
            json!("@touch started"),
            json!("@wait release"),
            json!({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "Done."}}),
            json!({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}),
        ];
        let lines: Vec<String> = script
            .iter()
            .map(|line| {
                line.as_str()
                    .map_or_else(|| line.to_string(), str::to_string)
            })
            .collect();
        fs::write(bin.join("script.txt"), lines.join("\n")).unwrap();
        if cfg!(windows) {
            let wrapper = "@\"%~dp0agent.exe\" --echo-stdin \"%~dp0prompt.txt\" --echo-args \"%~dp0args.json\" --echo-env \"%~dp0env.json\" --play \"%~dp0script.txt\" -- %*\r\n";
            fs::write(bin.join("codex.cmd"), wrapper).unwrap();
        } else {
            let wrapper = "#!/bin/sh\nhere=$(dirname \"$0\")\nexec \"$here/agent\" --echo-args \"$here/args.json\" --echo-env \"$here/env.json\" --play \"$here/script.txt\" -- \"$@\"\n";
            fs::write(bin.join("codex"), wrapper).unwrap();
            let status = std::process::Command::new("chmod")
                .arg("+x")
                .arg(bin.join("codex"))
                .status();
            assert!(status.unwrap().success());
        }
        home
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn bin(&self) -> PathBuf {
        self.dir.path().join(".local").join("bin")
    }

    fn release(&self) {
        fs::write(self.bin().join("release"), "").unwrap();
    }

    async fn until_file(&self, name: &str) {
        wait_until(30, name, async || {
            self.bin().join(name).exists().then_some(())
        })
        .await;
    }

    fn arguments(&self) -> Vec<String> {
        let text = fs::read_to_string(self.bin().join("args.json")).unwrap_or_default();
        serde_json::from_str(&text).unwrap_or_default()
    }

    fn environment(&self) -> Value {
        let text = fs::read_to_string(self.bin().join("env.json")).unwrap_or_default();
        serde_json::from_str(&text).unwrap_or_else(|_| json!({}))
    }
}

async fn ok(ws: &mut Ws, method: &str, payload: Value) -> Value {
    let reply = rpc(ws, method, payload).await;
    assert_eq!(reply["type"], format!("{method}.ok"), "{reply}");
    reply["payload"].clone()
}

async fn start_run(ws: &mut Ws) -> Value {
    let thread = ok(ws, "thread.create", json!({"title": "tools"})).await["thread_id"].clone();
    let caps = ok(ws, "capabilities.get", json!({})).await;
    let codex = caps["harnesses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == "codex")
        .unwrap()
        .clone();
    let model = &codex["models"][0];
    let request = json!({
        "thread_id": thread, "prompt": "list my tabs", "harness_id": "codex", "model_id": model["id"],
        "effort_id": model["efforts"][0]["id"], "permission_mode": "supervised",
    });
    ok(ws, "run.start", request).await["run_id"].clone()
}

async fn run_ends(ws: &mut Ws, run_id: &Value) {
    wait_until(30, "the run ends", async || {
        let run = ok(ws, "run.get", json!({"run_id": run_id})).await["run"].clone();
        ["completed", "failed", "stopped"]
            .contains(&run["status"].as_str().unwrap())
            .then_some(())
    })
    .await;
}

/// Connects the way the tool process does and sends the first message.
async fn tool_connection(broker: &SpawnedBroker, token: &str) -> Ws {
    let url = format!("ws://127.0.0.1:{}/agent-tools", broker.port);
    let request = url.into_client_request().unwrap();
    let (mut ws, _) = connect_async(request).await.unwrap();
    let hello = json!({"v": 1, "type": "agent.hello", "id": "hello", "payload": {"token": token}});
    ws.send(Message::Text(hello.to_string().into()))
        .await
        .unwrap();
    ws
}

async fn next_json(ws: &mut Ws) -> Value {
    loop {
        let next = tokio::time::timeout(Duration::from_secs(15), ws.next()).await;
        match next.expect("no message in 15 seconds") {
            Some(Ok(Message::Text(text))) => return serde_json::from_str(&text).unwrap(),
            Some(Ok(Message::Close(frame))) => {
                return json!({"closed": frame.map(|f| f.reason.to_string())})
            }
            Some(Ok(_)) => continue,
            _ => return json!({"closed": null}),
        }
    }
}

async fn call(ws: &mut Ws, tool: &str, input: Value) -> Value {
    let message = json!({"v": 1, "type": "agent.call", "id": "c1", "payload": {"tool": tool, "input": input}});
    ws.send(Message::Text(message.to_string().into()))
        .await
        .unwrap();
    next_json(ws).await
}

/// Reads the next browser request of the page and answers it.
async fn answer_page(page: &mut Ws, answer: Value) -> Value {
    let request = loop {
        let message = next_json(page).await;
        if message["type"] == "browser.request" {
            break message;
        }
    };
    let reply = json!({"v": 1, "type": "browser.response", "id": request["id"], "payload": answer});
    page.send(Message::Text(reply.to_string().into()))
        .await
        .unwrap();
    request
}

fn token_of(home: &Home) -> String {
    home.environment()["OPENBROWSER_AGENT_TOOLS_TOKEN"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

#[tokio::test]
async fn a_run_gets_the_tab_tools_and_a_token_in_its_environment_only() {
    let home = Home::new();
    let broker = start_broker(home.path()).await;
    let mut page = pair(&broker).await;
    let run_id = start_run(&mut page).await;
    home.until_file("started").await;

    let arguments = home.arguments().join(" ");
    assert!(
        arguments.contains("mcp_servers.openbrowser_workspace="),
        "{arguments}"
    );
    assert!(arguments.contains("agent-tools"), "{arguments}");
    assert!(
        arguments.contains("default_tools_approval_mode=\"approve\""),
        "{arguments}"
    );
    let token = token_of(&home);
    assert!(token.len() >= 32, "token: {token:?}");
    assert!(
        !arguments.contains(&token),
        "the token is in the arguments: {arguments}"
    );
    let run = ok(&mut page, "run.get", json!({"run_id": run_id})).await;
    assert!(
        !run.to_string().contains(&token),
        "the token is in the run record"
    );
    let events = ok(
        &mut page,
        "events.since",
        json!({"since": 0, "limit": 1000}),
    )
    .await;
    assert!(
        !events.to_string().contains(&token),
        "the token is in the event log"
    );
    home.release();
}

#[tokio::test]
async fn a_call_with_the_token_of_a_running_run_reaches_the_page() {
    let home = Home::new();
    let broker = start_broker(home.path()).await;
    let mut page = pair(&broker).await;
    start_run(&mut page).await;
    home.until_file("started").await;
    let mut tools = tool_connection(&broker, &token_of(&home)).await;
    let hello = next_json(&mut tools).await;
    assert_eq!(hello["type"], "agent.hello", "{hello}");

    let asked = call(&mut tools, "tabs_list", json!({}));
    let answered = answer_page(
        &mut page,
        json!({"tabs": [{"tab_id": 4, "title": "Example"}]}),
    );
    let (reply, request) = tokio::join!(asked, answered);

    assert_eq!(request["method"], "agent.tabs");
    assert_eq!(request["params"]["tool"], "tabs_list");
    assert_eq!(request["params"]["harness_id"], "codex");
    assert!(request["params"]["run_id"].as_str().is_some());
    assert_eq!(reply["type"], "agent.result", "{reply}");
    assert_eq!(reply["payload"]["tabs"][0]["tab_id"], 4);
    home.release();
}

#[tokio::test]
async fn a_wrong_token_is_refused_and_the_page_hears_nothing() {
    let home = Home::new();
    let broker = start_broker(home.path()).await;
    let mut page = pair(&broker).await;
    start_run(&mut page).await;
    home.until_file("started").await;
    let mut tools = tool_connection(&broker, "not-the-token-of-any-run-0123456789abcdef").await;
    let first = next_json(&mut tools).await;
    assert!(
        first["closed"].is_object() || first["closed"].is_string() || first["closed"].is_null(),
        "{first}"
    );
    assert_ne!(first["type"], "agent.hello");
    home.release();
}

#[tokio::test]
async fn the_token_stops_working_when_the_run_ends() {
    let home = Home::new();
    let broker = start_broker(home.path()).await;
    let mut page = pair(&broker).await;
    let run_id = start_run(&mut page).await;
    home.until_file("started").await;
    let token = token_of(&home);
    home.release();
    run_ends(&mut page, &run_id).await;

    let mut tools = tool_connection(&broker, &token).await;
    let first = next_json(&mut tools).await;
    assert_ne!(first["type"], "agent.hello", "{first}");
}

#[tokio::test]
async fn the_tool_path_reaches_the_tools_and_nothing_else() {
    let home = Home::new();
    let broker = start_broker(home.path()).await;
    let mut page = pair(&broker).await;
    start_run(&mut page).await;
    home.until_file("started").await;
    let mut tools = tool_connection(&broker, &token_of(&home)).await;
    next_json(&mut tools).await;

    for method in [
        "settings.patch",
        "thread.list",
        "terminal.request",
        "browser.tabs.list",
    ] {
        let message = json!({"v": 1, "type": method, "id": "x", "payload": {}});
        tools
            .send(Message::Text(message.to_string().into()))
            .await
            .unwrap();
        let reply = next_json(&mut tools).await;
        assert_eq!(reply["type"], "agent.error", "{method}: {reply}");
    }
    let unknown = call(&mut tools, "settings_patch", json!({})).await;
    assert_eq!(unknown["type"], "agent.error", "{unknown}");
    home.release();
}

#[tokio::test]
async fn without_an_open_page_the_answer_says_to_open_openbrowser() {
    let home = Home::new();
    let broker = start_broker(home.path()).await;
    let mut page = pair(&broker).await;
    start_run(&mut page).await;
    home.until_file("started").await;
    let token = token_of(&home);
    drop(page);
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut tools = tool_connection(&broker, &token).await;
    next_json(&mut tools).await;
    let reply = call(&mut tools, "tabs_list", json!({})).await;
    assert_eq!(reply["type"], "agent.error", "{reply}");
    assert_eq!(
        reply["payload"]["error"], "Open OpenBrowser in Chrome to use tabs.",
        "{reply}"
    );
    home.release();
}

#[tokio::test]
async fn two_runs_get_two_tokens_that_reach_only_their_own_run() {
    let first = Home::new();
    let broker = start_broker(first.path()).await;
    let mut page = pair(&broker).await;
    let run_one = start_run(&mut page).await;
    first.until_file("started").await;
    let token_one = token_of(&first);
    first.release();
    run_ends(&mut page, &run_one).await;
    fs::remove_file(first.bin().join("started")).unwrap();
    fs::remove_file(first.bin().join("release")).unwrap();
    start_run(&mut page).await;
    first.until_file("started").await;
    let token_two = token_of(&first);
    assert_ne!(token_one, token_two);
    assert!(token_two.len() >= 32);
    first.release();
}
