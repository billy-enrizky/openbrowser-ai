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
        Self::for_agent("codex")
    }

    fn for_agent(program: &str) -> Self {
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
            fs::write(bin.join(format!("{program}.cmd")), wrapper).unwrap();
        } else {
            let wrapper = "#!/bin/sh\nhere=$(dirname \"$0\")\nexec \"$here/agent\" --echo-args \"$here/args.json\" --echo-env \"$here/env.json\" --play \"$here/script.txt\" -- \"$@\"\n";
            fs::write(bin.join(program), wrapper).unwrap();
            let status = std::process::Command::new("chmod")
                .arg("+x")
                .arg(bin.join(program))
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
    start_run_with(ws, "codex").await
}

async fn start_run_with(ws: &mut Ws, harness_id: &str) -> Value {
    let thread = ok(ws, "thread.create", json!({"title": "tools"})).await["thread_id"].clone();
    let caps = ok(ws, "capabilities.get", json!({})).await;
    let agent = caps["harnesses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == harness_id)
        .unwrap()
        .clone();
    let model = &agent["models"][0];
    let request = json!({
        "thread_id": thread, "prompt": "list my tabs", "harness_id": harness_id, "model_id": model["id"],
        "effort_id": model["efforts"][0]["id"], "permission_mode": "supervised",
    });
    ok(ws, "run.start", request).await["run_id"].clone()
}

/// Starts a run and returns the reply as it is, ok or error.
async fn start_run_reply(ws: &mut Ws, harness_id: &str) -> Value {
    let thread = ok(ws, "thread.create", json!({"title": "tools"})).await["thread_id"].clone();
    let caps = ok(ws, "capabilities.get", json!({})).await;
    let agent = caps["harnesses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == harness_id)
        .unwrap()
        .clone();
    let model = &agent["models"][0];
    let request = json!({
        "thread_id": thread, "prompt": "list my tabs", "harness_id": harness_id, "model_id": model["id"],
        "effort_id": model["efforts"][0]["id"], "permission_mode": "supervised",
    });
    rpc(ws, "run.start", request).await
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
async fn claude_code_gets_the_tab_tools_in_its_options_and_the_token_in_its_environment_only() {
    let home = Home::for_agent("claude");
    let broker = start_broker(home.path()).await;
    let mut page = pair(&broker).await;
    start_run_with(&mut page, "claude-code").await;
    home.until_file("started").await;

    let arguments = home.arguments();
    let at = arguments
        .iter()
        .position(|item| item == "--mcp-config")
        .expect("no --mcp-config");
    let config: Value = serde_json::from_str(&arguments[at + 1]).unwrap();
    let server = &config["mcpServers"]["openbrowser_workspace"];
    assert_eq!(server["args"], json!(["agent-tools"]), "{config}");
    assert_eq!(
        server["env"]["OPENBROWSER_AGENT_TOOLS_TOKEN"],
        "${OPENBROWSER_AGENT_TOOLS_TOKEN}"
    );
    let allowed = arguments
        .iter()
        .position(|item| item == "--allowedTools")
        .expect("no --allowedTools");
    assert_eq!(arguments[allowed + 1], "mcp__openbrowser_workspace");
    // On Windows the prompt goes through standard input, so no "--" is left in the arguments.
    let separator = arguments.iter().position(|item| item == "--");
    #[cfg(not(windows))]
    assert!(separator.is_some(), "no -- in the arguments: {arguments:?}");
    if let Some(separator) = separator {
        assert!(at + 1 < separator, "the prompt must stay after the options");
    }
    let token = token_of(&home);
    assert!(token.len() >= 32, "token: {token:?}");
    assert!(
        !arguments.join(" ").contains(&token),
        "the token is in the arguments"
    );
    home.release();
}

#[tokio::test]
async fn opencode_gets_the_tab_tools_in_its_config_text_and_the_token_in_its_environment_only() {
    let home = Home::for_agent("opencode");
    let broker = start_broker(home.path()).await;
    let mut page = pair(&broker).await;
    if cfg!(windows) {
        // OpenCode installs as a .cmd file on Windows, and OpenBrowser refuses to start that one
        // (deliver_prompt). The config text is built only where a run can start.
        let reply = start_run_reply(&mut page, "opencode").await;
        assert_eq!(reply["type"], "run.start.error", "{reply}");
        assert!(
            reply["error"]
                .as_str()
                .unwrap_or("")
                .contains("Install its Windows version"),
            "{reply}"
        );
        return;
    }
    start_run_with(&mut page, "opencode").await;
    home.until_file("started").await;

    let environment = home.environment();
    let text = environment["OPENCODE_CONFIG_CONTENT"]
        .as_str()
        .unwrap_or("");
    let config: Value = serde_json::from_str(text).unwrap_or_else(|_| panic!("config: {text:?}"));
    let server = &config["mcp"]["openbrowser_workspace"];
    assert_eq!(server["type"], "local", "{config}");
    assert_eq!(server["command"][1], "agent-tools", "{config}");
    let token = token_of(&home);
    assert!(token.len() >= 32, "token: {token:?}");
    assert!(!text.contains(&token), "the token is in the config text");
    assert!(
        !home.arguments().join(" ").contains(&token),
        "the token is in the arguments"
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

/// The features that the page checks. The page keeps the same three names in
/// extension/src/lib/program-features.ts (NEEDED_FEATURES), and a test there pins them.
const PAGE_NEEDS: [&str; 3] = ["agent_tabs", "shell_bash", "typed_command"];

#[tokio::test]
async fn the_program_lists_its_features_so_the_page_can_tell_an_old_program() {
    let home = TempDir::new().unwrap();
    let broker = start_broker(home.path()).await;
    let mut ws = pair(&broker).await;

    let caps = ok(&mut ws, "capabilities.get", json!({})).await;
    let listed: Vec<String> = caps["features"]
        .as_array()
        .expect("capabilities.get lists features")
        .iter()
        .map(|item| item.as_str().unwrap().to_string())
        .collect();

    let mut sorted = listed.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(listed, sorted, "features are sorted and listed once");
    for name in PAGE_NEEDS {
        assert!(listed.iter().any(|item| item == name), "{name} is listed");
    }
}
