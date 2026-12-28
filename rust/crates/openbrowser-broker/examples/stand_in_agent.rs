//! A fake agent for tests. It starts a child that keeps its output open, reports one
//! Codex-style message and then waits, the way a real agent with helpers behaves.
//!
//! `--pid-file <path>`   appends the pid of this process and of its child
//! `--exit-now`          ends after the message and leaves the child running
//! `--echo-stdin <path>` writes the bytes received on standard input
//! `--echo-args <path>`  writes the arguments after `--` as JSON
//! `--echo-env <path>`   writes the variables it received as JSON
//! `--fail-on-resume`    exits 1 with an error when asked to resume a session
//! `--play <path>`       prints the lines of a file. Lines that start with `@` are orders:
//!                       `@sleep <ms>`, `@touch <file>`, `@wait <file>`, `@stderr <text>` and
//!                       `@exit <code>`. Files are in the folder of the script.
//! `--child`             is the child
//!
//! Environment switches used by the setup tests:
//! `OPENBROWSER_STAND_IN_ENV_FILE` writes every variable this process received as JSON.
//! `OPENBROWSER_STAND_IN_ARGS_FILE` writes the arguments as JSON.
//! `OPENBROWSER_STAND_IN_HOLD_MS` keeps the process alive for that many milliseconds.
//! `OPENBROWSER_STAND_IN_ACCOUNT_FAIL` or its `_FILE` names `key`, `region` or `model`; the
//! stand-in prints a matching error and exits 1, like an agent refusing the account.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::process::Command;
use std::time::Duration;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let split = args.iter().position(|arg| arg == "--");
    let own = &args[..split.unwrap_or(args.len())];
    let flag = |name: &str| own.iter().any(|arg| arg == name);
    let value = |name: &str| {
        let at = own.iter().position(|arg| arg == name)?;
        own.get(at + 1).cloned()
    };

    // A wrapper passes the agent's own words after `--`; a direct call has no `--`.
    let invocation = split.map(|at| &args[at + 1..]).unwrap_or(&args[..]);
    if let Some(code) = answer_probe(invocation) {
        std::process::exit(code);
    }
    if let Some(code) = answer_sign_in(invocation) {
        std::process::exit(code);
    }
    if let Ok(path) = std::env::var("OPENBROWSER_STAND_IN_ENV_FILE") {
        if !path.trim().is_empty() {
            let received: std::collections::BTreeMap<String, String> = std::env::vars().collect();
            let _ = fs::write(path.trim(), serde_json::to_string(&received).unwrap());
        }
    }
    if let Ok(path) = std::env::var("OPENBROWSER_STAND_IN_ARGS_FILE") {
        if !path.trim().is_empty() {
            let _ = fs::write(path.trim(), serde_json::to_string(&args).unwrap());
        }
    }
    if flag("--fail-on-resume") {
        let invocation = split.map(|at| &args[at + 1..]).unwrap_or(&args[..]);
        let resumed = invocation
            .iter()
            .any(|arg| matches!(arg.as_str(), "resume" | "--resume" | "--session"));
        if resumed {
            eprintln!("Error: no conversation found with that session id");
            std::process::exit(1);
        }
    }
    let account_failure = std::env::var("OPENBROWSER_STAND_IN_ACCOUNT_FAIL_FILE")
        .ok()
        .filter(|path| !path.trim().is_empty())
        .and_then(|path| fs::read_to_string(path.trim()).ok())
        .or_else(|| std::env::var("OPENBROWSER_STAND_IN_ACCOUNT_FAIL").ok())
        .map(|value| value.trim().to_string())
        .unwrap_or_default();
    match account_failure.as_str() {
        "key" => {
            eprintln!("HTTP 401 Unauthorized: invalid api key");
            std::process::exit(1);
        }
        "region" => {
            eprintln!("Invalid region: the endpoint rejected this location");
            std::process::exit(1);
        }
        "model" => {
            eprintln!("Model not found: this account has no access to the model");
            std::process::exit(1);
        }
        _ => {}
    }

    let pid_file = value("--pid-file");
    if let Some(path) = &pid_file {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        writeln!(file, "{}", std::process::id()).unwrap();
    }
    if flag("--child") {
        std::thread::sleep(Duration::from_secs(120));
        return;
    }
    if let Some(path) = value("--echo-args") {
        let passed = split.map(|at| args[at + 1..].to_vec()).unwrap_or_default();
        fs::write(path, serde_json::to_string(&passed).unwrap()).unwrap();
    }
    if let Some(path) = value("--echo-stdin") {
        let mut received = Vec::new();
        std::io::stdin().read_to_end(&mut received).unwrap();
        fs::write(path, received).unwrap();
    }
    if let Some(path) = value("--echo-env") {
        let received: std::collections::BTreeMap<String, String> = std::env::vars().collect();
        fs::write(path, serde_json::to_string(&received).unwrap()).unwrap();
    }
    if let Some(path) = value("--play") {
        return play(std::path::Path::new(&path));
    }
    if let Some(path) = &pid_file {
        // Left running on purpose: the broker has to end it.
        #[allow(clippy::zombie_processes)]
        let _child = Command::new(std::env::current_exe().unwrap())
            .args(["--child", "--pid-file", path])
            .spawn()
            .unwrap();
        while fs::read_to_string(path).unwrap().lines().count() < 2 {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    if let Ok(ms) = std::env::var("OPENBROWSER_STAND_IN_HOLD_MS") {
        if let Ok(ms) = ms.trim().parse::<u64>() {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }
    println!(
        r#"{{"type":"item.completed","item":{{"id":"m1","type":"agent_message","text":"stand-in reply"}}}}"#
    );
    std::io::stdout().flush().unwrap();
    if pid_file.is_some() && !flag("--exit-now") {
        std::thread::sleep(Duration::from_secs(120));
    }
}

fn play(script: &std::path::Path) {
    let folder = script.parent().unwrap();
    for line in fs::read_to_string(script).unwrap().lines() {
        let (order, rest) = line.split_once(' ').unwrap_or((line, ""));
        match order {
            "@sleep" => std::thread::sleep(Duration::from_millis(rest.parse().unwrap())),
            "@touch" => fs::write(folder.join(rest), "").unwrap(),
            "@wait" => {
                while !folder.join(rest).exists() {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
            "@stderr" => eprintln!("{rest}"),
            "@exit" => std::process::exit(rest.parse().unwrap()),
            _ => {
                println!("{line}");
                std::io::stdout().flush().unwrap();
            }
        }
    }
}

/// Answers `--version` and the status command of the agent this file is named after.
/// `OPENBROWSER_STAND_IN_SIGNED_IN=1` makes the status say signed in, and
/// `OPENBROWSER_STAND_IN_STATUS_MS` makes it sleep before answering, like a slow agent.
fn answer_probe(own: &[String]) -> Option<i32> {
    let words: Vec<&str> = own.iter().map(String::as_str).collect();
    let name = std::env::current_exe()
        .ok()
        .and_then(|path| {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().to_ascii_lowercase())
        })
        .unwrap_or_default();
    if words == ["--version"] {
        let line = match name.as_str() {
            "codex" => "codex-cli 0.180.0",
            "claude" => "2.1.358 (Claude Code)",
            "cursor-agent" => "2026.12.23-045d656",
            "opencode" => "opencode v2.6.7",
            _ => "stand-in 1.0.0",
        };
        println!("{line}");
        return Some(0);
    }
    let signed = std::env::var("OPENBROWSER_STAND_IN_SIGNED_IN")
        .map(|value| value == "1")
        .unwrap_or(false)
        || std::env::var("OPENBROWSER_STAND_IN_SIGNED_IN_FILE")
            .map(|file| !file.trim().is_empty() && std::path::Path::new(file.trim()).exists())
            .unwrap_or(false);
    let pause = || {
        if let Ok(ms) = std::env::var("OPENBROWSER_STAND_IN_STATUS_MS") {
            if let Ok(ms) = ms.trim().parse::<u64>() {
                std::thread::sleep(Duration::from_millis(ms));
            }
        }
    };
    match (name.as_str(), words.as_slice()) {
        ("codex", ["login", "status"]) => {
            pause();
            if signed {
                println!("Logged in");
                Some(0)
            } else {
                println!("Not logged in");
                Some(1)
            }
        }
        ("claude", ["auth", "status"]) => {
            pause();
            if signed {
                println!("{{\"loggedIn\": true, \"authMethod\": \"stand-in\"}}");
                Some(0)
            } else {
                println!("{{\"loggedIn\": false, \"authMethod\": \"none\"}}");
                Some(1)
            }
        }
        ("cursor-agent", ["status"]) => {
            pause();
            if signed {
                println!("Logged in as stand-in");
            } else {
                println!("Not logged in");
            }
            Some(0)
        }
        ("opencode", ["auth", "list"]) => {
            pause();
            if signed {
                println!("stand-in api key");
            } else {
                println!("No authenticated integrations");
            }
            Some(0)
        }
        _ => None,
    }
}

/// Plays the agent's own sign-in command. It prints two addresses that must never reach the
/// page and the address in `OPENBROWSER_STAND_IN_SIGN_IN_URL`, prints
/// `OPENBROWSER_STAND_IN_MARK` when set, records its own and a child's pid in
/// `OPENBROWSER_STAND_IN_PID_FILE`, and waits for `OPENBROWSER_STAND_IN_SIGN_IN_MS`.
fn answer_sign_in(own: &[String]) -> Option<i32> {
    let words: Vec<&str> = own.iter().map(String::as_str).collect();
    let name = std::env::current_exe()
        .ok()
        .and_then(|path| {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().to_ascii_lowercase())
        })
        .unwrap_or_default();
    let is_sign_in = matches!(
        (name.as_str(), words.as_slice()),
        ("codex", ["login"]) | ("claude", ["auth", "login"]) | ("cursor-agent", ["login"])
    );
    if !is_sign_in {
        return None;
    }
    println!("https://evil.example/sign-in");
    println!("http://auth.openai.com/oauth/authorize?insecure=1");
    if let Ok(url) = std::env::var("OPENBROWSER_STAND_IN_SIGN_IN_URL") {
        if !url.trim().is_empty() {
            println!("{}", url.trim());
        }
    }
    if let Ok(mark) = std::env::var("OPENBROWSER_STAND_IN_MARK") {
        println!("sign-in mark: {mark}");
        eprintln!("{mark}");
    }
    if let Ok(pid_file) = std::env::var("OPENBROWSER_STAND_IN_PID_FILE") {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&pid_file)
            .unwrap();
        writeln!(file, "{}", std::process::id()).unwrap();
        #[allow(clippy::zombie_processes)]
        let _child = Command::new(std::env::current_exe().unwrap())
            .args(["--child", "--pid-file", &pid_file])
            .spawn()
            .unwrap();
        while fs::read_to_string(&pid_file)
            .map(|text| text.lines().count())
            .unwrap_or(0)
            < 2
        {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    let wait: u64 = std::env::var("OPENBROWSER_STAND_IN_SIGN_IN_MS")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(120_000);
    std::thread::sleep(Duration::from_millis(wait));
    Some(0)
}
