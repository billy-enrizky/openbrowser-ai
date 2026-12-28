//! A fake agent for tests. It starts a child that keeps its output open, reports one
//! Codex-style message and then waits, the way a real agent with helpers behaves.
//!
//! `--pid-file <path>`   appends the pid of this process and of its child
//! `--exit-now`          ends after the message and leaves the child running
//! `--echo-stdin <path>` writes the bytes received on standard input
//! `--echo-args <path>`  writes the arguments after `--` as JSON
//! `--echo-env <path>`   writes the variables it received as JSON
//! `--play <path>`       prints the lines of a file. Lines that start with `@` are orders:
//!                       `@sleep <ms>`, `@touch <file>`, `@wait <file>`, `@stderr <text>` and
//!                       `@exit <code>`. Files are in the folder of the script.
//! `--child`             is the child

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
