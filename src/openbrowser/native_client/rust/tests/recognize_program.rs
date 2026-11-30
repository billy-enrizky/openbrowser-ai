use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_openbrowser-ai"))
}

fn program(origin: &str, storage: &str) -> String {
    format!(
        r#"
import asyncio
import json as _json

async def wait_js(expression, timeout=15.0, interval=0.025):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await evaluate(expression):
            return True
        await asyncio.sleep(interval)
    raise RuntimeError('timeout waiting for: ' + expression)

await navigate('{origin}/login')
await fill_selector('#username', 'bench-user')
await click_selector('#login-submit')
await wait_js("document.getElementById('secret')", timeout=5)
await browser.export_storage_state('{storage}')
print(_json.dumps({{"secret": await evaluate("document.getElementById('secret').textContent")}}))
"#
    )
}

fn recognize(source: &str) -> Value {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let serial = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "recognize-program-{}-{serial}.py",
        std::process::id()
    ));
    std::fs::write(&path, source).expect("write program");
    let output = Command::new(binary())
        .arg("__recognize-program")
        .arg(&path)
        .output()
        .expect("run recognize");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find(|line| line.trim_start().starts_with('{'))
        .expect("json line");
    serde_json::from_str(line).expect("parse json")
}

#[test]
fn recognizes_and_reports_versioned_fields() {
    let value = recognize(&program(
        "http://127.0.0.1:50001",
        "/tmp/run1/storage_state.json",
    ));
    assert_eq!(value["ok"], Value::Bool(true));
    assert_eq!(value["native"], Value::Bool(true));
    assert_eq!(value["schema"], "openbrowser-native-recognition-v1");
    assert_eq!(value["recognizer_version"], "native-program-v2");
    assert!(value["program_sha256"].as_str().unwrap().len() == 64);
    assert!(value["program_template_sha256"].as_str().unwrap().len() == 64);
    assert!(value["binary_sha256"].as_str().unwrap().len() == 64);
    let reachable = value["reachable"].as_array().expect("reachable");
    assert!(reachable.iter().any(|item| item == "wait_js"));
}

#[test]
fn template_hash_ignores_fixture_origin_and_run_path() {
    let first = recognize(&program(
        "http://127.0.0.1:50001",
        "/tmp/run1/storage_state.json",
    ));
    let second = recognize(&program(
        "http://127.0.0.1:60002",
        "/tmp/run2/storage_state.json",
    ));
    assert_ne!(first["program_sha256"], second["program_sha256"]);
    assert_eq!(
        first["program_template_sha256"],
        second["program_template_sha256"]
    );
}

#[test]
fn rejects_outside_the_subset() {
    let value = recognize(
        r#"
import asyncio
import json as _json

await navigate('http://127.0.0.1:50001/login', mystery=True)
print(_json.dumps({}))
"#,
    );
    assert_eq!(value["ok"], Value::Bool(false));
    assert_eq!(value["native"], Value::Bool(false));
    assert!(value["reason"]
        .as_str()
        .unwrap()
        .contains("unexpected keyword"));
}
