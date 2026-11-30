//! Development harness for the native action engine.
//!
//! Usage: openbrowser-native-actions --spec <spec.json> --code <program.py|@path>
//!        openbrowser-native-actions --spec <spec.json> --ir <actions.json>

use std::path::PathBuf;

use openbrowser_native_client::actions::{attach_receipt, Action, Browser, LaunchSpec};
use openbrowser_native_client::recognize::recognize;

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("native action error: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut spec_path: Option<PathBuf> = None;
    let mut code: Option<String> = None;
    let mut ir: Option<PathBuf> = None;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--spec" => {
                index += 1;
                spec_path = args.get(index).map(PathBuf::from);
            }
            "--code" => {
                index += 1;
                let raw = args
                    .get(index)
                    .ok_or_else(|| "--code needs a value".to_string())?;
                let text = match raw.strip_prefix('@') {
                    Some(path) => std::fs::read_to_string(path)
                        .map_err(|error| format!("read code: {error}"))?,
                    None => raw.clone(),
                };
                code = Some(text);
            }
            "--ir" => {
                index += 1;
                ir = args.get(index).map(PathBuf::from);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        index += 1;
    }
    let spec_path = spec_path.ok_or_else(|| "--spec is required".to_string())?;
    let spec = LaunchSpec::load(&spec_path)?;
    let actions: Vec<Action> = match (code, ir) {
        (Some(code), None) => recognize(&code)?.actions,
        (None, Some(path)) => {
            let text =
                std::fs::read_to_string(&path).map_err(|error| format!("read ir: {error}"))?;
            serde_json::from_str(&text).map_err(|error| format!("parse ir: {error}"))?
        }
        _ => return Err("pass exactly one of --code or --ir".to_string()),
    };
    let mut browser = Browser::launch(&spec).await?;
    let result = browser.execute(&actions).await;
    browser.close().await;
    let result = result?;
    let result = attach_receipt(result, &actions, &spec.spec_sha256);
    println!("{}", result);
    Ok(())
}
