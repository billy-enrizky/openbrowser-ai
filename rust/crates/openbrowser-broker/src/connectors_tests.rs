use super::*;
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Mutex;
use tempfile::TempDir;

const KEY: &str = "demo-key-not-real-13579";

#[derive(Default)]
struct MemoryStore {
    values: Mutex<BTreeMap<String, String>>,
    refuse: bool,
}

impl SecretStore for MemoryStore {
    fn set(&self, account: &str, value: &str) -> Result<(), String> {
        if self.refuse {
            return Err("locked".into());
        }
        self.values
            .lock()
            .unwrap()
            .insert(account.into(), value.into());
        Ok(())
    }
    fn get(&self, account: &str) -> Result<Option<String>, String> {
        Ok(self.values.lock().unwrap().get(account).cloned())
    }
    fn delete(&self, account: &str) -> Result<bool, String> {
        Ok(self.values.lock().unwrap().remove(account).is_some())
    }
}

fn open(dir: &TempDir, secrets: &MemoryStore) -> (ConnectorStore, RepairReport) {
    ConnectorStore::open(
        dir.path().join("connectors.json"),
        secrets,
        &mut Redactor::new(),
    )
    .unwrap()
}

fn answer_once(status_line: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let _ = stream.read(&mut [0u8; 4096]);
        let _ = write!(
            stream,
            "HTTP/1.1 {status_line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
    });
    address
}

#[test]
fn refused_key_is_dropped_from_the_old_file_and_reported() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("connectors.json");
    fs::write(
        &file,
        json!({"linear": {"connector_id": "linear", "api_key": KEY}}).to_string(),
    )
    .unwrap();
    let secrets = MemoryStore {
        refuse: true,
        ..Default::default()
    };
    let (store, report) = open(&dir, &secrets);
    assert_eq!(report.dropped, ["linear"]);
    assert!(report.moved.is_empty());
    assert!(!fs::read_to_string(&file).unwrap().contains(KEY));
    let linear = &store.list(&secrets)[1];
    assert_eq!(linear["id"], "linear");
    assert_eq!(linear["configured"], false);
}

#[test]
fn key_of_an_unknown_connector_does_not_stay_in_the_file() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("connectors.json");
    fs::write(&file, json!({"other": {"api_key": KEY}}).to_string()).unwrap();
    let (_, report) = open(&dir, &MemoryStore::default());
    assert_eq!(report.dropped, ["other"]);
    assert!(!fs::read_to_string(&file).unwrap().contains(KEY));
}

#[test]
fn refused_key_reports_a_clear_error_and_leaves_no_entry() {
    let dir = TempDir::new().unwrap();
    let secrets = MemoryStore {
        refuse: true,
        ..Default::default()
    };
    let (mut store, _) = open(&dir, &secrets);
    let error = store
        .save_api_key("linear", KEY, false, &secrets, &mut Redactor::new())
        .unwrap_err();
    assert_eq!(error, "Your key could not be saved.");
    assert_eq!(store.list(&secrets)[1]["configured"], false);
}

#[test]
fn saved_keys_are_hidden_from_logs_after_a_restart() {
    let dir = TempDir::new().unwrap();
    let secrets = MemoryStore::default();
    secrets.set(&account("linear"), KEY).unwrap();
    let mut redactor = Redactor::new();
    ConnectorStore::open(dir.path().join("connectors.json"), &secrets, &mut redactor).unwrap();
    assert!(!redactor
        .redact_text(&format!("request with {KEY}"))
        .contains(KEY));
}

#[test]
fn newer_file_format_is_refused() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("connectors.json"),
        json!({"schema_version": 999, "data": {}}).to_string(),
    )
    .unwrap();
    let error = ConnectorStore::open(
        dir.path().join("connectors.json"),
        &MemoryStore::default(),
        &mut Redactor::new(),
    )
    .err()
    .unwrap();
    assert!(error.contains("unsupported state schema"), "{error}");
}

#[test]
fn delivery_checks_a_saved_address_again() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("connectors.json"),
        json!({"webhooks": {"url": "https://example.com/hook", "verified": true}}).to_string(),
    )
    .unwrap();
    let secrets = MemoryStore::default();
    let (store, _) = open(&dir, &secrets);
    let error = store.webhook_delivery(&secrets).err().unwrap();
    assert!(error.starts_with("permission_denied:"), "{error}");
}

#[test]
fn loopback_webhook_addresses_are_accepted() {
    for url in [
        "http://127.0.0.1:8765/hook",
        "http://localhost:8765/hook",
        "http://[::1]:8765/hook",
        "https://localhost/hook",
    ] {
        assert!(validate_webhook_url(url).is_ok(), "{url}");
    }
}

#[tokio::test]
async fn github_token_is_checked_before_it_is_saved() {
    let dir = TempDir::new().unwrap();
    let (store, _) = open(&dir, &MemoryStore::default());
    let store = store.with_github_api(&answer_once("200 OK"));
    assert!(matches!(
        check_key("github", KEY, &store.github_api()).await,
        Ok(KeyCheck::Verified)
    ));
    let rejected = check_key("github", KEY, &answer_once("401 Unauthorized"))
        .await
        .err()
        .unwrap();
    assert_eq!(rejected, "permission_denied: GitHub rejected the token");
    assert!(matches!(
        check_key("github", KEY, &answer_once("500 Oops")).await,
        Ok(KeyCheck::TryAgain(reason)) if reason == "GitHub returned 500"
    ));
}

#[tokio::test]
async fn silent_webhook_reports_no_response() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/hook", listener.local_addr().unwrap());
    drop(listener);
    let error = deliver(WebhookDelivery {
        url: validate_webhook_url(&url).unwrap(),
        token: None,
    })
    .await
    .unwrap_err();
    assert_eq!(error, "The webhook did not respond.");
}
