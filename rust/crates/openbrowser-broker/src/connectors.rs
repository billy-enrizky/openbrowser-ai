//! Connector catalog, keys and webhook delivery.
//!
//! `connectors.json` holds only addresses and verification state. Keys live in the
//! secret store. Earlier builds wrote keys into the file, so opening it moves them out.

use crate::secrets::SecretStore;
use crate::store::{now_ms, read_versioned, write_versioned};
use openbrowser_broker_core::redaction::Redactor;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use url::Url;

const CATALOG: [(&str, &str, &str); 9] = [
    ("slack", "Slack", "api_key"),
    ("linear", "Linear", "api_key"),
    ("github", "GitHub", "api_key"),
    ("gmail", "Gmail", "oauth"),
    ("calendar", "Google Calendar", "oauth"),
    ("sentry", "Sentry", "api_key"),
    ("vercel", "Vercel", "api_key"),
    ("notion", "Notion", "api_key"),
    ("webhooks", "Webhooks", "webhook"),
];
const WEBHOOKS: &str = "webhooks";
const GITHUB_API: &str = "https://api.github.com";
const KEY_FIELDS: [&str; 3] = ["api_key", "secret", "token"];
const KEY_NOT_SAVED: &str = "Your key could not be saved.";
const NO_RESPONSE: &str = "The webhook did not respond.";

fn account(id: &str) -> String {
    format!("connector:{id}:credential")
}

fn is_known(id: &str) -> bool {
    CATALOG.iter().any(|(known, _, _)| *known == id)
}

/// Ids whose keys were moved to the secret store, and ids whose keys had to be dropped.
#[derive(Debug, Default, PartialEq)]
pub struct RepairReport {
    pub moved: Vec<String>,
    pub dropped: Vec<String>,
}

pub enum ConfigureRequest {
    Webhook { url: Url, secret: Option<String> },
    Key { id: String, key: String },
}

/// Everything one test delivery needs, copied out so no lock is held during the request.
pub struct WebhookDelivery {
    url: Url,
    token: Option<String>,
}

pub enum KeyCheck {
    Verified,
    NotChecked,
    TryAgain(String),
}

pub struct ConnectorStore {
    path: PathBuf,
    config: Map<String, Value>,
    github_api: String,
}

impl ConnectorStore {
    pub fn open(
        path: PathBuf,
        secrets: &dyn SecretStore,
        redactor: &mut Redactor,
    ) -> Result<(Self, RepairReport), String> {
        set_aside_if_damaged(&path)?;
        let (_, data) = read_versioned(&path)?;
        let mut store = Self {
            path,
            config: data
                .and_then(|value| value.as_object().cloned())
                .unwrap_or_default(),
            github_api: GITHUB_API.to_string(),
        };
        let report = store.move_keys_out(secrets)?;
        for (id, _, _) in CATALOG {
            if let Ok(Some(key)) = secrets.get(&account(id)) {
                redactor.add_secret(&key);
            }
        }
        Ok((store, report))
    }

    #[cfg(test)]
    fn with_github_api(mut self, base: &str) -> Self {
        self.github_api = base.to_string();
        self
    }

    pub fn github_api(&self) -> String {
        self.github_api.clone()
    }

    /// Saves each key before rewriting the file, so an interruption never loses a key and
    /// the next start finishes the job.
    fn move_keys_out(&mut self, secrets: &dyn SecretStore) -> Result<RepairReport, String> {
        let mut report = RepairReport::default();
        let mut clean = Map::new();
        let mut changed = false;
        for (id, value) in &self.config {
            let Some(entry) = value.as_object() else {
                changed = true;
                continue;
            };
            let key = KEY_FIELDS
                .iter()
                .find_map(|field| entry.get(*field).and_then(Value::as_str))
                .filter(|key| !key.is_empty());
            if let Some(key) = key {
                if is_known(id) && secrets.set(&account(id), key).is_ok() {
                    report.moved.push(id.clone());
                } else {
                    report.dropped.push(id.clone());
                }
            }
            let mut kept = entry.clone();
            for field in KEY_FIELDS.iter().chain(&["connector_id"]) {
                changed |= kept.remove(*field).is_some();
            }
            if let Some(url) = kept.remove("webhook_url") {
                kept.insert("url".into(), url);
                changed = true;
            }
            if is_known(id) && !kept.is_empty() {
                clean.insert(id.clone(), Value::Object(kept));
            } else {
                changed = true;
            }
        }
        if changed {
            self.config = clean;
            self.save()?;
        }
        Ok(report)
    }

    fn save(&self) -> Result<(), String> {
        write_versioned(&self.path, &Value::Object(self.config.clone()))
    }

    pub fn list(&self, secrets: &dyn SecretStore) -> Vec<Value> {
        CATALOG
            .iter()
            .map(|(id, name, auth)| {
                let config = self
                    .config
                    .get(*id)
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                json!({
                    "id": id,
                    "name": name,
                    "auth": auth,
                    "configured": !config.is_empty() || secrets.has(&account(id)),
                    "verified": config.get("verified").and_then(Value::as_bool).unwrap_or(false),
                    "config": config,
                })
            })
            .collect()
    }

    pub fn save_webhook(
        &mut self,
        url: &Url,
        secret: Option<&str>,
        secrets: &dyn SecretStore,
        redactor: &mut Redactor,
    ) -> Result<Value, String> {
        if let Some(secret) = secret {
            save_key(WEBHOOKS, secret, secrets, redactor)?;
        }
        self.config.insert(
            WEBHOOKS.into(),
            json!({"url": url.as_str(), "verified": false, "updated_at_ms": now_ms()}),
        );
        self.save()?;
        Ok(json!({"connector_id": WEBHOOKS, "configured": true, "verified": false}))
    }

    pub fn save_api_key(
        &mut self,
        id: &str,
        key: &str,
        verified: bool,
        secrets: &dyn SecretStore,
        redactor: &mut Redactor,
    ) -> Result<Value, String> {
        save_key(id, key, secrets, redactor)?;
        self.config.insert(
            id.into(),
            json!({"verified": verified, "updated_at_ms": now_ms()}),
        );
        self.save()?;
        Ok(json!({"connector_id": id, "configured": true, "verified": verified}))
    }

    pub fn clear(&mut self, id: &str, secrets: &dyn SecretStore) -> Result<Value, String> {
        if !is_known(id) {
            return Err("unknown connector".into());
        }
        secrets.delete(&account(id))?;
        self.config.remove(id);
        self.save()?;
        Ok(json!({"connector_id": id, "configured": false}))
    }

    pub fn webhook_delivery(&self, secrets: &dyn SecretStore) -> Result<WebhookDelivery, String> {
        let url = self
            .config
            .get(WEBHOOKS)
            .and_then(|entry| entry.get("url"))
            .and_then(Value::as_str)
            .ok_or_else(|| "webhook is not configured".to_string())?;
        Ok(WebhookDelivery {
            url: validate_webhook_url(url)?,
            token: secrets.get(&account(WEBHOOKS))?,
        })
    }
}

fn save_key(
    id: &str,
    key: &str,
    secrets: &dyn SecretStore,
    redactor: &mut Redactor,
) -> Result<(), String> {
    redactor.add_secret(key);
    secrets
        .set(&account(id), key)
        .map_err(|_| KEY_NOT_SAVED.to_string())
}

/// Keeps an unreadable file for inspection and lets the broker start without it.
fn set_aside_if_damaged(path: &Path) -> Result<(), String> {
    let Ok(text) = fs::read_to_string(path) else {
        return Ok(());
    };
    if serde_json::from_str::<Value>(&text).is_ok() {
        return Ok(());
    }
    let mut damaged = path.as_os_str().to_owned();
    damaged.push(".damaged");
    fs::rename(path, PathBuf::from(damaged)).map_err(|e| format!("set aside damaged file: {e}"))
}

pub fn parse_configure(payload: &Value) -> Result<ConfigureRequest, String> {
    let text = |field: &str| payload.get(field).and_then(Value::as_str).unwrap_or("");
    let id = text("connector_id");
    if !is_known(id) {
        return Err("unknown connector".into());
    }
    if id == WEBHOOKS {
        return Ok(ConfigureRequest::Webhook {
            url: validate_webhook_url(text("webhook_url"))?,
            secret: Some(text("secret").to_string()).filter(|secret| !secret.is_empty()),
        });
    }
    let key = text("api_key").trim();
    if key.is_empty() {
        return Err("API key is required".into());
    }
    Ok(ConfigureRequest::Key {
        id: id.to_string(),
        key: key.to_string(),
    })
}

pub fn validate_webhook_url(raw: &str) -> Result<Url, String> {
    let url = Url::parse(raw)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
        .ok_or_else(|| "webhook URL must be absolute HTTP or HTTPS".to_string())?;
    let loopback = matches!(
        url.host_str(),
        Some("127.0.0.1") | Some("localhost") | Some("[::1]")
    );
    if loopback {
        return Ok(url);
    }
    if url.scheme() == "http" {
        return Err("plain HTTP webhooks are allowed only for loopback".into());
    }
    Err("permission_denied: remote webhooks are disabled until a DNS-pinning transport is available".into())
}

/// Checks a GitHub token with GitHub. Other services have no check yet.
pub async fn check_key(id: &str, key: &str, github_api: &str) -> Result<KeyCheck, String> {
    if id != "github" {
        return Ok(KeyCheck::NotChecked);
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .user_agent("openbrowser-broker")
        .build()
        .map_err(|e| e.to_string())?;
    let response = client
        .get(format!("{github_api}/user"))
        .bearer_auth(key)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await;
    Ok(match response.map(|reply| reply.status().as_u16()) {
        Ok(200) => KeyCheck::Verified,
        Ok(401 | 403) => return Err("permission_denied: GitHub rejected the token".into()),
        Ok(status) => KeyCheck::TryAgain(format!("GitHub returned {status}")),
        Err(_) => KeyCheck::TryAgain("GitHub validation unavailable".into()),
    })
}

/// The reply for a key that was not saved because its service could not check it.
pub fn try_again_reply(id: &str, reason: &str) -> Value {
    json!({
        "connector_id": id,
        "configured": false,
        "verified": false,
        "retryable": true,
        "error": reason,
    })
}

pub async fn deliver(delivery: WebhookDelivery) -> Result<Value, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .build()
        .map_err(|e| e.to_string())?;
    let mut request = client
        .post(delivery.url)
        .json(&json!({"type": "openbrowser.connector.test", "ts": now_ms()}));
    if let Some(token) = delivery.token {
        request = request.header("X-OpenBrowser-Token", token);
    }
    let status = request
        .send()
        .await
        .map_err(|_| NO_RESPONSE.to_string())?
        .status();
    Ok(json!({"delivered": status.is_success(), "status": status.as_u16()}))
}

#[cfg(test)]
#[path = "connectors_tests.rs"]
mod tests;
