//! Keys and company accounts for the agents of the setup. A saved account is kept inside
//! OpenBrowser: the secret parts go to the secret store, the rest to accounts.json. The
//! person's own agent settings are never changed.

use crate::harnesses::HarnessInvocation;
use crate::platform;
use crate::setup::{accounts_for, agent_name, AccountKind, AGENTS};
use crate::store::{ensure_private_dir, read_state, write_atomic_0600, write_versioned};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

pub const ACCOUNTS_FILE: &str = "accounts.json";
pub const CODEX_PROFILE_NAME: &str = "openbrowser";
pub const ACCOUNT_KEY_ENV: &str = "OPENBROWSER_ACCOUNT_KEY";
const KEY_FIELD: &str = "key";
const KEY_FILE_FIELD: &str = "key_file";
const RUNTIME_FOLDER: &str = "accounts/runtime";
const MAX_TEST_OUTPUT_BYTES: usize = 64 * 1024;
const MAX_MODEL_LIST_BYTES: usize = 2 * 1024 * 1024;
const MAX_MODELS: usize = 200;
const DEFAULT_TEST_LIMIT: Duration = Duration::from_secs(60);

pub const WRONG_KEY: &str = "The key was not accepted. Check it and try again.";
pub const WRONG_REGION: &str = "The region was not accepted. Check it and try again.";
pub const MISSING_MODEL: &str = "The model is not available. Check the model name and try again.";
pub const CHOOSE_MODEL: &str = "Choose a model name and try again.";
pub const LITELLM_UNREACHABLE: &str =
    "LiteLLM could not be reached. Check the server address and try again.";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Account {
    pub kind: AccountKind,
    #[serde(default)]
    pub fields: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// The non-secret account and the secret values that go to the secret store separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedAccount {
    pub stored: Account,
    pub complete: Account,
    pub secrets: BTreeMap<String, String>,
}

pub fn secret_account(agent_id: &str) -> String {
    format!("agent-account:{agent_id}")
}

pub fn load_accounts(data_dir: &Path) -> BTreeMap<String, Account> {
    read_state::<BTreeMap<String, Account>>(&data_dir.join(ACCOUNTS_FILE)).unwrap_or_default()
}

pub fn save_accounts(data_dir: &Path, accounts: &BTreeMap<String, Account>) -> Result<(), String> {
    let value = serde_json::to_value(accounts).map_err(|error| error.to_string())?;
    write_versioned(&data_dir.join(ACCOUNTS_FILE), &value)
}

pub fn serialize_secrets(prepared: &PreparedAccount) -> Result<String, String> {
    serde_json::to_string(&prepared.secrets).map_err(|error| error.to_string())
}

/// Reads the JSON object kept in the secret store and puts its values back on the account for
/// one run. The result is never written to accounts.json.
pub fn merge_secrets(stored: &Account, secret_json: &str) -> Result<Account, String> {
    let values: BTreeMap<String, String> = serde_json::from_str(secret_json)
        .map_err(|_| "the saved account could not be read".to_string())?;
    let mut account = stored.clone();
    for (key, value) in values {
        account.fields.insert(key, value);
    }
    Ok(account)
}

pub fn secret_values(prepared: &PreparedAccount) -> Vec<String> {
    let mut values: Vec<String> = prepared
        .secrets
        .values()
        .filter(|value| value.len() >= 4)
        .cloned()
        .collect();
    values.sort();
    values.dedup();
    values
}

fn take_field(raw: &BTreeMap<String, String>, names: &[&str]) -> Option<String> {
    for name in names {
        if let Some(value) = raw.get(*name) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn reject_multiline(value: &str, sentence: &str) -> Result<(), String> {
    if value.bytes().any(|byte| byte < 32 || byte == 127) {
        return Err(sentence.to_string());
    }
    Ok(())
}

fn valid_field_value(value: &str, sentence: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(sentence.to_string());
    }
    reject_multiline(trimmed, sentence)?;
    Ok(trimmed.to_string())
}

fn key_file_contents(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Choose a key file.".into());
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return Ok(raw.to_string());
    }
    let path = Path::new(trimmed);
    if path.is_file() {
        let text =
            fs::read_to_string(path).map_err(|_| "The key file could not be read.".to_string())?;
        if text.trim().is_empty() {
            return Err("The key file is empty.".into());
        }
        return Ok(text);
    }
    if trimmed.contains('\n') || !trimmed.contains(std::path::MAIN_SEPARATOR) {
        return Ok(raw.to_string());
    }
    Err("The key file could not be read.".into())
}

/// Turns the form fields into the stored account and the secret values. The same form fields
/// serve every agent; which account kinds an agent accepts is checked separately.
pub fn prepare_account(
    kind: AccountKind,
    raw: &BTreeMap<String, String>,
    raw_model: Option<&str>,
) -> Result<PreparedAccount, String> {
    let key = take_field(
        raw,
        &[KEY_FIELD, "api_key", "apiKey", "auth_token", "token"],
    )
    .map(|value| valid_field_value(&value, "Enter an API key."))
    .transpose()?;
    let region = take_field(raw, &["region", "aws_region", "location"])
        .map(|value| valid_field_value(&value, "Enter a region."))
        .transpose()?;
    let project = take_field(raw, &["project", "project_id", "gcp_project"])
        .map(|value| valid_field_value(&value, "Enter the Google Cloud project."))
        .transpose()?;
    let resource = take_field(raw, &["resource", "resource_name"])
        .map(|value| valid_field_value(&value, "Enter the resource name."))
        .transpose()?;
    let address = take_field(raw, &["address", "server", "base_url", "url"])
        .map(|value| valid_field_value(&value, "Enter the server address."))
        .transpose()?;
    let key_file = take_field(raw, &[KEY_FILE_FIELD, "credentials", "credential_file"])
        .map(|value| key_file_contents(&value))
        .transpose()?;
    let model = raw_model
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| take_field(raw, &["model", "model_name"]));

    let mut stored_fields = BTreeMap::new();
    let mut secrets = BTreeMap::new();
    match kind {
        AccountKind::ApiKey => {
            let key = key.ok_or_else(|| "Enter an API key.".to_string())?;
            reject_multiline(&key, "Enter an API key.")?;
            secrets.insert(KEY_FIELD.to_string(), key);
        }
        AccountKind::Bedrock => {
            let region = region.ok_or_else(|| "Enter the AWS region.".to_string())?;
            let key = key.ok_or_else(|| "Enter the Bedrock API key.".to_string())?;
            reject_multiline(&key, "Enter the Bedrock API key.")?;
            stored_fields.insert("region".into(), region);
            secrets.insert(KEY_FIELD.to_string(), key);
        }
        AccountKind::Vertex => {
            let project = project.ok_or_else(|| "Enter the Google Cloud project.".to_string())?;
            let region = region.ok_or_else(|| "Enter a region.".to_string())?;
            let key_file = key_file.ok_or_else(|| "Choose a key file.".to_string())?;
            stored_fields.insert("project".into(), project);
            stored_fields.insert("region".into(), region);
            secrets.insert(KEY_FILE_FIELD.to_string(), key_file);
        }
        AccountKind::Azure => {
            let resource = resource.ok_or_else(|| "Enter the resource name.".to_string())?;
            let key = key.ok_or_else(|| "Enter an API key.".to_string())?;
            reject_multiline(&key, "Enter an API key.")?;
            if model.is_none() {
                return Err(CHOOSE_MODEL.to_string());
            }
            stored_fields.insert("resource".into(), resource);
            secrets.insert(KEY_FIELD.to_string(), key);
        }
        AccountKind::Litellm => {
            let address = address.ok_or_else(|| "Enter the server address.".to_string())?;
            validate_address(&address)?;
            let key = key.ok_or_else(|| "Enter an API key.".to_string())?;
            reject_multiline(&key, "Enter an API key.")?;
            stored_fields.insert("address".into(), normalize_address(&address));
            secrets.insert(KEY_FIELD.to_string(), key);
        }
    }

    let stored = Account {
        kind,
        fields: stored_fields,
        model,
    };
    let mut complete = stored.clone();
    complete
        .fields
        .extend(stored_fields_from_secrets(&stored.kind, &secrets));
    Ok(PreparedAccount {
        stored,
        complete,
        secrets,
    })
}

fn stored_fields_from_secrets(
    _kind: &AccountKind,
    secrets: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    secrets.clone()
}

fn validate_address(address: &str) -> Result<(), String> {
    let parsed = url::Url::parse(address)
        .map_err(|_| "Enter a server address that starts with https:// or http://.".to_string())?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err("Enter a server address that starts with https:// or http://.".to_string());
    }
    Ok(())
}

fn normalize_address(address: &str) -> String {
    address.trim().trim_end_matches('/').to_string()
}

fn field<'a>(account: &'a Account, name: &str) -> &'a str {
    let names: &[&str] = match name {
        KEY_FIELD => &["key", "api_key", "apiKey", "auth_token", "token"],
        KEY_FILE_FIELD => &["key_file", "credentials", "credential_file"],
        "region" => &["region", "aws_region", "location"],
        "project" => &["project", "project_id", "gcp_project"],
        "resource" => &["resource", "resource_name"],
        "address" => &["address", "server", "base_url", "url"],
        "model" => &["model", "model_name"],
        _ => {
            return account
                .fields
                .get(name)
                .map(String::as_str)
                .unwrap_or("")
                .trim()
        }
    };
    for candidate in names {
        if let Some(value) = account.fields.get(*candidate) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
    }
    ""
}

fn key(account: &Account) -> &str {
    field(account, KEY_FIELD)
}

pub fn model_of(account: &Account) -> Option<String> {
    account
        .model
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| {
            account
                .fields
                .get("model")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        })
}

fn vertex_key_path<'a>(account: &'a Account, key_file: Option<&'a Path>) -> Option<String> {
    key_file
        .map(|path| path.to_string_lossy().into_owned())
        .or_else(|| {
            account
                .fields
                .get("credential_file")
                .filter(|value| !value.trim().is_empty())
                .cloned()
        })
        .or_else(|| {
            account
                .fields
                .get(KEY_FILE_FIELD)
                .filter(|value| !value.trim().is_empty() && !value.contains('\n'))
                .cloned()
        })
}

/// Which keys a saved account owns for an agent. They are removed from the shell variables
/// before the account is applied, so a saved account always wins.
pub fn cleared(agent_id: &str) -> &'static [&'static str] {
    match agent_id {
        "codex" => &[
            "CODEX_API_KEY",
            ACCOUNT_KEY_ENV,
            "AWS_REGION",
            "AWS_BEARER_TOKEN_BEDROCK",
            "GOOGLE_APPLICATION_CREDENTIALS",
        ],
        "claude-code" => &[
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_MODEL",
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_USE_VERTEX",
            "CLAUDE_CODE_USE_FOUNDRY",
            "CLOUD_ML_REGION",
            "ANTHROPIC_VERTEX_PROJECT_ID",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "ANTHROPIC_FOUNDRY_RESOURCE",
            "ANTHROPIC_FOUNDRY_API_KEY",
            "AWS_REGION",
            "AWS_BEARER_TOKEN_BEDROCK",
            ACCOUNT_KEY_ENV,
        ],
        "opencode" => &[
            "OPENCODE_CONFIG_CONTENT",
            ACCOUNT_KEY_ENV,
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENROUTER_API_KEY",
            "AWS_REGION",
            "AWS_BEARER_TOKEN_BEDROCK",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "AZURE_OPENAI_API_KEY",
            "AZURE_RESOURCE_NAME",
            "LITELLM_API_KEY",
            "LITELLM_BASE_URL",
        ],
        "cursor" => &["CURSOR_API_KEY", ACCOUNT_KEY_ENV],
        _ => &[],
    }
}

fn api_key_maker(value: &str) -> (&'static str, &'static str) {
    if value.starts_with("sk-ant-") {
        ("anthropic", "Anthropic")
    } else if value.starts_with("sk-or-") {
        ("openrouter", "OpenRouter")
    } else if value.starts_with("AIza") {
        ("google", "Google")
    } else {
        ("openai", "OpenAI")
    }
}

fn opencode_provider_id(account: &Account) -> String {
    match account.kind {
        AccountKind::ApiKey => api_key_maker(key(account)).0.to_string(),
        AccountKind::Bedrock => "amazon-bedrock".into(),
        AccountKind::Vertex => "google-vertex".into(),
        AccountKind::Azure | AccountKind::Litellm => "openbrowser".into(),
    }
}

fn opencode_model(account: &Account) -> Option<String> {
    let model = model_of(account)?;
    Some(format!("{}/{}", opencode_provider_id(account), model))
}

pub fn opencode_config(account: &Account) -> Value {
    let model = model_of(account);
    let mut providers = serde_json::Map::new();
    let provider_id = opencode_provider_id(account);
    let mut provider = serde_json::Map::new();
    let models = |provider: &mut serde_json::Map<String, Value>| {
        if let Some(model) = &model {
            let mut entry = serde_json::Map::new();
            entry.insert("modelID".into(), json!(model));
            entry.insert("name".into(), json!(model));
            let mut map = serde_json::Map::new();
            map.insert(model.clone(), Value::Object(entry));
            provider.insert("models".into(), Value::Object(map));
        }
    };
    match account.kind {
        AccountKind::ApiKey => {
            let (_, name) = api_key_maker(key(account));
            provider.insert("name".into(), json!(format!("{name} API key")));
            provider.insert("env".into(), json!([ACCOUNT_KEY_ENV]));
            provider.insert(
                "settings".into(),
                json!({"apiKey": format!("{{env:{ACCOUNT_KEY_ENV}}}")}),
            );
            models(&mut provider);
        }
        AccountKind::Bedrock => {
            provider.insert("name".into(), json!("Amazon Bedrock"));
            provider.insert("env".into(), json!(["AWS_BEARER_TOKEN_BEDROCK"]));
            provider.insert(
                "settings".into(),
                json!({"region": field(account, "region")}),
            );
            models(&mut provider);
        }
        AccountKind::Vertex => {
            provider.insert("name".into(), json!("Google Vertex AI"));
            provider.insert("env".into(), json!(["GOOGLE_APPLICATION_CREDENTIALS"]));
            provider.insert(
                "settings".into(),
                json!({
                    "project": field(account, "project"),
                    "location": field(account, "region"),
                }),
            );
            models(&mut provider);
        }
        AccountKind::Azure => {
            provider.insert("name".into(), json!("Microsoft Azure"));
            provider.insert("env".into(), json!([ACCOUNT_KEY_ENV]));
            provider.insert(
                "package".into(),
                json!("@opencode/ai/providers/openai-compatible"),
            );
            provider.insert(
                "settings".into(),
                json!({
                    "baseURL": azure_base_url(account),
                    "apiKey": format!("{{env:{ACCOUNT_KEY_ENV}}}"),
                }),
            );
            models(&mut provider);
        }
        AccountKind::Litellm => {
            provider.insert("name".into(), json!("LiteLLM"));
            provider.insert("env".into(), json!([ACCOUNT_KEY_ENV]));
            provider.insert(
                "package".into(),
                json!("@opencode/ai/providers/openai-compatible"),
            );
            provider.insert(
                "settings".into(),
                json!({
                    "baseURL": field(account, "address"),
                    "apiKey": format!("{{env:{ACCOUNT_KEY_ENV}}}"),
                }),
            );
            models(&mut provider);
        }
    }
    providers.insert(provider_id.clone(), Value::Object(provider));
    let mut config = serde_json::Map::new();
    config.insert("providers".into(), Value::Object(providers));
    if let Some(model) = model {
        config.insert("model".into(), json!(format!("{provider_id}/{model}")));
    }
    Value::Object(config)
}

fn azure_base_url(account: &Account) -> String {
    format!(
        "https://{}.openai.azure.com/openai",
        field(account, "resource")
    )
}

/// The environment values one agent receives for an account.
pub fn environment(
    agent_id: &str,
    account: &Account,
    key_file: Option<&Path>,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    let model = model_of(account);
    match agent_id {
        "codex" => match account.kind {
            AccountKind::ApiKey => {
                env.insert("CODEX_API_KEY".into(), key(account).to_string());
            }
            AccountKind::Bedrock => {
                env.insert("AWS_REGION".into(), field(account, "region").to_string());
                env.insert("AWS_BEARER_TOKEN_BEDROCK".into(), key(account).to_string());
            }
            AccountKind::Vertex => {}
            AccountKind::Azure | AccountKind::Litellm => {
                env.insert(ACCOUNT_KEY_ENV.into(), key(account).to_string());
            }
        },
        "claude-code" => match account.kind {
            AccountKind::ApiKey => {
                env.insert("ANTHROPIC_API_KEY".into(), key(account).to_string());
            }
            AccountKind::Bedrock => {
                env.insert("CLAUDE_CODE_USE_BEDROCK".into(), "1".into());
                env.insert("AWS_REGION".into(), field(account, "region").to_string());
                env.insert("AWS_BEARER_TOKEN_BEDROCK".into(), key(account).to_string());
            }
            AccountKind::Vertex => {
                env.insert("CLAUDE_CODE_USE_VERTEX".into(), "1".into());
                env.insert(
                    "CLOUD_ML_REGION".into(),
                    field(account, "region").to_string(),
                );
                env.insert(
                    "ANTHROPIC_VERTEX_PROJECT_ID".into(),
                    field(account, "project").to_string(),
                );
                if let Some(path) = vertex_key_path(account, key_file) {
                    env.insert("GOOGLE_APPLICATION_CREDENTIALS".into(), path);
                }
            }
            AccountKind::Azure => {
                env.insert("CLAUDE_CODE_USE_FOUNDRY".into(), "1".into());
                env.insert(
                    "ANTHROPIC_FOUNDRY_RESOURCE".into(),
                    field(account, "resource").to_string(),
                );
                env.insert("ANTHROPIC_FOUNDRY_API_KEY".into(), key(account).to_string());
                if let Some(model) = model {
                    env.insert("ANTHROPIC_MODEL".into(), model);
                }
            }
            AccountKind::Litellm => {
                env.insert(
                    "ANTHROPIC_BASE_URL".into(),
                    field(account, "address").to_string(),
                );
                env.insert("ANTHROPIC_AUTH_TOKEN".into(), key(account).to_string());
            }
        },
        "opencode" => {
            let config = opencode_config(account);
            env.insert(
                "OPENCODE_CONFIG_CONTENT".into(),
                serde_json::to_string(&config).unwrap_or_else(|_| "{}".into()),
            );
            match account.kind {
                AccountKind::ApiKey | AccountKind::Azure | AccountKind::Litellm => {
                    env.insert(ACCOUNT_KEY_ENV.into(), key(account).to_string());
                }
                AccountKind::Bedrock => {
                    env.insert("AWS_BEARER_TOKEN_BEDROCK".into(), key(account).to_string());
                }
                AccountKind::Vertex => {
                    if let Some(path) = vertex_key_path(account, key_file) {
                        env.insert("GOOGLE_APPLICATION_CREDENTIALS".into(), path);
                    }
                }
            }
        }
        "cursor" => {
            if let AccountKind::ApiKey = account.kind {
                env.insert("CURSOR_API_KEY".into(), key(account).to_string());
            }
        }
        _ => {}
    }
    env
}

fn toml_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 32 || c == '\u{7f}' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The Codex profile's text. It never holds a key: keys arrive in the environment.
pub fn codex_profile(account: &Account) -> String {
    let model = model_of(account);
    let mut lines: Vec<String> = Vec::new();
    match account.kind {
        AccountKind::ApiKey => return String::new(),
        AccountKind::Bedrock => {
            lines.push("model_provider = \"amazon-bedrock-runtime\"".into());
            if let Some(model) = &model {
                lines.push(format!("model = {}", toml_string(model)));
            }
        }
        AccountKind::Vertex => {
            lines.push("model_provider = \"gcp\"".into());
            if let Some(model) = &model {
                lines.push(format!("model = {}", toml_string(model)));
            }
            lines.push(String::new());
            lines.push("[model_providers.gcp]".into());
            lines.push(format!(
                "project_id = {}",
                toml_string(field(account, "project"))
            ));
            lines.push(format!(
                "location = {}",
                toml_string(field(account, "region"))
            ));
            if let Some(path) = vertex_key_path(account, None) {
                lines.push(format!("credential_file = {}", toml_string(&path)));
            }
        }
        AccountKind::Azure | AccountKind::Litellm => {
            let (base_url, name) = match account.kind {
                AccountKind::Azure => (azure_base_url(account), "Microsoft Azure"),
                AccountKind::Litellm => (field(account, "address").to_string(), "LiteLLM"),
                _ => unreachable!(),
            };
            lines.push("model_provider = \"openbrowser\"".into());
            if let Some(model) = &model {
                lines.push(format!("model = {}", toml_string(model)));
            }
            lines.push(String::new());
            lines.push("[model_providers.openbrowser]".into());
            lines.push(format!("name = {}", toml_string(name)));
            lines.push(format!("base_url = {}", toml_string(&base_url)));
            lines.push(format!("env_key = {}", toml_string(ACCOUNT_KEY_ENV)));
            lines.push("wire_api = \"responses\"".into());
        }
    }
    let mut text = lines.join("\n");
    if !text.ends_with('\n') {
        text.push('\n');
    }
    text
}

pub fn profile_path(home: &Path, profile_name: &str) -> PathBuf {
    home.join(".codex")
        .join(format!("{profile_name}.config.toml"))
}

/// Writes the Codex profile next to the person's own Codex files. A folder that already
/// exists keeps its permissions: only the profile file itself is private.
fn write_profile_file(path: &Path, content: &str) -> Result<(), String> {
    use std::io::Write;
    let parent = path
        .parent()
        .ok_or_else(|| "the Codex profile folder is missing".to_string())?;
    if !parent.exists() {
        ensure_private_dir(parent)?;
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp.{}",
        path.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let mut file = platform::private_options()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp)
        .map_err(|e| format!("open tmp {}: {e}", tmp.display()))?;
    platform::protect_file(&tmp).map_err(|e| format!("protect {}: {e}", tmp.display()))?;
    file.write_all(content.as_bytes())
        .map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    if let Err(e) = platform::replace_file(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("rename to {}: {e}", path.display()));
    }
    Ok(())
}

pub fn write_codex_profile(
    home: &Path,
    account: &Account,
    profile_name: &str,
) -> Result<PathBuf, String> {
    let text = codex_profile(account);
    if text.trim().is_empty() {
        remove_codex_profile(home, profile_name);
        return Ok(profile_path(home, profile_name));
    }
    let path = profile_path(home, profile_name);
    write_profile_file(&path, &text)?;
    Ok(path)
}

pub fn remove_codex_profile(home: &Path, profile_name: &str) {
    let path = profile_path(home, profile_name);
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => eprintln!("could not remove the Codex profile: {error}"),
    }
}

fn set_pair(argv: &mut Vec<String>, flag: &str, value: &str) {
    if let Some(at) = argv.iter().position(|item| item == flag) {
        if at + 1 < argv.len() {
            argv[at + 1] = value.to_string();
            return;
        }
    }
    let at = argv
        .iter()
        .position(|item| item == "--" || item == "-" || item == "<prompt>")
        .unwrap_or(argv.len());
    argv.splice(at..at, [flag.to_string(), value.to_string()]);
}

fn apply_codex_profile_to_argv(argv: &mut Vec<String>, profile_name: &str) {
    if let Some(at) = argv.iter().position(|item| item == "exec") {
        let mut index = at + 1;
        while index < argv.len() {
            if argv[index] == "-p" || argv[index] == "--profile" {
                if index + 1 < argv.len() {
                    argv.drain(index..=index + 1);
                } else {
                    argv.remove(index);
                }
            } else {
                index += 1;
            }
        }
        argv.splice(at + 1..at + 1, ["-p".into(), profile_name.into()]);
    }
}

/// Applies the Codex profile and the account model to the argv built from the selection.
pub fn apply_to_invocation(
    invocation: &mut HarnessInvocation,
    agent_id: &str,
    account: &Account,
    codex_profile_name: Option<&str>,
) {
    if agent_id == "codex" {
        if let Some(profile) = codex_profile_name {
            apply_codex_profile_to_argv(&mut invocation.argv, profile);
            apply_codex_profile_to_argv(&mut invocation.display_argv, profile);
        }
    }
    let Some(model) = model_of(account) else {
        return;
    };
    match agent_id {
        "codex" => {
            set_pair(&mut invocation.argv, "-m", &model);
            set_pair(&mut invocation.display_argv, "-m", &model);
        }
        "claude-code" => {
            set_pair(&mut invocation.argv, "--model", &model);
            set_pair(&mut invocation.display_argv, "--model", &model);
        }
        "opencode" => {
            let reference = opencode_model(account).unwrap_or(model);
            set_pair(&mut invocation.argv, "-m", &reference);
            set_pair(&mut invocation.display_argv, "-m", &reference);
        }
        "cursor" => {
            set_pair(&mut invocation.argv, "--model", &model);
            set_pair(&mut invocation.display_argv, "--model", &model);
        }
        _ => {}
    }
}

pub fn runtime_dir(data_dir: &Path) -> PathBuf {
    data_dir.join(RUNTIME_FOLDER)
}

pub struct RuntimeKeyFile {
    path: PathBuf,
}

impl RuntimeKeyFile {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for RuntimeKeyFile {
    fn drop(&mut self) {
        remove_key_file(&self.path);
    }
}

pub fn materialize_key_file(
    data_dir: &Path,
    agent_id: &str,
    content: &str,
) -> Result<RuntimeKeyFile, String> {
    let dir = runtime_dir(data_dir);
    ensure_private_dir(&dir)?;
    let safe_agent: String = agent_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe_agent}-{}.json", uuid::Uuid::new_v4()));
    write_atomic_0600(&path, content)?;
    Ok(RuntimeKeyFile { path })
}

pub fn remove_key_file(path: &Path) {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => eprintln!("could not remove a temporary key file: {error}"),
    }
}

pub fn remove_runtime_for_agent(data_dir: &Path, agent_id: &str) {
    let prefix = format!("{agent_id}-");
    let dir = runtime_dir(data_dir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            remove_key_file(&entry.path());
        }
    }
}

/// A broker that was killed while an account test or run used a key file must not leave it
/// behind. The folder is recreated privately on the next use.
pub fn reconcile_runtime(data_dir: &Path) {
    let dir = runtime_dir(data_dir);
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
}

pub fn account_test_limit() -> Duration {
    std::env::var("OPENBROWSER_BROKER_ACCOUNT_TEST_LIMIT_MS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|millis| *millis >= 50)
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_TEST_LIMIT)
}

pub struct CheckOutcome {
    pub success: bool,
    pub timed_out: bool,
    pub output: String,
}

async fn read_capped<R>(stream: Option<R>) -> String
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    use tokio::io::AsyncReadExt;
    let Some(mut stream) = stream else {
        return String::new();
    };
    let mut kept: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => {
                if kept.len() < MAX_TEST_OUTPUT_BYTES {
                    let room = MAX_TEST_OUTPUT_BYTES - kept.len();
                    kept.extend_from_slice(&chunk[..read.min(room)]);
                }
            }
        }
    }
    String::from_utf8_lossy(&kept).into_owned()
}

/// Runs one very small agent request under the account's environment and ends its whole
/// process tree at the limit. The output is only used to choose the sentence shown to the
/// person; it is never returned, logged or written to an event.
pub async fn check_account(
    agent_id: &str,
    invocation: &HarnessInvocation,
    env: &BTreeMap<String, String>,
    cwd: &Path,
    limit: Duration,
) -> CheckOutcome {
    let Some(exe) = invocation.argv.first() else {
        return CheckOutcome {
            success: false,
            timed_out: false,
            output: String::new(),
        };
    };
    let mut command = Command::new(exe);
    command
        .args(&invocation.argv[1..])
        .env_clear()
        .envs(env)
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut spawned = match platform::spawn_tree(command) {
        Ok(spawned) => spawned,
        Err(_) => {
            return CheckOutcome {
                success: false,
                timed_out: false,
                output: String::new(),
            };
        }
    };
    if let Some(input) = invocation.stdin.as_deref() {
        if let Some(mut stdin) = spawned.stdin.take() {
            use tokio::io::AsyncWriteExt;
            let _ = stdin.write_all(input.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
    }
    let stdout = spawned.stdout.take();
    let stderr = spawned.stderr.take();
    let out_task = tokio::spawn(read_capped(stdout));
    let err_task = tokio::spawn(read_capped(stderr));
    let waited = tokio::time::timeout(limit, spawned.wait()).await;
    let timed_out = waited.is_err();
    let exit_ok = matches!(waited, Ok(Ok(status)) if status.success());
    spawned.tree.stop();
    if timed_out {
        let _ = tokio::time::timeout(Duration::from_secs(10), spawned.wait()).await;
    }
    let out = tokio::time::timeout(Duration::from_secs(5), out_task)
        .await
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    let err = tokio::time::timeout(Duration::from_secs(5), err_task)
        .await
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    let _ = agent_id;
    let mut output = out;
    output.push_str(&err);
    CheckOutcome {
        success: exit_ok && !timed_out,
        timed_out,
        output,
    }
}

fn output_has_error_signal(output: &str, success: bool) -> bool {
    if !success {
        return true;
    }
    let lower = output.to_ascii_lowercase();
    lower.contains("\"type\":\"error\"")
        || lower.contains("\"type\": \"error\"")
        || lower.contains("\"is_error\":true")
        || lower.contains("\"is_error\": true")
        || lower.contains("\"error\":")
}

fn has_any(lower: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| lower.contains(needle))
}

/// Turns a failed check into one plain sentence. Wrong key, wrong region and a model that is
/// not available each keep their own sentence.
pub fn failure_sentence(
    _account_kind: AccountKind,
    outcome: &CheckOutcome,
    name: &str,
) -> Option<String> {
    if outcome.timed_out {
        return Some(format!("{name} did not finish the check. Try again."));
    }
    if !output_has_error_signal(&outcome.output, outcome.success) {
        return None;
    }
    let lower = outcome.output.to_ascii_lowercase();
    let model_markers = [
        "model not found",
        "model_not_found",
        "model is not available",
        "model unavailable",
        "unknown model",
        "invalid model",
        "no access to the model",
        "no access to model",
        "does not have access to model",
        "requested model is not available",
        "not available from any serving location",
        "deployment not found",
        "deploymentnotfound",
    ];
    if has_any(&lower, &model_markers) {
        return Some(MISSING_MODEL.to_string());
    }
    let region_markers = [
        "invalid region",
        "unknown region",
        "unrecognized region",
        "region not found",
        "region is not supported",
        "region not supported",
        "invalid location",
        "location not supported",
        "illegal location",
        "could not connect to the endpoint",
    ];
    if has_any(&lower, &region_markers)
        || (lower.contains("region")
            && has_any(
                &lower,
                &[
                    "invalid",
                    "unknown",
                    "not accepted",
                    "not found",
                    "not supported",
                    "unrecognized",
                ],
            ))
    {
        return Some(WRONG_REGION.to_string());
    }
    let key_markers = [
        "invalid api key",
        "incorrect api key",
        "api key not valid",
        "invalid_api_key",
        "authentication_error",
        "authentication error",
        "unauthorized",
        "http 401",
        "status 401",
        "invalidclienttokenid",
        "signaturedoesnotmatch",
        "invalid key",
        "key was not accepted",
        "expired token",
        "access denied",
        "permission denied",
    ];
    if has_any(&lower, &key_markers)
        || lower.contains("401")
        || (lower.contains("invalid") && lower.contains("token"))
    {
        return Some(WRONG_KEY.to_string());
    }
    if outcome.success {
        None
    } else {
        Some(format!(
            "{name} could not use this account. Check the details and try again."
        ))
    }
}

fn models_url(address: &str) -> String {
    let base = normalize_address(address);
    if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    }
}

/// Reads the model list of a LiteLLM server. A refused key is its own sentence; an unreachable
/// server is another.
pub async fn litellm_models(address: &str, key: &str) -> Result<Vec<String>, String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|_| LITELLM_UNREACHABLE.to_string())?;
    let url = models_url(address);
    let response = client
        .get(&url)
        .header(reqwest::header::AUTHORIZATION, format!("Bearer {key}"))
        .send()
        .await
        .map_err(|_| LITELLM_UNREACHABLE.to_string())?;
    if matches!(response.status().as_u16(), 401 | 403) {
        return Err(WRONG_KEY.to_string());
    }
    if !response.status().is_success() {
        return Err(LITELLM_UNREACHABLE.to_string());
    }
    if let Some(length) = response.content_length() {
        if length > MAX_MODEL_LIST_BYTES as u64 {
            return Err(LITELLM_UNREACHABLE.to_string());
        }
    }
    let mut body = Vec::new();
    let mut response = response;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| LITELLM_UNREACHABLE.to_string())?
    {
        if body.len() + chunk.len() > MAX_MODEL_LIST_BYTES {
            return Err(LITELLM_UNREACHABLE.to_string());
        }
        body.extend_from_slice(&chunk);
    }
    let value: Value =
        serde_json::from_slice(&body).map_err(|_| LITELLM_UNREACHABLE.to_string())?;
    let mut models = Vec::new();
    let push = |raw: &str, models: &mut Vec<String>| {
        let id = raw.trim();
        if !id.is_empty() && !models.iter().any(|existing| existing == id) {
            models.push(id.to_string());
        }
    };
    if let Some(items) = value.get("data").and_then(Value::as_array) {
        for item in items {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                push(id, &mut models);
            }
        }
    } else if let Some(items) = value.as_array() {
        for item in items {
            if let Some(id) = item.as_str() {
                push(id, &mut models);
            } else if let Some(id) = item.get("id").and_then(Value::as_str) {
                push(id, &mut models);
            }
        }
    }
    models.truncate(MAX_MODELS);
    Ok(models)
}

/// The agents that accept this account kind.
pub fn supports(agent_id: &str, kind: AccountKind, gcloud: bool) -> bool {
    accounts_for(agent_id, gcloud).contains(&kind)
}

pub fn agent_display_name(agent_id: &str) -> Option<&'static str> {
    agent_name(agent_id)
}

pub fn is_known_agent(agent_id: &str) -> bool {
    AGENTS.iter().any(|agent| agent.id == agent_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
            .collect()
    }

    fn account(kind: AccountKind, pairs: &[(&str, &str)], model: Option<&str>) -> Account {
        Account {
            kind,
            fields: fields(pairs),
            model: model.map(str::to_string),
        }
    }

    #[test]
    fn claude_code_receives_the_exact_values_of_each_account() {
        let api = account(AccountKind::ApiKey, &[("key", "key-value")], None);
        assert_eq!(
            environment("claude-code", &api, None),
            fields(&[("ANTHROPIC_API_KEY", "key-value")])
        );

        let bedrock = account(
            AccountKind::Bedrock,
            &[("key", "bedrock-key"), ("region", "us-east-1")],
            None,
        );
        assert_eq!(
            environment("claude-code", &bedrock, None),
            fields(&[
                ("CLAUDE_CODE_USE_BEDROCK", "1"),
                ("AWS_REGION", "us-east-1"),
                ("AWS_BEARER_TOKEN_BEDROCK", "bedrock-key"),
            ])
        );

        let vertex = account(
            AccountKind::Vertex,
            &[("project", "proj-1"), ("region", "us-east5")],
            None,
        );
        assert_eq!(
            environment("claude-code", &vertex, Some(Path::new("/tmp/vertex.json"))),
            fields(&[
                ("CLAUDE_CODE_USE_VERTEX", "1"),
                ("CLOUD_ML_REGION", "us-east5"),
                ("ANTHROPIC_VERTEX_PROJECT_ID", "proj-1"),
                ("GOOGLE_APPLICATION_CREDENTIALS", "/tmp/vertex.json"),
            ])
        );

        let azure = account(
            AccountKind::Azure,
            &[("key", "azure-key"), ("resource", "res-1")],
            Some("gpt-4.1"),
        );
        assert_eq!(
            environment("claude-code", &azure, None),
            fields(&[
                ("CLAUDE_CODE_USE_FOUNDRY", "1"),
                ("ANTHROPIC_FOUNDRY_RESOURCE", "res-1"),
                ("ANTHROPIC_FOUNDRY_API_KEY", "azure-key"),
                ("ANTHROPIC_MODEL", "gpt-4.1"),
            ])
        );

        let litellm = account(
            AccountKind::Litellm,
            &[
                ("key", "litellm-key"),
                ("address", "https://litellm.example.com"),
            ],
            None,
        );
        assert_eq!(
            environment("claude-code", &litellm, None),
            fields(&[
                ("ANTHROPIC_BASE_URL", "https://litellm.example.com"),
                ("ANTHROPIC_AUTH_TOKEN", "litellm-key"),
            ])
        );
    }

    #[test]
    fn codex_receives_the_exact_values_of_each_account() {
        let api = account(AccountKind::ApiKey, &[("key", "key-value")], None);
        assert_eq!(
            environment("codex", &api, None),
            fields(&[("CODEX_API_KEY", "key-value")])
        );
        assert_eq!(codex_profile(&api), "");

        let bedrock = account(
            AccountKind::Bedrock,
            &[("key", "bedrock-key"), ("region", "us-east-1")],
            Some("bedrock-model"),
        );
        assert_eq!(
            environment("codex", &bedrock, None),
            fields(&[
                ("AWS_REGION", "us-east-1"),
                ("AWS_BEARER_TOKEN_BEDROCK", "bedrock-key"),
            ])
        );
        let profile = codex_profile(&bedrock);
        assert!(profile.contains("model_provider = \"amazon-bedrock-runtime\""));
        assert!(profile.contains("model = \"bedrock-model\""));
        assert!(!profile.contains("bedrock-key"));

        let vertex = account(
            AccountKind::Vertex,
            &[("project", "proj-1"), ("region", "us-east5")],
            Some("vertex-model"),
        );
        assert!(environment("codex", &vertex, None).is_empty());
        let profile = codex_profile(&Account {
            fields: fields(&[
                ("project", "proj-1"),
                ("region", "us-east5"),
                ("credential_file", "/tmp/vertex.json"),
            ]),
            ..vertex
        });
        assert!(profile.contains("model_provider = \"gcp\""));
        assert!(profile.contains("project_id = \"proj-1\""));
        assert!(profile.contains("location = \"us-east5\""));
        assert!(profile.contains("credential_file = \"/tmp/vertex.json\""));
        assert!(profile.contains("model = \"vertex-model\""));

        let azure = account(
            AccountKind::Azure,
            &[("key", "azure-key"), ("resource", "res-1")],
            Some("azure-model"),
        );
        assert_eq!(
            environment("codex", &azure, None),
            fields(&[("OPENBROWSER_ACCOUNT_KEY", "azure-key")])
        );
        let profile = codex_profile(&azure);
        assert!(profile.contains("model_provider = \"openbrowser\""));
        assert!(profile.contains("base_url = \"https://res-1.openai.azure.com/openai\""));
        assert!(profile.contains("env_key = \"OPENBROWSER_ACCOUNT_KEY\""));
        assert!(profile.contains("wire_api = \"responses\""));
        assert!(profile.contains("model = \"azure-model\""));
        assert!(!profile.contains("azure-key"));

        let litellm = account(
            AccountKind::Litellm,
            &[
                ("key", "litellm-key"),
                ("address", "https://litellm.example.com"),
            ],
            Some("litellm-model"),
        );
        assert_eq!(
            environment("codex", &litellm, None),
            fields(&[("OPENBROWSER_ACCOUNT_KEY", "litellm-key")])
        );
        let profile = codex_profile(&litellm);
        assert!(profile.contains("base_url = \"https://litellm.example.com\""));
        assert!(profile.contains("env_key = \"OPENBROWSER_ACCOUNT_KEY\""));
        assert!(profile.contains("wire_api = \"responses\""));
        assert!(!profile.contains("litellm-key"));
    }

    #[test]
    fn opencode_receives_the_exact_values_of_each_account() {
        let api = account(
            AccountKind::ApiKey,
            &[("key", "sk-ant-test-value")],
            Some("claude-sonnet-5"),
        );
        let env = environment("opencode", &api, None);
        assert_eq!(env["OPENBROWSER_ACCOUNT_KEY"], "sk-ant-test-value");
        let config: Value = serde_json::from_str(&env["OPENCODE_CONFIG_CONTENT"]).unwrap();
        assert_eq!(
            config["providers"]["anthropic"]["env"],
            json!(["OPENBROWSER_ACCOUNT_KEY"])
        );
        assert_eq!(config["model"], json!("anthropic/claude-sonnet-5"));
        assert!(!env["OPENCODE_CONFIG_CONTENT"].contains("sk-ant-test-value"));

        let bedrock = account(
            AccountKind::Bedrock,
            &[("key", "bedrock-key"), ("region", "us-east-1")],
            Some("bedrock-model"),
        );
        let env = environment("opencode", &bedrock, None);
        assert_eq!(env["AWS_BEARER_TOKEN_BEDROCK"], "bedrock-key");
        let config: Value = serde_json::from_str(&env["OPENCODE_CONFIG_CONTENT"]).unwrap();
        assert_eq!(
            config["providers"]["amazon-bedrock"]["settings"]["region"],
            "us-east-1"
        );
        assert_eq!(config["model"], json!("amazon-bedrock/bedrock-model"));

        let vertex = account(
            AccountKind::Vertex,
            &[("project", "proj-1"), ("region", "us-east5")],
            Some("vertex-model"),
        );
        let env = environment("opencode", &vertex, Some(Path::new("/tmp/vertex.json")));
        assert_eq!(env["GOOGLE_APPLICATION_CREDENTIALS"], "/tmp/vertex.json");
        let config: Value = serde_json::from_str(&env["OPENCODE_CONFIG_CONTENT"]).unwrap();
        assert_eq!(
            config["providers"]["google-vertex"]["settings"]["project"],
            "proj-1"
        );
        assert_eq!(
            config["providers"]["google-vertex"]["settings"]["location"],
            "us-east5"
        );
        assert_eq!(config["model"], json!("google-vertex/vertex-model"));

        let azure = account(
            AccountKind::Azure,
            &[("key", "azure-key"), ("resource", "res-1")],
            Some("azure-model"),
        );
        let env = environment("opencode", &azure, None);
        assert_eq!(env["OPENBROWSER_ACCOUNT_KEY"], "azure-key");
        let config: Value = serde_json::from_str(&env["OPENCODE_CONFIG_CONTENT"]).unwrap();
        assert_eq!(
            config["providers"]["openbrowser"]["settings"]["baseURL"],
            "https://res-1.openai.azure.com/openai"
        );
        assert_eq!(
            config["providers"]["openbrowser"]["package"],
            "@opencode/ai/providers/openai-compatible"
        );
        assert_eq!(config["model"], json!("openbrowser/azure-model"));

        let litellm = account(
            AccountKind::Litellm,
            &[
                ("key", "litellm-key"),
                ("address", "https://litellm.example.com"),
            ],
            Some("litellm-model"),
        );
        let env = environment("opencode", &litellm, None);
        assert_eq!(env["OPENBROWSER_ACCOUNT_KEY"], "litellm-key");
        let config: Value = serde_json::from_str(&env["OPENCODE_CONFIG_CONTENT"]).unwrap();
        assert_eq!(
            config["providers"]["openbrowser"]["settings"]["baseURL"],
            "https://litellm.example.com"
        );
        assert_eq!(config["model"], json!("openbrowser/litellm-model"));
    }

    #[test]
    fn cursor_receives_its_api_key() {
        let api = account(AccountKind::ApiKey, &[("key", "cursor-key")], None);
        assert_eq!(
            environment("cursor", &api, None),
            fields(&[("CURSOR_API_KEY", "cursor-key")])
        );
        assert!(!environment("cursor", &api, None).contains_key("OPENBROWSER_ACCOUNT_KEY"));
    }

    #[test]
    fn the_codex_profile_never_holds_a_key() {
        let accounts = [
            account(
                AccountKind::Bedrock,
                &[("key", "bedrock-secret-value"), ("region", "us-east-1")],
                Some("model-1"),
            ),
            account(
                AccountKind::Vertex,
                &[
                    ("key_file", "vertex-secret-value"),
                    ("project", "proj-1"),
                    ("region", "us-east5"),
                    ("credential_file", "/tmp/vertex.json"),
                ],
                Some("model-1"),
            ),
            account(
                AccountKind::Azure,
                &[("key", "azure-secret-value"), ("resource", "res-1")],
                Some("model-1"),
            ),
            account(
                AccountKind::Litellm,
                &[
                    ("key", "litellm-secret-value"),
                    ("address", "https://litellm.example.com"),
                ],
                Some("model-1"),
            ),
        ];
        for item in accounts {
            let profile = codex_profile(&item);
            for value in item.fields.values() {
                if value.len() >= 12 && value.contains("secret-value") {
                    assert!(
                        !profile.contains(value),
                        "profile leaked {value}: {profile}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_wrong_key_a_wrong_region_and_a_missing_model_get_their_own_sentence() {
        let failed = |output: &str| CheckOutcome {
            success: false,
            timed_out: false,
            output: output.to_string(),
        };
        let key = failure_sentence(
            AccountKind::ApiKey,
            &failed("HTTP 401: invalid api key"),
            "Codex",
        );
        let region = failure_sentence(
            AccountKind::Bedrock,
            &failed("Invalid region us-nowhere"),
            "Codex",
        );
        let model = failure_sentence(
            AccountKind::Azure,
            &failed("Model not found: deployment missing"),
            "Codex",
        );
        assert_eq!(key.as_deref(), Some(WRONG_KEY));
        assert_eq!(region.as_deref(), Some(WRONG_REGION));
        assert_eq!(model.as_deref(), Some(MISSING_MODEL));
        assert_ne!(key, region);
        assert_ne!(region, model);
        assert_ne!(key, model);
    }

    #[test]
    fn missing_model_fields_have_their_own_sentence() {
        let err = prepare_account(
            AccountKind::Azure,
            &fields(&[("key", "azure-key"), ("resource", "res-1")]),
            None,
        )
        .unwrap_err();
        assert_eq!(err, CHOOSE_MODEL);
    }

    #[test]
    fn a_vertex_key_file_is_a_secret_not_a_stored_field() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("vertex.json");
        fs::write(&file, "{\"type\":\"service_account\"}").unwrap();
        let prepared = prepare_account(
            AccountKind::Vertex,
            &fields(&[
                ("project", "proj-1"),
                ("region", "us-east5"),
                ("key_file", &file.to_string_lossy()),
            ]),
            None,
        )
        .unwrap();
        assert_eq!(
            prepared.stored.fields.get("project").map(String::as_str),
            Some("proj-1")
        );
        assert!(!prepared.stored.fields.contains_key("key_file"));
        assert_eq!(
            prepared.secrets.get("key_file").map(String::as_str),
            Some("{\"type\":\"service_account\"}")
        );
        assert!(!serde_json::to_string(&prepared.stored)
            .unwrap()
            .contains("service_account"));
    }

    #[test]
    fn a_saved_account_replaces_keys_from_the_shell() {
        let mut shell = fields(&[
            ("ANTHROPIC_API_KEY", "old-shell-key"),
            ("OPENBROWSER_ACCOUNT_KEY", "old-account-key"),
            ("KEEP_ME", "yes"),
        ]);
        for name in cleared("claude-code") {
            shell.remove(*name);
        }
        let api = account(AccountKind::ApiKey, &[("key", "new-account-key")], None);
        shell.extend(environment("claude-code", &api, None));
        assert_eq!(shell["ANTHROPIC_API_KEY"], "new-account-key");
        assert!(!shell.contains_key("OPENBROWSER_ACCOUNT_KEY"));
        assert_eq!(shell["KEEP_ME"], "yes");
    }

    #[tokio::test]
    async fn litellm_models_are_read_from_the_server() {
        let body = r#"{"data":[{"id":"model-a"},{"id":"model-b"}]}"#;
        let response: &'static str = Box::leak(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .into_boxed_str(),
        );
        let server = crate::accounts::tests::Hook::start(response);
        let models = litellm_models(&format!("http://127.0.0.1:{}", server.port), "key")
            .await
            .unwrap();
        assert_eq!(models, ["model-a", "model-b"]);
        let request = server.requests().into_iter().next().unwrap();
        assert!(request.starts_with("GET /v1/models "), "{request}");
        assert!(
            request.contains("authorization: Bearer key")
                || request.contains("Authorization: Bearer key"),
            "{request}"
        );
    }

    struct Hook {
        port: u16,
        seen: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl Hook {
        fn start(response: &'static str) -> Self {
            use std::io::{Read, Write};
            use std::net::TcpListener;
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let captured = seen.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { continue };
                    let mut data = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        let read = stream.read(&mut chunk).unwrap_or(0);
                        data.extend_from_slice(&chunk[..read]);
                        if read == 0 || String::from_utf8_lossy(&data).contains("\r\n\r\n") {
                            break;
                        }
                    }
                    let text = String::from_utf8_lossy(&data).to_string();
                    captured.lock().unwrap().push(text);
                    let _ = stream.write_all(response.as_bytes());
                }
            });
            Self { port, seen }
        }

        fn requests(&self) -> Vec<String> {
            self.seen.lock().unwrap().clone()
        }
    }
}
