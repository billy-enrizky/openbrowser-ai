#[cfg(windows)]
use crate::platform;
use crate::store::{ensure_private_dir, read_versioned, write_atomic_0600, write_versioned};
use serde_json::{json, Value};
use std::fs;
#[cfg(target_os = "macos")]
use std::io::Write;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::{Command, Stdio};

/// Connectors of earlier versions. Each of these was only saved together with its key.
const CONNECTORS_WITH_A_KEY: [&str; 8] = [
    "slack", "linear", "github", "gmail", "calendar", "sentry", "vercel", "notion",
];

pub trait SecretStore: Send + Sync {
    fn set(&self, account: &str, value: &str) -> Result<(), String>;
    fn get(&self, account: &str) -> Result<Option<String>, String>;
    fn delete(&self, account: &str) -> Result<bool, String>;
    fn has(&self, account: &str) -> bool {
        self.get(account).ok().flatten().is_some()
    }
}

fn reject_control(value: &str, field: &str) -> Result<(), String> {
    if value.bytes().any(|b| b < 32 || b == 127) {
        return Err(format!("{field} must not contain control characters"));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn quote_security(value: &str) -> String {
    let escaped = value.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

#[cfg(target_os = "macos")]
/// macOS login keychain via `security -i` stdin channel (keeps secrets out of argv).
pub struct MacOSKeychainStore {
    service: String,
}

#[cfg(target_os = "macos")]
impl MacOSKeychainStore {
    pub fn new(service: &str) -> Self {
        Self {
            service: service.to_string(),
        }
    }
}

#[cfg(target_os = "macos")]
impl SecretStore for MacOSKeychainStore {
    fn set(&self, account: &str, value: &str) -> Result<(), String> {
        reject_control(&self.service, "service")?;
        reject_control(account, "account")?;
        reject_control(value, "value")?;
        let command = format!(
            "add-generic-password -U -s {} -a {} -w {}\n",
            quote_security(&self.service),
            quote_security(account),
            quote_security(value)
        );
        let mut child = Command::new("security")
            .arg("-i")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("keychain spawn failed: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(command.as_bytes())
                .map_err(|e| format!("keychain stdin write failed: {e}"))?;
        }
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err("keychain write failed".into());
        }
        Ok(())
    }

    fn get(&self, account: &str) -> Result<Option<String>, String> {
        reject_control(account, "account")?;
        let out = Command::new("security")
            .args([
                "find-generic-password",
                "-s",
                &self.service,
                "-a",
                account,
                "-w",
            ])
            .output()
            .map_err(|e| format!("keychain read failed: {e}"))?;
        if out.status.code() == Some(44) {
            return Ok(None);
        }
        if !out.status.success() {
            return Err("keychain read failed".into());
        }
        let text = String::from_utf8_lossy(&out.stdout)
            .trim_end_matches('\n')
            .to_string();
        Ok(Some(text))
    }

    fn delete(&self, account: &str) -> Result<bool, String> {
        reject_control(account, "account")?;
        let out = Command::new("security")
            .args([
                "delete-generic-password",
                "-s",
                &self.service,
                "-a",
                account,
            ])
            .output()
            .map_err(|e| e.to_string())?;
        Ok(out.status.success())
    }
}

/// Plain files that only their owner can read. The store on Linux, and in tests.
pub struct FileSecretStore {
    root: PathBuf,
}

impl FileSecretStore {
    pub fn new(root: PathBuf) -> Result<Self, String> {
        ensure_private_dir(&root)?;
        Ok(Self { root })
    }

    fn path_for(&self, account: &str) -> PathBuf {
        let safe: String = account
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.root.join(format!("{safe}.json"))
    }
}

impl SecretStore for FileSecretStore {
    fn set(&self, account: &str, value: &str) -> Result<(), String> {
        reject_control(account, "account")?;
        reject_control(value, "value")?;
        let path = self.path_for(account);
        let text = serde_json::to_string(&json!({"account": account, "value": value}))
            .map_err(|e| e.to_string())?;
        write_atomic_0600(&path, &text)
    }

    fn get(&self, account: &str) -> Result<Option<String>, String> {
        let path = self.path_for(account);
        if !path.exists() {
            return Ok(None);
        }
        let text = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let val: Value =
            serde_json::from_str(&text).map_err(|_| "secret file is malformed".to_string())?;
        Ok(val.get("value").and_then(Value::as_str).map(str::to_string))
    }

    fn delete(&self, account: &str) -> Result<bool, String> {
        let path = self.path_for(account);
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e.to_string()),
        }
    }
}

/// Files encrypted by Windows for the current Windows user.
#[cfg(windows)]
pub struct DpapiSecretStore {
    files: FileSecretStore,
}

#[cfg(windows)]
impl DpapiSecretStore {
    pub fn new(root: PathBuf) -> Result<Self, String> {
        Ok(Self {
            files: FileSecretStore::new(root)?,
        })
    }

    fn path_for(&self, account: &str) -> PathBuf {
        self.files.path_for(account).with_extension("dpapi")
    }
}

#[cfg(windows)]
impl SecretStore for DpapiSecretStore {
    fn set(&self, account: &str, value: &str) -> Result<(), String> {
        reject_control(account, "account")?;
        reject_control(value, "value")?;
        let sealed = platform::encrypt_for_user(value.as_bytes()).map_err(|e| e.to_string())?;
        write_atomic_0600(&self.path_for(account), sealed)
    }

    fn get(&self, account: &str) -> Result<Option<String>, String> {
        let sealed = match fs::read(self.path_for(account)) {
            Ok(sealed) => sealed,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.to_string()),
        };
        platform::decrypt_for_user(&sealed)
            .ok()
            .and_then(|value| String::from_utf8(value).ok())
            .map(Some)
            .ok_or_else(|| "Your key could not be read. Enter it again.".to_string())
    }

    fn delete(&self, account: &str) -> Result<bool, String> {
        match fs::remove_file(self.path_for(account)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e.to_string()),
        }
    }
}

pub fn default_secret_store(data_dir: &Path) -> Result<Box<dyn SecretStore>, String> {
    let backend = std::env::var("OPENBROWSER_BROKER_SECRET_BACKEND").unwrap_or_default();
    secret_store_for(&backend, data_dir)
}

/// Connectors were removed. Deletes the keys that an earlier version saved for them and
/// renames `connectors.json`, so this happens once.
///
/// On macOS a call to the secret store can open a window, so it is only called for an entry
/// that says a key was saved. `webhooks` could work without a key and does not say whether it
/// had one: its key stays in the store, where nothing reads it.
pub fn forget_connector_keys(data_dir: &Path, secrets: &dyn SecretStore) -> Result<(), String> {
    let path = data_dir.join("connectors.json");
    let Some(mut saved) = read_versioned(&path)?.1 else {
        return Ok(());
    };
    let mut had_plain_keys = false;
    for (id, entry) in saved.as_object_mut().into_iter().flatten() {
        let Some(fields) = entry.as_object_mut() else {
            continue;
        };
        // The first versions wrote the key into this file.
        let plain = ["api_key", "secret", "token"].map(|field| fields.remove(field).is_some());
        let plain = plain.contains(&true);
        had_plain_keys |= plain;
        if CONNECTORS_WITH_A_KEY.contains(&id.as_str()) || (plain && id == "webhooks") {
            if let Err(reason) = secrets.delete(&format!("connector:{id}:credential")) {
                eprintln!("the old key of {id} was not deleted: {reason}");
            }
        }
    }
    if had_plain_keys {
        write_versioned(&path, &saved)?;
    }
    fs::rename(&path, data_dir.join("connectors.json.unused")).map_err(|e| e.to_string())
}

/// Keys and sign-ins of the model providers were removed: no agent ever used them, because
/// agents have their own accounts. Deletes what an earlier version saved, once per data folder.
///
/// No file says which of them were saved. Only a paired page could save one, so a folder
/// without `sessions.json` has none and the secret store is not called.
pub fn forget_provider_keys(data_dir: &Path, secrets: &dyn SecretStore) -> Result<(), String> {
    let done = data_dir.join("provider-keys.deleted");
    if done.exists() {
        return Ok(());
    }
    if data_dir.join("sessions.json").exists() {
        for provider in ["google", "openai", "anthropic"] {
            for account in [
                format!("api-key:{provider}"),
                format!("oauth:{provider}:tokens"),
            ] {
                if let Err(reason) = secrets.delete(&account) {
                    eprintln!("the old entry {account} was not deleted: {reason}");
                }
            }
        }
    }
    write_atomic_0600(&done, "")
}

/// `file` selects plain owner-only files. Anything else selects the store of this system.
fn secret_store_for(backend: &str, data_dir: &Path) -> Result<Box<dyn SecretStore>, String> {
    let root = data_dir.join("secrets");
    if backend.trim().eq_ignore_ascii_case("file") {
        return Ok(Box::new(FileSecretStore::new(root)?));
    }
    #[cfg(target_os = "macos")]
    return Ok(Box::new(MacOSKeychainStore::new("ai.openbrowser.broker")));
    #[cfg(windows)]
    return Ok(Box::new(DpapiSecretStore::new(root)?));
    #[cfg(not(any(target_os = "macos", windows)))]
    Ok(Box::new(FileSecretStore::new(root)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tempfile::TempDir;

    const KEY: &str = "demo-key-not-real-13579";

    /// Notes every account that is asked for, because on macOS each call can open a window.
    struct WatchedStore {
        files: Box<dyn SecretStore>,
        touched: Mutex<Vec<String>>,
    }

    impl WatchedStore {
        fn new(dir: &TempDir) -> Self {
            Self {
                files: secret_store_for("file", dir.path()).unwrap(),
                touched: Mutex::default(),
            }
        }

        fn note(&self, account: &str) {
            self.touched.lock().unwrap().push(account.into());
        }

        fn touched(&self) -> Vec<String> {
            self.touched.lock().unwrap().clone()
        }
    }

    impl SecretStore for WatchedStore {
        fn set(&self, account: &str, value: &str) -> Result<(), String> {
            self.note(account);
            self.files.set(account, value)
        }
        fn get(&self, account: &str) -> Result<Option<String>, String> {
            self.note(account);
            self.files.get(account)
        }
        fn delete(&self, account: &str) -> Result<bool, String> {
            self.note(account);
            self.files.delete(account)
        }
    }

    #[test]
    fn saved_connector_keys_are_deleted_once_and_no_other_key_is_touched() {
        let dir = TempDir::new().unwrap();
        let store = WatchedStore::new(&dir);
        let kept = [
            "api-key:openai",
            "connector:slack:credential",
            "connector:webhooks:credential",
        ];
        for account in kept.iter().chain(&["connector:linear:credential"]) {
            store.files.set(account, KEY).unwrap();
        }
        // A folder in the place of a key makes its deletion fail.
        fs::create_dir(dir.path().join("secrets/connector_github_credential.json")).unwrap();
        let file = dir.path().join("connectors.json");
        let saved = json!({"schema_version": 1, "data": {
            "github": {"verified": true, "updated_at_ms": 1},
            "linear": {"verified": false, "updated_at_ms": 1},
            "other": {"verified": false, "updated_at_ms": 1},
            "webhooks": {"url": "http://127.0.0.1:9/hook", "verified": false, "updated_at_ms": 1},
        }});
        fs::write(&file, saved.to_string()).unwrap();

        forget_connector_keys(dir.path(), &store).unwrap();
        let named = ["connector:github:credential", "connector:linear:credential"];
        assert_eq!(store.touched(), named);
        assert!(!store.files.has("connector:linear:credential"));
        for account in kept {
            assert!(store.files.has(account), "{account}");
        }
        assert!(!file.exists());
        assert!(dir.path().join("connectors.json.unused").is_file());

        forget_connector_keys(dir.path(), &store).unwrap();
        assert_eq!(store.touched(), named, "the next start touches nothing");
    }

    #[test]
    fn a_plain_key_in_an_old_connector_file_does_not_stay_on_disk() {
        let dir = TempDir::new().unwrap();
        let store = WatchedStore::new(&dir);
        let saved = json!({
            "linear": {"connector_id": "linear", "api_key": KEY},
            "webhooks": {"webhook_url": "http://127.0.0.1:9/hook", "secret": KEY},
        });
        fs::write(dir.path().join("connectors.json"), saved.to_string()).unwrap();

        forget_connector_keys(dir.path(), &store).unwrap();
        let named = [
            "connector:linear:credential",
            "connector:webhooks:credential",
        ];
        assert_eq!(store.touched(), named);
        let unused = fs::read_to_string(dir.path().join("connectors.json.unused")).unwrap();
        assert!(unused.contains("127.0.0.1:9") && !unused.contains(KEY));
    }

    #[test]
    fn saved_provider_keys_are_deleted_once_and_agent_accounts_stay() {
        let dir = TempDir::new().unwrap();
        let store = WatchedStore::new(&dir);
        for account in [
            "api-key:openai",
            "oauth:google:tokens",
            "agent-account:codex",
        ] {
            store.files.set(account, KEY).unwrap();
        }
        // A folder in the place of a key makes its deletion fail.
        fs::create_dir(dir.path().join("secrets/api-key_google.json")).unwrap();
        fs::write(dir.path().join("sessions.json"), "{}").unwrap();

        forget_provider_keys(dir.path(), &store).unwrap();
        let named = [
            "api-key:google",
            "oauth:google:tokens",
            "api-key:openai",
            "oauth:openai:tokens",
            "api-key:anthropic",
            "oauth:anthropic:tokens",
        ];
        assert_eq!(store.touched(), named);
        assert!(!store.files.has("api-key:openai"));
        assert!(!store.files.has("oauth:google:tokens"));
        assert!(store.files.has("agent-account:codex"));

        forget_provider_keys(dir.path(), &store).unwrap();
        assert_eq!(store.touched(), named, "the next start touches nothing");
    }

    #[test]
    fn a_new_data_folder_has_no_provider_keys_to_look_for() {
        let dir = TempDir::new().unwrap();
        let store = WatchedStore::new(&dir);
        forget_provider_keys(dir.path(), &store).unwrap();
        fs::write(dir.path().join("sessions.json"), "{}").unwrap();
        forget_provider_keys(dir.path(), &store).unwrap();
        assert!(store.touched().is_empty(), "{:?}", store.touched());
    }

    #[test]
    fn file_backend_still_selectable() {
        let dir = TempDir::new().unwrap();
        for name in ["file", " File "] {
            let store = secret_store_for(name, dir.path()).unwrap();
            store.set("api-key:openai", KEY).unwrap();
            let saved = dir.path().join("secrets/api-key_openai.json");
            assert!(fs::read_to_string(saved).unwrap().contains(KEY));
        }
    }

    #[test]
    fn file_store_round_trip_and_delete() {
        let dir = TempDir::new().unwrap();
        let store = secret_store_for("file", dir.path()).unwrap();
        assert_eq!(store.get("api-key:openai"), Ok(None));
        store.set("api-key:openai", KEY).unwrap();
        assert_eq!(store.get("api-key:openai"), Ok(Some(KEY.into())));
        assert_eq!(store.delete("api-key:openai"), Ok(true));
        assert_eq!(store.delete("api-key:openai"), Ok(false));
        assert!(!store.has("api-key:openai"));
    }

    #[test]
    fn control_characters_are_rejected() {
        let dir = TempDir::new().unwrap();
        let store = secret_store_for("file", dir.path()).unwrap();
        assert!(store.set("api-key:openai", "line\nbreak").is_err());
        assert!(store.set("bad\u{0}name", KEY).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn windows_secret_file_is_encrypted_and_survives_a_restart() {
        let dir = TempDir::new().unwrap();
        secret_store_for("", dir.path())
            .unwrap()
            .set("api-key:openai", KEY)
            .unwrap();
        let file = dir.path().join("secrets/api-key_openai.dpapi");
        let bytes = fs::read(&file).unwrap();
        assert!(!bytes.windows(KEY.len()).any(|part| part == KEY.as_bytes()));

        let store = secret_store_for("", dir.path()).unwrap();
        assert_eq!(store.get("api-key:openai"), Ok(Some(KEY.into())));
        assert_eq!(store.delete("api-key:openai"), Ok(true));
        assert!(!file.exists());
    }

    #[cfg(windows)]
    #[test]
    fn windows_secret_from_another_user_reports_an_error() {
        let dir = TempDir::new().unwrap();
        let store = secret_store_for("", dir.path()).unwrap();
        fs::write(dir.path().join("secrets/api-key_openai.dpapi"), [7u8; 64]).unwrap();
        assert_eq!(
            store.get("api-key:openai").unwrap_err(),
            "Your key could not be read. Enter it again."
        );
    }
}
