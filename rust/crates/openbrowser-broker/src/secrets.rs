#[cfg(windows)]
use crate::platform;
use crate::store::{ensure_private_dir, write_atomic_0600};
use serde_json::{json, Value};
use std::fs;
#[cfg(target_os = "macos")]
use std::io::Write;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::{Command, Stdio};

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
    use tempfile::TempDir;

    const KEY: &str = "demo-key-not-real-13579";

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
