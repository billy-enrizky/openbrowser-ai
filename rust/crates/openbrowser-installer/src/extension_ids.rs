//! Finds the Chrome extension id of OpenBrowser in the local browser profiles.

use openbrowser_broker_core::native_manifest::{native_manifest_dirs, NATIVE_HOST_NAME};
use openbrowser_broker_core::protocol::valid_extension_id;
use serde_json::Value;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub const EXTENSION_NAME: &str = "OpenBrowser Agent Workspace";

/// The Chrome Web Store id, once the store listing exists.
pub const STORE_EXTENSION_ID: Option<&str> = None;

/// Browser profile roots for this system. Each holds `Default`, `Profile 1` and so on.
pub fn browser_user_data_dirs(home: &Path, platform: &str) -> Vec<PathBuf> {
    match platform {
        "macos" | "darwin" => {
            let base = home.join("Library/Application Support");
            vec![
                base.join("Google/Chrome"),
                base.join("Google/Chrome for Testing"),
                base.join("Google/ChromeForTesting"),
                base.join("Chromium"),
                base.join("BraveSoftware/Brave-Browser"),
                base.join("Microsoft Edge"),
            ]
        }
        "windows" => {
            let base = home.join("AppData/Local");
            vec![
                base.join("Google/Chrome/User Data"),
                base.join("Google/Chrome for Testing/User Data"),
                base.join("Google/ChromeForTesting/User Data"),
                base.join("Chromium/User Data"),
                base.join("BraveSoftware/Brave-Browser/User Data"),
                base.join("Microsoft/Edge/User Data"),
            ]
        }
        _ => {
            let base = home.join(".config");
            vec![
                base.join("google-chrome"),
                base.join("google-chrome-for-testing"),
                base.join("chromium"),
                base.join("BraveSoftware/Brave-Browser"),
                base.join("microsoft-edge"),
            ]
        }
    }
}

/// Extension ids found on this machine and the browser folders this process was not
/// allowed to read. macOS restricts Terminal access to Chrome's profile folder, so the
/// profile scan alone can come back empty even when the extension is open.
pub struct ExtensionIdDiscovery {
    pub ids: Vec<String>,
    pub blocked_browser_dirs: Vec<PathBuf>,
}

/// Every OpenBrowser extension id that can be found on this machine, plus the browser
/// profile folders that could not be read because of a permission error.
pub fn discover_extension_ids_report(home: &Path, platform: &str) -> ExtensionIdDiscovery {
    let mut ids: Vec<String> = Vec::new();
    let mut blocked_browser_dirs: Vec<PathBuf> = Vec::new();
    for root in browser_user_data_dirs(home, platform) {
        let entries = match fs::read_dir(&root) {
            Ok(entries) => entries,
            Err(error) => {
                if error.kind() == ErrorKind::PermissionDenied {
                    blocked_browser_dirs.push(root);
                }
                continue;
            }
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            for id in extension_ids_in_profile_dir(&dir) {
                push_unique(&mut ids, id);
            }
        }
    }
    for id in extension_ids_from_native_manifests(home, platform) {
        push_unique(&mut ids, id);
    }
    for id in extension_ids_from_broker_runtime(home) {
        push_unique(&mut ids, id);
    }
    if let Some(id) = STORE_EXTENSION_ID {
        if valid_extension_id(id) {
            push_unique(&mut ids, id.to_string());
        }
    }
    ExtensionIdDiscovery {
        ids,
        blocked_browser_dirs,
    }
}

/// OpenBrowser ids from the native messaging manifests written by an earlier install.
/// On macOS the manifest folder stays readable when the browser profile folder does not.
pub fn extension_ids_from_native_manifests(home: &Path, platform: &str) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    for dir in native_manifest_dirs(home, platform, "all") {
        let Ok(text) = fs::read_to_string(dir.join(format!("{NATIVE_HOST_NAME}.json"))) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let Some(origins) = value.get("allowed_origins").and_then(Value::as_array) else {
            continue;
        };
        for origin in origins {
            if let Some(id) = origin.as_str().and_then(extension_id_from_origin) {
                push_unique(&mut ids, id);
            }
        }
    }
    ids
}

/// The extension id the running broker recorded in `runtime.json`.
pub fn extension_ids_from_broker_runtime(home: &Path) -> Vec<String> {
    let path = home
        .join(".openbrowser")
        .join("broker")
        .join("runtime.json");
    let Ok(text) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(root) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    let mut ids: Vec<String> = Vec::new();
    for candidate in [
        root.get("data").and_then(|data| data.get("extension_id")),
        root.get("extension_id"),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(id) = candidate.as_str().filter(|id| valid_extension_id(id)) {
            push_unique(&mut ids, id.to_string());
        }
    }
    ids
}

fn extension_id_from_origin(origin: &str) -> Option<String> {
    let rest = origin.strip_prefix("chrome-extension://")?;
    let id = rest.trim_end_matches('/');
    if valid_extension_id(id) {
        Some(id.to_string())
    } else {
        None
    }
}

/// OpenBrowser extension ids in one browser profile folder (`Secure Preferences` and `Preferences`).
pub fn extension_ids_in_profile_dir(profile_dir: &Path) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    for name in ["Secure Preferences", "Preferences"] {
        let Ok(text) = fs::read_to_string(profile_dir.join(name)) else {
            continue;
        };
        for id in extension_ids_in_preferences(profile_dir, &text) {
            push_unique(&mut ids, id);
        }
    }
    ids
}

/// OpenBrowser extension ids in the JSON text of one `Preferences` file.
pub fn extension_ids_in_preferences(profile_dir: &Path, text: &str) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    let Ok(root) = serde_json::from_str::<Value>(text) else {
        return ids;
    };
    let Some(settings) = root
        .get("extensions")
        .and_then(|extensions| extensions.get("settings"))
        .and_then(Value::as_object)
    else {
        return ids;
    };
    for (id, entry) in settings {
        if !valid_extension_id(id) {
            continue;
        }
        if extension_name(profile_dir, id, entry).as_deref() == Some(EXTENSION_NAME) {
            ids.push(id.clone());
        }
    }
    ids
}

fn extension_name(profile_dir: &Path, id: &str, entry: &Value) -> Option<String> {
    if let Some(name) = entry
        .get("manifest")
        .and_then(|manifest| manifest.get("name"))
        .and_then(Value::as_str)
    {
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    let path = entry.get("path").and_then(Value::as_str)?;
    let manifest_path = if Path::new(path).is_absolute() {
        PathBuf::from(path).join("manifest.json")
    } else {
        // Store extensions keep a folder per id under <profile>/Extensions.
        profile_dir
            .join("Extensions")
            .join(path)
            .join("manifest.json")
    };
    manifest_name(&manifest_path).or_else(|| extension_root_manifest_name(profile_dir, id))
}

fn manifest_name(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    value
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn extension_root_manifest_name(profile_dir: &Path, id: &str) -> Option<String> {
    let entries = fs::read_dir(profile_dir.join("Extensions").join(id)).ok()?;
    for entry in entries.flatten() {
        let manifest = entry.path().join("manifest.json");
        if let Some(name) = manifest_name(&manifest) {
            return Some(name);
        }
    }
    None
}

fn push_unique(ids: &mut Vec<String>, id: String) {
    if !ids.contains(&id) {
        ids.push(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn discover_extension_ids(home: &Path, platform: &str) -> Vec<String> {
        discover_extension_ids_report(home, platform).ids
    }

    fn write(path: &Path, text: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, text).unwrap();
    }

    #[test]
    fn an_unpacked_extension_is_found_by_its_manifest_name() {
        let home = tempfile::tempdir().unwrap();
        let extension_dir = home.path().join("somewhere/extension/dist");
        write(
            &extension_dir.join("manifest.json"),
            r#"{"name": "OpenBrowser Agent Workspace", "version": "0.2.0"}"#,
        );
        let profile = home
            .path()
            .join("Library/Application Support/Google/Chrome/Default");
        let prefs = serde_json::json!({
            "extensions": {"settings": {"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": {
                "path": extension_dir.to_string_lossy(), "location": 4
            }}}
        })
        .to_string();
        write(&profile.join("Secure Preferences"), &prefs);
        assert_eq!(
            discover_extension_ids(home.path(), "macos"),
            vec!["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string()]
        );
    }

    #[test]
    fn a_store_extension_is_found_by_manifest_name() {
        let home = tempfile::tempdir().unwrap();
        let profile = home.path().join(".config/google-chrome/Default");
        write(
            &profile.join("Secure Preferences"),
            r#"{"extensions": {"settings": {"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb": {"manifest": {"name": "OpenBrowser Agent Workspace"}}}}}"#,
        );
        assert_eq!(
            discover_extension_ids(home.path(), "linux"),
            vec!["bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string()]
        );
    }

    #[test]
    fn another_extension_is_never_used() {
        let home = tempfile::tempdir().unwrap();
        let profile = home.path().join(".config/chromium/Default");
        write(
            &profile.join("Preferences"),
            r#"{"extensions": {"settings": {"cccccccccccccccccccccccccccccccc": {"manifest": {"name": "Some Other Extension"}}}}}"#,
        );
        assert!(discover_extension_ids(home.path(), "linux").is_empty());
    }

    #[test]
    fn an_unpacked_extension_is_found_through_its_folder_without_a_stored_name() {
        let home = tempfile::tempdir().unwrap();
        let extension_dir = home.path().join("unpacked");
        write(
            &extension_dir.join("manifest.json"),
            r#"{"name": "OpenBrowser Agent Workspace"}"#,
        );
        let profile = home.path().join(".config/google-chrome/Default");
        let prefs = serde_json::json!({
            "extensions": {"settings": {"dddddddddddddddddddddddddddddddd": {
                "path": extension_dir.to_string_lossy()
            }}}
        })
        .to_string();
        write(&profile.join("Preferences"), &prefs);
        assert_eq!(
            extension_ids_in_profile_dir(&profile),
            vec!["dddddddddddddddddddddddddddddddd".to_string()]
        );
    }

    #[test]
    fn a_store_extension_is_found_through_its_extensions_folder() {
        let home = tempfile::tempdir().unwrap();
        let profile = home.path().join(".config/google-chrome/Default");
        write(
            &profile.join("Extensions/eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee/1.0.0_0/manifest.json"),
            r#"{"name": "OpenBrowser Agent Workspace"}"#,
        );
        write(
            &profile.join("Secure Preferences"),
            r#"{"extensions": {"settings": {"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee": {"path": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee/1.0.0_0"}}}}"#,
        );
        assert_eq!(
            extension_ids_in_profile_dir(&profile),
            vec!["eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".to_string()]
        );
    }

    #[test]
    fn a_previous_native_manifest_supplies_the_extension_id() {
        let home = tempfile::tempdir().unwrap();
        write(
            &home
                .path()
                .join(".config/google-chrome/NativeMessagingHosts/com.openbrowser.broker.json"),
            r#"{"name": "com.openbrowser.broker", "allowed_origins": ["chrome-extension://ffffffffffffffffffffffffffffffff/"], "path": "/opt/openbrowser-native-host", "type": "stdio"}"#,
        );
        assert_eq!(
            discover_extension_ids(home.path(), "linux"),
            vec!["ffffffffffffffffffffffffffffffff".to_string()]
        );
    }

    #[test]
    fn the_broker_runtime_supplies_the_extension_id() {
        let home = tempfile::tempdir().unwrap();
        write(
            &home.path().join(".openbrowser/broker/runtime.json"),
            r#"{"schema_version": 1, "data": {"extension_id": "gggggggggggggggggggggggggggggggg", "pid": 1}}"#,
        );
        assert_eq!(
            discover_extension_ids(home.path(), "macos"),
            vec!["gggggggggggggggggggggggggggggggg".to_string()]
        );
    }

    #[test]
    fn an_invalid_manifest_or_runtime_id_is_ignored() {
        let home = tempfile::tempdir().unwrap();
        write(
            &home
                .path()
                .join(".config/google-chrome/NativeMessagingHosts/com.openbrowser.broker.json"),
            r#"{"allowed_origins": ["chrome-extension://not-a-valid-id/", "https://example.com/"]}"#,
        );
        write(
            &home.path().join(".openbrowser/broker/runtime.json"),
            r#"{"data": {"extension_id": "short"}}"#,
        );
        assert!(discover_extension_ids(home.path(), "linux").is_empty());
    }

    #[test]
    fn a_broken_or_missing_preferences_file_is_skipped() {
        let home = tempfile::tempdir().unwrap();
        let profile = home.path().join(".config/google-chrome/Default");
        write(&profile.join("Preferences"), "{not json");
        assert!(extension_ids_in_profile_dir(&profile).is_empty());
        assert!(extension_ids_in_profile_dir(&home.path().join("missing")).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_browser_folder_is_reported_as_blocked() {
        use std::os::unix::fs::PermissionsExt;
        let home = tempfile::tempdir().unwrap();
        let chrome = home
            .path()
            .join("Library/Application Support/Google/Chrome");
        fs::create_dir_all(&chrome).unwrap();
        fs::set_permissions(&chrome, fs::Permissions::from_mode(0o000)).unwrap();
        let readable = fs::read_dir(&chrome).is_ok();
        if !readable {
            let report = discover_extension_ids_report(home.path(), "macos");
            assert!(report.ids.is_empty());
            assert!(report.blocked_browser_dirs.iter().any(|dir| dir == &chrome));
        }
        let _ = fs::set_permissions(&chrome, fs::Permissions::from_mode(0o755));
    }

    #[test]
    fn browser_roots_are_named_for_every_system() {
        let home = Path::new("/home/user");
        assert!(browser_user_data_dirs(home, "macos")
            .iter()
            .any(|p| p.ends_with("Google/Chrome")));
        assert!(browser_user_data_dirs(home, "linux")
            .iter()
            .any(|p| p.ends_with(".config/google-chrome")));
        assert!(browser_user_data_dirs(home, "windows")
            .iter()
            .any(|p| p.ends_with("Google/Chrome/User Data")));
    }
}
