//! Finds the Chrome extension id of OpenBrowser in the local browser profiles.

use openbrowser_broker_core::protocol::valid_extension_id;
use serde_json::Value;
use std::fs;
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

/// Every OpenBrowser extension id in the browser profiles under `home`, plus the store id.
pub fn discover_extension_ids(home: &Path, platform: &str) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    for root in browser_user_data_dirs(home, platform) {
        let Ok(entries) = fs::read_dir(&root) else {
            continue;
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
    if let Some(id) = STORE_EXTENSION_ID {
        if valid_extension_id(id) {
            push_unique(&mut ids, id.to_string());
        }
    }
    ids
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
    fn a_broken_or_missing_preferences_file_is_skipped() {
        let home = tempfile::tempdir().unwrap();
        let profile = home.path().join(".config/google-chrome/Default");
        write(&profile.join("Preferences"), "{not json");
        assert!(extension_ids_in_profile_dir(&profile).is_empty());
        assert!(extension_ids_in_profile_dir(&home.path().join("missing")).is_empty());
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
