//! Chrome Native Messaging manifest for the OpenBrowser broker host.

use crate::protocol::valid_extension_id;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

pub const NATIVE_HOST_NAME: &str = "com.openbrowser.broker";

pub fn build_native_manifest(extension_id: &str, binary_path: &str) -> Result<Value, String> {
    if !valid_extension_id(extension_id) {
        return Err("extension_id must be 32 characters in the range a-p".into());
    }
    let trimmed = binary_path.trim();
    let is_abs = Path::new(trimmed).is_absolute()
        || trimmed.starts_with('/')
        || (trimmed.len() >= 3 && trimmed.as_bytes()[1] == b':');
    if trimmed.is_empty() || !is_abs {
        return Err("binary_path must be an absolute path".into());
    }
    Ok(json!({
        "name": NATIVE_HOST_NAME,
        "description": "OpenBrowser Rust native messaging bridge for local execution broker",
        "path": trimmed,
        "type": "stdio",
        "allowed_origins": [format!("chrome-extension://{extension_id}/")]
    }))
}

pub fn native_manifest_dirs(home: &Path, platform: &str, browser: &str) -> Vec<PathBuf> {
    let want = |name: &str| browser == "all" || browser.eq_ignore_ascii_case(name);
    let mut dirs = Vec::new();
    match platform {
        "darwin" | "macos" => {
            let base = home.join("Library/Application Support");
            if want("chrome") {
                dirs.push(base.join("Google/Chrome/NativeMessagingHosts"));
            }
            if want("chrome-for-testing") {
                // Chrome for Testing 146 and later, then earlier versions.
                dirs.push(base.join("Google/ChromeForTesting/NativeMessagingHosts"));
                dirs.push(base.join("Google/Chrome for Testing/NativeMessagingHosts"));
            }
            if want("chromium") {
                dirs.push(base.join("Chromium/NativeMessagingHosts"));
            }
            if want("brave") {
                dirs.push(base.join("BraveSoftware/Brave-Browser/NativeMessagingHosts"));
            }
            if want("edge") {
                dirs.push(base.join("Microsoft Edge/NativeMessagingHosts"));
            }
        }
        "windows" => {
            dirs.push(home.join("AppData/Local/OpenBrowser/NativeMessagingHosts"));
        }
        _ => {
            let base = home.join(".config");
            if want("chrome") {
                dirs.push(base.join("google-chrome/NativeMessagingHosts"));
            }
            if want("chrome-for-testing") {
                dirs.push(base.join("google-chrome-for-testing/NativeMessagingHosts"));
            }
            if want("chromium") {
                dirs.push(base.join("chromium/NativeMessagingHosts"));
            }
            if want("brave") {
                dirs.push(base.join("BraveSoftware/Brave-Browser/NativeMessagingHosts"));
            }
            if want("edge") {
                dirs.push(base.join("microsoft-edge/NativeMessagingHosts"));
            }
        }
    }
    dirs
}

/// Writes the native messaging manifest into each standard folder and, on Windows, points the
/// Chrome, Chromium, Brave and Edge registry keys at the first manifest. Returns the manifest
/// paths that were written.
pub fn install_user_manifests(
    extension_id: &str,
    binary_path: &str,
    home: &Path,
    platform: &str,
    browser: &str,
) -> Result<Vec<String>, String> {
    let manifest = build_native_manifest(extension_id, binary_path)?;
    let text = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())? + "\n";
    let mut installed: Vec<String> = Vec::new();
    for dir in native_manifest_dirs(home, platform, browser) {
        let _ = fs::create_dir_all(&dir);
        let target = dir.join(format!("{NATIVE_HOST_NAME}.json"));
        if fs::write(&target, &text).is_ok() {
            installed.push(target.to_string_lossy().to_string());
        }
    }
    #[cfg(windows)]
    if platform == "windows" {
        use std::process::{Command, Stdio};
        if let Some(first_manifest) = installed.first() {
            for (name, key) in [
                (
                    "chrome",
                    format!(r"HKCU\Software\Google\Chrome\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
                ),
                (
                    "chromium",
                    format!(r"HKCU\Software\Chromium\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
                ),
                (
                    "brave",
                    format!(
                        r"HKCU\Software\BraveSoftware\Brave-Browser\NativeMessagingHosts\{NATIVE_HOST_NAME}"
                    ),
                ),
                (
                    "edge",
                    format!(
                        r"HKCU\Software\Microsoft\Edge\NativeMessagingHosts\{NATIVE_HOST_NAME}"
                    ),
                ),
            ] {
                if browser == "all" || browser.eq_ignore_ascii_case(name) {
                    let _ = Command::new("reg")
                        .args([
                            "add",
                            &key,
                            "/ve",
                            "/t",
                            "REG_SZ",
                            "/d",
                            first_manifest,
                            "/f",
                        ])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                }
            }
        }
    }
    let _ = platform;
    Ok(installed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_pins_the_extension_origin() {
        let m = build_native_manifest(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "/usr/local/bin/openbrowser-native-host",
        )
        .unwrap();
        assert_eq!(
            m["allowed_origins"][0],
            "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"
        );
        assert!(build_native_manifest("bad-id", "/usr/local/bin/openbrowser-native-host").is_err());
        assert!(
            build_native_manifest("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "relative/path").is_err()
        );
    }

    #[test]
    fn installs_a_manifest_into_the_standard_folders() {
        let home = tempfile::tempdir().unwrap();
        let paths = install_user_manifests(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "/opt/openbrowser/openbrowser-native-host",
            home.path(),
            "linux",
            "all",
        )
        .unwrap();
        assert!(
            paths
                .iter()
                .any(|p| p
                    .ends_with("google-chrome/NativeMessagingHosts/com.openbrowser.broker.json"))
        );
        let text = fs::read_to_string(
            home.path()
                .join(".config/google-chrome/NativeMessagingHosts/com.openbrowser.broker.json"),
        )
        .unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["name"], NATIVE_HOST_NAME);
        assert_eq!(
            value["allowed_origins"][0],
            "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"
        );
    }
}
