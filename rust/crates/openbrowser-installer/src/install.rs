//! Places the broker and the native host and writes the native messaging manifest.

use openbrowser_broker_core::native_manifest::install_user_manifests;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

pub const BROKER_BINARY: &str = "openbrowser-broker";
pub const NATIVE_HOST_BINARY: &str = "openbrowser-native-host";
pub const BROWSER_TARGET: &str = "all";

pub struct Binaries {
    pub broker: Vec<u8>,
    pub native_host: Vec<u8>,
}

pub struct InstallReport {
    pub install_dir: PathBuf,
    pub broker: PathBuf,
    pub native_host: PathBuf,
    pub extension_ids: Vec<String>,
    pub manifests: Vec<String>,
}

impl InstallReport {
    pub fn to_json(&self) -> Value {
        json!({
            "ok": true,
            "install_dir": self.install_dir.to_string_lossy(),
            "broker": self.broker.to_string_lossy(),
            "native_host": self.native_host.to_string_lossy(),
            "extension_ids": self.extension_ids,
            "manifests": self.manifests,
        })
    }
}

pub fn exe_name(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

pub fn default_install_dir(home: &Path, platform: &str) -> PathBuf {
    if platform == "windows" {
        home.join("AppData/Local/OpenBrowser/bin")
    } else {
        home.join(".openbrowser/bin")
    }
}

pub fn install(
    dir: &Path,
    binaries: &Binaries,
    extension_ids: &[String],
    home: &Path,
    platform: &str,
) -> Result<InstallReport, String> {
    if extension_ids.is_empty() {
        return Err("an extension id is needed to write the native messaging manifest".into());
    }
    let dir = absolute_path(dir);
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    let broker = dir.join(exe_name(BROKER_BINARY));
    let native_host = dir.join(exe_name(NATIVE_HOST_BINARY));
    write_executable(&broker, &binaries.broker)?;
    write_executable(&native_host, &binaries.native_host)?;
    let host_string = native_host.to_string_lossy().to_string();
    // One manifest file lists every extension id: earlier installs wrote the file once per id,
    // so the last id overwrote the rest and the loaded extension was refused with "forbidden".
    let manifests =
        install_user_manifests(extension_ids, &host_string, home, platform, BROWSER_TARGET)
            .map_err(|e| format!("failed to write the native messaging manifest: {e}"))?;
    if manifests.is_empty() {
        return Err("no manifest folder could be written".into());
    }
    Ok(InstallReport {
        install_dir: dir,
        broker,
        native_host,
        extension_ids: extension_ids.to_vec(),
        manifests,
    })
}

fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|dir| dir.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

fn write_executable(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes).map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("failed to set permissions on {}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to place {}: {e}", path.display())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn binaries() -> Binaries {
        Binaries {
            broker: b"broker-bytes".to_vec(),
            native_host: b"host-bytes".to_vec(),
        }
    }

    #[test]
    fn install_writes_both_binaries_and_the_manifest() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join(".openbrowser/bin");
        let ids = vec!["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string()];
        let report = install(&dir, &binaries(), &ids, home.path(), "linux").unwrap();
        assert_eq!(fs::read(&report.broker).unwrap(), b"broker-bytes");
        assert_eq!(fs::read(&report.native_host).unwrap(), b"host-bytes");
        assert_eq!(report.extension_ids, ids);
        assert!(report.manifests.iter().any(|p| Path::new(p)
            .ends_with("google-chrome/NativeMessagingHosts/com.openbrowser.broker.json")));
        let manifest: Value =
            serde_json::from_str(&fs::read_to_string(&report.manifests[0]).unwrap()).unwrap();
        assert_eq!(
            manifest["allowed_origins"][0],
            "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"
        );
        assert_eq!(
            manifest["path"],
            report.native_host.to_string_lossy().as_ref()
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&report.native_host)
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0);
            let broker_mode = fs::metadata(&report.broker).unwrap().permissions().mode();
            assert_ne!(broker_mode & 0o111, 0);
        }
    }

    #[test]
    fn install_refuses_without_an_extension_id() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join("bin");
        assert!(install(&dir, &binaries(), &[], home.path(), "linux").is_err());
        assert!(!dir.exists());
    }

    #[test]
    fn install_writes_the_mac_folders_for_every_browser() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join("bin");
        let ids = vec!["bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string()];
        let report = install(&dir, &binaries(), &ids, home.path(), "macos").unwrap();
        assert!(report.manifests.iter().any(|p| Path::new(p)
            .ends_with("Google/Chrome/NativeMessagingHosts/com.openbrowser.broker.json")));
        assert!(report.manifests.iter().any(|p| Path::new(p).ends_with(
            "Google/Chrome for Testing/NativeMessagingHosts/com.openbrowser.broker.json"
        )));
        assert!(report
            .manifests
            .iter()
            .any(|p| Path::new(p)
                .ends_with("Chromium/NativeMessagingHosts/com.openbrowser.broker.json")));
    }

    #[test]
    fn install_keeps_two_extension_ids_in_one_manifest() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join("bin");
        let ids = vec![
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string(),
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(),
        ];
        let report = install(&dir, &binaries(), &ids, home.path(), "linux").unwrap();
        let text = fs::read_to_string(&report.manifests[0]).unwrap();
        let manifest: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            manifest["allowed_origins"],
            serde_json::json!([
                "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/",
                "chrome-extension://bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/"
            ])
        );
        assert_eq!(report.extension_ids.len(), 2);
        // Every written manifest carries both origins, not only the last id.
        for path in &report.manifests {
            let value: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
            assert_eq!(
                value["allowed_origins"].as_array().unwrap().len(),
                2,
                "{path}"
            );
        }
    }
}
