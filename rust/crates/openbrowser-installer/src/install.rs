//! Places the broker and the native host and writes the native messaging manifest.

use openbrowser_broker_core::broker_process::stop_broker;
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
    /// True when a program that ran from the old files was stopped, so the next start uses the new files.
    pub stopped_old_program: bool,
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
            "stopped_old_program": self.stopped_old_program,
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
    // A program keeps running from the file it started from, so the new files would not run until
    // someone restarted it. Stop it now: the extension starts the new one when the page asks.
    let stopped_old_program = stop_running_program(home);
    Ok(InstallReport {
        install_dir: dir,
        broker,
        native_host,
        extension_ids: extension_ids.to_vec(),
        manifests,
        stopped_old_program,
    })
}

/// Stops the OpenBrowser program that `runtime.json` names, when it is still one. Returns true when
/// one was stopped. A missing or unreadable file, a pid that is another program, and an address that
/// stays busy all return false and change nothing else.
pub fn stop_running_program(home: &Path) -> bool {
    let path = home.join(".openbrowser/broker/runtime.json");
    let Ok(text) = fs::read_to_string(&path) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let data = root.get("data").unwrap_or(&root);
    let Some(pid) = data
        .get("pid")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
    else {
        return false;
    };
    let host = data
        .get("host")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1");
    // Only a program on this computer: a host that is not loopback is never stopped from here.
    if !matches!(host, "127.0.0.1" | "localhost" | "::1") {
        return false;
    }
    let Some(port) = data
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|value| u16::try_from(value).ok())
    else {
        return false;
    };
    stop_broker(pid, host, port)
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

    fn write_runtime(home: &Path, pid: u32, port: u16, host: &str) {
        let dir = home.join(".openbrowser/broker");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("runtime.json"),
            json!({"schema_version": 1, "data": {"pid": pid, "host": host, "port": port}})
                .to_string(),
        )
        .unwrap();
    }

    #[test]
    fn no_runtime_file_stops_nothing() {
        let home = tempfile::tempdir().unwrap();
        assert!(!stop_running_program(home.path()));
    }

    #[test]
    fn a_runtime_file_that_names_another_program_stops_nothing() {
        let home = tempfile::tempdir().unwrap();
        write_runtime(home.path(), std::process::id(), 1, "127.0.0.1");
        assert!(!stop_running_program(home.path()));
    }

    #[test]
    fn a_program_on_another_host_is_never_stopped() {
        let home = tempfile::tempdir().unwrap();
        write_runtime(home.path(), std::process::id(), 8765, "10.0.0.5");
        assert!(!stop_running_program(home.path()));
    }

    #[test]
    fn a_broken_runtime_file_stops_nothing() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join(".openbrowser/broker");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("runtime.json"), "{not json").unwrap();
        assert!(!stop_running_program(home.path()));
    }

    #[cfg(unix)]
    #[test]
    fn install_stops_the_old_program_and_says_so() {
        use std::process::Command;
        let home = tempfile::tempdir().unwrap();
        let fake = home.path().join("openbrowser-broker");
        fs::write(&fake, "while true; do sleep 1; done\n").unwrap();
        let mut child = Command::new("/bin/sh").arg(&fake).spawn().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        write_runtime(home.path(), child.id(), 1, "127.0.0.1");
        let dir = home.path().join(".openbrowser/bin");
        let ids = vec!["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string()];
        let report = install(&dir, &binaries(), &ids, home.path(), "linux").unwrap();
        // Wait with a limit: when the install fails to stop the program, the test fails at once
        // instead of waiting for a program that never ends.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let ended = loop {
            if child.try_wait().unwrap().is_some() {
                break true;
            }
            if std::time::Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        assert!(ended, "the old program was still running after the install");
        assert!(report.stopped_old_program);
        assert_eq!(report.to_json()["stopped_old_program"], true);
    }

    #[test]
    fn install_with_no_old_program_says_so() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join(".openbrowser/bin");
        let ids = vec!["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string()];
        let report = install(&dir, &binaries(), &ids, home.path(), "linux").unwrap();
        assert!(!report.stopped_old_program);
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
