use serde_json::{json, Value};
use std::io::{Read, Write};
use std::process::{Command, Stdio};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_openbrowser-native-host")
}

fn frame_encode(v: &Value) -> Vec<u8> {
    let bytes = serde_json::to_vec(v).unwrap();
    let mut out = (bytes.len() as u32).to_le_bytes().to_vec();
    out.extend_from_slice(&bytes);
    out
}

fn frame_decode<R: Read>(r: &mut R) -> Value {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf).unwrap();
    let len = u32::from_le_bytes(len_buf) as usize;
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).unwrap();
    serde_json::from_slice(&body).unwrap()
}

#[test]
fn print_manifest_origin_pinned_and_rejects_bad_id() {
    let ext_id = "abcdefghijklmnopabcdefghijklmnop";
    let out = Command::new(bin_path())
        .args([
            "--print-manifest",
            "--extension-id",
            ext_id,
            "--binary-path",
            "/usr/local/bin/openbrowser-native-host",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let manifest: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(manifest["name"], "com.openbrowser.broker");
    assert_eq!(manifest["type"], "stdio");
    assert_eq!(
        manifest["allowed_origins"][0],
        format!("chrome-extension://{ext_id}/")
    );

    let bad = Command::new(bin_path())
        .args(["--print-manifest", "--extension-id", "not-valid"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
}

#[test]
fn stdio_4byte_le_framing_handles_ping_capabilities_and_errors() {
    let mut child = Command::new(bin_path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    stdin
        .write_all(&frame_encode(
            &json!({"v": 1, "id": "m1", "type": "native.ping"}),
        ))
        .unwrap();
    stdin
        .write_all(&frame_encode(
            &json!({"v": 1, "id": "m2", "type": "native.capabilities"}),
        ))
        .unwrap();
    stdin
        .write_all(&frame_encode(
            &json!({"v": 2, "id": "m3", "type": "native.ping"}),
        ))
        .unwrap();
    stdin.flush().unwrap();
    drop(stdin);

    let r1 = frame_decode(&mut stdout);
    assert_eq!(r1["type"], "native.ping.ok");
    assert_eq!(r1["payload"]["engine"], "openbrowser-native-host-rust");
    assert_eq!(r1["payload"]["pong"], true);

    let r2 = frame_decode(&mut stdout);
    assert_eq!(r2["type"], "native.capabilities.ok");
    assert_eq!(r2["payload"]["framing"], "chrome-native-messaging-4byte-le");
    assert_eq!(r2["payload"]["supports"]["origin_pinned_manifest"], true);

    let r3 = frame_decode(&mut stdout);
    assert_eq!(r3["type"], "native.ping.error");
    assert_eq!(r3["code"], "invalid_request");

    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn stdio_env_info_loads_zshrc_and_redacts_secrets() {
    let dir = tempfile::tempdir().unwrap();
    let secret = "sk-proj-native-host-secret-999999";
    std::fs::write(
        dir.path().join(".zshrc"),
        format!("export OPENAI_API_KEY=\"{secret}\"\nexport ZSH_NATIVE_TEST=\"loaded-ok\"\n"),
    )
    .unwrap();

    let mut child = Command::new(bin_path())
        .env("OPENBROWSER_BROKER_HOME", dir.path())
        .env("OPENBROWSER_BROKER_SHELL_PROBE", "0")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    stdin
        .write_all(&frame_encode(
            &json!({"v": 1, "id": "e1", "type": "native.env_info"}),
        ))
        .unwrap();
    stdin.flush().unwrap();
    drop(stdin);

    let resp = frame_decode(&mut stdout);
    assert_eq!(resp["type"], "native.env_info.ok");
    let raw_str = resp.to_string();
    assert!(!raw_str.contains(secret));
    assert_eq!(
        resp["payload"]["provider_keys_detected"]["openai"]["detected"],
        true
    );
    let vars = resp["payload"]["variables"].as_array().unwrap();
    assert!(vars
        .iter()
        .any(|v| v["key"] == "ZSH_NATIVE_TEST" && v["value_preview"] == "loaded-ok"));
    assert!(child.wait().unwrap().success());
}

const EXT_ID: &str = "abcdefghijklmnopabcdefghijklmnop";

/// Copies a program so no real broker sits beside it.
fn copy_to(source: &str, dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let target = dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(source, &target).unwrap();
    target
}

/// Spawns a command whose program another test thread may still be writing.
///
/// Linux `execve` returns `ExecutableFileBusy` (ETXTBSY) while any process that
/// forked during the copy still holds the inherited write handle. That child
/// closes it on its own `execve`, so retry briefly instead of failing the test.
fn spawn_after_copy(command: &mut Command) -> std::process::Child {
    for _ in 0..200 {
        match command.spawn() {
            Ok(child) => return child,
            Err(error) if error.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(error) => panic!("could not spawn copied program: {error}"),
        }
    }
    panic!("copied program kept reporting ExecutableFileBusy");
}

/// Asks a host in an empty home folder, with only `programs` on `PATH`, to start the runtime.
fn ensure_runtime(home: &std::path::Path, programs: &std::path::Path) -> Value {
    let host = copy_to(bin_path(), home, "host");
    let mut command = Command::new(host);
    command
        .env("OPENBROWSER_BROKER_HOME", home)
        .env("OPENBROWSER_BROKER_SHELL_PROBE", "0")
        .env("PATH", programs)
        .env_remove("OPENBROWSER_BROKER_BIN")
        .env_remove("OPENBROWSER_BROKER_DATA_DIR")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    let mut child = spawn_after_copy(&mut command);
    // Nothing listens on port 1. The default port can belong to the developer's own broker.
    let request = json!({"v": 1, "id": "m1", "type": "native.ensure_runtime", "payload": {"extension_id": EXT_ID, "port": 1}});
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&frame_encode(&request))
        .unwrap();
    let reply = frame_decode(&mut child.stdout.take().unwrap());
    child.wait().unwrap();
    reply
}

#[test]
fn missing_broker_is_reported_even_when_python_exists() {
    let home = tempfile::tempdir().unwrap();
    let programs = tempfile::tempdir().unwrap();
    copy_to(bin_path(), programs.path(), "python3");
    copy_to(bin_path(), programs.path(), "python");
    let reply = ensure_runtime(home.path(), programs.path());
    assert_eq!(reply["type"], "native.ensure_runtime.error", "{reply}");
    assert_eq!(reply["code"], "runtime_not_installed", "{reply}");
    assert_eq!(reply["error"], "OpenBrowser needs to be installed.");
}

#[test]
fn mac_manifest_reaches_new_and_old_chrome_for_testing() {
    let home = tempfile::tempdir().unwrap();
    let output = Command::new(bin_path())
        .args(["--install-user", "--browser", "chrome-for-testing"])
        .args(["--extension-id", EXT_ID])
        .env("HOME", home.path())
        .output()
        .unwrap();
    assert!(output.status.success());
    if cfg!(target_os = "macos") {
        let base = home.path().join("Library/Application Support/Google");
        for folder in ["ChromeForTesting", "Chrome for Testing"] {
            let manifest = base
                .join(folder)
                .join("NativeMessagingHosts/com.openbrowser.broker.json");
            assert!(manifest.is_file(), "{}", manifest.display());
        }
    }
}

#[test]
fn install_user_keeps_every_extension_id_in_one_manifest() {
    let home = tempfile::tempdir().unwrap();
    let other = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let output = Command::new(bin_path())
        .args(["--install-user", "--browser", "chrome-for-testing"])
        .args(["--extension-id", EXT_ID, "--extension-id", other])
        .env("HOME", home.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        receipt["extension_ids"],
        json!([EXT_ID, other]),
        "receipt: {receipt}"
    );
    let manifest_path = if cfg!(target_os = "macos") {
        home.path()
            .join("Library/Application Support/Google/ChromeForTesting/NativeMessagingHosts/com.openbrowser.broker.json")
    } else if cfg!(target_os = "linux") {
        home.path().join(
            ".config/google-chrome-for-testing/NativeMessagingHosts/com.openbrowser.broker.json",
        )
    } else {
        return;
    };
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(
        manifest["allowed_origins"],
        json!([
            format!("chrome-extension://{EXT_ID}/"),
            format!("chrome-extension://{other}/")
        ]),
        "manifest: {manifest}"
    );
}

#[test]
fn broker_pinned_to_another_extension_is_not_reused() {
    use std::net::TcpListener;
    let home = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let other = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let data_dir = home.path().join(".openbrowser").join("broker");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::write(
        data_dir.join("runtime.json"),
        serde_json::to_string(&json!({
            "schema_version": 1,
            "data": {
                "extension_id": other,
                "host": "127.0.0.1",
                "port": port,
                "pid": std::process::id(),
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let host = copy_to(bin_path(), home.path(), "host");
    let mut command = Command::new(host);
    command
        .env("OPENBROWSER_BROKER_HOME", home.path())
        .env("OPENBROWSER_BROKER_SHELL_PROBE", "0")
        .env_remove("OPENBROWSER_BROKER_BIN")
        .env_remove("OPENBROWSER_BROKER_DATA_DIR")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    let mut child = spawn_after_copy(&mut command);
    let request = json!({"v": 1, "id": "m1", "type": "native.ensure_runtime", "payload": {"extension_id": EXT_ID, "port": port}});
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&frame_encode(&request))
        .unwrap();
    let reply = frame_decode(&mut child.stdout.take().unwrap());
    child.wait().unwrap();
    assert_eq!(reply["type"], "native.ensure_runtime.error", "{reply}");
    assert_eq!(reply["code"], "broker_extension_mismatch", "{reply}");
    drop(listener);
}

#[cfg(unix)]
#[test]
fn broker_that_already_runs_is_reported_at_once() {
    use std::os::unix::fs::PermissionsExt;
    let home = tempfile::tempdir().unwrap();
    let programs = tempfile::tempdir().unwrap();
    let broker = programs.path().join("openbrowser-broker");
    let script =
        "#!/bin/sh\necho 'broker startup failed: another broker is already using /x' >&2\nexit 1\n";
    std::fs::write(&broker, script).unwrap();
    std::fs::set_permissions(&broker, std::fs::Permissions::from_mode(0o755)).unwrap();
    let started = std::time::Instant::now();
    let reply = ensure_runtime(home.path(), programs.path());
    assert_eq!(reply["error"], "OpenBrowser is already running.", "{reply}");
    assert!(started.elapsed() < std::time::Duration::from_secs(4));
}
