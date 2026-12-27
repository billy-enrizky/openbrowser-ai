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
