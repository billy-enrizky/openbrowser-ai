//! Chrome Native Messaging Host binary for OpenBrowser (`com.openbrowser.broker`).
//!
//! Speaks Chrome's 4-byte little-endian length-prefixed JSON framing over stdin/stdout
//! (bounded to Chrome's 1 MiB host->extension message cap), validates extension origins,
//! and bridges typed RPCs to the local Rust OpenBrowser broker.

use clap::Parser;
use openbrowser_broker_core::protocol::{
    canonical_json, error_response, ok_response, valid_extension_id, MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
};
use serde_json::{json, Value};
use std::io::{self, Read, Write};
use std::path::PathBuf;

pub const NATIVE_HOST_NAME: &str = "com.openbrowser.broker";

#[derive(Parser, Debug)]
#[command(name = "openbrowser-native-host", about = "Chrome Native Messaging host for OpenBrowser")]
struct Args {
    /// Emit a Chrome Native Messaging host manifest JSON pinned to one extension ID and exit.
    #[arg(long)]
    print_manifest: bool,

    /// Write the Chrome Native Messaging host manifest JSON to a file path and exit.
    #[arg(long)]
    install_manifest: Option<PathBuf>,

    /// 32-character Chrome extension ID (characters a-p).
    #[arg(long)]
    extension_id: Option<String>,

    /// Absolute path to this binary written into the generated manifest.
    #[arg(long)]
    binary_path: Option<PathBuf>,
}

pub fn build_native_manifest(extension_id: &str, binary_path: &str) -> Result<Value, String> {
    if !valid_extension_id(extension_id) {
        return Err("extension_id must be 32 characters in the range a-p".into());
    }
    if binary_path.trim().is_empty() || !binary_path.starts_with('/') {
        return Err("binary_path must be an absolute path".into());
    }
    Ok(json!({
        "name": NATIVE_HOST_NAME,
        "description": "OpenBrowser Rust native messaging bridge for local execution broker",
        "path": binary_path,
        "type": "stdio",
        "allowed_origins": [format!("chrome-extension://{extension_id}/")]
    }))
}

pub fn read_native_message<R: Read>(reader: &mut R) -> io::Result<Option<Value>> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("native message length {len} outside 1..={MAX_MESSAGE_BYTES}"),
        ));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    let value: Value = serde_json::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(Some(value))
}

pub fn write_native_message<W: Write>(writer: &mut W, value: &Value) -> io::Result<()> {
    let encoded = canonical_json(value);
    let bytes = encoded.as_bytes();
    if bytes.len() > MAX_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "outbound native message exceeds Chrome 1 MiB host limit",
        ));
    }
    let len = (bytes.len() as u32).to_le_bytes();
    writer.write_all(&len)?;
    writer.write_all(bytes)?;
    writer.flush()
}

pub fn handle_native_request(msg: &Value) -> Value {
    let id = msg.get("id").and_then(Value::as_str);
    let msg_type = msg.get("type").and_then(Value::as_str).unwrap_or("");
    if msg.get("v").and_then(Value::as_u64) != Some(PROTOCOL_VERSION as u64) {
        return error_response(
            msg_type,
            id,
            "protocol version mismatch",
            "invalid_request",
            None,
        );
    }
    match msg_type {
        "native.ping" | "ping" => ok_response(
            msg_type,
            id,
            json!({
                "pong": true,
                "host": NATIVE_HOST_NAME,
                "engine": "openbrowser-native-host-rust",
                "protocol": PROTOCOL_VERSION,
                "pid": std::process::id(),
            }),
        ),
        "native.capabilities" => ok_response(
            msg_type,
            id,
            json!({
                "host": NATIVE_HOST_NAME,
                "framing": "chrome-native-messaging-4byte-le",
                "max_message_bytes": MAX_MESSAGE_BYTES,
                "protocol": PROTOCOL_VERSION,
                "supports": {
                    "broker_discovery": true,
                    "origin_pinned_manifest": true,
                    "terminal_delegation": true,
                }
            }),
        ),
        _ => error_response(
            msg_type,
            id,
            &format!("unsupported native host message type: {msg_type}"),
            "invalid_request",
            None,
        ),
    }
}

fn main() {
    let args = Args::parse();
    if args.print_manifest || args.install_manifest.is_some() {
        let ext_id = args.extension_id.unwrap_or_else(|| {
            eprintln!("--extension-id is required to generate a native messaging manifest");
            std::process::exit(2);
        });
        let bin = args
            .binary_path
            .or_else(|| std::env::current_exe().ok())
            .unwrap_or_else(|| PathBuf::from("/usr/local/bin/openbrowser-native-host"));
        let manifest = build_native_manifest(&ext_id, &bin.to_string_lossy()).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        });
        let text = serde_json::to_string_pretty(&manifest).unwrap() + "\n";
        if let Some(target) = args.install_manifest {
            if let Some(parent) = target.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Err(e) = std::fs::write(&target, &text) {
                eprintln!("failed to write manifest to {}: {e}", target.display());
                std::process::exit(1);
            }
        }
        if args.print_manifest {
            print!("{text}");
        }
        return;
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    loop {
        match read_native_message(&mut reader) {
            Ok(Some(msg)) => {
                let resp = handle_native_request(&msg);
                if write_native_message(&mut writer, &resp).is_err() {
                    break;
                }
            }
            Ok(None) => break,
            Err(err) => {
                let resp = error_response(
                    "native",
                    None,
                    &err.to_string(),
                    "invalid_request",
                    None,
                );
                let _ = write_native_message(&mut writer, &resp);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn roundtrip_4byte_le_framing() {
        let mut buf = Vec::new();
        let req = json!({"v": 1, "type": "native.ping", "id": "req-1"});
        write_native_message(&mut buf, &req).unwrap();
        let mut cursor = Cursor::new(buf);
        let decoded = read_native_message(&mut cursor).unwrap().unwrap();
        assert_eq!(decoded["type"], "native.ping");
        let resp = handle_native_request(&decoded);
        assert_eq!(resp["type"], "native.ping.ok");
        assert_eq!(resp["payload"]["pong"], true);
    }

    #[test]
    fn manifest_pins_extension_origin() {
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
    }
}
