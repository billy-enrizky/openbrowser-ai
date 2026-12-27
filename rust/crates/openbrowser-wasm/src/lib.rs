//! WebAssembly core compiled to `wasm32-unknown-unknown` for the OpenBrowser Chrome MV3 extension.
//!
//! Exposes a zero-dependency linear-memory JSON ABI (`ob_alloc`, `ob_dealloc`, `ob_dispatch`)
//! so all extension policy validation, atomic harness switching, tab scope/audit sanitization,
//! board layout movement, MCP diff preview, secret redaction, and remote route validation
//! execute in Rust without requiring `'unsafe-eval'` or remote code.

use openbrowser_broker_core::capabilities::{
    atomic_switch_harness_with_profile, intersect_permission_mode, resolve_selection_with_profile,
    validate_run_prompt, HarnessCapability, ProviderCapability, Selection,
};
use openbrowser_broker_core::git_policy::{
    is_protected_branch, is_secret_filename, validate_git_write_action, GitWriteGuardInput,
};
use openbrowser_broker_core::protocol::{
    broker_error_guidance, canonical_json, digest_value, valid_extension_id, validate_broker_url,
    PROTOCOL_VERSION,
};
use openbrowser_broker_core::redaction::Redactor;
use openbrowser_broker_core::remote_policy::validate_remote_route;
use openbrowser_broker_core::settings_mcp::{
    allowlisted_mcp_relative_path, compute_mcp_json_diff, BrokerPreferences,
};
use openbrowser_broker_core::tab_audit::{
    close_requires_confirmation, sanitize_url_to_origin, validate_tab_action_record,
    validate_tab_scope, TabGrantTuple,
};
use openbrowser_broker_core::workspace_stores::{
    apply_board_move, validate_contained_relative_path, BoardMoveCommand, BoardState,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Dispatches a JSON request `{"op": "...", "params": {...}}` and returns a JSON response
/// `{"ok": true, "result": ...}` or `{"ok": false, "error": "..."}`.
pub fn dispatch_json(raw: &str) -> String {
    let parsed: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(err) => {
            return serde_json::to_string(&json!({
                "ok": false,
                "error": format!("invalid JSON request: {err}"),
            }))
            .unwrap()
        }
    };
    let op = parsed.get("op").and_then(Value::as_str).unwrap_or("");
    let params = parsed.get("params").cloned().unwrap_or_else(|| json!({}));

    let envelope = match dispatch_inner(op, params) {
        Ok(value) => json!({"ok": true, "result": value}),
        Err(error) => json!({"ok": false, "error": error}),
    };
    serde_json::to_string(&envelope)
        .unwrap_or_else(|_| r#"{"ok":false,"error":"serialize failed"}"#.into())
}

fn dispatch_inner(op: &str, params: Value) -> Result<Value, String> {
    match op {
        "core.info" => Ok(json!({
            "engine": "openbrowser-wasm-rust",
            "protocol_version": PROTOCOL_VERSION,
            "crate_version": env!("CARGO_PKG_VERSION"),
            "state_machines": "EX01-EX40",
        })),
        "protocol.canonical" => Ok(Value::String(canonical_json(&params))),
        "protocol.digest" => Ok(Value::String(digest_value(&params))),
        "protocol.validate_broker_url" => {
            let url = params.get("url").and_then(Value::as_str).unwrap_or("");
            let allow_remote = params
                .get("allow_remote_wss")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            validate_broker_url(url, allow_remote).map(Value::String)
        }
        "protocol.valid_extension_id" => {
            let id = params
                .get("extension_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            Ok(Value::Bool(valid_extension_id(id)))
        }
        "protocol.error_guidance" => {
            let code = params.get("code").and_then(Value::as_str).unwrap_or("");
            serde_json::to_value(broker_error_guidance(code)).map_err(|e| e.to_string())
        }
        "redaction.redact_value" => {
            let mut redactor = Redactor::new();
            if let Some(secrets) = params.get("secrets").and_then(Value::as_array) {
                for s in secrets {
                    if let Some(txt) = s.as_str() {
                        redactor.add_secret(txt);
                    }
                }
            }
            let target = params.get("value").cloned().unwrap_or(Value::Null);
            Ok(redactor.redact_value(&target))
        }
        "capabilities.atomic_switch" => {
            let harnesses: Vec<HarnessCapability> = serde_json::from_value(
                params
                    .get("harnesses")
                    .cloned()
                    .unwrap_or_else(|| json!([])),
            )
            .map_err(|e| format!("invalid harnesses: {e}"))?;
            let providers: BTreeMap<String, ProviderCapability> = serde_json::from_value(
                params
                    .get("providers")
                    .cloned()
                    .unwrap_or_else(|| json!({})),
            )
            .map_err(|e| format!("invalid providers: {e}"))?;
            let previous: Option<Selection> = match params.get("previous") {
                Some(v) if !v.is_null() => Some(
                    serde_json::from_value(v.clone())
                        .map_err(|e| format!("invalid previous: {e}"))?,
                ),
                _ => None,
            };
            let target = params
                .get("target_harness_id")
                .and_then(Value::as_str)
                .ok_or_else(|| "target_harness_id is required".to_string())?;
            let preferred_profile = params.get("preferred_profile").and_then(Value::as_str);
            let preferred_model = params.get("preferred_model").and_then(Value::as_str);
            let preferred_effort = params.get("preferred_effort").and_then(Value::as_str);
            let preferred_permission = params.get("preferred_permission").and_then(Value::as_str);
            let permission_ceiling = params.get("permission_ceiling").and_then(Value::as_str);
            let switched = atomic_switch_harness_with_profile(
                &harnesses,
                &providers,
                previous.as_ref(),
                target,
                preferred_profile,
                preferred_model,
                preferred_effort,
                preferred_permission,
                permission_ceiling,
            )?;
            serde_json::to_value(switched).map_err(|e| e.to_string())
        }
        "capabilities.resolve" => {
            let harnesses: Vec<HarnessCapability> = serde_json::from_value(
                params
                    .get("harnesses")
                    .cloned()
                    .unwrap_or_else(|| json!([])),
            )
            .map_err(|e| format!("invalid harnesses: {e}"))?;
            let providers: BTreeMap<String, ProviderCapability> = serde_json::from_value(
                params
                    .get("providers")
                    .cloned()
                    .unwrap_or_else(|| json!({})),
            )
            .map_err(|e| format!("invalid providers: {e}"))?;
            let h = params
                .get("harness_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let prof = params.get("profile_id").and_then(Value::as_str);
            let m = params.get("model_id").and_then(Value::as_str).unwrap_or("");
            let e = params
                .get("effort_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let p = params
                .get("permission_mode")
                .and_then(Value::as_str)
                .unwrap_or("");
            let res = resolve_selection_with_profile(&harnesses, &providers, h, prof, m, e, p)?;
            serde_json::to_value(res).map_err(|err| err.to_string())
        }
        "capabilities.intersect_permission" => {
            let parent = params.get("parent").and_then(Value::as_str).unwrap_or("");
            let requested = params
                .get("requested")
                .and_then(Value::as_str)
                .unwrap_or("");
            intersect_permission_mode(parent, requested).map(Value::String)
        }
        "capabilities.validate_prompt" => {
            let prompt = params.get("prompt").and_then(Value::as_str).unwrap_or("");
            validate_run_prompt(prompt).map(|_| Value::Bool(true))
        }
        "tab.sanitize_origin" => {
            let url = params.get("url").and_then(Value::as_str);
            Ok(sanitize_url_to_origin(url)
                .map(Value::String)
                .unwrap_or(Value::Null))
        }
        "tab.validate_scope" => {
            let grant: TabGrantTuple =
                serde_json::from_value(params.get("grant").cloned().unwrap_or(Value::Null))
                    .map_err(|e| format!("invalid grant: {e}"))?;
            let current: TabGrantTuple =
                serde_json::from_value(params.get("current").cloned().unwrap_or(Value::Null))
                    .map_err(|e| format!("invalid current: {e}"))?;
            validate_tab_scope(&grant, &current).map(|_| Value::Bool(true))
        }
        "tab.validate_audit_record" => {
            let record = params.get("record").cloned().unwrap_or(Value::Null);
            let conn_origin = params
                .get("connection_origin")
                .and_then(Value::as_str)
                .unwrap_or("");
            let now_ms = params.get("now_ms").and_then(Value::as_i64).unwrap_or(0);
            validate_tab_action_record(&record, conn_origin, now_ms)
                .map_err(|e| e.to_string())
                .and_then(|v| serde_json::to_value(v).map_err(|e| e.to_string()))
        }
        "tab.close_requires_confirmation" => {
            let same_turn = params
                .get("created_in_same_turn")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let empty_loading = params
                .get("is_empty_or_loading")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Ok(Value::Bool(close_requires_confirmation(
                same_turn,
                empty_loading,
            )))
        }
        "board.apply_move" => {
            let state: BoardState =
                serde_json::from_value(params.get("state").cloned().unwrap_or(Value::Null))
                    .map_err(|e| format!("invalid board state: {e}"))?;
            let cmd: BoardMoveCommand =
                serde_json::from_value(params.get("command").cloned().unwrap_or(Value::Null))
                    .map_err(|e| format!("invalid board move command: {e}"))?;
            apply_board_move(&state, &cmd)
                .and_then(|next| serde_json::to_value(next).map_err(|e| e.to_string()))
        }
        "settings.validate_patch" => {
            let mut prefs: BrokerPreferences =
                serde_json::from_value(params.get("current").cloned().unwrap_or_else(|| {
                    serde_json::to_value(BrokerPreferences::default()).unwrap()
                }))
                .map_err(|e| format!("invalid current preferences: {e}"))?;
            let patch = params.get("patch").cloned().unwrap_or_else(|| json!({}));
            prefs.apply_patch(&patch)?;
            serde_json::to_value(prefs).map_err(|e| e.to_string())
        }
        "mcp.diff_preview" => {
            let harness_id = params
                .get("harness_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let relative_path = params
                .get("relative_path")
                .and_then(Value::as_str)
                .unwrap_or("");
            allowlisted_mcp_relative_path(harness_id, relative_path)?;
            let existing = params.get("existing").cloned().unwrap_or_else(|| json!({}));
            let updates: Map<String, Value> = params
                .get("updates")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let remove: Vec<String> = params
                .get("remove")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let redactor = Redactor::new();
            let (preview, _) = compute_mcp_json_diff(
                harness_id,
                relative_path,
                &existing,
                &updates,
                &remove,
                &redactor,
            )?;
            serde_json::to_value(preview).map_err(|e| e.to_string())
        }
        "git.validate_write" => {
            let input: GitWriteGuardInput = serde_json::from_value(params)
                .map_err(|e| format!("invalid git guard input: {e}"))?;
            validate_git_write_action(&input).map(|_| Value::Bool(true))
        }
        "git.is_protected_branch" => {
            let branch = params.get("branch").and_then(Value::as_str).unwrap_or("");
            Ok(Value::Bool(is_protected_branch(branch)))
        }
        "git.is_secret_filename" => {
            let path = params.get("path").and_then(Value::as_str).unwrap_or("");
            Ok(Value::Bool(is_secret_filename(path)))
        }
        "editor.validate_path" => {
            let path = params.get("path").and_then(Value::as_str).unwrap_or("");
            validate_contained_relative_path(path).map(Value::String)
        }
        "remote.validate_route" => {
            let route = params
                .get("route_url")
                .and_then(Value::as_str)
                .unwrap_or("");
            let pin = params.get("tls_pin_sha256").and_then(Value::as_str);
            let opt_in = params
                .get("remote_opt_in")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let fallback = params
                .get("fallback_to_loopback")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            validate_remote_route(route, pin, opt_in, fallback).map(Value::String)
        }
        _ => Err(format!("unknown wasm op: {op}")),
    }
}

// --- Linear-memory C ABI for Chrome MV3 WebAssembly ---

#[no_mangle]
pub extern "C" fn ob_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len.max(1));
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Frees a buffer returned by `ob_alloc` or `ob_dispatch`.
///
/// # Safety
/// `ptr` must come from one of those functions with the same `len`, and must not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn ob_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        let _ = Vec::from_raw_parts(ptr, 0, len.max(1));
    }
}

/// Dispatches UTF-8 JSON bytes at `(ptr, len)`.
/// Returns a packed u64: high 32 bits = response pointer, low 32 bits = response length.
/// Caller frees the returned buffer with `ob_dealloc(out_ptr, out_len)`.
///
/// # Safety
/// `ptr` must point to `len` readable bytes, or be null.
#[no_mangle]
pub unsafe extern "C" fn ob_dispatch(ptr: *const u8, len: usize) -> u64 {
    let input = if ptr.is_null() || len == 0 {
        ""
    } else {
        let slice = std::slice::from_raw_parts(ptr, len);
        std::str::from_utf8(slice).unwrap_or("")
    };
    let output = dispatch_json(input);
    let mut bytes = output.into_bytes();
    bytes.shrink_to_fit();
    let out_len = bytes.len() as u64;
    let out_ptr = bytes.as_mut_ptr() as u64;
    std::mem::forget(bytes);
    (out_ptr << 32) | (out_len & 0xffff_ffff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_dispatch_info_and_url_validation() {
        let info: Value = serde_json::from_str(&dispatch_json(r#"{"op":"core.info"}"#)).unwrap();
        assert_eq!(info["ok"], true);
        assert_eq!(info["result"]["engine"], "openbrowser-wasm-rust");

        let bad_url: Value = serde_json::from_str(&dispatch_json(
            r#"{"op":"protocol.validate_broker_url","params":{"url":"ws://127.0.0.1:8765/?token=leak"}}"#,
        ))
        .unwrap();
        assert_eq!(bad_url["ok"], false);
    }
}
