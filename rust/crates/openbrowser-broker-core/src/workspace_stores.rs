use crate::protocol::sha256_hex;
use crate::redaction::Redactor;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAX_ARTIFACT_BYTES: usize = 5 * 1024 * 1024;
pub const ALLOWED_PLUGIN_CAPABILITIES: &[&str] = &[
    "read_project_files",
    "list_links",
    "emit_notification",
    "register_command",
    "format_diff",
];

/// EX33: Containment check for editor/notes relative paths.
pub fn validate_contained_relative_path(relative: &str) -> Result<String, String> {
    if relative.trim().is_empty() || relative.contains('\0') {
        return Err("path_traversal_save: empty or NUL path".into());
    }
    if relative.starts_with('/') || relative.starts_with('\\') {
        return Err("path_traversal_save: absolute paths are forbidden".into());
    }
    for segment in relative.split(['/', '\\']) {
        if segment == ".." {
            return Err("path_traversal_save: parent traversal '..' is forbidden".into());
        }
    }
    Ok(relative.replace('\\', "/"))
}

/// EX33: Verifies explicit write approval and optimistic concurrency hash before saving an edited file.
pub fn verify_editor_save(
    relative_path: &str,
    explicit_approval: bool,
    expected_base_sha256: &str,
    current_disk_content: &[u8],
    is_symlink_escape: bool,
) -> Result<(), String> {
    validate_contained_relative_path(relative_path)?;
    if is_symlink_escape {
        return Err("symlink_escape_save: resolved path escapes approved root".into());
    }
    if !explicit_approval {
        return Err("save_without_approval: writing project files requires write approval".into());
    }
    let actual_sha = sha256_hex(current_disk_content);
    if actual_sha != expected_base_sha256 {
        return Err(format!(
            "overwrite_external_edit: file changed externally (expected {expected_base_sha256}, actual {actual_sha})"
        ));
    }
    Ok(())
}

/// EX34: Artifact record with provenance, verified digest, and strict non-executable data policy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactRecord {
    pub artifact_id: String,
    pub name: String,
    pub mime_type: String,
    pub source_kind: String,
    pub source_id: String,
    pub sha256: String,
    pub bytes: usize,
    pub state: String, // discovered | pending | verified | available | quarantined | expired | failed
    pub created_at_ms: i64,
}

pub fn verify_artifact_for_serve(
    record: &ArtifactRecord,
    actual_bytes: &[u8],
    redactor: &Redactor,
    path_escapes_root: bool,
) -> Result<(), String> {
    if path_escapes_root {
        return Err("artifact_path_escape: artifact path escapes store root".into());
    }
    if record.state != "verified" && record.state != "available" {
        return Err(format!(
            "serve_unverified_artifact: artifact is in state '{}'",
            record.state
        ));
    }
    if actual_bytes.len() > MAX_ARTIFACT_BYTES || record.bytes > MAX_ARTIFACT_BYTES {
        return Err(format!(
            "serve_oversized: artifact exceeds {MAX_ARTIFACT_BYTES}-byte limit"
        ));
    }
    let digest = sha256_hex(actual_bytes);
    if digest != record.sha256 {
        return Err("serve_unverified_artifact: artifact SHA-256 digest mismatch".into());
    }
    if matches!(
        record.mime_type.as_str(),
        "application/javascript" | "text/javascript" | "application/wasm"
    ) {
        return Err("artifacts are data only and never executable extension code".into());
    }
    if let Ok(text) = std::str::from_utf8(actual_bytes) {
        if redactor.redact_text(text) != text {
            return Err("artifact_secret_exposed: artifact contains unredacted secret material".into());
        }
    }
    Ok(())
}

/// EX35: Declarative broker-only plugin manifest lifecycle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PluginManifest {
    pub plugin_id: String,
    pub name: String,
    pub version: String,
    pub pinned_sha256: String,
    pub capabilities: Vec<String>,
    pub remote_code_url: Option<String>,
    pub state: String, // discovered | inspecting | installing | verifying | enabled | disabled | removing | failed
    pub worker_capabilities_active: bool,
}

impl PluginManifest {
    pub fn verify_and_enable(&mut self, actual_manifest_sha256: &str) -> Result<(), String> {
        if self.remote_code_url.is_some() {
            return Err(
                "remote_code_in_extension: plugins cannot load remote executable code".into(),
            );
        }
        if actual_manifest_sha256 != self.pinned_sha256 {
            self.state = "failed".into();
            return Err(
                "enable_before_verify: plugin digest does not match pinned_sha256".into(),
            );
        }
        for cap in &self.capabilities {
            if !ALLOWED_PLUGIN_CAPABILITIES.contains(&cap.as_str()) {
                return Err(format!(
                    "capability_escalation: capability '{cap}' is not a grantable broker capability"
                ));
            }
        }
        self.state = "enabled".into();
        self.worker_capabilities_active = true;
        Ok(())
    }

    pub fn disable(&mut self) {
        self.state = "disabled".into();
        self.worker_capabilities_active = false;
    }
}

/// EX36: Pure deterministic board layout move reducer shared by pointer drag and keyboard move.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BoardState {
    pub workspace_id: String,
    pub columns: BTreeMap<String, Vec<String>>, // column_id -> ordered card_ids
    pub version: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BoardMoveCommand {
    pub workspace_id: String,
    pub card_id: String,
    pub from_column: String,
    pub to_column: String,
    pub to_index: usize,
    pub input_source: String, // pointer | keyboard
}

pub fn apply_board_move(state: &BoardState, cmd: &BoardMoveCommand) -> Result<BoardState, String> {
    if cmd.workspace_id != state.workspace_id {
        return Err("cross_board_move_leaks: cannot move a card across workspaces".into());
    }
    if !matches!(cmd.input_source.as_str(), "pointer" | "keyboard") {
        return Err("input_source must be pointer or keyboard".into());
    }
    let mut next = state.clone();
    let src = next
        .columns
        .get_mut(&cmd.from_column)
        .ok_or_else(|| format!("unknown source column '{}'", cmd.from_column))?;
    let pos = src
        .iter()
        .position(|id| id == &cmd.card_id)
        .ok_or_else(|| format!("card '{}' not found in '{}'", cmd.card_id, cmd.from_column))?;
    src.remove(pos);

    let dst = next
        .columns
        .get_mut(&cmd.to_column)
        .ok_or_else(|| format!("unknown destination column '{}'", cmd.to_column))?;
    let clamped = cmd.to_index.min(dst.len());
    dst.insert(clamped, cmd.card_id.clone());
    next.version += 1;
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_pointer_and_keyboard_moves_produce_identical_state() {
        let mut cols = BTreeMap::new();
        cols.insert("todo".into(), vec!["c1".into(), "c2".into()]);
        cols.insert("doing".into(), vec!["c3".into()]);
        let board = BoardState {
            workspace_id: "ws-1".into(),
            columns: cols,
            version: 1,
        };
        let p = apply_board_move(
            &board,
            &BoardMoveCommand {
                workspace_id: "ws-1".into(),
                card_id: "c1".into(),
                from_column: "todo".into(),
                to_column: "doing".into(),
                to_index: 1,
                input_source: "pointer".into(),
            },
        )
        .unwrap();
        let k = apply_board_move(
            &board,
            &BoardMoveCommand {
                workspace_id: "ws-1".into(),
                card_id: "c1".into(),
                from_column: "todo".into(),
                to_column: "doing".into(),
                to_index: 1,
                input_source: "keyboard".into(),
            },
        )
        .unwrap();
        assert_eq!(p, k);
        assert_eq!(p.columns["doing"], vec!["c3", "c1"]);
        assert!(apply_board_move(
            &board,
            &BoardMoveCommand {
                workspace_id: "ws-other".into(),
                card_id: "c1".into(),
                from_column: "todo".into(),
                to_column: "doing".into(),
                to_index: 0,
                input_source: "keyboard".into(),
            }
        )
        .is_err());
    }

    #[test]
    fn plugin_refuses_unverified_and_remote_code() {
        let mut p = PluginManifest {
            plugin_id: "pl-1".into(),
            name: "Diff helper".into(),
            version: "1.0.0".into(),
            pinned_sha256: "abc".into(),
            capabilities: vec!["format_diff".into()],
            remote_code_url: None,
            state: "verifying".into(),
            worker_capabilities_active: false,
        };
        assert!(p.verify_and_enable("wrong").is_err());
        p.verify_and_enable("abc").unwrap();
        assert_eq!(p.state, "enabled");
        p.disable();
        assert!(!p.worker_capabilities_active);
    }
}
