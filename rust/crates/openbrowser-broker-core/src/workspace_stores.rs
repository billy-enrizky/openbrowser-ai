use crate::protocol::{digest_value, sha256_hex};
use crate::redaction::Redactor;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAX_ARTIFACT_BYTES: usize = 5 * 1024 * 1024;
pub const MAX_ARTIFACT_CHUNK_BYTES: usize = 256 * 1024;
pub const MAX_ARTIFACT_METADATA_CHARS: usize = 200;
pub const MAX_PLUGIN_MANIFEST_FIELD_CHARS: usize = 200;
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

/// EX34: Validate artifact provenance metadata before ingest or provenance editing.
pub fn validate_artifact_metadata(
    name: &str,
    mime_type: &str,
    source_kind: &str,
    source_id: &str,
    redactor: &Redactor,
) -> Result<(), String> {
    if name.trim().is_empty() {
        return Err("invalid_artifact_metadata: artifact name is required".into());
    }
    if name.chars().count() > MAX_ARTIFACT_METADATA_CHARS {
        return Err("invalid_artifact_metadata: artifact name is too long".into());
    }
    if name.chars().any(|c| c.is_control()) || name.contains('/') || name.contains('\\') {
        return Err(
            "invalid_artifact_metadata: artifact name contains an unsafe path character".into(),
        );
    }
    if mime_type.trim().is_empty() || mime_type.len() > 127 {
        return Err(
            "invalid_artifact_metadata: mime_type is required and must be at most 127 bytes".into(),
        );
    }
    if mime_type.chars().any(|c| c.is_control()) {
        return Err("invalid_artifact_metadata: mime_type contains a control character".into());
    }
    let mut parts = mime_type.split('/');
    let top = parts.next().unwrap_or("");
    let subtype = parts.next().unwrap_or("");
    if parts.next().is_some() || top.is_empty() || subtype.is_empty() {
        return Err("invalid_artifact_metadata: mime_type must have type/subtype form".into());
    }
    let valid_mime_char = |c: char| c.is_ascii_alphanumeric() || "!#$&^_.+-".contains(c);
    if !top.chars().all(valid_mime_char) || !subtype.chars().all(valid_mime_char) {
        return Err("invalid_artifact_metadata: mime_type contains unsupported characters".into());
    }
    if matches!(
        mime_type,
        "application/javascript" | "text/javascript" | "application/wasm"
    ) {
        return Err("artifacts are data only and never executable extension code".into());
    }
    for (label, value) in [("source_kind", source_kind), ("source_id", source_id)] {
        if value.trim().is_empty() {
            return Err(format!("invalid_artifact_metadata: {label} is required"));
        }
        if value.chars().count() > MAX_ARTIFACT_METADATA_CHARS {
            return Err(format!("invalid_artifact_metadata: {label} is too long"));
        }
        if value.chars().any(|c| c.is_control()) {
            return Err(format!(
                "invalid_artifact_metadata: {label} contains a control character"
            ));
        }
    }
    for value in [name, mime_type, source_kind, source_id] {
        if redactor.redact_text(value) != value {
            return Err(
                "artifact_secret_exposed: artifact metadata contains unredacted secret material"
                    .into(),
            );
        }
    }
    Ok(())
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
            return Err(
                "artifact_secret_exposed: artifact contains unredacted secret material".into(),
            );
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
    #[serde(default)]
    pub pinned_sha256: String,
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub remote_code_url: Option<String>,
    #[serde(default)]
    pub state: String, // discovered | inspecting | installing | verifying | enabled | disabled | removing | failed
    #[serde(default)]
    pub worker_capabilities_active: bool,
}

/// EX35: Durable broker-owned receipt for one plugin lifecycle action.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PluginReceipt {
    pub schema: u32,
    pub receipt_id: String,
    pub action: String,
    pub plugin_id: String,
    pub name: String,
    pub version: String,
    pub pinned_sha256: String,
    pub manifest_sha256: String,
    pub capabilities: Vec<String>,
    pub state: String,
    pub worker_capabilities_active: bool,
    pub remote_code_url: Option<String>,
    pub issuer: String,
    pub created_at_ms: i64,
}

/// EX35: Digest of the immutable declarative plugin manifest fields.
/// Capabilities are a set, so their order is canonicalized before hashing.
pub fn plugin_manifest_digest(manifest: &PluginManifest) -> String {
    let mut capabilities = manifest.capabilities.clone();
    capabilities.sort();
    digest_value(&serde_json::json!({
        "schema": 1,
        "plugin_id": manifest.plugin_id,
        "name": manifest.name,
        "version": manifest.version,
        "capabilities": capabilities,
        "remote_code_url": manifest.remote_code_url,
    }))
}

impl PluginManifest {
    pub fn validate(&self, redactor: &Redactor) -> Result<(), String> {
        self.validate_fields(redactor, true)
    }

    pub fn validate_fields(
        &self,
        redactor: &Redactor,
        require_pinned_digest: bool,
    ) -> Result<(), String> {
        if self.remote_code_url.is_some() {
            return Err(
                "remote_code_in_extension: plugins cannot load remote executable code".into(),
            );
        }
        if self.plugin_id.is_empty()
            || self.plugin_id.len() > 64
            || !self
                .plugin_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        {
            return Err(
                "invalid_plugin_manifest: plugin_id must be 1 to 64 ASCII id characters".into(),
            );
        }
        if self.name.trim().is_empty()
            || self.name.chars().count() > MAX_PLUGIN_MANIFEST_FIELD_CHARS
            || self.name.chars().any(|c| c.is_control())
        {
            return Err(
                "invalid_plugin_manifest: name is required and must be at most 200 characters"
                    .into(),
            );
        }
        if self.version.trim().is_empty()
            || self.version.len() > 64
            || !self
                .version
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '+' | '-'))
        {
            return Err(
                "invalid_plugin_manifest: version must be 1 to 64 ASCII version characters".into(),
            );
        }
        if require_pinned_digest
            && (self.pinned_sha256.len() != 64
                || !self.pinned_sha256.chars().all(|c| c.is_ascii_hexdigit()))
        {
            return Err(
                "invalid_plugin_manifest: pinned_sha256 must be a 64-character hex digest".into(),
            );
        }
        if self.capabilities.len() > ALLOWED_PLUGIN_CAPABILITIES.len() {
            return Err("capability_escalation: too many plugin capabilities".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for cap in &self.capabilities {
            if !ALLOWED_PLUGIN_CAPABILITIES.contains(&cap.as_str()) {
                return Err(format!(
                    "capability_escalation: capability '{cap}' is not a grantable broker capability"
                ));
            }
            if !seen.insert(cap.as_str()) {
                return Err(format!(
                    "invalid_plugin_manifest: duplicate capability '{cap}'"
                ));
            }
        }
        for value in [&self.plugin_id, &self.name, &self.version] {
            if redactor.redact_text(value) != *value {
                return Err(
                    "plugin_manifest_secret_exposed: manifest contains unredacted secret material"
                        .into(),
                );
            }
        }
        Ok(())
    }

    pub fn verify_and_enable(&mut self, actual_manifest_sha256: &str) -> Result<(), String> {
        let redactor = Redactor::new();
        self.validate(&redactor)?;
        if actual_manifest_sha256 != self.pinned_sha256 {
            self.state = "failed".into();
            self.worker_capabilities_active = false;
            return Err("enable_before_verify: plugin digest does not match pinned_sha256".into());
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

/// EX36: Pure deterministic board card metadata shared by pointer and keyboard workflows.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BoardCard {
    pub card_id: String,
    pub title: String,
    pub kind: String, // task | worktree
    #[serde(default)]
    pub project_id: Option<String>,
    #[serde(default)]
    pub worktree_id: Option<String>,
    #[serde(default)]
    pub worktree: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
    #[serde(default)]
    pub thread_id: Option<String>,
}

pub const MAX_BOARD_COLUMNS: usize = 16;
pub const MAX_BOARD_CARDS: usize = 500;
pub const MAX_BOARD_FIELD_CHARS: usize = 200;
pub const ALLOWED_BOARD_GROUPS: &[&str] = &["none", "project", "worktree", "kind"];
pub const ALLOWED_BOARD_KINDS: &[&str] = &["task", "worktree"];

fn default_board_group() -> String {
    "none".into()
}

fn valid_board_text(value: &str, field: &str, max_chars: usize) -> Result<(), String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(format!("invalid_board_layout: {field} is required"));
    }
    if value.chars().count() > max_chars {
        return Err(format!(
            "invalid_board_layout: {field} exceeds {max_chars} characters"
        ));
    }
    if value.chars().any(|ch| ch.is_control()) {
        return Err(format!(
            "invalid_board_layout: {field} contains control characters"
        ));
    }
    Ok(())
}

fn validate_optional_board_text(value: &Option<String>, field: &str) -> Result<(), String> {
    if let Some(value) = value {
        if value.chars().count() > MAX_BOARD_FIELD_CHARS {
            return Err(format!(
                "invalid_board_layout: {field} exceeds {MAX_BOARD_FIELD_CHARS} characters"
            ));
        }
        if value.chars().any(|ch| ch.is_control()) {
            return Err(format!(
                "invalid_board_layout: {field} contains control characters"
            ));
        }
    }
    Ok(())
}

/// EX36: Validate persisted board identity, columns, card metadata, grouping, and uniqueness.
pub fn validate_board_state(state: &BoardState) -> Result<(), String> {
    valid_board_text(&state.workspace_id, "workspace_id", 128)?;
    if !ALLOWED_BOARD_GROUPS.contains(&state.group_by.as_str()) {
        return Err(
            "invalid_board_layout: group_by must be none, project, worktree, or kind".into(),
        );
    }
    if state.columns.len() > MAX_BOARD_COLUMNS {
        return Err(format!(
            "invalid_board_layout: at most {MAX_BOARD_COLUMNS} columns are allowed"
        ));
    }
    let mut referenced = std::collections::BTreeSet::new();
    let mut total = 0usize;
    for (column, cards) in &state.columns {
        valid_board_text(column, "column id", 64)?;
        for card_id in cards {
            valid_board_text(card_id, "card id", MAX_BOARD_FIELD_CHARS)?;
            if !referenced.insert(card_id.as_str()) {
                return Err(format!(
                    "duplicate_card_on_board: card '{card_id}' appears more than once"
                ));
            }
            total += 1;
            if total > MAX_BOARD_CARDS {
                return Err(format!(
                    "invalid_board_layout: at most {MAX_BOARD_CARDS} cards are allowed"
                ));
            }
            let Some(card) = state.cards.get(card_id) else {
                return Err(format!(
                    "invalid_board_layout: card metadata missing for '{card_id}'"
                ));
            };
            if card.card_id != *card_id {
                return Err(format!(
                    "invalid_board_layout: card metadata key mismatch for '{card_id}'"
                ));
            }
        }
    }
    if state.cards.len() > MAX_BOARD_CARDS {
        return Err(format!(
            "invalid_board_layout: at most {MAX_BOARD_CARDS} cards are allowed"
        ));
    }
    if state.cards.len() != referenced.len() {
        return Err("invalid_board_layout: orphan card metadata is not allowed".into());
    }
    for (card_id, card) in &state.cards {
        if !referenced.contains(card_id.as_str()) {
            return Err(format!(
                "invalid_board_layout: orphan card metadata for '{card_id}'"
            ));
        }
        valid_board_text(&card.card_id, "card_id", MAX_BOARD_FIELD_CHARS)?;
        valid_board_text(&card.title, "card title", MAX_BOARD_FIELD_CHARS)?;
        if !ALLOWED_BOARD_KINDS.contains(&card.kind.as_str()) {
            return Err("invalid_board_layout: card kind must be task or worktree".into());
        }
        validate_optional_board_text(&card.project_id, "project_id")?;
        validate_optional_board_text(&card.worktree_id, "worktree_id")?;
        validate_optional_board_text(&card.worktree, "worktree")?;
        validate_optional_board_text(&card.branch, "branch")?;
        validate_optional_board_text(&card.thread_id, "thread_id")?;
    }
    Ok(())
}

/// EX36: Upgrade legacy string-only boards by attaching minimal task metadata before validation.
pub fn normalize_board_state(mut state: BoardState) -> Result<BoardState, String> {
    let ids: Vec<String> = state
        .columns
        .values()
        .flat_map(|cards| cards.iter().cloned())
        .collect();
    for card_id in ids {
        state
            .cards
            .entry(card_id.clone())
            .or_insert_with(|| BoardCard {
                card_id: card_id.clone(),
                title: card_id,
                kind: "task".into(),
                project_id: None,
                worktree_id: None,
                worktree: None,
                branch: None,
                thread_id: None,
            });
    }
    validate_board_state(&state)?;
    Ok(state)
}

/// EX36: Pure deterministic board layout move reducer shared by pointer drag and keyboard move.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BoardState {
    pub workspace_id: String,
    pub columns: BTreeMap<String, Vec<String>>, // column_id -> ordered card_ids
    #[serde(default)]
    pub cards: BTreeMap<String, BoardCard>, // card_id -> persisted metadata
    #[serde(default = "default_board_group")]
    pub group_by: String, // none | project | worktree | kind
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
    let mut next = normalize_board_state(state.clone())?;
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
    next.version = state
        .version
        .checked_add(1)
        .ok_or_else(|| "invalid_board_layout: board version overflow".to_string())?;
    validate_board_state(&next)?;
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
            cards: BTreeMap::new(),
            group_by: "none".into(),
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
        let mut manifest = PluginManifest {
            plugin_id: "pl-1".into(),
            name: "Diff helper".into(),
            version: "1.0.0".into(),
            pinned_sha256: String::new(),
            capabilities: vec!["format_diff".into()],
            remote_code_url: None,
            state: "verifying".into(),
            worker_capabilities_active: false,
        };
        manifest.pinned_sha256 = plugin_manifest_digest(&manifest);
        let mut p = manifest.clone();
        assert!(p.verify_and_enable("wrong").is_err());
        assert_eq!(p.state, "failed");
        p.verify_and_enable(&manifest.pinned_sha256).unwrap();
        assert_eq!(p.state, "enabled");
        assert!(p.worker_capabilities_active);
        p.disable();
        assert!(!p.worker_capabilities_active);

        let mut reordered = manifest.clone();
        reordered.capabilities = vec!["format_diff".into(), "list_links".into()];
        manifest.capabilities = vec!["list_links".into(), "format_diff".into()];
        assert_eq!(
            plugin_manifest_digest(&manifest),
            plugin_manifest_digest(&reordered)
        );
        let mut remote = manifest.clone();
        remote.remote_code_url = Some("https://evil.example/plugin.js".into());
        assert!(remote.validate(&Redactor::new()).is_err());
        remote.remote_code_url = None;
        remote.capabilities = vec!["format_diff".into(), "format_diff".into()];
        assert!(remote.validate(&Redactor::new()).is_err());
        remote.capabilities = vec!["shell_exec".into()];
        assert!(remote.validate(&Redactor::new()).is_err());
    }

    #[test]
    fn artifact_metadata_rejects_unsafe_paths_and_secret_material() {
        let mut redactor = Redactor::new();
        redactor.add_secret("sk-live-secret-value-1234567890");
        assert!(
            validate_artifact_metadata("report.txt", "text/plain", "run", "run-1", &redactor)
                .is_ok()
        );
        assert!(validate_artifact_metadata(
            "../escape.txt",
            "text/plain",
            "run",
            "run-1",
            &redactor
        )
        .is_err());
        assert!(validate_artifact_metadata(
            "report.txt",
            "application/javascript",
            "run",
            "run-1",
            &redactor
        )
        .is_err());
        assert!(validate_artifact_metadata(
            "sk-live-secret-value-1234567890.txt",
            "text/plain",
            "run",
            "run-1",
            &redactor
        )
        .is_err());
    }

    #[test]
    fn board_preserves_card_metadata_and_rejects_duplicates_and_bad_groups() {
        let mut columns = BTreeMap::new();
        columns.insert("backlog".into(), vec!["worktree:wt-1".into()]);
        columns.insert("in_progress".into(), Vec::new());
        let mut cards = BTreeMap::new();
        cards.insert(
            "worktree:wt-1".into(),
            BoardCard {
                card_id: "worktree:wt-1".into(),
                title: "Review branch".into(),
                kind: "worktree".into(),
                project_id: Some("project-1".into()),
                worktree_id: Some("wt-1".into()),
                worktree: Some("review-branch".into()),
                branch: Some("feat/review".into()),
                thread_id: None,
            },
        );
        let board = BoardState {
            workspace_id: "ws-1".into(),
            columns,
            cards,
            group_by: "worktree".into(),
            version: 1,
        };
        let moved = apply_board_move(
            &board,
            &BoardMoveCommand {
                workspace_id: "ws-1".into(),
                card_id: "worktree:wt-1".into(),
                from_column: "backlog".into(),
                to_column: "in_progress".into(),
                to_index: 0,
                input_source: "keyboard".into(),
            },
        )
        .unwrap();
        assert_eq!(
            moved.cards["worktree:wt-1"].branch.as_deref(),
            Some("feat/review")
        );
        assert_eq!(moved.group_by, "worktree");

        let mut duplicate = board.clone();
        duplicate
            .columns
            .get_mut("in_progress")
            .unwrap()
            .push("worktree:wt-1".into());
        assert!(validate_board_state(&duplicate)
            .unwrap_err()
            .starts_with("duplicate_card_on_board"));

        let mut bad_group = board.clone();
        bad_group.group_by = "branch".into();
        assert!(validate_board_state(&bad_group)
            .unwrap_err()
            .starts_with("invalid_board_layout"));
    }
}
