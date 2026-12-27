use crate::store::{
    ensure_private_dir, new_id, now_ms, read_versioned, write_atomic_0600, write_versioned,
    EventStore,
};
use base64::Engine as _;
use openbrowser_broker_core::capabilities::intersect_permission_mode;
use openbrowser_broker_core::orchestrator::OrchestratorRun;
use openbrowser_broker_core::protocol::{canonical_json, sha256_hex};
use openbrowser_broker_core::queue::{ThreadDraft, ThreadQueueState};
use openbrowser_broker_core::redaction::Redactor;
use openbrowser_broker_core::remote_policy::{
    normalize_tls_pin_sha256, remote_route_transport, remote_transport_identity,
    validate_remote_permission_mode, validate_remote_route, verify_remote_device_reconnect,
    verify_remote_server_binding, PairedDeviceRecord, RemoteHostRecord, RemotePeerRecord,
    RemoteRevocationResult, RemoteRouteRecord,
};
use openbrowser_broker_core::settings_mcp::{
    allowlisted_mcp_relative_path, compute_mcp_json_diff_with_patches, inspect_mcp_document,
    mcp_target_allowlist, mcp_target_descriptors, verify_mcp_apply, BrokerPreferences,
};
use openbrowser_broker_core::tab_audit::{
    validate_tab_action_record, TabAuditValidationError, ValidatedTabAction,
};
use openbrowser_broker_core::workspace_stores::{
    apply_board_move, normalize_board_state, plugin_manifest_digest, validate_artifact_metadata,
    validate_board_state, verify_artifact_for_serve, ArtifactRecord, BoardMoveCommand, BoardState,
    PluginManifest, PluginReceipt, MAX_ARTIFACT_CHUNK_BYTES,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::os::unix::fs as unix_fs;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadMessage {
    pub message_id: String,
    pub role: String,
    pub kind: String,
    pub content: String,
    pub created_at_ms: i64,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadRecord {
    pub thread_id: String,
    pub title: String,
    pub status: String, // pinned | active | working | settled | snoozed | archived
    pub pinned: bool,
    pub draft: bool,
    pub project: Option<String>,
    pub branch: Option<String>,
    pub worktree: Option<String>,
    pub harness_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_id: Option<String>,
    pub model_id: Option<String>,
    pub effort_id: Option<String>,
    pub permission_mode: Option<String>,
    pub pr_url: Option<String>,
    pub messages: Vec<ThreadMessage>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

/// Thread store + EX29 draft/queue/steer projection.
pub struct ThreadAndQueueStore {
    threads_path: PathBuf,
    queues_path: PathBuf,
    pub threads: BTreeMap<String, ThreadRecord>,
    pub queues: BTreeMap<String, ThreadQueueState>,
}

impl ThreadAndQueueStore {
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        let threads_path = data_dir.join("threads.json");
        let queues_path = data_dir.join("queues.json");
        let threads: BTreeMap<String, ThreadRecord> = read_versioned(&threads_path)?
            .1
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let mut queues: BTreeMap<String, ThreadQueueState> = read_versioned(&queues_path)?
            .1
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        for q in queues.values_mut() {
            let _ = q.reconcile_after_restart();
        }
        Ok(Self {
            threads_path,
            queues_path,
            threads,
            queues,
        })
    }

    pub fn save(&self) -> Result<(), String> {
        write_versioned(
            &self.threads_path,
            &serde_json::to_value(&self.threads).map_err(|e| e.to_string())?,
        )?;
        write_versioned(
            &self.queues_path,
            &serde_json::to_value(&self.queues).map_err(|e| e.to_string())?,
        )
    }

    pub fn create(&mut self, payload: &Value) -> Result<ThreadRecord, String> {
        self.create_with_thread_id(&new_id(), payload)
    }

    /// Creates a thread with a caller-supplied identity so orchestrator workers can
    /// bind a durable child thread before external side effects start.
    pub fn create_with_thread_id(
        &mut self,
        thread_id: &str,
        payload: &Value,
    ) -> Result<ThreadRecord, String> {
        let id = thread_id.trim().to_string();
        if id.is_empty() {
            return Err("thread_id is required".into());
        }
        if self.threads.contains_key(&id) {
            return Err("duplicate_thread_id".into());
        }
        let now = now_ms();
        let rec = ThreadRecord {
            thread_id: id.clone(),
            title: payload
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("New thread")
                .to_string(),
            status: payload
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("active")
                .to_string(),
            pinned: payload
                .get("pinned")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            draft: payload
                .get("draft")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            project: payload
                .get("project")
                .and_then(Value::as_str)
                .map(str::to_string),
            branch: payload
                .get("branch")
                .and_then(Value::as_str)
                .map(str::to_string),
            worktree: payload
                .get("worktree")
                .and_then(Value::as_str)
                .map(str::to_string),
            harness_id: payload
                .get("harness_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            profile_id: payload
                .get("profile_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            model_id: payload
                .get("model_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            effort_id: payload
                .get("effort_id")
                .and_then(Value::as_str)
                .map(str::to_string),
            permission_mode: payload
                .get("permission_mode")
                .and_then(Value::as_str)
                .map(str::to_string),
            pr_url: payload
                .get("pr_url")
                .and_then(Value::as_str)
                .map(str::to_string),
            messages: Vec::new(),
            created_at_ms: now,
            updated_at_ms: now,
        };
        self.threads.insert(id.clone(), rec.clone());
        self.queues
            .insert(id, ThreadQueueState::new(&rec.thread_id));
        self.save()?;
        Ok(rec)
    }

    fn row_for(&self, t: &ThreadRecord) -> Value {
        let pending_queue_count = self
            .queues
            .get(&t.thread_id)
            .map(|q| q.queue.len())
            .unwrap_or(0);
        json!({
            "thread_id": t.thread_id,
            "title": t.title,
            "status": t.status,
            "pinned": t.pinned,
            "draft": t.draft,
            "project": t.project,
            "branch": t.branch,
            "worktree": t.worktree,
            "harness_id": t.harness_id,
            "profile_id": t.profile_id,
            "model_id": t.model_id,
            "effort_id": t.effort_id,
            "permission_mode": t.permission_mode,
            "pr_url": t.pr_url,
            "message_count": t.messages.len(),
            "pending_queue_count": pending_queue_count,
            "created_at_ms": t.created_at_ms,
            "updated_at_ms": t.updated_at_ms,
        })
    }

    pub fn list_rows(&self) -> Vec<Value> {
        let mut items: Vec<&ThreadRecord> = self.threads.values().collect();
        items.sort_by_key(|item| std::cmp::Reverse(item.updated_at_ms));
        items.into_iter().map(|t| self.row_for(t)).collect()
    }

    /// EX40: Bounded thread detail for the Session Vault with recent messages and exact counts.
    pub fn detail(&self, thread_id: &str, limit: usize) -> Result<Value, String> {
        let thread = self
            .threads
            .get(thread_id)
            .ok_or_else(|| "unknown_thread".to_string())?;
        let limit = limit.clamp(1, 200);
        let total = thread.messages.len();
        let start = total.saturating_sub(limit);
        let messages: Vec<ThreadMessage> = thread.messages[start..].to_vec();
        let mut row = self.row_for(thread);
        if let Some(obj) = row.as_object_mut() {
            obj.insert(
                "messages".into(),
                serde_json::to_value(&messages).map_err(|e| e.to_string())?,
            );
            obj.insert("message_count".into(), json!(total));
            obj.insert("messages_offset".into(), json!(start));
            obj.insert("messages_truncated".into(), json!(start > 0));
            obj.insert("detail_limit".into(), json!(limit));
        }
        Ok(row)
    }

    pub fn update(&mut self, thread_id: &str, patch: &Value) -> Result<ThreadRecord, String> {
        let t = self
            .threads
            .get_mut(thread_id)
            .ok_or_else(|| "unknown thread".to_string())?;
        if let Some(v) = patch.get("title").and_then(Value::as_str) {
            t.title = v.to_string();
        }
        if let Some(v) = patch.get("status").and_then(Value::as_str) {
            t.status = v.to_string();
        }
        if let Some(v) = patch.get("pinned").and_then(Value::as_bool) {
            t.pinned = v;
        }
        if let Some(v) = patch.get("draft").and_then(Value::as_bool) {
            t.draft = v;
        }
        if let Some(v) = patch.get("harness_id").and_then(Value::as_str) {
            t.harness_id = Some(v.to_string());
        }
        if let Some(v) = patch.get("profile_id").and_then(Value::as_str) {
            t.profile_id = Some(v.to_string());
        }
        if let Some(v) = patch.get("model_id").and_then(Value::as_str) {
            t.model_id = Some(v.to_string());
        }
        if let Some(v) = patch.get("effort_id").and_then(Value::as_str) {
            t.effort_id = Some(v.to_string());
        }
        if let Some(v) = patch.get("permission_mode").and_then(Value::as_str) {
            t.permission_mode = Some(v.to_string());
        }
        if let Some(v) = patch.get("branch").and_then(Value::as_str) {
            t.branch = Some(v.to_string());
        }
        if let Some(v) = patch.get("worktree").and_then(Value::as_str) {
            t.worktree = Some(v.to_string());
        }
        t.updated_at_ms = now_ms();
        let cloned = t.clone();
        self.save()?;
        Ok(cloned)
    }

    pub fn append_message(
        &mut self,
        thread_id: &str,
        role: &str,
        kind: &str,
        content: &str,
        metadata: Value,
        redactor: &Redactor,
    ) -> Result<ThreadMessage, String> {
        let t = self
            .threads
            .get_mut(thread_id)
            .ok_or_else(|| "unknown thread".to_string())?;
        let msg = ThreadMessage {
            message_id: new_id(),
            role: role.to_string(),
            kind: kind.to_string(),
            content: redactor.redact_text(content),
            created_at_ms: now_ms(),
            metadata: redactor.redact_value(&metadata),
        };
        t.messages.push(msg.clone());
        t.draft = false;
        t.updated_at_ms = now_ms();
        self.save()?;
        Ok(msg)
    }

    pub fn search(&self, query: &str) -> Vec<Value> {
        let q = query.trim().to_ascii_lowercase();
        let mut items: Vec<&ThreadRecord> = self
            .threads
            .values()
            .filter(|t| {
                q.is_empty()
                    || t.title.to_ascii_lowercase().contains(&q)
                    || t.branch
                        .as_deref()
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .contains(&q)
                    || t.worktree
                        .as_deref()
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .contains(&q)
                    || t.pr_url
                        .as_deref()
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .contains(&q)
                    || t.project
                        .as_deref()
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .contains(&q)
                    || t.messages
                        .iter()
                        .any(|m| m.content.to_ascii_lowercase().contains(&q))
            })
            .collect();
        items.sort_by_key(|item| std::cmp::Reverse(item.updated_at_ms));
        items.into_iter().map(|t| self.row_for(t)).collect()
    }

    pub fn save_draft(
        &mut self,
        thread_id: &str,
        draft: ThreadDraft,
    ) -> Result<ThreadDraft, String> {
        let has_content = !draft.content.trim().is_empty();
        let thread = self
            .threads
            .get_mut(thread_id)
            .ok_or_else(|| "unknown thread".to_string())?;
        thread.draft = has_content;
        thread.updated_at_ms = now_ms();
        let q = self
            .queues
            .entry(thread_id.to_string())
            .or_insert_with(|| ThreadQueueState::new(thread_id));
        q.draft = if has_content {
            Some(draft.clone())
        } else {
            None
        };
        self.save()?;
        Ok(draft)
    }

    pub fn discard_draft(&mut self, thread_id: &str) -> Result<bool, String> {
        let had = self
            .queues
            .get_mut(thread_id)
            .and_then(|q| q.draft.take())
            .is_some();
        if let Some(thread) = self.threads.get_mut(thread_id) {
            thread.draft = false;
        }
        self.save()?;
        Ok(had)
    }
}

/// EX28: Durable idempotent tab-action audit ledger backed by the event journal.
#[derive(Default)]
pub struct TabActionAuditLedger {
    recent: BTreeMap<String, ValidatedTabAction>,
}

impl TabActionAuditLedger {
    pub fn rebuild(events: &EventStore) -> Self {
        let mut ledger = Self::default();
        let kinds: BTreeSet<&str> = ["browser.tab.action_recorded", "browser.tab.action_rejected"]
            .into_iter()
            .collect();
        for ev in events.iter_events(Some(&kinds)) {
            if let Some(payload) = ev.get("payload") {
                if let Ok(rec) = serde_json::from_value::<ValidatedTabAction>(payload.clone()) {
                    ledger.recent.insert(rec.record.operation_id.clone(), rec);
                }
            }
        }
        ledger
    }

    pub fn prepare(
        &self,
        payload: &Value,
        connection_origin: &str,
    ) -> Result<(ValidatedTabAction, bool), TabAuditValidationError> {
        let validated = validate_tab_action_record(payload, connection_origin, now_ms())?;
        if let Some(existing) = self.recent.get(&validated.record.operation_id) {
            if existing.request_sha256 != validated.request_sha256 {
                return Err(TabAuditValidationError::Invalid(
                    "operation_id was already recorded with a different tab action".into(),
                ));
            }
            return Ok((existing.clone(), true));
        }
        Ok((validated, false))
    }

    pub fn remember(&mut self, row: ValidatedTabAction) {
        self.recent.insert(row.record.operation_id.clone(), row);
    }
}

const MAX_MCP_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

fn mcp_object_field(payload: &Value, key: &str) -> Result<Map<String, Value>, String> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(map)) => Ok(map.clone()),
        Some(_) => Err(format!("{key} must be an object")),
    }
}

fn mcp_remove_list(payload: &Value) -> Result<Vec<String>, String> {
    match payload.get("remove") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| "remove must be an array of strings".to_string())
            })
            .collect(),
        Some(_) => Err("remove must be an array of strings".into()),
    }
}

fn mcp_error_code(err: &str) -> String {
    let code = err.split(':').next().unwrap_or("mcp_config_error").trim();
    if code.is_empty() {
        "mcp_config_error".into()
    } else {
        code.into()
    }
}

/// EX37: Settings preferences & MCP config manager.
pub struct SettingsAndMcpStore {
    settings_path: PathBuf,
    home: PathBuf,
    pub preferences: BrokerPreferences,
}

impl SettingsAndMcpStore {
    pub fn open(data_dir: &Path, home: PathBuf) -> Result<Self, String> {
        let settings_path = data_dir.join("settings.json");
        let (_, saved) = read_versioned(&settings_path)?;
        let mut preferences: BrokerPreferences = saved
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let canonical_targets = mcp_target_allowlist();
        if preferences.mcp_target_allowlist != canonical_targets {
            preferences.mcp_target_allowlist = canonical_targets;
            if let Ok(value) = serde_json::to_value(&preferences) {
                let _ = write_versioned(&settings_path, &value);
            }
        }
        Ok(Self {
            settings_path,
            home,
            preferences,
        })
    }

    fn save(&self) -> Result<(), String> {
        write_versioned(
            &self.settings_path,
            &serde_json::to_value(&self.preferences).map_err(|e| e.to_string())?,
        )
    }

    pub fn patch(&mut self, patch: &Value) -> Result<BrokerPreferences, String> {
        self.preferences.apply_patch(patch)?;
        self.save()?;
        Ok(self.preferences.clone())
    }

    pub fn reset(&mut self) -> Result<BrokerPreferences, String> {
        self.preferences = BrokerPreferences::default();
        self.save()?;
        Ok(self.preferences.clone())
    }

    fn sanitize_mcp_error(&self, error: String) -> String {
        let home = self.home.to_string_lossy();
        error.replace(home.as_ref(), "~")
    }

    fn resolve_mcp_target(&self, harness_id: &str, relative_path: &str) -> Result<PathBuf, String> {
        let rel = allowlisted_mcp_relative_path(harness_id, relative_path)?;
        let components: Vec<_> = Path::new(&rel).components().collect();
        if components.is_empty() {
            return Err("config_path_escape: empty MCP target path".into());
        }
        let mut current = self.home.clone();
        for (index, component) in components.iter().enumerate() {
            let part = match component {
                std::path::Component::Normal(part) => part,
                _ => return Err("config_path_escape: MCP target path must be relative".into()),
            };
            current.push(part);
            match fs::symlink_metadata(&current) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(
                            "config_path_escape: refusing to edit symlinked MCP config path".into(),
                        );
                    }
                    if index + 1 == components.len() {
                        if !meta.is_file() {
                            return Err(
                                "config_path_escape: MCP target is not a regular file".into()
                            );
                        }
                    } else if !meta.is_dir() {
                        return Err(
                            "config_path_escape: MCP config parent is not a directory".into()
                        );
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(format!("mcp_config_stat: {err}")),
            }
        }
        Ok(current)
    }

    fn read_mcp_json(
        &self,
        harness_id: &str,
        relative_path: &str,
    ) -> Result<(PathBuf, Value, bool), String> {
        let target = self.resolve_mcp_target(harness_id, relative_path)?;
        let meta = match fs::symlink_metadata(&target) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok((target, json!({}), false))
            }
            Err(err) => return Err(format!("mcp_config_stat: {err}")),
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err("config_path_escape: refusing to edit a non-regular MCP config".into());
        }
        if meta.len() > MAX_MCP_CONFIG_BYTES {
            return Err("mcp_config_too_large: config exceeds 4 MiB safety limit".into());
        }
        let text = fs::read_to_string(&target)
            .map_err(|_| "mcp_config_read: unable to read MCP config".to_string())?;
        let value: Value = if text.trim().is_empty() {
            json!({})
        } else if relative_path.ends_with(".toml") {
            let parsed: toml::Value =
                toml::from_str(&text).map_err(|err| format!("mcp_config_parse: {err}"))?;
            serde_json::to_value(parsed).map_err(|err| format!("mcp_config_parse: {err}"))?
        } else {
            serde_json::from_str(&text).map_err(|err| format!("mcp_config_parse: {err}"))?
        };
        if !value.is_object() {
            return Err("unsupported_mcp_structure: MCP config root must be an object".into());
        }
        Ok((target, value, true))
    }

    pub fn mcp_inspect(&self, redactor: &Redactor) -> Value {
        let mut targets = Vec::new();
        for descriptor in mcp_target_descriptors() {
            let harness_id = descriptor.harness_id.clone();
            let relative_path = descriptor.relative_path.clone();
            let mut target = serde_json::to_value(&descriptor).unwrap_or_else(|_| json!({}));
            match self.read_mcp_json(&harness_id, &relative_path) {
                Ok((_, document, exists)) => {
                    match inspect_mcp_document(&harness_id, &relative_path, &document, redactor) {
                        Ok((_, summaries)) => {
                            let count = summaries.len();
                            target["exists"] = json!(exists);
                            target["readable"] = json!(exists);
                            target["safe_to_edit"] = json!(true);
                            target["server_count"] = json!(count);
                            target["servers"] =
                                serde_json::to_value(summaries).unwrap_or_else(|_| json!([]));
                        }
                        Err(err) => {
                            let sanitized = self.sanitize_mcp_error(err);
                            target["exists"] = json!(exists);
                            target["readable"] = json!(false);
                            target["safe_to_edit"] = json!(false);
                            target["server_count"] = json!(0);
                            target["servers"] = json!([]);
                            target["error_code"] = json!(mcp_error_code(&sanitized));
                            target["error_message"] = json!(sanitized);
                        }
                    }
                }
                Err(err) => {
                    let sanitized = self.sanitize_mcp_error(err);
                    target["exists"] = json!(false);
                    target["readable"] = json!(false);
                    target["safe_to_edit"] = json!(false);
                    target["server_count"] = json!(0);
                    target["servers"] = json!([]);
                    target["error_code"] = json!(mcp_error_code(&sanitized));
                    target["error_message"] = json!(sanitized);
                }
            }
            targets.push(target);
        }
        json!({"targets": targets})
    }

    pub fn mcp_diff(&self, payload: &Value, redactor: &Redactor) -> Result<Value, String> {
        let harness_id = payload
            .get("harness_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "harness_id is required".to_string())?;
        let relative_path = payload
            .get("relative_path")
            .and_then(Value::as_str)
            .ok_or_else(|| "relative_path is required".to_string())?;
        let (_, existing, _) = self
            .read_mcp_json(harness_id, relative_path)
            .map_err(|err| self.sanitize_mcp_error(err))?;
        let updates = mcp_object_field(payload, "servers")?;
        let patches = mcp_object_field(payload, "server_patches")?;
        let remove = mcp_remove_list(payload)?;
        let (preview, _) = compute_mcp_json_diff_with_patches(
            harness_id,
            relative_path,
            &existing,
            &updates,
            &patches,
            &remove,
            redactor,
        )
        .map_err(|err| self.sanitize_mcp_error(err))?;
        serde_json::to_value(preview).map_err(|err| err.to_string())
    }

    pub fn mcp_apply(&self, payload: &Value, redactor: &Redactor) -> Result<Value, String> {
        let harness_id = payload
            .get("harness_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "harness_id is required".to_string())?;
        let relative_path = payload
            .get("relative_path")
            .and_then(Value::as_str)
            .ok_or_else(|| "relative_path is required".to_string())?;
        let confirmed = payload
            .get("confirmed")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let expected_base = payload
            .get("base_sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| "base_sha256 is required".to_string())?;
        let expected_next = payload
            .get("next_sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| "next_sha256 is required".to_string())?;

        let (_, existing, _) = self
            .read_mcp_json(harness_id, relative_path)
            .map_err(|err| self.sanitize_mcp_error(err))?;
        let updates = mcp_object_field(payload, "servers")?;
        let patches = mcp_object_field(payload, "server_patches")?;
        let remove = mcp_remove_list(payload)?;
        let (preview, merged) = compute_mcp_json_diff_with_patches(
            harness_id,
            relative_path,
            &existing,
            &updates,
            &patches,
            &remove,
            redactor,
        )
        .map_err(|err| self.sanitize_mcp_error(err))?;
        verify_mcp_apply(
            confirmed,
            expected_base,
            &preview.base_sha256,
            expected_next,
            &preview.next_sha256,
        )?;

        if preview.changed {
            let text = if relative_path.ends_with(".toml") {
                let toml_val: toml::Value = serde_json::from_value(merged)
                    .map_err(|err| format!("mcp_config_write: {err}"))?;
                toml::to_string_pretty(&toml_val)
                    .map_err(|err| format!("mcp_config_write: {err}"))?
            } else {
                serde_json::to_string_pretty(&merged)
                    .map_err(|err| format!("mcp_config_write: {err}"))?
                    + "\n"
            };
            self.write_mcp_config_atomic(harness_id, relative_path, &text)
                .map_err(|err| self.sanitize_mcp_error(err))?;
        }

        Ok(json!({
            "applied": true,
            "changed": preview.changed,
            "harness_id": harness_id,
            "relative_path": relative_path,
            "servers_key": preview.servers_key,
            "base_sha256": preview.base_sha256,
            "next_sha256": preview.next_sha256,
            "added_servers": preview.added_servers,
            "updated_servers": preview.updated_servers,
            "removed_servers": preview.removed_servers,
            "preserved_unknown_keys": preview.preserved_unknown_keys,
            "receipt_id": new_id(),
            "applied_at_ms": now_ms(),
        }))
    }

    fn ensure_mcp_parent_dirs(&self, relative_path: &str) -> Result<(), String> {
        let components: Vec<_> = Path::new(relative_path).components().collect();
        if components.len() < 2 {
            return Ok(());
        }
        let mut current = self.home.clone();
        for component in &components[..components.len() - 1] {
            let part = match component {
                std::path::Component::Normal(part) => part,
                _ => return Err("config_path_escape: MCP target path must be relative".into()),
            };
            current.push(part);
            match fs::symlink_metadata(&current) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(
                            "config_path_escape: refusing symlinked MCP config parent".into()
                        );
                    }
                    if !meta.is_dir() {
                        return Err(
                            "config_path_escape: MCP config parent is not a directory".into()
                        );
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    fs::create_dir(&current).map_err(|err| format!("mcp_config_write: {err}"))?;
                    fs::set_permissions(&current, fs::Permissions::from_mode(0o700))
                        .map_err(|err| format!("mcp_config_write: {err}"))?;
                }
                Err(err) => return Err(format!("mcp_config_write: {err}")),
            }
        }
        Ok(())
    }

    fn write_mcp_config_atomic(
        &self,
        harness_id: &str,
        relative_path: &str,
        content: &str,
    ) -> Result<(), String> {
        let target = self.resolve_mcp_target(harness_id, relative_path)?;
        self.ensure_mcp_parent_dirs(relative_path)?;
        let parent = target
            .parent()
            .ok_or_else(|| "config_path_escape: MCP target has no parent".to_string())?;
        let file_name = target
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("mcp-config");
        let tmp = parent.join(format!(".{file_name}.tmp.{}", new_id()));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(|err| format!("mcp_config_write: {err}"))?;
        let write_result = (|| -> Result<(), String> {
            file.write_all(content.as_bytes())
                .map_err(|err| format!("mcp_config_write: {err}"))?;
            file.sync_all()
                .map_err(|err| format!("mcp_config_write: {err}"))?;
            Ok(())
        })();
        drop(file);
        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        let final_target = match self.resolve_mcp_target(harness_id, relative_path) {
            Ok(path) => path,
            Err(err) => {
                let _ = fs::remove_file(&tmp);
                return Err(err);
            }
        };
        if final_target != target {
            let _ = fs::remove_file(&tmp);
            return Err("config_path_escape: MCP target changed during write".into());
        }
        if let Err(err) = fs::rename(&tmp, &target) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("mcp_config_write: {err}"));
        }
        let _ = fs::set_permissions(&target, fs::Permissions::from_mode(0o600));
        Ok(())
    }
}

/// EX12: Canonical OpenBrowser skill installer with frontmatter/version/hash verification
/// and owned symlink tracking.
pub struct SkillInstaller {
    source_root: PathBuf,
    receipts_dir: PathBuf,
    target_roots: Vec<PathBuf>,
}

impl SkillInstaller {
    pub fn new(source_root: PathBuf, receipts_dir: PathBuf, target_roots: Vec<PathBuf>) -> Self {
        Self {
            source_root,
            receipts_dir,
            target_roots,
        }
    }

    pub fn inventory(&self) -> Value {
        let mut skills = Vec::new();
        let mut digest_parts = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.source_root) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for p in dirs {
                let skill_md = p.join("SKILL.md");
                if p.is_dir() && skill_md.is_file() {
                    if let Ok(bytes) = fs::read(&skill_md) {
                        let name = p
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let text = String::from_utf8_lossy(&bytes);
                        let has_frontmatter =
                            text.starts_with("---\n") && text[4..].contains("\n---");
                        let has_description = has_frontmatter && text.contains("description:");
                        let file_sha = sha256_hex(&bytes);
                        let rel_path = format!("{name}/SKILL.md");
                        digest_parts.push(format!("{rel_path}:{file_sha}"));
                        skills.push(json!({
                            "path": rel_path,
                            "name": name,
                            "source_path": p.to_string_lossy(),
                            "sha256": file_sha,
                            "has_description": has_description,
                            "valid": has_frontmatter,
                            "frontmatter_valid": has_frontmatter,
                            "version": "0.2.0",
                        }));
                    }
                }
            }
        }
        let aggregate_sha = sha256_hex(digest_parts.join("\n").as_bytes());
        let all_valid = !skills.is_empty()
            && skills
                .iter()
                .all(|item| item["valid"].as_bool().unwrap_or(false));
        let source_canon = self.source_root.canonicalize().ok();
        let targets: Vec<Value> = self
            .target_roots
            .iter()
            .map(|root| {
                let target = root.join("openbrowser");
                let meta = fs::symlink_metadata(&target).ok();
                let is_symlink = meta
                    .as_ref()
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(false);
                let exists = meta.is_some();
                let symlink = if is_symlink {
                    fs::read_link(&target)
                        .ok()
                        .map(|p| p.to_string_lossy().into_owned())
                } else {
                    None
                };
                let current = if is_symlink {
                    match (target.canonicalize().ok(), source_canon.as_ref()) {
                        (Some(dest), Some(src)) => dest == *src,
                        _ => false,
                    }
                } else {
                    false
                };
                let conflict = if exists && !is_symlink {
                    Some("target exists and is not a symlink")
                } else {
                    None
                };
                json!({
                    "root": root.to_string_lossy(),
                    "target": target.to_string_lossy(),
                    "root_exists": root.is_dir(),
                    "exists": exists,
                    "symlink": symlink,
                    "current": current,
                    "conflict": conflict,
                })
            })
            .collect();
        json!({
            "source": self.source_root.to_string_lossy(),
            "source_root": self.source_root.to_string_lossy(),
            "version": "0.2.0",
            "sha256": aggregate_sha,
            "valid": all_valid,
            "targets": targets,
            "target_roots": self.target_roots.iter().map(|r| r.to_string_lossy()).collect::<Vec<_>>(),
            "skills": skills,
        })
    }

    pub fn install(&self) -> Result<Value, String> {
        ensure_private_dir(&self.receipts_dir)?;
        let inv = self.inventory();
        if !inv["valid"].as_bool().unwrap_or(false) {
            return Err("canonical skill frontmatter is invalid or no skills found".into());
        }
        let source_canon = self
            .source_root
            .canonicalize()
            .map_err(|e| format!("canonical skill source unavailable: {e}"))?;
        let mut results = Vec::new();
        for root in &self.target_roots {
            let target = root.join("openbrowser");
            if let Some(parent) = root.parent() {
                if !parent.exists() {
                    results.push(json!({
                        "root": root.to_string_lossy(),
                        "target": target.to_string_lossy(),
                        "status": "skipped",
                        "reason": "parent directory does not exist",
                    }));
                    continue;
                }
            }
            fs::create_dir_all(root).map_err(|e| e.to_string())?;
            let meta = fs::symlink_metadata(&target).ok();
            if let Some(m) = meta {
                if m.file_type().is_symlink() {
                    let current = target
                        .canonicalize()
                        .map(|dest| dest == source_canon)
                        .unwrap_or(false);
                    if current {
                        results.push(json!({
                            "root": root.to_string_lossy(),
                            "target": target.to_string_lossy(),
                            "status": "current",
                            "link": source_canon.to_string_lossy(),
                        }));
                        continue;
                    }
                    let _ = fs::remove_file(&target);
                } else {
                    results.push(json!({
                        "root": root.to_string_lossy(),
                        "target": target.to_string_lossy(),
                        "status": "conflict",
                        "reason": "target exists and is not a symlink",
                    }));
                    continue;
                }
            }
            let tmp = root.join(format!(".openbrowser.tmp-{}", std::process::id()));
            if fs::symlink_metadata(&tmp).is_ok() {
                let _ = fs::remove_file(&tmp);
            }
            unix_fs::symlink(&source_canon, &tmp).map_err(|e| e.to_string())?;
            fs::rename(&tmp, &target).map_err(|e| e.to_string())?;
            results.push(json!({
                "root": root.to_string_lossy(),
                "target": target.to_string_lossy(),
                "status": "linked",
                "link": source_canon.to_string_lossy(),
            }));
        }
        let generated_at_ms = now_ms();
        let receipt_path = self
            .receipts_dir
            .join(format!("skills-install-{generated_at_ms}.json"));
        let receipt = json!({
            "generated_at_ms": generated_at_ms,
            "installed_at_ms": generated_at_ms,
            "source": source_canon.to_string_lossy(),
            "version": inv["version"],
            "sha256": inv["sha256"],
            "skills": inv["skills"],
            "targets": results,
            "receipt_path": receipt_path.to_string_lossy(),
        });
        write_versioned(&receipt_path, &receipt)?;
        Ok(receipt)
    }

    /// Best-effort idempotent pre-install used on broker startup / extension open.
    /// Installs only when the canonical source is valid and at least one eligible
    /// target is missing or stale (never overwrites non-symlink conflicts).
    pub fn ensure_installed(&self) -> Option<Value> {
        let inv = self.inventory();
        if !inv["valid"].as_bool().unwrap_or(false) {
            return None;
        }
        let needs_install = self.target_roots.iter().any(|root| {
            let parent_ok = root.parent().map(Path::exists).unwrap_or(true);
            if !parent_ok {
                return false;
            }
            let target = root.join("openbrowser");
            match fs::symlink_metadata(&target) {
                Err(_) => true,
                Ok(m) if m.file_type().is_symlink() => {
                    let src = self.source_root.canonicalize().ok();
                    let dst = target.canonicalize().ok();
                    src.is_some() && dst != src
                }
                Ok(_) => false,
            }
        });
        if !needs_install {
            return None;
        }
        self.install().ok()
    }
}

/// EX34 / EX35 / EX36 / EX13 / EX32 / EX20 / EX21 combined parity domain store.
pub struct ParityDomainStore {
    data_dir: PathBuf,
    pub artifacts: BTreeMap<String, ArtifactRecord>,
    pub plugins: BTreeMap<String, PluginManifest>,
    pub plugin_receipts: Vec<PluginReceipt>,
    pub boards: BTreeMap<String, BoardState>,
    pub remote_hosts: BTreeMap<String, RemoteHostRecord>,
    pub paired_devices: BTreeMap<String, PairedDeviceRecord>,
    pub remote_routes: BTreeMap<String, RemoteRouteRecord>,
    pub remote_peers: BTreeMap<String, RemotePeerRecord>,
    pub orchestrators: BTreeMap<String, OrchestratorRun>,
    pub automations: BTreeMap<String, Value>,
    pub connectors: BTreeMap<String, Value>,
    pub runs: BTreeMap<String, Value>,
}

impl ParityDomainStore {
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        ensure_private_dir(data_dir)?;
        let load = |name: &str| {
            read_versioned(&data_dir.join(name))
                .ok()
                .and_then(|(_, d)| d)
        };
        let mut orchestrators: BTreeMap<String, OrchestratorRun> = load("orchestrators.json")
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let now = now_ms();
        for o in orchestrators.values_mut() {
            let _ = o.reconcile_after_restart(now);
        }
        let mut boards: BTreeMap<String, BoardState> = load("boards.json")
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        for board in boards.values_mut() {
            if let Ok(normalized) = normalize_board_state(board.clone()) {
                *board = normalized;
            }
        }
        if boards.is_empty() {
            let mut cols = BTreeMap::new();
            cols.insert("backlog".into(), vec![]);
            cols.insert("in_progress".into(), vec![]);
            cols.insert("review".into(), vec![]);
            cols.insert("done".into(), vec![]);
            boards.insert(
                "default".into(),
                BoardState {
                    workspace_id: "default".into(),
                    columns: cols,
                    cards: BTreeMap::new(),
                    group_by: "none".into(),
                    version: 1,
                },
            );
        }

        let mut store = Self {
            data_dir: data_dir.to_path_buf(),
            artifacts: load("artifacts.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            plugins: load("plugins.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            plugin_receipts: load("plugin_receipts.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            boards,
            remote_hosts: load("hosts.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            paired_devices: load("devices.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            remote_routes: load("routes.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            remote_peers: load("remote_peers.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            orchestrators,
            automations: load("automations.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            connectors: load("connectors.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            runs: load("runs.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
        };
        store.normalize_remote_records();
        Ok(store)
    }

    fn save_file<T: Serialize>(&self, name: &str, value: &T) -> Result<(), String> {
        let v = serde_json::to_value(value).map_err(|e| e.to_string())?;
        write_versioned(&self.data_dir.join(name), &v)
    }

    // --- EX34 Artifacts ---
    pub fn list_artifacts(&self) -> Vec<ArtifactRecord> {
        let mut items: Vec<ArtifactRecord> = self.artifacts.values().cloned().collect();
        items.sort_by(|a, b| {
            b.created_at_ms
                .cmp(&a.created_at_ms)
                .then_with(|| a.artifact_id.cmp(&b.artifact_id))
        });
        items
    }

    pub fn ingest_artifact(
        &mut self,
        name: &str,
        mime_type: &str,
        source_kind: &str,
        source_id: &str,
        content: &str,
        redactor: &Redactor,
    ) -> Result<ArtifactRecord, String> {
        let name = name.trim();
        let mime_type = mime_type.trim();
        let source_kind = source_kind.trim();
        let source_id = source_id.trim();
        validate_artifact_metadata(name, mime_type, source_kind, source_id, redactor)?;
        let bytes = content.as_bytes();
        let rec = ArtifactRecord {
            artifact_id: new_id(),
            name: name.to_string(),
            mime_type: mime_type.to_string(),
            source_kind: source_kind.to_string(),
            source_id: source_id.to_string(),
            sha256: sha256_hex(bytes),
            bytes: bytes.len(),
            state: "verified".into(),
            created_at_ms: now_ms(),
        };
        verify_artifact_for_serve(&rec, bytes, redactor, false)?;
        let blob_dir = self.data_dir.join("artifact_blobs");
        ensure_private_dir(&blob_dir)?;
        write_atomic_0600(&blob_dir.join(&rec.artifact_id), content)?;
        self.artifacts.insert(rec.artifact_id.clone(), rec.clone());
        self.save_file("artifacts.json", &self.artifacts)?;
        Ok(rec)
    }

    pub fn update_artifact_provenance(
        &mut self,
        artifact_id: &str,
        name: &str,
        mime_type: &str,
        source_kind: &str,
        source_id: &str,
        redactor: &Redactor,
    ) -> Result<ArtifactRecord, String> {
        let name = name.trim();
        let mime_type = mime_type.trim();
        let source_kind = source_kind.trim();
        let source_id = source_id.trim();
        validate_artifact_metadata(name, mime_type, source_kind, source_id, redactor)?;
        let rec = self
            .artifacts
            .get_mut(artifact_id)
            .ok_or_else(|| "unknown artifact_id".to_string())?;
        rec.name = name.to_string();
        rec.mime_type = mime_type.to_string();
        rec.source_kind = source_kind.to_string();
        rec.source_id = source_id.to_string();
        let cloned = rec.clone();
        self.save_file("artifacts.json", &self.artifacts)?;
        Ok(cloned)
    }

    pub fn inspect_artifact(
        &self,
        artifact_id: &str,
        redactor: &Redactor,
    ) -> Result<Value, String> {
        let rec = self
            .artifacts
            .get(artifact_id)
            .ok_or_else(|| "unknown artifact_id".to_string())?;
        let blob_path = self.data_dir.join("artifact_blobs").join(artifact_id);
        let bytes = fs::read(&blob_path).map_err(|_| "artifact blob missing".to_string())?;
        verify_artifact_for_serve(rec, &bytes, redactor, false)?;
        Ok(json!({
            "artifact": rec,
            "content": String::from_utf8_lossy(&bytes),
        }))
    }

    pub fn read_artifact_chunk(
        &self,
        artifact_id: &str,
        offset: usize,
        max_bytes: usize,
        redactor: &Redactor,
    ) -> Result<Value, String> {
        if max_bytes == 0 || max_bytes > MAX_ARTIFACT_CHUNK_BYTES {
            return Err(format!(
                "invalid_artifact_chunk: max_bytes must be between 1 and {MAX_ARTIFACT_CHUNK_BYTES}"
            ));
        }
        let rec = self
            .artifacts
            .get(artifact_id)
            .ok_or_else(|| "unknown artifact_id".to_string())?;
        let blob_path = self.data_dir.join("artifact_blobs").join(artifact_id);
        let bytes = fs::read(&blob_path).map_err(|_| "artifact blob missing".to_string())?;
        verify_artifact_for_serve(rec, &bytes, redactor, false)?;
        if offset > bytes.len() {
            return Err("invalid_artifact_chunk: offset is past the artifact end".into());
        }
        let end = (offset + max_bytes).min(bytes.len());
        let chunk = &bytes[offset..end];
        Ok(json!({
            "artifact": rec,
            "offset": offset,
            "next_offset": end,
            "total_bytes": bytes.len(),
            "eof": end >= bytes.len(),
            "encoding": "base64",
            "data_base64": base64::engine::general_purpose::STANDARD.encode(chunk),
        }))
    }

    // --- EX35 Plugins ---
    pub fn preview_plugin_manifest_digest(
        &self,
        manifest: &PluginManifest,
        redactor: &Redactor,
    ) -> Result<String, String> {
        manifest.validate_fields(redactor, false)?;
        Ok(plugin_manifest_digest(manifest))
    }

    fn append_plugin_receipt(
        &mut self,
        action: &str,
        manifest: &PluginManifest,
        manifest_sha256: &str,
    ) -> Result<PluginReceipt, String> {
        let receipt = PluginReceipt {
            schema: 1,
            receipt_id: new_id(),
            action: action.to_string(),
            plugin_id: manifest.plugin_id.clone(),
            name: manifest.name.clone(),
            version: manifest.version.clone(),
            pinned_sha256: manifest.pinned_sha256.clone(),
            manifest_sha256: manifest_sha256.to_string(),
            capabilities: manifest.capabilities.clone(),
            state: manifest.state.clone(),
            worker_capabilities_active: manifest.worker_capabilities_active,
            remote_code_url: manifest.remote_code_url.clone(),
            issuer: "openbrowser-broker".into(),
            created_at_ms: now_ms(),
        };
        self.plugin_receipts.push(receipt.clone());
        if self.plugin_receipts.len() > 500 {
            let excess = self.plugin_receipts.len() - 500;
            self.plugin_receipts.drain(0..excess);
        }
        self.save_file("plugin_receipts.json", &self.plugin_receipts)?;
        Ok(receipt)
    }

    pub fn list_plugin_receipts(
        &self,
        plugin_id: Option<&str>,
        limit: usize,
    ) -> Vec<PluginReceipt> {
        let max = limit.clamp(1, 100);
        self.plugin_receipts
            .iter()
            .rev()
            .filter(|receipt| plugin_id.is_none_or(|id| receipt.plugin_id == id))
            .take(max)
            .cloned()
            .collect()
    }

    pub fn install_plugin(
        &mut self,
        mut manifest: PluginManifest,
        redactor: &Redactor,
    ) -> Result<(PluginManifest, PluginReceipt), String> {
        manifest.pinned_sha256 = manifest.pinned_sha256.to_ascii_lowercase();
        manifest.validate(redactor)?;
        let manifest_sha256 = plugin_manifest_digest(&manifest);
        if manifest.pinned_sha256 != manifest_sha256 {
            return Err(format!(
                "pinned_digest_mismatch: pinned_sha256 does not match the canonical manifest digest {manifest_sha256}"
            ));
        }
        manifest.state = "verifying".into();
        manifest.worker_capabilities_active = false;
        self.plugins
            .insert(manifest.plugin_id.clone(), manifest.clone());
        self.save_file("plugins.json", &self.plugins)?;
        let receipt = self.append_plugin_receipt("installed", &manifest, &manifest_sha256)?;
        Ok((manifest, receipt))
    }

    pub fn enable_plugin(
        &mut self,
        plugin_id: &str,
        verified_sha256: &str,
        redactor: &Redactor,
    ) -> Result<(PluginManifest, PluginReceipt), String> {
        let mut candidate = self
            .plugins
            .get(plugin_id)
            .cloned()
            .ok_or_else(|| "unknown plugin_id".to_string())?;
        let actual_manifest_sha256 = plugin_manifest_digest(&candidate);
        let supplied = verified_sha256.to_ascii_lowercase();
        let verify_result = if !supplied.is_empty() && supplied != actual_manifest_sha256 {
            candidate.state = "failed".into();
            candidate.worker_capabilities_active = false;
            Err(
                "enable_before_verify: provided digest does not match the current manifest"
                    .to_string(),
            )
        } else {
            candidate
                .validate(redactor)
                .and_then(|_| candidate.verify_and_enable(&actual_manifest_sha256))
        };
        if let Err(error) = verify_result {
            self.plugins
                .insert(plugin_id.to_string(), candidate.clone());
            self.save_file("plugins.json", &self.plugins)?;
            let _ = self.append_plugin_receipt("failed", &candidate, &actual_manifest_sha256);
            return Err(error);
        }
        self.plugins
            .insert(plugin_id.to_string(), candidate.clone());
        self.save_file("plugins.json", &self.plugins)?;
        let receipt = self.append_plugin_receipt("enabled", &candidate, &actual_manifest_sha256)?;
        Ok((candidate, receipt))
    }

    pub fn disable_plugin(
        &mut self,
        plugin_id: &str,
    ) -> Result<(PluginManifest, PluginReceipt), String> {
        let p = self
            .plugins
            .get_mut(plugin_id)
            .ok_or_else(|| "unknown plugin_id".to_string())?;
        p.disable();
        let cloned = p.clone();
        self.save_file("plugins.json", &self.plugins)?;
        let manifest_sha256 = plugin_manifest_digest(&cloned);
        let receipt = self.append_plugin_receipt("disabled", &cloned, &manifest_sha256)?;
        Ok((cloned, receipt))
    }

    pub fn remove_plugin(
        &mut self,
        plugin_id: &str,
    ) -> Result<(bool, Option<PluginReceipt>), String> {
        let Some(manifest) = self.plugins.remove(plugin_id) else {
            return Ok((false, None));
        };
        self.save_file("plugins.json", &self.plugins)?;
        let manifest_sha256 = plugin_manifest_digest(&manifest);
        let receipt = self.append_plugin_receipt("removed", &manifest, &manifest_sha256)?;
        Ok((true, Some(receipt)))
    }

    // --- EX36 Boards ---
    pub fn get_board(&self, workspace_id: &str) -> BoardState {
        self.boards.get(workspace_id).cloned().unwrap_or_else(|| {
            let mut cols = BTreeMap::new();
            cols.insert("backlog".into(), vec![]);
            cols.insert("in_progress".into(), vec![]);
            cols.insert("review".into(), vec![]);
            cols.insert("done".into(), vec![]);
            BoardState {
                workspace_id: workspace_id.into(),
                columns: cols,
                cards: BTreeMap::new(),
                group_by: "none".into(),
                version: 1,
            }
        })
    }

    pub fn set_board_layout(
        &mut self,
        workspace_id: &str,
        cmd: Option<BoardMoveCommand>,
        direct: Option<BoardState>,
    ) -> Result<BoardState, String> {
        let next = if let Some(move_cmd) = cmd {
            let cur = self.get_board(workspace_id);
            apply_board_move(&cur, &move_cmd)?
        } else if let Some(board) = direct {
            if board.workspace_id != workspace_id {
                return Err("cross_board_move_leaks: workspace_id mismatch".into());
            }
            let cur = self.get_board(workspace_id);
            let expected_version = cur
                .version
                .checked_add(1)
                .ok_or_else(|| "invalid_board_layout: board version overflow".to_string())?;
            if board.version != expected_version {
                return Err(format!(
                    "board_version_conflict: expected version {expected_version}, got {}",
                    board.version
                ));
            }
            normalize_board_state(board)?
        } else {
            return Err("move command or board layout is required".into());
        };
        if next.workspace_id != workspace_id {
            return Err("cross_board_move_leaks: workspace_id mismatch".into());
        }
        validate_board_state(&next)?;
        self.boards.insert(workspace_id.to_string(), next.clone());
        self.save_file("boards.json", &self.boards)?;
        Ok(next)
    }

    // --- EX13 Remote hosts, routes, devices, and paired peers ---
    pub fn remote_pair_start(
        &mut self,
        name: &str,
        route_url: &str,
        tls_pin_sha256: Option<&str>,
        permission_ceiling: &str,
        remote_opt_in: bool,
    ) -> Result<(RemoteHostRecord, RemoteRouteRecord), String> {
        let clean_name = name.trim();
        if clean_name.is_empty()
            || clean_name.chars().count() > 120
            || clean_name.chars().any(char::is_control)
        {
            return Err(
                "invalid_remote_name: host name is required and must be at most 120 characters"
                    .into(),
            );
        }
        let ceiling = validate_remote_permission_mode(permission_ceiling)?;
        let clean_pin = normalize_tls_pin_sha256(tls_pin_sha256)?;
        let clean_route =
            validate_remote_route(route_url, clean_pin.as_deref(), remote_opt_in, false)?;
        let transport = remote_route_transport(&clean_route)?.to_string();
        let now = now_ms();
        let host_id = new_id();
        let route_id = new_id();
        let rec = RemoteHostRecord {
            host_id: host_id.clone(),
            environment_id: new_id(),
            name: clean_name.to_string(),
            route_id: route_id.clone(),
            route_url: clean_route.clone(),
            tls_pin_sha256: clean_pin,
            identity_verified: false,
            verified_at_ms: None,
            remote_host_id: None,
            transport_identity: remote_transport_identity(&clean_route).to_string(),
            permission_ceiling: ceiling,
            state: "pairing".into(),
            updated_at_ms: now,
            last_connected_at_ms: None,
            last_error: None,
        };
        let route = RemoteRouteRecord {
            route_id: route_id.clone(),
            host_id: host_id.clone(),
            route_url: clean_route,
            transport,
            state: "configured".into(),
            created_at_ms: now,
            updated_at_ms: now,
        };
        self.remote_hosts.insert(host_id, rec.clone());
        self.remote_routes.insert(route_id, route.clone());
        self.save_file("hosts.json", &self.remote_hosts)?;
        self.save_file("routes.json", &self.remote_routes)?;
        Ok((rec, route))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn remote_pair_finalize(
        &mut self,
        host_id: &str,
        device_label: &str,
        client_id: &str,
        explicit_consent: bool,
        remote_device_id: &str,
        remote_host_id: &str,
        remote_permission_ceiling: &str,
    ) -> Result<(RemoteHostRecord, PairedDeviceRecord, RemoteRouteRecord), String> {
        if !explicit_consent {
            return Err("explicit_consent_required: explicit user consent is required to pair a remote device".into());
        }
        for (label, value) in [
            ("device_label", device_label),
            ("client_id", client_id),
            ("remote_device_id", remote_device_id),
            ("remote_host_id", remote_host_id),
        ] {
            if value.trim().is_empty() || value.chars().any(char::is_control) || value.len() > 200 {
                return Err(format!("invalid_remote_{label}: value is invalid"));
            }
        }
        let remote_ceiling = validate_remote_permission_mode(remote_permission_ceiling)?;
        let now = now_ms();
        let (host_snapshot, effective_ceiling, route_id, environment_id) = {
            let host = self
                .remote_hosts
                .get_mut(host_id)
                .ok_or_else(|| "unknown remote host_id".to_string())?;
            if host.state != "pairing" {
                return Err(format!(
                    "invalid_remote_state: pairing cannot complete while host is '{}'",
                    host.state
                ));
            }
            let effective = intersect_permission_mode(&host.permission_ceiling, &remote_ceiling)?;
            host.mark_verified(remote_host_id, now);
            host.permission_ceiling = effective.clone();
            host.state = "paired".into();
            host.last_error = None;
            (
                host.clone(),
                effective,
                host.route_id.clone(),
                host.environment_id.clone(),
            )
        };
        if let Some(route) = self.remote_routes.get_mut(&route_id) {
            route.state = "paired".into();
            route.updated_at_ms = now;
        }
        let dev = PairedDeviceRecord {
            device_id: remote_device_id.to_string(),
            host_id: host_id.to_string(),
            environment_id,
            route_id,
            remote_device_id: Some(remote_device_id.to_string()),
            client_id: client_id.to_string(),
            label: device_label.to_string(),
            permission_ceiling: effective_ceiling,
            revoked: false,
            peer_revoke_pending: false,
            created_at_ms: now,
            last_seen_ms: now,
            verified_at_ms: now,
        };
        self.paired_devices
            .insert(dev.device_id.clone(), dev.clone());
        let route_snapshot = self
            .remote_routes
            .get(&host_snapshot.route_id)
            .cloned()
            .ok_or_else(|| "remote route record is missing".to_string())?;
        self.save_file("hosts.json", &self.remote_hosts)?;
        self.save_file("devices.json", &self.paired_devices)?;
        self.save_file("routes.json", &self.remote_routes)?;
        Ok((host_snapshot, dev, route_snapshot))
    }

    pub fn remote_pair_failed(&mut self, host_id: &str, error: &str) -> Result<(), String> {
        if let Some(host) = self.remote_hosts.get_mut(host_id) {
            if host.state == "pairing" {
                host.last_error = Some(error.chars().take(300).collect());
                host.updated_at_ms = now_ms();
                self.save_file("hosts.json", &self.remote_hosts)?;
            }
        }
        Ok(())
    }

    pub fn remote_connect_prepare(
        &self,
        host_id: &str,
        device_id: &str,
        requested_mode: &str,
        fallback_loopback: bool,
        remote_opt_in: bool,
    ) -> Result<(RemoteHostRecord, PairedDeviceRecord, String), String> {
        let host = self
            .remote_hosts
            .get(host_id)
            .cloned()
            .ok_or_else(|| "unknown remote host_id".to_string())?;
        let _ = validate_remote_route(
            &host.route_url,
            host.tls_pin_sha256.as_deref(),
            remote_opt_in,
            fallback_loopback,
        )?;
        let device = self
            .paired_devices
            .get(device_id)
            .cloned()
            .ok_or_else(|| "unknown device_id".to_string())?;
        let effective =
            verify_remote_device_reconnect(&host, &device, requested_mode, &host.route_id)?;
        Ok((host, device, effective))
    }

    pub fn remote_connect_complete(
        &mut self,
        host_id: &str,
        device_id: &str,
        route_id: &str,
        server_host_id: &str,
        remote_permission_ceiling: &str,
        requested_mode: &str,
    ) -> Result<
        (
            RemoteHostRecord,
            PairedDeviceRecord,
            RemoteRouteRecord,
            String,
        ),
        String,
    > {
        let remote_ceiling = validate_remote_permission_mode(remote_permission_ceiling)?;
        let now = now_ms();
        let (host_snapshot, device_snapshot, route_snapshot, effective) = {
            let host = self
                .remote_hosts
                .get_mut(host_id)
                .ok_or_else(|| "unknown remote host_id".to_string())?;
            verify_remote_server_binding(host, route_id, server_host_id)?;
            if host.state == "revoked" {
                return Err("revoked_host_reconnects: remote host has been revoked".into());
            }
            let device = self
                .paired_devices
                .get_mut(device_id)
                .ok_or_else(|| "unknown device_id".to_string())?;
            if device.revoked {
                return Err("revoked_device_reconnects: device has been revoked".into());
            }
            if device.host_id != host.host_id {
                return Err(
                    "device_cross_host_connect: device is bound to a different host".into(),
                );
            }
            if device.route_id != route_id || device.route_id != host.route_id {
                return Err(
                    "route_substitution: device is bound to a different route generation".into(),
                );
            }
            let host_ceiling =
                intersect_permission_mode(&host.permission_ceiling, &remote_ceiling)?;
            let link_ceiling =
                intersect_permission_mode(&host_ceiling, &device.permission_ceiling)?;
            let effective = intersect_permission_mode(&link_ceiling, requested_mode)?;
            host.mark_verified(server_host_id, now);
            host.permission_ceiling = link_ceiling;
            host.state = "connected".into();
            host.last_connected_at_ms = Some(now);
            host.last_error = None;
            device.last_seen_ms = now;
            (
                host.clone(),
                device.clone(),
                self.remote_routes
                    .get(route_id)
                    .cloned()
                    .ok_or_else(|| "remote route record is missing".to_string())?,
                effective,
            )
        };
        if let Some(route) = self.remote_routes.get_mut(route_id) {
            route.state = "active".into();
            route.updated_at_ms = now;
        }
        let route_snapshot = self
            .remote_routes
            .get(route_id)
            .cloned()
            .unwrap_or(route_snapshot);
        self.save_file("hosts.json", &self.remote_hosts)?;
        self.save_file("devices.json", &self.paired_devices)?;
        self.save_file("routes.json", &self.remote_routes)?;
        Ok((host_snapshot, device_snapshot, route_snapshot, effective))
    }

    pub fn remote_connect_failed(&mut self, host_id: &str, error: &str) -> Result<(), String> {
        let now = now_ms();
        let route_id = if let Some(host) = self.remote_hosts.get_mut(host_id) {
            if host.state == "revoked" {
                return Ok(());
            }
            host.state = if matches!(
                host.state.as_str(),
                "connected" | "degraded" | "reconnecting"
            ) {
                "degraded".into()
            } else {
                "failed".into()
            };
            host.last_error = Some(error.chars().take(300).collect());
            host.updated_at_ms = now;
            host.route_id.clone()
        } else {
            return Ok(());
        };
        if let Some(route) = self.remote_routes.get_mut(&route_id) {
            route.state = "failed".into();
            route.updated_at_ms = now;
        }
        self.save_file("hosts.json", &self.remote_hosts)?;
        self.save_file("routes.json", &self.remote_routes)?;
        Ok(())
    }

    pub fn remote_disconnect(
        &mut self,
        host_id: &str,
    ) -> Result<(RemoteHostRecord, RemoteRouteRecord), String> {
        let now = now_ms();
        let route_id = {
            let host = self
                .remote_hosts
                .get_mut(host_id)
                .ok_or_else(|| "unknown remote host_id".to_string())?;
            if host.state == "revoked" {
                return Err("revoked_host_reconnects: remote host has been revoked".into());
            }
            if host.state != "disconnected" {
                host.state = "disconnected".into();
                host.last_error = None;
                host.updated_at_ms = now;
            }
            host.route_id.clone()
        };
        let route = self
            .remote_routes
            .get_mut(&route_id)
            .ok_or_else(|| "remote route record is missing".to_string())?;
        if route.state != "revoked" {
            route.state = "disconnected".into();
            route.updated_at_ms = now;
        }
        let host_snapshot = self.remote_hosts.get(host_id).cloned().unwrap();
        let route_snapshot = route.clone();
        self.save_file("hosts.json", &self.remote_hosts)?;
        self.save_file("routes.json", &self.remote_routes)?;
        Ok((host_snapshot, route_snapshot))
    }

    pub fn remote_set_route(
        &mut self,
        host_id: &str,
        route_url: &str,
        tls_pin_sha256: Option<&str>,
        remote_opt_in: bool,
    ) -> Result<(RemoteHostRecord, RemoteRouteRecord), String> {
        let clean_pin = normalize_tls_pin_sha256(tls_pin_sha256)?;
        let clean_route =
            validate_remote_route(route_url, clean_pin.as_deref(), remote_opt_in, false)?;
        let transport = remote_route_transport(&clean_route)?.to_string();
        let now = now_ms();
        let route_id = new_id();
        let (host_snapshot, route_snapshot) = {
            let host = self
                .remote_hosts
                .get_mut(host_id)
                .ok_or_else(|| "unknown remote host_id".to_string())?;
            if matches!(host.state.as_str(), "unpaired" | "pairing" | "revoked") {
                return Err(format!(
                    "invalid_remote_state: cannot change route while host is '{}'",
                    host.state
                ));
            }
            host.clear_verification_for_route(
                route_id.clone(),
                clean_route.clone(),
                clean_pin,
                now,
            );
            for device in self.paired_devices.values_mut() {
                if device.host_id == host.host_id {
                    device.route_id = route_id.clone();
                }
            }
            let route = RemoteRouteRecord {
                route_id: route_id.clone(),
                host_id: host_id.to_string(),
                route_url: clean_route,
                transport,
                state: "configured".into(),
                created_at_ms: now,
                updated_at_ms: now,
            };
            self.remote_routes.insert(route_id, route.clone());
            (host.clone(), route)
        };
        self.save_file("hosts.json", &self.remote_hosts)?;
        self.save_file("devices.json", &self.paired_devices)?;
        self.save_file("routes.json", &self.remote_routes)?;
        Ok((host_snapshot, route_snapshot))
    }

    pub fn remote_revoke_host_or_device(
        &mut self,
        id: &str,
    ) -> Result<RemoteRevocationResult, String> {
        let now = now_ms();
        let mut host_ids = Vec::new();
        let mut device_ids = Vec::new();
        let mut route_ids = Vec::new();
        if let Some(host) = self.remote_hosts.get_mut(id) {
            host.state = "revoked".into();
            host.identity_verified = false;
            host.updated_at_ms = now;
            host_ids.push(host.host_id.clone());
            for device in self.paired_devices.values_mut() {
                if device.host_id == host.host_id {
                    // A device whose revocation was already acknowledged by the peer
                    // must not re-enter the pending queue. Its device credential has
                    // been deleted, so requeueing it would create undeliverable state.
                    if !device.revoked {
                        device.peer_revoke_pending = true;
                    }
                    device.revoked = true;
                    device.last_seen_ms = now;
                    device_ids.push(device.device_id.clone());
                }
            }
            for route in self.remote_routes.values_mut() {
                if route.host_id == host.host_id {
                    route.state = "revoked".into();
                    route.updated_at_ms = now;
                    route_ids.push(route.route_id.clone());
                }
            }
        } else if let Some(device) = self.paired_devices.get_mut(id) {
            if !device.revoked {
                device.peer_revoke_pending = true;
            }
            device.revoked = true;
            device.last_seen_ms = now;
            device_ids.push(device.device_id.clone());
            if let Some(host) = self.remote_hosts.get_mut(&device.host_id) {
                if host.state == "connected" {
                    host.state = "paired".into();
                    host.updated_at_ms = now;
                }
            }
            if let Some(route) = self.remote_routes.get_mut(&device.route_id) {
                if route.state == "active" {
                    route.state = "paired".into();
                    route.updated_at_ms = now;
                }
            }
        }
        let revoked = !host_ids.is_empty() || !device_ids.is_empty();
        if revoked {
            self.save_file("hosts.json", &self.remote_hosts)?;
            self.save_file("devices.json", &self.paired_devices)?;
            self.save_file("routes.json", &self.remote_routes)?;
        }
        Ok(RemoteRevocationResult {
            revoked,
            host_ids,
            device_ids,
            route_ids,
        })
    }

    pub fn remote_peer_revocation_delivered(&mut self, device_id: &str) -> Result<(), String> {
        let Some(device) = self.paired_devices.get_mut(device_id) else {
            return Ok(());
        };
        if device.peer_revoke_pending {
            device.peer_revoke_pending = false;
            self.save_file("devices.json", &self.paired_devices)?;
        }
        Ok(())
    }

    pub fn remote_pending_revocations(&self) -> Vec<String> {
        self.paired_devices
            .values()
            .filter(|device| device.revoked && device.peer_revoke_pending)
            .map(|device| device.device_id.clone())
            .collect()
    }

    fn normalize_remote_records(&mut self) {
        let now = now_ms();
        let mut hosts_changed = false;
        let mut routes_changed = false;
        let mut devices_changed = false;
        let host_ids: Vec<String> = self.remote_hosts.keys().cloned().collect();
        for host_id in host_ids {
            let route_missing = {
                let host = &self.remote_hosts[&host_id];
                host.route_id.is_empty() || !self.remote_routes.contains_key(&host.route_id)
            };
            if route_missing {
                let (route_url, revoked) = {
                    let host = &self.remote_hosts[&host_id];
                    (host.route_url.clone(), host.state == "revoked")
                };
                let route_id = new_id();
                let transport = remote_route_transport(&route_url)
                    .map(str::to_string)
                    .unwrap_or_else(|_| {
                        if route_url.starts_with("wss://") {
                            "wss".to_string()
                        } else {
                            "ws-loopback".to_string()
                        }
                    });
                let route_state = if revoked { "revoked" } else { "configured" };
                self.remote_routes.insert(
                    route_id.clone(),
                    RemoteRouteRecord {
                        route_id: route_id.clone(),
                        host_id: host_id.clone(),
                        route_url,
                        transport,
                        state: route_state.to_string(),
                        created_at_ms: now,
                        updated_at_ms: now,
                    },
                );
                if let Some(host) = self.remote_hosts.get_mut(&host_id) {
                    host.route_id = route_id;
                    if !revoked {
                        host.identity_verified = false;
                        host.verified_at_ms = None;
                        host.remote_host_id = None;
                    }
                    host.updated_at_ms = now;
                }
                hosts_changed = true;
                routes_changed = true;
            }
            let identity_missing = {
                let host = &self.remote_hosts[&host_id];
                host.state != "revoked"
                    && host.state != "unpaired"
                    && !host.identity_verified
                    && host.remote_host_id.is_none()
            };
            if identity_missing {
                if let Some(host) = self.remote_hosts.get_mut(&host_id) {
                    host.state = "unpaired".into();
                    host.last_error = Some(
                        "re-pair required: remote identity verification was not recorded".into(),
                    );
                    host.updated_at_ms = now;
                }
                hosts_changed = true;
            }
        }
        for device in self.paired_devices.values_mut() {
            if device.route_id.is_empty() {
                if let Some(host) = self.remote_hosts.get(&device.host_id) {
                    device.route_id = host.route_id.clone();
                    devices_changed = true;
                }
            }
        }
        if hosts_changed {
            let _ = self.save_file("hosts.json", &self.remote_hosts);
        }
        if routes_changed {
            let _ = self.save_file("routes.json", &self.remote_routes);
        }
        if devices_changed {
            let _ = self.save_file("devices.json", &self.paired_devices);
        }
    }

    pub fn remote_peer_create(
        &mut self,
        device_id: &str,
        peer_host_id: &str,
        permission_ceiling: &str,
    ) -> Result<RemotePeerRecord, String> {
        if device_id.is_empty()
            || peer_host_id.is_empty()
            || device_id.len() > 200
            || peer_host_id.len() > 200
            || device_id.chars().any(char::is_control)
            || peer_host_id.chars().any(char::is_control)
        {
            return Err("invalid_remote_peer: device_id and peer_host_id are required".into());
        }
        let ceiling = validate_remote_permission_mode(permission_ceiling)?;
        let now = now_ms();
        let rec = RemotePeerRecord {
            device_id: device_id.to_string(),
            peer_host_id: peer_host_id.to_string(),
            permission_ceiling: ceiling,
            revoked: false,
            created_at_ms: now,
            last_seen_ms: now,
            revoked_at_ms: None,
        };
        self.remote_peers.insert(device_id.to_string(), rec.clone());
        self.save_file("remote_peers.json", &self.remote_peers)?;
        Ok(rec)
    }

    pub fn remote_peer_get(&self, device_id: &str) -> Option<RemotePeerRecord> {
        self.remote_peers.get(device_id).cloned()
    }

    pub fn remote_peer_touch(&mut self, device_id: &str) -> Result<(), String> {
        let Some(peer) = self.remote_peers.get_mut(device_id) else {
            return Err("unknown remote peer".into());
        };
        peer.last_seen_ms = now_ms();
        self.save_file("remote_peers.json", &self.remote_peers)
    }

    pub fn remote_peer_revoke(&mut self, device_id: &str) -> Result<bool, String> {
        let now = now_ms();
        let Some(peer) = self.remote_peers.get_mut(device_id) else {
            return Ok(false);
        };
        if !peer.revoked {
            peer.revoked = true;
            peer.revoked_at_ms = Some(now);
            peer.last_seen_ms = now;
            self.save_file("remote_peers.json", &self.remote_peers)?;
        }
        Ok(true)
    }

    // --- EX32 Orchestrator ---
    pub fn plan_orchestrator(
        &mut self,
        parent_thread_id: String,
        parent_permission_mode: String,
        max_workers: usize,
    ) -> Result<OrchestratorRun, String> {
        let run = OrchestratorRun::new(
            new_id(),
            parent_thread_id,
            parent_permission_mode,
            max_workers,
            now_ms(),
        );
        self.orchestrators
            .insert(run.orchestrator_id.clone(), run.clone());
        self.save_file("orchestrators.json", &self.orchestrators)?;
        Ok(run)
    }

    pub fn save_orchestrators(&self) -> Result<(), String> {
        self.save_file("orchestrators.json", &self.orchestrators)
    }

    pub fn save_automations(&self) -> Result<(), String> {
        self.save_file("automations.json", &self.automations)
    }

    pub fn save_connectors(&self) -> Result<(), String> {
        self.save_file("connectors.json", &self.connectors)
    }

    pub fn save_runs(&self) -> Result<(), String> {
        self.save_file("runs.json", &self.runs)
    }

    pub fn canonical_summary_sha(&self) -> String {
        sha256_hex(
            canonical_json(&json!({
                "artifacts": self.artifacts.len(),
                "plugins": self.plugins.len(),
                "boards": self.boards.len(),
                "hosts": self.remote_hosts.len(),
                "orchestrators": self.orchestrators.len(),
            }))
            .as_bytes(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_board_layout_rejects_cross_workspace_and_persists_matching_workspace() {
        let dir = std::env::temp_dir().join(format!("ob-domain-board-{}", new_id()));
        fs::create_dir_all(&dir).unwrap();
        let mut store = ParityDomainStore::open(&dir).unwrap();
        let mut columns = BTreeMap::new();
        columns.insert(
            "backlog".to_string(),
            vec!["Triage runtime checks".to_string()],
        );
        columns.insert("in_progress".to_string(), Vec::new());
        columns.insert("review".to_string(), Vec::new());
        columns.insert("done".to_string(), Vec::new());

        let mismatched = BoardState {
            workspace_id: "other".into(),
            columns: columns.clone(),
            cards: BTreeMap::new(),
            group_by: "none".into(),
            version: 2,
        };
        let err = store
            .set_board_layout("default", None, Some(mismatched))
            .unwrap_err();
        assert!(err.starts_with("cross_board_move_leaks"), "{err}");
        assert!(store.get_board("default").columns["backlog"].is_empty());

        let direct = BoardState {
            workspace_id: "default".into(),
            columns,
            cards: BTreeMap::new(),
            group_by: "none".into(),
            version: 2,
        };
        let saved = store
            .set_board_layout("default", None, Some(direct))
            .unwrap();
        assert_eq!(saved.columns["backlog"], vec!["Triage runtime checks"]);
        let stale = store
            .set_board_layout("default", None, Some(saved.clone()))
            .unwrap_err();
        assert!(stale.starts_with("board_version_conflict"), "{stale}");
        assert_eq!(saved.cards["Triage runtime checks"].kind, "task");

        store
            .set_board_layout(
                "default",
                Some(BoardMoveCommand {
                    workspace_id: "default".into(),
                    card_id: "Triage runtime checks".into(),
                    from_column: "backlog".into(),
                    to_column: "review".into(),
                    to_index: 0,
                    input_source: "pointer".into(),
                }),
                None,
            )
            .unwrap();

        let reopened = ParityDomainStore::open(&dir).unwrap();
        assert_eq!(
            reopened.get_board("default").columns["review"],
            vec!["Triage runtime checks"]
        );
        assert!(reopened.get_board("default").columns["backlog"].is_empty());

        let cross_move = store.set_board_layout(
            "default",
            Some(BoardMoveCommand {
                workspace_id: "other".into(),
                card_id: "Triage runtime checks".into(),
                from_column: "review".into(),
                to_column: "backlog".into(),
                to_index: 0,
                input_source: "keyboard".into(),
            }),
            None,
        );
        assert!(cross_move
            .unwrap_err()
            .starts_with("cross_board_move_leaks"));
        let _ = fs::remove_dir_all(&dir);
    }
}
