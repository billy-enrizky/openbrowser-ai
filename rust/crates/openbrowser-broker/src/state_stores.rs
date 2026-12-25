use crate::store::{
    ensure_private_dir, new_id, now_ms, read_versioned, write_atomic_0600, write_versioned,
    EventStore,
};
use openbrowser_broker_core::orchestrator::OrchestratorRun;
use openbrowser_broker_core::protocol::{canonical_json, sha256_hex};
use openbrowser_broker_core::queue::{ThreadDraft, ThreadQueueState};
use openbrowser_broker_core::redaction::Redactor;
use openbrowser_broker_core::remote_policy::{
    validate_remote_route, verify_device_reconnect, PairedDeviceRecord, RemoteHostRecord,
};
use openbrowser_broker_core::settings_mcp::{
    allowlisted_mcp_relative_path, compute_mcp_json_diff, verify_mcp_apply, BrokerPreferences,
};
use openbrowser_broker_core::tab_audit::{
    validate_tab_action_record, TabAuditValidationError, ValidatedTabAction,
};
use openbrowser_broker_core::workspace_stores::{
    apply_board_move, verify_artifact_for_serve, ArtifactRecord, BoardMoveCommand, BoardState,
    PluginManifest,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs as unix_fs;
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
        let id = new_id();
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
            pinned: payload.get("pinned").and_then(Value::as_bool).unwrap_or(false),
            draft: payload.get("draft").and_then(Value::as_bool).unwrap_or(false),
            project: payload.get("project").and_then(Value::as_str).map(str::to_string),
            branch: payload.get("branch").and_then(Value::as_str).map(str::to_string),
            worktree: payload.get("worktree").and_then(Value::as_str).map(str::to_string),
            harness_id: payload.get("harness_id").and_then(Value::as_str).map(str::to_string),
            model_id: payload.get("model_id").and_then(Value::as_str).map(str::to_string),
            effort_id: payload.get("effort_id").and_then(Value::as_str).map(str::to_string),
            permission_mode: payload.get("permission_mode").and_then(Value::as_str).map(str::to_string),
            pr_url: payload.get("pr_url").and_then(Value::as_str).map(str::to_string),
            messages: Vec::new(),
            created_at_ms: now,
            updated_at_ms: now,
        };
        self.threads.insert(id.clone(), rec.clone());
        self.queues.insert(id, ThreadQueueState::new(&rec.thread_id));
        self.save()?;
        Ok(rec)
    }

    pub fn list_rows(&self) -> Vec<Value> {
        let mut items: Vec<&ThreadRecord> = self.threads.values().collect();
        items.sort_by(|a, b| b.updated_at_ms.cmp(&a.updated_at_ms));
        items
            .into_iter()
            .map(|t| {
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
                    "model_id": t.model_id,
                    "effort_id": t.effort_id,
                    "permission_mode": t.permission_mode,
                    "pr_url": t.pr_url,
                    "message_count": t.messages.len(),
                    "pending_queue_count": pending_queue_count,
                    "created_at_ms": t.created_at_ms,
                    "updated_at_ms": t.updated_at_ms,
                })
            })
            .collect()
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
        self.threads
            .values()
            .filter(|t| {
                q.is_empty()
                    || t.title.to_ascii_lowercase().contains(&q)
                    || t.branch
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
            .map(|t| {
                json!({
                    "thread_id": t.thread_id,
                    "title": t.title,
                    "status": t.status,
                    "branch": t.branch,
                    "project": t.project,
                })
            })
            .collect()
    }

    pub fn save_draft(&mut self, thread_id: &str, draft: ThreadDraft) -> Result<ThreadDraft, String> {
        if !self.threads.contains_key(thread_id) {
            return Err("unknown thread".into());
        }
        let q = self
            .queues
            .entry(thread_id.to_string())
            .or_insert_with(|| ThreadQueueState::new(thread_id));
        q.draft = Some(draft.clone());
        self.save()?;
        Ok(draft)
    }

    pub fn discard_draft(&mut self, thread_id: &str) -> Result<bool, String> {
        let had = self
            .queues
            .get_mut(thread_id)
            .and_then(|q| q.draft.take())
            .is_some();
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
        let preferences: BrokerPreferences = saved
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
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

    fn read_mcp_json(&self, harness_id: &str, relative_path: &str) -> Result<(PathBuf, Value), String> {
        let rel = allowlisted_mcp_relative_path(harness_id, relative_path)?;
        let target = self.home.join(&rel);
        if target.is_symlink() {
            return Err("config_path_escape: refusing to edit symlinked MCP config".into());
        }
        if !target.exists() {
            return Ok((target, json!({})));
        }
        let text = fs::read_to_string(&target).map_err(|e| e.to_string())?;
        let val: Value = if rel.ends_with(".toml") {
            let parsed: toml::Value = toml::from_str(&text).map_err(|e| e.to_string())?;
            serde_json::to_value(parsed).map_err(|e| e.to_string())?
        } else {
            serde_json::from_str(&text).map_err(|e| e.to_string())?
        };
        Ok((target, val))
    }

    pub fn mcp_inspect(&self, redactor: &Redactor) -> Value {
        let mut targets = Vec::new();
        for entry in &self.preferences.mcp_target_allowlist {
            if let Some((harness_id, rel)) = entry.split_once(':') {
                let path = self.home.join(rel);
                let exists = path.is_file() && !path.is_symlink();
                let servers = if exists {
                    self.read_mcp_json(harness_id, rel)
                        .ok()
                        .and_then(|(_, v)| {
                            v.get("mcpServers")
                                .or_else(|| v.get("mcp_servers"))
                                .and_then(Value::as_object)
                                .map(|m| m.keys().cloned().collect::<Vec<_>>())
                        })
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                targets.push(json!({
                    "harness_id": harness_id,
                    "relative_path": rel,
                    "exists": exists,
                    "servers": redactor.redact_value(&json!(servers)),
                }));
            }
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
        let (_, existing) = self.read_mcp_json(harness_id, relative_path)?;
        let updates: Map<String, Value> = payload
            .get("servers")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let remove: Vec<String> = payload
            .get("remove")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let (preview, _) = compute_mcp_json_diff(
            harness_id,
            relative_path,
            &existing,
            &updates,
            &remove,
            redactor,
        )?;
        serde_json::to_value(preview).map_err(|e| e.to_string())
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

        let (target_path, existing) = self.read_mcp_json(harness_id, relative_path)?;
        let updates: Map<String, Value> = payload
            .get("servers")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let remove: Vec<String> = payload
            .get("remove")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let (preview, merged) = compute_mcp_json_diff(
            harness_id,
            relative_path,
            &existing,
            &updates,
            &remove,
            redactor,
        )?;
        verify_mcp_apply(
            confirmed,
            expected_base,
            &preview.base_sha256,
            expected_next,
            &preview.next_sha256,
        )?;

        if relative_path.ends_with(".toml") {
            let toml_val: toml::Value =
                serde_json::from_value(merged).map_err(|e| e.to_string())?;
            let text = toml::to_string_pretty(&toml_val).map_err(|e| e.to_string())?;
            write_atomic_0600(&target_path, &text)?;
        } else {
            let text = serde_json::to_string_pretty(&merged).map_err(|e| e.to_string())? + "\n";
            write_atomic_0600(&target_path, &text)?;
        }

        Ok(json!({
            "applied": true,
            "harness_id": harness_id,
            "relative_path": relative_path,
            "next_sha256": preview.next_sha256,
            "preserved_unknown_keys": preview.preserved_unknown_keys,
        }))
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
        if let Ok(entries) = fs::read_dir(&self.source_root) {
            for entry in entries.flatten() {
                let p = entry.path();
                let skill_md = p.join("SKILL.md");
                if p.is_dir() && skill_md.is_file() {
                    if let Ok(bytes) = fs::read(&skill_md) {
                        let name = p
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let text = String::from_utf8_lossy(&bytes);
                        let has_frontmatter = text.starts_with("---\n") && text[4..].contains("\n---");
                        skills.push(json!({
                            "name": name,
                            "source_path": p.to_string_lossy(),
                            "sha256": sha256_hex(&bytes),
                            "frontmatter_valid": has_frontmatter,
                            "version": "0.2.0",
                        }));
                    }
                }
            }
        }
        json!({
            "source_root": self.source_root.to_string_lossy(),
            "target_roots": self.target_roots.iter().map(|r| r.to_string_lossy()).collect::<Vec<_>>(),
            "skills": skills,
        })
    }

    pub fn install(&self) -> Result<Value, String> {
        ensure_private_dir(&self.receipts_dir)?;
        let inv = self.inventory();
        let skills = inv["skills"].as_array().cloned().unwrap_or_default();
        let mut installed = Vec::new();
        for skill in &skills {
            if !skill["frontmatter_valid"].as_bool().unwrap_or(false) {
                return Err(format!(
                    "skill '{}' has invalid SKILL.md frontmatter",
                    skill["name"]
                ));
            }
            let name = skill["name"].as_str().unwrap_or("");
            if name.is_empty() || name.contains("..") || name.contains('/') {
                return Err(format!("invalid skill name: {name}"));
            }
            let source_dir = PathBuf::from(skill["source_path"].as_str().unwrap_or(""))
                .canonicalize()
                .map_err(|e| e.to_string())?;
            for root in &self.target_roots {
                fs::create_dir_all(root).map_err(|e| e.to_string())?;
                let link_path = root.join(name);
                if link_path.is_symlink() {
                    let _ = fs::remove_file(&link_path);
                } else if link_path.exists() {
                    return Err(format!(
                        "unowned_symlink_replaced: refusing to overwrite non-symlink at {}",
                        link_path.display()
                    ));
                }
                unix_fs::symlink(&source_dir, &link_path).map_err(|e| e.to_string())?;
                installed.push(json!({
                    "name": name,
                    "source": source_dir.to_string_lossy(),
                    "target": link_path.to_string_lossy(),
                    "sha256": skill["sha256"],
                    "version": skill["version"],
                }));
            }
        }
        let receipt = json!({
            "installed_at_ms": now_ms(),
            "count": installed.len(),
            "items": installed,
        });
        let receipt_path = self.receipts_dir.join("skills-install-receipt.json");
        write_versioned(&receipt_path, &receipt)?;
        Ok(json!({
            "receipt_path": receipt_path.to_string_lossy(),
            "receipt": receipt,
        }))
    }
}

/// EX34 / EX35 / EX36 / EX13 / EX32 / EX20 / EX21 combined parity domain store.
pub struct ParityDomainStore {
    data_dir: PathBuf,
    pub artifacts: BTreeMap<String, ArtifactRecord>,
    pub plugins: BTreeMap<String, PluginManifest>,
    pub boards: BTreeMap<String, BoardState>,
    pub remote_hosts: BTreeMap<String, RemoteHostRecord>,
    pub paired_devices: BTreeMap<String, PairedDeviceRecord>,
    pub orchestrators: BTreeMap<String, OrchestratorRun>,
    pub automations: BTreeMap<String, Value>,
    pub connectors: BTreeMap<String, Value>,
    pub runs: BTreeMap<String, Value>,
}

impl ParityDomainStore {
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        ensure_private_dir(data_dir)?;
        let load = |name: &str| read_versioned(&data_dir.join(name)).ok().and_then(|(_, d)| d);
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
                    version: 1,
                },
            );
        }

        Ok(Self {
            data_dir: data_dir.to_path_buf(),
            artifacts: load("artifacts.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            plugins: load("plugins.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            boards,
            remote_hosts: load("hosts.json")
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default(),
            paired_devices: load("devices.json")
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
        })
    }

    fn save_file<T: Serialize>(&self, name: &str, value: &T) -> Result<(), String> {
        let v = serde_json::to_value(value).map_err(|e| e.to_string())?;
        write_versioned(&self.data_dir.join(name), &v)
    }

    // --- EX34 Artifacts ---
    pub fn ingest_artifact(
        &mut self,
        name: &str,
        mime_type: &str,
        source_kind: &str,
        source_id: &str,
        content: &str,
        redactor: &Redactor,
    ) -> Result<ArtifactRecord, String> {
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

    pub fn inspect_artifact(&self, artifact_id: &str, redactor: &Redactor) -> Result<Value, String> {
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

    // --- EX35 Plugins ---
    pub fn install_plugin(&mut self, manifest: PluginManifest) -> Result<PluginManifest, String> {
        if manifest.remote_code_url.is_some() {
            return Err("remote_code_in_extension: remote executable plugin code is forbidden".into());
        }
        let mut stored = manifest;
        stored.state = "verifying".into();
        stored.worker_capabilities_active = false;
        self.plugins.insert(stored.plugin_id.clone(), stored.clone());
        self.save_file("plugins.json", &self.plugins)?;
        Ok(stored)
    }

    pub fn enable_plugin(&mut self, plugin_id: &str, verified_sha256: &str) -> Result<PluginManifest, String> {
        let p = self
            .plugins
            .get_mut(plugin_id)
            .ok_or_else(|| "unknown plugin_id".to_string())?;
        p.verify_and_enable(verified_sha256)?;
        let cloned = p.clone();
        self.save_file("plugins.json", &self.plugins)?;
        Ok(cloned)
    }

    pub fn disable_plugin(&mut self, plugin_id: &str) -> Result<PluginManifest, String> {
        let p = self
            .plugins
            .get_mut(plugin_id)
            .ok_or_else(|| "unknown plugin_id".to_string())?;
        p.disable();
        let cloned = p.clone();
        self.save_file("plugins.json", &self.plugins)?;
        Ok(cloned)
    }

    pub fn remove_plugin(&mut self, plugin_id: &str) -> Result<bool, String> {
        let removed = self.plugins.remove(plugin_id).is_some();
        self.save_file("plugins.json", &self.plugins)?;
        Ok(removed)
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
                version: 1,
            }
        })
    }

    pub fn set_board_layout(&mut self, workspace_id: &str, cmd: Option<BoardMoveCommand>, direct: Option<BoardState>) -> Result<BoardState, String> {
        let next = if let Some(move_cmd) = cmd {
            let cur = self.get_board(workspace_id);
            apply_board_move(&cur, &move_cmd)?
        } else if let Some(board) = direct {
            if board.workspace_id != workspace_id {
                return Err("cross_board_move_leaks: workspace_id mismatch".into());
            }
            board
        } else {
            return Err("move command or board layout is required".into());
        };
        self.boards.insert(workspace_id.to_string(), next.clone());
        self.save_file("boards.json", &self.boards)?;
        Ok(next)
    }

    // --- EX13 Remote hosts & paired devices ---
    pub fn remote_pair_start(
        &mut self,
        name: &str,
        route_url: &str,
        tls_pin_sha256: Option<&str>,
        permission_ceiling: &str,
        remote_opt_in: bool,
    ) -> Result<RemoteHostRecord, String> {
        let clean_route = validate_remote_route(route_url, tls_pin_sha256, remote_opt_in, false)?;
        let rec = RemoteHostRecord {
            host_id: new_id(),
            environment_id: new_id(),
            name: name.to_string(),
            route_url: clean_route,
            tls_pin_sha256: tls_pin_sha256.map(str::to_string),
            permission_ceiling: permission_ceiling.to_string(),
            state: "pairing".into(),
            updated_at_ms: now_ms(),
        };
        self.remote_hosts.insert(rec.host_id.clone(), rec.clone());
        self.save_file("hosts.json", &self.remote_hosts)?;
        Ok(rec)
    }

    pub fn remote_pair_complete(
        &mut self,
        host_id: &str,
        device_label: &str,
        client_id: &str,
        explicit_consent: bool,
    ) -> Result<PairedDeviceRecord, String> {
        if !explicit_consent {
            return Err("explicit user consent is required to pair a remote device".into());
        }
        let host = self
            .remote_hosts
            .get_mut(host_id)
            .ok_or_else(|| "unknown remote host_id".to_string())?;
        host.state = "paired".into();
        host.updated_at_ms = now_ms();
        let dev = PairedDeviceRecord {
            device_id: new_id(),
            host_id: host.host_id.clone(),
            environment_id: host.environment_id.clone(),
            client_id: client_id.to_string(),
            label: device_label.to_string(),
            permission_ceiling: host.permission_ceiling.clone(),
            revoked: false,
            created_at_ms: now_ms(),
            last_seen_ms: now_ms(),
        };
        self.paired_devices.insert(dev.device_id.clone(), dev.clone());
        self.save_file("hosts.json", &self.remote_hosts)?;
        self.save_file("devices.json", &self.paired_devices)?;
        Ok(dev)
    }

    pub fn remote_revoke_host_or_device(&mut self, id: &str) -> Result<bool, String> {
        let mut changed = false;
        if let Some(h) = self.remote_hosts.get_mut(id) {
            h.state = "revoked".into();
            h.updated_at_ms = now_ms();
            changed = true;
        }
        if let Some(d) = self.paired_devices.get_mut(id) {
            d.revoked = true;
            changed = true;
        }
        if changed {
            self.save_file("hosts.json", &self.remote_hosts)?;
            self.save_file("devices.json", &self.paired_devices)?;
        }
        Ok(changed)
    }

    pub fn remote_connect(
        &mut self,
        host_id: &str,
        device_id: &str,
        requested_mode: &str,
        fallback_loopback: bool,
        remote_opt_in: bool,
    ) -> Result<Value, String> {
        let host = self
            .remote_hosts
            .get_mut(host_id)
            .ok_or_else(|| "unknown remote host_id".to_string())?;
        if host.state == "revoked" {
            return Err("revoked_device_reconnects: remote host is revoked".into());
        }
        let _ = validate_remote_route(
            &host.route_url,
            host.tls_pin_sha256.as_deref(),
            remote_opt_in,
            fallback_loopback,
        )?;
        let dev = self
            .paired_devices
            .get(device_id)
            .ok_or_else(|| "unknown device_id".to_string())?;
        let effective = verify_device_reconnect(dev, &host.environment_id, requested_mode)?;
        host.state = "connected".into();
        host.updated_at_ms = now_ms();
        let snapshot = host.clone();
        self.save_file("hosts.json", &self.remote_hosts)?;
        Ok(json!({
            "host": snapshot,
            "device_id": device_id,
            "effective_permission_mode": effective,
        }))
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
