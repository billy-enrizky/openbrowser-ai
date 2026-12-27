use crate::store::{ensure_private_dir, new_id, now_ms, read_versioned, write_versioned};
use openbrowser_broker_core::protocol::sha256_hex;
use openbrowser_broker_core::redaction::Redactor;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const MAX_IMPORT_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_PREVIEW_LINES: usize = 200;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportedItemReceipt {
    pub import_key: String,
    pub harness_id: String,
    pub category: String, // session | config | mcp | skill | setting | prompt | workspace
    pub source_path: String,
    pub content_sha256: String,
    pub bytes: u64,
    pub version: String,
    pub destination: String,
    pub imported_at_ms: i64,
    pub redacted: bool,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedFileRecord {
    pub harness_id: String,
    pub source_path: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VaultRetentionPolicy {
    #[serde(default)]
    pub max_age_days: u32,
    #[serde(default)]
    pub max_count: u32,
}

impl Default for VaultRetentionPolicy {
    fn default() -> Self {
        Self {
            max_age_days: 0,
            max_count: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ImportStoreState {
    pub auto_import: bool,
    pub state: String, // absent | discovering | scanning | verifying | importing | linked | failed | stale
    pub enabled_harnesses: BTreeMap<String, bool>,
    pub receipts: BTreeMap<String, ImportedItemReceipt>,
    pub sessions: Vec<Value>,
    pub skipped: Vec<SkippedFileRecord>,
    pub last_run_ms: Option<i64>,
    pub last_error: Option<String>,
    #[serde(default)]
    pub vault_retention: VaultRetentionPolicy,
    #[serde(default)]
    pub session_tombstones: BTreeMap<String, i64>, // import_key -> removed_at_ms
}

fn value_string(record: &Value, key: &str) -> String {
    record
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn first_meta_string(records: &[Value], keys: &[&str]) -> Option<String> {
    for record in records {
        let payload = record.get("payload");
        let message = record.get("message");
        for candidate in [Some(record), payload, message].into_iter().flatten() {
            for key in keys {
                if let Some(value) = candidate.get(*key).and_then(Value::as_str) {
                    let trimmed = value.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_string());
                    }
                }
            }
        }
    }
    None
}

fn session_id_from_records(records: &[Value]) -> Option<String> {
    for record in records {
        let kind = record
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if let Some(payload) = record.get("payload") {
            for key in ["session_id", "conversation_id"] {
                if let Some(value) = payload.get(key).and_then(Value::as_str) {
                    if !value.trim().is_empty() {
                        return Some(value.trim().to_string());
                    }
                }
            }
            if kind.contains("session") || kind.contains("meta") {
                if let Some(value) = payload.get("id").and_then(Value::as_str) {
                    if !value.trim().is_empty() {
                        return Some(value.trim().to_string());
                    }
                }
            }
        }
        if kind.contains("session") || kind.contains("meta") {
            if let Some(value) = record.get("id").and_then(Value::as_str) {
                if !value.trim().is_empty() {
                    return Some(value.trim().to_string());
                }
            }
        }
    }
    None
}

fn safe_session_id(raw: &str, fallback_key: &str) -> String {
    let trimmed = raw.trim();
    let safe = !trimmed.is_empty()
        && trimmed.chars().count() <= 128
        && trimmed
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | ':'))
        && !trimmed.contains("..");
    if safe {
        trimmed.to_string()
    } else {
        format!("session-{}", &sha256_hex(fallback_key.as_bytes())[..16])
    }
}

fn extract_message_text(candidate: &Value) -> Option<String> {
    if let Some(text) = candidate.get("text").and_then(Value::as_str) {
        if !text.trim().is_empty() {
            return Some(text.trim().to_string());
        }
    }
    if let Some(content) = candidate.get("content") {
        if let Some(text) = content.as_str() {
            if !text.trim().is_empty() {
                return Some(text.trim().to_string());
            }
        }
        if let Some(items) = content.as_array() {
            let mut parts = Vec::new();
            for item in items {
                for key in ["text", "content"] {
                    if let Some(text) = item.get(key).and_then(Value::as_str) {
                        if !text.trim().is_empty() {
                            parts.push(text.trim().to_string());
                            break;
                        }
                    }
                }
            }
            let joined = parts.join(" ");
            if !joined.trim().is_empty() {
                return Some(joined.trim().to_string());
            }
        }
    }
    if let Some(message) = candidate.get("message") {
        if let Some(text) = message.as_str() {
            if !text.trim().is_empty() {
                return Some(text.trim().to_string());
            }
        } else if let Some(text) = extract_message_text(message) {
            return Some(text);
        }
    }
    None
}

fn first_user_prompt(records: &[Value]) -> Option<String> {
    for record in records {
        let candidates = [Some(record), record.get("payload"), record.get("message")];
        for candidate in candidates.into_iter().flatten() {
            let role = candidate.get("role").and_then(Value::as_str);
            let kind = candidate
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let is_user = role == Some("user") || kind.contains("user_message");
            if is_user {
                if let Some(text) = extract_message_text(candidate) {
                    return Some(text);
                }
            }
        }
    }
    None
}

fn count_message_records(records: &[Value]) -> usize {
    records
        .iter()
        .filter(|record| {
            let candidates = [Some(*record), record.get("payload"), record.get("message")];
            candidates.into_iter().flatten().any(|candidate| {
                let role = candidate.get("role").and_then(Value::as_str);
                let kind = candidate
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                role == Some("user") || role == Some("assistant") || kind.contains("message")
            })
        })
        .count()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn project_name_from_cwd(cwd: &str) -> String {
    let trimmed = cwd.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    Path::new(trimmed)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("")
        .to_string()
}

fn mtime_ms(meta: &fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis() as i64)
        .unwrap_or(0)
}

fn session_identity(record: &Value) -> (String, String) {
    let source = record
        .get("source")
        .and_then(Value::as_str)
        .or_else(|| record.get("harness_id").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    let session_id = record
        .get("session_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    (source, session_id)
}

fn public_session_record(record: &Value) -> Value {
    let text = |key: &str| value_string(record, key);
    json!({
        "source": if !text("source").is_empty() { text("source") } else { text("harness_id") },
        "harness_id": if !text("harness_id").is_empty() { text("harness_id") } else { text("source") },
        "session_id": text("session_id"),
        "group_id": if !text("group_id").is_empty() { text("group_id") } else { text("session_id") },
        "thread_id": record.get("thread_id").cloned().unwrap_or(Value::Null),
        "project": text("project"),
        "branch": text("branch"),
        "model": text("model"),
        "title": text("title"),
        "preview": text("preview"),
        "first_prompt": text("first_prompt"),
        "messages": record.get("messages").and_then(Value::as_u64).unwrap_or(0),
        "parts": record.get("parts").and_then(Value::as_u64).unwrap_or(0),
        "skipped": record.get("skipped").and_then(Value::as_u64).unwrap_or(0),
        "complete": record.get("complete").and_then(Value::as_bool).unwrap_or(false),
        "truncated": record.get("truncated").and_then(Value::as_bool).unwrap_or(false),
        "abandoned": record.get("abandoned").and_then(Value::as_bool).unwrap_or(false),
        "source_ts": record.get("source_ts").and_then(Value::as_i64).unwrap_or(0),
        "size": record.get("size").and_then(Value::as_u64).unwrap_or(0),
        "mtime_ms": record.get("mtime_ms").and_then(Value::as_i64).unwrap_or(0),
        "updated_at_ms": record.get("updated_at_ms").and_then(Value::as_i64).unwrap_or(0),
        "imported_at_ms": record.get("imported_at_ms").and_then(Value::as_i64).unwrap_or(0),
        "content_sha256": text("content_sha256"),
    })
}

fn normalize_session_record(record: &mut Value) {
    if !record.is_object() {
        *record = json!({});
    }
    let harness_id = value_string(record, "harness_id");
    let source = if !value_string(record, "source").is_empty() {
        value_string(record, "source")
    } else {
        harness_id.clone()
    };
    let import_key = value_string(record, "import_key");
    let session_id = if value_string(record, "session_id").is_empty() {
        safe_session_id("", &import_key)
    } else {
        safe_session_id(&value_string(record, "session_id"), &import_key)
    };
    let imported_at = record
        .get("imported_at_ms")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let updated_at = record
        .get("updated_at_ms")
        .and_then(Value::as_i64)
        .unwrap_or(imported_at);
    let obj = record.as_object_mut().expect("object");
    obj.insert("source".into(), json!(source));
    obj.insert(
        "harness_id".into(),
        json!(if harness_id.is_empty() {
            source
        } else {
            harness_id
        }),
    );
    obj.insert("session_id".into(), json!(session_id));
    obj.entry("group_id").or_insert_with(|| json!(session_id));
    obj.entry("thread_id").or_insert(Value::Null);
    for key in [
        "project",
        "branch",
        "model",
        "title",
        "preview",
        "first_prompt",
    ] {
        obj.entry(key).or_insert_with(|| json!(""));
    }
    for key in [
        "messages",
        "parts",
        "skipped",
        "size",
        "source_ts",
        "mtime_ms",
    ] {
        obj.entry(key).or_insert_with(|| json!(0));
    }
    for key in ["complete", "truncated", "abandoned"] {
        obj.entry(key).or_insert_with(|| json!(false));
    }
    obj.insert("updated_at_ms".into(), json!(updated_at));
}

fn build_session_record(
    harness_id: &str,
    import_key: &str,
    source_path: &str,
    content_sha256: &str,
    raw_text: &str,
    redacted_text: &str,
    size: u64,
    modified_ms: i64,
    redactor: &Redactor,
) -> Value {
    let lines: Vec<&str> = raw_text.lines().collect();
    let truncated = lines.len() > MAX_PREVIEW_LINES;
    let preview_lines = &lines[..lines.len().min(MAX_PREVIEW_LINES)];
    let mut records = Vec::new();
    let mut invalid_lines = 0usize;
    for line in preview_lines {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(line) {
            Ok(value) if value.is_object() => records.push(value),
            _ => invalid_lines += 1,
        }
    }
    let raw_id = session_id_from_records(&records).unwrap_or_default();
    let session_id = safe_session_id(&raw_id, import_key);
    let cwd = first_meta_string(&records, &["cwd", "working_directory", "project_path"])
        .unwrap_or_default();
    let extracted_project = first_meta_string(&records, &["project"]).unwrap_or_default();
    let project = if !extracted_project.is_empty() {
        extract_session_text(&redactor, &extracted_project, 120)
    } else {
        extract_session_text(&redactor, &project_name_from_cwd(&cwd), 120)
    };
    let branch = extract_session_text(
        &redactor,
        &first_meta_string(&records, &["branch", "git_branch"]).unwrap_or_default(),
        200,
    );
    let model = extract_session_text(
        &redactor,
        &first_meta_string(&records, &["model", "model_id"]).unwrap_or_default(),
        200,
    );
    let first = first_user_prompt(&records).unwrap_or_else(|| redacted_text.to_string());
    let first_prompt = extract_session_text(&redactor, &first, 1024);
    let preview = truncate_chars(&first_prompt, 512);
    let extracted_title = first_meta_string(&records, &["title", "conversation_name", "summary"])
        .map(|title| extract_session_text(&redactor, &title, 200))
        .unwrap_or_default();
    let source_title = Path::new(source_path)
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or(import_key);
    let title = if !extracted_title.is_empty() {
        extracted_title
    } else if !first_prompt.is_empty() {
        let first_line = first_prompt.lines().next().unwrap_or("").trim();
        extract_session_text(&redactor, first_line, 120)
    } else {
        extract_session_text(&redactor, source_title, 200)
    };
    let messages = count_message_records(&records).max(usize::from(!first_prompt.is_empty()));
    let updated_at_ms = if modified_ms > 0 {
        modified_ms
    } else {
        now_ms()
    };
    json!({
        "import_key": import_key,
        "source": harness_id,
        "harness_id": harness_id,
        "session_id": session_id,
        "group_id": session_id,
        "thread_id": Value::Null,
        "source_path": source_path,
        "content_sha256": content_sha256,
        "title": title,
        "project": project,
        "branch": branch,
        "model": model,
        "preview": preview,
        "first_prompt": first_prompt,
        "messages": messages,
        "parts": records.len(),
        "skipped": invalid_lines,
        "complete": !truncated && invalid_lines == 0,
        "truncated": truncated,
        "abandoned": false,
        "source_ts": updated_at_ms,
        "size": size,
        "mtime_ms": modified_ms,
        "imported_at_ms": now_ms(),
        "updated_at_ms": updated_at_ms,
    })
}

fn extract_session_text(redactor: &Redactor, raw: &str, max_chars: usize) -> String {
    let redacted = redactor.redact_text(raw.trim());
    truncate_chars(&redacted, max_chars)
}

/// EX23 / EX24: Local-only harness importer for Codex, Claude Code, Antigravity, OpenCode,
/// Cursor, and Gemini. Enforces root containment, refuses symlinks/escapes, never reads
/// credential files or OpenCode credential tables, deduplicates by stable key + content hash,
/// redacts secrets at ingest, and supports rollback/purge.
pub struct HarnessImportManager {
    pub home: PathBuf,
    pub data_dir: PathBuf,
    state_path: PathBuf,
    pub state: ImportStoreState,
}

fn is_credential_path(path: &Path) -> bool {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    name == "auth.json"
        || name == "credentials.json"
        || name == "tokens.json"
        || name == ".env"
        || name.starts_with(".env.")
        || name.contains("secret")
        || name.contains("keychain")
        || name.contains("oauth")
        || name.ends_with(".pem")
        || name.ends_with(".key")
        || lower.contains("/credentials/")
}

fn validate_contained(root: &Path, candidate: &Path) -> Result<PathBuf, String> {
    if candidate.is_symlink() {
        return Err("symlink_refused".into());
    }
    let root_canon = root
        .canonicalize()
        .map_err(|_| "harness_root_missing".to_string())?;
    let cand_canon = candidate
        .canonicalize()
        .map_err(|_| "source_missing".to_string())?;
    if !cand_canon.starts_with(&root_canon) {
        return Err("path_escape_refused".into());
    }
    if is_credential_path(&cand_canon) {
        return Err("credential_file_excluded".into());
    }
    Ok(cand_canon)
}

impl HarnessImportManager {
    pub fn open(data_dir: PathBuf, home: PathBuf, auto_import: bool) -> Result<Self, String> {
        ensure_private_dir(&data_dir)?;
        let state_path = data_dir.join("imports-state.json");
        let (_, saved) = read_versioned(&state_path)?;
        let mut state: ImportStoreState = saved
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        if state.state.is_empty() {
            state.state = "absent".into();
        }
        state.auto_import = auto_import;
        for h in [
            "codex",
            "claude-code",
            "antigravity",
            "opencode",
            "cursor",
            "gemini",
        ] {
            state.enabled_harnesses.entry(h.into()).or_insert(true);
        }
        state.sessions.retain(|record| {
            record
                .get("import_key")
                .and_then(Value::as_str)
                .map(|key| !state.session_tombstones.contains_key(key))
                .unwrap_or(true)
        });
        for record in &mut state.sessions {
            normalize_session_record(record);
        }
        Ok(Self {
            home,
            data_dir,
            state_path,
            state,
        })
    }

    fn save(&self) -> Result<(), String> {
        let val = serde_json::to_value(&self.state).map_err(|e| e.to_string())?;
        write_versioned(&self.state_path, &val)
    }

    pub fn harness_roots(&self) -> Vec<(&'static str, PathBuf)> {
        vec![
            ("codex", self.home.join(".codex")),
            ("claude-code", self.home.join(".claude")),
            ("antigravity", self.home.join(".gemini/antigravity-cli")),
            ("opencode", self.home.join(".local/share/opencode")),
            ("cursor", self.home.join(".cursor")),
            ("gemini", self.home.join(".gemini")),
        ]
    }

    pub fn discover(&mut self) -> Value {
        self.state.state = "discovering".into();
        let mut detected = Vec::new();
        for (harness_id, root) in self.harness_roots() {
            let present = root.is_dir() && !root.is_symlink();
            let enabled = self
                .state
                .enabled_harnesses
                .get(harness_id)
                .copied()
                .unwrap_or(true);
            let imported_count = self
                .state
                .receipts
                .values()
                .filter(|r| r.harness_id == harness_id)
                .count();
            let display_name = match harness_id {
                "codex" => "Codex",
                "claude-code" => "Claude Code",
                "antigravity" => "Antigravity",
                "opencode" => "OpenCode",
                "cursor" => "Cursor",
                "gemini" => "Gemini",
                other => other,
            };
            detected.push(json!({
                "id": harness_id,
                "name": display_name,
                "harness_id": harness_id,
                "root": root.to_string_lossy(),
                "installed": present,
                "detected": present,
                "enabled": enabled,
                "suppressed": false,
                "sessions_supported": true,
                "session_files": imported_count,
                "imported_count": imported_count,
                "mcp_servers": [],
                "skills": [],
            }));
        }
        let _ = self.save();
        json!({
            "state": self.state.state,
            "auto_import": self.state.auto_import,
            "harnesses": detected,
        })
    }

    pub fn run_import(
        &mut self,
        only_harnesses: Option<&[String]>,
        redactor: &Redactor,
    ) -> Result<Value, String> {
        self.state.state = "scanning".into();
        let mut newly_imported = 0usize;
        let mut deduplicated = 0usize;
        let mut skipped_now = Vec::new();

        for (harness_id, root) in self.harness_roots() {
            if let Some(filter) = only_harnesses {
                if !filter.iter().any(|h| h == harness_id) {
                    continue;
                }
            }
            if !self
                .state
                .enabled_harnesses
                .get(harness_id)
                .copied()
                .unwrap_or(true)
            {
                continue;
            }
            if !root.is_dir() || root.is_symlink() {
                continue;
            }

            self.state.state = "importing".into();
            let candidates = self.collect_bounded_files(&root, 4, 60);
            for path in candidates {
                let valid = match validate_contained(&root, &path) {
                    Ok(p) => p,
                    Err(reason) => {
                        skipped_now.push(SkippedFileRecord {
                            harness_id: harness_id.into(),
                            source_path: path.to_string_lossy().into_owned(),
                            reason,
                        });
                        continue;
                    }
                };
                let meta = match fs::metadata(&valid) {
                    Ok(m) if m.is_file() => m,
                    _ => continue,
                };
                if meta.len() > MAX_IMPORT_FILE_BYTES {
                    skipped_now.push(SkippedFileRecord {
                        harness_id: harness_id.into(),
                        source_path: valid.to_string_lossy().into_owned(),
                        reason: "exceeds_max_file_bytes".into(),
                    });
                    continue;
                }

                // Special read-only SQLite handling for OpenCode DB (never touches credential tables!)
                if harness_id == "opencode"
                    && valid
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e == "db" || e == "sqlite")
                        .unwrap_or(false)
                {
                    let (n_new, n_dedup) = self.import_opencode_sqlite(&valid, redactor);
                    newly_imported += n_new;
                    deduplicated += n_dedup;
                    continue;
                }

                let ext = valid
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let category = if ext == "jsonl" {
                    "session"
                } else if valid.file_name().and_then(|n| n.to_str()) == Some("SKILL.md") {
                    "skill"
                } else if matches!(ext.as_str(), "toml" | "json") {
                    if valid.to_string_lossy().to_ascii_lowercase().contains("mcp") {
                        "mcp"
                    } else {
                        "config"
                    }
                } else if ext == "md" {
                    "prompt"
                } else {
                    continue;
                };

                let raw_bytes = match fs::read(&valid) {
                    Ok(b) => b,
                    Err(_) => continue,
                };
                let content_hash = sha256_hex(&raw_bytes);
                let rel = valid
                    .strip_prefix(&root)
                    .unwrap_or(&valid)
                    .to_string_lossy()
                    .into_owned();
                let import_key = format!("{harness_id}:{category}:{rel}");

                if category == "session" && self.state.session_tombstones.contains_key(&import_key)
                {
                    deduplicated += 1;
                    continue;
                }

                if let Some(existing) = self.state.receipts.get(&import_key) {
                    if existing.content_sha256 == content_hash {
                        deduplicated += 1;
                        continue;
                    }
                }

                let raw_text = String::from_utf8_lossy(&raw_bytes);
                let preview_lines: String = raw_text
                    .lines()
                    .take(MAX_PREVIEW_LINES)
                    .collect::<Vec<_>>()
                    .join("\n");
                let redacted_text = redactor.redact_text(&preview_lines);
                let redacted = redacted_text != preview_lines;
                let dest_path = self.data_dir.join(format!(
                    "item-{}.json",
                    &sha256_hex(import_key.as_bytes())[..16]
                ));
                let title = valid
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| import_key.clone());

                let item_payload = json!({
                    "import_key": import_key,
                    "harness_id": harness_id,
                    "category": category,
                    "title": title,
                    "source_path": valid.to_string_lossy(),
                    "content_sha256": content_hash,
                    "redacted_preview": redacted_text.chars().take(4096).collect::<String>(),
                    "imported_at_ms": now_ms(),
                });
                write_versioned(&dest_path, &item_payload)?;

                if category == "session" {
                    self.state.sessions.retain(|s| {
                        s.get("import_key").and_then(Value::as_str) != Some(import_key.as_str())
                    });
                    self.state.sessions.push(build_session_record(
                        harness_id,
                        &import_key,
                        &valid.to_string_lossy(),
                        &content_hash,
                        &raw_text,
                        &redacted_text,
                        meta.len(),
                        mtime_ms(&meta),
                        redactor,
                    ));
                }

                self.state.receipts.insert(
                    import_key.clone(),
                    ImportedItemReceipt {
                        import_key,
                        harness_id: harness_id.into(),
                        category: category.into(),
                        source_path: valid.to_string_lossy().into_owned(),
                        content_sha256: content_hash,
                        bytes: meta.len(),
                        version: "1".into(),
                        destination: dest_path.to_string_lossy().into_owned(),
                        imported_at_ms: now_ms(),
                        redacted,
                        title,
                    },
                );
                newly_imported += 1;
            }
        }

        self.state.skipped = skipped_now;
        self.state.state = if self.state.receipts.is_empty() {
            "absent".into()
        } else {
            "linked".into()
        };
        self.state.last_run_ms = Some(now_ms());
        self.state.last_error = None;
        self.save()?;

        Ok(json!({
            "state": self.state.state,
            "newly_imported": newly_imported,
            "deduplicated": deduplicated,
            "total_imported": self.state.receipts.len(),
            "skipped_count": self.state.skipped.len(),
            "receipts": self.state.receipts.values().cloned().collect::<Vec<_>>(),
            "skipped": self.state.skipped,
        }))
    }

    /// EX23: Opens OpenCode SQLite strictly read-only (`SQLITE_OPEN_READ_ONLY` + `PRAGMA query_only=ON`)
    /// and reads ONLY `session` rows, never querying `account`, `credential`, `control_account`, or `session_share`.
    fn import_opencode_sqlite(&mut self, db_path: &Path, redactor: &Redactor) -> (usize, usize) {
        let Ok(conn) = Connection::open_with_flags(
            db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        ) else {
            return (0, 0);
        };
        let _ = conn.execute_batch("PRAGMA query_only = ON;");
        let mut stmt = match conn.prepare("SELECT id, title FROM session LIMIT 50") {
            Ok(s) => s,
            Err(_) => return (0, 0),
        };
        let mut newly = 0usize;
        let mut dedup = 0usize;
        let rows = stmt.query_map([], |row| {
            let id: String = row.get(0)?;
            let title: String = row
                .get::<_, Option<String>>(1)?
                .unwrap_or_else(|| id.clone());
            Ok((id, title))
        });
        if let Ok(iter) = rows {
            for item in iter.flatten() {
                let (sid, raw_title) = item;
                let title = redactor.redact_text(&raw_title);
                let import_key = format!("opencode:session:{sid}");
                if self.state.session_tombstones.contains_key(&import_key) {
                    dedup += 1;
                    continue;
                }
                let hash = sha256_hex(format!("{sid}:{title}").as_bytes());
                if self
                    .state
                    .receipts
                    .get(&import_key)
                    .map(|r| r.content_sha256 == hash)
                    .unwrap_or(false)
                {
                    dedup += 1;
                    continue;
                }
                let modified_ms = fs::metadata(db_path)
                    .map(|meta| mtime_ms(&meta))
                    .unwrap_or(0);
                self.state.sessions.retain(|s| {
                    s.get("import_key").and_then(Value::as_str) != Some(import_key.as_str())
                });
                self.state.sessions.push(json!({
                    "import_key": import_key,
                    "source": "opencode",
                    "harness_id": "opencode",
                    "session_id": safe_session_id(&sid, &import_key),
                    "group_id": safe_session_id(&sid, &import_key),
                    "thread_id": Value::Null,
                    "source_path": db_path.to_string_lossy(),
                    "content_sha256": hash,
                    "title": title,
                    "project": "",
                    "branch": "",
                    "model": "",
                    "preview": "",
                    "first_prompt": "",
                    "messages": 0,
                    "parts": 0,
                    "skipped": 0,
                    "complete": true,
                    "truncated": false,
                    "abandoned": false,
                    "source_ts": modified_ms,
                    "size": 0,
                    "mtime_ms": modified_ms,
                    "imported_at_ms": now_ms(),
                    "updated_at_ms": modified_ms,
                }));
                self.state.receipts.insert(
                    import_key.clone(),
                    ImportedItemReceipt {
                        import_key,
                        harness_id: "opencode".into(),
                        category: "session".into(),
                        source_path: db_path.to_string_lossy().into_owned(),
                        content_sha256: hash,
                        bytes: 0,
                        version: "1".into(),
                        destination: self.state_path.to_string_lossy().into_owned(),
                        imported_at_ms: now_ms(),
                        redacted: title != raw_title,
                        title,
                    },
                );
                newly += 1;
            }
        }
        (newly, dedup)
    }

    fn collect_bounded_files(
        &self,
        root: &Path,
        max_depth: usize,
        max_files: usize,
    ) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![(root.to_path_buf(), 0usize)];
        let mut visited = BTreeSet::new();
        while let Some((dir, depth)) = stack.pop() {
            if out.len() >= max_files || depth > max_depth {
                continue;
            }
            if !visited.insert(dir.clone()) {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                if out.len() >= max_files {
                    break;
                }
                let p = entry.path();
                if p.is_symlink() {
                    out.push(p); // push so validate_contained explicitly logs symlink_refused
                    continue;
                }
                if p.is_dir() {
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !matches!(name, "node_modules" | ".git" | "cache" | "tmp") {
                        stack.push((p, depth + 1));
                    }
                } else if p.is_file() {
                    out.push(p);
                }
            }
        }
        out
    }

    pub fn status(&self) -> Value {
        json!({
            "state": self.state.state,
            "auto_import": self.state.auto_import,
            "enabled_harnesses": self.state.enabled_harnesses,
            "total_imported": self.state.receipts.len(),
            "sessions_count": self.state.sessions.len(),
            "skipped_count": self.state.skipped.len(),
            "last_run_ms": self.state.last_run_ms,
            "last_error": self.state.last_error,
            "receipts": self.state.receipts.values().cloned().collect::<Vec<_>>(),
            "skipped": self.state.skipped,
        })
    }

    pub fn settings_summary(&self) -> Value {
        json!({
            "auto_import": self.state.auto_import,
            "state": self.state.state,
            "enabled_harnesses": self.state.enabled_harnesses,
            "imported_count": self.state.receipts.len(),
        })
    }

    pub fn set_auto(&mut self, enabled: bool) -> Result<Value, String> {
        self.state.auto_import = enabled;
        self.save()?;
        Ok(self.settings_summary())
    }

    pub fn set_harness_enabled(
        &mut self,
        harness_id: &str,
        enabled: bool,
    ) -> Result<Value, String> {
        self.state
            .enabled_harnesses
            .insert(harness_id.to_string(), enabled);
        self.save()?;
        Ok(self.settings_summary())
    }

    fn find_session(&self, source: &str, session_id: &str) -> Option<Value> {
        self.state.sessions.iter().find_map(|record| {
            let record_source = record
                .get("source")
                .and_then(Value::as_str)
                .or_else(|| record.get("harness_id").and_then(Value::as_str))
                .unwrap_or("");
            let record_id = record
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            (record_source == source && record_id == session_id)
                .then(|| public_session_record(record))
        })
    }

    /// EX40: Linked thread identity for a vault session, used to refuse removal during an active run.
    pub fn session_thread_id(&self, source: &str, session_id: &str) -> Option<String> {
        self.state.sessions.iter().find_map(|record| {
            let record_source = record
                .get("source")
                .and_then(Value::as_str)
                .or_else(|| record.get("harness_id").and_then(Value::as_str))
                .unwrap_or("");
            let record_id = record
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            (record_source == source && record_id == session_id)
                .then(|| {
                    record
                        .get("thread_id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .flatten()
        })
    }

    /// EX40: Bounded, redacted Session Vault projection. Never returns local transcript paths.
    pub fn list_sessions(
        &self,
        query: &str,
        source: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Value {
        let needle = query.trim().to_ascii_lowercase();
        let mut items: Vec<Value> = self
            .state
            .sessions
            .iter()
            .map(public_session_record)
            .filter(|record| {
                if let Some(source) = source {
                    if !source.is_empty() && value_string(record, "source") != source {
                        return false;
                    }
                }
                if needle.is_empty() {
                    return true;
                }
                serde_json::to_string(record)
                    .unwrap_or_default()
                    .to_ascii_lowercase()
                    .contains(&needle)
            })
            .collect();
        items.sort_by(|a, b| {
            let ua = a.get("updated_at_ms").and_then(Value::as_i64).unwrap_or(0);
            let ub = b.get("updated_at_ms").and_then(Value::as_i64).unwrap_or(0);
            ub.cmp(&ua)
                .then_with(|| value_string(a, "session_id").cmp(&value_string(b, "session_id")))
        });
        let total = items.len();
        let limit = limit.clamp(1, 500);
        let offset = offset.min(total);
        let page: Vec<Value> = items.into_iter().skip(offset).take(limit).collect();
        let next_offset = offset + page.len();
        json!({
            "sessions": page,
            "total": total,
            "next_offset": next_offset,
            "has_more": next_offset < total,
            "retention": self.state.vault_retention,
            "source_files_changed": false,
        })
    }

    pub fn session_detail(&self, source: &str, session_id: &str) -> Result<Value, String> {
        let session = self
            .find_session(source, session_id)
            .ok_or_else(|| "unknown_session".to_string())?;
        Ok(json!({
            "session": session,
            "preview": session.get("preview").cloned().unwrap_or_else(|| json!("")),
            "first_prompt": session.get("first_prompt").cloned().unwrap_or_else(|| json!("")),
            "source_files_changed": false,
            "retention": self.state.vault_retention,
        }))
    }

    pub fn vault_retention(&self) -> Value {
        serde_json::to_value(&self.state.vault_retention).unwrap_or_else(|_| json!({}))
    }

    pub fn set_vault_retention(
        &mut self,
        max_age_days: u32,
        max_count: u32,
    ) -> Result<Value, String> {
        if max_age_days > 3650 {
            return Err("invalid_retention: max_age_days must be at most 3650".into());
        }
        if max_count > 10_000 {
            return Err("invalid_retention: max_count must be at most 10000".into());
        }
        self.state.vault_retention = VaultRetentionPolicy {
            max_age_days,
            max_count,
        };
        self.save()?;
        Ok(self.vault_retention())
    }

    /// EX40: Approved removal from the vault projection only. Source transcript files stay untouched.
    pub fn delete_session(
        &mut self,
        source: &str,
        session_id: &str,
        approved: bool,
    ) -> Result<Value, String> {
        if !approved {
            return Err(
                "session_delete_requires_approval: session removal requires explicit approval"
                    .into(),
            );
        }
        let position = self.state.sessions.iter().position(|record| {
            let record_source = record
                .get("source")
                .and_then(Value::as_str)
                .or_else(|| record.get("harness_id").and_then(Value::as_str))
                .unwrap_or("");
            let record_id = record
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            record_source == source && record_id == session_id
        });
        let Some(position) = position else {
            return Err("unknown_session".into());
        };
        let removed = self.state.sessions.remove(position);
        let public = public_session_record(&removed);
        let import_key = removed
            .get("import_key")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if !import_key.is_empty() {
            self.state
                .session_tombstones
                .insert(import_key.clone(), now_ms());
        }
        self.save()?;
        Ok(json!({
            "receipt_id": new_id(),
            "issuer": "openbrowser-broker",
            "action": "agent_session.removed",
            "source": source,
            "session_id": session_id,
            "title": public.get("title").cloned().unwrap_or_else(|| json!("")),
            "removed_at_ms": now_ms(),
            "tombstoned": !import_key.is_empty(),
            "source_files_changed": false,
            "session": public,
        }))
    }

    /// EX40: Approved deterministic pruning by newest count and maximum age. Never touches source files.
    pub fn prune_sessions(
        &mut self,
        approved: bool,
        protected: &BTreeSet<(String, String)>,
    ) -> Result<Value, String> {
        if !approved {
            return Err(
                "session_prune_requires_approval: retention pruning requires explicit approval"
                    .into(),
            );
        }
        let policy = self.state.vault_retention.clone();
        if policy.max_age_days == 0 && policy.max_count == 0 {
            return Err("retention_no_limits: set max_count or max_age_days before pruning".into());
        }
        let now = now_ms();
        let cutoff = if policy.max_age_days > 0 {
            Some(now.saturating_sub(i64::from(policy.max_age_days) * 86_400_000))
        } else {
            None
        };
        let mut order: Vec<(usize, i64, String)> = self
            .state
            .sessions
            .iter()
            .enumerate()
            .map(|(index, record)| {
                let updated = record
                    .get("updated_at_ms")
                    .and_then(Value::as_i64)
                    .filter(|value| *value > 0)
                    .or_else(|| record.get("imported_at_ms").and_then(Value::as_i64))
                    .unwrap_or(0);
                let id = value_string(record, "session_id");
                (index, updated, id)
            })
            .collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
        let mut remove = BTreeSet::new();
        if policy.max_count > 0 {
            for (position, (index, _, _)) in order.iter().enumerate() {
                if position >= policy.max_count as usize {
                    remove.insert(*index);
                }
            }
        }
        if let Some(cutoff) = cutoff {
            for (index, updated, _) in &order {
                if *updated > 0 && *updated < cutoff {
                    remove.insert(*index);
                }
            }
        }
        let mut indices: Vec<usize> = remove.into_iter().collect();
        indices.sort_unstable();
        let mut removed_public = Vec::new();
        let mut skipped_active = Vec::new();
        for index in indices.into_iter().rev() {
            if index >= self.state.sessions.len() {
                continue;
            }
            let record = &self.state.sessions[index];
            if protected.contains(&session_identity(record)) {
                skipped_active.push(public_session_record(record));
                continue;
            }
            let removed = self.state.sessions.remove(index);
            let public = public_session_record(&removed);
            let import_key = removed
                .get("import_key")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if !import_key.is_empty() {
                self.state.session_tombstones.insert(import_key, now);
            }
            removed_public.push(public);
        }
        skipped_active.sort_by(|a, b| {
            value_string(a, "source")
                .cmp(&value_string(b, "source"))
                .then_with(|| value_string(a, "session_id").cmp(&value_string(b, "session_id")))
        });
        self.save()?;
        Ok(json!({
            "receipt_id": new_id(),
            "issuer": "openbrowser-broker",
            "action": "agent_session.pruned",
            "pruned_at_ms": now,
            "removed_count": removed_public.len(),
            "removed": removed_public,
            "skipped_active_count": skipped_active.len(),
            "skipped_active": skipped_active,
            "remaining": self.state.sessions.len(),
            "policy": policy,
            "source_files_changed": false,
        }))
    }

    /// Rollback / purge imported state for one harness or all harnesses.
    pub fn purge(&mut self, harness_id: Option<&str>) -> Result<Value, String> {
        let mut removed = 0usize;
        let keys: Vec<String> = self
            .state
            .receipts
            .iter()
            .filter(|(_, r)| harness_id.map(|h| r.harness_id == h).unwrap_or(true))
            .map(|(k, _)| k.clone())
            .collect();
        for k in keys {
            if let Some(rec) = self.state.receipts.remove(&k) {
                if rec.destination != self.state_path.to_string_lossy() {
                    let _ = fs::remove_file(&rec.destination);
                }
                removed += 1;
            }
        }
        self.state.sessions.retain(|s| {
            harness_id
                .map(|h| s.get("harness_id").and_then(Value::as_str) != Some(h))
                .unwrap_or(false)
        });
        if self.state.receipts.is_empty() {
            self.state.state = "absent".into();
        }
        self.save()?;
        Ok(json!({
            "purged": removed,
            "remaining": self.state.receipts.len(),
            "state": self.state.state,
        }))
    }
}
