use crate::store::{ensure_private_dir, now_ms, read_versioned, write_versioned};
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
        for h in ["codex", "claude-code", "antigravity", "opencode", "cursor", "gemini"] {
            state.enabled_harnesses.entry(h.into()).or_insert(true);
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
            detected.push(json!({
                "harness_id": harness_id,
                "root": root.to_string_lossy(),
                "detected": present,
                "enabled": enabled,
                "imported_count": self.state.receipts.values().filter(|r| r.harness_id == harness_id).count(),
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
                    self.state.sessions.push(json!({
                        "import_key": import_key,
                        "harness_id": harness_id,
                        "title": title,
                        "source_path": valid.to_string_lossy(),
                        "content_sha256": content_hash,
                        "imported_at_ms": now_ms(),
                    }));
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
            let title: String = row.get::<_, Option<String>>(1)?.unwrap_or_else(|| id.clone());
            Ok((id, title))
        });
        if let Ok(iter) = rows {
            for item in iter.flatten() {
                let (sid, raw_title) = item;
                let title = redactor.redact_text(&raw_title);
                let import_key = format!("opencode:session:{sid}");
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
                self.state.sessions.push(json!({
                    "import_key": import_key,
                    "harness_id": "opencode",
                    "title": title,
                    "source_path": db_path.to_string_lossy(),
                    "content_sha256": hash,
                    "imported_at_ms": now_ms(),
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

    fn collect_bounded_files(&self, root: &Path, max_depth: usize, max_files: usize) -> Vec<PathBuf> {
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

    pub fn set_harness_enabled(&mut self, harness_id: &str, enabled: bool) -> Result<Value, String> {
        self.state
            .enabled_harnesses
            .insert(harness_id.to_string(), enabled);
        self.save()?;
        Ok(self.settings_summary())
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
