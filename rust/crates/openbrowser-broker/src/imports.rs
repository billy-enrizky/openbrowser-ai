//! The list of sessions that agents keep on this computer. `history.rs` reads the agents' files.

use crate::history::{self, Agent, Limits, AGENTS};
use crate::store::{
    ensure_private_dir, new_id, now_ms, read_versioned, set_aside, write_versioned,
};
use openbrowser_broker_core::protocol::sha256_hex;
use openbrowser_broker_core::redaction::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[cfg(test)]
#[path = "imports_tests.rs"]
mod tests;

/// How many skipped files are named. All of them are counted.
const MAX_SKIPPED_NAMES: usize = 50;
const OPEN_MESSAGES: usize = 50;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedFile {
    pub harness_id: String,
    pub file: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct VaultRetentionPolicy {
    #[serde(default)]
    pub max_age_days: u32,
    #[serde(default)]
    pub max_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ImportStoreState {
    pub auto_import: bool,
    pub enabled_harnesses: BTreeMap<String, bool>,
    /// Agents whose history was removed. They stay empty until the user imports them again.
    pub suppressed: BTreeSet<String>,
    pub sessions: Vec<Value>,
    pub skipped: Vec<SkippedFile>,
    pub skipped_count: usize,
    pub files_limited: bool,
    pub scan_limited: bool,
    pub last_run_ms: Option<i64>,
    pub last_error: Option<String>,
    pub vault_retention: VaultRetentionPolicy,
    pub session_tombstones: BTreeMap<String, i64>, // import_key -> removed_at_ms
}

impl Default for ImportStoreState {
    fn default() -> Self {
        Self {
            auto_import: true,
            enabled_harnesses: BTreeMap::new(),
            suppressed: BTreeSet::new(),
            sessions: Vec::new(),
            skipped: Vec::new(),
            skipped_count: 0,
            files_limited: false,
            scan_limited: false,
            last_run_ms: None,
            last_error: None,
            vault_retention: VaultRetentionPolicy::default(),
            session_tombstones: BTreeMap::new(),
        }
    }
}

/// Work that reads the agents' files. It runs without the broker state, because a large history
/// takes seconds to read the first time.
pub struct Scan {
    home: PathBuf,
    limits: Limits,
    agents: Vec<&'static Agent>,
    known: BTreeMap<String, String>, // import_key -> revision
    removed: BTreeSet<String>,
}

pub struct Scanned {
    agent: &'static Agent,
    result: Result<Found, String>,
}

struct Found {
    keys: BTreeSet<String>,
    records: Vec<Value>,
    files_limited: bool,
    scan_limited: bool,
    skipped: Vec<(String, &'static str)>,
}

impl Scan {
    pub fn run(self, redactor: &Redactor) -> Vec<Scanned> {
        let agents = self.agents.iter();
        agents
            .map(|agent| Scanned {
                agent,
                result: self.read(agent, redactor),
            })
            .collect()
    }

    fn read(&self, agent: &Agent, redactor: &Redactor) -> Result<Found, String> {
        let listing = history::list(&self.home, agent, self.limits, redactor)?;
        let mut found = Found {
            keys: listing
                .places
                .iter()
                .map(|place| place.key.clone())
                .collect(),
            records: Vec::new(),
            files_limited: listing.files_limited,
            scan_limited: listing.scan_limited,
            skipped: listing.skipped,
        };
        for place in &listing.places {
            let unchanged = self.known.get(&place.key) == Some(&place.revision);
            if unchanged || self.removed.contains(&place.key) {
                continue;
            }
            if let Some(description) = history::describe(agent, place, redactor) {
                found
                    .records
                    .push(record(agent, place, &description, redactor));
            }
        }
        Ok(found)
    }
}

/// Older versions kept a short copy of every file they listed.
fn delete_old_copies(data_dir: &Path) {
    for entry in std::fs::read_dir(data_dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("item-") && name.ends_with(".json") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn record(
    agent: &Agent,
    place: &history::Place,
    found: &history::Description,
    redactor: &Redactor,
) -> Value {
    let text = |raw: &str, limit| extract_session_text(redactor, raw, limit);
    let prompt = text(&found.prompt, 1024);
    let first_line = prompt.lines().next().unwrap_or("").trim();
    let title = [&found.title, first_line, &found.id]
        .into_iter()
        .find(|text| !text.is_empty());
    json!({
        "import_key": place.key,
        "revision": place.revision,
        "source": agent.id,
        "harness_id": agent.id,
        "agent_session_id": found.id,
        "session_id": found.id,
        "group_id": found.group,
        "title": text(title.unwrap_or(""), 200),
        "project": text(&project_name_from_cwd(&found.cwd), 120),
        "branch": text(&found.branch, 200),
        "model": text(&found.model, 200),
        "preview": truncate_chars(&prompt, 512),
        "first_prompt": prompt,
        "messages": found.messages,
        "skipped": found.unreadable,
        "complete": found.messages.is_some() && found.unreadable == 0,
        "size": place.size,
        "mtime_ms": place.modified_ms,
        "imported_at_ms": now_ms(),
        "updated_at_ms": place.modified_ms.max(0),
    })
}

/// An earlier conversation of an agent, ready to go on in a thread.
pub struct Earlier {
    pub agent_session_id: String,
    pub title: String,
    pub folder: String,
    pub messages: Value,
}

fn value_string(record: &Value, key: &str) -> String {
    record
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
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
        "can_continue": history::can_continue(&text("source"), &text("agent_session_id")),
        "project": text("project"),
        "branch": text("branch"),
        "model": text("model"),
        "title": text("title"),
        "preview": text("preview"),
        "first_prompt": text("first_prompt"),
        // Nothing when the file is too large to count its messages.
        "messages": record.get("messages").cloned().unwrap_or(Value::Null),
        "skipped": record.get("skipped").and_then(Value::as_u64).unwrap_or(0),
        "complete": record.get("complete").and_then(Value::as_bool).unwrap_or(false),
        "size": record.get("size").and_then(Value::as_u64).unwrap_or(0),
        "mtime_ms": record.get("mtime_ms").and_then(Value::as_i64).unwrap_or(0),
        "updated_at_ms": record.get("updated_at_ms").and_then(Value::as_i64).unwrap_or(0),
        "imported_at_ms": record.get("imported_at_ms").and_then(Value::as_i64).unwrap_or(0),
    })
}

fn extract_session_text(redactor: &Redactor, raw: &str, max_chars: usize) -> String {
    let redacted = redactor.redact_text(raw.trim());
    truncate_chars(&redacted, max_chars)
}

/// EX23 / EX24: the list of local agent sessions. Files of the agents are only read, links and
/// credential files are skipped, and everything that is saved or shown is redacted.
pub struct HarnessImportManager {
    home: PathBuf,
    state_path: PathBuf,
    pub state: ImportStoreState,
    pub limits: Limits,
}

impl HarnessImportManager {
    /// `auto_import` is the choice made at the start of the broker, when there is one.
    pub fn open(
        data_dir: PathBuf,
        home: PathBuf,
        auto_import: Option<bool>,
    ) -> Result<Self, String> {
        ensure_private_dir(&data_dir)?;
        delete_old_copies(&data_dir);
        let state_path = data_dir.join("imports-state.json");
        let existed = state_path.exists();
        let (_, saved) = read_versioned(&state_path)?;
        let saved = saved.and_then(|value| serde_json::from_value(value).ok());
        let damaged = existed && saved.is_none();
        if damaged && state_path.exists() {
            set_aside(&state_path)?;
        }
        let mut state: ImportStoreState = saved.unwrap_or_default();
        // The list of removed sessions is lost with a damaged file, so wait for the user.
        state.auto_import = auto_import.unwrap_or(state.auto_import && !damaged);
        Ok(Self {
            home,
            state_path,
            state,
            limits: Limits::default(),
        })
    }

    fn save(&self) -> Result<(), String> {
        let val = serde_json::to_value(&self.state).map_err(|e| e.to_string())?;
        write_versioned(&self.state_path, &val)
    }

    pub fn auto_import(&self) -> bool {
        self.state.auto_import
    }

    fn is_enabled(&self, agent: &Agent) -> bool {
        self.state
            .enabled_harnesses
            .get(agent.id)
            .copied()
            .unwrap_or(true)
    }

    fn count(&self, agent: &Agent) -> usize {
        let sessions = self.state.sessions.iter();
        sessions
            .filter(|session| session["source"] == agent.id)
            .count()
    }

    pub fn discover(&self, redactor: &Redactor) -> Value {
        let describe = |agent: &Agent| {
            let enabled = self.is_enabled(agent);
            let suppressed = self.state.suppressed.contains(agent.id);
            let names = |read: fn(&Path, &Agent, &Redactor) -> Vec<Value>| {
                if enabled && !suppressed {
                    read(&self.home, agent, redactor)
                } else {
                    Vec::new()
                }
            };
            json!({
                "id": agent.id,
                "name": agent.name,
                "installed": history::installed(&self.home, agent),
                "enabled": enabled,
                "suppressed": suppressed,
                "sessions_supported": true,
                "session_files": self.count(agent),
                "mcp_servers": names(history::tool_servers),
                "skills": names(history::skills),
            })
        };
        json!({
            "state": self.state_name(),
            "auto_import": self.state.auto_import,
            "harnesses": AGENTS.iter().map(describe).collect::<Vec<_>>(),
        })
    }

    fn state_name(&self) -> &'static str {
        if self.state.sessions.is_empty() {
            "absent"
        } else {
            "linked"
        }
    }

    /// Prepares a scan of the given agents, or of all. `reimport` brings back agents whose
    /// history was removed.
    pub fn scan(&mut self, only: Option<&[String]>, reimport: bool) -> Scan {
        let chosen = |agent: &&Agent| only.is_none_or(|only| only.iter().any(|id| id == agent.id));
        let chosen: Vec<&'static Agent> = AGENTS.iter().filter(chosen).collect();
        if reimport {
            for agent in &chosen {
                self.state.suppressed.remove(agent.id);
            }
        }
        let suppressed = &self.state.suppressed;
        let wanted = |agent: &&Agent| self.is_enabled(agent) && !suppressed.contains(agent.id);
        let revisions = self.state.sessions.iter();
        Scan {
            home: self.home.clone(),
            limits: self.limits,
            agents: chosen.into_iter().filter(wanted).collect(),
            known: revisions
                .map(|session| {
                    (
                        value_string(session, "import_key"),
                        value_string(session, "revision"),
                    )
                })
                .collect(),
            removed: self.state.session_tombstones.keys().cloned().collect(),
        }
    }

    pub fn apply(&mut self, scanned: Vec<Scanned>) -> Result<Value, String> {
        let (mut added, mut changed) = (0usize, 0usize);
        self.state.skipped.clear();
        self.state.skipped_count = 0;
        self.state.files_limited = false;
        self.state.scan_limited = false;
        self.state.last_error = None;
        for Scanned { agent, result } in scanned {
            // The agent can be turned off, or its history removed, while its files are read.
            if !self.is_enabled(agent) || self.state.suppressed.contains(agent.id) {
                continue;
            }
            let found = match result {
                Ok(found) => found,
                Err(error) => {
                    self.state.last_error = Some(error);
                    continue;
                }
            };
            self.state.files_limited |= found.files_limited;
            self.state.scan_limited |= found.scan_limited;
            self.state.skipped_count += found.skipped.len();
            for (file, reason) in found.skipped {
                if self.state.skipped.len() < MAX_SKIPPED_NAMES {
                    self.state.skipped.push(SkippedFile {
                        harness_id: agent.id.into(),
                        file,
                        reason: reason.into(),
                    });
                }
            }
            let replaced: BTreeSet<String> = found
                .records
                .iter()
                .map(|record| value_string(record, "import_key"))
                .collect();
            let mut known = 0;
            self.state.sessions.retain(|session| {
                let key = value_string(session, "import_key");
                let is_replaced = replaced.contains(&key);
                known += usize::from(is_replaced);
                let still_there = found.scan_limited || found.keys.contains(&key);
                session["source"] != agent.id || still_there && !is_replaced
            });
            let tombstones = &self.state.session_tombstones;
            let kept = found
                .records
                .into_iter()
                .filter(|record| !tombstones.contains_key(&value_string(record, "import_key")));
            let before = self.state.sessions.len();
            self.state.sessions.extend(kept);
            changed += known;
            added += (self.state.sessions.len() - before).saturating_sub(known);
            self.separate_equal_ids(agent);
        }
        self.state.last_run_ms = Some(now_ms());
        self.save()?;
        Ok(json!({
            "status": "completed",
            "state": self.state_name(),
            "newly_imported": added,
            "changed": changed,
            "total_imported": self.state.sessions.len(),
            "skipped_count": self.state.skipped_count,
            "skipped": self.state.skipped,
            "error": self.state.last_error,
        }))
    }

    /// Two files can name the same session. The second one gets a longer id, so both can be opened.
    fn separate_equal_ids(&mut self, agent: &Agent) {
        let own = self
            .state
            .sessions
            .iter_mut()
            .filter(|session| session["source"] == agent.id);
        let mut own: Vec<&mut Value> = own.collect();
        own.sort_by_key(|session| value_string(session, "import_key"));
        let mut taken = BTreeSet::new();
        for session in own {
            let id = value_string(session, "agent_session_id");
            let digest = sha256_hex(value_string(session, "import_key").as_bytes());
            let unique = if taken.insert(id.clone()) {
                id
            } else {
                format!("{id}-{}", &digest[..8])
            };
            session["session_id"] = json!(unique);
        }
    }

    #[cfg(test)]
    pub fn run_import(
        &mut self,
        only: Option<&[String]>,
        reimport: bool,
        redactor: &Redactor,
    ) -> Result<Value, String> {
        let scanned = self.scan(only, reimport).run(redactor);
        self.apply(scanned)
    }

    pub fn status(&self) -> Value {
        json!({
            "state": self.state_name(),
            "auto_import": self.state.auto_import,
            "enabled_harnesses": self.state.enabled_harnesses,
            "suppressed_harnesses": self.state.suppressed,
            "sessions_count": self.state.sessions.len(),
            "skipped_count": self.state.skipped_count,
            "skipped": self.state.skipped,
            "last_run_ms": self.state.last_run_ms,
            "last_run": {"sessions": {
                "session_files_truncated": self.state.files_limited,
                "session_scan_truncated": self.state.scan_limited,
            }},
            "last_error": self.state.last_error,
        })
    }

    pub fn settings_summary(&self) -> Value {
        json!({
            "auto_import": self.state.auto_import,
            "state": self.state_name(),
            "enabled_harnesses": self.state.enabled_harnesses,
            "imported_count": self.state.sessions.len(),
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
        let agent = history::agent(harness_id).ok_or("unknown harness")?;
        self.state
            .enabled_harnesses
            .insert(agent.id.into(), enabled);
        self.save()?;
        Ok(self.settings_summary())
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

    #[cfg(test)]
    pub fn session_detail(
        &self,
        source: &str,
        session_id: &str,
        redactor: &Redactor,
    ) -> Result<Value, String> {
        self.session_reader(source, session_id)?(redactor)
    }

    /// Returns the work that finds what a thread needs to go on with a session.
    pub fn earlier_reader(
        &self,
        source: &str,
        session_id: &str,
    ) -> Result<impl FnOnce(&Redactor) -> Result<Earlier, String> + Send + 'static, String> {
        let read = self.session_reader(source, session_id)?;
        let wanted = (source.to_string(), session_id.to_string());
        let sessions = &self.state.sessions;
        let record = sessions
            .iter()
            .find(|item| session_identity(item) == wanted);
        let record = record.ok_or("unknown_session")?;
        let agent = history::agent(source).ok_or("unknown_session")?;
        let [key, agent_session_id, title] =
            ["import_key", "agent_session_id", "title"].map(|name| value_string(record, name));
        if !history::can_continue(source, &agent_session_id) {
            return Err("this conversation cannot go on in OpenBrowser".into());
        }
        let home = self.home.clone();
        Ok(move |redactor: &Redactor| {
            Ok(Earlier {
                folder: history::folder(&home, agent, &key, redactor)?,
                messages: read(redactor)?["messages"].take(),
                agent_session_id,
                title,
            })
        })
    }

    /// Returns the work that opens a session. It reads files, so it runs without the broker state.
    pub fn session_reader(
        &self,
        source: &str,
        session_id: &str,
    ) -> Result<impl FnOnce(&Redactor) -> Result<Value, String> + Send + 'static, String> {
        let is_wanted =
            |record: &&Value| session_identity(record) == (source.into(), session_id.into());
        let record = self
            .state
            .sessions
            .iter()
            .find(is_wanted)
            .ok_or("unknown_session")?;
        let agent = history::agent(source).ok_or("unknown_session")?;
        let key = value_string(record, "import_key");
        let session = public_session_record(record);
        let (home, retention) = (self.home.clone(), self.state.vault_retention.clone());
        Ok(move |redactor: &Redactor| {
            let opened = history::open(&home, agent, &key, OPEN_MESSAGES, redactor)?;
            Ok(json!({
                "preview": session["preview"],
                "first_prompt": session["first_prompt"],
                "session": session,
                "messages": opened.messages,
                "has_earlier": opened.has_earlier,
                "source_files_changed": false,
                "retention": retention,
            }))
        })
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

    /// Empties the list for the given agents, or for all, and keeps it empty until the user
    /// imports them again. The agents' own files stay as they are.
    pub fn purge(&mut self, only: Option<&[String]>) -> Result<Value, String> {
        let chosen = |agent: &&Agent| only.is_none_or(|only| only.iter().any(|id| id == agent.id));
        let chosen: BTreeSet<String> = AGENTS
            .iter()
            .filter(chosen)
            .map(|agent| agent.id.to_string())
            .collect();
        let before = self.state.sessions.len();
        self.state
            .sessions
            .retain(|session| !chosen.contains(&value_string(session, "source")));
        self.state.suppressed.extend(chosen.iter().cloned());
        self.save()?;
        Ok(json!({
            "deleted": before - self.state.sessions.len(),
            "harnesses": chosen,
            "remaining": self.state.sessions.len(),
        }))
    }
}
