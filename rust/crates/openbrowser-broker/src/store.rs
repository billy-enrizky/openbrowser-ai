use crate::platform;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use openbrowser_broker_core::protocol::{
    canonical_json, sha256_hex, EVENT_PAGE_BYTES, MAX_EVENT_BYTES, PROTOCOL_VERSION, SCHEMA_VERSION,
};
use openbrowser_broker_core::remote_policy::{ResumeGraceState, SESSION_ROTATION_GRACE_MS};
use rand::RngCore;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, TryLockError};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;
use uuid::Uuid;

pub const GENESIS_CHAIN_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";
const MARKER_TYPE: &str = "journal.migration";
const CONTINUED_TYPE: &str = "journal.continued";
const MAX_OLD_JOURNAL_FILES: usize = 16;
pub const DEFAULT_MAX_JOURNAL_BYTES: usize = 64 * 1024 * 1024;
pub const SESSION_ABSOLUTE_TTL_MS: i64 = 30 * 24 * 60 * 60 * 1000;
pub const SESSION_IDLE_TTL_MS: i64 = 24 * 60 * 60 * 1000;

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn new_id() -> String {
    Uuid::new_v4().to_string()
}

pub fn token_urlsafe(num_bytes: usize) -> String {
    let mut buf = vec![0u8; num_bytes];
    rand::thread_rng().fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(buf)
}

pub fn constant_time_eq(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

/// Ensures directory exists with mode 0700 (owner-only).
pub fn ensure_private_dir(path: &Path) -> Result<(), String> {
    platform::make_private_dir(path)
        .map_err(|e| format!("create private folder {}: {e}", path.display()))
}

/// Atomically writes text with mode 0600 + fsync + rename.
pub fn write_atomic_0600(path: &Path, content: impl AsRef<[u8]>) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        ensure_private_dir(parent)?;
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp.{}",
        path.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let mut file = platform::private_options()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp)
        .map_err(|e| format!("open tmp {}: {e}", tmp.display()))?;
    platform::protect_file(&tmp).map_err(|e| format!("protect {}: {e}", tmp.display()))?;
    file.write_all(content.as_ref())
        .map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    if let Err(e) = platform::replace_file(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("rename to {}: {e}", path.display()));
    }
    Ok(())
}

/// Reads versioned JSON state (`{"schema_version": 1, "data": ...}`).
/// Legacy bare JSON is accepted as schema v1; newer schema versions are refused.
pub fn read_versioned(path: &Path) -> Result<(u32, Option<Value>), String> {
    if !path.exists() {
        return Ok((SCHEMA_VERSION, None));
    }
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let text = match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(_) => {
            set_aside(path)?;
            return Ok((SCHEMA_VERSION, None));
        }
    };
    let parsed: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(_) => {
            set_aside(path)?;
            return Ok((SCHEMA_VERSION, None));
        }
    };
    if let Some(obj) = parsed.as_object() {
        if let Some(ver) = obj.get("schema_version").and_then(Value::as_u64) {
            let ver_u32 = ver as u32;
            if ver_u32 > SCHEMA_VERSION {
                return Err(format!(
                    "unsupported state schema version {ver_u32} in {}",
                    path.display()
                ));
            }
            return Ok((ver_u32, obj.get("data").cloned()));
        }
    }
    Ok((1, Some(parsed)))
}

/// Keeps an unreadable file for inspection, so the next save does not replace it.
pub fn set_aside(path: &Path) -> Result<(), String> {
    let mut damaged = path.as_os_str().to_owned();
    damaged.push(".damaged");
    eprintln!("{} is damaged and was set aside", path.display());
    fs::rename(path, PathBuf::from(damaged)).map_err(|e| format!("set aside damaged file: {e}"))
}

/// Reads a state file. One whose content does not fit is kept aside, so no save replaces it.
pub fn read_state<T: DeserializeOwned + Default>(path: &Path) -> Result<T, String> {
    let Some(data) = read_versioned(path)?.1 else {
        return Ok(T::default());
    };
    serde_json::from_value(data).or_else(|_| {
        set_aside(path)?;
        Ok(T::default())
    })
}

pub fn write_versioned(path: &Path, data: &Value) -> Result<(), String> {
    let envelope = json!({
        "schema_version": SCHEMA_VERSION,
        "data": data,
    });
    let text = serde_json::to_string_pretty(&envelope).map_err(|e| e.to_string())?;
    write_atomic_0600(path, &text)
}

/// Exclusive lock on `<data_dir>/broker.lock`.
pub struct BrokerLock {
    _file: File,
}

impl BrokerLock {
    pub fn acquire(data_dir: &Path) -> Result<Self, String> {
        ensure_private_dir(data_dir)?;
        let path = data_dir.join("broker.lock");
        let file = platform::private_options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| format!("open lock {}: {e}", path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(TryLockError::WouldBlock) => Err(format!(
                "another broker is already using {}",
                data_dir.display()
            )),
            Err(TryLockError::Error(e)) => Err(format!("lock {}: {e}", path.display())),
        }
    }
}

/// EX16: Hash-chained append-only event journal (`events.jsonl`) with gapless sequence checks.
/// Each file holds up to `max_bytes`; a full one moves to `journal/events-<first>-<last>.jsonl`
/// and the journal goes on in a new file, so a long-lived broker never fills its quota.
pub struct EventStore {
    pub path: PathBuf,
    pub max_bytes: usize,
    pub sequence: u64,
    pub chain_hash: String,
    pub current_bytes: usize,
    current_events: u64,
    current_first_seq: Option<u64>,
    events: Vec<Value>,
}

fn journal_archive_dir(path: &Path) -> PathBuf {
    path.parent()
        .map_or_else(|| PathBuf::from("journal"), |parent| parent.join("journal"))
}

/// The old files in `journal/`, oldest first, with the first and last event number of each.
fn archive_files(dir: &Path) -> Result<Vec<(u64, u64, PathBuf)>, String> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("read journal folder {}: {error}", dir.display())),
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("read journal folder {}: {e}", dir.display()))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(rest) = name
            .strip_prefix("events-")
            .and_then(|name| name.strip_suffix(".jsonl"))
        else {
            continue;
        };
        let Some((first, last)) = rest.split_once('-') else {
            continue;
        };
        let (Ok(first), Ok(last)) = (first.parse::<u64>(), last.parse::<u64>()) else {
            continue;
        };
        files.push((first, last, entry.path()));
    }
    files.sort_by_key(|(first, last, _)| (*first, *last));
    Ok(files)
}

fn event_core(event: &Value) -> Value {
    let mut map = event.as_object().cloned().unwrap_or_default();
    map.remove("chain_hash");
    Value::Object(map)
}

fn chain_advance(prev: &str, core: &Value) -> String {
    let input = format!("{prev}{}", canonical_json(core));
    sha256_hex(input.as_bytes())
}

impl EventStore {
    pub fn open(path: PathBuf, max_bytes: usize) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            ensure_private_dir(parent)?;
        }
        let mut store = Self {
            path: path.clone(),
            max_bytes,
            sequence: 0,
            chain_hash: GENESIS_CHAIN_HASH.to_string(),
            current_bytes: 0,
            current_events: 0,
            current_first_seq: None,
            events: Vec::new(),
        };
        let mut chained = false;
        for (_, _, archive) in archive_files(&journal_archive_dir(&path))? {
            store.read_file(&archive, &mut chained, false)?;
        }
        store.prune_archives()?;

        if !path.exists() {
            let f = platform::private_options()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| format!("create journal {}: {e}", path.display()))?;
            drop(f);
        } else {
            platform::protect_file(&path)
                .map_err(|e| format!("protect {}: {e}", path.display()))?;
        }
        end_last_line(&path)?;
        store.read_file(&path, &mut chained, true)?;
        store.current_bytes = fs::metadata(&path)
            .map_err(|e| format!("journal metadata {}: {e}", path.display()))?
            .len() as usize;
        if store.sequence > 0 && !chained {
            store.write_marker()?;
        }
        Ok(store)
    }

    fn read_file(
        &mut self,
        path: &Path,
        chained: &mut bool,
        count_current: bool,
    ) -> Result<(), String> {
        let file = File::open(path).map_err(|e| format!("open journal {}: {e}", path.display()))?;
        for (at, line) in BufReader::new(file).lines().enumerate() {
            let at = at + 1;
            let line = line.map_err(|e| format!("journal read line {at}: {e}"))?;
            let record: Value = serde_json::from_str(&line)
                .map_err(|e| format!("corrupt journal line {at}: {e}"))?;
            let before = self.events.len();
            self.load(record, chained).map_err(|reason| {
                format!(
                    "journal line {at} of {} is refused: {reason}",
                    path.display()
                )
            })?;
            if count_current && self.events.len() > before {
                self.current_events += 1;
                if self.current_first_seq.is_none() {
                    self.current_first_seq = self
                        .events
                        .last()
                        .and_then(|event| event.get("seq"))
                        .and_then(Value::as_u64);
                }
            }
        }
        Ok(())
    }

    /// Checks one line against everything before it.
    fn load(&mut self, record: Value, chained: &mut bool) -> Result<(), String> {
        let version = record.get("schema").map_or(Some(1), Value::as_u64);
        if version.is_none_or(|version| version > u64::from(SCHEMA_VERSION)) {
            return Err("it has an unsupported version".into());
        }
        let recorded = record.get("chain_hash").and_then(Value::as_str);
        if record["type"] == CONTINUED_TYPE {
            let sequence = record.get("sequence").and_then(Value::as_u64);
            return match (sequence, recorded) {
                (Some(sequence), Some(hash))
                    if self.sequence == 0 && self.chain_hash == GENESIS_CHAIN_HASH =>
                {
                    // The files before this one were dropped; this line says where it goes on.
                    self.sequence = sequence;
                    self.chain_hash = hash.to_string();
                    *chained = true;
                    Ok(())
                }
                (Some(sequence), Some(_)) if sequence != self.sequence => {
                    Err(format!("expected seq {}, found {sequence}", self.sequence))
                }
                (Some(_), Some(hash)) if !constant_time_eq(hash, &self.chain_hash) => {
                    Err("its chain does not match the events before it".into())
                }
                (Some(_), Some(_)) => {
                    *chained = true;
                    Ok(())
                }
                _ => Err("it does not say where the journal continues".into()),
            };
        }
        if record["type"] == MARKER_TYPE {
            // It ends the part that older versions wrote without a chain.
            *chained = true;
            return match recorded {
                Some(hash) if constant_time_eq(hash, &self.chain_hash) => Ok(()),
                _ => Err("its chain does not match the events before it".into()),
            };
        }
        if !record["event"].is_string() {
            return Err("it is no event".into());
        }
        let next = self.sequence + 1;
        if record["seq"].as_u64() != Some(next) {
            return Err(format!("expected seq {next}, found {}", record["seq"]));
        }
        let expected = chain_advance(&self.chain_hash, &event_core(&record));
        match recorded {
            Some(hash) if !constant_time_eq(hash, &expected) => {
                return Err("its chain does not match the events before it".into());
            }
            Some(_) => *chained = true,
            None if *chained => return Err("it is unchained and follows a chained part".into()),
            None => {}
        }
        self.chain_hash = expected;
        self.sequence = next;
        self.events.push(record);
        Ok(())
    }

    fn write_marker(&mut self) -> Result<(), String> {
        let marker = json!({
            "v": PROTOCOL_VERSION,
            "schema": SCHEMA_VERSION,
            "type": MARKER_TYPE,
            "ts": now_ms(),
            "legacy_count": self.sequence,
            "chain_hash": self.chain_hash,
        });
        self.write_line(&canonical_json(&marker))
    }

    /// Writes a whole line or nothing, so a full disk leaves a journal that can be opened.
    fn write_line(&mut self, line: &str) -> Result<(), String> {
        let mut file = self.writer()?;
        let written = file
            .write_all(format!("{line}\n").as_bytes())
            .and_then(|()| file.sync_all());
        if let Err(error) = written {
            let _ = file.set_len(self.current_bytes as u64);
            return Err(format!("append journal {}: {error}", self.path.display()));
        }
        self.current_bytes += line.len() + 1;
        Ok(())
    }

    fn writer(&self) -> Result<File, String> {
        platform::private_options()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| format!("append journal {}: {e}", self.path.display()))
    }

    /// Fails when the next event could not be written. Check it before a change, so nothing
    /// happens that the journal does not know.
    pub fn ensure_writable(&self) -> Result<(), String> {
        self.writer().map(|_| ())
    }

    /// Moves the current file into `journal/` and starts a new one that goes on from here.
    fn rotate(&mut self) -> Result<(), String> {
        let dir = journal_archive_dir(&self.path);
        ensure_private_dir(&dir)?;
        let first = self.current_first_seq.unwrap_or(self.sequence);
        let last = self.sequence;
        let archive = dir.join(format!("events-{first}-{last}.jsonl"));
        fs::rename(&self.path, &archive)
            .map_err(|e| format!("rotate journal {}: {e}", self.path.display()))?;
        self.current_bytes = 0;
        self.current_events = 0;
        self.current_first_seq = None;
        let created = platform::private_options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&self.path)
            .map_err(|e| format!("create journal {}: {e}", self.path.display()));
        if let Err(error) = created {
            let _ = fs::rename(&archive, &self.path);
            return Err(error);
        }
        let continued = json!({
            "v": PROTOCOL_VERSION,
            "schema": SCHEMA_VERSION,
            "type": CONTINUED_TYPE,
            "ts": now_ms(),
            "sequence": last,
            "chain_hash": self.chain_hash,
        });
        self.write_line(&canonical_json(&continued))?;
        self.prune_archives()?;
        Ok(())
    }

    fn prune_archives(&mut self) -> Result<(), String> {
        let files = archive_files(&journal_archive_dir(&self.path))?;
        let excess = files.len().saturating_sub(MAX_OLD_JOURNAL_FILES);
        for (_, last, path) in files.into_iter().take(excess) {
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(format!("remove old journal {}: {error}", path.display()));
                }
            }
            self.forget_events_through(last);
        }
        Ok(())
    }

    fn forget_events_through(&mut self, last: u64) {
        let keep = self
            .events
            .partition_point(|event| event["seq"].as_u64().unwrap_or(0) <= last);
        self.events.drain(..keep);
    }

    pub fn append(&mut self, event_type: &str, payload: Value) -> Result<Value, String> {
        let next_seq = self.sequence + 1;
        let core = json!({
            "v": PROTOCOL_VERSION,
            "schema": SCHEMA_VERSION,
            "type": "event",
            "event": event_type,
            "seq": next_seq,
            "ts": now_ms(),
            "payload": payload,
        });
        let next_hash = chain_advance(&self.chain_hash, &core);
        let mut obj = core.as_object().cloned().unwrap();
        obj.insert("chain_hash".into(), Value::String(next_hash.clone()));
        let event = Value::Object(obj);
        let line = canonical_json(&event);
        if line.len() + 1 > MAX_EVENT_BYTES {
            return Err(format!(
                "event exceeds max event size ({MAX_EVENT_BYTES} bytes)"
            ));
        }
        if self.current_bytes + line.len() + 1 > self.max_bytes && self.current_events > 0 {
            self.rotate()?;
        }
        self.write_line(&line)?;

        self.sequence = next_seq;
        self.chain_hash = next_hash;
        if self.current_events == 0 {
            self.current_first_seq = Some(next_seq);
        }
        self.current_events += 1;
        self.events.push(event.clone());
        Ok(event)
    }

    pub fn iter_events<'a>(&'a self, types: Option<&BTreeSet<&str>>) -> Vec<&'a Value> {
        self.events
            .iter()
            .filter(|ev| match types {
                None => true,
                Some(set) => ev
                    .get("event")
                    .and_then(Value::as_str)
                    .map(|t| set.contains(t))
                    .unwrap_or(false),
            })
            .collect()
    }

    pub fn page(&self, since: u64, limit: usize, byte_budget: usize) -> (Vec<Value>, u64, bool) {
        let budget = byte_budget.min(EVENT_PAGE_BYTES);
        let pending: Vec<&Value> = self
            .events
            .iter()
            .filter(|ev| ev.get("seq").and_then(Value::as_u64).unwrap_or(0) > since)
            .collect();
        let mut batch = Vec::new();
        let mut used = 0usize;
        for ev in pending.iter().take(limit) {
            let sz = canonical_json(ev).len();
            if !batch.is_empty() && used + sz > budget {
                break;
            }
            batch.push((*ev).clone());
            used += sz;
        }
        let next_since = batch
            .last()
            .and_then(|e| e.get("seq").and_then(Value::as_u64))
            .unwrap_or(since);
        let has_more = batch.len() < pending.len();
        (batch, next_since, has_more)
    }

    pub fn audit_slice(
        &self,
        before_seq: u64,
        limit: usize,
    ) -> (Vec<Value>, u64, Option<u64>, bool) {
        let clamped_limit = limit.clamp(1, 1000);
        let end = before_seq.saturating_sub(1).min(self.sequence);
        let start = end.saturating_sub(clamped_limit as u64);
        let (batch, next_since, _) = self.page(start, (end - start) as usize, EVENT_PAGE_BYTES);
        let next_before = if start > 0 { Some(start + 1) } else { None };
        (batch, next_since, next_before, start > 0)
    }
}

/// Ends the last line of the journal. A computer that loses power can leave half an event. It
/// was never confirmed, so it is cut off, and a copy of the file is kept.
fn end_last_line(path: &Path) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("repair journal {}: {e}", path.display());
    let size = fs::metadata(path).map_err(fail)?.len();
    let mut last = *b"\n";
    if size > 0 {
        let mut reader = File::open(path).map_err(fail)?;
        reader.seek(SeekFrom::End(-1)).map_err(fail)?;
        reader.read_exact(&mut last).map_err(fail)?;
    }
    if last == *b"\n" {
        return Ok(());
    }
    let mut file = File::options()
        .read(true)
        .write(true)
        .open(path)
        .map_err(fail)?;
    let bytes = fs::read(path).map_err(fail)?;
    let start = bytes
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |at| at + 1);
    if serde_json::from_slice::<Value>(&bytes[start..]).is_ok() {
        return file
            .seek(SeekFrom::End(0))
            .and_then(|_| file.write_all(b"\n"))
            .and_then(|()| file.sync_all())
            .map_err(fail);
    }
    let mut damaged = path.as_os_str().to_owned();
    damaged.push(".damaged");
    write_atomic_0600(Path::new(&damaged), &bytes)?;
    eprintln!(
        "{} had an incomplete last event, which was removed",
        path.display()
    );
    file.set_len(start as u64)
        .and_then(|()| file.sync_all())
        .map_err(fail)
}

/// EX14: Durable outbox projected from `events.jsonl`.
#[derive(Debug, Default, Clone)]
pub struct OutboxStore {
    pub entries: BTreeMap<String, Value>,
}

impl OutboxStore {
    pub fn rebuild(events: &EventStore) -> Self {
        let mut store = Self::default();
        let kinds: BTreeSet<&str> = [
            "effect.pending",
            "effect.started",
            "effect.succeeded",
            "effect.failed",
        ]
        .into_iter()
        .collect();
        for ev in events.iter_events(Some(&kinds)) {
            store.apply(&ev["payload"]);
        }
        store
    }

    /// The result of an effect that already happened.
    pub fn finished(&self, key: &str) -> Option<Value> {
        let entry = self.entries.get(key)?;
        (entry["status"] == "succeeded").then(|| entry["result"].clone())
    }

    /// True when this operation was already recorded with different values.
    pub(crate) fn started_with_other_values(&self, key: &str, payload: &Value) -> bool {
        self.entries
            .get(key)
            .and_then(|entry| entry.get("payload"))
            .is_some_and(|stored| stored != payload)
    }

    /// The entry to record before an effect runs. `None` when it already happened.
    pub fn next_start(
        &self,
        effect_type: &str,
        key: &str,
        payload: Value,
    ) -> Result<Option<Value>, String> {
        if self.started_with_other_values(key, &payload) {
            return Err("this action was started with other values".into());
        }
        let now = now_ms();
        let earlier = self.entries.get(key);
        match earlier.and_then(|entry| entry["status"].as_str()) {
            Some("succeeded") => return Ok(None),
            Some("running") => return Err("this action is already running".into()),
            _ => {}
        }
        let mut entry = earlier.cloned().unwrap_or_else(|| {
            json!({
                "effect_id": new_id(), "effect_type": effect_type, "idempotency_key": key,
                "payload": payload, "attempts": 0, "result": null, "error": null,
                "created_at_ms": now,
            })
        });
        entry["attempts"] = json!(entry["attempts"].as_u64().unwrap_or(0) + 1);
        entry["status"] = json!("running");
        entry["updated_at_ms"] = json!(now);
        Ok(Some(entry))
    }

    /// The entry to record after an effect ended.
    pub fn next_end(&self, key: &str, result: Result<&Value, &str>) -> Option<Value> {
        let mut entry = self.entries.get(key)?.clone();
        entry["status"] = json!(if result.is_ok() {
            "succeeded"
        } else {
            "failed"
        });
        entry["result"] = json!(result.ok());
        entry["error"] = json!(result.err());
        entry["updated_at_ms"] = json!(now_ms());
        Some(entry)
    }

    /// Takes over an entry once its event is in the journal.
    pub fn apply(&mut self, entry: &Value) {
        if let Some(key) = entry["idempotency_key"].as_str() {
            self.entries.insert(key.to_string(), entry.clone());
        }
    }

    /// Nobody knows how far an effect came that was running when the broker stopped.
    pub fn fail_interrupted(&mut self, events: &mut EventStore) -> Result<(), String> {
        let running = self
            .entries
            .iter()
            .filter(|(_, entry)| entry["status"] == "running");
        let keys: Vec<String> = running.map(|(key, _)| key.clone()).collect();
        for key in keys {
            let reason = "the broker restarted before this action ended";
            if let Some(entry) = self.next_end(&key, Err(reason)) {
                let event = events.append("effect.failed", entry)?;
                self.apply(&event["payload"]);
            }
        }
        Ok(())
    }

    pub fn list(&self) -> Vec<Value> {
        let mut items: Vec<Value> = self.entries.values().cloned().collect();
        items.sort_by_key(|v| v.get("created_at_ms").and_then(Value::as_i64).unwrap_or(0));
        items
    }

    pub fn sha256(&self) -> String {
        let map: Map<String, Value> = self
            .entries
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        sha256_hex(canonical_json(&Value::Object(map)).as_bytes())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub client_id: String,
    pub host_id: String,
    pub token_hash: String,
    pub previous_token_hash: Option<String>,
    pub previous_expires_at_ms: Option<i64>,
    pub previous_used: bool,
    pub created_at_ms: i64,
    pub last_seen_ms: i64,
    pub revoked: bool,
}

/// EX02 / EX19: Persistent paired session store with 30-second single-use grace rotation.
pub struct SessionStore {
    path: PathBuf,
    pub sessions: BTreeMap<String, SessionRecord>,
}

impl SessionStore {
    pub fn open(path: PathBuf) -> Result<Self, String> {
        let sessions = read_state(&path)?;
        Ok(Self { path, sessions })
    }

    fn save(&self) -> Result<(), String> {
        let val = serde_json::to_value(&self.sessions).map_err(|e| e.to_string())?;
        write_versioned(&self.path, &val)
    }

    pub fn create(&mut self, client_id: &str, host_id: &str) -> Result<String, String> {
        let token = token_urlsafe(32);
        let now = now_ms();
        self.sessions.insert(
            client_id.to_string(),
            SessionRecord {
                client_id: client_id.to_string(),
                host_id: host_id.to_string(),
                token_hash: sha256_hex(token.as_bytes()),
                previous_token_hash: None,
                previous_expires_at_ms: None,
                previous_used: false,
                created_at_ms: now,
                last_seen_ms: now,
                revoked: false,
            },
        );
        self.save()?;
        Ok(token)
    }

    pub fn verify_and_rotate(
        &mut self,
        client_id: &str,
        presented: &str,
    ) -> Result<String, String> {
        let now = now_ms();
        let rec = self
            .sessions
            .get_mut(client_id)
            .ok_or_else(|| "unknown session".to_string())?;
        if rec.revoked {
            return Err("session revoked".into());
        }
        if now - rec.created_at_ms > SESSION_ABSOLUTE_TTL_MS
            || now - rec.last_seen_ms > SESSION_IDLE_TTL_MS
        {
            return Err("session expired".into());
        }
        let presented_hash = sha256_hex(presented.as_bytes());
        let mut grace = ResumeGraceState {
            current_token_hash: rec.token_hash.clone(),
            previous_token_hash: rec.previous_token_hash.clone(),
            previous_expires_at_ms: rec.previous_expires_at_ms,
            previous_used: rec.previous_used,
        };
        let used_grace = grace.verify_and_consume(&presented_hash, now)?;
        let next_token = token_urlsafe(32);
        let next_hash = sha256_hex(next_token.as_bytes());
        rec.previous_token_hash = Some(rec.token_hash.clone());
        rec.previous_expires_at_ms = Some(now + SESSION_ROTATION_GRACE_MS);
        rec.previous_used = used_grace;
        rec.token_hash = next_hash;
        rec.last_seen_ms = now;
        self.save()?;
        Ok(next_token)
    }

    pub fn revoke(&mut self, client_id: &str) -> Result<bool, String> {
        if let Some(rec) = self.sessions.get_mut(client_id) {
            rec.revoked = true;
            rec.previous_token_hash = None;
            rec.previous_expires_at_ms = None;
            self.save()?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn list_public(&self) -> Vec<Value> {
        let usable = self.sessions.values().filter(|s| !s.revoked);
        usable
            .map(|s| {
                json!({
                    "client_id": s.client_id,
                    "host_id": s.host_id,
                    "created_at_ms": s.created_at_ms,
                    "last_seen_ms": s.last_seen_ms,
                })
            })
            .collect()
    }
}

pub fn load_or_create_host_id(path: &Path) -> Result<String, String> {
    let (_, data) = read_versioned(path)?;
    if let Some(id) = data
        .as_ref()
        .and_then(|v| v.get("host_id"))
        .and_then(Value::as_str)
    {
        return Ok(id.to_string());
    }
    let id = new_id();
    write_versioned(path, &json!({"host_id": id, "created_at_ms": now_ms()}))?;
    Ok(id)
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
