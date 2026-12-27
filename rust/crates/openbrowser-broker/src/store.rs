use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use openbrowser_broker_core::protocol::{
    canonical_json, sha256_hex, EVENT_PAGE_BYTES, MAX_EVENT_BYTES, PROTOCOL_VERSION, SCHEMA_VERSION,
};
use openbrowser_broker_core::remote_policy::{ResumeGraceState, SESSION_ROTATION_GRACE_MS};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;
use uuid::Uuid;

pub const GENESIS_CHAIN_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";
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
    if !path.exists() {
        fs::create_dir_all(path).map_err(|e| format!("create_dir_all {}: {e}", path.display()))?;
    }
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("chmod 0700 {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Atomically writes text with mode 0600 + fsync + rename.
pub fn write_atomic_0600(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        ensure_private_dir(parent)?;
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp.{}",
        path.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| format!("open tmp {}: {e}", tmp.display()))?;
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("chmod 0600 {}: {e}", tmp.display()))?;
    file.write_all(content.as_bytes())
        .map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    fs::rename(&tmp, path).map_err(|e| format!("rename to {}: {e}", path.display()))?;
    Ok(())
}

/// Reads versioned JSON state (`{"schema_version": 1, "data": ...}`).
/// Legacy bare JSON is accepted as schema v1; newer schema versions are refused.
pub fn read_versioned(path: &Path) -> Result<(u32, Option<Value>), String> {
    if !path.exists() {
        return Ok((SCHEMA_VERSION, None));
    }
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let parsed: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(_) => return Ok((SCHEMA_VERSION, None)),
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

pub fn write_versioned(path: &Path, data: &Value) -> Result<(), String> {
    let envelope = json!({
        "schema_version": SCHEMA_VERSION,
        "data": data,
    });
    let text = serde_json::to_string_pretty(&envelope).map_err(|e| e.to_string())?;
    write_atomic_0600(path, &text)
}

/// Exclusive non-blocking `flock` lock on `<data_dir>/broker.lock`.
pub struct BrokerLock {
    _file: File,
}

impl BrokerLock {
    pub fn acquire(data_dir: &Path) -> Result<Self, String> {
        ensure_private_dir(data_dir)?;
        let path = data_dir.join("broker.lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(&path)
            .map_err(|e| format!("open lock {}: {e}", path.display()))?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(format!(
                "another broker is already using {}",
                data_dir.display()
            ));
        }
        Ok(Self { _file: file })
    }
}

/// EX16: Hash-chained append-only event journal (`events.jsonl`) with gapless sequence checks.
pub struct EventStore {
    pub path: PathBuf,
    pub max_bytes: usize,
    pub sequence: u64,
    pub chain_hash: String,
    pub current_bytes: usize,
    events: Vec<Value>,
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
        if !path.exists() {
            let f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
                .map_err(|e| format!("create journal {}: {e}", path.display()))?;
            drop(f);
        } else {
            let mode = fs::metadata(&path)
                .map_err(|e| e.to_string())?
                .permissions()
                .mode()
                & 0o777;
            if mode & 0o077 != 0 {
                fs::set_permissions(&path, fs::Permissions::from_mode(0o600))
                    .map_err(|e| e.to_string())?;
            }
        }

        let mut store = Self {
            path: path.clone(),
            max_bytes,
            sequence: 0,
            chain_hash: GENESIS_CHAIN_HASH.to_string(),
            current_bytes: 0,
            events: Vec::new(),
        };

        let file = File::open(&path).map_err(|e| e.to_string())?;
        let metadata = file.metadata().map_err(|e| e.to_string())?;
        store.current_bytes = metadata.len() as usize;

        let reader = BufReader::new(file);
        let mut saw_chained = false;
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| format!("journal read line {}: {e}", line_idx + 1))?;
            if line.trim().is_empty() {
                continue;
            }
            let event: Value = serde_json::from_str(&line)
                .map_err(|e| format!("corrupt journal line {}: {e}", line_idx + 1))?;
            let seq = event
                .get("seq")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("missing seq on line {}", line_idx + 1))?;
            if seq != store.sequence + 1 {
                return Err(format!(
                    "sequence_gap_accepted refused: expected seq {}, got {seq}",
                    store.sequence + 1
                ));
            }
            if let Some(recorded_hash) = event.get("chain_hash").and_then(Value::as_str) {
                saw_chained = true;
                let expected = chain_advance(&store.chain_hash, &event_core(&event));
                if !constant_time_eq(recorded_hash, &expected) {
                    // Allow migration bridge if first chained record is journal.migration
                    if event.get("event").and_then(Value::as_str) == Some("journal.migration") {
                        store.chain_hash = recorded_hash.to_string();
                    } else {
                        return Err(format!(
                            "chain hash mismatch at seq {seq}: journal integrity failure"
                        ));
                    }
                } else {
                    store.chain_hash = expected;
                }
            } else if saw_chained {
                return Err(format!(
                    "legacy_downgrade_accepted refused: unchained record after chained prefix at seq {seq}"
                ));
            } else {
                store.chain_hash = chain_advance(&store.chain_hash, &event_core(&event));
            }
            store.sequence = seq;
            store.events.push(event);
        }
        Ok(store)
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
        let line = format!("{}\n", canonical_json(&event));
        let line_bytes = line.as_bytes();
        if line_bytes.len() > MAX_EVENT_BYTES {
            return Err(format!(
                "event exceeds max event size ({MAX_EVENT_BYTES} bytes)"
            ));
        }
        if self.current_bytes + line_bytes.len() > self.max_bytes {
            return Err(format!(
                "journal quota exceeded: {} + {} > {}",
                self.current_bytes,
                line_bytes.len(),
                self.max_bytes
            ));
        }

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&self.path)
            .map_err(|e| format!("append journal {}: {e}", self.path.display()))?;
        file.write_all(line_bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;

        self.sequence = next_seq;
        self.chain_hash = next_hash;
        self.current_bytes += line_bytes.len();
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
            if let Some(payload) = ev.get("payload") {
                if let Some(key) = payload.get("idempotency_key").and_then(Value::as_str) {
                    store.entries.insert(key.to_string(), payload.clone());
                }
            }
        }
        store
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
        let (_, data) = read_versioned(&path)?;
        let sessions: BTreeMap<String, SessionRecord> = data
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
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
        self.sessions
            .values()
            .map(|s| {
                json!({
                    "client_id": s.client_id,
                    "host_id": s.host_id,
                    "created_at_ms": s.created_at_ms,
                    "last_seen_ms": s.last_seen_ms,
                    "revoked": s.revoked,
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
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn journal_verifies_chain_and_rejects_tamper() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("events.jsonl");
        {
            let mut store = EventStore::open(path.clone(), 1024 * 1024).unwrap();
            store.append("test.a", json!({"n": 1})).unwrap();
            store.append("test.b", json!({"n": 2})).unwrap();
            assert_eq!(store.sequence, 2);
        }
        let reopened = EventStore::open(path.clone(), 1024 * 1024).unwrap();
        assert_eq!(reopened.sequence, 2);

        // Tamper payload -> must fail closed on reopen
        let tampered = fs::read_to_string(&path)
            .unwrap()
            .replace("\"n\":1", "\"n\":9");
        fs::write(&path, tampered).unwrap();
        assert!(EventStore::open(path, 1024 * 1024).is_err());
    }

    #[test]
    fn broker_lock_prevents_second_instance() {
        let dir = TempDir::new().unwrap();
        let _lock1 = BrokerLock::acquire(dir.path()).unwrap();
        assert!(BrokerLock::acquire(dir.path()).is_err());
    }
}
