use super::*;
use tempfile::TempDir;

const ROOM: usize = 1024 * 1024 * 1024;

struct Journal {
    dir: TempDir,
}

impl Journal {
    fn new() -> Self {
        Self {
            dir: TempDir::new().unwrap(),
        }
    }

    fn path(&self) -> PathBuf {
        self.dir.path().join("events.jsonl")
    }

    fn open(&self) -> Result<EventStore, String> {
        EventStore::open(self.path(), ROOM)
    }

    /// Opens the journal and writes these events.
    fn with(names: &[&str]) -> Self {
        let journal = Self::new();
        let mut store = journal.open().unwrap();
        for (at, name) in names.iter().enumerate() {
            store.append(name, json!({"value": at + 1})).unwrap();
        }
        journal
    }

    fn text(&self) -> String {
        fs::read_to_string(self.path()).unwrap()
    }

    fn lines(&self) -> Vec<String> {
        self.text().lines().map(str::to_string).collect()
    }

    fn write(&self, lines: &[String]) {
        fs::write(self.path(), lines.join("\n") + "\n").unwrap();
    }

    fn refused(&self, reason: &str) {
        let error = self.open().err().expect("the journal must be refused");
        assert!(error.contains(reason), "{error}");
    }

    fn markers(&self) -> usize {
        let is_marker = |line: &&String| line.contains(r#""type":"journal.migration""#);
        self.lines().iter().filter(is_marker).count()
    }
}

/// An event of the first versions, which had no chain.
fn legacy(seq: u64) -> String {
    canonical_json(&json!({
        "v": 1, "schema": 1, "type": "event", "event": format!("legacy.{seq}"),
        "seq": seq, "ts": seq, "payload": {"value": seq},
    }))
}

#[test]
fn a_changed_event_is_refused() {
    let journal = Journal::with(&["one", "two"]);
    let mut lines = journal.lines();
    lines[1] = lines[1].replace(r#""value":2"#, r#""value":99"#);
    journal.write(&lines);
    journal.refused("chain");
}

#[test]
fn an_event_that_claims_to_start_a_new_chain_is_refused() {
    let journal = Journal::with(&["one"]);
    let mut lines = journal.lines();
    let forged = json!({
        "v": 1, "schema": 1, "type": "event", "event": "journal.migration", "seq": 2,
        "ts": 1, "payload": {}, "chain_hash": "0".repeat(64),
    });
    lines.push(canonical_json(&forged));
    journal.write(&lines);
    journal.refused("chain");
}

#[test]
fn a_missing_repeated_or_moved_event_is_refused() {
    let journal = Journal::with(&["one", "two", "three"]);
    let lines = journal.lines();
    for order in [vec![0, 2], vec![0, 0], vec![1, 0], vec![0, 1, 1, 2]] {
        journal.write(
            &order
                .iter()
                .map(|at| lines[*at].clone())
                .collect::<Vec<_>>(),
        );
        journal.refused("seq");
    }
}

#[test]
fn a_line_that_is_no_event_is_refused() {
    let journal = Journal::with(&["one", "two"]);
    let good = journal.lines();
    for wrong in ["not json", "[]", r#"{"seq":2}"#] {
        let mut lines = good.clone();
        lines.insert(1, wrong.into());
        journal.write(&lines);
        journal.refused("line 2");
    }
}

#[test]
fn an_event_of_a_newer_version_is_refused() {
    let journal = Journal::new();
    journal.write(&[legacy(1).replace(r#""schema":1"#, r#""schema":2"#)]);
    journal.refused("version");
}

#[test]
fn a_last_line_cut_by_a_power_failure_is_set_aside() {
    let journal = Journal::with(&["one", "two"]);
    let good = journal.text();
    fs::write(
        journal.path(),
        good.clone() + r#"{"v":1,"schema":1,"event":"thr"#,
    )
    .unwrap();
    let mut store = journal.open().unwrap();
    assert_eq!(store.sequence, 2);
    assert_eq!(store.current_bytes, good.len());
    store.append("three", json!({})).unwrap();
    assert_eq!(journal.open().unwrap().sequence, 3);
    let kept = fs::read_to_string(journal.dir.path().join("events.jsonl.damaged")).unwrap();
    assert!(kept.starts_with(&good) && kept.ends_with("thr"));

    // A complete last event only misses the end of its line.
    fs::write(journal.path(), journal.text().trim_end()).unwrap();
    journal.open().unwrap().append("four", json!({})).unwrap();
    assert_eq!(journal.open().unwrap().sequence, 4);
}

#[test]
fn a_journal_without_a_chain_is_continued_once() {
    let journal = Journal::new();
    journal.write(&[legacy(1), legacy(2)]);
    for _ in 0..2 {
        let store = journal.open().unwrap();
        assert_eq!(store.sequence, 2);
        assert_eq!(journal.markers(), 1);
    }
    journal.open().unwrap().append("new", json!({})).unwrap();
    let store = journal.open().unwrap();
    assert_eq!(store.sequence, 3);
    assert_eq!(store.iter_events(None)[2]["event"], "new");
    assert_eq!(journal.markers(), 1);

    let good = journal.lines();
    let mut changed = good.clone();
    changed[0] = changed[0].replace(r#""value":1"#, r#""value":99"#);
    journal.write(&changed);
    journal.refused("chain");
    // Even before the first new event the old part cannot be changed or extended.
    journal.write(&changed[..3]);
    journal.refused("chain");
    journal.write(&[&good[..3], &[legacy(3)]].concat());
    journal.refused("unchained");
    journal.write(&[&good[..4], &[legacy(4)]].concat());
    journal.refused("unchained");
}

#[test]
fn a_full_journal_continues_in_a_new_file() {
    let journal = Journal::with(&["one", "two"]);
    let first = journal.text();
    let last_hash = {
        let second: Value = serde_json::from_str(first.lines().nth(1).unwrap()).unwrap();
        second["chain_hash"].as_str().unwrap().to_string()
    };
    let mut store = EventStore::open(journal.path(), first.len()).unwrap();
    assert_eq!(store.current_bytes, first.len());
    store.append("three", json!({"value": 3})).unwrap();

    let archive = journal.dir.path().join("journal").join("events-1-2.jsonl");
    assert_eq!(fs::read_to_string(&archive).unwrap(), first);
    let text = journal.text();
    let continued: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(continued["type"], "journal.continued");
    assert_eq!(continued["sequence"], 2);
    assert_eq!(continued["chain_hash"], last_hash.as_str());

    // A restart reads the old file and the new one, and the numbers go on.
    let mut store = journal.open().unwrap();
    assert_eq!(store.sequence, 3);
    assert_eq!(store.iter_events(None).len(), 3);
    assert_eq!(store.iter_events(None)[2]["event"], "three");
    store.append("four", json!({"value": 4})).unwrap();
    assert_eq!(journal.open().unwrap().sequence, 4);

    // A changed first line of the new file is refused.
    let good: Vec<String> = journal.text().lines().map(str::to_string).collect();
    let mut changed = good.clone();
    changed[0] = changed[0].replace(r#""sequence":2"#, r#""sequence":7"#);
    journal.write(&changed);
    journal.refused("seq");
    let mut changed = good.clone();
    changed[0] = changed[0].replace(&last_hash, &"0".repeat(64));
    journal.write(&changed);
    journal.refused("chain");
    journal.write(&good);
    assert_eq!(journal.open().unwrap().sequence, 4);

    // Old files are dropped once there are more than sixteen, and an older number
    // starts at the first event still held.
    let mut store = EventStore::open(journal.path(), 1).unwrap();
    for at in 5..=30u64 {
        store.append("more", json!({"value": at})).unwrap();
    }
    let archives = fs::read_dir(journal.dir.path().join("journal"))
        .unwrap()
        .count();
    assert_eq!(archives, 16);
    let (batch, _, _) = store.page(0, 100, 1_048_576);
    assert_eq!(batch.len(), 17);
    assert_eq!(batch[0]["seq"], 14);
    assert_eq!(batch.last().unwrap()["seq"], 30);
    assert_eq!(journal.open().unwrap().sequence, 30);

    // The marker of an old journal is written even when there is no room for events.
    let old = Journal::new();
    old.write(&[legacy(1)]);
    let mut store = EventStore::open(old.path(), 1).unwrap();
    assert_eq!(old.markers(), 1);
    assert!(store.append("two", json!({})).is_ok());
}

#[test]
fn an_event_too_large_to_send_is_not_written() {
    let journal = Journal::new();
    let mut store = journal.open().unwrap();
    for size in [MAX_EVENT_BYTES, 1_100_000] {
        assert!(store
            .append("large", json!({"text": "x".repeat(size)}))
            .is_err());
        assert_eq!((store.sequence, store.current_bytes), (0, 0));
    }
    store.append("small", json!({"text": "ok"})).unwrap();
    let (batch, next, more) = store.page(0, 10, 1024 * 1024);
    assert_eq!((batch.len(), next, more), (1, 1, false));
}

#[cfg(unix)]
#[test]
fn a_journal_that_cannot_be_written_says_so_before_anything_happens() {
    let journal = Journal::with(&["one"]);
    let store = journal.open().unwrap();
    assert_eq!(store.ensure_writable(), Ok(()));
    fs::remove_file(journal.path()).unwrap();
    fs::create_dir(journal.path()).unwrap();
    assert!(store.ensure_writable().is_err());
}

#[test]
fn an_effect_is_recorded_before_it_runs_and_answers_again_afterwards() {
    let journal = Journal::new();
    let mut events = journal.open().unwrap();
    let mut outbox = OutboxStore::rebuild(&events);
    let start = outbox.next_start("terminal.start", "start:r1", json!({"request_id": "r1"}));
    let started = events
        .append("effect.started", start.unwrap().unwrap())
        .unwrap();
    outbox.apply(&started["payload"]);
    assert_eq!(outbox.entries["start:r1"]["status"], "running");
    let again = outbox.next_start("terminal.start", "start:r1", json!({"request_id": "r1"}));
    assert!(again.unwrap_err().contains("already running"));
    let other = outbox.next_start("terminal.start", "start:r1", json!({"request_id": "r2"}));
    assert!(other.unwrap_err().contains("other values"));

    let end = outbox.next_end("start:r1", Ok(&json!({"terminal_id": "t1"})));
    let ended = events.append("effect.succeeded", end.unwrap()).unwrap();
    outbox.apply(&ended["payload"]);

    let reopened = OutboxStore::rebuild(&journal.open().unwrap());
    let entry = &reopened.entries["start:r1"];
    assert_eq!(entry["status"], "succeeded");
    assert_eq!(entry["result"], json!({"terminal_id": "t1"}));
    assert_eq!(entry["effect_id"], started["payload"]["effect_id"]);
    assert_eq!(
        reopened.finished("start:r1"),
        Some(json!({"terminal_id": "t1"}))
    );
    assert_eq!(reopened.list().len(), 1);
}

#[test]
fn an_effect_that_was_running_when_the_broker_stopped_failed() {
    let journal = Journal::new();
    let mut events = journal.open().unwrap();
    let mut outbox = OutboxStore::rebuild(&events);
    let start = outbox.next_start("worktree.cleanup", "test:1", json!({}));
    let started = events
        .append("effect.started", start.unwrap().unwrap())
        .unwrap();
    outbox.apply(&started["payload"]);

    let mut events = journal.open().unwrap();
    let mut outbox = OutboxStore::rebuild(&events);
    outbox.fail_interrupted(&mut events).unwrap();
    assert_eq!(outbox.entries["test:1"]["status"], "failed");
    let error = outbox.entries["test:1"]["error"].as_str().unwrap();
    assert!(error.contains("restarted"), "{error}");
    let saved = OutboxStore::rebuild(&journal.open().unwrap());
    assert_eq!(saved.entries, outbox.entries);
    // A failed effect may be tried again.
    let retry = outbox
        .next_start("worktree.cleanup", "test:1", json!({}))
        .unwrap()
        .unwrap();
    assert_eq!(
        (&retry["attempts"], &retry["status"]),
        (&json!(2), &json!("running"))
    );
}

#[test]
fn saved_state_has_a_version_and_only_its_owner_can_read_it() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("state.json");
    fs::write(&path, r#"[{"id":"legacy"}]"#).unwrap();
    let (version, data) = read_versioned(&path).unwrap();
    assert_eq!((version, &data), (1, &Some(json!([{"id": "legacy"}]))));
    write_versioned(&path, &data.unwrap()).unwrap();
    let raw: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(
        raw,
        json!({"schema_version": 1, "data": [{"id": "legacy"}]})
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    assert_eq!(
        fs::read_dir(dir.path()).unwrap().count(),
        1,
        "no temporary file is left"
    );

    fs::write(&path, r#"{"schema_version":2,"data":[]}"#).unwrap();
    assert!(read_versioned(&path).unwrap_err().contains("version"));
    assert!(SessionStore::open(path.clone()).is_err());
    assert!(load_or_create_host_id(&path).is_err());
}

#[test]
fn a_session_token_is_saved_as_a_hash_and_works_after_a_restart() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("sessions.json");
    let first = SessionStore::open(path.clone())
        .unwrap()
        .create("c1", "h1")
        .unwrap();
    assert!(!fs::read_to_string(&path).unwrap().contains(&first));
    let mut store = SessionStore::open(path.clone()).unwrap();
    let second = store.verify_and_rotate("c1", &first).unwrap();
    assert_ne!(first, second);
    let saved = fs::read_to_string(&path).unwrap();
    assert!(!saved.contains(&first) && !saved.contains(&second));
    assert!(store.verify_and_rotate("c1", "wrong").is_err());
    assert!(store.verify_and_rotate("missing", &second).is_err());
    assert!(store.verify_and_rotate("c1", &second).is_ok());
}

#[test]
fn a_lost_reply_can_be_answered_once_with_the_previous_token() {
    let dir = TempDir::new().unwrap();
    let mut store = SessionStore::open(dir.path().join("sessions.json")).unwrap();
    let first = store.create("c1", "h1").unwrap();
    let _lost = store.verify_and_rotate("c1", &first).unwrap();
    let third = store.verify_and_rotate("c1", &first).unwrap();
    assert!(store.verify_and_rotate("c1", &first).is_err(), "only once");
    let _fourth = store.verify_and_rotate("c1", &third).unwrap();
    assert!(
        store.verify_and_rotate("c1", &first).is_err(),
        "only the newest previous one"
    );

    let expired = store.sessions.get_mut("c1").unwrap();
    expired.previous_expires_at_ms = Some(now_ms() - 1);
    expired.previous_used = false;
    assert!(
        store.verify_and_rotate("c1", &third).is_err(),
        "only for 30 seconds"
    );
}

#[test]
fn old_and_unused_sessions_end() {
    let dir = TempDir::new().unwrap();
    let mut store = SessionStore::open(dir.path().join("sessions.json")).unwrap();
    for (created, seen) in [
        (SESSION_ABSOLUTE_TTL_MS + 1_000, 0),
        (SESSION_IDLE_TTL_MS + 1_000, SESSION_IDLE_TTL_MS + 1_000),
    ] {
        let token = store.create("c1", "h1").unwrap();
        let session = store.sessions.get_mut("c1").unwrap();
        session.created_at_ms = now_ms() - created;
        session.last_seen_ms = now_ms() - seen;
        let error = store.verify_and_rotate("c1", &token).unwrap_err();
        assert!(error.contains("expired"), "{error}");
    }
    let token = store.create("c1", "h1").unwrap();
    store.revoke("c1").unwrap();
    assert!(store.verify_and_rotate("c1", &token).is_err());
    assert!(store.list_public().is_empty());
}

#[test]
fn broker_lock_prevents_second_instance() {
    let dir = TempDir::new().unwrap();
    let _lock1 = BrokerLock::acquire(dir.path()).unwrap();
    assert!(BrokerLock::acquire(dir.path()).is_err());
}

#[test]
fn a_state_file_that_is_no_text_is_set_aside() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("automations.json");
    let bytes = [0xff_u8, 0xfe];
    fs::write(&path, bytes).unwrap();
    let (version, data) = read_versioned(&path).unwrap();
    assert_eq!(version, SCHEMA_VERSION);
    assert!(data.is_none());
    assert!(!path.exists());
    assert_eq!(
        fs::read(dir.path().join("automations.json.damaged")).unwrap(),
        bytes
    );
}
