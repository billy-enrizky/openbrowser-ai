import asyncio
import json
import stat

import pytest

from openbrowser.broker.automations import AutomationStore
from openbrowser.broker.protocol import canonical
from openbrowser.broker.redaction import Redactor
from openbrowser.broker.store import (
    SCHEMA_VERSION,
    EventStore,
    HostIdentity,
    JournalQuotaExceeded,
    OutboxStore,
    SessionStore,
    read_versioned,
    write_versioned,
)


def _legacy_event(seq, payload=None):
    return {
        "v": 1,
        "schema": SCHEMA_VERSION,
        "type": "event",
        "event": f"legacy.{seq}",
        "seq": seq,
        "ts": seq,
        "payload": payload or {},
    }


def _write_jsonl(path, records):
    path.write_text("".join(canonical(record) + "\n" for record in records))


def _migration_markers(path):
    markers = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("type") == "journal.migration":
            markers.append(record)
    return markers


def test_outbox_persists_results_and_reconciles_running_effects(tmp_path):
    path = tmp_path / "outbox.jsonl"
    store = OutboxStore(EventStore(path))
    entry = store.create("terminal.start", {"request_id": "r1"}, "terminal.start:r1")
    assert entry["status"] == "pending"
    store.start("terminal.start:r1")
    store.succeed("terminal.start:r1", {"terminal_id": "t1", "pid": 123})
    reloaded = OutboxStore(EventStore(path))
    assert reloaded.entries["terminal.start:r1"]["status"] == "succeeded"
    assert reloaded.entries["terminal.start:r1"]["result"] == {"terminal_id": "t1", "pid": 123}

    store.create("terminal.stop", {"terminal_id": "t1"}, "terminal.stop:t1")
    store.start("terminal.stop:t1")
    restarted = OutboxStore(EventStore(path))
    changed = restarted.reconcile()
    assert [item["idempotency_key"] for item in changed] == ["terminal.stop:t1"]
    assert restarted.entries["terminal.stop:t1"]["status"] == "failed"
    assert "restarted" in restarted.entries["terminal.stop:t1"]["error"]


def test_outbox_idempotency_key_returns_existing_entry(tmp_path):
    store = OutboxStore(EventStore(tmp_path / "outbox.jsonl"))
    first = store.create("skills.install", {"sha256": "a"}, "skills.install:a")
    second = store.create("skills.install", {"sha256": "a"}, "skills.install:a")
    assert first["effect_id"] == second["effect_id"]
    assert len(store.list()) == 1


def test_session_store_is_versioned_and_roundtrips(tmp_path):
    path = tmp_path / "sessions.json"
    store = SessionStore(path)
    token = store.create("client-1", "owner-1")
    assert store.verify("client-1", token) is True
    raw = json.loads(path.read_text())
    assert raw["schema_version"] == SCHEMA_VERSION
    assert token not in path.read_text()
    reloaded = SessionStore(path)
    assert reloaded.verify("client-1", token) is True


def test_future_state_schema_is_rejected(tmp_path):
    future = tmp_path / "future.json"
    future.write_text(json.dumps({"schema_version": SCHEMA_VERSION + 1, "data": {}}))
    with pytest.raises(RuntimeError, match="unsupported state schema"):
        SessionStore(future)
    with pytest.raises(RuntimeError, match="unsupported state schema"):
        HostIdentity(future)


def test_event_schema_rejects_future_events(tmp_path):
    path = tmp_path / "events.jsonl"
    future_event = {
        "v": 1,
        "schema": SCHEMA_VERSION + 1,
        "type": "event",
        "event": "x",
        "seq": 1,
        "ts": 1,
        "payload": {},
    }
    path.write_text(json.dumps(future_event) + "\n")
    with pytest.raises(RuntimeError, match="unsupported event schema"):
        EventStore(path)


def test_event_chain_detects_tampering(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    store.append("two", {"value": 2})
    lines = path.read_text().splitlines()
    tampered = json.loads(lines[1])
    tampered["payload"]["value"] = 99
    lines[1] = json.dumps(tampered)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(RuntimeError, match="event chain mismatch"):
        EventStore(path)


def test_event_store_rejects_truncated_tail(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    store.append("two", {"value": 2})
    with path.open("ab") as handle:
        handle.write(b'{"v":1,"schema":1,"event":"three"')
    with pytest.raises(RuntimeError, match="truncated journal tail"):
        EventStore(path)


def test_event_store_rejects_malformed_middle_line(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    store.append("two", {"value": 2})
    lines = path.read_text().splitlines()
    lines.insert(1, "not json")
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(RuntimeError, match="malformed journal line 2"):
        EventStore(path)


def test_event_store_rejects_sequence_gap(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    store.append("two", {"value": 2})
    store.append("three", {"value": 3})
    lines = path.read_text().splitlines()
    del lines[1]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(RuntimeError, match="sequence mismatch"):
        EventStore(path)


def test_event_store_rejects_duplicate_and_reordered_sequence(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    store.append("two", {"value": 2})
    lines = path.read_text().splitlines()

    path.write_text("\n".join([lines[0], lines[0]]) + "\n")
    with pytest.raises(RuntimeError, match="sequence mismatch"):
        EventStore(path)

    path.write_text("\n".join([lines[1], lines[0]]) + "\n")
    with pytest.raises(RuntimeError, match="sequence mismatch"):
        EventStore(path)


def test_event_store_rejects_unchained_event_after_chained_prefix(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    with path.open("a") as handle:
        handle.write(canonical(_legacy_event(2)) + "\n")
    with pytest.raises(RuntimeError, match="unchained event after chained prefix"):
        EventStore(path)


def test_event_store_rejects_unchained_downgrade_after_migration(tmp_path):
    path = tmp_path / "events.jsonl"
    _write_jsonl(path, [_legacy_event(1), _legacy_event(2)])
    migrated = EventStore(path)
    assert migrated.sequence == 2
    with path.open("a") as handle:
        handle.write(canonical(_legacy_event(3)) + "\n")
    with pytest.raises(RuntimeError, match="unchained event after migrated prefix"):
        EventStore(path)


def test_legacy_migration_reopens_twice_and_appends_once(tmp_path):
    path = tmp_path / "events.jsonl"
    legacy = [_legacy_event(1, {"value": 1}), _legacy_event(2, {"value": 2})]
    _write_jsonl(path, legacy)

    first = EventStore(path)
    assert first.sequence == 2
    assert first.events == legacy
    assert len(_migration_markers(path)) == 1

    second = EventStore(path)
    assert second.sequence == 2
    assert second.events == legacy
    assert len(_migration_markers(path)) == 1

    second.append("new.event", {"value": 3})
    third = EventStore(path)
    assert third.sequence == 3
    assert third.events[:2] == legacy
    assert third.events[2]["event"] == "new.event"
    assert len(_migration_markers(path)) == 1


def test_event_store_rejects_modified_legacy_prefix(tmp_path):
    path = tmp_path / "events.jsonl"
    _write_jsonl(path, [_legacy_event(1, {"value": 1}), _legacy_event(2, {"value": 2})])
    EventStore(path)

    lines = path.read_text().splitlines()
    tampered = json.loads(lines[0])
    tampered["payload"]["value"] = 99
    lines[0] = json.dumps(tampered)
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(RuntimeError, match="legacy prefix mismatch"):
        EventStore(path)


def test_event_store_detects_valid_prefix_truncation(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    store.append("two", {"value": 2})
    store.append("three", {"value": 3})
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2]) + "\n")
    with pytest.raises(RuntimeError, match="truncation detected"):
        EventStore(path)


def test_event_store_quota_rejects_append_without_touching_journal(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    before = path.read_bytes()

    limited = EventStore(path, max_bytes=len(before))
    assert limited.max_bytes == len(before)
    assert limited.quota == len(before)
    with pytest.raises(JournalQuotaExceeded) as caught:
        limited.append("two", {"value": 2})

    assert isinstance(caught.value, RuntimeError)
    assert path.read_bytes() == before
    assert limited.sequence == 1
    assert len(limited.events) == 1
    assert limited.byte_size == len(before)
    assert limited.current_bytes == len(before)


def test_event_store_sidecar_is_atomic_0600(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path)
    store.append("one", {"value": 1})
    assert stat.S_IMODE(store.meta_path.stat().st_mode) == 0o600
    assert not (tmp_path / "events.jsonl.meta.tmp").exists()


def test_outbox_sidecar_failure_after_durable_append_does_not_duplicate_effect(tmp_path, monkeypatch):
    path = tmp_path / "outbox.jsonl"
    events = EventStore(path)
    outbox = OutboxStore(events)
    real_write_meta = events._write_meta
    failures = {"count": 0}

    def fail_once():
        if failures["count"] == 0:
            failures["count"] += 1
            raise OSError("simulated sidecar failure")
        return real_write_meta()

    monkeypatch.setattr(events, "_write_meta", fail_once)
    entry = outbox.create("terminal.start", {"request_id": "r1"}, "terminal.start:r1")

    assert entry["status"] == "pending"
    assert events.meta_healthy is False
    assert "simulated sidecar failure" in (events.meta_warning or "")
    assert len(events.events) == 1
    assert len(outbox.entries) == 1

    retry = outbox.create("terminal.start", {"request_id": "r1"}, "terminal.start:r1")
    assert retry["effect_id"] == entry["effect_id"]
    assert len(events.events) == 1

    monkeypatch.setattr(events, "_write_meta", real_write_meta)
    outbox.start("terminal.start:r1")
    assert events.meta_healthy is True
    assert events.meta_warning is None

    reloaded = OutboxStore(EventStore(path))
    assert len(reloaded.events.events) == 2
    assert reloaded.entries["terminal.start:r1"]["status"] == "running"


def test_event_store_restart_rolls_metadata_forward_after_sidecar_failure(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    events = EventStore(path)
    events.append("one", {"value": 1})

    def fail_write_meta():
        raise OSError("simulated sidecar failure")

    monkeypatch.setattr(events, "_write_meta", fail_write_meta)
    events.append("two", {"value": 2})
    assert events.sequence == 2
    assert events.meta_healthy is False
    assert json.loads(events.meta_path.read_text())["data"]["append"]["sequence"] == 1

    reopened = EventStore(path)
    assert reopened.sequence == 2
    assert reopened.meta_healthy is True
    assert reopened.meta_warning is None
    assert json.loads(reopened.meta_path.read_text())["data"]["append"]["sequence"] == 2


def test_populated_state_reopens_for_schema_compatible_rollback(tmp_path):
    events = EventStore(tmp_path / "events.jsonl")
    events.append("thread.created", {"thread": {"thread_id": "t1", "title": "Durable"}})
    sessions = SessionStore(tmp_path / "sessions.json")
    token = sessions.create("client-1", "owner-1")
    outbox = OutboxStore(events)
    outbox.create("terminal.start", {"request_id": "r1"}, "terminal.start:r1")
    host = HostIdentity(tmp_path / "host.json")

    reopened_events = EventStore(tmp_path / "events.jsonl")
    reopened_sessions = SessionStore(tmp_path / "sessions.json")
    reopened_outbox = OutboxStore(reopened_events)
    reopened_host = HostIdentity(tmp_path / "host.json")

    assert reopened_events.sequence == 2
    assert reopened_events.events[0]["event"] == "thread.created"
    assert reopened_sessions.verify("client-1", token) is True
    assert reopened_outbox.entries["terminal.start:r1"]["status"] == "pending"
    assert reopened_host.host_id == host.host_id


def test_public_versioned_helpers_migrate_legacy_values_with_mode_0600(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps([{"id": "legacy"}]))

    version, data = read_versioned(path)
    assert version == SCHEMA_VERSION
    assert data == [{"id": "legacy"}]
    assert json.loads(path.read_text()) == [{"id": "legacy"}]

    write_versioned(path, data)
    raw = json.loads(path.read_text())
    assert raw == {"schema_version": SCHEMA_VERSION, "data": [{"id": "legacy"}]}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not (tmp_path / "state.json.tmp").exists()

    future = tmp_path / "future-state.json"
    future.write_text(json.dumps({"schema_version": SCHEMA_VERSION + 1, "data": []}))
    with pytest.raises(RuntimeError, match="unsupported state schema"):
        read_versioned(future)


def test_outbox_journal_redacts_pending_started_succeeded_and_failed(tmp_path):
    path = tmp_path / "outbox.jsonl"
    redactor = Redactor()
    secret = "canary-secret-value"
    redactor.add_secret(secret)
    store = OutboxStore(EventStore(path), redactor)

    first = store.create("terminal.start", {"request_id": "r1", "note": secret}, "terminal.start:r1")
    store.start("terminal.start:r1")
    store.succeed("terminal.start:r1", {"terminal_id": "t1", "echo": secret})
    store.create("terminal.stop", {"terminal_id": "t1", "note": secret}, "terminal.stop:t1")
    store.start("terminal.stop:t1")
    store.fail("terminal.stop:t1", f"stop failed with {secret}")

    journal = path.read_text()
    assert secret not in journal
    assert "[REDACTED]" in journal
    kinds = [json.loads(line)["event"] for line in journal.splitlines()]
    assert kinds == [
        "effect.pending",
        "effect.started",
        "effect.succeeded",
        "effect.pending",
        "effect.started",
        "effect.failed",
    ]

    assert (
        store.create("terminal.start", {"request_id": "different"}, "terminal.start:r1")["effect_id"]
        == (first["effect_id"])
    )
    assert len(store.list()) == 2


def test_session_rotation_grace_accepts_previous_token_until_expiry(tmp_path, monkeypatch):
    clock = [1_000_000]
    monkeypatch.setattr("openbrowser.broker.store.now_ms", lambda: clock[0])
    path = tmp_path / "sessions.json"
    store = SessionStore(path)
    first = store.create("client-1", "owner-1")

    clock[0] += 1000
    second = store.rotate("client-1")
    rotated_at = clock[0]
    assert first != second
    assert store.verify("client-1", second) is True
    assert store.verify("client-1", first) is True

    raw = json.loads(path.read_text())
    session = raw["data"]["client-1"]
    assert session["previous_token_sha256"] == SessionStore._hash(first)
    assert session["previous_expires_at_ms"] == rotated_at + 30_000
    assert session["previous_token_expires_at_ms"] == rotated_at + 30_000
    assert first not in path.read_text()
    assert second not in path.read_text()

    clock[0] = rotated_at + 29_999
    assert store.verify("client-1", first) is True
    clock[0] = rotated_at + 30_000
    assert store.verify("client-1", first) is False
    assert store.verify("client-1", second) is True


def test_session_rotation_only_keeps_the_most_recent_previous_token(tmp_path, monkeypatch):
    clock = [2_000_000]
    monkeypatch.setattr("openbrowser.broker.store.now_ms", lambda: clock[0])
    store = SessionStore(tmp_path / "sessions.json")
    first = store.create("client-1", "owner-1")
    second = store.rotate("client-1")
    third = store.rotate("client-1")

    assert store.verify("client-1", first) is False
    assert store.verify("client-1", second) is True
    assert store.verify("client-1", third) is True


@pytest.mark.asyncio
async def test_automation_state_is_versioned_0600_and_rejects_future_schema(tmp_path, monkeypatch):
    clock = [5_000]
    monkeypatch.setattr("openbrowser.broker.automations.now_ms", lambda: clock[0])
    path = tmp_path / "automations.json"
    path.write_text(
        json.dumps(
            [
                {
                    "automation_id": "legacy",
                    "name": "legacy",
                    "prompt": "",
                    "argv": None,
                    "cwd": "",
                    "interval_seconds": 60,
                    "enabled": True,
                    "created_at_ms": 0,
                    "last_run_at_ms": None,
                    "next_run_at_ms": 60_000,
                }
            ]
        )
    )
    store = _automation_store(path, clock, _RecordingThreads(), [])
    assert store.automations["legacy"]["name"] == "legacy"
    store._save()

    raw = json.loads(path.read_text())
    assert raw["schema_version"] == SCHEMA_VERSION
    assert isinstance(raw["data"], list)
    assert raw["data"][0]["automation_id"] == "legacy"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not (tmp_path / "automations.json.tmp").exists()

    future = tmp_path / "future-automations.json"
    future.write_text(json.dumps({"schema_version": SCHEMA_VERSION + 1, "data": []}))
    with pytest.raises(RuntimeError, match="unsupported state schema"):
        AutomationStore(future, None, None, None)


def _automation_store(path, clock, thread_store, emitted):
    async def emit(event_type, payload):
        emitted.append((event_type, payload))

    return AutomationStore(path, emit, thread_store, None)


class _RecordingThreads:
    def __init__(self, clock=None, advance_ms=0):
        self.clock = clock
        self.advance_ms = advance_ms
        self.created = []
        self.messages = []

    async def create(self, payload):
        self.created.append(payload)
        if self.clock is not None:
            self.clock[0] += self.advance_ms
        return {"thread_id": f"thread-{len(self.created)}"}

    async def append_message(self, thread_id, payload):
        self.messages.append((thread_id, payload))


@pytest.mark.asyncio
async def test_automation_next_run_is_scheduled_after_long_work_completes(tmp_path, monkeypatch):
    clock = [1_000]
    monkeypatch.setattr("openbrowser.broker.automations.now_ms", lambda: clock[0])
    threads = _RecordingThreads(clock=clock, advance_ms=12_000)
    emitted = []
    store = _automation_store(tmp_path / "automations.json", clock, threads, emitted)
    automation = await store.create({"name": "long", "prompt": "work", "interval_seconds": 5})

    clock[0] = 6_000
    await store._run_due(clock[0])

    saved = store.automations[automation["automation_id"]]
    assert saved["last_run_at_ms"] == 6_000
    assert saved["next_run_at_ms"] == 18_000 + 5_000
    assert store.running == set()
    assert len(threads.created) == 1


@pytest.mark.asyncio
async def test_automation_running_set_prevents_overlap(tmp_path, monkeypatch):
    clock = [10_000]
    monkeypatch.setattr("openbrowser.broker.automations.now_ms", lambda: clock[0])
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingThreads(_RecordingThreads):
        async def create(self, payload):
            self.created.append(payload)
            started.set()
            await release.wait()
            return {"thread_id": "thread-1"}

    threads = BlockingThreads()
    store = _automation_store(tmp_path / "automations.json", clock, threads, [])
    automation = await store.create({"name": "overlap", "prompt": "work", "interval_seconds": 5})
    clock[0] = int(automation["next_run_at_ms"])

    first = asyncio.create_task(store._run_due(clock[0]))
    await started.wait()
    await store._run_due(clock[0])
    assert len(threads.created) == 1

    release.set()
    await first
    assert len(threads.created) == 1
    assert store.running == set()
    assert store.automations[automation["automation_id"]]["next_run_at_ms"] == clock[0] + 5_000


@pytest.mark.asyncio
async def test_automation_restart_runs_past_due_automation_once(tmp_path, monkeypatch):
    clock = [10_000]
    monkeypatch.setattr("openbrowser.broker.automations.now_ms", lambda: clock[0])
    path = tmp_path / "automations.json"
    path.write_text(
        json.dumps(
            [
                {
                    "automation_id": "past-due",
                    "name": "past due",
                    "prompt": "work",
                    "argv": None,
                    "cwd": "",
                    "interval_seconds": 5,
                    "enabled": True,
                    "created_at_ms": 0,
                    "last_run_at_ms": None,
                    "next_run_at_ms": 0,
                }
            ]
        )
    )
    threads = _RecordingThreads()
    store = _automation_store(path, clock, threads, [])

    await store._run_due(clock[0])
    await store._run_due(clock[0])
    assert len(threads.created) == 1
    assert store.automations["past-due"]["next_run_at_ms"] == 15_000

    restarted = _automation_store(path, clock, threads, [])
    await restarted._run_due(clock[0])
    assert len(threads.created) == 1


def test_legacy_journal_at_quota_writes_migration_marker_then_blocks_append(tmp_path):
    path = tmp_path / "events.jsonl"
    legacy = {
        "v": 1,
        "schema": 1,
        "type": "event",
        "event": "legacy.event",
        "seq": 1,
        "ts": 1,
        "payload": {"value": "legacy"},
    }
    path.write_text(canonical(legacy) + "\n")
    store = EventStore(path, max_bytes=1)
    assert store.sequence == 1
    assert store.events[0]["event"] == "legacy.event"
    assert "journal.migration" in path.read_text()
    before = path.read_bytes()
    with pytest.raises(JournalQuotaExceeded):
        store.append("blocked", {})
    assert path.read_bytes() == before


@pytest.mark.asyncio
async def test_automation_run_intent_is_marked_in_doubt_after_restart(tmp_path):
    clock = [1_000]
    threads = _RecordingThreads(clock=clock)
    emitted = []
    store = _automation_store(tmp_path / "automations.json", clock, threads, emitted)
    automation = await store.create({"name": "crash", "prompt": "work", "interval_seconds": 60})
    automation["run_state"] = "running"
    automation["run_id"] = "run-1"
    automation["run_slot_ms"] = 1_000
    automation["next_run_at_ms"] = 61_000
    store._save()

    reloaded = _automation_store(tmp_path / "automations.json", clock, threads, emitted)
    recovered = reloaded.automations[automation["automation_id"]]
    assert recovered["run_state"] == "in_doubt"
    assert recovered["next_run_at_ms"] == 61_000
    assert recovered["run_id"] == "run-1"
