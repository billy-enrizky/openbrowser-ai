import pytest

from openbrowser.broker.automations import AutomationStore
from openbrowser.broker.store import EventStore
from openbrowser.broker.threads import ThreadStore


async def failing_emit(event_type, payload):
    raise RuntimeError("audit unavailable")


@pytest.mark.asyncio
async def test_thread_mutations_do_not_survive_emit_failure(tmp_path):
    events = EventStore(tmp_path / "events.jsonl")
    store = ThreadStore(events, emit=failing_emit)
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await store.create({"title": "phantom"})
    assert store.list() == []

    async def ok_emit(event_type, payload):
        return await events.append_async(event_type, payload)

    store.emit = ok_emit
    thread = await store.create({"title": "durable"})
    store.emit = failing_emit
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await store.update(thread["thread_id"], {"title": "phantom update"})
    assert store.get(thread["thread_id"])["title"] == "durable"
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await store.append_message(thread["thread_id"], {"content": "phantom message"})
    assert store.get(thread["thread_id"])["messages"] == []


@pytest.mark.asyncio
async def test_automation_mutations_roll_back_when_emit_fails(tmp_path):
    path = tmp_path / "automations.json"
    events = EventStore(tmp_path / "events.jsonl")
    store = AutomationStore(path, failing_emit, thread_store=None, terminal_manager=None)
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await store.create({"name": "phantom", "interval_seconds": 60})
    assert store.list() == []
    assert not path.exists() or "phantom" not in path.read_text()

    async def ok_emit(event_type, payload):
        return await events.append_async(event_type, payload)

    store.emit = ok_emit
    automation = await store.create({"name": "durable", "interval_seconds": 60})
    before = path.read_text()
    store.emit = failing_emit
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await store.update(automation["automation_id"], {"name": "phantom update"})
    assert store.list()[0]["name"] == "durable"
    assert path.read_text() == before
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await store.delete(automation["automation_id"])
    assert store.list()[0]["name"] == "durable"
    assert path.read_text() == before


@pytest.mark.asyncio
async def test_thread_message_rejects_oversized_utf8_before_projection(tmp_path):
    events = EventStore(tmp_path / "events.jsonl")

    async def ok_emit(event_type, payload):
        return await events.append_async(event_type, payload)

    store = ThreadStore(events, emit=ok_emit)
    thread = await store.create({"title": "bytes"})
    with pytest.raises(ValueError, match="UTF-8 byte limit"):
        await store.append_message(thread["thread_id"], {"content": "😀" * 70000})
    assert store.get(thread["thread_id"])["messages"] == []


def test_event_append_rejects_oversized_broadcast_before_write(tmp_path):
    events = EventStore(tmp_path / "events.jsonl")
    with pytest.raises(ValueError, match="replay page budget"):
        events.append("test.large", {"blob": "x" * 1_100_000})
    assert events.sequence == 0
    assert events.byte_size == 0


def test_event_size_limit_keeps_replay_available(tmp_path):
    from openbrowser.broker.protocol import MAX_EVENT_BYTES

    events = EventStore(tmp_path / "events.jsonl")
    with pytest.raises(ValueError, match="replay page budget"):
        events.append("test.large", {"blob": "x" * MAX_EVENT_BYTES})
    assert events.sequence == 0
    events.append("test.small", {"blob": "ok"})
    batch, next_since, has_more = events.page_encoded(0, 10, 1024 * 1024)
    assert len(batch) == 1
    assert next_since == 1
    assert has_more is False
