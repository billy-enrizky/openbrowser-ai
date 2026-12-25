import pytest
from broker_test_utils import connect, pair, rpc, start_broker, stop_broker

from openbrowser.broker.store import EventStore
from openbrowser.broker.threads import MAX_MESSAGE_CONTENT_CHARS, ThreadStore


@pytest.mark.asyncio
async def test_thread_projection_messages_and_search(tmp_path):
    server, task, port, secret = await start_broker(tmp_path)
    try:
        ws = await connect(port)
        await pair(ws, secret)
        created = await rpc(
            ws,
            "thread.create",
            {"title": "Investigate checkout", "project": "shop", "branch": "fix/checkout", "model_id": "gpt-5-mini"},
        )
        thread = created["payload"]
        await rpc(
            ws,
            "thread.message",
            {"thread_id": thread["thread_id"], "role": "user", "content": "The Safari pay button fails"},
        )
        await rpc(
            ws, "thread.update", {"thread_id": thread["thread_id"], "patch": {"pinned": True, "status": "working"}}
        )
        listed = await rpc(ws, "thread.list")
        assert listed["payload"]["threads"][0]["thread_id"] == thread["thread_id"]
        assert listed["payload"]["threads"][0]["pinned"] is True
        found = await rpc(ws, "thread.search", {"query": "Safari"})
        assert found["payload"]["threads"][0]["thread_id"] == thread["thread_id"]
        detail = await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]})
        assert detail["payload"]["messages"][0]["content"] == "The Safari pay button fails"
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_message_content_limit_accepts_attachment_boundary_and_rejects_larger(tmp_path):
    events = EventStore(tmp_path / "events.jsonl")
    store = ThreadStore(events)
    thread = await store.create({"title": "attachment limits"})
    thread_id = thread["thread_id"]

    at_limit = "x" * MAX_MESSAGE_CONTENT_CHARS
    message = await store.append_message(thread_id, {"role": "user", "content": at_limit})
    assert len(message["content"]) == MAX_MESSAGE_CONTENT_CHARS

    with pytest.raises(ValueError, match="exceeds"):
        await store.append_message(thread_id, {"role": "user", "content": "x" * (MAX_MESSAGE_CONTENT_CHARS + 1)})

    assert len(store.messages[thread_id]) == 1
    reloaded = ThreadStore(EventStore(tmp_path / "events.jsonl"))
    assert len(reloaded.messages[thread_id][0]["content"]) == MAX_MESSAGE_CONTENT_CHARS


@pytest.mark.asyncio
async def test_thread_control_characters_stay_within_serialized_budgets(tmp_path):
    from openbrowser.broker.protocol import canonical
    from openbrowser.broker.threads import MAX_MESSAGE_JSON_BYTES, MAX_THREAD_FIELD_CHARS

    events = EventStore(tmp_path / "events.jsonl")
    store = ThreadStore(events)
    thread = await store.create({"title": "Control chars", "project": "\x01" * 5000})
    assert len(thread["project"]) == MAX_THREAD_FIELD_CHARS

    with pytest.raises(ValueError, match="serialized JSON budget"):
        await store.append_message(thread["thread_id"], {"role": "user", "content": "\x01" * 131072})

    accepted = await store.append_message(
        thread["thread_id"], {"role": "user", "content": "\x01" * (MAX_MESSAGE_JSON_BYTES // 6 - 128)}
    )
    assert len(canonical(accepted).encode("utf-8")) <= MAX_MESSAGE_JSON_BYTES
    detail = store.get(thread["thread_id"])
    assert detail["messages"][0]["content"] == accepted["content"]
    assert len(canonical(detail).encode("utf-8")) <= 1024 * 1024


@pytest.mark.asyncio
async def test_thread_get_paginates_large_message_history(tmp_path):
    from openbrowser.broker.protocol import canonical

    events = EventStore(tmp_path / "events.jsonl")
    store = ThreadStore(events)
    thread = await store.create({"title": "paged"})
    for index in range(12):
        await store.append_message(thread["thread_id"], {"content": f"{index}-" + "x" * 100_000})
    first = store.get(thread["thread_id"], message_limit=100)
    assert first["has_more"] is True
    assert len(first["messages"]) < 12
    assert len(canonical(first).encode("utf-8")) <= 1024 * 1024
    older = store.get(thread["thread_id"], message_limit=100, before_ts=first["next_before_ts"])
    assert older["messages"]
    assert older["messages"][0]["ts"] < first["messages"][0]["ts"]
