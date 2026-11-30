"""CDP callback dispatch must not wait on replies owned by its reader loop."""

from __future__ import annotations

import asyncio
import json

import pytest

from openbrowser.browser.fast_cdp import FastCDPClient, FastEventRegistry


class QueueSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.incoming.put_nowait(json.dumps({"method": "Test.trigger", "params": {}}))

    async def recv(self):
        return await self.incoming.get()

    async def send(self, raw):
        request = json.loads(raw)
        self.incoming.put_nowait(json.dumps({"id": request["id"], "result": {"ok": True}}))

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_sync_callback_can_issue_cdp_command_without_blocking_reader():
    client = FastCDPClient("ws://127.0.0.1:1/not-connected")
    client.ws = QueueSocket()
    completed = asyncio.Event()
    callback_tasks = []

    async def issue_command():
        result = await client.send.Runtime.evaluate(params={"expression": "1"})
        assert result == {"ok": True}
        completed.set()

    def callback(params, session_id):
        task = asyncio.create_task(issue_command())
        callback_tasks.append(task)
        return task

    client.register.Test.trigger(callback)
    client._message_handler_task = asyncio.create_task(client._handle_messages())
    try:
        await asyncio.wait_for(completed.wait(), timeout=1)
        assert client.pending_requests == {}
    finally:
        await client.stop()
        for task in callback_tasks:
            task.cancel()
        await asyncio.gather(*callback_tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_replaced_async_callback_is_detected_at_dispatch():
    registry = FastEventRegistry()
    seen = []
    registry.register("Test.event", lambda params, session_id: None)

    async def replacement(params, session_id):
        seen.append((params, session_id))

    registry._handlers["Test.event"] = replacement
    assert await registry.handle_event("Test.event", {"value": 1}, "session") is True
    assert seen == [({"value": 1}, "session")]


@pytest.mark.asyncio
async def test_replaced_sync_callback_returning_task_is_not_awaited():
    registry = FastEventRegistry()
    release = asyncio.Event()
    callback_tasks = []

    async def initial(params, session_id):
        return None

    registry.register("Test.event", initial)

    def replacement(params, session_id):
        task = asyncio.create_task(release.wait())
        callback_tasks.append(task)
        return task

    registry._handlers["Test.event"] = replacement
    try:
        assert await asyncio.wait_for(registry.handle_event("Test.event", {}, None), timeout=1) is True
        assert len(callback_tasks) == 1
        assert not callback_tasks[0].done()
    finally:
        release.set()
        await asyncio.gather(*callback_tasks, return_exceptions=True)
