"""A disconnected execute client cancels the daemon request and frees the lock."""

import asyncio
import json

from openbrowser.daemon.server import DaemonServer


class _Writer:
    def __init__(self) -> None:
        self.data = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.data.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None


def _request(action: str = "execute") -> bytes:
    return json.dumps({"action": action, "id": 1, "code": "x"}).encode() + b"\n"


def test_execute_client_disconnect_cancels_request_and_releases_lock():
    async def run() -> None:
        server = DaemonServer(idle_timeout=60, exec_timeout=30, defer_config_load=True)
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow_request(data):
            async with server._exec_lock:
                started.set()
                try:
                    await asyncio.sleep(60)
                finally:
                    cancelled.set()
            return {"id": 1, "success": True, "output": "should not be sent"}

        server._handle_request = slow_request
        reader = asyncio.StreamReader()
        reader.feed_data(_request())
        writer = _Writer()
        task = asyncio.create_task(server._handle_client(reader, writer))
        await asyncio.wait_for(started.wait(), timeout=2)
        reader.feed_eof()
        await asyncio.wait_for(task, timeout=2)
        assert cancelled.is_set()
        assert not writer.data
        assert not server._exec_lock.locked()
        assert server._cancelled_requests == 1

    asyncio.run(run())


def test_connected_execute_still_returns_response():
    async def run() -> None:
        server = DaemonServer(idle_timeout=60, exec_timeout=30, defer_config_load=True)

        async def fast_request(data):
            return {"id": 1, "success": True, "output": "ok"}

        server._handle_request = fast_request
        reader = asyncio.StreamReader()
        reader.feed_data(_request())
        writer = _Writer()
        await asyncio.wait_for(server._handle_client(reader, writer), timeout=2)
        assert json.loads(bytes(writer.data))["output"] == "ok"
        assert server._cancelled_requests == 0

    asyncio.run(run())


def test_lifecycle_request_is_not_cancelled_by_disconnect():
    async def run() -> None:
        server = DaemonServer(idle_timeout=60, exec_timeout=30, defer_config_load=True)

        async def reset_request(data):
            await asyncio.sleep(0.05)
            return {"id": 1, "success": True, "output": "reset"}

        server._handle_request = reset_request
        reader = asyncio.StreamReader()
        reader.feed_data(_request("reset"))
        reader.feed_eof()
        writer = _Writer()
        await asyncio.wait_for(server._handle_client(reader, writer), timeout=2)
        assert json.loads(bytes(writer.data))["output"] == "reset"
        assert server._cancelled_requests == 0

    asyncio.run(run())
