"""Asyncio MCP stdio server for the lean JSON-RPC transport.

``lean_core`` holds the transport-neutral protocol state and every pure request
method; ``lean_prelude`` answers the whole handshake before this module is
imported. ``LeanStdioServer`` adds the event loop: ``tools/call`` dispatch, the
application runtime, concurrent request tasks, cancellation, and shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import threading
from typing import Any

from .lean_core import CACHE_TTL_MS, LeanProtocolState, _distribution_version
from .protocol import ProtocolRpcError
from .stateless import STATELESS_TOOL_NAMES, execute_stateless_tool

_CANCELLED = object()
_CONNECTION_CLOSED = -32000

# Kept importable for callers that pinned the old module constant.
_CACHE_TTL_MS = CACHE_TTL_MS


def _request_key(request_id: Any) -> tuple[type[Any], Any]:
    """Keep numeric and string request IDs distinct in the task table."""
    return (type(request_id), request_id)


class LeanStdioServer(LeanProtocolState):
    """One JSON-RPC stdio loop backed by the transport-neutral application."""

    def __init__(
        self,
        *,
        state: LeanProtocolState | None = None,
        reader: Any = None,
        pending: bytes = b"",
    ) -> None:
        if state is None:
            super().__init__(_distribution_version())
        else:
            super().__init__(state._server_version, started_at=state._start_time)
            self._era = state._era
            self._protocol_version = state._protocol_version
        self._pending = pending
        sys.stdout.flush()
        sys.stderr.flush()
        if reader is None:
            self._read_fd = os.dup(0)
            self._reader = os.fdopen(self._read_fd, "rb")
        else:
            self._reader = reader
            self._read_fd = reader.fileno()
        self._write_fd = os.dup(1)
        null_fd = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(null_fd, 0)
            os.dup2(2, 1)
        finally:
            os.close(null_fd)
        self._app: Any = None
        self._app_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._tasks: dict[tuple[type[Any], Any], asyncio.Task[None]] = {}
        self._request_ids: dict[tuple[type[Any], Any], Any] = {}
        self._answered: set[tuple[type[Any], Any]] = set()
        self._read_task: asyncio.Task[bytes] | None = None
        self._line_queue: asyncio.Queue[bytes | None] | None = None
        self._stop_requested = False

    async def _ensure_app(self) -> Any:
        if self._app is not None:
            return self._app
        async with self._app_lock:
            if self._app is None:
                from openbrowser.browser.lifecycle import LifecyclePhase
                from openbrowser.mcp.server import OpenBrowserServer

                app = OpenBrowserServer(install_sdk=False)
                app._start_time = self._start_time
                app._lifecycle.transition(LifecyclePhase.STARTING, reason="lean MCP ready")
                app._lifecycle.transition(LifecyclePhase.READY, reason="lean MCP ready")
                await app._start_cleanup_task()
                self._app = app
        return self._app

    def _write_all(self, payload: bytes) -> None:
        view = memoryview(payload)
        try:
            while view:
                written = os.write(self._write_fd, view)
                view = view[written:]
        except BrokenPipeError:
            return

    async def _write(self, message: dict[str, Any]) -> None:
        payload = (json.dumps(message, separators=(",", ":")) + "\n").encode("ascii")
        async with self._write_lock:
            await asyncio.to_thread(self._write_all, payload)

    def _mark_answered(self, request_id: Any) -> None:
        if request_id is not None:
            self._answered.add(_request_key(request_id))

    async def _write_result(self, request_id: Any, result: Any) -> None:
        self._mark_answered(request_id)
        await self._write({"jsonrpc": "2.0", "id": request_id, "result": result})

    async def _write_error(self, request_id: Any, code: int, message: str) -> None:
        self._mark_answered(request_id)
        await self._write({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}})

    async def _call_tool(self, params: dict[str, Any], *, modern: bool) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str):
            raise ValueError("Tool name must be a string")
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")
        if name in STATELESS_TOOL_NAMES:
            canonical_name = "web_search" if name == "search_web" else name
            allowed = {tool["name"] for tool in self._catalog_result(modern=modern)["tools"]}
            if canonical_name not in allowed:
                raise ProtocolRpcError(-32602, f"Unknown tool: {name}")
            try:
                text, is_error = await execute_stateless_tool(name, arguments)
            except ValueError as error:
                return {
                    "content": [{"type": "text", "text": f"Error: {error}"}],
                    "isError": True,
                    **self._metadata(modern=modern),
                }
            return {
                "content": [{"type": "text", "text": text}],
                "isError": is_error,
                **self._metadata(modern=modern),
            }
        app = await self._ensure_app()
        outcome = await app.dispatch_tool(name, arguments, self._protocol_version)
        result: dict[str, Any] = {
            "content": list(outcome.content),
            "isError": outcome.is_error,
            **self._metadata(modern=modern),
        }
        if outcome.structured_content is not None:
            result["structuredContent"] = outcome.structured_content
        return result

    async def _handle_request(self, request_id: Any, method: str, params: dict[str, Any]) -> dict[str, Any] | object:
        if method != "tools/call":
            return self._handle_pure_request(method, params)
        modern = self._request_era(params)
        try:
            return await self._call_tool(params, modern=modern)
        except asyncio.CancelledError:
            return _CANCELLED

    async def _handle_message(self, message: dict[str, Any]) -> None:
        if message.get("jsonrpc") != "2.0":
            await self._write_error(message.get("id"), -32600, "Invalid Request")
            return
        request_id = message.get("id")
        method = message.get("method")
        params = message.get("params")
        if not isinstance(method, str):
            if request_id is not None:
                await self._write_error(request_id, -32600, "Invalid Request")
            return
        if request_id is None:
            if method == "notifications/cancelled" and isinstance(params, dict):
                target = params.get("requestId")
                task = self._tasks.get(_request_key(target))
                if task is not None:
                    task.cancel()
            return
        if not isinstance(params, dict):
            params = {}
        try:
            result = await self._handle_request(request_id, method, params)
        except LookupError as error:
            await self._write_error(request_id, -32601, str(error))
            return
        except ValueError as error:
            await self._write_error(request_id, -32602, str(error))
            return
        except asyncio.CancelledError:
            return
        except ProtocolRpcError as error:
            await self._write_error(request_id, error.code, str(error))
            return
        except Exception:
            await self._write_error(request_id, -32603, "Internal error")
            return
        if result is not _CANCELLED:
            await self._write_result(request_id, result)

    async def _read_line(self) -> bytes:
        queue = self._line_queue
        if queue is None:
            return b""
        line = await queue.get()
        return line or b""

    def _start_reader_thread(self) -> None:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._line_queue = queue
        pending = self._pending
        self._pending = b""

        def _reader_loop() -> None:
            if pending:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, pending)
                except RuntimeError:
                    return
            while True:
                try:
                    line = self._reader.readline()
                except Exception:
                    line = b""
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, line or None)
                except RuntimeError:
                    break
                if not line:
                    break

        threading.Thread(target=_reader_loop, name="openbrowser-mcp-stdin", daemon=True).start()

    def _discard_task(self, key: tuple[type[Any], Any], task: asyncio.Task[None]) -> None:
        if self._tasks.get(key) is task:
            self._tasks.pop(key, None)
            self._request_ids.pop(key, None)
            self._answered.discard(key)

    def request_stop(self) -> None:
        """Request the same shutdown path as stdin EOF from a signal handler."""
        self._stop_requested = True
        task = self._read_task
        if task is not None and not task.done():
            task.cancel()

    async def serve(self) -> None:
        self._start_reader_thread()
        try:
            while not self._stop_requested:
                read_task = asyncio.create_task(self._read_line())
                self._read_task = read_task
                try:
                    raw = await read_task
                except asyncio.CancelledError:
                    break
                finally:
                    self._read_task = None
                if not raw:
                    break
                try:
                    message = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    await self._write_error(None, -32700, "Parse error")
                    continue
                if not isinstance(message, dict):
                    await self._write_error(None, -32600, "Invalid Request")
                    continue
                if message.get("method") == "initialize":
                    await self._handle_message(message)
                    continue
                request_id = message.get("id")
                if request_id is None:
                    await self._handle_message(message)
                    continue
                task = asyncio.create_task(self._handle_message(message))
                key = _request_key(request_id)
                self._tasks[key] = task
                self._request_ids[key] = request_id
                task.add_done_callback(lambda finished, task_key=key: self._discard_task(task_key, finished))
        finally:
            pending = [
                (self._request_ids[key], task, key in self._answered)
                for key, task in list(self._tasks.items())
                if not task.done() and self._request_ids.get(key) is not None
            ]
            for _request_id, task, answered in pending:
                if not answered:
                    task.cancel()
            if pending:
                await asyncio.wait([task for _request_id, task, _answered in pending], timeout=2)
                for request_id, _task, answered in pending:
                    if not answered:
                        await self._write_error(request_id, _CONNECTION_CLOSED, "Connection closed")
            shutdown_error: BaseException | None = None
            if self._app is not None:
                try:
                    from openbrowser.browser.lifecycle import LifecyclePhase

                    self._app._lifecycle.transition(LifecyclePhase.STOPPING, reason="lean MCP stopping")
                    await self._app._shutdown()
                except Exception as error:
                    shutdown_error = error
                    with contextlib.suppress(Exception):
                        from openbrowser.browser.lifecycle import LifecyclePhase

                        self._app._lifecycle.fail(error, reason="lean MCP shutdown failed")
                else:
                    with contextlib.suppress(Exception):
                        from openbrowser.browser.lifecycle import LifecyclePhase

                        self._app._lifecycle.transition(
                            LifecyclePhase.STOPPED,
                            reason="lean MCP stopped",
                            increment_generation=True,
                        )
            with contextlib.suppress(OSError):
                os.close(self._write_fd)
            if shutdown_error is not None:
                raise shutdown_error


async def serve_stdio(
    *,
    state: LeanProtocolState | None = None,
    reader: Any = None,
    pending: bytes = b"",
) -> None:
    """Serve one lean stdio connection until EOF or a termination signal."""
    import logging

    from .signal_shutdown import install_signal_shutdown, remove_signal_shutdown

    logging.disable(logging.CRITICAL)
    server = LeanStdioServer(state=state, reader=reader, pending=pending)
    installed = install_signal_shutdown(lambda _signum: server.request_stop())
    try:
        await server.serve()
    finally:
        remove_signal_shutdown(installed)


async def main() -> None:
    """Run the lean transport until stdin reaches EOF or a termination signal."""
    await serve_stdio()


if __name__ == "__main__":
    from .lean_prelude import run_lean_stdio

    run_lean_stdio()
