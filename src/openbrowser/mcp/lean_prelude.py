"""Answer the lean MCP handshake before importing asyncio.

The lean stdio transport answers ``server/discover`` and ``tools/list`` on
every client start, and importing ``asyncio`` costs about 46 ms on Python
3.12. This prelude serves the whole pure JSON-RPC surface (discovery,
initialization, ping, the tool catalog, the empty list methods, notifications,
and protocol errors) without the event loop. The first ``tools/call`` request
hands the connection, its era, and the unread input to the asyncio server in
``openbrowser.mcp.lean_server``.
"""

from __future__ import annotations

import json
import os
import signal
import time

from .lean_core import LeanProtocolState, _distribution_version
from .protocol import ProtocolRpcError

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any

_ERROR_PARSE = -32700
_ERROR_INVALID_REQUEST = -32600
_ERROR_METHOD_NOT_FOUND = -32601
_ERROR_INVALID_PARAMS = -32602
_ERROR_INTERNAL = -32603


class _PreludeStop(Exception):
    """Raised by a termination signal while answering the handshake."""


def _write_message(write_fd: int, message: dict[str, Any]) -> bool:
    payload = (json.dumps(message, separators=(",", ":")) + "\n").encode("ascii")
    view = memoryview(payload)
    try:
        while view:
            written = os.write(write_fd, view)
            view = view[written:]
    except BrokenPipeError:
        return False
    return True


def _write_error(write_fd: int, request_id: Any, code: int, message: str) -> bool:
    return _write_message(
        write_fd,
        {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}},
    )


def _error_response(request_id: Any, error: BaseException) -> dict[str, Any]:
    """Map an exception the way the asyncio ``_handle_message`` does."""
    if isinstance(error, ProtocolRpcError):
        code, message = error.code, str(error)
    elif isinstance(error, LookupError):
        code, message = _ERROR_METHOD_NOT_FOUND, str(error)
    elif isinstance(error, ValueError):
        code, message = _ERROR_INVALID_PARAMS, str(error)
    else:
        code, message = _ERROR_INTERNAL, "Internal error"
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _answer_pure_request(
    state: LeanProtocolState,
    request_id: Any,
    method: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    try:
        result = state._handle_pure_request(method, params)
    except Exception as error:
        return _error_response(request_id, error)
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _serve_prelude(state: LeanProtocolState, reader: Any, write_fd: int) -> bytes | None:
    """Answer pure messages until EOF or a ``tools/call`` request.

    Returns the raw ``tools/call`` line for the asyncio server to process
    first, or None when the session ended (EOF or a closed output pipe).
    """
    while True:
        line = reader.readline()
        if not line:
            return None
        try:
            message = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not _write_error(write_fd, None, _ERROR_PARSE, "Parse error"):
                return None
            continue
        if not isinstance(message, dict):
            if not _write_error(write_fd, None, _ERROR_INVALID_REQUEST, "Invalid Request"):
                return None
            continue
        if message.get("jsonrpc") != "2.0":
            if not _write_error(write_fd, message.get("id"), _ERROR_INVALID_REQUEST, "Invalid Request"):
                return None
            continue
        request_id = message.get("id")
        method = message.get("method")
        params = message.get("params")
        if not isinstance(method, str):
            if request_id is not None and not _write_error(
                write_fd, request_id, _ERROR_INVALID_REQUEST, "Invalid Request"
            ):
                return None
            continue
        if request_id is None:
            # Notifications, ``notifications/cancelled`` included, have no
            # in-flight prelude task to cancel.
            continue
        if not isinstance(params, dict):
            params = {}
        if method == "tools/call":
            return line
        if not _write_message(write_fd, _answer_pure_request(state, request_id, method, params)):
            return None


def _install_stop_signals() -> list[tuple[int, Any]]:
    def _raise(_signum: int, _frame: Any) -> None:
        raise _PreludeStop()

    installed: list[tuple[int, Any]] = []
    for name in ("SIGTERM", "SIGHUP", "SIGINT"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            previous = signal.signal(signum, _raise)
        except (ValueError, OSError):
            continue
        if previous is not None:
            installed.append((signum, previous))
    return installed


def _restore_signals(installed: list[tuple[int, Any]]) -> None:
    for signum, previous in installed:
        try:
            signal.signal(signum, previous)
        except (ValueError, OSError):
            continue


def run_lean_stdio() -> None:
    """Serve the lean stdio transport, answering the handshake before asyncio loads."""
    started_at = time.time()
    state = LeanProtocolState(_distribution_version(), started_at=started_at)
    reader = os.fdopen(os.dup(0), "rb")
    installed = _install_stop_signals()
    pending: bytes | None
    try:
        pending = _serve_prelude(state, reader, 1)
    except _PreludeStop:
        pending = None
    finally:
        _restore_signals(installed)
    if pending is None:
        reader.close()
        return
    import asyncio
    import logging

    from .lean_server import serve_stdio

    logging.disable(logging.CRITICAL)
    asyncio.run(serve_stdio(state=state, reader=reader, pending=pending))
