"""Synchronous warm-daemon client for the ``-c`` CLI fast path.

The full daemon client owns daemon startup and uses asyncio. That import cost
is unnecessary when a daemon already listens on the socket. This module keeps
the warm path to the standard library and returns ``None`` when no daemon is
reachable so the caller can fall back to the full client.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import socket
import subprocess
import sys
import time

from openbrowser.daemon import (
    IS_WINDOWS,
    WINDOWS_PORT,
    ensure_socket_parent,
    get_log_path,
    get_pid_path,
    get_socket_path,
)
from openbrowser.daemon.ownership import (
    DaemonOwnerLock,
    owner_lock_path_for_pid_file,
    socket_entry_identity,
)

DEFAULT_CONNECT_TIMEOUT = 1.0
DEFAULT_READ_TIMEOUT = 140.0
DEFAULT_START_TIMEOUT = 20.0


class ThinResponse:
    """Fields the CLI prints from a daemon response."""

    __slots__ = ("error", "error_code", "hint", "output", "state", "success")

    def __init__(
        self,
        *,
        success: bool,
        output: str = "",
        error: str | None = None,
        error_code: str | None = None,
        hint: str | None = None,
        state: str | None = None,
    ) -> None:
        self.success = success
        self.output = output
        self.error = error
        self.error_code = error_code
        self.hint = hint
        self.state = state


def _positive_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    try:
        value = float(raw) if raw else default
    except ValueError:
        return default
    if value <= 0:
        return default
    return max(0.05, value)


def _read_line(sock: socket.socket, timeout: float) -> bytes | None:
    """Read one newline-terminated response, or None when the peer closes."""
    deadline = time.monotonic() + timeout
    buffer = bytearray()
    while not buffer.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        sock.settimeout(remaining)
        chunk = sock.recv(65536)
        if not chunk:
            return None if not buffer else bytes(buffer)
        buffer.extend(chunk)
    return bytes(buffer)


def _send_and_read(sock: socket.socket, code: str, *, reset_before: bool = False) -> ThinResponse:
    """Send one execute request on an already-connected socket and read the reply."""
    read_timeout = _positive_seconds("OPENBROWSER_READ_TIMEOUT", DEFAULT_READ_TIMEOUT)
    request_payload: dict[str, object] = {"id": 1, "action": "execute", "code": code}
    if reset_before:
        request_payload["reset_before"] = True
    request = json.dumps(request_payload).encode() + b"\n"
    try:
        sock.sendall(request)
        raw = _read_line(sock, read_timeout)
    except TimeoutError:
        return ThinResponse(
            success=False,
            error=f"Daemon did not respond within {read_timeout:g}s",
            error_code="daemon_timeout",
            hint="The code may still be running. Run `openbrowser-ai daemon status` before retrying.",
        )
    except (ConnectionResetError, OSError) as error:
        return ThinResponse(
            success=False,
            error=f"Daemon connection lost: {error}",
            error_code="daemon_connection_lost",
            hint="The code may have partially run. Verify the page before retrying.",
        )
    finally:
        sock.close()

    if raw is None:
        return ThinResponse(
            success=False,
            error="Daemon closed the connection without responding",
            error_code="daemon_connection_lost",
            hint="The code may have partially run. Verify the page before retrying.",
        )
    try:
        payload = json.loads(raw.decode())
    except (UnicodeDecodeError, ValueError) as error:
        return ThinResponse(
            success=False,
            error=f"Invalid daemon response: {error}",
            error_code="daemon_invalid_response",
        )
    if not isinstance(payload, dict):
        return ThinResponse(
            success=False,
            error="Daemon returned a non-object response",
            error_code="daemon_invalid_response",
        )
    return ThinResponse(
        success=bool(payload.get("success", False)),
        output=str(payload.get("output") or ""),
        error=payload.get("error"),
        error_code=payload.get("error_code"),
        hint=payload.get("hint"),
        state=payload.get("state"),
    )


def execute_code_sync(code: str, *, reset_before: bool = False) -> ThinResponse | None:
    """Execute code on a warm daemon, or return None when none is reachable.

    A connection failure before the request is sent returns None so the caller
    can use the full client and start a daemon. Once the request is sent, every
    failure is a typed response because the code may have run.
    """
    if IS_WINDOWS:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        address: str | tuple[str, int] = ("127.0.0.1", WINDOWS_PORT)
    else:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        address = str(get_socket_path())

    sock.settimeout(_positive_seconds("OPENBROWSER_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT))
    try:
        sock.connect(address)
    except (ConnectionRefusedError, FileNotFoundError, TimeoutError, OSError):
        sock.close()
        return None

    return _send_and_read(sock, code, reset_before=reset_before)


_DEFAULT_EXECUTE_CODE_SYNC = execute_code_sync


def start_and_execute_sync(code: str, *, reset_before: bool = False) -> ThinResponse | None:
    """Start a fresh POSIX daemon synchronously without importing asyncio or psutil.

    Only runs on a clean cold start (no existing socket or PID file, uncontended
    start and ownership locks). Any stale file, lock contention, or early daemon
    exit returns ``None`` before sending so the full async ``DaemonClient`` owns
    diagnostics, recovery, and error reporting.
    """
    if IS_WINDOWS:
        return None

    socket_path = get_socket_path()
    pid_path = get_pid_path()
    if socket_entry_identity(socket_path) is not None or pid_path.exists():
        return None

    import fcntl

    ensure_socket_parent(socket_path)
    lock_path = socket_path.parent / f"{socket_path.stem}.start.lock"
    connected: socket.socket | None = None
    with open(lock_path, "a+b") as lock_handle:
        locked = False
        try:
            try:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as error:
                if error.errno in (errno.EACCES, errno.EAGAIN):
                    return None
                raise

            # Re-check under the start lock before touching ownership or spawning.
            if socket_entry_identity(socket_path) is not None or pid_path.exists():
                return None

            owner_lock = DaemonOwnerLock(owner_lock_path_for_pid_file(pid_path))
            if not owner_lock.acquire():
                return None
            owner_lock.release()

            log_file = get_log_path()
            ensure_socket_parent(socket_path)
            spawn_env = dict(os.environ)
            spawn_env["OPENBROWSER_DAEMON_PREWARM"] = "1"
            with open(os.open(str(log_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as log_handle:
                process = subprocess.Popen(
                    [sys.executable, "-m", "openbrowser.daemon.server"],
                    stdout=subprocess.DEVNULL,
                    stderr=log_handle,
                    start_new_session=True,
                    env=spawn_env,
                )

            started = time.monotonic()
            deadline = started + _positive_seconds("OPENBROWSER_DAEMON_START_TIMEOUT", DEFAULT_START_TIMEOUT)
            connect_timeout = _positive_seconds("OPENBROWSER_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT)
            address = str(socket_path)

            while time.monotonic() < deadline:
                if process.poll() is not None:
                    return None
                if socket_path.exists():
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.settimeout(min(connect_timeout, max(0.05, deadline - time.monotonic())))
                    try:
                        sock.connect(address)
                        connected = sock
                        break
                    except (ConnectionRefusedError, FileNotFoundError, TimeoutError, OSError):
                        sock.close()
                time.sleep(0.002 if (time.monotonic() - started) < 0.5 else 0.015)

            if connected is None:
                return None
        finally:
            if locked:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    return _send_and_read(connected, code, reset_before=reset_before)
