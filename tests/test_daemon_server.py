"""Tests for daemon server helpers and request handling."""

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openbrowser.daemon.server import (
    DaemonServer,
    _cleanup_pid,
    _read_pid,
    _write_pid,
)

logger = logging.getLogger(__name__)


class TestDaemonServerHelpers:
    """Tests for daemon/server.py helper functions."""

    def test_read_pid_missing_file(self, tmp_path):
        """_read_pid returns None when PID file does not exist."""
        with patch("openbrowser.daemon.server.get_pid_path", return_value=tmp_path / "nope.pid"):
            assert _read_pid() is None

    def test_read_pid_stale_process(self, tmp_path):
        """_read_pid returns None and cleans up when process is dead."""
        pid_file = tmp_path / "daemon.pid"
        # Use a PID that almost certainly does not exist
        pid_file.write_text("999999999")
        with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_file):
            result = _read_pid()
            assert result is None
            # File should be cleaned up
            assert not pid_file.exists()

    def test_read_pid_invalid_content(self, tmp_path):
        """_read_pid handles non-integer PID file gracefully."""
        import time

        pid_file = tmp_path / "daemon.pid"
        pid_file.write_text("not_a_number")
        old = time.time() - 5
        os.utime(pid_file, (old, old))
        with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_file):
            result = _read_pid()
            assert result is None

    def test_read_pid_alive_process(self, tmp_path):
        """_read_pid returns PID when process is alive and socket is connectable."""
        import socket as _socket
        import tempfile
        pid_file = tmp_path / "daemon.pid"
        current_pid = os.getpid()
        pid_file.write_text(str(current_pid))
        # Use /tmp directly: macOS CI tmp_path can exceed the 104-char AF_UNIX limit
        sock_path = Path(tempfile.mktemp(suffix='.sock', dir='/tmp'))
        server_sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        server_sock.bind(str(sock_path))
        server_sock.listen(1)
        try:
            with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_file), \
                 patch("openbrowser.daemon.server.get_socket_path", return_value=sock_path):
                result = _read_pid()
                assert result == current_pid
        finally:
            server_sock.close()
            sock_path.unlink(missing_ok=True)

    def test_write_pid(self, tmp_path):
        """_write_pid creates PID file with correct content and permissions."""
        pid_file = tmp_path / "subdir" / "daemon.pid"
        with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_file):
            _write_pid()
            assert pid_file.exists()
            assert pid_file.read_text() == str(os.getpid())
            # Check permission bits (owner read/write only)
            mode = pid_file.stat().st_mode & 0o777
            assert mode == 0o600

    def test_cleanup_pid(self, tmp_path):
        """_cleanup_pid removes the PID file and the socket file this daemon bound."""
        import shutil
        import socket
        import tempfile

        short_dir = Path(tempfile.mkdtemp(prefix="ob_clean_", dir="/tmp"))
        pid_file = tmp_path / "daemon.pid"
        sock_file = short_dir / "daemon.sock"
        pid_file.write_text("12345")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(sock_file))
        try:
            from openbrowser.daemon.server import _socket_path_identity

            identity = _socket_path_identity(sock_file)
            with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_file), \
                 patch("openbrowser.daemon.server.get_socket_path", return_value=sock_file):
                _cleanup_pid(socket_identity=identity)
                assert not pid_file.exists()
                assert not sock_file.exists()
        finally:
            listener.close()
            sock_file.unlink(missing_ok=True)
            shutil.rmtree(short_dir, ignore_errors=True)

    def test_cleanup_pid_preserves_a_non_socket_path(self, tmp_path):
        """A regular file at the socket path is not this daemon's socket."""
        pid_file = tmp_path / "daemon.pid"
        sock_file = tmp_path / "daemon.sock"
        pid_file.write_text("12345")
        sock_file.write_text("not a socket")

        with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_file), \
             patch("openbrowser.daemon.server.get_socket_path", return_value=sock_file):
            _cleanup_pid()

        assert not pid_file.exists()
        assert sock_file.read_text() == "not a socket"

    def test_cleanup_pid_without_identity_preserves_the_socket(self, tmp_path):
        """Removal needs the identity captured at bind time, not a mode check."""
        import shutil
        import socket
        import tempfile

        short_dir = Path(tempfile.mkdtemp(prefix="ob_noident_", dir="/tmp"))
        pid_file = tmp_path / "daemon.pid"
        sock_file = short_dir / "daemon.sock"
        pid_file.write_text("12345")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(sock_file))
        try:
            with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_file), \
                 patch("openbrowser.daemon.server.get_socket_path", return_value=sock_file):
                _cleanup_pid()

            assert not pid_file.exists()
            assert sock_file.exists()
        finally:
            listener.close()
            sock_file.unlink(missing_ok=True)
            shutil.rmtree(short_dir, ignore_errors=True)

    def test_cleanup_pid_missing_files(self, tmp_path):
        """_cleanup_pid does not raise when files already gone."""
        with patch("openbrowser.daemon.server.get_pid_path", return_value=tmp_path / "nope.pid"), \
             patch("openbrowser.daemon.server.get_socket_path", return_value=tmp_path / "nope.sock"):
            _cleanup_pid()  # Should not raise


class TestDaemonServerHandleRequest:
    """Tests for DaemonServer._handle_request for various actions."""

    @pytest.fixture
    def daemon_server(self):
        server = DaemonServer(idle_timeout=60, exec_timeout=30)
        return server

    @pytest.mark.asyncio
    async def test_handle_status(self, daemon_server):
        """Status action returns success with PID and init state."""
        result = await daemon_server._handle_request({"action": "status", "id": 5})
        assert result["success"] is True
        assert result["id"] == 5
        output = json.loads(result["output"])
        assert "pid" in output
        assert output["initialized"] is False

    @pytest.mark.asyncio
    async def test_handle_stop(self, daemon_server):
        """Stop action sets _running to False and signals stop event."""
        daemon_server._running = True
        result = await daemon_server._handle_request({"action": "stop", "id": 2})
        assert result["success"] is True
        assert "stopping" in result["output"].lower()
        assert daemon_server._running is False
        assert daemon_server._stop_event.is_set()

    @pytest.mark.asyncio
    async def test_handle_reset_no_session(self, daemon_server):
        """Reset action clears executor and session when no active session."""
        daemon_server._executor = MagicMock()
        daemon_server._session = None
        result = await daemon_server._handle_request({"action": "reset", "id": 3})
        assert result["success"] is True
        assert "reset" in result["output"].lower()
        assert daemon_server._executor is None
        assert daemon_server._session is None

    @pytest.mark.asyncio
    async def test_handle_reset_with_session(self, daemon_server):
        """Reset action kills the session, then clears state."""
        mock_session = AsyncMock()
        daemon_server._session = mock_session
        daemon_server._executor = MagicMock()
        result = await daemon_server._handle_request({"action": "reset", "id": 4})
        assert result["success"] is True
        mock_session.kill.assert_awaited_once()
        assert daemon_server._executor is None
        assert daemon_server._session is None

    @pytest.mark.asyncio
    async def test_handle_reset_session_kill_error(self, daemon_server):
        """Reset reports a failure and keeps ownership if session.kill() raises."""
        mock_session = AsyncMock()
        mock_session.kill.side_effect = RuntimeError("boom")
        daemon_server._session = mock_session
        daemon_server._executor = MagicMock()
        result = await daemon_server._handle_request({"action": "reset", "id": 6})
        assert result["success"] is False
        assert result["error_code"] == "reset_failed"
        assert daemon_server._executor is not None
        assert daemon_server._session is mock_session

    @pytest.mark.asyncio
    async def test_handle_execute_reset_before_resets_then_executes(self, daemon_server, monkeypatch):
        """A reset-before execute renews the session before running code."""
        order = []
        session = AsyncMock()

        async def kill():
            order.append("kill")

        session.kill.side_effect = kill
        daemon_server._session = session
        daemon_server._executor = None

        async def ensure():
            order.append("ensure")

            async def execute(code, **kwargs):
                order.append(("execute", code))
                return SimpleNamespace(success=True, output="ok", error=None)

            daemon_server._executor = SimpleNamespace(execute=execute)

        monkeypatch.setattr(daemon_server, "_ensure_executor", ensure)
        monkeypatch.setattr(daemon_server, "_schedule_prewarm", lambda: order.append("prewarm"))
        result = await daemon_server._handle_request(
            {"action": "execute", "code": "print(1)", "reset_before": True, "id": 9}
        )

        assert result["success"] is True
        assert result["output"] == "ok"
        assert order == ["kill", "prewarm", "ensure", ("execute", "print(1)")]

    @pytest.mark.asyncio
    async def test_handle_execute_reset_before_refuses_after_reset_failure(self, daemon_server, monkeypatch):
        """A failed reset-before stops before code execution and keeps ownership."""
        session = AsyncMock()
        session.kill.side_effect = RuntimeError("boom")
        daemon_server._session = session
        daemon_server._executor = None
        ensure_calls = []
        monkeypatch.setattr(daemon_server, "_ensure_executor", lambda: ensure_calls.append(True))

        result = await daemon_server._handle_request(
            {"action": "execute", "code": "print(1)", "reset_before": True, "id": 10}
        )

        assert result["success"] is False
        assert result["error_code"] == "reset_failed"
        assert ensure_calls == []
        assert daemon_server._session is session
        assert daemon_server._cleanup_required is True

    @pytest.mark.asyncio
    async def test_reset_before_waits_for_inflight_prewarm_lock(self, daemon_server, monkeypatch):
        """A cancelled prewarm that still holds _init_lock delays reset code execution."""
        import asyncio

        order = []
        started = asyncio.Event()
        release = asyncio.Event()

        async def prewarm():
            async with daemon_server._init_lock:
                order.append("prewarm-start")
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    order.append("prewarm-cancelled")
                    await release.wait()
                    raise

        task = asyncio.create_task(prewarm())
        await started.wait()
        daemon_server._prewarm_task = task
        session = AsyncMock()

        async def kill():
            order.append("kill")

        session.kill.side_effect = kill
        daemon_server._session = session
        daemon_server._executor = None

        async def ensure():
            order.append("ensure")

            async def execute(code, **kwargs):
                order.append(("execute", code))
                return SimpleNamespace(success=True, output="ok", error=None)

            daemon_server._executor = SimpleNamespace(execute=execute)

        monkeypatch.setattr(daemon_server, "_ensure_executor", ensure)
        monkeypatch.setattr(daemon_server, "_schedule_prewarm", lambda: order.append("reschedule"))
        request = asyncio.create_task(
            daemon_server._handle_request(
                {"action": "execute", "code": "print(1)", "reset_before": True, "id": 11}
            )
        )
        await asyncio.sleep(0.05)
        assert "ensure" not in order
        assert ("execute", "print(1)") not in order

        release.set()
        result = await request
        assert result["success"] is True
        assert order.index("kill") < order.index("ensure") < order.index(("execute", "print(1)"))

    @pytest.mark.asyncio
    async def test_handle_unknown_action(self, daemon_server):
        """Unknown action returns error response."""
        result = await daemon_server._handle_request({"action": "foobar", "id": 99})
        assert result["success"] is False
        assert "Unknown action" in result["error"]
        assert "foobar" in result["error"]
        assert result["id"] == 99

    @pytest.mark.asyncio
    async def test_handle_empty_action(self, daemon_server):
        """Missing/empty action returns unknown action error."""
        result = await daemon_server._handle_request({"id": 7})
        assert result["success"] is False
        assert "Unknown action" in result["error"]

    def test_is_connection_error_true(self, daemon_server):
        """_is_connection_error detects CDP error keywords."""
        assert daemon_server._is_connection_error("ConnectionClosedError: foo") is True
        assert daemon_server._is_connection_error("no close frame received") is True
        assert daemon_server._is_connection_error("WebSocket connection failed") is True
        assert daemon_server._is_connection_error("connection closed unexpectedly") is True

    def test_is_connection_error_false(self, daemon_server):
        """_is_connection_error returns False for normal errors."""
        assert daemon_server._is_connection_error("ValueError: bad input") is False
        assert daemon_server._is_connection_error("timeout occurred") is False
        assert daemon_server._is_connection_error("") is False
