"""Comprehensive tests for src/openbrowser/daemon/server.py to cover remaining gaps.

Missing lines: 71-86, 92-126, 137-162, 173, 180-181, 191-198, 241, 244,
248-256, 261-262, 266-267, 273-277, 290-291, 303, 331-334, 339-340, 344
"""

import asyncio
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

logger = logging.getLogger(__name__)


@pytest.fixture
def daemon_server(isolated_config_path):
    """Create a DaemonServer instance with an isolated config."""
    from openbrowser.daemon.server import DaemonServer

    return DaemonServer(idle_timeout=5, exec_timeout=2)


class TestPidFunctions:
    """Test PID file management functions."""

    def test_read_pid_no_file(self):
        """Test _read_pid with no PID file."""
        from openbrowser.daemon.server import _read_pid

        with patch("openbrowser.daemon.server.get_pid_path") as mock_path:
            mock_path.return_value = MagicMock(exists=MagicMock(return_value=False))
            assert _read_pid() is None

    def test_read_pid_valid(self):
        """Test _read_pid with valid PID and connectable socket."""
        import socket as _socket

        from openbrowser.daemon.server import _read_pid

        # Use /tmp directly: macOS CI tmpdir paths can exceed the 104-char AF_UNIX limit
        sock_path = Path(tempfile.mktemp(suffix=".sock", dir="/tmp"))
        mock_path = MagicMock()
        mock_path.exists.return_value = True
        mock_path.read_bytes.return_value = str(os.getpid()).encode()

        server_sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        server_sock.bind(str(sock_path))
        server_sock.listen(1)
        try:
            with (
                patch("openbrowser.daemon.server.get_pid_path", return_value=mock_path),
                patch("openbrowser.daemon.server.get_socket_path", return_value=sock_path),
            ):
                result = _read_pid()
                assert result == os.getpid()
        finally:
            server_sock.close()
            sock_path.unlink(missing_ok=True)

    def test_read_pid_stale(self):
        """Test _read_pid with stale PID."""
        from openbrowser.daemon.server import _read_pid

        mock_path = MagicMock()
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = "99999999"

        with patch("openbrowser.daemon.server.get_pid_path", return_value=mock_path):
            with patch("openbrowser.daemon.server._daemon_pid_exists", return_value=False):
                result = _read_pid()
                assert result is None

    def test_write_pid(self, tmp_path):
        """Test _write_pid creates a complete owner-only PID file."""
        from openbrowser.daemon.server import _write_pid

        pid_path = tmp_path / "subdir" / "daemon.pid"

        with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_path):
            _write_pid()
            assert pid_path.read_text() == str(os.getpid())
            assert pid_path.stat().st_mode & 0o777 == 0o600

    def test_write_pid_refuses_existing_owner(self, tmp_path):
        """A second owner cannot overwrite an existing PID file."""
        from openbrowser.daemon.server import _write_pid

        pid_path = tmp_path / "daemon.pid"
        pid_path.write_text("12345")

        with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_path):
            with pytest.raises(FileExistsError):
                _write_pid()

        assert pid_path.read_text() == "12345"

    def test_cleanup_pid(self, tmp_path):
        """Test _cleanup_pid keeps the PID cleanup and preserves foreign paths."""
        from openbrowser.daemon.server import _cleanup_pid

        pid_path = tmp_path / "daemon.pid"
        socket_path = tmp_path / "daemon.sock"
        pid_path.write_text("12345")
        socket_path.write_text("not a socket")

        with patch("openbrowser.daemon.server.get_pid_path", return_value=pid_path):
            with patch("openbrowser.daemon.server.get_socket_path", return_value=socket_path):
                _cleanup_pid()

        assert not pid_path.exists()
        assert socket_path.read_text() == "not a socket"


@pytest.mark.parametrize(
    "detail",
    [
        "Authorization: Bearer startup-detail-secret",
        "Cookie: session=startup-cookie-secret; theme=dark",
    ],
)
def test_status_payload_sanitizes_startup_detail(daemon_server, detail):
    daemon_server._fail_startup(detail, RuntimeError(detail))

    payload = daemon_server._status_payload()
    rendered = json.dumps(payload)
    startup_detail = payload["startup"]["detail"]

    assert "startup-detail-secret" not in rendered
    assert "startup-cookie-secret" not in rendered
    assert "<redacted>" in startup_detail
    assert len(startup_detail) <= 500


class TestDaemonServerBuildProfile:
    """Test _build_browser_profile."""

    def test_build_browser_profile_does_not_replay_managed_storage_state(self, daemon_server):
        """A persistent Chrome profile should not also replay a duplicate snapshot."""
        mock_profile = MagicMock()
        mock_profile_class = MagicMock(return_value=mock_profile)

        with patch("openbrowser.browser.BrowserProfile", mock_profile_class):
            with patch("openbrowser.daemon.server.get_default_profile", return_value={}):
                result = daemon_server._build_browser_profile()
                assert result is mock_profile
                mock_profile_class.assert_called_once()
                _, kwargs = mock_profile_class.call_args
                assert kwargs.get("storage_state") is None

    def test_build_browser_profile_preserves_explicit_storage_state(self, daemon_server):
        """An explicitly configured storage state remains available to the daemon."""
        mock_profile = MagicMock()
        mock_profile_class = MagicMock(return_value=mock_profile)
        configured_state = "/tmp/openbrowser-explicit-state.json"

        with patch("openbrowser.browser.BrowserProfile", mock_profile_class):
            with patch(
                "openbrowser.daemon.server.get_default_profile",
                return_value={"storage_state": configured_state},
            ):
                result = daemon_server._build_browser_profile()
                assert result is mock_profile
                _, kwargs = mock_profile_class.call_args
                assert kwargs["storage_state"] == configured_state


class TestDaemonServerIsConnectionError:
    """Test _is_connection_error."""

    def test_connection_error_keywords(self, daemon_server):
        """Test connection error detection."""
        assert daemon_server._is_connection_error("ConnectionClosedError") is True
        assert daemon_server._is_connection_error("no close frame received") is True
        assert daemon_server._is_connection_error("websocket error") is True
        assert daemon_server._is_connection_error("connection closed unexpectedly") is True
        assert daemon_server._is_connection_error("regular error") is False


class TestDaemonServerHandleRequest:
    """Test _handle_request."""

    @pytest.mark.asyncio
    async def test_execute_empty_code(self, daemon_server):
        """Line 173: execute with empty code."""
        result = await daemon_server._handle_request({"action": "execute", "code": "", "id": 1})
        assert result["success"] is False
        assert "No code" in result["error"]

    @pytest.mark.asyncio
    async def test_execute_timeout(self, daemon_server):
        """Lines 180-181: execute timeout."""
        mock_executor = MagicMock()
        mock_executor.execute = AsyncMock(side_effect=asyncio.TimeoutError())
        daemon_server._executor = mock_executor

        result = await daemon_server._handle_request({"action": "execute", "code": "x = 1", "id": 1})
        assert result["success"] is False
        assert "timed out" in result["error"]

    @pytest.mark.asyncio
    async def test_ensure_executor_timeout_cleans_up_session(self, daemon_server):
        """Browser startup timeout must not leave a live session or pending request."""
        from openbrowser.tools.service import CodeAgentTools

        daemon_server._tools = CodeAgentTools()
        session = MagicMock()

        async def hanging_start():
            await asyncio.sleep(60)

        session.start = AsyncMock(side_effect=hanging_start)
        session.kill = AsyncMock()

        with patch("openbrowser.browser.BrowserSession", return_value=session):
            with patch.object(daemon_server, "_build_browser_profile", return_value=MagicMock()):
                with patch.object(daemon_server, "_init_timeout", 0.01):
                    with pytest.raises(TimeoutError, match="Browser initialization timed out"):
                        await daemon_server._ensure_executor()

        session.kill.assert_awaited_once()
        assert daemon_server._executor is None
        assert daemon_server._session is None
        assert daemon_server._tools is None

    @pytest.mark.asyncio
    async def test_ensure_executor_cleanup_timeout_retains_session_without_force_stop(self, daemon_server):
        """A cleanup that swallows cancellation must not hold startup indefinitely."""
        session = MagicMock()
        cleanup_released = asyncio.Event()

        async def hanging_start():
            await asyncio.sleep(60)

        async def stubborn_kill():
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await asyncio.wait_for(cleanup_released.wait(), timeout=5.0)

        session.start = AsyncMock(side_effect=hanging_start)
        session.kill = AsyncMock(side_effect=stubborn_kill)
        session.event_bus.dispatch = MagicMock()

        with patch("openbrowser.browser.BrowserSession", return_value=session):
            with patch.object(daemon_server, "_build_browser_profile", return_value=MagicMock()):
                with patch.object(daemon_server, "_init_timeout", 0.01):
                    with patch("openbrowser.daemon.server.DAEMON_CLEANUP_TIMEOUT", 0.01):
                        ensure_task = asyncio.create_task(daemon_server._ensure_executor())
                        try:
                            done, _ = await asyncio.wait({ensure_task}, timeout=0.2)
                            assert ensure_task in done
                            with pytest.raises(TimeoutError, match="Browser initialization timed out"):
                                await ensure_task
                        finally:
                            cleanup_released.set()
                            if not ensure_task.done():
                                ensure_task.cancel()
                                await asyncio.wait_for(
                                    asyncio.gather(ensure_task, return_exceptions=True),
                                    timeout=1.0,
                                )

        await asyncio.sleep(0)
        session.event_bus.dispatch.assert_not_called()
        assert daemon_server._session is session

    @pytest.mark.asyncio
    async def test_execute_success(self, daemon_server):
        """Test successful execution."""
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.output = "42"
        mock_result.error = None

        mock_executor = MagicMock()
        mock_executor.execute = AsyncMock(return_value=mock_result)
        daemon_server._executor = mock_executor

        result = await daemon_server._handle_request({"action": "execute", "code": "x = 1", "id": 1})
        assert result["success"] is True

    @pytest.mark.asyncio
    async def test_execute_connection_error_recovery(self, daemon_server):
        """Lines 191-198: execute with connection error triggers recovery."""
        mock_result_fail = MagicMock()
        mock_result_fail.success = False
        mock_result_fail.output = "ConnectionClosedError"
        mock_result_fail.error = "ConnectionClosedError"

        mock_executor = MagicMock()
        mock_executor.execute = AsyncMock(return_value=mock_result_fail)
        daemon_server._executor = mock_executor

        with patch.object(daemon_server, "_recover_browser_session", new_callable=AsyncMock):
            result = await daemon_server._handle_request({"action": "execute", "code": "x = 1", "id": 1})
            assert result["success"] is False
            assert result["error_code"] == "cdp_connection_lost"
            assert mock_executor.execute.await_count == 1

    @pytest.mark.asyncio
    async def test_status(self, daemon_server):
        """Test status action."""
        result = await daemon_server._handle_request({"action": "status", "id": 1})
        assert result["success"] is True
        assert "pid" in result["output"]
        payload = json.loads(result["output"])
        assert payload["tools"]["phase"] == "not_initialized"

    @pytest.mark.asyncio
    async def test_ping_does_not_build_the_status_payload(self, daemon_server):
        """Readiness probes return before profile and tool status work."""
        with patch.object(daemon_server, "_status_payload", side_effect=AssertionError("status built")):
            result = await daemon_server._handle_request({"action": "ping", "id": 2})
        assert result["id"] == 2
        assert result["success"] is True
        assert result["output"] == ""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "detail,secret",
        [
            ("Authorization: Bearer status-wire-secret", "status-wire-secret"),
            ("Cookie: session=status-cookie-secret; theme=dark", "status-cookie-secret"),
        ],
    )
    async def test_status_action_sanitizes_startup_detail(self, daemon_server, detail, secret):
        daemon_server._fail_startup(detail, RuntimeError(detail))

        response = await daemon_server._handle_request({"action": "status", "id": 7})

        assert response["success"] is True
        assert secret not in response["output"]
        payload = json.loads(response["output"])
        assert secret not in payload["startup"]["detail"]
        assert "<redacted>" in payload["startup"]["detail"]

    @pytest.mark.asyncio
    async def test_status_reports_initialized_tools(self, daemon_server):
        """Status reports the retained registry without starting a browser."""
        from openbrowser.tools.service import CodeAgentTools

        daemon_server._tools = CodeAgentTools()
        daemon_server._profile_summary = {
            "user_data_dir": "/tmp/profile",
            "headless": True,
            "storage_state": None,
        }

        payload = daemon_server._status_payload()

        assert payload["tools"]["phase"] == "ready"
        assert payload["tools"]["available_count"] > 0
        assert "screenshot" in payload["tools"]["excluded"]

    @pytest.mark.asyncio
    async def test_recovery_replaces_tools_and_failed_recovery_clears_them(self, daemon_server):
        """Recovery must retain only the current generation's tools registry."""
        from openbrowser.code_use.namespace_transfer import NamespaceTransfer
        from openbrowser.tools.service import CodeAgentTools

        old_tools = CodeAgentTools()
        new_tools = CodeAgentTools()
        daemon_server._tools = old_tools
        daemon_server._session = None
        daemon_server._executor = MagicMock()
        daemon_server._executor.namespace = {"value": 1}

        replacement = MagicMock()
        replacement.start = AsyncMock()
        replacement.seed_generation = MagicMock()

        with (
            patch("openbrowser.browser.BrowserSession", return_value=replacement),
            patch("openbrowser.tools.service.CodeAgentTools", return_value=new_tools),
            patch("openbrowser.code_use.namespace.create_namespace", return_value={}),
            patch.object(daemon_server, "_build_browser_profile", return_value=MagicMock()),
            patch("openbrowser.daemon.server.transfer_namespace", return_value=NamespaceTransfer()),
        ):
            await daemon_server._recover_browser_session()

        assert daemon_server._tools is new_tools

        failed = MagicMock()
        failed.start = AsyncMock(side_effect=RuntimeError("replacement failed"))
        failed.kill = AsyncMock()
        daemon_server._tools = old_tools
        daemon_server._session = None
        with (
            patch("openbrowser.browser.BrowserSession", return_value=failed),
            patch("openbrowser.daemon.server.transfer_namespace", return_value=NamespaceTransfer()),
            patch.object(daemon_server, "_build_browser_profile", return_value=MagicMock()),
            pytest.raises(RuntimeError, match="replacement failed"),
        ):
            await daemon_server._recover_browser_session()

        assert daemon_server._tools is None

    @pytest.mark.asyncio
    async def test_recovery_setup_failures_clear_the_old_tools(self, daemon_server):
        """Profile and constructor failures must not leave a stale generation."""
        from openbrowser.code_use.namespace_transfer import NamespaceTransfer
        from openbrowser.tools.service import CodeAgentTools

        daemon_server._session = None
        daemon_server._tools = CodeAgentTools()

        with (
            patch("openbrowser.daemon.server.transfer_namespace", return_value=NamespaceTransfer()),
            patch.object(
                daemon_server,
                "_build_browser_profile",
                side_effect=RuntimeError("profile failed"),
            ),
            pytest.raises(RuntimeError, match="profile failed"),
        ):
            await daemon_server._recover_browser_session()

        assert daemon_server._tools is None

        daemon_server._tools = CodeAgentTools()
        with (
            patch("openbrowser.daemon.server.transfer_namespace", return_value=NamespaceTransfer()),
            patch.object(daemon_server, "_build_browser_profile", return_value=MagicMock()),
            patch("openbrowser.browser.BrowserSession", side_effect=RuntimeError("constructor failed")),
            pytest.raises(RuntimeError, match="constructor failed"),
        ):
            await daemon_server._recover_browser_session()

        assert daemon_server._tools is None

    @pytest.mark.asyncio
    async def test_failed_old_session_close_clears_tools(self, daemon_server):
        """A recovery that cannot retire the old session must not report its tools."""
        from openbrowser.code_use.namespace_transfer import NamespaceTransfer
        from openbrowser.tools.service import CodeAgentTools

        daemon_server._session = MagicMock()
        daemon_server._tools = CodeAgentTools()
        daemon_server._profile_summary = {
            "user_data_dir": "/tmp/profile",
            "headless": True,
            "storage_state": None,
        }

        with (
            patch("openbrowser.daemon.server.transfer_namespace", return_value=NamespaceTransfer()),
            patch.object(
                daemon_server,
                "_close_session_bounded",
                new_callable=AsyncMock,
                return_value=False,
            ),
            pytest.raises(RuntimeError, match="Unable to close the old browser session"),
        ):
            await daemon_server._recover_browser_session()

        assert daemon_server._tools is None
        assert daemon_server._status_payload()["tools"]["phase"] == "not_initialized"

    @pytest.mark.asyncio
    async def test_status_reports_filtered_tools_for_the_active_tab(self, daemon_server):
        """Status exposes domain-filtered actions with an origin-only page URL."""
        from openbrowser.tools.service import CodeAgentTools

        daemon_server._tools = CodeAgentTools()

        @daemon_server._tools.registry.action("Google", domains=["*.google.com"])
        async def google_action():
            return "ok"

        daemon_server._profile_summary = {
            "user_data_dir": "/tmp/profile",
            "headless": True,
            "storage_state": None,
        }
        daemon_server._session = MagicMock()
        daemon_server._session.lifecycle_snapshot.return_value = {
            "phase": "ready",
            "active_target_id": "tab-1",
            "tabs": [
                {
                    "target_id": "tab-1",
                    "url": "https://user:pass@example.com:8443/private?token=secret#frag",
                }
            ],
        }
        daemon_server._session.download_outcomes.return_value = []
        daemon_server._session.download_outcomes_error = None

        payload = daemon_server._status_payload()

        assert payload["tools"]["phase"] == "page_filtered"
        assert payload["tools"]["page_url"] == "https://example.com:8443"
        assert payload["tools"]["filtered_count"] == 1
        assert payload["tools"]["filtered"][0]["name"] == "google_action"
        assert payload["tools"]["filtered"][0]["reason"] == "domain_filtered"
        assert "secret" not in json.dumps(payload["tools"])

    @pytest.mark.asyncio
    async def test_stop(self, daemon_server):
        """Test stop action."""
        result = await daemon_server._handle_request({"action": "stop", "id": 1})
        assert result["success"] is True
        assert daemon_server._running is False

    @pytest.mark.asyncio
    async def test_reset(self, daemon_server):
        """Test reset action."""
        from openbrowser.tools.service import CodeAgentTools

        daemon_server._session = MagicMock()
        daemon_server._session.kill = AsyncMock()
        daemon_server._executor = MagicMock()
        daemon_server._tools = CodeAgentTools()

        result = await daemon_server._handle_request({"action": "reset", "id": 1})
        assert result["success"] is True
        assert daemon_server._executor is None
        assert daemon_server._session is None
        assert daemon_server._tools is None

    @pytest.mark.asyncio
    async def test_reset_with_prewarm_schedules_background_start(self, daemon_server, monkeypatch):
        """Opt-in prewarm starts the replacement browser after reset."""
        started = asyncio.Event()

        async def ensure():
            started.set()

        monkeypatch.setattr(daemon_server, "_ensure_executor", ensure)
        result = await daemon_server._handle_request({"action": "reset", "id": 1, "prewarm": True})
        payload = json.loads(result["output"])
        assert payload["prewarming"] is True
        await asyncio.wait_for(started.wait(), timeout=1)

    @pytest.mark.asyncio
    async def test_plain_reset_does_not_prewarm(self, daemon_server, monkeypatch):
        """Plain reset keeps the stop-on-return contract."""
        called = False

        async def ensure():
            nonlocal called
            called = True

        monkeypatch.setattr(daemon_server, "_ensure_executor", ensure)
        result = await daemon_server._handle_request({"action": "reset", "id": 1})
        payload = json.loads(result["output"])
        assert payload["prewarming"] is False
        await asyncio.sleep(0.01)
        assert called is False

    @pytest.mark.asyncio
    async def test_reset_prewarm_requires_literal_true(self, daemon_server, monkeypatch):
        """String-typed prewarm values must not opt in."""
        called = False

        async def ensure():
            nonlocal called
            called = True

        monkeypatch.setattr(daemon_server, "_ensure_executor", ensure)
        for value in ("true", "false", "1", 1, None):
            result = await daemon_server._handle_request({"action": "reset", "id": 1, "prewarm": value})
            payload = json.loads(result["output"])
            assert payload["prewarming"] is False, value
        await asyncio.sleep(0.01)
        assert called is False

    @pytest.mark.asyncio
    async def test_retire_prewarm_cancels_scheduled_task(self, daemon_server, monkeypatch):
        """Shutdown must retire a reset-scheduled prewarm task."""
        blocker = asyncio.Event()
        entered = asyncio.Event()

        async def ensure():
            entered.set()
            await blocker.wait()

        monkeypatch.setattr(daemon_server, "_ensure_executor", ensure)
        await daemon_server._handle_request({"action": "reset", "id": 1, "prewarm": True})
        await asyncio.wait_for(entered.wait(), timeout=1)
        task = daemon_server._prewarm_task
        assert task is not None
        await daemon_server._retire_prewarm()
        assert task.cancelled() or task.done()
        assert daemon_server._prewarm_task is None

    @pytest.mark.asyncio
    async def test_reset_with_kill_error(self, daemon_server):
        """Test reset with session kill error."""
        daemon_server._session = MagicMock()
        daemon_server._session.kill = AsyncMock(side_effect=Exception("kill error"))
        daemon_server._executor = MagicMock()

        result = await daemon_server._handle_request({"action": "reset", "id": 1})
        assert result["success"] is False
        assert result["error_code"] == "reset_failed"

    @pytest.mark.asyncio
    async def test_unknown_action(self, daemon_server):
        """Test unknown action."""
        result = await daemon_server._handle_request({"action": "unknown", "id": 1})
        assert result["success"] is False
        assert "Unknown action" in result["error"]


class TestDaemonServerHandleClient:
    """Test _handle_client."""

    @pytest.mark.asyncio
    async def test_handle_client_success(self, daemon_server):
        """Lines 241-248: handle client successfully."""
        reader = AsyncMock()
        writer = AsyncMock()
        writer.write = MagicMock()

        request = {"action": "status", "id": 1}
        reader.readline = AsyncMock(return_value=json.dumps(request).encode() + b"\n")
        writer.drain = AsyncMock()
        writer.close = MagicMock()
        writer.wait_closed = AsyncMock()

        await daemon_server._handle_client(reader, writer)
        writer.write.assert_called_once()
        payload = json.loads(writer.write.call_args.args[0].decode())
        assert payload["success"] is True

    @pytest.mark.asyncio
    async def test_handle_client_empty_data(self, daemon_server):
        """Line 241: handle client with empty data."""
        reader = AsyncMock()
        writer = AsyncMock()
        writer.write = MagicMock()

        reader.readline = AsyncMock(return_value=b"")
        writer.close = MagicMock()
        writer.wait_closed = AsyncMock()

        await daemon_server._handle_client(reader, writer)

    @pytest.mark.asyncio
    async def test_handle_client_timeout(self, daemon_server):
        """Lines 248-249: handle client timeout."""
        reader = AsyncMock()
        writer = AsyncMock()
        writer.write = MagicMock()

        reader.readline = AsyncMock(side_effect=asyncio.TimeoutError())
        writer.close = MagicMock()
        writer.wait_closed = AsyncMock()

        await daemon_server._handle_client(reader, writer)

    @pytest.mark.asyncio
    async def test_handle_client_invalid_json(self, daemon_server):
        """Lines 248-256: handle client with invalid JSON."""
        reader = AsyncMock()
        writer = AsyncMock()
        writer.write = MagicMock()

        reader.readline = AsyncMock(return_value=b"not json\n")
        writer.drain = AsyncMock()
        writer.close = MagicMock()
        writer.wait_closed = AsyncMock()

        await daemon_server._handle_client(reader, writer)
        writer.write.assert_called_once()
        payload = json.loads(writer.write.call_args.args[0].decode())
        assert payload["success"] is False

    @pytest.mark.asyncio
    async def test_handle_client_non_dict_json(self, daemon_server):
        """Line 244: handle client with non-dict JSON."""
        reader = AsyncMock()
        writer = AsyncMock()
        writer.write = MagicMock()

        reader.readline = AsyncMock(return_value=b'"just a string"\n')
        writer.drain = AsyncMock()
        writer.close = MagicMock()
        writer.wait_closed = AsyncMock()

        await daemon_server._handle_client(reader, writer)
        writer.write.assert_called_once()
        payload = json.loads(writer.write.call_args.args[0].decode())
        assert payload["success"] is False

    @pytest.mark.asyncio
    async def test_handle_client_unexpected_exception_is_sanitized(self, daemon_server):
        reader = AsyncMock()
        writer = AsyncMock()
        writer.write = MagicMock()
        reader.readline = AsyncMock(return_value=b'{"action": "status", "id": 1}\n')
        writer.drain = AsyncMock()
        writer.close = MagicMock()
        writer.wait_closed = AsyncMock()

        with patch.object(
            daemon_server,
            "_handle_request",
            AsyncMock(side_effect=RuntimeError("Authorization: Bearer socket-secret")),
        ):
            await daemon_server._handle_client(reader, writer)

        payload = json.loads(writer.write.call_args.args[0].decode())
        assert "socket-secret" not in json.dumps(payload)
        assert "authorization=<redacted>" in payload["error"].lower()

    async def test_handle_client_write_error(self, daemon_server):
        """Lines 261-262: handle client with write error in error handler."""
        reader = AsyncMock()
        writer = AsyncMock()
        writer.write = MagicMock()

        reader.readline = AsyncMock(return_value=b"not json\n")
        writer.drain = AsyncMock(side_effect=Exception("write error"))
        writer.close = MagicMock()
        writer.wait_closed = AsyncMock()

        await daemon_server._handle_client(reader, writer)


class TestDaemonServerSignalShutdown:
    """Test _signal_shutdown."""

    def test_signal_shutdown(self, daemon_server):
        """Lines 266-267: signal handler marks daemon for shutdown."""
        daemon_server._running = True
        daemon_server._signal_shutdown()
        assert daemon_server._running is False
        assert daemon_server._stop_event.is_set()


class TestDaemonServerIdleCheck:
    """Test _idle_check_loop."""

    @pytest.mark.asyncio
    async def test_idle_timeout(self, daemon_server):
        """Lines 273-277: idle check shuts down after timeout."""
        daemon_server._running = True
        daemon_server._idle_timeout = 0  # Immediate timeout
        daemon_server._last_activity = time.time() - 100

        # Run idle check - it should trigger shutdown
        with patch("asyncio.sleep", new_callable=AsyncMock):
            await daemon_server._idle_check_loop()
            assert daemon_server._running is False


class TestDaemonServerRun:
    """Test run method."""

    @pytest.mark.asyncio
    async def test_run_another_daemon(self, daemon_server):
        """Lines 290-291: another daemon already running."""
        from openbrowser.daemon.server import PidInspection, PidOwnerState

        mock_sock = MagicMock()
        mock_sock.parent = MagicMock()
        mock_sock.unlink = MagicMock()

        with patch("openbrowser.daemon.server.get_socket_path", return_value=mock_sock):
            with patch(
                "openbrowser.daemon.server._inspect_pid",
                return_value=PidInspection(state=PidOwnerState.ACTIVE, pid=99999),
            ):
                with patch("openbrowser.daemon.server.DaemonOwnerLock.acquire", return_value=True):
                    with patch("os.getpid", return_value=1):
                        await daemon_server.serve_daemon()
                        assert daemon_server._startup_phase.value == "failed"

    @pytest.mark.asyncio
    async def test_run_unix_server(self, daemon_server):
        """Lines 303-334: run Unix server."""
        mock_sock = MagicMock()
        mock_sock.parent = MagicMock()
        mock_sock.unlink = MagicMock()

        mock_server = AsyncMock()
        mock_server.__aenter__ = AsyncMock(return_value=mock_server)
        mock_server.__aexit__ = AsyncMock(return_value=False)

        daemon_server._session = None

        from openbrowser.daemon.server import (
            PidInspection,
            PidOwnerState,
            SocketProbeState,
        )

        inspection = PidInspection(state=PidOwnerState.ABSENT)

        async def stop_after_start():
            await asyncio.sleep(0.01)
            daemon_server._stop_event.set()

        with patch("openbrowser.daemon.server.get_socket_path", return_value=mock_sock):
            with patch("openbrowser.daemon.server._inspect_pid", return_value=inspection):
                with patch("openbrowser.daemon.server._acquire_pid_file", return_value=True):
                    with patch("openbrowser.daemon.server.DaemonOwnerLock.acquire", return_value=True):
                        with patch(
                            "openbrowser.daemon.server._probe_socket",
                            return_value=SocketProbeState.ABSENT,
                        ):
                            with (
                                patch("openbrowser.daemon.server._socket_path_identity", return_value=None),
                                patch("openbrowser.daemon.server._cleanup_pid"),
                            ):
                                with patch("openbrowser.daemon.server.IS_WINDOWS", False):
                                    with patch(
                                        "asyncio.start_unix_server",
                                        new_callable=AsyncMock,
                                        return_value=mock_server,
                                    ):
                                        with patch("os.chmod"):
                                            asyncio.create_task(stop_after_start())
                                            await daemon_server.serve_daemon()

    @pytest.mark.asyncio
    async def test_run_cleanup_session(self, daemon_server):
        """Lines 331-334: run cleans up session on exit."""
        mock_sock = MagicMock()
        mock_sock.parent = MagicMock()
        mock_sock.unlink = MagicMock()

        daemon_server._session = MagicMock()
        daemon_server._session.kill = AsyncMock()

        from openbrowser.daemon.server import (
            PidInspection,
            PidOwnerState,
            SocketProbeState,
        )

        inspection = PidInspection(state=PidOwnerState.ABSENT)

        mock_server = AsyncMock()
        mock_server.__aenter__ = AsyncMock(return_value=mock_server)
        mock_server.__aexit__ = AsyncMock(return_value=False)

        async def stop_quickly():
            await asyncio.sleep(0.01)
            daemon_server._stop_event.set()

        with patch("openbrowser.daemon.server.get_socket_path", return_value=mock_sock):
            with patch("openbrowser.daemon.server._inspect_pid", return_value=inspection):
                with patch("openbrowser.daemon.server._acquire_pid_file", return_value=True):
                    with patch("openbrowser.daemon.server.DaemonOwnerLock.acquire", return_value=True):
                        with patch(
                            "openbrowser.daemon.server._probe_socket",
                            return_value=SocketProbeState.ABSENT,
                        ):
                            with (
                                patch("openbrowser.daemon.server._socket_path_identity", return_value=None),
                                patch("openbrowser.daemon.server._cleanup_pid"),
                            ):
                                with patch("openbrowser.daemon.server.IS_WINDOWS", False):
                                    with patch(
                                        "asyncio.start_unix_server",
                                        new_callable=AsyncMock,
                                        return_value=mock_server,
                                    ):
                                        with patch("os.chmod"):
                                            asyncio.create_task(stop_quickly())
                                            await daemon_server.serve_daemon()
                                            daemon_server._session.kill.assert_called_once()


class TestDaemonMain:
    """Test module-level _main function."""

    @pytest.mark.asyncio
    async def test_main(self):
        """Lines 339-340: _main function."""
        from openbrowser.daemon.server import _main

        with patch("openbrowser.daemon.server.DaemonServer") as mock_cls:
            mock_instance = MagicMock()
            mock_instance.serve_daemon = AsyncMock()
            mock_cls.return_value = mock_instance
            await _main()
            mock_instance.serve_daemon.assert_called_once()
