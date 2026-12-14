"""Tests for openbrowser.browser.watchdogs.local_browser_watchdog module."""

import asyncio
import logging
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import psutil
import pytest
from bubus import EventBus

from openbrowser.browser.events import BrowserStopEvent
from openbrowser.browser.session import BrowserSession
from openbrowser.config import CONFIG, _config_cache, _get_env_bool_cached, _get_env_cached, _get_path_cached

logger = logging.getLogger(__name__)


def _make_mock_browser_session():
    """Create a mock BrowserSession for LocalBrowserWatchdog tests."""
    session = create_autospec(BrowserSession, instance=True)
    session.logger = logging.getLogger("test_local_browser_watchdog")
    session.event_bus = EventBus()
    session._cdp_client_root = MagicMock()
    session.is_local = True

    session.browser_profile = MagicMock()
    session.browser_profile.executable_path = None
    user_data_dir = tempfile.mkdtemp(prefix="openbrowser-test-")
    session.browser_profile.user_data_dir = user_data_dir
    session.browser_profile.profile_directory = None
    session.browser_profile.keep_alive = False
    session.browser_profile.get_args = MagicMock(
        return_value=[
            "--no-first-run",
            "--disable-default-apps",
            f"--user-data-dir={user_data_dir}",
        ]
    )

    return session


def _make_watchdog():
    from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

    session = _make_mock_browser_session()
    event_bus = EventBus()
    return LocalBrowserWatchdog(event_bus=event_bus, browser_session=session), session


class TestLocalBrowserWatchdogInit:
    """Tests for LocalBrowserWatchdog initialization."""

    def test_init(self):
        watchdog, _ = _make_watchdog()
        assert watchdog._subprocess is None
        assert watchdog._owns_browser_resources is True
        assert watchdog._temp_dirs_to_cleanup == []
        assert watchdog._original_user_data_dir is None


class TestBrowserPidProperty:
    """Tests for browser_pid property."""

    def test_returns_pid_when_subprocess(self):
        watchdog, _ = _make_watchdog()
        mock_process = MagicMock()
        mock_process.pid = 12345
        watchdog._subprocess = mock_process

        assert watchdog.browser_pid == 12345

    def test_returns_none_when_no_subprocess(self):
        watchdog, _ = _make_watchdog()
        assert watchdog.browser_pid is None


class TestFindFreePort:
    """Tests for _find_free_port static method."""

    def test_returns_valid_port(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        port = LocalBrowserWatchdog._find_free_port()
        assert isinstance(port, int)
        assert 1 <= port <= 65535


class TestFindInstalledBrowserPath:
    """Tests for _find_installed_browser_path static method."""

    def test_returns_string_or_none(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        result = LocalBrowserWatchdog._find_installed_browser_path()
        # Should return a path string or None
        assert result is None or isinstance(result, str)

    @patch("platform.system", return_value="Darwin")
    @patch("pathlib.Path.exists", return_value=True)
    @patch("pathlib.Path.is_file", return_value=True)
    def test_darwin_finds_chrome(self, mock_is_file, mock_exists, mock_system):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        result = LocalBrowserWatchdog._find_installed_browser_path()
        if result is not None:
            assert isinstance(result, str)

    @patch("platform.system", return_value="Linux")
    def test_linux_patterns(self, mock_system):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        # Just verify it runs without error on Linux patterns
        result = LocalBrowserWatchdog._find_installed_browser_path()
        assert result is None or isinstance(result, str)


class TestCleanupTempDir:
    """Tests for _cleanup_temp_dir."""

    def test_cleanup_valid_dir(self):
        watchdog, _ = _make_watchdog()
        tmpdir = tempfile.mkdtemp(prefix="openbrowser-tmp-")
        assert os.path.exists(tmpdir)

        watchdog._cleanup_temp_dir(tmpdir)

        assert not os.path.exists(tmpdir)

    def test_cleanup_empty_path(self):
        watchdog, _ = _make_watchdog()
        # Should not raise
        watchdog._cleanup_temp_dir("")

    def test_cleanup_none_path(self):
        watchdog, _ = _make_watchdog()
        # Should not raise
        watchdog._cleanup_temp_dir(None)

    def test_cleanup_non_openbrowser_dir_skipped(self):
        watchdog, _ = _make_watchdog()
        tmpdir = tempfile.mkdtemp(prefix="other-")
        assert os.path.exists(tmpdir)

        watchdog._cleanup_temp_dir(tmpdir)

        # Should NOT remove non-openbrowser dirs
        assert os.path.exists(tmpdir)
        os.rmdir(tmpdir)  # cleanup


class TestCleanupProfileCache:
    """Tests for managed profile cache cleanup."""

    def test_skips_non_managed_profile_dirs(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "Default" / "Cache"
            cache_dir.mkdir(parents=True)
            (cache_dir / "data.bin").write_bytes(b"x" * 1024)

            cleared = LocalBrowserWatchdog._cleanup_profile_cache(tmpdir)

            assert cleared == 0
            assert cache_dir.exists()

    def test_removes_only_known_cache_dirs_for_managed_profiles(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = Path(tmpdir) / "config"
            managed_profile = config_dir / "profiles" / "daemon"
            cache_dir = managed_profile / "Default" / "Cache"
            code_cache_dir = managed_profile / "Default" / "Code Cache"
            cookies_file = managed_profile / "Default" / "Cookies"

            cache_dir.mkdir(parents=True)
            code_cache_dir.mkdir(parents=True)
            cookies_file.parent.mkdir(parents=True, exist_ok=True)

            (cache_dir / "data.bin").write_bytes(b"a" * 2048)
            (code_cache_dir / "data.bin").write_bytes(b"b" * 1024)
            cookies_file.write_bytes(b"keep-me")

            with patch.dict(os.environ, {"OPENBROWSER_CONFIG_DIR": str(config_dir)}, clear=False):
                _config_cache.clear()
                CONFIG._env_config = None
                _get_env_cached.cache_clear()
                _get_env_bool_cached.cache_clear()
                _get_path_cached.cache_clear()

                cleared = LocalBrowserWatchdog._cleanup_profile_cache(managed_profile)

            assert cleared >= 3072
            assert not cache_dir.exists()
            assert not code_cache_dir.exists()
            assert cookies_file.exists()


@pytest.mark.asyncio
class TestCleanupProcess:
    """Tests for _cleanup_process static method."""

    async def test_cleanup_none_process(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        # Should not raise
        await LocalBrowserWatchdog._cleanup_process(None)

    async def test_cleanup_terminates_gracefully(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        mock_process = MagicMock()
        mock_process.terminate = MagicMock()
        mock_process.is_running.return_value = False

        with patch("asyncio.sleep", new_callable=AsyncMock):
            await LocalBrowserWatchdog._cleanup_process(mock_process, require_identity=False)

        mock_process.terminate.assert_called_once()

    async def test_cleanup_force_kills_after_timeout(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        mock_process = MagicMock()
        mock_process.terminate = MagicMock()
        mock_process.kill = MagicMock()
        mock_process.is_running.return_value = True  # Never stops

        with patch("asyncio.sleep", new_callable=AsyncMock):
            await LocalBrowserWatchdog._cleanup_process(mock_process, require_identity=False)

        mock_process.terminate.assert_called_once()
        mock_process.kill.assert_called_once()

    async def test_cleanup_handles_no_such_process(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        mock_process = MagicMock()
        mock_process.terminate.side_effect = psutil.NoSuchProcess(pid=99999)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            # Should not raise
            await LocalBrowserWatchdog._cleanup_process(mock_process, require_identity=False)


@pytest.mark.asyncio
class TestOnBrowserLaunchEvent:
    """Tests for on_BrowserLaunchEvent."""

    async def test_launch_success(self):
        watchdog, session = _make_watchdog()

        mock_process = MagicMock()
        mock_process.pid = 12345

        with patch.object(watchdog, "_launch_browser", new_callable=AsyncMock) as mock_launch:
            mock_launch.return_value = (mock_process, "http://localhost:9222/")
            event = MagicMock()
            result = await watchdog.on_BrowserLaunchEvent(event)

        assert result.cdp_url == "http://localhost:9222/"
        assert watchdog._subprocess is mock_process

    async def test_launch_failure_raises(self):
        watchdog, _ = _make_watchdog()

        with patch.object(watchdog, "_launch_browser", new_callable=AsyncMock) as mock_launch:
            mock_launch.side_effect = RuntimeError("Launch failed")
            event = MagicMock()

            with pytest.raises(RuntimeError, match="Launch failed"):
                await watchdog.on_BrowserLaunchEvent(event)


@pytest.mark.asyncio
class TestOnBrowserKillEvent:
    """Tests for on_BrowserKillEvent."""

    async def test_kill_cleans_up(self):
        watchdog, session = _make_watchdog()

        mock_process = MagicMock()
        mock_process.terminate = MagicMock()
        mock_process.is_running.return_value = False
        watchdog._subprocess = mock_process
        watchdog._original_user_data_dir = "/original/path"

        tmpdir = tempfile.mkdtemp(prefix="openbrowser-tmp-")
        watchdog._temp_dirs_to_cleanup = [Path(tmpdir)]

        event = MagicMock()

        with patch.object(type(watchdog), "_cleanup_process", new_callable=AsyncMock) as mock_cleanup:
            await watchdog.on_BrowserKillEvent(event)

        mock_cleanup.assert_awaited_once()
        assert watchdog._subprocess is None
        assert watchdog._temp_dirs_to_cleanup == []
        assert session.browser_profile.user_data_dir == "/original/path"
        assert watchdog._original_user_data_dir is None

    async def test_kill_no_subprocess(self):
        watchdog, _ = _make_watchdog()
        watchdog._subprocess = None

        event = MagicMock()
        # Should not raise
        await watchdog.on_BrowserKillEvent(event)

    async def test_kill_cleans_managed_profile_cache(self):
        watchdog, session = _make_watchdog()
        session.browser_profile.user_data_dir = "/managed/profile"
        session.browser_profile.profile_directory = "Default"

        event = MagicMock()

        with patch.object(type(watchdog), "_cleanup_profile_cache", return_value=4096) as mock_cleanup:
            await watchdog.on_BrowserKillEvent(event)

        mock_cleanup.assert_called_once_with("/managed/profile", "Default")


def test_owner_handoff_transfers_process_lease_and_instance_identity():
    from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

    previous, session = _make_watchdog()
    process = MagicMock()
    lease = MagicMock()
    previous._subprocess = process
    previous._profile_lease = lease
    previous._browser_record = {"pid": 123}
    previous._temp_dirs_to_cleanup = [MagicMock()]
    previous._original_user_data_dir = "/tmp/original-profile"
    previous._instance_id = "kept-instance"
    replacement = LocalBrowserWatchdog(event_bus=EventBus(), browser_session=session)

    replacement.adopt_owner(previous)

    assert replacement._subprocess is process
    assert replacement._profile_lease is lease
    assert replacement._browser_record == {"pid": 123}
    assert replacement._temp_dirs_to_cleanup
    assert replacement._original_user_data_dir == "/tmp/original-profile"
    assert replacement._instance_id == "kept-instance"
    assert previous._subprocess is None
    assert previous._profile_lease is None
    assert previous._browser_record is None
    assert previous._temp_dirs_to_cleanup == []
    assert previous._original_user_data_dir is None


@pytest.mark.asyncio
class TestOnBrowserStopEvent:
    """Tests for on_BrowserStopEvent."""

    async def test_dispatches_kill_when_local(self):
        watchdog, session = _make_watchdog()
        session.is_local = True
        watchdog._subprocess = MagicMock()
        # Replace real EventBus with MagicMock so dispatch doesn't actually execute
        watchdog.event_bus = MagicMock()

        event = MagicMock()
        await watchdog.on_BrowserStopEvent(event)

        watchdog.event_bus.dispatch.assert_called()

    async def test_keep_alive_preserves_local_browser_for_nonforced_stop(self):
        watchdog, session = _make_watchdog()
        session.is_local = True
        session.browser_profile.keep_alive = True
        watchdog._subprocess = MagicMock()
        watchdog.event_bus = MagicMock()

        await watchdog.on_BrowserStopEvent(BrowserStopEvent())

        watchdog.event_bus.dispatch.assert_not_called()

    async def test_keep_alive_forced_stop_dispatches_kill(self):
        watchdog, session = _make_watchdog()
        session.is_local = True
        session.browser_profile.keep_alive = True
        watchdog._subprocess = MagicMock()
        watchdog.event_bus = MagicMock()

        await watchdog.on_BrowserStopEvent(BrowserStopEvent(force=True))

        watchdog.event_bus.dispatch.assert_called_once()
        from openbrowser.browser.events import BrowserKillEvent

        assert isinstance(watchdog.event_bus.dispatch.call_args.args[0], BrowserKillEvent)

    async def test_no_dispatch_when_not_local(self):
        watchdog, session = _make_watchdog()
        session.is_local = False

        event = MagicMock()
        await watchdog.on_BrowserStopEvent(event)

    async def test_no_dispatch_when_no_subprocess(self):
        watchdog, session = _make_watchdog()
        session.is_local = True
        watchdog._subprocess = None
        watchdog.event_bus = MagicMock()

        event = MagicMock()
        await watchdog.on_BrowserStopEvent(event)

        watchdog.event_bus.dispatch.assert_not_called()

    async def test_propagates_kill_cleanup_failure(self):
        watchdog, session = _make_watchdog()
        session.is_local = True
        watchdog._subprocess = MagicMock()

        class FailedKillEvent:
            def __await__(self):
                return asyncio.sleep(0).__await__()

            async def event_result(self, raise_if_any=True, raise_if_none=False):
                raise RuntimeError("browser cleanup failed")

        watchdog.event_bus = MagicMock()
        watchdog.event_bus.dispatch.return_value = FailedKillEvent()

        with pytest.raises(RuntimeError, match="browser cleanup failed"):
            await watchdog.on_BrowserStopEvent(MagicMock())


@pytest.mark.asyncio
class TestWaitForCdpUrl:
    """Tests for _wait_for_cdp_url static method."""

    async def test_timeout_raises(self, monkeypatch):
        from openbrowser.browser import local_discovery
        from openbrowser.browser.watchdogs import local_browser_watchdog as module

        async def failed_fetch(port, *, timeout):  # noqa: ASYNC109
            raise local_discovery.LocalDiscoveryError("starting")

        monkeypatch.setattr(module.local_discovery, "fetch_loopback_version", failed_fetch)
        with pytest.raises(TimeoutError, match="did not start within"):
            await module.LocalBrowserWatchdog._wait_for_cdp_url(9999, timeout=0.02)

    async def test_success_returns_url(self, monkeypatch):
        from openbrowser.browser.watchdogs import local_browser_watchdog as module

        async def version_fetch(port, *, timeout):  # noqa: ASYNC109
            return {"webSocketDebuggerUrl": "ws://localhost:9222/devtools/browser/test"}

        monkeypatch.setattr(module.local_discovery, "fetch_loopback_version", version_fetch)
        result = await module.LocalBrowserWatchdog._wait_for_cdp_url(9222)
        assert result == "ws://localhost:9222/devtools/browser/test"

    async def test_timeout_includes_bounded_stderr_tail(self, monkeypatch):
        from openbrowser.browser import local_discovery
        from openbrowser.browser.watchdogs import local_browser_watchdog as module

        async def failed_fetch(port, *, timeout):  # noqa: ASYNC109
            raise local_discovery.LocalDiscoveryError("starting")

        monkeypatch.setattr(module.local_discovery, "fetch_loopback_version", failed_fetch)
        stderr = asyncio.StreamReader()
        stderr.feed_data(b"old startup detail\n" + b"x" * 6000 + b"FATAL: sandbox is unavailable\n")
        stderr.feed_eof()
        capture = module._BoundedStderrTail(stderr)
        capture.start()

        try:
            with pytest.raises(TimeoutError) as excinfo:
                await module.LocalBrowserWatchdog._wait_for_cdp_url(
                    9999,
                    timeout=0.02,
                    stderr_tail=capture,
                )
        finally:
            await capture.stop()

        message = str(excinfo.value)
        assert "FATAL: sandbox is unavailable" in message
        assert "old startup detail" not in message
        tail = message.split("Chromium stderr tail:\n", 1)[1]
        assert len(tail) <= 4096

    async def test_redact_stderr_tail_covers_auth_schemes_and_query_secrets(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import _redact_stderr_tail

        text = (
            "Authorization: token abc123\n"
            "Proxy-Authorization: Digest xyz789\n"
            "https://example.test/?client_secret=s3cr3t&signature=sig123&ok=1"
        )
        redacted = _redact_stderr_tail(text)

        for secret in ("abc123", "xyz789", "s3cr3t", "sig123"):
            assert secret not in redacted
        assert "ok=1" in redacted
        assert "[redacted]" in redacted

    async def test_timeout_redacts_stderr_credentials(self, monkeypatch):
        from openbrowser.browser import local_discovery
        from openbrowser.browser.watchdogs import local_browser_watchdog as module

        async def failed_fetch(port, *, timeout):  # noqa: ASYNC109
            raise local_discovery.LocalDiscoveryError("starting")

        monkeypatch.setattr(module.local_discovery, "fetch_loopback_version", failed_fetch)
        stderr = asyncio.StreamReader()
        stderr.feed_data(b"proxy failed for https://user:supersecret@example.test\n")
        stderr.feed_eof()
        capture = module._BoundedStderrTail(stderr)
        capture.start()

        try:
            with pytest.raises(TimeoutError) as excinfo:
                await module.LocalBrowserWatchdog._wait_for_cdp_url(
                    9999,
                    timeout=0.02,
                    stderr_tail=capture,
                )
        finally:
            await capture.stop()

        message = str(excinfo.value)
        assert "supersecret" not in message
        assert "[redacted]" in message

    async def test_child_exit_drains_more_than_pipe_buffer_and_reports_tail(self):
        from openbrowser.browser.watchdogs import local_browser_watchdog as module

        script = (
            "import sys\n"
            "sys.stderr.write('x' * 70000)\n"
            "sys.stderr.write('\\nFATAL: sandbox is unavailable\\n')\n"
            "sys.exit(1)\n"
        )
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        capture = module._BoundedStderrTail(process.stderr)
        capture.start()

        try:
            with pytest.raises(TimeoutError) as excinfo:
                await module.LocalBrowserWatchdog._wait_for_cdp_url(
                    9999,
                    timeout=5,
                    process=process,
                    stderr_tail=capture,
                )
        finally:
            await capture.stop()
            await process.wait()

        message = str(excinfo.value)
        assert "exited with code 1" in message
        assert "FATAL: sandbox is unavailable" in message
        tail = message.split("Chromium stderr tail:\n", 1)[1]
        assert len(tail) <= 4096


@pytest.mark.asyncio
class TestGetBrowserPidViaCdp:
    """Tests for get_browser_pid_via_cdp static method."""

    async def test_returns_pid(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        mock_browser = MagicMock()
        mock_cdp_session = AsyncMock()
        mock_cdp_session.send = AsyncMock(return_value={"processInfo": {"id": 54321}})
        mock_cdp_session.detach = AsyncMock()
        mock_browser.new_browser_cdp_session = AsyncMock(return_value=mock_cdp_session)

        result = await LocalBrowserWatchdog.get_browser_pid_via_cdp(mock_browser)
        assert result == 54321

    async def test_returns_none_on_error(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        mock_browser = MagicMock()
        mock_browser.new_browser_cdp_session = AsyncMock(side_effect=Exception("fail"))

        result = await LocalBrowserWatchdog.get_browser_pid_via_cdp(mock_browser)
        assert result is None


@pytest.mark.asyncio
class TestKillStaleChromeForProfile:
    """Tests for _kill_stale_chrome_for_profile static method."""

    async def test_no_stale_processes(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        with patch("psutil.process_iter", return_value=[]):
            result = await LocalBrowserWatchdog._kill_stale_chrome_for_profile("/tmp/no-such-profile")
            assert result is False

    async def test_ignores_non_chrome_processes(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        mock_proc = MagicMock()
        mock_proc.info = {"pid": 123, "name": "python", "cmdline": ["python", "test.py"]}

        with patch("psutil.process_iter", return_value=[mock_proc]):
            result = await LocalBrowserWatchdog._kill_stale_chrome_for_profile("/tmp/test-profile")
            assert result is False

    async def test_ignores_matching_chrome_without_ownership_metadata(self):
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        with tempfile.TemporaryDirectory() as tmpdir:
            resolved = str(Path(tmpdir).resolve())

            mock_proc = MagicMock()
            mock_proc.info = {"pid": 999, "name": "chrome", "cmdline": ["chrome", f"--user-data-dir={resolved}"]}
            mock_proc.kill = MagicMock()

            with patch("psutil.process_iter", return_value=[mock_proc]):
                result = await LocalBrowserWatchdog._kill_stale_chrome_for_profile(tmpdir)

            assert result is False
            mock_proc.kill.assert_not_called()


@pytest.mark.asyncio
class TestInstallBrowserWithPlaywright:
    """Tests for _install_browser_with_playwright."""

    async def test_timeout_raises(self):
        watchdog, _ = _make_watchdog()

        mock_process = MagicMock()
        mock_process.communicate = AsyncMock(side_effect=asyncio.TimeoutError())
        mock_process.kill = MagicMock()
        mock_process.wait = AsyncMock()

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_process):
            with pytest.raises(RuntimeError, match="Timeout"):
                await watchdog._install_browser_with_playwright()

    async def test_no_path_after_install_raises(self):
        watchdog, _ = _make_watchdog()

        mock_process = MagicMock()
        mock_process.communicate = AsyncMock(return_value=(b"installed", b""))
        mock_process.returncode = 0

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_process):
            with patch.object(type(watchdog), "_find_installed_browser_path", return_value=None):
                with pytest.raises(RuntimeError, match="No local browser path"):
                    await watchdog._install_browser_with_playwright()

    async def test_successful_install(self):
        watchdog, _ = _make_watchdog()

        mock_process = MagicMock()
        mock_process.communicate = AsyncMock(return_value=(b"installed", b""))
        mock_process.returncode = 0

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_process):
            with patch.object(type(watchdog), "_find_installed_browser_path", return_value="/usr/bin/chrome"):
                result = await watchdog._install_browser_with_playwright()
                assert result == "/usr/bin/chrome"


@pytest.mark.asyncio
class TestLaunchBrowser:
    """Tests for _launch_browser."""

    async def test_no_browser_found_raises(self):
        watchdog, session = _make_watchdog()
        session.browser_profile.executable_path = None

        with patch.object(type(watchdog), "_find_installed_browser_path", return_value=None):
            with patch.object(watchdog, "_install_browser_with_playwright", new_callable=AsyncMock, return_value=None):
                with pytest.raises(RuntimeError, match="No local Chrome"):
                    await watchdog._launch_browser(max_retries=1)

    async def test_custom_executable_path(self):
        watchdog, session = _make_watchdog()
        session.browser_profile.executable_path = "/custom/chrome"

        mock_subprocess = MagicMock()
        mock_subprocess.pid = 12345

        with (
            patch(
                "asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_subprocess
            ) as mock_create,
            patch("psutil.Process", return_value=MagicMock()),
            patch.object(
                type(watchdog), "_wait_for_cdp_url", new_callable=AsyncMock, return_value="http://localhost:9222/"
            ),
            patch.object(type(watchdog), "_kill_stale_chrome_for_profile", new_callable=AsyncMock, return_value=False),
        ):
            process, cdp_url = await watchdog._launch_browser(max_retries=1)

        assert cdp_url == "http://localhost:9222/"
        assert mock_create.call_args.kwargs["stdout"] is asyncio.subprocess.DEVNULL
        assert mock_create.call_args.kwargs["stderr"] is asyncio.subprocess.PIPE

    async def test_reports_stderr_tail_after_retries(self, monkeypatch):
        from openbrowser.browser.watchdogs import local_browser_watchdog as module

        watchdog, session = _make_watchdog()
        session.browser_profile.executable_path = "/custom/chrome"
        script = (
            "import sys\n"
            "sys.stderr.write('x' * 70000)\n"
            "sys.stderr.write('\\nFATAL: sandbox is unavailable\\n')\n"
            "sys.exit(1)\n"
        )
        original_exec = asyncio.create_subprocess_exec
        processes = []
        attempts = 0

        async def spawn_failing(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            process = await original_exec(
                sys.executable,
                "-c",
                script,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            processes.append(process)
            return process

        real_sleep = asyncio.sleep

        async def fast_sleep(delay):
            await real_sleep(0 if delay >= 1.0 else delay)

        monkeypatch.setattr(module.asyncio, "sleep", fast_sleep)
        with (
            patch("asyncio.create_subprocess_exec", side_effect=spawn_failing),
            patch("psutil.Process", return_value=MagicMock()),
            patch.object(
                type(watchdog),
                "_cleanup_process",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(type(watchdog), "_kill_stale_chrome_for_profile", new_callable=AsyncMock, return_value=False),
        ):
            with pytest.raises(TimeoutError) as excinfo:
                await watchdog._launch_browser(max_retries=2)

        for process in processes:
            await process.wait()

        message = str(excinfo.value)
        assert attempts == 2
        assert "FATAL: sandbox is unavailable" in message
        assert watchdog._stderr_capture is None

    async def test_cleans_managed_profile_cache_before_launch(self):
        watchdog, session = _make_watchdog()
        session.browser_profile.executable_path = "/custom/chrome"
        session.browser_profile.profile_directory = "Default"

        mock_subprocess = MagicMock()
        mock_subprocess.pid = 12345

        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_subprocess):
            with patch("psutil.Process", return_value=MagicMock()):
                with patch.object(
                    type(watchdog), "_wait_for_cdp_url", new_callable=AsyncMock, return_value="http://localhost:9222/"
                ):
                    with patch.object(
                        type(watchdog), "_kill_stale_chrome_for_profile", new_callable=AsyncMock, return_value=False
                    ):
                        with patch.object(type(watchdog), "_cleanup_profile_cache", return_value=8192) as mock_cleanup:
                            process, cdp_url = await watchdog._launch_browser(max_retries=1)

        assert cdp_url == "http://localhost:9222/"
        mock_cleanup.assert_called_once_with(str(session.browser_profile.user_data_dir), "Default")

    async def test_retries_with_temp_dir_on_profile_error(self):
        watchdog, session = _make_watchdog()
        session.browser_profile.executable_path = "/usr/bin/chrome"

        call_count = 0

        async def mock_create_subprocess(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("user data directory already in use")
            mock_proc = MagicMock()
            mock_proc.pid = 12345
            return mock_proc

        with patch("asyncio.create_subprocess_exec", side_effect=mock_create_subprocess):
            with patch("psutil.Process", return_value=MagicMock()):
                with patch.object(
                    type(watchdog), "_wait_for_cdp_url", new_callable=AsyncMock, return_value="http://localhost:9222/"
                ):
                    with patch.object(
                        type(watchdog), "_kill_stale_chrome_for_profile", new_callable=AsyncMock, return_value=False
                    ):
                        process, cdp_url = await watchdog._launch_browser(max_retries=3)

        assert cdp_url == "http://localhost:9222/"
        assert call_count == 2


def test_headless_shell_preference_reaches_the_path_lookup(monkeypatch):
    from openbrowser.browser.watchdogs import local_browser_watchdog as module

    seen: list[bool] = []

    def fake_lookup(prefer_headless_shell=False):
        seen.append(prefer_headless_shell)
        return '/fake/spawn'

    monkeypatch.setattr(module.LocalBrowserWatchdog, '_find_installed_browser_path', staticmethod(fake_lookup))
    assert module.LocalBrowserWatchdog._find_installed_browser_path(True) == '/fake/spawn'
    assert seen == [True]


def test_headless_shell_patterns_cover_each_platform_layout():
    import inspect

    from openbrowser.browser.watchdogs import local_browser_watchdog as module

    source = inspect.getsource(module.LocalBrowserWatchdog._find_installed_browser_path)
    assert "chrome-headless-shell-mac-arm64/chrome-headless-shell" in source
    assert "chrome-headless-shell-mac-x64/chrome-headless-shell" in source
    assert "chrome-linux64/headless_shell" in source
    assert "chrome-headless-shell-win64" in source


@pytest.mark.asyncio
async def test_wait_for_process_exit_returns_promptly_when_the_process_is_gone(monkeypatch):
    from openbrowser.browser.watchdogs import local_browser_watchdog as module

    process = MagicMock(spec=module.psutil.Process)
    process.is_running.side_effect = module.psutil.NoSuchProcess(1234)
    sleep = AsyncMock()
    monkeypatch.setattr(module.asyncio, "sleep", sleep)

    assert await module.LocalBrowserWatchdog._wait_for_process_exit(process) is True
    sleep.assert_not_awaited()
    process.is_running.assert_called_once_with()


@pytest.mark.asyncio
async def test_wait_for_process_exit_ramps_its_poll_interval(monkeypatch):
    from openbrowser.browser.watchdogs import local_browser_watchdog as module

    sleeps: list[float] = []
    process = MagicMock(spec=module.psutil.Process)
    process.is_running.side_effect = [True, True, True, False]

    async def record_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(module.asyncio, "sleep", record_sleep)
    assert await module.LocalBrowserWatchdog._wait_for_process_exit(process) is True
    assert process.is_running.call_count == 4
    assert sleeps[:3] == [0.01, 0.02, 0.04]
    assert all(delay <= 0.1 for delay in sleeps)


@pytest.mark.asyncio
async def test_cleanup_owned_descendants_waits_concurrently_with_tight_initial_delay(monkeypatch):
    import asyncio

    from openbrowser.browser.watchdogs import local_browser_watchdog as module

    sleeps: list[float] = []
    children = []
    for pid in (1001, 1002):
        child = MagicMock(spec=module.psutil.Process)
        child.pid = pid
        child.create_time.return_value = 10.0
        child.is_running.side_effect = [True, False]
        children.append((child, {"pid": pid, "start_time": 10.0}))

    real_sleep = asyncio.sleep

    async def record_sleep(delay):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(module.asyncio, "sleep", record_sleep)
    assert await module.LocalBrowserWatchdog._cleanup_owned_descendants(children, force_kill=True) is True
    assert sleeps == [0.002, 0.002]


@pytest.mark.asyncio
async def test_bounded_stderr_tail_retains_a_byte_bound_for_multibyte_text():
    from openbrowser.browser.watchdogs import local_browser_watchdog as module

    stderr = asyncio.StreamReader()
    stderr.feed_data("é".encode() * 3000)
    stderr.feed_eof()
    capture = module._BoundedStderrTail(stderr)
    capture.start()
    try:
        await capture.wait_for_drain(timeout=2.0)
    finally:
        await capture.stop()

    assert isinstance(capture._tail, bytes)
    assert len(capture._tail) <= 4096


@pytest.mark.asyncio
async def test_kill_falls_back_to_live_subprocess_when_identity_cleanup_fails():
    watchdog, _session = _make_watchdog()
    mock_process = MagicMock()
    live = MagicMock()
    watchdog._subprocess = mock_process
    watchdog._spawned_subprocess = None
    watchdog._live_subprocess = live
    watchdog._browser_record = None

    with (
        patch.object(type(watchdog), "_cleanup_process", new_callable=AsyncMock, return_value=False),
        patch.object(
            type(watchdog),
            "_cleanup_spawned_subprocess",
            new_callable=AsyncMock,
            return_value=True,
        ) as mock_spawned,
    ):
        await watchdog.on_BrowserKillEvent(MagicMock())

    mock_spawned.assert_awaited_once_with(live)
    assert watchdog._subprocess is None
    assert watchdog._live_subprocess is None


@pytest.mark.asyncio
async def test_kill_raises_when_identity_and_live_cleanup_both_fail():
    watchdog, _session = _make_watchdog()
    watchdog._subprocess = MagicMock()
    watchdog._spawned_subprocess = None
    watchdog._live_subprocess = MagicMock()
    watchdog._browser_record = None

    with (
        patch.object(type(watchdog), "_cleanup_process", new_callable=AsyncMock, return_value=False),
        patch.object(type(watchdog), "_cleanup_spawned_subprocess", new_callable=AsyncMock, return_value=False),
        pytest.raises(RuntimeError, match="Unable to safely close the owned browser process"),
    ):
        await watchdog.on_BrowserKillEvent(MagicMock())
