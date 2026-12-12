# tests/test_cli_c_help.py
"""Tests for `openbrowser-ai -c` (no argument) self-documenting behaviour."""

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _run_cli(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run the CLI entry-point as a subprocess."""
    merged = dict(os.environ)
    if env:
        merged.update(env)
    return subprocess.run(
        [sys.executable, '-m', 'openbrowser.cli', *args],
        capture_output=True,
        text=True,
        timeout=30,
        env=merged,
    )


@pytest.fixture(autouse=True)
def short_socket_env(monkeypatch):
    root = '/tmp' if os.name != 'nt' else None
    with tempfile.TemporaryDirectory(prefix='ob_', dir=root) as tmp:
        env = {'OPENBROWSER_SOCKET': str(Path(tmp) / 'd.sock')}
        monkeypatch.setenv('OPENBROWSER_SOCKET', env['OPENBROWSER_SOCKET'])
        try:
            yield env
        finally:
            _run_cli('daemon', 'force-stop', env=env)


def test_cli_process_environment_uses_owned_socket(short_socket_env):
    actual_socket = os.environ.get('OPENBROWSER_SOCKET')
    assert actual_socket == short_socket_env['OPENBROWSER_SOCKET']


class TestCliCHelp:
    """Tests for the -c flag with no code argument."""

    def test_c_no_arg_exits_zero(self):
        """openbrowser-ai -c (no argument) should exit 0."""
        result = _run_cli('-c')
        assert result.returncode == 0, f'stderr: {result.stderr}'

    def test_c_no_arg_prints_to_stdout(self):
        """Output should go to stdout, not stderr."""
        result = _run_cli('-c')
        assert len(result.stdout.strip()) > 0, 'Expected output on stdout'

    def test_c_no_arg_contains_navigate(self):
        """Output should contain the navigate function."""
        result = _run_cli('-c')
        assert 'navigate' in result.stdout

    def test_c_no_arg_contains_click(self):
        """Output should contain the click function."""
        result = _run_cli('-c')
        assert 'click' in result.stdout

    def test_c_no_arg_contains_evaluate(self):
        """Output should contain the evaluate function."""
        result = _run_cli('-c')
        assert 'evaluate' in result.stdout

    def test_c_no_arg_verbose_when_daemon_not_running(self, short_socket_env):
        """When daemon is not running, output should be the verbose description with section headers."""
        env = short_socket_env
        _run_cli('daemon', 'stop', env=env)
        result = _run_cli('-c', env=env)
        assert result.returncode == 0
        # Verbose description has the '## Navigation' section header
        assert '## Navigation' in result.stdout

    def test_c_no_arg_compact_when_daemon_running(self, short_socket_env):
        """When daemon is already running, output should be the compact description."""
        env = short_socket_env
        try:
            started = _run_cli('daemon', 'start', env=env)
            assert started.returncode == 0, started.stderr
            result = _run_cli('-c', env=env)
            assert result.returncode == 0
            # Compact description has '## Core Functions' but NOT '## Navigation'
            assert '## Core Functions' in result.stdout
            assert 'get_status' in result.stdout
            assert 'openbrowser-ai daemon status' in result.stdout
            assert '`health` is not page readiness' in result.stdout
        finally:
            _run_cli('daemon', 'stop', env=env)

    def test_c_help_flag_prints_reference(self):
        """`-c --help` asks for the reference instead of executing a flag as code."""
        result = _run_cli('-c', '--help')
        assert result.returncode == 0, result.stderr
        assert 'Execute Python code' in result.stdout
        assert 'Traceback' not in result.stderr

    def test_c_short_help_flag_prints_reference(self):
        result = _run_cli('-c', '-h')
        assert result.returncode == 0, result.stderr
        assert 'Execute Python code' in result.stdout
        assert 'Traceback' not in result.stderr

    def test_c_with_code_still_works(self):
        """openbrowser-ai -c 'print(1+1)' should execute code via a mock daemon."""
        from openbrowser.code_use.executor import CodeExecutor
        from openbrowser.daemon.server import DaemonServer

        # Set up a unique temp socket for isolation
        test_id = uuid.uuid4().hex[:8]
        tmp_dir = Path(f'/tmp/ob_test_{test_id}')
        tmp_dir.mkdir(parents=True, exist_ok=True)
        sock = tmp_dir / 'd.sock'
        sock_str = str(sock)

        # Build a daemon with pre-initialized executor (no browser needed)
        server = DaemonServer(idle_timeout=60)
        executor = CodeExecutor()
        executor.set_namespace({
            'json': __import__('json'),
            'asyncio': __import__('asyncio'),
        })
        server._executor = executor

        loop = asyncio.new_event_loop()

        def run_daemon():
            asyncio.set_event_loop(loop)
            loop.run_until_complete(server.serve_daemon())

        with (
            patch('openbrowser.daemon.server.get_socket_path', return_value=sock),
            patch('openbrowser.daemon.server.get_pid_path', return_value=tmp_dir / 'd.pid'),
        ):
            t = threading.Thread(target=run_daemon, daemon=True)
            t.start()

            # Wait for socket to appear
            for _ in range(200):
                if sock.exists():
                    break
                time.sleep(0.05)
            else:
                server._running = False
                server._stop_event.set()
                t.join(timeout=5)
                pytest.fail('Mock daemon socket never appeared')

            try:
                env = {**os.environ, 'OPENBROWSER_SOCKET': sock_str}
                result = subprocess.run(
                    [sys.executable, '-m', 'openbrowser.cli', '-c', 'print(1+1)'],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    env=env,
                )
                assert result.returncode == 0, f'stderr: {result.stderr}'
                assert '2' in result.stdout
            finally:
                server._running = False
                server._stop_event.set()
                t.join(timeout=5)
                sock.unlink(missing_ok=True)
                (tmp_dir / 'd.pid').unlink(missing_ok=True)
                try:
                    tmp_dir.rmdir()
                except OSError:
                    pass


class TestCliWarm:
    def test_warm_help_prints_usage_without_starting_a_daemon(self, tmp_path):
        sock = tmp_path / 'd.sock'
        result = subprocess.run(
            [sys.executable, '-m', 'openbrowser.cli', 'warm', '--help'],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, 'OPENBROWSER_SOCKET': str(sock), 'OPENBROWSER_HEADLESS': 'true'},
        )
        assert result.returncode == 0, f'stderr: {result.stderr}'
        assert 'Usage: openbrowser-ai warm' in result.stdout
        assert 'Start the daemon and browser' in result.stdout
        assert not sock.exists()

    def test_proxy_before_warm_help_exits_zero(self, tmp_path):
        sock = tmp_path / 'd.sock'
        result = subprocess.run(
            [
                sys.executable,
                '-m',
                'openbrowser.cli',
                '--proxy-url',
                'http://127.0.0.1:9',
                'warm',
                '--help',
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, 'OPENBROWSER_SOCKET': str(sock), 'OPENBROWSER_HEADLESS': 'true'},
        )
        assert result.returncode == 0, f'stderr: {result.stderr}'
        assert 'Start the daemon and browser' in result.stdout
        assert not sock.exists()

    def test_headless_before_warm_help_exits_zero(self, tmp_path):
        sock = tmp_path / 'd.sock'
        result = subprocess.run(
            [
                sys.executable,
                '-m',
                'openbrowser.cli',
                '--headless',
                'warm',
                '--help',
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, 'OPENBROWSER_SOCKET': str(sock), 'OPENBROWSER_HEADLESS': 'true'},
        )
        assert result.returncode == 0, f'stderr: {result.stderr}'
        assert 'Start the daemon and browser' in result.stdout
        assert not sock.exists()

    def test_warm_rejects_extra_arguments_without_starting_a_daemon(self, tmp_path):
        sock = tmp_path / 'd.sock'
        result = subprocess.run(
            [sys.executable, '-m', 'openbrowser.cli', 'warm', '--headless'],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, 'OPENBROWSER_SOCKET': str(sock), 'OPENBROWSER_HEADLESS': 'true'},
        )
        assert result.returncode == 2
        assert 'warm accepts no arguments' in result.stderr
        assert 'Usage: openbrowser-ai warm' in result.stderr
        assert not sock.exists()

    def test_warm_starts_the_browser_and_reports_the_url(self):
        from openbrowser.code_use.executor import CodeExecutor
        from openbrowser.daemon.server import DaemonServer

        class FakeBrowser:
            async def get_browser_state_summary(self, include_screenshot=False):
                assert include_screenshot is False
                return SimpleNamespace(url='about:blank')

        test_id = uuid.uuid4().hex[:8]
        tmp_dir = Path(f'/tmp/ob_warm_{test_id}')
        tmp_dir.mkdir(parents=True, exist_ok=True)
        sock = tmp_dir / 'd.sock'
        server = DaemonServer(idle_timeout=60)
        executor = CodeExecutor()
        executor.set_namespace({'browser': FakeBrowser(), 'json': json, 'asyncio': asyncio})
        server._executor = executor
        loop = asyncio.new_event_loop()

        def run_daemon():
            asyncio.set_event_loop(loop)
            loop.run_until_complete(server.serve_daemon())

        try:
            with (
                patch('openbrowser.daemon.server.get_socket_path', return_value=sock),
                patch('openbrowser.daemon.server.get_pid_path', return_value=tmp_dir / 'd.pid'),
            ):
                thread = threading.Thread(target=run_daemon, daemon=True)
                thread.start()
                for _ in range(200):
                    if sock.exists():
                        break
                    time.sleep(0.05)
                else:
                    pytest.fail('Mock daemon socket never appeared')

                env = {**os.environ, 'OPENBROWSER_SOCKET': str(sock)}
                result = subprocess.run(
                    [sys.executable, '-m', 'openbrowser.cli', 'warm'],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    env=env,
                )
                assert result.returncode == 0, f'stderr: {result.stderr}'
                payload = json.loads(result.stdout)
                assert payload['ok'] is True
                assert payload['url'] == 'about:blank'
                assert payload['elapsed_ms'] >= 0
        finally:
            server._running = False
            server._stop_event.set()
            with contextlib.suppress(NameError):
                thread.join(timeout=5)
            sock.unlink(missing_ok=True)
            (tmp_dir / 'd.pid').unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                tmp_dir.rmdir()


class TestDaemonHelp:
    """Daemon help must never start or mutate a daemon."""

    def test_daemon_help_exits_zero(self):
        result = _run_cli('daemon', '--help')
        assert result.returncode == 0, f'stderr: {result.stderr}'
        assert 'Usage: openbrowser-ai daemon <command>' in result.stdout
        assert 'ensure' in result.stdout

    def test_daemon_ensure_help_does_not_start(self):
        result = _run_cli('daemon', 'ensure', '--help')
        assert result.returncode == 0, f'stderr: {result.stderr}'
        assert 'Usage: openbrowser-ai daemon ensure' in result.stdout
        assert 'Daemon started' not in result.stdout

    def test_daemon_status_help_does_not_probe(self):
        result = _run_cli('daemon', 'status', '--help')
        assert result.returncode == 0, f'stderr: {result.stderr}'
        assert 'Usage: openbrowser-ai daemon status' in result.stdout
