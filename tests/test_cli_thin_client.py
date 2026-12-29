"""Warm-daemon thin client and CLI execute-code fast path."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


class OneShotServer:
    """Serve exactly one line-delimited JSON request on a Unix socket."""

    def __init__(self, response: object, *, raw: bytes | None = None, delay: float = 0.0, close: bool = False):
        self.response = response
        self.raw = raw
        self.delay = delay
        self.close = close
        self.request: dict | None = None
        self.error: BaseException | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                server.bind(self.path)
                server.listen(1)
                server.settimeout(10)
                self._ready.set()
                connection, _ = server.accept()
                with connection:
                    data = b""
                    while not data.endswith(b"\n"):
                        chunk = connection.recv(65536)
                        if not chunk:
                            break
                        data += chunk
                    if data:
                        self.request = json.loads(data.decode())
                    if self.delay:
                        import time

                        time.sleep(self.delay)
                    if self.close:
                        return
                    payload = self.raw if self.raw is not None else json.dumps(self.response).encode() + b"\n"
                    # The client may time out or close first in the reset and
                    # timeout cases; that is the behavior under test.
                    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                        connection.sendall(payload)
        except BaseException as error:  # surfaced by start()
            self.error = error
            self._ready.set()

    def start(self, path: Path) -> None:
        self.path = str(path)
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("server did not start")
        if self.error is not None:
            raise self.error

    def join(self) -> None:
        self._thread.join(10)
        if self._thread.is_alive():
            raise RuntimeError("server did not stop")
        if self.error is not None:
            raise self.error


@pytest.fixture()
def socket_path(monkeypatch):
    import uuid

    path = Path("/tmp") / f"obt-{uuid.uuid4().hex[:8]}.sock"
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(path))
    yield path
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def test_execute_code_sync_returns_success_response(socket_path):
    from openbrowser.daemon.thin_client import execute_code_sync

    server = OneShotServer({"id": 1, "success": True, "output": "42", "error": None})
    server.start(socket_path)
    response = execute_code_sync("print(42)")
    server.join()

    assert response is not None
    assert response.success is True
    assert response.output == "42"
    assert server.request == {"id": 1, "action": "execute", "code": "print(42)"}


def test_execute_code_sync_marks_reset_before(socket_path):
    from openbrowser.daemon.thin_client import execute_code_sync

    server = OneShotServer({"id": 1, "success": True, "output": "42", "error": None})
    server.start(socket_path)
    response = execute_code_sync("print(42)", reset_before=True)
    server.join()

    assert response is not None
    assert response.success is True
    assert server.request == {
        "id": 1,
        "action": "execute",
        "code": "print(42)",
        "reset_before": True,
    }


def test_execute_code_sync_returns_none_without_daemon(socket_path):
    from openbrowser.daemon.thin_client import execute_code_sync

    assert execute_code_sync("print(1)") is None


def test_execute_code_sync_timeout_is_a_typed_error(socket_path, monkeypatch):
    from openbrowser.daemon.thin_client import execute_code_sync

    monkeypatch.setenv("OPENBROWSER_READ_TIMEOUT", "0.2")
    server = OneShotServer({"success": True, "output": "late", "error": None}, delay=1.0)
    server.start(socket_path)
    response = execute_code_sync("print(1)")
    server.join()

    assert response is not None
    assert response.success is False
    assert response.error_code == "daemon_timeout"
    assert "0.2" in (response.error or "")


def test_execute_code_sync_connection_lost_is_a_typed_error(socket_path):
    from openbrowser.daemon.thin_client import execute_code_sync

    server = OneShotServer({"success": True}, close=True)
    server.start(socket_path)
    response = execute_code_sync("print(1)")
    server.join()

    assert response is not None
    assert response.success is False
    assert response.error_code == "daemon_connection_lost"


def test_execute_code_sync_invalid_json_is_a_typed_error(socket_path):
    from openbrowser.daemon.thin_client import execute_code_sync

    server = OneShotServer({}, raw=b"not-json\n")
    server.start(socket_path)
    response = execute_code_sync("print(1)")
    server.join()

    assert response is not None
    assert response.success is False
    assert response.error_code == "daemon_invalid_response"


def test_execute_code_sync_reads_large_output(socket_path):
    from openbrowser.daemon.thin_client import execute_code_sync

    output = "x" * 200_000
    server = OneShotServer({"success": True, "output": output, "error": None})
    server.start(socket_path)
    response = execute_code_sync("print(1)")
    server.join()

    assert response is not None
    assert response.output == output


def _run_cli(args: list[str], *, env: dict[str, str], timeout: int = 30) -> subprocess.CompletedProcess:
    merged = {**os.environ, "PYTHONPATH": str(ROOT / "src"), **env}
    return subprocess.run(
        [sys.executable, "-m", "openbrowser.cli_entry", *args],
        check=False,
        cwd=ROOT,
        env=merged,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_cli_entry_executes_warm_code_with_reset_before(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": "reset-thin", "error": None})
    server.start(socket_path)
    result = _run_cli(
        ["-c", 'print("reset-thin")', "--reset-before"],
        env={
            "OPENBROWSER_SOCKET": str(socket_path),
            "OPENBROWSER_SETUP_LOGGING": "false",
        },
    )
    server.join()

    assert result.returncode == 0, result.stderr
    assert "reset-thin" in result.stdout
    assert server.request is not None
    assert server.request.get("reset_before") is True


def test_direct_cli_module_accepts_reset_before(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": "direct-reset", "error": None})
    server.start(socket_path)
    result = subprocess.run(
        [sys.executable, "-m", "openbrowser.cli", "-c", "print(1)", "--reset-before"],
        check=False,
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "OPENBROWSER_SOCKET": str(socket_path),
            "OPENBROWSER_SETUP_LOGGING": "false",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    server.join()

    assert result.returncode == 0, result.stderr
    assert "direct-reset" in result.stdout
    assert server.request is not None
    assert server.request.get("reset_before") is True


def test_direct_cli_module_rejects_non_trailing_reset_before():
    result = subprocess.run(
        [sys.executable, "-m", "openbrowser.cli", "-c", "print(1)", "--reset-before", "--unknown"],
        check=False,
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "OPENBROWSER_SETUP_LOGGING": "false",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 2
    assert "unexpected arguments after -c CODE" in result.stderr


def test_cli_entry_rejects_reset_before_before_code():
    result = _run_cli(
        ["--reset-before", "-c", "print(1)"],
        env={"OPENBROWSER_SETUP_LOGGING": "false"},
    )

    assert result.returncode == 2
    assert "--reset-before must follow -c CODE" in result.stderr


def test_direct_cli_module_rejects_reset_before_before_code():
    result = subprocess.run(
        [sys.executable, "-m", "openbrowser.cli", "--reset-before", "-c", "print(1)"],
        check=False,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "OPENBROWSER_SETUP_LOGGING": "false"},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 2
    assert "--reset-before must follow -c CODE" in result.stderr


def test_cli_entry_executes_warm_code_without_loading_full_cli(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": "thin-path", "error": None})
    server.start(socket_path)
    result = _run_cli(
        ["-c", 'print("thin-path")'],
        env={
            "OPENBROWSER_SOCKET": str(socket_path),
            "OPENBROWSER_SETUP_LOGGING": "false",
            "PYTHONPROFILEIMPORTTIME": "1",
        },
    )
    server.join()

    assert result.returncode == 0, result.stderr
    assert "thin-path" in result.stdout
    # The fast path returns before the Click command tree is imported.
    assert "openbrowser.cli\n" not in result.stderr
    assert server.request is not None
    assert server.request.get("code") == 'print("thin-path")'


def test_execute_code_fast_path_starts_a_cold_daemon_without_loading_the_cli(monkeypatch):
    from types import SimpleNamespace

    from openbrowser import cli_entry
    from openbrowser.daemon import client as daemon_client
    from openbrowser.daemon import thin_client

    monkeypatch.setattr(thin_client, "execute_code_sync", lambda _code, **_kwargs: None)

    async def fake_execute(code: str, *, reset_before: bool = False):
        assert code == "print(1)"
        assert reset_before is True
        return SimpleNamespace(
            success=True,
            output="cold-path",
            error=None,
            error_code=None,
            hint=None,
        )

    monkeypatch.setattr(daemon_client, "execute_code_via_daemon", fake_execute)
    assert cli_entry._execute_code_fast_path(["openbrowser-ai", "-c", "print(1)", "--reset-before"]) is True


def test_execute_code_fast_path_declines_prefix_options(monkeypatch):
    from openbrowser import cli_entry
    from openbrowser.daemon import thin_client

    calls = []
    monkeypatch.setattr(thin_client, "execute_code_sync", lambda *_args, **_kwargs: calls.append(True))

    for options in (
        ["--cdp-url", "http://localhost:9222"],
        ["--headless"],
        ["--user-data-dir", "/tmp/profile"],
        ["--debug"],
    ):
        assert cli_entry._execute_code_fast_path(["openbrowser-ai", *options, "-c", "print(1)"]) is False
    assert calls == []


def test_cli_entry_rejects_browser_options_before_code():
    result = _run_cli(
        ["--cdp-url", "http://localhost:9222", "-c", "print(1)"],
        env={"OPENBROWSER_SETUP_LOGGING": "false"},
    )

    assert result.returncode == 2
    assert "does not accept options before the code" in result.stderr
    assert "--cdp-url" in result.stderr


def test_direct_cli_module_rejects_browser_options_before_code():
    result = subprocess.run(
        [sys.executable, "-m", "openbrowser.cli", "--cdp-url", "http://localhost:9222", "-c", "print(1)"],
        check=False,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "OPENBROWSER_SETUP_LOGGING": "false"},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 2
    assert "does not accept options before the code" in result.stderr
    assert "--cdp-url" in result.stderr


def test_execute_code_fast_path_declines_help_flags():
    from openbrowser import cli_entry

    assert cli_entry._execute_code_fast_path(["openbrowser-ai", "-c", "--help"]) is False
    assert cli_entry._execute_code_fast_path(["openbrowser-ai", "-c", "-h"]) is False


def test_cli_entry_runs_the_full_cli_when_the_fast_path_declines(monkeypatch):
    import sys

    from openbrowser import cli_entry

    calls: list[tuple[str, str | None]] = []

    def fake_run_module(name: str, run_name: str | None = None, alter_sys: bool = False) -> dict:
        calls.append((name, run_name))
        return {}

    monkeypatch.setattr(cli_entry.runpy, "run_module", fake_run_module)
    monkeypatch.setattr(cli_entry, "_execute_code_fast_path", lambda _argv: False)
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", "-c", "print(1)"])
    cli_entry.cli()
    assert calls == [("openbrowser.cli", "__main__")]


def test_daemon_force_stop_fast_path_uses_client(monkeypatch):
    from openbrowser import cli_entry
    from openbrowser.daemon.client import DaemonClient, DaemonResponse

    calls = []

    async def fake_force_stop(self):
        calls.append("force_stop")
        return DaemonResponse(success=True, output="Daemon force-stopped", error=None)

    monkeypatch.setattr(DaemonClient, "force_stop", fake_force_stop)
    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "force-stop"]) is True
    assert calls == ["force_stop"]


def test_daemon_stop_fast_path_uses_socket_helper(monkeypatch, capsys):
    from openbrowser import cli_entry

    calls = []

    def fake_request(request, timeout):
        calls.append((request, timeout))
        return {"success": True, "output": ""}

    monkeypatch.setattr(cli_entry, "_daemon_command_request", fake_request)
    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "stop"]) is True
    assert calls == [({"id": 1, "action": "stop"}, cli_entry._DAEMON_STATUS_TIMEOUT)]
    assert capsys.readouterr().out.strip() == "Daemon stopped"


def test_daemon_reset_fast_path_uses_socket_helper(monkeypatch, capsys):
    from openbrowser import cli_entry

    calls = []

    def fake_request(request, timeout):
        calls.append((request, timeout))
        return {"success": True, "output": ""}

    monkeypatch.setattr(cli_entry, "_daemon_command_request", fake_request)
    monkeypatch.setattr(cli_entry, "_daemon_read_timeout", lambda: 140.0)
    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "reset", "--prewarm"]) is True
    assert calls == [({"id": 1, "action": "reset", "prewarm": True}, 140.0)]
    assert capsys.readouterr().out.strip() == "Session reset"


def test_daemon_fast_path_skips_other_subcommands():
    from openbrowser import cli_entry

    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "status"]) is False


def test_cli_entry_version_fast_path():
    from importlib.metadata import version

    completed = subprocess.run(
        [sys.executable, "-m", "openbrowser.cli_entry", "--version"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == version("openbrowser-ai")
    assert "Usage:" not in completed.stdout


def test_cli_version_path_skips_click(monkeypatch, capsys):
    from importlib.metadata import version

    from openbrowser import cli_entry

    def fail_run_module(*args, **kwargs):
        raise AssertionError("the Click tree must not load for --version")

    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", "--version"])
    monkeypatch.setattr(cli_entry.runpy, "run_module", fail_run_module)
    cli_entry.cli()
    assert capsys.readouterr().out.strip() == version("openbrowser-ai")


def test_parse_daemon_reset_prewarm_accepts_only_exact_tail():
    import pytest

    from openbrowser.cli import parse_daemon_reset_prewarm

    assert parse_daemon_reset_prewarm(["reset"]) is False
    assert parse_daemon_reset_prewarm(["reset", "--prewarm"]) is True
    for args in (["reset", "--other"], ["reset", "--prewarm", "extra"], ["stop", "--prewarm"]):
        with pytest.raises(SystemExit) as excinfo:
            parse_daemon_reset_prewarm(args)
        assert excinfo.value.code == 2
