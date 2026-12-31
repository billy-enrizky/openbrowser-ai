"""Daemon ensure fast path: stdlib status probe, headed notice, and fallback."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MATCHING_OUTPUT = json.dumps({"profile": {"headless": True}})
HEADED_OUTPUT = json.dumps({"profile": {"headless": False}})
HEADED_NOTICE = (
    "The daemon is running headed, so a visible browser window opens on first use. "
    "Set OPENBROWSER_HEADLESS=true and run `openbrowser-ai daemon restart` to hide it."
)


class OneShotServer:
    """Serve exactly one line-delimited JSON request on a Unix socket."""

    def __init__(
        self,
        response: object | None = None,
        *,
        raw: bytes | None = None,
        delay: float = 0.0,
        close: bool = False,
    ):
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
def socket_path():
    path = Path("/tmp") / f"obes-{uuid.uuid4().hex[:8]}.sock"
    yield path
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _run_cli(
    args: list[str],
    *,
    env: dict[str, str],
    drop: tuple[str, ...] = (),
    cwd: str | Path | None = None,
) -> subprocess.CompletedProcess:
    merged = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
    }
    for key in drop:
        merged.pop(key, None)
    merged.update(env)
    return subprocess.run(
        [sys.executable, "-m", "openbrowser.cli_entry", *args],
        check=False,
        cwd=str(cwd if cwd is not None else ROOT),
        env=merged,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _run_probe_script(script: str, *, env: dict[str, str]) -> subprocess.CompletedProcess:
    merged = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        **env,
    }
    return subprocess.run(
        [sys.executable, "-B", "-c", script],
        check=False,
        cwd=str(ROOT),
        env=merged,
        capture_output=True,
        text=True,
        timeout=30,
    )


class FakeClient:
    """Async client stand-in that records the fallback calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []


def test_ensure_probe_matches_without_importing_the_client(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": MATCHING_OUTPUT, "error": None})
    server.start(socket_path)
    script = (
        "import sys\n"
        "sys.argv = ['openbrowser-ai', 'daemon', 'ensure']\n"
        "from openbrowser import cli_entry\n"
        "cli_entry.cli()\n"
        "print('client_loaded=' + str('openbrowser.daemon.client' in sys.modules))\n"
    )
    result = _run_probe_script(script, env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 0, result.stderr
    assert "Daemon already matches the requested configuration" in result.stdout
    assert "client_loaded=False" in result.stdout
    assert server.request == {"id": 1, "action": "status"}


def test_ensure_probe_match_prints_the_headed_notice(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": HEADED_OUTPUT, "error": None})
    server.start(socket_path)
    result = _run_cli(
        ["daemon", "ensure"],
        env={"OPENBROWSER_SOCKET": str(socket_path)},
        drop=("OPENBROWSER_HEADLESS",),
    )
    server.join()

    assert result.returncode == 0, result.stderr
    assert "Daemon already matches the requested configuration" in result.stdout
    assert f"Warning: {HEADED_NOTICE}" in result.stderr


def test_ensure_probe_headless_daemon_has_no_notice(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": MATCHING_OUTPUT, "error": None})
    server.start(socket_path)
    result = _run_cli(["daemon", "ensure"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_ensure_probe_mismatch_falls_back_to_the_client(socket_path, monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    calls: list[str] = []

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(success=True, output=HEADED_OUTPUT, error=None)

        async def force_stop(self):
            calls.append("force_stop")
            return client.DaemonResponse(success=True, output="stopped", error=None)

        async def _start_daemon(self):
            calls.append("start")

    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    monkeypatch.setenv("OPENBROWSER_HEADLESS", "true")
    for key in ("OPENBROWSER_USER_DATA_DIR", "OPENBROWSER_DAEMON_PROFILE_DIR", "OPENBROWSER_DAEMON_PROFILE_ISOLATION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, "_load_dotenv_if_present", lambda keys=None: None)
    monkeypatch.setattr(client, "DaemonClient", FakeClient)
    server = OneShotServer({"id": 1, "success": True, "output": HEADED_OUTPUT, "error": None})
    server.start(socket_path)

    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure"]) is True
    server.join()

    assert calls == ["force_stop", "start"]
    assert "configuration differs; restarting" in capsys.readouterr().out


def test_ensure_probe_unsuccessful_status_falls_back(socket_path, monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    calls: list[str] = []

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(success=True, output=MATCHING_OUTPUT, error=None)

        async def _start_daemon(self):
            calls.append("start")

    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    for key in ("OPENBROWSER_USER_DATA_DIR", "OPENBROWSER_DAEMON_PROFILE_DIR", "OPENBROWSER_DAEMON_PROFILE_ISOLATION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, "_load_dotenv_if_present", lambda keys=None: None)
    monkeypatch.setattr(client, "DaemonClient", FakeClient)
    server = OneShotServer({"id": 1, "success": False, "output": "", "error": "busy", "error_code": "daemon_busy"})
    server.start(socket_path)

    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure"]) is True
    server.join()

    assert "already matches" in capsys.readouterr().out


@pytest.mark.parametrize("raw", [b"not-json\n", b"[]\n", b""])
def test_ensure_probe_bad_payload_falls_back(socket_path, monkeypatch, capsys, raw):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(success=True, output=MATCHING_OUTPUT, error=None)

    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    for key in ("OPENBROWSER_USER_DATA_DIR", "OPENBROWSER_DAEMON_PROFILE_DIR", "OPENBROWSER_DAEMON_PROFILE_ISOLATION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, "_load_dotenv_if_present", lambda keys=None: None)
    monkeypatch.setattr(client, "DaemonClient", FakeClient)
    server = OneShotServer(raw=raw)
    server.start(socket_path)

    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure"]) is True
    server.join()

    assert "already matches" in capsys.readouterr().out


def test_ensure_probe_missing_socket_falls_back(tmp_path, monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(success=True, output=MATCHING_OUTPUT, error=None)

    monkeypatch.setenv("OPENBROWSER_SOCKET", str(tmp_path / "missing.sock"))
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    for key in ("OPENBROWSER_USER_DATA_DIR", "OPENBROWSER_DAEMON_PROFILE_DIR", "OPENBROWSER_DAEMON_PROFILE_ISOLATION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, "_load_dotenv_if_present", lambda keys=None: None)
    monkeypatch.setattr(client, "DaemonClient", FakeClient)

    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure"]) is True
    assert "already matches" in capsys.readouterr().out


def test_ensure_probe_timeout_falls_back(socket_path, monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(success=True, output=MATCHING_OUTPUT, error=None)

    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    for key in ("OPENBROWSER_USER_DATA_DIR", "OPENBROWSER_DAEMON_PROFILE_DIR", "OPENBROWSER_DAEMON_PROFILE_ISOLATION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, "_load_dotenv_if_present", lambda keys=None: None)
    monkeypatch.setattr(cli_entry, "_DAEMON_STATUS_TIMEOUT", 0.2)
    monkeypatch.setattr(client, "DaemonClient", FakeClient)
    server = OneShotServer({"id": 1, "success": True, "output": MATCHING_OUTPUT, "error": None}, delay=1.0)
    server.start(socket_path)

    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure"]) is True
    server.join()

    assert "already matches" in capsys.readouterr().out


def test_ensure_probe_connection_lost_falls_back(socket_path, monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(success=True, output=MATCHING_OUTPUT, error=None)

    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    for key in ("OPENBROWSER_USER_DATA_DIR", "OPENBROWSER_DAEMON_PROFILE_DIR", "OPENBROWSER_DAEMON_PROFILE_ISOLATION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, "_load_dotenv_if_present", lambda keys=None: None)
    monkeypatch.setattr(client, "DaemonClient", FakeClient)
    server = OneShotServer({"success": True}, close=True)
    server.start(socket_path)

    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure"]) is True
    server.join()

    assert "already matches" in capsys.readouterr().out


def test_ensure_fast_path_declines_other_daemon_commands():
    from openbrowser import cli_entry

    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "status"]) is False
    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure", "--help"]) is False


DOTENV_PROBE = """
import json, sys
sys.argv = ["openbrowser-ai", "daemon", "ensure"]
from openbrowser.cli_entry import cli
rc = 0
try:
    cli()
except SystemExit as error:
    rc = int(error.code or 0)
print("@@" + json.dumps({
    "rc": rc,
    "dotenv": "dotenv" in sys.modules,
    "client": "openbrowser.daemon.client" in sys.modules,
}))
"""


def _dotenv_probe(
    args: list[str], *, cwd: Path, env: dict[str, str], drop: tuple[str, ...] = ()
) -> tuple[dict, subprocess.CompletedProcess]:
    merged = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        **env,
    }
    for name in drop:
        merged.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-B", "-c", DOTENV_PROBE],
        check=False,
        cwd=str(cwd),
        env=merged,
        capture_output=True,
        text=True,
        timeout=30,
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("@@"))
    return json.loads(line[2:]), result


def test_ensure_probe_skips_dotenv_when_env_file_is_irrelevant(tmp_path, socket_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENAI_API_KEY=unused\nDAYTONA_API_KEY=unused\n", encoding="utf-8")
    server = OneShotServer({"id": 1, "success": True, "output": MATCHING_OUTPUT, "error": None})
    server.start(socket_path)
    try:
        payload, result = _dotenv_probe(
            [],
            cwd=project,
            env={"OPENBROWSER_SOCKET": str(socket_path), "HOME": str(tmp_path), "OPENBROWSER_HEADLESS": "true"},
            drop=(
                "OPENBROWSER_USER_DATA_DIR",
                "OPENBROWSER_DAEMON_PROFILE_DIR",
                "OPENBROWSER_DAEMON_PROFILE_ISOLATION",
            ),
        )
    finally:
        server.join()
    assert payload == {"rc": 0, "dotenv": False, "client": False}
    assert "Daemon already matches the requested configuration" in result.stdout
    assert server.request == {"id": 1, "action": "status"}


def test_ensure_probe_reads_headless_from_dotenv(tmp_path, socket_path, monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENBROWSER_HEADLESS=true\n", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    for key in ("OPENBROWSER_USER_DATA_DIR", "OPENBROWSER_DAEMON_PROFILE_DIR", "OPENBROWSER_DAEMON_PROFILE_ISOLATION"):
        monkeypatch.delenv(key, raising=False)
    calls: list[str] = []

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(success=True, output=HEADED_OUTPUT, error=None)

        async def force_stop(self):
            calls.append("force_stop")
            return client.DaemonResponse(success=True, output="stopped", error=None)

        async def _start_daemon(self):
            calls.append("start")

    monkeypatch.setattr(client, "DaemonClient", FakeClient)
    server = OneShotServer({"id": 1, "success": True, "output": HEADED_OUTPUT, "error": None})
    server.start(socket_path)
    try:
        assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure"]) is True
    finally:
        server.join()
    assert calls == ["force_stop", "start"]
    assert "configuration differs; restarting" in capsys.readouterr().out


def test_ensure_fallback_loads_full_dotenv(tmp_path, monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    project = tmp_path / "project"
    project.mkdir()
    marker = "OPENBROWSER_TEST_FALLBACK_MARKER"
    (project / ".env").write_text(f"{marker}=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.delenv(marker, raising=False)
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(tmp_path / "missing.sock"))
    monkeypatch.delenv("OPENBROWSER_HEADLESS", raising=False)
    for key in ("OPENBROWSER_USER_DATA_DIR", "OPENBROWSER_DAEMON_PROFILE_DIR", "OPENBROWSER_DAEMON_PROFILE_ISOLATION"):
        monkeypatch.delenv(key, raising=False)

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(success=True, output=MATCHING_OUTPUT, error=None)

    monkeypatch.setattr(client, "DaemonClient", FakeClient)
    assert cli_entry._daemon_ensure_fast_path(["openbrowser-ai", "daemon", "ensure"]) is True
    assert os.environ.get(marker) == "from-dotenv"
    assert "already matches" in capsys.readouterr().out


def test_ensure_dotenv_key_tuple_covers_probe_environment():
    from openbrowser import cli_entry

    assert set(cli_entry._DAEMON_ENSURE_DOTENV_KEYS) == {
        "OPENBROWSER_SOCKET",
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "OPENBROWSER_HEADLESS",
        "OPENBROWSER_USER_DATA_DIR",
        "OPENBROWSER_DAEMON_PROFILE_DIR",
        "OPENBROWSER_DAEMON_PROFILE_ISOLATION",
    }
