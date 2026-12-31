"""Daemon stop/reset fast path: socket protocol parity and import safety."""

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
    path = Path("/tmp") / f"obdc-{uuid.uuid4().hex[:8]}.sock"
    yield path
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _run_cli(args: list[str], *, env: dict[str, str], cwd: str | Path | None = None) -> subprocess.CompletedProcess:
    merged = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        **env,
    }
    return subprocess.run(
        [sys.executable, "-m", "openbrowser.cli_entry", *args],
        check=False,
        cwd=str(cwd if cwd is not None else ROOT),
        env=merged,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_daemon_stop_fast_path_prints_default_output(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": "", "error": None})
    server.start(socket_path)
    result = _run_cli(["daemon", "stop"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Daemon stopped"
    assert server.request == {"id": 1, "action": "stop"}


def test_daemon_stop_fast_path_prints_server_output(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": "Stopped daemon 42", "error": None})
    server.start(socket_path)
    result = _run_cli(["daemon", "stop"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Stopped daemon 42"
    assert server.request == {"id": 1, "action": "stop"}


def test_daemon_reset_fast_path_request_and_output(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": "", "error": None})
    server.start(socket_path)
    result = _run_cli(["daemon", "reset"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Session reset"
    assert server.request == {"id": 1, "action": "reset"}


def test_daemon_reset_prewarm_fast_path_request(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": "Reset and warmed", "error": None})
    server.start(socket_path)
    result = _run_cli(["daemon", "reset", "--prewarm"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Reset and warmed"
    assert server.request == {"id": 1, "action": "reset", "prewarm": True}


def test_daemon_stop_fast_path_not_running(tmp_path):
    result = _run_cli(
        ["daemon", "stop"],
        env={"OPENBROWSER_SOCKET": str(tmp_path / "missing.sock")},
        cwd=tmp_path,
    )

    assert result.returncode == 1
    assert "Daemon not running" in result.stderr
    assert "Error code: daemon_not_running" in result.stderr
    assert "Traceback" not in result.stderr


def test_daemon_reset_fast_path_not_running(tmp_path):
    result = _run_cli(
        ["daemon", "reset"],
        env={"OPENBROWSER_SOCKET": str(tmp_path / "missing.sock")},
        cwd=tmp_path,
    )

    assert result.returncode == 1
    assert "Daemon not running" in result.stderr
    assert "Error code: daemon_not_running" in result.stderr
    assert "Traceback" not in result.stderr


def test_daemon_stop_fast_path_prints_failure_payload(socket_path):
    server = OneShotServer(
        {
            "id": 1,
            "success": False,
            "output": "",
            "error": "daemon busy",
            "error_code": "daemon_busy",
            "hint": "wait for the current operation",
        }
    )
    server.start(socket_path)
    result = _run_cli(["daemon", "stop"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "daemon busy" in result.stderr
    assert "Error code: daemon_busy" in result.stderr
    assert "Hint: wait for the current operation" in result.stderr


def test_daemon_reset_fast_path_prints_failure_payload(socket_path):
    server = OneShotServer(
        {
            "id": 1,
            "success": False,
            "output": "cannot reset while busy",
            "error": "reset rejected",
            "error_code": "daemon_busy",
            "hint": "wait for the current operation",
        }
    )
    server.start(socket_path)
    result = _run_cli(["daemon", "reset"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "cannot reset while busy" in result.stderr
    assert "Error code: daemon_busy" in result.stderr
    assert "Hint: wait for the current operation" in result.stderr


def test_daemon_stop_fast_path_timeout(socket_path, monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, "_DAEMON_STATUS_TIMEOUT", 0.2)
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    server = OneShotServer({"success": True, "output": "late", "error": None}, delay=1.0)
    server.start(socket_path)
    with pytest.raises(SystemExit) as excinfo:
        cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "stop"])
    server.join()

    assert excinfo.value.code == 1
    stderr = capsys.readouterr().err
    assert "Daemon did not respond within 0.2s" in stderr
    assert "Error code: daemon_timeout" in stderr
    assert "Hint: Run `openbrowser-ai daemon status` or `openbrowser-ai daemon doctor`." in stderr


def test_daemon_reset_fast_path_timeout(socket_path, monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, "_daemon_read_timeout", lambda: 0.2)
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    server = OneShotServer({"success": True, "output": "late", "error": None}, delay=1.0)
    server.start(socket_path)
    with pytest.raises(SystemExit) as excinfo:
        cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "reset"])
    server.join()

    assert excinfo.value.code == 1
    stderr = capsys.readouterr().err
    assert "Daemon did not respond within 0.2s" in stderr
    assert "Error code: daemon_timeout" in stderr


def test_daemon_read_timeout_matches_client(monkeypatch):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    for raw in ["", "0.2", "1.0", "12.5", "bogus"]:
        monkeypatch.setenv("OPENBROWSER_READ_TIMEOUT", raw)
        assert cli_entry._daemon_read_timeout() == client._read_timeout()


def test_daemon_stop_fast_path_connection_lost(socket_path):
    server = OneShotServer({"success": True}, close=True)
    server.start(socket_path)
    result = _run_cli(["daemon", "stop"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "Daemon connection lost: Daemon closed the connection without responding" in result.stderr
    assert "Error code: daemon_connection_lost" in result.stderr
    assert "Check `openbrowser-ai daemon status` before retrying." in result.stderr


def test_daemon_reset_fast_path_invalid_json(socket_path):
    server = OneShotServer(raw=b"not-json\n")
    server.start(socket_path)
    result = _run_cli(["daemon", "reset"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "Invalid daemon response:" in result.stderr
    assert "Error code: daemon_invalid_response" in result.stderr


def test_daemon_stop_fast_path_non_object_response(socket_path):
    server = OneShotServer(raw=b"[1, 2]\n")
    server.start(socket_path)
    result = _run_cli(["daemon", "stop"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "Invalid daemon response: Daemon returned a non-object response" in result.stderr
    assert "Error code: daemon_invalid_response" in result.stderr


def test_daemon_control_fast_path_declines_other_commands():
    from openbrowser import cli_entry

    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "status"]) is False
    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "stop", "--help"]) is False
    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "reset", "--prewarm", "extra"]) is False
    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "stop", "extra"]) is False
    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", "start"]) is False


@pytest.mark.parametrize("args", [["daemon", "stop"], ["daemon", "reset"], ["daemon", "reset", "--prewarm"]])
def test_daemon_control_fast_path_skips_heavy_imports(args, tmp_path):
    source = """
import json, sys
sys.argv = ["openbrowser-ai"] + json.loads(ARGS_JSON)
from openbrowser.cli_entry import cli
rc = 0
try:
    cli()
except SystemExit as exc:
    rc = exc.code
tracked = {
    name: name in sys.modules
    for name in (
        "asyncio",
        "click",
        "dotenv",
        "inspect",
        "pathlib",
        "psutil",
        "openbrowser.daemon",
        "openbrowser.daemon.client",
        "openbrowser.daemon.diagnostics",
    )
}
print("@@RESULT " + json.dumps({"rc": rc, "tracked": tracked}))
""".replace("ARGS_JSON", repr(json.dumps(args)))
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        "OPENBROWSER_SOCKET": str(tmp_path / "missing.sock"),
    }
    result = subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.splitlines()[-1][len("@@RESULT ") :])
    assert payload["rc"] == 1
    assert payload["tracked"] == {name: False for name in payload["tracked"]}


@pytest.mark.parametrize("args", [["daemon", "stop"], ["daemon", "reset"], ["daemon", "reset", "--prewarm"]])
def test_daemon_control_fast_path_skips_json_re_enum_on_missing_socket(args, tmp_path):
    source = f"""
import sys
sys.argv = ["openbrowser-ai", *{args!r}]
from openbrowser.cli_entry import cli
rc = 0
try:
    cli()
except SystemExit as exc:
    rc = exc.code
print("@@RESULT", rc, "json" in sys.modules, "re" in sys.modules, "enum" in sys.modules)
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        "OPENBROWSER_SOCKET": str(tmp_path / "missing.sock"),
        "HOME": str(tmp_path),
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", source],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1].split() == ["@@RESULT", "1", "False", "False", "False"]


@pytest.mark.parametrize("args", [["daemon", "stop"], ["daemon", "reset"], ["daemon", "reset", "--prewarm"]])
def test_daemon_control_fast_path_skips_socket_module_on_missing_socket(args, tmp_path):
    source = f"""
import sys
sys.argv = ["openbrowser-ai", *{args!r}]
from openbrowser.cli_entry import cli
rc = 0
try:
    cli()
except SystemExit as exc:
    rc = exc.code
print("@@RESULT", rc, "socket" in sys.modules, "_socket" in sys.modules)
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        "OPENBROWSER_SOCKET": str(tmp_path / "missing.sock"),
        "HOME": str(tmp_path),
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", source],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1].split() == ["@@RESULT", "1", "False", "False"]


DOTENV_PROBE = """
import json, sys
sys.argv = ["openbrowser-ai", *json.loads(sys.argv[1])]
from openbrowser.cli_entry import cli
rc = 0
try:
    cli()
except SystemExit as error:
    rc = int(error.code or 0)
print("@@" + json.dumps({"rc": rc, "dotenv": "dotenv" in sys.modules}))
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
        [sys.executable, "-B", "-c", DOTENV_PROBE, json.dumps(args)],
        check=False,
        cwd=str(cwd),
        env=merged,
        capture_output=True,
        text=True,
        timeout=30,
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("@@"))
    return json.loads(line[2:]), result


@pytest.mark.parametrize("args", [["daemon", "stop"], ["daemon", "reset"], ["daemon", "reset", "--prewarm"]])
def test_daemon_control_skips_dotenv_when_env_file_is_irrelevant(args, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENAI_API_KEY=unused\nDAYTONA_API_KEY=unused\n", encoding="utf-8")
    payload, result = _dotenv_probe(
        args,
        cwd=project,
        env={"OPENBROWSER_SOCKET": str(tmp_path / "missing.sock"), "HOME": str(tmp_path)},
    )
    assert payload == {"rc": 1, "dotenv": False}
    assert "Daemon not running" in result.stderr


def test_daemon_stop_skips_dotenv_for_read_timeout_only_env(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENBROWSER_READ_TIMEOUT=3\n", encoding="utf-8")
    payload, _ = _dotenv_probe(
        ["daemon", "stop"],
        cwd=project,
        env={"OPENBROWSER_SOCKET": str(tmp_path / "missing.sock"), "HOME": str(tmp_path)},
    )
    assert payload == {"rc": 1, "dotenv": False}


@pytest.mark.parametrize("args", [["daemon", "reset"], ["daemon", "reset", "--prewarm"]])
def test_daemon_reset_loads_dotenv_for_read_timeout_key(args, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENBROWSER_READ_TIMEOUT=3\n", encoding="utf-8")
    payload, _ = _dotenv_probe(
        args,
        cwd=project,
        env={"OPENBROWSER_SOCKET": str(tmp_path / "missing.sock"), "HOME": str(tmp_path)},
    )
    assert payload == {"rc": 1, "dotenv": True}


@pytest.mark.parametrize("args", [["reset"], ["reset", "--prewarm"]])
def test_daemon_reset_reads_read_timeout_from_dotenv(args, tmp_path, monkeypatch):
    from openbrowser import cli_entry

    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENBROWSER_READ_TIMEOUT=3\n", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.delenv("OPENBROWSER_READ_TIMEOUT", raising=False)
    seen: dict[str, object] = {}

    def fake_request(request, timeout):
        seen["request"] = request
        seen["timeout"] = timeout
        return {"success": True, "output": "Session reset"}

    monkeypatch.setattr(cli_entry, "_daemon_command_request", fake_request)
    assert cli_entry._daemon_stop_fast_path(["openbrowser-ai", "daemon", *args]) is True
    assert seen["timeout"] == 3.0


def test_daemon_stop_loads_dotenv_socket_and_stops(tmp_path, socket_path):
    project = tmp_path / "project"
    project.mkdir()
    server = OneShotServer({"id": 1, "success": True, "output": "Daemon stopped", "error": None})
    server.start(socket_path)
    (project / ".env").write_text(f"OPENBROWSER_SOCKET={socket_path}\n", encoding="utf-8")
    try:
        payload, result = _dotenv_probe(
            ["daemon", "stop"],
            cwd=project,
            env={"HOME": str(tmp_path)},
            drop=("OPENBROWSER_SOCKET",),
        )
    finally:
        server.join()
    assert payload == {"rc": 0, "dotenv": True}
    assert result.stdout.splitlines()[0] == "Daemon stopped"
    assert server.request == {"id": 1, "action": "stop"}


def test_daemon_dotenv_key_tuples_track_consumed_environment():
    from openbrowser import cli_entry

    assert {"OPENBROWSER_SOCKET", "HOME", "TMPDIR", "TEMP", "TMP"} <= set(cli_entry._DAEMON_RESULT_DOTENV_KEYS)
    assert "OPENBROWSER_READ_TIMEOUT" not in cli_entry._DAEMON_RESULT_DOTENV_KEYS
    assert "OPENBROWSER_READ_TIMEOUT" in cli_entry._DAEMON_CONTROL_DOTENV_KEYS
