"""Daemon status fast path: socket protocol parity and import safety."""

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
    path = Path("/tmp") / f"obds-{uuid.uuid4().hex[:8]}.sock"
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


def test_daemon_status_fast_path_prints_success_output(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": '{"state": "ready"}', "error": None})
    server.start(socket_path)
    result = _run_cli(["daemon", "status"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '{"state": "ready"}'
    assert server.request == {"id": 1, "action": "status"}


def test_daemon_status_fast_path_handles_bare_daemon(socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": "status-line", "error": None})
    server.start(socket_path)
    result = _run_cli(["daemon"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "status-line"
    assert server.request == {"id": 1, "action": "status"}


def test_daemon_status_fast_path_not_running(tmp_path):
    result = _run_cli(
        ["daemon", "status"],
        env={"OPENBROWSER_SOCKET": str(tmp_path / "missing.sock")},
        cwd=tmp_path,
    )

    assert result.returncode == 1
    assert "Daemon not running" in result.stderr
    assert "Error code: daemon_not_running" in result.stderr
    assert "Traceback" not in result.stderr


def test_daemon_status_fast_path_prints_failure_payload(socket_path):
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
    result = _run_cli(["daemon", "status"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "daemon busy" in result.stderr
    assert "Error code: daemon_busy" in result.stderr
    assert "Hint: wait for the current operation" in result.stderr


def test_daemon_status_fast_path_timeout(socket_path, monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, "_DAEMON_STATUS_TIMEOUT", 0.2)
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(socket_path))
    server = OneShotServer({"success": True, "output": "late", "error": None}, delay=1.0)
    server.start(socket_path)
    with pytest.raises(SystemExit) as excinfo:
        cli_entry._daemon_status_fast_path(["openbrowser-ai", "daemon", "status"])
    server.join()

    assert excinfo.value.code == 1
    stderr = capsys.readouterr().err
    assert "Daemon did not respond within 0.2s" in stderr
    assert "Error code: daemon_timeout" in stderr
    assert "Hint: Run `openbrowser-ai daemon status` or `openbrowser-ai daemon doctor`." in stderr


def test_daemon_status_fast_path_connection_lost(socket_path):
    server = OneShotServer({"success": True}, close=True)
    server.start(socket_path)
    result = _run_cli(["daemon", "status"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "Daemon connection lost: Daemon closed the connection without responding" in result.stderr
    assert "Error code: daemon_connection_lost" in result.stderr
    assert "Check `openbrowser-ai daemon status` before retrying." in result.stderr


def test_daemon_status_fast_path_invalid_json(socket_path):
    server = OneShotServer(raw=b"not-json\n")
    server.start(socket_path)
    result = _run_cli(["daemon", "status"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "Invalid daemon response:" in result.stderr
    assert "Error code: daemon_invalid_response" in result.stderr


def test_daemon_status_fast_path_non_object_response(socket_path):
    server = OneShotServer(raw=b"[1, 2]\n")
    server.start(socket_path)
    result = _run_cli(["daemon", "status"], env={"OPENBROWSER_SOCKET": str(socket_path)})
    server.join()

    assert result.returncode == 1
    assert "Invalid daemon response: Daemon returned a non-object response" in result.stderr
    assert "Error code: daemon_invalid_response" in result.stderr


def test_daemon_status_fast_path_declines_other_commands():
    from openbrowser import cli_entry

    assert cli_entry._daemon_status_fast_path(["openbrowser-ai", "daemon", "list"]) is False
    assert cli_entry._daemon_status_fast_path(["openbrowser-ai", "daemon", "status", "--help"]) is False
    assert cli_entry._daemon_status_fast_path(["openbrowser-ai", "daemon", "stop"]) is False
    assert cli_entry._daemon_status_fast_path(["openbrowser-ai", "daemon", "status", "extra"]) is False


def test_daemon_status_fast_path_skips_heavy_imports(tmp_path):
    source = """
import json, sys
sys.argv = ["openbrowser-ai", "daemon", "status"]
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
"""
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


def test_daemon_status_request_constant_matches_json_wire_format():
    from openbrowser import cli_entry

    expected = json.dumps({"id": 1, "action": "status"}).encode() + b"\n"
    assert expected == cli_entry._DAEMON_STATUS_REQUEST


def test_daemon_status_fast_path_skips_json_re_enum_on_missing_socket(tmp_path):
    source = """
import sys
sys.argv = ["openbrowser-ai", "daemon", "status"]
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


def test_daemon_status_helpers_skip_json_on_missing_socket(tmp_path):
    source = """
import os, sys
os.environ["OPENBROWSER_SOCKET"] = sys.argv[1]
from openbrowser.cli_entry import _daemon_status_probe, _daemon_status_result
result = _daemon_status_result()
probe = _daemon_status_probe()
print(
    "@@RESULT",
    result.error_code,
    probe is None,
    "json" in sys.modules,
    "re" in sys.modules,
    "enum" in sys.modules,
    "socket" in sys.modules,
    "_socket" in sys.modules,
)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", source, str(tmp_path / "missing.sock")],
        check=False,
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBROWSER_SETUP_LOGGING": "false",
            "HOME": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1].split() == [
        "@@RESULT",
        "daemon_not_running",
        "True",
        "False",
        "False",
        "False",
        "False",
        "False",
    ]


@pytest.mark.parametrize(
    "environment",
    [
        {"OPENBROWSER_SOCKET": "/tmp/explicit-daemon.sock"},
        {"OPENBROWSER_SOCKET": "~/custom-daemon.sock"},
        {"OPENBROWSER_SOCKET": None, "home_kind": "short"},
        {"OPENBROWSER_SOCKET": None, "home_kind": "long"},
    ],
)
def test_daemon_socket_path_matches_daemon_helper(environment, tmp_path):
    home_kind = environment.pop("home_kind", None)
    if home_kind == "short":
        home = tmp_path / "home"
        home.mkdir()
        environment["HOME"] = str(home)
    elif home_kind == "long":
        home = tmp_path / ("h" * 80)
        home.mkdir()
        environment["HOME"] = str(home)
    source = """
import json
import openbrowser.cli_entry as entry
from openbrowser.daemon import get_socket_path
print(json.dumps({"cli": entry._daemon_socket_path(), "daemon": str(get_socket_path())}))
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        **{k: v for k, v in environment.items() if v is not None},
    }
    if environment.get("OPENBROWSER_SOCKET") is None:
        env.pop("OPENBROWSER_SOCKET", None)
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
    payload = json.loads(result.stdout.strip())
    assert payload["cli"] == payload["daemon"]
    if home_kind == "long":
        assert len(payload["cli"].encode()) <= 100


def test_find_dotenv_path_walks_up_without_importing_pathlib(tmp_path):
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    (tmp_path / ".env").write_text("OPENBROWSER_TEST=1\n", encoding="utf-8")
    source = """
import json
from openbrowser.cli_entry import _find_dotenv_path
print(json.dumps({"path": _find_dotenv_path(), "pathlib": "pathlib" in __import__("sys").modules}))
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
    }
    result = subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=nested,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip())
    assert payload["path"] == str(tmp_path / ".env")
    assert payload["pathlib"] is False


@pytest.mark.parametrize("args", [["daemon", "status"], ["daemon"]])
def test_daemon_status_fast_path_skips_socket_module_on_missing_socket(args, tmp_path):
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


def test_daemon_status_skips_dotenv_when_env_file_is_irrelevant(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENAI_API_KEY=unused\nDAYTONA_API_KEY=unused\n", encoding="utf-8")
    payload, result = _dotenv_probe(
        ["daemon", "status"],
        cwd=project,
        env={"OPENBROWSER_SOCKET": str(tmp_path / "missing.sock"), "HOME": str(tmp_path)},
    )
    assert payload == {"rc": 1, "dotenv": False}
    assert "Daemon not running" in result.stderr


def test_daemon_status_loads_dotenv_when_it_names_a_relevant_key(tmp_path, socket_path):
    project = tmp_path / "project"
    project.mkdir()
    server = OneShotServer({"id": 1, "success": True, "output": "state: ready", "error": None})
    server.start(socket_path)
    (project / ".env").write_text(f"OPENBROWSER_SOCKET={socket_path}\n", encoding="utf-8")
    try:
        payload, result = _dotenv_probe(
            ["daemon", "status"],
            cwd=project,
            env={"HOME": str(tmp_path)},
            drop=("OPENBROWSER_SOCKET",),
        )
    finally:
        server.join()
    assert payload == {"rc": 0, "dotenv": True}
    assert result.stdout.splitlines()[0] == "state: ready"
    assert server.request == {"id": 1, "action": "status"}
