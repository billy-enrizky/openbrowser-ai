"""Daemon list and doctor fast paths: heavy-path parity and import safety."""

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
    """Serve line-delimited JSON status responses on a Unix socket."""

    def __init__(self, response: object | None = None, *, raw: bytes | None = None):
        self.response = response
        self.raw = raw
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
    path = Path("/tmp") / f"obld-{uuid.uuid4().hex[:8]}.sock"
    yield path
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _env(home: Path, socket: str) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
        "HOME": str(home),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "OPENBROWSER_SOCKET": socket,
    }


def _run(
    module: str, args: list[str], *, home: Path, socket: str, cwd: Path | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", "-m", module, *args],
        check=False,
        cwd=str(cwd or ROOT),
        env=_env(home, socket),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _pair(
    args: list[str], *, home: Path, socket: str, cwd: Path | None = None
) -> tuple[subprocess.CompletedProcess, subprocess.CompletedProcess]:
    heavy = _run("openbrowser.cli", args, home=home, socket=socket, cwd=cwd)
    fast = _run("openbrowser.cli_entry", args, home=home, socket=socket, cwd=cwd)
    return heavy, fast


def test_daemon_list_prints_running_socket_json(tmp_path, socket_path):
    server = OneShotServer({"id": 1, "success": True, "output": '{"state": "ready"}', "error": None})
    server.start(socket_path)
    result = _run("openbrowser.cli_entry", ["daemon", "list"], home=tmp_path, socket=str(socket_path))
    server.join()

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["sockets"] == [
        {
            "socket": str(socket_path),
            "running": True,
            "status": {"state": "ready"},
            "error": None,
            "error_code": None,
        }
    ]
    assert isinstance(payload["processes"], list)
    assert server.request == {"id": 1, "action": "status"}


def test_daemon_list_reports_unreachable_socket(tmp_path, socket_path):
    result = _run("openbrowser.cli_entry", ["daemon", "list"], home=tmp_path, socket=str(socket_path))

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["sockets"] == [
        {
            "socket": str(socket_path),
            "running": False,
            "status": None,
            "error": "Daemon not running",
            "error_code": "daemon_not_running",
        }
    ]


def test_daemon_list_socket_candidates_match_heavy_path(tmp_path):
    daemon_dir = tmp_path / ".openbrowser"
    daemon_dir.mkdir()
    (daemon_dir / "daemon.sock").write_text("")
    (daemon_dir / "one.sock").write_text("")
    (daemon_dir / "one.pid").write_text("123")
    (daemon_dir / ".hidden.sock").write_text("")
    (daemon_dir / ".hidden.pid").write_text("123")
    (daemon_dir / ".sock").write_text("")
    (daemon_dir / ".sock.pid").write_text("123")
    (daemon_dir / "unrelated.sock").write_text("")
    override = tmp_path / "override.sock"

    heavy, fast = _pair(["daemon", "list"], home=tmp_path, socket=str(override))

    assert heavy.returncode == fast.returncode == 0
    assert heavy.stderr == fast.stderr
    heavy_payload = json.loads(heavy.stdout)
    fast_payload = json.loads(fast.stdout)
    # `processes` lists machine-wide daemon processes, and a test in a parallel
    # worker can start or stop one between the two runs, so compare the
    # deterministic socket payload exactly and the processes list by shape.
    assert isinstance(heavy_payload.pop("processes"), list)
    assert isinstance(fast_payload.pop("processes"), list)
    assert heavy_payload == fast_payload
    payload = fast_payload
    sockets = [row["socket"] for row in payload["sockets"]]
    assert str(override) in sockets
    assert str(daemon_dir / "daemon.sock") in sockets
    assert str(daemon_dir / "one.sock") in sockets
    assert str(daemon_dir / ".hidden.sock") in sockets
    assert str(daemon_dir / ".sock") in sockets
    assert str(daemon_dir / "unrelated.sock") not in sockets


def test_daemon_list_socket_candidates_match_heavy_path_for_filename_override(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "selected.sock").write_text("")
    (project / "sibling.sock").write_text("")
    (project / "sibling.pid").write_text("123")
    (project / "unrelated.sock").write_text("")

    heavy, fast = _pair(["daemon", "list"], home=tmp_path, socket="selected.sock", cwd=project)

    assert heavy.returncode == fast.returncode == 0
    assert heavy.stderr == fast.stderr
    heavy_payload = json.loads(heavy.stdout)
    fast_payload = json.loads(fast.stdout)
    assert isinstance(heavy_payload.pop("processes"), list)
    assert isinstance(fast_payload.pop("processes"), list)
    assert heavy_payload == fast_payload
    sockets = [row["socket"] for row in fast_payload["sockets"]]
    assert "selected.sock" in sockets
    assert "sibling.sock" in sockets
    assert "unrelated.sock" not in sockets


def _run_with_server(module: str, args: list[str], reply: object, tmp_path: Path, socket_path: Path):
    server = OneShotServer(reply)
    server.start(socket_path)
    try:
        return _run(module, args, home=tmp_path, socket=str(socket_path))
    finally:
        server.join()
        with contextlib.suppress(FileNotFoundError):
            socket_path.unlink()


@pytest.mark.parametrize(
    "reply",
    [
        {"id": 1, "success": True, "output": '{"state": "ready", "browser": "ok"}', "error": None},
        {"id": 1, "success": True, "output": '{"state": "starting"}', "error": None},
        {"id": 1, "success": False, "output": "", "error": "boom", "error_code": "daemon_busy", "hint": "retry"},
        {"id": 1, "success": True, "output": "not-json", "error": None},
        {
            "id": 1,
            "success": True,
            "output": json.dumps(
                {
                    "state": "starting",
                    "label": "caf\u00e9 \u0000 \U0001f600",
                    "nested": {"items": [1, 2.5, None, True]},
                }
            ),
            "error": None,
        },
    ],
)
def test_daemon_doctor_matches_heavy_path_for_live_daemon(tmp_path, socket_path, reply):
    heavy = _run_with_server("openbrowser.cli", ["daemon", "doctor"], reply, tmp_path, socket_path)
    fast = _run_with_server("openbrowser.cli_entry", ["daemon", "doctor"], reply, tmp_path, socket_path)

    assert (heavy.returncode, heavy.stdout, heavy.stderr) == (fast.returncode, fast.stdout, fast.stderr)


def test_daemon_doctor_matches_heavy_path_without_daemon_and_with_files(tmp_path, socket_path):
    pid_path = socket_path.with_suffix(".pid")
    log_path = socket_path.with_suffix(".log")
    pid_path.write_text("4321\n")
    log_path.write_text("\n".join(f"line {i}" for i in range(20)) + "\n")
    try:
        heavy, fast = _pair(["daemon", "doctor"], home=tmp_path, socket=str(socket_path))
    finally:
        with contextlib.suppress(FileNotFoundError):
            pid_path.unlink()
            log_path.unlink()

    assert (heavy.returncode, heavy.stdout, heavy.stderr) == (fast.returncode, fast.stdout, fast.stderr)
    report = json.loads(fast.stdout)
    assert report["healthy"] is False
    assert report["status_error"] == "Daemon not running"
    assert report["error_code"] == "daemon_not_running"
    assert report["pid_file"] == {"path": str(pid_path), "exists": True, "pid": 4321}
    assert report["log"]["path"] == str(log_path)
    assert report["log"]["tail"] == "\n".join(f"line {i}" for i in range(5, 20))


def test_daemon_doctor_ready_daemon_ok_with_log_tail(tmp_path, socket_path):
    log_path = socket_path.with_suffix(".log")
    log_path.write_text("a\nb\n")
    try:
        result = _run_with_server(
            "openbrowser.cli_entry",
            ["daemon", "doctor"],
            {"id": 1, "success": True, "output": '{"state": "ready"}', "error": None},
            tmp_path,
            socket_path,
        )
    finally:
        with contextlib.suppress(FileNotFoundError):
            log_path.unlink()

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["healthy"] is True
    assert report["status"] == {"state": "ready"}
    assert report["socket"]["exists"] is True
    assert report["log"]["tail"] == "a\nb"


def test_daemon_doctor_declines_on_windows(monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setattr(os, "name", "nt")
    assert cli_entry._daemon_doctor_fast_path(["openbrowser-ai", "daemon", "doctor"]) is False


def test_daemon_list_declines_on_windows(monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setattr(os, "name", "nt")
    assert cli_entry._daemon_list_fast_path(["openbrowser-ai", "daemon", "list"]) is False


def test_daemon_list_and_doctor_fast_paths_decline_other_commands():
    from openbrowser import cli_entry

    assert cli_entry._daemon_list_fast_path(["openbrowser-ai", "daemon", "doctor"]) is False
    assert cli_entry._daemon_list_fast_path(["openbrowser-ai", "daemon", "list", "extra"]) is False
    assert cli_entry._daemon_list_fast_path(["openbrowser-ai", "daemon", "list", "--help"]) is False
    assert cli_entry._daemon_doctor_fast_path(["openbrowser-ai", "daemon", "list"]) is False
    assert cli_entry._daemon_doctor_fast_path(["openbrowser-ai", "daemon", "doctor", "extra"]) is False
    assert cli_entry._daemon_doctor_fast_path(["openbrowser-ai", "daemon", "doctor", "--help"]) is False


HEAVY_PROBE = (
    "import json, sys\n"
    "args = json.loads(sys.argv[1])\n"
    "tracked = json.loads(sys.argv[2])\n"
    "sys.argv = ['openbrowser-ai', *args]\n"
    "from openbrowser.cli_entry import cli\n"
    "rc = 0\n"
    "try:\n"
    "    cli()\n"
    "except SystemExit as error:\n"
    "    rc = int(error.code or 0)\n"
    "print('@@' + json.dumps({'rc': rc, 'heavy': sorted(name for name in tracked if name in sys.modules)}))\n"
)
TRACKED = [
    "asyncio",
    "click",
    "dotenv",
    "pydantic",
    "openbrowser.cli",
    "openbrowser.daemon",
    "openbrowser.logging_config",
]


def test_daemon_doctor_fast_path_loads_no_heavy_modules(tmp_path, socket_path):
    env = _env(tmp_path, str(socket_path))
    result = subprocess.run(
        [sys.executable, "-B", "-c", HEAVY_PROBE, json.dumps(["daemon", "doctor"]), json.dumps(TRACKED)],
        check=False,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("@@"))
    payload = json.loads(line[2:])
    assert payload["heavy"] == []
    assert payload["rc"] == 1


def test_daemon_list_fast_path_skips_asyncio_and_dotenv(tmp_path, socket_path):
    env = _env(tmp_path, str(socket_path))
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-B", "-c", HEAVY_PROBE, json.dumps(["daemon", "list"]), json.dumps(TRACKED)],
        check=False,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("@@"))
    payload = json.loads(line[2:])
    assert payload["rc"] == 0
    assert "asyncio" not in payload["heavy"]
    assert "dotenv" not in payload["heavy"]
    assert "openbrowser.cli" not in payload["heavy"]


LIGHT_PROBE = (
    "import contextlib, io, json, sys\n"
    "args = json.loads(sys.argv[1])\n"
    "tracked = json.loads(sys.argv[2])\n"
    "sys.argv = ['openbrowser-ai', *args]\n"
    "from openbrowser.cli_entry import cli\n"
    "rc = 0\n"
    "out = io.StringIO()\n"
    "try:\n"
    "    with contextlib.redirect_stdout(out):\n"
    "        cli()\n"
    "except SystemExit as error:\n"
    "    rc = int(error.code or 0)\n"
    "processes = None\n"
    "try:\n"
    "    payload = json.loads(out.getvalue())\n"
    "except ValueError:\n"
    "    payload = None\n"
    "if isinstance(payload, dict) and isinstance(payload.get('processes'), list):\n"
    "    processes = len(payload['processes'])\n"
    "report = {\n"
    "    'rc': rc,\n"
    "    'loaded': sorted(name for name in tracked if name in sys.modules),\n"
    "    'processes': processes,\n"
    "}\n"
    "print('@@' + json.dumps(report))\n"
)


def _light(args: list[str], tracked: list[str], *, cwd: Path, env: dict[str, str]) -> dict:
    result = subprocess.run(
        [sys.executable, "-B", "-c", LIGHT_PROBE, json.dumps(args), json.dumps(tracked)],
        check=False,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("@@"))
    return json.loads(line[2:])


def test_daemon_list_skips_dotenv_and_socket_when_env_file_is_irrelevant(tmp_path, socket_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENAI_API_KEY=unused\n", encoding="utf-8")
    env = _env(tmp_path, str(socket_path))
    payload = _light(["daemon", "list"], ["dotenv", "psutil", "socket", "_socket"], cwd=project, env=env)
    assert payload["rc"] == 0
    assert "dotenv" not in payload["loaded"]
    # A daemon subprocess started by another test in a parallel worker sends
    # daemon list through psutil, and psutil imports socket. Without one, the
    # fast path must not import the socket package. The builtin _socket is
    # only allowed once the macOS row path resolves a daemon to probe.
    if "psutil" not in payload["loaded"]:
        assert "socket" not in payload["loaded"]
        if not payload["processes"]:
            assert "_socket" not in payload["loaded"]


def test_daemon_list_loads_dotenv_when_it_names_a_relevant_key(tmp_path, socket_path):
    project = tmp_path / "project"
    project.mkdir()
    server = OneShotServer({"id": 1, "success": True, "output": '{"state": "ready"}', "error": None})
    server.start(socket_path)
    (project / ".env").write_text(f"OPENBROWSER_SOCKET={socket_path}\n", encoding="utf-8")
    env = _env(tmp_path, str(socket_path))
    env.pop("OPENBROWSER_SOCKET")
    try:
        payload = _light(["daemon", "list"], ["dotenv", "psutil", "_socket", "socket"], cwd=project, env=env)
    finally:
        server.join()
    assert payload["rc"] == 0
    assert "dotenv" in payload["loaded"]
    assert "_socket" in payload["loaded"]
    if "psutil" not in payload["loaded"]:
        assert "socket" not in payload["loaded"]


STATUS_PROBE = (
    "import json, os, sys\n"
    "os.environ['OPENBROWSER_SOCKET'] = sys.argv[1]\n"
    "sys.argv = ['openbrowser-ai', 'daemon', 'status']\n"
    "from openbrowser.cli_entry import _daemon_status_probe, _daemon_status_result\n"
    "before = ('socket' in sys.modules, '_socket' in sys.modules)\n"
    "result = _daemon_status_result()\n"
    "probe = _daemon_status_probe()\n"
    "after = ('socket' in sys.modules, '_socket' in sys.modules)\n"
    "print('@@' + json.dumps({'before': before, 'after': after,"
    " 'error_code': result.error_code, 'success': result.success, 'probe': probe}))\n"
)


def test_status_fast_paths_skip_socket_import_when_socket_path_is_missing(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-c", STATUS_PROBE, str(tmp_path / "missing.sock")],
        check=False,
        cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "OPENBROWSER_SETUP_LOGGING": "false"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("@@"))
    payload = json.loads(line[2:])
    assert payload["before"] == [False, False]
    assert payload["after"] == [False, False]
    assert payload["success"] is False
    assert payload["error_code"] == "daemon_not_running"
    assert payload["probe"] is None


NO_JSON_PROBE = (
    "import sys\n"
    "import openbrowser.daemon_scan as daemon_scan\n"
    "daemon_scan.linux_daemon_candidates = lambda *args, **kwargs: []\n"
    "daemon_scan.macos_daemon_candidates = lambda *args, **kwargs: []\n"
    "args = sys.argv[1:]\n"
    "sys.argv = ['openbrowser-ai', *args]\n"
    "from openbrowser.cli_entry import cli\n"
    "rc = 0\n"
    "try:\n"
    "    cli()\n"
    "except SystemExit as error:\n"
    "    rc = int(error.code or 0)\n"
    "print('@@', rc, 'json' in sys.modules, 're' in sys.modules, 'enum' in sys.modules)\n"
)


@pytest.mark.parametrize(
    ("args", "expected_rc"),
    [(["daemon", "list"], 0), (["daemon", "doctor"], 1)],
)
def test_daemon_list_and_doctor_skip_json_re_enum_without_daemon(args, expected_rc, tmp_path, socket_path):
    env = _env(tmp_path, str(socket_path))
    env["HOME"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-B", "-c", NO_JSON_PROBE, *args],
        check=False,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    line = next(line for line in result.stdout.splitlines() if line.startswith("@@"))
    assert line.split() == ["@@", str(expected_rc), "False", "False", "False"]


def test_daemon_list_live_socket_unicode_status_matches_heavy_path(tmp_path, socket_path):
    reply = {
        "id": 1,
        "success": True,
        "output": json.dumps(
            {
                "state": "ready",
                "note": "caf\u00e9 \u0000 \U0001f600",
                "nested": {"items": [1, 2.5, None, True]},
            }
        ),
        "error": None,
    }
    heavy = _run_with_server("openbrowser.cli", ["daemon", "list"], reply, tmp_path, socket_path)
    fast = _run_with_server("openbrowser.cli_entry", ["daemon", "list"], reply, tmp_path, socket_path)

    assert heavy.returncode == fast.returncode == 0
    assert heavy.stderr == fast.stderr
    heavy_payload = json.loads(heavy.stdout)
    fast_payload = json.loads(fast.stdout)
    assert isinstance(heavy_payload.pop("processes"), list)
    assert isinstance(fast_payload.pop("processes"), list)
    assert heavy_payload == fast_payload
    assert fast_payload["sockets"][0]["status"] == {
        "state": "ready",
        "note": "caf\u00e9 \u0000 \U0001f600",
        "nested": {"items": [1, 2.5, None, True]},
    }
    assert "caf\\u00e9" in fast.stdout
    assert "\\ud83d\\ude00" in fast.stdout


@pytest.mark.parametrize(
    "value",
    [
        {},
        [],
        {"sockets": [], "processes": []},
        {"socket": "/tmp/a.sock", "running": True, "status": None, "error": None, "error_code": None},
        {"scalars": [1, -2, 0, 2.5, -0.0, 0.0, float("nan"), float("inf"), float("-inf"), True, False, None]},
        {"text": 'quote " backslash \\ tab \t newline \n bell \x07 nul \x00 del \x7f'},
        {"unicode": "caf\u00e9 \u65e5\u672c\u8a9e \U0001f600", "surrogate": "\ud800", "line_separator": "\u2028"},
        {'k"ey\\': {"caf\u00e9": [1, {}]}},
        {"empty": {"a": [], "b": {}, "c": [[]], "d": [{}]}},
        {"tuple": (1, "two", None)},
        {"tail": "line 1\nline 2\n"},
    ],
)
def test_daemon_json_dumps_matches_json_dumps(value):
    from openbrowser.cli_entry import _daemon_json_dumps

    assert _daemon_json_dumps(value) == json.dumps(value, indent=2)


def test_json_string_matches_json_dumps_across_code_points():
    from openbrowser.cli_entry import _json_string

    sample = "".join(chr(code) for code in range(128)) + "\u00e9\u2028\ud800\ufeff\U0001f600\U0010ffff"
    assert _json_string(sample) == json.dumps(sample)
