"""Tests for the stdlib-only daemon process scan."""

from __future__ import annotations

import contextlib
import io
import json
import ntpath
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from openbrowser import daemon_scan

ROOT = Path(__file__).parents[1]

COMMAND_NAMES = [
    "",
    ".",
    "..",
    "/",
    "//",
    "///",
    "python",
    "python3",
    "/usr/bin/python3",
    "./python3",
    "python3/",
    "/usr/bin/python3/",
    "//usr//bin//python3//",
    "pypy",
    "/x/pypy3",
    "node",
    "a/..",
    "../python3",
    "python3/..",
    "python3/.",
    "/a/./python3",
    "/a/../python3",
    "x/y/",
    "x//y//",
    "a/./.",
    "a/./..",
    "..//",
    "./",
    "/.",
    "/./",
    "/..",
    "C:\\Python\\python.exe",
    "a\\./..",
]


WINDOWS_COMMAND_NAMES = [
    "",
    ".",
    "..",
    "/",
    "//",
    "C:",
    "C:python.exe",
    "C:\\Python\\python.exe",
    "C:/Python/python.exe",
    "\\\\server\\share\\python.exe",
    "\\\\?\\C:\\python.exe",
    "//server/share",
    "C:\\",
    "C:\\foo\\..",
    "C:\\foo\\.",
    "a\\./..",
    "..\\",
    ".\\",
    "C:\\Python\\",
    "C:\\Python\\.",
    "python",
    "PYTHON.EXE",
]


@pytest.mark.parametrize("command", COMMAND_NAMES)
def test_command_name_matches_pathlib_name(command):
    reference = PureWindowsPath if os.name == "nt" else PurePosixPath
    assert daemon_scan._command_name(command) == reference(command).name.lower()


@pytest.mark.parametrize("command", WINDOWS_COMMAND_NAMES)
def test_command_name_matches_windows_pathlib_name(monkeypatch, command):
    monkeypatch.setattr(daemon_scan.os, "name", "nt")
    monkeypatch.setattr(daemon_scan.os, "path", ntpath)
    assert daemon_scan._command_name(command) == PureWindowsPath(command).name.lower()


def test_is_daemon_cmdline_accepts_python_paths_with_separators_and_case():
    assert daemon_scan.is_daemon_cmdline(["/usr/bin/python3.12/", "-m", daemon_scan.DAEMON_MODULE])
    assert daemon_scan.is_daemon_cmdline(["/usr/bin/PYTHON3.12/.", "-m", daemon_scan.DAEMON_MODULE])
    assert daemon_scan.is_daemon_cmdline(["./pypy3", "-m", daemon_scan.DAEMON_MODULE])


def test_is_daemon_cmdline_rejects_a_parent_segment_ending_at_python():
    assert not daemon_scan.is_daemon_cmdline(["/usr/bin/python3/..", "-m", daemon_scan.DAEMON_MODULE])


def test_linux_empty_scan_skips_daemon_package_and_heavy_imports(tmp_path):
    code = """
import contextlib, io, json, os, sys
os.environ["OPENBROWSER_SETUP_LOGGING"] = "false"
os.environ["HOME"] = sys.argv[1]
os.environ["OPENBROWSER_SOCKET"] = sys.argv[2]
sys.argv = ["openbrowser-ai", "daemon", "list"]
from openbrowser import cli_entry
import openbrowser.daemon_scan as scan
sys.platform = "linux"
scan.linux_daemon_candidates = lambda *args, **kwargs: []
out = io.StringIO()
with contextlib.redirect_stdout(out):
    handled = cli_entry._daemon_list_fast_path(["openbrowser-ai", "daemon", "list"])
loaded = sorted(
    name
    for name in ("pathlib", "psutil", "socket", "openbrowser.daemon", "openbrowser.daemon.diagnostics")
    if name in sys.modules
)
print("@@RESULT " + json.dumps({"handled": handled, "payload": json.loads(out.getvalue()), "loaded": loaded}))
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path), str(tmp_path / "missing.sock")],
        check=False,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    marker = result.stdout.rfind("@@RESULT ")
    assert marker >= 0, result.stdout
    payload = json.loads(result.stdout[marker + len("@@RESULT ") :].splitlines()[0])
    assert payload["handled"] is True
    assert payload["payload"]["processes"] == []
    assert payload["loaded"] == []


def test_linux_nonempty_scan_falls_back_to_daemon_processes(monkeypatch, tmp_path):
    import openbrowser.daemon.diagnostics as diagnostics
    from openbrowser import cli_entry

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(tmp_path / "missing.sock"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(daemon_scan, "linux_daemon_candidates", lambda *args, **kwargs: [4321])
    monkeypatch.setattr(diagnostics, "daemon_processes", lambda: [{"pid": 4321}])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        handled = cli_entry._daemon_list_fast_path(["openbrowser-ai", "daemon", "list"])
    assert handled is True
    assert json.loads(out.getvalue())["processes"] == [{"pid": 4321}]


def test_diagnostics_scan_skips_socket_and_psutil_when_no_candidates():
    code = """
import json, os, sys
os.environ["OPENBROWSER_SETUP_LOGGING"] = "false"
from openbrowser.daemon import diagnostics
diagnostics._linux_daemon_candidates = lambda *args, **kwargs: []
processes = diagnostics.daemon_processes()
loaded = sorted(name for name in ("socket", "psutil") if name in sys.modules)
print("@@RESULT " + json.dumps({"processes": processes, "loaded": loaded}))
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBROWSER_SETUP_LOGGING": "false",
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        check=False,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    marker = result.stdout.rfind("@@RESULT ")
    assert marker >= 0, result.stdout
    payload = json.loads(result.stdout[marker + len("@@RESULT ") :].splitlines()[0])
    assert payload == {"processes": [], "loaded": []}
