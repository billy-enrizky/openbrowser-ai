"""Tests for the macOS libproc daemon candidate prefilter."""

from __future__ import annotations

import sys

from openbrowser import daemon_scan
from openbrowser.daemon import diagnostics


def _procargs2_block(
    argv: list[str],
    *,
    exec_path: str = "/usr/bin/python3",
    padding: int = 1,
    trailing: bytes = b"ENV=1\0",
) -> bytes:
    payload = len(argv).to_bytes(4, "little", signed=True)
    payload += exec_path.encode() + b"\0" + b"\0" * padding
    payload += b"".join(part.encode("utf-8", "surrogateescape") + b"\0" for part in argv)
    return payload + trailing


def test_parse_procargs2_reads_argv_after_exec_path_padding():
    argv = ["python3", "-m", "openbrowser.daemon.server"]
    assert daemon_scan._parse_procargs2(_procargs2_block(argv, padding=3)) == argv


def test_parse_procargs2_keeps_spaces_and_surrogate_escapes():
    argv = ["python3", "-m", "openbrowser.daemon.server", "--label", "a b"]
    assert daemon_scan._parse_procargs2(_procargs2_block(argv)) == argv

    raw = _procargs2_block(["python3", "-m", "openbrowser.daemon.server"]).replace(b"python3", b"python3\xff")
    parsed = daemon_scan._parse_procargs2(raw)
    assert parsed is not None
    assert parsed[0] == "python3\udcff"


def test_parse_procargs2_stops_at_argc_and_ignores_environment():
    raw = _procargs2_block(["python3", "-m", "openbrowser.daemon.server"], trailing=b"A=1\0B=2\0")
    assert daemon_scan._parse_procargs2(raw) == ["python3", "-m", "openbrowser.daemon.server"]


def test_parse_procargs2_rejects_short_exec_path_only_blocks():
    assert daemon_scan._parse_procargs2(b"") is None
    assert daemon_scan._parse_procargs2(b"\x01\x00\x00\x00") is None
    assert daemon_scan._parse_procargs2((0).to_bytes(4, "little")) is None


def test_parse_procargs2_rejects_truncated_arguments():
    first_only = (2).to_bytes(4, "little", signed=True) + b"python3\0-m\0"
    assert daemon_scan._parse_procargs2(first_only) is None
    missing_exec_path_terminator = (1).to_bytes(4, "little", signed=True) + b"python3"
    assert daemon_scan._parse_procargs2(missing_exec_path_terminator) is None


def test_parse_procargs2_rejects_negative_argc_and_accepts_zero():
    assert daemon_scan._parse_procargs2((-1).to_bytes(4, "little", signed=True) + b"python3\0") is None
    assert daemon_scan._parse_procargs2((0).to_bytes(4, "little", signed=True) + b"python3\0") == []


def test_macos_daemon_candidates_returns_none_off_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert daemon_scan.macos_daemon_candidates() is None


def test_macos_daemon_candidates_returns_none_when_libproc_cannot_list(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_macos_pids", lambda: None)
    assert daemon_scan.macos_daemon_candidates() is None


def test_macos_daemon_candidates_filters_name_then_argv(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_macos_pids", lambda: [10, 11, 12, 13, 14, 15])
    names = {10: "python3", 11: "node", 12: "python3.12", 13: "pypy3", 14: None, 15: "python3"}
    cmdlines = {
        10: ["python3", "-m", "openbrowser.daemon.server"],
        12: ["python3", "-c", "import openbrowser.daemon.server"],
        13: ["pypy3", "-m", "openbrowser.daemon.server", "--flag"],
        15: ["python3", "-m", "openbrowser.daemon.server_extra"],
    }
    monkeypatch.setattr(daemon_scan, "_macos_command_name", lambda pid: names.get(pid))
    monkeypatch.setattr(daemon_scan, "_macos_proc_cmdline", lambda pid: cmdlines.get(pid, []))
    assert daemon_scan.macos_daemon_candidates() == [10, 13]


def test_macos_daemon_candidates_skips_unreadable_argv(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_macos_pids", lambda: [21, 22])
    monkeypatch.setattr(daemon_scan, "_macos_command_name", lambda pid: "python3")
    monkeypatch.setattr(
        daemon_scan,
        "_macos_proc_cmdline",
        lambda pid: (
            []
            if pid == 21
            else [
                "python3",
                "-m",
                "openbrowser.daemon.server",
            ]
        ),
    )
    assert daemon_scan.macos_daemon_candidates() == [22]


def test_macos_name_filter_is_a_superset_of_is_daemon_cmdline():
    accepted = [
        ["python3", "-m", "openbrowser.daemon.server"],
        ["/usr/bin/python3.12", "-m", "openbrowser.daemon.server"],
        ["pypy3", "-m", "openbrowser.daemon.server"],
        ["PYTHON", "-m", "openbrowser.daemon.server"],
    ]
    for argv in accepted:
        assert daemon_scan.is_daemon_cmdline(argv)
        assert daemon_scan._is_python_command_name(daemon_scan._command_name(argv[0]))


def test_daemon_processes_uses_macos_prefilter_when_linux_scan_cannot_answer(monkeypatch):
    monkeypatch.setattr(diagnostics, "_linux_daemon_candidates", lambda: None)
    monkeypatch.setattr(diagnostics, "_macos_daemon_candidates", lambda: [])
    assert diagnostics.daemon_processes() == []


def test_daemon_processes_skips_macos_prefilter_after_linux_answer(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(diagnostics, "_linux_daemon_candidates", lambda: [])
    monkeypatch.setattr(diagnostics, "_macos_daemon_candidates", lambda: calls.append(1) or [])
    assert diagnostics.daemon_processes() == []
    assert calls == []


def test_darwin_libproc_handle_is_cached(monkeypatch):
    import ctypes

    calls: list[str] = []
    fake = object()

    def fake_cdll(path):
        calls.append(path)
        return fake

    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBPROC", None)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    assert daemon_scan._darwin_libproc() is fake
    assert daemon_scan._darwin_libproc() is fake
    assert calls == [daemon_scan.DARWIN_LIBPROC_PATH]


def test_darwin_libproc_failure_is_not_cached(monkeypatch):
    import ctypes

    calls: list[str] = []

    def failing_cdll(path):
        calls.append(path)
        raise OSError("libproc missing")

    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBPROC", None)
    monkeypatch.setattr(ctypes, "CDLL", failing_cdll)
    assert daemon_scan._darwin_libproc() is None
    assert daemon_scan._darwin_libproc() is None
    assert len(calls) == 2
    assert daemon_scan._DARWIN_LIBPROC is None


def test_darwin_libsystem_handle_is_cached(monkeypatch):
    import ctypes

    calls: list[str] = []
    fake = object()

    def fake_cdll(path):
        calls.append(path)
        return fake

    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    assert daemon_scan._darwin_libsystem() is fake
    assert daemon_scan._darwin_libsystem() is fake
    assert calls == [daemon_scan.DARWIN_LIBSYSTEM_PATH]


def test_darwin_libsystem_failure_is_not_cached(monkeypatch):
    import ctypes

    calls: list[str] = []

    def failing_cdll(path):
        calls.append(path)
        raise OSError("libsystem missing")

    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)
    monkeypatch.setattr(ctypes, "CDLL", failing_cdll)
    assert daemon_scan._darwin_libsystem() is None
    assert daemon_scan._darwin_libsystem() is None
    assert len(calls) == 2
    assert daemon_scan._DARWIN_LIBSYSTEM is None


def test_macos_daemon_candidates_loads_each_handle_once(monkeypatch):
    import ctypes

    cdll_paths: list[str] = []
    pidpath_calls: list[int] = []

    class FakeLibproc:
        def proc_listpids(self, kind, info, buffer, size):
            if buffer is None:
                return 3 * 4
            buffer[0] = 10
            buffer[1] = 11
            buffer[2] = 12
            return 3 * 4

        def proc_pidpath(self, pid, buffer, size):
            pidpath_calls.append(pid)
            path = {
                10: b"/usr/bin/python3",
                11: b"/usr/bin/node",
                12: b"/usr/local/bin/pypy3",
            }[pid]
            buffer.value = path
            return len(path)

    class FakeLibsystem:
        def sysctl(self, mib, namelen, oldp, oldlenp, newp, newlen):
            return -1

    def fake_cdll(path):
        cdll_paths.append(path)
        if path == daemon_scan.DARWIN_LIBPROC_PATH:
            return FakeLibproc()
        return FakeLibsystem()

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBPROC", None)
    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    assert daemon_scan.macos_daemon_candidates() == []
    assert daemon_scan.macos_daemon_candidates() == []
    assert cdll_paths == [daemon_scan.DARWIN_LIBPROC_PATH, daemon_scan.DARWIN_LIBSYSTEM_PATH]
    assert pidpath_calls == [10, 11, 12, 10, 11, 12]


def test_macos_pids_returns_none_without_libproc(monkeypatch):
    monkeypatch.setattr(daemon_scan, "_darwin_libproc", lambda: None)
    assert daemon_scan._macos_pids() is None


def test_macos_command_name_returns_none_without_libproc(monkeypatch):
    monkeypatch.setattr(daemon_scan, "_darwin_libproc", lambda: None)
    assert daemon_scan._macos_command_name(10) is None


def test_macos_proc_cmdline_returns_empty_without_libsystem(monkeypatch):
    monkeypatch.setattr(daemon_scan, "_darwin_libsystem", lambda: None)
    assert daemon_scan._macos_proc_cmdline(10) == []
