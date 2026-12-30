"""Tests for the macOS KERN_PROC_ALL daemon candidate prefilter."""

from __future__ import annotations

import ctypes
import struct
import sys

import pytest

from openbrowser import daemon_scan
from openbrowser.daemon import diagnostics

KINFO_PROC_SIZE = 648
KINFO_PID_OFFSET = 40
KINFO_COMM_OFFSET = 243
KINFO_COMM_SIZE = 17
CTL_KERN = 1
KERN_PROC = 14
KERN_PROC_ALL = 0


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


def _kinfo_proc(pid: int, comm: bytes) -> bytes:
    record = bytearray(KINFO_PROC_SIZE)
    struct.pack_into("<i", record, KINFO_PID_OFFSET, pid)
    assert len(comm) <= KINFO_COMM_SIZE
    start = KINFO_COMM_OFFSET
    record[start : start + len(comm)] = comm
    return bytes(record)


def _kinfo_table(*entries: tuple[int, bytes]) -> bytes:
    return b"".join(_kinfo_proc(pid, comm) for pid, comm in entries)


def _install_sysctl(monkeypatch, sysctl):
    fake = type("FakeLibsystem", (), {"sysctl": staticmethod(sysctl)})()
    monkeypatch.setattr(daemon_scan, "_darwin_libsystem", lambda: fake)
    return fake


def _install_fake_ctypes_module(monkeypatch, *, dlopen, dlsym, call):
    runtime = daemon_scan._darwin_runtime()
    assert runtime is not None
    real_ctypes, c_int, c_size_t, c_char, _ = runtime

    class FakeFuncPtr:
        def __init__(self, address):
            self.address = address

        def sysctl(self, mib, namelen, oldp, oldlenp, newp, newlen):
            return call(self.address, (mib, namelen, oldp, oldlenp, newp, newlen))

    class FakeCtypes:
        def __init__(self):
            self.FUNCFLAG_CDECL = getattr(real_ctypes, "FUNCFLAG_CDECL", 1)

        def dlopen(self, path, mode):
            return dlopen(path, mode)

        def dlsym(self, handle, name):
            return dlsym(handle, name)

        def __getattr__(self, name):
            return getattr(real_ctypes, name)

    monkeypatch.setattr(
        daemon_scan,
        "_darwin_runtime",
        lambda: (FakeCtypes(), c_int, c_size_t, c_char, FakeFuncPtr),
    )


def _oldlen(oldlenp) -> ctypes.c_size_t:
    return ctypes.cast(oldlenp, ctypes.POINTER(ctypes.c_size_t)).contents


def _write_buffer(oldp, payload: bytes) -> None:
    ctypes.memmove(oldp, payload, len(payload))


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


def test_macos_python_pids_parses_records_comm_and_pid(monkeypatch):
    table = _kinfo_table(
        (10, b"Python3\0garbage"),
        (11, b"node\0"),
        (0, b"python3\0"),
        (-5, b"python3\0"),
        (12, b"pypy3\0"),
        (13, b"x" * 17),
        (14, b"python\xff\0"),
        (15, b"python3" + b"x" * 10),
        (16, b"python3\0pypy"),
    )
    calls: list[tuple[int, int, int, bool]] = []

    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        calls.append((mib[0], mib[1], mib[2], oldp is None))
        assert (mib[0], mib[1], mib[2]) == (CTL_KERN, KERN_PROC, KERN_PROC_ALL)
        assert namelen == 3
        assert newp is None and newlen == 0
        if oldp is None:
            _oldlen(oldlenp).value = len(table)
            return 0
        _write_buffer(oldp, table)
        _oldlen(oldlenp).value = len(table)
        return 0

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() == [10, 12, 14, 15, 16]
    assert calls == [
        (CTL_KERN, KERN_PROC, KERN_PROC_ALL, True),
        (CTL_KERN, KERN_PROC, KERN_PROC_ALL, False),
    ]


def _reference_python_pids(table: bytes) -> list[int]:
    pids: list[int] = []
    for offset in range(0, len(table), KINFO_PROC_SIZE):
        comm = table[offset + KINFO_COMM_OFFSET : offset + KINFO_COMM_OFFSET + KINFO_COMM_SIZE]
        nul = comm.find(b"\0")
        if nul >= 0:
            comm = comm[:nul]
        name = comm.decode("utf-8", "surrogateescape").lower()
        if not daemon_scan._is_python_command_name(name):
            continue
        pid = int.from_bytes(table[offset + KINFO_PID_OFFSET : offset + KINFO_PID_OFFSET + 4], "little", signed=True)
        if pid > 0:
            pids.append(pid)
    return pids


def _serve_table(monkeypatch, table: bytes) -> None:
    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        if oldp is None:
            _oldlen(oldlenp).value = len(table)
            return 0
        _write_buffer(oldp, table)
        _oldlen(oldlenp).value = len(table)
        return 0

    _install_sysctl(monkeypatch, sysctl)


def test_macos_python_pids_prefilter_keeps_both_p_cases(monkeypatch):
    table = _kinfo_table(
        (101, b"Python3\0"),
        (102, b"pypy3\0"),
        (103, b"pYpY\0"),
        (104, b"PYTHON\0"),
        (105, b"python\0"),
        (106, b"P\0"),
        (107, b"p\0"),
        (108, b"notpython\0"),
        (109, b"xpython\0"),
        (110, b"\0python3"),
        (111, b"\xffpython\0"),
        (112, b"\0" * KINFO_COMM_SIZE),
    )
    _serve_table(monkeypatch, table)
    assert daemon_scan._macos_python_pids() == [101, 102, 103, 104, 105]
    assert daemon_scan._macos_python_pids() == _reference_python_pids(table)


def test_macos_python_pids_prefilter_matches_reference_on_random_comm_names(monkeypatch):
    import random

    rng = random.Random(20261230)
    prefixes = [b"python", b"Python", b"pypy", b"PyPy", b"PYTHON", b"node", b"ruby", b"", b"p", b"P", b"xpython"]
    suffixes = [b"3", b"3.12", b"", b"\0tail", b"\xff", b" " * 8]
    entries: list[tuple[int, bytes]] = []
    for index in range(1, 120):
        name = rng.choice(prefixes) + rng.choice(suffixes)
        if rng.random() < 0.35:
            name = bytes(rng.randrange(256) for _ in range(rng.randrange(KINFO_COMM_SIZE + 1)))
        entries.append((index, name[:KINFO_COMM_SIZE]))
    table = _kinfo_table(*entries)
    _serve_table(monkeypatch, table)
    assert daemon_scan._macos_python_pids() == _reference_python_pids(table)


def test_macos_python_pids_accepts_shrunk_table(monkeypatch):
    initial = _kinfo_table((10, b"python3\0"), (11, b"node\0"))
    shrunk = _kinfo_table((10, b"python3\0"))

    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        if oldp is None:
            _oldlen(oldlenp).value = len(initial)
            return 0
        _write_buffer(oldp, shrunk)
        _oldlen(oldlenp).value = len(shrunk)
        return 0

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() == [10]


def test_macos_python_pids_retries_once_when_table_grows(monkeypatch):
    grown = _kinfo_table((10, b"python3\0"), (11, b"pypy3\0"))
    fetch_capacities: list[int] = []

    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        if oldp is None:
            _oldlen(oldlenp).value = KINFO_PROC_SIZE
            return 0
        capacity = _oldlen(oldlenp).value
        fetch_capacities.append(capacity)
        if capacity < len(grown):
            _oldlen(oldlenp).value = len(grown)
            return -1
        _write_buffer(oldp, grown)
        _oldlen(oldlenp).value = len(grown)
        return 0

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() == [10, 11]
    assert fetch_capacities == [
        KINFO_PROC_SIZE,
        len(grown),
    ]


def test_macos_python_pids_returns_none_after_two_growth_retries(monkeypatch):
    fetch_calls = 0

    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        nonlocal fetch_calls
        if oldp is None:
            _oldlen(oldlenp).value = KINFO_PROC_SIZE
            return 0
        fetch_calls += 1
        _oldlen(oldlenp).value = KINFO_PROC_SIZE * (fetch_calls + 1)
        return -1

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() is None
    assert fetch_calls == 2


def test_macos_python_pids_returns_none_when_fetch_fails_without_growth(monkeypatch):
    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        if oldp is None:
            _oldlen(oldlenp).value = KINFO_PROC_SIZE
            return 0
        return -1

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() is None


@pytest.mark.parametrize(
    "size",
    [0, 4, KINFO_PROC_SIZE - 1, KINFO_PROC_SIZE + 1, 1295, (64 << 20) + 648],
)
def test_macos_python_pids_rejects_invalid_probe_sizes(monkeypatch, size):
    fetch_calls = 0

    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        nonlocal fetch_calls
        if oldp is None:
            _oldlen(oldlenp).value = size
            return 0
        fetch_calls += 1
        return 0

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() is None
    assert fetch_calls == 0


def test_macos_python_pids_rejects_actual_size_above_allocated(monkeypatch):
    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        if oldp is None:
            _oldlen(oldlenp).value = KINFO_PROC_SIZE
            return 0
        _oldlen(oldlenp).value = KINFO_PROC_SIZE * 2
        return 0

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() is None


@pytest.mark.parametrize("actual", [0, KINFO_PROC_SIZE + 1])
def test_macos_python_pids_rejects_invalid_actual_sizes(monkeypatch, actual):
    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        if oldp is None:
            _oldlen(oldlenp).value = KINFO_PROC_SIZE
            return 0
        _oldlen(oldlenp).value = actual
        return 0

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() is None


def test_macos_python_pids_returns_none_when_libsystem_unavailable(monkeypatch):
    monkeypatch.setattr(daemon_scan, "_darwin_libsystem", lambda: None)
    assert daemon_scan._macos_python_pids() is None


def test_macos_python_pids_returns_none_when_probe_fails(monkeypatch):
    calls = 0

    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        nonlocal calls
        calls += 1
        return -1

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() is None
    assert calls == 1


@pytest.mark.parametrize("error", [OSError("no sysctl"), AttributeError("missing"), TypeError("bad args")])
def test_macos_python_pids_swallows_sysctl_errors(monkeypatch, error):
    def sysctl(*args, **kwargs):
        raise error

    _install_sysctl(monkeypatch, sysctl)
    assert daemon_scan._macos_python_pids() is None


def test_macos_daemon_candidates_returns_none_off_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert daemon_scan.macos_daemon_candidates() is None


def test_macos_daemon_candidates_returns_none_when_python_pids_cannot_be_read(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_macos_python_pids", lambda: None)
    assert daemon_scan.macos_daemon_candidates() is None


def test_macos_daemon_candidates_filters_name_then_argv(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_macos_python_pids", lambda: [10, 12, 13, 15])
    cmdlines = {
        10: ["python3", "-m", "openbrowser.daemon.server"],
        12: ["python3", "-c", "import openbrowser.daemon.server"],
        13: ["pypy3", "-m", "openbrowser.daemon.server", "--flag"],
        15: ["python3", "-m", "openbrowser.daemon.server_extra"],
    }
    calls: list[int] = []

    def cmdline(pid: int):
        calls.append(pid)
        return cmdlines.get(pid, [])

    monkeypatch.setattr(daemon_scan, "_macos_proc_cmdline", cmdline)
    assert daemon_scan.macos_daemon_candidates() == [10, 13]
    assert calls == [10, 12, 13, 15]


def test_macos_daemon_candidates_rejects_non_python_comm_even_if_argv_matches(monkeypatch):
    table = _kinfo_table((10, b"node\0"))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)

    def sysctl(mib, namelen, oldp, oldlenp, newp, newlen):
        if oldp is None:
            _oldlen(oldlenp).value = len(table)
            return 0
        _write_buffer(oldp, table)
        _oldlen(oldlenp).value = len(table)
        return 0

    _install_sysctl(monkeypatch, sysctl)
    monkeypatch.setattr(
        daemon_scan,
        "_macos_proc_cmdline",
        lambda pid: ["python3", "-m", "openbrowser.daemon.server"] if pid == 10 else [],
    )
    assert daemon_scan.macos_daemon_candidates() == []


def test_macos_daemon_candidates_skips_unreadable_argv(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_macos_python_pids", lambda: [21, 22])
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


def test_macos_daemon_candidates_returns_empty_for_empty_python_pid_list(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_macos_python_pids", lambda: [])

    def fail_cmdline(pid: int):
        raise AssertionError(f"cmdline should not run for pid {pid}")

    monkeypatch.setattr(daemon_scan, "_macos_proc_cmdline", fail_cmdline)
    assert daemon_scan.macos_daemon_candidates() == []


def test_macos_daemon_candidates_loads_libsystem_once_for_two_scans(monkeypatch):
    table = _kinfo_table((10, b"python3\0"), (11, b"node\0"))
    dlopen_paths: list[str] = []
    dlsym_names: list[str] = []
    table_fetches = 0
    procargs_calls = 0

    class FakeLibsystem:
        def sysctl(self, mib, namelen, oldp, oldlenp, newp, newlen):
            nonlocal table_fetches, procargs_calls
            if mib[1] == daemon_scan.DARWIN_KERN_PROCARGS2:
                procargs_calls += 1
                return -1
            assert (mib[0], mib[1], mib[2]) == (CTL_KERN, KERN_PROC, KERN_PROC_ALL)
            if oldp is None:
                _oldlen(oldlenp).value = len(table)
                return 0
            table_fetches += 1
            _write_buffer(oldp, table)
            _oldlen(oldlenp).value = len(table)
            return 0

    fake = FakeLibsystem()
    _install_fake_ctypes_module(
        monkeypatch,
        dlopen=lambda path, mode: dlopen_paths.append(path) or object(),
        dlsym=lambda handle, name: dlsym_names.append(name) or 11,
        call=lambda address, args: fake.sysctl(*args),
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)
    assert daemon_scan.macos_daemon_candidates() == []
    assert daemon_scan.macos_daemon_candidates() == []
    assert dlopen_paths == [daemon_scan.DARWIN_LIBSYSTEM_PATH]
    assert dlsym_names == ["sysctl"]
    assert table_fetches == 2
    assert procargs_calls == 2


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


def test_darwin_libsystem_handle_is_cached(monkeypatch):
    calls: list[str] = []
    _install_fake_ctypes_module(
        monkeypatch,
        dlopen=lambda path, mode: calls.append(path) or object(),
        dlsym=lambda handle, name: 5,
        call=lambda address, args: 0,
    )
    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)
    first = daemon_scan._darwin_libsystem()
    assert first is not None
    assert daemon_scan._darwin_libsystem() is first
    assert calls == [daemon_scan.DARWIN_LIBSYSTEM_PATH]


def test_darwin_libsystem_failure_is_not_cached(monkeypatch):
    calls: list[str] = []

    def failing_dlopen(path, mode):
        calls.append(path)
        raise OSError("libsystem missing")

    _install_fake_ctypes_module(
        monkeypatch, dlopen=failing_dlopen, dlsym=lambda handle, name: 5, call=lambda address, args: 0
    )
    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)
    assert daemon_scan._darwin_libsystem() is None
    assert daemon_scan._darwin_libsystem() is None
    assert len(calls) == 2
    assert daemon_scan._DARWIN_LIBSYSTEM is None


def test_macos_proc_cmdline_returns_empty_without_libsystem(monkeypatch):
    monkeypatch.setattr(daemon_scan, "_darwin_libsystem", lambda: None)
    assert daemon_scan._macos_proc_cmdline(10) == []


def test_darwin_runtime_size_type_matches_ctypes_size_t():
    runtime = daemon_scan._darwin_runtime()
    assert runtime is not None
    _, c_int, c_size_t, c_char, _ = runtime
    assert ctypes.sizeof(c_int) == ctypes.sizeof(ctypes.c_int)
    assert ctypes.sizeof(c_size_t) == ctypes.sizeof(ctypes.c_size_t)
    assert ctypes.sizeof(c_char) == 1


def test_darwin_runtime_imports_only_the_ctypes_extension():
    import subprocess

    code = """
import json, sys
from openbrowser import daemon_scan
before = set(sys.modules)
runtime = daemon_scan._darwin_runtime()
new = sorted(m for m in set(sys.modules) - before if "." not in m)
print(json.dumps({"ok": runtime is not None, "new": new}))
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    payload = __import__("json").loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["new"] == ["_ctypes"]


def test_darwin_runtime_returns_none_without_ctypes_extension(monkeypatch):
    monkeypatch.setitem(sys.modules, "_ctypes", None)
    monkeypatch.setattr(daemon_scan, "_DARWIN_RUNTIME", None)
    assert daemon_scan._darwin_runtime() is None
    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)
    assert daemon_scan._darwin_libsystem() is None


def test_darwin_libsystem_symbol_failure_is_not_cached(monkeypatch):
    calls: list[str] = []

    def failing_dlsym(handle, name):
        calls.append(name)
        raise AttributeError(name)

    _install_fake_ctypes_module(
        monkeypatch, dlopen=lambda path, mode: object(), dlsym=failing_dlsym, call=lambda address, args: 0
    )
    monkeypatch.setattr(daemon_scan, "_DARWIN_LIBSYSTEM", None)
    assert daemon_scan._darwin_libsystem() is None
    assert daemon_scan._darwin_libsystem() is None
    assert calls == ["sysctl", "sysctl"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS KERN_PROC_ALL scan")
def test_macos_python_pids_does_not_import_ctypes_package():
    import subprocess

    code = """
import os, sys
from openbrowser import daemon_scan
pids = daemon_scan._macos_python_pids()
print("PIDS", pids)
print("SELF", os.getpid())
print("FLAGS", "ctypes" in sys.modules, "types" in sys.modules, "struct" in sys.modules, "_ctypes" in sys.modules)
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    lines = dict(line.split(" ", 1) for line in proc.stdout.strip().splitlines())
    assert lines["FLAGS"] == "False False False True"
    assert lines["SELF"] in lines["PIDS"]
