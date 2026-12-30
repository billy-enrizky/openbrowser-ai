"""Tests for the Linux /proc daemon candidate prefilter."""

from pathlib import Path

from openbrowser.daemon import diagnostics


def _write_proc_entry(root: Path, pid: int, data: bytes) -> None:
    entry = root / str(pid)
    entry.mkdir()
    (entry / 'cmdline').write_bytes(data)


def test_proc_cmdline_splits_nul_arguments(tmp_path):
    _write_proc_entry(tmp_path, 41, b'python3\x00-m\x00openbrowser.daemon.server\x00--flag\x00')
    assert diagnostics._proc_cmdline(41, str(tmp_path)) == [
        'python3',
        '-m',
        'openbrowser.daemon.server',
        '--flag',
    ]


def test_proc_cmdline_mirrors_space_separated_fallback(tmp_path):
    _write_proc_entry(tmp_path, 42, b'python3 -m openbrowser.daemon.server\x00')
    assert diagnostics._proc_cmdline(42, str(tmp_path)) == ['python3', '-m', 'openbrowser.daemon.server']


def test_proc_cmdline_returns_empty_for_missing_or_empty_files(tmp_path):
    entry = tmp_path / '43'
    entry.mkdir()
    (entry / 'cmdline').write_bytes(b'')
    assert diagnostics._proc_cmdline(43, str(tmp_path)) == []
    assert diagnostics._proc_cmdline(44, str(tmp_path)) == []


def test_linux_daemon_candidates_selects_only_daemon_commands(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostics.sys, 'platform', 'linux')
    _write_proc_entry(tmp_path, 51, b'python3\x00-m\x00openbrowser.daemon.server\x00')
    _write_proc_entry(tmp_path, 52, b'python3\x00script.py\x00')
    _write_proc_entry(tmp_path, 53, b'python3\x00-m\x00openbrowser.daemon.server_extra\x00')
    _write_proc_entry(tmp_path, 54, b'node\x00-m\x00openbrowser.daemon.server\x00')
    (tmp_path / 'not-a-pid').mkdir()
    assert diagnostics._linux_daemon_candidates(str(tmp_path)) == [51]


def test_linux_daemon_candidates_returns_none_off_linux(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostics.sys, 'platform', 'darwin')
    assert diagnostics._linux_daemon_candidates(str(tmp_path)) is None


def test_linux_daemon_candidates_returns_none_without_proc(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostics.sys, 'platform', 'linux')
    assert diagnostics._linux_daemon_candidates(str(tmp_path / 'missing')) is None


def test_linux_daemon_candidates_returns_empty_list_when_no_daemon(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostics.sys, 'platform', 'linux')
    _write_proc_entry(tmp_path, 61, b'python3\x00script.py\x00')
    assert diagnostics._linux_daemon_candidates(str(tmp_path)) == []
