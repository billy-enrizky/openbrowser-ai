"""Tests for daemon socket path fallback under long home directories."""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbrowser import daemon


def test_normal_socket_path_is_unchanged(monkeypatch):
    sock = Path("/tmp") / f"ob-normal-{os.getpid()}.sock"
    monkeypatch.delenv("OPENBROWSER_SOCKET", raising=False)
    monkeypatch.setattr(daemon, "SOCKET_PATH", sock)
    assert daemon.get_socket_path() == sock
    assert daemon.get_pid_path() == sock.parent / (sock.stem + ".pid")


def test_long_home_uses_short_deterministic_fallback(monkeypatch, tmp_path):
    sock = tmp_path / ("x" * 80) / ".openbrowser" / "daemon.sock"
    monkeypatch.delenv("OPENBROWSER_SOCKET", raising=False)
    monkeypatch.setattr(daemon, "SOCKET_PATH", sock)
    first = daemon.get_socket_path()
    second = daemon.get_socket_path()
    assert first == second
    assert len(str(first).encode()) <= daemon.UNIX_SOCKET_PATH_LIMIT
    assert first.suffix == ".sock"
    assert first.parent.name == f"openbrowser-{os.getuid()}"
    assert first != sock


def test_distinct_long_homes_get_distinct_sockets(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENBROWSER_SOCKET", raising=False)
    monkeypatch.setattr(daemon, "SOCKET_PATH", tmp_path / ("a" * 80) / ".openbrowser" / "daemon.sock")
    first = daemon.get_socket_path()
    monkeypatch.setattr(daemon, "SOCKET_PATH", tmp_path / ("b" * 80) / ".openbrowser" / "daemon.sock")
    second = daemon.get_socket_path()
    assert first != second
    assert first.parent == second.parent


def test_explicit_socket_override_is_respected(monkeypatch, tmp_path):
    explicit = tmp_path / "custom.sock"
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(explicit))
    assert daemon.get_socket_path() == explicit


def test_fallback_pid_and_log_are_siblings(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENBROWSER_SOCKET", raising=False)
    monkeypatch.setattr(daemon, "SOCKET_PATH", tmp_path / ("c" * 80) / ".openbrowser" / "daemon.sock")
    sock = daemon.get_socket_path()
    assert daemon.get_pid_path() == sock.parent / (sock.stem + ".pid")
    assert daemon.get_log_path() == sock.parent / (sock.stem + ".log")


def test_ensure_socket_parent_creates_private_fallback(monkeypatch):
    root = Path("/tmp") / f"openbrowser-{os.getuid()}-private-{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    monkeypatch.setattr(daemon, "_fallback_roots", lambda: [root])
    try:
        parent = daemon.ensure_socket_parent(root / "abcd1234.sock")
        assert parent == root
        assert stat.S_IMODE(root.stat().st_mode) == 0o700
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_ensure_socket_parent_rejects_long_explicit_path(monkeypatch, tmp_path):
    monkeypatch.setattr(daemon, "_fallback_roots", lambda: [tmp_path / "fallback"])
    with pytest.raises(OSError, match="daemon_socket_path_too_long"):
        daemon.ensure_socket_parent(Path("/tmp") / ("z" * 140))


def test_ensure_socket_parent_rejects_foreign_owner(monkeypatch):
    root = Path("/tmp") / f"openbrowser-{os.getuid()}-foreign-{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(mode=0o700)
    monkeypatch.setattr(daemon, "_fallback_roots", lambda: [root])
    real_fstat = os.fstat

    def fake_fstat(fd):
        info = real_fstat(fd)
        return SimpleNamespace(st_uid=info.st_uid + 1, st_mode=info.st_mode)

    monkeypatch.setattr(daemon.os, "fstat", fake_fstat)
    try:
        with pytest.raises(OSError, match="not_owned"):
            daemon.ensure_socket_parent(root / "abcd1234.sock")
    finally:
        monkeypatch.undo()
        shutil.rmtree(root, ignore_errors=True)


def test_ensure_socket_parent_rejects_symlink(monkeypatch):
    target = Path("/tmp") / f"ob-target-{os.getpid()}"
    target.mkdir()
    root = Path("/tmp") / f"openbrowser-{os.getuid()}-symlink-{os.getpid()}"
    if root.is_symlink() or root.exists():
        root.unlink()
    root.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(daemon, "_fallback_roots", lambda: [root])
    try:
        with pytest.raises(OSError):
            daemon.ensure_socket_parent(root / "abcd1234.sock")
    finally:
        root.unlink(missing_ok=True)
        shutil.rmtree(target, ignore_errors=True)
