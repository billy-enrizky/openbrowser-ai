"""Warm contexts are private, collision-free, and compact for every interface."""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from benchmarks.interactive import warm_benchmark
from benchmarks.interactive.arms import CANONICAL_ARMS


@pytest.fixture(autouse=True)
def no_browser_or_process(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Context layout test attempted native execution")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)


@pytest.fixture(autouse=True)
def fixed_second(monkeypatch):
    class FrozenDatetime:
        @staticmethod
        def now(tz=None):
            return datetime(2026, 11, 29, tzinfo=UTC)

    monkeypatch.setattr(warm_benchmark, "datetime", FrozenDatetime)


@pytest.mark.parametrize("arm", CANONICAL_ARMS)
def test_repeated_contexts_do_not_collide_in_the_same_second(tmp_path, arm):
    first = warm_benchmark.make_context(tmp_path, arm)
    second = warm_benchmark.make_context(tmp_path, arm)

    assert first.root != second.root
    assert first.session != second.session


@pytest.mark.parametrize("arm", CANONICAL_ARMS)
def test_all_interfaces_get_the_same_opaque_layout(tmp_path, arm):
    context = warm_benchmark.make_context(tmp_path, arm)

    assert context.root.parent == tmp_path.resolve()
    assert context.root.name.startswith("w-")
    assert arm not in context.root.name
    for name in ("downloads", "profile", "home", "tmp", "config"):
        assert getattr(context, name) == context.root / name
        assert getattr(context, name).is_dir()
    assert os.stat(context.root).st_mode & 0o077 == 0


@pytest.mark.parametrize("arm", CANONICAL_ARMS)
def test_short_runtime_root_respects_both_native_socket_budgets(arm):
    from benchmarks.interactive.adapters.base import openbrowser_socket_path

    with tempfile.TemporaryDirectory(prefix="obc-", dir="/tmp") as directory:
        context = warm_benchmark.make_context(Path(directory).resolve() / "1", arm)
        daemon_socket = context.home / ".openbrowser" / "daemon.sock"
        # The pinned CLI's fallback is pw-<8 hex>/cli/<16 hex>.sock.
        protocol_socket = context.tmp / "pw-00000000" / "cli" / ("0" * 16 + ".sock")

        assert len(os.fsencode(daemon_socket)) <= 103
        assert len(os.fsencode(protocol_socket)) <= 103
        assert openbrowser_socket_path(context.home) == daemon_socket
        assert context.env["OPENBROWSER_SOCKET"] == str(daemon_socket)
