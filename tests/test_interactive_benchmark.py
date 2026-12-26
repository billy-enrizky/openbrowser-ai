from __future__ import annotations

import json
import tempfile
from pathlib import Path

from benchmarks.interactive.adapters.base import (
    RunContext,
    _process_table,
    host_playwright_cache,
    openbrowser_pid_path,
    openbrowser_socket_path,
)
from benchmarks.interactive.adapters.openbrowser import _env, _write_config


def _context(tmp_path: Path) -> RunContext:
    root = tmp_path / "run"
    for name in ("downloads", "profile", "home", "tmp", "config"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return RunContext(
        task="wizard",
        arm="openbrowser",
        sample=0,
        base_url="http://127.0.0.1:1234",
        root=root,
        downloads=root / "downloads",
        profile=root / "profile",
        home=root / "home",
        tmp=root / "tmp",
        config=root / "config",
        session="bench",
    )


def test_openbrowser_benchmark_uses_lean_profile(tmp_path: Path) -> None:
    ctx = _context(tmp_path)

    _write_config(ctx, extensions=False)

    config = json.loads((ctx.config / "config.json").read_text())
    profile = config["browser_profile"]["bench"]
    assert profile["enable_default_extensions"] is False
    assert profile["args"] == ["--use-mock-keychain"]


def test_openbrowser_benchmark_pins_the_daemon_socket(tmp_path: Path) -> None:
    ctx = _context(tmp_path)

    env = _env(ctx)

    assert env["HOME"] == str(ctx.home)
    assert env["OPENBROWSER_CONFIG_DIR"] == str(ctx.config)
    socket_path = env["OPENBROWSER_SOCKET"]
    assert socket_path == str(openbrowser_socket_path(ctx.home))
    assert socket_path.endswith(".sock")
    assert len(socket_path.encode()) <= 100
    assert openbrowser_pid_path(ctx.home) == Path(socket_path).with_suffix(".pid")
    assert env["OPENBROWSER_IDLE_TIMEOUT"] == "86400"


def test_short_run_home_keeps_socket_and_pid_inside_the_run_root():
    with tempfile.TemporaryDirectory(prefix="obc-", dir="/tmp") as directory:
        ctx = _context(Path(directory))
        env = _env(ctx)

        assert Path(env["OPENBROWSER_SOCKET"]) == ctx.home / ".openbrowser" / "daemon.sock"
        assert openbrowser_pid_path(ctx.home) == ctx.home / ".openbrowser" / "daemon.pid"
        assert len(env["OPENBROWSER_SOCKET"].encode()) <= 100


def test_benchmark_environment_exposes_the_host_browser_cache(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    cache = host_playwright_cache()

    env = ctx.env

    if cache is None:
        assert "PLAYWRIGHT_BROWSERS_PATH" not in env
    else:
        assert env["PLAYWRIGHT_BROWSERS_PATH"] == str(cache)


def test_cold_context_uses_short_private_direct_scope_for_every_arm(tmp_path):
    from benchmarks.interactive.arms import CANONICAL_ARMS
    from benchmarks.interactive.run_benchmark import make_context

    roots = []
    for arm in CANONICAL_ARMS:
        ctx = make_context("wizard", arm, 0, "http://fixture.invalid", tmp_path)
        assert ctx.root.parent == tmp_path.resolve()
        assert len(ctx.root.name) <= 12
        assert ctx.root.stat().st_mode & 0o777 == 0o700
        assert ctx.tmp.parent == ctx.root
        roots.append(ctx.root)
    repeated = make_context("wizard", CANONICAL_ARMS[0], 0, "http://fixture.invalid", tmp_path)
    assert repeated.root not in roots
    assert all(root.is_dir() for root in roots)


def test_process_table_keeps_cmdline_sysctl_errors_inside_the_process_boundary(monkeypatch):
    import psutil

    from benchmarks.interactive.adapters import base

    class ExitingProcess:
        pid = 101

        def cmdline(self):
            raise OSError(0, "Undefined error: 0 (originated from sysctl(KERN_PROCARGS2))")

    class BrowserProcess:
        pid = 102

        def cmdline(self):
            return ["chrome", "--user-data-dir=/tmp/private-owned-profile", "--use-mock-keychain"]

    def processes(attrs):
        if "cmdline" in attrs:
            raise OSError(0, "Undefined error: 0 (originated from sysctl(KERN_PROCARGS2))")
        yield ExitingProcess()
        yield BrowserProcess()

    monkeypatch.setattr(psutil, "process_iter", processes)
    assert base._process_table() == [
        (102, "chrome --user-data-dir=/tmp/private-owned-profile --use-mock-keychain"),
    ]
    assert base.verify_mock_keychain("/tmp/private-owned-profile") is True


def test_process_table_skips_a_process_that_vanishes(monkeypatch):
    class Vanishing:
        pid = 123

        def cmdline(self):
            raise SystemError("<built-in function proc_cmdline> returned a result with an exception set")

    monkeypatch.setattr("benchmarks.interactive.adapters.base.psutil.process_iter", lambda _fields: [Vanishing()])
    assert _process_table() == []


def test_unwarmed_runs_emit_a_tail_warning() -> None:
    from benchmarks.interactive.run_benchmark import warmup_warning

    warning = warmup_warning(0)
    assert warning is not None
    assert "first-run cache effects" in warning
    assert "--warmups 1" in warning
    assert warmup_warning(1) is None
    assert warmup_warning(2) is None
