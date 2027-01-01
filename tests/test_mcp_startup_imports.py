"""The module MCP entry and lean prelude keep startup imports light."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from openbrowser import _should_setup_logging
from openbrowser.mcp import catalog
from openbrowser.mcp.catalog import load_tool_definitions
from openbrowser.mcp.lean_prelude import _restore_signals

ROOT = Path(__file__).parents[1]


def _run_child(source: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("OPENBROWSER_SETUP_LOGGING", None)
    return subprocess.run(
        [sys.executable, "-B", "-c", source],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_should_setup_logging_skips_mcp_module_entry(monkeypatch):
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "openbrowser.mcp"])
    assert _should_setup_logging(["openbrowser/mcp/__main__.py"], {}) is False
    assert _should_setup_logging([], {}) is False
    assert _should_setup_logging(["python", "-m", "openbrowser.mcp"], {"OPENBROWSER_SETUP_LOGGING": "false"}) is False

    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "openbrowser.mcp.lean"])
    assert _should_setup_logging(["lean.py"], {}) is False

    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "openbrowser.mcp.server"])
    assert _should_setup_logging(["python"], {}) is True

    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "some.other.module"])
    assert _should_setup_logging(["python"], {}) is True

    monkeypatch.setattr(sys, "orig_argv", ["python", "script.py"])
    assert _should_setup_logging(["python", "script.py"], {}) is True


def test_module_entry_does_not_import_logging_config():
    result = _run_child(
        "import sys\n"
        "sys.orig_argv = ['python', '-m', 'openbrowser.mcp']\n"
        "import openbrowser\n"
        "print('logging_config', 'openbrowser.logging_config' in sys.modules)\n"
        "print('logging', 'logging' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["logging_config False", "logging False"]


def test_lean_prelude_imports_stay_light():
    result = _run_child(
        "import sys\n"
        "sys.orig_argv = ['python', '-m', 'openbrowser.mcp']\n"
        "import openbrowser.mcp.lean_prelude\n"
        "for name in ('typing', 'contextlib', 'pathlib', 'asyncio', 'logging'):\n"
        "    print(name, name in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    expected = [f"{name} False" for name in ("typing", "contextlib", "pathlib", "asyncio", "logging")]
    assert result.stdout.splitlines() == expected


def test_catalog_load_caches_the_parsed_catalog():
    first = catalog._load()
    second = catalog._load()
    assert first is second
    assert set(first) == {"compact_modern", "default_modern", "compact_legacy", "default_legacy"}

    catalog._CATALOG = None
    reloaded = catalog._load()
    assert reloaded == first
    assert reloaded is not first


def test_load_tool_definitions_returns_fresh_copies():
    one = load_tool_definitions(modern=True)
    two = load_tool_definitions(modern=True)
    assert one == two
    assert one is not two
    assert all(tool is not other for tool, other in zip(one, two, strict=True))


def test_restore_signals_ignores_unusable_signals():
    previous = signal.getsignal(signal.SIGTERM)
    _restore_signals([(signal.SIGTERM, previous), (10**6, previous)])
    assert signal.getsignal(signal.SIGTERM) == previous
