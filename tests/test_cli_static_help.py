"""Tests for the static Click help fast path."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import click
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUBCOMMANDS = ("attach", "crawl", "init", "map", "scrape", "search", "web-search")
CANONICAL_HELP = [["--help"], *([name, "--help"] for name in SUBCOMMANDS)]
HEAVY_PROBE = (
    "import json, runpy, sys\n"
    "module = sys.argv[1]\n"
    "args = json.loads(sys.argv[2])\n"
    "sys.argv = ['openbrowser-ai', *args]\n"
    "rc = 0\n"
    "try:\n"
    "    runpy.run_module(module, run_name='__main__', alter_sys=False)\n"
    "except SystemExit as error:\n"
    "    rc = error.code\n"
    "heavy = sorted(\n"
    "    name for name in sys.modules\n"
    "    if name.split('.')[0] in {'asyncio', 'click', 'dotenv', 'pydantic'}\n"
    "    or name.startswith((\n"
    "        'openbrowser.config',\n"
    "        'openbrowser.telemetry',\n"
    "        'openbrowser.utils',\n"
    "    ))\n"
    ")\n"
    "print('@@' + json.dumps({'rc': rc, 'heavy': heavy}))\n"
)


def _click_help(
    args: list[str], terminal_width: int = 78, program: str = "openbrowser-ai"
) -> str:
    """Render the live Click help output for a canonical invocation."""
    from openbrowser.cli import main as group

    root = click.Context(group, info_name=program, terminal_width=terminal_width)
    if args == ["--help"]:
        return group.get_help(root) + "\n"
    name = args[0]
    if name == "init":
        from openbrowser.init_cmd import main as init_main

        ctx = click.Context(init_main, info_name=program, terminal_width=terminal_width)
        return init_main.get_help(ctx) + "\n"
    command = group.commands[name]
    ctx = click.Context(command, info_name=name, parent=root, terminal_width=terminal_width)
    return command.get_help(ctx) + "\n"


def _base_env(home: Path, columns: str = "80") -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(home)
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env["OPENBROWSER_CONFIG_DIR"] = str(home / "config")
    env["OPENBROWSER_SOCKET"] = str(home / "missing.sock")
    env["OPENBROWSER_SETUP_LOGGING"] = "false"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    env["COLUMNS"] = columns
    for name in ("OPENBROWSER_CONFIG_PATH", "OPENBROWSER_HEADLESS"):
        env.pop(name, None)
    return env


def _probe(module: str, args: list[str], tmp_path: Path):
    result = subprocess.run(
        [sys.executable, "-B", "-c", HEAVY_PROBE, module, json.dumps(args)],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path),
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-400:], result.stderr[-400:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    return result, payload, result.stdout[:marker]


@pytest.mark.parametrize("args", CANONICAL_HELP)
def test_static_help_matches_click_at_80_columns(args):
    from openbrowser.cli_help_text import static_help_text

    assert static_help_text(args, columns=80, program="openbrowser-ai") == _click_help(args)


def test_static_help_declines_narrow_terminals():
    from openbrowser.cli_help_text import static_help_text

    assert static_help_text(["--help"], columns=79, program="openbrowser-ai") is None
    assert static_help_text(["--help"], columns=40, program="openbrowser-ai") is None
    assert static_help_text(["--help"], columns=80, program="openbrowser-ai") is not None
    assert static_help_text(["--help"], columns=140, program="openbrowser-ai") is not None


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["-h"],
        ["--help", "extra"],
        ["scrape", "-h"],
        ["scrape", "--help", "extra"],
        ["daemon", "--help"],
        ["config", "--help"],
        ["warm", "--help"],
        ["install", "--help"],
        ["bogus", "--help"],
        ["--mcp", "--help"],
        ["-c", "--help"],
        ["-p", "--help"],
    ],
)
def test_static_help_declines_noncanonical_shapes(args):
    from openbrowser.cli_help_text import static_help_text

    assert static_help_text(args, columns=80, program="openbrowser-ai") is None


def test_static_help_substitutes_the_program_name():
    from openbrowser.cli_help_text import ROOT_HELP, static_help_text

    windows = static_help_text(["--help"], columns=80, program="openbrowser-ai.exe")
    assert windows == ROOT_HELP.replace("Usage: openbrowser-ai", "Usage: openbrowser-ai.exe", 1)
    scrape = static_help_text(["scrape", "--help"], columns=80, program="ob")
    assert scrape is not None
    assert scrape.splitlines()[0] == "Usage: ob scrape [OPTIONS] URL..."


def test_program_name_matches_click_detection(monkeypatch):
    from openbrowser import cli_help_text

    monkeypatch.setattr(sys, "argv", ["/usr/local/bin/openbrowser-ai", "--help"])
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=None))
    assert cli_help_text.program_name() == "openbrowser-ai"

    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__="openbrowser"))
    assert cli_help_text.program_name() is None
    assert cli_help_text.static_help_text(["--help"], columns=80) is None


@pytest.mark.parametrize("args", CANONICAL_HELP)
def test_console_help_skips_heavy_imports(args, tmp_path):
    from openbrowser.cli_help_text import static_help_text

    result, payload, stdout = _probe("openbrowser.cli_entry", args, tmp_path)
    assert payload["rc"] == 0, result.stderr
    assert payload["heavy"] == []
    assert stdout == static_help_text(args, columns=80, program="openbrowser-ai")
    assert not list((tmp_path / ".cache" / "openbrowser" / "help").glob("*.txt"))


@pytest.mark.parametrize("args", [["--help"], ["scrape", "--help"], ["init", "--help"]])
def test_module_help_skips_heavy_imports(args, tmp_path):
    from openbrowser.cli_help_text import static_help_text

    result, payload, stdout = _probe("openbrowser.cli", args, tmp_path)
    assert payload["rc"] == 0, result.stderr
    assert payload["heavy"] == []
    assert stdout == static_help_text(args, columns=80, program="openbrowser-ai")


def test_console_dash_h_still_exits_2_like_click(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "openbrowser.cli_entry", "-h"],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path),
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "No such option: -h" in result.stderr


def test_narrow_terminal_help_still_uses_click_wrapping(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "openbrowser.cli_entry", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path, columns="60"),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == _click_help(
        ["--help"], terminal_width=58, program="python -m openbrowser.cli_entry"
    )


def test_static_help_fast_path_guards(monkeypatch):
    from openbrowser.cli_entry import _static_help_fast_path

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=None))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai"])

    assert _static_help_fast_path(["openbrowser-ai", "--help"]) is True
    assert _static_help_fast_path(["openbrowser-ai", "scrape", "--help"]) is True
    assert _static_help_fast_path(["openbrowser-ai", "--mcp", "--help"]) is False
    assert _static_help_fast_path(["openbrowser-ai", "-c", "--help"]) is False
    assert _static_help_fast_path(["openbrowser-ai", "-p", "--help"]) is False
    assert _static_help_fast_path(["openbrowser-ai", "daemon", "--help"]) is False
    assert _static_help_fast_path(["openbrowser-ai", "config", "--help"]) is False
