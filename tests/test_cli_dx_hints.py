"""CLI DX hints for the two most common mis-invocations."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from openbrowser.cli_arguments import execute_code_trailing_error
from openbrowser.cli_entry import cli
from openbrowser.cli_modes import mcp_command_hint

ROOT = Path(__file__).parents[1]


def _run_cli(args: list[str], timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "openbrowser.cli_entry", *args],
        check=False,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "OPENBROWSER_SETUP_LOGGING": "false"},
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_mcp_command_hint_answers_the_bare_command():
    hint = mcp_command_hint(["mcp"])
    assert hint is not None
    assert "openbrowser-ai --mcp" in hint
    assert "not a command" in hint


@pytest.mark.parametrize("args", [[], ["--mcp"], ["-p", "mcp"], ["daemon", "status"]])
def test_mcp_command_hint_ignores_other_argv(args):
    assert mcp_command_hint(args) is None


def test_execute_code_trailing_error_names_headless_recovery():
    message = execute_code_trailing_error(["--headless"])
    assert "unexpected arguments after -c CODE: --headless" in message
    assert "OPENBROWSER_HEADLESS=true" in message
    assert "daemon restart" in message


def test_execute_code_trailing_error_stays_generic_for_unknown_options():
    message = execute_code_trailing_error(["--unknown"])
    assert "Only --reset-before is accepted after -c CODE." in message
    assert "OPENBROWSER_HEADLESS" not in message


def test_cli_entry_rejects_bare_mcp_with_hint(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", "mcp"])
    with pytest.raises(SystemExit) as excinfo:
        cli()
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "openbrowser-ai --mcp" in stderr
    assert "Traceback" not in stderr


def test_cli_entry_rejects_options_after_execute_code():
    result = _run_cli(["-c", "print(1)", "--headless"])
    assert result.returncode == 2
    assert "unexpected arguments after -c CODE: --headless" in result.stderr
    assert "OPENBROWSER_HEADLESS=true" in result.stderr
    assert "Traceback" not in result.stderr
