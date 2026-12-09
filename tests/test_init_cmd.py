"""Tests for the init command without the optional InquirerPy TUI."""

from __future__ import annotations

import os
import subprocess
import sys

from click.testing import CliRunner


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "openbrowser.cli_entry", *args],
        capture_output=True,
        text=True,
        timeout=60,
        env=dict(os.environ),
    )


def test_init_help_works_without_the_optional_tui():
    result = _run_cli("init", "--help")

    assert result.returncode == 0, result.stderr
    assert "Generate an openbrowser template" in result.stdout
    assert "InquirerPy" not in result.stderr


def test_plain_prompt_fallback_creates_the_template(monkeypatch, tmp_path):
    from openbrowser import init_cmd

    monkeypatch.setattr(init_cmd, "_INQUIRER_AVAILABLE", False)
    monkeypatch.setattr(
        init_cmd,
        "_get_template_list",
        lambda: {"default": {"description": "Starter template", "file": "default.py"}},
    )
    monkeypatch.setattr(init_cmd, "_get_template_content", lambda file: "print('hello')\n")
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(init_cmd.main, [], input="1\n")

    assert result.exit_code == 0, result.output
    written = tmp_path / "default" / "main.py"
    assert written.is_file()
    assert written.read_text(encoding="utf-8") == "print('hello')\n"
