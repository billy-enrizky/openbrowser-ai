"""Tests for the unknown-root-command fast path."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

UNKNOWN_COMMAND_ARGS: list[list[str]] = [
    ["doctor"],
    ["bogus"],
    ["help"],
    ["BOGUS"],
    ["doctor", "--help"],
    ["doctor", "--bogus"],
    ["doctor", "foo"],
    ["scrap"],
    ["serch"],
    ["warmm"],
    ["123"],
    ["do'ctor"],
    [""],
    ["é"],
]

FAST_PROBE = (
    "import json, sys\n"
    "args = json.loads(sys.argv[1])\n"
    "prog = json.loads(sys.argv[2])\n"
    "sys.argv = [prog, *args]\n"
    "from openbrowser import cli_entry\n"
    "rc = 0\n"
    "try:\n"
    "    cli_entry.cli()\n"
    "except SystemExit as exc:\n"
    "    rc = exc.code if isinstance(exc.code, int) else 1\n"
    "heavy = sorted(\n"
    "    name for name in sys.modules\n"
    "    if name.split('.')[0] in {'asyncio', 'click', 'difflib', 'dotenv', 'hashlib'}\n"
    "    or name.split('.')[0] in {'pathlib', 'pydantic', 'shutil'}\n"
    "    or name.startswith(('openbrowser.config', 'openbrowser.telemetry', 'openbrowser.utils'))\n"
    ")\n"
    "print('@@' + json.dumps({'rc': rc, 'heavy': heavy, 'modules': len(sys.modules)}))\n"
)


def _click_unknown(args: list[str], program: str = "openbrowser-ai") -> tuple[int, str, str]:
    """Run the real Click group for an unknown-root-command invocation."""
    from openbrowser.cli import main as group

    stdout = io.StringIO()
    stderr = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            group.main(args=args, prog_name=program, standalone_mode=True)
        except SystemExit as error:
            code = error.code if isinstance(error.code, int) else 1
    return code, stdout.getvalue(), stderr.getvalue()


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


def _probe(args: list[str], tmp_path: Path, program: str = "openbrowser-ai"):
    result = subprocess.run(
        [sys.executable, "-B", "-c", FAST_PROBE, json.dumps(args), json.dumps(program)],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path),
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-400:], result.stderr[-400:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    return result, payload, result.stdout[:marker]


@pytest.mark.parametrize("args", UNKNOWN_COMMAND_ARGS)
def test_unknown_command_text_matches_live_click(args):
    from openbrowser.cli_help_text import unknown_command_text

    code, stdout, stderr = _click_unknown(args)
    assert code == 2
    assert stdout == ""
    assert unknown_command_text(args, program="openbrowser-ai") == stderr


def test_root_commands_match_registered_commands_in_order():
    from openbrowser.cli import main as group
    from openbrowser.cli_help_text import ROOT_COMMANDS

    assert tuple(group.commands) == ROOT_COMMANDS
    assert len(ROOT_COMMANDS) == len(set(ROOT_COMMANDS))


def test_unknown_command_text_declines_real_commands_and_non_plain_args():
    from openbrowser.cli_help_text import ROOT_COMMANDS, unknown_command_text

    for name in ROOT_COMMANDS:
        assert unknown_command_text([name], program="openbrowser-ai") is None
    for args in (
        [],
        ["--help"],
        ["-h"],
        ["mcp"],
        ["--bogus", "doctor"],
        ["--debug", "doctor"],
        ["--model", "x", "doctor"],
        ["-c", "print(1)", "doctor"],
        ["--", "doctor"],
    ):
        assert unknown_command_text(args, program="openbrowser-ai") is None


@pytest.mark.parametrize("version", [(8, 1), (8, 4), (8, 5)])
def test_unknown_command_text_usage_tracks_click_minor(version):
    from openbrowser.cli_help_text import unknown_command_text

    usage = (
        "Usage: openbrowser-ai [OPTIONS] [COMMAND] [ARGS]..."
        if version == (8, 5)
        else "Usage: openbrowser-ai [OPTIONS] COMMAND [ARGS]..."
    )
    text = unknown_command_text(["doctor"], program="openbrowser-ai", click_version=version)
    assert text == f"{usage}\nTry 'openbrowser-ai --help' for help.\n\nError: No such command 'doctor'.\n"


@pytest.mark.parametrize("version", [(8, 4), (8, 5)])
def test_unknown_command_text_suggestions_match_click_8_4_and_8_5(version):
    from openbrowser.cli_help_text import unknown_command_text

    usage = (
        "Usage: openbrowser-ai [OPTIONS] [COMMAND] [ARGS]..."
        if version == (8, 5)
        else "Usage: openbrowser-ai [OPTIONS] COMMAND [ARGS]..."
    )

    def error(name: str, suffix: str) -> str:
        return f"{usage}\nTry 'openbrowser-ai --help' for help.\n\nError: No such command {name!r}.{suffix}\n"

    assert unknown_command_text(["warmm"], program="openbrowser-ai", click_version=version) == error(
        "warmm", " Did you mean 'warm'?"
    )
    assert unknown_command_text(["scrap"], program="openbrowser-ai", click_version=version) == error(
        "scrap", " (Did you mean one of: 'crawl', 'scrape'?)"
    )
    assert unknown_command_text(["serch"], program="openbrowser-ai", click_version=version) == error(
        "serch", " (Did you mean one of: 'search', 'web-search'?)"
    )
    assert unknown_command_text(["doctor"], program="openbrowser-ai", click_version=version) == error("doctor", "")


def test_unknown_command_text_omits_suggestions_before_click_8_4():
    from openbrowser.cli_help_text import unknown_command_text

    text = unknown_command_text(["warmm"], program="openbrowser-ai", click_version=(8, 3))
    assert text is not None
    assert text.endswith("Error: No such command 'warmm'.\n")


@pytest.mark.parametrize("version", [(7, 0), (8, 0), (8, 6), (9, 0)])
def test_unknown_command_text_declines_unsupported_click(version):
    from openbrowser.cli_help_text import unknown_command_text

    assert unknown_command_text(["doctor"], program="openbrowser-ai", click_version=version) is None


def test_unknown_command_text_declines_module_execution(monkeypatch):
    from openbrowser import cli_help_text

    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__="openbrowser"))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", "doctor"])
    assert cli_help_text.unknown_command_text(["doctor"]) is None


@pytest.mark.parametrize("args", [["doctor"], ["bogus"], ["doctor", "--help"], ["doctor", "--bogus"], ["scrap"]])
def test_console_unknown_command_fast_path_skips_heavy_imports(args, tmp_path):
    from openbrowser.cli_help_text import unknown_command_text

    result, payload, stdout = _probe(args, tmp_path)
    assert result.returncode == 0, result.stderr
    assert payload["rc"] == 2
    assert payload["heavy"] == []
    assert stdout == ""
    assert result.stderr == unknown_command_text(args, program="openbrowser-ai")
    assert not (tmp_path / ".cache" / "openbrowser").exists()


@pytest.mark.parametrize("program", ["ob", "openbrowser-ai.exe"])
def test_console_unknown_command_uses_the_click_program_name(program, tmp_path):
    args = ["doctor"]
    code, stdout, stderr = _click_unknown(args, program=program)
    assert code == 2 and stdout == ""
    result, payload, probe_stdout = _probe(args, tmp_path, program=program)
    assert payload["rc"] == 2
    assert probe_stdout == ""
    assert result.stderr == stderr
    assert result.stderr.startswith(f"Usage: {program} ")
    assert f"Try '{program} --help' for help." in result.stderr


def test_console_unknown_command_keeps_version_mode(tmp_path):
    from openbrowser._dist_version import installed_version

    result, payload, stdout = _probe(["doctor", "--version"], tmp_path)
    assert payload["rc"] == 0
    assert stdout == installed_version() + "\n"
    assert result.stderr == ""


def test_console_unknown_command_keeps_no_such_option_error(tmp_path):
    result, payload, stdout = _probe(["--bogus", "doctor"], tmp_path)
    assert payload["rc"] == 2
    assert stdout == ""
    assert "No such option: --bogus" in result.stderr
    assert "No such command" not in result.stderr


def test_console_unknown_command_keeps_debug_option_click_path(tmp_path):
    args = ["--debug", "doctor"]
    code, stdout, stderr = _click_unknown(args)
    assert code == 2 and stdout == ""
    result, payload, probe_stdout = _probe(args, tmp_path)
    assert payload["rc"] == 2
    assert probe_stdout == ""
    assert result.stderr == stderr


def test_console_unknown_command_keeps_root_help_before_token(tmp_path):
    result, payload, stdout = _probe(["--help", "doctor"], tmp_path)
    assert payload["rc"] == 0
    assert stdout.startswith("Usage: openbrowser-ai [OPTIONS]")
    assert result.stderr == ""


def test_console_unknown_command_keeps_bare_mcp_hint(tmp_path):
    result, payload, _stdout = _probe(["mcp"], tmp_path)
    assert payload["rc"] == 2
    assert "openbrowser-ai --mcp" in result.stderr
    assert "No such command" not in result.stderr


def test_module_execution_unknown_command_stays_on_click(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "openbrowser.cli_entry", "doctor"],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path),
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "Usage: python -m openbrowser.cli_entry [OPTIONS] COMMAND [ARGS]..." in result.stderr
    assert "Error: No such command 'doctor'." in result.stderr
