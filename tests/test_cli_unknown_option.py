"""Tests for the unknown-root-short-option fast path."""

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

UNKNOWN_OPTION_ARGS: list[list[str]] = [
    ["-h"],
    ["-z"],
    ["-H"],
    ["-hz"],
    ["-zh"],
    ["-fh"],
    ["-ffh"],
    ["-x=1"],
    ["-f=1"],
    ["-1"],
    ["-="],
    ["-ch"],
    ["-h", "extra"],
    ["-h", "--help"],
    ["-h", "--mcp"],
    ["-h", "scrape"],
    ["-h", "-p", "x"],
    ["-h", "--template", "default"],
]

FAST_PROBE = (
    "import json, sys\n"
    "args = json.loads(sys.argv[1])\n"
    "sys.argv = ['openbrowser-ai', *args]\n"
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
    "    or name == 'openbrowser.cli'\n"
    ")\n"
    "print('@@' + json.dumps({'rc': rc, 'heavy': heavy}))\n"
)


def _click_unknown_option(args: list[str], program: str = "openbrowser-ai") -> tuple[int, str, str]:
    """Run the real Click group for an unknown-root-option invocation."""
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


def _probe(args: list[str], tmp_path: Path):
    result = subprocess.run(
        [sys.executable, "-B", "-c", FAST_PROBE, json.dumps(args)],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path),
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-400:], result.stderr[-400:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    return result, payload, result.stdout[:marker]


@pytest.mark.parametrize("args", UNKNOWN_OPTION_ARGS)
def test_unknown_option_text_matches_live_click(args):
    from openbrowser.cli_help_text import unknown_option_text

    code, stdout, stderr = _click_unknown_option(args)
    assert code == 2
    assert stdout == ""
    assert unknown_option_text(args, program="openbrowser-ai") == stderr


def test_unknown_option_text_declines_known_and_non_short_args():
    from openbrowser.cli_help_text import unknown_option_text

    for args in (
        [],
        ["--help"],
        ["--bogus"],
        ["-f"],
        ["-o"],
        ["-o", "x"],
        ["-oh"],
        ["-p"],
        ["-p", "x"],
        ["-pf"],
        ["scrape"],
        ["scrape", "-h"],
        ["--", "-h"],
        ["-"],
        ["doctor"],
        ["mcp"],
        ["install"],
        ["config", "-h"],
        ["--debug", "-h"],
        ["--version"],
    ):
        assert unknown_option_text(args, program="openbrowser-ai") is None


@pytest.mark.parametrize("version", [(8, 1), (8, 3)])
def test_unknown_option_text_colon_message_before_click_8_4(version):
    from openbrowser.cli_help_text import unknown_option_text

    text = unknown_option_text(["-h"], program="openbrowser-ai", click_version=version)
    assert text == (
        "Usage: openbrowser-ai [OPTIONS] COMMAND [ARGS]...\n"
        "Try 'openbrowser-ai --help' for help.\n"
        "\n"
        "Error: No such option: -h\n"
    )


@pytest.mark.parametrize(
    "version,usage",
    [
        ((8, 4), "[OPTIONS] COMMAND [ARGS]..."),
        ((8, 5), "[OPTIONS] [COMMAND] [ARGS]..."),
    ],
)
def test_unknown_option_text_quoted_message_from_click_8_4(version, usage):
    from openbrowser.cli_help_text import unknown_option_text

    text = unknown_option_text(["-h"], program="openbrowser-ai", click_version=version)
    assert text == (
        f"Usage: openbrowser-ai {usage}\nTry 'openbrowser-ai --help' for help.\n\nError: No such option '-h'.\n"
    )


def test_unknown_option_text_uses_clicked_character_for_clusters():
    from openbrowser.cli_help_text import unknown_option_text

    for args, name in (
        (["-fh"], "-h"),
        (["-ffh"], "-h"),
        (["-hz"], "-h"),
        (["-zh"], "-z"),
        (["-x=1"], "-x"),
        (["-f=1"], "-="),
        (["-ch"], "-c"),
        (["-1"], "-1"),
    ):
        text = unknown_option_text(args, program="openbrowser-ai", click_version=(8, 3))
        assert text is not None
        assert text.endswith(f"Error: No such option: {name}\n")


@pytest.mark.parametrize("version", [(7, 0), (8, 0), (8, 6), (9, 0)])
def test_unknown_option_text_declines_unsupported_click(version):
    from openbrowser.cli_help_text import unknown_option_text

    assert unknown_option_text(["-h"], program="openbrowser-ai", click_version=version) is None


def test_unknown_option_text_declines_module_execution(monkeypatch):
    from openbrowser import cli_help_text

    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__="openbrowser"))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", "-h"])
    assert cli_help_text.unknown_option_text(["-h"]) is None


def test_unknown_option_text_rewrites_the_program_name():
    from openbrowser.cli_help_text import unknown_option_text

    text = unknown_option_text(["-h"], program="ob")
    assert text == ("Usage: ob [OPTIONS] COMMAND [ARGS]...\nTry 'ob --help' for help.\n\nError: No such option: -h\n")


def test_unknown_option_fast_path_declines_explicit_modes_and_known_options(monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=None))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", "-h"])
    for args in (
        [],
        ["--help"],
        ["--bogus"],
        ["-f"],
        ["-o", "x"],
        ["-p", "x"],
        ["scrape", "-h"],
        ["--", "-h"],
        ["-h", "--version"],
        ["-c", "print(1)"],
    ):
        assert cli_entry._unknown_option_fast_path(["openbrowser-ai", *args]) is False


def test_unknown_option_text_uses_first_token_only_and_is_mode_gated():
    from openbrowser.cli_help_text import unknown_option_text

    assert unknown_option_text(["-p", "x", "-h"], program="openbrowser-ai", click_version=(8, 3)) is None
    for args in (["-h", "--version"], ["-h", "-p", "x"]):
        text = unknown_option_text(args, program="openbrowser-ai", click_version=(8, 3))
        assert text is not None
        assert text.endswith("Error: No such option: -h\n")


@pytest.mark.parametrize("args", [["-h"], ["-z"], ["-fh"], ["-x=1"], ["-h", "extra"]])
def test_console_unknown_option_fast_path_skips_heavy_imports(args, tmp_path):
    from openbrowser.cli_help_text import unknown_option_text

    result, payload, stdout = _probe(args, tmp_path)
    assert payload["rc"] == 2
    assert payload["heavy"] == []
    assert stdout == ""
    assert result.stderr == unknown_option_text(args, program="openbrowser-ai")
    assert not (tmp_path / ".cache" / "openbrowser" / "help").exists()


def _run_console_flag(flag: str, tmp_path: Path):
    code = f"import sys\nsys.argv = ['openbrowser-ai', {flag!r}]\nfrom openbrowser.cli_entry import cli\ncli()\n"
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path),
    )


def test_console_dash_h_is_still_an_error_and_help_still_prints(tmp_path):
    help_result = _run_console_flag("--help", tmp_path)
    assert help_result.returncode == 0
    assert help_result.stdout.startswith("Usage: openbrowser-ai [OPTIONS] COMMAND [ARGS]...")

    error_result = _run_console_flag("-h", tmp_path)
    assert error_result.returncode == 2
    assert error_result.stdout == ""
    assert "Error: No such option: -h" in error_result.stderr


def test_console_dash_h_under_a_pty_keeps_plain_text(tmp_path):
    import pty
    import select

    env = _base_env(tmp_path)
    code = (
        "import sys\n"
        "sys.argv = ['openbrowser-ai', '-h']\n"
        "from openbrowser.cli_entry import cli\n"
        "try:\n"
        "    cli()\n"
        "except SystemExit:\n"
        "    pass\n"
    )
    master, slave = pty.openpty()
    try:
        process = subprocess.Popen(
            [sys.executable, "-B", "-c", code],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            close_fds=True,
        )
        os.close(slave)
        slave = -1
        output = b""
        while True:
            ready, _, _ = select.select([master], [], [], 10)
            if not ready:
                break
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            output += chunk
        process.wait(timeout=30)
    finally:
        if slave >= 0:
            os.close(slave)
        os.close(master)
    assert b"\x1b[" not in output
    assert b"Error: No such option: -h" in output
