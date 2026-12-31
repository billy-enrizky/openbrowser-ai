"""Tests for the `attach` CLI fast path."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from click.testing import CliRunner

from openbrowser.cli import main as group
from openbrowser.cli_entry import _attach_fast_path, _parse_attach_args
from openbrowser.code_use.attach import AttachResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VALID_ATTACH_ARGS: list[list[str]] = [
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')"],
    ["--cdp-url=http://localhost:9222", "--code=print('ok')"],
    ["-c", "print('ok')", "--cdp-url", "http://localhost:9222"],
    ["--cdp-url", "http://localhost:9222", "-cprint('ok')"],
    ["--cdp-url", "http://localhost:9222", "-c=print('ok')"],
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--timeout", "5"],
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--timeout=5.5"],
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--timeout", "1e2"],
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--timeout", "-1"],
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--max-output", "0"],
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--max-output=250", "--timeout", "3"],
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--max-output", "+5"],
    ["--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--max-output", "1_0"],
    ["--cdp-url", "--code", "-c", "x"],
    ["-c", "--help", "--cdp-url", "http://localhost:9222"],
]

FALLBACK_ATTACH_ARGS: list[list[str]] = [
    [],
    ["--cdp-url", "http://localhost:9222"],
    ["-c", "print('ok')"],
    ["--cdp-url", "http://localhost:9222", "-c"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "--bogus"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "extra"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "--max-output", "-1"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "--max-output", "1.5"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "--timeout", "abc"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "--cdp-url", "http://localhost:9333"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "--"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "--help"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "-h"],
    ["--cdp-url", "http://localhost:9222", "-c", "x", "-X"],
]

FAST_PROBE = (
    "import json, os, sys\n"
    "args = json.loads(sys.argv[1])\n"
    "sys.argv = ['openbrowser-ai', *args]\n"
    "from openbrowser import cli_entry\n"
    "rc = 0\n"
    "try:\n"
    "    cli_entry.cli()\n"
    "except SystemExit as exc:\n"
    "    rc = exc.code if isinstance(exc.code, int) else 0\n"
    "banned = sorted(\n"
    "    name for name in sys.modules\n"
    "    if name.split('.')[0] in {'click', 'pydantic'}\n"
    "    or name in {'openbrowser.cli', 'openbrowser.config', 'openbrowser.telemetry', 'openbrowser.utils'}\n"
    "    or name.startswith(('openbrowser.config.', 'openbrowser.telemetry.', 'openbrowser.utils.'))\n"
    ")\n"
    "print('@@' + json.dumps({'rc': rc, 'banned': banned, 'modules': len(sys.modules)}))\n"
)


def _probe_env(home: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(home)
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env["OPENBROWSER_CONFIG_DIR"] = str(home / "config")
    env["OPENBROWSER_SETUP_LOGGING"] = "false"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return env


def _run_fast(args: list[str]) -> tuple[bool, int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = 0
    handled = False
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            handled = _attach_fast_path(["openbrowser-ai", "attach", *args])
        except SystemExit as exc:
            handled = True
            rc = exc.code if isinstance(exc.code, int) else 0
    return handled, rc, out.getvalue(), err.getvalue()


def _click_invoke(args: list[str]):
    return CliRunner().invoke(group, ["attach", *args])


@pytest.mark.parametrize("args", VALID_ATTACH_ARGS)
def test_fast_path_matches_click_for_valid_invocations(args):
    click_mock = AsyncMock(return_value=AttachResult(0, stdout="ok", stderr=""))
    with patch("openbrowser.code_use.attach.run_attach_code", click_mock):
        click_result = _click_invoke(args)

    fast_mock = AsyncMock(return_value=AttachResult(0, stdout="ok", stderr=""))
    with patch("openbrowser.code_use.attach.run_attach_code", fast_mock):
        handled, rc, out, err = _run_fast(args)

    assert handled is True
    assert rc == click_result.exit_code == 0
    assert out == click_result.stdout
    assert err == click_result.stderr
    assert fast_mock.await_args.args == click_mock.await_args.args
    assert fast_mock.await_args.kwargs == click_mock.await_args.kwargs


@pytest.mark.parametrize("args", FALLBACK_ATTACH_ARGS)
def test_fast_path_declines_incomplete_or_noncanonical_forms(args):
    assert _parse_attach_args(args) is None
    handled, rc, out, err = _run_fast(args)
    assert handled is False
    assert rc == 0
    assert out == ""
    assert err == ""


def test_fast_path_ignores_non_attach_commands():
    assert _attach_fast_path(["openbrowser-ai"]) is False
    assert _attach_fast_path(["openbrowser-ai", "map", "https://example.com"]) is False
    assert _attach_fast_path(["openbrowser-ai", "--debug", "attach", "-c", "x"]) is False


def test_fast_path_preserves_duplicate_option_click_fallback():
    args = ["--cdp-url", "http://localhost:9222", "-c", "x", "--timeout", "1", "--timeout", "2"]
    assert _parse_attach_args(args) is None
    click_mock = AsyncMock(return_value=AttachResult(0, stdout="ok", stderr=""))
    with patch("openbrowser.code_use.attach.run_attach_code", click_mock):
        result = _click_invoke(args)
    assert result.exit_code == 0
    assert click_mock.await_args.kwargs["deadline"] == 2.0


def test_fast_path_and_click_agree_on_invalid_cdp_url_error(tmp_path):
    args = ["--cdp-url", "file:///tmp/chrome", "-c", "print(1)"]
    click_result = _click_invoke(args)
    handled, rc, out, err = _run_fast(args)
    assert handled is True
    assert rc == click_result.exit_code == 2
    assert out == click_result.stdout == ""
    assert err == click_result.stderr
    assert "Error: attach_invalid_request" in err


@pytest.mark.parametrize(
    "args",
    [
        ["attach", "--cdp-url", "file:///tmp/chrome", "-c", "print(1)"],
        ["attach", "--cdp-url=file:///tmp/chrome", "--code=print(1)", "--timeout", "5", "--max-output", "7"],
    ],
)
def test_console_attach_fast_path_skips_click_pydantic_and_cli(args, tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-c", FAST_PROBE, json.dumps(args)],
        capture_output=True,
        text=True,
        timeout=60,
        env=_probe_env(tmp_path),
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-400:], result.stderr[-400:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    assert payload["rc"] == 2
    assert payload["banned"] == []
    assert "Error: attach_invalid_request" in result.stderr


def test_console_attach_fallback_still_reaches_click_error(tmp_path):
    args = ["attach", "--cdp-url", "file:///tmp/chrome", "-c", "print(1)", "--max-output", "-1"]
    result = subprocess.run(
        [sys.executable, "-B", "-c", FAST_PROBE, json.dumps(args)],
        capture_output=True,
        text=True,
        timeout=60,
        env=_probe_env(tmp_path),
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-400:], result.stderr[-400:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    assert payload["rc"] == 2
    assert "click" in payload["banned"]
    assert "--max-output" in result.stderr
    assert "x>=0" in result.stderr
