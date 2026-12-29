"""Tests for the config status CLI fast path and prompt gate."""

import json
import os
import subprocess
import sys
from pathlib import Path

from openbrowser.cli import CliMode, select_cli_mode

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(args: list[str], *, env: dict[str, str], cwd: Path | None = None):
    return subprocess.run(
        [sys.executable, *args],
        cwd=cwd or PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _base_env(config_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["OPENBROWSER_CONFIG_PATH"] = str(config_path)
    for name in (
        "OPENBROWSER_CONFIG_DIR",
        "OPENBROWSER_HEADLESS",
        "OPENBROWSER_ALLOWED_DOMAINS",
        "OPENBROWSER_USER_DATA_DIR",
        "OPENBROWSER_STORAGE_STATE",
        "OPENBROWSER_PROXY_URL",
        "OPENBROWSER_NO_PROXY",
        "OPENBROWSER_PROXY_USERNAME",
        "OPENBROWSER_PROXY_PASSWORD",
    ):
        env.pop(name, None)
    return env


def test_mode_selection_prefers_prompt_and_recognizes_config():
    assert select_cli_mode(["config", "status"]) is CliMode.CONFIG
    assert select_cli_mode(["-p", "config status"]) is None
    assert select_cli_mode(["-p", "config"]) is None


def test_config_status_through_console_entrypoint(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text("NOT JSON {{{")
    result = _run(["-m", "openbrowser.cli_entry", "config", "status"], env=_base_env(config_path))

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["phase"] == "invalid"
    assert payload["error_code"] == "config_invalid_json"
    assert payload["browser_start_allowed"] is False
    assert config_path.read_text() == "NOT JSON {{{"


def test_config_status_through_module_fast_path(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text("NOT JSON {{{")
    result = _run(["-m", "openbrowser.cli", "config", "status"], env=_base_env(config_path))

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["phase"] == "invalid"


def test_unknown_config_subcommand_exits_2(tmp_path):
    config_path = tmp_path / "config.json"
    result = _run(["-m", "openbrowser.cli", "config", "unknown"], env=_base_env(config_path))

    assert result.returncode == 2
    assert "Usage: openbrowser-ai config status" in result.stderr


def test_prompt_mode_rejects_invalid_config_before_start(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text("NOT JSON {{{")
    result = _run(["-m", "openbrowser.cli", "-p", "hello"], env=_base_env(config_path))

    assert result.returncode == 1
    assert "Config error [config_invalid_json]" in result.stderr
    assert str(config_path) in result.stderr
    assert "unique backup" in result.stderr
    assert config_path.read_text() == "NOT JSON {{{"


def test_config_status_does_not_echo_rejected_values(tmp_path):
    config_path = tmp_path / "config.json"
    secret = "SENTINEL-CLI-SECRET-3fd7"
    config_path.write_text(
        json.dumps(
            {
                "browser_profile": {"profile-a": {"id": "profile-a", "default": True, "headless": secret}},
                "llm": {},
                "agent": {},
            }
        )
    )
    result = _run(["-m", "openbrowser.cli", "config", "status"], env=_base_env(config_path))

    assert result.returncode == 0, result.stderr
    assert secret not in result.stdout
    assert secret not in result.stderr
    assert json.loads(result.stdout)["phase"] == "invalid"


def test_config_help_through_console_entrypoint(tmp_path):
    result = _run(["-m", "openbrowser.cli_entry", "config", "--help"], env=_base_env(tmp_path / "config.json"))

    assert result.returncode == 0, result.stderr
    assert "Usage: openbrowser-ai config [status]" in result.stdout
    assert "status" in result.stdout


def test_config_help_through_module_fast_path(tmp_path):
    result = _run(["-m", "openbrowser.cli", "config", "-h"], env=_base_env(tmp_path / "config.json"))

    assert result.returncode == 0, result.stderr
    assert "Usage: openbrowser-ai config [status]" in result.stdout


EXPECTED_CONFIG_HELP = (
    "Usage: openbrowser-ai config [status]\n"
    "\n"
    "Print the resolved OpenBrowser configuration.\n"
    "\n"
    "Commands:\n"
    "  status   Print the resolved configuration as JSON.\n"
)

HEAVY_PROBE = (
    "import json, runpy, sys\n"
    "sys.argv = ['openbrowser-ai', *ARGS]\n"
    "rc = 0\n"
    "try:\n"
    "    runpy.run_module(MODULE, run_name='__main__', alter_sys=False)\n"
    "except SystemExit as error:\n"
    "    rc = error.code\n"
    "heavy = sorted(\n"
    "    name for name in sys.modules\n"
    "    if name.split('.')[0] in {'asyncio', 'click', 'dotenv', 'pydantic'}\n"
    "    or name.startswith((\n"
    "        'openbrowser.config',\n"
    "        'openbrowser.telemetry',\n"
    "        'openbrowser.utils',\n"
    "        'openbrowser.logging_config',\n"
    "        'openbrowser.browser',\n"
    "    ))\n"
    ")\n"
    "print('@@' + json.dumps({'rc': rc, 'heavy': heavy}))\n"
)


def _probe_config_help(module: str, args: list[str], config_path: Path):
    code = HEAVY_PROBE.replace("ARGS", repr(args)).replace("MODULE", repr(module))
    env = {**_base_env(config_path), "PYTHONPATH": str(PROJECT_ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    result = _run(["-c", code], env=env)
    marker_index = result.stdout.rfind("@@")
    assert marker_index >= 0, (result.returncode, result.stdout, result.stderr)
    payload = json.loads(result.stdout[marker_index + 2 :].strip())
    stdout = result.stdout[:marker_index]
    return result, payload, stdout


def test_config_help_text_is_static_and_exact():
    from openbrowser.cli_modes import config_help_text

    assert config_help_text(["config", "--help"]) == EXPECTED_CONFIG_HELP
    assert config_help_text(["config", "-h"]) == EXPECTED_CONFIG_HELP
    assert config_help_text(["config", "--help", "extra"]) == EXPECTED_CONFIG_HELP
    assert config_help_text(["config"]) is None
    assert config_help_text(["config", "status", "--help"]) is None
    assert config_help_text(["config", "bogus"]) is None
    assert config_help_text(["daemon", "--help"]) is None


def test_config_help_fast_path_guards_mode_and_help_flag():
    from openbrowser.cli_entry import _config_help_fast_path

    assert _config_help_fast_path(["openbrowser-ai", "config", "status"]) is False
    assert _config_help_fast_path(["openbrowser-ai", "config", "bogus"]) is False
    assert _config_help_fast_path(["openbrowser-ai", "config", "status", "--help"]) is False
    assert _config_help_fast_path(["openbrowser-ai", "-p", "config", "--help"]) is False
    assert _config_help_fast_path(["openbrowser-ai", "--mcp", "config", "--help"]) is False


def test_config_help_skips_heavy_imports_through_console_entrypoint(tmp_path):
    result, payload, stdout = _probe_config_help(
        "openbrowser.cli_entry", ["config", "--help"], tmp_path / "config.json"
    )
    assert payload["rc"] == 0, result.stderr
    assert payload["heavy"] == []
    assert stdout == EXPECTED_CONFIG_HELP


def test_config_help_skips_heavy_imports_through_module_path(tmp_path):
    result, payload, stdout = _probe_config_help("openbrowser.cli", ["config", "-h"], tmp_path / "config.json")
    assert payload["rc"] == 0, result.stderr
    assert payload["heavy"] == []
    assert stdout == EXPECTED_CONFIG_HELP


def test_config_help_wins_over_extra_tokens_but_not_status_help(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text("NOT JSON {{{")
    result = _run(
        ["-m", "openbrowser.cli_entry", "config", "--help", "extra"],
        env=_base_env(config_path),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == EXPECTED_CONFIG_HELP

    status = _run(
        ["-m", "openbrowser.cli_entry", "config", "status", "--help"],
        env=_base_env(config_path),
    )
    assert status.returncode == 0, status.stderr
    assert json.loads(status.stdout)["phase"] == "invalid"


def test_config_unknown_subcommand_exits_2(tmp_path):
    config_path = tmp_path / "config.json"
    result = _run(["-m", "openbrowser.cli_entry", "config", "unknown"], env=_base_env(config_path))
    assert result.returncode == 2
    assert "Usage: openbrowser-ai config status" in result.stderr


def test_config_version_flag_keeps_version_mode_precedence(tmp_path):
    config_path = tmp_path / "config.json"
    result = _run(["-m", "openbrowser.cli_entry", "config", "--version"], env=_base_env(config_path))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() and "Usage:" not in result.stdout


def test_config_without_subcommand_still_prints_status(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text("NOT JSON {{{")
    result = _run(["-m", "openbrowser.cli_entry", "config"], env=_base_env(config_path))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["phase"] == "invalid"
