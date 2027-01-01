"""Tests for the config status fast path in `openbrowser.cli_entry`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROBE = """
import json, sys
args = json.loads(sys.argv[1])
sys.argv = ["openbrowser-ai", *args]
from openbrowser.cli_entry import cli
rc = 0
try:
    cli()
except SystemExit as exc:
    rc = exc.code if isinstance(exc.code, int) else 1
print("@@" + json.dumps({
    "rc": rc,
    "cli_tree": "openbrowser.cli" in sys.modules,
    "config": "openbrowser.config" in sys.modules,
    "click": "click" in sys.modules,
    "dotenv": "dotenv" in sys.modules,
    "pydantic": "pydantic" in sys.modules,
}))
"""


def _env(config_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HOME"] = str(config_dir.parent)
    env["XDG_CACHE_HOME"] = str(config_dir.parent / ".cache")
    env["OPENBROWSER_CONFIG_DIR"] = str(config_dir)
    env["OPENBROWSER_SETUP_LOGGING"] = "false"
    env.pop("OPENBROWSER_CONFIG_PATH", None)
    env.pop("PYTHON_DOTENV_DISABLED", None)
    for name in (
        "ANONYMIZED_TELEMETRY",
        "MCP_TELEMETRY",
        "SKIP_LLM_API_KEY_VERIFICATION",
        "IN_DOCKER",
        "OPENBROWSER_ALLOW_NO_SANDBOX",
        "IS_IN_EVALS",
        "OPENBROWSER_HEADLESS",
    ):
        env.pop(name, None)
    if extra:
        env.update(extra)
    return env


def _probe(args: list[str], config_dir: Path, *, extra_env: dict[str, str] | None = None, cwd: Path | None = None):
    result = subprocess.run(
        [sys.executable, "-c", PROBE, json.dumps(args)],
        cwd=cwd or PROJECT_ROOT,
        env=_env(config_dir, extra_env),
        capture_output=True,
        text=True,
        timeout=60,
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-500:], result.stderr[-500:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    return result, payload, result.stdout[:marker]


def _module(
    args: list[str], config_dir: Path, *, extra_env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "openbrowser.cli", *args],
        cwd=cwd or PROJECT_ROOT,
        env=_env(config_dir, extra_env),
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_config_status_skips_the_click_tree(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{")
    result, payload, stdout = _probe(["config", "status"], config_dir)
    assert payload["rc"] == 0, result.stderr
    assert payload["cli_tree"] is False
    assert payload["click"] is False
    assert payload["config"] is False
    assert payload["pydantic"] is False
    assert json.loads(stdout)["phase"] == "invalid"
    assert (config_dir / "config.json").read_text() == "NOT JSON {{{"


def test_config_status_falls_back_to_full_loader_for_ambiguous_coercion(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text(
        json.dumps(
            {
                "browser_profile": {"p": {"id": "p", "default": "yes", "created_at": "2026-01-01T00:00:00"}},
                "llm": {},
                "agent": {},
            }
        )
    )
    result, payload, stdout = _probe(["config", "status"], config_dir)
    assert payload["rc"] == 0, result.stderr
    assert payload["cli_tree"] is False
    assert payload["click"] is False
    assert payload["config"] is True
    assert payload["pydantic"] is True
    assert json.loads(stdout)["phase"] == "ready"


def test_bare_config_prints_the_same_status_as_the_module_path(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{")
    result, payload, stdout = _probe(["config"], config_dir)
    assert payload["rc"] == 0, result.stderr
    assert payload["cli_tree"] is False
    assert json.loads(stdout)["phase"] == "invalid"
    module = _module(["config"], config_dir)
    assert module.returncode == 0, module.stderr
    assert module.stdout == stdout


def test_config_status_matches_the_module_path_byte_for_byte(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{")
    result, payload, stdout = _probe(["config", "status"], config_dir)
    assert payload["rc"] == 0, result.stderr
    module = _module(["config", "status"], config_dir)
    assert module.returncode == 0, module.stderr
    assert module.stdout == stdout


def test_config_unknown_subcommand_prints_usage_without_config_models(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    result, payload, stdout = _probe(["config", "bogus"], config_dir)
    assert payload["rc"] == 2
    assert stdout == ""
    assert result.stderr == "Usage: openbrowser-ai config status\n"
    assert payload["config"] is False
    assert payload["dotenv"] is False
    assert payload["click"] is False
    assert payload["cli_tree"] is False
    assert not (config_dir / "config.json").exists()


def test_config_unknown_subcommand_matches_the_module_path(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    result, payload, _ = _probe(["config", "bogus"], config_dir)
    module = _module(["config", "bogus"], config_dir)
    assert payload["rc"] == module.returncode == 2
    assert module.stderr == result.stderr


def test_config_status_help_flag_after_status_is_still_status(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("NOT JSON {{{")
    result, payload, stdout = _probe(["config", "status", "--help"], config_dir)
    assert payload["rc"] == 0, result.stderr
    assert json.loads(stdout)["phase"] == "invalid"


def test_config_help_still_wins_before_status(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    result, payload, stdout = _probe(["config", "--help"], config_dir)
    assert payload["rc"] == 0, result.stderr
    assert stdout.startswith("Usage: openbrowser-ai config [status]\n")
    assert payload["config"] is False


def test_config_version_flag_keeps_version_precedence(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    result, payload, stdout = _probe(["config", "--version"], config_dir)
    assert payload["rc"] == 0, result.stderr
    assert stdout.strip()
    assert "Usage:" not in stdout


def test_config_status_fast_path_guard_declines_other_modes():
    from openbrowser.cli_entry import _config_status_fast_path

    assert _config_status_fast_path(["openbrowser-ai", "daemon", "status"]) is False
    assert _config_status_fast_path(["openbrowser-ai", "config", "--help"]) is False
    assert _config_status_fast_path(["openbrowser-ai", "-p", "config", "status"]) is False
    assert _config_status_fast_path(["openbrowser-ai", "--mcp", "config", "status"]) is False
