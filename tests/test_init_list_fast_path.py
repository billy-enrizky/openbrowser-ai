"""Tests for the `init --list` fast path in `openbrowser.cli_entry`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUNDLE = PROJECT_ROOT / "src" / "openbrowser" / "cli_templates" / "bundled_templates.json"

PROBE = """
import json, os, sys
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
    "click": "click" in sys.modules,
    "rich": "rich.console" in sys.modules,
    "urllib": "urllib.request" in sys.modules,
    "init_cmd": "openbrowser.init_cmd" in sys.modules,
    "cli_tree": "openbrowser.cli" in sys.modules,
    "setup_logging": os.environ.get("OPENBROWSER_SETUP_LOGGING"),
}))
"""


def _env(home: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HOME"] = str(home)
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env["OPENBROWSER_CONFIG_DIR"] = str(home / "config")
    env.pop("OPENBROWSER_CONFIG_PATH", None)
    env.pop("OPENBROWSER_SETUP_LOGGING", None)
    for name in ("COLUMNS", "FORCE_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE", "JUPYTER_COLUMNS"):
        env.pop(name, None)
    if extra:
        env.update(extra)
    return env


def _probe(args: list[str], tmp_path: Path, extra: dict[str, str] | None = None):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    result = subprocess.run(
        [sys.executable, "-c", PROBE, json.dumps(args)],
        cwd=PROJECT_ROOT,
        env=_env(home, extra),
        capture_output=True,
        text=True,
        timeout=60,
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-500:], result.stderr[-500:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    return result, payload, result.stdout[:marker]


def _module(args: list[str], tmp_path: Path, extra: dict[str, str] | None = None):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return subprocess.run(
        [sys.executable, "-m", "openbrowser.cli", *args],
        cwd=PROJECT_ROOT,
        env=_env(home, extra),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _normalize_prog(text: str) -> str:
    return text.replace("python -m openbrowser.cli", "openbrowser-ai")


def _manifest_output() -> str:
    templates = json.loads(BUNDLE.read_text(encoding="utf-8"))["templates"]
    lines = ["\nAvailable templates:\n\n"]
    for name, info in templates.items():
        lines.append(f"  {name:12} - {info['description']}\n")
    lines.append("\n")
    return "".join(lines)


def test_init_list_skips_click_rich_and_init_cmd(tmp_path):
    result, payload, stdout = _probe(["init", "--list"], tmp_path)
    assert payload["rc"] == 0, result.stderr
    assert payload["click"] is False
    assert payload["rich"] is False
    assert payload["urllib"] is False
    assert payload["init_cmd"] is False
    assert payload["cli_tree"] is False
    assert payload["setup_logging"] is None
    assert stdout == _manifest_output()
    assert result.stderr == ""


def test_init_list_matches_the_module_path_byte_for_byte(tmp_path):
    result, payload, stdout = _probe(["init", "--list"], tmp_path)
    assert payload["rc"] == 0, result.stderr
    module = _module(["init", "--list"], tmp_path)
    assert module.returncode == 0, module.stderr
    assert module.stdout == stdout
    assert module.stderr == result.stderr


def test_init_short_l_alias_uses_the_fast_path(tmp_path):
    result, payload, stdout = _probe(["init", "-l"], tmp_path)
    assert payload["rc"] == 0, result.stderr
    assert payload["click"] is False
    assert payload["rich"] is False
    assert payload["init_cmd"] is False
    module = _module(["init", "-l"], tmp_path)
    assert module.returncode == 0, module.stderr
    assert module.stdout == stdout


def test_init_list_with_force_falls_through_to_click(tmp_path):
    result, payload, stdout = _probe(["init", "--list", "--force"], tmp_path)
    assert payload["rc"] == 0, result.stderr
    assert payload["click"] is True
    assert payload["rich"] is True
    assert payload["init_cmd"] is True
    module = _module(["init", "--list", "--force"], tmp_path)
    assert module.returncode == 0, module.stderr
    assert module.stdout == stdout


def test_init_list_rejects_extra_positional_and_help_shapes(tmp_path):
    for args in (
        ["init", "--list", "extra"],
        ["init", "--list", "--help"],
        ["init", "--help"],
    ):
        result, payload, stdout = _probe(args, tmp_path)
        module = _module(args, tmp_path)
        assert payload["rc"] == module.returncode, args
        assert result.stderr == _normalize_prog(module.stderr), args
        assert stdout == _normalize_prog(module.stdout), args


def test_init_list_declines_when_columns_change_rich_wrapping(tmp_path):
    result, payload, stdout = _probe(["init", "--list"], tmp_path, {"COLUMNS": "30"})
    assert payload["rc"] == 0, result.stderr
    assert payload["click"] is True
    assert payload["rich"] is True
    module = _module(["init", "--list"], tmp_path, {"COLUMNS": "30"})
    assert module.returncode == 0, module.stderr
    assert module.stdout == stdout
    assert module.stdout != _manifest_output()


def test_init_list_declines_when_force_color_would_style_output(tmp_path):
    result, payload, stdout = _probe(["init", "--list"], tmp_path, {"FORCE_COLOR": "1"})
    assert payload["rc"] == 0, result.stderr
    assert payload["rich"] is True
    module = _module(["init", "--list"], tmp_path, {"FORCE_COLOR": "1"})
    assert module.returncode == 0, module.stderr
    assert module.stdout == stdout
    assert "\x1b[" in module.stdout


def test_init_list_guard_declines_tty_and_other_shapes(monkeypatch):
    from openbrowser.cli_entry import _init_list_fast_path

    class Tty:
        def isatty(self):
            return True

    monkeypatch.setattr(sys, "stdout", Tty())
    for name in ("COLUMNS", "FORCE_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE", "JUPYTER_COLUMNS"):
        monkeypatch.delenv(name, raising=False)
    assert _init_list_fast_path(["openbrowser-ai", "init", "--list"]) is False
    monkeypatch.setattr(sys, "stdout", sys.__stdout__)
    assert _init_list_fast_path(["openbrowser-ai", "init", "--list", "--force"]) is False
    assert _init_list_fast_path(["openbrowser-ai", "init", "--list", "x"]) is False
    assert _init_list_fast_path(["openbrowser-ai", "init", "--help"]) is False
    assert _init_list_fast_path(["openbrowser-ai", "init"]) is False
    assert _init_list_fast_path(["openbrowser-ai", "--version"]) is False
    monkeypatch.setenv("COLUMNS", "80")
    assert _init_list_fast_path(["openbrowser-ai", "init", "--list"]) is False


def test_init_list_does_not_touch_the_config_directory(tmp_path):
    config_dir = tmp_path / "home" / "config"
    _probe(["init", "--list"], tmp_path)
    assert not config_dir.exists()
