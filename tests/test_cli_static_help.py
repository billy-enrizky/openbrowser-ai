"""Tests for the static Click help fast path."""

from __future__ import annotations

import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import click
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUBCOMMANDS = ("attach", "crawl", "init", "install", "map", "scrape", "search", "web-search")
CANONICAL_HELP = [[], ["--help"], *([name, "--help"] for name in SUBCOMMANDS)]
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
    "    if name.split('.')[0] in {'asyncio', 'click', 'dotenv', 'pydantic', 'shutil', 'pathlib', 'hashlib'}\n"
    "    or name.startswith((\n"
    "        'openbrowser.config',\n"
    "        'openbrowser.telemetry',\n"
    "        'openbrowser.utils',\n"
    "    ))\n"
    ")\n"
    "print('@@' + json.dumps({'rc': rc, 'heavy': heavy}))\n"
)


def _click_help(args: list[str], terminal_width: int = 78, program: str = "openbrowser-ai") -> str:
    """Render the live Click help output for a canonical invocation."""
    from openbrowser.cli import main as group

    root = click.Context(group, info_name=program, terminal_width=terminal_width)
    if args in ([], ["--help"]):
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
        ["-h"],
        ["--help", "extra"],
        ["scrape", "-h"],
        ["scrape", "--help", "extra"],
        ["daemon", "--help"],
        ["config", "--help"],
        ["warm", "--help"],
        ["install", "-h"],
        ["--template", "default", "--help"],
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
    from openbrowser.cli_help_text import static_help_text

    canonical = static_help_text(["--help"], columns=80, program="openbrowser-ai")
    windows = static_help_text(["--help"], columns=80, program="openbrowser-ai.exe")
    assert canonical is not None and windows is not None
    assert windows == canonical.replace("Usage: openbrowser-ai", "Usage: openbrowser-ai.exe", 1)
    scrape = static_help_text(["scrape", "--help"], columns=80, program="ob")
    assert scrape is not None
    assert scrape.splitlines()[0] == "Usage: ob scrape [OPTIONS] URL..."


def test_root_help_usage_tracks_click_minor():
    from openbrowser.cli_help_text import static_help_text

    legacy = static_help_text(["--help"], columns=80, program="openbrowser-ai", click_version=(8, 4))
    optional = static_help_text(["--help"], columns=80, program="openbrowser-ai", click_version=(8, 5))
    assert legacy is not None and optional is not None
    assert legacy.splitlines()[0] == "Usage: openbrowser-ai [OPTIONS] COMMAND [ARGS]..."
    assert optional.splitlines()[0] == "Usage: openbrowser-ai [OPTIONS] [COMMAND] [ARGS]..."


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


@pytest.mark.parametrize(
    "args",
    [["--help"], ["scrape", "--help"], ["init", "--help"], ["install", "--help"]],
)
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
    assert "No such option" in result.stderr
    assert "-h" in result.stderr


def test_narrow_terminal_help_still_uses_click_wrapping(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "openbrowser.cli_entry", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path, columns="60"),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == _click_help(["--help"], terminal_width=58, program="python -m openbrowser.cli_entry")


def test_static_help_fast_path_guards(monkeypatch):
    from openbrowser.cli_entry import _static_help_fast_path

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=None))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai"])

    assert _static_help_fast_path(["openbrowser-ai"]) is True
    assert _static_help_fast_path(["openbrowser-ai", "--help"]) is True
    assert _static_help_fast_path(["openbrowser-ai", "scrape", "--help"]) is True
    assert _static_help_fast_path(["openbrowser-ai", "install", "--help"]) is True
    assert _static_help_fast_path(["openbrowser-ai", "--mcp", "--help"]) is False
    assert _static_help_fast_path(["openbrowser-ai", "-c", "--help"]) is False
    assert _static_help_fast_path(["openbrowser-ai", "-p", "--help"]) is False
    assert _static_help_fast_path(["openbrowser-ai", "daemon", "--help"]) is False
    assert _static_help_fast_path(["openbrowser-ai", "config", "--help"]) is False


@pytest.mark.parametrize("package", [None, "openbrowser"])
def test_mcp_help_fast_path_prints_transport_help_without_starting(monkeypatch, capsys, package):
    from openbrowser import cli_entry

    started = []
    fake = types.ModuleType("openbrowser.mcp.lean")

    async def fail():
        started.append(True)

    fake.main = fail
    monkeypatch.setitem(sys.modules, "openbrowser.mcp.lean", fake)
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=package))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", "--mcp", "--help"])

    cli_entry.cli()

    assert started == []
    output = capsys.readouterr().out
    assert "Usage: openbrowser-ai --mcp" in output
    assert "OPENBROWSER_MCP_TRANSPORT=lean" in output
    assert "OPENBROWSER_MCP_TRANSPORT=sdk" in output
    assert 'pip install "openbrowser-ai[mcp]"' in output


def test_mcp_help_module_execution_prints_transport_help(tmp_path):
    from openbrowser.cli_help_text import mcp_help_text

    result = subprocess.run(
        [sys.executable, "-B", "-m", "openbrowser.cli_entry", "--mcp", "--help"],
        capture_output=True,
        text=True,
        input="",
        timeout=60,
        cwd=tmp_path,
        env=_base_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == mcp_help_text(["--mcp", "--help"], program="openbrowser-ai")


@pytest.mark.parametrize(
    "args",
    [
        ["--mcp"],
        ["--mcp", "-h"],
        ["--mcp", "--help", "extra"],
        ["--template", "--help"],
        ["--help"],
    ],
)
def test_mcp_help_text_declines_noncanonical_shapes(args):
    from openbrowser.cli_help_text import mcp_help_text

    assert mcp_help_text(args, program="openbrowser-ai") is None


INSTALL_PROBE = (
    "import json, subprocess, sys\n"
    "calls = []\n"
    "def fail(*args, **kwargs):\n"
    "    calls.append(args)\n"
    "    raise AssertionError('installer must not run')\n"
    "subprocess.run = fail\n"
    "args = json.loads(sys.argv[1])\n"
    "sys.argv = ['openbrowser-ai', *args]\n"
    "from openbrowser import cli_entry\n"
    "rc = 0\n"
    "try:\n"
    "    cli_entry.cli()\n"
    "except SystemExit as exc:\n"
    "    rc = exc.code if isinstance(exc.code, int) else 1\n"
    "print('@@' + json.dumps({'rc': rc, 'calls': calls}))\n"
)


@pytest.mark.parametrize(
    ("args", "expected_rc"),
    [(["install", "--help"], 0), (["install", "-h"], 2)],
)
def test_install_help_never_runs_the_installer(args, expected_rc, tmp_path):
    from openbrowser.cli_help_text import SUBCOMMAND_HELP

    result = subprocess.run(
        [sys.executable, "-B", "-c", INSTALL_PROBE, json.dumps(args)],
        capture_output=True,
        text=True,
        timeout=60,
        env=_base_env(tmp_path),
    )
    marker = result.stdout.rfind("@@")
    assert marker >= 0, (result.returncode, result.stdout[-400:], result.stderr[-400:])
    payload = json.loads(result.stdout[marker + 2 :].strip())
    assert result.returncode == 0, result.stderr
    assert payload == {"rc": expected_rc, "calls": []}
    if expected_rc == 0:
        assert result.stdout[:marker] == SUBCOMMAND_HELP["install"]
    else:
        assert "No such option: -h" in result.stderr


@pytest.mark.parametrize(
    ("args", "expected_rc"),
    [
        (["--template", "default", "--help"], 0),
        (["--template", "default", "-h"], 2),
        (["--template", "--help"], 2),
    ],
)
def test_template_help_never_writes_a_file(args, expected_rc, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    result = subprocess.run(
        [sys.executable, "-B", "-m", "openbrowser.cli_entry", *args],
        capture_output=True,
        text=True,
        input="",
        timeout=60,
        cwd=work,
        env=_base_env(tmp_path),
    )
    assert result.returncode == expected_rc, (result.stdout[-400:], result.stderr[-400:])
    assert not (work / "openbrowser_default.py").exists()
    assert not list(work.glob("openbrowser_*.py"))
    if expected_rc == 0:
        assert result.stdout.startswith("Usage:")
        assert "OpenBrowser - AI Agent for Web Automation" in result.stdout
    else:
        assert result.stdout == ""


def test_click_major_minor_matches_installed_metadata():
    from openbrowser import cli_help_text

    raw = importlib.metadata.version("click")
    major, minor = (int(part) for part in raw.split(".")[:2])
    assert cli_help_text._click_major_minor() == (major, minor)
    assert cli_help_text.click_help_supported() is (major == 8 and 1 <= minor <= 5)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("8.5.1", (8, 5)),
        ("8.1.8", (8, 1)),
        ("9.0.0rc1", (9, 0)),
        ("8", None),
        ("bogus.1", None),
        ("", None),
    ],
)
def test_parse_click_major_minor(raw, expected):
    from openbrowser.cli_help_text import _parse_click_major_minor

    assert _parse_click_major_minor(raw) == expected


def test_click_major_minor_reads_dist_info_without_importing_click(monkeypatch, tmp_path):
    from openbrowser import cli_help_text

    site = tmp_path / "site-packages"
    package = site / "click"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (site / "click-8.5.1.dist-info").mkdir()
    spec = importlib.machinery.ModuleSpec("click", loader=None, origin=str(package / "__init__.py"), is_package=True)
    spec.submodule_search_locations = [str(package)]
    calls = []

    def fake_find_spec(name):
        calls.append(name)
        return spec if name == "click" else None

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    assert cli_help_text._click_major_minor() == (8, 5)
    assert calls == ["click"]
    (site / "click-8.3.1.dist-info").mkdir()
    assert cli_help_text._click_major_minor() is None


def test_click_major_minor_reads_single_module_dist_info(monkeypatch, tmp_path):
    from openbrowser import cli_help_text

    site = tmp_path / "site-packages"
    site.mkdir()
    module = site / "click.py"
    module.write_text("", encoding="utf-8")
    (site / "click-8.5.1.dist-info").mkdir()
    spec = importlib.machinery.ModuleSpec("click", loader=None, origin=str(module), is_package=False)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec if name == "click" else None)
    assert cli_help_text._click_major_minor() == (8, 5)


@pytest.mark.parametrize("version", [(8, 1), (8, 2), (8, 3), (8, 4), (8, 5)])
def test_click_help_supported_known_versions(monkeypatch, version):
    from openbrowser import cli_help_text

    monkeypatch.setattr(cli_help_text, "_click_major_minor", lambda: version)
    assert cli_help_text.click_help_supported() is True


@pytest.mark.parametrize("version", [(8, 0), (8, 6), (9, 0), None])
def test_click_help_supported_unknown_versions_decline(monkeypatch, version):
    from openbrowser import cli_help_text

    monkeypatch.setattr(cli_help_text, "_click_major_minor", lambda: version)
    assert cli_help_text.click_help_supported() is False


def _bound_help_module_globals():
    from openbrowser import cli_entry

    return cli_entry._static_help_fast_path.__globals__["installed_static_help_text"].__globals__


def test_unsupported_click_declines_console_static_help(monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=None))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai"])
    monkeypatch.setitem(_bound_help_module_globals(), "_click_major_minor", lambda: (8, 6))

    assert cli_entry._static_help_fast_path(["openbrowser-ai", "--help"]) is False
    assert cli_entry._static_help_fast_path(["openbrowser-ai", "scrape", "--help"]) is False


def test_root_group_uses_click_default_subcommand_metavar():
    from openbrowser.cli import main as group

    raw = importlib.metadata.version("click")
    major_minor = tuple(int(part) for part in raw.split(".")[:2])
    expected = "[COMMAND] [ARGS]..." if major_minor >= (8, 5) else "COMMAND [ARGS]..."
    assert group.subcommand_metavar == expected
    root = click.Context(group, info_name="openbrowser-ai", terminal_width=78)
    assert group.get_help(root).splitlines()[0] == (f"Usage: openbrowser-ai [OPTIONS] {expected}")


def test_supported_click_8_5_console_static_help_uses_optional_usage(monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=None))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai"])
    monkeypatch.setitem(_bound_help_module_globals(), "_click_major_minor", lambda: (8, 5))

    assert cli_entry._static_help_fast_path(["openbrowser-ai", "--help"]) is True
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "Usage: openbrowser-ai [OPTIONS] [COMMAND] [ARGS]..."


def test_static_help_fast_path_detects_click_version_once(monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=None))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai"])
    calls: list[int] = []

    def detect():
        calls.append(1)
        return (8, 5)

    monkeypatch.setitem(_bound_help_module_globals(), "_click_major_minor", detect)
    assert cli_entry._static_help_fast_path(["openbrowser-ai", "--help"]) is True
    assert cli_entry._static_help_fast_path(["openbrowser-ai", "scrape", "--help"]) is True
    assert len(calls) == 2
    capsys.readouterr()


def test_static_help_fast_path_skips_click_detection_for_non_help(monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__package__=None))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai"])
    calls: list[int] = []

    def detect():
        calls.append(1)
        return (8, 5)

    monkeypatch.setitem(_bound_help_module_globals(), "_click_major_minor", detect)
    assert cli_entry._static_help_fast_path(["openbrowser-ai", "scrape", "https://example.com"]) is False
    assert cli_entry._static_help_fast_path(["openbrowser-ai", "attach"]) is False
    assert calls == []


def test_terminal_columns_matches_shutil(monkeypatch):
    import shutil
    from io import StringIO

    from openbrowser import cli_help_text

    for columns in (None, "0", "60", "79", "80", "140", "bogus"):
        if columns is None:
            monkeypatch.delenv("COLUMNS", raising=False)
        else:
            monkeypatch.setenv("COLUMNS", columns)
        monkeypatch.setattr(sys, "__stdout__", StringIO())
        assert cli_help_text._terminal_columns() == shutil.get_terminal_size().columns
        if columns is None:
            monkeypatch.setattr(sys, "__stdout__", None)
            assert cli_help_text._terminal_columns() == shutil.get_terminal_size().columns
