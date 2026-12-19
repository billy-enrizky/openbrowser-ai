"""The deep-research setup checks run concurrently, once each, with all output preserved."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "plugin" / "skills" / "deep-research" / "SKILL.md"


def _setup_block() -> str:
    text = SKILL.read_text(encoding="utf-8")
    marker = "## 1. Setup"
    start = text.index("```bash", text.index(marker)) + len("```bash\n")
    return text[start : text.index("```", start)]


def _stub_bin(tmp_path: Path, version: str = "0.1.72") -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = bin_dir / "openbrowser-ai"
    script = """#!/bin/sh
sleep 0.2
case "$1 $2" in
  "--version ") echo "__VERSION__" ;;
  "--help ") echo "CLI_HELP" ;;
  "web-search --help") echo "WEB_SEARCH_HELP" ;;
  "daemon list")
    if [ "$FAIL_DAEMON" = "1" ]; then echo "daemon list failed" >&2; exit 1; fi
    echo "DAEMON_LIST" ;;
  *) echo "unexpected: $*" >&2; exit 2 ;;
esac
""".replace("__VERSION__", version)
    cli.write_text(script, encoding="utf-8")
    cli.chmod(0o755)
    git = bin_dir / "git"
    git.write_text("#!/bin/sh\necho /repo\n", encoding="utf-8")
    git.chmod(0o755)
    return bin_dir


def _run(block: str, bin_dir: Path, fail_daemon: bool) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    if fail_daemon:
        env["FAIL_DAEMON"] = "1"
    else:
        env.pop("FAIL_DAEMON", None)
    return subprocess.run(["bash", "-c", block], env=env, capture_output=True, text=True, timeout=30)


def test_setup_block_launches_each_check_once_and_waits(tmp_path: Path) -> None:
    block = _setup_block()
    for name in ("HELP_PID", "VERSION_PID", "WEB_SEARCH_PID", "DAEMON_PID", "GIT_PID"):
        assert f"& {name}=$!" in block
        assert f'"${name}"' in block
    assert block.count("openbrowser-ai --version") == 1
    assert block.count("openbrowser-ai --help") == 1
    assert block.count("openbrowser-ai web-search --help") == 1
    assert block.count("openbrowser-ai daemon list") == 1
    assert "python3 --version" not in block
    assert block.count("python3 - ") == 1
    assert "(0, 1, 64)" in block
    assert "(0, 1, 62)" not in block


def test_setup_block_preserves_every_output(tmp_path: Path) -> None:
    block = _setup_block()
    result = _run(block, _stub_bin(tmp_path), fail_daemon=False)
    assert result.returncode == 0, result.stderr
    for marker in ("CLI_HELP", "0.1.72", "WEB_SEARCH_HELP", "DAEMON_LIST", "/repo"):
        assert marker in result.stdout, (marker, result.stdout)
    assert "One or more setup checks failed" not in result.stderr


def test_setup_block_surfaces_a_failed_check_without_dropping_others(tmp_path: Path) -> None:
    block = _setup_block()
    result = _run(block, _stub_bin(tmp_path), fail_daemon=True)
    assert result.returncode != 0
    assert "One or more setup checks failed" in result.stderr
    assert "CLI_HELP" in result.stdout
    assert "WEB_SEARCH_HELP" in result.stdout


@pytest.mark.parametrize(("version", "expected_ok"), [("0.1.63", False), ("0.1.64", True)])
def test_setup_block_enforces_the_documented_minimum(tmp_path: Path, version: str, expected_ok: bool) -> None:
    result = _run(_setup_block(), _stub_bin(tmp_path, version=version), fail_daemon=False)
    if expected_ok:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert "0.1.64 or later is required" in result.stderr
