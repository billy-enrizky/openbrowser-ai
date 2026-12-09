"""Tests for the Click help cache in the CLI entry point."""

from __future__ import annotations

import os
import subprocess
import sys


def _run_cli(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    merged = dict(os.environ)
    if env:
        merged.update(env)
    return subprocess.run(
        [sys.executable, "-m", "openbrowser.cli_entry", *args],
        capture_output=True,
        text=True,
        timeout=60,
        env=merged,
    )


def test_help_cache_path_requires_a_help_flag(tmp_path, monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cli_entry._help_cache_path(["openbrowser-ai", "--version"]) is None
    path = cli_entry._help_cache_path(["openbrowser-ai", "--help"])
    assert path is not None
    assert str(tmp_path) in str(path)
    assert path.suffix == ".txt"


def test_help_cache_fast_path_prints_the_cached_text(tmp_path, monkeypatch, capsys):
    from openbrowser import cli_entry

    cached = tmp_path / "help.txt"
    cached.write_text("CACHED HELP\n", encoding="utf-8")
    monkeypatch.setattr(cli_entry, "_help_cache_path", lambda argv: cached)

    assert cli_entry._help_cache_fast_path(["openbrowser-ai", "--help"]) is True
    assert capsys.readouterr().out == "CACHED HELP\n"


def test_help_cache_fast_path_declines_without_a_file(tmp_path, monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, "_help_cache_path", lambda argv: tmp_path / "missing.txt")
    assert cli_entry._help_cache_fast_path(["openbrowser-ai", "--help"]) is False


def test_help_output_is_stable_and_cached(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    first = _run_cli("--help", env=env)
    second = _run_cli("--help", env=env)

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout
    cache_files = list((tmp_path / "openbrowser" / "help").glob("*.txt"))
    assert cache_files
    assert cache_files[0].read_text(encoding="utf-8") == first.stdout


def test_version_does_not_create_a_help_cache(tmp_path):
    result = _run_cli("--version", env={"XDG_CACHE_HOME": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "openbrowser" / "help").exists()


def test_subcommand_help_is_cached_separately(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    first = _run_cli("web-search", "--help", env=env)
    second = _run_cli("web-search", "--help", env=env)

    assert first.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    cache_files = list((tmp_path / "openbrowser" / "help").glob("*.txt"))
    assert len(cache_files) == 1
