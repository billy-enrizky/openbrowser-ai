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
    # Canonical `--help` at 80 columns is answered by the static fast path, so
    # the cache is exercised through an extended help invocation.
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    first = _run_cli("--help", "extra", env=env)
    second = _run_cli("--help", "extra", env=env)

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout
    cache_files = list((tmp_path / "openbrowser" / "help").glob("*.txt"))
    assert cache_files
    assert cache_files[0].read_text(encoding="utf-8") == first.stdout


def test_static_help_skips_the_help_cache(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    script = tmp_path / "openbrowser-ai"
    script.write_text("from openbrowser.cli_entry import cli\n\ncli()\n", encoding="utf-8")
    static = subprocess.run(
        [sys.executable, "-B", str(script), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, **env},
    )

    assert static.returncode == 0, static.stderr
    from openbrowser.cli_help_text import static_help_text

    assert static.stdout == static_help_text(["--help"], columns=80, program="openbrowser-ai")
    assert not list((tmp_path / "openbrowser" / "help").glob("*.txt"))

    cached = _run_cli("--help", "extra", env=env)
    cache_files = list((tmp_path / "openbrowser" / "help").glob("*.txt"))
    assert len(cache_files) == 1
    assert cache_files[0].read_text(encoding="utf-8") == cached.stdout


def test_version_does_not_create_a_help_cache(tmp_path):
    result = _run_cli("--version", env={"XDG_CACHE_HOME": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "openbrowser" / "help").exists()


def test_subcommand_help_is_cached_separately(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    first = _run_cli("web-search", "--help", "extra", env=env)
    second = _run_cli("web-search", "--help", "extra", env=env)

    assert first.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    cache_files = list((tmp_path / "openbrowser" / "help").glob("*.txt"))
    assert len(cache_files) == 1


def test_execute_code_reference_is_never_cached(tmp_path, monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cli_entry._help_cache_path(["openbrowser-ai", "-c", "--help"]) is None
    assert cli_entry._help_cache_path(["openbrowser-ai", "-c", "-h"]) is None


def test_cache_key_preserves_argument_boundaries(tmp_path, monkeypatch):
    from openbrowser import cli_entry

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    split = cli_entry._help_cache_path(["openbrowser-ai", "web-search", "--help"])
    joined = cli_entry._help_cache_path(["openbrowser-ai", "web-search --help", "--help"])
    assert split is not None and joined is not None
    assert split != joined


def test_failed_help_is_not_cached(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    result = _run_cli("not-a-command", "--help", env=env)
    assert result.returncode != 0
    assert not (tmp_path / "openbrowser" / "help").exists()


def test_successful_help_write_leaves_no_temporary_file(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    result = _run_cli("--help", "extra", env=env)
    assert result.returncode == 0, result.stderr
    help_dir = tmp_path / "openbrowser" / "help"
    assert list(help_dir.glob("*.txt"))
    assert not list(help_dir.glob("*.tmp"))
