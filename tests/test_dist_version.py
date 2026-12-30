"""The installed version lookup must not import importlib.metadata on fast paths."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from openbrowser import _dist_version

ROOT = Path(__file__).parents[1]


def _run(source: str, **extra_env: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", **extra_env}
    return subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _dist_info(root: Path, name: str, version: str) -> Path:
    info = root / name
    info.mkdir()
    body = f"Metadata-Version: 2.3\nName: openbrowser-ai\nVersion: {version}\n"
    (info / "METADATA").write_text(body, encoding="utf-8")
    return info


def test_installed_version_matches_importlib_metadata():
    import importlib.metadata

    assert _dist_version.installed_version() == importlib.metadata.version("openbrowser-ai")


def test_scan_reads_version_without_importing_importlib_metadata(tmp_path):
    _dist_info(tmp_path, "openbrowser_ai-9.9.9.dist-info", "9.9.9")
    result = _run(
        "import sys\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from openbrowser._dist_version import installed_version\n"
        "print('version', installed_version())\n"
        "print('metadata_imported', 'importlib.metadata' in sys.modules)\n",
        OPENBROWSER_SETUP_LOGGING="false",
    )
    assert result.returncode == 0, result.stderr
    assert "version 9.9.9" in result.stdout
    assert "metadata_imported False" in result.stdout


def test_scan_accepts_hyphenated_name_and_skips_missing_metadata(tmp_path, monkeypatch):
    (tmp_path / "openbrowser_ai-0.0.dist-info").mkdir()
    _dist_info(tmp_path, "openbrowser-ai-1.2.3.dist-info", "1.2.3")
    monkeypatch.setattr(_dist_version.sys, "path", [str(tmp_path)])
    assert _dist_version._from_dist_info() == "1.2.3"


def test_scan_returns_none_when_no_dist_info_matches(tmp_path, monkeypatch):
    (tmp_path / "openbrowser_ai-0.0.dist-info").mkdir()
    monkeypatch.setattr(_dist_version.sys, "path", [str(tmp_path)])
    assert _dist_version._from_dist_info() is None


def test_fallback_uses_importlib_metadata_when_scan_misses(monkeypatch):
    import importlib.metadata

    monkeypatch.setattr(_dist_version, "_from_dist_info", lambda: None)
    assert _dist_version.installed_version() == importlib.metadata.version("openbrowser-ai")


def test_fallback_raises_package_not_found(monkeypatch):
    import importlib.metadata

    monkeypatch.setattr(_dist_version, "_from_dist_info", lambda: None)

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        _dist_version.installed_version()


def test_version_fast_path_does_not_import_importlib_metadata():
    result = _run(
        "import sys\n"
        "sys.argv = ['openbrowser-ai', '--version']\n"
        "from openbrowser.cli_entry import _version_fast_path\n"
        "assert _version_fast_path(sys.argv)\n"
        "print('metadata_imported', 'importlib.metadata' in sys.modules)\n"
        "print('typing_loaded', 'typing' in sys.modules)\n"
        "print('socket_loaded', 'socket' in sys.modules)\n",
        OPENBROWSER_SETUP_LOGGING="false",
    )
    assert result.returncode == 0, result.stderr
    assert "metadata_imported False" in result.stdout
    assert "typing_loaded False" in result.stdout
    assert "socket_loaded False" in result.stdout


def test_lean_mcp_distribution_version_does_not_import_importlib_metadata():
    result = _run(
        "import sys\n"
        "from openbrowser.mcp.lean import _distribution_version\n"
        "print('version', _distribution_version())\n"
        "print('metadata_imported', 'importlib.metadata' in sys.modules)\n",
        OPENBROWSER_SETUP_LOGGING="false",
    )
    assert result.returncode == 0, result.stderr
    assert "metadata_imported False" in result.stdout


def test_scan_prefers_the_first_matching_path_entry(tmp_path, monkeypatch):
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    _dist_info(tmp_path / "first", "openbrowser_ai-1.1.1.dist-info", "1.1.1")
    _dist_info(tmp_path / "second", "openbrowser_ai-2.2.2.dist-info", "2.2.2")
    monkeypatch.setattr(_dist_version.sys, "path", [str(tmp_path / "first"), str(tmp_path / "second")])
    assert _dist_version._from_dist_info() == "1.1.1"


def test_scan_skips_other_distributions_with_a_similar_name(tmp_path, monkeypatch):
    _dist_info(tmp_path, "openbrowser_ai_extra-5.0.dist-info", "5.0")
    _dist_info(tmp_path, "openbrowser_ai-1.0.0.dist-info", "1.0.0")
    monkeypatch.setattr(_dist_version.sys, "path", [str(tmp_path)])
    assert _dist_version._from_dist_info() == "1.0.0"


def test_scan_skips_an_empty_version_header_and_uses_the_next_one(tmp_path, monkeypatch):
    info = tmp_path / "openbrowser_ai-7.7.7.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.3\nName: openbrowser-ai\nVersion:   \nVersion: 7.7.7\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(_dist_version.sys, "path", [str(tmp_path)])
    assert _dist_version._from_dist_info() == "7.7.7"


def test_scan_ignores_a_version_line_in_the_metadata_body(tmp_path, monkeypatch):
    info = tmp_path / "openbrowser_ai-0.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.3\nName: openbrowser-ai\n\nVersion: 9.9.9\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(_dist_version.sys, "path", [str(tmp_path)])
    assert _dist_version._from_dist_info() is None


def test_get_openbrowser_version_does_not_import_importlib_metadata(tmp_path):
    _dist_info(tmp_path, "openbrowser_ai-9.9.9.dist-info", "9.9.9")
    result = _run(
        "import sys\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from openbrowser.utils import get_openbrowser_version\n"
        "print('version', get_openbrowser_version())\n"
        "print('metadata_imported', 'importlib.metadata' in sys.modules)\n",
        OPENBROWSER_SETUP_LOGGING="false",
    )
    assert result.returncode == 0, result.stderr
    assert "version 9.9.9" in result.stdout
    assert "metadata_imported False" in result.stdout


def test_get_openbrowser_version_returns_unknown_when_distribution_missing(monkeypatch):
    import importlib.metadata

    from openbrowser import utils

    monkeypatch.setattr(_dist_version, "_from_dist_info", lambda: None)

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    utils.get_openbrowser_version.cache_clear()
    try:
        assert utils.get_openbrowser_version() == "unknown"
    finally:
        utils.get_openbrowser_version.cache_clear()


def test_cli_version_flag_uses_dist_version_scan(monkeypatch, capsys):
    from openbrowser import cli

    monkeypatch.setattr(_dist_version, "installed_version", lambda: "9.9.9")
    with pytest.raises(SystemExit) as exc_info:
        cli.run_main_interface(None, debug=False, version=True)
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == "9.9.9"
