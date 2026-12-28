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
        "print('metadata_imported', 'importlib.metadata' in sys.modules)\n",
        OPENBROWSER_SETUP_LOGGING="false",
    )
    assert result.returncode == 0, result.stderr
    assert "metadata_imported False" in result.stdout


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
