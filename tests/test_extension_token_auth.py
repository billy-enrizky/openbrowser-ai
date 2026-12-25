"""Regression tests for the Chrome extension token handoff."""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "extension" / "legacy"


def test_extension_auth_helper_tests_pass() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, "--test", "extension/legacy/auth.test.js"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_manifest_loads_the_auth_helper_before_the_content_script() -> None:
    manifest = json.loads((EXTENSION / "manifest.json").read_text())
    assert manifest["version"] == "0.1.1"
    assert manifest["content_scripts"][0]["js"] == ["auth.js", "content.js"]
    assert manifest["background"]["service_worker"] == "background.js"


def test_background_reads_and_forwards_the_token() -> None:
    background = (EXTENSION / "background.js").read_text()
    assert 'importScripts("auth.js")' in background
    assert "let authToken = null;" in background
    assert "websocketUrl(url, authToken)" in background
    assert 'case "set_backend_config"' in background


def test_content_script_reads_the_frontend_token() -> None:
    content = (EXTENSION / "content.js").read_text()
    assert "OpenBrowserExtensionAuth" in content
    assert "readToken()" in content
    assert "set_backend_config" in content


def test_extension_zip_contains_the_token_handoff_and_icons() -> None:
    with zipfile.ZipFile(ROOT / "extension.zip") as archive:
        names = set(archive.namelist())
    assert "extension/auth.js" in names
    assert "extension/background.js" in names
    assert "extension/content.js" in names
    assert "extension/manifest.json" in names
    assert "extension/icons/icon128.png" in names
    assert "extension/auth.test.js" not in names
