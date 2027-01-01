"""Lazy module attributes self-heal when unittest.mock.patch exits."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import openbrowser

ROOT = Path(__file__).resolve().parents[1]


def test_cache_hit_restores_missing_module_attribute():
    sentinel = object()
    name = "_lazy_cache_probe"
    openbrowser._import_cache[name] = sentinel
    openbrowser.__dict__.pop(name, None)
    try:
        assert getattr(openbrowser, name) is sentinel
        assert openbrowser.__dict__[name] is sentinel
    finally:
        openbrowser._import_cache.pop(name, None)
        openbrowser.__dict__.pop(name, None)


def test_patch_restores_lazy_attribute_in_fresh_interpreter():
    code = """
import openbrowser
from unittest.mock import patch

assert "BrowserProfile" not in openbrowser.__dict__
with patch("openbrowser.BrowserProfile") as replacement:
    assert openbrowser.BrowserProfile is replacement
assert "BrowserProfile" in openbrowser.__dict__
assert "BrowserProfile" in openbrowser._import_cache
original = openbrowser._import_cache["BrowserProfile"]
assert openbrowser.__dict__["BrowserProfile"] is original
delattr(openbrowser, "BrowserProfile")
assert "BrowserProfile" not in openbrowser.__dict__
assert hasattr(openbrowser, "BrowserProfile")
assert openbrowser.__dict__["BrowserProfile"] is original
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OPENBROWSER_SETUP_LOGGING"] = "false"
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
