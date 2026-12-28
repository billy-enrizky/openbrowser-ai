from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SMOKE_PATH = ROOT / "scripts" / "ci" / "extension_smoke.py"


def load_smoke_module():
    spec = importlib.util.spec_from_file_location("extension_smoke_port_test", SMOKE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_devtools_port_lines_retries_windows_permission_error(tmp_path: Path) -> None:
    smoke = load_smoke_module()
    port_file = tmp_path / "DevToolsActivePort"
    port_file.write_text("9222\n/devtools/browser/abc\n")

    with patch.object(Path, "read_text", side_effect=PermissionError("Chrome still holds the file")):
        assert smoke.devtools_port_lines(port_file) is None

    assert smoke.devtools_port_lines(port_file) == ["9222", "/devtools/browser/abc"]


def test_devtools_port_lines_requires_two_tokens(tmp_path: Path) -> None:
    smoke = load_smoke_module()
    port_file = tmp_path / "DevToolsActivePort"

    port_file.write_text("9222\n")
    assert smoke.devtools_port_lines(port_file) is None

    port_file.write_text("9222\n/devtools/browser/abc\nextra\n")
    assert smoke.devtools_port_lines(port_file) is None

    assert smoke.devtools_port_lines(tmp_path / "missing") is None
