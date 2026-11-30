"""Lazy namespace imports preserve actual exports and resolved public type hints."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, get_type_hints

from openbrowser.code_use import namespace
from openbrowser.llm.base import BaseChatModel
from openbrowser.tools.service import Tools


def _run_fresh_script(script, tmp_path):
    root = Path(namespace.__file__).resolve().parents[2]
    guard = """
import sys
def audit(event, args):
    if event in {'socket.connect', 'subprocess.Popen', 'os.system'}:
        raise RuntimeError('External operations forbidden in import contract')
sys.addaudithook(audit)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", guard + script],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(root),
            "OPENBROWSER_SETUP_LOGGING": "false",
            "ANONYMIZED_TELEMETRY": "false",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )

    assert result.returncode == 0, result.stderr


def test_tools_export_is_the_original_class():
    assert namespace.Tools is Tools


def test_chat_model_export_is_the_original_protocol():
    assert namespace.BaseChatModel is BaseChatModel


def test_optional_file_system_type_keeps_original_fallback():
    try:
        from openbrowser.filesystem.file_system import FileSystem
    except ImportError:
        expected = Any
    else:
        expected = FileSystem

    assert namespace.FileSystemType is expected


def test_namespace_factory_resolves_actual_parameter_types():
    hints = get_type_hints(namespace.create_namespace)

    assert hints["tools"] == Tools | None
    assert hints["page_extraction_llm"] == BaseChatModel | None


def test_completion_validator_resolves_actual_protocol_type():
    hints = get_type_hints(namespace.validate_task_completion)

    assert hints["llm"] is BaseChatModel


def test_star_import_retains_public_type_exports():
    result = {}
    exec("from openbrowser.code_use.namespace import *", result)

    assert result["Tools"] is Tools
    assert result["BaseChatModel"] is BaseChatModel


def test_module_reload_discards_cached_type_exports(tmp_path):
    _run_fresh_script(
        """
import importlib
from typing import Any, get_type_hints
from openbrowser.code_use import namespace
from openbrowser.llm.base import BaseChatModel
from openbrowser.tools.service import Tools
namespace.Tools = Any
namespace.BaseChatModel = Any
importlib.reload(namespace)
assert namespace.Tools is Tools
assert namespace.BaseChatModel is BaseChatModel
assert get_type_hints(namespace.create_namespace)['tools'] == Tools | None
""",
        tmp_path,
    )


def test_missing_file_system_keeps_optional_annotation_fallback(tmp_path):
    script = """
import importlib.abc
import sys
from typing import Any
class MissingFileSystem(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'openbrowser.filesystem.file_system':
            raise ImportError('Synthetic missing optional file system')
        return None
sys.meta_path.insert(0, MissingFileSystem())
from openbrowser.code_use import namespace
assert namespace.FileSystemType is Any
assert namespace.FileSystem is None
"""
    _run_fresh_script(script, tmp_path)


def test_import_and_dir_do_not_load_tool_or_llm_types(tmp_path):
    script = """
import importlib
import sys
module = importlib.import_module('openbrowser.code_use.namespace')
assert 'openbrowser.tools.service' not in sys.modules
assert 'openbrowser.llm.base' not in sys.modules
assert {'Tools', 'BaseChatModel', 'FileSystemType'} <= set(dir(module))
assert 'openbrowser.tools.service' not in sys.modules
assert 'openbrowser.llm.base' not in sys.modules
assert not any(name.split('.')[0] in {'boto3', 'botocore', 'anthropic'} for name in sys.modules)
"""
    _run_fresh_script(script, tmp_path)
