"""WebMCP uses the current namespace evaluator and its availability policy."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from openbrowser.code_use.namespace import create_namespace, get_namespace_documentation
from openbrowser.tools.action_availability import ActionAvailabilityError


def make_namespace(*, excluded=False):
    tools = MagicMock()
    tools.registry.registry.actions = {}
    tools.registry.exclude_actions = ["evaluate"] if excluded else []
    return create_namespace(MagicMock(), tools=tools)


def test_webmcp_helpers_are_registered_and_documented():
    namespace = make_namespace()
    for name in ("list_webmcp_tools", "call_webmcp_tool"):
        assert callable(namespace[name])
        assert name in get_namespace_documentation(namespace)


@pytest.mark.asyncio
async def test_catalog_uses_current_evaluate_binding(monkeypatch):
    from openbrowser.code_use import webmcp

    namespace = make_namespace()
    callback = AsyncMock()
    namespace["evaluate"] = callback
    helper = AsyncMock(return_value=[{"name": "echo"}])
    monkeypatch.setattr(webmcp, "list_webmcp_tools", helper)
    assert await namespace["list_webmcp_tools"]() == [{"name": "echo"}]
    helper.assert_awaited_once_with(callback)


@pytest.mark.asyncio
async def test_invocation_uses_current_evaluate_binding(monkeypatch):
    from openbrowser.code_use import webmcp

    namespace = make_namespace()
    callback = AsyncMock()
    namespace["evaluate"] = callback
    helper = AsyncMock(return_value={"nonce": "one"})
    monkeypatch.setattr(webmcp, "call_webmcp_tool", helper)
    assert await namespace["call_webmcp_tool"]("echo", {"nonce": "one"}) == {"nonce": "one"}
    helper.assert_awaited_once_with(callback, "echo", {"nonce": "one"})


@pytest.mark.asyncio
async def test_webmcp_keeps_evaluate_exclusion():
    namespace = make_namespace(excluded=True)
    with pytest.raises(ActionAvailabilityError):
        await namespace["list_webmcp_tools"]()
    with pytest.raises(ActionAvailabilityError):
        await namespace["call_webmcp_tool"]("echo", {})


def test_webmcp_module_stays_lazy_during_namespace_creation():
    import os
    import subprocess
    import sys
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=str(source), OPENBROWSER_SETUP_LOGGING="false", PYTHONNOUSERSITE="1")
    code = """
import sys
from types import SimpleNamespace
class ForbiddenIO(BaseException): pass
def audit(event, values):
    if event in ('socket.connect', 'socket.bind', 'socket.listen', 'subprocess.Popen', 'os.system'):
        raise ForbiddenIO(event)
sys.addaudithook(audit)
from openbrowser.code_use.namespace import create_namespace
registry = SimpleNamespace(registry=SimpleNamespace(actions={}), exclude_actions=[])
browser = SimpleNamespace(browser_profile=SimpleNamespace(downloads_path=None))
namespace = create_namespace(browser, tools=SimpleNamespace(registry=registry))
assert 'list_webmcp_tools' in namespace and 'call_webmcp_tool' in namespace
assert 'openbrowser.code_use.webmcp' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
