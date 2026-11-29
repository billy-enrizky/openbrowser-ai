"""Default-tools factory overrides retain their original availability policy."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from openbrowser.browser.session import BrowserSession
from openbrowser.code_use import namespace as module
from openbrowser.tools.action_availability import ActionAvailabilityError
from openbrowser.tools.service import CodeAgentTools


def browser():
    value = MagicMock(spec=BrowserSession)
    value.browser_profile = SimpleNamespace(downloads_path=None)
    return value


@pytest.mark.asyncio
async def test_default_factory_override_keeps_evaluate_exclusion(monkeypatch):
    tools = CodeAgentTools(exclude_actions=["evaluate"])
    factory = Mock(return_value=tools)
    backend = AsyncMock(return_value=42)
    monkeypatch.setattr(module, "CodeAgentTools", factory)
    monkeypatch.setattr(module, "evaluate", backend)
    namespace = module.create_namespace(browser_session=browser())

    try:
        with pytest.raises(ActionAvailabilityError):
            await namespace["evaluate"]("1")
        backend.assert_not_awaited()
        factory.assert_called_once_with()
    finally:
        await namespace["_close_http_client"]()


def test_default_factory_override_is_called_during_namespace_creation(monkeypatch):
    tools = CodeAgentTools()
    factory = Mock(return_value=tools)
    monkeypatch.setattr(module, "CodeAgentTools", factory)

    module.create_namespace(browser_session=browser())

    factory.assert_called_once_with()


def test_explicit_tools_take_precedence_over_default_factory(monkeypatch):
    tools = CodeAgentTools()
    factory = Mock(side_effect=AssertionError("Explicit tools must win"))
    monkeypatch.setattr(module, "CodeAgentTools", factory)

    module.create_namespace(browser_session=browser(), tools=tools)

    factory.assert_not_called()


def test_explicit_noncallable_factory_is_not_silently_ignored(monkeypatch):
    monkeypatch.setattr(module, "CodeAgentTools", None)

    with pytest.raises(TypeError):
        module.create_namespace(browser_session=browser())


def test_unrequested_default_factory_stays_lazy(monkeypatch):
    import openbrowser.tools.service as service

    monkeypatch.delattr(module, "CodeAgentTools", raising=False)
    factory = Mock(side_effect=AssertionError("Unused default tools must stay lazy"))
    monkeypatch.setattr(service, "CodeAgentTools", factory)

    namespace = module.create_namespace(browser_session=browser())

    assert callable(namespace["evaluate"])
    factory.assert_not_called()
