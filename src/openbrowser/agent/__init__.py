"""Lazy access to the optional agent stack.

The base package ships the browser and MCP runtime. Agent classes need the
``agent`` extra, so keep this package import light and resolve each symbol on
first access with an actionable error when that extra is absent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from openbrowser.agent._optional import ensure_agent_support, raise_agent_import_error

if TYPE_CHECKING:
    from openbrowser.agent.prompts import SystemPrompt
    from openbrowser.agent.service import Agent
    from openbrowser.agent.views import (
        AgentHistoryList,
        AgentRunInterrupted,
        AgentRunPhase,
        AgentRunStateError,
        AgentRunStatus,
        AgentSettings,
    )
    from openbrowser.code_use.service import CodeAgent, CodeAgentStateError
    from openbrowser.code_use.views import CodeAgentPhase, CodeAgentRunStatus

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "Agent": ("openbrowser.agent.service", "Agent"),
    "BrowserAgent": ("openbrowser.agent.service", "Agent"),
    "AgentSettings": ("openbrowser.agent.views", "AgentSettings"),
    "AgentHistoryList": ("openbrowser.agent.views", "AgentHistoryList"),
    "AgentRunInterrupted": ("openbrowser.agent.views", "AgentRunInterrupted"),
    "AgentRunPhase": ("openbrowser.agent.views", "AgentRunPhase"),
    "AgentRunStateError": ("openbrowser.agent.views", "AgentRunStateError"),
    "AgentRunStatus": ("openbrowser.agent.views", "AgentRunStatus"),
    "CodeAgent": ("openbrowser.code_use.service", "CodeAgent"),
    "CodeAgentStateError": ("openbrowser.code_use.service", "CodeAgentStateError"),
    "CodeAgentPhase": ("openbrowser.code_use.views", "CodeAgentPhase"),
    "CodeAgentRunStatus": ("openbrowser.code_use.views", "CodeAgentRunStatus"),
    "SystemPrompt": ("openbrowser.agent.prompts", "SystemPrompt"),
}
_REQUIRE_AGENT_EXTRA = frozenset({"Agent", "BrowserAgent", "CodeAgent"})
_import_cache: dict[str, Any] = {}


def __getattr__(name: str):
    """Import an agent symbol on first access."""
    if name in _import_cache:
        return _import_cache[name]
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    if name in _REQUIRE_AGENT_EXTRA:
        ensure_agent_support(name)
    module_path, attr_name = target
    try:
        from importlib import import_module

        module = import_module(module_path)
        value = getattr(module, attr_name)
    except ImportError as error:
        raise_agent_import_error(name, error)
    _import_cache[name] = value
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


__all__ = [
    "Agent",
    "AgentHistoryList",
    "AgentRunInterrupted",
    "AgentRunPhase",
    "AgentRunStateError",
    "AgentRunStatus",
    "AgentSettings",
    "BrowserAgent",
    "CodeAgent",
    "CodeAgentPhase",
    "CodeAgentRunStatus",
    "CodeAgentStateError",
    "SystemPrompt",
]
