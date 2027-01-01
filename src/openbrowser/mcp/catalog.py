"""Static MCP tool definitions shared by every stdio transport.

The SDK builds typed models from the same source used by the server.  The lean
transport reads this generated artifact so it can answer ``tools/list`` before
it imports pydantic, jsonschema, or the MCP SDK.  A test compares this artifact
with the live server catalog so the two cannot drift.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any

_CATALOG_PATH = os.path.join(os.path.dirname(__file__), "tool_catalog.json")
_CATALOG: dict[str, list[dict[str, Any]]] | None = None


def _load() -> dict[str, list[dict[str, Any]]]:
    global _CATALOG
    if _CATALOG is None:
        with open(_CATALOG_PATH, encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError("MCP tool catalog must be a JSON object")
        _CATALOG = raw
    return _CATALOG


def _env_flag(name: str) -> bool:
    """Return True when an environment flag is set to a conventional true value."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_optional_flag(name: str) -> bool | None:
    """Return a conventional boolean value, or None when the flag is unset."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return None


def compact_descriptions_enabled() -> bool:
    """Return True unless the caller explicitly opts into full descriptions.

    ``OPENBROWSER_FULL_DESCRIPTION=true`` is the current full-description
    opt-in. ``OPENBROWSER_COMPACT_DESCRIPTION=0`` keeps the previous full
    behavior for callers that already set that variable explicitly.
    """
    if _env_flag("OPENBROWSER_FULL_DESCRIPTION"):
        return False
    legacy_compact = _env_optional_flag("OPENBROWSER_COMPACT_DESCRIPTION")
    if legacy_compact is not None:
        return legacy_compact
    return True


def codex_compat_descriptions_enabled() -> bool:
    """Return True when the Codex CLI compatibility catalog is requested.

    Codex CLI rejects the full prose descriptions in some local stdio MCP
    sessions. The compatibility catalog keeps the same tool names and input
    schemas but uses short, operational descriptions. It never changes tool
    behavior.
    """
    return _env_flag("OPENBROWSER_MCP_CODEX_COMPAT")


CODEX_DESCRIPTIONS: dict[str, str] = {
    "create_context": "Create an isolated OpenBrowser context and return context_id.",
    "execute_code": (
        "No separate model API key is required. Execute Python with OpenBrowser browser helpers. "
        "Functions are async: navigate, click_selector, fill_selector, click_text, evaluate, "
        "scroll, browser.take_screenshot(path=...), scrape_page, web_search. Print results. "
        "State persists. Requires context_id."
    ),
    "get_status": "Return OpenBrowser status JSON for context_id.",
    "reset_browser": "Reset the browser for context_id.",
    "close_context": "Close context_id.",
    "web_search": "Search the web and return title, url, and snippet records.",
    "scrape_web": "Scrape one HTTP(S) URL and return content.",
}


def execute_code_enabled() -> bool:
    """Return False when the operator disables MCP execute_code."""
    return not _env_flag("OPENBROWSER_MCP_DISABLE_EXECUTE_CODE")


def load_tool_definitions(*, modern: bool, compact: bool | None = None) -> tuple[dict[str, Any], ...]:
    """Return deep-copied plain tool definitions for one protocol era.

    Compact descriptions are the default. Set
    ``OPENBROWSER_FULL_DESCRIPTION=true`` for the full descriptions.
    """
    if compact is None:
        compact = compact_descriptions_enabled()
    key = f"{'compact' if compact else 'default'}_{'modern' if modern else 'legacy'}"
    try:
        definitions = _load()[key]
    except KeyError as error:
        raise ValueError(f"Missing MCP tool catalog entry: {key}") from error
    if not isinstance(definitions, list):
        raise ValueError(f"MCP tool catalog entry {key} must be a list")
    copied = deepcopy(definitions)
    if codex_compat_descriptions_enabled():
        for tool in copied:
            name = tool.get("name")
            if not isinstance(name, str):
                continue
            description = CODEX_DESCRIPTIONS.get(name)
            if description:
                tool["description"] = description
    if not execute_code_enabled():
        copied = [tool for tool in copied if tool.get("name") != "execute_code"]
    return tuple(copied)
