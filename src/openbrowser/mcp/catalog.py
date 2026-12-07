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
from functools import lru_cache
from pathlib import Path
from typing import Any

_CATALOG_PATH = Path(__file__).with_name("tool_catalog.json")


@lru_cache(maxsize=1)
def _load() -> dict[str, list[dict[str, Any]]]:
    raw = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("MCP tool catalog must be a JSON object")
    return raw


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
    if not execute_code_enabled():
        copied = [tool for tool in copied if tool.get("name") != "execute_code"]
    return tuple(copied)
