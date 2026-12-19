"""Lint every MCP tool catalog presentation for agent-facing invariants."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

CATALOG = Path(__file__).resolve().parents[1] / "src" / "openbrowser" / "mcp" / "tool_catalog.json"
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
TYPE_KEYS = ("type", "anyOf", "oneOf", "$ref", "enum", "additionalProperties")


def _catalog() -> dict[str, list[dict]]:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


@pytest.mark.parametrize("presentation", sorted(_catalog()))
def test_tool_names_are_unique_and_stable(presentation):
    tools = _catalog()[presentation]
    names = [tool["name"] for tool in tools]
    assert names
    assert len(names) == len(set(names))
    for name in names:
        assert NAME_PATTERN.fullmatch(name), name


@pytest.mark.parametrize("presentation", sorted(_catalog()))
def test_every_tool_has_an_agent_facing_description(presentation):
    for tool in _catalog()[presentation]:
        description = tool.get("description") or ""
        assert len(description.strip()) >= 20, tool["name"]
        assert not description[:1].isspace(), tool["name"]


@pytest.mark.parametrize("presentation", sorted(_catalog()))
def test_every_tool_has_an_object_schema(presentation):
    for tool in _catalog()[presentation]:
        schema = tool.get("inputSchema") or {}
        assert schema.get("type") == "object", tool["name"]
        properties = schema.get("properties") or {}
        assert isinstance(properties, dict), tool["name"]
        required = schema.get("required") or []
        assert isinstance(required, list), tool["name"]
        assert set(required) <= set(properties), tool["name"]
        for key, value in properties.items():
            assert any(type_key in value for type_key in TYPE_KEYS), (tool["name"], key)


def test_compact_and_default_presentations_match():
    catalog = _catalog()
    for era in ("legacy", "modern"):
        compact = [tool["name"] for tool in catalog[f"compact_{era}"]]
        default = [tool["name"] for tool in catalog[f"default_{era}"]]
        assert compact == default


def test_modern_is_a_strict_superset_of_legacy():
    catalog = _catalog()
    for presentation in ("compact", "default"):
        legacy = {tool["name"] for tool in catalog[f"{presentation}_legacy"]}
        modern = {tool["name"] for tool in catalog[f"{presentation}_modern"]}
        assert legacy < modern
        assert modern - legacy == {"create_context", "close_context", "scrape_web"}


def test_execute_code_wait_cap_matches_the_documented_claim():
    catalog = _catalog()
    tool = next(tool for tool in catalog["default_modern"] if tool["name"] == "execute_code")
    assert "capped at 30 seconds" in tool["description"]
    namespace = (CATALOG.parents[1] / "code_use" / "namespace.py").read_text(encoding="utf-8")
    assert "min(max(requested_seconds, 0.0), 30.0)" in namespace
