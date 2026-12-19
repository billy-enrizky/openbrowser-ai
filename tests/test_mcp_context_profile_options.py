"""Per-context locale and timezone options for the modern MCP era."""

from __future__ import annotations

import json

from openbrowser.mcp.catalog import load_tool_definitions
from openbrowser.mcp.server import ContextRegistry, OpenBrowserContext, OpenBrowserServer


def test_catalog_exposes_context_locale_and_timezone():
    tools = {tool["name"]: tool for tool in load_tool_definitions(modern=True)}
    schema = tools["create_context"]["inputSchema"]
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"locale", "timezone_id"}
    assert schema["additionalProperties"] is False
    assert schema["properties"]["locale"]["type"] == "string"
    assert schema["properties"]["timezone_id"]["type"] == "string"


async def test_registry_create_stores_profile_overrides(mcp_server):
    registry = ContextRegistry(mcp_server)
    context_id = await registry.create(profile_overrides={"locale": "ja-JP", "timezone_id": "Asia/Tokyo"})
    entry = registry._entries[context_id]
    assert entry.owner._profile_overrides == {"locale": "ja-JP", "timezone_id": "Asia/Tokyo"}


class _StubContexts:
    def __init__(self) -> None:
        self.created: list[dict[str, str]] = []

    async def create(self, profile_overrides: dict[str, str] | None = None) -> str:
        self.created.append(dict(profile_overrides or {}))
        return "ctx-stub"


async def test_create_context_result_normalizes_options():
    class Stub:
        _contexts = _StubContexts()

    result = await OpenBrowserServer._create_context_result(Stub(), {"locale": "ja_JP", "timezone_id": "Asia/Tokyo"})
    assert result.is_error is False
    assert json.loads(result.content[0]["text"]) == {"context_id": "ctx-stub"}
    assert Stub._contexts.created == [{"locale": "ja-JP", "timezone_id": "Asia/Tokyo"}]


async def test_create_context_result_rejects_invalid_options_without_creating():
    class Stub:
        _contexts = _StubContexts()

    locale_result = await OpenBrowserServer._create_context_result(Stub(), {"locale": "bad locale!"})
    timezone_result = await OpenBrowserServer._create_context_result(Stub(), {"timezone_id": "Mars/Olympus"})
    assert locale_result.is_error is True
    assert timezone_result.is_error is True
    assert "invalid_context_option" in locale_result.content[0]["text"]
    assert "invalid_context_option" in timezone_result.content[0]["text"]
    assert Stub._contexts.created == []


def test_context_profile_overrides_reach_the_profile_with_caller_source(mcp_server, tmp_path):
    mcp_server.config = {
        "browser_profile": {
            "user_data_dir": str(tmp_path / "explicit-profile"),
            "headless": False,
        }
    }
    owner = OpenBrowserContext(
        mcp_server,
        "ctx-override",
        profile_overrides={"locale": "ja-JP", "timezone_id": "Asia/Tokyo"},
    )
    profile = owner._build_browser_profile()
    assert profile.locale == "ja-JP"
    assert profile.timezone_id == "Asia/Tokyo"
    resolution = owner._profile_summary["resolution"]
    assert resolution["locale"] == {"value": "ja-JP", "source": "caller"}
    assert resolution["timezone_id"] == {"value": "Asia/Tokyo", "source": "caller"}
