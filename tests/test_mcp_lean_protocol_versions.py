"""Regression tests for lean MCP initialize version negotiation."""

from __future__ import annotations

import pytest

from openbrowser.mcp.lean import LeanStdioServer
from openbrowser.mcp.protocol import (
    CLIENT_CAPABILITIES_META,
    MODERN_PROTOCOL_VERSION,
    PROTOCOL_VERSION_META,
    ProtocolRpcError,
)

MODERN_TOOLS = {
    "create_context",
    "execute_code",
    "get_status",
    "reset_browser",
    "close_context",
    "web_search",
    "scrape_web",
}
LEGACY_TOOLS = {"execute_code", "get_status", "reset_browser", "web_search"}


def _lean_without_transport() -> LeanStdioServer:
    server = object.__new__(LeanStdioServer)
    server._server_version = "test"
    server._era = None
    server._protocol_version = None
    return server


def _initialize_params(version: str) -> dict[str, object]:
    return {
        "protocolVersion": version,
        "capabilities": {},
        "clientInfo": {"name": "test-client", "version": "1"},
    }


@pytest.mark.asyncio
async def test_modern_initialize_returns_modern_version_and_seven_tools():
    server = _lean_without_transport()

    result = server._initialize_result(_initialize_params(MODERN_PROTOCOL_VERSION))

    assert result["protocolVersion"] == MODERN_PROTOCOL_VERSION
    assert server._protocol_version == MODERN_PROTOCOL_VERSION
    assert server._era == "modern"
    catalog = await server._handle_request(2, "tools/list", {})
    assert {tool["name"] for tool in catalog["tools"]} == MODERN_TOOLS


@pytest.mark.asyncio
async def test_modern_initialize_accepts_standard_follow_up_methods_without_meta():
    server = _lean_without_transport()
    server._initialize_result(_initialize_params(MODERN_PROTOCOL_VERSION))

    catalog = await server._handle_request(2, "tools/list", {})
    ping = await server._handle_request(3, "ping", {})
    discover = await server._handle_request(4, "server/discover", {})

    assert len(catalog["tools"]) == 7
    assert ping["resultType"] == "complete"
    assert discover["supportedVersions"] == [MODERN_PROTOCOL_VERSION]


@pytest.mark.asyncio
async def test_modern_meta_envelope_still_selects_seven_tools():
    server = _lean_without_transport()
    meta = {
        PROTOCOL_VERSION_META: MODERN_PROTOCOL_VERSION,
        CLIENT_CAPABILITIES_META: {},
    }

    catalog = await server._handle_request(1, "tools/list", {"_meta": meta})

    assert {tool["name"] for tool in catalog["tools"]} == MODERN_TOOLS


@pytest.mark.asyncio
async def test_legacy_initialize_keeps_the_four_tool_catalog():
    server = _lean_without_transport()

    result = server._initialize_result(_initialize_params("2025-11-25"))
    catalog = await server._handle_request(2, "tools/list", {})

    assert result["protocolVersion"] == "2025-11-25"
    assert server._era == "legacy"
    assert {tool["name"] for tool in catalog["tools"]} == LEGACY_TOOLS


def test_unknown_initialize_version_is_rejected():
    server = _lean_without_transport()

    with pytest.raises(ProtocolRpcError) as raised:
        server._initialize_result(_initialize_params("9999-01-01"))

    assert raised.value.code == -32602
    assert server._era is None


def _modern_meta(version: str = MODERN_PROTOCOL_VERSION) -> dict[str, object]:
    return {
        PROTOCOL_VERSION_META: version,
        CLIENT_CAPABILITIES_META: {},
    }


@pytest.mark.asyncio
async def test_legacy_connection_rejects_modern_meta_with_minus_32600():
    server = _lean_without_transport()
    server._initialize_result(_initialize_params("2025-11-25"))

    with pytest.raises(ProtocolRpcError) as raised:
        await server._handle_request(2, "tools/list", {"_meta": _modern_meta()})

    assert raised.value.code == -32600


def test_late_initialize_after_discovery_is_rejected_with_minus_32022():
    server = _lean_without_transport()
    server._activate_modern({"params": {}, "_meta": _modern_meta()})

    with pytest.raises(ProtocolRpcError) as raised:
        server._initialize_result(_initialize_params("2025-11-25"))

    assert raised.value.code == -32022


def test_second_initialize_after_legacy_is_rejected_with_minus_32022():
    server = _lean_without_transport()
    server._initialize_result(_initialize_params("2025-11-25"))

    with pytest.raises(ProtocolRpcError) as raised:
        server._initialize_result(_initialize_params(MODERN_PROTOCOL_VERSION))

    assert raised.value.code == -32022


@pytest.mark.asyncio
async def test_modern_meta_takes_precedence_and_wrong_version_is_rejected():
    server = _lean_without_transport()
    server._initialize_result(_initialize_params(MODERN_PROTOCOL_VERSION))

    with pytest.raises(ProtocolRpcError) as raised:
        await server._handle_request(2, "tools/list", {"_meta": _modern_meta("9999-01-01")})

    assert raised.value.code == -32022


@pytest.mark.asyncio
async def test_legacy_connection_rejects_modern_only_scrape_web():
    server = _lean_without_transport()
    server._initialize_result(_initialize_params("2025-11-25"))

    with pytest.raises(ProtocolRpcError) as raised:
        await server._handle_request(
            2,
            "tools/call",
            {"name": "scrape_web", "arguments": {"url": "https://example.com"}},
        )

    assert raised.value.code == -32602


@pytest.mark.asyncio
async def test_legacy_search_web_alias_stays_available(monkeypatch):
    from openbrowser.mcp import lean_server as lean_module

    async def fake_stateless(name, arguments):
        return ("ok", False)

    monkeypatch.setattr(lean_module, "execute_stateless_tool", fake_stateless)
    server = _lean_without_transport()
    server._initialize_result(_initialize_params("2025-11-25"))

    result = await server._handle_request(
        2,
        "tools/call",
        {"name": "search_web", "arguments": {"query": "openbrowser"}},
    )

    assert result["isError"] is False
    assert result["content"][0]["text"] == "ok"


@pytest.mark.asyncio
async def test_known_stateless_invalid_arguments_return_tool_error():
    server = _lean_without_transport()
    server._initialize_result(_initialize_params(MODERN_PROTOCOL_VERSION))

    result = await server._handle_request(
        2,
        "tools/call",
        {"name": "scrape_web", "arguments": {}},
    )

    assert result["isError"] is True
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["text"].startswith("Error:")


@pytest.mark.asyncio
async def test_legacy_progress_token_meta_keeps_legacy_catalog():
    server = _lean_without_transport()
    server._initialize_result(_initialize_params("2025-11-25"))

    catalog = await server._handle_request(2, "tools/list", {"_meta": {"progressToken": 0}})

    assert {tool["name"] for tool in catalog["tools"]} == LEGACY_TOOLS
