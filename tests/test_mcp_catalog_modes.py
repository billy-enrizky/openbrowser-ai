"""Regression tests for compact descriptions and execute_code restriction."""

from __future__ import annotations

import json
from pathlib import Path

from openbrowser.code_use.descriptions import (
    EXECUTE_CODE_DESCRIPTION,
    EXECUTE_CODE_DESCRIPTION_COMPACT,
)
from openbrowser.mcp.catalog import load_tool_definitions
from openbrowser.mcp.lean import LeanStdioServer
from openbrowser.mcp.protocol import MODERN_PROTOCOL_VERSION
from openbrowser.mcp.server import OpenBrowserServer

KEYLESS = "No separate OpenAI, OpenBrowser, or MCP API key is required."
COMPACT_LENGTHS = {False: 14_831, True: 18_701}
FULL_LENGTHS = {False: 28_223, True: 32_093}


def _execute_tool(tools):
    return next(tool for tool in tools if tool["name"] == "execute_code")


def _lean_tools(modern: bool):
    return LeanStdioServer._tools_for(object.__new__(LeanStdioServer), modern)


def _clear_description_env(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_COMPACT_DESCRIPTION", raising=False)
    monkeypatch.delenv("OPENBROWSER_FULL_DESCRIPTION", raising=False)


def test_native_catalog_execute_code_matches_python_modern():
    native_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "openbrowser"
        / "native_client"
        / "rust"
        / "src"
        / "mcp_catalog.json"
    )
    native = json.loads(native_path.read_text(encoding="utf-8"))
    native_execute = next(tool for tool in native if tool["name"] == "execute_code")
    python_execute = _execute_tool(load_tool_definitions(modern=True))
    assert native_execute["inputSchema"] == python_execute["inputSchema"]


def test_native_catalog_status_matches_python_modern():
    native_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "openbrowser"
        / "native_client"
        / "rust"
        / "src"
        / "mcp_catalog.json"
    )
    native = json.loads(native_path.read_text(encoding="utf-8"))
    native_names = {tool["name"] for tool in native}
    python_tools = load_tool_definitions(modern=True)
    python_names = {tool["name"] for tool in python_tools}
    native_status = next(tool for tool in native if tool["name"] == "get_status")
    python_status = next(tool for tool in python_tools if tool["name"] == "get_status")

    assert native_names <= python_names
    assert native_status["inputSchema"] == python_status["inputSchema"]


def test_default_catalog_uses_compact_description_and_exact_length(monkeypatch):
    _clear_description_env(monkeypatch)

    for modern in (False, True):
        tools = load_tool_definitions(modern=modern)
        assert _execute_tool(tools)["description"] == KEYLESS + " " + EXECUTE_CODE_DESCRIPTION_COMPACT
        assert len(json.dumps(tools)) == COMPACT_LENGTHS[modern]


def test_full_description_opt_in_restores_full_catalog_and_exact_length(monkeypatch):
    _clear_description_env(monkeypatch)
    monkeypatch.setenv("OPENBROWSER_FULL_DESCRIPTION", "true")

    for modern in (False, True):
        tools = load_tool_definitions(modern=modern)
        assert _execute_tool(tools)["description"] == KEYLESS + " " + EXECUTE_CODE_DESCRIPTION
        assert len(json.dumps(tools)) == FULL_LENGTHS[modern]


def test_legacy_compact_zero_selects_full_description(monkeypatch):
    _clear_description_env(monkeypatch)
    monkeypatch.setenv("OPENBROWSER_COMPACT_DESCRIPTION", "0")

    for modern in (False, True):
        tools = load_tool_definitions(modern=modern)
        assert _execute_tool(tools)["description"] == KEYLESS + " " + EXECUTE_CODE_DESCRIPTION
        assert len(json.dumps(tools)) == FULL_LENGTHS[modern]


def test_legacy_compact_one_still_selects_compact_description(monkeypatch):
    _clear_description_env(monkeypatch)
    monkeypatch.setenv("OPENBROWSER_COMPACT_DESCRIPTION", "1")

    tools = load_tool_definitions(modern=False)
    assert _execute_tool(tools)["description"] == KEYLESS + " " + EXECUTE_CODE_DESCRIPTION_COMPACT


def test_default_catalogs_include_execute_code(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_MCP_DISABLE_EXECUTE_CODE", raising=False)

    for modern in (False, True):
        assert "execute_code" in {tool["name"] for tool in load_tool_definitions(modern=modern)}


def test_restricted_catalogs_exclude_execute_code(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_MCP_DISABLE_EXECUTE_CODE", "true")

    for compact in (False, True):
        for modern in (False, True):
            names = {tool["name"] for tool in load_tool_definitions(modern=modern, compact=compact)}
            assert "execute_code" not in names
            if modern:
                assert names == {
                    "create_context",
                    "get_status",
                    "reset_browser",
                    "close_context",
                    "web_search",
                    "scrape_web",
                }
            else:
                assert names == {"get_status", "reset_browser", "web_search"}


def test_restricted_server_and_lean_catalogs_exclude_execute_code(monkeypatch, isolated_config_path):
    monkeypatch.setenv("OPENBROWSER_MCP_DISABLE_EXECUTE_CODE", "true")
    server = OpenBrowserServer(install_sdk=True)

    assert "execute_code" not in {tool.name for tool in server._legacy_tools}
    assert "execute_code" not in {tool.name for tool in server._modern_tools}
    assert "execute_code" not in {tool["name"] for tool in _lean_tools(modern=False)}
    assert "execute_code" not in {tool["name"] for tool in _lean_tools(modern=True)}


def test_server_uses_compact_catalog_by_default(monkeypatch, isolated_config_path):
    _clear_description_env(monkeypatch)
    server = OpenBrowserServer(install_sdk=False)

    assert server._legacy_defs_by_name["execute_code"]["description"] == (
        KEYLESS + " " + EXECUTE_CODE_DESCRIPTION_COMPACT
    )
    assert server._modern_defs_by_name["execute_code"]["description"] == (
        KEYLESS + " " + EXECUTE_CODE_DESCRIPTION_COMPACT
    )


def test_server_uses_full_catalog_when_opted_in(monkeypatch, isolated_config_path):
    _clear_description_env(monkeypatch)
    monkeypatch.setenv("OPENBROWSER_FULL_DESCRIPTION", "true")
    server = OpenBrowserServer(install_sdk=False)

    assert server._legacy_defs_by_name["execute_code"]["description"] == KEYLESS + " " + EXECUTE_CODE_DESCRIPTION
    assert server._modern_defs_by_name["execute_code"]["description"] == KEYLESS + " " + EXECUTE_CODE_DESCRIPTION


async def _assert_disabled_call_is_tool_error(server, version, arguments):
    outcome = await server.dispatch_tool("execute_code", arguments, version)
    assert outcome.is_error is True
    assert "execute_code is disabled" in outcome.content[0]["text"]


async def test_disabled_execute_code_direct_calls_are_tool_errors(monkeypatch, isolated_config_path):
    monkeypatch.setenv("OPENBROWSER_MCP_DISABLE_EXECUTE_CODE", "true")
    server = OpenBrowserServer(install_sdk=False)
    namespace = {"__builtins__": __builtins__}
    server._namespace = namespace
    server._executor.set_namespace(namespace)

    await _assert_disabled_call_is_tool_error(server, None, {"code": "print('legacy')"})
    await _assert_disabled_call_is_tool_error(
        server,
        MODERN_PROTOCOL_VERSION,
        {"context_id": "ctx-not-created", "code": "print('modern')"},
    )


def test_codex_compat_catalog_keeps_schemas_and_shortens_descriptions(monkeypatch):
    _clear_description_env(monkeypatch)
    monkeypatch.setenv("OPENBROWSER_MCP_CODEX_COMPAT", "true")

    for modern in (False, True):
        tools = load_tool_definitions(modern=modern)
        default_tools = load_tool_definitions(modern=modern, compact=True)
        assert {tool["name"]: tool["inputSchema"] for tool in tools} == {
            tool["name"]: tool["inputSchema"] for tool in default_tools
        }
        for tool in tools:
            assert len(tool["description"]) <= 320


def test_codex_compat_execute_code_declares_keyless_execution(monkeypatch):
    _clear_description_env(monkeypatch)
    monkeypatch.setenv("OPENBROWSER_MCP_CODEX_COMPAT", "true")

    execute = _execute_tool(load_tool_definitions(modern=True))
    assert "No separate model API key is required" in execute["description"]
    assert "browser.take_screenshot" in execute["description"]
    assert "Requires context_id" in execute["description"]
