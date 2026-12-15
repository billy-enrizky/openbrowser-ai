"""Regression tests for explicit MCP execute_code error outcomes."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import time

import pytest

from openbrowser.mcp import server as mcp_mod
from openbrowser.mcp.protocol import ProtocolRpcError
from openbrowser.mcp.server import _CleanupOutcome


@pytest.mark.asyncio
async def test_execute_code_success_is_not_an_error(mcp_server):
    mcp_server._namespace = {"__builtins__": __builtins__}
    mcp_server._executor.set_namespace(mcp_server._namespace)
    mcp_server.browser_session = None

    outcome = await mcp_server.dispatch_tool("execute_code", {"code": "print('ok')"}, None)

    assert outcome.is_error is False
    assert outcome.content[0]["text"].strip() == "ok"


@pytest.mark.asyncio
async def test_execute_code_python_exception_is_a_tool_error(mcp_server):
    mcp_server._namespace = {"__builtins__": __builtins__}
    mcp_server._executor.set_namespace(mcp_server._namespace)
    mcp_server.browser_session = None

    outcome = await mcp_server.dispatch_tool(
        "execute_code",
        {"code": "print('before failure')\nraise ValueError('boom')"},
        None,
    )

    assert outcome.is_error is True
    text = outcome.content[0]["text"]
    assert "Output before error:" in text
    assert "before failure" in text
    assert "ValueError" in text
    assert "boom" in text


@pytest.mark.asyncio
async def test_execute_code_startup_timeout_is_a_tool_error(mcp_server):
    session = MagicMock()

    async def hanging_start():
        await asyncio.sleep(60)

    session.start = AsyncMock(side_effect=hanging_start)
    mcp_server.browser_session = None
    mcp_server._namespace = None

    with (
        patch.object(mcp_mod, "BrowserSession", return_value=session),
        patch.object(mcp_mod, "_start_timeout_seconds", return_value=0.01),
        patch.object(
            mcp_server,
            "_kill_session_safely",
            new_callable=AsyncMock,
            return_value=_CleanupOutcome(True),
        ),
    ):
        outcome = await mcp_server.dispatch_tool("execute_code", {"code": "x = 1"}, None)

    assert outcome.is_error is True
    text = outcome.content[0]["text"]
    assert "Browser startup timed out" in text
    assert "get_status" in text


@pytest.mark.asyncio
async def test_execute_code_execution_timeout_is_a_tool_error(mcp_server, monkeypatch):
    namespace = {"__builtins__": __builtins__}
    mcp_server._namespace = namespace
    mcp_server._executor.set_namespace(namespace)
    mcp_server.browser_session = None
    monkeypatch.setattr(mcp_mod, "_exec_timeout_seconds", lambda: 0.02)

    outcome = await mcp_server.dispatch_tool(
        "execute_code",
        {"code": "import asyncio\nawait asyncio.sleep(60)"},
        None,
    )

    assert outcome.is_error is True
    text = outcome.content[0]["text"]
    assert "Execution timed out" in text
    assert "Run get_status" in text


@pytest.mark.asyncio
async def test_execute_code_timeout_reports_output_written_before_the_deadline(mcp_server, monkeypatch):
    namespace = {"__builtins__": __builtins__}
    mcp_server._namespace = namespace
    mcp_server._executor.set_namespace(namespace)
    mcp_server.browser_session = None
    monkeypatch.setattr(mcp_mod, "_exec_timeout_seconds", lambda: 0.05)

    outcome = await mcp_server.dispatch_tool(
        "execute_code",
        {"code": "print('progress-1')\nimport asyncio\nawait asyncio.sleep(60)"},
        None,
    )

    assert outcome.is_error is True
    text = outcome.content[0]["text"]
    assert "Output before the timeout" in text
    assert "progress-1" in text
    assert "Execution timed out" in text


@pytest.mark.asyncio
async def test_execute_code_stops_at_the_absolute_task_deadline(mcp_server, monkeypatch):
    namespace = {"__builtins__": __builtins__}
    mcp_server._namespace = namespace
    mcp_server._executor.set_namespace(namespace)
    mcp_server.browser_session = None
    monkeypatch.setenv("OPENBROWSER_MCP_DEADLINE_EPOCH", str(time.time() - 5))

    outcome = await mcp_server.dispatch_tool("execute_code", {"code": "print('should-not-run')"}, None)

    assert outcome.is_error is True
    text = outcome.content[0]["text"]
    assert "No execution time remains in the task budget" in text
    assert "should-not-run" not in text


@pytest.mark.asyncio
async def test_execute_code_recovery_failure_is_a_tool_error_with_partial_output(mcp_server):
    namespace = {"__builtins__": __builtins__}
    mcp_server._namespace = namespace
    mcp_server._executor.set_namespace(namespace)
    mcp_server.browser_session = MagicMock()
    mcp_server._executor.execute = AsyncMock(
        return_value=SimpleNamespace(
            success=False,
            output="Output before error:\npartial user output\nAuthorization: Bearer partial-secret",
            error="websocket connection closed",
        )
    )
    mcp_server._recover_browser_session = AsyncMock(side_effect=RuntimeError("Authorization: Bearer recovery-secret"))

    with patch.object(mcp_server, "_is_cdp_alive", AsyncMock(return_value=True)):
        outcome = await mcp_server.dispatch_tool("execute_code", {"code": "print(1)"}, None)

    assert outcome.is_error is True
    text = outcome.content[0]["text"]
    assert "partial user output" in text
    assert "Browser recovery failed" in text
    assert "may have partially run" in text
    assert "partial-secret" not in text
    assert "recovery-secret" not in text
    assert "authorization=<redacted>" in text.lower()


@pytest.mark.asyncio
async def test_unknown_tool_remains_a_jsonrpc_error(mcp_server):
    with pytest.raises(ProtocolRpcError) as raised:
        await mcp_server.dispatch_tool("not_a_tool", {}, None)

    assert raised.value.code == -32602
    assert str(raised.value) == "Unknown tool: not_a_tool"


@pytest.mark.asyncio
async def test_invalid_arguments_are_tool_errors(mcp_server):
    outcome = await mcp_server.dispatch_tool("execute_code", {"code": 5}, None)

    assert outcome.is_error is True
    assert "Invalid arguments" in outcome.content[0]["text"]


@pytest.mark.asyncio
async def test_empty_code_is_a_tool_error(mcp_server):
    outcome = await mcp_server.dispatch_tool("execute_code", {"code": "  "}, None)

    assert outcome.is_error is True
    assert outcome.content[0]["text"] == "Error: No code provided"
