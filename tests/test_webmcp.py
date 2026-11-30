"""Fake-evaluate tests for lazy WebMCP page helpers."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest

from openbrowser.code_use.webmcp import WebMCPError, call_webmcp_tool, list_webmcp_tools

TOOL = {
    "name": "echo",
    "description": "Echo an owned nonce.",
    "title": "",
    "origin": "http://127.0.0.1:8000",
    "inputSchema": {"type": "object", "properties": {"nonce": {"type": "string"}}},
    "outputSchema": None,
    "annotations": None,
}


def reply(value):
    return {"ok": True, "value": value}


@pytest.mark.asyncio
async def test_discovery_preserves_json_catalog_and_does_not_import_browser():
    before = set(sys.modules)
    evaluate = AsyncMock(return_value=reply([TOOL]))
    assert await list_webmcp_tools(evaluate) == [TOOL]
    evaluate.assert_awaited_once()
    assert evaluate.await_args is not None
    assert "getTools()" in evaluate.await_args.args[0]
    assert not any(name.startswith("openbrowser.browser") for name in set(sys.modules) - before)


@pytest.mark.asyncio
async def test_invocation_preserves_json_result_and_escapes_arguments():
    name = 'echo"; globalThis.injected=true; //'
    arguments = {"nonce": "a\n'\"\\\u2028</script>", "nested": [True, None, 1, 1.5]}
    value = {"content": [{"type": "text", "text": "exact"}]}
    evaluate = AsyncMock(return_value=reply(value))
    assert await call_webmcp_tool(evaluate, name, arguments) == value
    assert evaluate.await_args is not None
    source = evaluate.await_args.args[0]
    assert json.dumps(name, ensure_ascii=True).replace("/", r"\u002f") in source
    encoded = json.dumps(arguments, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    assert json.dumps(encoded, ensure_ascii=True).replace("/", r"\u002f") in source
    assert "executeTool(matches[0], args)" in source
    assert "JSON.parse(raw)" in source
    assert "Runtime" not in source


@pytest.mark.asyncio
async def test_omitted_arguments_are_empty_object():
    evaluate = AsyncMock(return_value=reply(None))
    assert await call_webmcp_tool(evaluate, "echo") is None
    assert evaluate.await_args is not None
    assert 'const args = JSON.parse("{}");' in evaluate.await_args.args[0]


@pytest.mark.parametrize(
    "code",
    [
        "insecure_context",
        "webmcp_unavailable",
        "api_incompatible",
        "tool_not_found",
        "ambiguous_tool",
        "discovery_failed",
        "invocation_failed",
        "invalid_result",
    ],
)
@pytest.mark.asyncio
async def test_closed_page_errors(code):
    evaluate = AsyncMock(return_value={"ok": False, "error": code})
    with pytest.raises(WebMCPError) as failure:
        await call_webmcp_tool(evaluate, "echo")
    assert failure.value.code == code


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {},
        {"ok": 1, "value": []},
        {"ok": True},
        {"ok": False, "error": "foreign"},
        {"ok": True, "value": [], "extra": True},
        {"ok": True, "value": float("nan")},
    ],
)
@pytest.mark.asyncio
async def test_malformed_bridge_response_fails_closed(value):
    with pytest.raises(WebMCPError, match="invalid_response"):
        await list_webmcp_tools(AsyncMock(return_value=value))


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        [None],
        [{"name": "echo"}],
        [dict(TOOL, name=None)],
        [dict(TOOL, inputSchema=[])],
        [dict(TOOL, annotations=True)],
    ],
)
@pytest.mark.asyncio
async def test_malformed_catalog_fails_closed(value):
    with pytest.raises(WebMCPError, match="invalid_response"):
        await list_webmcp_tools(AsyncMock(return_value=reply(value)))


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        True,
        {1: "coerced"},
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": object()},
        {"x": (1, 2)},
        {"x": 2**53},
        {"x": -(2**53)},
    ],
)
@pytest.mark.asyncio
async def test_non_json_or_lossy_arguments_never_evaluate(arguments):
    evaluate = AsyncMock()
    with pytest.raises(WebMCPError, match="invalid_arguments"):
        await call_webmcp_tool(evaluate, "echo", arguments)
    evaluate.assert_not_called()


@pytest.mark.parametrize("name", [None, "", 1, True])
@pytest.mark.asyncio
async def test_invalid_name_never_evaluates(name):
    evaluate = AsyncMock()
    with pytest.raises(WebMCPError, match="invalid_name"):
        await call_webmcp_tool(evaluate, name)
    evaluate.assert_not_called()


@pytest.mark.asyncio
async def test_cyclic_arguments_never_evaluate():
    arguments = {}
    arguments["self"] = arguments
    evaluate = AsyncMock()
    with pytest.raises(WebMCPError, match="invalid_arguments"):
        await call_webmcp_tool(evaluate, "echo", arguments)
    evaluate.assert_not_called()


@pytest.mark.parametrize("error", [RuntimeError("evaluation failed"), asyncio.CancelledError()])
@pytest.mark.asyncio
async def test_evaluate_failure_or_cancellation_propagates_without_retry(error):
    evaluate = AsyncMock(side_effect=error)
    with pytest.raises(type(error)):
        await call_webmcp_tool(evaluate, "echo")
    assert evaluate.await_count == 1


@pytest.mark.asyncio
async def test_discovery_uses_no_restart_or_feature_flag_mutation():
    evaluate = AsyncMock(return_value=reply([]))
    assert await list_webmcp_tools(evaluate) == []
    assert evaluate.await_args is not None
    source = evaluate.await_args.args[0]
    for forbidden in ("location.reload", "window.open", "registerTool(", "enable-features", "navigator.modelContext"):
        assert forbidden not in source
    assert "globalThis.isSecureContext" in source
    assert "document.modelContext" in source


def test_fresh_import_is_inert():
    code = """
import sys
def guard(event, args):
    if event.startswith('socket.') or event == 'subprocess.Popen':
        raise SystemExit('forbidden I/O')
sys.addaudithook(guard)
from openbrowser.code_use import webmcp
assert callable(webmcp.list_webmcp_tools)
assert not any(n.startswith(('openbrowser.browser', 'openbrowser.code_use.namespace', 'psutil')) for n in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("value", [None, True, False, 0, 1.5, "json string", [1, None], {"key": ["value"]}])
@pytest.mark.asyncio
async def test_invocation_preserves_json_value_type(value):
    assert await call_webmcp_tool(AsyncMock(return_value=reply(value)), "echo") == value


@pytest.mark.asyncio
async def test_exact_safe_integer_boundaries_are_accepted():
    evaluate = AsyncMock(return_value=reply({}))
    await call_webmcp_tool(evaluate, "echo", {"a": 2**53 - 1, "b": -(2**53 - 1)})
    evaluate.assert_awaited_once()


@pytest.mark.asyncio
async def test_proto_property_uses_json_parse_not_object_literal():
    arguments = {"__proto__": {"sentinel": "owned"}}
    evaluate = AsyncMock(return_value=reply({}))
    await call_webmcp_tool(evaluate, "echo", arguments)
    assert evaluate.await_args is not None
    encoded = json.dumps(arguments, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    assert "const args = JSON.parse(" + json.dumps(encoded, ensure_ascii=True) + ");" in evaluate.await_args.args[0]


@pytest.mark.parametrize(
    "text",
    [
        "keep /* drop */ keep",
        "https://example.test/path/*literal*/?next=//value",
        'quoted"\nline /* name */',
        r"literal\u002f\u002a text /* real */",
        "Unicode 雪 / café /* 中文 */",
        "*/ /* // </script>",
    ],
)
@pytest.mark.asyncio
async def test_shared_comment_stripper_cannot_change_embedded_data(text):
    import re

    from openbrowser.code_use.namespace import _strip_js_comments

    name = "tool " + text
    arguments = {"nonce": text, "__proto__": {"text": text}}
    evaluate = AsyncMock(return_value=reply({}))
    await call_webmcp_tool(evaluate, name, arguments)
    assert evaluate.await_args is not None
    source = evaluate.await_args.args[0]
    assert _strip_js_comments(source) == source
    name_literal = re.search(r"^const name = (.*);$", source, re.MULTILINE)
    args_literal = re.search(r"^const args = JSON.parse\((.*)\);$", source, re.MULTILINE)
    assert name_literal is not None and args_literal is not None
    assert json.loads(name_literal.group(1)) == name
    assert json.loads(json.loads(args_literal.group(1))) == arguments


@pytest.mark.asyncio
async def test_real_namespace_evaluate_preserves_comment_like_data_at_cdp():
    import re
    from types import SimpleNamespace
    from typing import Any

    from openbrowser.code_use.namespace import evaluate as namespace_evaluate

    name = 'echo /* exact name */ "\n雪'
    arguments = {"nonce": r"keep /* exact */ https://a.test/x \u002f", "__proto__": {"safe": True}}
    runtime = AsyncMock(return_value={"result": {"value": reply({"nonce": arguments["nonce"]})}})
    session = SimpleNamespace(
        session_id="owned", cdp_client=SimpleNamespace(send=SimpleNamespace(Runtime=SimpleNamespace(evaluate=runtime)))
    )
    browser: Any = SimpleNamespace(get_or_create_cdp_session=AsyncMock(return_value=session))

    async def evaluate(code):
        return await namespace_evaluate(code, browser)

    assert await call_webmcp_tool(evaluate, name, arguments) == {"nonce": arguments["nonce"]}
    assert runtime.await_args is not None
    source = runtime.await_args.kwargs["params"]["expression"]
    name_literal = re.search(r"^const name = (.*);$", source, re.MULTILINE)
    args_literal = re.search(r"^const args = JSON.parse\((.*)\);$", source, re.MULTILINE)
    assert name_literal is not None and args_literal is not None
    assert json.loads(name_literal.group(1)) == name
    assert json.loads(json.loads(args_literal.group(1))) == arguments
    assert runtime.await_count == 1
