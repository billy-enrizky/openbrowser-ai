"""Lazy WebMCP discovery and invocation on the current secure document.

Pass the existing namespace ``evaluate`` callback. These helpers never navigate,
launch a browser, enable experimental flags, or retry a tool invocation. A fresh
native Tool object is discovered and used in the same evaluation. Cancellation
of Python evaluation does not promise cancellation of a running page tool.
"""

from __future__ import annotations

import json
import math
from collections.abc import Awaitable, Callable
from typing import Any

Evaluate = Callable[[str], Awaitable[Any]]
_ERRORS = frozenset(
    {
        "insecure_context",
        "webmcp_unavailable",
        "api_incompatible",
        "tool_not_found",
        "ambiguous_tool",
        "discovery_failed",
        "invocation_failed",
        "invalid_result",
    }
)
_CATALOG_KEYS = frozenset({"name", "description", "title", "origin", "inputSchema", "outputSchema", "annotations"})
_CHECK = """
if (!globalThis.isSecureContext) return {ok:false,error:'insecure_context'};
const mc = document.modelContext;
if (!mc) return {ok:false,error:'webmcp_unavailable'};
if (typeof mc.getTools !== 'function' || typeof mc.executeTool !== 'function')
  return {ok:false,error:'api_incompatible'};
let tools;
try { tools = await mc.getTools(); }
catch { return {ok:false,error:'discovery_failed'}; }
if (!Array.isArray(tools)) return {ok:false,error:'api_incompatible'};
"""


class WebMCPError(RuntimeError):
    """Closed helper failure. The page's untrusted exception text is not copied."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _json_safe(value: Any, *, safe_integers: bool = False) -> None:
    if value is None or type(value) in (str, bool):
        return
    if type(value) is int:
        if safe_integers and abs(value) > 2**53 - 1:
            raise ValueError("integer_not_exact_in_javascript")
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non_finite_number")
        return
    if type(value) is list:
        for item in value:
            _json_safe(item, safe_integers=safe_integers)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("non_string_key")
            _json_safe(item, safe_integers=safe_integers)
        return
    raise ValueError("non_json_value")


def _response(value: Any) -> Any:
    if type(value) is not dict or type(value.get("ok")) is not bool:
        raise WebMCPError("invalid_response")
    if not value["ok"]:
        code = value.get("error")
        if set(value) != {"ok", "error"} or not isinstance(code, str) or code not in _ERRORS:
            raise WebMCPError("invalid_response")
        raise WebMCPError(code)
    if set(value) != {"ok", "value"}:
        raise WebMCPError("invalid_response")
    try:
        _json_safe(value["value"])
    except (ValueError, RecursionError) as error:
        raise WebMCPError("invalid_response") from error
    return value["value"]


async def list_webmcp_tools(evaluate: Evaluate) -> list[dict[str, Any]]:
    """Return JSON metadata for visible native tools, excluding Window handles.

    Metadata includes name, description, title, origin, inputSchema,
    outputSchema and annotations. Unspecified optional object fields are null.
    Experimental WebMCP must already be enabled by the caller's browser config.
    """
    value = _response(
        await evaluate(
            "(async () => {"
            + _CHECK
            + """
try {
  const value = tools.map(t => ({name:t.name,description:t.description,
    title:t.title,origin:t.origin,inputSchema:t.inputSchema,
    outputSchema:t.outputSchema,annotations:t.annotations}));
  return {ok:true,value:JSON.parse(JSON.stringify(value))};
} catch { return {ok:false,error:'invalid_result'}; }
})()
"""
        )
    )
    if not isinstance(value, list):
        raise WebMCPError("invalid_response")
    for tool in value:
        if (
            not isinstance(tool, dict)
            or set(tool) != _CATALOG_KEYS
            or any(not isinstance(tool[key], str) for key in ("name", "description", "title", "origin"))
            or any(
                tool[key] is not None and not isinstance(tool[key], dict)
                for key in ("inputSchema", "outputSchema", "annotations")
            )
        ):
            raise WebMCPError("invalid_response")
    return value


async def call_webmcp_tool(evaluate: Evaluate, name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Invoke the unique currently visible tool named ``name`` exactly once.

    Arguments must be a JSON object with finite numbers and exact JavaScript
    integers. Native executeTool returns JSON text or null; text is decoded once
    in the page. Missing and ambiguous names fail without invoking any tool.
    No schema validation is claimed: the native API or tool owns that policy.
    """
    if not isinstance(name, str) or not name:
        raise WebMCPError("invalid_name")
    if arguments is None:
        arguments = {}
    try:
        if type(arguments) is not dict:
            raise ValueError("arguments_not_object")
        _json_safe(arguments, safe_integers=True)
        encoded = json.dumps(arguments, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError) as error:
        raise WebMCPError("invalid_arguments") from error
    # The shared namespace evaluator strips comment tokens even inside strings.
    # Escape slashes in data literals so it cannot rewrite names or arguments.
    return _response(
        await evaluate(
            "(async () => {"
            + _CHECK
            + "\nconst name = "
            + json.dumps(name, ensure_ascii=True).replace("/", r"\u002f")
            + ";\nconst args = JSON.parse("
            + json.dumps(encoded, ensure_ascii=True).replace("/", r"\u002f")
            + """);
const matches = tools.filter(t => t.name === name);
if (matches.length === 0) return {ok:false,error:'tool_not_found'};
if (matches.length !== 1) return {ok:false,error:'ambiguous_tool'};
let raw;
try { raw = await mc.executeTool(matches[0], args); }
catch { return {ok:false,error:'invocation_failed'}; }
if (raw === null) return {ok:true,value:null};
if (typeof raw !== 'string') return {ok:false,error:'api_incompatible'};
try { return {ok:true,value:JSON.parse(raw)}; }
catch { return {ok:false,error:'invalid_result'}; }
})()
"""
        )
    )
