# src/openbrowser/code_use/executor.py
"""Shared code executor for MCP server and daemon.

Wraps user Python code in an async function, executes it against a
persistent namespace, captures stdout, and returns structured results.
"""

import asyncio
import contextlib
import difflib
import io
import logging
import re
import traceback
from dataclasses import dataclass
from typing import Any

from openbrowser.code_use.error_codes import action_error_suffix

logger = logging.getLogger(__name__)

DEFAULT_MAX_OUTPUT_CHARS = 10_000


def output_limit_for_executor(executor: Any) -> int:
    """Return the executor's positive output cap or the default cap."""
    limit = getattr(executor, "max_output_chars", None)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        return DEFAULT_MAX_OUTPUT_CHARS
    return limit


@dataclass
class ExecutionResult:
    """Result of a code execution."""

    success: bool
    output: str
    error: str | None = None  # raw exception message (not truncated), for callers to inspect


STOP_ITERATION_HINT = (
    "StopIteration was raised by the executed code; an iterator or generator was exhausted. "
    "Check next()/iter() calls, or pass a default: next(iterable, None)."
)


_NAME_ERROR_PATTERN = re.compile(r"(?:name|local variable) '([^']+)'")

_MISSING_NAME_SUGGESTIONS = {
    "page_title": "use `await evaluate('document.title')` to read the page title",
    "title": "use `await evaluate('document.title')`",
    "page_text": "use `await evaluate('document.body.innerText')` to read visible page text",
    "page_content": "use `await evaluate('document.body.innerText')`",
    "body_text": "use `await evaluate('document.body.innerText')`",
    "goto": "use `await navigate(url)`",
    "open_url": "use `await navigate(url)`",
    "visit": "use `await navigate(url)`",
    "find": "use `await evaluate(...)` or `await click_selector(selector)`",
    "query": "use `await evaluate(...)` or `await click_selector(selector)`",
}

_CORE_HELPERS = (
    "navigate",
    "evaluate",
    "click",
    "click_selector",
    "fill_selector",
    "wait_for_selector",
    "get_tabs",
    "switch",
    "screenshot",
    "browser",
)


def missing_name_hint(exc: BaseException, namespace: dict[str, Any]) -> str | None:
    """Return an actionable hint for a NameError from executed code."""
    if not isinstance(exc, NameError):
        return None
    missing = getattr(exc, "name", None)
    if not missing:
        match = _NAME_ERROR_PATTERN.search(str(exc))
        missing = match.group(1) if match else None
    if not missing:
        return None
    if isinstance(exc, UnboundLocalError) or "local variable" in str(exc):
        return f"Hint: local variable `{missing}` is used before assignment. Check the code path that assigns it."
    public_names = sorted(name for name in namespace if not name.startswith("_"))
    close = difflib.get_close_matches(missing, public_names, n=3, cutoff=0.6)
    lines = [f"Hint: `{missing}` is not defined in the CodeAgent namespace."]
    suggestion = _MISSING_NAME_SUGGESTIONS.get(missing)
    if suggestion:
        lines.append(f"Suggestion: {suggestion}.")
    if close:
        lines.append("Close namespace names: " + ", ".join(f"`{name}`" for name in close) + ".")
    core = [name for name in _CORE_HELPERS if name in namespace]
    if core:
        lines.append("Core helpers: " + ", ".join(f"`{name}`" for name in core) + ".")
    return "\n".join(lines)


class CodeExecutor:
    """Execute Python code in a persistent namespace.

    Shared between the MCP server and the CLI daemon. The namespace
    holds browser automation functions (navigate, click, evaluate, etc.)
    and user-defined variables that persist across calls.
    """

    def __init__(self, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS):
        self._namespace: dict[str, Any] | None = None
        self._max_output_chars = max_output_chars
        self._lock = asyncio.Lock()

    @property
    def max_output_chars(self) -> int:
        """Return the configured output cap used for retained diagnostics."""
        return self._max_output_chars

    @property
    def initialized(self) -> bool:
        return self._namespace is not None

    @property
    def namespace(self) -> dict[str, Any] | None:
        """Return the live namespace for inspection or transfer by an owner."""
        return self._namespace

    def set_namespace(self, namespace: dict[str, Any] | None) -> None:
        """Set or clear the execution namespace (for external initialization)."""
        self._namespace = namespace

    def clear_namespace(self) -> None:
        """Drop the active namespace without executing anything."""
        self._namespace = None

    async def execute(self, code: str, *, stdout: io.StringIO | None = None) -> ExecutionResult:
        """Execute Python code and return the result.

        Code is wrapped in an async function so ``await`` works.
        stdout is captured and returned. Variables persist across calls.
        Serialized via asyncio.Lock to protect sys.stdout from concurrent access.

        Pass ``stdout`` to keep the capture buffer across cancellation, so a
        caller that times out can report the output produced before the timeout.
        """
        namespace = self._namespace
        if namespace is None:
            return ExecutionResult(
                success=False, output="Error: namespace not initialized", error="namespace not initialized"
            )

        if not code.strip():
            return ExecutionResult(success=False, output="Error: No code provided", error="No code provided")

        async with self._lock:
            # Use try/finally so namespace update always runs, even if user code
            # contains an early ``return``.
            indented = "\n".join(f"        {line}" for line in code.split("\n"))
            wrapped = (
                "async def __ob_exec__(__ns__, __ob_stop_cls__, __ob_runtime_cls__):\n"
                "    __ob_result__ = None\n"
                "    try:\n"
                f"{indented}\n"
                "    except __ob_stop_cls__ as __ob_stop__:\n"
                f"        raise __ob_runtime_cls__({STOP_ITERATION_HINT!r}) from __ob_stop__\n"
                "    finally:\n"
                '        __ns__.update({k: v for k, v in locals().items() if not k.startswith("__")})\n'
                "    return __ob_result__\n"
            )

            stdout_capture = stdout if stdout is not None else io.StringIO()

            try:
                compiled = compile(wrapped, "<execute_code>", "exec")
                exec(compiled, namespace)

                with contextlib.redirect_stdout(stdout_capture):
                    # Pass the builtins as arguments: user code runs in the
                    # same globals and could otherwise shadow these names.
                    result = await namespace["__ob_exec__"](namespace, StopIteration, RuntimeError)

                output = stdout_capture.getvalue()

                if result is not None and not output.strip():
                    output = repr(result)

                if not output.strip():
                    output = "(executed successfully, no output)"

                output = self._truncate(output)
                return ExecutionResult(success=True, output=output)

            except Exception as e:
                captured = stdout_capture.getvalue()
                raw_error = f"{type(e).__name__}: {e}{action_error_suffix(str(e))}"
                tb = traceback.format_exc()
                hint = missing_name_hint(e, namespace)
                if hint:
                    error_output = f"Error: {raw_error}\n\n{hint}\n\nTraceback:\n{tb}"
                else:
                    error_output = f"Error: {raw_error}\n\nTraceback:\n{tb}"
                if captured.strip():
                    error_output = f"Output before error:\n{captured}\n\n{error_output}"
                error_output = self._truncate(error_output)
                return ExecutionResult(success=False, output=error_output, error=raw_error)

            finally:
                namespace.pop("__ob_exec__", None)
                namespace.pop("__ob_result__", None)

    def _truncate(self, text: str) -> str:
        if self._max_output_chars and len(text) > self._max_output_chars:
            return text[: self._max_output_chars] + f"\n... (truncated, {len(text)} chars total)"
        return text
