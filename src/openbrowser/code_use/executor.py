# src/openbrowser/code_use/executor.py
"""Shared code executor for MCP server and daemon.

Wraps user Python code in an async function, executes it against a
persistent namespace, captures stdout, and returns structured results.
"""

import asyncio
import contextlib
import difflib
import io
import linecache
import logging
import re
import traceback
import uuid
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
    truncated: bool = False  # true when max_output_chars replaced the tail of output


_EXECUTE_CODE_PREFIX = "<execute_code"
_EXECUTE_CODE_DISPLAY = "<execute_code>"
_WRAPPER_PREFIX_LINES = 3
_SOURCE_LINE_MAX_CHARS = 240
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(token|api[_-]?key|secret|password|authorization|cookie)\b(\s*=\s*)(['\"]).*?\3"
)
_SECRET_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/-]+=*")


def redact_source_line(line: str) -> str:
    """Redact obvious secret literals and bound one source line for display."""
    line = _SECRET_ASSIGNMENT.sub(r"\1\2\3<redacted>\3", line)
    line = _SECRET_BEARER.sub(r"\1 <redacted>", line)
    return line[:_SOURCE_LINE_MAX_CHARS]


def offending_source_line(code: str, exc: BaseException, filename: str | None = None) -> str | None:
    """Return the user line that raised, numbered in the submitted code."""
    lineno = None
    tb = exc.__traceback__
    while tb is not None:
        frame_name = tb.tb_frame.f_code.co_filename
        if filename is not None:
            if frame_name == filename:
                lineno = tb.tb_lineno
        elif frame_name.startswith(_EXECUTE_CODE_PREFIX):
            lineno = tb.tb_lineno
        tb = tb.tb_next
    if lineno is None:
        return None
    index = lineno - _WRAPPER_PREFIX_LINES
    lines = code.splitlines()
    if not 1 <= index <= len(lines):
        return None
    text = lines[index - 1].strip()
    if not text:
        return None
    return f"Source line {index}: {redact_source_line(text)}"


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
    "get_url": "use `await evaluate('location.href')` to read the current URL",
    "page_url": "use `await evaluate('location.href')` to read the current URL",
    "get_title": "use `await evaluate('document.title')` to read the page title",
    "current_page_title": "use `await evaluate('document.title')` to read the page title",
    "get_text": "use `await evaluate('document.body.innerText')` to read visible page text",
    "page": "use the CodeAgent helpers, not a Playwright Page: await evaluate(...), await page_text(), or browser",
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


_ASYNCIO_RUN_IN_LOOP = "asyncio.run() cannot be called from a running event loop"

_JS_IN_PYTHON_HINT = (
    "Hint: execute_code runs Python, not JavaScript. "
    "Send JavaScript inside await evaluate(...), for example "
    "`await evaluate('document.title')`, or use the CodeAgent helpers "
    "such as navigate(), click_selector(), page_text(), and get_tabs()."
)

_JS_CODE_PATTERN = re.compile(
    r"(?m)(?:^\s*(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=)"
    r"|(?:^\s*(?:async\s+)?function\s+[A-Za-z_$][\w$]*\s*\()"
    r"|(?:=>)"
    r"|(?:\bconsole\.)"
)

_FRAME_NOT_FOUND_PATTERN = re.compile(r"Frame with ID '[^']*' not found in any target")

_STALE_FRAME_HINT = (
    "Hint: the frame ID may be stale. Frame IDs can change after navigation, "
    "reload, or a target replacement. Refresh the frame list with "
    "`frames, sessions = await browser.get_all_frames()` and pass a current "
    "frame ID from `frames` to `browser.cdp_client_for_frame(...)`."
)


def looks_like_javascript(code: str) -> bool:
    """Return True when submitted code carries JavaScript-only syntax."""
    return bool(_JS_CODE_PATTERN.search(code))


def runtime_error_hint(exc: BaseException, code: str) -> str | None:
    """Return an actionable hint for common async execution mistakes."""
    if isinstance(exc, RuntimeError) and _ASYNCIO_RUN_IN_LOOP in str(exc):
        return (
            "Hint: execute_code already runs in an async context. "
            "Await the coroutine directly, for example `await main()`, "
            "instead of calling `asyncio.run(main())`."
        )
    if isinstance(exc, ValueError) and _FRAME_NOT_FOUND_PATTERN.search(str(exc)):
        return _STALE_FRAME_HINT
    if isinstance(exc, SyntaxError) and looks_like_javascript(code):
        return _JS_IN_PYTHON_HINT
    return None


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
            execute_filename = f"{_EXECUTE_CODE_PREFIX}:{uuid.uuid4().hex[:12]}>"

            try:
                display_wrapped = "\n".join(redact_source_line(line) for line in wrapped.split("\n"))
                linecache.cache[execute_filename] = (
                    len(display_wrapped),
                    None,
                    display_wrapped.splitlines(True),
                    execute_filename,
                )
                compiled = compile(wrapped, execute_filename, "exec")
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

                raw_output = output
                output = self._truncate(raw_output)
                return ExecutionResult(success=True, output=output, truncated=output != raw_output)

            except Exception as e:
                captured = stdout_capture.getvalue()
                raw_error = f"{type(e).__name__}: {e}{action_error_suffix(str(e))}"
                tb = traceback.format_exc().replace(execute_filename, _EXECUTE_CODE_DISPLAY)
                hint = missing_name_hint(e, namespace) or runtime_error_hint(e, code)
                source = offending_source_line(code, e, execute_filename)
                parts = [f"Error: {raw_error}"]
                if hint:
                    parts.append(hint)
                if source:
                    parts.append(source)
                parts.append(f"Traceback:\n{tb}")
                error_output = "\n\n".join(parts)
                if captured.strip():
                    error_output = f"Output before error:\n{captured}\n\n{error_output}"
                raw_error_output = error_output
                error_output = self._truncate(raw_error_output)
                return ExecutionResult(
                    success=False,
                    output=error_output,
                    error=raw_error,
                    truncated=error_output != raw_error_output,
                )

            finally:
                linecache.cache.pop(execute_filename, None)
                namespace.pop("__ob_exec__", None)
                namespace.pop("__ob_result__", None)

    def _truncate(self, text: str) -> str:
        if self._max_output_chars and len(text) > self._max_output_chars:
            return text[: self._max_output_chars] + f"\n... (truncated, {len(text)} chars total)"
        return text
