"""Run one code block against an existing CDP browser.

This is the ownership boundary for external browsers:

- The process connects to ``cdp_url`` and never launches a managed browser.
- The external browser process is never killed.
- Cleanup calls ``BrowserSession.stop()`` so the connection is released
  without forcing the browser or its adopted page closed.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

DEFAULT_ATTACH_TIMEOUT = 110.0
CLEANUP_TIMEOUT = 15.0

ERROR_INVALID_REQUEST = "attach_invalid_request"
ERROR_CONNECT_FAILED = "attach_connect_failed"
ERROR_TIMEOUT = "attach_timeout"
ERROR_EXECUTION_FAILED = "attach_execution_failed"
ERROR_CLEANUP_FAILED = "attach_cleanup_failed"

_VALID_SCHEMES = frozenset({"http", "https", "ws", "wss"})


@dataclass(frozen=True)
class AttachResult:
    """Process-ready result for the CLI."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""


def validate_cdp_url(cdp_url: str) -> str | None:
    """Return an error message for an unusable CDP URL, else None."""
    value = (cdp_url or "").strip()
    if not value:
        return "a CDP URL is required"
    parsed = urlparse(value)
    if parsed.scheme not in _VALID_SCHEMES or not parsed.netloc:
        schemes = ", ".join(sorted(_VALID_SCHEMES))
        return f"CDP URL must use one of {schemes} and include a host: {value!r}"
    return None


def _typed_error(code: str, message: str) -> str:
    return f"Error: {code}: {message}\nError code: {code}\n"


def resolve_output_limit(max_output_chars: int | None, *, env: Mapping[str, str] | None = None) -> int:
    """Resolve the attach stdout character cap; zero disables the cap.

    Precedence is the explicit ``--max-output`` value, then a positive
    ``OPENBROWSER_MAX_OUTPUT`` value, otherwise output is not capped.
    """
    if max_output_chars is not None:
        return max_output_chars
    source = os.environ if env is None else env
    raw = source.get("OPENBROWSER_MAX_OUTPUT")
    if raw is None:
        return 0
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


def truncation_warning(limit: int) -> str:
    """Return the stderr warning printed when a cap truncates attach output."""
    return (
        f"Warning: attach_output_truncated: output was truncated to {limit} characters. "
        "Pass --max-output 0 to disable the cap.\n"
    )


async def preflight_cdp(cdp_url: str, *, deadline: float = 5.0) -> str | None:
    """Return a typed failure for an unreachable HTTP CDP endpoint, else None."""
    import httpx

    url = cdp_url.rstrip("/")
    if not url.endswith("/json/version"):
        url += "/json/version"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(deadline)) as client:
            response = await client.get(url)
            response.raise_for_status()
            payload = response.json()
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    websocket = payload.get("webSocketDebuggerUrl") if isinstance(payload, dict) else None
    if not isinstance(websocket, str) or not websocket:
        return f"CDP endpoint did not return a debugger URL: {url}"
    return None


async def run_attach_code(
    cdp_url: str,
    code: str,
    *,
    deadline: float = DEFAULT_ATTACH_TIMEOUT,
    max_output_chars: int | None = None,
) -> AttachResult:
    """Execute ``code`` in-process against the browser at ``cdp_url``."""
    value = (cdp_url or "").strip()
    url_error = validate_cdp_url(value)
    if url_error is not None:
        return AttachResult(2, stderr=_typed_error(ERROR_INVALID_REQUEST, url_error))
    if not code or not code.strip():
        return AttachResult(2, stderr=_typed_error(ERROR_INVALID_REQUEST, "code is required"))
    if deadline <= 0:
        return AttachResult(2, stderr=_typed_error(ERROR_INVALID_REQUEST, "timeout must be positive"))
    if max_output_chars is not None and (
        isinstance(max_output_chars, bool) or not isinstance(max_output_chars, int) or max_output_chars < 0
    ):
        return AttachResult(
            2,
            stderr=_typed_error(ERROR_INVALID_REQUEST, "max output must be zero or a positive integer"),
        )
    output_limit = resolve_output_limit(max_output_chars)

    if value.startswith(("http://", "https://")):
        preflight_error = await preflight_cdp(value, deadline=min(5.0, deadline))
        if preflight_error is not None:
            return AttachResult(1, stderr=_typed_error(ERROR_CONNECT_FAILED, preflight_error))

    # Keep the one-shot path quiet before the browser modules import their
    # logging setup.
    os.environ.setdefault("OPENBROWSER_SETUP_LOGGING", "false")
    previous_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)

    session: Any = None
    namespace: dict[str, Any] | None = None
    result: Any = None
    failure: AttachResult | None = None
    cleanup_error: BaseException | None = None

    try:
        from openbrowser.browser import BrowserProfile, BrowserSession
        from openbrowser.code_use.executor import CodeExecutor
        from openbrowser.code_use.namespace import create_namespace
        from openbrowser.tools.service import CodeAgentTools

        profile = BrowserProfile(cdp_url=value, is_local=False)
        session = BrowserSession(browser_profile=profile)
        executor = CodeExecutor(max_output_chars=output_limit)

        timeout_cm = asyncio.timeout(deadline)
        try:
            async with timeout_cm:
                await session.start()
                namespace = create_namespace(browser_session=session, tools=CodeAgentTools())
                executor.set_namespace(namespace)
                result = await executor.execute(code)
        except TimeoutError as error:
            if timeout_cm.expired():
                failure = AttachResult(
                    1,
                    stderr=_typed_error(ERROR_TIMEOUT, f"attach did not finish within {deadline:g}s"),
                )
            else:
                failure = AttachResult(
                    1,
                    stderr=_typed_error(
                        ERROR_EXECUTION_FAILED,
                        f"{type(error).__name__}: {error}",
                    ),
                )
        except Exception as error:
            failure = AttachResult(
                1,
                stderr=_typed_error(ERROR_CONNECT_FAILED, f"{type(error).__name__}: {error}"),
            )
    finally:
        if namespace is not None:
            close_http = namespace.get("_close_http_client")
            if callable(close_http):
                try:
                    closed = close_http()
                    if inspect.isawaitable(closed):
                        await closed
                except BaseException as error:
                    cleanup_error = error
        if session is not None:
            try:
                await asyncio.wait_for(session.stop(), timeout=CLEANUP_TIMEOUT)
            except BaseException as error:
                if cleanup_error is None:
                    cleanup_error = error
        logging.disable(previous_disable)

    if failure is not None:
        if cleanup_error is not None:
            failure = AttachResult(
                failure.exit_code,
                failure.stdout,
                failure.stderr
                + _typed_error(
                    ERROR_CLEANUP_FAILED,
                    f"{type(cleanup_error).__name__}: {cleanup_error}",
                ),
            )
        return failure

    if result is None:
        return AttachResult(1, stderr=_typed_error(ERROR_EXECUTION_FAILED, "code produced no result"))

    warning = truncation_warning(output_limit) if getattr(result, "truncated", False) is True else ""

    if cleanup_error is not None:
        stdout = result.output if result.success else ""
        stderr = "" if result.success else (result.output or result.error or "")
        if warning:
            if stderr and not stderr.endswith("\n"):
                stderr += "\n"
            stderr += warning
        return AttachResult(
            1,
            stdout,
            stderr
            + _typed_error(
                ERROR_CLEANUP_FAILED,
                f"{type(cleanup_error).__name__}: {cleanup_error}",
            ),
        )

    if result.success:
        return AttachResult(0, stdout=result.output, stderr=warning)

    stderr = result.output or result.error or "code failed"
    if not stderr.endswith("\n"):
        stderr += "\n"
    stderr += warning
    stderr += f"Error code: {ERROR_EXECUTION_FAILED}\n"
    return AttachResult(1, stderr=stderr)


def run_attach_code_sync(
    cdp_url: str,
    code: str,
    *,
    deadline: float = DEFAULT_ATTACH_TIMEOUT,
    max_output_chars: int | None = None,
) -> AttachResult:
    """Synchronous wrapper used by the CLI and tests."""
    return asyncio.run(run_attach_code(cdp_url, code, deadline=deadline, max_output_chars=max_output_chars))


def write_result(result: AttachResult, *, stdout: Any = None, stderr: Any = None) -> int:
    """Print a result to the requested streams and return its exit code."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    if result.stdout:
        print(result.stdout, file=out)
    if result.stderr:
        print(result.stderr, file=err, end="" if result.stderr.endswith("\n") else "\n")
    return result.exit_code
