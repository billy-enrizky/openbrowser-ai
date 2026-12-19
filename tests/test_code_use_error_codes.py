"""Stable action error codes in the code-mode executor."""

from __future__ import annotations

import pytest

from openbrowser.code_use.error_codes import action_error_suffix, classify_action_error
from openbrowser.code_use.executor import CodeExecutor


@pytest.mark.parametrize(
    ("message", "code", "retryable"),
    [
        ("Navigation deadline expired", "navigation_timeout", True),
        (
            "Navigation deadline expired for https://kalshi.com/markets while waiting for domcontentloaded after 6.0s",
            "navigation_timeout",
            True,
        ),
        (
            "Navigation deadline expired for https://x.com/home while waiting for load after 6.0s. "
            "Last observed URL: https://x.com/login. Target: T1. The page may still be loading. "
            'Retry with wait_until="domcontentloaded" or pass a larger timeout_ms. '
            "If the browser is unresponsive, read browser.lifecycle_snapshot() and use reset_browser.",
            "navigation_timeout",
            True,
        ),
        (
            "Navigation failed: network request failed for https://example.test/ (ERR_CONNECTION_REFUSED)",
            "ERR_CONNECTION_REFUSED",
            True,
        ),
        (
            "Navigation failed: server did not respond in time for https://example.test/ (ERR_TIMED_OUT)",
            "ERR_TIMED_OUT",
            True,
        ),
        (
            "Navigation failed: TLS certificate was rejected for https://example.test/ (ERR_CERT_AUTHORITY_INVALID)",
            "ERR_CERT_",
            False,
        ),
        (
            "Navigation failed: host name could not be resolved for https://example.test/ (ERR_NAME_NOT_RESOLVED)",
            "ERR_NAME_NOT_RESOLVED",
            False,
        ),
        (
            "Navigation failed: browser proxy refused the connection for https://example.test/ "
            "(ERR_PROXY_CONNECTION_FAILED). The configured proxy 127.0.0.1:8118 refused the connection.",
            "ERR_PROXY_CONNECTION_FAILED",
            False,
        ),
        (
            "Navigation failed: browser proxy could not open a tunnel for https://example.test/ "
            "(ERR_TUNNEL_CONNECTION_FAILED).",
            "ERR_TUNNEL_CONNECTION_FAILED",
            False,
        ),
        (
            "The browser blocked navigation to https://10.0.0.1/ (private_target)",
            "navigation_blocked",
            False,
        ),
        ("Browser connection error: CDP client not initialized", "browser_unavailable", True),
        ("Navigation failed: WebSocket connection closed", "cdp_connection_lost", True),
        (
            "RuntimeError: Navigation failed: WebSocket connection closed [code=navigation_failed retryable=false]",
            "cdp_connection_lost",
            True,
        ),
        ("No element matches CSS selector '#missing' within 5 seconds", "element_not_found", True),
        ("Element not found after 5s: #missing. Read the current browser state.", "element_not_found", True),
        ("No element found for prompt: search box", "element_not_found", True),
        (
            "Navigation failed: network request failed for https://example.test/ (ERR_UNSAFE_PORT)",
            "ERR_UNSAFE_PORT",
            False,
        ),
        ("Navigation failed: boom", "navigation_failed", False),
    ],
)
def test_recognized_action_errors_have_stable_codes(message: str, code: str, retryable: bool) -> None:
    classified = classify_action_error(message)
    assert classified is not None
    assert classified.code == code
    assert classified.retryable is retryable
    expected = f" [code={code} retryable={'true' if retryable else 'false'}]"
    assert action_error_suffix(message) == expected


@pytest.mark.parametrize(
    "message",
    [
        "NameError: name 'page_title' is not defined",
        "SyntaxError: invalid syntax",
        "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
        "",
    ],
)
def test_user_code_errors_are_not_classified(message: str) -> None:
    assert classify_action_error(message) is None
    assert action_error_suffix(message) == ""


async def test_executor_appends_the_code_to_a_navigation_failure() -> None:
    executor = CodeExecutor()
    message = "Navigation failed: network request failed for https://example.test/ (ERR_CONNECTION_REFUSED)"
    executor.set_namespace({"fail": lambda: (_ for _ in ()).throw(RuntimeError(message))})

    result = await executor.execute("fail()")

    assert result.success is False
    assert result.error == f"RuntimeError: {message} [code=ERR_CONNECTION_REFUSED retryable=true]"
    assert "[code=ERR_CONNECTION_REFUSED retryable=true]" in result.output


async def test_executor_leaves_user_code_errors_exact() -> None:
    executor = CodeExecutor()
    executor.set_namespace({})

    result = await executor.execute("needs_missing")

    assert result.success is False
    assert result.error == "NameError: name 'needs_missing' is not defined"
    assert "code=" not in result.error
