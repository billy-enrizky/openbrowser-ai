"""Stable action error codes in the code-mode executor."""

from __future__ import annotations

import pytest

from openbrowser.browser.navigation_errors import _NET_ERROR_DETAILS
from openbrowser.code_use.error_codes import (
    _RETRYABLE_NET_CODES,
    ErrorCategory,
    _net_category,
    action_error_suffix,
    classify_action_error,
    close_error_category,
)
from openbrowser.code_use.executor import CodeExecutor


@pytest.mark.parametrize(
    ("message", "code", "retryable", "category"),
    [
        ("Navigation deadline expired", "navigation_timeout", True, ErrorCategory.RETRYABLE),
        (
            "Navigation deadline expired for https://kalshi.com/markets while waiting for domcontentloaded after 6.0s",
            "navigation_timeout",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "Navigation deadline expired for https://x.com/home while waiting for load after 6.0s. "
            "Last observed URL: https://x.com/login. Target: T1. The page may still be loading. "
            'Retry with wait_until="domcontentloaded" or pass a larger timeout_ms. '
            "If the browser is unresponsive, read browser.lifecycle_snapshot() and use reset_browser.",
            "navigation_timeout",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "Navigation failed: network request failed for https://example.test/ (ERR_CONNECTION_REFUSED)",
            "ERR_CONNECTION_REFUSED",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "Navigation failed: server did not respond in time for https://example.test/ (ERR_TIMED_OUT)",
            "ERR_TIMED_OUT",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "Navigation failed: TLS certificate was rejected for https://example.test/ (ERR_CERT_AUTHORITY_INVALID)",
            "ERR_CERT_",
            False,
            ErrorCategory.USER_ACTION_REQUIRED,
        ),
        (
            "Navigation failed: host name could not be resolved for https://example.test/ (ERR_NAME_NOT_RESOLVED)",
            "ERR_NAME_NOT_RESOLVED",
            False,
            ErrorCategory.USER_ACTION_REQUIRED,
        ),
        (
            "Navigation failed: browser proxy refused the connection for https://example.test/ "
            "(ERR_PROXY_CONNECTION_FAILED). The configured proxy 127.0.0.1:8118 refused the connection.",
            "ERR_PROXY_CONNECTION_FAILED",
            False,
            ErrorCategory.USER_ACTION_REQUIRED,
        ),
        (
            "Navigation failed: browser proxy could not open a tunnel for https://example.test/ "
            "(ERR_TUNNEL_CONNECTION_FAILED).",
            "ERR_TUNNEL_CONNECTION_FAILED",
            False,
            ErrorCategory.USER_ACTION_REQUIRED,
        ),
        (
            "The browser blocked navigation to https://10.0.0.1/ (private_target)",
            "navigation_blocked",
            False,
            ErrorCategory.USER_ACTION_REQUIRED,
        ),
        (
            "Browser connection error: CDP client not initialized",
            "browser_unavailable",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "Navigation failed: WebSocket connection closed",
            "cdp_connection_lost",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "RuntimeError: Navigation failed: WebSocket connection closed [code=navigation_failed retryable=false]",
            "cdp_connection_lost",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "No element matches CSS selector '#missing' within 5 seconds",
            "element_not_found",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "Element not found after 5s: #missing. Read the current browser state.",
            "element_not_found",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "No element found for prompt: search box",
            "element_not_found",
            True,
            ErrorCategory.RETRYABLE,
        ),
        (
            "Navigation failed: network request failed for https://example.test/ (ERR_UNSAFE_PORT)",
            "ERR_UNSAFE_PORT",
            False,
            ErrorCategory.FATAL,
        ),
        ("Navigation failed: boom", "navigation_failed", False, ErrorCategory.FATAL),
    ],
)
def test_recognized_action_errors_have_stable_codes(
    message: str, code: str, retryable: bool, category: ErrorCategory
) -> None:
    classified = classify_action_error(message)
    assert classified is not None
    assert classified.code == code
    assert classified.retryable is retryable
    assert classified.category is category
    assert classified.retryable is (classified.category is ErrorCategory.RETRYABLE)
    expected = f" [code={code} retryable={'true' if retryable else 'false'} category={category.value}]"
    assert action_error_suffix(message) == expected


@pytest.mark.parametrize("code", [code for code, _ in _NET_ERROR_DETAILS])
def test_every_net_error_has_a_category(code: str) -> None:
    category = _net_category(code)
    assert category in ErrorCategory
    assert (category is ErrorCategory.RETRYABLE) is (code in _RETRYABLE_NET_CODES)


def test_certificate_prefix_is_user_action_required() -> None:
    assert _net_category("ERR_CERT_") is ErrorCategory.USER_ACTION_REQUIRED


@pytest.mark.parametrize(
    ("status", "error_code", "expected"),
    [
        ("closed", None, None),
        ("close_failed", "cleanup_failed", ErrorCategory.CLEANUP_UNVERIFIED),
        ("close_failed", "cleanup_cancelled", ErrorCategory.CLEANUP_UNVERIFIED),
        ("close_failed", "cleanup_unverified", ErrorCategory.CLEANUP_UNVERIFIED),
        ("unexpected", None, ErrorCategory.FATAL),
    ],
)
def test_close_error_category(status: str, error_code: str | None, expected: ErrorCategory | None) -> None:
    assert close_error_category(status, error_code) is expected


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
    assert result.error == (f"RuntimeError: {message} [code=ERR_CONNECTION_REFUSED retryable=true category=retryable]")
    assert "[code=ERR_CONNECTION_REFUSED retryable=true category=retryable]" in result.output


async def test_executor_leaves_user_code_errors_exact() -> None:
    executor = CodeExecutor()
    executor.set_namespace({})

    result = await executor.execute("needs_missing")

    assert result.success is False
    assert result.error == "NameError: name 'needs_missing' is not defined"
    assert "code=" not in result.error
