"""Stable error codes for code-mode action failures.

The executor appends one machine-readable suffix to an exception that carries a
recognized action failure. Unrecognized exceptions, such as user-code NameError
or SyntaxError, keep their exact message and get no suffix.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import NamedTuple

from openbrowser.browser.navigation_errors import navigation_error_detail


class ErrorCategory(StrEnum):
    """Agent-facing recovery category for one failure."""

    RETRYABLE = "retryable"
    FATAL = "fatal"
    CLEANUP_UNVERIFIED = "cleanup_unverified"
    USER_ACTION_REQUIRED = "user_action_required"


class ActionErrorCode(NamedTuple):
    """A stable code, whether the same action may succeed, and its category."""

    code: str
    retryable: bool
    category: ErrorCategory


_RETRYABLE_NET_CODES = frozenset(
    {
        "ERR_TIMED_OUT",
        "ERR_CONNECTION_RESET",
        "ERR_CONNECTION_REFUSED",
        "ERR_INTERNET_DISCONNECTED",
        "ERR_EMPTY_RESPONSE",
    }
)
_USER_ACTION_NET_CODES = frozenset(
    {
        "ERR_NAME_NOT_RESOLVED",
        "ERR_ADDRESS_UNREACHABLE",
        "ERR_TOO_MANY_REDIRECTS",
        "ERR_PROXY_CONNECTION_FAILED",
        "ERR_TUNNEL_CONNECTION_FAILED",
        "ERR_MANDATORY_PROXY_CONFIGURATION_FAILED",
        "ERR_PROXY_AUTH_UNSUPPORTED",
        "ERR_NO_SUPPORTED_PROXIES",
    }
)
_CERT_PREFIX = "ERR_CERT_"
_NET_CODE = re.compile(r"\b(ERR_[A-Z0-9_]+)\b")
_CONNECTION_LOST_MARKERS = (
    "websocket connection closed",
    "cdp connection lost",
    "browser connection closed",
    "browser connection lost",
)


def _net_category(code: str) -> ErrorCategory:
    """Return the recovery category for one Chromium net error."""
    if code in _RETRYABLE_NET_CODES:
        return ErrorCategory.RETRYABLE
    if code == _CERT_PREFIX or code in _USER_ACTION_NET_CODES:
        return ErrorCategory.USER_ACTION_REQUIRED
    return ErrorCategory.FATAL


def _action_error(code: str, category: ErrorCategory) -> ActionErrorCode:
    return ActionErrorCode(code, category is ErrorCategory.RETRYABLE, category)


def close_error_category(status: str, error_code: str | None) -> ErrorCategory | None:
    """Return the category for a context close result.

    A closed result has no category. Every close failure is cleanup_unverified:
    the close may be retried, but the original action must not be replayed.
    """
    if status == "closed":
        return None
    if status == "close_failed" or error_code in {"cleanup_failed", "cleanup_unverified", "cleanup_cancelled"}:
        return ErrorCategory.CLEANUP_UNVERIFIED
    return ErrorCategory.FATAL


def classify_action_error(message: str) -> ActionErrorCode | None:
    """Classify one action failure message, or return None for user-code errors."""
    text = str(message)
    if "Navigation deadline expired" in text:
        return _action_error("navigation_timeout", ErrorCategory.RETRYABLE)
    lowered = text.lower()
    if any(marker in lowered for marker in _CONNECTION_LOST_MARKERS):
        return _action_error("cdp_connection_lost", ErrorCategory.RETRYABLE)

    detail = navigation_error_detail(text)
    if detail is not None:
        code = detail[0]
        return _action_error(code, _net_category(code))

    match = _NET_CODE.search(text)
    if match is not None:
        code = match.group(1)
        return _action_error(code, _net_category(code))

    if "browser blocked navigation" in lowered:
        return _action_error("navigation_blocked", ErrorCategory.USER_ACTION_REQUIRED)
    if "browser connection error" in lowered:
        return _action_error("browser_unavailable", ErrorCategory.RETRYABLE)
    if "no element matches css selector" in lowered or "element not found" in lowered or "no element found" in lowered:
        return _action_error("element_not_found", ErrorCategory.RETRYABLE)
    if lowered.startswith("navigation failed"):
        return _action_error("navigation_failed", ErrorCategory.FATAL)
    return None


def action_error_suffix(message: str) -> str:
    """Return the executor suffix for a recognized action failure, or an empty string."""
    classified = classify_action_error(message)
    if classified is None:
        return ""
    retryable = "true" if classified.retryable else "false"
    return f" [code={classified.code} retryable={retryable} category={classified.category.value}]"
