"""Stable error codes for code-mode action failures.

The executor appends one machine-readable suffix to an exception that carries a
recognized action failure. Unrecognized exceptions, such as user-code NameError
or SyntaxError, keep their exact message and get no suffix.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from openbrowser.browser.navigation_errors import navigation_error_detail


class ActionErrorCode(NamedTuple):
    """A stable code and whether the same action may succeed on retry."""

    code: str
    retryable: bool


_RETRYABLE_NET_CODES = frozenset(
    {
        "ERR_TIMED_OUT",
        "ERR_CONNECTION_RESET",
        "ERR_CONNECTION_REFUSED",
        "ERR_INTERNET_DISCONNECTED",
        "ERR_EMPTY_RESPONSE",
    }
)
_NET_CODE = re.compile(r"\b(ERR_[A-Z0-9_]+)\b")
_CONNECTION_LOST_MARKERS = (
    "websocket connection closed",
    "cdp connection lost",
    "browser connection closed",
    "browser connection lost",
)


def classify_action_error(message: str) -> ActionErrorCode | None:
    """Classify one action failure message, or return None for user-code errors."""
    text = str(message)
    if "Navigation deadline expired" in text:
        return ActionErrorCode("navigation_timeout", True)
    lowered = text.lower()
    if any(marker in lowered for marker in _CONNECTION_LOST_MARKERS):
        return ActionErrorCode("cdp_connection_lost", True)

    detail = navigation_error_detail(text)
    if detail is not None:
        code = detail[0]
        return ActionErrorCode(code, code in _RETRYABLE_NET_CODES)

    match = _NET_CODE.search(text)
    if match is not None:
        return ActionErrorCode(match.group(1), False)

    if "browser blocked navigation" in lowered:
        return ActionErrorCode("navigation_blocked", False)
    if "browser connection error" in lowered:
        return ActionErrorCode("browser_unavailable", True)
    if "no element matches css selector" in lowered or "element not found" in lowered or "no element found" in lowered:
        return ActionErrorCode("element_not_found", True)
    if lowered.startswith("navigation failed"):
        return ActionErrorCode("navigation_failed", False)
    return None


def action_error_suffix(message: str) -> str:
    """Return the executor suffix for a recognized action failure, or an empty string."""
    classified = classify_action_error(message)
    if classified is None:
        return ""
    retryable = "true" if classified.retryable else "false"
    return f" [code={classified.code} retryable={retryable}]"
