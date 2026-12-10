"""Stable, actionable messages for Chromium navigation net errors."""

from __future__ import annotations

import re

_NET_ERROR_DETAILS: tuple[tuple[str, str], ...] = (
    ("ERR_CONTENT_DECODING_FAILED", "site returned a body that could not be decoded"),
    ("ERR_INVALID_CHUNKED_ENCODING", "site returned a malformed chunked response"),
    ("ERR_CONTENT_LENGTH_MISMATCH", "site returned a body shorter than its declared length"),
    ("ERR_INVALID_HTTP_RESPONSE", "site returned a malformed HTTP response"),
    ("ERR_HTTP2_PROTOCOL_ERROR", "site returned a malformed HTTP/2 response"),
    ("ERR_EMPTY_RESPONSE", "server returned an empty response"),
    ("ERR_NAME_NOT_RESOLVED", "host name could not be resolved"),
    ("ERR_INTERNET_DISCONNECTED", "browser has no internet connection"),
    ("ERR_CONNECTION_REFUSED", "server refused the connection"),
    ("ERR_CONNECTION_RESET", "server reset the connection"),
    ("ERR_CONNECTION_CLOSED", "server closed the connection"),
    ("ERR_ADDRESS_UNREACHABLE", "server address is unreachable"),
    ("ERR_TIMED_OUT", "server did not respond in time"),
    ("ERR_TOO_MANY_REDIRECTS", "site redirected too many times"),
    ("ERR_SSL_PROTOCOL_ERROR", "TLS handshake failed"),
)

_CERT_PREFIX = "ERR_CERT_"
_NET_PATTERN = re.compile(r"net::(ERR_[A-Z0-9_]+)")


def navigation_error_detail(message: str) -> tuple[str, str] | None:
    """Return a stable code and plain detail for a Chromium net error.

    Returns None when the message carries no recognizable network error.
    """
    text = str(message)
    if _CERT_PREFIX in text:
        return _CERT_PREFIX, "TLS certificate was rejected"
    for code, detail in _NET_ERROR_DETAILS:
        if code in text:
            return code, detail
    match = _NET_PATTERN.search(text)
    if match:
        return match.group(1), "network request failed"
    return None


def navigation_failure_message(url: str, message: str) -> str | None:
    """Return the user-facing failure sentence for a net error, or None."""
    detail = navigation_error_detail(message)
    if detail is None:
        return None
    code, explanation = detail
    return f"Navigation failed: {explanation} for {url} ({code})"
