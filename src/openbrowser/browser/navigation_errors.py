"""Stable, actionable messages for Chromium navigation net errors."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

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
    ("ERR_PROXY_CONNECTION_FAILED", "browser proxy refused the connection"),
    ("ERR_TUNNEL_CONNECTION_FAILED", "browser proxy could not open a tunnel"),
    ("ERR_MANDATORY_PROXY_CONFIGURATION_FAILED", "browser proxy configuration failed to load"),
    ("ERR_PROXY_AUTH_UNSUPPORTED", "browser proxy authentication is unsupported"),
    ("ERR_NO_SUPPORTED_PROXIES", "browser proxy URL was rejected"),
)

_CERT_PREFIX = "ERR_CERT_"
_NET_PATTERN = re.compile(r"net::(ERR_[A-Z0-9_]+)")

_PROXY_HINT_CODES = frozenset(
    {
        "ERR_PROXY_CONNECTION_FAILED",
        "ERR_TUNNEL_CONNECTION_FAILED",
        "ERR_MANDATORY_PROXY_CONFIGURATION_FAILED",
        "ERR_PROXY_AUTH_UNSUPPORTED",
        "ERR_NO_SUPPORTED_PROXIES",
    }
)


def redact_proxy_server(server: str) -> str:
    """Return the proxy host and port without scheme, path, or credentials.

    The CLI error sanitizer replaces URLs with a placeholder. A bare host:port
    keeps the configured proxy identifiable in that output.
    """
    text = str(server)
    try:
        parts = urlsplit(text)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return "<invalid proxy>"
    if not host:
        return text
    if port:
        return f"{host}:{port}"
    return host


_PROXY_HINT_TEMPLATES: dict[str, str] = {
    "ERR_PROXY_CONNECTION_FAILED": (
        "The configured proxy {server} refused the connection. Start it, change it, or remove it from the profile."
    ),
    "ERR_TUNNEL_CONNECTION_FAILED": (
        "The configured proxy {server} could not open a tunnel to the site. "
        "Check the proxy or remove it from the profile."
    ),
    "ERR_MANDATORY_PROXY_CONFIGURATION_FAILED": (
        "The configured proxy {server} could not be loaded. Check the proxy setting or remove it from the profile."
    ),
    "ERR_PROXY_AUTH_UNSUPPORTED": (
        "The configured proxy {server} needs authentication Chromium does not accept here. "
        "Supply proxy credentials or remove the proxy."
    ),
    "ERR_NO_SUPPORTED_PROXIES": (
        "The configured proxy {server} was rejected. "
        "Remove credentials from its URL and use the proxy username and password fields, "
        "or remove the proxy."
    ),
}


def proxy_failure_hint(code: str, proxy_server: str | None) -> str | None:
    """Return an actionable sentence for a proxy net error, or None."""
    if code not in _PROXY_HINT_CODES:
        return None
    template = _PROXY_HINT_TEMPLATES.get(code)
    if proxy_server and template is not None:
        return template.format(server=redact_proxy_server(proxy_server))
    if code == "ERR_PROXY_AUTH_UNSUPPORTED":
        return "Chromium reports a proxy authentication error. Supply proxy credentials or remove the proxy."
    return "Chromium reports a proxy error while the profile configures no proxy. Check the system proxy."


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


def navigation_failure_message(url: str, message: str, proxy_server: str | None = None) -> str | None:
    """Return the user-facing failure sentence for a net error, or None."""
    detail = navigation_error_detail(message)
    if detail is None:
        return None
    code, explanation = detail
    failure = f"Navigation failed: {explanation} for {url} ({code})"
    hint = proxy_failure_hint(code, proxy_server)
    if hint is not None:
        return f"{failure}. {hint}"
    return failure
