"""Stable net-error messages for the agent navigation surfaces."""

import pytest

from openbrowser.browser.navigation_errors import navigation_error_detail, navigation_failure_message


@pytest.mark.parametrize(
    "message,code,text",
    [
        ("net::ERR_NAME_NOT_RESOLVED", "ERR_NAME_NOT_RESOLVED", "host name could not be resolved"),
        ("net::ERR_CONNECTION_REFUSED", "ERR_CONNECTION_REFUSED", "server refused the connection"),
        ("net::ERR_CONNECTION_RESET", "ERR_CONNECTION_RESET", "server reset the connection"),
        ("net::ERR_TIMED_OUT", "ERR_TIMED_OUT", "server did not respond in time"),
        ("net::ERR_INTERNET_DISCONNECTED", "ERR_INTERNET_DISCONNECTED", "no internet connection"),
        ("net::ERR_EMPTY_RESPONSE", "ERR_EMPTY_RESPONSE", "empty response"),
        (
            "net::ERR_CONTENT_DECODING_FAILED",
            "ERR_CONTENT_DECODING_FAILED",
            "body that could not be decoded",
        ),
        (
            "net::ERR_INVALID_CHUNKED_ENCODING",
            "ERR_INVALID_CHUNKED_ENCODING",
            "malformed chunked response",
        ),
        (
            "net::ERR_CONTENT_LENGTH_MISMATCH",
            "ERR_CONTENT_LENGTH_MISMATCH",
            "shorter than its declared length",
        ),
        ("net::ERR_INVALID_HTTP_RESPONSE", "ERR_INVALID_HTTP_RESPONSE", "malformed HTTP response"),
        ("net::ERR_HTTP2_PROTOCOL_ERROR", "ERR_HTTP2_PROTOCOL_ERROR", "malformed HTTP/2 response"),
        ("net::ERR_TOO_MANY_REDIRECTS", "ERR_TOO_MANY_REDIRECTS", "redirected too many times"),
        ("net::ERR_SSL_PROTOCOL_ERROR", "ERR_SSL_PROTOCOL_ERROR", "TLS handshake failed"),
        ("net::ERR_CERT_AUTHORITY_INVALID", "ERR_CERT_", "TLS certificate was rejected"),
        ("net::ERR_SOMETHING_NEW", "ERR_SOMETHING_NEW", "network request failed"),
    ],
)
def test_known_net_errors_have_actionable_messages(message, code, text):
    detail = navigation_error_detail(message)
    assert detail is not None
    assert detail[0] == code
    assert text in detail[1]
    assert navigation_failure_message("https://example.test/", message) == (
        f"Navigation failed: {detail[1]} for https://example.test/ ({code})"
    )


def test_non_network_errors_return_none():
    assert navigation_error_detail("Navigation deadline expired") is None
    assert navigation_failure_message("https://example.test/", "Navigation failed: boom") is None
