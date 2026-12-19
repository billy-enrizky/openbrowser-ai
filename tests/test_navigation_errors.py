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


def test_proxy_errors_name_the_configured_proxy():
    message = "net::ERR_PROXY_CONNECTION_FAILED"
    failure = navigation_failure_message("https://example.test/", message, proxy_server="http://127.0.0.1:8118")
    assert failure is not None
    assert "browser proxy refused the connection" in failure
    assert "(ERR_PROXY_CONNECTION_FAILED)" in failure
    assert "The configured proxy 127.0.0.1:8118 refused the connection." in failure
    assert "Start it, change it, or remove it from the profile." in failure


def test_proxy_error_hint_redacts_credentials():
    failure = navigation_failure_message(
        "https://example.test/",
        "net::ERR_PROXY_CONNECTION_FAILED",
        proxy_server="http://user:secret@proxy.example.test:8080",
    )
    assert failure is not None
    assert "secret" not in failure
    assert "user" not in failure
    assert "proxy.example.test:8080" in failure


def test_tunnel_error_uses_its_own_hint():
    failure = navigation_failure_message(
        "https://example.test/", "net::ERR_TUNNEL_CONNECTION_FAILED", proxy_server="http://127.0.0.1:8118"
    )
    assert failure is not None
    assert "could not open a tunnel" in failure
    assert "Check the proxy or remove it from the profile." in failure


def test_proxy_error_without_configured_proxy_points_at_system_proxy():
    failure = navigation_failure_message("https://example.test/", "net::ERR_PROXY_CONNECTION_FAILED")
    assert failure is not None
    assert "configures no proxy" in failure
    assert "Check the system proxy." in failure


def test_non_proxy_errors_do_not_mention_the_proxy():
    failure = navigation_failure_message(
        "https://example.test/", "net::ERR_NAME_NOT_RESOLVED", proxy_server="http://127.0.0.1:8118"
    )
    assert (
        failure
        == "Navigation failed: host name could not be resolved for https://example.test/ (ERR_NAME_NOT_RESOLVED)"
    )


def test_rejected_proxy_url_names_the_endpoint_and_the_fix():
    failure = navigation_failure_message(
        "https://example.test/",
        "net::ERR_NO_SUPPORTED_PROXIES",
        proxy_server="http://user:secret@127.0.0.1:9",
    )
    assert failure is not None
    assert "browser proxy URL was rejected" in failure
    assert "(ERR_NO_SUPPORTED_PROXIES)" in failure
    assert "127.0.0.1:9" in failure
    assert "use the proxy username and password fields" in failure
    assert "secret" not in failure


def test_malformed_proxy_urls_do_not_crash_or_leak():
    for server in (
        "http://user:secret@proxy.example.test:notaport",
        "http://[::1:8080",
        "http://user:secret@[::1:8080",
    ):
        failure = navigation_failure_message(
            "https://example.test/", "net::ERR_PROXY_CONNECTION_FAILED", proxy_server=server
        )
        assert failure is not None
        assert "secret" not in failure
        assert "user" not in failure
