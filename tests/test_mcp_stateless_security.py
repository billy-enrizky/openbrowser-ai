"""SSRF guards for the stateless MCP scrape tool."""

from __future__ import annotations

import asyncio
import socket
from typing import ClassVar

import pytest

from openbrowser.mcp import stateless
from openbrowser.scrape.http import _get_with_validated_redirects


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/",
    ],
)
def test_validate_public_http_url_rejects_private_targets(url):
    with pytest.raises(ValueError):
        stateless.validate_public_http_url(url)


def test_validate_public_http_url_allows_public_address(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )
    stateless.validate_public_http_url("https://example.com/")


def test_validate_public_http_url_private_opt_in(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_ALLOW_PRIVATE_SCRAPE", "true")
    stateless.validate_public_http_url("http://127.0.0.1/")


def test_redirect_to_private_address_is_rejected(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_ALLOW_PRIVATE_SCRAPE", raising=False)
    real_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, port):
        if host == "example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        return real_getaddrinfo(host, port)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    class RedirectResponse:
        is_redirect = True
        headers: ClassVar[dict[str, str]] = {"location": "http://127.0.0.1/secret"}

    class FakeClient:
        async def get(self, url, **kwargs):
            return RedirectResponse()

    with pytest.raises(ValueError):
        asyncio.run(
            _get_with_validated_redirects(
                FakeClient(),
                "https://example.com/start",
                request_timeout=1.0,
                url_validator=stateless.validate_public_http_url,
            )
        )
