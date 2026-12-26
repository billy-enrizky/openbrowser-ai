"""HTTP-only batch scraping without a browser session."""

from __future__ import annotations

import asyncio
import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.mark.asyncio
async def test_scrape_http_batch_preserves_input_order_and_reports_failures(monkeypatch):
    from openbrowser.scrape import http as http_module

    async def fake_scrape_http(url: str, **_kwargs):
        if url.endswith("/bad"):
            raise RuntimeError("boom")
        return {
            "url": url,
            "title": "",
            "format": "text",
            "content_type": "text/text",
            "content": f"content for {url}",
            "stats": {"engine_used": "http"},
            "engine_used": "http",
        }

    monkeypatch.setattr(http_module, "scrape_http", fake_scrape_http)
    results = await http_module.scrape_http_batch(
        ["https://a.example/one", "https://a.example/bad", "https://a.example/three"],
        concurrency=2,
        format="text",
        engine="http",
    )

    assert [item["url"] for item in results] == [
        "https://a.example/one",
        "https://a.example/bad",
        "https://a.example/three",
    ]
    assert [item["ok"] for item in results] == [True, False, True]
    assert results[0]["content"] == "content for https://a.example/one"
    assert "boom" in results[1]["error"]
    assert results[0]["timing"]["http_ms"] >= 0


@pytest.mark.asyncio
async def test_scrape_http_batch_rejects_invalid_concurrency():
    from openbrowser.scrape.http import scrape_http_batch

    with pytest.raises(ValueError, match="positive integer"):
        await scrape_http_batch(["https://example.com"], concurrency=0)


@pytest.mark.asyncio
async def test_scrape_http_batch_rejects_browser_engine():
    from openbrowser.scrape.http import scrape_http_batch

    with pytest.raises(ValueError, match="auto"):
        await scrape_http_batch(["https://example.com"], engine="browser")


class _OwnedClientHandler(BaseHTTPRequestHandler):
    """Local fixture for the shared owned-client HTTP path."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        return

    def _send(self, status: int, body: bytes, *, content_type: str = "text/html", extra=()):
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/user-agent":
            agent = self.headers.get("user-agent") or ""
            body = f"<html><head><title>User-Agent</title></head><body><p>agent={agent}</p></body></html>"
            self._send(200, body.encode())
            return
        if self.path == "/redirect":
            self._send(302, b"", extra=[("location", "/article")])
            return
        if self.path.startswith("/cookie"):
            cookie_seen = self.headers.get("cookie")
            body = f"<html><head><title>Cookie</title></head><body><p>cookie={cookie_seen}</p></body></html>"
            self._send(
                200,
                body.encode(),
                extra=[("set-cookie", "session=abc; Path=/")],
            )
            return
        if self.path.startswith("/article"):
            body = (
                "<html><head><title>Article</title></head>"
                "<body><p>Static page one with enough text for the static probe.</p></body></html>"
            )
            self._send(200, body.encode())
            return
        if self.path == "/doc.md":
            body = "# Title\n\nSome *markdown* body.\n"
            self._send(200, body.encode(), content_type="text/markdown; charset=utf-8")
            return
        if self.path == "/thin":
            body = (
                "<html><head><title>Thin</title></head>"
                '<body><div id="app"></div><script>window.x = 1;</script></body></html>'
            )
            self._send(200, body.encode())
            return
        if self.path == "/gzip":
            body = (
                b"<html><head><title>Gzip</title></head>"
                b"<body><p>Compressed static page with enough text for the static probe.</p></body></html>"
            )
            self._send(200, gzip.compress(body), extra=[("content-encoding", "gzip")])
            return
        if self.path.startswith("/page/"):
            page = self.path.rsplit("/", 1)[-1]
            body = (
                f"<html><head><title>Page {page}</title></head>"
                f"<body><p>Static page {page} with enough text for the static probe.</p></body></html>"
            )
            self._send(200, body.encode())
            return
        self._send(404, b"missing")


@pytest.fixture()
def owned_client_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OwnedClientHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.asyncio
async def test_owned_client_result_matches_one_shot_client(owned_client_server):
    from openbrowser.scrape.http import _HttpClientOwner, scrape_http

    url = f"{owned_client_server}/article"
    one_shot = await scrape_http(
        url,
        format="markdown",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="http",
    )
    owner = _HttpClientOwner()
    try:
        owned = await scrape_http(
            url,
            format="markdown",
            selector=None,
            extract_links=False,
            timeout_ms=5000,
            engine="http",
            client=owner.get(5.0),
        )
    finally:
        await owner.close()

    assert one_shot is not None
    assert owned is not None
    assert owned == one_shot


@pytest.mark.asyncio
async def test_markdown_response_passes_through_the_http_engine(owned_client_server):
    from openbrowser.scrape.http import scrape_http

    result = await scrape_http(
        f"{owned_client_server}/doc.md",
        format="markdown",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="http",
    )

    assert result is not None
    assert result["content"] == "# Title\n\nSome *markdown* body.\n"
    assert result["content_type"] == "text/markdown"
    assert result["engine_used"] == "http"
    assert result["stats"]["raw_text"] is True
    assert result["stats"]["text_chars"] == len(result["content"])


@pytest.mark.asyncio
async def test_auto_engine_keeps_short_markdown_on_http(owned_client_server):
    from openbrowser.scrape.http import scrape_http

    result = await scrape_http(
        f"{owned_client_server}/doc.md",
        format="markdown",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="auto",
    )

    assert result is not None
    assert result["content"].startswith("# Title")
    assert result["engine_used"] == "http"


@pytest.mark.asyncio
async def test_markdown_falls_back_for_dom_only_formats(owned_client_server):
    from openbrowser.scrape.http import scrape_http

    result = await scrape_http(
        f"{owned_client_server}/doc.md",
        format="html",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="auto",
    )

    assert result is None


@pytest.mark.asyncio
async def test_owned_client_survives_concurrent_requests(owned_client_server):
    from openbrowser.scrape.http import scrape_http_batch

    urls = [f"{owned_client_server}/page/{index}" for index in range(25)]
    results = await scrape_http_batch(
        urls,
        concurrency=5,
        format="text",
        engine="http",
        timeout_ms=5000,
    )

    assert [item["url"] for item in results] == urls
    assert all(item["ok"] for item in results), [item["error"] for item in results if not item["ok"]]
    assert [item["content"].strip() for item in results] == [
        f"Static page {index} with enough text for the static probe." for index in range(25)
    ]


@pytest.mark.asyncio
async def test_owned_client_follows_redirects(owned_client_server):
    from openbrowser.scrape.http import _HttpClientOwner, scrape_http

    owner = _HttpClientOwner()
    try:
        result = await scrape_http(
            f"{owned_client_server}/redirect",
            format="text",
            selector=None,
            extract_links=False,
            timeout_ms=5000,
            engine="http",
            client=owner.get(5.0),
        )
    finally:
        await owner.close()

    assert result is not None
    assert result["url"].endswith("/article")
    assert "Static page" in result["content"]


@pytest.mark.asyncio
async def test_owned_client_does_not_send_or_store_cookies(owned_client_server):
    from openbrowser.scrape.http import _HttpClientOwner, scrape_http

    owner = _HttpClientOwner()
    try:
        client = owner.get(5.0)
        contents = []
        for _ in range(3):
            result = await scrape_http(
                f"{owned_client_server}/cookie",
                format="text",
                selector=None,
                extract_links=False,
                timeout_ms=5000,
                engine="http",
                client=client,
            )
            assert result is not None
            contents.append(result["content"])
    finally:
        await owner.close()

    assert contents == ["cookie=None", "cookie=None", "cookie=None"]


@pytest.mark.asyncio
async def test_owned_client_closes_once_and_reopens_after_close():
    from openbrowser.scrape.http import _HttpClientOwner

    owner = _HttpClientOwner()
    first = owner.get(1.0)
    assert first.is_closed is False
    await owner.close()
    assert first.is_closed is True

    await owner.close()
    assert first.is_closed is True

    second = owner.get(1.0)
    assert second is not first
    assert second.is_closed is False
    await owner.close()
    assert second.is_closed is True


class _BoilerplateHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        return

    def do_GET(self):
        body = (
            b"<html><head><title>Boiler</title></head><body>"
            b"<nav>NAV LINK</nav><header>HEADER</header>"
            b"<article><h1>Article Title</h1><p>Article body text.</p>"
            b"<div class='ad'>BUY NOW</div></article>"
            b"<aside>ASIDE</aside><footer>FOOTER</footer>"
            b"</body></html>"
        )
        self.send_response(200)
        self.send_header("content-type", "text/html")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def boilerplate_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BoilerplateHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.asyncio
async def test_only_main_content_removes_page_boilerplate(boilerplate_server):
    from openbrowser.scrape.http import scrape_http

    plain = await scrape_http(
        f"{boilerplate_server}/",
        format="text",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="http",
    )
    filtered = await scrape_http(
        f"{boilerplate_server}/",
        format="text",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="http",
        only_main_content=True,
    )

    assert plain is not None and filtered is not None
    for marker in ("NAV LINK", "HEADER", "ASIDE", "FOOTER", "BUY NOW"):
        assert marker in plain["content"]
        assert marker not in filtered["content"]
    assert "Article body text." in filtered["content"]
    assert filtered["stats"]["content_filter"]["removed"] >= 4
    assert "content_filter" not in plain["stats"]


@pytest.mark.asyncio
async def test_include_and_exclude_tags_control_the_root(boilerplate_server):
    from openbrowser.scrape.http import scrape_http

    included = await scrape_http(
        f"{boilerplate_server}/",
        format="text",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="http",
        include_tags=["article"],
    )
    excluded = await scrape_http(
        f"{boilerplate_server}/",
        format="text",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="http",
        exclude_tags=[".ad"],
    )

    assert included is not None and excluded is not None
    assert included["content"].startswith("Article Title")
    assert "NAV LINK" not in included["content"]
    assert "BUY NOW" not in excluded["content"]
    assert "Article body text." in excluded["content"]


def _sync_kwargs(url: str, fmt: str, *, engine: str = "http", max_chars: int | None = None):
    return {
        "url_list": [url],
        "batch_mode": False,
        "output_format": fmt,
        "selector": None,
        "extract_links": False,
        "timeout_ms": 5000,
        "max_chars": max_chars,
        "concurrency": 4,
        "engine": engine,
    }


@pytest.mark.parametrize("fmt", ["markdown", "text", "html", "links", "json"])
def test_sync_scrape_matches_async_for_formats(owned_client_server, monkeypatch, fmt):
    from openbrowser.scrape import http as http_module

    url = f"{owned_client_server}/article"
    async_result = asyncio.run(
        http_module.scrape_http(
            url,
            format=fmt,
            selector=None,
            extract_links=False,
            timeout_ms=5000,
            engine="http",
        )
    )
    sync_result = http_module.run_http_scrape_sync(**_sync_kwargs(url, fmt))
    assert sync_result == async_result


def test_sync_scrape_redirect_and_cookie_match_async(owned_client_server, monkeypatch):
    from openbrowser.scrape import http as http_module

    redirect_url = f"{owned_client_server}/redirect"
    sync_redirect = http_module.run_http_scrape_sync(**_sync_kwargs(redirect_url, "markdown"))
    async_redirect = asyncio.run(
        http_module.scrape_http(
            redirect_url,
            format="markdown",
            selector=None,
            extract_links=False,
            timeout_ms=5000,
            engine="http",
        )
    )
    assert sync_redirect == async_redirect
    assert sync_redirect is not None
    assert sync_redirect["url"].endswith("/article")

    cookie_url = f"{owned_client_server}/cookie"
    sync_cookie = http_module.run_http_scrape_sync(**_sync_kwargs(cookie_url, "markdown"))
    async_cookie = asyncio.run(
        http_module.scrape_http(
            cookie_url,
            format="markdown",
            selector=None,
            extract_links=False,
            timeout_ms=5000,
            engine="http",
        )
    )
    assert sync_cookie == async_cookie
    assert sync_cookie is not None
    assert "cookie=None" in sync_cookie["content"]


def test_sync_scrape_404_matches_async(owned_client_server, monkeypatch):
    from openbrowser.scrape import http as http_module

    url = f"{owned_client_server}/missing"
    with pytest.raises(RuntimeError, match="HTTP scrape failed") as sync_error:
        http_module.run_http_scrape_sync(**_sync_kwargs(url, "markdown"))
    monkeypatch.setattr(http_module, "_sync_scrape_http", lambda *args, **kwargs: http_module._SYNC_FALLBACK)
    with pytest.raises(RuntimeError, match="HTTP scrape failed") as async_error:
        http_module.run_http_scrape_sync(**_sync_kwargs(url, "markdown"))
    assert str(sync_error.value) == str(async_error.value)


def test_http_status_error_is_surfaced_with_status_code(owned_client_server, monkeypatch):
    from openbrowser.scrape import http as http_module

    url = f"{owned_client_server}/missing"
    with pytest.raises(http_module.HttpScrapeStatusError) as sync_error:
        http_module.run_http_scrape_sync(**_sync_kwargs(url, "markdown"))
    assert isinstance(sync_error.value, RuntimeError)
    assert sync_error.value.status_code == 404
    assert str(sync_error.value) == f"HTTP scrape failed for {url} (HTTP 404)"
    monkeypatch.setattr(http_module, "_sync_scrape_http", lambda *args, **kwargs: http_module._SYNC_FALLBACK)
    with pytest.raises(http_module.HttpScrapeStatusError) as async_error:
        http_module.run_http_scrape_sync(**_sync_kwargs(url, "markdown"))
    assert str(async_error.value) == str(sync_error.value)

    batch = asyncio.run(
        http_module.scrape_http_batch(
            [url, f"{owned_client_server}/article"],
            concurrency=2,
            format="markdown",
            engine="http",
            timeout_ms=5000,
        )
    )
    assert batch[0]["ok"] is False
    assert "HTTP 404" in batch[0]["error"]
    assert batch[1]["ok"] is True

    automatic = asyncio.run(
        http_module.scrape_http(
            url,
            format="markdown",
            selector=None,
            extract_links=False,
            timeout_ms=5000,
            engine="auto",
        )
    )
    assert automatic is None


def test_sync_scrape_auto_thin_returns_none(owned_client_server, monkeypatch):
    from openbrowser.scrape import http as http_module

    url = f"{owned_client_server}/thin"
    assert http_module.run_http_scrape_sync(**_sync_kwargs(url, "markdown", engine="auto")) is None
    assert (
        asyncio.run(
            http_module.scrape_http(
                url,
                format="markdown",
                selector=None,
                extract_links=False,
                timeout_ms=5000,
                engine="auto",
            )
        )
        is None
    )


def test_sync_scrape_gzip_matches_async(owned_client_server, monkeypatch):
    from openbrowser.scrape import http as http_module

    url = f"{owned_client_server}/gzip"
    sync_result = http_module.run_http_scrape_sync(**_sync_kwargs(url, "markdown"))
    async_result = asyncio.run(
        http_module.scrape_http(
            url,
            format="markdown",
            selector=None,
            extract_links=False,
            timeout_ms=5000,
            engine="http",
        )
    )
    assert sync_result == async_result


def test_http_user_agent_is_descriptive_and_safe():
    from openbrowser.scrape import http as http_module

    user_agent = http_module._HTTP_USER_AGENT
    assert user_agent == "OpenBrowser (+https://openbrowser.me)"
    assert "\r" not in user_agent and "\n" not in user_agent
    assert "python-httpx" not in user_agent
    assert "Mozilla/" not in user_agent


@pytest.mark.asyncio
async def test_http_clients_and_sync_fetch_send_the_same_user_agent(owned_client_server):
    from openbrowser.scrape import http as http_module

    expected = f"agent={http_module._HTTP_USER_AGENT}"
    url = f"{owned_client_server}/user-agent"

    one_shot = await http_module.scrape_http(
        url,
        format="text",
        selector=None,
        extract_links=False,
        timeout_ms=5000,
        engine="http",
    )
    assert one_shot is not None
    assert expected in one_shot["content"]

    owner = http_module._HttpClientOwner()
    try:
        owned = await http_module.scrape_http(
            url,
            format="text",
            selector=None,
            extract_links=False,
            timeout_ms=5000,
            engine="http",
            client=owner.get(5.0),
        )
    finally:
        await owner.close()
    assert owned is not None
    assert expected in owned["content"]

    sync_result = http_module.run_http_scrape_sync(**_sync_kwargs(url, "text"))
    assert expected in sync_result["content"]


def test_unsupported_sync_fetch_falls_back_to_async(owned_client_server, monkeypatch):
    from unittest.mock import AsyncMock

    from openbrowser.scrape import http as http_module

    expected = {
        "url": f"{owned_client_server}/article",
        "title": "Async",
        "format": "markdown",
        "content_type": "text/markdown",
        "content": "async",
        "stats": {},
    }
    fake = AsyncMock(return_value=expected)
    monkeypatch.setattr(http_module, "scrape_http", fake)
    monkeypatch.setattr(http_module, "_sync_scrape_http", lambda *args, **kwargs: http_module._SYNC_FALLBACK)
    result = http_module.run_http_scrape_sync(**_sync_kwargs(f"{owned_client_server}/article", "markdown"))
    assert result == expected
    fake.assert_awaited_once()


def test_sync_fetch_falls_back_for_a_non_ascii_url():
    from openbrowser.scrape import http as http_module

    assert http_module._sync_fetch("http://127.0.0.1:9/caf\u00e9?q=na\u00efve", 1.0) is http_module._SYNC_FALLBACK
