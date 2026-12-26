"""HTTP scraping primitives that do not require a browser session.

The browser path keeps the enhanced DOM and markdownify pipeline. Static
scraping uses the same Lexbor parser as the namespace HTTP path, but these
functions own their client and can run without importing the browser stack.
"""

from __future__ import annotations

import threading
import time
from http.cookiejar import CookieJar
from typing import Any

_HTTP_USER_AGENT = "OpenBrowser (+https://openbrowser.me)"


class HttpScrapeStatusError(RuntimeError):
    """An explicit HTTP scrape received an HTTP error status."""

    def __init__(self, url: str, status_code: int) -> None:
        self.url = url
        self.status_code = status_code
        super().__init__(f"HTTP scrape failed for {url} (HTTP {status_code})")


class _NoCookieJar(CookieJar):
    """A cookie jar that neither sends nor stores cookies."""

    def extract_cookies(self, response: Any, request: Any) -> None:
        return None

    def add_cookie_header(self, request: Any) -> None:
        return None


class _OwnedSyncClient:
    """Awaitable facade over one shared synchronous ``httpx.Client``.

    The async transport costs about 0.37 ms more per request than the sync
    transport on small static scrapes, because every request builds an anyio
    stream. Requests run in a worker thread so callers still await normally,
    and one client is reused for the life of the owner.
    """

    __slots__ = ("_client",)

    def __init__(self, client: Any) -> None:
        self._client = client

    @property
    def is_closed(self) -> bool:
        """Report whether the underlying client is closed."""
        return bool(self._client.is_closed)

    async def get(self, url: str, **kwargs: Any) -> Any:
        """Fetch ``url`` on the worker thread and return the response."""
        import asyncio

        return await asyncio.to_thread(self._client.get, url, **kwargs)

    async def aclose(self) -> None:
        """Close the underlying client without blocking the event loop."""
        import asyncio

        await asyncio.to_thread(self._client.close)


class _HttpClientOwner:
    """Own one reusable HTTP client for a namespace or a scrape batch."""

    def __init__(self) -> None:
        self._client: _OwnedSyncClient | None = None
        self._lock = threading.Lock()

    def get(self, timeout: float) -> _OwnedSyncClient:
        """Return the owned client, creating it on first use."""
        import httpx

        client = self._client
        if client is not None and not client.is_closed:
            return client
        with self._lock:
            client = self._client
            if client is None or client.is_closed:
                client = _OwnedSyncClient(
                    httpx.Client(
                        follow_redirects=True,
                        timeout=timeout,
                        cookies=_NoCookieJar(),
                        headers={"User-Agent": _HTTP_USER_AGENT},
                    )
                )
                self._client = client
            return client

    async def close(self) -> None:
        """Close the owned client once."""
        with self._lock:
            client = self._client
            self._client = None
        if client is not None and not client.is_closed:
            await client.aclose()


def _new_http_client(timeout: float, *, follow_redirects: bool = True):
    """Create a one-shot client that cannot read or write host cookies."""
    import httpx

    return httpx.AsyncClient(
        follow_redirects=follow_redirects,
        timeout=timeout,
        cookies=_NoCookieJar(),
        headers={"User-Agent": _HTTP_USER_AGENT},
    )


async def _get_with_validated_redirects(
    client: Any,
    url: str,
    *,
    request_timeout: float,
    url_validator: Any | None,
) -> Any:
    """Fetch a URL, validating each redirect target when a validator is set."""
    if url_validator is None:
        return await client.get(url, timeout=request_timeout)
    from urllib.parse import urljoin

    current = url
    for _ in range(6):
        url_validator(current)
        response = await client.get(current, timeout=request_timeout)
        if not getattr(response, "is_redirect", False):
            return response
        location = response.headers.get("location")
        if not location:
            return response
        current = urljoin(current, location)
    raise ValueError("Too many redirects while scraping")


def _http_result_from_response(
    response: Any,
    *,
    format: str,
    selector: str | None,
    engine: str,
    only_main_content: bool = False,
    include_tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
) -> dict[str, Any] | None:
    """Convert an HTTP response into a scrape result, or None to use the browser."""
    from openbrowser.dom.fast_html import apply_content_filters, parse_document

    if response.status_code >= 400:
        if engine == "http":
            raise HttpScrapeStatusError(str(response.url), response.status_code)
        return None

    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if "json" in content_type:
        try:
            payload = response.json()
        except Exception:
            return None
        return {
            "url": str(response.url),
            "title": "",
            "format": format,
            "content_type": "application/json",
            "content": payload,
            "stats": {"engine_used": "http", "status_code": response.status_code},
            "engine_used": "http",
            "status_code": response.status_code,
        }

    if content_type in ("text/markdown", "text/x-markdown"):
        # RFC 7763 text/markdown is already in the requested shape. Parsing it
        # as HTML would rewrite the markup, so pass the body through unchanged.
        # Selectors and DOM filters cannot apply to raw markdown; fall back.
        if format not in {"markdown", "text"} or selector or only_main_content or include_tags or exclude_tags:
            return None
        raw_markdown = response.text
        return {
            "url": str(response.url),
            "title": "",
            "format": format,
            "content_type": content_type,
            "content": raw_markdown,
            "stats": {
                "engine_used": "http",
                "status_code": response.status_code,
                "text_chars": len(raw_markdown),
                "raw_text": True,
            },
            "engine_used": "http",
            "status_code": response.status_code,
        }

    if "html" not in content_type and content_type not in ("", "text/plain"):
        return None

    html = response.text
    document = parse_document(html)
    if engine == "auto":
        # Use HTTP only when the server-rendered text is substantial. Thin
        # shells usually need JavaScript, so fall back to the browser.
        text_probe, empty_application_root = document.probe_static()
        if len(text_probe) < 40 or empty_application_root:
            return None

    title = document.title()
    filter_stats: dict[str, Any] = {}
    if only_main_content or include_tags or exclude_tags:
        filter_stats = apply_content_filters(
            document,
            only_main_content=only_main_content,
            include_tags=include_tags,
            exclude_tags=exclude_tags,
        )
        if selector is None and filter_stats.get("include_root"):
            selector = str(filter_stats["include_root"])
    content = document.extract(format, selector)

    return {
        "url": str(response.url),
        "title": title,
        "format": format,
        "content_type": "application/json" if format in {"links", "json"} else f"text/{format}",
        "content": content,
        "stats": {
            "engine_used": "http",
            "status_code": response.status_code,
            "html_chars": len(html),
            **({"content_filter": filter_stats} if filter_stats else {}),
        },
        "engine_used": "http",
        "status_code": response.status_code,
    }


async def scrape_http(
    url: str,
    *,
    format: str,
    selector: str | None,
    extract_links: bool,
    timeout_ms: int | None,
    engine: str,
    client: Any | None = None,
    only_main_content: bool = False,
    include_tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
    url_validator: Any | None = None,
) -> dict[str, Any] | None:
    """Fetch and parse a URL without a browser.

    Returns None when engine=auto finds page JavaScript and the browser path
    should handle the page. Pass a client only when the caller owns its
    lifecycle and will close it.
    """
    timeout = (timeout_ms / 1000) if timeout_ms else 30.0
    if client is None:
        async with _new_http_client(timeout, follow_redirects=url_validator is None) as owned_client:
            response = await _get_with_validated_redirects(
                owned_client, url, request_timeout=timeout, url_validator=url_validator
            )
            return _http_result_from_response(
                response,
                format=format,
                selector=selector,
                engine=engine,
                only_main_content=only_main_content,
                include_tags=include_tags,
                exclude_tags=exclude_tags,
            )
    response = await _get_with_validated_redirects(client, url, request_timeout=timeout, url_validator=url_validator)
    return _http_result_from_response(
        response,
        format=format,
        selector=selector,
        engine=engine,
        only_main_content=only_main_content,
        include_tags=include_tags,
        exclude_tags=exclude_tags,
    )


class _SyncFallback:
    __slots__ = ()


_SYNC_FALLBACK = _SyncFallback()


class _SyncResponse:
    """The subset of an HTTP response used by the HTTP scrape result builder."""

    __slots__ = ("headers", "is_redirect", "status_code", "text", "url")

    def __init__(self, *, url: str, status_code: int, headers: Any, text: str) -> None:
        self.url = url
        self.status_code = status_code
        self.headers = headers
        self.text = text
        self.is_redirect = 300 <= status_code < 400 and bool(headers.get("location"))

    def json(self) -> Any:
        import json

        return json.loads(self.text)


def _sync_fetch(url: str, timeout: float) -> _SyncResponse | _SyncFallback:
    """Fetch a URL with stdlib urllib, or return the async fallback sentinel."""
    import gzip
    import zlib
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    request = Request(
        url,
        headers={
            "User-Agent": _HTTP_USER_AGENT,
            "Accept": "*/*",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "close",
        },
    )
    try:
        response = urlopen(request, timeout=timeout)
    except HTTPError as error:
        response = error
    except (URLError, TimeoutError, OSError, UnicodeError):
        return _SYNC_FALLBACK
    try:
        body = response.read()
        encoding = (response.headers.get("content-encoding") or "").strip().lower()
        if encoding in ("gzip", "x-gzip"):
            body = gzip.decompress(body)
        elif encoding == "deflate":
            body = zlib.decompress(body)
        elif encoding and encoding != "identity":
            return _SYNC_FALLBACK
        charset = response.headers.get_content_charset() or "utf-8"
        status_code = int(getattr(response, "status", getattr(response, "code", 0)))
        return _SyncResponse(
            url=str(response.geturl()),
            status_code=status_code,
            headers=response.headers,
            text=body.decode(charset, errors="replace"),
        )
    except Exception:
        return _SYNC_FALLBACK
    finally:
        response.close()


def _sync_scrape_http(
    url: str,
    *,
    format: str,
    selector: str | None,
    timeout_ms: int | None,
    engine: str,
    only_main_content: bool,
    include_tags: list[str] | None,
    exclude_tags: list[str] | None,
) -> dict[str, Any] | _SyncFallback | None:
    """Fetch and parse one URL without httpx or asyncio, or request fallback."""
    timeout = (timeout_ms / 1000) if timeout_ms else 30.0
    response = _sync_fetch(url, timeout)
    if response is _SYNC_FALLBACK:
        return _SYNC_FALLBACK
    return _http_result_from_response(
        response,
        format=format,
        selector=selector,
        engine=engine,
        only_main_content=only_main_content,
        include_tags=include_tags,
        exclude_tags=exclude_tags,
    )


def _truncate_scrape_result(result: dict[str, Any], max_chars: int | None) -> dict[str, Any]:
    """Apply the optional output cap to a scrape result."""
    if max_chars is not None:
        content = result.get("content")
        if isinstance(content, str) and len(content) > max_chars:
            result["content"] = content[:max_chars]
            result["truncated"] = True
            result["total_chars"] = len(content)
    return result


async def scrape_http_batch(
    urls: list[str],
    *,
    concurrency: int = 4,
    format: str = "markdown",
    selector: str | None = None,
    extract_links: bool = False,
    timeout_ms: int | None = None,
    max_chars: int | None = None,
    engine: str = "http",
    only_main_content: bool = False,
    include_tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Scrape URLs over HTTP concurrently without starting a browser.

    When ``engine`` is ``http``, a URL that cannot be fetched or parsed is
    reported as a failed batch item. When it is ``auto``, a page that looks
    like a JavaScript shell is also reported as a failed item because this
    function has no browser fallback. Use ``scrape_pages()`` when a fallback is
    required.
    """
    import asyncio

    allowed_formats = {"markdown", "text", "html", "links", "json"}
    if format not in allowed_formats:
        raise ValueError(f"format must be one of {sorted(allowed_formats)}, got {format!r}")
    if engine not in {"auto", "http"}:
        raise ValueError(f"engine must be one of ['auto', 'http'], got {engine!r}")
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if isinstance(urls, str):
        url_list = [urls]
    else:
        try:
            url_list = list(urls)
        except TypeError as error:
            raise ValueError("urls must be a sequence of URL strings") from error
    url_list = [str(url).strip() for url in url_list]
    if not url_list:
        return []

    owner = _HttpClientOwner()
    semaphore = asyncio.Semaphore(concurrency)
    started_at = [time.perf_counter() for _ in url_list]

    async def _fetch(url: str) -> tuple[dict[str, Any] | None, str | None, float]:
        async with semaphore:
            http_started = time.perf_counter()
            try:
                result = await scrape_http(
                    url,
                    format=format,
                    selector=selector,
                    extract_links=extract_links,
                    timeout_ms=timeout_ms,
                    engine=engine,
                    client=owner.get((timeout_ms / 1000) if timeout_ms else 30.0),
                    only_main_content=only_main_content,
                    include_tags=include_tags,
                    exclude_tags=exclude_tags,
                )
                return result, None, (time.perf_counter() - http_started) * 1000.0
            except Exception as exc:
                return None, f"{type(exc).__name__}: {exc}", (time.perf_counter() - http_started) * 1000.0

    try:
        attempts = await asyncio.gather(*(_fetch(url) for url in url_list))
    finally:
        await owner.close()

    results: list[dict[str, Any]] = []
    for index, url in enumerate(url_list):
        result, error, http_ms = attempts[index]
        if result is not None:
            _truncate_scrape_result(result, max_chars)
            item = dict(result)
            final_url = item.pop("url", None)
            item["url"] = url
            if final_url and final_url != url:
                item["final_url"] = final_url
            item["ok"] = True
            item["engine_used"] = str(result.get("engine_used") or "http")
            item["error"] = None
        else:
            item = {
                "url": url,
                "ok": False,
                "engine_used": "http",
                "content": None,
                "error": error or f"HTTP scrape failed for {url}",
            }
        elapsed_ms = (time.perf_counter() - started_at[index]) * 1000.0
        duration_ms = http_ms if result is not None else elapsed_ms
        item["duration_ms"] = round(duration_ms, 3)
        item["timing"] = {"total_ms": item["duration_ms"], "http_ms": round(http_ms, 3)}
        results.append(item)
    return results


def run_http_scrape_sync(
    url_list: list[str],
    *,
    batch_mode: bool,
    output_format: str,
    selector: str | None,
    extract_links: bool,
    timeout_ms: int | None,
    max_chars: int | None,
    concurrency: int,
    engine: str = "http",
    only_main_content: bool = False,
    include_tags: list[str] | None = None,
    exclude_tags: list[str] | None = None,
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Run a single or batch HTTP scrape through one event loop.

    With ``engine="auto"`` a single URL returns ``None`` when the page needs a
    browser, so the caller can fall back before paying for the browser stack.
    """
    if engine not in ("http", "auto"):
        raise ValueError(f"engine must be 'http' or 'auto', got {engine!r}")
    if batch_mode:
        if engine != "http":
            raise ValueError("batch scraping over HTTP requires engine='http'")
        import asyncio

        return asyncio.run(
            scrape_http_batch(
                url_list,
                concurrency=concurrency,
                format=output_format,
                selector=selector,
                extract_links=extract_links,
                timeout_ms=timeout_ms,
                max_chars=max_chars,
                engine="http",
                only_main_content=only_main_content,
                include_tags=include_tags,
                exclude_tags=exclude_tags,
            )
        )
    # The stdlib sync fetch is the default for single explicit HTTP scrapes.
    # A fetch feature the stdlib path does not support falls through to the
    # async httpx path with the same result contract.
    sync_result = _sync_scrape_http(
        url_list[0],
        format=output_format,
        selector=selector,
        timeout_ms=timeout_ms,
        engine=engine,
        only_main_content=only_main_content,
        include_tags=include_tags,
        exclude_tags=exclude_tags,
    )
    if not isinstance(sync_result, _SyncFallback):
        if sync_result is None:
            if engine == "auto":
                return None
            raise RuntimeError(f"HTTP scrape failed for {url_list[0]}")
        return _truncate_scrape_result(sync_result, max_chars)
    import asyncio

    result = asyncio.run(
        scrape_http(
            url_list[0],
            format=output_format,
            selector=selector,
            extract_links=extract_links,
            timeout_ms=timeout_ms,
            engine=engine,
            only_main_content=only_main_content,
            include_tags=include_tags,
            exclude_tags=exclude_tags,
        )
    )
    if result is None:
        if engine == "auto":
            return None
        raise RuntimeError(f"HTTP scrape failed for {url_list[0]}")
    return _truncate_scrape_result(result, max_chars)
