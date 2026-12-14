"""OpenBrowser web search: a typed, provider-backed search API."""

from __future__ import annotations

import asyncio
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request as UrlRequest
from urllib.request import urlopen

from ddgs import DDGS
from ddgs.exceptions import DDGSException

__all__ = ["MAX_WEB_SEARCH_RESULTS", "SafeSearch", "WebSearchError", "WebSearchResult", "aweb_search", "web_search"]

SafeSearch = Literal["on", "moderate", "off"]
MAX_WEB_SEARCH_RESULTS = 20
MAX_QUERY_LENGTH = 2048
_MAX_OPTION_LENGTH = 256
_RETRY_BACKOFF_SECONDS = (0.2, 0.4)
_FAST_RETRY_BACKOFF_SECONDS = 0.2
# Preferred text backends for the fast chain, in order. The provider's
# installed engine set decides which names are usable; a name it does not know
# silently falls back to the slow auto route.
_FAST_BACKEND_PREFERENCE = ("yahoo", "startpage", "brave", "duckduckgo")
_NO_RESULTS_MESSAGE = "No results found."
_BING_RSS_URL = "https://www.bing.com/search"
_BING_RSS_TIMEOUT_SECONDS = 5.0
_BING_RSS_MAX_BYTES = 2 * 1024 * 1024
_BING_RSS_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
)
_BING_SAFE_SEARCH = {"on": "Strict", "moderate": "Moderate", "off": "Off"}


@dataclass(frozen=True, slots=True)
class _WebSearchRequest:
    query: str
    max_results: int
    backend: str
    region: str
    safe_search: SafeSearch
    timelimit: str | None


@dataclass(frozen=True, slots=True)
class WebSearchResult:
    """A search result whose snippet does not count as evidence."""

    title: str
    url: str
    snippet: str

    def as_dict(self) -> dict[str, str]:
        """Return the stable mapping used by the CLI, CodeAgent, and MCP."""
        return {"title": self.title, "url": self.url, "snippet": self.snippet}


class WebSearchError(RuntimeError):
    """A provider failure that callers can handle with the browser web search fallback."""

    def __init__(self, message: str, *, attempts: int) -> None:
        self.attempts = attempts
        super().__init__(message)


class _UnusableResultsError(WebSearchError):
    """The provider returned rows, but none had a usable absolute URL."""


def web_search(
    query: str,
    max_results: int = 5,
    *,
    backend: str = "auto",
    region: str = "us-en",
    safe_search: SafeSearch = "moderate",
    timelimit: str | None = None,
) -> list[WebSearchResult]:
    """Run OpenBrowser web search synchronously and return normalized results in provider order.

    Reject non-positive ``max_results`` values and cap values above 20.
    """
    request = _make_request(query, max_results, backend, region, safe_search, timelimit)
    return _web_search_sync(request)


async def aweb_search(
    query: str,
    max_results: int = 5,
    *,
    backend: str = "auto",
    region: str = "us-en",
    safe_search: SafeSearch = "moderate",
    timelimit: str | None = None,
) -> list[WebSearchResult]:
    """Run OpenBrowser web search asynchronously without blocking the event loop.

    Reject non-positive ``max_results`` values and cap values above 20.
    """
    request = _make_request(query, max_results, backend, region, safe_search, timelimit)
    return await asyncio.to_thread(_web_search_sync, request)


def _make_request(
    query: str,
    max_results: int,
    backend: str,
    region: str,
    safe_search: str,
    timelimit: str | None,
) -> _WebSearchRequest:
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    query = query.strip()
    if not query:
        raise ValueError("query must not be empty")
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"query must not exceed {MAX_QUERY_LENGTH} characters")

    if not isinstance(max_results, int) or isinstance(max_results, bool):
        raise TypeError("max_results must be an integer")
    if max_results < 1:
        raise ValueError("max_results must be a positive integer")
    max_results = min(max_results, MAX_WEB_SEARCH_RESULTS)

    backend = _text_option("backend", backend, _MAX_OPTION_LENGTH)
    backend_names = [name.strip() for name in backend.split(",")]
    if any(not name for name in backend_names):
        raise ValueError("backend must contain one or more backend names")
    _validate_backend_names(backend_names)
    backend = ",".join(backend_names)
    region = _text_option("region", region, 32)
    safe_search = _text_option("safe_search", safe_search, 16).lower()
    if safe_search not in {"on", "moderate", "off"}:
        raise ValueError("safe_search must be 'on', 'moderate', or 'off'")
    if timelimit is not None:
        timelimit = _text_option("timelimit", timelimit, 64)

    return _WebSearchRequest(
        query=query,
        max_results=max_results,
        backend=backend,
        region=region,
        safe_search=cast(SafeSearch, safe_search),
        timelimit=timelimit,
    )


def _text_option(name: str, value: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    value = value.strip()
    if not value:
        raise ValueError(f"{name} must not be empty")
    if len(value) > max_length:
        raise ValueError(f"{name} must not exceed {max_length} characters")
    return value


def _validate_backend_names(names: list[str]) -> None:
    """Reject backend names the installed provider does not expose."""
    if names == ["auto"]:
        return
    supported = _supported_text_backends()
    unknown = [name for name in names if name not in supported]
    if unknown:
        raise ValueError(
            "backend " + ", ".join(unknown) + " is not available; choose from auto, " + ", ".join(sorted(supported))
        )


def _supported_text_backends() -> frozenset[str]:
    """Return the text backends the installed provider actually exposes."""
    try:
        from ddgs.engines import ENGINES
    except Exception:
        return frozenset()
    try:
        return frozenset(ENGINES.get("text", {}))
    except Exception:
        return frozenset()


def _fast_backends() -> tuple[str, ...]:
    supported = _supported_text_backends()
    if not supported:
        return _FAST_BACKEND_PREFERENCE
    return tuple(name for name in _FAST_BACKEND_PREFERENCE if name in supported)


def _web_search_sync(request: _WebSearchRequest) -> list[WebSearchResult]:
    if request.backend == "auto":
        fast = _fast_backend_chain(request)
        if fast:
            return fast
        if request.timelimit is None:
            bing = _bing_rss_search(request)
            if bing:
                return bing
        time.sleep(_FAST_RETRY_BACKOFF_SECONDS)
        fast = _fast_backend_chain(request)
        if fast:
            return fast
        try:
            return _web_search_attempts(request)
        except _UnusableResultsError:
            return []
    return _web_search_attempts(request)


def _fast_backend_chain(request: _WebSearchRequest) -> list[WebSearchResult]:
    """Try the fast providers in order and return the first non-empty result.

    The DDGS ``auto`` route can spend several seconds walking providers that
    return nothing. This chain stops at the first useful answer and leaves the
    slower auto route as the fallback.
    """
    for backend in _fast_backends():
        try:
            rows = _search_one_backend(request, backend)
        except Exception:
            continue
        if rows:
            return rows
    return []


def _search_one_backend(request: _WebSearchRequest, backend: str) -> list[WebSearchResult]:
    with DDGS() as provider:
        rows = provider.text(
            request.query,
            max_results=request.max_results,
            backend=backend,
            region=request.region,
            safesearch=request.safe_search,
            timelimit=request.timelimit,
        )
    return _normalize_results(rows, request.max_results)


def _bing_rss_search(request: _WebSearchRequest) -> list[WebSearchResult]:
    """Try Bing's keyless RSS endpoint when every DDGS route misses.

    DDGS 9.16.1 can exhaust Yahoo and Startpage transiently, while its Brave
    backend returns JavaScript-cloaked relative links. Bing RSS returns
    absolute source URLs and needs no browser or API key.
    """
    params = {
        "q": request.query,
        "format": "rss",
        "safeSearch": _BING_SAFE_SEARCH[request.safe_search],
    }
    country, _, language = request.region.partition("-")
    if country and language:
        params["cc"] = country.upper()
        params["setlang"] = language.lower()
    query = urlencode(params)
    url_request = UrlRequest(
        f"{_BING_RSS_URL}?{query}",
        headers={"User-Agent": _BING_RSS_USER_AGENT},
    )
    try:
        with urlopen(url_request, timeout=_BING_RSS_TIMEOUT_SECONDS) as response:
            if getattr(response, "status", 200) != 200:
                return []
            payload = response.read(_BING_RSS_MAX_BYTES)
    except Exception:
        return []
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return []
    results: list[WebSearchResult] = []
    seen_urls: set[str] = set()
    for item in root.findall(".//item"):
        url = _normalize_url(item.findtext("link"))
        if url is None or url in seen_urls:
            continue
        seen_urls.add(url)
        results.append(
            WebSearchResult(
                title=_clean_result_text(item.findtext("title")),
                url=url,
                snippet=_clean_result_text(item.findtext("description")),
            )
        )
        if len(results) == request.max_results:
            break
    return results


def _web_search_attempts(request: _WebSearchRequest) -> list[WebSearchResult]:
    last_error: Exception | None = None
    first_attempt_was_no_results = False
    for attempt in range(len(_RETRY_BACKOFF_SECONDS) + 1):
        try:
            with DDGS() as provider:
                rows = provider.text(
                    request.query,
                    max_results=request.max_results,
                    backend=request.backend,
                    region=request.region,
                    safesearch=request.safe_search,
                    timelimit=request.timelimit,
                )
        except DDGSException as error:
            is_no_results = type(error) is DDGSException and str(error).strip() == _NO_RESULTS_MESSAGE
            if attempt == 1 and first_attempt_was_no_results and is_no_results:
                return []
            if attempt == 0:
                first_attempt_was_no_results = is_no_results
            last_error = error
        except Exception as error:
            last_error = error
        else:
            return _normalize_results(rows, request.max_results)

        if attempt < len(_RETRY_BACKOFF_SECONDS):
            time.sleep(_RETRY_BACKOFF_SECONDS[attempt])

    attempts = len(_RETRY_BACKOFF_SECONDS) + 1
    error_type = type(last_error).__name__ if last_error is not None else "UnknownError"
    raise WebSearchError(
        f"OpenBrowser web search failed after {attempts} attempts ({error_type}). "
        "Check network access or the selected backend, then retry or use the browser search fallback.",
        attempts=attempts,
    ) from last_error


def _normalize_results(rows: object, max_results: int) -> list[WebSearchResult]:
    if not isinstance(rows, list):
        raise WebSearchError(
            "DDGS returned an invalid result list. Try another backend or use the browser web search fallback.",
            attempts=1,
        )
    if not rows:
        return []

    results: list[WebSearchResult] = []
    seen_urls: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        url = _normalize_url(row.get("href")) or _normalize_url(row.get("url"))
        if url is None or url in seen_urls:
            continue
        seen_urls.add(url)
        results.append(
            WebSearchResult(
                title=_clean_result_text(row.get("title")),
                url=url,
                snippet=_clean_result_text(row.get("body") or row.get("snippet") or row.get("description")),
            )
        )
        if len(results) == max_results:
            break

    if not results:
        raise _UnusableResultsError(
            "DDGS returned no absolute HTTP or HTTPS URLs. Try another backend or use the browser web search fallback.",
            attempts=1,
        )
    return results


def _clean_result_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _normalize_url(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or any(character.isspace() for character in candidate):
        return None
    try:
        parts = urlsplit(candidate)
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not parts.netloc or not hostname:
        return None
    if parts.username is not None or parts.password is not None or port == 0:
        return None

    if ":" in hostname:
        host = f"[{hostname.lower()}]"
    else:
        try:
            host = hostname.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError:
            return None
    if not host:
        return None
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        host = f"{host}:{port}"
    return urlunsplit((scheme, host, parts.path or "/", parts.query, ""))
