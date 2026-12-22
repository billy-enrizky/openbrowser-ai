"""OpenBrowser web search: a typed, provider-backed search API."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import queue
import re
import threading
import time
from collections.abc import Mapping
from contextlib import redirect_stdout, suppress
from dataclasses import dataclass
from typing import Literal, cast
from urllib.parse import parse_qs, quote_plus, urlsplit, urlunsplit

from ddgs import DDGS
from ddgs.exceptions import DDGSException

__all__ = ["MAX_WEB_SEARCH_RESULTS", "SafeSearch", "WebSearchError", "WebSearchResult", "aweb_search", "web_search"]

SafeSearch = Literal["on", "moderate", "off"]
MAX_WEB_SEARCH_RESULTS = 20
logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 2048
_MAX_OPTION_LENGTH = 256
_RETRY_BACKOFF_SECONDS = (0.2, 0.4)
_PROVIDER_TIMEOUT_SECONDS = 3
_TOTAL_SEARCH_BUDGET_SECONDS = 5.0
_FAST_CHAIN_BUDGET_SECONDS = 1.5
# Preferred text backends for the fast chain, in order. The provider's
# installed engine set decides which names are usable; a name it does not know
# silently falls back to the slow auto route.
_FAST_BACKEND_PREFERENCE = ("yahoo", "startpage", "brave", "duckduckgo")
_NO_RESULTS_MESSAGE = "No results found."
# A provider can return a generic portal page for a query it does not
# understand, such as webmail, dictionary, or support links. Results that
# share no significant query token are treated as a provider miss so the next
# route runs instead.
_RELEVANCE_STOPWORDS = frozenset(
    (
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "are",
        "was",
        "were",
        "been",
        "being",
        "have",
        "has",
        "had",
        "not",
        "but",
        "you",
        "your",
        "yours",
        "can",
        "could",
        "will",
        "would",
        "should",
        "may",
        "might",
        "must",
        "about",
        "into",
        "onto",
        "over",
        "under",
        "than",
        "then",
        "them",
        "they",
        "their",
        "there",
        "here",
        "its",
        "our",
        "ours",
        "all",
        "any",
        "some",
        "more",
        "most",
        "very",
        "just",
        "also",
        "only",
        "out",
        "off",
        "per",
        "via",
        "www",
        "http",
        "https",
        "com",
    )
)


def _significant_tokens(text: str) -> frozenset[str]:
    """Return lowercase alphanumeric query tokens that can prove relevance."""
    return frozenset(
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) >= 3 and token not in _RELEVANCE_STOPWORDS
    )


_STRONG_TOKEN_LENGTH = 8

# The browser fallback runs one headless Bing search when the keyless HTTP
# providers miss. A DOM-content-loaded wait avoids analytics requests that can
# keep the load event pending for the whole navigation deadline.
_BING_SEARCH_URL = "https://www.bing.com/search?"
_BING_ADLT = {"on": "strict", "moderate": "moderate", "off": "off"}


def _bing_target(href: str) -> str:
    """Decode a Bing result redirect into the source URL when possible."""
    try:
        value = parse_qs(urlsplit(href).query).get("u", [""])[0]
        if value.startswith("a1"):
            raw = value[2:]
            raw += "=" * (-len(raw) % 4)
            return base64.urlsafe_b64decode(raw).decode("utf-8", "replace")
    except Exception:
        pass
    return href


async def _browser_search_async(request: _WebSearchRequest, budget_seconds: float) -> list[WebSearchResult]:
    """Run one headless Bing search and return relevant source URLs."""
    from openbrowser import BrowserProfile, BrowserSession

    profile = BrowserProfile(headless=True, block_private_networks=True)
    session = BrowserSession(browser_profile=profile)
    try:
        # start() can launch Chromium and then fail or hang in connect(). Keep
        # it inside the guarded region so the session is always killed, and
        # request cancellation at the caller's remaining budget. wait_for waits
        # for cancellation to finish, so completion can exceed that budget.
        # Cleanup in finally is not wrapped in a short timeout: a slow kill
        # must finish.
        await asyncio.wait_for(session.start(), timeout=max(0.1, budget_seconds))
        language = request.region.partition("-")[2] or "en"
        url = _BING_SEARCH_URL + "&".join(
            (
                "q=" + quote_plus(request.query),
                "setlang=" + quote_plus(language),
                "adlt=" + _BING_ADLT[request.safe_search],
            )
        )
        navigate_timeout_ms = max(1000, int((budget_seconds - 0.5) * 1000))
        await session.navigate_to(url, wait_until="domcontentloaded", timeout_ms=navigate_timeout_ms)
        page = await session.get_current_page()
        if page is None:
            return []
        limit = max(1, min(request.max_results, 20))
        with redirect_stdout(io.StringIO()):
            raw = await page.evaluate(
                "() => [...document.querySelectorAll('li.b_algo')]"
                f".slice(0, {limit})"
                ".map(li => { const a = li.querySelector('h2 a');"
                " const p = li.querySelector('.b_caption p, p');"
                " return {href: a ? a.href : '',"
                " title: a ? (a.textContent || '').trim() : '',"
                " snippet: p ? (p.textContent || '').trim() : ''}; })"
            )
        rows = json.loads(raw) if isinstance(raw, str) else raw
        results: list[WebSearchResult] = []
        seen: set[str] = set()
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            target = _normalize_url(_bing_target(str(row.get("href", ""))))
            if target is None or target in seen:
                continue
            seen.add(target)
            results.append(
                WebSearchResult(
                    title=_clean_result_text(row.get("title")),
                    url=target,
                    snippet=_clean_result_text(row.get("snippet")),
                )
            )
        return _relevant_results(request.query, results)[:limit]
    finally:
        try:
            await session.kill()
        except Exception as exc:
            # Logging must never replace the cleanup exception.
            with suppress(Exception):
                logger.warning(
                    "Browser search cleanup failed (%s); browser resources may remain",
                    type(exc).__name__,
                )
            raise


def _browser_search_once(request: _WebSearchRequest, timeout: float) -> list[WebSearchResult]:
    """Run the async browser search on the calling daemon thread."""
    try:
        return asyncio.run(_browser_search_async(request, timeout))
    except Exception:
        return []


def _result_is_relevant(query_tokens: frozenset[str], result: WebSearchResult) -> bool:
    """Return True when a result is specific enough for the query.

    A long query with a distinctive token such as ``openbrowser`` must match
    that token, not a generic word like ``browser`` that appears on unrelated
    pages. Short queries keep the one-token rule so a synonym-heavy result is
    not rejected.
    """
    if not query_tokens:
        return True
    haystack = _significant_tokens(f"{result.title} {result.snippet} {result.url}")
    matched = query_tokens & haystack
    if not matched:
        return False
    strong = frozenset(token for token in query_tokens if len(token) >= _STRONG_TOKEN_LENGTH)
    if len(query_tokens) >= 3 and strong:
        return bool(matched & strong)
    return True


def _relevant_results(query: str, results: list[WebSearchResult]) -> list[WebSearchResult]:
    """Drop provider rows that share no significant token with the query."""
    tokens = _significant_tokens(query)
    return [result for result in results if _result_is_relevant(tokens, result)]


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


def _browser_fallback_enabled() -> bool:
    """Return False when the operator disables the headless Bing fallback."""
    value = os.environ.get("OPENBROWSER_WEB_SEARCH_BROWSER_FALLBACK", "").strip().lower()
    return value not in {"0", "false", "no", "off"}


def _web_search_sync(request: _WebSearchRequest) -> list[WebSearchResult]:
    if request.backend == "auto":
        deadline = time.monotonic() + _TOTAL_SEARCH_BUDGET_SECONDS
        fast_deadline = time.monotonic() + _FAST_CHAIN_BUDGET_SECONDS
        fast = _run_with_deadline(
            lambda: _fast_backend_chain(request, fast_deadline),
            _FAST_CHAIN_BUDGET_SECONDS,
        )
        if fast:
            return fast
        if request.timelimit is not None:
            return []
        if not _browser_fallback_enabled():
            return []
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            return []
        return _browser_search_once(request, remaining)
    return _web_search_attempts(request)


def _run_with_deadline(fn, timeout: float) -> list[WebSearchResult]:
    """Run the fast chain on a daemon thread and wait at most timeout.

    Only HTTP routes run here. The browser fallback runs on the main thread so
    its session cleanup always completes.
    """
    outcomes: queue.Queue = queue.Queue()
    if timeout <= 0:
        return []

    def run() -> None:
        try:
            outcomes.put(fn())
        except Exception:
            outcomes.put([])

    threading.Thread(target=run, daemon=True, name="web-search-fast").start()
    try:
        rows = outcomes.get(timeout=timeout)
    except queue.Empty:
        return []
    return rows if isinstance(rows, list) else []


def _fast_backend_chain(request: _WebSearchRequest, deadline: float | None = None) -> list[WebSearchResult]:
    """Try the fast providers in order and return the first relevant result.

    A deadline bounds the whole search so a throttled provider cannot spend
    the full per-request timeout on every backend. Each request gets the
    smaller of the provider timeout and the remaining budget.
    """
    for backend in _fast_backends():
        timeout = _PROVIDER_TIMEOUT_SECONDS
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.2:
                break
            timeout = max(1, min(_PROVIDER_TIMEOUT_SECONDS, int(remaining)))
        try:
            rows = _search_one_backend(request, backend, timeout)
        except Exception:
            continue
        relevant = _relevant_results(request.query, rows)
        if relevant:
            return relevant
    return []


def _search_one_backend(
    request: _WebSearchRequest, backend: str, timeout: int = _PROVIDER_TIMEOUT_SECONDS
) -> list[WebSearchResult]:
    with DDGS(timeout=max(1, min(_PROVIDER_TIMEOUT_SECONDS, timeout))) as provider:
        rows = provider.text(
            request.query,
            max_results=request.max_results,
            backend=backend,
            region=request.region,
            safesearch=request.safe_search,
            timelimit=request.timelimit,
        )
    return _normalize_results(rows, request.max_results)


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
            return _relevant_results(request.query, _normalize_results(rows, request.max_results))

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
