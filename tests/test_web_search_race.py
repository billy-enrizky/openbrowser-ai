"""Tests for the fast auto-backend chain in OpenBrowser web search."""

from __future__ import annotations

import pytest

from openbrowser import web_search as module
from openbrowser.web_search import WebSearchResult


def _request(backend: str = "auto") -> module._WebSearchRequest:
    return module._WebSearchRequest(
        query="openbrowser",
        max_results=5,
        backend=backend,
        region="us-en",
        safe_search="moderate",
        timelimit=None,
    )


def test_chain_returns_first_non_empty_backend(monkeypatch):
    calls = []

    def fake(request, backend, timeout=None):
        calls.append(backend)
        if backend == "startpage":
            return [WebSearchResult("OpenBrowser G", "https://example.com/g", "snippet")]
        return []

    monkeypatch.setattr(module, "_search_one_backend", fake)
    rows = module._fast_backend_chain(_request())
    assert [row.title for row in rows] == ["OpenBrowser G"]
    assert calls == ["yahoo", "startpage"]


def test_chain_skips_provider_errors(monkeypatch):
    def fake(request, backend, timeout=None):
        if backend == "yahoo":
            raise RuntimeError("blocked")
        return [WebSearchResult("OpenBrowser G", "https://example.com/g", "snippet")]

    monkeypatch.setattr(module, "_search_one_backend", fake)
    rows = module._fast_backend_chain(_request())
    assert [row.title for row in rows] == ["OpenBrowser G"]


def test_auto_uses_recovery_when_every_fast_backend_is_empty(monkeypatch):
    monkeypatch.setattr(module, "_run_with_deadline", lambda fn, timeout: [])
    monkeypatch.setattr(
        module,
        "_recover_after_fast_miss",
        lambda request, timeout: [WebSearchResult("OpenBrowser A", "https://example.com/a", "s")],
    )
    rows = module._web_search_sync(_request("auto"))
    assert [row.title for row in rows] == ["OpenBrowser A"]


def test_explicit_backend_skips_the_chain(monkeypatch):
    def fail_chain(request):
        raise AssertionError("chain ran")

    monkeypatch.setattr(module, "_fast_backend_chain", fail_chain)
    monkeypatch.setattr(
        module,
        "_web_search_attempts",
        lambda request: [WebSearchResult("OpenBrowser E", "https://example.com/e", "s")],
    )
    rows = module._web_search_sync(_request("brave"))
    assert [row.title for row in rows] == ["OpenBrowser E"]


def test_chain_uses_only_backends_the_provider_exposes(monkeypatch):
    monkeypatch.setattr(module, "_supported_text_backends", lambda: frozenset({"yahoo", "duckduckgo"}))
    calls = []

    def fake(request, backend, timeout=None):
        calls.append(backend)
        return []

    monkeypatch.setattr(module, "_search_one_backend", fake)
    assert module._fast_backend_chain(_request()) == []
    assert calls == ["yahoo", "duckduckgo"]


def test_unsupported_backend_lists_the_available_names(monkeypatch):
    monkeypatch.setattr(module, "_supported_text_backends", lambda: frozenset({"yahoo", "brave"}))

    with pytest.raises(ValueError) as error:
        module.web_search("query", backend="google")

    message = str(error.value)
    assert "google" in message
    assert "brave" in message
    assert "auto" in message


def test_significant_tokens_drop_stopwords_and_short_tokens():
    assert module._significant_tokens("How to use OpenBrowser for web search") == frozenset(
        {"use", "openbrowser", "web", "search"}
    )


def test_guard_is_inert_when_query_has_no_significant_tokens(monkeypatch):
    request = module._WebSearchRequest(
        query="a b",
        max_results=5,
        backend="auto",
        region="us-en",
        safe_search="moderate",
        timelimit=None,
    )
    monkeypatch.setattr(
        module,
        "_search_one_backend",
        lambda request, backend, timeout=None: [WebSearchResult("Gmail", "https://mail.google.com/", "Email")],
    )
    rows = module._fast_backend_chain(request)
    assert [row.title for row in rows] == ["Gmail"]


def test_chain_skips_irrelevant_results(monkeypatch):
    calls = []

    def fake(request, backend, timeout=None):
        calls.append(backend)
        if backend == "yahoo":
            return [WebSearchResult("Gmail", "https://mail.google.com/", "Email")]
        return [WebSearchResult("OpenBrowser G", "https://example.com/g", "snippet")]

    monkeypatch.setattr(module, "_search_one_backend", fake)
    rows = module._fast_backend_chain(_request())
    assert [row.title for row in rows] == ["OpenBrowser G"]
    assert calls == ["yahoo", "startpage"]


def test_chain_returns_empty_when_every_result_is_irrelevant(monkeypatch):
    monkeypatch.setattr(
        module,
        "_search_one_backend",
        lambda request, backend, timeout=None: [WebSearchResult("Gmail", "https://mail.google.com/", "Email")],
    )
    assert module._fast_backend_chain(_request()) == []


def test_strong_query_token_rejects_generic_browser_match():
    tokens = module._significant_tokens("OpenBrowser AI browser automation GitHub")
    media = WebSearchResult(
        "AI Landscape Generator",
        "https://www.media.io/ai/text-to-image/ai-landscape",
        "Create images in your browser",
    )
    github = WebSearchResult(
        "GitHub - billy-enrizky/openbrowser-ai",
        "https://github.com/billy-enrizky/openbrowser-ai",
        "OpenBrowser browser automation",
    )
    assert not module._result_is_relevant(tokens, media)
    assert module._result_is_relevant(tokens, github)


def test_short_query_keeps_one_token_rule():
    tokens = module._significant_tokens("browser automation")
    result = WebSearchResult("Browser testing guide", "https://example.com/guide", "browser testing")
    assert module._result_is_relevant(tokens, result)
