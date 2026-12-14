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

    def fake(request, backend):
        calls.append(backend)
        if backend == "startpage":
            return [WebSearchResult("G", "https://example.com/g", "snippet")]
        return []

    monkeypatch.setattr(module, "_search_one_backend", fake)
    rows = module._fast_backend_chain(_request())
    assert [row.title for row in rows] == ["G"]
    assert calls == ["yahoo", "startpage"]


def test_chain_skips_provider_errors(monkeypatch):
    def fake(request, backend):
        if backend == "yahoo":
            raise RuntimeError("blocked")
        return [WebSearchResult("G", "https://example.com/g", "snippet")]

    monkeypatch.setattr(module, "_search_one_backend", fake)
    rows = module._fast_backend_chain(_request())
    assert [row.title for row in rows] == ["G"]


def test_auto_falls_back_when_every_fast_backend_is_empty(monkeypatch):
    monkeypatch.setattr(module, "_search_one_backend", lambda request, backend: [])
    monkeypatch.setattr(module, "_bing_rss_search", lambda request: [])
    calls = []

    def fallback(request):
        calls.append(request.backend)
        return [WebSearchResult("A", "https://example.com/a", "s")]

    monkeypatch.setattr(module, "_web_search_attempts", fallback)
    rows = module._web_search_sync(_request("auto"))
    assert [row.title for row in rows] == ["A"]
    assert calls == ["auto"]


def test_explicit_backend_skips_the_chain(monkeypatch):
    def fail_chain(request):
        raise AssertionError("chain ran")

    monkeypatch.setattr(module, "_fast_backend_chain", fail_chain)
    monkeypatch.setattr(
        module,
        "_web_search_attempts",
        lambda request: [WebSearchResult("E", "https://example.com/e", "s")],
    )
    rows = module._web_search_sync(_request("brave"))
    assert [row.title for row in rows] == ["E"]


def test_chain_uses_only_backends_the_provider_exposes(monkeypatch):
    monkeypatch.setattr(module, "_supported_text_backends", lambda: frozenset({"yahoo", "duckduckgo"}))
    calls = []

    def fake(request, backend):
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
