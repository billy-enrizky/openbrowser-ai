"""Initial CDP target selection prefers the caller's real page."""

from __future__ import annotations

from openbrowser.browser.session import _select_initial_page_target


def _page(target_id: str, url: str, kind: str = "page") -> dict:
    return {"type": kind, "url": url, "targetId": target_id}


def test_prefers_real_page_over_about_blank_in_either_order():
    real = _page("real", "https://example.com/dashboard")
    blank = _page("blank", "about:blank")
    assert _select_initial_page_target([blank, real]) is real
    assert _select_initial_page_target([real, blank]) is real


def test_prefers_data_and_file_pages_over_blank():
    data = _page("data", "data:text/html,<h1>fixture</h1>")
    blank = _page("blank", "about:blank")
    assert _select_initial_page_target([blank, data]) is data


def test_falls_back_to_first_page_when_all_pages_are_blank_or_newtab():
    newtab = _page("newtab", "chrome://newtab/")
    blank = _page("blank", "about:blank")
    assert _select_initial_page_target([newtab, blank]) is newtab
    assert _select_initial_page_target([blank, newtab]) is blank


def test_ignores_non_page_targets_and_returns_none_without_pages():
    worker = _page("worker", "https://example.com/worker.js", kind="service_worker")
    assert _select_initial_page_target([worker]) is None
    assert _select_initial_page_target([]) is None


def test_falls_back_to_first_page_when_no_real_page_exists():
    empty = _page("empty", "")
    blank = _page("blank", "about:blank")
    assert _select_initial_page_target([empty, blank]) is empty
