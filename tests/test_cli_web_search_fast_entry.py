"""Fast entry path for JSON and URL-list web search commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openbrowser.web_search import WebSearchResult


def _results() -> list[WebSearchResult]:
    return [
        WebSearchResult("OpenBrowser Docs", "https://docs.example/", "Search preview only."),
        WebSearchResult("Python Docs", "https://python.example/", "Another preview."),
    ]


def _fake_search(monkeypatch):
    calls: dict = {}

    def search(query, **kwargs):
        calls["query"] = query
        calls.update(kwargs)
        return _results()

    monkeypatch.setattr("openbrowser.web_search.web_search", search)
    return calls


def test_json_search_uses_the_fast_entry(monkeypatch, capsys):
    import openbrowser.cli_entry as entry

    calls = _fake_search(monkeypatch)
    monkeypatch.setattr(entry.runpy, "run_module", lambda *a, **k: pytest.fail("fell back to Click"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openbrowser-ai",
            "web-search",
            " browser automation ",
            "--max-results",
            "3",
            "--backend",
            "duckduckgo",
            "--region",
            "ca-en",
            "--safe-search",
            "on",
            "--timelimit",
            "w",
            "--json",
        ],
    )
    entry.cli()
    assert json.loads(capsys.readouterr().out) == [item.as_dict() for item in _results()]
    assert calls == {
        "query": " browser automation ",
        "max_results": 3,
        "backend": "duckduckgo",
        "region": "ca-en",
        "safe_search": "on",
        "timelimit": "w",
    }


def test_urls_only_search_can_write_a_file(monkeypatch, tmp_path):
    import openbrowser.cli_entry as entry

    _fake_search(monkeypatch)
    monkeypatch.setattr(entry.runpy, "run_module", lambda *a, **k: pytest.fail("fell back to Click"))
    destination = tmp_path / "urls.txt"
    monkeypatch.setattr(
        sys,
        "argv",
        ["openbrowser-ai", "web-search", "query", "--urls-only", "--output", str(destination)],
    )
    entry.cli()
    assert destination.read_text(encoding="utf-8") == "https://docs.example/\nhttps://python.example/\n"


def test_search_alias_uses_the_fast_entry(monkeypatch, capsys):
    import openbrowser.cli_entry as entry

    _fake_search(monkeypatch)
    monkeypatch.setattr(entry.runpy, "run_module", lambda *a, **k: pytest.fail("fell back to Click"))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", "search", "query", "--json"])
    entry.cli()
    assert json.loads(capsys.readouterr().out) == [item.as_dict() for item in _results()]


def test_conflicting_output_modes_fail_before_the_provider(monkeypatch):
    import openbrowser.cli_entry as entry

    called = False

    def fail(*_args, **_kwargs):
        nonlocal called
        called = True
        return _results()

    monkeypatch.setattr("openbrowser.web_search.web_search", fail)
    with pytest.raises(SystemExit) as error:
        entry._execute_web_search_fast_path(["openbrowser-ai", "web-search", "query", "--json", "--urls-only"])
    assert error.value.code == 2
    assert called is False


def test_table_output_uses_the_fast_entry(monkeypatch, capsys):
    import openbrowser.cli_entry as entry

    _fake_search(monkeypatch)
    monkeypatch.setattr(entry.runpy, "run_module", lambda *a, **k: pytest.fail("fell back to Click"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["openbrowser-ai", "web-search", "browser automation", "--max-results", "2"],
    )
    entry.cli()
    out = capsys.readouterr().out
    assert "OpenBrowser Docs" in out
    assert "https://docs.example/" in out
    assert "Search preview only." in out
    assert "Python Docs" in out


def test_unknown_option_falls_back_to_click():
    import openbrowser.cli_entry as entry

    argv = ["openbrowser-ai", "web-search", "query", "--json", "--future-option", "x"]
    assert entry._execute_web_search_fast_path(argv) is False


def test_empty_max_results_fails_before_the_provider(monkeypatch):
    import openbrowser.cli_entry as entry

    called = False

    def fail(*_args, **_kwargs):
        nonlocal called
        called = True
        return _results()

    monkeypatch.setattr("openbrowser.web_search.web_search", fail)
    with pytest.raises(SystemExit) as error:
        entry._execute_web_search_fast_path(["openbrowser-ai", "web-search", "q", "--json", "--max-results="])
    assert error.value.code == 2
    assert called is False


def test_safe_search_is_case_sensitive(monkeypatch):
    import openbrowser.cli_entry as entry

    with pytest.raises(SystemExit) as error:
        entry._execute_web_search_fast_path(["openbrowser-ai", "web-search", "q", "--json", "--safe-search=ON"])
    assert error.value.code == 2


def test_output_directory_fails_before_the_provider(monkeypatch, tmp_path):
    import openbrowser.cli_entry as entry

    called = False

    def fail(*_args, **_kwargs):
        nonlocal called
        called = True
        return _results()

    monkeypatch.setattr("openbrowser.web_search.web_search", fail)
    with pytest.raises(SystemExit) as error:
        entry._execute_web_search_fast_path(["openbrowser-ai", "web-search", "q", "--json", "--output", str(tmp_path)])
    assert error.value.code == 2
    assert called is False


def test_empty_output_prints_like_click(monkeypatch, capsys):
    import openbrowser.cli_entry as entry

    _fake_search(monkeypatch)
    monkeypatch.setattr(entry.runpy, "run_module", lambda *a, **k: pytest.fail("fell back to Click"))
    assert entry._execute_web_search_fast_path(["openbrowser-ai", "web-search", "query", "--json", "--output", ""])
    assert json.loads(capsys.readouterr().out) == [item.as_dict() for item in _results()]


def test_dotenv_is_loaded_for_fast_paths(monkeypatch, tmp_path):
    import openbrowser.cli_entry as entry

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENBROWSER_FAST_PATH_TEST", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text("OPENBROWSER_FAST_PATH_TEST=loaded\n", encoding="utf-8")
    monkeypatch.setattr("dotenv.find_dotenv", lambda *args, **kwargs: str(env_path))
    entry._load_dotenv_if_present()
    import os

    assert os.environ["OPENBROWSER_FAST_PATH_TEST"] == "loaded"


def test_fast_entry_does_not_import_the_browser_stack():
    source = """
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'openbrowser.browser', 'openbrowser.config'}:
            raise RuntimeError('heavy package imported: ' + fullname)
        return None

sys.meta_path.insert(0, Blocker())
import openbrowser.cli_entry as entry
import openbrowser.web_search as ws
from openbrowser.web_search import WebSearchResult
ws.web_search = lambda *args, **kwargs: [WebSearchResult('x', 'https://x.example/', '')]
entry._load_dotenv_if_present = lambda: None
entry.runpy.run_module = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('fallback'))
sys.argv = ['openbrowser-ai', 'web-search', 'query', '--json']
entry.cli()
"""
    root = Path(__file__).parents[1]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    result = subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"title": "x", "url": "https://x.example/", "snippet": ""}]
