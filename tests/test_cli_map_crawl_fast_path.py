"""Tests for the `map` and `crawl` CLI fast path."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from click.testing import CliRunner

import openbrowser.cli_entry as entry
from openbrowser.cli import main as group

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MAP_RESULT = {
    "start_url": "https://example.com/",
    "urls": [{"url": "https://example.com/", "source": "start"}],
    "total": 1,
    "truncated": False,
    "stats": {"page_added": 0, "sitemap_added": 0, "max_urls": 100, "same_origin": True},
    "warnings": [],
}
CRAWL_RESULT = {
    "start_url": "https://example.com/",
    "pages": [
        {
            "url": "https://example.com/",
            "final_url": "https://example.com/",
            "depth": 0,
            "ok": True,
            "format": "markdown",
            "content": "# Café",
        }
    ],
    "total": 1,
    "truncated": False,
    "warnings": [],
}

MAP_VALID_CASES = [
    ["https://example.com"],
    ["https://example.com", "--max-urls", "5"],
    ["--max-urls=7", "https://example.com", "--no-sitemap"],
    ["--include", "docs", "--exclude", "private", "https://example.com"],
    ["https://example.com", "--timeout-ms", "1500"],
    ["https://example.com", "--timeout-ms=-5"],
    ["https://example.com", "--include", "--help"],
    ["--max-urls", "3", "https://example.com", "--include=https://example.com/café"],
    ["https://example.com", "-o", "{OUT}"],
    ["https://example.com", "-o{OUT}"],
    ["https://example.com", "--output={OUT}"],
]
CRAWL_VALID_CASES = [
    ["https://example.com"],
    [
        "https://example.com",
        "--max-pages",
        "3",
        "--max-depth",
        "1",
        "--format",
        "text",
        "--selector",
        "main",
        "--include",
        "/docs",
        "--exclude",
        "/private",
        "--concurrency",
        "2",
        "--timeout-ms",
        "1000",
    ],
    ["--max-pages=4", "--max-depth=0", "--format=html", "--concurrency=8", "https://example.com"],
    ["https://example.com", "--format", "links"],
    ["https://example.com", "-o", "{OUT}"],
    ["https://example.com", "-o{OUT}"],
    ["https://example.com", "--output={OUT}"],
]

MAP_FALLBACK_CASES = [
    [],
    ["--help"],
    ["-h"],
    ["https://example.com", "--bogus"],
    ["https://example.com", "--max-urls"],
    ["--max-urls", "nope", "https://example.com"],
    ["https://example.com", "--max-urls", "0"],
    ["https://example.com", "--max-urls", "5", "--max-urls", "6"],
    ["https://example.com", "--timeout-ms", "1.5"],
    ["https://example.com", "https://second.example"],
    ["--no-sitemap=true", "https://example.com"],
    ["--", "https://example.com"],
    ["https://example.com", "--output", "a.json", "--output", "b.json"],
    ["https://example.com", "--include"],
]
CRAWL_FALLBACK_CASES = [
    [],
    ["--help"],
    ["-h"],
    ["https://example.com", "--bogus"],
    ["https://example.com", "--max-pages", "0"],
    ["https://example.com", "--max-depth", "-1"],
    ["https://example.com", "--concurrency", "0"],
    ["https://example.com", "--format", "json"],
    ["https://example.com", "--format", "MARKDOWN"],
    ["https://example.com", "--format"],
    ["https://example.com", "https://two.example"],
    ["https://example.com", "--max-depth", "1.5"],
    ["https://example.com", "--selector", "main", "--selector", "body"],
    ["--", "https://example.com"],
]


def _run_fast(args: list[str]) -> tuple[bool, int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = 0
    handled = False
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            handled = entry._map_crawl_fast_path(args)
        except SystemExit as exc:
            handled = True
            rc = exc.code if isinstance(exc.code, int) else 0
    return handled, rc, out.getvalue(), err.getvalue()


def _replace_output(args: list[str], path: Path) -> list[str]:
    return [arg.replace("{OUT}", str(path)) for arg in args]


@pytest.mark.parametrize("args_template", MAP_VALID_CASES)
def test_map_fast_path_matches_click(args_template, tmp_path):
    args = _replace_output(args_template, tmp_path / "map.json")
    click_mock = AsyncMock(return_value=MAP_RESULT)
    with patch("openbrowser.scrape.crawl.map_urls", click_mock):
        click_result = CliRunner().invoke(group, ["map", *args])
    click_file = (tmp_path / "map.json").read_bytes() if (tmp_path / "map.json").exists() else None
    if (tmp_path / "map.json").exists():
        (tmp_path / "map.json").unlink()

    fast_mock = AsyncMock(return_value=MAP_RESULT)
    with patch("openbrowser.scrape.crawl.map_urls", fast_mock):
        handled, rc, out, err = _run_fast(["map", *args])
    fast_file = (tmp_path / "map.json").read_bytes() if (tmp_path / "map.json").exists() else None

    assert handled is True
    assert rc == click_result.exit_code == 0
    assert out == click_result.stdout
    assert err == click_result.stderr
    assert fast_file == click_file
    assert fast_mock.await_args == click_mock.await_args


@pytest.mark.parametrize("args_template", CRAWL_VALID_CASES)
def test_crawl_fast_path_matches_click(args_template, tmp_path):
    args = _replace_output(args_template, tmp_path / "crawl.json")
    click_mock = AsyncMock(return_value=CRAWL_RESULT)
    with patch("openbrowser.scrape.crawl.crawl_site", click_mock):
        click_result = CliRunner().invoke(group, ["crawl", *args])
    click_file = (tmp_path / "crawl.json").read_bytes() if (tmp_path / "crawl.json").exists() else None
    if (tmp_path / "crawl.json").exists():
        (tmp_path / "crawl.json").unlink()

    fast_mock = AsyncMock(return_value=CRAWL_RESULT)
    with patch("openbrowser.scrape.crawl.crawl_site", fast_mock):
        handled, rc, out, err = _run_fast(["crawl", *args])
    fast_file = (tmp_path / "crawl.json").read_bytes() if (tmp_path / "crawl.json").exists() else None

    assert handled is True
    assert rc == click_result.exit_code == 0
    assert out == click_result.stdout
    assert err == click_result.stderr
    assert fast_file == click_file
    assert fast_mock.await_args == click_mock.await_args


@pytest.mark.parametrize("args", MAP_FALLBACK_CASES)
def test_map_parser_declines_noncanonical_forms(args):
    assert entry._parse_map_args(args) is None
    handled, rc, out, err = _run_fast(["map", *args])
    assert handled is False
    assert rc == 0
    assert out == ""
    assert err == ""


@pytest.mark.parametrize("args", CRAWL_FALLBACK_CASES)
def test_crawl_parser_declines_noncanonical_forms(args):
    assert entry._parse_crawl_args(args) is None
    handled, rc, out, err = _run_fast(["crawl", *args])
    assert handled is False
    assert rc == 0
    assert out == ""
    assert err == ""


def test_parse_map_defaults_and_options():
    assert entry._parse_map_args(["https://example.com"]) == {
        "url": "https://example.com",
        "max_urls": 100,
        "include": None,
        "exclude": None,
        "use_sitemap": True,
        "timeout_ms": None,
        "output": None,
    }
    assert entry._parse_map_args(
        [
            "--max-urls",
            "5",
            "--include=docs",
            "--exclude",
            "private",
            "--no-sitemap",
            "--timeout-ms",
            "1500",
            "-o",
            "out.json",
            "https://example.com",
        ]
    ) == {
        "url": "https://example.com",
        "max_urls": 5,
        "include": "docs",
        "exclude": "private",
        "use_sitemap": False,
        "timeout_ms": 1500,
        "output": "out.json",
    }


def test_parse_crawl_defaults_and_options():
    assert entry._parse_crawl_args(["https://example.com"]) == {
        "url": "https://example.com",
        "max_pages": 10,
        "max_depth": 2,
        "format": "markdown",
        "selector": None,
        "include": None,
        "exclude": None,
        "concurrency": 4,
        "timeout_ms": None,
        "output": None,
    }
    assert entry._parse_crawl_args(
        [
            "--max-pages=3",
            "--max-depth",
            "1",
            "--format",
            "text",
            "--selector",
            "main",
            "--include",
            "/docs",
            "--exclude=/private",
            "--concurrency",
            "2",
            "--timeout-ms=-5",
            "--output",
            "out.json",
            "https://example.com",
        ]
    ) == {
        "url": "https://example.com",
        "max_pages": 3,
        "max_depth": 1,
        "format": "text",
        "selector": "main",
        "include": "/docs",
        "exclude": "/private",
        "concurrency": 2,
        "timeout_ms": -5,
        "output": "out.json",
    }


def test_short_output_attached_equals_matches_click():
    assert entry._parse_map_args(["https://example.com", "-o=out.json"])["output"] == "=out.json"
    assert entry._parse_crawl_args(["https://example.com", "-o=out.json"])["output"] == "=out.json"


@pytest.mark.parametrize(
    ("command", "attr", "prefix"),
    [
        ("map", "map_urls", "Map failed"),
        ("crawl", "crawl_site", "Crawl failed"),
    ],
)
def test_fast_and_click_share_exception_text(command, attr, prefix):
    click_mock = AsyncMock(side_effect=RuntimeError("boom"))
    with patch(f"openbrowser.scrape.crawl.{attr}", click_mock):
        click_result = CliRunner().invoke(group, [command, "https://example.com"])
    fast_mock = AsyncMock(side_effect=RuntimeError("boom"))
    with patch(f"openbrowser.scrape.crawl.{attr}", fast_mock):
        handled, rc, out, err = _run_fast([command, "https://example.com"])
    assert handled is True
    assert rc == click_result.exit_code == 1
    assert out == click_result.stdout == ""
    assert err == click_result.stderr == f"{prefix}: RuntimeError: boom\n"


def test_fast_path_ignores_other_commands():
    assert entry._map_crawl_fast_path([]) is False
    assert entry._map_crawl_fast_path(["scrape", "https://example.com"]) is False
    assert entry._map_crawl_fast_path(["attach", "--cdp-url", "http://localhost:9222", "-c", "x"]) is False
    assert entry._map_crawl_fast_path(["--headless", "map", "https://example.com"]) is False


@pytest.mark.parametrize(
    ("command", "attr"),
    [("map", "map_urls"), ("crawl", "crawl_site")],
)
def test_cli_dispatches_map_crawl_fast_path(monkeypatch, capsys, command, attr):
    result = {"command": command, "urls": [], "pages": []}
    mock = AsyncMock(return_value=result)
    monkeypatch.setattr(f"openbrowser.scrape.crawl.{attr}", mock)
    monkeypatch.setattr(entry.runpy, "run_module", lambda *a, **k: pytest.fail("fell back to Click"))
    monkeypatch.setattr(sys, "argv", ["openbrowser-ai", command, "https://example.com"])
    entry.cli()
    assert json.loads(capsys.readouterr().out) == result
    assert mock.await_args.args == ("https://example.com",)


FAST_PROBE = (
    "import json, sys, types\n"
    "command = sys.argv[1]\n"
    "module = types.ModuleType('openbrowser.scrape.crawl')\n"
    "async def map_urls(url, **kwargs):\n"
    "    return {'kind': 'map', 'url': url}\n"
    "async def crawl_site(url, **kwargs):\n"
    "    return {'kind': 'crawl', 'url': url}\n"
    "module.map_urls = map_urls\n"
    "module.crawl_site = crawl_site\n"
    "sys.modules['openbrowser.scrape.crawl'] = module\n"
    "sys.argv = ['openbrowser-ai', command, 'https://example.com']\n"
    "rc = 0\n"
    "try:\n"
    "    from openbrowser.cli_entry import cli\n"
    "    cli()\n"
    "except SystemExit as exc:\n"
    "    rc = exc.code if isinstance(exc.code, int) else 0\n"
    "banned = sorted(\n"
    "    name for name in sys.modules\n"
    "    if name.split('.')[0] in {'click', 'pydantic'}\n"
    "    or name in {'openbrowser.cli', 'openbrowser.config', 'openbrowser.telemetry', 'openbrowser.utils'}\n"
    "    or name.startswith(('openbrowser.config.', 'openbrowser.telemetry.', 'openbrowser.utils.'))\n"
    ")\n"
    "print('@@' + json.dumps({'rc': rc, 'banned': banned}))\n"
)


@pytest.mark.parametrize(("command", "kind"), [("map", "map"), ("crawl", "crawl")])
def test_fast_path_skips_click_command_tree(tmp_path, command, kind):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-B", "-c", FAST_PROBE, command],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.split("@@", 1)[1])
    assert result == {"rc": 0, "banned": []}
    assert json.loads(proc.stdout.split("@@", 1)[0]) == {"kind": kind, "url": "https://example.com"}
