"""Tests for the local scraping benchmark output and sample order."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from benchmarks.scraping import scrape_compare


def test_interleaved_run_writes_each_measured_sample_as_jsonl(monkeypatch, tmp_path: Path):
    class FakeBrowserArm:
        def __init__(self, name, render_mode, engine="auto", chrome_path=None):
            self.name = name

        async def start(self):
            return None

        async def stop(self):
            return None

        async def run_static(self, base):
            return True, "OpenBrowser result", ""

    class FakeFirecrawlServer:
        def __init__(self, **kwargs):
            self.version = "0.1.1"
            self.url = "http://127.0.0.1:3002"
            self.binary = kwargs.get("binary")
            self.chrome_path = kwargs.get("chrome_path")
            self.process = None

        def start(self):
            return None

        def stop(self):
            return None

    class FakeFirecrawlArm:
        def __init__(self, name, server, waits):
            self.name = name

        async def start(self):
            return None

        async def stop(self):
            return None

        async def run_static(self, base):
            return True, "Firecrawl result", ""

    raw_path = tmp_path / "static-results.jsonl"
    summary_path = tmp_path / "summary.json"
    monkeypatch.setattr(scrape_compare, "BrowserArm", FakeBrowserArm)
    monkeypatch.setattr(scrape_compare, "FirecrawlServer", FakeFirecrawlServer)
    monkeypatch.setattr(scrape_compare, "FirecrawlArm", FakeFirecrawlArm)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scrape_compare.py",
            "--arms",
            "openbrowser-full",
            "firecrawl-local",
            "--tasks",
            "static_article",
            "--samples",
            "2",
            "--warmups",
            "1",
            "--firecrawl-bin",
            "fake-firecrawl",
            "--interleave",
            "--raw-jsonl",
            str(raw_path),
            "--output",
            str(summary_path),
        ],
    )

    assert asyncio.run(scrape_compare.main()) == 0

    records = [json.loads(line) for line in raw_path.read_text().splitlines()]
    assert records[0]["record_type"] == "run"
    samples = [record for record in records if record["record_type"] == "sample"]
    assert len(samples) == 4
    assert [(row["sample_index"], row["arm"]) for row in samples] == [
        (1, "openbrowser-full"),
        (1, "firecrawl-local"),
        (2, "firecrawl-local"),
        (2, "openbrowser-full"),
    ]
    assert all(row["ok"] for row in samples)
    assert summary_path.exists()


@pytest.mark.asyncio
async def test_browser_arm_rejects_use_before_start():
    arm = scrape_compare.BrowserArm("openbrowser-full", "full")
    with pytest.raises(RuntimeError, match="start"):
        await arm._ensure_started()
    with pytest.raises(RuntimeError, match="start"):
        await arm.scrape(url="http://fixture.invalid")


@pytest.mark.asyncio
async def test_browser_arm_propagates_cleanup_failure(monkeypatch):
    class Session:
        async def kill(self):
            raise OSError("cleanup failed")

    arm = scrape_compare.BrowserArm("openbrowser-full", "full")
    monkeypatch.setattr(arm, "session", Session())
    with pytest.raises(OSError, match="cleanup failed"):
        await arm.stop()


def test_source_version_reads_the_checkout_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "src" / "openbrowser" / "mcp" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"version": "9.9.9"}))

    assert scrape_compare._source_version(tmp_path) == "9.9.9"
    assert scrape_compare._source_version(tmp_path / "missing") == ""
