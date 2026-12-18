"""The docs comparison must name the comparator versions the artifacts measured."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.209.json"


def _measured_versions() -> dict[str, str]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cold = ROOT / manifest["artifacts"]["interactive_cold_latency"]
    versions: dict[str, str] = {}
    for line in cold.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        arm = row.get("arm")
        match = re.search(r"\d+(?:\.\d+)+", row.get("binary_version") or "")
        if arm and match:
            versions.setdefault(arm, match.group(0))
    scraping = ROOT / manifest["artifacts"]["scraping_latency_raw"]
    environment = json.loads(scraping.read_text(encoding="utf-8").splitlines()[0])["environment"]
    versions["firecrawl-local"] = environment["firecrawl"]["version"]
    versions["lightpanda"] = environment["lightpanda"]["version"]
    return versions


def test_docs_comparison_version_sentences_match_the_measured_arms() -> None:
    versions = _measured_versions()
    text = (ROOT / "docs/comparison.mdx").read_text(encoding="utf-8")

    interactive = re.search(
        r"The interactive lanes use OpenBrowser `[^`]+`\. Comparator versions are (.*?)\. ",
        text,
        re.S,
    )
    assert interactive, "interactive comparator sentence is missing"
    for label, arm in (
        ("agent-browser CLI", "agent-browser"),
        ("browser-use CLI", "browser-use"),
        ("Chrome DevTools MCP", "chrome-devtools-mcp"),
        ("Playwright CLI", "playwright-cli"),
        ("Playwright MCP", "playwright-mcp"),
        ("ego lite", "ego-lite"),
    ):
        assert f"{label} `{versions[arm]}`" in interactive.group(1), (label, versions[arm])

    scraping = re.search(
        r"The scraping lanes use OpenBrowser `[^`]+`.*?Scraping comparators are (.*?)\. ",
        text,
        re.S,
    )
    assert scraping, "scraping comparator sentence is missing"
    for label, arm in (
        ("Firecrawl Local", "firecrawl-local"),
        ("Lightpanda", "lightpanda"),
        ("Playwright CLI", "playwright-cli"),
        ("Playwright MCP", "playwright-mcp"),
        ("ego lite", "ego-lite"),
    ):
        assert f"{label} `{versions[arm]}`" in scraping.group(1), (label, versions[arm])
