"""The docs comparison must name the comparator versions the artifacts measured."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.268.json"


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
    ):
        assert f"{label} `{versions[arm]}`" in interactive.group(1), (label, versions[arm])
    assert "ego lite `0.6.5.36`" in interactive.group(1)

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
    ):
        assert f"{label} `{versions[arm]}`" in scraping.group(1), (label, versions[arm])
    assert "ego lite `0.6.5.36`" in scraping.group(1)


def test_current_cohort_version_sentences_match_the_measured_arms() -> None:
    versions = _measured_versions()
    interactive_labels = (
        ("agent-browser CLI", "agent-browser"),
        ("browser-use CLI", "browser-use"),
        ("Chrome DevTools MCP", "chrome-devtools-mcp"),
        ("Playwright CLI", "playwright-cli"),
        ("Playwright MCP", "playwright-mcp"),
    )
    scraping_labels = (
        ("Firecrawl Local", "firecrawl-local"),
        ("Lightpanda", "lightpanda"),
        ("Playwright CLI", "playwright-cli"),
        ("Playwright MCP", "playwright-mcp"),
    )
    interactive = {
        "README.md": r"The interactive lanes use OpenBrowser `[^`]+`\. Comparator versions are (.*?)\. ",
        "plugin/README.md": r"Interactive lanes use OpenBrowser `[^`]+`\. Comparators are (.*?)\. ",
        "benchmarks/interactive/README.md": r"Versions compared: (.*?)\. Every Chromium",
    }
    scraping = {
        "README.md": r"The scraping lanes use OpenBrowser `[^`]+`.*?Scraping comparators are (.*?)\. ",
        "plugin/README.md": r"Scraping lanes use OpenBrowser `[^`]+`.*?Comparators are (.*?)\. ",
        "benchmarks/scraping/README.md": r"Scraping comparators are (.*?)\. ",
    }
    for path, pattern in interactive.items():
        match = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.S)
        assert match, (path, "interactive sentence")
        for label, arm in interactive_labels:
            assert f"{label} `{versions[arm]}`" in match.group(1), (path, label)
        assert "ego lite `0.6.5.36`" in match.group(1), path
    for path, pattern in scraping.items():
        match = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.S)
        assert match, (path, "scraping sentence")
        for label, arm in scraping_labels:
            assert f"{label} `{versions[arm]}`" in match.group(1), (path, label)
        assert "ego lite `0.6.5.36`" in match.group(1), path


def test_interactive_setup_pins_match_the_adapter_pins() -> None:
    text = (ROOT / "benchmarks/interactive/README.md").read_text(encoding="utf-8")
    cdt_text = (ROOT / "benchmarks/interactive/adapters/chrome_devtools.py").read_text(encoding="utf-8")
    pw_text = (ROOT / "benchmarks/interactive/adapters/playwright_common.py").read_text(encoding="utf-8")
    cdt = re.search(r"chrome-devtools-mcp (\d+(?:\.\d+)+) adapter", cdt_text).group(1)
    pwmcp = re.search(r'MCP_VERSION = "([^"]+)"', pw_text).group(1)
    pwcli = re.search(r'CLI_VERSION = "([^"]+)"', pw_text).group(1)
    assert f"chrome-devtools-mcp@{cdt}" in text
    assert f"playwright-native-{pwmcp}-{pwcli}" in text
    assert f"@playwright/mcp@{pwmcp} @playwright/cli@{pwcli}" in text
    assert f"The local `chrome-devtools-mcp` binary is the same {cdt} package" in text
    assert "measured 0.1.268 cohort pins" in text
