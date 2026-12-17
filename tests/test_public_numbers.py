"""The public benchmark numbers have one checked-in source and no stale copies."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.209.json"
SCRIPT = ROOT / "scripts/build_public_numbers.py"
PUBLIC_SURFACES = (
    ROOT / "README.md",
    ROOT / "plugin/README.md",
    ROOT / "plugin/skills/web-scraping/SKILL.md",
    ROOT / "benchmarks/interactive/README.md",
    ROOT / "benchmarks/scraping/README.md",
    ROOT / "docs/comparison.mdx",
)


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_matches_the_raw_artifacts() -> None:
    expected = runpy.run_path(str(SCRIPT))["render"]()
    assert expected == MANIFEST.read_text(encoding="utf-8")
    manifest = _manifest()
    assert manifest["schema"] == "openbrowser-public-numbers-v1"
    assert manifest["release_version"] == "0.1.209"
    assert manifest["measured_source_commit"] == "7b256677bb8e90cbfd6bd302e1230c5469cee2dd"
    assert manifest["release_source_commit"] == "7b256677"
    assert manifest["measured_dist_version"] == "0.1.209"
    assert manifest["native_dist_version"] == "0.1.209"
    assert manifest["native_binary_sha256"] == "55841ccc609f6b3055f2585730bc5de6d05ac03ff9e584257ae470199ac39e5f"
    assert manifest["native_wheel_sha256"] == "4f74c066c75c75b3fe5c98b60e247e5eb1846ad9b584b081f0ae15e9cebf5c69"
    assert manifest["browser"] == "Google Chrome for Testing 159.0.8154.59"
    assert manifest["artifact_hashes"]
    for name, relative in manifest["artifacts"].items():
        path = ROOT / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["artifact_hashes"][name]


def test_interactive_claims_match_the_manifest() -> None:
    manifest = _manifest()
    cold = manifest["interactive"]["cold"]
    warm = manifest["interactive"]["warm"]
    assert cold["collected_rows"] == 240
    assert cold["scored_rows"] == 200
    assert cold["scored_samples"] == 5
    assert cold["all_collected_ok"] is True
    assert warm["collected_rows"] == 192
    assert warm["scored_rows"] == 160
    assert warm["scored_samples"] == 5
    assert warm["all_collected_ok"] is True
    assert cold["group_wins"]["openbrowser-fast"]["p50_ms"] == {"wins": 21, "losses": 9, "groups": 30}
    assert cold["group_wins"]["openbrowser-fast"]["p95_ms"] == {"wins": 24, "losses": 6, "groups": 30}
    assert cold["group_wins"]["openbrowser-mcp-fast"]["p50_ms"] == {"wins": 28, "losses": 2, "groups": 30}
    assert cold["group_wins"]["openbrowser-mcp-fast"]["p95_ms"] == {"wins": 27, "losses": 3, "groups": 30}
    expected_cold_pairs = {
        "openbrowser-fast": {
            "agent-browser": 20,
            "browser-use": 19,
            "chrome-devtools-mcp": 25,
            "ego-lite": 25,
            "playwright-cli": 25,
            "playwright-mcp": 4,
        },
        "openbrowser-mcp-fast": {
            "agent-browser": 23,
            "browser-use": 23,
            "chrome-devtools-mcp": 25,
            "ego-lite": 25,
            "playwright-cli": 25,
            "playwright-mcp": 16,
        },
    }
    for arm, comparators in expected_cold_pairs.items():
        for comparator, wins in comparators.items():
            assert cold["pair_wins"][arm][comparator] == {"wins": wins, "pairs": 25}
    assert cold["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 2, "pairs": 25}
    assert cold["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 23, "pairs": 25}
    assert warm["group_wins"]["openbrowser-fast"]["p50_ms"] == {"wins": 24, "losses": 0, "groups": 24}
    assert warm["group_wins"]["openbrowser-fast"]["p95_ms"] == {"wins": 23, "losses": 1, "groups": 24}
    assert warm["group_wins"]["openbrowser-mcp-fast"]["p50_ms"] == {"wins": 24, "losses": 0, "groups": 24}
    assert warm["group_wins"]["openbrowser-mcp-fast"]["p95_ms"] == {"wins": 23, "losses": 1, "groups": 24}
    assert warm["pair_wins"]["openbrowser-fast"]["ego-lite"] == {"wins": 20, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-mcp-fast"]["ego-lite"] == {"wins": 20, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-fast"]["playwright-mcp"] == {"wins": 18, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-mcp-fast"]["playwright-mcp"] == {"wins": 18, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 6, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 14, "pairs": 20}


def test_resource_and_scraping_claims_match_the_manifest() -> None:
    manifest = _manifest()
    assert "cold_resources" not in manifest["interactive"]
    assert manifest["excluded_lanes"]["cold_interactive_resources"]["status"] == "excluded"
    warm_resources = manifest["interactive"]["warm_resources"]
    assert warm_resources["observations"] == 160
    for metric in ("rss_mib", "footprint_mib", "cpu_seconds"):
        for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
            assert warm_resources["pair_wins"][metric][arm]["ego-lite"] == {"wins": 20, "pairs": 20}
            assert warm_resources["pair_wins"][metric][arm]["playwright-mcp"]["pairs"] == 20
            assert warm_resources["median_group_wins"][metric][arm]["losses"] == 0
            assert warm_resources["maximum_group_wins"][metric][arm]["losses"] == 0
    scraping = manifest["scraping"]
    assert scraping["latency"]["rows"] == 400
    assert scraping["latency"]["all_ok"] is True
    pair_wins = scraping["latency"]["pair_wins"]
    for arm in ("openbrowser-full", "openbrowser-lightweight", "openbrowser-no-render"):
        for comparator in (
            "ego-lite",
            "firecrawl-local",
            "lightpanda",
            "playwright-cli",
            "playwright-mcp",
        ):
            expected_wins = 49 if (arm, comparator) == ("openbrowser-lightweight", "playwright-mcp") else 50
            assert pair_wins[arm][comparator] == {"wins": expected_wins, "pairs": 50}
    assert scraping["resources"]["rows"] == 200
    assert scraping["resources"]["all_ok"] is True
    assert scraping["resources"]["scoreboard_counts"] == {
        "cells": 225,
        "expected_cells": 225,
        "losses": 0,
        "unknowns": 0,
        "validation_errors": 0,
        "wins": 225,
    }
    assert scraping["resources"]["strict_scoreboard_counts"] == {
        "cells": 225,
        "expected_cells": 225,
        "losses": 0,
        "unknowns": 0,
        "validation_errors": 0,
        "wins": 225,
    }


def test_typing_budget_matches_the_manifest() -> None:
    manifest = _manifest()
    typing = manifest["typing"]
    budgets = json.loads((ROOT / "benchmarks/interactive/runtime-budgets.json").read_text())
    budget = budgets["budgets"]["typing_send_keys_n10"]
    assert typing["samples"] == 10
    assert typing["character_count"] == 23
    assert typing["paired"]["pairs"] == 10
    assert typing["paired"]["candidate_faster"] == 10
    assert typing["paired"]["baseline_faster"] == 0
    assert typing["candidate"]["p50_ms"] <= budget["p50_ms"]
    assert typing["candidate"]["p95_ms"] <= budget["p95_ms"]
    assert typing["candidate"]["p99_ms"] <= budget["p99_ms"]


def test_public_surfaces_use_the_current_version_and_date() -> None:
    manifest = _manifest()
    release = manifest["release_version"]
    updated = manifest["last_updated"]
    dated_surfaces = set(PUBLIC_SURFACES) - {ROOT / "plugin/skills/web-scraping/SKILL.md"}
    for path in PUBLIC_SURFACES:
        text = path.read_text(encoding="utf-8")
        assert release in text, path.relative_to(ROOT)
        assert "0.1.71" not in text, path.relative_to(ROOT)
        if path in dated_surfaces:
            assert updated in text, path.relative_to(ROOT)
        for stale_cohort in ("results-cold-seven-arm-2026-12-06", "results-warm-seven-arm-2026-12-06"):
            assert stale_cohort not in text, path.relative_to(ROOT)


def test_old_win_claims_are_gone() -> None:
    for path in PUBLIC_SURFACES:
        text = path.read_text(encoding="utf-8")
        for stale in (
            "OpenBrowser MCP wins 50 of 50 cold median and p95 groups. "
            "OpenBrowser CLI wins 25 of 25 median groups and 24 of 25 p95 groups.",
            "MCP wins the 50-pair OpenBrowser head-to-head 42 to 8.",
            "Both OpenBrowser surfaces win 50 of 50 median groups and 50 of 50 p95 groups.",
            "MCP wins the 50-pair OpenBrowser head-to-head 37 to 13.",
            "MCP wins 20 of 20 head-to-head pairs.",
            "CLI wins 20 of 20 pairs against each of the five other interfaces and 0 of 20 head-to-head pairs.",
            "49 of 50 p95 groups",
            "717 of 720",
            "OpenBrowser CLI holds the lowest cold p50 and p95 on `wizard`",
        ):
            assert stale not in text, (path.relative_to(ROOT), stale)


def test_headline_claims_name_the_current_measurements() -> None:
    headline = (
        "OpenBrowser MCP wins 28 of 30 cold median groups and 27 of 30 cold p95 groups. "
        "OpenBrowser CLI wins 21 of 30 median groups and 24 of 30 p95 groups."
    )
    pairs = "CLI wins 118 of 150 pairs against the six other interfaces; MCP wins 135 of 150."
    head_to_head = "MCP wins the 25-pair OpenBrowser head-to-head 23 to 2."
    readme = (ROOT / "README.md").read_text()
    assert "All 240 rows passed." in readme
    assert headline in readme
    assert pairs in readme
    assert head_to_head in readme
    comparison = (ROOT / "docs/comparison.mdx").read_text()
    assert "All 240 collected rows passed" in comparison
    assert headline in comparison
    assert pairs in comparison
    assert head_to_head in comparison
    plugin = (ROOT / "plugin/README.md").read_text()
    assert headline in plugin
    assert pairs in plugin
    assert "MCP wins the 25-pair head-to-head 23 to 2." in plugin
