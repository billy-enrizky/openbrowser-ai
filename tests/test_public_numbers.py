"""The public benchmark numbers have one checked-in source and no stale copies."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.154.json"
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
    assert manifest["release_version"] == "0.1.154"
    assert manifest["measured_source_commit"] == "3e46ee7ed52527c0b8ba444be4bc6215608758a3"
    assert manifest["release_source_commit"] == "3e46ee7e"
    assert manifest["measured_dist_version"] == "0.1.154"
    assert manifest["native_dist_version"] == "0.1.154"
    assert manifest["native_binary_sha256"] == "a29945d1a66740f45d01d420ebbe3c9f0ea5e8c49b9c88c674d71ca05c0174d6"
    assert manifest["native_wheel_sha256"] == "94c5331408276c9b2b36bec776940850f1e20fd9a88491b85664bd17bc855aa9"
    assert manifest["browser"] == "Google Chrome for Testing 159.0.8154.59"
    assert manifest["artifact_hashes"]
    for name, relative in manifest["artifacts"].items():
        path = ROOT / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["artifact_hashes"][name]


def test_interactive_claims_match_the_manifest() -> None:
    manifest = _manifest()
    cold = manifest["interactive"]["cold"]
    warm = manifest["interactive"]["warm"]
    assert cold["collected_rows"] == 385
    assert cold["scored_rows"] == 350
    assert cold["scored_samples"] == 10
    assert cold["all_collected_ok"] is True
    assert warm["collected_rows"] == 168
    assert warm["scored_rows"] == 140
    assert warm["all_collected_ok"] is True
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        assert cold["group_wins"][arm]["p50_ms"] == {"wins": 25, "losses": 0, "groups": 25}
        assert cold["group_wins"][arm]["p95_ms"] == {"wins": 25, "losses": 0, "groups": 25}
    expected_cold_pairs = {
        "openbrowser-fast": {
            "agent-browser": 50,
            "browser-use": 50,
            "chrome-devtools-mcp": 50,
            "playwright-cli": 50,
            "playwright-mcp": 48,
        },
        "openbrowser-mcp-fast": {
            "agent-browser": 50,
            "browser-use": 50,
            "chrome-devtools-mcp": 50,
            "playwright-cli": 50,
            "playwright-mcp": 49,
        },
    }
    for arm, comparators in expected_cold_pairs.items():
        for comparator, wins in comparators.items():
            assert cold["pair_wins"][arm][comparator] == {"wins": wins, "pairs": 50}
    assert cold["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 13, "pairs": 50}
    assert cold["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 37, "pairs": 50}
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        for statistic in ("p50_ms", "p95_ms"):
            assert warm["group_wins"][arm][statistic] == {"wins": 20, "losses": 0, "groups": 20}
        assert warm["pair_wins"][arm]["playwright-mcp"] == {"wins": 20, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 0, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 20, "pairs": 20}


def test_resource_and_scraping_claims_match_the_manifest() -> None:
    manifest = _manifest()
    assert "cold_resources" not in manifest["interactive"]
    assert manifest["excluded_lanes"]["cold_interactive_resources"]["status"] == "excluded"
    warm_resources = manifest["interactive"]["warm_resources"]
    assert warm_resources["observations"] == 140
    for metric in ("rss_mib", "footprint_mib", "cpu_seconds"):
        for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
            assert warm_resources["pair_wins"][metric][arm]["playwright-mcp"] == {"wins": 20, "pairs": 20}
            assert warm_resources["median_group_wins"][metric][arm]["losses"] == 0
            assert warm_resources["maximum_group_wins"][metric][arm]["losses"] == 0
    scraping = manifest["scraping"]
    assert scraping["latency"]["rows"] == 350
    assert scraping["latency"]["all_ok"] is True
    assert scraping["resources"]["rows"] == 175
    assert scraping["resources"]["all_ok"] is True
    assert scraping["resources"]["scoreboard_counts"] == {
        "cells": 180,
        "expected_cells": 180,
        "losses": 0,
        "unknowns": 0,
        "validation_errors": 0,
        "wins": 180,
    }
    assert scraping["resources"]["strict_scoreboard_counts"] == {
        "cells": 180,
        "expected_cells": 180,
        "losses": 0,
        "unknowns": 0,
        "validation_errors": 0,
        "wins": 180,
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
    dated_surfaces = set(PUBLIC_SURFACES) - {ROOT / "plugin/skills/web-scraping/SKILL.md"}
    for path in PUBLIC_SURFACES:
        text = path.read_text(encoding="utf-8")
        assert "0.1.154" in text, path.relative_to(ROOT)
        assert "0.1.71" not in text, path.relative_to(ROOT)
        if path in dated_surfaces:
            assert "December 13, 2026" in text, path.relative_to(ROOT)
        for stale_cohort in ("results-cold-seven-arm-2026-12-06", "results-warm-seven-arm-2026-12-06"):
            assert stale_cohort not in text, path.relative_to(ROOT)


def test_old_win_claims_are_gone() -> None:
    for path in PUBLIC_SURFACES:
        text = path.read_text(encoding="utf-8")
        for stale in (
            "49 of 50 p95 groups",
            "249 of 250 pairs",
            "598 of 600",
            "717 of 720",
            "OpenBrowser CLI holds the lowest cold p50 and p95 on `wizard`",
        ):
            assert stale not in text, (path.relative_to(ROOT), stale)


def test_headline_claims_name_the_current_measurements() -> None:
    readme = (ROOT / "README.md").read_text()
    assert "All 385 rows passed." in readme
    assert "Both OpenBrowser surfaces win 50 of 50 median groups and 50 of 50 p95 groups." in readme
    assert "CLI wins 248 of 250 sample pairs against the five other interfaces; MCP wins 249 of 250." in readme
    comparison = (ROOT / "docs/comparison.mdx").read_text()
    assert "All 385 collected rows passed" in comparison
    assert "Both OpenBrowser surfaces win 50 of 50 median groups and 50 of 50 p95 groups." in comparison
    assert "CLI wins 248 of 250 sample pairs against the five other interfaces; MCP wins 249 of 250." in comparison
