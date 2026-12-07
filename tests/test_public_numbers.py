"""The public benchmark numbers have one checked-in source and no stale copies."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.71.json"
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
    assert manifest["release_version"] == "0.1.71"
    assert manifest["measured_source_commit"] == "1a5d0f6f34d2f192f32aabf1d743325c094ae71e"
    assert manifest["release_source_commit"] == "bf0bd90b1049e82e59fac3357b182f0a4a0a30f8"
    assert manifest["browser"] == "Google Chrome for Testing 159.0.8154.6"
    assert manifest["artifact_hashes"]
    for name, relative in manifest["artifacts"].items():
        path = ROOT / relative
        import hashlib

        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["artifact_hashes"][name]


def test_interactive_claims_match_the_manifest() -> None:
    manifest = _manifest()
    cold = manifest["interactive"]["cold"]
    warm = manifest["interactive"]["warm"]
    assert cold["collected_rows"] == 210
    assert cold["scored_rows"] == 175
    assert cold["all_collected_ok"] is True
    assert warm["collected_rows"] == 168
    assert warm["scored_rows"] == 140
    assert warm["all_collected_ok"] is True
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        for statistic in ("p50_ms", "p95_ms"):
            assert cold["group_wins"][arm][statistic] == {"wins": 25, "losses": 0, "groups": 25}
        for comparator in (
            "agent-browser",
            "browser-use",
            "chrome-devtools-mcp",
            "playwright-cli",
            "playwright-mcp",
        ):
            assert cold["pair_wins"][arm][comparator] == {"wins": 25, "pairs": 25}
    assert warm["group_wins"]["openbrowser-mcp-fast"]["p50_ms"] == {"wins": 20, "losses": 0, "groups": 20}
    assert warm["group_wins"]["openbrowser-mcp-fast"]["p95_ms"] == {"wins": 20, "losses": 0, "groups": 20}
    assert warm["group_wins"]["openbrowser-fast"]["p50_ms"] == {"wins": 19, "losses": 1, "groups": 20}
    assert warm["group_wins"]["openbrowser-fast"]["p95_ms"] == {"wins": 17, "losses": 3, "groups": 20}
    assert warm["pair_wins"]["openbrowser-fast"]["playwright-mcp"] == {"wins": 13, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-mcp-fast"]["playwright-mcp"] == {"wins": 20, "pairs": 20}


def test_resource_and_scraping_claims_match_the_manifest() -> None:
    manifest = _manifest()
    assert "cold_resources" not in manifest["interactive"]
    assert manifest["excluded_lanes"]["cold_interactive_resources"]["status"] == "excluded"
    warm_resources = manifest["interactive"]["warm_resources"]
    assert warm_resources["observations"] == 168
    for lane in (warm_resources,):
        for metric in ("rss_mib", "footprint_mib", "cpu_seconds"):
            assert (
                lane["pair_wins"][metric]["openbrowser-fast"]["playwright-mcp"]["wins"]
                == lane["pair_wins"][metric]["openbrowser-fast"]["playwright-mcp"]["pairs"]
            )
            for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
                assert lane["median_group_wins"][metric][arm]["losses"] == 0
                assert lane["maximum_group_wins"][metric][arm]["losses"] == 0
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
        assert "0.1.71" in text, path.relative_to(ROOT)
        assert "0.1.65" not in text, path.relative_to(ROOT)
        if path in dated_surfaces:
            assert "December 7, 2026" in text, path.relative_to(ROOT)
        for stale_cohort in ("results-cold-seven-arm-2026-12-06", "results-warm-seven-arm-2026-12-06"):
            assert stale_cohort not in text, path.relative_to(ROOT)


def test_old_win_claims_are_gone() -> None:
    for path in PUBLIC_SURFACES:
        text = path.read_text(encoding="utf-8")
        for stale in (
            "199 of 200",
            "23 to 2",
            "lowest p50 and p95 on all five tasks",
            "40 of 40 median groups and 40 of 40 p95 groups",
        ):
            assert stale not in text, (path.relative_to(ROOT), stale)


def test_headline_claims_name_the_current_measurements() -> None:
    readme = (ROOT / "README.md").read_text()
    assert "MCP has the lowest p50 on four tasks and the lowest p95 on all five." in readme
    assert "CLI wins 93 of 100 pairs against the five other interfaces and 36 of 40 groups." in readme
    comparison = (ROOT / "docs/comparison.mdx").read_text()
    assert "MCP holds the lowest cold p50 on four tasks and the lowest p95 on all five." in comparison
    assert "OpenBrowser CLI wins 93 of 100 pairs and 36 of 40 p50 and p95 groups." in comparison
