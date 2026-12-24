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


def test_install_guides_do_not_claim_a_stale_version() -> None:
    for name in (".codex/INSTALL.md", ".opencode/INSTALL.md"):
        assert "OpenBrowser `0.1.71`" not in (ROOT / name).read_text(encoding="utf-8"), name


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
    pairs = "CLI wins 118 of 150 pairs against the six other interfaces; MCP wins 137 of 150."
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


def test_current_comparison_prose_matches_the_manifest() -> None:
    manifest = _manifest()
    cold = manifest["interactive"]["cold"]
    warm = manifest["interactive"]["warm"]
    comparators = (
        "agent-browser",
        "browser-use",
        "chrome-devtools-mcp",
        "ego-lite",
        "playwright-cli",
        "playwright-mcp",
    )

    def total(lane, arm):
        return sum(lane["pair_wins"][arm][comparator]["wins"] for comparator in comparators)

    cold_cli = total(cold, "openbrowser-fast")
    cold_mcp = total(cold, "openbrowser-mcp-fast")
    warm_cli = total(warm, "openbrowser-fast")
    warm_mcp = total(warm, "openbrowser-mcp-fast")
    mcp_20 = sum(1 for comparator in comparators if warm["pair_wins"]["openbrowser-mcp-fast"][comparator]["wins"] == 20)
    cli_20 = sum(1 for comparator in comparators if warm["pair_wins"]["openbrowser-fast"][comparator]["wins"] == 20)
    mcp_playwright = warm["pair_wins"]["openbrowser-mcp-fast"]["playwright-mcp"]["wins"]
    cli_agent = warm["pair_wins"]["openbrowser-fast"]["agent-browser"]["wins"]
    cli_playwright = warm["pair_wins"]["openbrowser-fast"]["playwright-mcp"]["wins"]
    assert (cold_cli, cold_mcp) == (118, 137)
    assert (warm_cli, warm_mcp) == (117, 118)
    assert (mcp_20, cli_20, mcp_playwright, cli_agent, cli_playwright) == (5, 4, 18, 19, 18)

    text = (ROOT / "docs/comparison.mdx").read_text(encoding="utf-8")
    assert f"CLI wins {cold_cli} of 150 pairs against the six other interfaces; MCP wins {cold_mcp} of 150." in text
    assert (
        f"MCP wins 20 of 20 pairs against {'five' if mcp_20 == 5 else mcp_20} comparators and "
        f"{mcp_playwright} of 20 against Playwright MCP" in text
    )
    assert (
        f"CLI wins 20 of 20 pairs against {'four' if cli_20 == 4 else cli_20} comparators, "
        f"{cli_agent} of 20 against agent-browser, {cli_playwright} of 20 against Playwright MCP" in text
    )

    mcp_claim = (
        f"MCP wins 20 of 20 pairs against {'five' if mcp_20 == 5 else mcp_20} comparators and "
        f"{mcp_playwright} of 20 against Playwright MCP"
    )
    cli_claim = (
        f"CLI wins 20 of 20 pairs against {'four' if cli_20 == 4 else cli_20} comparators, "
        f"{cli_agent} of 20 against agent-browser, {cli_playwright} of 20 against Playwright MCP"
    )
    for name in ("README.md", "plugin/README.md", "benchmarks/interactive/README.md"):
        surface = (ROOT / name).read_text(encoding="utf-8")
        assert f"MCP wins {cold_mcp} of 150" in surface, name
        assert mcp_claim in surface, name
        assert cli_claim in surface, name

    for metric in ("p50_ms", "p95_ms"):
        for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
            wins = warm["group_wins"][arm][metric]["wins"]
            groups = warm["group_wins"][arm][metric]["groups"]
            assert (wins, groups) == ((24, 24) if metric == "p50_ms" else (23, 24))
    assert "Both surfaces win 24 of 24 warm p50 groups and 23 of 24 warm p95 groups." in text

    scraping = manifest["scraping"]["latency"]
    group_wins = sum(value["wins"] for arm in scraping["group_wins"].values() for value in arm.values())
    group_total = sum(value["groups"] for arm in scraping["group_wins"].values() for value in arm.values())
    pair_wins = sum(value["wins"] for comps in scraping["pair_wins"].values() for value in comps.values())
    pair_total = sum(value["pairs"] for comps in scraping["pair_wins"].values() for value in comps.values())
    assert (group_wins, group_total) == (150, 150)
    assert (pair_wins, pair_total) == (749, 750)
    assert (
        f"OpenBrowser wins {group_wins // 2} of {group_total // 2} p50 groups and "
        f"{group_wins // 2} of {group_total // 2} p95 groups." in text
    )
    assert f"It wins {pair_wins} of {pair_total} pairs against the five other scraping interfaces" in text

    scoreboard = manifest["scraping"]["resources"]["scoreboard_counts"]
    assert scoreboard["wins"] == scoreboard["cells"] == 225
    assert (
        f"OpenBrowser wins {scoreboard['wins']} of {scoreboard['cells']} published cells and "
        f"{scoreboard['wins']} of {scoreboard['cells']} strict cells." in text
    )

    resources = manifest["interactive"]["warm_resources"]
    for metric in ("rss_mib", "footprint_mib", "cpu_seconds"):
        for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
            for kind in ("median_group_wins", "maximum_group_wins"):
                value = resources[kind][metric][arm]
                assert value["wins"] == value["groups"] == 24
    wins = {
        metric: sum(
            resources["pair_wins"][metric][arm][comparator]["wins"]
            for arm in ("openbrowser-fast", "openbrowser-mcp-fast")
            for comparator in comparators
        )
        for metric in ("rss_mib", "footprint_mib", "cpu_seconds")
    }
    per_metric_total = 2 * len(comparators) * 20
    total = 3 * per_metric_total
    assert wins == {"rss_mib": 240, "footprint_mib": 240, "cpu_seconds": 234}
    assert per_metric_total == 240
    assert total == 720
    summary = (
        f"Across the three metrics they win {sum(wins.values())} of {total} pairs: "
        f"RSS {wins['rss_mib']} of 240, footprint {wins['footprint_mib']} of 240, "
        f"and CPU {wins['cpu_seconds']} of 240."
    )
    for name in ("README.md", "plugin/README.md", "docs/comparison.mdx"):
        assert summary in (ROOT / name).read_text(encoding="utf-8"), name
    assert (
        "Both surfaces win 24 of 24 median groups and 24 of 24 maximum groups for each of RSS, footprint, and CPU."
        in text
    )
    pair_claim = (
        f"That is {sum(wins.values())} of {total} pairs across the three metrics: "
        f"RSS {wins['rss_mib']} of 240, footprint {wins['footprint_mib']} of 240, "
        f"and CPU {wins['cpu_seconds']} of 240."
    )
    assert pair_claim in text


def test_current_comparison_artifact_details_match_the_raw_data() -> None:
    manifest = _manifest()
    text = (ROOT / "docs/comparison.mdx").read_text(encoding="utf-8")

    def quoted(values):
        parts = [f"`{value:.3f}`" for value in values]
        return ", ".join(parts[:-1]) + f", and {parts[-1]}"

    cold_meta = json.loads((ROOT / manifest["artifacts"]["interactive_cold_meta"]).read_text(encoding="utf-8"))
    assert f"Host load was {quoted(cold_meta['load_before'])} at lane start" in text
    assert f"{quoted(cold_meta['load_after'])} at the end" in text

    warm_summary = json.loads((ROOT / manifest["artifacts"]["interactive_warm_summary"]).read_text(encoding="utf-8"))
    warm_environment = warm_summary["environment"]
    warm_before = quoted(warm_environment["load_before"])
    warm_after = quoted(warm_environment["load_after"])
    interactive_readme = (ROOT / "benchmarks/interactive/README.md").read_text(encoding="utf-8")
    for surface in (text, interactive_readme):
        assert f"Host load was {warm_before} at warmup" in surface
        assert f"{warm_after} at the end." in surface
        assert f"Host load was {quoted(cold_meta['load_before'])} at lane start" in surface

    latency_raw = ROOT / manifest["artifacts"]["scraping_latency_raw"]
    latency_lines = [line for line in latency_raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    run = json.loads(latency_lines[0])["environment"]
    assert f"Host load was {quoted(run['load_average_start'])} at lane start" in text
    assert f"{quoted(run['load_average_end'])} at the end" in text

    samples = [json.loads(line) for line in latency_lines[1:]]
    requests = {}
    for arm in (
        "openbrowser-full",
        "openbrowser-lightweight",
        "openbrowser-no-render",
        "firecrawl-local",
        "playwright-cli",
        "playwright-mcp",
        "ego-lite",
        "lightpanda",
    ):
        values = [
            row["requests"]
            for row in samples
            if row.get("task") == "asset_heavy" and row.get("arm") == arm and row.get("ok")
        ]
        requests[arm] = sum(values) / len(values)
    assert round(requests["openbrowser-full"], 1) == 23.5
    assert round(requests["openbrowser-lightweight"], 1) == 3.2
    assert round(requests["openbrowser-no-render"], 1) == 1.1
    assert round(requests["firecrawl-local"], 1) == 24.0
    assert round(requests["playwright-cli"], 1) == 24.0
    assert round(requests["playwright-mcp"], 1) == 24.0
    assert round(requests["ego-lite"], 1) == 24.0
    assert round(requests["lightpanda"], 1) == 1.0
    request_claim = (
        "The OpenBrowser full mode averaged 23.5 requests, lightweight 3.2, and no-render 1.1. "
        "Firecrawl Local, both Playwright arms, and ego lite averaged 24.0; Lightpanda averaged 1.0."
    )
    assert request_claim in text

    resources = json.loads((ROOT / manifest["artifacts"]["scraping_resources"]).read_text(encoding="utf-8"))
    groups = resources["groups"]
    openbrowser = [group for group in groups if group["arm"].startswith("openbrowser-")]
    firecrawl = [group for group in groups if group["arm"] == "firecrawl-local"]
    lightpanda = [group for group in groups if group["arm"] == "lightpanda"]

    def fmt(value):
        return f"{value:,.3f}"

    ob_rss_min = fmt(min(group["service_tree_rss_mb_p50"] for group in openbrowser))
    ob_rss_max = fmt(max(group["service_tree_rss_mb_max"] for group in openbrowser))
    ob_cpu_min = fmt(min(group["service_tree_cpu_ms_p50"] for group in openbrowser))
    ob_cpu_max = fmt(max(group["service_tree_cpu_ms_p50"] for group in openbrowser))
    fc_rss_min = fmt(min(group["service_tree_rss_mb_p50"] for group in firecrawl))
    fc_rss_max = fmt(max(group["service_tree_rss_mb_max"] for group in firecrawl))
    service_claim = (
        f"OpenBrowser service-tree RSS spans a `{ob_rss_min} MiB` task median to a `{ob_rss_max} MiB` sample maximum. "
        f"OpenBrowser service-tree CPU is `{ob_cpu_min}` to `{ob_cpu_max} ms` median. "
        f"Firecrawl Local service-tree RSS spans a `{fc_rss_min} MiB` task median "
        f"to a `{fc_rss_max} MiB` sample maximum."
    )
    assert service_claim in text
    assert len(openbrowser) == 15
    assert len(firecrawl) == 5
    assert {group["primary_rss_mb_p50"] for group in lightpanda} == {201.0}

    strict = json.loads((ROOT / manifest["artifacts"]["scraping_lightpanda_strict"]).read_text(encoding="utf-8"))
    strict_groups = strict["groups"]
    strict_claim = (
        f"The audit reports `{fmt(min(group['rss_median'] for group in strict_groups))}` to "
        f"`{fmt(max(group['rss_median'] for group in strict_groups))} MiB` median RSS across the five tasks, "
        f"a `{fmt(max(group['rss_max'] for group in strict_groups))} MiB` sample maximum, and "
        f"`{fmt(min(group['cpu_median'] for group in strict_groups))}` to "
        f"`{fmt(max(group['cpu_median'] for group in strict_groups))} ms` median CPU. "
        f"The published Lightpanda RSS is `201.0 MiB`."
    )
    assert strict_claim in text
    assert len(strict_groups) == 5

    assert "Collapsing those labels gives 75 of 75 unique-path comparisons." in text
    assert (
        "The other 180 comparisons and all OpenBrowser values remain from the main run. "
        "Under that strict substitution OpenBrowser also wins 225 of 225 comparisons." in text
    )

    scoreboard = manifest["scraping"]["resources"]["scoreboard_counts"]
    plugin = (ROOT / "plugin/README.md").read_text(encoding="utf-8")
    assert (
        "All 400 measured samples passed. OpenBrowser wins 75 of 75 p50 groups, "
        "75 of 75 p95 groups, and 749 of 750 paired samples; the one loss is an "
        "OpenBrowser lightweight pair against Playwright MCP." in plugin
    )
    assert (
        "Each OpenBrowser mode wins at least 49 of 50 pairs against Firecrawl Local, "
        "Playwright MCP, Lightpanda, Playwright CLI, and ego lite." in plugin
    )
    assert f"OpenBrowser wins {scoreboard['wins']} of {scoreboard['cells']} published cells" in plugin
    assert (
        "The scoreboard contains 75 of 75 RSS median comparisons, 75 of 75 RSS maximum comparisons, "
        "and 75 of 75 CPU median comparisons. Every one of the 200 resource rows passed its exact oracle." in plugin
    )
    assert "Collapsing those labels gives 75 of 75 unique-path comparisons." in plugin
    assert service_claim in plugin
    assert "`25.734` to `27.703 MiB`" in plugin
    assert "a `28.094 MiB` sample maximum" in plugin
    assert "The published Lightpanda RSS is `201.0 MiB`." in plugin

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        f"OpenBrowser service-tree RSS spans a `{ob_rss_min} MiB` task median "
        f"to a `{ob_rss_max} MiB` sample maximum." in readme
    )
    assert (
        f"Lightpanda 1.0.9 strict child RSS has a "
        f"`{fmt(min(group['rss_median'] for group in strict_groups))}` to "
        f"`{fmt(max(group['rss_median'] for group in strict_groups))} MiB` median range "
        f"and a `{fmt(max(group['rss_max'] for group in strict_groups))} MiB` sample maximum." in readme
    )
    assert (
        "Playwright MCP service-tree RSS spans a `772.000 MiB` task median to a "
        "`895.922 MiB` sample maximum; Playwright CLI spans `676.203` to `886.922 MiB`." in readme
    )
