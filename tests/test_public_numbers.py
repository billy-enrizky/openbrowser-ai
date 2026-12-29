"""The public benchmark numbers have one checked-in source and no stale copies."""

from __future__ import annotations

import hashlib
import json
import re
import runpy
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.268.json"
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
    assert manifest["release_version"] == "0.1.268"
    assert manifest["measured_source_commit"] == "5cbb5269864e689add60bf4ada954b01b282fb0e"
    assert manifest["release_source_commit"] == "5cbb5269864e689add60bf4ada954b01b282fb0e"
    assert manifest["measured_dist_version"] == "0.1.268"
    assert manifest["native_dist_version"] == "0.1.268"
    assert "dev214" not in MANIFEST.read_text(encoding="utf-8")
    assert "g5cbb52698" not in MANIFEST.read_text(encoding="utf-8")
    assert manifest["native_binary_sha256"] == "f2e5887ba3b467e307e2a5da54c966696dcb2e9b7f3fd96acd131b12fa2ec0b7"
    assert "native_wheel_sha256" not in manifest
    assert manifest["browser"] == "Google Chrome for Testing 159.0.8154.112"
    assert manifest["excluded_lanes"] == {}
    assert manifest["artifact_hashes"]
    for name, relative in manifest["artifacts"].items():
        path = ROOT / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["artifact_hashes"][name]
    gate = manifest["gate"]
    assert gate["scope"] == "published"
    assert gate["required_p50_wins"] == 14
    assert gate["required_cold_resource_memory_wins"] == 5
    assert gate["p50_wins"] == 14
    assert gate["p95_wins"] == 14
    assert gate["p99_wins"] == 14
    assert gate["cold_resource_memory_wins"] == 5
    assert gate["winner_gate"] is True
    assert gate["cold_resource_gate"] is True
    assert gate["paired_interactive_comparators"] == [
        "agent-browser",
        "browser-use",
        "chrome-devtools-mcp",
        "playwright-cli",
        "playwright-mcp",
    ]
    assert gate["interactive_comparators"] == gate["paired_interactive_comparators"] + ["ego-lite"]
    assert gate["paired_scrape_comparators"] == [
        "firecrawl-local",
        "lightpanda",
        "playwright-cli",
        "playwright-mcp",
    ]
    assert gate["scrape_comparators"] == gate["paired_scrape_comparators"] + ["ego-lite"]
    assert "own_engine_comparators" not in gate
    assert "own_engine_reference_faster" not in gate


def test_manifest_is_the_eight_arm_cohort_with_ego_lite() -> None:
    manifest = _manifest()
    assert manifest["comparators"]["agent-browser"] == "agent-browser 0.45.1"
    assert manifest["comparators"]["browser-use"] == "browser-use 1.0.12 (browser-harness 0.1.16)"
    assert manifest["comparators"]["chrome-devtools-mcp"] == "1.17.0"
    assert manifest["comparators"]["ego-lite"] == "ego lite 0.6.5.36"
    assert manifest["comparators"]["playwright-cli"] == "0.1.27"
    assert manifest["comparators"]["playwright-mcp"] == "Version 0.0.88"
    assert manifest["comparators"]["firecrawl-local"] == "firecrawl-local 0.1.1"
    assert manifest["comparators"]["lightpanda"] == "lightpanda 1.0.11"
    assert manifest["comparators"]["openbrowser-fast"] == "0.1.268"
    assert manifest["comparators"]["openbrowser-mcp-fast"] == "0.1.268"
    raw = MANIFEST.read_text(encoding="utf-8").lower()
    for unseen in ("blood-browser", "bareweb"):
        assert unseen not in raw
    assert manifest["load"]["threshold_1min"] == 4.0
    assert manifest["load"]["peaks"] == {
        "cold": 1.796,
        "cold_resources": 2.81,
        "scrape_latency": 2.12060546875,
        "scrape_resources": 2.6572265625,
        "warm": 1.191,
        "warm_resources": 1.19,
    }
    assert max(manifest["load"]["peaks"].values()) <= 4.0
    retained = manifest["retained_prior_cohort"]["ego_lite"]
    assert retained == {
        "arm": "ego-lite",
        "cohort": "0.1.209",
        "lanes_not_measured": [],
        "lanes_retained": [
            "interactive_cold_latency",
            "interactive_cold_resources",
            "interactive_warm_latency",
            "interactive_warm_resources",
            "scraping_latency",
            "scraping_resources",
        ],
        "manifest": "benchmarks/public_numbers/openbrowser-0.1.209.json",
        "manifest_sha256": "4617614e62b3d31d7091b41135fbae24bd283e4f5ccb48e88986f08e92f445d7",
        "version": "0.6.5.36",
    }


def test_interactive_claims_match_the_manifest() -> None:
    manifest = _manifest()
    cold = manifest["interactive"]["cold"]
    warm = manifest["interactive"]["warm"]
    assert cold["collected_rows"] == 175
    assert cold["scored_rows"] == 175
    assert cold["scored_samples"] == 5
    assert cold["all_collected_ok"] is True
    assert warm["collected_rows"] == 140
    assert warm["scored_rows"] == 140
    assert warm["scored_samples"] == 5
    assert warm["all_collected_ok"] is True
    assert cold["task_failures"] == []
    assert warm["task_failures"] == []
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        assert cold["group_wins"][arm]["p50_ms"] == {"wins": 30, "losses": 0, "groups": 30}
        assert cold["group_wins"][arm]["p95_ms"] == {"wins": 30, "losses": 0, "groups": 30}
        assert warm["group_wins"][arm]["p50_ms"] == {"wins": 24, "losses": 0, "groups": 24}
        assert warm["group_wins"][arm]["p95_ms"] == {"wins": 24, "losses": 0, "groups": 24}
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        for comparator in ("agent-browser", "browser-use", "chrome-devtools-mcp", "playwright-cli", "playwright-mcp"):
            assert cold["pair_wins"][arm][comparator] == {"wins": 25, "pairs": 25}
            assert warm["pair_wins"][arm][comparator] == {"wins": 20, "pairs": 20}
        assert "ego-lite" not in cold["pair_wins"][arm]
        assert "ego-lite" not in warm["pair_wins"][arm]
    assert cold["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 19, "pairs": 25}
    assert cold["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 6, "pairs": 25}
    assert warm["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 3, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 17, "pairs": 20}
    assert cold["winners"] == {
        "auth:p50_ms": "openbrowser-mcp-fast",
        "auth:p95_ms": "openbrowser-fast",
        "download:p50_ms": "openbrowser-fast",
        "download:p95_ms": "openbrowser-fast",
        "modal:p50_ms": "openbrowser-fast",
        "modal:p95_ms": "openbrowser-mcp-fast",
        "tabs:p50_ms": "openbrowser-fast",
        "tabs:p95_ms": "openbrowser-fast",
        "wizard:p50_ms": "openbrowser-fast",
        "wizard:p95_ms": "openbrowser-mcp-fast",
    }
    assert warm["winners"] == {
        "download:p50_ms": "openbrowser-mcp-fast",
        "download:p95_ms": "openbrowser-mcp-fast",
        "modal:p50_ms": "openbrowser-mcp-fast",
        "modal:p95_ms": "openbrowser-mcp-fast",
        "tabs:p50_ms": "openbrowser-mcp-fast",
        "tabs:p95_ms": "openbrowser-mcp-fast",
        "wizard:p50_ms": "openbrowser-mcp-fast",
        "wizard:p95_ms": "openbrowser-fast",
    }
    assert set(cold["winners"]) == {f"{task}:{stat}" for task in cold["latency"] for stat in ("p50_ms", "p95_ms")}
    assert set(warm["winners"]) == {f"{task}:{stat}" for task in warm["latency"] for stat in ("p50_ms", "p95_ms")}
    for lane in (cold, warm):
        for task, cells in lane["latency"].items():
            assert "ego-lite" in cells, (task, "ego lite missing")
    assert cold["latency"]["wizard"]["ego-lite"] == {
        "p50_ms": 3330.138792,
        "p95_ms": 3816.898875,
        "p99_ms": 3816.898875,
    }
    assert warm["latency"]["wizard"]["ego-lite"] == {
        "p50_ms": 1492.875042,
        "p95_ms": 1856.997709,
        "p99_ms": 1856.997709,
    }


def test_resource_and_scraping_claims_match_the_manifest() -> None:
    manifest = _manifest()
    cold_resources = manifest["interactive"]["cold_resources"]
    assert cold_resources["observations"] == 175
    assert cold_resources["warmup_observations"] == 35
    assert cold_resources["terminal"]["valid"] is True
    assert cold_resources["terminal"]["cleanup_verified"] is True
    assert cold_resources["terminal"]["provenance_verified"] is True
    assert cold_resources["terminal"]["failures"] == 0
    warm_resources = manifest["interactive"]["warm_resources"]
    assert warm_resources["observations"] == 140
    assert warm_resources["warmup_observations"] == 0
    assert warm_resources["terminal"]["valid"] is True
    assert warm_resources["terminal"]["cleanup_verified"] is True
    assert warm_resources["terminal"]["provenance_verified"] is True
    assert warm_resources["terminal"]["failures"] == 0
    for metric in ("rss_mib", "cpu_seconds"):
        for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
            assert cold_resources["median_group_wins"][metric][arm] == {"wins": 30, "losses": 0, "groups": 30}
            assert cold_resources["maximum_group_wins"][metric][arm] == {"wins": 30, "losses": 0, "groups": 30}
            assert warm_resources["median_group_wins"][metric][arm] == {"wins": 24, "losses": 0, "groups": 24}
            expected_max = 23 if (metric == "cpu_seconds" and arm == "openbrowser-fast") else 24
            assert warm_resources["maximum_group_wins"][metric][arm] == {
                "wins": expected_max,
                "losses": 0,
                "groups": 24,
            }
    assert warm_resources["maximum_group_wins"]["cpu_seconds"]["openbrowser-fast"] == {
        "wins": 23,
        "losses": 0,
        "groups": 24,
    }
    assert cold_resources["ranges"]["openbrowser-fast"]["rss_mib"] == {
        "maximum": 1106.5703125,
        "median_max": 1025.15234375,
        "median_min": 974.45703125,
    }
    assert warm_resources["ranges"]["openbrowser-fast"]["rss_mib"] == {
        "maximum": 970.171875,
        "median_max": 964.1015625,
        "median_min": 955.8125,
    }
    assert "footprint_mib" not in cold_resources["summaries"]
    assert "footprint_mib" not in warm_resources["summaries"]
    assert sorted(cold_resources["summaries"]["rss_mib"]["auth"]) == [
        "agent-browser",
        "browser-use",
        "chrome-devtools-mcp",
        "ego-lite",
        "openbrowser-fast",
        "openbrowser-mcp-fast",
        "playwright-cli",
        "playwright-mcp",
    ]
    assert len(cold_resources["summaries"]["rss_mib"]["modal"]) == 8
    assert cold_resources["summaries"]["rss_mib"]["wizard"]["ego-lite"] == {
        "maximum": 1925.90625,
        "median": 1849.984375,
    }
    assert cold_resources["summaries"]["rss_mib"]["tabs"]["ego-lite"] == {
        "maximum": 2065.359375,
        "median": 1943.46875,
    }
    assert cold_resources["summaries"]["cpu_seconds"]["tabs"]["ego-lite"] == {
        "maximum": 6.529324201,
        "median": 5.478301903,
    }
    assert sorted(warm_resources["summaries"]["rss_mib"]["modal"]) == [
        "agent-browser",
        "browser-use",
        "chrome-devtools-mcp",
        "ego-lite",
        "openbrowser-fast",
        "openbrowser-mcp-fast",
        "playwright-cli",
        "playwright-mcp",
    ]

    scraping = manifest["scraping"]
    assert scraping["latency"]["rows"] == 175
    assert scraping["latency"]["all_ok"] is True
    assert scraping["latency"]["samples"] == 5
    assert scraping["latency"]["warmups"] == 1
    assert scraping["latency"]["winners"] == {
        "asset_heavy:p50_ms": "openbrowser-lightweight",
        "asset_heavy:p95_ms": "openbrowser-full",
        "js_list:p50_ms": "openbrowser-lightweight",
        "js_list:p95_ms": "openbrowser-full",
        "pagination:p50_ms": "openbrowser-full",
        "pagination:p95_ms": "openbrowser-lightweight",
        "static_article:p50_ms": "openbrowser-lightweight",
        "static_article:p95_ms": "openbrowser-full",
        "table:p50_ms": "openbrowser-full",
        "table:p95_ms": "openbrowser-full",
    }
    for arm in ("openbrowser-full", "openbrowser-lightweight", "openbrowser-no-render"):
        for comparator in ("firecrawl-local", "lightpanda", "playwright-cli", "playwright-mcp"):
            expected_wins = 24 if (arm, comparator) == ("openbrowser-no-render", "firecrawl-local") else 25
            assert scraping["latency"]["pair_wins"][arm][comparator] == {
                "wins": expected_wins,
                "pairs": 25,
            }
        assert "ego-lite" not in scraping["latency"]["pair_wins"][arm]
        assert scraping["latency"]["group_wins"][arm]["p50_ms"] == {"wins": 25, "losses": 0, "groups": 25}
        assert scraping["latency"]["group_wins"][arm]["p95_ms"] == {"wins": 25, "losses": 0, "groups": 25}
    assert scraping["latency"]["latency"]["static_article"]["ego-lite"] == {
        "p50_ms": 583.77,
        "p95_ms": 721.657,
    }
    assert scraping["resources"]["rows"] == 175
    assert scraping["resources"]["all_ok"] is True
    assert scraping["resources"]["scoreboard_counts"] == {
        "cells": 300,
        "wins": 289,
        "losses": 0,
        "ties": 11,
        "unknowns": 0,
        "validation_errors": 0,
    }
    assert scraping["resources"]["paired_scoreboard_counts"] == {
        "cells": 240,
        "wins": 229,
        "losses": 0,
        "ties": 11,
        "unknowns": 0,
        "validation_errors": 0,
    }
    assert scraping["resources"]["openbrowser_service_rss_mb"] == {
        "median_max": 4.594,
        "median_min": 3.973,
        "sample_maximum": 4.594,
    }
    assert scraping["resources"]["openbrowser_service_cpu_ms"] == {
        "median_max": 10.0,
        "median_min": 0.0,
        "sample_maximum": 10.0,
    }
    assert scraping["resources"]["memory"]["asset_heavy"] == {
        "ego-lite": 1673.234,
        "firecrawl-local": 3057.379,
        "lightpanda": 229.074,
        "openbrowser-full": 4.594,
        "openbrowser-lightweight": 4.582,
        "openbrowser-no-render": 4.582,
        "playwright-cli": 1431.637,
        "playwright-mcp": 1439.461,
    }
    assert "lightpanda_strict_rss_mb" not in scraping["resources"]
    assert "strict_scoreboard_counts" not in scraping["resources"]


def test_retained_typing_block_is_bound_to_the_prior_cohort() -> None:
    typing = _manifest()["retained_prior_cohort"]["typing_send_keys"]
    assert typing["cohort"] == "0.1.209"
    assert typing["samples"] == 10
    assert typing["character_count"] == 23
    assert typing["paired"]["pairs"] == 10
    assert typing["paired"]["candidate_faster"] == 10
    assert typing["paired"]["baseline_faster"] == 0


TOC_BLOCK = re.compile(r"<!-- toc:start -->.*?<!-- toc:end -->", re.S)


def _current_surface_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if path == ROOT / "benchmarks/interactive/README.md":
        text = TOC_BLOCK.sub("", text)
        text = re.sub(r"### 2\.5\..*?(?=## 3\. )", "", text, flags=re.S)
        text = re.sub(r"### 3\.4\..*?(?=## 4\. )", "", text, flags=re.S)
    elif path == ROOT / "benchmarks/scraping/README.md":
        text = TOC_BLOCK.sub("", text)
        text = re.sub(r"### 2\.3\..*?(?=## 3\. )", "", text, flags=re.S)
    return text


EGO_SPECIAL_PHRASES = (
    "retained from the `0.1.209` cohort",
    "retained `0.1.209` rows",
    "visible desktop app in the retained",
    "ego lite has no paired sample ledger",
    "no ego lite row",
    "does not re-run ego lite",
    "five paired comparators and ego lite",
    "five paired comparators ",
    "seven Chromium harness arms",
    "seven Chromium interfaces",
    "including ego lite",
    "ego lite as an ordinary",
    "ego lite is the eighth interface",
    "ordinary comparator",
    "ordinary vendor",
)


def test_public_surfaces_quote_the_current_release_and_include_ego_lite() -> None:
    for path in PUBLIC_SURFACES:
        flat = " ".join(_current_surface_text(path).split())
        assert "ego lite" in flat.lower(), path
        assert "0.6.5.36" in flat, path
        for banned in ("dev214", "g5cbb52698", "blood-browser", "bareweb", "own-engine"):
            assert banned not in flat.lower(), (path, banned)
        for phrase in EGO_SPECIAL_PHRASES:
            assert phrase not in flat.lower(), (path, phrase)
        for stale in ("0.1.209", "0.1.189"):
            hits = [
                sentence
                for sentence in re.split(r"(?<=[.!?])\s+", flat)
                if stale in sentence and "retain" not in sentence.lower()
            ]
            assert not hits, (path, stale, hits[:2])
        for sentence in re.split(r"(?<=[.!?])\s+", flat):
            lowered = sentence.lower()
            if "ego lite" in lowered:
                assert "0.1.209" not in sentence, (path, sentence)
                assert "retain" not in lowered, (path, sentence)
    for path in (
        ROOT / "README.md",
        ROOT / "plugin/README.md",
        ROOT / "benchmarks/interactive/README.md",
        ROOT / "docs/comparison.mdx",
    ):
        flat = " ".join(_current_surface_text(path).split())
        assert "over six paired comparators, with 125 scored pairs" in flat, path


HOST_GROUPS = ("interactive", "scraping")


def _host_fingerprint(host: dict) -> str:
    canonical = json.dumps(
        {"machine": host["machine"], "platform": host["platform"], "python": host["python"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _host_binding_errors(manifest: dict) -> list[str]:
    hosts = manifest.get("hosts")
    if not isinstance(hosts, dict):
        return ["hosts_missing"]
    errors: list[str] = []
    if set(hosts) != set(HOST_GROUPS):
        errors.append("host_groups_mismatch")
    for name in HOST_GROUPS:
        host = hosts.get(name)
        if not isinstance(host, dict):
            errors.append(f"host_missing:{name}")
            continue
        missing = [
            key
            for key in ("platform", "machine", "python", "fingerprint_sha256")
            if not isinstance(host.get(key), str) or not host[key].strip()
        ]
        if missing:
            errors.extend(f"host_field_missing:{name}:{key}" for key in missing)
            continue
        if host["fingerprint_sha256"] != _host_fingerprint(host):
            errors.append(f"host_fingerprint_mismatch:{name}")
    return errors


def test_manifest_carries_recomputed_host_binding() -> None:
    manifest = _manifest()
    assert _host_binding_errors(manifest) == []
    hosts = manifest["hosts"]

    warm = json.loads((ROOT / manifest["artifacts"]["interactive_warm_summary"]).read_text(encoding="utf-8"))
    arms = warm["environment"]["arms"]
    assert {arm["platform"] for arm in arms.values()} == {hosts["interactive"]["platform"]}
    assert {arm["machine"] for arm in arms.values()} == {hosts["interactive"]["machine"]}

    cold_row = json.loads(
        (ROOT / manifest["artifacts"]["interactive_cold_resources"]).read_text(encoding="utf-8").splitlines()[0]
    )
    warm_row = json.loads(
        (ROOT / manifest["artifacts"]["interactive_warm_resources"]).read_text(encoding="utf-8").splitlines()[0]
    )
    assert cold_row["platform"] == warm_row["platform"] == hosts["interactive"]["platform"]
    assert cold_row["python"] == warm_row["python"] == hosts["interactive"]["python"]

    for key in ("scraping_latency", "scraping_resources"):
        environment = json.loads((ROOT / manifest["artifacts"][key]).read_text(encoding="utf-8"))["environment"]
        assert environment["platform"] == hosts["scraping"]["platform"]
        assert environment["machine"] == hosts["scraping"]["machine"]
        assert environment["python"] == hosts["scraping"]["python"]


def test_host_binding_gate_fails_closed_on_missing_or_mutated_hosts() -> None:
    manifest = _manifest()
    without_hosts = {key: value for key, value in manifest.items() if key != "hosts"}
    assert _host_binding_errors(without_hosts) == ["hosts_missing"]

    mutated = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mutated["hosts"]["interactive"]["fingerprint_sha256"] = "0" * 64
    assert _host_binding_errors(mutated) == ["host_fingerprint_mismatch:interactive"]

    for group in HOST_GROUPS:
        empty = json.loads(MANIFEST.read_text(encoding="utf-8"))
        empty["hosts"][group]["platform"] = ""
        assert _host_binding_errors(empty) == [f"host_field_missing:{group}:platform"]


def test_ego_lite_cold_resources_come_from_the_raw_artifact() -> None:
    manifest = _manifest()
    path = ROOT / manifest["artifacts"]["retained_ego_lite_cold_resources"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = [row for row in rows if row.get("record_type") == "sample" and row.get("arm") == "ego-lite"]
    assert len(samples) == 25
    assert {row["sample"] for row in samples} == {0, 1, 2, 3, 4}
    eligible = [row for row in samples if row.get("resource_ok") is True]
    assert len(eligible) == 24
    assert len([row for row in eligible if row["task"] == "tabs"]) == 4
    summaries = manifest["interactive"]["cold_resources"]["summaries"]
    for task in ("wizard", "modal", "download", "tabs", "auth"):
        rss = [row["resources"]["peak_tree_rss_bytes"] / (1024 * 1024) for row in eligible if row["task"] == task]
        cpu = [row["resources"]["observed_tree_cpu_seconds"] for row in eligible if row["task"] == task]
        assert summaries["rss_mib"][task]["ego-lite"] == {
            "median": statistics.median(rss),
            "maximum": max(rss),
        }
        assert summaries["cpu_seconds"][task]["ego-lite"] == {
            "median": statistics.median(cpu),
            "maximum": max(cpu),
        }
