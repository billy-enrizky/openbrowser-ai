"""The public benchmark numbers have one checked-in source and no stale copies."""

from __future__ import annotations

import hashlib
import json
import re
import runpy
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.273.json"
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
    assert manifest["release_version"] == "0.1.273"
    assert manifest["measured_source_commit"] == "5b605746235f06eb3ff2312b4a397307f76c895c"
    assert manifest["release_source_commit"] == "5b605746235f06eb3ff2312b4a397307f76c895c"
    assert manifest["measured_dist_version"] == "0.1.273"
    assert manifest["native_dist_version"] == "0.1.273"
    assert "dev220" not in MANIFEST.read_text(encoding="utf-8")
    assert "g5b6057462" not in MANIFEST.read_text(encoding="utf-8")
    assert manifest["native_binary_sha256"] == "6c9aaf1b53b1cc1ad528c8d9a4f35bbb99b47e24f3cf66239b96051ed14e0a8e"
    assert "native_wheel_sha256" not in manifest
    assert manifest["browser"] == "Google Chrome for Testing 159.0.8154.112"
    assert manifest["excluded_lanes"] == {}
    assert manifest["artifact_hashes"]
    for name, relative in manifest["artifacts"].items():
        path = ROOT / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["artifact_hashes"][name]
    gate = manifest["gate"]
    assert gate["scope"] == "matrix"
    assert gate["required_p50_wins"] == 14
    assert gate["required_cold_resource_memory_wins"] == 5
    assert gate["matrix_p50_wins"] == 14
    assert gate["matrix_p95_wins"] == 14
    assert gate["matrix_p99_wins"] == 14
    assert gate["matrix_cold_resource_memory_wins"] == 5
    assert gate["all_arm_p50_wins"] == 12
    assert gate["all_arm_p95_wins"] == 11
    assert gate["all_arm_p99_wins"] == 11
    assert gate["all_arm_cold_resource_memory_wins"] == 4
    assert gate["winner_gate"] is True
    assert gate["cold_resource_gate"] is True
    assert gate["matrix_interactive_comparators"] == [
        "agent-browser",
        "browser-use",
        "chrome-devtools-mcp",
        "playwright-cli",
        "playwright-mcp",
    ]
    assert gate["matrix_scrape_comparators"] == [
        "firecrawl-local",
        "lightpanda",
        "playwright-cli",
        "playwright-mcp",
    ]
    assert gate["own_engine_comparators"] == ["blood-browser", "bareweb"]
    assert gate["own_engine_reference_faster"] == [
        {
            "arm": "bareweb",
            "arm_value": 161.108098,
            "lane": "cold",
            "metric": "p50_ms",
            "openbrowser_best_arm": "openbrowser-fast",
            "openbrowser_best_value": 175.971592,
            "task": "modal",
        },
        {
            "arm": "bareweb",
            "arm_value": 157.910841,
            "lane": "warm",
            "metric": "p50_ms",
            "openbrowser_best_arm": "openbrowser-mcp-fast",
            "openbrowser_best_value": 166.648549,
            "task": "modal",
        },
        {
            "arm": "bareweb",
            "arm_value": 35.4375,
            "lane": "cold_resources",
            "metric": "median_rss_mib",
            "openbrowser_best_arm": "openbrowser-mcp-fast",
            "openbrowser_best_value": 58.671875,
            "task": "modal",
        },
    ]


def test_manifest_is_the_nine_arm_cohort_with_ego_lite() -> None:
    manifest = _manifest()
    assert manifest["comparators"]["agent-browser"] == "agent-browser 0.45.1"
    assert manifest["comparators"]["browser-use"] == "browser-use 1.0.12 (browser-harness 0.1.16)"
    assert manifest["comparators"]["chrome-devtools-mcp"] == "1.17.0"
    assert manifest["comparators"]["ego-lite"] == "ego lite 0.6.5.36"
    assert manifest["comparators"]["playwright-cli"] == "0.1.27"
    assert manifest["comparators"]["playwright-mcp"] == "Version 0.0.88"
    assert manifest["comparators"]["firecrawl-local"] == "firecrawl-local 0.1.1"
    assert manifest["comparators"]["lightpanda"] == "lightpanda 1.0.11"
    assert manifest["comparators"]["blood-browser"] == "blood-browser 0.1.12"
    assert manifest["comparators"]["bareweb"] == "bareweb 0.1.0"
    assert manifest["comparators"]["openbrowser-fast"] == "0.1.273"
    assert manifest["comparators"]["openbrowser-mcp-fast"] == "0.1.273"
    assert manifest["load"]["threshold_1min"] == 4.0
    assert manifest["load"]["peaks"] == {
        "cold": 2.344,
        "cold_resources": 3.31,
        "scrape_latency": 2.05419921875,
        "scrape_resources": 1.9697265625,
        "warm": 1.187,
        "warm_resources": 0.45,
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
    assert cold["collected_rows"] == 225
    assert cold["scored_rows"] == 225
    assert cold["scored_samples"] == 5
    assert cold["all_collected_ok"] is True
    assert warm["collected_rows"] == 180
    assert warm["scored_rows"] == 180
    assert warm["scored_samples"] == 5
    assert warm["all_collected_ok"] is True
    assert len(cold["task_failures"]) == 25
    assert len(warm["task_failures"]) == 15
    cold_failed = {(entry["task"], entry["arm"]) for entry in cold["task_failures"]}
    assert cold_failed == {
        ("wizard", "bareweb"),
        ("download", "bareweb"),
        ("tabs", "bareweb"),
        ("auth", "bareweb"),
        ("auth", "blood-browser"),
    }
    warm_failed = {(entry["task"], entry["arm"]) for entry in warm["task_failures"]}
    assert warm_failed == {("wizard", "bareweb"), ("download", "bareweb"), ("tabs", "bareweb")}
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        assert cold["group_wins"][arm]["p50_ms"] == {"wins": 25, "losses": 0, "groups": 25}
        assert cold["group_wins"][arm]["p95_ms"] == {"wins": 25, "losses": 0, "groups": 25}
        assert warm["group_wins"][arm]["p50_ms"] == {"wins": 20, "losses": 0, "groups": 20}
        assert warm["group_wins"][arm]["p95_ms"] == {"wins": 20, "losses": 0, "groups": 20}
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        for comparator in ("agent-browser", "browser-use", "chrome-devtools-mcp", "playwright-cli", "playwright-mcp"):
            assert cold["pair_wins"][arm][comparator] == {"wins": 25, "pairs": 25}
            assert warm["pair_wins"][arm][comparator] == {"wins": 20, "pairs": 20}
        # Own-engine reference bars stay in the pair table; bareweb only completed modal.
        assert cold["pair_wins"][arm]["bareweb"] == {"wins": 0, "pairs": 5}
        assert warm["pair_wins"][arm]["bareweb"] == {"wins": 0, "pairs": 5}
        assert cold["pair_wins"][arm]["blood-browser"] == {"wins": 20, "pairs": 20}
        assert "ego-lite" not in cold["pair_wins"][arm]
        assert "ego-lite" not in warm["pair_wins"][arm]
    assert cold["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 18, "pairs": 25}
    assert cold["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 7, "pairs": 25}
    assert warm["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 1, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 19, "pairs": 20}
    assert cold["winners"] == {
        "auth:p50_ms": "openbrowser-mcp-fast",
        "auth:p95_ms": "openbrowser-mcp-fast",
        "download:p50_ms": "openbrowser-fast",
        "download:p95_ms": "openbrowser-fast",
        "modal:p50_ms": "bareweb",
        "modal:p95_ms": "bareweb",
        "tabs:p50_ms": "openbrowser-fast",
        "tabs:p95_ms": "openbrowser-fast",
        "wizard:p50_ms": "openbrowser-fast",
        "wizard:p95_ms": "openbrowser-fast",
    }
    assert cold["matrix_winners"] == {
        "auth:p50_ms": "openbrowser-mcp-fast",
        "auth:p95_ms": "openbrowser-mcp-fast",
        "download:p50_ms": "openbrowser-fast",
        "download:p95_ms": "openbrowser-fast",
        "modal:p50_ms": "openbrowser-fast",
        "modal:p95_ms": "openbrowser-fast",
        "tabs:p50_ms": "openbrowser-fast",
        "tabs:p95_ms": "openbrowser-fast",
        "wizard:p50_ms": "openbrowser-fast",
        "wizard:p95_ms": "openbrowser-fast",
    }
    assert warm["winners"] == {
        "download:p50_ms": "openbrowser-mcp-fast",
        "download:p95_ms": "openbrowser-mcp-fast",
        "modal:p50_ms": "bareweb",
        "modal:p95_ms": "bareweb",
        "tabs:p50_ms": "openbrowser-mcp-fast",
        "tabs:p95_ms": "openbrowser-mcp-fast",
        "wizard:p50_ms": "openbrowser-mcp-fast",
        "wizard:p95_ms": "openbrowser-fast",
    }
    assert warm["matrix_winners"] == {
        "download:p50_ms": "openbrowser-mcp-fast",
        "download:p95_ms": "openbrowser-mcp-fast",
        "modal:p50_ms": "openbrowser-mcp-fast",
        "modal:p95_ms": "openbrowser-mcp-fast",
        "tabs:p50_ms": "openbrowser-mcp-fast",
        "tabs:p95_ms": "openbrowser-mcp-fast",
        "wizard:p50_ms": "openbrowser-mcp-fast",
        "wizard:p95_ms": "openbrowser-fast",
    }
    assert cold["all_arm_group_wins"]["openbrowser-fast"]["p50_ms"] == {"wins": 34, "losses": 1, "groups": 35}
    assert cold["all_arm_group_wins"]["openbrowser-fast"]["p95_ms"] == {"wins": 34, "losses": 1, "groups": 35}
    assert cold["all_arm_group_wins"]["openbrowser-mcp-fast"]["p50_ms"] == {"wins": 34, "losses": 1, "groups": 35}
    assert cold["all_arm_group_wins"]["openbrowser-mcp-fast"]["p95_ms"] == {"wins": 34, "losses": 1, "groups": 35}
    assert warm["all_arm_group_wins"]["openbrowser-fast"]["p50_ms"] == {"wins": 26, "losses": 3, "groups": 29}
    assert warm["all_arm_group_wins"]["openbrowser-fast"]["p95_ms"] == {"wins": 27, "losses": 2, "groups": 29}
    assert warm["all_arm_group_wins"]["openbrowser-mcp-fast"]["p50_ms"] == {"wins": 28, "losses": 1, "groups": 29}
    assert warm["all_arm_group_wins"]["openbrowser-mcp-fast"]["p95_ms"] == {"wins": 28, "losses": 1, "groups": 29}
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
    assert cold_resources["observations"] == 225
    assert cold_resources["warmup_observations"] == 45
    assert cold_resources["terminal"] == {
        "valid": True,
        "cleanup_verified": True,
        "provenance_verified": True,
        "failures": 0,
        "warmup_observations": 45,
    }
    warm_resources = manifest["interactive"]["warm_resources"]
    assert warm_resources["observations"] == 180
    assert warm_resources["warmup_observations"] == 0
    assert warm_resources["terminal"] == {
        "valid": True,
        "cleanup_verified": True,
        "provenance_verified": True,
        "failures": 0,
        "warmup_observations": None,
    }
    for lane, groups in ((cold_resources, 25), (warm_resources, 20)):
        for metric in ("rss_mib", "cpu_seconds"):
            for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
                assert lane["median_group_wins"][metric][arm] == {"wins": groups, "losses": 0, "groups": groups}
                assert lane["maximum_group_wins"][metric][arm] == {"wins": groups, "losses": 0, "groups": groups}
    assert cold_resources["ranges"]["openbrowser-fast"]["rss_mib"] == {
        "maximum": 71.390625,
        "median_max": 70.109375,
        "median_min": 67.86328125,
    }
    assert cold_resources["ranges"]["openbrowser-mcp-fast"]["rss_mib"] == {
        "maximum": 58.76171875,
        "median_max": 58.671875,
        "median_min": 49.3125,
    }
    assert warm_resources["ranges"]["openbrowser-fast"]["rss_mib"] == {
        "maximum": 8.5703125,
        "median_max": 8.5625,
        "median_min": 3.5703125,
    }
    assert warm_resources["ranges"]["openbrowser-mcp-fast"]["rss_mib"] == {
        "maximum": 5.32421875,
        "median_max": 5.3125,
        "median_min": 4.23046875,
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
    assert len(cold_resources["summaries"]["rss_mib"]["modal"]) == 10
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
        "bareweb",
        "blood-browser",
        "browser-use",
        "chrome-devtools-mcp",
        "ego-lite",
        "openbrowser-fast",
        "openbrowser-mcp-fast",
        "playwright-cli",
        "playwright-mcp",
    ]

    scraping = manifest["scraping"]
    assert scraping["latency"]["rows"] == 225
    assert scraping["latency"]["all_ok"] is True
    assert scraping["latency"]["samples"] == 5
    assert scraping["latency"]["warmups"] == 1
    assert scraping["latency"]["winners"] == {
        "asset_heavy:p50_ms": "openbrowser-no-render",
        "asset_heavy:p95_ms": "openbrowser-full",
        "js_list:p50_ms": "openbrowser-lightweight",
        "js_list:p95_ms": "bareweb",
        "pagination:p50_ms": "openbrowser-full",
        "pagination:p95_ms": "openbrowser-lightweight",
        "static_article:p50_ms": "openbrowser-full",
        "static_article:p95_ms": "openbrowser-no-render",
        "table:p50_ms": "openbrowser-lightweight",
        "table:p95_ms": "openbrowser-full",
    }
    assert scraping["latency"]["matrix_winners"] == {
        "asset_heavy:p50_ms": "openbrowser-no-render",
        "asset_heavy:p95_ms": "openbrowser-full",
        "js_list:p50_ms": "openbrowser-lightweight",
        "js_list:p95_ms": "openbrowser-full",
        "pagination:p50_ms": "openbrowser-full",
        "pagination:p95_ms": "openbrowser-lightweight",
        "static_article:p50_ms": "openbrowser-full",
        "static_article:p95_ms": "openbrowser-no-render",
        "table:p50_ms": "openbrowser-lightweight",
        "table:p95_ms": "openbrowser-full",
    }
    for arm in ("openbrowser-full", "openbrowser-lightweight", "openbrowser-no-render"):
        for comparator in ("firecrawl-local", "lightpanda", "playwright-cli", "playwright-mcp"):
            assert scraping["latency"]["pair_wins"][arm][comparator] == {
                "wins": 25,
                "pairs": 25,
            }
        assert "ego-lite" not in scraping["latency"]["pair_wins"][arm]
        assert scraping["latency"]["group_wins"][arm]["p50_ms"] == {"wins": 20, "losses": 0, "groups": 20}
        assert scraping["latency"]["group_wins"][arm]["p95_ms"] == {"wins": 20, "losses": 0, "groups": 20}
        assert scraping["latency"]["all_arm_group_wins"][arm]["p50_ms"] == {"wins": 35, "losses": 0, "groups": 35}
    assert scraping["latency"]["pair_wins"]["openbrowser-full"]["bareweb"] == {"wins": 24, "pairs": 25}
    assert scraping["latency"]["pair_wins"]["openbrowser-full"]["blood-browser"] == {"wins": 25, "pairs": 25}
    assert scraping["latency"]["pair_wins"]["openbrowser-lightweight"]["bareweb"] == {"wins": 23, "pairs": 25}
    assert scraping["latency"]["pair_wins"]["openbrowser-lightweight"]["blood-browser"] == {"wins": 25, "pairs": 25}
    assert scraping["latency"]["pair_wins"]["openbrowser-no-render"]["bareweb"] == {"wins": 23, "pairs": 25}
    assert scraping["latency"]["pair_wins"]["openbrowser-no-render"]["blood-browser"] == {"wins": 23, "pairs": 25}
    assert scraping["latency"]["all_arm_group_wins"]["openbrowser-full"]["p95_ms"] == {
        "wins": 34,
        "losses": 1,
        "groups": 35,
    }
    assert scraping["latency"]["all_arm_group_wins"]["openbrowser-lightweight"]["p95_ms"] == {
        "wins": 34,
        "losses": 1,
        "groups": 35,
    }
    assert scraping["latency"]["all_arm_group_wins"]["openbrowser-no-render"]["p95_ms"] == {
        "wins": 33,
        "losses": 2,
        "groups": 35,
    }
    assert scraping["latency"]["latency"]["static_article"]["ego-lite"] == {
        "p50_ms": 583.77,
        "p95_ms": 721.657,
    }
    assert scraping["resources"]["rows"] == 225
    assert scraping["resources"]["all_ok"] is True
    assert scraping["resources"]["scoreboard_counts"] == {
        "cells": 420,
        "wins": 413,
        "losses": 7,
        "ties": 0,
        "unknowns": 0,
        "validation_errors": 0,
    }
    assert scraping["resources"]["matrix_scoreboard_counts"] == {
        "cells": 240,
        "wins": 240,
        "losses": 0,
        "ties": 0,
        "unknowns": 0,
        "validation_errors": 0,
    }
    assert scraping["resources"]["openbrowser_service_rss_mb"] == {
        "median_max": 3.836,
        "median_min": 3.551,
        "sample_maximum": 3.836,
    }
    assert scraping["resources"]["openbrowser_service_cpu_ms"] == {
        "median_max": 5.466,
        "median_min": 0.821,
        "sample_maximum": 7.035,
    }
    assert scraping["resources"]["memory"]["asset_heavy"] == {
        "bareweb": 122.379,
        "blood-browser": 122.379,
        "ego-lite": 1673.234,
        "firecrawl-local": 3020.602,
        "lightpanda": 122.379,
        "openbrowser-full": 3.836,
        "openbrowser-lightweight": 3.832,
        "openbrowser-no-render": 3.832,
        "playwright-cli": 1310.0,
        "playwright-mcp": 1328.543,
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
        for banned in ("dev220", "g5b6057462"):
            assert banned not in flat.lower(), (path, banned)
        for phrase in EGO_SPECIAL_PHRASES:
            assert phrase not in flat.lower(), (path, phrase)
        for stale in ("0.1.209", "0.1.189"):
            hits = [
                sentence
                for sentence in re.split(r"(?<=[.!?])\s+", flat)
                if stale in sentence and "retained" not in sentence.lower()
            ]
            assert not hits, (path, stale, hits[:2])
        for sentence in re.split(r"(?<=[.!?])\s+", flat):
            lowered = sentence.lower()
            if "ego lite" in lowered:
                assert "0.1.209" not in sentence, (path, sentence)
                assert "retain" not in lowered, (path, sentence)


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
