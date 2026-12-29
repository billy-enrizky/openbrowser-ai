"""The public benchmark numbers have one checked-in source and no stale copies."""

from __future__ import annotations

import hashlib
import json
import re
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.263.json"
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
    assert manifest["release_version"] == "0.1.263"
    assert manifest["measured_source_commit"] == "2a8cfd2776a46f2b414f711f6990e91608ced73d"
    assert manifest["release_source_commit"] == "afbbd320"
    assert manifest["measured_dist_version"] == "0.1.263"
    assert manifest["native_dist_version"] == "0.1.263"
    assert manifest["native_binary_sha256"] == "cdfdcd85625182471828886e0e3585d339d9d81da7f05daaa39e753c94517fc0"
    assert manifest["native_wheel_sha256"] == "d8bd6317b0194579bd85903cc80d677356e277816a57e776b3ed6e80ec5aca17"
    assert manifest["browser"] == "Google Chrome for Testing 159.0.8154.112"
    assert manifest["artifact_hashes"]
    for name, relative in manifest["artifacts"].items():
        path = ROOT / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["artifact_hashes"][name]


def test_manifest_is_the_seven_arm_cohort_without_ego_lite() -> None:
    raw = MANIFEST.read_text(encoding="utf-8").lower()
    assert "ego-lite" not in raw
    assert "ego lite" not in raw
    manifest = _manifest()
    assert manifest["comparators"]["agent-browser"] == "agent-browser 0.45.1"
    assert manifest["comparators"]["browser-use"] == "browser-use 1.0.12 (browser-harness 0.1.16)"
    assert manifest["comparators"]["chrome-devtools-mcp"] == "1.17.0"
    assert manifest["comparators"]["playwright-cli"] == "0.1.27"
    assert manifest["comparators"]["playwright-mcp"] == "Version 0.0.88"
    assert manifest["comparators"]["firecrawl-local"] == "firecrawl-local 0.1.1"
    assert manifest["comparators"]["lightpanda"] == "lightpanda 1.0.11"
    assert manifest["load"]["threshold_1min"] == 4.0
    assert max(manifest["load"]["peaks"].values()) <= 4.0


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
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        assert cold["group_wins"][arm]["p50_ms"] == {"wins": 25, "losses": 0, "groups": 25}
        assert cold["group_wins"][arm]["p95_ms"] == {"wins": 25, "losses": 0, "groups": 25}
        assert warm["group_wins"][arm]["p50_ms"] == {"wins": 20, "losses": 0, "groups": 20}
        assert warm["group_wins"][arm]["p95_ms"] == {"wins": 20, "losses": 0, "groups": 20}
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        for comparator in ("agent-browser", "browser-use", "chrome-devtools-mcp", "playwright-cli", "playwright-mcp"):
            assert cold["pair_wins"][arm][comparator] == {"wins": 25, "pairs": 25}
            assert warm["pair_wins"][arm][comparator] == {"wins": 20, "pairs": 20}
    assert cold["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 8, "pairs": 25}
    assert cold["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 17, "pairs": 25}
    assert warm["pair_wins"]["openbrowser-fast"]["openbrowser-mcp-fast"] == {"wins": 7, "pairs": 20}
    assert warm["pair_wins"]["openbrowser-mcp-fast"]["openbrowser-fast"] == {"wins": 13, "pairs": 20}
    assert set(cold["winners"]) == {f"{task}:{stat}" for task in cold["latency"] for stat in ("p50_ms", "p95_ms")}
    assert set(warm["winners"]) == {f"{task}:{stat}" for task in warm["latency"] for stat in ("p50_ms", "p95_ms")}


def test_resource_and_scraping_claims_match_the_manifest() -> None:
    manifest = _manifest()
    cold_resources = manifest["interactive"]["cold_resources"]
    assert cold_resources["observations"] == 175
    assert cold_resources["warmup_observations"] == 35
    assert cold_resources["terminal"] == {
        "valid": True,
        "cleanup_verified": True,
        "provenance_verified": True,
        "failures": 0,
        "warmup_observations": 35,
    }
    warm_resources = manifest["interactive"]["warm_resources"]
    assert warm_resources["observations"] == 140
    for lane in (cold_resources, warm_resources):
        for metric in ("rss_mib", "cpu_seconds"):
            for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
                assert lane["median_group_wins"][metric][arm]["losses"] == 0
                assert (
                    lane["median_group_wins"][metric][arm]["wins"] == lane["median_group_wins"][metric][arm]["groups"]
                )
    for arm in ("openbrowser-fast", "openbrowser-mcp-fast"):
        assert cold_resources["ranges"][arm]["rss_mib"]["median_min"] > 0
        assert warm_resources["ranges"][arm]["rss_mib"]["median_min"] > 0
    assert "footprint_mib" not in cold_resources["summaries"]
    assert "footprint_mib" not in warm_resources["summaries"]

    scraping = manifest["scraping"]
    assert scraping["latency"]["rows"] == 175
    assert scraping["latency"]["all_ok"] is True
    assert scraping["latency"]["samples"] == 5
    assert scraping["latency"]["warmups"] == 1
    for arm in ("openbrowser-full", "openbrowser-lightweight", "openbrowser-no-render"):
        for comparator in ("firecrawl-local", "lightpanda", "playwright-cli", "playwright-mcp"):
            assert scraping["latency"]["pair_wins"][arm][comparator] == {"wins": 25, "pairs": 25}
        assert scraping["latency"]["group_wins"][arm]["p50_ms"] == {"wins": 20, "losses": 0, "groups": 20}
        assert scraping["latency"]["group_wins"][arm]["p95_ms"] == {"wins": 20, "losses": 0, "groups": 20}
    assert scraping["resources"]["rows"] == 175
    assert scraping["resources"]["all_ok"] is True
    assert scraping["resources"]["scoreboard_counts"] == {
        "cells": 240,
        "wins": 230,
        "losses": 0,
        "ties": 10,
        "unknowns": 0,
        "validation_errors": 0,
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
MDX_TOC_BLOCK = re.compile(r"\{/\* toc:start \*/\}.*?\{/\* toc:end \*/\}", re.S)


def _current_surface_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if path == ROOT / "benchmarks/interactive/README.md":
        text = TOC_BLOCK.sub("", text)
        text = re.sub(r"### 2\.5\..*?(?=## 3\. )", "", text, flags=re.S)
        text = re.sub(r"### 3\.4\..*?(?=## 4\. )", "", text, flags=re.S)
    elif path == ROOT / "benchmarks/scraping/README.md":
        text = TOC_BLOCK.sub("", text)
        text = re.sub(r"### 2\.3\..*?(?=## 3\. )", "", text, flags=re.S)
    elif path == ROOT / "docs/comparison.mdx":
        text = MDX_TOC_BLOCK.sub("", text)
        text = re.sub(r"### 4\.8\..*?(?=## 5\. )", "", text, flags=re.S)
    return text


def test_comparison_page_keeps_the_ego_lite_reference() -> None:
    page = (ROOT / "docs/comparison.mdx").read_text(encoding="utf-8")
    assert "### 4.8. ego lite reference (0.6.5.36)" in page
    section = page.split("### 4.8.")[1].split("## 5.")[0]
    manifest = json.loads((ROOT / "benchmarks/public_numbers/openbrowser-0.1.209.json").read_text(encoding="utf-8"))
    ego = manifest["interactive"]["cold"]["latency"]["wizard"]["ego-lite"]["p50_ms"]
    assert f"{ego:,.1f}" in section
    assert "0.6.5.36" in section


def test_public_surfaces_quote_the_current_release_and_not_a_stale_one() -> None:
    for path in PUBLIC_SURFACES:
        flat = " ".join(_current_surface_text(path).split())
        for stale in ("0.1.209", "0.1.189"):
            hits = [
                sentence
                for sentence in re.split(r"(?<=[.!?])\s+", flat)
                if stale in sentence and "retained historical" not in sentence
            ]
            assert not hits, (path, stale, hits[:2])
        assert "ego lite" not in flat.lower().replace("does not request ego lite", ""), path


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
