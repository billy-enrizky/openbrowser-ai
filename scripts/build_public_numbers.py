"""Build the public benchmark number manifest from checked-in raw artifacts.

The manifest is the only source for benchmark values quoted in README.md,
docs comparison pages, plugin skills, the landing page, and both benchmark
videos. Run with --check in tests so a stale derived number fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "benchmarks/public_numbers/openbrowser-0.1.177.json"
MIB = 1024 * 1024

RELEASE_VERSION = "0.1.177"
LAST_UPDATED = "December 13, 2026"
MEASURED_SOURCE_COMMIT = "9b884ce9ce9b717f3e266f7841cfbe5bf06806f6"
RELEASE_SOURCE_COMMIT = "9b884ce9"
MEASURED_DIST_VERSION = "0.1.177"
NATIVE_DIST_VERSION = "0.1.177"
NATIVE_BINARY_SHA256 = "da3a4b87d243e9993203ae3b3d80258fc888c7f93d188c983903ced0a696489f"
NATIVE_WHEEL_SHA256 = "b5a8f64088999c0e9189cfe21792c3e0e91562d8d38fa5af2f734fd2d4eeb8ab"
CHROME_VERSION = "Google Chrome for Testing 159.0.8154.59"

RESULTS = ROOT / "benchmarks/interactive/results"
SCRAPING_RESULTS = ROOT / "benchmarks/scraping/results"

ARTIFACTS = {
    "interactive_cold_latency": RESULTS / "results-cold-seven-arm-ob177-gated-native-2026-12-14.jsonl",
    "interactive_cold_summary": RESULTS / "results-cold-seven-arm-ob177-gated-native-2026-12-14.summary.json",
    "interactive_cold_meta": RESULTS / "results-cold-seven-arm-ob177-gated-native-2026-12-14.meta.json",
    "interactive_cold_native": RESULTS / "results-cold-seven-arm-ob177-gated-native-2026-12-14.native.json",
    "interactive_warm_latency": RESULTS / "results-warm-seven-arm-ob177-native-2026-12-14.jsonl",
    "interactive_warm_summary": RESULTS / "results-warm-seven-arm-ob177-native-2026-12-14.summary.json",
    "interactive_warm_resources": RESULTS / "results-warm-resources-seven-arm-ob177-native-2026-12-14.jsonl",
    "scraping_latency": SCRAPING_RESULTS / "results-scraping-latency-seven-arm-ob177-2026-12-14.json",
    "scraping_latency_raw": SCRAPING_RESULTS / "results-scraping-latency-seven-arm-ob177-2026-12-14.jsonl",
    "scraping_resources": SCRAPING_RESULTS / "results-scraping-resources-seven-arm-ob177-2026-12-14.json",
    "scraping_resources_raw": SCRAPING_RESULTS / "results-scraping-resources-seven-arm-ob177-2026-12-14.jsonl",
    "scraping_resources_scoreboard": SCRAPING_RESULTS
    / "results-scraping-resources-all-arms-scoreboard-ob177-2026-12-14.json",
    "scraping_lightpanda_strict": SCRAPING_RESULTS
    / "results-scraping-resources-lightpanda-strict-ob177-gated-2026-12-14-n5.json",
    "scraping_resources_strict_scoreboard": SCRAPING_RESULTS
    / "results-scraping-resources-all-arms-strict-scoreboard-ob177-gated-2026-12-14.json",
    "typing_send_keys": RESULTS / "results-typing-send-keys-ob177-2026-12-14-n10.summary.json",
    "typing_send_keys_raw": RESULTS / "results-typing-send-keys-ob177-2026-12-14-n10.jsonl",
}

COLD_TASKS = ("wizard", "modal", "download", "tabs", "auth")
WARM_TASKS = ("wizard", "modal", "download", "tabs")
SCRAPING_TASKS = ("static_article", "pagination", "table", "js_list", "asset_heavy")
OPENBROWSER_ARMS = ("openbrowser-fast", "openbrowser-mcp-fast")
INTERACTIVE_COMPARATORS = (
    "agent-browser",
    "browser-use",
    "chrome-devtools-mcp",
    "playwright-cli",
    "playwright-mcp",
)
SCRAPING_OPENBROWSER_ARMS = ("openbrowser-full", "openbrowser-lightweight", "openbrowser-no-render")
SCRAPING_COMPARATORS = ("firecrawl-local", "lightpanda", "playwright-cli", "playwright-mcp")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _nearest_rank(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))]


def _latency_summary(values: list[float]) -> dict[str, float]:
    return {
        "p50_ms": statistics.median(values),
        "p95_ms": _nearest_rank(values, 0.95),
        "p99_ms": _nearest_rank(values, 0.99),
    }


def _latency_lane(
    path: Path,
    tasks: tuple[str, ...],
    *,
    collected: int,
    samples: int = 6,
    scored_from: int = 1,
) -> dict[str, Any]:
    records = [row for row in _jsonl(path) if row.get("record_type") not in {"run", "end"}]
    assert len(records) == collected, (path, len(records), collected)
    assert all(row.get("ok") is True for row in records), path
    assert all(row.get("adapter_ok") is True and row.get("oracle_ok") is True for row in records), path
    assert {int(row["sample"]) for row in records} == set(range(samples)), path
    scored = [row for row in records if int(row["sample"]) >= scored_from]
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in scored:
        grouped[(str(row["task"]), str(row["arm"]))].append(float(row["latency_ms"]))
    latency: dict[str, dict[str, dict[str, float]]] = {}
    for task in tasks:
        task_latency: dict[str, dict[str, float]] = {}
        for (group_task, group_arm), values in sorted(grouped.items()):
            if group_task == task:
                task_latency[group_arm] = _latency_summary(values)
        latency[task] = task_latency

    latency_by_key = {
        (str(row["task"]), str(row["arm"]), int(row["sample"])): float(row["latency_ms"]) for row in scored
    }

    pair_wins: dict[str, dict[str, dict[str, int]]] = {}
    group_wins: dict[str, dict[str, dict[str, int]]] = {}
    for arm in OPENBROWSER_ARMS:
        pair_wins[arm] = {}
        for comparator in INTERACTIVE_COMPARATORS + tuple(other for other in OPENBROWSER_ARMS if other != arm):
            wins = pairs = 0
            for task in tasks:
                for sample in range(scored_from, samples):
                    left = latency_by_key.get((task, arm, sample))
                    right = latency_by_key.get((task, comparator, sample))
                    if left is not None and right is not None:
                        pairs += 1
                        wins += left < right
            pair_wins[arm][comparator] = {"wins": wins, "pairs": pairs}
        group_wins[arm] = {}
        for statistic in ("p50_ms", "p95_ms"):
            wins = losses = groups = 0
            for task in tasks:
                for comparator in INTERACTIVE_COMPARATORS:
                    left = latency[task][arm][statistic]
                    right = latency[task][comparator][statistic]
                    groups += 1
                    wins += left < right
                    losses += left > right
            group_wins[arm][statistic] = {"wins": wins, "losses": losses, "groups": groups}

    winners = {}
    for task in tasks:
        for statistic in ("p50_ms", "p95_ms"):
            best = min(latency[task].items(), key=lambda item: item[1][statistic])
            winners[f"{task}:{statistic}"] = best[0]

    return {
        "collected_rows": len(records),
        "scored_rows": len(scored),
        "all_collected_ok": True,
        "scored_samples": samples - scored_from,
        "latency": latency,
        "pair_wins": pair_wins,
        "group_wins": group_wins,
        "winners": winners,
    }


def _resource_lane(
    path: Path,
    *,
    tasks: tuple[str, ...],
    samples: int,
    fields: dict[str, tuple[str, float]],
    row_filter,
    validate_end,
) -> dict[str, Any]:
    records = [row for row in _jsonl(path) if row.get("record_type") not in {"run", "end"}]
    assert len(records) == len(tasks) * samples * 7, (path, len(records))
    assert all(row.get("ok") is True for row in records), path
    grouped: dict[str, dict[tuple[str, str], list[float]]] = {name: defaultdict(list) for name in fields}
    for row in records:
        assert row_filter(row) is True, (path, row.get("task"), row.get("arm"), row.get("sample"))
        for name, (field, divisor) in fields.items():
            value = row.get(field) if field in row else row.get("resources", {}).get(field)
            if value is not None:
                grouped[name][(str(row["task"]), str(row["arm"]))].append(float(value) / divisor)
    values = {
        name: {
            task: {arm: values for (group_task, arm), values in grouped[name].items() if group_task == task}
            for task in tasks
        }
        for name in fields
    }
    summaries = {}
    pair_wins = {}
    group_wins = {}
    median_group_wins = {}
    for name, task_values in values.items():
        summaries[name] = {
            task: {
                arm: {
                    "median": statistics.median(samples_for_cell),
                    "maximum": max(samples_for_cell),
                }
                for arm, samples_for_cell in arm_values.items()
                if samples_for_cell
            }
            for task, arm_values in task_values.items()
        }
        pair_wins[name] = {}
        group_wins[name] = {}
        median_group_wins[name] = {}
        for arm in OPENBROWSER_ARMS:
            pair_wins[name][arm] = {}
            for comparator in INTERACTIVE_COMPARATORS:
                wins = pairs = 0
                for task in tasks:
                    left_samples = task_values[task].get(arm)
                    right_samples = task_values[task].get(comparator)
                    if not left_samples or not right_samples:
                        continue
                    for index, left in enumerate(left_samples):
                        if index < len(right_samples):
                            pairs += 1
                            wins += left < right_samples[index]
                pair_wins[name][arm][comparator] = {"wins": wins, "pairs": pairs}
            wins = losses = groups = 0
            for task in tasks:
                for comparator in INTERACTIVE_COMPARATORS:
                    left = summaries[name][task][arm]
                    right = summaries[name][task][comparator]
                    groups += 1
                    wins += left["maximum"] < right["maximum"]
                    losses += left["maximum"] > right["maximum"]
            group_wins[name][arm] = {"wins": wins, "losses": losses, "groups": groups}
            median_wins = median_losses = median_groups = 0
            for task in tasks:
                for comparator in INTERACTIVE_COMPARATORS:
                    left = summaries[name][task][arm]["median"]
                    right = summaries[name][task][comparator]["median"]
                    median_groups += 1
                    median_wins += left < right
                    median_losses += left > right
            median_group_wins[name][arm] = {
                "wins": median_wins,
                "losses": median_losses,
                "groups": median_groups,
            }
    terminal = _jsonl(path)[-1]
    assert validate_end(terminal) is True, (path, terminal)
    return {
        "observations": len(records),
        "summaries": summaries,
        "pair_wins": pair_wins,
        "median_group_wins": median_group_wins,
        "maximum_group_wins": group_wins,
        "terminal": {
            "observations": terminal.get("observations", len(records)),
            "failures": terminal.get("failures"),
            "cleanup_verified": terminal.get("cleanup_verified"),
        },
    }


def preflight_verified(row: dict[str, Any]) -> bool:
    """Return true for either the preflight scope or a verified native gate row."""
    return row.get("native_verified") is not False


def _warm_resource_row_ok(row: dict[str, Any]) -> bool:
    return (
        row.get("ok") is True
        and row.get("oracle_ok") is True
        and row.get("resource_ok") is True
        and row.get("provenance_verified") is True
        and preflight_verified(row)
    )


def _theoretical_range(summaries: dict, tasks: tuple[str, ...], arm: str, metric: str) -> dict[str, float]:
    medians = [summaries[metric][task][arm]["median"] for task in tasks]
    maxima = [summaries[metric][task][arm]["maximum"] for task in tasks]
    return {"median_min": min(medians), "median_max": max(medians), "maximum": max(maxima)}


def _scraping_latency() -> dict[str, Any]:
    report = _json(ARTIFACTS["scraping_latency"])
    raw = _jsonl(ARTIFACTS["scraping_latency_raw"])
    samples = [row for row in raw if row.get("record_type") == "sample"]
    assert len(samples) == 350, len(samples)
    assert all(row.get("ok") is True for row in samples)
    run = next(row for row in raw if row.get("record_type") == "run")
    assert run["environment"]["source_commit"] == MEASURED_SOURCE_COMMIT
    assert run["environment"]["cleanup_completed"] is True
    latency = {
        task: {
            group["arm"]: {"p50_ms": group["latency"]["p50_ms"], "p95_ms": group["latency"]["p95_ms"]}
            for group in report["groups"]
            if group["task"] == task
        }
        for task in SCRAPING_TASKS
    }
    by = {(row["task"], row["arm"], row["sample_index"]): float(row["latency_ms"]) for row in samples}
    pair_wins = {}
    group_wins = {}
    for arm in SCRAPING_OPENBROWSER_ARMS:
        pair_wins[arm] = {}
        for comparator in SCRAPING_COMPARATORS:
            wins = pairs = 0
            for task in SCRAPING_TASKS:
                for sample in range(1, 11):
                    wins += by[(task, arm, sample)] < by[(task, comparator, sample)]
                    pairs += 1
            pair_wins[arm][comparator] = {"wins": wins, "pairs": pairs}
        group_wins[arm] = {}
        for statistic in ("p50_ms", "p95_ms"):
            wins = losses = groups = 0
            for task in SCRAPING_TASKS:
                for comparator in SCRAPING_COMPARATORS:
                    groups += 1
                    wins += latency[task][arm][statistic] < latency[task][comparator][statistic]
                    losses += latency[task][arm][statistic] > latency[task][comparator][statistic]
            group_wins[arm][statistic] = {"wins": wins, "losses": losses, "groups": groups}
    return {
        "rows": len(samples),
        "all_ok": True,
        "samples": 10,
        "warmups": 2,
        "source_commit": run["environment"]["source_commit"],
        "latency": latency,
        "pair_wins": pair_wins,
        "group_wins": group_wins,
    }


def _scoreboard_counts(payload: dict[str, Any]) -> dict[str, int]:
    cells = payload.get("cells", {})
    return {
        "cells": int(payload.get("cell_count", len(cells))),
        "expected_cells": int(payload.get("expected_cell_count", len(cells))),
        "wins": sum(1 for cell in cells.values() if cell.get("ok") is True),
        "losses": len(payload.get("losses", [])),
        "unknowns": len(payload.get("unknowns", [])),
        "validation_errors": len(payload.get("validation_errors", [])),
    }


def _scraping_resources() -> dict[str, Any]:
    report = _json(ARTIFACTS["scraping_resources"])
    records = report["records"]
    assert len(records) == 175
    assert all(row.get("ok") is True for row in records)
    assert report["environment"]["source_commit"] == MEASURED_SOURCE_COMMIT
    assert report["environment"]["cleanup_completed"] is True
    assert report["environment"]["openbrowser_native_binary_sha256"] == NATIVE_BINARY_SHA256
    groups = report["groups"]
    latency = {
        task: {
            group["arm"]: {"p50_ms": group["latency"]["p50_ms"], "p95_ms": group["latency"]["p95_ms"]}
            for group in groups
            if group["task"] == task
        }
        for task in SCRAPING_TASKS
    }
    memory = {
        task: {
            group["arm"]: (
                group["service_tree_rss_mb_p50"]
                if group.get("service_tree_rss_mb_p50") is not None
                else group["primary_rss_mb_p50"]
            )
            for group in groups
            if group["task"] == task
        }
        for task in SCRAPING_TASKS
    }
    cpu = {
        task: {
            group["arm"]: (
                group["service_tree_cpu_ms_p50"]
                if group.get("service_tree_cpu_ms_p50") is not None
                else group["live_tree_cpu_ms_p50"]
            )
            for group in groups
            if group["task"] == task
        }
        for task in SCRAPING_TASKS
    }
    scoreboard = _json(ARTIFACTS["scraping_resources_scoreboard"])
    strict_scoreboard = _json(ARTIFACTS["scraping_resources_strict_scoreboard"])
    strict = _json(ARTIFACTS["scraping_lightpanda_strict"])
    strict_groups = strict["groups"]
    assert all(group.get("ok") is True for group in strict_groups)
    assert strict["environment"]["source_commit"] == MEASURED_SOURCE_COMMIT
    assert strict["environment"]["lightpanda_binary_sha256"] == (
        "89eae2ee0520f6b0c80519ba2fe3eb1395c52d80c1e41d6265cf3953943bf5a8"
    )
    strict_medians = [group["rss_median"] for group in strict_groups]
    strict_maxima = [group["rss_max"] for group in strict_groups]
    service_rss = [
        row["service_tree_rss_mb"]
        for row in records
        if row.get("service_tree_rss_mb") is not None and row.get("arm") in SCRAPING_OPENBROWSER_ARMS
    ]
    service_cpu = [
        row["service_tree_cpu_ms"]
        for row in records
        if row.get("service_tree_cpu_ms") is not None and row.get("arm") in SCRAPING_OPENBROWSER_ARMS
    ]
    return {
        "rows": len(records),
        "all_ok": True,
        "samples": 5,
        "warmups": 1,
        "source_commit": report["environment"]["source_commit"],
        "latency": latency,
        "memory": memory,
        "cpu": cpu,
        "scoreboard_counts": _scoreboard_counts(scoreboard),
        "strict_scoreboard_counts": _scoreboard_counts(strict_scoreboard),
        "openbrowser_service_rss_mb": {
            "median_min": min(
                group["service_tree_rss_mb_p50"]
                for group in groups
                if group["arm"] in SCRAPING_OPENBROWSER_ARMS and group.get("service_tree_rss_mb_p50") is not None
            ),
            "median_max": max(
                group["service_tree_rss_mb_p50"]
                for group in groups
                if group["arm"] in SCRAPING_OPENBROWSER_ARMS and group.get("service_tree_rss_mb_p50") is not None
            ),
            "sample_maximum": max(service_rss),
        },
        "openbrowser_service_cpu_ms": {
            "median_min": min(
                group["service_tree_cpu_ms_p50"]
                for group in groups
                if group["arm"] in SCRAPING_OPENBROWSER_ARMS and group.get("service_tree_cpu_ms_p50") is not None
            ),
            "median_max": max(
                group["service_tree_cpu_ms_p50"]
                for group in groups
                if group["arm"] in SCRAPING_OPENBROWSER_ARMS and group.get("service_tree_cpu_ms_p50") is not None
            ),
            "sample_maximum": max(service_cpu),
        },
        "lightpanda_strict_rss_mb": {
            "median_min": min(strict_medians),
            "median_max": max(strict_medians),
            "sample_maximum": max(strict_maxima),
        },
    }


def build() -> dict[str, Any]:
    for name, path in ARTIFACTS.items():
        assert path.is_file(), f"missing artifact {name}: {path}"
    cold = _latency_lane(
        ARTIFACTS["interactive_cold_latency"],
        COLD_TASKS,
        collected=385,
        samples=11,
        scored_from=1,
    )
    warm = _latency_lane(ARTIFACTS["interactive_warm_latency"], WARM_TASKS, collected=168)
    warm_resources = _resource_lane(
        ARTIFACTS["interactive_warm_resources"],
        tasks=WARM_TASKS,
        samples=5,
        fields={
            "rss_mib": ("warm_peak_tree_rss_bytes", MIB),
            "footprint_mib": ("warm_peak_child_footprint_bytes", MIB),
            "cpu_seconds": ("warm_task_tree_cpu_delta_seconds", 1.0),
        },
        row_filter=_warm_resource_row_ok,
        validate_end=lambda terminal: terminal.get("observations") == 140 and terminal.get("failures") == 0,
    )
    warm_resources["ranges"] = {
        "openbrowser-fast": {
            metric: _theoretical_range(warm_resources["summaries"], WARM_TASKS, "openbrowser-fast", metric)
            for metric in ("rss_mib", "footprint_mib", "cpu_seconds")
        },
        "openbrowser-mcp-fast": {
            metric: _theoretical_range(warm_resources["summaries"], WARM_TASKS, "openbrowser-mcp-fast", metric)
            for metric in ("rss_mib", "footprint_mib", "cpu_seconds")
        },
        "playwright-mcp": {
            metric: _theoretical_range(warm_resources["summaries"], WARM_TASKS, "playwright-mcp", metric)
            for metric in ("rss_mib", "footprint_mib", "cpu_seconds")
        },
    }
    typing = _json(ARTIFACTS["typing_send_keys"])
    artifact_hashes = {name: _sha256(path) for name, path in sorted(ARTIFACTS.items())}
    manifest = {
        "schema": "openbrowser-public-numbers-v1",
        "release_version": RELEASE_VERSION,
        "last_updated": LAST_UPDATED,
        "measured_source_commit": MEASURED_SOURCE_COMMIT,
        "release_source_commit": RELEASE_SOURCE_COMMIT,
        "measured_dist_version": MEASURED_DIST_VERSION,
        "native_dist_version": NATIVE_DIST_VERSION,
        "native_binary_sha256": NATIVE_BINARY_SHA256,
        "native_wheel_sha256": NATIVE_WHEEL_SHA256,
        "browser": CHROME_VERSION,
        "artifact_hashes": artifact_hashes,
        "artifacts": {name: str(path.relative_to(ROOT)) for name, path in sorted(ARTIFACTS.items())},
        "interactive": {
            "cold": cold,
            "warm": warm,
            "warm_resources": warm_resources,
        },
        "scraping": {
            "latency": _scraping_latency(),
            "resources": _scraping_resources(),
        },
        "excluded_lanes": {
            "cold_interactive_resources": {
                "status": "excluded",
                "reason": (
                    "Repeated full-lane attempts produced harness-level resource verification failures "
                    "in a comparator cleanup. The lane is not published. Warm interactive resources "
                    "and scraping resources remain valid."
                ),
            }
        },
        "typing": {
            "samples": typing["samples"],
            "character_count": typing["character_count"],
            "baseline": typing["variants"]["baseline"],
            "candidate": typing["variants"]["candidate"],
            "paired": typing["paired"],
        },
    }
    return manifest


def render() -> str:
    return json.dumps(build(), indent=2, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != expected:
            print(f"{OUTPUT.relative_to(ROOT)} differs from the checked-in artifacts")
            return 1
        print(f"{OUTPUT.relative_to(ROOT)} matches the checked-in artifacts")
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
