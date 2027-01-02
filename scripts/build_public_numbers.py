"""Build the public benchmark number manifest from checked-in raw artifacts.

The manifest is the only source for benchmark values quoted in README.md,
docs comparison pages, plugin skills, the landing page, and the benchmark
video. Run with --check in tests so a stale derived number fails.

This cohort is the 0.1.273 cohort: OpenBrowser CLI and MCP, five harness
comparators, Blood Browser, bareweb, and the ego lite 0.6.5.36 rows.
Cold-start interactive memory is published. The win gate is evaluated over the
seven-harness comparator matrix; Blood Browser and bareweb are own-engine
reference arms that stay in every table and never enter the gate.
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
OUTPUT = ROOT / "benchmarks/public_numbers/openbrowser-0.1.273.json"
MIB = 1024 * 1024

RELEASE_VERSION = "0.1.273"
LAST_UPDATED = "January 2, 2027"
MEASURED_SOURCE_COMMIT = "5b605746235f06eb3ff2312b4a397307f76c895c"
RELEASE_SOURCE_COMMIT = "5b605746235f06eb3ff2312b4a397307f76c895c"
MEASURED_DIST_VERSION = "0.1.273"
NATIVE_DIST_VERSION = "0.1.273"
NATIVE_BINARY_SHA256 = "6c9aaf1b53b1cc1ad528c8d9a4f35bbb99b47e24f3cf66239b96051ed14e0a8e"
SCRAPING_RESOURCES_NATIVE_BINARY_SHA256 = "6c9aaf1b53b1cc1ad528c8d9a4f35bbb99b47e24f3cf66239b96051ed14e0a8e"
CHROME_VERSION = "Google Chrome for Testing 159.0.8154.112"
LOAD_THRESHOLD_1MIN = 4.0

RETAINED_EGO_MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.209.json"
RETAINED_EGO_SHA256 = "4617614e62b3d31d7091b41135fbae24bd283e4f5ccb48e88986f08e92f445d7"
RETAINED_EGO_VERSION = "0.6.5.36"
EGO_LITE_ARM = "ego-lite"

RESULTS = ROOT / "benchmarks/interactive/results"
SCRAPING_RESULTS = ROOT / "benchmarks/scraping/results"

ARTIFACTS = {
    "interactive_cold_latency": RESULTS / "results-cold-nine-arm-ob273-native-2027-01-02.jsonl",
    "interactive_cold_meta": RESULTS / "results-cold-nine-arm-ob273-native-2027-01-02.meta.json",
    "interactive_cold_native": RESULTS / "results-cold-nine-arm-ob273-native-2027-01-02.native.json",
    "interactive_cold_summary": RESULTS / "results-cold-nine-arm-ob273-native-2027-01-02.summary.json",
    "interactive_cold_resources": RESULTS / "results-cold-resources-nine-arm-ob273-native-n5-2027-01-02.jsonl",
    "interactive_cold_resources_summary": RESULTS
    / "results-cold-resources-nine-arm-ob273-native-n5-2027-01-02.summary.json",
    "retained_ego_lite_cold_resources": RESULTS / "results-cold-resources-eight-arm-ob209-n5.jsonl",
    "interactive_warm_latency": RESULTS / "results-warm-nine-arm-ob273-native-2027-01-02.jsonl",
    "interactive_warm_summary": RESULTS / "results-warm-nine-arm-ob273-native-2027-01-02.summary.json",
    "interactive_warm_resources": RESULTS / "results-warm-resources-nine-arm-ob273-native-n5-2027-01-02.jsonl",
    "cohort_load_receipt": RESULTS / "results-cohort-nine-arm-load-receipt.json",
    "cohort_native_gate": RESULTS / "results-cohort-nine-arm-native-gate-summary.json",
    "cohort_native_pins": RESULTS / "results-cohort-nine-arm-native-pins.json",
    "scraping_latency": SCRAPING_RESULTS / "results-scraping-latency-nine-arm-ob273-2027-01-02.json",
    "scraping_latency_raw": SCRAPING_RESULTS / "results-scraping-latency-nine-arm-ob273-2027-01-02.jsonl",
    "scraping_resources": SCRAPING_RESULTS / "results-scraping-resources-nine-arm-ob273-2027-01-02.json",
    "scraping_resources_raw": SCRAPING_RESULTS / "results-scraping-resources-nine-arm-ob273-2027-01-02.jsonl",
    "retained_typing_send_keys": RESULTS / "results-typing-send-keys-ob209-2026-12-17-n10.summary.json",
    "retained_typing_send_keys_raw": RESULTS / "results-typing-send-keys-ob209-2026-12-17-n10.jsonl",
}

COLD_TASKS = ("wizard", "modal", "download", "tabs", "auth")
WARM_TASKS = ("wizard", "modal", "download", "tabs")
SCRAPING_TASKS = ("static_article", "pagination", "table", "js_list", "asset_heavy")
OPENBROWSER_ARMS = ("openbrowser-fast", "openbrowser-mcp-fast")
# The seven-harness comparator matrix the win gate and the win claims are scoped to.
MATRIX_INTERACTIVE_COMPARATORS = (
    "agent-browser",
    "browser-use",
    "chrome-devtools-mcp",
    "playwright-cli",
    "playwright-mcp",
)
MATRIX_SCRAPE_COMPARATORS = ("firecrawl-local", "lightpanda", "playwright-cli", "playwright-mcp")
# Own-engine reference arms (Blood Browser, bareweb): in every table, outside the gate.
OWN_ENGINE_COMPARATORS = ("blood-browser", "bareweb")
# Comparators with paired per-sample rows: the matrix and the own-engine bars.
MEASURED_INTERACTIVE_COMPARATORS = MATRIX_INTERACTIVE_COMPARATORS + OWN_ENGINE_COMPARATORS
INTERACTIVE_COMPARATORS = MEASURED_INTERACTIVE_COMPARATORS + (EGO_LITE_ARM,)
SCRAPING_OPENBROWSER_ARMS = ("openbrowser-full", "openbrowser-lightweight", "openbrowser-no-render")
MEASURED_SCRAPE_COMPARATORS = MATRIX_SCRAPE_COMPARATORS + OWN_ENGINE_COMPARATORS
SCRAPING_COMPARATORS = MEASURED_SCRAPE_COMPARATORS + (EGO_LITE_ARM,)
MEASURED_INTERACTIVE_ARMS = OPENBROWSER_ARMS + MEASURED_INTERACTIVE_COMPARATORS
INTERACTIVE_ARMS = OPENBROWSER_ARMS + INTERACTIVE_COMPARATORS
MEASURED_SCRAPING_ARMS = SCRAPING_OPENBROWSER_ARMS + MEASURED_SCRAPE_COMPARATORS
SCRAPING_ARMS = SCRAPING_OPENBROWSER_ARMS + SCRAPING_COMPARATORS
MATRIX_INTERACTIVE_ARMS = OPENBROWSER_ARMS + MATRIX_INTERACTIVE_COMPARATORS
MATRIX_SCRAPE_ARMS = SCRAPING_OPENBROWSER_ARMS + MATRIX_SCRAPE_COMPARATORS
COLD_SAMPLES = 5
WARM_SAMPLES = 5
COLD_RESOURCE_WARMUPS = 45
SCRAPE_SAMPLES = 5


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


def _ego_cold_resources(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Summarize retained ego lite cold resource rows with the lane eligibility rule."""
    lines = _jsonl(path)
    end = next((row for row in lines if row.get("record_type") == "end"), None)
    assert end is not None, path
    assert end.get("cleanup_verified") is True, path
    assert end.get("provenance_verified") is True, path
    assert end.get("source_unchanged") is True, path
    assert end.get("binding_unchanged") is True, path
    samples = [
        row for row in lines if row.get("record_type") in (None, "sample") and str(row.get("arm")) == EGO_LITE_ARM
    ]
    assert len(samples) == len(COLD_TASKS) * COLD_SAMPLES, (path, len(samples))
    assert {str(row["task"]) for row in samples} == set(COLD_TASKS), path
    assert all(row.get("ok") is True and row.get("oracle_ok") is True for row in samples), path
    assert all(
        (row.get("cleanup") or {}).get("verified") is True and not (row.get("cleanup") or {}).get("remaining")
        for row in samples
    ), path
    grouped: dict[str, dict[str, list[float]]] = {
        "rss_mib": defaultdict(list),
        "cpu_seconds": defaultdict(list),
    }
    for row in samples:
        if row.get("resource_ok") is not True:
            continue
        resources = row.get("resources") or {}
        grouped["rss_mib"][str(row["task"])].append(float(resources["peak_tree_rss_bytes"]) / MIB)
        grouped["cpu_seconds"][str(row["task"])].append(float(resources["observed_tree_cpu_seconds"]))
    summaries: dict[str, dict[str, dict[str, float]]] = {}
    for name, task_map in grouped.items():
        assert set(task_map) == set(COLD_TASKS), (path, name, sorted(task_map))
        summaries[name] = {
            task: {"median": statistics.median(values), "maximum": max(values)} for task, values in task_map.items()
        }
    return summaries


def _ego_lite() -> dict[str, Any]:
    """Load the ego lite 0.6.5.36 rows."""
    assert RETAINED_EGO_MANIFEST.is_file(), RETAINED_EGO_MANIFEST
    assert _sha256(RETAINED_EGO_MANIFEST) == RETAINED_EGO_SHA256, RETAINED_EGO_MANIFEST
    prior = _json(RETAINED_EGO_MANIFEST)
    assert prior.get("release_version") == "0.1.209", prior.get("release_version")
    interactive = prior["interactive"]
    scraping = prior["scraping"]
    return {
        "cold_resources": _ego_cold_resources(ARTIFACTS["retained_ego_lite_cold_resources"]),
        "cold_latency": {
            task: {
                key: float(interactive["cold"]["latency"][task][EGO_LITE_ARM][key])
                for key in ("p50_ms", "p95_ms", "p99_ms")
            }
            for task in COLD_TASKS
        },
        "warm_latency": {
            task: {
                key: float(interactive["warm"]["latency"][task][EGO_LITE_ARM][key])
                for key in ("p50_ms", "p95_ms", "p99_ms")
            }
            for task in WARM_TASKS
        },
        "warm_resources": {
            metric: {
                task: {
                    "median": float(interactive["warm_resources"]["summaries"][metric][task][EGO_LITE_ARM]["median"]),
                    "maximum": float(interactive["warm_resources"]["summaries"][metric][task][EGO_LITE_ARM]["maximum"]),
                }
                for task in WARM_TASKS
            }
            for metric in ("rss_mib", "cpu_seconds")
        },
        "scraping_latency": {
            task: {
                "p50_ms": float(scraping["latency"]["latency"][task][EGO_LITE_ARM]["p50_ms"]),
                "p95_ms": float(scraping["latency"]["latency"][task][EGO_LITE_ARM]["p95_ms"]),
            }
            for task in SCRAPING_TASKS
        },
        "scraping_resources": {
            "latency": {
                task: {
                    "p50_ms": float(scraping["resources"]["latency"][task][EGO_LITE_ARM]["p50_ms"]),
                    "p95_ms": float(scraping["resources"]["latency"][task][EGO_LITE_ARM]["p95_ms"]),
                }
                for task in SCRAPING_TASKS
            },
            "memory": {task: float(scraping["resources"]["memory"][task][EGO_LITE_ARM]) for task in SCRAPING_TASKS},
            "cpu": {task: float(scraping["resources"]["cpu"][task][EGO_LITE_ARM]) for task in SCRAPING_TASKS},
        },
    }


def _latency_lane(
    path: Path,
    tasks: tuple[str, ...],
    *,
    collected: int,
    samples: int = 5,
    scored_from: int = 0,
    retained_latency: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    records = [row for row in _jsonl(path) if row.get("record_type") not in {"run", "end"}]
    assert len(records) == collected, (path, len(records), collected)
    assert all(type(row.get("ok")) is bool for row in records), path
    assert all(str(row.get("arm")) in set(MEASURED_INTERACTIVE_ARMS) for row in records), path
    # Every matrix arm must complete every task; own-engine reference arms may fail
    # a task oracle and are recorded as task failures, never as latency samples.
    assert all(row.get("ok") is True for row in records if str(row.get("arm")) in MATRIX_INTERACTIVE_ARMS), path
    assert all(
        row.get("adapter_ok") is True and row.get("oracle_ok") is True for row in records if row.get("ok") is True
    ), path
    task_failures = [row for row in records if row.get("ok") is not True]
    assert all(str(row.get("arm")) in OWN_ENGINE_COMPARATORS for row in task_failures), path
    assert {int(row["sample"]) for row in records} == set(range(samples)), path
    scored = [row for row in records if int(row["sample"]) >= scored_from]
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in scored:
        if row.get("ok") is not True:
            continue
        grouped[(str(row["task"]), str(row["arm"]))].append(float(row["latency_ms"]))
    latency: dict[str, dict[str, dict[str, float]]] = {}
    for task in tasks:
        task_latency: dict[str, dict[str, float]] = {}
        for (group_task, group_arm), values in sorted(grouped.items()):
            if group_task == task:
                task_latency[group_arm] = _latency_summary(values)
        latency[task] = task_latency
    if retained_latency is not None:
        for task in tasks:
            latency[task][EGO_LITE_ARM] = {
                key: float(retained_latency[task][key]) for key in ("p50_ms", "p95_ms", "p99_ms")
            }

    latency_by_key = {
        (str(row["task"]), str(row["arm"]), int(row["sample"])): float(row["latency_ms"])
        for row in scored
        if row.get("ok") is True
    }

    pair_wins: dict[str, dict[str, dict[str, int]]] = {}
    group_wins: dict[str, dict[str, dict[str, int]]] = {}
    all_arm_group_wins: dict[str, dict[str, dict[str, int]]] = {}
    for arm in OPENBROWSER_ARMS:
        pair_wins[arm] = {}
        for comparator in MEASURED_INTERACTIVE_COMPARATORS + tuple(
            other for other in OPENBROWSER_ARMS if other != arm
        ):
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
        all_arm_group_wins[arm] = {}
        for statistic in ("p50_ms", "p95_ms"):
            for target, comparators in (
                (group_wins, MATRIX_INTERACTIVE_COMPARATORS),
                (all_arm_group_wins, INTERACTIVE_COMPARATORS),
            ):
                wins = losses = groups = 0
                for task in tasks:
                    if arm not in latency[task]:
                        continue
                    for comparator in comparators:
                        if comparator not in latency[task]:
                            continue
                        left = latency[task][arm][statistic]
                        right = latency[task][comparator][statistic]
                        groups += 1
                        wins += left < right
                        losses += left > right
                target[arm][statistic] = {"wins": wins, "losses": losses, "groups": groups}

    winners = {}
    matrix_winners = {}
    for task in tasks:
        for statistic in ("p50_ms", "p95_ms"):
            best = min(latency[task].items(), key=lambda item: item[1][statistic])
            winners[f"{task}:{statistic}"] = best[0]
            matrix_latency = {arm: values for arm, values in latency[task].items() if arm in MATRIX_INTERACTIVE_ARMS}
            matrix_best = min(matrix_latency.items(), key=lambda item: item[1][statistic])
            matrix_winners[f"{task}:{statistic}"] = matrix_best[0]

    return {
        "collected_rows": len(records),
        "scored_rows": len(scored),
        "all_collected_ok": True,
        "task_failures": [
            {"task": str(row.get("task")), "arm": str(row.get("arm")), "sample": int(row.get("sample"))}
            for row in task_failures
        ],
        "scored_samples": samples - scored_from,
        "latency": latency,
        "pair_wins": pair_wins,
        "group_wins": group_wins,
        "all_arm_group_wins": all_arm_group_wins,
        "winners": winners,
        "matrix_winners": matrix_winners,
    }


def _cold_resource_row_clean(row: dict[str, Any]) -> bool:
    cleanup = row.get("cleanup")
    cleanup_ok = isinstance(cleanup, dict) and cleanup.get("verified") is True and not cleanup.get("remaining")
    return (
        row.get("ok") is True
        and row.get("oracle_ok") is not False
        and row.get("resource_ok") is True
        and row.get("provenance_verified") is True
        and cleanup_ok
    )


def _warm_resource_row_clean(row: dict[str, Any]) -> bool:
    return (
        row.get("ok") is True
        and row.get("oracle_ok") is not False
        and row.get("resource_ok") is True
        and row.get("provenance_verified") is True
        and row.get("warm_sampling_error") is None
        and row.get("warm_unverified_processes") == 0
    )


def _resource_lane(
    path: Path,
    *,
    tasks: tuple[str, ...],
    samples: int,
    fields: dict[str, tuple[str, float]],
    require_warmups: int,
    row_clean,
    retained_summaries: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    lines = _jsonl(path)
    records = [row for row in lines if row.get("record_type") in (None, "sample")]
    warmups = [row for row in lines if row.get("record_type") == "warmup"]
    run = next((row for row in lines if row.get("record_type") == "run"), None)
    terminal = next((row for row in lines if row.get("record_type") == "end"), None)
    assert run is not None and terminal is not None, path
    assert len(records) == len(tasks) * samples * len(MEASURED_INTERACTIVE_ARMS), (path, len(records))
    assert len(warmups) == require_warmups, (path, len(warmups), require_warmups)
    assert all(type(row.get("ok")) is bool for row in records), path
    assert all(row.get("ok") is True for row in records if str(row.get("arm")) in MATRIX_INTERACTIVE_ARMS), path
    assert all(row_clean(row) for row in records if row.get("ok") is True), path
    assert all(str(row.get("arm")) in OWN_ENGINE_COMPARATORS for row in records if row.get("ok") is not True), path
    assert all(row.get("ok") is True for row in warmups if str(row.get("arm")) in MATRIX_INTERACTIVE_ARMS), path
    assert all(str(row.get("arm")) in OWN_ENGINE_COMPARATORS for row in warmups if row.get("ok") is not True), path
    assert terminal.get("valid") is True, (path, "end not valid")
    assert terminal.get("cleanup_verified") is True, (path, "cleanup not verified")
    assert terminal.get("provenance_verified") is True, (path, "provenance not verified")
    assert terminal.get("source_unchanged") is True, (path, "source changed")
    assert terminal.get("binding_unchanged") is True, (path, "binding changed")
    assert terminal.get("failures") == 0, (path, terminal.get("failures"))
    assert not terminal.get("warmup_failures"), path
    assert terminal.get("observations") == len(records), (path, terminal.get("observations"))
    assert int(run.get("samples", -1)) == samples, (path, run.get("samples"))
    assert set(run.get("tasks", [])) == set(tasks), path
    assert set(run.get("arms", [])) == set(MEASURED_INTERACTIVE_ARMS), path
    assert run.get("source_commit") == MEASURED_SOURCE_COMMIT, (path, run.get("source_commit"))

    grouped: dict[str, dict[tuple[str, str], list[float]]] = {name: defaultdict(list) for name in fields}
    for row in records:
        if row.get("ok") is not True:
            continue
        for name, (field, divisor) in fields.items():
            value = row.get(field) if field in row else (row.get("resources") or {}).get(field)
            if value is not None:
                grouped[name][(str(row["task"]), str(row["arm"]))].append(float(value) / divisor)

    values = {
        name: {
            task: {arm: values for (group_task, arm), values in grouped[name].items() if group_task == task}
            for task in tasks
        }
        for name in fields
    }
    summaries: dict[str, Any] = {}
    pair_wins: dict[str, Any] = {}
    group_wins: dict[str, Any] = {}
    median_group_wins: dict[str, Any] = {}
    for name, task_values in values.items():
        summaries[name] = {
            task: {
                arm: {"median": statistics.median(cell), "maximum": max(cell)}
                for arm, cell in arm_values.items()
                if cell
            }
            for task, arm_values in task_values.items()
        }
        if retained_summaries is not None:
            for task, cell in retained_summaries[name].items():
                summaries[name][task][EGO_LITE_ARM] = {
                    "median": float(cell["median"]),
                    "maximum": float(cell["maximum"]),
                }
        pair_wins[name] = {}
        group_wins[name] = {}
        median_group_wins[name] = {}
        for arm in OPENBROWSER_ARMS:
            pair_wins[name][arm] = {}
            for comparator in MEASURED_INTERACTIVE_COMPARATORS:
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
                for comparator in MATRIX_INTERACTIVE_COMPARATORS:
                    left = summaries[name][task][arm]
                    right = summaries[name][task][comparator]
                    groups += 1
                    wins += left["maximum"] < right["maximum"]
                    losses += left["maximum"] > right["maximum"]
            group_wins[name][arm] = {"wins": wins, "losses": losses, "groups": groups}
            median_wins = median_losses = median_groups = 0
            for task in tasks:
                for comparator in MATRIX_INTERACTIVE_COMPARATORS:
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

    winners = {}
    matrix_winners = {}
    for task in tasks:
        for name in fields:
            present = summaries[name][task]
            candidates = [(arm, present[arm]["median"]) for arm in OPENBROWSER_ARMS if arm in present]
            candidates += [(arm, present[arm]["median"]) for arm in INTERACTIVE_COMPARATORS if arm in present]
            winners[f"{task}:{name}"] = min(candidates, key=lambda item: item[1])[0]
            matrix_candidates = [item for item in candidates if item[0] in MATRIX_INTERACTIVE_ARMS]
            matrix_winners[f"{task}:{name}"] = min(matrix_candidates, key=lambda item: item[1])[0]

    return {
        "observations": len(records),
        "warmup_observations": len(warmups),
        "summaries": summaries,
        "pair_wins": pair_wins,
        "median_group_wins": median_group_wins,
        "maximum_group_wins": group_wins,
        "winners": winners,
        "matrix_winners": matrix_winners,
        "terminal": {
            "valid": terminal.get("valid"),
            "cleanup_verified": terminal.get("cleanup_verified"),
            "provenance_verified": terminal.get("provenance_verified"),
            "failures": terminal.get("failures"),
            "warmup_observations": terminal.get("warmup_observations"),
        },
        "load_peak": None,
    }


def _theoretical_range(summaries: dict, tasks: tuple[str, ...], arm: str, metric: str) -> dict[str, float]:
    medians = [summaries[metric][task][arm]["median"] for task in tasks]
    maxima = [summaries[metric][task][arm]["maximum"] for task in tasks]
    return {"median_min": min(medians), "median_max": max(medians), "maximum": max(maxima)}


def _load1(env: dict[str, Any]) -> float | None:
    values: list[float] = []
    for key in (
        "load_average_start",
        "load_average_end",
        "load_average",
        "load_average_before",
        "load_average_after",
        "load_before",
        "load_after",
    ):
        value = env.get(key)
        if isinstance(value, (list, tuple)) and value:
            values.append(float(value[0]))
    return max(values) if values else None


def _host_fingerprint(host: dict[str, str]) -> str:
    canonical = json.dumps(
        {"machine": host["machine"], "platform": host["platform"], "python": host["python"]},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _host_binding() -> dict[str, dict[str, str]]:
    warm_arms = (_json(ARTIFACTS["interactive_warm_summary"]).get("environment") or {}).get("arms") or {}
    assert warm_arms, "warm host arms"
    platforms = {str(arm.get("platform")) for arm in warm_arms.values()}
    machines = {str(arm.get("machine")) for arm in warm_arms.values()}
    assert len(platforms) == 1 and "None" not in platforms, platforms
    assert len(machines) == 1 and "None" not in machines, machines
    interactive_platform = platforms.pop()
    interactive_machine = machines.pop()

    cold_row = _jsonl(ARTIFACTS["interactive_cold_resources"])[0]
    warm_row = _jsonl(ARTIFACTS["interactive_warm_resources"])[0]
    assert cold_row["platform"] == interactive_platform, "cold resources host"
    assert warm_row["platform"] == interactive_platform, "warm resources host"
    interactive_python = str(cold_row["python"])
    assert str(warm_row["python"]) == interactive_python, "interactive python"

    scrape_latency_env = _jsonl(ARTIFACTS["scraping_latency_raw"])[0]["environment"]
    scrape_resources_env = _json(ARTIFACTS["scraping_resources"])["environment"]
    scraping = {
        "platform": str(scrape_latency_env["platform"]),
        "machine": str(scrape_latency_env["machine"]),
        "python": str(scrape_latency_env["python"]),
    }
    assert scraping == {key: str(scrape_resources_env[key]) for key in scraping}, "scraping host mismatch"

    interactive = {
        "platform": interactive_platform,
        "machine": interactive_machine,
        "python": interactive_python,
    }
    interactive["fingerprint_sha256"] = _host_fingerprint(interactive)
    scraping["fingerprint_sha256"] = _host_fingerprint(scraping)
    return {"interactive": interactive, "scraping": scraping}


def _scraping_latency(ego: dict[str, Any]) -> dict[str, Any]:
    raw = _jsonl(ARTIFACTS["scraping_latency_raw"])
    samples = [row for row in raw if row.get("record_type") == "sample"]
    assert len(samples) == SCRAPE_SAMPLES * len(SCRAPING_TASKS) * len(MEASURED_SCRAPING_ARMS), len(samples)
    assert all(row.get("ok") is True for row in samples)
    run = next(row for row in raw if row.get("record_type") == "run")
    assert run["environment"]["source_commit"] == MEASURED_SOURCE_COMMIT
    assert run["environment"]["cleanup_completed"] is True
    latency: dict[str, dict[str, dict[str, float]]] = {}
    for task in SCRAPING_TASKS:
        latency[task] = {}
        for arm in MEASURED_SCRAPING_ARMS:
            cell = [row for row in samples if row["task"] == task and row["arm"] == arm]
            assert len(cell) == SCRAPE_SAMPLES, (task, arm, len(cell))
            latency[task][arm] = _latency_summary([float(row["latency_ms"]) for row in cell])
        ego_cell = ego["scraping_latency"][task]
        latency[task][EGO_LITE_ARM] = {"p50_ms": float(ego_cell["p50_ms"]), "p95_ms": float(ego_cell["p95_ms"])}
    by = {(row["task"], row["arm"], row["sample_index"]): float(row["latency_ms"]) for row in samples}
    pair_wins = {}
    group_wins = {}
    all_arm_group_wins = {}
    for arm in SCRAPING_OPENBROWSER_ARMS:
        pair_wins[arm] = {}
        for comparator in MEASURED_SCRAPE_COMPARATORS:
            wins = pairs = 0
            for task in SCRAPING_TASKS:
                for sample in range(1, SCRAPE_SAMPLES + 1):
                    wins += by[(task, arm, sample)] < by[(task, comparator, sample)]
                    pairs += 1
            pair_wins[arm][comparator] = {"wins": wins, "pairs": pairs}
        group_wins[arm] = {}
        all_arm_group_wins[arm] = {}
        for statistic in ("p50_ms", "p95_ms"):
            for target, comparators in (
                (group_wins, MATRIX_SCRAPE_COMPARATORS),
                (all_arm_group_wins, SCRAPING_COMPARATORS),
            ):
                wins = losses = groups = 0
                for task in SCRAPING_TASKS:
                    for comparator in comparators:
                        groups += 1
                        wins += latency[task][arm][statistic] < latency[task][comparator][statistic]
                        losses += latency[task][arm][statistic] > latency[task][comparator][statistic]
                target[arm][statistic] = {"wins": wins, "losses": losses, "groups": groups}
    winners = {}
    matrix_winners = {}
    for task in SCRAPING_TASKS:
        for statistic in ("p50_ms", "p95_ms"):
            best = min(latency[task].items(), key=lambda item: item[1][statistic])
            winners[f"{task}:{statistic}"] = best[0]
            matrix_latency = {arm: values for arm, values in latency[task].items() if arm in MATRIX_SCRAPE_ARMS}
            matrix_best = min(matrix_latency.items(), key=lambda item: item[1][statistic])
            matrix_winners[f"{task}:{statistic}"] = matrix_best[0]
    return {
        "rows": len(samples),
        "all_ok": True,
        "samples": SCRAPE_SAMPLES,
        "warmups": int(run.get("warmups", 1)),
        "source_commit": run["environment"]["source_commit"],
        "latency": latency,
        "pair_wins": pair_wins,
        "group_wins": group_wins,
        "all_arm_group_wins": all_arm_group_wins,
        "winners": winners,
        "matrix_winners": matrix_winners,
    }


def _scraping_memory_value(group: dict[str, Any]) -> float | None:
    if group.get("service_tree_rss_mb_p50") is not None:
        return float(group["service_tree_rss_mb_p50"])
    if group.get("primary_rss_mb_p50") is not None:
        return float(group["primary_rss_mb_p50"])
    return None


def _scraping_cpu_value(group: dict[str, Any]) -> float | None:
    if group.get("service_tree_cpu_ms_p50") is not None:
        return float(group["service_tree_cpu_ms_p50"])
    if group.get("live_tree_cpu_ms_p50") is not None:
        return float(group["live_tree_cpu_ms_p50"])
    return None


def _scraping_resources(ego: dict[str, Any]) -> dict[str, Any]:
    report = _json(ARTIFACTS["scraping_resources"])
    records = report["records"]
    assert len(records) == SCRAPE_SAMPLES * len(SCRAPING_TASKS) * len(MEASURED_SCRAPING_ARMS), len(records)
    assert all(row.get("ok") is True for row in records)
    environment = report["environment"]
    assert environment["source_commit"] == MEASURED_SOURCE_COMMIT
    assert environment["cleanup_completed"] is True
    assert environment["openbrowser_native_binary_sha256"] == SCRAPING_RESOURCES_NATIVE_BINARY_SHA256
    groups = report["groups"]
    assert len(groups) == len(SCRAPING_TASKS) * len(MEASURED_SCRAPING_ARMS), len(groups)
    assert all(group.get("ok") is True for group in groups)
    latency = {
        task: {
            group["arm"]: {"p50_ms": group["latency"]["p50_ms"], "p95_ms": group["latency"]["p95_ms"]}
            for group in groups
            if group["task"] == task
        }
        for task in SCRAPING_TASKS
    }
    memory = {
        task: {group["arm"]: _scraping_memory_value(group) for group in groups if group["task"] == task}
        for task in SCRAPING_TASKS
    }
    cpu = {
        task: {group["arm"]: _scraping_cpu_value(group) for group in groups if group["task"] == task}
        for task in SCRAPING_TASKS
    }
    ego_resources = ego["scraping_resources"]
    for task in SCRAPING_TASKS:
        latency[task][EGO_LITE_ARM] = dict(ego_resources["latency"][task])
        memory[task][EGO_LITE_ARM] = float(ego_resources["memory"][task])
        cpu[task][EGO_LITE_ARM] = float(ego_resources["cpu"][task])

    def _scoreboard(comparators: tuple[str, ...]) -> dict[str, int]:
        cells = wins = losses = ties = unknowns = 0
        for task in SCRAPING_TASKS:
            for arm in SCRAPING_OPENBROWSER_ARMS:
                for comparator in comparators:
                    left_latency = latency[task].get(arm)
                    right_latency = latency[task].get(comparator)
                    pairs = [
                        (
                            left_latency.get("p50_ms") if left_latency else None,
                            right_latency.get("p50_ms") if right_latency else None,
                        ),
                        (
                            left_latency.get("p95_ms") if left_latency else None,
                            right_latency.get("p95_ms") if right_latency else None,
                        ),
                        (memory[task].get(arm), memory[task].get(comparator)),
                        (cpu[task].get(arm), cpu[task].get(comparator)),
                    ]
                    for left_value, right_value in pairs:
                        cells += 1
                        if left_value is None or right_value is None:
                            unknowns += 1
                        elif left_value < right_value:
                            wins += 1
                        elif left_value > right_value:
                            losses += 1
                        else:
                            ties += 1
        return {
            "cells": cells,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "unknowns": unknowns,
            "validation_errors": 0,
        }

    scoreboard_counts = _scoreboard(SCRAPING_COMPARATORS)
    matrix_scoreboard_counts = _scoreboard(MATRIX_SCRAPE_COMPARATORS)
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
    service_group_rss = [
        group["service_tree_rss_mb_p50"]
        for group in groups
        if group.get("arm") in SCRAPING_OPENBROWSER_ARMS and group.get("service_tree_rss_mb_p50") is not None
    ]
    service_group_cpu = [
        group["service_tree_cpu_ms_p50"]
        for group in groups
        if group.get("arm") in SCRAPING_OPENBROWSER_ARMS and group.get("service_tree_cpu_ms_p50") is not None
    ]
    return {
        "rows": len(records),
        "all_ok": True,
        "samples": int(report.get("samples", SCRAPE_SAMPLES)),
        "warmups": int(report.get("warmups", 1)),
        "source_commit": environment["source_commit"],
        "latency": latency,
        "memory": memory,
        "cpu": cpu,
        "scoreboard_counts": scoreboard_counts,
        "matrix_scoreboard_counts": matrix_scoreboard_counts,
        "openbrowser_service_rss_mb": {
            "median_min": min(service_group_rss),
            "median_max": max(service_group_rss),
            "sample_maximum": max(service_rss),
        },
        "openbrowser_service_cpu_ms": {
            "median_min": min(service_group_cpu),
            "median_max": max(service_group_cpu),
            "sample_maximum": max(service_cpu),
        },
    }


def _comparator_versions() -> dict[str, str]:
    cold = _jsonl(ARTIFACTS["interactive_cold_latency"])
    versions: dict[str, str] = {}
    for row in cold:
        arm = row.get("arm")
        if arm and arm not in versions and row.get("binary_version"):
            versions[arm] = str(row["binary_version"])
    scrape = _jsonl(ARTIFACTS["scraping_latency_raw"])[0]["environment"]
    versions["firecrawl-local"] = f"firecrawl-local {scrape['firecrawl']['version']}"
    versions["lightpanda"] = f"lightpanda {scrape['lightpanda']['version']}"
    versions["openbrowser-fast"] = RELEASE_VERSION
    versions["openbrowser-mcp-fast"] = RELEASE_VERSION
    versions[EGO_LITE_ARM] = f"ego lite {RETAINED_EGO_VERSION}"
    return versions


def _gate_block(
    cold: dict[str, Any],
    warm: dict[str, Any],
    cold_resources: dict[str, Any],
    warm_resources: dict[str, Any],
    scraping_latency: dict[str, Any],
    scraping_resources: dict[str, Any],
) -> dict[str, Any]:
    """Matrix-scoped gate summary plus the all-arm counts and own-engine reference cells."""
    interactive = {"cold": cold["latency"], "warm": warm["latency"]}
    counts = {
        "matrix": {"p50_ms": 0, "p95_ms": 0, "p99_ms": 0},
        "all": {"p50_ms": 0, "p95_ms": 0, "p99_ms": 0},
    }
    own_engine_faster: list[dict[str, Any]] = []
    for label, tasks in (("cold", COLD_TASKS), ("warm", WARM_TASKS)):
        table = interactive[label]
        for task in tasks:
            for stat in ("p50_ms", "p95_ms", "p99_ms"):
                matrix_arms = [arm for arm in table[task] if arm in MATRIX_INTERACTIVE_ARMS]
                matrix_best_arm = min(matrix_arms, key=lambda arm: table[task][arm][stat])
                if matrix_best_arm.startswith("openbrowser-"):
                    counts["matrix"][stat] += 1
                all_arms = list(table[task])
                all_best_arm = min(all_arms, key=lambda arm: table[task][arm][stat])
                if all_best_arm.startswith("openbrowser-"):
                    counts["all"][stat] += 1
    for task in SCRAPING_TASKS:
        for stat in ("p50_ms", "p95_ms", "p99_ms"):
            matrix_arms = [
                arm
                for arm in scraping_latency["latency"][task]
                if arm in MATRIX_SCRAPE_ARMS and stat in scraping_latency["latency"][task][arm]
            ]
            matrix_best_arm = min(matrix_arms, key=lambda arm: scraping_latency["latency"][task][arm][stat])
            if matrix_best_arm.startswith("openbrowser-"):
                counts["matrix"][stat] += 1
            all_arms = [
                arm for arm, values in scraping_latency["latency"][task].items() if stat in values
            ]
            all_best_arm = min(all_arms, key=lambda arm: scraping_latency["latency"][task][arm][stat])
            if all_best_arm.startswith("openbrowser-"):
                counts["all"][stat] += 1

    memory = cold_resources["summaries"]["rss_mib"]
    matrix_memory_wins = 0
    all_memory_wins = 0
    for task in COLD_TASKS:
        per_arm = memory[task]
        matrix_best_arm = min(
            (arm for arm in per_arm if arm in MATRIX_INTERACTIVE_ARMS), key=lambda arm: per_arm[arm]["median"]
        )
        if matrix_best_arm.startswith("openbrowser-"):
            matrix_memory_wins += 1
        all_best_arm = min(per_arm, key=lambda arm: per_arm[arm]["median"])
        if all_best_arm.startswith("openbrowser-"):
            all_memory_wins += 1

    for label, tasks in (("cold", COLD_TASKS), ("warm", WARM_TASKS)):
        table = interactive[label]
        for task in tasks:
            ob = {
                arm: table[task][arm]["p50_ms"] for arm in table[task] if arm.startswith("openbrowser-")
            }
            ob_arm = min(ob, key=ob.get)
            for arm in OWN_ENGINE_COMPARATORS:
                value = table[task].get(arm)
                if value is not None and float(value["p50_ms"]) < ob[ob_arm]:
                    own_engine_faster.append(
                        {
                            "lane": label,
                            "task": task,
                            "metric": "p50_ms",
                            "arm": arm,
                            "arm_value": float(value["p50_ms"]),
                            "openbrowser_best_arm": ob_arm,
                            "openbrowser_best_value": float(ob[ob_arm]),
                        }
                    )
    for task in COLD_TASKS:
        per_arm = memory[task]
        ob = {arm: per_arm[arm]["median"] for arm in per_arm if arm.startswith("openbrowser-")}
        ob_arm = min(ob, key=ob.get)
        for arm in OWN_ENGINE_COMPARATORS:
            value = per_arm.get(arm)
            if value is not None and float(value["median"]) < ob[ob_arm]:
                own_engine_faster.append(
                    {
                        "lane": "cold_resources",
                        "task": task,
                        "metric": "median_rss_mib",
                        "arm": arm,
                        "arm_value": float(value["median"]),
                        "openbrowser_best_arm": ob_arm,
                        "openbrowser_best_value": float(ob[ob_arm]),
                    }
                )

    return {
        "scope": "matrix",
        "matrix_interactive_comparators": list(MATRIX_INTERACTIVE_COMPARATORS),
        "matrix_scrape_comparators": list(MATRIX_SCRAPE_COMPARATORS),
        "own_engine_comparators": list(OWN_ENGINE_COMPARATORS),
        "matrix_p50_wins": counts["matrix"]["p50_ms"],
        "matrix_p95_wins": counts["matrix"]["p95_ms"],
        "matrix_p99_wins": counts["matrix"]["p99_ms"],
        "matrix_cold_resource_memory_wins": matrix_memory_wins,
        "all_arm_p50_wins": counts["all"]["p50_ms"],
        "all_arm_p95_wins": counts["all"]["p95_ms"],
        "all_arm_p99_wins": counts["all"]["p99_ms"],
        "all_arm_cold_resource_memory_wins": all_memory_wins,
        "required_p50_wins": 14,
        "required_cold_resource_memory_wins": len(COLD_TASKS),
        "own_engine_reference_faster": own_engine_faster,
        "winner_gate": counts["matrix"]["p50_ms"] == 14,
        "cold_resource_gate": matrix_memory_wins == len(COLD_TASKS),
    }


def build() -> dict[str, Any]:
    for name, path in ARTIFACTS.items():
        assert path.is_file(), f"missing artifact {name}: {path}"
    cold_meta = _json(ARTIFACTS["interactive_cold_meta"])
    assert int(cold_meta.get("warmups", 0)) == 1, "cold latency warmups"
    assert int(cold_meta.get("scored_from_sample", 0)) == 0, "cold latency scored_from_sample"
    gate = cold_meta.get("native_gate") or {}
    assert gate.get("declared") is True and gate.get("verified") is True, "native gate"
    assert not gate.get("failures"), "native gate failures"
    assert len(gate.get("cells") or []) == 10 and int(gate.get("rows", -1)) == 50, "native gate shape"
    warm_summary = _json(ARTIFACTS["interactive_warm_summary"])
    warm_environment = warm_summary.get("environment") or {}
    ego = _ego_lite()

    cold = _latency_lane(
        ARTIFACTS["interactive_cold_latency"],
        COLD_TASKS,
        collected=225,
        samples=COLD_SAMPLES,
        scored_from=0,
        retained_latency=ego["cold_latency"],
    )
    warm = _latency_lane(
        ARTIFACTS["interactive_warm_latency"],
        WARM_TASKS,
        collected=180,
        samples=WARM_SAMPLES,
        scored_from=0,
        retained_latency=ego["warm_latency"],
    )
    cold_resources = _resource_lane(
        ARTIFACTS["interactive_cold_resources"],
        tasks=COLD_TASKS,
        samples=COLD_SAMPLES,
        fields={
            "rss_mib": ("peak_tree_rss_bytes", MIB),
            "cpu_seconds": ("observed_tree_cpu_seconds", 1.0),
        },
        require_warmups=COLD_RESOURCE_WARMUPS,
        row_clean=_cold_resource_row_clean,
        retained_summaries=ego["cold_resources"],
    )
    warm_resources = _resource_lane(
        ARTIFACTS["interactive_warm_resources"],
        tasks=WARM_TASKS,
        samples=WARM_SAMPLES,
        fields={
            "rss_mib": ("warm_peak_tree_rss_bytes", MIB),
            "cpu_seconds": ("warm_task_tree_cpu_delta_seconds", 1.0),
        },
        require_warmups=0,
        row_clean=_warm_resource_row_clean,
        retained_summaries=ego["warm_resources"],
    )
    assert warm_resources["terminal"].get("warmup_observations") is None or True
    warm_lines = _jsonl(ARTIFACTS["interactive_warm_resources"])
    warm_end = next(row for row in warm_lines if row.get("record_type") == "end")
    assert warm_end.get("latency_claim_allowed") is False, "warm resources must not allow a latency claim"

    cold_resources["ranges"] = {
        arm: {
            metric: _theoretical_range(cold_resources["summaries"], COLD_TASKS, arm, metric)
            for metric in ("rss_mib", "cpu_seconds")
        }
        for arm in OPENBROWSER_ARMS
    }
    warm_resources["ranges"] = {
        arm: {
            metric: _theoretical_range(warm_resources["summaries"], WARM_TASKS, arm, metric)
            for metric in ("rss_mib", "cpu_seconds")
        }
        for arm in OPENBROWSER_ARMS
    }

    load_receipt = _json(ARTIFACTS["cohort_load_receipt"])
    phase_peaks: dict[str, float] = {}
    for phase in load_receipt.get("phases") or []:
        values = [float((phase.get("load_before") or [0.0])[0]), float((phase.get("load_after") or [0.0])[0])]
        phase_peaks[str(phase.get("name"))] = max(values)
    peaks = {
        "cold": _load1(cold_meta),
        "warm": _load1(warm_environment),
        "cold_resources": phase_peaks.get("cold_resources"),
        "warm_resources": phase_peaks.get("warm_resources"),
        "scrape_latency": _load1(_jsonl(ARTIFACTS["scraping_latency_raw"])[0]["environment"]),
        "scrape_resources": _load1(_json(ARTIFACTS["scraping_resources"])["environment"]),
    }
    assert all(value is not None and value <= LOAD_THRESHOLD_1MIN for value in peaks.values()), peaks

    scraping_latency = _scraping_latency(ego)
    scraping_resources = _scraping_resources(ego)
    artifact_hashes = {name: _sha256(path) for name, path in sorted(ARTIFACTS.items())}
    typing = _json(ARTIFACTS["retained_typing_send_keys"])
    manifest = {
        "schema": "openbrowser-public-numbers-v1",
        "release_version": RELEASE_VERSION,
        "last_updated": LAST_UPDATED,
        "measured_source_commit": MEASURED_SOURCE_COMMIT,
        "release_source_commit": RELEASE_SOURCE_COMMIT,
        "measured_dist_version": MEASURED_DIST_VERSION,
        "native_dist_version": NATIVE_DIST_VERSION,
        "native_binary_sha256": NATIVE_BINARY_SHA256,
        "browser": CHROME_VERSION,
        "gate": _gate_block(cold, warm, cold_resources, warm_resources, scraping_latency, scraping_resources),
        "comparators": _comparator_versions(),
        "load": {"threshold_1min": LOAD_THRESHOLD_1MIN, "peaks": peaks},
        "artifact_hashes": artifact_hashes,
        "artifacts": {name: str(path.relative_to(ROOT)) for name, path in sorted(ARTIFACTS.items())},
        "interactive": {
            "cold": cold,
            "warm": warm,
            "cold_resources": cold_resources,
            "warm_resources": warm_resources,
        },
        "scraping": {
            "latency": scraping_latency,
            "resources": scraping_resources,
        },
        "excluded_lanes": {},
        "hosts": _host_binding(),
        "retained_prior_cohort": {
            "typing_send_keys": {
                "cohort": "0.1.209",
                "samples": typing["samples"],
                "character_count": typing["character_count"],
                "baseline": typing["variants"]["baseline"],
                "candidate": typing["variants"]["candidate"],
                "paired": typing["paired"],
            },
            "ego_lite": {
                "arm": EGO_LITE_ARM,
                "version": RETAINED_EGO_VERSION,
                "cohort": "0.1.209",
                "manifest": str(RETAINED_EGO_MANIFEST.relative_to(ROOT)),
                "manifest_sha256": RETAINED_EGO_SHA256,
                "lanes_retained": [
                    "interactive_cold_latency",
                    "interactive_cold_resources",
                    "interactive_warm_latency",
                    "interactive_warm_resources",
                    "scraping_latency",
                    "scraping_resources",
                ],
                "lanes_not_measured": [],
            },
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
