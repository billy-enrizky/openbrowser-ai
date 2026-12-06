"""Build the interactive docs benchmark dataset from the scored raw samples."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.interactive.arms import ARM_SPECS, CANONICAL_ARMS  # noqa: E402
from benchmarks.interactive.plot_common import SCRAPING_ARM_STYLES  # noqa: E402

RESULTS = ROOT / "benchmarks" / "interactive" / "results"
SCRAPING_RESULTS = ROOT / "benchmarks" / "scraping" / "results"
OUTPUT = ROOT / "docs" / "snippets" / "benchmark-data.jsx"
MIB = 1024 * 1024

COLD_LATENCY = RESULTS / "results-cold-seven-arm-2026-12-06-n6.jsonl"
WARM_LATENCY = RESULTS / "results-warm-seven-arm-2026-12-06-n6.jsonl"
COLD_RESOURCES = RESULTS / "results-cold-resources-seven-arm-2026-12-06-n5.jsonl"
WARM_RESOURCES = RESULTS / "results-warm-resources-seven-arm-2026-12-06-n6.jsonl"
SCRAPING_LATENCY = SCRAPING_RESULTS / "results-scraping-latency-seven-arm-2026-12-06-n10.json"
SCRAPING_RESOURCES = SCRAPING_RESULTS / "results-scraping-resources-seven-arm-2026-12-06-n5.json"

INTERACTIVE_TASKS = (
    ("wizard", "Form flow"),
    ("modal", "Modal filter"),
    ("download", "Click to download"),
    ("tabs", "Multiple tabs"),
    ("auth", "Login and resume"),
)
WARM_TASKS = INTERACTIVE_TASKS[:-1]
SCRAPING_TASKS = (
    ("static_article", "Static article"),
    ("pagination", "Pagination"),
    ("table", "Table"),
    ("js_list", "JS list"),
    ("asset_heavy", "Asset heavy"),
)


def _rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["rows"] if isinstance(payload, dict) else payload


def _nearest_rank(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))]


def _scored_latency(path: Path) -> dict[tuple[str, str], tuple[float | None, float | None]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in _rows(path):
        if row.get("sample", 0) < 1 or row.get("ok") is not True:
            continue
        if row.get("adapter_ok") is not True or row.get("oracle_ok") is not True:
            continue
        grouped.setdefault((row["task"], row["arm"]), []).append(float(row["latency_ms"]))
    return {key: (statistics.median(values), _nearest_rank(values, 0.95)) for key, values in grouped.items()}


def _scored_resource_median(path: Path, getter, *, min_sample: int = 1) -> dict[tuple[str, str], float | None]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in _rows(path):
        if row.get("sample", 0) < min_sample or row.get("ok") is not True or row.get("resource_ok") is False:
            continue
        value = getter(row)
        if value is None:
            continue
        grouped.setdefault((row["task"], row["arm"]), []).append(float(value))
    return {key: statistics.median(values) for key, values in grouped.items()}


def _interactive_arms() -> list[dict]:
    return [{"id": name, "label": ARM_SPECS[name].label, "color": ARM_SPECS[name].color} for name in CANONICAL_ARMS]


def _scraping_arms() -> list[dict]:
    return [{"id": name, "label": label, "color": color} for name, (label, color) in SCRAPING_ARM_STYLES.items()]


def _metric(rows: dict[tuple[str, str], float | None], tasks, arms, *, kind: str) -> dict:
    return {
        "kind": kind,
        "rows": {
            task: {
                arm: value for arm in (entry["id"] for entry in arms) if (value := rows.get((task, arm))) is not None
            }
            for task, _ in tasks
        },
    }


def build_dataset() -> dict:
    cold_scored = _scored_latency(COLD_LATENCY)
    warm_scored = _scored_latency(WARM_LATENCY)
    cold_latency = {key: value[0] for key, value in cold_scored.items()}
    cold_p95 = {key: value[1] for key, value in cold_scored.items()}
    warm_latency = {key: value[0] for key, value in warm_scored.items()}
    warm_p95 = {key: value[1] for key, value in warm_scored.items()}
    cold_memory = _scored_resource_median(
        COLD_RESOURCES,
        lambda row: row.get("resources", {}).get("peak_child_tree_rss_bytes"),
        min_sample=0,
    )
    cold_footprint = _scored_resource_median(
        COLD_RESOURCES,
        lambda row: row.get("resources", {}).get("peak_child_footprint_bytes"),
        min_sample=0,
    )
    cold_cpu = _scored_resource_median(
        COLD_RESOURCES,
        lambda row: row.get("resources", {}).get("observed_child_cpu_seconds"),
        min_sample=0,
    )
    warm_memory = _scored_resource_median(WARM_RESOURCES, lambda row: row.get("warm_peak_tree_rss_bytes"), min_sample=0)
    warm_footprint = _scored_resource_median(
        WARM_RESOURCES, lambda row: row.get("warm_peak_child_footprint_bytes"), min_sample=0
    )
    warm_cpu = _scored_resource_median(
        WARM_RESOURCES, lambda row: row.get("warm_task_tree_cpu_delta_seconds"), min_sample=0
    )

    interactive_arms = _interactive_arms()
    warm_tasks = WARM_TASKS

    scraping = json.loads(SCRAPING_LATENCY.read_text(encoding="utf-8"))
    scraping_latency = {
        (group["task"], group["arm"]): group.get("latency", {}).get("p50_ms") for group in scraping["groups"]
    }
    scraping_p95 = {
        (group["task"], group["arm"]): group.get("latency", {}).get("p95_ms") for group in scraping["groups"]
    }
    scraping_resources = json.loads(SCRAPING_RESOURCES.read_text(encoding="utf-8"))
    scraping_rss = {
        (group["task"], group["arm"]): (
            group.get("service_tree_rss_mb_p50")
            if group.get("service_tree_rss_mb_p50") is not None
            else group.get("primary_rss_mb_p50")
        )
        for group in scraping_resources["groups"]
    }
    scraping_cpu = {
        (group["task"], group["arm"]): (
            group.get("service_tree_cpu_ms_p50")
            if group.get("service_tree_cpu_ms_p50") is not None
            else group.get("live_tree_cpu_ms_p50")
        )
        for group in scraping_resources["groups"]
    }
    scraping_arms = _scraping_arms()

    lanes = [
        {
            "id": "cold",
            "label": "Cold interactive",
            "subject": "Interfaces",
            "tasks": [{"id": task, "label": label, "badge": "Browser / Fixture"} for task, label in INTERACTIVE_TASKS],
            "arms": interactive_arms,
            "metrics": [
                {
                    "id": "latency",
                    "label": "Task time",
                    "unit": "ms",
                    **_metric(cold_latency, INTERACTIVE_TASKS, interactive_arms, kind="ms"),
                },
                {
                    "id": "p95",
                    "label": "Task time p95",
                    "unit": "ms",
                    **_metric(cold_p95, INTERACTIVE_TASKS, interactive_arms, kind="ms"),
                },
                {
                    "id": "memory",
                    "label": "Memory",
                    "unit": "MiB",
                    **_metric(
                        {key: value / MIB for key, value in cold_memory.items() if value is not None},
                        INTERACTIVE_TASKS,
                        interactive_arms,
                        kind="mib",
                    ),
                },
                {
                    "id": "footprint",
                    "label": "Footprint",
                    "unit": "MiB",
                    **_metric(
                        {key: value / MIB for key, value in cold_footprint.items() if value is not None},
                        INTERACTIVE_TASKS,
                        interactive_arms,
                        kind="mib",
                    ),
                },
                {
                    "id": "cpu",
                    "label": "CPU",
                    "unit": "s",
                    **_metric(cold_cpu, INTERACTIVE_TASKS, interactive_arms, kind="seconds"),
                },
            ],
        },
        {
            "id": "warm",
            "label": "Warm interactive",
            "subject": "Interfaces",
            "tasks": [{"id": task, "label": label, "badge": "Browser / Fixture"} for task, label in warm_tasks],
            "arms": interactive_arms,
            "metrics": [
                {
                    "id": "latency",
                    "label": "Task time",
                    "unit": "ms",
                    **_metric(warm_latency, warm_tasks, interactive_arms, kind="ms"),
                },
                {
                    "id": "p95",
                    "label": "Task time p95",
                    "unit": "ms",
                    **_metric(warm_p95, warm_tasks, interactive_arms, kind="ms"),
                },
                {
                    "id": "memory",
                    "label": "Memory",
                    "unit": "MiB",
                    **_metric(
                        {key: value / MIB for key, value in warm_memory.items() if value is not None},
                        warm_tasks,
                        interactive_arms,
                        kind="mib",
                    ),
                },
                {
                    "id": "footprint",
                    "label": "Footprint",
                    "unit": "MiB",
                    **_metric(
                        {key: value / MIB for key, value in warm_footprint.items() if value is not None},
                        warm_tasks,
                        interactive_arms,
                        kind="mib",
                    ),
                },
                {
                    "id": "cpu",
                    "label": "CPU",
                    "unit": "s",
                    **_metric(warm_cpu, warm_tasks, interactive_arms, kind="seconds"),
                },
            ],
        },
        {
            "id": "scraping",
            "label": "Scraping",
            "subject": "Interfaces",
            "tasks": [
                {
                    "id": task,
                    "label": label,
                    "badge": "HTTP / Static" if task in ("static_article", "pagination", "table") else "Browser / JS",
                }
                for task, label in SCRAPING_TASKS
            ],
            "arms": scraping_arms,
            "note": "Lightpanda memory is cumulative child maximum RSS and its CPU is the live-tree fallback.",
            "metrics": [
                {
                    "id": "latency",
                    "label": "Task time",
                    "unit": "ms",
                    **_metric(scraping_latency, SCRAPING_TASKS, scraping_arms, kind="ms"),
                },
                {
                    "id": "p95",
                    "label": "Task time p95",
                    "unit": "ms",
                    **_metric(scraping_p95, SCRAPING_TASKS, scraping_arms, kind="ms"),
                },
                {
                    "id": "memory",
                    "label": "Memory",
                    "unit": "MiB",
                    **_metric(scraping_rss, SCRAPING_TASKS, scraping_arms, kind="mib"),
                },
                {
                    "id": "cpu",
                    "label": "CPU",
                    "unit": "ms",
                    **_metric(scraping_cpu, SCRAPING_TASKS, scraping_arms, kind="ms"),
                },
            ],
        },
    ]
    return {"lastUpdated": "December 6, 2026", "lanes": lanes}


def render(data: dict) -> str:
    body = json.dumps(data, indent=2, ensure_ascii=True)
    return (
        "// Generated by scripts/build_docs_benchmark_data.py from the pinned result summaries.\n"
        "// Regenerate with uv run python scripts/build_docs_benchmark_data.py.\n\n"
        f"export const benchmarkData = {body};\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = render(build_dataset())
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != expected:
            print("docs benchmark data differs from its sources; regenerate it")
            return 1
        print("docs benchmark data matches its sources")
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
