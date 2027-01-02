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

COLD_LATENCY = RESULTS / "results-cold-nine-arm-ob263-native-2026-12-29.jsonl"
WARM_LATENCY = RESULTS / "results-warm-nine-arm-ob263-native-2026-12-29.jsonl"
COLD_RESOURCES = RESULTS / "results-cold-resources-nine-arm-ob263-native-n5-2026-12-29.jsonl"
WARM_RESOURCES = RESULTS / "results-warm-resources-nine-arm-ob263-native-n5-2026-12-29.jsonl"
SCRAPING_LATENCY = SCRAPING_RESULTS / "results-scraping-latency-nine-arm-ob263-2026-12-30.json"
SCRAPING_RESOURCES = SCRAPING_RESULTS / "results-scraping-resources-nine-arm-ob263-2026-12-30.json"
PUBLIC_NUMBERS = ROOT / "benchmarks/public_numbers/openbrowser-0.1.268.json"
RETAINED_EGO_MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.209.json"
RETAINED_EGO_COLD_RESOURCES = RESULTS / "results-cold-resources-eight-arm-ob209-n5.jsonl"
UNPUBLISHED_ARMS = frozenset({"blood-browser", "bareweb"})
EGO_LITE_ARM = "ego-lite"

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
        if row.get("record_type") in {"run", "end", "warmup"}:
            continue
        if str(row.get("arm")) in UNPUBLISHED_ARMS:
            continue
        if row.get("ok") is not True:
            continue
        if row.get("adapter_ok") is not True or row.get("oracle_ok") is not True:
            continue
        grouped.setdefault((row["task"], row["arm"]), []).append(float(row["latency_ms"]))
    return {key: (statistics.median(values), _nearest_rank(values, 0.95)) for key, values in grouped.items()}


def _scored_resource_median(path: Path, getter) -> dict[tuple[str, str], float | None]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in _rows(path):
        if row.get("record_type") not in (None, "sample"):
            continue
        if str(row.get("arm")) in UNPUBLISHED_ARMS:
            continue
        if row.get("ok") is not True or row.get("resource_ok") is False:
            continue
        value = getter(row)
        if value is None:
            continue
        grouped.setdefault((row["task"], row["arm"]), []).append(float(value))
    return {key: statistics.median(values) for key, values in grouped.items()}


def _interactive_arms(present: set[str]) -> list[dict]:
    """Keep the canonical order but include only arms that have cohort data."""
    return [
        {"id": name, "label": ARM_SPECS[name].label, "color": ARM_SPECS[name].color}
        for name in CANONICAL_ARMS
        if name in present
    ]


def _scraping_arms(present: set[str]) -> list[dict]:
    """Keep the declared order but include only arms that have cohort data."""
    return [
        {"id": name, "label": label, "color": color}
        for name, (label, color) in SCRAPING_ARM_STYLES.items()
        if name in present
    ]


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


def _retained_ego() -> dict:
    return json.loads(RETAINED_EGO_MANIFEST.read_text(encoding="utf-8"))


def build_dataset() -> dict:
    ego = _retained_ego()
    cold_scored = _scored_latency(COLD_LATENCY)
    warm_scored = _scored_latency(WARM_LATENCY)
    cold_latency = {key: value[0] for key, value in cold_scored.items()}
    cold_p95 = {key: value[1] for key, value in cold_scored.items()}
    warm_latency = {key: value[0] for key, value in warm_scored.items()}
    warm_p95 = {key: value[1] for key, value in warm_scored.items()}

    cold_memory = _scored_resource_median(
        COLD_RESOURCES, lambda row: (row.get("resources") or {}).get("peak_tree_rss_bytes")
    )
    cold_cpu = _scored_resource_median(
        COLD_RESOURCES, lambda row: (row.get("resources") or {}).get("observed_tree_cpu_seconds")
    )
    ego_cold_memory = _scored_resource_median(
        RETAINED_EGO_COLD_RESOURCES, lambda row: (row.get("resources") or {}).get("peak_tree_rss_bytes")
    )
    ego_cold_cpu = _scored_resource_median(
        RETAINED_EGO_COLD_RESOURCES, lambda row: (row.get("resources") or {}).get("observed_tree_cpu_seconds")
    )
    warm_memory = _scored_resource_median(WARM_RESOURCES, lambda row: row.get("warm_peak_tree_rss_bytes"))
    warm_footprint = _scored_resource_median(WARM_RESOURCES, lambda row: row.get("warm_peak_child_footprint_bytes"))
    warm_cpu = _scored_resource_median(WARM_RESOURCES, lambda row: row.get("warm_task_tree_cpu_delta_seconds"))

    for task, _label in INTERACTIVE_TASKS:
        cell = ego["interactive"]["cold"]["latency"][task][EGO_LITE_ARM]
        cold_latency[(task, EGO_LITE_ARM)] = float(cell["p50_ms"])
        cold_p95[(task, EGO_LITE_ARM)] = float(cell["p95_ms"])
        cold_memory[(task, EGO_LITE_ARM)] = ego_cold_memory[(task, EGO_LITE_ARM)]
        cold_cpu[(task, EGO_LITE_ARM)] = ego_cold_cpu[(task, EGO_LITE_ARM)]
    for task, _label in WARM_TASKS:
        cell = ego["interactive"]["warm"]["latency"][task][EGO_LITE_ARM]
        warm_latency[(task, EGO_LITE_ARM)] = float(cell["p50_ms"])
        warm_p95[(task, EGO_LITE_ARM)] = float(cell["p95_ms"])
        summaries = ego["interactive"]["warm_resources"]["summaries"]
        warm_memory[(task, EGO_LITE_ARM)] = float(summaries["rss_mib"][task][EGO_LITE_ARM]["median"]) * MIB
        warm_cpu[(task, EGO_LITE_ARM)] = float(summaries["cpu_seconds"][task][EGO_LITE_ARM]["median"])

    cold_arms = _interactive_arms(
        {arm for _, arm in cold_latency} | {arm for _, arm in cold_memory} | {arm for _, arm in cold_cpu}
    )
    warm_arms = _interactive_arms(
        {arm for _, arm in warm_latency} | {arm for _, arm in warm_memory} | {arm for _, arm in warm_cpu}
    )

    scraping = json.loads(SCRAPING_LATENCY.read_text(encoding="utf-8"))
    scraping_latency = {
        (group["task"], group["arm"]): group.get("latency", {}).get("p50_ms")
        for group in scraping["groups"]
        if str(group.get("arm")) not in UNPUBLISHED_ARMS
    }
    scraping_p95 = {
        (group["task"], group["arm"]): group.get("latency", {}).get("p95_ms")
        for group in scraping["groups"]
        if str(group.get("arm")) not in UNPUBLISHED_ARMS
    }
    scraping_resources = json.loads(SCRAPING_RESOURCES.read_text(encoding="utf-8"))
    scraping_rss = {
        (group["task"], group["arm"]): (
            group.get("service_tree_rss_mb_p50")
            if group.get("service_tree_rss_mb_p50") is not None
            else group.get("primary_rss_mb_p50")
        )
        for group in scraping_resources["groups"]
        if str(group.get("arm")) not in UNPUBLISHED_ARMS
    }
    scraping_cpu = {
        (group["task"], group["arm"]): (
            group.get("service_tree_cpu_ms_p50")
            if group.get("service_tree_cpu_ms_p50") is not None
            else group.get("live_tree_cpu_ms_p50")
        )
        for group in scraping_resources["groups"]
        if str(group.get("arm")) not in UNPUBLISHED_ARMS
    }
    for task, _label in SCRAPING_TASKS:
        cell = ego["scraping"]["latency"]["latency"][task][EGO_LITE_ARM]
        scraping_latency[(task, EGO_LITE_ARM)] = float(cell["p50_ms"])
        scraping_p95[(task, EGO_LITE_ARM)] = float(cell["p95_ms"])
        scraping_rss[(task, EGO_LITE_ARM)] = float(ego["scraping"]["resources"]["memory"][task][EGO_LITE_ARM])
        scraping_cpu[(task, EGO_LITE_ARM)] = float(ego["scraping"]["resources"]["cpu"][task][EGO_LITE_ARM])
    scraping_arms = _scraping_arms({arm for _, arm in scraping_latency} | {arm for _, arm in scraping_rss})

    cold_metrics = [
        {
            "id": "latency",
            "label": "Task time",
            "unit": "ms",
            **_metric(cold_latency, INTERACTIVE_TASKS, cold_arms, kind="ms"),
        },
        {
            "id": "p95",
            "label": "Task time p95",
            "unit": "ms",
            **_metric(cold_p95, INTERACTIVE_TASKS, cold_arms, kind="ms"),
        },
        {
            "id": "memory",
            "label": "Memory",
            "unit": "MiB",
            **_metric(
                {key: value / MIB for key, value in cold_memory.items() if value is not None},
                INTERACTIVE_TASKS,
                cold_arms,
                kind="mib",
            ),
        },
        {
            "id": "cpu",
            "label": "CPU",
            "unit": "s",
            **_metric(cold_cpu, INTERACTIVE_TASKS, cold_arms, kind="seconds"),
        },
    ]
    warm_metrics = [
        {
            "id": "latency",
            "label": "Task time",
            "unit": "ms",
            **_metric(warm_latency, WARM_TASKS, warm_arms, kind="ms"),
        },
        {
            "id": "p95",
            "label": "Task time p95",
            "unit": "ms",
            **_metric(warm_p95, WARM_TASKS, warm_arms, kind="ms"),
        },
        {
            "id": "memory",
            "label": "Memory",
            "unit": "MiB",
            **_metric(
                {key: value / MIB for key, value in warm_memory.items() if value is not None},
                WARM_TASKS,
                warm_arms,
                kind="mib",
            ),
        },
        {
            "id": "cpu",
            "label": "CPU",
            "unit": "s",
            **_metric(warm_cpu, WARM_TASKS, warm_arms, kind="seconds"),
        },
    ]
    if any(value is not None for value in warm_footprint.values()):
        warm_metrics.append(
            {
                "id": "footprint",
                "label": "Footprint",
                "unit": "MiB",
                **_metric(
                    {key: value / MIB for key, value in warm_footprint.items() if value is not None},
                    WARM_TASKS,
                    warm_arms,
                    kind="mib",
                ),
            }
        )

    lanes = [
        {
            "id": "cold",
            "label": "Cold interactive",
            "subject": "Interfaces",
            "tasks": [{"id": task, "label": label, "badge": "Browser / Fixture"} for task, label in INTERACTIVE_TASKS],
            "arms": cold_arms,
            "note": "Cold-start memory is process-tree peak RSS sampled during each scored task.",
            "metrics": cold_metrics,
        },
        {
            "id": "warm",
            "label": "Warm interactive",
            "subject": "Interfaces",
            "tasks": [{"id": task, "label": label, "badge": "Browser / Fixture"} for task, label in WARM_TASKS],
            "arms": warm_arms,
            "note": "Warm-session memory is process-tree peak RSS sampled during each scored task.",
            "metrics": warm_metrics,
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
    public = json.loads(PUBLIC_NUMBERS.read_text(encoding="utf-8"))
    return {
        "lastUpdated": public["last_updated"],
        "releaseVersion": public["release_version"],
        "sourceCommit": public["measured_source_commit"],
        "lanes": lanes,
    }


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
