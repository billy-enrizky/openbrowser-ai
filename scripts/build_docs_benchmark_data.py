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

COLD_LATENCY = RESULTS / "results-cold-seven-arm-n5-win.jsonl"
WARM_LATENCY = RESULTS / "results-warm-seven-arm-n5-win.jsonl"
COLD_RESOURCES = RESULTS / "results-cold-resources-seven-arm-n5-final.jsonl"
WARM_RESOURCES = RESULTS / "results-warm-resources-seven-arm-n5-final2.jsonl"
SCRAPING_LATENCY = SCRAPING_RESULTS / "results-scraping-latency-seven-arm-native-n10-final2.json"
SCRAPING_RESOURCES = SCRAPING_RESULTS / "results-scraping-resources-seven-arm-native-n5-final.json"
FIRECRAWL = SCRAPING_RESULTS / "results-firecrawl-final6-n10-interleaved.json"
LIGHTPANDA = SCRAPING_RESULTS / "results-lightpanda-final6-n10-interleaved.json"
BATCH = SCRAPING_RESULTS / "results-batch-firecrawl-final-n10.json"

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


def _scored_resource_median(path: Path, getter) -> dict[tuple[str, str], float | None]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in _rows(path):
        if row.get("sample", 0) < 1 or row.get("ok") is not True or row.get("resource_ok") is False:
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
        COLD_RESOURCES, lambda row: row.get("resources", {}).get("peak_child_tree_rss_bytes")
    )
    cold_footprint = _scored_resource_median(
        COLD_RESOURCES, lambda row: row.get("resources", {}).get("peak_child_footprint_bytes")
    )
    cold_cpu = _scored_resource_median(
        COLD_RESOURCES, lambda row: row.get("resources", {}).get("observed_child_cpu_seconds")
    )
    warm_memory = _scored_resource_median(WARM_RESOURCES, lambda row: row.get("warm_peak_tree_rss_bytes"))
    warm_footprint = _scored_resource_median(WARM_RESOURCES, lambda row: row.get("warm_peak_child_footprint_bytes"))
    warm_cpu = _scored_resource_median(WARM_RESOURCES, lambda row: row.get("warm_task_tree_cpu_delta_seconds"))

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

    def groups(path):
        return json.loads(path.read_text(encoding="utf-8"))["groups"]

    def group_latency(path, arms, field="p50_ms"):
        return {(group["task"], group["arm"]): group.get("latency", {}).get(field) for group in groups(path)}

    firecrawl_arms = [
        {"id": "firecrawl-local", "label": "Firecrawl Local", "color": "#c25b2a"},
        {"id": "openbrowser-full", "label": "OpenBrowser full", "color": "#0f6270"},
        {"id": "openbrowser-lightweight", "label": "OpenBrowser lightweight", "color": "#6db3ab"},
    ]
    lightpanda_arms = [
        {"id": "openbrowser-no-render", "label": "OpenBrowser no-render", "color": "#2f7f8a"},
        {"id": "lightpanda", "label": "Lightpanda", "color": "#8871b4"},
    ]
    batch_rows = [json.loads(line) for line in BATCH.read_text(encoding="utf-8").splitlines() if line.strip()]
    batch_medians = {}
    for row in batch_rows:
        batch_medians.setdefault(row["arm"], []).append(row["latency_ms"])
    batch_values = {
        ("batch", "openbrowser-batch"): statistics.median(batch_medians["openbrowser-http-batch"]),
        ("batch", "firecrawl-batch"): statistics.median(batch_medians["firecrawl-local-batch"]),
    }
    policy_values = {
        ("policy", "full"): 44.6,
        ("policy", "lightweight"): 44.6,
        ("policy", "no-render"): 31.3,
        ("policy", "no-render-no-assets"): 31.6,
    }
    policy_requests = {
        ("policy", "full"): 25,
        ("policy", "lightweight"): 4,
        ("policy", "no-render"): 2,
        ("policy", "no-render-no-assets"): 2,
    }
    policy_bytes = {
        ("policy", "full"): 2908,
        ("policy", "lightweight"): 1336,
        ("policy", "no-render"): 1174,
        ("policy", "no-render-no-assets"): 1174,
    }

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
            "id": "firecrawl",
            "label": "Firecrawl sequential",
            "subject": "Interfaces",
            "note": (
                "N 10 per arm and task, one warmup, interleaved. "
                "Firecrawl returns markdown pages; OpenBrowser returns structured rows."
            ),
            "tasks": [
                {
                    "id": task,
                    "label": label,
                    "badge": "HTTP / Static" if task in ("static_article", "pagination", "table") else "Browser / JS",
                }
                for task, label in SCRAPING_TASKS
            ],
            "arms": firecrawl_arms,
            "metrics": [
                {
                    "id": "latency",
                    "label": "Task time",
                    "unit": "ms",
                    **_metric(group_latency(FIRECRAWL, firecrawl_arms), SCRAPING_TASKS, firecrawl_arms, kind="ms"),
                },
                {
                    "id": "p95",
                    "label": "Task time p95",
                    "unit": "ms",
                    **_metric(
                        group_latency(FIRECRAWL, firecrawl_arms, "p95_ms"), SCRAPING_TASKS, firecrawl_arms, kind="ms"
                    ),
                },
            ],
        },
        {
            "id": "firecrawl-batch",
            "label": "Firecrawl batch",
            "subject": "Implementations",
            "note": (
                "Five pagination URLs. OpenBrowser uses scrape_pages concurrency 5 with no browser; "
                "Firecrawl submits one batch job."
            ),
            "tasks": [{"id": "batch", "label": "Five-page batch", "badge": "HTTP / Batch"}],
            "arms": [
                {"id": "openbrowser-batch", "label": "OpenBrowser no-browser batch", "color": "#0f6270"},
                {"id": "firecrawl-batch", "label": "Firecrawl Local batch", "color": "#c25b2a"},
            ],
            "metrics": [
                {
                    "id": "latency",
                    "label": "Task time",
                    "unit": "ms",
                    **_metric(
                        batch_values,
                        (("batch", "Five-page batch"),),
                        [{"id": "openbrowser-batch"}, {"id": "firecrawl-batch"}],
                        kind="ms",
                    ),
                },
            ],
        },
        {
            "id": "render-policy",
            "label": "Render asset policy illustration",
            "subject": "Render modes",
            "note": (
                "Legacy illustrative values with no retained samples, build receipt, or host-load record. "
                "Do not use as a measurement claim."
            ),
            "tasks": [{"id": "policy", "label": "Render asset policy", "badge": "Browser / Policy"}],
            "arms": [
                {"id": "full", "label": "Full", "color": "#0f6270"},
                {"id": "lightweight", "label": "Lightweight", "color": "#6db3ab"},
                {"id": "no-render", "label": "No-render", "color": "#2f7f8a"},
                {"id": "no-render-no-assets", "label": "CSS-plus-image control", "color": "#8871b4"},
            ],
            "metrics": [
                {
                    "id": "requests",
                    "label": "Requests",
                    "unit": "requests",
                    **_metric(
                        policy_requests,
                        (("policy", "Render asset policy"),),
                        [{"id": "full"}, {"id": "lightweight"}, {"id": "no-render"}, {"id": "no-render-no-assets"}],
                        kind="count",
                    ),
                },
                {
                    "id": "bytes",
                    "label": "Bytes",
                    "unit": "bytes",
                    **_metric(
                        policy_bytes,
                        (("policy", "Render asset policy"),),
                        [{"id": "full"}, {"id": "lightweight"}, {"id": "no-render"}, {"id": "no-render-no-assets"}],
                        kind="count",
                    ),
                },
                {
                    "id": "latency",
                    "label": "Scrape call time",
                    "unit": "ms",
                    **_metric(
                        policy_values,
                        (("policy", "Render asset policy"),),
                        [{"id": "full"}, {"id": "lightweight"}, {"id": "no-render"}, {"id": "no-render-no-assets"}],
                        kind="ms",
                    ),
                },
            ],
        },
        {
            "id": "lightpanda",
            "label": "Lightpanda no-render",
            "subject": "Interfaces",
            "note": (
                "N 10 per arm and task, one warmup, interleaved. Lightpanda starts a fresh process per fetch; "
                "pagination includes five process startups."
            ),
            "tasks": [
                {
                    "id": task,
                    "label": label,
                    "badge": "HTTP / Static" if task in ("static_article", "pagination", "table") else "Browser / JS",
                }
                for task, label in SCRAPING_TASKS
            ],
            "arms": lightpanda_arms,
            "metrics": [
                {
                    "id": "latency",
                    "label": "Task time",
                    "unit": "ms",
                    **_metric(group_latency(LIGHTPANDA, lightpanda_arms), SCRAPING_TASKS, lightpanda_arms, kind="ms"),
                },
                {
                    "id": "p95",
                    "label": "Task time p95",
                    "unit": "ms",
                    **_metric(
                        group_latency(LIGHTPANDA, lightpanda_arms, "p95_ms"), SCRAPING_TASKS, lightpanda_arms, kind="ms"
                    ),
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
    return {"lastUpdated": "December 3, 2026", "lanes": lanes}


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
