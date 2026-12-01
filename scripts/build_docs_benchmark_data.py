"""Build the interactive docs benchmark dataset from the pinned result summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.interactive.arms import ARM_SPECS, CANONICAL_ARMS
from benchmarks.interactive.plot_common import SCRAPING_ARM_STYLES

RESULTS = ROOT / "benchmarks" / "interactive" / "results"
SCRAPING_RESULTS = ROOT / "benchmarks" / "scraping" / "results"
OUTPUT = ROOT / "docs" / "snippets" / "benchmark-data.jsx"
MIB = 1024 * 1024

COLD_LATENCY = RESULTS / "results-cold-seven-arm-n5.summary.json"
WARM_LATENCY = RESULTS / "results-warm-seven-arm-n5.summary.json"
COLD_RESOURCES = RESULTS / "results-cold-resources-seven-arm-n5.summary.json"
WARM_RESOURCES = RESULTS / "results-warm-resources-seven-arm-n5.summary.json"
SCRAPING_LATENCY = SCRAPING_RESULTS / "results-scraping-latency-seven-arm-n5.json"
SCRAPING_RESOURCES = SCRAPING_RESULTS / "results-scraping-resources-seven-arm-n5-v4.json"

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
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["rows"] if isinstance(payload, dict) else payload


def _interactive_arms() -> list[dict]:
    return [
        {"id": name, "label": ARM_SPECS[name].label, "color": ARM_SPECS[name].color}
        for name in CANONICAL_ARMS
    ]


def _scraping_arms() -> list[dict]:
    return [
        {"id": name, "label": label, "color": color}
        for name, (label, color) in SCRAPING_ARM_STYLES.items()
    ]


def _metric(rows: dict[tuple[str, str], float | None], tasks, arms, *, kind: str) -> dict:
    return {
        "kind": kind,
        "rows": {
            task: {arm: value for arm in (entry["id"] for entry in arms) if (value := rows.get((task, arm))) is not None}
            for task, _ in tasks
        },
    }


def build_dataset() -> dict:
    cold_latency = {(row["task"], row["arm"]): row.get("p50_ms") for row in _rows(COLD_LATENCY)}
    warm_latency = {(row["task"], row["arm"]): row.get("warm_p50_ms") for row in _rows(WARM_LATENCY)}
    cold_rows = {(row["task"], row["arm"]): row for row in _rows(COLD_RESOURCES)}
    warm_rows = {(row["task"], row["arm"]): row for row in _rows(WARM_RESOURCES)}

    def resource(rows, field):
        return {
            key: (row.get("metrics", {}).get(field, {}).get("median") / MIB if row.get("metrics", {}).get(field, {}).get("median") else None)
            for key, row in rows.items()
        }

    cold_cpu = {
        key: row.get("metrics", {}).get("observed_child_cpu_seconds", {}).get("median")
        for key, row in cold_rows.items()
    }
    warm_cpu = {
        key: row.get("metrics", {}).get("warm_task_tree_cpu_delta_seconds", {}).get("median")
        for key, row in warm_rows.items()
    }

    interactive_arms = _interactive_arms()
    warm_tasks = WARM_TASKS

    scraping = json.loads(SCRAPING_LATENCY.read_text(encoding="utf-8"))
    scraping_latency = {
        (group["task"], group["arm"]): group.get("latency", {}).get("p50_ms")
        for group in scraping["groups"]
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
            "tasks": [{"id": task, "label": label, "badge": "Browser / Fixture"} for task, label in INTERACTIVE_TASKS],
            "arms": interactive_arms,
            "metrics": [
                {"id": "latency", "label": "Task time", "unit": "ms", **_metric(cold_latency, INTERACTIVE_TASKS, interactive_arms, kind="ms")},
                {"id": "memory", "label": "Memory", "unit": "MiB", **_metric(resource(cold_rows, "peak_child_tree_rss_bytes"), INTERACTIVE_TASKS, interactive_arms, kind="mib")},
                {"id": "footprint", "label": "Footprint", "unit": "MiB", **_metric(resource(cold_rows, "peak_child_footprint_bytes"), INTERACTIVE_TASKS, interactive_arms, kind="mib")},
                {"id": "cpu", "label": "CPU", "unit": "s", **_metric(cold_cpu, INTERACTIVE_TASKS, interactive_arms, kind="seconds")},
            ],
        },
        {
            "id": "warm",
            "label": "Warm interactive",
            "tasks": [{"id": task, "label": label, "badge": "Browser / Fixture"} for task, label in warm_tasks],
            "arms": interactive_arms,
            "metrics": [
                {"id": "latency", "label": "Task time", "unit": "ms", **_metric(warm_latency, warm_tasks, interactive_arms, kind="ms")},
                {"id": "memory", "label": "Memory", "unit": "MiB", **_metric(resource(warm_rows, "warm_peak_tree_rss_bytes"), warm_tasks, interactive_arms, kind="mib")},
                {"id": "footprint", "label": "Footprint", "unit": "MiB", **_metric(resource(warm_rows, "warm_peak_child_footprint_bytes"), warm_tasks, interactive_arms, kind="mib")},
                {"id": "cpu", "label": "CPU", "unit": "s", **_metric(warm_cpu, warm_tasks, interactive_arms, kind="seconds")},
            ],
        },
        {
            "id": "scraping",
            "label": "Scraping",
            "tasks": [
                {
                    "id": task,
                    "label": label,
                    "badge": "HTTP / Static" if task in ("static_article", "pagination", "table") else "Browser / JS",
                }
                for task, label in SCRAPING_TASKS
            ],
            "arms": scraping_arms,
            "note": "Lightpanda memory is primary-process RSS and its CPU is the live-tree fallback.",
            "metrics": [
                {"id": "latency", "label": "Task time", "unit": "ms", **_metric(scraping_latency, SCRAPING_TASKS, scraping_arms, kind="ms")},
                {"id": "memory", "label": "Memory", "unit": "MiB", **_metric(scraping_rss, SCRAPING_TASKS, scraping_arms, kind="mib")},
                {"id": "cpu", "label": "CPU", "unit": "ms", **_metric(scraping_cpu, SCRAPING_TASKS, scraping_arms, kind="ms")},
            ],
        },
    ]
    return {"lastUpdated": "December 1, 2026", "lanes": lanes}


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
