"""A public cohort must never ship a task or metric where OpenBrowser loses to ego lite."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/public_numbers/openbrowser-0.1.209.json"
INTERACTIVE_SURFACES = ("openbrowser-fast", "openbrowser-mcp-fast")
SCRAPING_SURFACES = (
    "openbrowser-full",
    "openbrowser-lightweight",
    "openbrowser-no-render",
)


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _compare_latency(
    lane: str,
    table: dict,
    surfaces: tuple[str, ...],
    metrics: tuple[str, ...],
    failures: list[str],
) -> None:
    for task, arms in sorted(table.items()):
        assert "ego-lite" in arms, f"{lane}:{task} has no ego-lite arm"
        for surface in surfaces:
            assert surface in arms, f"{lane}:{task} has no {surface} arm"
            for metric in metrics:
                expected = arms["ego-lite"].get(metric)
                actual = arms[surface].get(metric)
                if actual is None or expected is None or not actual < expected:
                    failures.append(f"{lane}:{task}:{surface}:{metric} {actual} !< {expected}")


def test_openbrowser_beats_ego_lite_on_every_published_metric() -> None:
    manifest = _manifest()
    failures: list[str] = []
    _compare_latency(
        "cold",
        manifest["interactive"]["cold"]["latency"],
        INTERACTIVE_SURFACES,
        ("p50_ms", "p95_ms", "p99_ms"),
        failures,
    )
    _compare_latency(
        "warm",
        manifest["interactive"]["warm"]["latency"],
        INTERACTIVE_SURFACES,
        ("p50_ms", "p95_ms", "p99_ms"),
        failures,
    )
    _compare_latency(
        "scraping_latency",
        manifest["scraping"]["latency"]["latency"],
        SCRAPING_SURFACES,
        ("p50_ms", "p95_ms"),
        failures,
    )
    _compare_latency(
        "scraping_resources_latency",
        manifest["scraping"]["resources"]["latency"],
        SCRAPING_SURFACES,
        ("p50_ms", "p95_ms"),
        failures,
    )

    summaries = manifest["interactive"]["warm_resources"]["summaries"]
    for metric, tasks in sorted(summaries.items()):
        for task, arms in sorted(tasks.items()):
            assert "ego-lite" in arms, f"warm_resources:{task} has no ego-lite arm"
            for surface in INTERACTIVE_SURFACES:
                for stat in ("median", "maximum"):
                    expected = arms["ego-lite"][stat]
                    actual = arms[surface][stat]
                    if not actual < expected:
                        failures.append(f"warm_resources:{task}:{surface}:{metric}.{stat} {actual} !< {expected}")

    resources = manifest["scraping"]["resources"]
    for section in ("memory", "cpu"):
        for task, arms in sorted(resources[section].items()):
            assert "ego-lite" in arms, f"scraping_resources:{section}:{task} has no ego-lite arm"
            for surface in SCRAPING_SURFACES:
                actual = arms[surface]
                expected = arms["ego-lite"]
                if not actual < expected:
                    failures.append(f"scraping_resources:{section}:{task}:{surface} {actual} !< {expected}")

    assert not failures, "OpenBrowser must beat ego lite on every published metric:\n" + "\n".join(failures)
