"""Build the all-interface scraping resource scoreboard from one raw result.

The scoreboard compares the three configured OpenBrowser render modes with
every other measured interface on three fields:

- median sampled RSS
- maximum sampled RSS
- median CPU

OpenBrowser, Firecrawl Local, and the Playwright surfaces expose a service
tree. Lightpanda is a one-shot process, so its RSS falls back to the child
maximum and its CPU to the live process tree. Those fallbacks are part of the
published method, not a replacement boundary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

OPENBROWSER_ARMS = (
    "openbrowser-full",
    "openbrowser-lightweight",
    "openbrowser-no-render",
)
OTHER_ARMS = ("firecrawl-local", "lightpanda", "playwright-cli", "playwright-mcp", "ego-lite")
TASKS = ("asset_heavy", "js_list", "pagination", "static_article", "table")
METRICS = (
    ("rss_median", ("primary_rss_mb_p50", "child_maxrss_mb_max"), False),
    ("rss_max", ("primary_rss_mb_max", "child_maxrss_mb_max"), False),
    ("cpu_median", ("service_tree_cpu_ms_p50", "live_tree_cpu_ms_p50"), True),
)


def _first_value(group: dict[str, Any], names: tuple[str, ...]) -> float | None:
    for name in names:
        value = group.get(name)
        if value is not None:
            return float(value)
    return None


def build_scoreboard(
    payload: dict[str, Any],
    *,
    source_name: str,
    strict_lightpanda: dict[str, Any] | None = None,
) -> dict[str, Any]:
    groups = {(group["task"], group["arm"]): group for group in payload["groups"]}
    present = set(payload.get("arms", []))
    others = tuple(arm for arm in OTHER_ARMS if arm in present)
    validation_errors: list[str] = []
    strict_groups: dict[str, dict[str, Any]] = {}
    if strict_lightpanda is not None:
        for group in strict_lightpanda.get("groups", []):
            strict_groups[str(group["task"])] = group
            if not group.get("ok") or group.get("successes") != group.get("runs"):
                validation_errors.append(f"strict Lightpanda oracle or run failure: {group['task']}")
        for task in TASKS:
            if task not in strict_groups:
                validation_errors.append(f"missing strict Lightpanda group: {task}")
    for task in TASKS:
        for arm in (*OPENBROWSER_ARMS, *others):
            group = groups.get((task, arm))
            if group is None:
                validation_errors.append(f"missing group: {task}:{arm}")
                continue
            if not group.get("ok") or group.get("successes") != group.get("runs"):
                validation_errors.append(f"oracle or run failure: {task}:{arm}")
    cells: dict[str, dict[str, Any]] = {}
    unknowns: list[str] = []
    for task in TASKS:
        for openbrowser in OPENBROWSER_ARMS:
            for other in others:
                for metric, fields, strict in METRICS:
                    openbrowser_group = groups.get((task, openbrowser))
                    other_group = groups.get((task, other))
                    if openbrowser_group is None or other_group is None:
                        continue
                    openbrowser_value = _first_value(openbrowser_group, fields)
                    if other == "lightpanda" and strict_lightpanda is not None and task in strict_groups:
                        strict_field = {
                            "rss_median": "rss_median",
                            "rss_max": "rss_max",
                            "cpu_median": "cpu_median",
                        }[metric]
                        other_value = _first_value(strict_groups[task], (strict_field,))
                    else:
                        other_value = _first_value(other_group, fields)
                    key = f"{metric}:{task}:{openbrowser}:vs:{other}"
                    if openbrowser_value is None or other_value is None:
                        unknowns.append(key)
                        continue
                    cell = {
                        "ok": openbrowser_value < other_value,
                        "openbrowser": openbrowser_value,
                        "other": other_value,
                        "strict": strict,
                    }
                    if strict_lightpanda is not None:
                        cell["strict_substituted"] = other == "lightpanda"
                    cells[key] = cell
    losses = [key for key, cell in cells.items() if not cell["ok"]]
    expected = len(OPENBROWSER_ARMS) * len(TASKS) * len(others) * len(METRICS)
    return {
        "schema": "openbrowser-scraping-resources-scoreboard-v1",
        "cell_count": len(cells),
        "expected_cell_count": expected,
        "all_win": not losses and not unknowns and not validation_errors and len(cells) == expected,
        "validation_errors": validation_errors,
        "unknowns": unknowns,
        "warmups": payload.get("warmups"),
        "samples": payload.get("samples"),
        "methods": payload.get("environment", {}).get("method", ""),
        "arms": sorted(payload.get("arms", [])),
        "tasks": sorted(payload.get("tasks", [])),
        "input": source_name,
        "cells": cells,
        "losses": losses,
        **(
            {
                "strict_lightpanda": True,
                "strict_lightpanda_method": strict_lightpanda.get("environment", {}).get("method", ""),
            }
            if strict_lightpanda is not None
            else {}
        ),
    }


def _portable_source(path: Path) -> str:
    root = Path(__file__).resolve().parents[1]
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--strict-lightpanda", type=Path, default=None)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    strict = (
        json.loads(args.strict_lightpanda.read_text(encoding="utf-8")) if args.strict_lightpanda is not None else None
    )
    source_name = _portable_source(args.input)
    if args.strict_lightpanda is not None:
        source_name = f"{source_name} + {_portable_source(args.strict_lightpanda)}"
    scoreboard = build_scoreboard(payload, source_name=source_name, strict_lightpanda=strict)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8")
    print(
        f"{scoreboard['cell_count']}/{scoreboard['expected_cell_count']} cells, "
        f"{len(scoreboard['losses'])} losses, {len(scoreboard['unknowns'])} unknowns"
    )
    return 0 if scoreboard["all_win"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
