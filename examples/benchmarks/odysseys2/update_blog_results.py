#!/usr/bin/env python3
"""Render the Odysseys2 blog results block from the public manifest.

The block is replaced between ``<!-- odysseys2-results:start -->`` and
``<!-- odysseys2-results:end -->``. Counts and durations come directly from
the manifest, so the prose cannot drift from the published evidence.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path
from typing import Any

START = "{/* odysseys2-results:start */}"
END = "{/* odysseys2-results:end */}"


def _ids(values: list[str]) -> str:
    return ", ".join(f"`{value}`" for value in values) if values else "none"


def _duration(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "not available"
    return f"{float(value):.3f} seconds"


def render_results(manifest: dict[str, Any]) -> str:
    transports = manifest.get("transports") or manifest.get("entries") or {}
    overall = manifest.get("overall") or {}
    both = int(overall.get("verified_perfect_tasks_both_transports") or 0)
    task_count = int(manifest.get("task_count") or 100)
    transport_rows = int(overall.get("transport_rows") or 2 * task_count)
    missing = int(
        overall.get("missing")
        if overall.get("missing") is not None
        else sum(int((transports.get(key) or {}).get("missing") or 0) for key in ("cli", "mcp"))
    )
    present = max(transport_rows - missing, 0)
    unresolved = int(overall.get("unresolved") or 0)
    lines = [
        START,
        "",
        "Every perfect row needs an original run and a distinct confirmation run, both with no "
        "per-task time limit, exact agent and judge models, providers, and reasoning efforts, no "
        "fallback, no schema repair, independent harness artifacts, and a score and item credit of 100. "
        "A later pair can replace a protocol-invalid earlier attempt, and all attempts remain in history.",
        "",
        f"The manifest has saved runs for {present} of {transport_rows} transport rows. "
        f"{unresolved} rows remain unresolved, including {missing} rows with no saved run.",
        "",
    ]
    if both == task_count:
        lines.append(f"All {task_count} tasks are verified perfect on both entries.")
    else:
        lines.append(
            f"{both} of {task_count} tasks are verified perfect on both entries. "
            "A task stays unresolved until both entries satisfy the same gate."
        )
    lines += [
        "",
        "| Entry | Verified perfect tasks | Pending confirmation | Mean present-row duration |",
        "| --- | --- | --- | ---: |",
    ]
    for key, label in (("cli", "OpenBrowser CLI"), ("mcp", "OpenBrowser MCP")):
        row = transports.get(key) or {}
        verified = row.get("verified_perfect_task_ids") or []
        pending = row.get("pending_confirmation_task_ids") or []
        lines.append(f"| {label} | {_ids(verified)} | {_ids(pending)} | {_duration(row.get('mean_duration'))} |")
    input_tokens = sum(int((transports.get(key) or {}).get("input_tokens") or 0) for key in ("cli", "mcp"))
    output_tokens = sum(int((transports.get(key) or {}).get("output_tokens") or 0) for key in ("cli", "mcp"))
    reasoning_tokens = sum(
        int((transports.get(key) or {}).get("reasoning_output_tokens") or 0) for key in ("cli", "mcp")
    )
    total_duration = sum(float((transports.get(key) or {}).get("total_duration") or 0.0) for key in ("cli", "mcp"))
    lines += [
        "",
        "Duration is the mean of the selected run for each present task row, including rows that "
        "do not satisfy the publication gate. It excludes unrun rows and does not estimate full-suite latency.",
        "",
        f"Selected-run token use across present rows is {input_tokens:,} input tokens and "
        f"{output_tokens:,} output tokens, including {reasoning_tokens:,} reasoning tokens. "
        f"Selected-run duration totals {total_duration:,.3f} seconds. Provider pricing is not part "
        "of the release, so this entry does not claim a dollar cost.",
        "",
        "For each present row, the [public manifest](https://github.com/billy-enrizky/"
        "openbrowser-ai/blob/main/benchmarks/public_numbers/openbrowser-odysseys2-codex.json) "
        "records the exact run IDs, result paths, model ID hashes, providers, no-limit timeout "
        "settings, and harness evidence. Missing rows have no run evidence. A finite-timeout run can "
        "remain in the run history, but it cannot satisfy this publication gate.",
        "",
        END,
    ]
    return "\n".join(lines)


def caption_data_uri(captions_path: Path) -> str:
    encoded = base64.b64encode(captions_path.read_bytes()).decode("ascii")
    return f"data:text/vtt;base64,{encoded}"


def update_caption_source(blog_path: Path, captions_path: Path) -> str:
    text = blog_path.read_text(encoding="utf-8")
    uri = caption_data_uri(captions_path)
    updated, count = re.subn(r'(<track\b[^>]*?\bsrc=")[^"]*(")', rf"\g<1>{uri}\g<2>", text, count=1)
    if count != 1:
        raise ValueError(f"{blog_path} is missing a caption track source")
    blog_path.write_text(updated, encoding="utf-8")
    return uri


def update_blog(manifest_path: Path, blog_path: Path, captions_path: Path | None = None) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    block = render_results(manifest)
    text = blog_path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{blog_path} is missing results markers")
    before, remainder = text.split(START, 1)
    _old, after = remainder.split(END, 1)
    updated = f"{before}{block}{after}"
    blog_path.write_text(updated, encoding="utf-8")
    if captions_path is not None:
        update_caption_source(blog_path, captions_path)
    return block


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--blog", type=Path, required=True)
    parser.add_argument("--captions", type=Path, default=None)
    args = parser.parse_args()
    print(update_blog(args.manifest, args.blog, args.captions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
