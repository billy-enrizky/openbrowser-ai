"""Paired interleaved A/B for the send_keys text-entry character delay.

The harness uses a fresh daemon, browser, HOME, and fixture for each sample.
It alternates the legacy 18 ms character budget and the fast 0 ms budget, and
it fails unless every sample returns the exact expected field value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.interactive import warm_benchmark
from benchmarks.interactive.adapters.openbrowser import OpenBrowserArm, _write_config
from benchmarks.interactive.run_benchmark import make_context

LOGGER = logging.getLogger("typing-latency-ab")
TEXT = "alice.bench@example.com"
VARIANTS = {"baseline": 0.018, "candidate": 0.0}
SCHEMA = "openbrowser-typing-latency-budget-v1"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(len(ordered) * fraction) - 1))]


def _version(binary: str) -> str:
    try:
        completed = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return completed.stdout.strip() or completed.stderr.strip()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _provenance(binary: str) -> dict[str, str]:
    """Return provenance for the binary under test, not the ambient environment."""
    return {
        "package_version": _version(binary),
        "binary_sha256": _sha256_file(binary),
    }


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _chrome_version() -> str:
    chrome = os.environ.get("CHROME_BIN", "").strip()
    if not chrome:
        return ""
    return _version(chrome)


def run_one(binary: str, delay: float, sample: int, workdir: Path) -> dict:
    os.environ["OPENBROWSER_TYPE_CHAR_DELAY_SECONDS"] = str(delay)
    arm = OpenBrowserArm(binary=binary, fast_selectors=True)
    root_ctx = make_context("typing-ab", "openbrowser-fast", sample, "", workdir)
    _write_config(root_ctx, extensions=False)
    server, thread = warm_benchmark.start_fixture()
    ctx = replace(root_ctx, task="wizard", sample=sample, base_url=server.base_url)
    code = f"""
import json as _json
await navigate({ctx.base_url + "/wizard"!r})
await click_selector('#name')
await evaluate("document.getElementById('name').focus(); true")
await send_keys(keys={TEXT!r})
print(_json.dumps({{"value": await evaluate("document.getElementById('name').value")}}))
"""
    try:
        arm.warmup(root_ctx)
        started = time.perf_counter()
        arm._invoke(ctx, code, 60)
        latency_ms = (time.perf_counter() - started) * 1000
        reported = arm._parse_last_json()
        value = reported.get("value")
        return {
            "sample": sample,
            "delay_seconds": delay,
            "latency_ms": latency_ms,
            "value": value,
            "ok": value == TEXT,
            "error": arm._result.error,
        }
    finally:
        warm_benchmark.stop_fixture(server, thread)
        arm.cleanup(root_ctx)
        shutil.rmtree(root_ctx.root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/ob-typing-ab"))
    args = parser.parse_args()
    if args.samples < 5:
        parser.error("--samples must be at least 5")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.workdir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample in range(args.samples):
        order = ("baseline", "candidate") if sample % 2 == 0 else ("candidate", "baseline")
        for label in order:
            row = run_one(args.binary, VARIANTS[label], sample, args.workdir)
            row["variant"] = label
            rows.append(row)
            LOGGER.info(
                "sample=%d variant=%s ok=%s latency_ms=%.3f",
                sample,
                label,
                row["ok"],
                row["latency_ms"],
            )
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {}
    for label in VARIANTS:
        values = [row["latency_ms"] for row in rows if row["variant"] == label and row["ok"]]
        summary[label] = {
            "n": len(values),
            "p50_ms": statistics.median(values) if values else None,
            "p95_ms": percentile(values, 0.95) if values else None,
            "p99_ms": max(values) if values else None,
            "min_ms": min(values) if values else None,
            "max_ms": max(values) if values else None,
        }
    deltas = []
    for sample in range(args.samples):
        pair = {row["variant"]: row for row in rows if row["sample"] == sample}
        if len(pair) == 2 and pair["baseline"]["ok"] and pair["candidate"]["ok"]:
            deltas.append(pair["baseline"]["latency_ms"] - pair["candidate"]["latency_ms"])
    random.seed(7)
    medians = []
    means = []
    for _ in range(20000):
        resample = [random.choice(deltas) for _ in deltas]
        medians.append(statistics.median(resample))
        means.append(statistics.mean(resample))
    medians.sort()
    means.sort()
    result = {
        "schema": SCHEMA,
        "measured_at": datetime.now(UTC).isoformat(),
        "base_commit": _git_commit(),
        **_provenance(args.binary),
        "surface": "Python CLI -> daemon -> send_keys",
        "browser": _chrome_version(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
        },
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "text": TEXT,
        "character_count": len(TEXT),
        "samples": args.samples,
        "variants": summary,
        "paired": {
            "pairs": len(deltas),
            "baseline_minus_candidate_p50_ms": statistics.median(deltas) if deltas else None,
            "baseline_minus_candidate_mean_ms": statistics.mean(deltas) if deltas else None,
            "median_95ci_ms": [medians[int(0.025 * len(medians))], medians[int(0.975 * len(medians)) - 1]]
            if deltas
            else None,
            "mean_95ci_ms": [means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1]] if deltas else None,
            "candidate_faster": sum(delta > 0 for delta in deltas),
            "baseline_faster": sum(delta < 0 for delta in deltas),
            "ties": sum(delta == 0 for delta in deltas),
        },
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return (
        0
        if all(item["n"] == args.samples for item in summary.values())
        and result["paired"]["pairs"] == args.samples
        and result["paired"]["candidate_faster"] == args.samples
        and result["paired"]["baseline_faster"] == 0
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
