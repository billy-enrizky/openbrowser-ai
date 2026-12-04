"""Measure Lightpanda's per-fetch child RSS and CPU for the strict resource audit.

The published resource scoreboard keeps Lightpanda's historical fallback:
``child_maxrss_mb`` from ``RUSAGE_CHILDREN`` and live-tree CPU because the
one-shot child is not a declared service root. That fallback is a cumulative
high-water mark for RSS and includes controller CPU for CPU. This sidecar
measures the actual child process tree for each task with the same five
fixtures, one warmup, five scored samples, and exact ordered oracles.

It does not replace the published scoreboard. It supplies the strict-boundary
audit beside it.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import resource as resource_module
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from .scrape_compare import TASKS, FixtureServer, LightpandaArm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class StrictFetch:
    """Run one Lightpanda fetch while sampling only its child process tree."""

    def __init__(self, arm: LightpandaArm) -> None:
        self.arm = arm
        self.rss_mb = 0.0
        self.cpu_ms = 0.0

    def reset(self) -> None:
        self.rss_mb = 0.0
        self.cpu_ms = 0.0

    def __call__(
        self,
        url: str,
        dump: str,
        *,
        wait_ms: int | None = None,
        wait_script: str | None = None,
    ) -> str:
        command = [self.arm.binary, "fetch", url, "--dump", dump, "--json"]
        if wait_ms is not None:
            command.extend(["--wait-ms", str(wait_ms), "--wait-until", "load"])
        if wait_script is not None:
            command.extend(["--wait-script", wait_script])
        before = resource_module.getrusage(resource_module.RUSAGE_CHILDREN)
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child = psutil.Process(process.pid)
        stop = threading.Event()
        peak = 0

        def sample() -> None:
            nonlocal peak
            while not stop.is_set():
                total = 0
                try:
                    processes = [child, *child.children(recursive=True)]
                except psutil.Error:
                    processes = []
                for item in processes:
                    try:
                        total += item.memory_info().rss
                    except psutil.Error:
                        continue
                peak = max(peak, total)
                time.sleep(0.001)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        stdout, stderr = process.communicate()
        stop.set()
        sampler.join(timeout=1)
        after = resource_module.getrusage(resource_module.RUSAGE_CHILDREN)
        if process.returncode != 0:
            detail = (stderr or stdout)[-500:]
            raise RuntimeError(f"lightpanda fetch exited {process.returncode}: {detail}")
        self.rss_mb = max(self.rss_mb, peak / (1024 * 1024))
        self.cpu_ms += max(
            0.0,
            ((after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)) * 1000.0,
        )
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"lightpanda returned invalid JSON: {error}") from error
        if payload.get("error"):
            raise RuntimeError(f"lightpanda fetch error: {payload['error']}")
        return str(payload.get("content") or "")


async def _run(args: argparse.Namespace) -> int:
    binary = Path(
        await asyncio.to_thread(
            lambda: Path(args.lightpanda_bin or os.environ.get("LIGHTPANDA_BIN") or "").expanduser().resolve()
        )
    )
    if not await asyncio.to_thread(binary.is_file):
        raise SystemExit("Pass --lightpanda-bin or set LIGHTPANDA_BIN")
    arm = LightpandaArm(str(binary))
    strict = StrictFetch(arm)
    arm._fetch = strict  # type: ignore[method-assign]
    server = FixtureServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = server.base_url
    records: list[dict[str, Any]] = []
    try:
        for task in args.tasks:
            method = TASKS[task]
            strict.reset()
            warmup = await getattr(arm, method)(base)
            if not warmup[0]:
                raise RuntimeError(f"warmup oracle failed: {task}: {warmup[2]}")
            for sample in range(args.samples):
                strict.reset()
                started = time.perf_counter()
                ok, output, detail = await getattr(arm, method)(base)
                record = {
                    "task": task,
                    "sample": sample,
                    "ok": bool(ok),
                    "rss_mb": round(strict.rss_mb, 3),
                    "cpu_ms": round(strict.cpu_ms, 3),
                    "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    "output_bytes": len(output.encode()),
                    "detail": detail,
                }
                records.append(record)
                print(
                    f"{task:<16} sample {sample} ok={'yes' if ok else 'no'} "
                    f"rss={record['rss_mb']:.2f}MB cpu={record['cpu_ms']:.2f}ms",
                    flush=True,
                )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    groups = []
    for task in args.tasks:
        items = [item for item in records if item["task"] == task]
        ok = [item for item in items if item["ok"]]
        groups.append(
            {
                "task": task,
                "arm": "lightpanda-strict",
                "successes": len(ok),
                "runs": len(items),
                "ok": len(ok) == len(items) and bool(items),
                "rss_median": statistics.median(item["rss_mb"] for item in ok) if ok else None,
                "rss_max": max(item["rss_mb"] for item in ok) if ok else None,
                "cpu_median": statistics.median(item["cpu_ms"] for item in ok) if ok else None,
                "errors": sorted({item["detail"] for item in items if item["detail"]}),
            }
        )
    payload = {
        "schema": "openbrowser-lightpanda-strict-resource-v1",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "source_commit": os.environ.get("OPENBROWSER_SOURCE_COMMIT", ""),
            "lightpanda_version": arm.version,
            "lightpanda_binary": str(binary),
            "lightpanda_binary_sha256": _sha256(binary),
            "method": "lightpanda-per-fetch-child-tree",
            "scope": "one Lightpanda child process tree per fetch; controller excluded",
            "sampler_interval_ms": 1,
            "cpu_source": "RUSAGE_CHILDREN",
        },
        "samples": args.samples,
        "warmups": args.warmups,
        "tasks": args.tasks,
        "groups": groups,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0 if all(group["ok"] for group in groups) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=sorted(TASKS),
        default=["static_article", "pagination", "table", "js_list", "asset_heavy"],
    )
    parser.add_argument("--lightpanda-bin", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
