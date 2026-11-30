"""Dedicated OpenBrowser scraping worker for the resource lane (method v4).

The worker owns the BrowserSession in its own process tree so the resource
sampler measures the product and its Chrome, not the benchmark controller. The
protocol is one JSON object per line on stdin/stdout:

  {"op": "init", "name": ..., "mode": ..., "engine": ..., "chrome_path": ...}
  {"op": "prepare", "task": ...}
  {"op": "scrape", "params": {...}}
  {"op": "stop"}

Each request gets one response: {"ok": true, ...} or {"ok": false, "error": ...}.
Logs go to stderr; stdout carries only protocol lines.
"""

from __future__ import annotations

import asyncio
import json
import sys


async def main() -> int:
    from benchmarks.scraping.scrape_compare import BrowserArm

    arm: BrowserArm | None = None
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
                op = request.get("op")
                if op == "init":
                    arm = BrowserArm(
                        request["name"],
                        request["mode"],
                        engine=request.get("engine", "auto"),
                        chrome_path=request.get("chrome_path"),
                    )
                    await arm.start()
                    response = {"ok": True}
                elif op == "prepare":
                    if arm is None:
                        raise RuntimeError("worker is not initialized")
                    await arm.prepare(request["task"])
                    response = {"ok": True}
                elif op == "scrape":
                    if arm is None:
                        raise RuntimeError("worker is not initialized")
                    result = await arm.scrape(**request["params"])
                    response = {"ok": True, "result": result}
                elif op == "stop":
                    if arm is not None:
                        await arm.stop()
                        arm = None
                    response = {"ok": True}
                else:
                    response = {"ok": False, "error": f"unknown op: {op!r}"}
            except Exception as error:  # noqa: BLE001
                response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
            print(json.dumps(response), flush=True)
            if response.get("ok") and op == "stop":
                break
    finally:
        if arm is not None:
            try:
                await arm.stop()
            except Exception:  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
