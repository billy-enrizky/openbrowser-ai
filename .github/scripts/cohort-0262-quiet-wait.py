#!/usr/bin/env python3
"""Wait until the 1-minute load average stays under a target before a cohort lane.

The analyzer keeps the same 4.0 load gate. This helper only gives the
1-minute average time to decay after the previous lane ends; if the wait times
out the lane still runs and the analyzer reports the load exposure.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from typing import Any


def wait_for_quiet(
    target: float,
    hold: float,
    interval: float,
    timeout: float,
    *,
    load: Callable[[], tuple[float, float, float]] = os.getloadavg,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    started = monotonic()
    quiet_since: float | None = None
    while True:
        load1 = float(load()[0])
        now = monotonic()
        if load1 <= target:
            if quiet_since is None:
                quiet_since = now
            if now - quiet_since >= hold:
                return {"quiet": True, "seconds": round(now - started, 1), "load1": round(load1, 3)}
        else:
            quiet_since = None
        if now - started >= timeout:
            return {"quiet": False, "seconds": round(now - started, 1), "load1": round(load1, 3)}
        sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=2.0, help="largest 1-minute load average allowed")
    parser.add_argument("--hold", type=float, default=30.0, help="seconds the load must stay under the target")
    parser.add_argument("--interval", type=float, default=5.0, help="seconds between load readings")
    parser.add_argument("--timeout", type=float, default=900.0, help="give up waiting after this many seconds")
    args = parser.parse_args()
    result = wait_for_quiet(args.target, args.hold, args.interval, args.timeout)
    if result["quiet"]:
        print(f"quiet after {result['seconds']}s: load1={result['load1']}", flush=True)
    else:
        print(
            f"quiet wait timed out after {result['seconds']}s: load1={result['load1']}; "
            "the lane runs and the analyzer keeps the 4.0 load gate",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
