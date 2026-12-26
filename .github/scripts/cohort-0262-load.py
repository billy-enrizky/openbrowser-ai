#!/usr/bin/env python3
"""Append per-phase load1 readings to the cohort load receipt."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("before", "after"):
        raise SystemExit("usage: cohort-0262-load.py before|after PATH PHASE")
    mode, path_arg, phase = sys.argv[1], sys.argv[2], sys.argv[3]
    path = Path(path_arg)
    data = json.loads(path.read_text()) if path.is_file() else {}
    phases = data.setdefault("phases", [])
    load = [round(value, 3) for value in os.getloadavg()]
    if mode == "before":
        phases.append({"name": phase, "load_before": load})
    else:
        match = next((p for p in reversed(phases) if p.get("name") == phase and "load_after" not in p), None)
        if match is None:
            raise SystemExit(f"no open phase named {phase}")
        match["load_after"] = load
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"{mode} {phase} load1={load[0]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
