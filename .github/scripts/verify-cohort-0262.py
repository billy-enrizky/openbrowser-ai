#!/usr/bin/env python3
"""Verify the pinned 0.1.262 seven-arm cohort toolchain on a Linux runner.

Writes a preflight receipt: host fingerprint, per-tool version probes with the
exact command output, SHA-256 for the resolved binaries, the Chrome SUID sandbox
mode, and the load1 samples. Exits non-zero on any pin mismatch or missing tool.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

EXPECT = {
    "node": "22.24.0",
    "uv": "0.14.0",
    "chrome": "159.0.8154.112",
    "agent_browser": "0.45.1",
    "chrome_devtools_mcp": "1.17.0",
    "playwright_cli": "0.1.27",
    "playwright_mcp": "0.0.88",
    "browser_use": "1.0.12",
    "openbrowser": "0.1.262",
    "lightpanda": "1.0.11",
    "firecrawl_local": "0.1.1",
}


def run(cmd: list[str], timeout: int = 60) -> tuple[int, str]:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return done.returncode, (done.stdout + done.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, f"probe_error: {exc}"


def sha256(path: str) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def main() -> int:
    out = Path(sys.argv[1])
    fingerprint_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    load_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    env = os.environ
    root = env.get("COHORT_ROOT", "")
    node = f"{root}/node-22.24.0/bin/node"

    probes: dict[str, dict[str, object]] = {}
    failures: list[str] = []

    def probe(name: str, cmd: list[str]) -> None:
        code, output = run(cmd)
        expected = EXPECT[name]
        ok = code == 0 and expected in output
        probes[name] = {"cmd": cmd, "exit": code, "output": output[:1000], "expected": expected, "ok": ok}
        if not ok:
            failures.append(f"pin_mismatch:{name}:{output[:200]!r}")

    probe("node", [node, "--version"])
    probe("uv", [f"{root}/uv/uv", "--version"])
    probe("chrome", [env["CHROME_BIN"], "--version"])
    probe("agent_browser", [env["AGENT_BROWSER_BIN"], "--version"])
    probe("chrome_devtools_mcp", [node, "-p", f"require('{root}/npm/node_modules/chrome-devtools-mcp/package.json').version"])
    probe("playwright_cli", [node, "-p", f"require('{root}/playwright-native-0.0.88-0.1.27/node_modules/@playwright/cli/package.json').version"])
    probe("playwright_mcp", [node, "-p", f"require('{root}/playwright-native-0.0.88-0.1.27/node_modules/@playwright/mcp/package.json').version"])
    probe("browser_use", [env["BROWSER_USE_BIN"], "--version"])
    probe("openbrowser", [env["OPENBROWSER_BIN"], "--version"])
    probe("lightpanda", [env["LIGHTPANDA_BIN"], "version"])
    probe("firecrawl_local", [env["FIRECRAWL_LOCAL_BIN"], "--version"])

    # Chrome SUID sandbox helper: must be owned by root and mode 4755.
    sandbox = Path(env.get("CHROME_DEVEL_SANDBOX", ""))
    sandbox_info: dict[str, object] = {"path": str(sandbox)}
    try:
        info = sandbox.stat()
        sandbox_info.update(
            {
                "exists": True,
                "mode_octal": oct(info.st_mode & 0o7777),
                "uid": info.st_uid,
                "gid": info.st_gid,
                "suid_root": (info.st_mode & 0o4000) != 0 and info.st_uid == 0,
            }
        )
        if not sandbox_info["suid_root"]:
            failures.append("chrome_sandbox_not_suid_root")
    except OSError as exc:
        sandbox_info.update({"exists": False, "error": str(exc)})
        failures.append("chrome_sandbox_missing")

    binaries = {
        "chrome": env.get("CHROME_BIN", ""),
        "headless_shell": env.get("HEADLESS_SHELL", ""),
        "chrome_sandbox": str(sandbox),
        "openbrowser_cli": env.get("OPENBROWSER_BIN", ""),
        "browser_use_cli": env.get("BROWSER_USE_BIN", ""),
        "agent_browser_cli": env.get("AGENT_BROWSER_BIN", ""),
        "lightpanda": env.get("LIGHTPANDA_BIN", ""),
        "firecrawl_local": env.get("FIRECRAWL_LOCAL_BIN", ""),
    }
    hashes = {}
    for name, path in binaries.items():
        resolved = os.path.realpath(path) if path and os.path.exists(path) else None
        hashes[name] = {"path": path, "resolved": resolved, "sha256": sha256(path) if path else None, "exists": bool(resolved)}

    fingerprint_text = fingerprint_path.read_text() if fingerprint_path and fingerprint_path.is_file() else ""
    fingerprint = {"raw": fingerprint_text}
    for line in fingerprint_text.splitlines():
        if line.startswith("nproc="):
            fingerprint["nproc"] = line.split("=", 1)[1]
        elif line.startswith("cpuinfo_processors="):
            fingerprint["cpuinfo_processors"] = line.split("=", 1)[1]
        elif line.startswith("MemTotal:"):
            fingerprint["memtotal_kb"] = line.split()[1]
        elif line.startswith("cpu_max="):
            fingerprint["cgroup_cpu_max"] = line.split("=", 1)[1]
        elif line.startswith("memory_max="):
            fingerprint["cgroup_memory_max"] = line.split("=", 1)[1]
        elif line.startswith("Linux "):
            fingerprint["uname"] = line
        elif line.startswith("PRETTY_NAME="):
            fingerprint["os"] = line.split("=", 1)[1].strip('"')

    load_samples: list[dict[str, object]] = []
    current_time = None
    if load_path and load_path.is_file():
        for line in load_path.read_text().splitlines():
            text = line.strip()
            if re.fullmatch(r"\d\d:\d\d:\d\d", text):
                current_time = text
            elif current_time and re.fullmatch(r"[\d.]+ [\d.]+ [\d.]+ \d+/\d+ \d+", text):
                a, b, c = text.split()[:3]
                load_samples.append({"time_utc": current_time, "load1": float(a), "load5": float(b), "load15": float(c)})
                current_time = None
    load_summary: dict[str, object] = {"n": len(load_samples)}
    if load_samples:
        values = [float(s["load1"]) for s in load_samples]
        load_summary.update({"load1_min": min(values), "load1_max": max(values), "load1_mean": round(statistics.mean(values), 4)})
        load_summary["gate_threshold"] = 4.0
        load_summary["gate_pass"] = max(values) <= 4.0

    receipt = {
        "schema": "openbrowser-cohort-preflight-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": env.get("OPENBROWSER_SOURCE_COMMIT", ""),
        "pins": EXPECT,
        "probes": probes,
        "hashes": hashes,
        "chrome_sandbox": sandbox_info,
        "host_fingerprint": fingerprint,
        "load_samples": load_samples,
        "load_summary": load_summary,
        "failures": failures,
        "result": "pass" if not failures else "fail",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"result": receipt["result"], "failures": failures, "load_summary": load_summary}, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
