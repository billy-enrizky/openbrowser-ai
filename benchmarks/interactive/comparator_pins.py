"""Fail-closed version preflight for interactive benchmark comparators.

The cohort must run against the exact comparator and Chrome versions recorded
in the benchmark README. This module probes each installed binary, compares the
reported version to the expected pin, and refuses an unpinned comparator. It is
intentionally independent of the browser fixtures so it can run before a lane
starts and without opening a browser.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

try:
    from benchmarks.interactive.chrome_resolver import matched_chrome
except ModuleNotFoundError:  # direct script execution from benchmarks/interactive
    from chrome_resolver import matched_chrome

SCHEMA = "openbrowser-comparator-pins-v1"
CACHE = Path.home() / ".cache" / "openbrowser-interactive-bench"
OPENBROWSER_PREFIX = "openbrowser"

VersionRunner = Callable[[Sequence[str], float], str]


@dataclass(frozen=True)
class Pin:
    """One binary and the exact version identity it must report."""

    arm: str
    binary: Path
    expected: str | None
    pattern: str | None = None
    args: tuple[str, ...] = ("--version",)
    timeout: float = 15.0


def default_pins() -> dict[str, Pin]:
    """Return the current interactive comparator and Chrome pins."""
    ego_override = os.environ.get("EGO_BROWSER_BIN")
    if ego_override is not None:
        if not ego_override.strip():
            raise ValueError("EGO_BROWSER_BIN must name an executable")
        ego_binary = Path(ego_override)
    else:
        ego_binary = Path.home() / ".local" / "bin" / "ego-browser"
    try:
        chrome_binary = Path(matched_chrome())
    except ValueError:
        chrome_binary = Path("/nonexistent/CHROME_BIN")
    return {
        "agent-browser": Pin(
            "agent-browser",
            CACHE / "npm" / "node_modules" / ".bin" / "agent-browser",
            "agent-browser 0.45.1",
        ),
        "browser-use": Pin(
            "browser-use",
            CACHE / "browser-use-venv" / "bin" / "browser-use",
            "browser-use 1.0.12 (browser-harness 0.1.16)",
            pattern=r"browser-use 1\.0\.12 \(browser-harness 0\.1\.16\)",
        ),
        "chrome-devtools-mcp": Pin(
            "chrome-devtools-mcp", CACHE / "npm" / "node_modules" / ".bin" / "chrome-devtools-mcp", "1.17.0"
        ),
        "playwright-cli": Pin(
            "playwright-cli",
            CACHE / "playwright-native-0.0.88-0.1.27" / "node_modules" / ".bin" / "playwright-cli",
            "0.1.27",
        ),
        "playwright-mcp": Pin(
            "playwright-mcp",
            CACHE / "playwright-native-0.0.88-0.1.27" / "node_modules" / ".bin" / "playwright-mcp",
            "Version 0.0.88",
        ),
        "ego-lite": Pin("ego-lite", ego_binary, "ego-browser 0.6.5.39"),
        "blood-browser": Pin("blood-browser", CACHE / "blood-browser-0.1.12" / "blood-browser", "blood-browser 0.1.12"),
        "bareweb": Pin(
            "bareweb",
            CACHE / "bareweb-e1a8ffee" / "target" / "release" / "bareweb",
            "bareweb 0.1.0",
        ),
        "firecrawl-local": Pin(
            "firecrawl-local",
            Path.home() / ".local" / "firecrawl-tools" / "bin" / "firecrawl-local",
            "firecrawl-local 0.1.1",
        ),
        "lightpanda": Pin(
            "lightpanda",
            CACHE / "lightpanda-1.0.10" / "lightpanda",
            "1.0.10",
            args=("version",),
        ),
        "chrome": Pin(
            "chrome",
            chrome_binary,
            "Google Chrome for Testing 159.0.8154.112",
        ),
    }


def probe(command: Sequence[str], timeout: float) -> str:
    """Run a version command and return its first non-empty output line."""
    completed = subprocess.run(list(command), capture_output=True, text=True, timeout=timeout, check=False)
    text = completed.stdout.strip() or completed.stderr.strip()
    for line in text.splitlines():
        value = line.strip()
        if value:
            return value
    raise OSError("version command produced no output")


def classify(pin: Pin, observed: str | None = None, error: Exception | None = None) -> str:
    """Classify one probe result. Missing and unpinned results never pass."""
    if error is not None:
        return "missing"
    if pin.expected is None:
        return "recorded"
    if observed is not None and re.fullmatch(pin.pattern or re.escape(pin.expected), observed):
        return "match"
    return "mismatch"


def check_pins(
    pins: dict[str, Pin],
    *,
    requested: Iterable[str] | None = None,
    runner: VersionRunner = probe,
) -> dict:
    """Probe pins and return a JSON-safe report. A missing or mismatched pin fails closed."""
    names = list(requested) if requested is not None else list(pins)
    rows = []
    all_ok = True
    for name in names:
        if name.startswith(OPENBROWSER_PREFIX):
            continue
        pin = pins.get(name)
        if pin is None:
            all_ok = False
            rows.append({"arm": name, "binary": None, "expected": None, "observed": None, "status": "unpinned"})
            continue
        try:
            observed = runner([str(pin.binary), *pin.args], pin.timeout)
        except (OSError, subprocess.TimeoutExpired) as error:
            all_ok = False
            rows.append(
                {
                    "arm": pin.arm,
                    "binary": str(pin.binary),
                    "expected": pin.expected,
                    "observed": None,
                    "status": classify(pin, error=error),
                }
            )
            continue
        status = classify(pin, observed=observed)
        if status == "mismatch":
            all_ok = False
        rows.append(
            {
                "arm": pin.arm,
                "binary": str(pin.binary),
                "expected": pin.expected,
                "observed": observed,
                "status": status,
            }
        )
    return {
        "schema": SCHEMA,
        "checked_at": datetime.now(UTC).isoformat(),
        "all_ok": all_ok,
        "requested": names,
        "rows": rows,
    }


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=list(default_pins()))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = check_pins(default_pins(), requested=args.arms)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        write_report(report, args.output)
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
