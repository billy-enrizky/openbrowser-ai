#!/usr/bin/env python3
"""Run one scraping benchmark task through ego-browser and apply the exact oracle."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.ego_lite_app import APP_PATH, app_version  # noqa: E402
from benchmarks.ego_lite_memory import TreeSampler, find_pid  # noqa: E402
from benchmarks.scraping.scrape_compare import (  # noqa: E402
    PAGE_COUNT,
    exact_assets,
    exact_js_list,
    exact_pagination,
    exact_static,
    exact_table,
)

DEFAULT_BINARY = str(Path.home() / ".local" / "bin" / "ego-browser")

PRELUDE = """const NAME = {name};
const BASE = {base};
const RESULT = {{}};
const task = await createTaskSpace(NAME);
const page = task.page("p1");
const text = async () => page.evaluate(() => document.body?.innerText || "");
"""

STATIC = """
await page.goto(BASE + "/static");
await page.waitForSelector("article[data-id='row-0']");
RESULT.content = await text();
"""

JS_LIST = """
await page.goto(BASE + "/js-list");
await page.waitForFunction(() => document.querySelectorAll("#items [data-sku]").length === 30);
RESULT.skus = await page.evaluate(() => [...document.querySelectorAll("#items [data-sku]")].map((node) => node.getAttribute("data-sku")));
"""

PAGINATION = f"""
RESULT.ids = [];
for (let index = 1; index <= {PAGE_COUNT}; index += 1) {{
  await page.goto(BASE + "/pagination?page=" + index);
  await page.waitForSelector("tbody tr[data-id]");
  const ids = await page.evaluate(() => [...document.querySelectorAll("tbody tr[data-id]")].map((node) => node.getAttribute("data-id")));
  RESULT.ids.push(...ids);
}}
"""

TABLE = """
await page.goto(BASE + "/table");
await page.waitForSelector("tbody tr[data-id]");
RESULT.rows = await page.evaluate(() => [...document.querySelectorAll("tbody tr[data-id]")].map((row) => [row.getAttribute("data-id"), ...[...row.querySelectorAll("td")].map((cell) => cell.textContent?.trim() || "")]));
"""

ASSETS = """
await page.goto(BASE + "/assets");
await page.waitForFunction(() => document.querySelectorAll("#headlines h2").length === 20);
RESULT.content = await text();
"""

TASKS = {
    "static_article": STATIC,
    "js_list": JS_LIST,
    "pagination": PAGINATION,
    "table": TABLE,
    "asset_heavy": ASSETS,
}


def build_script(task: str, base_url: str, space: str) -> str:
    prelude = PRELUDE.format(name=json.dumps(space), base=json.dumps(base_url.rstrip("/")))
    return prelude + TASKS[task] + 'console.log("RESULT:" + JSON.stringify(RESULT));\n'


def cleanup_script(space: str) -> str:
    return f"const task = await useTaskSpace({json.dumps(space)});\nawait task.finish({{ keep: [] }});\n"


def run_ego(binary: str, script: str, timeout: float) -> tuple[int, str, str, float]:
    started = time.monotonic()
    completed = subprocess.run(
        [binary, "nodejs"],
        input=script,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=os.environ.copy(),
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr, time.monotonic() - started


def wait_ready(binary: str, timeout: float = 120.0) -> float:
    """Return milliseconds until the running app answers one trivial script."""
    started = time.monotonic()
    deadline = started + timeout
    last = ""
    while time.monotonic() < deadline:
        try:
            returncode, stdout, stderr, _ = run_ego(binary, 'console.log("RESULT:ready")\n', 20.0)
        except Exception as error:
            returncode, stdout, stderr = 1, "", f"{type(error).__name__}: {error}"
        last = (stdout + stderr).strip()
        if returncode == 0 and "RESULT:ready" in last:
            return round((time.monotonic() - started) * 1000.0, 1)
        time.sleep(0.5)
    raise RuntimeError(f"ego lite did not become ready within {timeout:.0f}s: {last[:200]}")


def parse_result(stdout: str, stderr: str = "") -> dict | None:
    for line in reversed((stdout + "\n" + stderr).splitlines()):
        if line.startswith("RESULT:"):
            try:
                value = json.loads(line[len("RESULT:") :])
            except json.JSONDecodeError:
                return None
            return value if isinstance(value, dict) else None
    return None


def validate(task: str, result: dict) -> list[str]:
    if task == "static_article":
        return [] if exact_static(str(result.get("content") or "")) else ["static article oracle failed"]
    if task == "js_list":
        skus = result.get("skus")
        return [] if isinstance(skus, list) and exact_js_list([str(sku) for sku in skus]) else ["js list oracle failed"]
    if task == "pagination":
        ids = result.get("ids")
        return (
            []
            if isinstance(ids, list) and exact_pagination([str(item) for item in ids])
            else ["pagination oracle failed"]
        )
    if task == "table":
        rows = result.get("rows")
        return (
            []
            if isinstance(rows, list) and exact_table([[str(cell) for cell in row] for row in rows])
            else ["table oracle failed"]
        )
    if task == "asset_heavy":
        return [] if exact_assets(str(result.get("content") or "")) else ["asset oracle failed"]
    return [f"unknown task {task}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--sample", type=int, default=1)
    parser.add_argument("--binary", default=os.environ.get("EGO_BROWSER_BIN", DEFAULT_BINARY))
    parser.add_argument("--timeout", type=float, default=150.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    space = f"ob-scrape-{args.task}-s{args.sample}-{os.getpid()}-{int(time.time())}"
    script = build_script(args.task, args.base_url, space)
    started = time.monotonic()
    result: dict = {}
    failures: list[str] = []
    try:
        pid = find_pid("/Applications/ego lite.app/Contents/MacOS/ego lite")
        sampler = TreeSampler(pid) if pid else None
        if sampler:
            sampler.start()
        try:
            returncode, stdout, stderr, elapsed = run_ego(args.binary, script, args.timeout)
        finally:
            memory = sampler.stop() if sampler else {}
        result = parse_result(stdout, stderr) or {}
        if returncode != 0:
            failures.append(f"ego-browser exited {returncode}: {(stderr or stdout).strip()[:400]}")
        if not result:
            failures.append("no RESULT line in stdout")
        failures.extend(validate(args.task, result))
    except subprocess.TimeoutExpired:
        returncode, stdout, stderr, elapsed = 124, "", f"timeout after {args.timeout}s", args.timeout
        failures = ["timed out"]
    finally:
        try:
            run_ego(args.binary, cleanup_script(space), 60.0)
        except Exception:
            pass
    verdict = "PASS" if not failures else "FAIL"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    receipt = {
        "verified_at": stamp,
        "task": args.task,
        "sample": args.sample,
        "space": space,
        "result": verdict,
        "failures": failures,
        "reported_keys": sorted(result),
        "returncode": returncode,
        "latency_ms": round(elapsed * 1000, 1),
        "stdout_tail": stdout[-800:],
        "stderr_tail": stderr[-800:],
        "binary": args.binary,
        "memory": memory,
    }
    out = (
        Path(args.out)
        if args.out
        else Path(tempfile.mkdtemp(prefix="ego-scrape-receipt-")) / f"{stamp}-{args.task}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1))
    print(json.dumps({"result": verdict, "failures": failures, "evidence": str(out)}, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
