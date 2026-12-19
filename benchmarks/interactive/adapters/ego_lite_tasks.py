#!/usr/bin/env python3
"""Run one interactive benchmark task through ego-browser and report the observed result."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.ego_lite_memory import TreeSampler, find_pid  # noqa: E402
from benchmarks.interactive.fixtures.server import (  # noqa: E402
    ACCOUNT_SECRET,
    BENCH_PASSWORD,
    BENCH_USER,
    REPORT_SHA256,
    REPORT_SIZE,
)

DEFAULT_BINARY = str(Path.home() / ".local" / "bin" / "ego-browser")
from benchmarks.ego_lite_app import APP_PATH, LAUNCH_ARGS, app_version  # noqa: E402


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


PRELUDE = """const NAME = {name};
const BASE = {base};
const RESULT = {{}};
const task = await createTaskSpace(NAME);
const page = task.page("p1");
const text = async (p, selector) => p.evaluate((sel) => document.querySelector(sel)?.textContent?.trim() || "", selector);
await page.goto(BASE + {route});
"""

WIZARD = """
await page.waitForSelector("#name");
await page.fill("#name", "Alice Bench");
await page.fill("#email", "alice@example.com");
await page.click("#country-ca");
await page.waitForSelector("#province-on");
await page.click("#province-on");
await page.click("#step1-next");
await page.waitForSelector("#step2");
await page.click("#plan-pro");
await page.fill("#seats", "5");
await page.click("#step2-next");
await page.waitForSelector("#step3");
await page.click("#terms");
await page.click("#submit");
await page.waitForSelector("#quote");
RESULT.quote = await text(page, "#quote");
"""

MODAL = """
await page.click("#open-modal");
await page.waitForSelector("#modal");
await page.keyboard.press("Escape");
await page.waitForTimeout(350);
await page.click("#open-modal");
await page.waitForSelector("#project-search");
await page.fill("#project-search", "Atlas");
await page.waitForSelector("loc=role:option[name='Project Atlas']");
await page.click("loc=role:option[name='Project Atlas']");
await page.waitForFunction(() => document.querySelector("#selected-value")?.textContent?.trim() === "Project Atlas");
RESULT.selected = await text(page, "#selected-value");
"""

DOWNLOAD = """
const downloadPromise = page.waitForEvent("download", {{ timeout: 60000 }});
await page.click("#download-report");
const download = await downloadPromise;
await download.saveAs({download_path});
RESULT.filename = download.suggestedFilename();
RESULT.path = {download_path};
"""

TABS = """
await page.click("#compare");
let detail = null;
for (let index = 0; index < 150 && !detail; index += 1) {{
  const pages = await task.pages();
  for (const candidate of pages) {{
    const target = String(await candidate.url());
    if (target.includes("/detail")) {{ detail = candidate; break; }}
  }}
  if (!detail) await page.waitForTimeout(100);
}}
if (!detail) throw new Error("detail tab did not open");
await detail.waitForSelector("#approve");
await detail.click("#approve");
await detail.waitForSelector("#approved");
await page.waitForFunction(() => document.querySelector("#status")?.textContent?.trim() === "approved:42");
RESULT.status = await text(page, "#status");
RESULT.original_title = await page.title();
await detail.close();
"""

AUTH = f"""
await page.fill("#username", {json.dumps(BENCH_USER)});
await page.fill("#password", {json.dumps(BENCH_PASSWORD)});
await page.click("#login-submit");
await page.waitForSelector("#secret");
RESULT.phase1_secret = await text(page, "#secret");
await page.close();
const next = await task.newPage();
await next.goto(BASE + "/account");
await next.waitForSelector("#secret");
RESULT.secret = await text(next, "#secret");
"""

AUTH_PHASE1 = f"""
await page.fill("#username", {json.dumps(BENCH_USER)});
await page.fill("#password", {json.dumps(BENCH_PASSWORD)});
await page.click("#login-submit");
await page.waitForSelector("#secret");
RESULT.phase1_secret = await text(page, "#secret");
"""

AUTH_PHASE2 = """
await page.goto(BASE + "/account");
await page.waitForSelector("#secret");
RESULT.secret = await text(page, "#secret");
"""


def quit_ego_lite() -> None:
    """Terminate the ego lite process; the app blocks a scripted AppleScript quit."""
    found = subprocess.run(
        ["pgrep", "-f", "/Applications/ego lite.app/Contents/MacOS/ego lite"],
        capture_output=True,
        text=True,
        check=False,
    )
    pids = [line.strip() for line in found.stdout.splitlines() if line.strip().isdigit()]
    for pid in pids:
        subprocess.run(["kill", "-TERM", pid], capture_output=True, text=True, timeout=30, check=False)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        running = subprocess.run(
            ["pgrep", "-f", "/Applications/ego lite.app/Contents/MacOS/ego lite"],
            capture_output=True,
            text=True,
            check=False,
        )
        if running.returncode != 0:
            return
        time.sleep(0.5)
    raise RuntimeError("ego lite did not quit after SIGTERM")


def relaunch_ego_lite(binary: str) -> None:
    subprocess.run(
        ["open", "-a", "ego lite", "--args", *LAUNCH_ARGS],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            returncode, stdout, stderr, _ = run_ego(binary, 'console.log("RESULT:ready")\n', 20.0)
        except Exception:
            returncode, stdout, stderr = 1, "", ""
        if returncode == 0 and "RESULT:ready" in (stdout + stderr):
            return
        time.sleep(1.0)
    raise RuntimeError("ego lite did not become ready after relaunch")


TASKS = {
    "wizard": ("/wizard", WIZARD),
    "modal": ("/modal", MODAL),
    "download": ("/download", DOWNLOAD),
    "tabs": ("/tabs", TABS),
    "auth": ("/login", AUTH),
}


def build_script(task: str, base_url: str, space: str, download_path: str) -> str:
    route, body = TASKS[task]
    prelude = PRELUDE.format(name=json.dumps(space), base=json.dumps(base_url), route=json.dumps(route))
    extra = {"download_path": json.dumps(download_path)} if task == "download" else {}
    tail = 'console.log("RESULT:" + JSON.stringify(RESULT));\n'
    return prelude + body.format(**extra) + tail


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


def parse_result(stdout: str, stderr: str = "") -> dict | None:
    for line in reversed((stdout + "\n" + stderr).splitlines()):
        if line.startswith("RESULT:"):
            try:
                value = json.loads(line[len("RESULT:") :])
            except json.JSONDecodeError:
                return None
            return value if isinstance(value, dict) else None
    return None


def validate(task: str, result: dict, download_path: Path) -> list[str]:
    failures: list[str] = []
    if task == "wizard":
        if not str(result.get("quote", "")).startswith("Q-"):
            failures.append(f"quote={result.get('quote')!r}")
    elif task == "modal":
        if result.get("selected") != "Project Atlas":
            failures.append(f"selected={result.get('selected')!r}")
    elif task == "download":
        if not download_path.exists() or download_path.stat().st_size != REPORT_SIZE:
            failures.append(f"download missing or wrong size at {download_path}")
        else:
            digest = hashlib.sha256(download_path.read_bytes()).hexdigest()
            if digest != REPORT_SHA256:
                failures.append(f"download sha256={digest[:12]} expected={REPORT_SHA256[:12]}")
    elif task == "tabs":
        if result.get("status") != "approved:42":
            failures.append(f"status={result.get('status')!r}")
        if "Tabs Bench" not in str(result.get("original_title", "")):
            failures.append(f"original_title={result.get('original_title')!r}")
    elif task == "auth":
        if result.get("secret") != ACCOUNT_SECRET:
            failures.append(f"secret={result.get('secret')!r}")
        if not str(result.get("phase1_secret", "")).strip():
            failures.append("phase1_secret missing")
    else:
        failures.append(f"unknown task {task}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--downloads", default="")
    parser.add_argument("--sample", type=int, default=1)
    parser.add_argument("--binary", default=os.environ.get("EGO_BROWSER_BIN", DEFAULT_BINARY))
    parser.add_argument("--timeout", type=float, default=150.0)
    parser.add_argument("--restart-app", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    downloads = Path(args.downloads) if args.downloads else Path(tempfile.mkdtemp(prefix="ego-downloads-"))
    downloads.mkdir(parents=True, exist_ok=True)
    download_path = downloads / "report.csv"
    if download_path.exists():
        download_path.unlink()
    space = f"ob-bench-{args.task}-s{args.sample}-{os.getpid()}-{int(time.time())}"
    base = args.base_url.rstrip("/")
    if args.task == "auth" and args.restart_app:
        phase_space = f"{space}-p1"
        phase1 = (
            PRELUDE.format(name=json.dumps(phase_space), base=json.dumps(base), route=json.dumps("/login"))
            + AUTH_PHASE1
            + 'console.log("RESULT:" + JSON.stringify(RESULT));\n'
        )
        started = time.monotonic()
        stdout2 = ""
        stderr2 = ""
        memory_phase1: dict = {}
        memory_phase2: dict = {}
        try:
            pid1 = find_pid("/Applications/ego lite.app/Contents/MacOS/ego lite")
            sampler1 = TreeSampler(pid1) if pid1 else None
            if sampler1:
                sampler1.start()
            try:
                returncode, stdout, stderr, _ = run_ego(args.binary, phase1, args.timeout)
            finally:
                memory_phase1 = sampler1.stop() if sampler1 else {}
            first = parse_result(stdout, stderr) or {}
            quit_ego_lite()
            relaunch_ego_lite(args.binary)
            second_space = f"{space}-p2"
            phase2 = (
                PRELUDE.format(name=json.dumps(second_space), base=json.dumps(base), route=json.dumps("/account"))
                + AUTH_PHASE2
                + 'console.log("RESULT:" + JSON.stringify(RESULT));\n'
            )
            pid2 = find_pid("/Applications/ego lite.app/Contents/MacOS/ego lite")
            sampler2 = TreeSampler(pid2) if pid2 else None
            if sampler2:
                sampler2.start()
            try:
                returncode2, stdout2, stderr2, _ = run_ego(args.binary, phase2, args.timeout)
            finally:
                memory_phase2 = sampler2.stop() if sampler2 else {}
            result = {**first, **(parse_result(stdout2, stderr2) or {})}
            failures = validate("auth", result, download_path)
        except Exception as error:
            returncode, stdout, stderr = 1, "", str(error)
            returncode2 = 1
            result = {}
            failures = [f"{type(error).__name__}: {error}"]
        finally:
            try:
                run_ego(args.binary, cleanup_script(phase_space), 60.0)
            except Exception:
                pass
            try:
                run_ego(args.binary, cleanup_script(f"{space}-p2"), 60.0)
            except Exception:
                pass
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        receipt = {
            "verified_at": stamp,
            "task": "auth",
            "sample": args.sample,
            "result": "PASS" if not failures else "FAIL",
            "failures": failures,
            "reported": result,
            "restart_app": True,
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
            "memory": memory_phase2 or memory_phase1,
            "memory_phase1": memory_phase1,
            "memory_phase2": memory_phase2,
            "stdout_tail": (stdout + stdout2)[-800:],
            "stderr_tail": (stderr + stderr2)[-800:],
        }
        out = (
            Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="ego-receipt-")) / f"{stamp}-auth-restart.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=1))
        print(json.dumps({"result": receipt["result"], "failures": failures, "evidence": str(out)}, indent=1))
        return 0 if receipt["result"] == "PASS" else 1
    script = build_script(args.task, base, space, str(download_path))
    started = time.monotonic()
    try:
        pid = find_pid("/Applications/ego lite.app/Contents/MacOS/ego lite")
        sampler = TreeSampler(pid) if pid else None
        if sampler:
            sampler.start()
        try:
            returncode, stdout, stderr, elapsed = run_ego(args.binary, script, args.timeout)
        finally:
            memory = sampler.stop() if sampler else {}
        result = parse_result(stdout, stderr)
        failures: list[str] = []
        if returncode != 0:
            failures.append(f"ego-browser exited {returncode}: {(stderr or stdout).strip()[:400]}")
        if result is None:
            failures.append("no RESULT line in stdout")
            result = {}
        failures.extend(validate(args.task, result, download_path))
    except subprocess.TimeoutExpired:
        returncode, stdout, stderr, elapsed = 124, "", f"timeout after {args.timeout}s", args.timeout
        failures = ["timed out"]
        result = {}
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
        "reported": result,
        "returncode": returncode,
        "latency_ms": round(elapsed * 1000, 1),
        "stdout_tail": stdout[-800:],
        "stderr_tail": stderr[-800:],
        "binary": args.binary,
        "memory": memory,
    }
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="ego-receipt-")) / f"{stamp}-{args.task}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1))
    print(json.dumps({"result": verdict, "failures": failures, "evidence": str(out)}, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
