"""Run warm-session interactive benchmarks for native browser interfaces.

The cold lane starts a new process tree, daemon, and browser for every task.
This lane starts each arm once, then runs every task against a fresh fixture
server. It measures steady-state task latency and keeps browser startup
separate. The auth task remains in the cold lane because it deliberately
restarts the browser to prove profile reuse across processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .adapters.base import ArmResult, RunContext
from .adapters.openbrowser import _write_config
from .arms import DEFAULT_ARMS, SUPPORTED_ARMS, WARM_METHOD_ID, WARM_METHOD_LABEL
from .comparator_pins import check_pins, default_pins, write_report
from .engine_preflight import configured_engine_pin
from .engine_session import EngineSession
from .fixtures.server import FixtureServer
from .measurement import MEASUREMENT_METHOD, TaskTimer
from .run_benchmark import _loads, make_arm
from .tasks import ORACLES

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results" / "results-warm.jsonl"
DEFAULT_WORKDIR = Path("/tmp/obib-warm-runs")
DEFAULT_COLD_RESULTS = None
CONTEXT_LAYOUT_VERSION = "private-token-v2"
WARM_TASKS = ("wizard", "modal", "download", "tabs")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def make_context(workdir: Path, arm_name: str) -> RunContext:
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="w-", dir=workdir))
    for name in ("downloads", "profile", "home", "tmp", "config"):
        (root / name).mkdir(parents=True, exist_ok=True)
    token = hashlib.sha1(f"warm-{arm_name}-{time.time_ns()}".encode()).hexdigest()[:10]
    return RunContext(
        task="wizard",
        arm=arm_name,
        sample=0,
        base_url="http://127.0.0.1:1",
        root=root,
        downloads=root / "downloads",
        profile=root / "profile",
        home=root / "home",
        tmp=root / "tmp",
        config=root / "config",
        session=f"w{token}",
    )


def start_fixture() -> tuple[FixtureServer, threading.Thread]:
    server = FixtureServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def stop_fixture(server: FixtureServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def clean_downloads(path: Path) -> None:
    for child in path.rglob("*"):
        if child.is_file():
            child.unlink()


def summarize(records: list[dict], cold: dict[tuple[str, str], float | None]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        groups.setdefault((record["task"], record["arm"]), []).append(record)
    rows: list[dict] = []
    for task in WARM_TASKS:
        for arm in SUPPORTED_ARMS:
            items = groups.get((task, arm), [])
            if not items:
                continue
            successes = [item for item in items if item["ok"]]
            latencies = [item["latency_ms"] for item in successes]
            warm_p50 = percentile(latencies, 0.50)
            cold_p50 = cold.get((task, arm))
            row = {
                "task": task,
                "arm": arm,
                "runs": len(items),
                "ok": len(successes),
                "warm_p50_ms": warm_p50,
                "warm_p95_ms": percentile(latencies, 0.95),
                "errors": sorted({item["error"] for item in items if item["error"]})[:3],
            }
            if (task, arm) in cold:
                row["cold_p50_ms"] = cold_p50
                row["speedup"] = (cold_p50 / warm_p50) if cold_p50 and warm_p50 else None
            rows.append(row)
    return rows


def cold_p50(path: Path | None) -> dict[tuple[str, str], float | None]:
    result: dict[tuple[str, str], list[float]] = {}
    if path is None or not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not record.get("ok"):
            continue
        key = (str(record.get("task")), str(record.get("arm")))
        result.setdefault(key, []).append(float(record["latency_ms"]))
    return {key: percentile(values, 0.50) for key, values in result.items()}


def print_table(rows: list[dict]) -> None:
    header = f"{'task':<10} {'arm':<20} {'ok':>5} {'cold p50':>10} {'warm p50':>10} {'warm p95':>10} {'speedup':>8}"
    print(header)
    print("-" * len(header))
    for row in rows:
        cold = f"{row['cold_p50_ms']:.0f}" if row.get("cold_p50_ms") else "n/a"
        warm = f"{row['warm_p50_ms']:.0f}" if row["warm_p50_ms"] else "n/a"
        p95 = f"{row['warm_p95_ms']:.0f}" if row["warm_p95_ms"] else "n/a"
        speedup = f"{row['speedup']:.2f}x" if row.get("speedup") else "n/a"
        print(
            f"{row['task']:<10} {row['arm']:<20} {row['ok']:>2}/{row['runs']:<2} "
            f"{cold:>10} {warm:>10} {p95:>10} {speedup:>8}"
        )
        for error in row["errors"]:
            print(f"    error: {error[:160]}")


def redact(value: str) -> str:
    """Hide the user home and never publish a worktree path."""
    text = str(value)
    if ".worktrees" in text:
        return "working copy"
    home = str(Path.home())
    return text.replace(home, "$HOME")


def _binary_version(binary: str) -> str:
    try:
        result = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _cleanup_warm_arm(arm: Any, ctx: RunContext, *, keep_runs: bool) -> None:
    arm.cleanup(ctx)
    if not keep_runs:
        shutil.rmtree(ctx.root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--tasks", nargs="+", default=list(WARM_TASKS))
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    parser.add_argument("--cold-results", type=Path, default=DEFAULT_COLD_RESULTS)
    parser.add_argument("--keep-runs", action="store_true")
    parser.add_argument("--native-cli", action="store_true", help="Emit the CLI spec for openbrowser-fast")
    parser.add_argument("--native-mcp", action="store_true", help="Emit the MCP spec for openbrowser-mcp-fast")
    parser.add_argument(
        "--rotate-arms",
        action="store_true",
        help="Rotate the arm order for each sample so host-load drift is balanced across arms.",
    )
    parser.add_argument(
        "--require-comparator-pins",
        action="store_true",
        help="Refuse the lane unless every requested comparator and Chrome reports its exact pinned version.",
    )
    parser.add_argument("--comparator-pins-report", type=Path, help="Write the comparator pin report to this path.")
    args = parser.parse_args()

    unknown_tasks = [task for task in args.tasks if task not in ORACLES]
    if unknown_tasks:
        parser.error(f"unknown tasks: {unknown_tasks}")
    if "auth" in args.tasks:
        parser.error("auth belongs to the cold lane because it restarts the browser")
    unknown_arms = [arm for arm in args.arms if arm not in SUPPORTED_ARMS]
    if unknown_arms:
        parser.error(f"unknown arms: {unknown_arms}")

    if args.require_comparator_pins:
        requested = list(args.arms)
        if any(not arm.startswith("openbrowser") for arm in requested):
            requested.append("chrome")
        report = check_pins(default_pins(), requested=requested)
        if args.comparator_pins_report:
            write_report(report, args.comparator_pins_report)
        print(json.dumps(report, indent=2, sort_keys=True))
        if not report["all_ok"]:
            print("comparator pins failed; refusing the lane", file=sys.stderr)
            return 2

    args.workdir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    environments: dict[str, dict] = {}
    prepared: dict[str, tuple[RunContext, Any, dict, float, EngineSession]] = {}
    native_specs: dict[str, dict | None] = {}
    engine_pin = configured_engine_pin()
    with ExitStack() as ownership:
        for arm_name in args.arms:
            root_ctx = make_context(args.workdir, arm_name)
            if arm_name in {"openbrowser", "openbrowser-fast", "openbrowser-mcp", "openbrowser-mcp-fast"}:
                _write_config(root_ctx, extensions=False)
            native_specs[arm_name] = None
            os.environ.pop("OPENBROWSER_NATIVE_SPEC", None)
            if args.native_cli and arm_name == "openbrowser-fast":
                from .adapters.native_spec import emit_native_spec

                emitted = emit_native_spec(root_ctx, blank_page_policy="pristine")
                os.environ["OPENBROWSER_NATIVE_SPEC"] = str(emitted["path"])
                native_specs[arm_name] = {"sha256": emitted["sha256"], "surface": "cli"}
            elif args.native_mcp and arm_name == "openbrowser-mcp-fast":
                from .adapters.native_spec import emit_mcp_spec

                emitted = emit_mcp_spec(root_ctx)
                os.environ["OPENBROWSER_NATIVE_SPEC"] = str(emitted["path"])
                native_specs[arm_name] = {"sha256": emitted["sha256"], "surface": "mcp"}
            arm = make_arm(arm_name)
            engine_session = EngineSession(engine_pin)
            arm_ownership = ownership.enter_context(ExitStack())
            arm_ownership.callback(_cleanup_warm_arm, arm, root_ctx, keep_runs=args.keep_runs)
            try:
                warmup_payload, warmup_ms = arm.warmup(root_ctx)
                engine_warmup = engine_session.capture_warm(arm, root_ctx)
                if engine_warmup is not None:
                    warmup_payload = {**warmup_payload, "engine": engine_warmup.public_proof()}
            except FileNotFoundError as error:
                print(f"{arm_name:<20} unavailable: {error}", flush=True)
                environments[arm_name] = {"unavailable": str(error)}
                arm_ownership.close()
                continue
            prepared[arm_name] = (root_ctx, arm, warmup_payload, warmup_ms, engine_session)
            environments[arm_name] = {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "binary": redact(getattr(arm, "binary", "")),
                "version": warmup_payload.get("browser_version")
                or (_binary_version(getattr(arm, "binary", "")) if getattr(arm, "binary", "") else ""),
                "warmup_ms": round(warmup_ms, 3),
                "warmup_payload": warmup_payload,
            }
            print(
                f"{arm_name:<20} warmup {warmup_ms:.0f} ms {json.dumps(warmup_payload, ensure_ascii=False)[:180]}",
                flush=True,
            )

        active_arms = [arm for arm in args.arms if arm in prepared]
        load_before = _loads()
        for sample in range(args.samples):
            for task in args.tasks:
                arm_order = list(active_arms)
                if args.rotate_arms and arm_order:
                    shift = sample % len(arm_order)
                    arm_order = arm_order[shift:] + arm_order[:shift]
                for order_index, arm_name in enumerate(arm_order):
                    root_ctx, arm, warmup_payload, warmup_ms, engine_session = prepared[arm_name]
                    server, thread = start_fixture()
                    if native_specs.get(arm_name):
                        os.environ["OPENBROWSER_NATIVE_SPEC"] = str(root_ctx.root / "native-spec.json")
                    else:
                        os.environ.pop("OPENBROWSER_NATIVE_SPEC", None)
                    ctx = replace(root_ctx, task=task, sample=sample, base_url=server.base_url)
                    if task == "download":
                        clean_downloads(ctx.downloads)
                    try:
                        engine_before = engine_session.verify_warm(arm, ctx)
                        with TaskTimer() as timer:
                            result = (
                                arm.run(ctx, cleanup=False)
                                if engine_before is None or engine_before.eligible
                                else ArmResult(ok=False, error=f"matched_engine_before:{engine_before.status}")
                            )
                        measurement = timer.public()
                        latency_ms = measurement["task_ns"] / 1_000_000
                        engine_after = engine_session.verify_warm(arm, ctx)
                        state = server.state.snapshot()
                        oracle = ORACLES[task](state, result.reported, ctx.downloads)
                    finally:
                        stop_fixture(server, thread)
                    record = {
                        "run_id": f"warm-{arm_name}-{task}-s{sample}",
                        "timestamp": datetime.now(UTC).isoformat(),
                        "lane": "warm",
                        "methodology": WARM_METHOD_ID,
                        "context_layout_version": CONTEXT_LAYOUT_VERSION,
                        "task": task,
                        "arm": arm_name,
                        "sample": sample,
                        "arm_order": arm_order,
                        "order": order_index,
                        "ok": bool(result.ok and oracle.ok),
                        "adapter_ok": result.ok,
                        "oracle_ok": oracle.ok,
                        "oracle_detail": oracle.detail,
                        "error": result.error,
                        "latency_ms": latency_ms,
                        "measurement_method": MEASUREMENT_METHOD,
                        "measurement": measurement,
                        "warmup_ms": warmup_ms,
                        "warmup_payload": warmup_payload,
                        "tool_calls": result.tool_calls,
                        "process_starts": result.process_starts,
                        "output_bytes": len(result.stdout.encode()),
                        "stderr_bytes": len(result.stderr.encode()),
                        "browser_version": result.browser_version,
                        "reported": result.reported,
                        "requests": state.get("request_count", 0),
                        "request_bytes": state.get("request_bytes", 0),
                        "keychain_verified": result.keychain_verified,
                        "keychain_status": result.keychain_status,
                        "native_spec": native_specs.get(arm_name),
                    }
                    if native_specs.get(arm_name):
                        from .native_provenance import receipts_from_output

                        receipts = receipts_from_output(result.stdout)
                        roles = list(result.invocation_roles)
                        record["native_receipts"] = [
                            {"role": roles[index] if index < len(roles) else None, "receipt": receipt}
                            for index, receipt in enumerate(receipts)
                        ]
                        record["native_invocation_roles"] = roles
                    engine_session.stamp(record, engine_after, before=engine_before)
                    records.append(record)
                    status = "ok" if record["ok"] else "fail"
                    print(
                        f"{arm_name:<20} {task:<10} sample {sample} {status} {latency_ms:.0f} ms "
                        f"calls={result.tool_calls} procs={result.process_starts}",
                        flush=True,
                    )
                    if record["error"]:
                        print(f"    error: {record['error'][:200]}", flush=True)

    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    cold = cold_p50(args.cold_results)
    rows = summarize(records, cold)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "environment": {
                    "methodology": WARM_METHOD_ID,
                    "methodology_label": WARM_METHOD_LABEL,
                    "context_layout_version": CONTEXT_LAYOUT_VERSION,
                    "cold_results": str(args.cold_results) if args.cold_results is not None else None,
                    "tasks": args.tasks,
                    "samples": args.samples,
                    "rotate_arms": args.rotate_arms,
                    "load_before": load_before,
                    "load_after": _loads(),
                    "arms": environments,
                },
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print()
    print_table(rows)
    print()
    print(f"jsonl: {args.output}")
    print(f"summary: {summary_path}")
    requested = {(task, arm) for task in args.tasks for arm in args.arms}
    seen = {(row["task"], row["arm"]): row["runs"] for row in rows}
    complete = bool(rows) and len(prepared) == len(args.arms) and all(seen.get(cell) == args.samples for cell in requested)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
