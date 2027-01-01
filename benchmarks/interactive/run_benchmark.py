"""Run the deterministic interactive browser benchmark.

Usage:
  uv run --no-project python -m benchmarks.interactive.run_benchmark \
    --arms openbrowser chrome-devtools-mcp agent-browser browser-use \
    --tasks wizard modal download tabs auth --samples 1

The harness only calls local fixtures. It never calls AWS, a cloud browser,
or a model provider. Every browser launch includes --use-mock-keychain, and
every adapter cleans up its daemons and browser processes before returning.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from .adapters.agent_browser import AgentBrowserArm
from .adapters.base import RunContext, host_playwright_cache, terminate_matching
from .adapters.browser_use import BrowserUseArm
from .adapters.chrome_devtools import ChromeDevToolsArm
from .adapters.openbrowser import OpenBrowserArm
from .adapters.openbrowser_mcp import OpenBrowserMcpArm
from .arms import DEFAULT_ARMS
from .comparator_pins import check_pins, default_pins, write_report
from .engine_preflight import configured_engine_pin
from .engine_session import EngineSession
from .fixtures.server import FixtureServer
from .measurement import MEASUREMENT_METHOD, TaskTimer
from .tasks import ORACLES, TASKS

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results" / "results-smoke.jsonl"
DEFAULT_WORKDIR = Path("/tmp/obib-runs")
_VERSION_CACHE: dict[str, str] = {}


def _loads() -> list[float]:
    getloadavg = getattr(os, "getloadavg", None)
    if getloadavg is None:
        return []
    try:
        return [round(value, 3) for value in getloadavg()]
    except OSError:
        return []


def _binary_version(binary: str) -> str:
    """Return a cached product version for one arm binary."""
    if binary in _VERSION_CACHE:
        return _VERSION_CACHE[binary]
    try:
        completed = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        value = completed.stdout.strip() or completed.stderr.strip()
    except (OSError, subprocess.TimeoutExpired):
        value = ""
    _VERSION_CACHE[binary] = value
    return value


def make_arm(name: str, *, openbrowser_extensions: bool = False):
    if name == "openbrowser":
        return OpenBrowserArm(extensions=openbrowser_extensions)
    if name == "openbrowser-fast":
        return OpenBrowserArm(extensions=openbrowser_extensions, fast_selectors=True)
    if name == "openbrowser-mcp":
        return OpenBrowserMcpArm()
    if name == "openbrowser-mcp-fast":
        return OpenBrowserMcpArm(fast_selectors=True)
    if name == "chrome-devtools-mcp":
        return ChromeDevToolsArm()
    if name == "agent-browser":
        return AgentBrowserArm()
    if name == "browser-use":
        return BrowserUseArm()
    if name == "playwright-mcp":
        from .adapters.playwright_mcp import PlaywrightMcpArm

        return PlaywrightMcpArm()
    if name == "playwright-cli":
        from .adapters.playwright_cli import PlaywrightCliArm

        return PlaywrightCliArm()
    if name == "ego-lite":
        from .adapters.ego_lite import EgoLiteArm

        return EgoLiteArm()
    if name == "blood-browser":
        from .adapters.blood_browser import BloodBrowserArm

        return BloodBrowserArm()
    if name == "bareweb":
        from .adapters.bareweb import BarewebArm

        return BarewebArm()
    raise ValueError(f"unknown arm {name}")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def start_fixture() -> tuple[FixtureServer, threading.Thread]:
    server = FixtureServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def stop_fixture(server: FixtureServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def make_context(task: str, arm: str, sample: int, base_url: str, workdir: Path) -> RunContext:
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="c-", dir=workdir))
    for name in ("downloads", "profile", "home", "tmp", "config"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return RunContext(
        task=task,
        arm=arm,
        sample=sample,
        base_url=base_url,
        root=root,
        downloads=root / "downloads",
        profile=root / "profile",
        home=root / "home",
        tmp=root / "tmp",
        config=root / "config",
        session="b" + hashlib.sha1(f"{task}-{arm}-{sample}-{time.time_ns()}".encode()).hexdigest()[:10],
    )


def run_one(
    task: str,
    arm_name: str,
    sample: int,
    workdir: Path,
    keep: bool,
    *,
    openbrowser_extensions: bool = False,
    record_binary_version: bool = True,
) -> dict:
    engine_session = EngineSession(configured_engine_pin())
    engine_observation = None
    server, thread = start_fixture()
    ctx = make_context(task, arm_name, sample, server.base_url, workdir)
    arm = None
    timer = None
    native_spec = None
    native_cells = [
        entry.strip() for entry in os.environ.get("OPENBROWSER_BENCH_NATIVE_CELLS", "").split(",") if entry.strip()
    ]
    if f"{arm_name}:{task}" in native_cells:
        from .adapters.native_spec import emit_native_spec
        from .adapters.openbrowser import _write_config

        _write_config(ctx, extensions=openbrowser_extensions)
        if arm_name == "openbrowser-mcp-fast":
            from .adapters.native_spec import emit_mcp_spec

            emitted = emit_mcp_spec(ctx)
        else:
            policy = "pristine" if os.environ.get("OPENBROWSER_BENCH_NATIVE_M2") == "1" else None
            emitted = emit_native_spec(ctx, blank_page_policy=policy)
        os.environ["OPENBROWSER_NATIVE_SPEC"] = str(emitted["path"])
        native_spec = {"sha256": emitted["sha256"]}
    else:
        os.environ.pop("OPENBROWSER_NATIVE_SPEC", None)
    setup_started = time.perf_counter_ns()
    setup_ns = None
    try:
        try:
            arm = make_arm(arm_name, openbrowser_extensions=openbrowser_extensions)
        finally:
            setup_ns = time.perf_counter_ns() - setup_started
        timer = TaskTimer()
        with engine_session.task_scope(), timer:
            result = arm.run(ctx, cleanup=False)
    except FileNotFoundError as exc:
        result = None
        error = f"unavailable: {exc}"
    except Exception as exc:
        result = None
        error = f"adapter crashed: {exc}"
    finally:
        measurement = timer.public() if timer is not None else None
        elapsed_ms = measurement["task_ns"] / 1_000_000 if measurement is not None else None
        if arm is not None:
            engine_observation = engine_session.observe(arm, ctx)
        if arm is not None:
            with contextlib.suppress(Exception):
                arm.cleanup(ctx)
        terminate_matching(str(ctx.root))
        state = server.state.snapshot()
        stop_fixture(server, thread)

    if result is None:
        record = {
            "run_id": f"{task}-{arm_name}-s{sample}",
            "timestamp": datetime.now(UTC).isoformat(),
            "task": task,
            "arm": arm_name,
            "sample": sample,
            "ok": False,
            "adapter_ok": False,
            "oracle_ok": False,
            "unavailable": error.startswith("unavailable:"),
            "error": error,
            "oracle_detail": "",
            "latency_ms": elapsed_ms,
            "tool_calls": 0,
            "process_starts": 0,
            "output_bytes": 0,
            "stderr_bytes": 0,
            "browser_version": "",
            "reported": {},
            "requests": state.get("request_count", 0),
            "request_bytes": state.get("request_bytes", 0),
            "keychain_flag": "--use-mock-keychain",
            "keychain_verified": None,
            "keychain_status": None,
            "openbrowser_extensions": openbrowser_extensions if arm_name == "openbrowser" else None,
            "binary_version": "",
            "native_spec": native_spec,
        }
    else:
        oracle = ORACLES[task](state, result.reported, ctx.downloads)
        record = {
            "run_id": f"{task}-{arm_name}-s{sample}",
            "timestamp": datetime.now(UTC).isoformat(),
            "task": task,
            "arm": arm_name,
            "sample": sample,
            "ok": bool(result.ok and oracle.ok),
            "adapter_ok": result.ok,
            "oracle_ok": oracle.ok,
            "unavailable": result.unavailable,
            "error": result.error,
            "oracle_detail": oracle.detail,
            "latency_ms": elapsed_ms,
            "tool_calls": result.tool_calls,
            "process_starts": result.process_starts,
            "output_bytes": len(result.stdout.encode()),
            "stderr_bytes": len(result.stderr.encode()),
            "browser_version": result.browser_version,
            "reported": result.reported,
            "requests": state.get("request_count", 0),
            "request_bytes": state.get("request_bytes", 0),
            "keychain_flag": "--use-mock-keychain",
            "keychain_verified": result.keychain_verified,
            "keychain_status": result.keychain_status,
            "openbrowser_extensions": openbrowser_extensions if arm_name == "openbrowser" else None,
            "binary_version": (_binary_version(getattr(arm, "binary", "")) if arm is not None else "")
            if record_binary_version
            else None,
        }
    if native_spec is not None:
        from .adapters.native_spec import NativeSpecError, verify_spec_file

        try:
            record["native_spec_file"] = verify_spec_file(ctx.root / "native-spec.json")
        except (OSError, ValueError, NativeSpecError) as error:
            record["native_spec_file"] = {"verified": False, "error": type(error).__name__}
        keep = True
    record["native_spec"] = native_spec
    if result is not None:
        from .native_provenance import receipts_from_output

        receipts = receipts_from_output(result.stdout)
        roles = list(result.invocation_roles)
        record["native_receipts"] = [
            {"role": roles[index] if index < len(roles) else None, "receipt": receipt}
            for index, receipt in enumerate(receipts)
        ]
        record["native_invocation_roles"] = roles
    if not keep:
        shutil.rmtree(ctx.root, ignore_errors=True)
    record["measurement_method"] = MEASUREMENT_METHOD
    record["measurement"] = measurement
    record["adapter_setup_ns"] = setup_ns
    engine_session.stamp(record, engine_observation)
    return record


def summarize(records: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        groups.setdefault((record["task"], record["arm"]), []).append(record)
    rows = []
    for (task, arm), items in groups.items():
        successes = [item for item in items if item["ok"] and item.get("native_verified") is not False]
        latencies = [item["latency_ms"] for item in successes]
        rows.append(
            {
                "task": task,
                "arm": arm,
                "runs": len(items),
                "ok": len(successes),
                "p50_ms": percentile(latencies, 0.50),
                "p95_ms": percentile(latencies, 0.95),
                "median_tool_calls": statistics.median([item["tool_calls"] for item in successes])
                if successes
                else None,
                "median_process_starts": statistics.median([item["process_starts"] for item in successes])
                if successes
                else None,
                "median_output_bytes": statistics.median([item["output_bytes"] for item in successes])
                if successes
                else None,
                "errors": sorted({item["error"] for item in items if item["error"]})[:3],
            }
        )
    return sorted(rows, key=lambda row: (list(TASKS).index(row["task"]), row["arm"]))


def print_table(rows: list[dict]) -> None:
    header = f"{'task':<10} {'arm':<20} {'ok':>5} {'p50 ms':>8} {'p95 ms':>8} {'calls':>6} {'proc':>5} {'bytes':>8}"
    print(header)
    print("-" * len(header))
    for row in rows:
        p50 = f"{row['p50_ms']:.0f}" if row["p50_ms"] is not None else "n/a"
        p95 = f"{row['p95_ms']:.0f}" if row["p95_ms"] is not None else "n/a"
        calls = f"{row['median_tool_calls']:.0f}" if row["median_tool_calls"] is not None else "n/a"
        procs = f"{row['median_process_starts']:.0f}" if row["median_process_starts"] is not None else "n/a"
        out = f"{row['median_output_bytes']:.0f}" if row["median_output_bytes"] is not None else "n/a"
        print(
            f"{row['task']:<10} {row['arm']:<20} {row['ok']:>2}/{row['runs']:<2} "
            f"{p50:>8} {p95:>8} {calls:>6} {procs:>5} {out:>8}"
        )
        for error in row["errors"]:
            print(f"    error: {error[:160]}")


def warmup_warning(warmups: int) -> str | None:
    """Explain why an unwarmed run overstates the first sample of each arm."""
    if warmups >= 1:
        return None
    return (
        "warning: --warmups 0 includes first-run cache effects for each arm; "
        "use --warmups 1 or more when comparing tails"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arms",
        nargs="+",
        default=list(DEFAULT_ARMS),
    )
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument(
        "--rotate-arms",
        action="store_true",
        help="Rotate the arm order for each sample so host-load drift is balanced across arms.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    parser.add_argument("--keep-runs", action="store_true")
    parser.add_argument(
        "--openbrowser-extensions",
        action="store_true",
        help="Measure the OpenBrowser default extension bundle instead of the lean automation profile.",
    )
    parser.add_argument(
        "--native-cells",
        help="Comma-separated arm:task cells that must carry a valid native receipt",
    )
    parser.add_argument("--native-program-sha256", help="Pin the canonical action program hash for native rows")
    parser.add_argument(
        "--native-program-template-sha256",
        help="Pin the fixture-normalized action program hash for native rows",
    )
    parser.add_argument(
        "--native-cell-program-template",
        action="append",
        default=[],
        metavar="ARM:TASK:SHA256",
        help="Pin one native cell's fixture-normalized action program hash; repeat per cell",
    )
    parser.add_argument(
        "--native-invocation-program-template",
        action="append",
        default=[],
        metavar="ARM:TASK:ROLE:SHA256",
        help="Pin one invocation's template in a multi-invocation native cell; repeat per role in order",
    )
    parser.add_argument(
        "--native-invocation-launch-template",
        action="append",
        default=[],
        metavar="ARM:TASK:ROLE:SHA256",
        help="Pin one invocation's effective launch argv hash; repeat per role in order",
    )
    parser.add_argument(
        "--native-recognizer-version",
        help="Pin the native engine recognizer version for native rows",
    )
    parser.add_argument(
        "--native-goldens",
        type=Path,
        help="Path to m2-ir-goldens.json for gate-2 pin capture",
    )
    parser.add_argument(
        "--native-pin-capture",
        type=Path,
        help="Gate-2 capture: run the lane, then write native-pins.json from the verified receipts",
    )
    parser.add_argument(
        "--native-require-all",
        action="store_true",
        help="Fail the lane when any requested native cell fails preflight instead of relabeling it Python",
    )
    parser.add_argument(
        "--native-mixed",
        action="store_true",
        help="Seven-arm mode: native CLI spec for openbrowser-fast and MCP spec for openbrowser-mcp-fast in one lane",
    )
    parser.add_argument(
        "--native-m3-mcp",
        action="store_true",
        help="M3 native MCP mode: emit the MCP spec, require arm-keyed preflight, and accept only the fast MCP arm",
    )
    parser.add_argument(
        "--native-m2",
        action="store_true",
        help="M2 native mode: preflight programs before the lane, then require browser identity, pipe transport, recognizer, cell template, and per-role argv template pins",
    )
    parser.add_argument(
        "--native-require-browser-identity",
        action="store_true",
        help="Require a validated browser identity block on every native row",
    )
    parser.add_argument(
        "--native-required-transport",
        choices=("pipe",),
        help="Require one transport value on every native browser identity",
    )
    parser.add_argument(
        "--native-pins",
        type=Path,
        help="native-pins.json captured by gate 2; supplies recognizer, binary, cell, and per-role argv pins",
    )
    parser.add_argument("--native-spec-sha256", help="Pin the launch spec hash for native rows")
    parser.add_argument("--native-binary-sha256", help="Pin the installed native entry hash for native rows")
    parser.add_argument(
        "--require-comparator-pins",
        action="store_true",
        help="Refuse the lane unless every requested comparator and Chrome reports its exact pinned version.",
    )
    parser.add_argument("--comparator-pins-report", type=Path, help="Write the comparator pin report to this path.")
    args = parser.parse_args()
    warning = warmup_warning(args.warmups)
    if warning:
        print(warning, file=sys.stderr)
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

    from .resource_compare import (
        apply_native_gate,
        parse_cell_templates,
        parse_invocation_argv_pins,
        parse_invocation_templates,
        parse_native_cells,
    )

    try:
        native_cells = parse_native_cells(args.native_cells)
        cell_templates = parse_cell_templates(args.native_cell_program_template) or None
        invocation_templates = parse_invocation_templates(args.native_invocation_program_template) or None
        invocation_argv = parse_invocation_argv_pins(args.native_invocation_launch_template) or None
    except ValueError as error:
        parser.error(str(error))
    if getattr(args, "native_pins", None) is not None:
        from .native_pins import cell_templates as pins_cell_templates
        from .native_pins import (
            invocation_program_templates,
            is_lightweight_pins,
            load_pins,
            role_argv_templates,
        )

        loaded = load_pins(args.native_pins)
        if args.native_binary_sha256 and args.native_binary_sha256 != loaded["binary_sha256"]:
            parser.error("--native-binary-sha256 disagrees with the pins file")
        if args.native_recognizer_version and args.native_recognizer_version != loaded["recognizer_version"]:
            parser.error("--native-recognizer-version disagrees with the pins file")
        args.native_binary_sha256 = loaded["binary_sha256"]
        args.native_recognizer_version = loaded["recognizer_version"]
        pins_cells = pins_cell_templates(loaded)
        pins_roles = role_argv_templates(loaded)
        lightweight_pins = is_lightweight_pins(loaded)
        if cell_templates is None:
            cell_templates = pins_cells or None
        if invocation_templates is None:
            invocation_templates = invocation_program_templates(loaded) or None
        if invocation_argv is None:
            invocation_argv = pins_roles or None
    else:
        lightweight_pins = False
    from .resource_compare import native_lane_argument_error

    lane_error = native_lane_argument_error(
        args,
        native_cells,
        cell_templates=cell_templates,
        invocation_templates=invocation_templates,
        require_binary=True,
    )
    if lane_error:
        parser.error(lane_error)
    preflight_results: dict[str, dict[str, dict]] | None = None
    preflight_undeclared: list[dict[str, str]] = []
    surface = "mixed" if getattr(args, "native_mixed", False) else ("mcp" if args.native_m3_mcp else "cli")
    if args.native_m2 or args.native_m3_mcp or getattr(args, "native_mixed", False):
        if not args.native_recognizer_version:
            args.native_recognizer_version = "native-program-v2"
        args.native_require_browser_identity = True
        args.native_required_transport = "pipe"
        if args.native_m3_mcp:
            os.environ["OPENBROWSER_BENCH_NATIVE_M3"] = "1"
            for arm, _task in native_cells:
                if arm != "openbrowser-mcp-fast":
                    parser.error("--native-m3-mcp declares only the openbrowser-mcp-fast arm")
        elif getattr(args, "native_mixed", False):
            os.environ["OPENBROWSER_BENCH_NATIVE_M2"] = "1"
            for arm, _task in native_cells:
                if arm not in ("openbrowser-fast", "openbrowser-mcp-fast"):
                    parser.error("--native-mixed declares only the two OpenBrowser arms")
        else:
            os.environ["OPENBROWSER_BENCH_NATIVE_M2"] = "1"
        for arm, task in native_cells:
            cell = f"{arm}:{task}"
            has_cell_template = cell_templates is not None and cell in cell_templates
            has_invocation_template = invocation_templates is not None and cell in invocation_templates
            if not (has_cell_template or has_invocation_template):
                parser.error(f"--native-{surface} requires a cell or per-role template pin for {cell}")
            if (invocation_argv is None or cell not in invocation_argv) and (
                args.native_pin_capture is None and not lightweight_pins
            ):
                parser.error(f"--native-{surface} requires per-role argv template pins for {cell}")
        if args.native_pin_capture is not None and args.native_goldens is None:
            parser.error("--native-pin-capture requires --native-goldens from the gate-1 capture")
        from .adapters.openbrowser import _default_binary
        from .native_preflight import declared_cells, run_preflight

        preflight_results = run_preflight(
            Path(_default_binary()),
            args.workdir / "native-preflight",
            expected_binary_sha256=args.native_binary_sha256,
            recognizer_version=args.native_recognizer_version,
        )
        requested_cells = list(native_cells)
        native_cells, preflight_undeclared = declared_cells(native_cells, preflight_results)
        if getattr(args, "native_require_all", False) and preflight_undeclared:
            parser.error(
                "native preflight failed for requested cells: "
                + ", ".join(f"{entry['cell']} ({entry['reason']})" for entry in preflight_undeclared)
            )
        if getattr(args, "native_require_all", False) and not native_cells:
            parser.error("no requested native cell passed preflight")
        if preflight_undeclared:
            for entry in preflight_undeclared:
                print(f"[native-{surface}] cell stays Python: {entry['cell']}: {entry['reason']}", flush=True)
        if not native_cells:
            print(f"[native-{surface}] no cell passed preflight; the lane is a Python lane", flush=True)
    os.environ["OPENBROWSER_BENCH_NATIVE_CELLS"] = ",".join(f"{arm}:{task}" for arm, task in native_cells)

    unknown_tasks = [task for task in args.tasks if task not in TASKS]
    if unknown_tasks:
        parser.error(f"unknown tasks: {unknown_tasks}")

    args.workdir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    load_before = _loads()
    for warmup in range(args.warmups):
        for task in args.tasks:
            for arm in args.arms:
                print(f"[warmup {warmup + 1}] {task} {arm}", flush=True)
                run_one(
                    task,
                    arm,
                    1000 + warmup,
                    args.workdir,
                    False,
                    openbrowser_extensions=args.openbrowser_extensions,
                )

    total = len(args.tasks) * len(args.arms) * args.samples
    counter = 0
    for sample in range(args.samples):
        for task in args.tasks:
            arm_order = list(args.arms)
            if args.rotate_arms and arm_order:
                shift = sample % len(arm_order)
                arm_order = arm_order[shift:] + arm_order[:shift]
            for order_index, arm in enumerate(arm_order):
                counter += 1
                print(f"[{counter}/{total}] {task} {arm} sample {sample}", flush=True)
                record = run_one(
                    task,
                    arm,
                    sample,
                    args.workdir,
                    args.keep_runs,
                    openbrowser_extensions=args.openbrowser_extensions,
                )
                record["arm_order"] = arm_order
                record["order"] = order_index
                records.append(record)
                status = "ok" if record["ok"] else ("unavailable" if record["unavailable"] else "fail")
                latency = f"{record['latency_ms']:.0f}ms" if record["latency_ms"] is not None else "n/a"
                print(
                    f"    {status} latency={latency} "
                    f"calls={record['tool_calls']} procs={record['process_starts']} "
                    f"bytes={record['output_bytes']}"
                )
                if record["error"]:
                    print(f"    error: {record['error'][:220]}")

    if preflight_results is not None:
        from .native_preflight import cell_preflight

        declared = {f"{arm}:{task}" for arm, task in native_cells}
        for record in records:
            cell = f"{record.get('arm')}:{record.get('task')}"
            if cell in declared:
                record["native_preflight"] = cell_preflight(preflight_results, str(record.get("task")))
    native_gate = apply_native_gate(
        records,
        native_cells,
        expected_binary_sha256=args.native_binary_sha256,
        expected_program_sha256=args.native_program_sha256,
        expected_program_template_sha256=args.native_program_template_sha256,
        expected_cell_program_templates=cell_templates,
        expected_invocation_templates=invocation_templates,
        expected_invocation_argv=invocation_argv,
        expected_recognizer_version=args.native_recognizer_version,
        expected_spec_sha256=args.native_spec_sha256,
        require_browser_identity=args.native_require_browser_identity,
        required_transport=args.native_required_transport,
        allow_missing_argv_pins=args.native_pin_capture is not None,
    )
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if args.native_pin_capture is not None:
        from . import native_pins
        from .native_pins import ENGINE_LIGHTWEIGHT, build_pins, write_pins
        from .native_provenance import SCHEMA_V4, validate_receipt

        if native_gate.get("declared") and not native_gate.get("verified"):
            parser.error("native gate failed before pin capture; no pins written")

        goldens = json.loads(args.native_goldens.read_text())
        if goldens.get("all_match") is not True:
            parser.error("gate-1 goldens artifact is not all_match")
        programs: dict[str, dict[str, str]] = {}
        for entry in goldens["entries"]:
            programs.setdefault(entry["program"], {})[entry["variant"]] = entry["template_sha256"]
        roles: dict[str, dict[str, str]] = {}
        role_sequences: dict[str, list[str]] = {}
        capture_kinds: set[str] = set()
        pin_problems: list[str] = []
        for arm, task in native_cells:
            cell = f"{arm}:{task}"
            cell_rows = [row for row in records if f"{row.get('arm')}:{row.get('task')}" == cell]
            if not cell_rows:
                pin_problems.append(f"{cell} has no rows")
                continue
            if task == "auth":
                expected_by_role = {
                    "login": programs.get("auth-login"),
                    "read": programs.get("auth-read"),
                }
            else:
                expected_by_role = {"execute": programs.get(task)}
            if any(entry is None for entry in expected_by_role.values()):
                pin_problems.append(f"{cell} has no goldens entry for program {task}")
                continue
            expected_surface = "mcp" if arm == "openbrowser-mcp-fast" else "cli"
            observed_templates = set()
            observed_raw: dict[str, set[str]] = {}
            role_argv: dict[str, set[str]] = {}
            observed_role_sequences: set[tuple[str, ...]] = set()
            for row in cell_rows:
                if row.get("native_verified") is not True:
                    pin_problems.append(f"{cell} sample {row.get('sample')} failed the native gate")
                    continue
                receipts = row.get("native_receipts") or []
                if not receipts:
                    pin_problems.append(f"{cell} sample {row.get('sample')} has no receipts")
                    continue
                observed_role_sequences.add(tuple(str(entry.get("role") or "execute") for entry in receipts))
                for entry in receipts:
                    receipt = entry.get("receipt") or {}
                    role = entry.get("role") or "execute"
                    try:
                        validated = validate_receipt(receipt, declared_native=True)
                    except Exception as error:
                        pin_problems.append(
                            f"{cell} sample {row.get('sample')} role {role} has an invalid receipt: {error}"
                        )
                        continue
                    schema = validated["schema"]
                    if schema == SCHEMA_V4:
                        capture_kinds.add("lightweight")
                        if validated.get("engine") != ENGINE_LIGHTWEIGHT:
                            pin_problems.append(f"{cell} role {role} is not a lightweight receipt")
                        if validated.get("surface") != expected_surface:
                            pin_problems.append(
                                f"{cell} role {role} surface {validated.get('surface')!r} "
                                f"does not match {expected_surface!r}"
                            )
                    else:
                        capture_kinds.add("chrome")
                    template = receipt.get("program_template_sha256")
                    raw = receipt.get("program_sha256")
                    if template is None or raw is None:
                        pin_problems.append(
                            f"{cell} sample {row.get('sample')} role {role} lacks program receipt fields"
                        )
                        continue
                    if schema != SCHEMA_V4:
                        launch = receipt.get("effective_launch") or {}
                        argv_template = launch.get("argv_template_sha256")
                        if argv_template is None:
                            pin_problems.append(
                                f"{cell} sample {row.get('sample')} role {role} lacks v2 receipt argv fields"
                            )
                            continue
                        role_argv.setdefault(role, set()).add(argv_template)
                    if template != (expected_by_role.get(role) or {}).get("a"):
                        pin_problems.append(
                            f"{cell} sample {row.get('sample')} role {role} template does not match its goldens program"
                        )
                    observed_templates.add(template)
                    observed_raw.setdefault(role, set()).add(raw)
            expected_roles = tuple(expected_by_role)
            if observed_role_sequences and observed_role_sequences != {expected_roles}:
                pin_problems.append(
                    f"{cell} role sequences {sorted(observed_role_sequences)} do not match {[expected_roles]}"
                )
            if task != "auth" and len(observed_templates) != 1:
                pin_problems.append(f"{cell} receipts disagree on the program template: {sorted(observed_templates)}")
                continue
            for role, raws in observed_raw.items():
                if len(raws) < 2:
                    pin_problems.append(f"{cell} role {role} has no two-sample raw hash variation")
            if capture_kinds == {"lightweight"}:
                role_sequences[cell] = list(expected_roles)
            else:
                for role, templates in role_argv.items():
                    if len(templates) != 1:
                        pin_problems.append(f"{cell} role {role} argv templates are unstable: {sorted(templates)}")
                roles[cell] = {role: next(iter(values)) for role, values in role_argv.items()}
        if pin_problems:
            for problem in pin_problems:
                print(f"[native-pins] {problem}", flush=True)
            parser.error("native pin capture failed; no pins written")
        if capture_kinds == {"lightweight"}:
            capture_kind = "lightweight"
        elif capture_kinds == {"chrome"}:
            capture_kind = "chrome"
        elif not capture_kinds:
            parser.error("native pin capture observed no receipts")
        else:
            parser.error("native pin capture mixed lightweight and Chrome receipts")
        pins_schema = None
        catalog_hash = None
        if args.native_m3_mcp or capture_kind == "lightweight":
            import subprocess

            completed = subprocess.run(
                [str(Path(_default_binary())), "__mcp-catalog"], capture_output=True, text=True, timeout=60
            )
            for line in reversed(completed.stdout.splitlines()):
                if line.strip().startswith("{"):
                    catalog_hash = json.loads(line).get("hash")
                    break
            if not catalog_hash:
                parser.error("native MCP catalog hash was not produced")
            if capture_kind != "lightweight":
                pins_schema = native_pins.SCHEMA_V2
        spec_sha256 = next(
            receipt["receipt"]["spec_sha256"]
            for row in records
            for receipt in (row.get("native_receipts") or [])
            if receipt.get("receipt", {}).get("spec_sha256")
        )
        if capture_kind == "lightweight":
            pins = build_pins(
                schema=native_pins.SCHEMA_V3,
                engine=ENGINE_LIGHTWEIGHT,
                catalog_hash=catalog_hash,
                recognizer_version=args.native_recognizer_version,
                binary_sha256=args.native_binary_sha256,
                spec_sha256=spec_sha256,
                goldens_digest=goldens["digest"],
                program_templates=programs,
                role_sequences=role_sequences,
                role_argv_templates={},
            )
            written_cells = len(role_sequences)
        else:
            pins = build_pins(
                schema=pins_schema or native_pins.SCHEMA,
                catalog_hash=catalog_hash,
                recognizer_version=args.native_recognizer_version,
                binary_sha256=args.native_binary_sha256,
                spec_sha256=spec_sha256,
                goldens_digest=goldens["digest"],
                program_templates=programs,
                role_argv_templates=roles,
            )
            written_cells = len(roles)
        write_pins(args.native_pin_capture, pins)
        print(f"[native-pins] wrote {args.native_pin_capture} for {written_cells} cells", flush=True)
    if native_gate.get("declared"):
        gate_path = args.output.with_suffix(".native.json")
        gate_path.write_text(json.dumps(native_gate, indent=2, sort_keys=True) + "\n")
    rows = summarize(records)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(rows, indent=2) + "\n")
    meta_path = args.output.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "arms": args.arms,
                "tasks": args.tasks,
                "samples": args.samples,
                "warmups": args.warmups,
                "rotate_arms": args.rotate_arms,
                "load_before": load_before,
                "load_after": _loads(),
                "mcp_transport": os.environ.get("OPENBROWSER_MCP_TRANSPORT", "lean"),
                "playwright_browsers_path_available": host_playwright_cache() is not None,
                "native_cells": [f"{arm}:{task}" for arm, task in native_cells],
                "native_m2": bool(args.native_m2),
                "native_preflight_undeclared": list(preflight_undeclared),
                "native_program_sha256": args.native_program_sha256,
                "native_program_template_sha256": args.native_program_template_sha256,
                "native_cell_program_templates": dict(sorted((cell_templates or {}).items())),
                "native_invocation_program_templates": {
                    cell: dict(roles) for cell, roles in sorted((invocation_templates or {}).items())
                },
                "native_invocation_argv": {
                    cell: dict(roles) for cell, roles in sorted((invocation_argv or {}).items())
                },
                "native_recognizer_version": args.native_recognizer_version,
                "native_spec_sha256": args.native_spec_sha256,
                "native_binary_sha256": args.native_binary_sha256,
                "native_gate": native_gate,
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
    print(f"meta: {meta_path}")
    if native_gate.get("declared") and not native_gate.get("verified"):
        print(f"native gate failed: {len(native_gate.get('failures', []))} row(s)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
