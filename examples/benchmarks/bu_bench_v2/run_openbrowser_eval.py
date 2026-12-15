"""Run BU Bench V2.1 with the OpenBrowser agent and the pinned findings judge.

This runner lives in the OpenBrowser repository but is executed from a pinned
checkout of browser-use/benchmark. It reuses the benchmark's encrypted loaders,
judge, screenshot preparation, and task selector. It does not modify the
benchmark dataset.

Official scoring requires OPENAI_API_KEY because the V2.1 findings judge uses an
OpenAI-compatible model. Use --unjudged only for latency and trajectory pilots,
and label those results as unjudged. Never publish decrypted task text, rubrics,
or canary values.

Example:
    cd /path/to/browser-use-benchmark
    PYTHONPATH=/path/to/openbrowser-production/src \\
      uv run --frozen python \\
      /path/to/openbrowser-production/examples/benchmarks/bu_bench_v2/run_openbrowser_eval.py \\
      --tasks 3 --task-timeout 60 --unjudged
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import os
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("openbrowser.bu_bench_v2")

DEFAULT_BENCHMARK = "BU_Bench_V2"
DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_TASK_TIMEOUT = 3600
DEFAULT_MAX_STEPS = 100
MAX_FILE_CHARS = 200_000
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".txt"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=Path(os.environ.get("BROWSER_USE_BENCHMARK_ROOT", Path.cwd())),
        help="Pinned browser-use/benchmark checkout (default: current directory).",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Private run directory.")
    parser.add_argument("--tasks", type=int, default=None, help="Number of tasks to run.")
    parser.add_argument(
        "--rescore-dir",
        type=Path,
        default=None,
        help="Rejudge existing traces in a previous run directory without rerunning the agent.",
    )
    parser.add_argument("--force-rescore", action="store_true", help="Rejudge tasks that already have a score.")
    parser.add_argument("--task-ids", nargs="+", default=None, help="Exact task IDs, in execution order.")
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--task-timeout", type=int, default=DEFAULT_TASK_TIMEOUT)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--max-actions-per-step", type=int, default=10)
    parser.add_argument(
        "--provider",
        choices=["google", "anthropic"],
        default=os.environ.get("OPENBROWSER_BENCH_PROVIDER", "google"),
    )
    parser.add_argument("--model", default=os.environ.get("OPENBROWSER_BENCH_MODEL", DEFAULT_MODEL))
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument(
        "--extraction-model",
        default=os.environ.get("OPENBROWSER_BENCH_EXTRACTION_MODEL", "gemini-3.1-flash-lite"),
        help="Model used by the page extraction tool. Default: gemini-3.1-flash-lite.",
    )
    parser.add_argument("--flash-mode", action="store_true", help="Use the compact flash output schema.")
    parser.add_argument("--no-thinking", action="store_true", help="Disable the planning prose fields.")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(__file__).resolve().parents[3] / ".env",
        help="Optional local env file. Values are loaded without being logged.",
    )
    parser.add_argument("--chrome-bin", default=os.environ.get("OPENBROWSER_BENCH_CHROME_BIN"))
    parser.add_argument("--headful", action="store_true", help="Show the browser window.")
    parser.add_argument(
        "--unjudged",
        action="store_true",
        help="Skip the findings judge. Results are not official scores.",
    )
    parser.add_argument(
        "--nonofficial-google-judge",
        action="store_true",
        help="Use Gemini for an internal-only rubric approximation. Never publish this score.",
    )
    parser.add_argument("--nonofficial-judge-model", default="gemini-3.1-pro-preview")
    parser.add_argument("--judge-model", default=None, help="Override the official V2.1 judge model.")
    parser.add_argument("--judge-reasoning", default="xhigh")
    parser.add_argument("--keep-profiles", action="store_true", help="Keep per-task browser profiles for diagnosis.")
    parser.add_argument("--keep-downloads", action="store_true", help="Keep per-task downloads for diagnosis.")
    args = parser.parse_args(argv)
    if args.tasks is not None and args.tasks < 1:
        parser.error("--tasks must be positive")
    if min(args.concurrency, args.task_timeout, args.max_steps) < 1:
        parser.error("--concurrency, --task-timeout, and --max-steps must be positive")
    if (args.shard_index is None) != (args.shard_count is None):
        parser.error("--shard-index and --shard-count must be provided together")
    if args.task_ids and args.shard_count is not None:
        parser.error("Use either --task-ids or --shard-index/--shard-count")
    if args.unjudged and args.nonofficial_google_judge:
        parser.error("--unjudged and --nonofficial-google-judge are mutually exclusive")
    if args.shard_count is not None and (
        args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count
    ):
        parser.error("Shard index must be between zero and shard-count - 1")
    return args


def _import_benchmark(root: Path):
    root = root.expanduser().resolve()
    if not (root / f"{DEFAULT_BENCHMARK}.enc").exists():
        raise SystemExit(f"Missing {DEFAULT_BENCHMARK}.enc under {root}")
    sys.path.insert(0, str(root))
    import evaluation

    return evaluation


def _select_tasks(tasks: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.task_ids:
        by_id = {task["task_id"]: task for task in tasks}
        unknown = set(args.task_ids) - by_id.keys()
        if unknown or len(args.task_ids) != len(set(args.task_ids)):
            raise ValueError("Task IDs must be unique and present in the dataset")
        tasks = [by_id[task_id] for task_id in args.task_ids]
    if args.shard_count is not None:
        start = len(tasks) * args.shard_index // args.shard_count
        end = len(tasks) * (args.shard_index + 1) // args.shard_count
        tasks = tasks[start:end]
    return tasks[: args.tasks] if args.tasks is not None else tasks


def _trace_task_dirs(run_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in run_dir.iterdir()
        if path.is_dir() and (path / "trace.json").is_file()
    )


async def _rescore_existing(evaluation, args: argparse.Namespace, judge_llm, judge_config: dict) -> int:
    run_dir = args.rescore_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Rescore directory does not exist: {run_dir}")
    task_map = {task["task_id"]: task for task in evaluation.load_tasks(DEFAULT_BENCHMARK)}
    results: list[dict] = []
    for task_dir in _trace_task_dirs(run_dir):
        task_id = task_dir.name
        if task_id not in task_map:
            raise SystemExit(f"Trace directory is not a V2.1 task id: {task_id}")
        result_path = task_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {"task_id": task_id}
        if result.get("score") is not None and not args.force_rescore:
            results.append(result)
            continue
        trace = json.loads((task_dir / "trace.json").read_text(encoding="utf-8"))
        logger.info("Rescoring %s", task_id)
        judged = await evaluation.judge_trace(
            task_map[task_id],
            trace,
            judge_llm,
            DEFAULT_BENCHMARK,
            artifact_dir=task_dir,
        )
        result.update(judged)
        result["status"] = "judged"
        result["unjudged"] = False
        _write_json(result_path, result)
        results.append(result)
    if not results:
        raise SystemExit("No trace directories were found to rescore")
    summary = _summary(results)
    rescore_config = {
        "source_run_dir": str(run_dir),
        "judge": judge_config,
        "force": args.force_rescore,
        "rescored_at": datetime.now(UTC).isoformat(),
    }
    _write_json(run_dir / "rescore.json", rescore_config)
    _write_json(run_dir / "results.rescored.json", {"config": rescore_config, "summary": summary, "tasks": results})
    print(json.dumps(summary, indent=2))
    return 0


def _screenshot_b64(history) -> list[str]:
    images: list[str] = []
    try:
        raw = history.screenshots()
    except Exception:
        raw = []
    for value in raw:
        if isinstance(value, str) and value:
            images.append(value)
    return images


def _agent_steps(history) -> list[str]:
    steps: list[str] = []
    try:
        action_history = history.action_history()
    except Exception:
        action_history = []
    for index, step in enumerate(action_history, 1):
        try:
            body = json.dumps(step, default=str, ensure_ascii=False)
        except Exception:
            body = str(step)
        steps.append(f"Step {index}: {body}")
    return steps


def _collect_output_files(agent, task_dir: Path, notes: list[str]) -> str:
    parts: list[str] = []
    remaining = MAX_FILE_CHARS
    seen: set[str] = set()
    try:
        managed = agent.file_system.list_files() if getattr(agent, "file_system", None) else []
    except Exception as exc:
        notes.append(f"Managed output listing failed: {type(exc).__name__}: {exc}")
        managed = []
    for name in managed:
        try:
            file_obj = agent.file_system.get_file(name)
            content = file_obj.read() if file_obj is not None else ""
        except Exception as exc:
            notes.append(f"Managed output {name} could not be read: {type(exc).__name__}: {exc}")
            continue
        chunk = f"--- {name} ---\n{content}"
        parts.append(chunk[:remaining])
        remaining -= len(parts[-1])
        seen.add(name)
        if remaining <= 0:
            notes.append("Output file text reached the collector cap.")
            return "\n\n".join(parts)
    outputs_dir = task_dir / "workspace" / "outputs"
    if outputs_dir.exists():
        for path in sorted(outputs_dir.rglob("*")):
            if not path.is_file() or path.name in seen:
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES:
                notes.append(f"Unsupported output type kept on disk but not sent to judge: {path.name}")
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                notes.append(f"Output {path.name} could not be read: {type(exc).__name__}: {exc}")
                continue
            chunk = f"--- {path.name} ---\n{content}"
            parts.append(chunk[:remaining])
            remaining -= len(parts[-1])
            if remaining <= 0:
                notes.append("Output file text reached the collector cap.")
                break
    return "\n\n".join(parts)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


class _GoogleJudgeAdapter:
    """Map the browser-use ChatGoogle stop reason to the benchmark's string check."""

    def __init__(self, model: str):
        from browser_use.llm import ChatGoogle

        self.inner = ChatGoogle(model=model, api_key=os.environ.get("GOOGLE_API_KEY"))
        self.model = model
        self.reasoning_effort = None
        self.max_completion_tokens = None
        self.base_url = None

    async def ainvoke(self, messages, output_format=None):
        response = await self.inner.ainvoke(messages, output_format=output_format)
        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason is None or str(stop_reason).upper().endswith("STOP"):
            response.stop_reason = "stop"
        return response


async def _run_agent_with_deadline(agent, browser, max_steps: int, timeout_seconds: int):
    run_task = asyncio.create_task(agent.run(max_steps=max_steps))
    done, _ = await asyncio.wait({run_task}, timeout=timeout_seconds)
    if not done:
        agent.stop()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(browser.kill(), timeout=10)
        run_task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(run_task, timeout=5)
        raise TimeoutError(f"Task timed out after {timeout_seconds}s")
    return run_task.result()


async def _run_one(task: dict, args: argparse.Namespace, judge_llm, sem: asyncio.Semaphore) -> dict:
    from openbrowser import Agent, BrowserProfile
    from openbrowser.browser.session import BrowserSession

    async with sem:
        task_id = task["task_id"]
        task_dir = args.output_dir / task_id
        outputs_dir = task_dir / "workspace" / "outputs"
        profile_dir = task_dir / "profile"
        downloads_dir = task_dir / "downloads"
        for path in (outputs_dir, profile_dir, downloads_dir):
            path.mkdir(parents=True, exist_ok=True)
        _write_json(task_dir / "task.json", task)
        result: dict[str, Any] = {
            "task_id": task_id,
            "status": "started",
            "score": None,
            "raw_score": None,
            "steps": 0,
            "duration": 0.0,
            "cost": 0.0,
            "unjudged": args.unjudged,
        }
        browser = None
        agent = None
        started = time.perf_counter()
        try:
            profile_kwargs: dict[str, Any] = {
                "headless": not args.headful,
                "user_data_dir": str(profile_dir),
                "downloads_path": str(downloads_dir),
                "keep_alive": False,
                "viewport": {"width": 1280, "height": 800},
                "window_size": {"width": 1280, "height": 800},
            }
            if args.chrome_bin:
                profile_kwargs["executable_path"] = args.chrome_bin
            profile = BrowserProfile(**profile_kwargs)
            browser = BrowserSession(browser_profile=profile)
            if args.provider == "anthropic":
                from openbrowser import ChatAnthropic

                llm = ChatAnthropic(
                    model=args.model,
                    api_key=os.environ.get("ANTHROPIC_API_KEY"),
                    max_tokens=args.max_tokens,
                )
                page_extraction_llm = ChatAnthropic(
                    model=args.extraction_model,
                    api_key=os.environ.get("ANTHROPIC_API_KEY"),
                    max_tokens=args.max_tokens,
                    max_retries=2,
                )
            else:
                from openbrowser import ChatGoogle

                llm = ChatGoogle(
                    model=args.model,
                    api_key=os.environ.get("GOOGLE_API_KEY"),
                    max_output_tokens=args.max_tokens,
                    max_retries=1,
                    retry_delay=0.01,
                )
                page_extraction_llm = ChatGoogle(
                    model=args.extraction_model,
                    api_key=os.environ.get("GOOGLE_API_KEY"),
                    max_output_tokens=args.max_tokens,
                    max_retries=1,
                    retry_delay=0.01,
                )
            agent = Agent(
                task=task["confirmed_task"],
                llm=llm,
                browser=browser,
                file_system_path=str(outputs_dir),
                use_vision=True,
                max_actions_per_step=args.max_actions_per_step,
                page_extraction_llm=page_extraction_llm,
                flash_mode=args.flash_mode,
                use_thinking=not args.no_thinking,
                llm_timeout=min(60, args.task_timeout),
                step_timeout=min(120, args.task_timeout),
                calculate_cost=False,
            )
            result["status"] = "running"
            try:
                history = await _run_agent_with_deadline(agent, browser, args.max_steps, args.task_timeout)
            except TimeoutError:
                history = agent.history
                result["execution_error"] = f"Task timed out after {args.task_timeout}s"
            except Exception as exc:
                history = agent.history
                result["execution_error"] = f"{type(exc).__name__}: {exc}"
            result["duration"] = round(time.perf_counter() - started, 3)
            result["steps"] = history.number_of_steps() if history else 0
            try:
                step_errors = [str(error) for error in history.errors() if error]
            except Exception:
                step_errors = []
            auth_errors = [
                error
                for error in step_errors
                if "401" in error
                or "unauthorized" in error.lower()
                or "authentication" in error.lower()
                or "invalid x-api-key" in error.lower()
            ]
            if auth_errors:
                result["execution_error"] = f"Authentication error during execution: {auth_errors[-1][:300]}"
            notes: list[str] = []
            trace = {
                "agent_task": task["confirmed_task"],
                "final_result": (history.final_result() if history else None) or "Agent did not return a result",
                "agent_steps": _agent_steps(history) if history else [],
                "ground_truth": task.get("answer"),
                "screenshots_b64": _screenshot_b64(history) if history else [],
                "output_files_text": _collect_output_files(agent, task_dir, notes) if agent else "",
                "evidence_notes": notes,
                "screenshot_timing": "before",
            }
            _write_json(task_dir / "trace.json", trace)
            result["screenshot_count"] = len(trace["screenshots_b64"])
            result["output_file_chars"] = len(trace["output_files_text"])
            if judge_llm is None:
                result["status"] = "unjudged"
            else:
                from evaluation import judge_trace

                result["status"] = "awaiting_judge"
                _write_json(task_dir / "result.json", result)
                judged = await judge_trace(
                    task,
                    trace,
                    judge_llm,
                    DEFAULT_BENCHMARK,
                    artifact_dir=task_dir,
                )
                result.update(judged)
                result["status"] = "judged"
        except Exception as exc:
            result.update(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
        finally:
            cleanup_errors: list[str] = []
            if agent is not None:
                try:
                    await agent.close()
                except Exception as exc:
                    cleanup_errors.append(f"agent: {type(exc).__name__}: {exc}")
            if browser is not None:
                try:
                    await browser.kill()
                except Exception as exc:
                    cleanup_errors.append(f"browser: {type(exc).__name__}: {exc}")
            if cleanup_errors:
                result["cleanup_errors"] = cleanup_errors
            if not args.keep_profiles and profile_dir.exists():
                for child in sorted(profile_dir.rglob("*"), reverse=True):
                    with contextlib.suppress(OSError):
                        child.rmdir() if child.is_dir() else child.unlink()
                with contextlib.suppress(OSError):
                    profile_dir.rmdir()
            if not args.keep_downloads and downloads_dir.exists():
                for child in sorted(downloads_dir.rglob("*"), reverse=True):
                    with contextlib.suppress(OSError):
                        child.rmdir() if child.is_dir() else child.unlink()
                with contextlib.suppress(OSError):
                    downloads_dir.rmdir()
            _write_json(task_dir / "result.json", result)
        return result


def _summary(results: list[dict]) -> dict:
    scored = [r for r in results if r.get("score") is not None]
    durations = [float(r.get("duration") or 0.0) for r in results]
    durations_sorted = sorted(durations)

    def percentile(values: list[float], fraction: float) -> float | None:
        if not values:
            return None
        index = min(len(values) - 1, max(0, round((len(values) - 1) * fraction)))
        return values[index]

    return {
        "tasks_completed": len(results),
        "tasks_scored": len(scored),
        "tasks_unscored": len(results) - len(scored),
        "execution_errors": sum(r.get("status") == "error" for r in results),
        "timeouts": sum("execution_error" in r and "timed out" in str(r["execution_error"]).lower() for r in results),
        "unjudged": all(bool(r.get("unjudged")) for r in results) if results else True,
        "mean_score": (sum(float(r["score"]) for r in scored) / len(scored)) if scored else None,
        "mean_raw_score": (sum(float(r["raw_score"]) for r in scored) / len(scored)) if scored else None,
        "total_duration": round(sum(durations), 3),
        "p50_duration": percentile(durations_sorted, 0.50),
        "p95_duration": percentile(durations_sorted, 0.95),
        "max_duration": max(durations) if durations else None,
        "total_steps": sum(int(r.get("steps") or 0) for r in results),
    }


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.env_file and args.env_file.is_file():
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=False)
    evaluation = _import_benchmark(args.benchmark_root)
    if args.rescore_dir is not None:
        if args.unjudged:
            raise SystemExit("--rescore-dir cannot be combined with --unjudged")
        if args.nonofficial_google_judge:
            judge_llm = _GoogleJudgeAdapter(args.nonofficial_judge_model)
            judge_config = {
                "type": "nonofficial_google_findings",
                "model": args.nonofficial_judge_model,
                "official": False,
                "warning": "Internal approximation only. Do not publish as a BU Bench score.",
            }
        else:
            judge_llm = evaluation.create_judge(
                DEFAULT_BENCHMARK,
                model=args.judge_model,
                reasoning_effort=args.judge_reasoning,
            )
            judge_config = evaluation.judge_config(DEFAULT_BENCHMARK, judge_llm)
        return await _rescore_existing(evaluation, args, judge_llm, judge_config)
    key_name = "GOOGLE_API_KEY" if args.provider == "google" else "ANTHROPIC_API_KEY"
    if not os.environ.get(key_name):
        raise SystemExit(f"{key_name} is required for the {args.provider} provider")
    tasks = _select_tasks(evaluation.load_tasks(DEFAULT_BENCHMARK), args)
    if not tasks:
        raise SystemExit("No tasks selected")
    if args.unjudged:
        judge_llm = None
        judge_config = None
    elif args.nonofficial_google_judge:
        judge_llm = _GoogleJudgeAdapter(args.nonofficial_judge_model)
        judge_config = {
            "type": "nonofficial_google_findings",
            "model": args.nonofficial_judge_model,
            "official": False,
            "warning": "Internal approximation only. Do not publish as a BU Bench score.",
        }
    else:
        judge_llm = evaluation.create_judge(
            DEFAULT_BENCHMARK,
            model=args.judge_model,
            reasoning_effort=args.judge_reasoning,
        )
        judge_config = evaluation.judge_config(DEFAULT_BENCHMARK, judge_llm)
    run_start = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir = (args.output_dir or Path("run_data") / f"openbrowser_{run_start}").resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.benchmark_root / f"{DEFAULT_BENCHMARK}.enc"
    config = {
        "benchmark": DEFAULT_BENCHMARK,
        "benchmark_root": str(args.benchmark_root.resolve()),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "runner_source_sha256": hashlib.sha256(
            await asyncio.to_thread(Path(__file__).read_bytes)
        ).hexdigest(),
        "provider": args.provider,
        "model": args.model,
        "extraction_model": args.extraction_model,
        "flash_mode": args.flash_mode,
        "use_thinking": not args.no_thinking,
        "judge": judge_config,
        "unjudged": args.unjudged,
        "task_ids": [task["task_id"] for task in tasks],
        "task_timeout_seconds": args.task_timeout,
        "max_steps": args.max_steps,
        "max_actions_per_step": args.max_actions_per_step,
        "concurrency": args.concurrency,
        "headful": args.headful,
        "chrome_bin": args.chrome_bin,
        "openbrowser_version": _openbrowser_version(),
    }
    _write_json(args.output_dir / "config.json", config)
    logger.info("Running %d %s tasks with OpenBrowser %s", len(tasks), DEFAULT_BENCHMARK, config["openbrowser_version"])
    logger.info(
        "Judge: %s",
        "disabled (unjudged pilot)"
        if judge_llm is None
        else config["judge"].get("warning", config["judge"].get("model")),
    )
    sem = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(*[_run_one(task, args, judge_llm, sem) for task in tasks])
    summary = _summary(results)
    _write_json(args.output_dir / "results.json", {"config": config, "summary": summary, "tasks": results})
    print(json.dumps(summary, indent=2))
    if summary["execution_errors"]:
        return 1
    return 0


def _openbrowser_version() -> str:
    try:
        import openbrowser

        manifest = Path(openbrowser.__file__).resolve().parent / "mcp" / "manifest.json"
        if manifest.exists():
            return str(json.loads(manifest.read_text(encoding="utf-8")).get("version", "source"))
        return "source"
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
