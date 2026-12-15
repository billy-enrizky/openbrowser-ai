"""Run BU Bench V2.1 with Codex CLI as the agent and OpenBrowser as the browser.

Two API-key-free entries are supported:

- ``--transport mcp``: Codex CLI calls the OpenBrowser MCP server.
- ``--transport cli``: Codex CLI calls ``openbrowser-ai -c`` through its shell.

Codex CLI uses the configured DeepSeek V4.1 Flash 1017 model. OpenBrowser MCP
and CLI code mode do not require a separate model API key. The official V2.1
findings judge still requires OPENAI_API_KEY; use ``--judge none`` for the
unjudged latency and lifecycle lanes.

Do not publish decrypted task text, rubrics, canaries, or run_data.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("openbrowser.bu_bench_codex")

DEFAULT_BENCHMARK = "BU_Bench_V2"
DEFAULT_MODEL = os.environ.get("OPENBROWSER_CODEX_MODEL", "")
DEFAULT_JUDGE_MODEL = os.environ.get("OPENBROWSER_CODEX_JUDGE_MODEL", "gpt-6-luna")
DEFAULT_TIMEOUT = 60
MAX_TEXT_CHARS = 200_000
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".txt"}
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".webp"}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=Path(os.environ.get("BROWSER_USE_BENCHMARK_ROOT", Path.cwd())),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--transport", choices=["mcp", "cli"], required=True)
    parser.add_argument("--tasks", type=int, default=None)
    parser.add_argument("--task-ids", nargs="+", default=None)
    parser.add_argument(
        "--fixture-task",
        type=Path,
        default=None,
        help="Run one local smoke-task JSON instead of the encrypted benchmark. Verification only.",
    )
    parser.add_argument(
        "--rescore-dir",
        type=Path,
        default=None,
        help="Rejudge existing traces without rerunning the agent.",
    )
    parser.add_argument("--force-rescore", action="store_true")
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--task-timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--model", default=os.environ.get("OPENBROWSER_CODEX_MODEL", DEFAULT_MODEL))
    parser.add_argument("--reasoning-effort", default="max")
    parser.add_argument(
        "--prompt-style",
        choices=["oneshot", "requirements", "stepwise"],
        default="oneshot",
        help=(
            "oneshot asks the agent to finish the task in one execute_code call; "
            "stepwise is the earlier one-action-per-turn prompt kept for provenance."
        ),
    )
    parser.add_argument("--codex-bin", default=shutil.which("codex") or "codex")
    parser.add_argument(
        "--openbrowser-bin",
        type=Path,
        default=Path(os.environ.get("OPENBROWSER_BIN", _repo_root() / ".venv" / "bin" / "openbrowser-ai")),
    )
    parser.add_argument(
        "--exec-timeout-reserve",
        type=float,
        default=18.0,
        help=(
            "Seconds of the task budget held back so the browser tool returns a typed "
            "timeout before the harness kills the agent."
        ),
    )
    parser.add_argument(
        "--verifier-pass",
        action="store_true",
        help="Run a conservative second Codex pass that only repairs inconsistencies and omissions.",
    )
    parser.add_argument("--verifier-min-seconds", type=int, default=60)
    parser.add_argument("--judge", choices=["none", "official", "codex"], default="none")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-reasoning", default="xhigh")
    parser.add_argument("--judge-timeout", type=int, default=300)
    parser.add_argument("--keep-state", action="store_true")
    args = parser.parse_args(argv)
    if args.tasks is not None and args.tasks < 1:
        parser.error("--tasks must be positive")
    if min(args.concurrency, args.task_timeout) < 1:
        parser.error("--concurrency and --task-timeout must be positive")
    if (args.shard_index is None) != (args.shard_count is None):
        parser.error("--shard-index and --shard-count must be provided together")
    if args.task_ids and args.shard_count is not None:
        parser.error("Use either --task-ids or --shard-index/--shard-count")
    if args.fixture_task is not None and (args.task_ids or args.shard_count is not None):
        parser.error("--fixture-task cannot be combined with benchmark task selection")
    if args.rescore_dir is not None and args.fixture_task is not None:
        parser.error("--rescore-dir cannot be combined with --fixture-task")
    if args.rescore_dir is not None and args.judge == "none":
        parser.error("--rescore-dir requires a judge")
    if args.fixture_task is not None and args.judge != "none":
        parser.error("--fixture-task only supports --judge none")
    if args.shard_count is not None and (args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count):
        parser.error("Shard index must be between zero and shard-count - 1")
    if not args.openbrowser_bin.is_file():
        parser.error(f"OpenBrowser executable not found: {args.openbrowser_bin}")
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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _toml_string(value: str) -> str:
    return json.dumps(value)


def _model_label(model: str) -> str:
    """Bare model name, without any provider prefix."""
    return model.rsplit("/", 1)[-1]


def _model_hash(model: str) -> str:
    """Stable short hash so artifacts can identify a model without storing its id."""
    return hashlib.sha256(model.encode("utf-8")).hexdigest()[:16]


def _model_provenance(model: str) -> dict[str, str]:
    return {"model": _model_label(model), "model_sha256": _model_hash(model)}


def _tool_exec_timeout(args: argparse.Namespace) -> float:
    """Tool-side deadline that expires before the harness task timeout."""
    return max(5.0, float(args.task_timeout) - float(args.exec_timeout_reserve))


def _codex_home(task_dir: Path, args: argparse.Namespace, *, deadline_epoch: float | None = None) -> Path:
    home = task_dir / "codex-home"
    home.mkdir(parents=True, exist_ok=True)
    config = [
        'model_provider = "ica"',
        f"model_reasoning_effort = {_toml_string(args.reasoning_effort)}",
        "model_context_window = 1000000",
        "model_auto_compact_token_limit = 900000",
        'approval_policy = "never"',
        'sandbox_mode = "danger-full-access"',
        "check_for_update_on_startup = false",
        "suppress_unstable_features_warning = true",
        "",
        "[model_providers.ica]",
        'name = "ICA"',
        'wire_api = "responses"',
        'base_url = "https://api.servicesessentials.ibm.com/v1"',
        'query_params = { api-version = "2025-03-01-preview" }',
        'env_key = "CODEX_ICA_API_KEY"',
        "request_max_retries = 2",
        "stream_max_retries = 2",
        "stream_idle_timeout_ms = 300000",
    ]
    catalog = Path.home() / ".codex" / "ica-model-catalog.json"
    if catalog.is_file():
        config.insert(4, f"model_catalog_json = {_toml_string(str(catalog))}")
    if args.transport == "mcp":
        env = {
            "PYTHONPATH": str(_repo_root() / "src"),
            "OPENBROWSER_MCP_WORKSPACE_DIR": str(task_dir / "workspace"),
            "OPENBROWSER_CONFIG_DIR": str(task_dir / "openbrowser-config"),
            "OPENBROWSER_PROFILES_DIR": str(task_dir / "openbrowser-profiles"),
            "TMPDIR": str(task_dir / "tmp"),
            "OPENBROWSER_MCP_CODEX_COMPAT": "true",
            "OPENBROWSER_MCP_EXEC_TIMEOUT": f"{_tool_exec_timeout(args):g}",
            "OPENBROWSER_EXEC_TIMEOUT": f"{_tool_exec_timeout(args):g}",
        }
        if deadline_epoch is not None:
            env["OPENBROWSER_MCP_DEADLINE_EPOCH"] = f"{deadline_epoch:.3f}"
            env["OPENBROWSER_DEADLINE_EPOCH"] = f"{deadline_epoch:.3f}"
        config += [
            "",
            "[mcp_servers.openbrowser]",
            f"command = {_toml_string(str(args.openbrowser_bin))}",
            'args = ["--mcp"]',
            f"cwd = {_toml_string(str(task_dir))}",
            "startup_timeout_sec = 30",
            "tool_timeout_sec = 300",
            "",
            "[mcp_servers.openbrowser.env]",
        ]
        config += [f"{key} = {_toml_string(value)}" for key, value in env.items()]
    (home / "config.toml").write_text("\n".join(config) + "\n", encoding="utf-8")
    return home


API_CONTRACT = """- `await navigate(url, new_tab=False, wait_until="domcontentloaded", timeout_ms=8000)`
- `await evaluate(js_string)`
- `await click_text(text, *, exact=True, timeout=0.0, role=None)`
- `await click_selector(selector, *, timeout=0.0, visible_only=True)`
- `await fill_selector(selector, text, *, timeout=0.0)`
- `await fill_by_label(label, text, *, exact=True, timeout=0.0)`
- `await scroll(down=True, pages=1.0)`
- `await input_text(index, text, clear=True)`, `await click(index)`, `await send_keys(keys)`
- `await page_text()`, `await web_search(query, max_results=5)`, `await scrape_page(url, format="markdown")`
- `await browser.take_screenshot(path="/absolute/path.png")`
- `Path`, `json`, `asyncio`, `csv`, `re`, and `datetime` are available in the code namespace."""


def _browser_instruction(args: argparse.Namespace, *, oneshot: bool) -> str:
    if args.transport == "mcp":
        if oneshot:
            return (
                "Your only browser tool is `execute_code`. The `openbrowser` MCP server also exposes "
                "`get_status`, `reset_browser`, and `web_search`; do not call them for this task. "
                "Do not run any shell command and do not inspect the filesystem."
            )
        return (
            "Use only the `openbrowser` MCP tools. Call `create_context` once if it is available, "
            "then call `execute_code` with that `context_id`. If `create_context` is not available, "
            "call `execute_code` directly. Do not use shell commands to control a browser."
        )
    if oneshot:
        return (
            "Use only the `openbrowser-ai -c -` CLI through the shell. Run the whole task as one "
            "code block with\n"
            f"{args.openbrowser_bin} -c - <<'PY'\n<python code>\nPY\n"
            "Do not run any other shell command. Do not use the `-p` prompt mode. Do not use "
            "Playwright, browser-use, Selenium, curl, or any other browser automation."
        )
    return (
        "Use only the `openbrowser-ai -c -` CLI through the shell. Run each code block with\n"
        f"{args.openbrowser_bin} -c - <<'PY'\n<python code>\nPY\n"
        "The CLI code namespace persists between calls. Do not use the `-p` prompt mode. "
        "Do not use Playwright, browser-use, Selenium, curl, or any other browser automation."
    )


ONESHOT_RULES = """Turn budget (the whole task has one wall-clock budget):
- Solve the task in ONE `execute_code` call. Do not spend a turn per click, scroll, or screenshot.
- Put the whole plan in that single script: navigate, inspect the live page, act, extract, write
  deliverables, and take evidence screenshots, all in the same code block.
- Bound every navigation: pass `wait_until="domcontentloaded"` and a `timeout_ms` near 8000.
  Ad-heavy pages can hang until the harness timeout, and a blocked page is a failure you must record,
  not a stall you wait out.
- If a navigation raises, the page may still be usable. Catch the error, inspect the DOM, and decide
  from what loaded; do not retry the same URL with the same policy.
- Do not hardcode selectors you have never seen. Discover them at runtime inside the script:
  use `await evaluate(...)` or `await page_text()`, then filter elements by visible text or role
  in Python. Never assume a fixed result count, page count, or element order.
- Build small polling helpers inside the script, for example a loop that retries `click_text` or
  `fill_selector` with `await asyncio.sleep(0.25)` for up to a few seconds, and confirm progress
  with `await evaluate("location.href")` or the new page text.
- Take at most three screenshots, inside the same script, after the page reaches the states that
  matter. Each screenshot is a file write, not a separate turn.
- Print a compact evidence report from the same script: final URL, page title, extracted values,
  counts, and absolute deliverable paths.
- Each `execute_code` call is cut off near {tool_timeout:.0f} seconds and then returns a timeout
  message. Files you already wrote are kept. Checkpoint partial deliverables as you go, print
  progress after each major step, and after a cut-off continue from the checkpoint instead of
  restarting the task.
- If a call returns a timeout, it also returns the output written before the timeout. Use that
  output immediately to write the deliverables from what already completed. Do not rerun the whole
  script to recover it.
- If the script raises, read the traceback, fix the code, and run at most one more `execute_code`
  call. Do not restart the task and do not redo steps that already succeeded.
- Do not call `get_status` or `reset_browser`, and do not re-list the tools. The browser is warm."""

REQUIREMENTS_RULES = """This task is judged against a rubric. Build to the requirements, and finish with every artifact filled.

Clock, use it inside your code:
- In your first script, record `T0 = time.monotonic()` and write it to {workspace}/progress.json.
- The call is cut off near {tool_timeout:.0f} seconds. Treat 0.8 of that as the hard stop for gathering.
- Phase 1, 0 to 25 percent: extract the anchor and save it in the exact requested shape. If the task asks
  for a JSON array, the file is a top-level array, not an object with metadata wrapped around it.
- Phase 2, 25 to 35 percent: build every deliverable from the anchor immediately, even with few rows.
  A filled artifact beats a pending one. Write the workbook, conflict sheet, comparison, and shortlist.
- Phase 3, 35 to 75 percent: widen to the other sources and append rows. Re-save every artifact.
- Phase 4, 75 percent on: stop gathering. Fill every empty artifact from what you have, run the audit,
  and write the final answer.
- Never leave an artifact with only headers. Never write "pending" or "to be filled" into a deliverable.

Requirements:
- Restate every explicit deliverable, field, format, count, ordering rule, and condition as a numbered
  checklist in {workspace}/plan.json.
- List every source the task names and every source it asks you to widen to.

Gather:
- Respect the exact boundary the task names. A ban on real payment information, sign-in, or completing a
  purchase does not forbid reaching the payment-selection step. When a required step needs contact or
  shipping fields, use clearly synthetic test values, record them as test inputs, and continue. Stop at
  the named boundary.
- Fetch independent URLs in parallel with `await scrape_pages(urls, concurrency=6, engine="auto")`.
- Use the browser for interaction, sign-in walls, infinite scroll, or JavaScript rendering. Bound each
  navigation with wait_until="domcontentloaded" and a timeout_ms near 8000.
- Never fabricate a value. Record a blocked source, the exact wall, and the timestamp instead.

Evidence discipline, this decides the score:
- Every value is either an exact quote from a page you loaded in this run, or the literal
  `undisclosed`. Never paraphrase, infer, or upgrade a label into a requirement. An entry-level label
  is not a "no experience required" statement.
- The anchor is a raw capture. Keep every card in displayed order, including duplicates. Deduplicate
  only in the workbook, and state the dedup rule there.
- Open every task URL exactly as written, including trailing slashes, query order, and encoding. If it
  redirects, record the redirect and use only the landing page the exact URL produces. Never substitute
  a variant path for a better result.
- Report every requested clock time in the exact format, timezone, and label the task states.
- Never write "no work can satisfy", "none exists", or "exactly N" unless the check was exhaustive
  and used the canonical source. Qualify every claim to the set you actually observed.
- For tag or filter semantics, read the source's canonical tag page and its synonyms. A literal
  substring test across results is not a synonym check.
- An honest empty result is correct when the filtered evidence yields zero qualifying records. Report
  zero with the exact filter echo and a screenshot. Never relax a criterion or include a near-match
  to fill a row.
- Cohort membership: include a role only if the captured page text explicitly shows the program type
  the task defines. If the text does not show it, exclude the role and record the reason.
- An official link is an employer career page or ATS URL for that specific role. A generic corporate
  homepage is not an official role link. Write `unreachable` and record the attempts instead.
- A role is in the cohort only if a captured source shows it inside the task's stated date window.
  When a job board and an ATS disagree, record both dates and keep the role only if one is in-window.
- `req_id` means the employer's own requisition id from its career or ATS page, never a job-board
  listing id. If the employer id is not visible, write `undisclosed`.
- Every field must name its source domain. Never label a 104 reading as LinkedIn or the reverse.
- Every requested field carries its own answer. Write a value in the field that asks for it, not only in
  a notes or extras section. Never mark a field `undisclosed` while another part of the same answer
  quotes the value that field asks for.
- Log every loaded URL in {workspace}/coverage_log.json with the time and the fields it supports.
  A workbook row may only cite a URL that appears in that log.
- When the task asks for an official employer or ATS link and you did not reach one, write
  `unreachable` and record the attempts. Never present a job-board or LinkedIn URL as an official link.
- Every qualitative claim must agree with the numbers in the same artifact. If swing points, counts,
  or dates contradict a label such as "lower highs", change the label. Re-read each sentence against
  the data before finishing.
- Every identifier referenced anywhere must be defined in the artifact's primary array. A dependency
  must agree with the recorded visibility. Before finishing, check that every reference resolves and
  that no field is described two contradictory ways.
- Use one canonical role id everywhere (R1 through Rn). After writing every artifact, reconcile them:
  the same ids, the same counts, the same values in the workbook, conflict sheet, comparison, and
  shortlist. A role id that exists in one file and not another is a violation.
- Do not copy a snippet from a search result as if you had opened the page.
- A robot check, CAPTCHA, or human-verification interstitial is blocked content. If any loaded page shows
  one, record the page and the challenge in the blocked section, and never claim that every page loaded
  or that blocked content is none. A screenshot that shows the challenge is proof of the block.
- A checkbox that says "Check the box to continue", "Verify you are human", or similar, and any
  verification iframe, is a robot check. Record it as blocked content even when the page presents it as
  a routine continue step.
- Use one clock. Every reported time must match a timestamp in progress.json, the coverage log, or an
  artifact from this run. The observation window ends at the last logged observation, not at the moment
  you write the answer. Never report a finish time later than the last recorded action.
- Counts are observations with a moment. When you report how many items were visible before an action,
  use one number for that moment in every artifact and name the moment (first paint, after scroll, final).
  Never put different first-paint counts in two files, and never compare counts taken at different moments
  as if they were the same observation.

Audit before finishing:
- For every checklist item, name the exact file and field that satisfies it. Fix every gap.
- Reconcile every artifact against the workbook and the coverage log. Remove any claim whose source is
  not in the coverage log.
- Confirm every requested count and every requested order.
- The final answer must contain the requested result itself, not only file paths. Paste the complete list,
  table, or records the task asks you to return, in the requested shape and order. If the result is too
  large for one message, include every complete record that fits and state the exact file path for the
  remainder.
- Take screenshots at the states that prove the key evidence.
- Keep {workspace}/progress.json current and print a compact evidence report with counts and paths.
"""

STEPWISE_RULES = """Execution rules:
- Start the task immediately. Do not run discovery commands, inspect signatures, or explore the API."""

COMMON_RULES = """- The workspace and screenshots directories already exist. Write into them; do not create or list them.
- Save every deliverable under {workspace} using absolute paths.
- Put screenshots under {screenshots}.
- Use `Path` and `open()` in the code namespace for files. Do not use a third-party notepad.
- Do not read `task.json`, benchmark metadata, rubrics, or canaries. The task text above is the only task input.
- Do not sign in, enter personal data, contact sellers, make purchases, or bypass access controls.
- A blocked page is a recorded failure, not proof of absence. Preserve partial evidence.
- When finished, reply with a concise final result and the absolute paths of deliverables."""


def _prompt(task: dict, args: argparse.Namespace, task_dir: Path) -> str:
    workspace = task_dir / "workspace"
    screenshots = task_dir / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)
    oneshot = args.prompt_style in {"oneshot", "requirements"}
    browser_instruction = _browser_instruction(args, oneshot=oneshot)
    if args.prompt_style == "oneshot":
        rules = ONESHOT_RULES.format(tool_timeout=_tool_exec_timeout(args))
    elif args.prompt_style == "requirements":
        rules = REQUIREMENTS_RULES.format(
            tool_timeout=_tool_exec_timeout(args), workspace=workspace
        )
    else:
        rules = STEPWISE_RULES
    common = COMMON_RULES.format(workspace=workspace, screenshots=screenshots)
    return f"""You are running one BU Bench V2.1 task.

{browser_instruction}

Task:
{task['confirmed_task']}

OpenBrowser code API contract (do not spend turns inspecting signatures):
{API_CONTRACT}

{rules}

Output rules:
{common}
"""


def _verifier_prompt(task: dict, args: argparse.Namespace, task_dir: Path) -> str:
    workspace = task_dir / "workspace"
    return f"""You are the final verifier for one BU Bench task. The workspace already holds the agent's deliverables.

Task:
{task['confirmed_task']}

Rules:
- Re-read the task and list each explicit requirement.
- For each requirement, find the exact artifact field or sentence that satisfies it.
- Fix only: a missing required artifact, an unresolved reference, a claim that contradicts the artifact's
  own numbers, a cited source that is missing from coverage_log.json, a pending or empty artifact, and a
  count or order mismatch.
- Do not add a claim unless you load its source in this pass.
- Do not rewrite content that already satisfies its requirement.
- Keep every existing deliverable under {workspace}.
- Finish with a short report of what you fixed and the absolute paths.
"""


def _run_process(
    command: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    prompt: str,
    timeout: int,
    metrics_out: dict[str, Any] | None = None,
) -> tuple[int, str, str, bool, dict[str, Any]]:
    import psutil

    proc = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    started = time.perf_counter()
    stdout_lines: list[tuple[float, str]] = []
    stderr_lines: list[str] = []
    stop = threading.Event()
    lock = threading.Lock()

    timeline_handle = None
    if metrics_out is not None:
        try:
            timeline_handle = open(Path(cwd) / "codex-timeline.jsonl", "w", encoding="utf-8")  # noqa: SIM115
        except OSError:
            timeline_handle = None

    def read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            offset = time.perf_counter() - started
            with lock:
                stdout_lines.append((offset, line))
                if timeline_handle is not None:
                    with contextlib.suppress(Exception):
                        timeline_handle.write(json.dumps({"offset": round(offset, 4), "line": line.rstrip("\n")}) + "\n")
                        timeline_handle.flush()

    def read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            with lock:
                stderr_lines.append(line)

    def sample_resources() -> None:
        peak_rss = 0
        peak_count = 0
        peak_cpu = 0.0
        while not stop.wait(0.25):
            try:
                root = psutil.Process(proc.pid)
                processes = [root, *root.children(recursive=True)]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            rss = 0
            cpu = 0.0
            live = 0
            for child in processes:
                try:
                    rss += child.memory_info().rss
                    cpu += child.cpu_times().user + child.cpu_times().system
                    live += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peak_rss = max(peak_rss, rss)
            peak_count = max(peak_count, live)
            peak_cpu = max(peak_cpu, cpu)
        if metrics_out is not None:
            metrics_out.update(
                peak_rss_bytes=peak_rss,
                peak_process_count=peak_count,
                cpu_seconds=round(peak_cpu, 3),
            )

    readers = [threading.Thread(target=read_stdout, daemon=True), threading.Thread(target=read_stderr, daemon=True)]
    for reader in readers:
        reader.start()
    sampler = threading.Thread(target=sample_resources, daemon=True)
    sampler.start()
    timed_out = False
    assert proc.stdin is not None
    proc.stdin.write(prompt)
    proc.stdin.close()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    for reader in readers:
        reader.join(timeout=5)
    stop.set()
    sampler.join(timeout=5)
    if timeline_handle is not None:
        with contextlib.suppress(Exception):
            timeline_handle.close()
    with lock:
        stdout = "".join(line for _, line in stdout_lines)
        stderr = "".join(stderr_lines)
    metrics: dict[str, Any] = {
        **(metrics_out or {}),
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    with lock:
        for offset, line in stdout_lines:
            if "thread.started" in line:
                metrics["thread_started_seconds"] = round(offset, 3)
                break
        for offset, line in stdout_lines:
            if "mcp_tool_call" in line or "command_execution" in line:
                metrics["first_action_seconds"] = round(offset, 3)
                break
        for offset, line in stdout_lines:
            if line.strip():
                metrics["first_event_seconds"] = round(offset, 3)
                break
    return proc.returncode, stdout, stderr, timed_out, metrics


def _parse_events(stdout: str) -> dict[str, Any]:
    steps: list[str] = []
    final_message = ""
    usage: dict[str, Any] = {}
    thread_id = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started":
            thread_id = event.get("thread_id")
        if event.get("type") == "turn.completed":
            usage = event.get("usage") or {}
        item = event.get("item") or {}
        if event.get("type") != "item.completed" or not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "mcp_tool_call":
            body = json.dumps(item.get("arguments") or {}, default=str)
            result = json.dumps(item.get("result") or {}, default=str)
            error = item.get("error")
            steps.append(f"MCP {item.get('server')}.{item.get('tool')} {body[:2000]} -> {str(error or result)[:3000]}")
        elif kind == "command_execution":
            output = str(item.get("aggregated_output") or "")
            command_text = str(item.get("command") or "")[:2000]
            steps.append(
                f"SHELL exit={item.get('exit_code')} {command_text} -> {output[:3000]}"
            )
        elif kind == "agent_message":
            final_message = str(item.get("text") or final_message)
    return {"steps": steps, "final_message": final_message, "usage": usage, "thread_id": thread_id}


def _collect_images(task_dir: Path, notes: list[str]) -> list[str]:
    images: list[str] = []
    roots = [task_dir / "screenshots", task_dir / "workspace"]
    paths = sorted(path for root in roots if root.exists() for path in root.rglob("*"))
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            notes.append(f"Image {path.name} could not be read: {type(exc).__name__}: {exc}")
            continue
        if len(data) > 8_000_000:
            notes.append(f"Image {path.name} omitted by the 8 MB evidence cap.")
            continue
        images.append(base64.b64encode(data).decode())
        if len(images) >= 50:
            notes.append("Screenshot evidence reached the 50 image cap.")
            break
    return images


def _collect_outputs(workspace: Path, notes: list[str]) -> str:
    parts: list[str] = []
    remaining = MAX_TEXT_CHARS
    if not workspace.exists():
        return ""
    for path in sorted(workspace.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            notes.append(f"Output {path.name} could not be read: {type(exc).__name__}: {exc}")
            continue
        chunk = f"--- {path.relative_to(workspace)} ---\n{text}"
        parts.append(chunk[:remaining])
        remaining -= len(parts[-1])
        if remaining <= 0:
            notes.append("Output text reached the 200k collector cap.")
            break
    return "\n\n".join(parts)


def _image_parts(trace: dict[str, Any]):
    from browser_use.llm.messages import ContentPartImageParam, ImageURL

    parts = []
    for encoded in trace.get("screenshots_b64") or []:
        media_type = "image/png" if encoded.startswith("iVBOR") else "image/jpeg"
        image_url = ImageURL(url=f"data:{media_type};base64,{encoded}", media_type=media_type)
        parts.append(ContentPartImageParam(image_url=image_url))
    return parts


def _normalize_judgement_reasons(payload: dict[str, Any]) -> int:
    normalized = 0
    for finding in payload.get("findings", []):
        status = finding.get("status")
        reason = finding.get("not_assessable_reason")
        if status == "not_assessable":
            if reason not in {"missing_evidence", "absent_scope"}:
                finding["not_assessable_reason"] = "missing_evidence"
                normalized += 1
        elif reason is not None:
            finding["not_assessable_reason"] = None
            normalized += 1
    return normalized


def _strict_json_schema(schema: dict) -> dict:
    """Make every object in a JSON schema acceptable to strict structured outputs.

    Strict modes require explicit ``additionalProperties: false`` and every
    property listed in ``required``. Free-form map fields are left alone.
    """
    def visit(node: object) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict) and properties:
                node["required"] = list(properties)
                node.setdefault("additionalProperties", False)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)
    return schema


def _judge_model_unavailable(stderr: str) -> bool:
    text = (stderr or "").lower()
    return (
        "not available for this api key" in text
        or "model name is invalid" in text
        or ("403" in text and "model" in text)
    )


async def _judge_with_codex(evaluation, task: dict, trace: dict, task_dir: Path, args: argparse.Namespace) -> dict:
    judge_dir = task_dir / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    messages = evaluation.construct_findings_judge_messages(
        task=task["confirmed_task"],
        rubric=task["rubric"],
        final_result=trace["final_result"],
        agent_steps=trace["agent_steps"],
        screenshots_b64=_image_parts(trace),
        task_id=task["task_id"],
        website=task.get("website"),
        output_files_text=trace.get("output_files_text"),
        screenshot_timing=trace.get("screenshot_timing", "after"),
        evidence_notes=trace.get("evidence_notes"),
    )
    system_text = messages[0].content
    text_parts = [part.text for part in messages[1].content if hasattr(part, "text")]
    user_text = "\n".join(text_parts)
    image_files: list[str] = []
    for index, part in enumerate(messages[1].content, start=1):
        if not hasattr(part, "image_url"):
            continue
        url = part.image_url.url
        if not url.startswith("data:") or "," not in url:
            continue
        metadata, encoded = url.split(",", 1)
        suffix = ".png" if "png" in metadata else ".jpg"
        path = judge_dir / f"evidence-{index}{suffix}"
        path.write_bytes(base64.b64decode(encoded))
        image_files.append(str(path))
    schema = evaluation.findings_result_model(tuple(task["weights"]))
    schema_path = judge_dir / "schema.json"
    schema_path.write_text(
        json.dumps(_strict_json_schema(schema.model_json_schema()), indent=2), encoding="utf-8"
    )
    prompt = (
        f"{system_text}\n\n{user_text}\n\n"
        "Return exactly one JSON object matching the output schema. Do not run tools. "
        "For met and violated findings, not_assessable_reason MUST be null. "
        "For not_assessable findings, not_assessable_reason MUST be missing_evidence or absent_scope."
    )
    (judge_dir / "judge-input.txt").write_text(prompt, encoding="utf-8")
    final_path = judge_dir / "judge-final.json"
    def judge_command(model: str) -> list[str]:
        command = [
            args.codex_bin,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "-C",
            str(judge_dir),
            "--dangerously-bypass-approvals-and-sandbox",
            "-m",
            model,
            "--output-schema",
            str(schema_path),
            "-o",
            str(final_path),
        ]
        for image_file in image_files[:20]:
            command.extend(["-i", image_file])
        return command

    async def run_judge(model: str) -> tuple[int, str, str, bool, dict[str, Any]]:
        # A fresh Codex CLI process and a fresh CODEX_HOME per task, so every
        # judgement is an independent subagent with no agent history.
        judge_args = argparse.Namespace(**vars(args))
        judge_args.transport = "cli"
        judge_args.model = model
        judge_args.reasoning_effort = args.judge_reasoning
        env = os.environ.copy()
        env["CODEX_HOME"] = str(_codex_home(judge_dir, judge_args))
        metrics: dict[str, Any] = {}
        return await asyncio.to_thread(
            _run_process,
            judge_command(model),
            env=env,
            cwd=judge_dir,
            prompt=prompt,
            timeout=args.judge_timeout,
            metrics_out=metrics,
        )

    judge_model_used = args.judge_model
    judge_fallback = False
    code, stdout, stderr, timed_out, judge_metrics = await run_judge(judge_model_used)
    if not timed_out and code != 0 and judge_model_used != args.model and _judge_model_unavailable(stderr):
        logger.warning("Judge model %s unavailable, falling back", judge_model_used)
        judge_model_used = args.model
        judge_fallback = True
        code, stdout, stderr, timed_out, judge_metrics = await run_judge(judge_model_used)
    (judge_dir / "codex-events.jsonl").write_text(stdout, encoding="utf-8")
    (judge_dir / "codex-stderr.txt").write_text(stderr, encoding="utf-8")
    if not args.keep_state:
        # The judge home holds session transcripts that repeat the model id.
        # The verdict files are the evidence; the home is not.
        with contextlib.suppress(OSError):
            shutil.rmtree(judge_dir / "codex-home")
    if timed_out:
        raise TimeoutError(f"Codex judge timed out after {args.judge_timeout}s")
    if code != 0:
        raise RuntimeError(f"Codex judge exited {code}: {stderr[-500:]}")
    payload = final_path.read_text(encoding="utf-8") if final_path.exists() else ""
    if not payload:
        parsed = _parse_events(stdout)
        payload = parsed["final_message"]
    normalized = json.loads(payload)
    normalized_count = _normalize_judgement_reasons(normalized)
    judgement = schema.model_validate(normalized)
    scoring = evaluation.score_findings(
        task,
        judgement,
        agent_texts=[trace["final_result"], *trace["agent_steps"], trace.get("output_files_text") or ""],
    )
    parsed = _parse_events(stdout)
    return {
        **scoring,
        "raw_score": scoring["score"],
        "judge_reason_normalizations": normalized_count,
        "judge": {
            "type": "codex_findings_subagent",
            "official": False,
            "agent_model": _model_label(args.model),
            "agent_model_sha256": _model_hash(args.model),
            **_model_provenance(judge_model_used),
            "model_fallback": judge_fallback,
            "fresh_subagent": True,
            "thread_id": parsed.get("thread_id"),
            "usage": parsed.get("usage"),
            "run_metrics": judge_metrics,
        },
    }


def _cleanup(task_dir: Path, args: argparse.Namespace, env: dict[str, str]) -> list[str]:
    errors: list[str] = []
    if args.transport == "cli":
        try:
            subprocess.run(
                [str(args.openbrowser_bin), "daemon", "force-stop"],
                env=env,
                cwd=task_dir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
                check=False,
            )
        except Exception as exc:
            errors.append(f"daemon: {type(exc).__name__}: {exc}")
    if not args.keep_state:
        for name in ("openbrowser-profiles", "tmp"):
            path = task_dir / name
            if path.exists():
                with contextlib.suppress(OSError):
                    shutil.rmtree(path)
    return errors


async def _rescore_existing(evaluation, args: argparse.Namespace, judge_llm) -> int:
    run_dir = args.rescore_dir.expanduser().resolve()
    task_map = {task["task_id"]: task for task in evaluation.load_tasks(DEFAULT_BENCHMARK)}
    results: list[dict] = []
    for task_dir in sorted(path for path in run_dir.iterdir() if path.is_dir() and (path / "trace.json").is_file()):
        task_id = task_dir.name
        if task_id not in task_map:
            raise SystemExit(f"Trace directory is not a V2.1 task id: {task_id}")
        result_path = task_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {"task_id": task_id}
        if result.get("score") is not None and not args.force_rescore:
            results.append(result)
            continue
        trace = json.loads((task_dir / "trace.json").read_text(encoding="utf-8"))
        logger.info("Rescoring %s with %s", task_id, args.judge)
        try:
            if args.judge == "codex":
                judged = await _judge_with_codex(evaluation, task_map[task_id], trace, task_dir, args)
                result["status"] = "judged_nonofficial"
            else:
                from evaluation import judge_trace

                judged = await judge_trace(
                    task_map[task_id], trace, judge_llm, DEFAULT_BENCHMARK, artifact_dir=task_dir
                )
                result["status"] = "judged"
        except Exception as exc:
            if result.get("score") is not None:
                result["previous_score"] = result.get("score")
            result["score"] = None
            result["raw_score"] = None
            result["status"] = "judge_error"
            result["judge_error"] = f"{type(exc).__name__}: {exc}"
            _write_json(result_path, result)
            results.append(result)
            logger.warning("Judge failed for %s: %s", task_id, exc)
            continue
        result.pop("error", None)
        result.pop("traceback", None)
        result.pop("judge_error", None)
        result.update(judged)
        _write_json(result_path, result)
        results.append(result)
    if not results:
        raise SystemExit("No trace directories were found to rescore")
    summary = _summary(results)
    _write_json(run_dir / "results.rescored.json", {"judge": args.judge, "summary": summary, "tasks": results})
    print(json.dumps(summary, indent=2))
    return 0


async def _run_one(task: dict, args: argparse.Namespace, evaluation, judge_llm, sem) -> dict:
    async with sem:
        task_id = task["task_id"]
        task_dir = args.output_dir / task_id
        workspace = task_dir / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        result: dict[str, Any] = {
            "task_id": task_id,
            "transport": args.transport,
            "status": "running",
            "score": None,
            "raw_score": None,
            "steps": 0,
            "duration": 0.0,
            "cost": 0.0,
            **_model_provenance(args.model),
            "reasoning_effort": args.reasoning_effort,
            "prompt_style": args.prompt_style,
            "task_timeout": args.task_timeout,
            "tool_exec_timeout": _tool_exec_timeout(args),
            "concurrency": args.concurrency,
        }
        env = os.environ.copy()
        deadline_epoch = time.time() + float(args.task_timeout) - float(args.exec_timeout_reserve)
        env["CODEX_HOME"] = str(_codex_home(task_dir, args, deadline_epoch=deadline_epoch))
        socket_tag = hashlib.sha256(str(task_dir).encode("utf-8")).hexdigest()[:8]
        socket_path = Path("/tmp") / f"ob-{task_id}-{socket_tag}.sock"
        env["OPENBROWSER_SOCKET"] = str(socket_path)
        env["OPENBROWSER_CONFIG_DIR"] = str(task_dir / "openbrowser-config")
        env["OPENBROWSER_PROFILES_DIR"] = str(task_dir / "openbrowser-profiles")
        env["OPENBROWSER_EXEC_TIMEOUT"] = f"{_tool_exec_timeout(args):g}"
        env["OPENBROWSER_MCP_EXEC_TIMEOUT"] = f"{_tool_exec_timeout(args):g}"
        env["OPENBROWSER_MCP_DEADLINE_EPOCH"] = f"{deadline_epoch:.3f}"
        env["OPENBROWSER_DEADLINE_EPOCH"] = f"{deadline_epoch:.3f}"
        env["TMPDIR"] = str(task_dir / "tmp")
        (task_dir / "tmp").mkdir(parents=True, exist_ok=True)
        final_file = task_dir / "codex-final.txt"
        command = [
            args.codex_bin,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "-C",
            str(task_dir),
            "--dangerously-bypass-approvals-and-sandbox",
            "-m",
            args.model,
            "-o",
            str(final_file),
        ]
        prompt = _prompt(task, args, task_dir)
        started = time.perf_counter()
        timed_out = False
        stdout = stderr = ""
        try:
            run_metrics: dict[str, Any] = {}
            code, stdout, stderr, timed_out, run_metrics = await asyncio.to_thread(
                _run_process,
                command,
                env=env,
                cwd=task_dir,
                prompt=prompt,
                timeout=args.task_timeout,
                metrics_out=run_metrics,
            )
            result["run_metrics"] = run_metrics
            result["duration"] = round(time.perf_counter() - started, 3)
            result["codex_exit_code"] = code
            (task_dir / "codex-events.jsonl").write_text(stdout, encoding="utf-8")
            (task_dir / "codex-stderr.txt").write_text(stderr, encoding="utf-8")
            parsed = _parse_events(stdout)
            result["steps"] = len(parsed["steps"])
            result["codex_thread_id"] = parsed["thread_id"]
            result["codex_usage"] = parsed["usage"]
            if timed_out:
                result["execution_error"] = f"Task timed out after {args.task_timeout}s"
            elif code != 0:
                result["execution_error"] = f"Codex exited {code}: {stderr[-500:]}"
            verifier_message = ""
            if (
                args.verifier_pass
                and not timed_out
                and code == 0
                and args.task_timeout - (time.perf_counter() - started) - args.exec_timeout_reserve
                >= args.verifier_min_seconds
            ):
                remaining = int(
                    args.task_timeout - (time.perf_counter() - started) - args.exec_timeout_reserve
                )
                verify_final = task_dir / "codex-final-verify.txt"
                verify_command = [
                    args.codex_bin,
                    "exec",
                    "--json",
                    "--skip-git-repo-check",
                    "-C",
                    str(task_dir),
                    "--dangerously-bypass-approvals-and-sandbox",
                    "-m",
                    args.model,
                    "-o",
                    str(verify_final),
                ]
                verify_metrics: dict[str, Any] = {}
                v_code, v_stdout, v_stderr, v_timed_out, verify_metrics = await asyncio.to_thread(
                    _run_process,
                    verify_command,
                    env=env,
                    cwd=task_dir,
                    prompt=_verifier_prompt(task, args, task_dir),
                    timeout=remaining,
                    metrics_out=verify_metrics,
                )
                (task_dir / "codex-events-verify.jsonl").write_text(v_stdout, encoding="utf-8")
                (task_dir / "codex-stderr-verify.txt").write_text(v_stderr, encoding="utf-8")
                verify_parsed = _parse_events(v_stdout)
                verifier_message = verify_parsed["final_message"] or ""
                if not verifier_message and verify_final.exists():
                    verifier_message = verify_final.read_text(encoding="utf-8", errors="replace").strip()
                result["verifier"] = {
                    "exit_code": v_code,
                    "timed_out": v_timed_out,
                    "steps": len(verify_parsed["steps"]),
                    "seconds": verify_metrics.get("wall_seconds"),
                }
                result["steps"] += len(verify_parsed["steps"])
            final_message = parsed["final_message"]
            if not final_message and final_file.exists():
                final_message = final_file.read_text(encoding="utf-8", errors="replace").strip()
            if verifier_message:
                final_message = f"{final_message}\n\nVerifier pass:\n{verifier_message}".strip()
            notes: list[str] = []
            trace = {
                "agent_task": task["confirmed_task"],
                "final_result": final_message or "Agent did not return a result",
                "agent_steps": parsed["steps"] or ["Codex produced no completed tool or shell steps."],
                "ground_truth": task.get("answer"),
                "screenshots_b64": _collect_images(task_dir, notes),
                "output_files_text": _collect_outputs(workspace, notes),
                "evidence_notes": notes,
                "screenshot_timing": "after",
            }
            _write_json(task_dir / "trace.json", trace)
            result["screenshot_count"] = len(trace["screenshots_b64"])
            result["output_file_chars"] = len(trace["output_files_text"])
            if args.judge == "none":
                result["status"] = "unjudged"
            elif args.judge == "codex":
                try:
                    judged = await _judge_with_codex(evaluation, task, trace, task_dir, args)
                    result.update(judged)
                    result["status"] = "judged_nonofficial"
                except Exception as exc:
                    result["judge_error"] = f"{type(exc).__name__}: {exc}"
                    result["status"] = "judge_error"
            else:
                from evaluation import judge_trace

                try:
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
                    result["judge_error"] = f"{type(exc).__name__}: {exc}"
                    result["status"] = "judge_error"
        except Exception as exc:
            result.update(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
                duration=round(time.perf_counter() - started, 3),
            )
        finally:
            cleanup_errors = _cleanup(task_dir, args, env)
            if cleanup_errors:
                result["cleanup_errors"] = cleanup_errors
            if not args.keep_state:
                with contextlib.suppress(OSError):
                    shutil.rmtree(task_dir / "codex-home")
                with contextlib.suppress(OSError):
                    shutil.rmtree(task_dir / "openbrowser-config")
                with contextlib.suppress(OSError):
                    socket_path.unlink()
            _write_json(task_dir / "task.json", task)
            _write_json(task_dir / "result.json", result)
        return result


def _summary(results: list[dict]) -> dict:
    scored = [r for r in results if r.get("score") is not None]
    durations = sorted(float(r.get("duration") or 0.0) for r in results)

    def pct(values: list[float], fraction: float) -> float | None:
        if not values:
            return None
        return values[min(len(values) - 1, max(0, round((len(values) - 1) * fraction)))]

    return {
        "tasks_completed": len(results),
        "tasks_scored": len(scored),
        "tasks_unscored": len(results) - len(scored),
        "execution_errors": sum(r.get("status") == "error" for r in results),
        "timeouts": sum("timed out" in str(r.get("execution_error", "")).lower() for r in results),
        "unjudged": all(bool(r.get("score") is None) for r in results) if results else True,
        "mean_score": (sum(float(r["score"]) for r in scored) / len(scored)) if scored else None,
        "mean_raw_score": (
            sum(float(r.get("raw_score") if r.get("raw_score") is not None else r.get("score") or 0.0) for r in scored)
            / len(scored)
        )
        if scored
        else None,
        "total_duration": round(sum(durations), 3),
        "p50_duration": pct(durations, 0.50),
        "p95_duration": pct(durations, 0.95),
        "max_duration": max(durations) if durations else None,
        "total_steps": sum(int(r.get("steps") or 0) for r in results),
    }


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model:
        raise SystemExit(
            "Set --model or OPENBROWSER_CODEX_MODEL to the provider-qualified model id. "
            "The repository stores no model id."
        )
    if not os.environ.get("CODEX_ICA_API_KEY"):
        raise SystemExit("CODEX_ICA_API_KEY is required by the configured Codex ICA provider")
    if args.fixture_task is not None:
        fixture = json.loads(args.fixture_task.read_text(encoding="utf-8"))
        tasks = [fixture]
        evaluation = None
    else:
        evaluation = _import_benchmark(args.benchmark_root)
        tasks = _select_tasks(evaluation.load_tasks(DEFAULT_BENCHMARK), args)
    if not tasks:
        raise SystemExit("No tasks selected")
    if args.judge == "official" and evaluation is not None:
        judge_llm = evaluation.create_judge(
            DEFAULT_BENCHMARK,
            model=args.judge_model,
            reasoning_effort=args.judge_reasoning,
        )
        judge_config = evaluation.judge_config(DEFAULT_BENCHMARK, judge_llm)
    elif args.judge == "codex":
        judge_llm = None
        judge_config = {
            "type": "codex_deepseek_findings",
            "official": False,
            **_model_provenance(args.model),
            "warning": "Internal approximation only. Do not publish as an official BU Bench score.",
        }
    else:
        judge_llm = None
        judge_config = None
    if args.rescore_dir is not None:
        return await _rescore_existing(evaluation, args, judge_llm)
    run_start = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir = (args.output_dir or Path("run_data") / f"codex_{args.transport}_{run_start}").resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = args.benchmark_root / f"{DEFAULT_BENCHMARK}.enc"
    config = {
        "benchmark": "fixture" if args.fixture_task is not None else DEFAULT_BENCHMARK,
        "transport": args.transport,
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest() if dataset.is_file() else None,
        "runner_source_sha256": hashlib.sha256(
            await asyncio.to_thread(Path(__file__).read_bytes)
        ).hexdigest(),
        "codex_bin": args.codex_bin,
        "codex_version": (
            await asyncio.to_thread(
                subprocess.run,
                [args.codex_bin, "--version"],
                capture_output=True,
                text=True,
            )
        ).stdout.strip(),
        **_model_provenance(args.model),
        "reasoning_effort": args.reasoning_effort,
        "openbrowser_bin": str(args.openbrowser_bin),
        "judge": judge_config,
        "unjudged": args.judge == "none",
        "task_ids": [task["task_id"] for task in tasks],
        "task_timeout_seconds": args.task_timeout,
        "max_concurrent": args.concurrency,
    }
    _write_json(args.output_dir / "config.json", config)
    logger.info(
        "Running %d %s tasks with Codex %s via OpenBrowser %s",
        len(tasks),
        "fixture" if args.fixture_task is not None else DEFAULT_BENCHMARK,
        args.model,
        args.transport,
    )
    sem = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(*[_run_one(task, args, evaluation, judge_llm, sem) for task in tasks])
    summary = _summary(results)
    _write_json(args.output_dir / "results.json", {"config": config, "summary": summary, "tasks": results})
    print(json.dumps(summary, indent=2))
    return 1 if summary["execution_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
