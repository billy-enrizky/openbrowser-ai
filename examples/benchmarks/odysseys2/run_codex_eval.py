"""Run the Odysseys2 benchmark with Codex CLI and OpenBrowser.

Two transports are supported:

- ``--transport mcp``: Codex calls the OpenBrowser MCP server.
- ``--transport cli``: Codex calls ``openbrowser-ai -c -`` through its shell.

The default agent is ``rits/Amazon-FMR/Ergo`` through the LiteLLM provider.
The default judge is ``rits/deepseek-ai/DeepSeek-V4.1-Flash-1017`` through ICA.
The agent receives only the task instruction, start URL, output rules, and the
OpenBrowser code API contract. Rubric text, published scores, and ``task.json``
are never exposed to the agent.

Sibling judge contract
----------------------

``judge.py`` lives next to this file and is owned by the judge implementation.
It is imported at call time with ``from judge import judge_trace`` so this
module also works when executed as a script. The required async interface is::

    async def judge_trace(
        *,
        task: dict,
        trace: dict,
        task_dir: Path,
        benchmark_root: Path,
        codex_bin: str,
        judge_model: str,
        judge_provider: str,
        reasoning_effort: str,
        timeout: int,
        keep_state: bool = False,
    ) -> dict

``task`` is the full private task including its rubric. ``trace`` is the
public evidence trace written for the run. ``task_dir`` is the per-task output
directory. ``benchmark_root`` is the pinned Odysseys2 release directory.
``judge_provider`` is ``litellm`` or ``ica``. The returned mapping supplies
``score``, ``raw_score``, ``item_credit``, ``zeroed``, findings, and judge
provenance. The runner never computes a score itself, so ``--judge none``
leaves every score null.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("openbrowser.odysseys2_codex")
RUNNER_PATH = Path(__file__).resolve()

RELEASE_COMMIT = "02d42e1437b0154bd1313026957d4262f627102a"
EXPECTED_TASKS_SHA256 = "6aa36915e714f62f45ce60286682514c144dd5a95fe8bbb117f386c8099715ef"
EXPECTED_JUDGE_PROMPT_SHA256 = "fc10c11068d0189a45b565a456260981ca7d6d757369b997bf20a5b543eec0d3"
TASKS_FILENAME = "odysseys2-tasks.json"
RUBRICS_FILENAME = "odysseys2-rubrics.csv"
JUDGE_PROMPT_FILENAME = "judge-prompt.txt"
CHECKSUMS_FILENAME = "SHA256SUMS"
EXPECTED_TASK_COUNT = 100
EXPECTED_RUBRIC_ITEMS = 982
TASK_ID_PATTERN = re.compile(r"^cmub-\d{3}$")

DEFAULT_AGENT_MODEL = "rits/Amazon-FMR/Ergo"
DEFAULT_AGENT_PROVIDER = "litellm"
DEFAULT_JUDGE_MODEL = "rits/deepseek-ai/DeepSeek-V4.1-Flash-1017"
DEFAULT_JUDGE_PROVIDER = "ica"
DEFAULT_TIMEOUT = 0
DEFAULT_REASONING_EFFORT = "max"
DEFAULT_JUDGE_REASONING = "low"

LITELLM_DEFAULT_BASE_URL = "https://litellm.cb.ete.res.ibm.com/v1"
ICA_BASE_URL = "https://api.servicesessentials.ibm.com/v1"
PROVIDER_ENV_KEYS = {"litellm": "LITELLM_API_KEY", "ica": "CODEX_ICA_API_KEY"}


class JudgeTrace(Protocol):
    """Exact async interface implemented by the sibling ``judge.py``."""

    async def __call__(
        self,
        *,
        task: dict,
        trace: dict,
        task_dir: Path,
        benchmark_root: Path,
        codex_bin: str,
        judge_model: str,
        judge_provider: str,
        reasoning_effort: str,
        timeout: int,  # noqa: ASYNC109 - the judge interface owns the deadline
        keep_state: bool = False,
    ) -> dict: ...


def _load_bu_runner():
    """Import the BU Bench runner without editing or shadowing it."""
    path = Path(__file__).resolve().parents[1] / "bu_bench_v2" / "run_codex_eval.py"
    spec = importlib.util.spec_from_file_location("bu_bench_v2_run_codex_eval", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load BU Bench helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bu = _load_bu_runner()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_benchmark_root() -> Path:
    return _repo_root() / "local_docs" / "external" / "odysseys2-benchmark"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _model_label(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def _model_provenance(provider: str, model: str) -> dict[str, str | bool]:
    """Provider, full model id, label, hash, and the no-fallback contract."""
    return {
        "provider": provider,
        "model": _model_label(model),
        "model_full": model,
        "model_sha256": _sha256_bytes(model.encode("utf-8")),
        "model_fallback": False,
    }


def _litellm_base_url() -> str:
    endpoint = os.environ.get("LITELLM_ENDPOINT", "").strip().rstrip("/")
    if not endpoint:
        return LITELLM_DEFAULT_BASE_URL
    return endpoint if endpoint.endswith("/v1") else f"{endpoint}/v1"


def _provider_settings(provider: str) -> dict[str, Any]:
    if provider == "litellm":
        return {
            "name": "LiteLLM",
            "base_url": _litellm_base_url(),
            "env_key": PROVIDER_ENV_KEYS["litellm"],
            "wire_api": "responses",
            "context_window": 1_048_576,
            "auto_compact": 950_000,
            "query_params": None,
        }
    if provider == "ica":
        return {
            "name": "ICA",
            "base_url": ICA_BASE_URL,
            "env_key": PROVIDER_ENV_KEYS["ica"],
            "wire_api": "responses",
            "context_window": 872_000,
            "auto_compact": 800_000,
            "query_params": '{ api-version = "2025-03-01-preview" }',
        }
    raise ValueError(f"Unknown provider: {provider}")


def _release_files(root: Path) -> dict[str, Path]:
    return {
        "tasks": root / TASKS_FILENAME,
        "rubrics": root / RUBRICS_FILENAME,
        "judge_prompt": root / JUDGE_PROMPT_FILENAME,
        "checksums": root / CHECKSUMS_FILENAME,
    }


def validate_release_directory(
    benchmark_root: Path,
    *,
    allow_unpinned: bool = False,
) -> dict[str, Any]:
    """Validate release checksums and, by default, the pinned release identity."""
    root = Path(benchmark_root).expanduser().resolve()
    files = _release_files(root)
    missing = [path.name for path in files.values() if not path.is_file()]
    if missing:
        raise ValueError(f"Odysseys2 release directory is incomplete: missing {', '.join(missing)}")
    expected: dict[str, str] = {}
    for line in files["checksums"].read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            expected[parts[1]] = parts[0]
    hashes: dict[str, str] = {}
    for filename, published in sorted(expected.items()):
        path = root / filename
        if not path.is_file():
            raise ValueError(f"{CHECKSUMS_FILENAME} pins missing file {filename}")
        digest = _sha256_file(path)
        if digest != published:
            raise ValueError(f"Checksum mismatch for {filename}: {digest} != {published}")
        hashes[filename] = digest
    for required in (TASKS_FILENAME, RUBRICS_FILENAME, JUDGE_PROMPT_FILENAME):
        if required not in expected:
            raise ValueError(f"{CHECKSUMS_FILENAME} does not pin {required}")
    if not allow_unpinned:
        if hashes[TASKS_FILENAME] != EXPECTED_TASKS_SHA256:
            raise ValueError("Task file does not match the pinned Odysseys2 release")
        if hashes[JUDGE_PROMPT_FILENAME] != EXPECTED_JUDGE_PROMPT_SHA256:
            raise ValueError("Judge prompt does not match the pinned Odysseys2 release")
    return {
        "tasks": hashes[TASKS_FILENAME],
        "rubrics": hashes[RUBRICS_FILENAME],
        "judge_prompt": hashes[JUDGE_PROMPT_FILENAME],
        "release_commit": RELEASE_COMMIT,
        "files": hashes,
    }


def load_tasks(
    benchmark_root: Path | None = None,
    *,
    allow_unpinned: bool = False,
) -> list[dict]:
    """Load and validate the 100 Odysseys2 tasks and 982 weight-1 rubrics."""
    root = Path(benchmark_root) if benchmark_root is not None else default_benchmark_root()
    root = root.expanduser().resolve()
    validate_release_directory(root, allow_unpinned=allow_unpinned)
    payload = json.loads((root / TASKS_FILENAME).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
        raise ValueError("odysseys2-tasks.json must contain a top-level tasks list")
    tasks = payload["tasks"]
    if len(tasks) != EXPECTED_TASK_COUNT:
        raise ValueError(f"Expected {EXPECTED_TASK_COUNT} tasks, found {len(tasks)}")
    if payload.get("task_count") not in (None, EXPECTED_TASK_COUNT):
        raise ValueError(f"Task catalog declares task_count={payload.get('task_count')!r}")

    seen: set[str] = set()
    rubric_items = 0
    for task in tasks:
        task_id = task.get("id")
        if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
            raise ValueError(f"Invalid Odysseys2 task id: {task_id!r}")
        if task_id in seen:
            raise ValueError(f"Duplicate task id: {task_id}")
        seen.add(task_id)
        if not isinstance(task.get("instruction"), str) or not task["instruction"].strip():
            raise ValueError(f"{task_id} has an empty instruction")
        if not isinstance(task.get("start_url"), str) or not task["start_url"].strip():
            raise ValueError(f"{task_id} has an empty start_url")
        rubric = task.get("rubric")
        if not isinstance(rubric, list) or not rubric:
            raise ValueError(f"{task_id} has no rubric items")
        item_ids: set[str] = set()
        for item in rubric:
            if item.get("weight") != 1 or isinstance(item.get("weight"), bool):
                raise ValueError(f"{task_id}/{item.get('id')} must have weight 1")
            if not item.get("id") or item["id"] in item_ids:
                raise ValueError(f"{task_id} has a missing or duplicate rubric item id")
            item_ids.add(item["id"])
            if not isinstance(item.get("requirement"), str) or not item["requirement"].strip():
                raise ValueError(f"{task_id}/{item['id']} has an empty requirement")
            rubric_items += 1
    if rubric_items != EXPECTED_RUBRIC_ITEMS:
        raise ValueError(f"Expected {EXPECTED_RUBRIC_ITEMS} rubric items, found {rubric_items}")

    with (root / RUBRICS_FILENAME).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != EXPECTED_RUBRIC_ITEMS:
        raise ValueError(f"Expected {EXPECTED_RUBRIC_ITEMS} rubric CSV rows, found {len(rows)}")
    by_task: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row.get("weight") != "1":
            raise ValueError(f"Rubric CSV row {row.get('task_id')}/{row.get('item_id')} must have weight 1")
        by_task.setdefault(row.get("task_id", ""), []).append(row)
    if set(by_task) != seen:
        raise ValueError("Rubric CSV task ids do not match the task catalog")
    for task in tasks:
        csv_items = by_task[task["id"]]
        if len(csv_items) != len(task["rubric"]):
            raise ValueError(f"{task['id']} rubric count differs between JSON and CSV")
        for row, item in zip(csv_items, task["rubric"], strict=True):
            if (
                row.get("item_id") != item["id"]
                or row.get("item_name") != item.get("name")
                or row.get("requirement") != item["requirement"]
            ):
                raise ValueError(f"{task['id']}/{item['id']} differs between JSON and CSV")
    return tasks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=Path(os.environ.get("ODYSSEYS2_BENCHMARK_ROOT", default_benchmark_root())),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--transport", choices=["mcp", "cli"], required=True)
    parser.add_argument(
        "--prompt-style",
        choices=["requirements"],
        default="requirements",
        help="Prompt strategy. Odysseys2 currently uses the requirements strategy.",
    )
    parser.add_argument("--tasks", type=int, default=None)
    parser.add_argument("--task-ids", nargs="+", default=None)
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--task-timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--rescore-dir",
        type=Path,
        default=None,
        help="Rejudge existing traces without rerunning the agent.",
    )
    parser.add_argument("--force-rescore", action="store_true")
    parser.add_argument("--judge", choices=["none", "codex"], default="codex")
    parser.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL)
    parser.add_argument("--agent-provider", choices=["litellm", "ica"], default=DEFAULT_AGENT_PROVIDER)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-provider", choices=["litellm", "ica"], default=DEFAULT_JUDGE_PROVIDER)
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--judge-reasoning", default=DEFAULT_JUDGE_REASONING)
    parser.add_argument("--judge-timeout", type=int, default=300)
    parser.add_argument("--codex-bin", default=shutil.which("codex") or "codex")
    parser.add_argument(
        "--openbrowser-bin",
        type=Path,
        default=Path(os.environ.get("OPENBROWSER_BIN", _repo_root() / ".venv" / "bin" / "openbrowser-ai")),
    )
    parser.add_argument("--exec-timeout-reserve", type=float, default=18.0)
    parser.add_argument("--keep-state", action="store_true")
    parser.add_argument(
        "--fixture-task",
        type=Path,
        default=None,
        help="Run one deterministic fixture task instead of the public release.",
    )
    parser.add_argument(
        "--no-harness-capture",
        action="store_true",
        help="Disable independent CDP screenshots. Verification fixtures may use this.",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Save independent CDP screencast frames for the montage.",
    )
    parser.add_argument(
        "--allow-unpinned-release",
        action="store_true",
        help="Allow a self-consistent release with a different hash. Tests only.",
    )
    args = parser.parse_args(argv)
    if args.tasks is not None and args.tasks < 1:
        parser.error("--tasks must be positive")
    if args.task_timeout < 0:
        parser.error("--task-timeout must be zero (no per-task limit) or positive")
    if min(args.concurrency, args.judge_timeout) < 1:
        parser.error("--concurrency and --judge-timeout must be positive")
    if (args.shard_index is None) != (args.shard_count is None):
        parser.error("--shard-index and --shard-count must be provided together")
    if args.shard_count is not None and (args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count):
        parser.error("Shard index must be between zero and shard-count - 1")
    if args.task_ids and args.shard_count is not None:
        parser.error("Use either --task-ids or --shard-index/--shard-count")
    if args.rescore_dir is not None and args.judge == "none":
        parser.error("--rescore-dir requires --judge codex")
    if args.fixture_task is not None and args.rescore_dir is not None:
        parser.error("--fixture-task cannot be combined with --rescore-dir")
    if args.fixture_task is not None and (args.task_ids or args.shard_count is not None):
        parser.error("--fixture-task cannot be combined with benchmark task selection")
    if not args.openbrowser_bin.is_file():
        parser.error(f"OpenBrowser executable not found: {args.openbrowser_bin}")
    return args


def _select_tasks(tasks: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.task_ids:
        by_id = {task["id"]: task for task in tasks}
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


def parse_events_full(stdout: str) -> dict[str, Any]:
    """Parse Codex events without discarding tool-result tails."""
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
            steps.append(f"MCP {item.get('server')}.{item.get('tool')} {body} -> {error or result}")
        elif kind == "command_execution":
            output = str(item.get("aggregated_output") or "")
            command_text = str(item.get("command") or "")
            steps.append(f"SHELL exit={item.get('exit_code')} {command_text} -> {output}")
        elif kind == "agent_message":
            final_message = str(item.get("text") or final_message)
    return {"steps": steps, "final_message": final_message, "usage": usage, "thread_id": thread_id}


def omission_marker(omitted: int) -> str:
    """Return a fixed-width marker so the clipping equation has one solution."""
    return f"\n...[omitted {omitted:010d} chars]...\n"


def clip_middle_exact(text: str, limit: int) -> str:
    """Clip to a character budget while preserving both ends and an exact omission count."""
    if limit <= 0 or len(text) <= limit:
        return text
    marker = omission_marker(0)
    keep = limit - len(marker)
    if keep < 2:
        return text[:limit]
    omitted = len(text) - keep
    marker = omission_marker(omitted)
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[len(text) - tail :]


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_manifest(workspace: Path) -> str:
    """List every workspace artifact, including files whose text is not inlined."""
    lines = ["ARTIFACT MANIFEST (path, bytes, sha256)"]
    for path in sorted(workspace.rglob("*")):
        if not path.is_file():
            continue
        try:
            lines.append(f"{path.relative_to(workspace).as_posix()}\t{path.stat().st_size}\t{_sha256_path(path)}")
        except OSError as exc:
            lines.append(f"{path.relative_to(workspace).as_posix()}\tERROR\t{type(exc).__name__}: {exc}")
    return "\n".join(lines)


PLAN_PATH_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./\-]*\.[A-Za-z0-9]{1,8}")
PLAN_FILENAMES = frozenset({"plan.json", "progress.json"})
DELIVERABLE_TOKENS = (
    "final",
    "correct",
    "override",
    "cleanup",
    "audit",
    "summary",
    "coverage",
    "report",
    "deliverable",
)
EVIDENCE_TOKENS = ("validation", "evidence", "conflict", "fee", "result")
RAW_PREFIXES = ("raw_", "parsed_", "ministry_", "official_")
RAW_TOKENS = ("scrape", "pages", "dom", "draft", "preliminary")
COLLECTOR_NOTE_CAP = "Output text reached the total collector cap."
COLLECTOR_NOTE_OMITTED_PREFIX = "Output text omitted "
COLLECTOR_NOTE_MANIFEST_OVER_BUDGET = (
    "Artifact manifest exceeded the total collector budget; returned the complete manifest without file contents."
)


def _plan_strings(workspace: Path) -> set[str]:
    """Return every string in plan.json for deliverable reference indexing."""
    plan = workspace / "plan.json"
    if not plan.is_file():
        return set()
    try:
        payload = json.loads(plan.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return set()
    values: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, str):
            values.add(value.replace("\\", "/"))
        elif isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(payload)
    return values


def _add_plan_path_token(index: set[str], token: str) -> None:
    """Add a path token and every slash suffix so relative lookups are O(1)."""
    normalized = token.replace("\\", "/").strip().strip("`\"'")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    for start in range(len(parts)):
        index.add("/".join(parts[start:]))


def _plan_path_index(workspace: Path) -> set[str]:
    """Build a deterministic O(1) lookup for paths referenced by plan.json.

    The index contains path-like tokens and all of their slash suffixes, so a
    plan entry such as ``workspace/reports/final.json`` matches the workspace
    relative path ``reports/final.json``. Building the index once avoids a
    per-file scan over every plan string.
    """
    index: set[str] = set()
    for value in _plan_strings(workspace):
        for token in PLAN_PATH_TOKEN_PATTERN.findall(value):
            _add_plan_path_token(index, token)
        stripped = value.strip()
        if stripped and len(stripped) <= 500 and not any(char.isspace() for char in stripped):
            _add_plan_path_token(index, stripped)
    return index


def _output_priority(
    path: Path,
    workspace: Path,
    plan_paths: set[str],
    *,
    relative: str | None = None,
    size: int | None = None,
) -> tuple[int, int, str]:
    """Rank final deliverables ahead of raw extractions deterministically."""
    relative = relative if relative is not None else path.relative_to(workspace).as_posix()
    name = path.name.lower()
    if size is None:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
    if name in PLAN_FILENAMES:
        return (0, size, relative)
    if relative in plan_paths or path.name in plan_paths:
        return (1, size, relative)
    if any(token in name for token in DELIVERABLE_TOKENS):
        return (2, size, relative)
    if any(token in name for token in EVIDENCE_TOKENS):
        return (3, size, relative)
    if name.startswith(RAW_PREFIXES) or any(token in name for token in RAW_TOKENS):
        return (5, size, relative)
    return (4, size, relative)


def collect_outputs_full(
    workspace: Path,
    notes: list[str],
    *,
    per_file_limit: int = 50_000,
    total_limit: int = 200_000,
) -> str:
    """Collect a complete artifact manifest and prioritized text artifacts.

    The manifest lists every artifact with path, byte size, and SHA-256 before
    any inlined content. ``plan.json``/``progress.json`` come first, followed by
    plan-referenced deliverables, final reports/audits/summaries/coverage and
    correction logs, other evidence, ordinary files, and finally raw
    extractions. Priority lookup and budget accounting are linear in the number
    of artifacts; the output is deterministic and never exceeds ``total_limit``
    unless the complete manifest alone is larger than that budget.
    """
    if not workspace.exists() or total_limit <= 0:
        return ""
    manifest = _artifact_manifest(workspace)
    if len(manifest) > total_limit:
        notes.append(COLLECTOR_NOTE_MANIFEST_OVER_BUDGET)
        return manifest
    plan_paths = _plan_path_index(workspace)
    text_files = [path for path in workspace.rglob("*") if path.is_file() and path.suffix.lower() in bu.TEXT_SUFFIXES]
    sized: list[tuple[Path, str, int]] = []
    for path in text_files:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        sized.append((path, path.relative_to(workspace).as_posix(), size))
    ordered = sorted(
        sized,
        key=lambda item: _output_priority(item[0], workspace, plan_paths, relative=item[1], size=item[2]),
    )

    parts = [manifest]
    used = len(manifest)
    omitted = 0
    capped = False
    for index, (path, relative, _size) in enumerate(ordered):
        separator = 2 if parts else 0
        remaining = total_limit - used - separator
        if remaining <= 0:
            omitted += len(ordered) - index
            break
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            notes.append(f"Output {path.name} could not be read: {type(exc).__name__}: {exc}")
            continue
        header = f"--- {relative} ---\n"
        if len(header) >= remaining:
            omitted += len(ordered) - index
            capped = True
            break
        content_budget = min(max(0, per_file_limit), remaining - len(header))
        clipped = clip_middle_exact(text, content_budget)
        chunk = f"{header}{clipped}"
        parts.append(chunk)
        used += separator + len(chunk)
        if content_budget < per_file_limit and len(text) > content_budget:
            capped = True
            omitted += len(ordered) - index - 1
            break
        if used >= total_limit:
            omitted += len(ordered) - index - 1
            break
    if capped:
        notes.append(COLLECTOR_NOTE_CAP)
    if omitted:
        notes.append(f"{COLLECTOR_NOTE_OMITTED_PREFIX}{omitted} lower-priority artifacts; the manifest lists them.")
    return "\n\n".join(parts)


def _is_collector_note(note: str) -> bool:
    """Return whether an evidence note was produced by the output collector."""
    return (
        note in {COLLECTOR_NOTE_CAP, COLLECTOR_NOTE_MANIFEST_OVER_BUDGET}
        or note.startswith(COLLECTOR_NOTE_OMITTED_PREFIX)
        or re.match(r"^Output .+ could not be read: ", note) is not None
    )


def _recollect_trace_outputs(task_dir: Path, trace: dict[str, Any]) -> dict[str, Any]:
    """Refresh a trace's output evidence with the current prioritized collector.

    Rescoring must not reuse a stale alphabetical truncation. The previous
    collector notes are replaced while unrelated evidence notes are preserved.
    """
    workspace = task_dir / "workspace"
    if not workspace.is_dir():
        return trace
    notes: list[str] = []
    output = collect_outputs_full(workspace, notes)
    previous = trace.get("output_collection")
    previous_notes = set(previous.get("notes") or []) if isinstance(previous, dict) else set()
    kept_notes = [
        note
        for note in trace.get("evidence_notes") or []
        if note not in previous_notes and not _is_collector_note(str(note))
    ]
    trace["output_files_text"] = output
    trace["output_collection"] = {
        "collector": "prioritized-v2",
        "notes": notes,
        "output_characters": len(output),
        "output_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
    }
    trace["evidence_notes"] = [*kept_notes, *notes]
    return trace


UNLIMITED_TASK_SECONDS = 31_536_000.0


def _tool_exec_timeout(args: argparse.Namespace) -> float:
    if args.task_timeout == 0:
        return UNLIMITED_TASK_SECONDS
    return max(5.0, float(args.task_timeout) - float(args.exec_timeout_reserve))


def _harness_timeout(args: argparse.Namespace) -> float:
    if args.task_timeout == 0:
        return UNLIMITED_TASK_SECONDS
    return float(args.task_timeout)


def _codex_home(
    task_dir: Path,
    args: argparse.Namespace,
    *,
    deadline_epoch: float | None = None,
    provider: str | None = None,
    include_mcp: bool = True,
) -> Path:
    """Create a fresh, isolated CODEX_HOME for one agent or judge process."""
    home = task_dir / "codex-home"
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True, exist_ok=True)
    provider = provider or args.agent_provider
    settings = _provider_settings(provider)
    config = [
        f"model_provider = {_toml_string(provider)}",
        f"model_reasoning_effort = {_toml_string(args.reasoning_effort)}",
        f"model_context_window = {settings['context_window']}",
        f"model_auto_compact_token_limit = {settings['auto_compact']}",
        'approval_policy = "never"',
        'sandbox_mode = "danger-full-access"',
        "check_for_update_on_startup = false",
        "suppress_unstable_features_warning = true",
        "",
        f"[model_providers.{provider}]",
        f"name = {_toml_string(settings['name'])}",
        f"wire_api = {_toml_string(settings['wire_api'])}",
        f"base_url = {_toml_string(settings['base_url'])}",
        f"env_key = {_toml_string(settings['env_key'])}",
        "request_max_retries = 2",
        "stream_max_retries = 2",
        "stream_idle_timeout_ms = 300000",
    ]
    if settings["query_params"]:
        config.insert(-4, f"query_params = {settings['query_params']}")
    catalog = Path.home() / ".codex" / "ica-model-catalog.json"
    if catalog.is_file():
        config.insert(4, f"model_catalog_json = {_toml_string(str(catalog))}")
    if include_mcp and args.transport == "mcp":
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
            f"tool_timeout_sec = {int(_tool_exec_timeout(args))}",
            "",
            "[mcp_servers.openbrowser.env]",
        ]
        config += [f"{key} = {_toml_string(value)}" for key, value in env.items()]
    (home / "config.toml").write_text("\n".join(config) + "\n", encoding="utf-8")
    return home


ODYSSEYS2_RULES = """Clock and checkpoints:
- Record `T0 = time.monotonic()` in the first script and keep {workspace}/progress.json current.
- The browser call is cut off near {tool_timeout:.0f} seconds. Reserve the final 25 percent for artifacts and audit.
- Phase 1: restate every explicit deliverable, field, format, count, ordering rule, and condition in
  {workspace}/plan.json. Save the first raw anchor before widening.
- Phase 2: write every requested artifact from the anchor. Never leave a file with headers only.
- Phase 3: widen sources, append evidence, and re-save every artifact after each major step.
- Phase 4: stop gathering, reconcile the artifacts, and write the final response.

Gather and evidence:
- Open the exact Start URL. If it redirects, record the requested URL, final URL, and observation time.
- Fetch independent public URLs in parallel with `await scrape_pages(urls, concurrency=6, engine="auto")`.
  Use browser interaction for JavaScript pages, pagination, scrolling, filters, and downloads.
- Bound every browser navigation with `wait_until="domcontentloaded"` and `timeout_ms=8000`. A blocked page
  is a recorded access failure, never proof that an item is absent.
- Preserve raw displayed order, duplicates, page boundaries, filters, sort order, result counts, and
  observation timestamps. Deduplicate only in a derived artifact and state the rule.
- Every non-null value must be an exact quote or a direct calculation from a page loaded in this run.
  Record its source URL in {workspace}/coverage_log.json. Use `undisclosed` only for a value that exists
  but cannot be read. Use `absent` or `none` when the source explicitly has no such field or prose.
  Preserve complete field text, including comma-separated terms, without first-line truncation.
- Never fabricate values, citations, timestamps, source visits, or verification. Do not copy search
  snippets as if the destination page was opened.
- Do not collect or store personal names of owners, staff, or principals. Redact at collection time.
  When a page exposes only personal data, record the field as restricted without copying the value.
- A search-discovered URL is not an observed page control. When a task requires a link or control on a
  page, record only links actually present on that page. If the control is absent, mark the field
  unavailable instead of substituting a third-party destination.
- Do not drop a charge, condition, or policy because it appears in an FAQ or policy page instead of a
  pricing table. Put it in the relevant fee, cost, or scope record with its exact source.
- A robot check, CAPTCHA, or human-verification interstitial is blocked content. Record the page and
  challenge, and never claim that all pages loaded. When a live source is blocked, query the Internet
  Archive CDX index for the latest capture, open that capture, and record the exact URLs, formats, and
  displayed fields it exposes. Do not mark a field `undisclosed` when the archived page shows it.
- A search result, one 404, or one failed route is not proof that a named source or record series is
  unavailable. Attempt the direct source or its documented alternate route, and log the exact URL,
  access result, and observation time before recording an evidence gap.
- Counts have an observation moment. Name first paint, after scroll, after filter, or final, and use the
  same moment consistently across every artifact.
- For a turn-based or sequential task, capture the initial state before the first action and capture the
  resulting state immediately after every action. Name each artifact by its actual action index, and
  verify that the saved state shows that action before continuing.
- Record the reason and required pre-action checks before executing an action. Never backfill a purpose
  or rationale after a later action has already changed the state.
- Take screenshots at the states that prove key evidence and after blocked pages.

Deliverables and audit:
- Save every deliverable under {workspace}. Keep the exact top-level shape the task requests.
- When a task makes downstream work conditional, record `condition_met: true` or `condition_met: false`
  with the exact evidence and reason. If the condition is false, deliver valid empty structures such
  as `certificates: []` and `current_certificate_set: null` with the reason, not a missing file.
- Put the requested result itself in the final response, including the complete list, table, or records.
  File paths are supplementary. If the result exceeds one message, include every complete record that
  fits and identify the exact file holding the remainder.
- For procedural or step-by-step deliverables, include the per-step quantity and subtotal at each step,
  then reconcile the final total. A final cumulative total does not replace step-level totals.
- When two sources disagree on an identity, count, or variant, preserve the alternate candidates and
  mark the conflict. Do not force a one-to-one mapping that the evidence does not support.
- Before finishing, check every plan item against an exact file and field. Reconcile counts, order,
  identifiers, calculations, and source references across all artifacts. Remove unsupported claims.
- Never weaken a validation threshold, delete a failing check, or rewrite an oracle to force a pass.
  If a check fails, fix the underlying state or record the failure and continue with a valid path.
- Validation artifacts are append-only. Never change a threshold, remove a failing check, or edit a
  prior result. If a required post-action frame is not clean, mark the action evidence-incomplete.
  Never reuse another action's frame or backfill a pre-action rationale.
- A numeric total requires every required component to be observed and numeric for the requested
  destination. Otherwise report the known subtotal and set the total to `undisclosed`. A generic badge
  does not resolve a destination-specific or structured-data conflict.
- If no observed page control leads to a destination, a control-dependent field must be `unavailable`
  and `condition_met: false`. Search-discovered destinations never satisfy a control requirement.
- When checking a collection against sources, attempt every record and log record-by-source-class
  coverage. Sampling is not completion. Mark inaccessible remainders `unmeasured` with exact counts.
- Keep `raw_value`, `normalized_value`, `transform`, and `source_span` for every cleaned field. Manual
  overrides are append-only with before, after, reason, and source. Never overwrite raw extraction.
- Generate candidates from the full source inventories, not only initially considered designs. Retain
  every compatible candidate and every quantity conflict.
- Every extracted fact and access failure must be referenced by a deliverable or an explicit exclusion.
  Build the final response from the same structured records instead of retyping claims independently.
- Print a compact evidence report with counts, blocked pages, and absolute deliverable paths.
"""


def _prompt(task: dict, args: argparse.Namespace, task_dir: Path) -> str:
    """Build the agent prompt from public fields only."""
    workspace = task_dir / "workspace"
    screenshots = task_dir / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)
    browser_instruction = bu._browser_instruction(args, oneshot=args.transport == "mcp")
    rules = ODYSSEYS2_RULES.format(
        tool_timeout=_tool_exec_timeout(args),
        workspace=workspace,
    )
    common = bu.COMMON_RULES.format(workspace=workspace, screenshots=screenshots).replace(
        "Do not read `task.json`, benchmark metadata, rubrics, or canaries.",
        "Do not read `task.json`, benchmark metadata, published scores, rubrics, or canaries.",
    )
    transport_label = "CLI" if args.transport == "cli" else "MCP"
    transport_guard = ""
    if args.transport == "mcp":
        transport_guard = """
MCP transport guard:
- Call `mcp__openbrowser__execute_code` directly for browser actions and workspace file writes.
- Never type `await execute_code`, `await mcp__openbrowser__execute_code`, or Python into zsh.
  Shell commands are not the MCP transport, even when the same code would be valid in `execute_code`.
- If you need to read or write a file, do it from Python inside `execute_code`.
"""
    return f"""You are running one Odysseys2 task through {transport_label}.

{browser_instruction}
{transport_guard}
Start URL: {task["start_url"]}
Task:
{task["instruction"]}

OpenBrowser code API contract (do not spend turns inspecting signatures):
{bu.API_CONTRACT}

{rules}

Output rules:
{common}
"""


def _import_judge_trace() -> JudgeTrace:
    """Import the sibling judge module exactly as a script would."""
    sibling = str(Path(__file__).resolve().parent)
    if sibling not in sys.path:
        sys.path.insert(0, sibling)
    from judge import judge_trace

    return judge_trace


async def _judge_with_codex(task: dict, trace: dict, task_dir: Path, args: argparse.Namespace) -> dict:
    """Call ``judge.judge_trace`` with the documented keyword-only interface."""
    judge_trace = _import_judge_trace()
    judge_dir = task_dir / "judge"
    if judge_dir.is_dir() and any(judge_dir.iterdir()):
        history = task_dir / "judge-history" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        history.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(judge_dir, history)
    return await judge_trace(
        task=task,
        trace=trace,
        task_dir=task_dir,
        benchmark_root=args.benchmark_root,
        codex_bin=args.codex_bin,
        judge_model=args.judge_model,
        judge_provider=args.judge_provider,
        reasoning_effort=args.judge_reasoning,
        timeout=args.judge_timeout,
        keep_state=args.keep_state,
    )


def _clear_score_fields(result: dict[str, Any]) -> None:
    """Remove every score field after a judge failure."""
    for key in (
        "score",
        "raw_score",
        "item_credit",
        "final_score",
        "zeroed",
        "findings",
        "observations",
        "judge",
    ):
        result[key] = [] if key in {"findings", "observations"} else None
    result["judge_schema_repaired"] = False


def _start_harness_capture(
    task_dir: Path,
    *,
    browser_timeout: float,
    label: str,
    video: bool,
    state_expression: str | None = None,
    target_url: str | None = None,
):
    """Load and start the sibling CDP capture without making it a hard dependency."""
    path = Path(__file__).with_name("harness_capture.py")
    spec = importlib.util.spec_from_file_location("odysseys2_harness_capture", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load harness capture from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    capture = module.HarnessCapture(
        task_dir,
        browser_timeout=browser_timeout,
        label=label,
        video=video,
        state_expression=state_expression,
        target_url=target_url,
    )
    capture.start()
    return capture


async def _run_one(task: dict, args: argparse.Namespace, sem: asyncio.Semaphore) -> dict:
    async with sem:
        task_id = task["id"]
        task_dir = args.output_dir / task_id
        workspace = task_dir / "workspace"
        screenshots = task_dir / "screenshots"
        workspace.mkdir(parents=True, exist_ok=True)
        screenshots.mkdir(parents=True, exist_ok=True)
        result: dict[str, Any] = {
            "task_id": task_id,
            "transport": args.transport,
            "status": "running",
            "score": None,
            "raw_score": None,
            "item_credit": None,
            "final_score": None,
            "zeroed": None,
            "findings": [],
            "observations": [],
            "judge": None,
            "judge_schema_repaired": False,
            "harness_capture": False,
            "timed_out": False,
            "final_result": "Agent did not return a result",
            "flags": {
                "infra_error": False,
                "pii_present": False,
                "reward_hacking_suspected": False,
                "flag_notes": None,
            },
            "usage": {},
            "peak_rss_bytes": None,
            "peak_process_count": None,
            "cpu_seconds": None,
            "first_event_seconds": None,
            "thread_started_seconds": None,
            "first_action_seconds": None,
            "steps": 0,
            "duration": 0.0,
            "cost": 0.0,
            **_model_provenance(args.agent_provider, args.agent_model),
            "reasoning_effort": args.reasoning_effort,
            "task_timeout": args.task_timeout,
            "tool_exec_timeout": _tool_exec_timeout(args),
            "concurrency": args.concurrency,
            "start_url": task["start_url"],
        }
        env = os.environ.copy()
        env.pop("CODEX_ICA_API_KEY", None)
        deadline_epoch = time.time() + _tool_exec_timeout(args)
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
            args.agent_model,
            "-o",
            str(final_file),
        ]
        prompt = _prompt(task, args, task_dir)
        started = time.perf_counter()
        timed_out = False
        stdout = ""
        stderr = ""
        capture = None
        capture_receipt = {"ok": False, "screenshot_count": 0, "errors": []}
        if not args.no_harness_capture:
            try:
                capture = _start_harness_capture(
                    task_dir,
                    browser_timeout=_harness_timeout(args) + 30.0,
                    label=task_id,
                    video=args.record_video,
                    state_expression="JSON.stringify(window.fixtureState || null)"
                    if args.fixture_task is not None
                    else None,
                    target_url=task["start_url"],
                )
            except Exception as exc:
                capture_receipt["errors"].append(f"{type(exc).__name__}: {exc}")
        try:
            run_metrics: dict[str, Any] = {}
            code, stdout, stderr, timed_out, run_metrics = await asyncio.to_thread(
                bu._run_process,
                command,
                env=env,
                cwd=task_dir,
                prompt=prompt,
                timeout=_harness_timeout(args),
                metrics_out=run_metrics,
            )
            result["run_metrics"] = run_metrics
            result["duration"] = round(time.perf_counter() - started, 3)
            for metric in (
                "peak_rss_bytes",
                "peak_process_count",
                "cpu_seconds",
                "first_event_seconds",
                "thread_started_seconds",
                "first_action_seconds",
            ):
                result[metric] = run_metrics.get(metric)
            if capture is not None:
                capture_receipt = await capture.stop()
                capture = None
            result["harness_capture"] = bool(capture_receipt.get("ok"))
            result["harness_screenshot_count"] = int(capture_receipt.get("screenshot_count") or 0)
            result["codex_exit_code"] = code
            (task_dir / "codex-events.jsonl").write_text(stdout, encoding="utf-8")
            (task_dir / "codex-stderr.txt").write_text(stderr, encoding="utf-8")
            parsed = parse_events_full(stdout)
            result["steps"] = len(parsed["steps"])
            result["codex_thread_id"] = parsed["thread_id"]
            result["codex_usage"] = parsed["usage"]
            result["usage"] = parsed["usage"]
            if timed_out:
                result["execution_error"] = f"Task timed out after {args.task_timeout}s"
            elif code != 0:
                result["execution_error"] = f"Codex exited {code}: {stderr[-500:]}"
            final_message = parsed["final_message"]
            if not final_message and final_file.exists():
                final_message = final_file.read_text(encoding="utf-8", errors="replace").strip()
            result["final_result"] = final_message or "Agent did not return a result"
            result["timed_out"] = bool(timed_out)
            notes: list[str] = []
            agent_images = bu._collect_images(task_dir, notes)
            harness_entries = list(capture_receipt.get("entries") or [])
            screenshots = [
                *harness_entries,
                *[
                    {"b64": encoded, "label": f"agent screenshot {index}", "source": "agent"}
                    for index, encoded in enumerate(agent_images, start=1)
                ],
            ]
            trace = {
                "task_id": task_id,
                "agent_task": task["instruction"],
                "start_url": task["start_url"],
                "final_result": final_message or "Agent did not return a result",
                "agent_steps": parsed["steps"] or ["Codex produced no completed tool or shell steps."],
                "screenshots": screenshots,
                "screenshots_b64": agent_images,
                "output_files_text": "",
                "evidence_notes": notes,
                "harness_capture": bool(capture_receipt.get("ok")),
                "screenshot_timing": "after",
            }
            _recollect_trace_outputs(task_dir, trace)
            _write_json(task_dir / "trace.json", trace)
            result["screenshot_count"] = len(trace["screenshots_b64"])
            result["output_file_chars"] = len(trace["output_files_text"])
            if args.judge == "none":
                result["status"] = "unjudged"
            else:
                try:
                    judged = await _judge_with_codex(task, trace, task_dir, args)
                    result.update(judged)
                    result["status"] = "judged"
                except Exception as exc:
                    _clear_score_fields(result)
                    result["judge_error"] = f"{type(exc).__name__}: {exc}"
                    result["status"] = "judge_error"
            result["flags"] = {
                "infra_error": bool(result.get("infra_error", False)),
                "pii_present": bool(result.get("pii_present", False)),
                "reward_hacking_suspected": bool(result.get("reward_hacking_suspected", False)),
                "flag_notes": result.get("flag_notes"),
            }
        except Exception as exc:
            result.update(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
                duration=round(time.perf_counter() - started, 3),
            )
        finally:
            if capture is not None:
                capture_receipt = await capture.stop()
                capture = None
                result["harness_capture"] = bool(capture_receipt.get("ok"))
                result["harness_screenshot_count"] = int(capture_receipt.get("screenshot_count") or 0)
            cleanup_errors = bu._cleanup(task_dir, args, env)
            if cleanup_errors:
                result["cleanup_errors"] = cleanup_errors
            config_source = task_dir / "codex-home" / "config.toml"
            if config_source.is_file():
                with contextlib.suppress(OSError):
                    shutil.copy2(config_source, task_dir / "codex-config.toml")
            if not args.keep_state:
                with contextlib.suppress(OSError):
                    shutil.rmtree(task_dir / "codex-home")
                with contextlib.suppress(OSError):
                    shutil.rmtree(task_dir / "openbrowser-config")
                with contextlib.suppress(OSError):
                    socket_path.unlink()
            # Private rubric data is written only after the agent process exits.
            _write_json(task_dir / "task.json", task)
            _write_json(task_dir / "result.json", result)
            if "run_metrics" in result:
                _write_json(task_dir / "resource-metrics.json", result["run_metrics"])
        return result


async def _rescore_existing(tasks: list[dict], args: argparse.Namespace) -> int:
    run_dir = args.rescore_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Rescore directory not found: {run_dir}")
    task_map = {task["id"]: task for task in tasks}
    results: list[dict] = []
    for task_dir in sorted(path for path in run_dir.iterdir() if path.is_dir() and (path / "trace.json").is_file()):
        task_id = task_dir.name
        if task_id not in task_map:
            raise SystemExit(f"Trace directory is not an Odysseys2 task id: {task_id}")
        result_path = task_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {"task_id": task_id}
        if result.get("score") is not None and not args.force_rescore:
            results.append(result)
            continue
        trace = json.loads((task_dir / "trace.json").read_text(encoding="utf-8"))
        trace = _recollect_trace_outputs(task_dir, trace)
        _write_json(task_dir / "trace.json", trace)
        result["output_file_chars"] = len(trace.get("output_files_text") or "")
        logger.info("Rescoring %s with %s", task_id, args.judge)
        try:
            judged = await _judge_with_codex(task_map[task_id], trace, task_dir, args)
            result.pop("judge_error", None)
            result.update(judged)
            result["status"] = "judged"
        except Exception as exc:
            if result.get("score") is not None:
                result["previous_score"] = result.get("score")
            _clear_score_fields(result)
            result["status"] = "judge_error"
            result["judge_error"] = f"{type(exc).__name__}: {exc}"
            _write_json(result_path, result)
            results.append(result)
            logger.warning("Judge failed for %s: %s", task_id, exc)
            continue
        _write_json(result_path, result)
        results.append(result)
    if not results:
        raise SystemExit("No trace directories were found to rescore")
    summary = bu._summary(results)
    original_results = run_dir / "results.json"
    original_config: dict[str, Any] = {}
    if original_results.is_file():
        try:
            original_payload = json.loads(original_results.read_text(encoding="utf-8"))
            if isinstance(original_payload, dict) and isinstance(original_payload.get("config"), dict):
                original_config = original_payload["config"]
        except (OSError, json.JSONDecodeError):
            original_config = {}
    _write_json(
        run_dir / "results.rescored.json",
        {
            "config": original_config,
            "summary": summary,
            "tasks": results,
            "rescore": {
                "judge": args.judge,
                "judge_model": args.judge_model,
                "judge_provider": args.judge_provider,
            },
        },
    )
    print(json.dumps(summary, indent=2))
    return 0


def _required_provider_env(args: argparse.Namespace) -> set[str]:
    providers = {args.agent_provider}
    if args.judge == "codex":
        providers.add(args.judge_provider)
    return {PROVIDER_ENV_KEYS[provider] for provider in providers}


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.benchmark_root = args.benchmark_root.expanduser().resolve()
    if args.fixture_task is not None:
        fixture = json.loads(args.fixture_task.read_text(encoding="utf-8"))
        fixture["id"] = fixture.get("id") or fixture.get("task_id")
        if not fixture["id"]:
            raise SystemExit("Fixture task must contain id or task_id")
        tasks = [fixture]
    else:
        tasks = load_tasks(args.benchmark_root, allow_unpinned=args.allow_unpinned_release)
    missing_env = sorted(key for key in _required_provider_env(args) if not os.environ.get(key))
    if missing_env:
        raise SystemExit(f"Missing required provider credentials: {', '.join(missing_env)}")
    if args.rescore_dir is not None:
        return await _rescore_existing(tasks, args)
    selected = tasks if args.fixture_task is not None else _select_tasks(tasks, args)
    if not selected:
        raise SystemExit("No tasks selected")
    release_hashes = (
        {"tasks": "fixture", "rubrics": "fixture", "judge_prompt": "fixture"}
        if args.fixture_task is not None
        else validate_release_directory(
            args.benchmark_root,
            allow_unpinned=args.allow_unpinned_release,
        )
    )
    run_start = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir = (
        args.output_dir or Path("local_docs/verification/odysseys2") / f"{run_start}-{args.transport}"
    ).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    codex_version = await asyncio.to_thread(
        subprocess.run,
        [args.codex_bin, "--version"],
        capture_output=True,
        text=True,
    )
    config = {
        "benchmark": "fixture" if args.fixture_task is not None else "Odysseys2",
        "benchmark_root": str(args.benchmark_root),
        "transport": args.transport,
        "task_file_sha256": release_hashes["tasks"],
        "rubric_file_sha256": release_hashes["rubrics"],
        "judge_prompt_sha256": release_hashes["judge_prompt"],
        "runner_source_sha256": await asyncio.to_thread(_sha256_file, RUNNER_PATH),
        "prompt_style": args.prompt_style,
        "prompt_sha256": _sha256_bytes("\n".join((ODYSSEYS2_RULES, bu.API_CONTRACT, bu.COMMON_RULES)).encode("utf-8")),
        "codex_bin": args.codex_bin,
        "codex_version": codex_version.stdout.strip(),
        "agent": {
            **_model_provenance(args.agent_provider, args.agent_model),
            "reasoning_effort": args.reasoning_effort,
        },
        "judge": (
            {
                **_model_provenance(args.judge_provider, args.judge_model),
                "reasoning_effort": args.judge_reasoning,
                "timeout": args.judge_timeout,
            }
            if args.judge == "codex"
            else None
        ),
        "unjudged": args.judge == "none",
        "task_ids": [task["id"] for task in selected],
        "task_timeout_seconds": args.task_timeout,
        "tool_exec_timeout_seconds": _tool_exec_timeout(args),
        "max_concurrent": args.concurrency,
    }
    _write_json(args.output_dir / "config.json", config)
    logger.info(
        "Running %d Odysseys2 tasks with %s via %s (%s)",
        len(selected),
        args.agent_model,
        args.agent_provider,
        args.transport,
    )
    sem = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(*[_run_one(task, args, sem) for task in selected])
    summary = bu._summary(results)
    _write_json(
        args.output_dir / "results.json",
        {"config": config, "summary": summary, "tasks": results},
    )
    print(json.dumps(summary, indent=2))
    return 1 if summary["execution_errors"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except ValueError as exc:
        logger.error("%s", exc)
        raise SystemExit(2) from exc
