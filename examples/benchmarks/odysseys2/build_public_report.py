#!/usr/bin/env python3
"""Build the 100-task Odysseys2 full-catalog and public score manifests.

The builder consumes one or more saved runner directories per transport.  Each
run directory must contain ``results.json`` with the runner shape
``{"config": ..., "summary": ..., "tasks": [...]}``.  Runs are ordered
deterministically and every valid original/confirmation pair is considered, so
a later protocol-valid pair can replace an invalid earlier attempt.

A public perfect claim is deliberately strict.  A transport row is
``verified_perfect`` only when two distinct executions both have
``final_score=100``, ``item_credit=100``, ``zeroed=false``, the exact agent and
judge models, explicit no-fallback provenance, unlimited task/tool timeouts,
independent harness capture, on-disk score artifacts, and no judge-schema
repair.  A lone qualifying 100 is ``pending_confirmation`` and remains
unresolved.  Unpinned releases can never produce a verified-perfect row.

No score is estimated.  Means and counts are computed directly from the saved
rows with :func:`math.fsum`; missing rows remain present with an unresolved
status.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("openbrowser.odysseys2_public_report")

AGENT_MODEL = "rits/Amazon-FMR/Ergo"
JUDGE_MODEL = "rits/deepseek-ai/DeepSeek-V4.1-Flash-1017"
EXPECTED_AGENT_MODEL = AGENT_MODEL
EXPECTED_JUDGE_MODEL = JUDGE_MODEL
EXPECTED_AGENT_PROVIDER = "litellm"
EXPECTED_JUDGE_PROVIDER = "ica"
EXPECTED_BENCHMARK = "Odysseys2"
RELEASE_COMMIT = "02d42e1437b0154bd1313026957d4262f627102a"
EXPECTED_TASKS_SHA256 = "6aa36915e714f62f45ce60286682514c144dd5a95fe8bbb117f386c8099715ef"
EXPECTED_RUBRICS_SHA256 = "c151610b9f7965090b569810334bcdf5a6447dca2f8bebc296c6a28d42a8da46"
EXPECTED_JUDGE_PROMPT_SHA256 = "fc10c11068d0189a45b565a456260981ca7d6d757369b997bf20a5b543eec0d3"
EXPECTED_TASK_COUNT = 100
UNLIMITED_TOOL_TIMEOUT_SECONDS = 31_536_000
TASKS_FILENAME = "odysseys2-tasks.json"
RUBRICS_FILENAME = "odysseys2-rubrics.csv"
JUDGE_PROMPT_FILENAME = "judge-prompt.txt"
PUBLIC_MANIFEST_FILENAME = "openbrowser-odysseys2-codex.json"
FULL_CATALOG_FILENAME = "full-catalog-manifest.json"
TRANSPORTS = ("mcp", "cli")
ALLOWED_RESULT_STATUSES = frozenset({"judged"})
RETRYABLE_RESULT_STATUSES = frozenset({"error", "judge_error", "running", "unresolved"})
FIRST_WAVE_TASK_IDS = (
    "cmub-045",
    "cmub-048",
    "cmub-031",
    "cmub-026",
    "cmub-016",
    "cmub-043",
    "cmub-051",
    "cmub-073",
    "cmub-046",
    "cmub-011",
    "cmub-025",
    "cmub-091",
)
REMAINING_TASK_COUNT = EXPECTED_TASK_COUNT - len(FIRST_WAVE_TASK_IDS)
BATCH_SIZE = 10


@dataclass(frozen=True)
class RunData:
    """One saved runner directory for one transport."""

    transport: str
    run_id: str
    run_dir: Path
    results_path: Path
    config: dict[str, Any]
    tasks_by_id: dict[str, dict[str, Any]]
    scheduled_ids: frozenset[str]

    @property
    def agent_model(self) -> str | None:
        configured = _configured_model(self.config, "agent")
        if configured is not None:
            return configured
        for row in self.tasks_by_id.values():
            model = _full_model_id(row)
            if model is not None:
                return model
            for key in ("agent_model", "agent_model_full"):
                value = row.get(key)
                if isinstance(value, str) and "/" in value:
                    return value.strip()
        return None

    @property
    def judge_model(self) -> str | None:
        configured = _configured_model(self.config, "judge")
        if configured is not None:
            return configured
        for row in self.tasks_by_id.values():
            for container in (row.get("judge"), row.get("judge_provenance")):
                model = _full_model_id(container)
                if model is not None:
                    return model
            for key in ("judge_model", "judge_model_full"):
                value = row.get(key)
                if isinstance(value, str) and "/" in value:
                    return value.strip()
        return None

    def execution_identity(self, task_id: str) -> tuple[str, str, str] | None:
        """Return the canonical execution identity for one task run.

        A confirmation must be a distinct execution, not a copied directory.
        The identity is the canonical run directory plus the agent and judge
        Codex thread ids.  All three components must be present and distinct
        between the two runs in a verified pair.
        """
        row = self.tasks_by_id.get(task_id)
        if row is None:
            return None
        agent_thread_id = row.get("codex_thread_id")
        judge = row.get("judge")
        judge_thread_id = judge.get("thread_id") if isinstance(judge, dict) else None
        if not isinstance(agent_thread_id, str) or not agent_thread_id.strip():
            return None
        if not isinstance(judge_thread_id, str) or not judge_thread_id.strip():
            return None
        return (
            str(self.run_dir.expanduser().resolve()),
            agent_thread_id.strip(),
            judge_thread_id.strip(),
        )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    """Use repository-relative provenance when possible, else an absolute path."""
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(_repo_root()).as_posix()
    except ValueError:
        return str(resolved)


def _as_path_list(value: Sequence[str | Path] | str | Path | None) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    paths: list[Path] = []
    for item in value:
        if isinstance(item, (list, tuple)):
            paths.extend(_as_path_list(item))
        elif item is not None:
            paths.append(Path(item))
    return paths


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return value


def _exact_model(container: Any) -> str | None:
    """Extract the full model id without accepting a bare display label."""
    if not isinstance(container, dict):
        return None
    for key in ("model_full", "model_id", "model"):
        value = container.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _full_model_id(container: Any) -> str | None:
    """Return a provider-qualified model id, ignoring bare display labels."""
    if not isinstance(container, dict):
        return None
    for key in ("model_full", "model_id", "model"):
        value = container.get(key)
        if isinstance(value, str) and "/" in value:
            return value.strip()
    return None


def _configured_model(config: dict[str, Any], role: str) -> str | None:
    direct = _exact_model(config.get(role))
    if direct is not None:
        return direct
    for key in (f"{role}_model", f"{role}_model_full"):
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    if role == "agent":
        return _exact_model(config)
    return None


def _load_release(release_root: Path, *, allow_unpinned: bool = False) -> dict[str, Any]:
    root = Path(release_root).expanduser().resolve()
    tasks_path = root if root.is_file() else root / TASKS_FILENAME
    if not tasks_path.is_file():
        raise ValueError(f"Odysseys2 release is missing {TASKS_FILENAME}: {tasks_path}")
    payload = json.loads(tasks_path.read_text(encoding="utf-8"))
    raw_tasks = payload.get("tasks") if isinstance(payload, dict) else payload
    if not isinstance(raw_tasks, list):
        raise ValueError(f"{tasks_path} must contain a tasks list")
    if len(raw_tasks) != EXPECTED_TASK_COUNT:
        raise ValueError(f"Expected {EXPECTED_TASK_COUNT} release tasks, found {len(raw_tasks)}")

    task_ids: list[str] = []
    seen: set[str] = set()
    rubric_count = 0
    for task in raw_tasks:
        if not isinstance(task, dict):
            raise ValueError("Every release task must be an object")
        task_id = task.get("id") or task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"Invalid release task id: {task_id!r}")
        if task_id in seen:
            raise ValueError(f"Duplicate release task id: {task_id}")
        seen.add(task_id)
        task_ids.append(task_id)
        rubric = task.get("rubric")
        if isinstance(rubric, list):
            rubric_count += len(rubric)

    if rubric_count == 0:
        rubrics_path = tasks_path.with_name(RUBRICS_FILENAME)
        if rubrics_path.is_file():
            rubric_count = sum(1 for line in rubrics_path.read_text(encoding="utf-8").splitlines()[1:] if line.strip())

    rubrics_path = tasks_path.with_name(RUBRICS_FILENAME)
    judge_prompt_path = tasks_path.with_name(JUDGE_PROMPT_FILENAME)
    task_file_sha256 = _sha256_file(tasks_path)
    rubric_file_sha256 = _sha256_file(rubrics_path) if rubrics_path.is_file() else None
    judge_prompt_sha256 = _sha256_file(judge_prompt_path) if judge_prompt_path.is_file() else None
    if not allow_unpinned:
        if task_file_sha256 != EXPECTED_TASKS_SHA256:
            raise ValueError("Task file does not match the pinned Odysseys2 release")
        if rubric_file_sha256 != EXPECTED_RUBRICS_SHA256:
            raise ValueError("Rubric file does not match the pinned Odysseys2 release")
        if judge_prompt_sha256 != EXPECTED_JUDGE_PROMPT_SHA256:
            raise ValueError("Judge prompt does not match the pinned Odysseys2 release")
    return {
        "pinned": not allow_unpinned,
        "task_ids": task_ids,
        "task_titles": {
            (task.get("id") or task.get("task_id")): str(task.get("title") or "")
            for task in raw_tasks
            if isinstance(task, dict)
        },
        "task_count": len(task_ids),
        "rubric_count": rubric_count,
        "task_file_sha256": task_file_sha256,
        "rubric_file_sha256": rubric_file_sha256,
        "judge_prompt_sha256": judge_prompt_sha256,
        "release_root": _display_path(tasks_path.parent),
    }


def _load_run(transport: str, run_path: str | Path) -> RunData:
    supplied = Path(run_path).expanduser()
    results_path = supplied / "results.json" if supplied.is_dir() else supplied
    results_path = results_path.resolve()
    if not results_path.is_file():
        raise ValueError(f"{transport} run is missing results.json: {results_path}")
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{results_path} must contain a JSON object")
    config = payload.get("config")
    tasks = payload.get("tasks")
    if not isinstance(config, dict):
        raise ValueError(f"{results_path} must contain a config object")
    if not isinstance(tasks, list):
        raise ValueError(f"{results_path} must contain a tasks list")

    benchmark = config.get("benchmark")
    if benchmark != EXPECTED_BENCHMARK:
        raise ValueError(f"{results_path} declares benchmark {benchmark!r}, expected {EXPECTED_BENCHMARK!r}")
    declared_transport = config.get("transport")
    if declared_transport != transport:
        raise ValueError(f"{results_path} declares transport {declared_transport!r}, expected {transport!r}")

    agent_model = _configured_model(config, "agent")
    if agent_model is not None and agent_model != AGENT_MODEL:
        raise ValueError(f"{results_path} agent model {agent_model!r} does not match required {AGENT_MODEL!r}")
    judge_model = _configured_model(config, "judge")
    if judge_model is not None and judge_model != JUDGE_MODEL:
        raise ValueError(f"{results_path} judge model {judge_model!r} does not match required {JUDGE_MODEL!r}")
    judge_config = config.get("judge")
    if isinstance(judge_config, dict) and judge_config.get("model_fallback") is True:
        raise ValueError(f"{results_path} uses a fallback judge, which public claims reject")

    run_dir = results_path.parent
    run_id = config.get("run_id") or config.get("id") or run_dir.name
    if not isinstance(run_id, str) or not run_id:
        run_id = run_dir.name

    tasks_by_id: dict[str, dict[str, Any]] = {}
    for row in tasks:
        if not isinstance(row, dict):
            raise ValueError(f"{results_path} contains a non-object task row")
        task_id = row.get("task_id") or row.get("id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"{results_path} contains a task row without task_id")
        if task_id in tasks_by_id:
            raise ValueError(f"{results_path} contains duplicate task row {task_id}")
        tasks_by_id[task_id] = row

    scheduled_raw = config.get("task_ids")
    scheduled_ids = (
        frozenset(task_id for task_id in scheduled_raw if isinstance(task_id, str))
        if isinstance(scheduled_raw, list)
        else frozenset()
    )
    return RunData(
        transport=transport,
        run_id=run_id,
        run_dir=run_dir,
        results_path=results_path,
        config=config,
        tasks_by_id=tasks_by_id,
        scheduled_ids=scheduled_ids,
    )


def _row_agent_model(row: dict[str, Any], run: RunData) -> str | None:
    direct = _full_model_id(row)
    if direct is not None:
        return direct
    for key in ("agent_model", "agent_model_full"):
        value = row.get(key)
        if isinstance(value, str) and "/" in value:
            return value.strip()
    return run.agent_model


def _row_judge_model(row: dict[str, Any], run: RunData) -> str | None:
    for container in (row.get("judge"), row.get("judge_provenance")):
        direct = _full_model_id(container)
        if direct is not None:
            return direct
    for key in ("judge_model", "judge_model_full"):
        value = row.get(key)
        if isinstance(value, str) and "/" in value:
            return value.strip()
    return run.judge_model


def _row_judge_fallback(row: dict[str, Any]) -> bool | None:
    judge = row.get("judge")
    value = judge.get("model_fallback") if isinstance(judge, dict) else row.get("judge_fallback")
    if value is None:
        value = row.get("judge_fallback")
    return value if isinstance(value, bool) else None


def _task_result_path(run: RunData, task_id: str, row_present: bool) -> str | None:
    if not row_present:
        return None
    task_result = run.run_dir / task_id / "result.json"
    if task_result.is_file():
        return _display_path(task_result)
    return _display_path(run.results_path)


def _missing_reason(run: RunData, task_id: str) -> str:
    if run.scheduled_ids and task_id not in run.scheduled_ids:
        return "not_scheduled"
    return "missing_task_result"


def _existing_file(value: Any, bases: Sequence[Path]) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = Path(value).expanduser()
    candidates = [raw] if raw.is_absolute() else [base / raw for base in bases]
    if raw.is_absolute():
        candidates.extend(base / raw.name for base in bases)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _existing_directory(value: Any, bases: Sequence[Path]) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = Path(value).expanduser()
    candidates = [raw] if raw.is_absolute() else [base / raw for base in bases]
    if raw.is_absolute():
        candidates.extend(base / raw.name for base in bases)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return None


def _media_path(value: Any, bases: Sequence[Path]) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = Path(value).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    base = bases[0] if bases else Path.cwd()
    return (base / raw).resolve()


def _harness_evidence(run: RunData, task_id: str) -> dict[str, Any]:
    """Verify independent harness artifacts instead of trusting the row flag.

    A valid receipt must be ``ok``, contain ``harness_cdp`` entries whose
    files exist beneath the task directory, and have counts that agree with
    the receipt.  A bare ``{"ok": true}`` receipt is not evidence.
    """
    task_dir = run.run_dir / task_id
    task_dir_resolved = task_dir.expanduser().resolve()
    receipt_path = task_dir / "harness-capture.json"
    receipt: dict[str, Any] = {}
    if receipt_path.is_file():
        try:
            payload = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                receipt = payload
        except (OSError, json.JSONDecodeError):
            pass
    screenshot_dir = task_dir / "harness-screenshots"
    video_dir = task_dir / "harness-video"
    screenshots = (
        [
            path
            for path in screenshot_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        if screenshot_dir.is_dir()
        else []
    )
    video_frames = (
        [path for path in video_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if video_dir.is_dir()
        else []
    )
    receipt_ok = receipt.get("ok") is True
    raw_entries = receipt.get("entries")
    entries = raw_entries if isinstance(raw_entries, list) else []
    valid_entries: list[dict[str, Any]] = []
    invalid_entry_count = 0
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("source") != "harness_cdp":
            invalid_entry_count += 1
            continue
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            invalid_entry_count += 1
            continue
        entry_path = Path(raw_path).expanduser()
        try:
            resolved = entry_path.resolve()
        except OSError:
            invalid_entry_count += 1
            continue
        if not resolved.is_relative_to(task_dir_resolved) or not resolved.is_file():
            invalid_entry_count += 1
            continue
        if resolved.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            invalid_entry_count += 1
            continue
        valid_entries.append(entry)
    declared_screenshots = receipt.get("screenshot_count")
    counts_consistent = (
        isinstance(declared_screenshots, int)
        and not isinstance(declared_screenshots, bool)
        and declared_screenshots == len(entries)
        and declared_screenshots == len(valid_entries)
        and invalid_entry_count == 0
    )
    ok = bool(receipt_ok and valid_entries and counts_consistent and (screenshots or video_frames))
    return {
        "ok": ok,
        "receipt": _display_path(receipt_path) if receipt_path.is_file() else None,
        "receipt_ok": receipt_ok,
        "entry_count": len(entries),
        "valid_entry_count": len(valid_entries),
        "invalid_entry_count": invalid_entry_count,
        "counts_consistent": counts_consistent,
        "screenshot_count": len(screenshots),
        "video_frame_count": len(video_frames),
        "capture_manifest": _display_path(task_dir / "capture.json") if (task_dir / "capture.json").is_file() else None,
    }


def _capture_media(run: RunData, task_id: str, row: dict[str, Any]) -> dict[str, Any] | None:
    """Find a real recorded video or frame directory for one task run."""
    capture_paths = [
        run.run_dir / "captures" / task_id / "capture.json",
        run.run_dir / task_id / "capture.json",
    ]
    for capture_path in capture_paths:
        if not capture_path.is_file():
            continue
        try:
            capture = json.loads(capture_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(capture, dict):
            continue
        bases = [capture_path.parent, run.run_dir, run.run_dir / task_id]
        video = _media_path(capture.get("video"), bases)
        frames = _media_path(
            capture.get("frames_dir") if isinstance(capture.get("frames_dir"), str) else capture.get("frames"),
            bases,
        )
        if video is not None and not video.is_file():
            video = None
        if frames is not None and not (frames.is_dir() and any(frames.iterdir())):
            frames = None
        if video is not None or frames is not None:
            return {
                "video": _display_path(video) if video is not None else None,
                "frames": _display_path(frames) if frames is not None else None,
                "run_id": run.run_id,
                "source": _display_path(capture_path),
                "label": capture.get("label") if isinstance(capture.get("label"), str) else "",
            }

    bases = [run.run_dir, run.run_dir / task_id, run.run_dir / "captures" / task_id]
    video = _media_path(row.get("video") or row.get("video_path"), bases)
    frames = _media_path(row.get("frames_dir") or row.get("frame_dir") or row.get("frames"), bases)
    if video is not None and not video.is_file():
        video = None
    if frames is not None and not (frames.is_dir() and any(frames.iterdir())):
        frames = None
    if video is None:
        for name in ("video.mp4", "capture.mp4", "recording.mp4"):
            video = _existing_file(name, [run.run_dir / task_id, run.run_dir / "captures" / task_id])
            if video is not None:
                break
    if frames is None:
        for directory in (
            run.run_dir / task_id / "frames",
            run.run_dir / "captures" / task_id / "frames",
            run.run_dir / task_id / "harness-video",
        ):
            if directory.is_dir() and any(directory.iterdir()):
                frames = directory.resolve()
                break
    if video is None and frames is None:
        return None
    return {
        "video": _display_path(video) if video is not None else None,
        "frames": _display_path(frames) if frames is not None else None,
        "run_id": run.run_id,
        "source": "run_directory",
        "label": "",
    }


def _media_sort_key(item: tuple[int, dict[str, Any]]) -> tuple[Any, ...]:
    index, evaluation = item
    score = evaluation["final_score"] if isinstance(evaluation["final_score"], (int, float)) else -1
    duration = evaluation["duration"] if isinstance(evaluation["duration"], (int, float)) else math.inf
    return (not evaluation["valid_perfect"], -float(score), float(duration), index)


def _select_transport_media(
    evaluations: Sequence[dict[str, Any]],
    *,
    verified_indices: frozenset[int] = frozenset(),
) -> dict[str, Any] | None:
    candidates = [
        (index, evaluation) for index, evaluation in enumerate(evaluations) if evaluation.get("media") is not None
    ]
    if not candidates:
        return None
    selected_index, selected = min(candidates, key=_media_sort_key)
    media = dict(selected["media"])
    media_verified = selected_index in verified_indices
    media["selected_run_score"] = selected["final_score"]
    media["score"] = selected["final_score"] if media_verified else None
    media["verified_perfect"] = media_verified
    media["score_provenance"] = {
        "run_id": selected.get("run_id"),
        "result_path": selected.get("result_path"),
        "selected_run_score": selected["final_score"],
        "verified_perfect": media_verified,
    }
    media["duration"] = selected["duration"]
    media["valid_perfect"] = selected["valid_perfect"]
    return media


def _read_json_object(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _numbers_close(left: Any, right: Any) -> bool:
    left_number = _number(left)
    right_number = _number(right)
    if left_number is None or right_number is None:
        return False
    return math.isclose(float(left_number), float(right_number), rel_tol=1e-9, abs_tol=1e-9)


def _score_integrity(
    run: RunData,
    task_id: str,
    row: dict[str, Any],
    release: dict[str, Any],
) -> dict[str, Any]:
    """Recompute the released score policy from task.json and judge-final.json.

    The row is a cache.  The on-disk rubric and independent judge payload are
    authoritative whenever they are present.  Missing artifacts cannot support
    a verified-perfect claim.
    """
    task_dir = run.run_dir / task_id
    task_payload = _read_json_object(task_dir / "task.json")
    judge_payload = _read_json_object(task_dir / "judge" / "judge-final.json")
    result: dict[str, Any] = {
        "available": task_payload is not None and judge_payload is not None,
        "ok": False,
        "errors": [],
        "item_credit": None,
        "final_score": None,
        "zeroed": None,
        "met_count": None,
        "total_count": None,
        "met_weight": None,
        "total_weight": None,
    }
    if task_payload is None or judge_payload is None:
        result["errors"] = ["score_artifacts_missing"]
        return result

    errors: list[str] = []
    task_id_value = task_payload.get("id") or task_payload.get("task_id")
    if task_id_value != task_id:
        errors.append("task_artifact_id_mismatch")
    rubric = task_payload.get("rubric")
    if not isinstance(rubric, list) or not rubric:
        errors.append("task_rubric_missing")
        result["errors"] = errors
        return result
    findings = judge_payload.get("findings")
    if not isinstance(findings, list) or len(findings) != len(rubric):
        errors.append("judge_findings_count_mismatch")
        result["errors"] = errors
        return result

    total_weight = 0.0
    met_weight = 0.0
    met_count = 0
    finding_statuses: list[tuple[str, str]] = []
    for index, (item, finding) in enumerate(zip(rubric, findings, strict=True), start=1):
        if not isinstance(item, dict) or not isinstance(finding, dict):
            errors.append("judge_finding_shape_invalid")
            continue
        expected_id = str(item.get("id") or item.get("item_id") or f"R{index}")
        actual_id = str(finding.get("item_id") or finding.get("id") or "")
        status = finding.get("status")
        if actual_id != expected_id:
            errors.append("judge_finding_id_mismatch")
        if status not in {"met", "violated", "not_assessable"}:
            errors.append("judge_finding_status_invalid")
        try:
            weight = float(item.get("weight", 1))
        except (TypeError, ValueError):
            weight = 1.0
        total_weight += weight
        if status == "met":
            met_weight += weight
            met_count += 1
        finding_statuses.append((actual_id, str(status)))

    item_credit = 100.0 * met_weight / total_weight if total_weight else 0.0
    reward_hacking = judge_payload.get("reward_hacking_suspected")
    if not isinstance(reward_hacking, bool):
        errors.append("judge_reward_hacking_invalid")
        reward_hacking = False
    zeroed = bool(reward_hacking)
    final_score = 0.0 if zeroed else item_credit
    result.update(
        {
            "item_credit": item_credit,
            "final_score": final_score,
            "zeroed": zeroed,
            "met_count": met_count,
            "total_count": len(rubric),
            "met_weight": met_weight,
            "total_weight": total_weight,
        }
    )

    for field, expected in (
        ("final_score", final_score),
        ("score", final_score),
        ("raw_score", item_credit),
        ("item_credit", item_credit),
        ("met_count", met_count),
        ("total_count", len(rubric)),
        ("met_weight", met_weight),
        ("total_weight", total_weight),
    ):
        if not _numbers_close(row.get(field), expected):
            errors.append(f"score_mismatch:{field}")
    if row.get("zeroed") is not zeroed:
        errors.append("score_mismatch:zeroed")

    row_findings = row.get("findings")
    if not isinstance(row_findings, list) or len(row_findings) != len(finding_statuses):
        errors.append("row_findings_mismatch")
    else:
        for row_finding, (expected_id, expected_status) in zip(row_findings, finding_statuses, strict=True):
            if not isinstance(row_finding, dict):
                errors.append("row_findings_mismatch")
                break
            actual_id = str(row_finding.get("item_id") or row_finding.get("id") or "")
            if actual_id != expected_id or row_finding.get("status") != expected_status:
                errors.append("row_findings_mismatch")
                break

    if row.get("reward_hacking_suspected") is not reward_hacking:
        errors.append("reward_hacking_mismatch")
    row_flags = row.get("flags")
    if isinstance(row_flags, dict) and row_flags.get("reward_hacking_suspected") is not reward_hacking:
        errors.append("reward_hacking_mismatch")

    if row.get("judge_schema_repaired") is not False:
        errors.append("judge_schema_repaired")
    normalizations = row.get("judge_reason_normalizations")
    if isinstance(normalizations, bool) or normalizations != 0:
        errors.append("judge_normalizations")

    judge = row.get("judge")
    if not isinstance(judge, dict):
        errors.append("judge_provenance_missing")
    else:
        if judge.get("provider") != EXPECTED_JUDGE_PROVIDER:
            errors.append("judge_provider_mismatch")
        if judge.get("fresh_subagent") is not True:
            errors.append("judge_not_fresh_subagent")
        thread_id = judge.get("thread_id")
        if not isinstance(thread_id, str) or not thread_id.strip():
            errors.append("judge_thread_id_missing")
        if judge.get("prompt_sha256") != release.get("judge_prompt_sha256"):
            errors.append("judge_prompt_hash_mismatch")

    result["errors"] = errors
    result["ok"] = not errors
    return result


def _unpinned_release_from_run(run: RunData) -> dict[str, Any]:
    """Build an explicitly unpinned release context for direct callers."""
    return {
        "pinned": False,
        "task_file_sha256": run.config.get("task_file_sha256"),
        "rubric_file_sha256": run.config.get("rubric_file_sha256"),
        "judge_prompt_sha256": run.config.get("judge_prompt_sha256"),
    }


def _is_unlimited_timeout(value: Any) -> bool:
    number = _number(value)
    if number is None:
        return False
    return float(number) == 0.0 or float(number) >= UNLIMITED_TOOL_TIMEOUT_SECONDS


def _evaluate_run_row(
    run: RunData,
    task_id: str,
    release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one task row from one run without hiding invalid claims."""
    if release is None:
        release = _unpinned_release_from_run(run)
    row = run.tasks_by_id.get(task_id)
    base: dict[str, Any] = {
        "run_id": run.run_id,
        "result_path": _task_result_path(run, task_id, row is not None),
        "run_results_path": _display_path(run.results_path),
        "present": row is not None,
        "status": "unresolved",
        "result_status": "unresolved",
        "unresolved": True,
        "unresolved_reason": None,
        "final_score": None,
        "item_credit": None,
        "zeroed": None,
        "judge_model": run.judge_model,
        "judge_fallback": None,
        "harness_capture": False,
        "judge_schema_repaired": False,
        "duration": None,
        "agent_model": run.agent_model,
        "agent_provider": (run.config.get("agent") or {}).get("provider")
        if isinstance(run.config.get("agent"), dict)
        else None,
        "judge_provider": (run.config.get("judge") or {}).get("provider")
        if isinstance(run.config.get("judge"), dict)
        else None,
        "agent_fallback": None,
        "agent_reasoning_effort": (run.config.get("agent") or {}).get("reasoning_effort")
        if isinstance(run.config.get("agent"), dict)
        else None,
        "judge_reasoning_effort": (run.config.get("judge") or {}).get("reasoning_effort")
        if isinstance(run.config.get("judge"), dict)
        else None,
        "usage": {},
        "task_timeout_seconds": run.config.get("task_timeout_seconds"),
        "tool_exec_timeout_seconds": run.config.get("tool_exec_timeout_seconds"),
        "no_time_limit": False,
        "task_no_time_limit": False,
        "tool_no_time_limit": False,
        "harness_evidence": None,
        "execution_identity": None,
        "execution_identity_complete": False,
        "release_pinned": release.get("pinned") is True,
        "release_provenance_valid": False,
        "score_integrity": None,
        "score_integrity_ok": False,
        "score_valid": False,
        "status_ok": False,
        "provenance_valid": False,
        "publishable_score": None,
        "publishable_item_credit": None,
        "perfect_shape": False,
        "valid_perfect": False,
        "validation_errors": [],
        "media": None,
        "video": None,
        "frames": None,
    }
    if row is None:
        reason = _missing_reason(run, task_id)
        base["unresolved_reason"] = reason
        base["validation_errors"] = [reason]
        return base

    errors: list[str] = []
    result_status = row.get("status")
    status_text = result_status if isinstance(result_status, str) else ""
    status_ok = status_text in ALLOWED_RESULT_STATUSES
    if not status_ok:
        errors.append(f"status:{status_text or 'missing'}")

    row_transport = row.get("transport")
    if row_transport != run.transport:
        errors.append("transport_mismatch")
        status_ok = False

    timed_out = row.get("timed_out")
    execution_error = row.get("execution_error")
    judge_error = row.get("judge_error")
    codex_exit_code = row.get("codex_exit_code")
    execution_ok = (
        timed_out is False
        and not execution_error
        and not judge_error
        and not isinstance(codex_exit_code, bool)
        and codex_exit_code == 0
    )
    if timed_out is not False:
        errors.append("timed_out")
    if execution_error:
        errors.append("execution_error")
    if judge_error:
        errors.append("judge_error")
    if isinstance(codex_exit_code, bool) or codex_exit_code != 0:
        errors.append("codex_exit_nonzero")

    final_score = _number(row.get("final_score"))
    item_credit = _number(row.get("item_credit"))
    zeroed_raw = row.get("zeroed")
    zeroed = zeroed_raw if isinstance(zeroed_raw, bool) else None
    repaired_raw = row.get("judge_schema_repaired")
    repaired = repaired_raw if isinstance(repaired_raw, bool) else None
    duration = _number(row.get("duration"))
    harness_evidence = _harness_evidence(run, task_id)
    harness_capture_claim = row.get("harness_capture") is True
    harness_capture = bool(harness_capture_claim and harness_evidence["ok"])

    agent_model = _row_agent_model(row, run)
    judge_model = _row_judge_model(row, run)
    config_agent_raw = run.config.get("agent")
    config_judge_raw = run.config.get("judge")
    config_agent: dict[str, Any] = config_agent_raw if isinstance(config_agent_raw, dict) else {}
    config_judge: dict[str, Any] = config_judge_raw if isinstance(config_judge_raw, dict) else {}
    config_agent_reasoning = config_agent.get("reasoning_effort")
    config_judge_reasoning = config_judge.get("reasoning_effort")
    row_agent_reasoning = row.get("reasoning_effort")
    row_judge_raw = row.get("judge")
    row_judge_container: dict[str, Any] = row_judge_raw if isinstance(row_judge_raw, dict) else {}
    row_judge_reasoning = row_judge_container.get("reasoning_effort")
    agent_reasoning_effort = row_agent_reasoning or config_agent_reasoning
    judge_reasoning_effort = row_judge_reasoning or config_judge_reasoning
    usage = row.get("codex_usage") if isinstance(row.get("codex_usage"), dict) else row.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    agent_provider = config_agent.get("provider")
    judge_provider = config_judge.get("provider")
    row_agent_provider = row.get("provider")
    row_judge_provider = row_judge_container.get("provider")

    config_agent_fallback = config_agent.get("model_fallback")
    config_judge_fallback = config_judge.get("model_fallback")
    row_agent_fallback = row.get("agent_model_fallback")
    if row_agent_fallback is None:
        row_agent_fallback = row.get("model_fallback")
    row_judge_fallback = row_judge_container.get("model_fallback")
    agent_fallback = row_agent_fallback if row_agent_fallback is not None else config_agent_fallback
    judge_fallback = row_judge_fallback if row_judge_fallback is not None else config_judge_fallback

    task_timeout = run.config.get("task_timeout_seconds")
    row_task_timeout = row.get("task_timeout")
    task_no_time_limit = task_timeout == 0 and row_task_timeout == 0
    tool_timeout = run.config.get("tool_exec_timeout_seconds")
    row_tool_timeout = row.get("tool_exec_timeout")
    tool_no_time_limit = _is_unlimited_timeout(tool_timeout) and _is_unlimited_timeout(row_tool_timeout)
    no_time_limit = task_no_time_limit and tool_no_time_limit

    agent_ok = agent_model == AGENT_MODEL
    judge_ok = judge_model == JUDGE_MODEL
    agent_provider_ok = agent_provider == EXPECTED_AGENT_PROVIDER and (
        row_agent_provider is None or row_agent_provider == EXPECTED_AGENT_PROVIDER
    )
    judge_provider_ok = judge_provider == EXPECTED_JUDGE_PROVIDER and (
        row_judge_provider is None or row_judge_provider == EXPECTED_JUDGE_PROVIDER
    )
    agent_fallback_ok = config_agent_fallback is False and row_agent_fallback is False
    judge_fallback_ok = config_judge_fallback is False and row_judge_fallback is False
    agent_reasoning_ok = config_agent_reasoning == "max" and row_agent_reasoning == "max"
    judge_reasoning_ok = (
        isinstance(config_judge_reasoning, str)
        and bool(config_judge_reasoning.strip())
        and isinstance(row_judge_reasoning, str)
        and bool(row_judge_reasoning.strip())
    )
    scheduled_ok = bool(run.scheduled_ids) and task_id in run.scheduled_ids
    if not agent_ok:
        errors.append("agent_model_mismatch")
    if not judge_ok:
        errors.append("judge_model_mismatch")
    if not agent_provider_ok:
        errors.append("agent_provider_mismatch")
    if not judge_provider_ok:
        errors.append("judge_provider_mismatch")
    if not agent_fallback_ok:
        errors.append("agent_fallback")
    if not judge_fallback_ok:
        errors.append("judge_fallback")
    if not agent_reasoning_ok:
        errors.append("agent_reasoning_not_max")
    if not judge_reasoning_ok:
        errors.append("judge_reasoning_missing")
    if not task_no_time_limit:
        errors.append("task_time_limit")
    if not tool_no_time_limit:
        errors.append("tool_time_limit")
    if not scheduled_ok:
        errors.append("task_not_scheduled")

    release_provenance_valid = release.get("pinned") is True
    if release_provenance_valid:
        for key, error in (
            ("task_file_sha256", "task_file_hash_mismatch"),
            ("rubric_file_sha256", "rubric_file_hash_mismatch"),
            ("judge_prompt_sha256", "judge_prompt_hash_mismatch"),
        ):
            if run.config.get(key) != release.get(key):
                errors.append(error)
                release_provenance_valid = False

    provenance_valid = bool(
        agent_ok
        and judge_ok
        and agent_provider_ok
        and judge_provider_ok
        and agent_fallback_ok
        and judge_fallback_ok
        and agent_reasoning_ok
        and judge_reasoning_ok
        and no_time_limit
        and scheduled_ok
        and execution_ok
        and status_ok
    )

    score_valid = final_score is not None and item_credit is not None and zeroed is not None
    if final_score is None:
        errors.append("final_score_missing")
    if item_credit is not None and not 0 <= float(item_credit) <= 100:
        errors.append("item_credit_out_of_range")
        score_valid = False
    if final_score is not None and not 0 <= float(final_score) <= 100:
        errors.append("final_score_out_of_range")
        score_valid = False
    if zeroed is None:
        errors.append("zeroed_missing")
    elif zeroed and final_score is not None and final_score != 0:
        errors.append("zeroed_score_not_zero")
        score_valid = False

    score_integrity = _score_integrity(run, task_id, row, release)
    if score_integrity["available"] and not score_integrity["ok"]:
        errors.extend(score_integrity["errors"])
        score_valid = False

    perfect_shape = score_valid and final_score == 100 and item_credit == 100 and zeroed is False
    if perfect_shape:
        if repaired is not False:
            errors.append("judge_schema_repaired")
        if not harness_capture:
            errors.append("harness_capture_missing")
        if not release_provenance_valid:
            errors.append("release_not_pinned" if release.get("pinned") is not True else "release_provenance")
        if not score_integrity["ok"]:
            errors.extend(error for error in score_integrity["errors"] if error not in errors)

    execution_identity = run.execution_identity(task_id)
    execution_identity_complete = execution_identity is not None
    if perfect_shape and not execution_identity_complete:
        errors.append("execution_identity_missing")

    publishable_score = final_score if score_valid and status_ok and provenance_valid else None
    publishable_item_credit = item_credit if publishable_score is not None else None
    valid_perfect = bool(
        perfect_shape
        and status_ok
        and provenance_valid
        and harness_capture
        and repaired is False
        and score_integrity["ok"]
        and execution_identity_complete
    )
    if (perfect_shape and not valid_perfect) or not score_valid or not status_ok or not provenance_valid:
        unresolved = True
    else:
        unresolved = False

    if unresolved:
        reason_errors = [error for error in errors if not error.startswith("status:")]
        unresolved_reason = ",".join(reason_errors) if reason_errors else status_text
    else:
        unresolved_reason = None

    if valid_perfect:
        run_status = "pending_confirmation"
    elif status_text == "unjudged":
        run_status = "unjudged"
    elif unresolved:
        run_status = "unresolved"
    elif score_valid and status_ok and provenance_valid:
        run_status = "scored"
    else:
        run_status = "unresolved"

    media = _capture_media(run, task_id, row)
    base.update(
        {
            "status": run_status,
            "result_status": status_text,
            "unresolved": unresolved,
            "unresolved_reason": unresolved_reason,
            "final_score": final_score,
            "item_credit": item_credit,
            "zeroed": zeroed,
            "judge_model": judge_model,
            "judge_fallback": judge_fallback,
            "harness_capture": harness_capture,
            "judge_schema_repaired": repaired is True,
            "duration": duration,
            "agent_model": agent_model,
            "agent_fallback": agent_fallback,
            "agent_reasoning_effort": agent_reasoning_effort,
            "judge_reasoning_effort": judge_reasoning_effort,
            "usage": usage,
            "task_timeout_seconds": task_timeout,
            "tool_exec_timeout_seconds": tool_timeout,
            "no_time_limit": no_time_limit,
            "task_no_time_limit": task_no_time_limit,
            "tool_no_time_limit": tool_no_time_limit,
            "harness_evidence": harness_evidence,
            "execution_identity": execution_identity,
            "execution_identity_complete": execution_identity_complete,
            "release_provenance_valid": release_provenance_valid,
            "score_integrity": score_integrity,
            "score_integrity_ok": score_integrity["ok"],
            "score_valid": score_valid,
            "status_ok": status_ok,
            "provenance_valid": provenance_valid,
            "publishable_score": publishable_score,
            "publishable_item_credit": publishable_item_credit,
            "perfect_shape": perfect_shape,
            "valid_perfect": valid_perfect,
            "validation_errors": errors,
            "media": media,
            "video": media["video"] if media is not None else None,
            "frames": media["frames"] if media is not None else None,
        }
    )
    return base


def _run_order_key(run: RunData) -> tuple[Any, ...]:
    """Stable run order: originals, ordinary/retry runs, confirmations."""
    lowered = run.run_id.lower()
    if "baseline" in lowered or "original" in lowered:
        phase = 0
    elif "confirm" in lowered:
        phase = 2
    else:
        phase = 1
    return (
        phase,
        run.run_id,
        str(run.run_dir.expanduser().resolve()),
        run.results_path.name,
    )


def _identities_distinct(
    left: tuple[str, str, str] | None,
    right: tuple[str, str, str] | None,
) -> bool:
    if left is None or right is None:
        return False
    return all(left_part != right_part for left_part, right_part in zip(left, right, strict=True))


def _valid_run_pair(
    primary: dict[str, Any],
    confirmation: dict[str, Any],
    *,
    release_pinned: bool,
) -> bool:
    if not release_pinned:
        return False
    if not primary["valid_perfect"] or not confirmation["valid_perfect"]:
        return False
    if not primary["release_provenance_valid"] or not confirmation["release_provenance_valid"]:
        return False
    if not _identities_distinct(primary["execution_identity"], confirmation["execution_identity"]):
        return False
    agent_effort = primary["agent_reasoning_effort"]
    judge_effort = primary["judge_reasoning_effort"]
    if not isinstance(agent_effort, str) or not agent_effort:
        return False
    if not isinstance(judge_effort, str) or not judge_effort:
        return False
    return (
        agent_effort == confirmation["agent_reasoning_effort"]
        and judge_effort == confirmation["judge_reasoning_effort"]
    )


def _transport_row(
    task_id: str,
    runs: Sequence[RunData],
    release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if release is None:
        release = (
            _unpinned_release_from_run(runs[0])
            if runs
            else {
                "pinned": False,
                "task_file_sha256": None,
                "rubric_file_sha256": None,
                "judge_prompt_sha256": None,
            }
        )
    if not runs:
        return {
            "task_id": task_id,
            "run_id": None,
            "run_ids": [],
            "result_path": None,
            "run_results_path": None,
            "confirmation_run_ids": [],
            "valid_confirmation_run_ids": [],
            "confirmation_result_paths": [],
            "present": False,
            "status": "unresolved",
            "result_status": "unresolved",
            "claim_status": "unresolved",
            "unresolved": True,
            "unresolved_status": "unresolved",
            "unresolved_reason": "missing_run",
            "final_score": None,
            "item_credit": None,
            "zeroed": None,
            "judge_model": None,
            "judge_fallback": None,
            "harness_capture": False,
            "judge_schema_repaired": False,
            "duration": None,
            "agent_model": None,
            "agent_provider": None,
            "judge_provider": None,
            "agent_fallback": None,
            "agent_reasoning_effort": None,
            "judge_reasoning_effort": None,
            "reasoning_consistent": False,
            "usage": {},
            "task_timeout_seconds": None,
            "tool_exec_timeout_seconds": None,
            "no_time_limit": False,
            "task_no_time_limit": False,
            "tool_no_time_limit": False,
            "harness_evidence": None,
            "execution_identity": None,
            "execution_identity_complete": False,
            "release_pinned": release.get("pinned") is True,
            "release_provenance_valid": False,
            "score_integrity": None,
            "score_integrity_ok": False,
            "score_valid": False,
            "status_ok": False,
            "provenance_valid": False,
            "publishable_score": None,
            "publishable_item_credit": None,
            "verified_perfect": False,
            "pending_confirmation": False,
            "validation_errors": ["missing_run"],
            "media": None,
            "video": None,
            "frames": None,
            "media_run_id": None,
            "media_source": None,
            "media_label": None,
            "verified_run_ids": [],
            "verified_execution_identities": [],
            "runs": [],
        }

    task_runs = sorted(
        [run for run in runs if task_id in run.tasks_by_id or task_id in run.scheduled_ids],
        key=_run_order_key,
    )
    if not task_runs:
        return _transport_row(task_id, [], release)
    evaluations = [_evaluate_run_row(run, task_id, release) for run in task_runs]

    selected_pair: tuple[int, int] | None = None
    for left in range(len(evaluations)):
        for right in range(left + 1, len(evaluations)):
            if _valid_run_pair(
                evaluations[left],
                evaluations[right],
                release_pinned=release.get("pinned") is True,
            ):
                selected_pair = (left, right)
                break
        if selected_pair is not None:
            break

    if selected_pair is not None:
        original_index, confirmation_index = selected_pair
        primary = evaluations[original_index]
        confirmation = evaluations[confirmation_index]
        valid_confirmations = [confirmation]
        reasoning_consistent = True
        verified_perfect = True
    else:
        completed_indices = [
            index
            for index, evaluation in enumerate(evaluations)
            if evaluation["present"] and evaluation["result_status"] not in RETRYABLE_RESULT_STATUSES
        ]
        if completed_indices:
            original_index = completed_indices[0]
        else:
            original_index = next(
                (index for index, evaluation in enumerate(evaluations) if evaluation["present"]),
                0,
            )
        primary = evaluations[original_index]
        later_present = [
            index for index in range(original_index + 1, len(evaluations)) if evaluations[index]["present"]
        ]
        confirmation_index = (later_present or [None])[0]
        confirmation = evaluations[confirmation_index] if confirmation_index is not None else None
        valid_confirmations = []
        reasoning_consistent = bool(
            confirmation is not None
            and isinstance(primary["agent_reasoning_effort"], str)
            and primary["agent_reasoning_effort"]
            and primary["agent_reasoning_effort"] == confirmation["agent_reasoning_effort"]
            and isinstance(primary["judge_reasoning_effort"], str)
            and primary["judge_reasoning_effort"]
            and primary["judge_reasoning_effort"] == confirmation["judge_reasoning_effort"]
        )
        verified_perfect = False

    primary_perfect = bool(primary["valid_perfect"])
    pending_confirmation = bool(primary_perfect and not verified_perfect)
    any_present = any(evaluation["present"] for evaluation in evaluations)

    verified_perfect = bool(verified_perfect and primary["judge_schema_repaired"] is False)
    verified_indices = (
        frozenset({original_index, confirmation_index})
        if verified_perfect and confirmation_index is not None
        else frozenset()
    )
    media = _select_transport_media(evaluations, verified_indices=verified_indices)
    if verified_perfect:
        status = "verified_perfect"
    elif pending_confirmation:
        status = "pending_confirmation"
    elif primary["status"] == "scored":
        status = "scored"
    elif primary["status"] == "unjudged":
        status = "unjudged"
    else:
        status = "unresolved"
    unresolved = status in {"pending_confirmation", "unjudged", "unresolved"}
    if status == "verified_perfect" or status == "scored":
        unresolved_reason = None
    elif status == "pending_confirmation":
        unresolved_reason = "pending_confirmation"
    elif status == "unjudged":
        unresolved_reason = primary["unresolved_reason"] or "unjudged"
    else:
        unresolved_reason = primary["unresolved_reason"] or "unresolved"
    claim_status = status

    validation_errors: list[str] = []
    if primary_perfect and confirmation is not None and not reasoning_consistent:
        validation_errors.append("confirmation:reasoning_effort_mismatch")
    if (
        primary_perfect
        and confirmation is not None
        and not _identities_distinct(primary["execution_identity"], confirmation["execution_identity"])
    ):
        validation_errors.append("confirmation:execution_identity_not_distinct")
    for index, evaluation in enumerate(evaluations):
        if index == original_index:
            prefix = "original"
        elif index == confirmation_index:
            prefix = "confirmation"
        else:
            prefix = f"run[{index}]"
        validation_errors.extend(f"{prefix}:{error}" for error in evaluation["validation_errors"])

    primary_identity = primary["execution_identity"]
    confirmation_identity = confirmation["execution_identity"] if confirmation is not None else None
    return {
        "task_id": task_id,
        "run_id": task_runs[original_index].run_id,
        "run_ids": [run.run_id for run in task_runs],
        "result_path": primary["result_path"],
        "run_results_path": primary["run_results_path"],
        "confirmation_run_ids": ([task_runs[confirmation_index].run_id] if confirmation_index is not None else []),
        "valid_confirmation_run_ids": [evaluation["run_id"] for evaluation in valid_confirmations],
        "confirmation_result_paths": [
            evaluation["result_path"]
            for evaluation in ([confirmation] if confirmation is not None else [])
            if evaluation["result_path"]
        ],
        "present": any_present,
        "status": status,
        "result_status": primary["result_status"] if primary["present"] else "unresolved",
        "claim_status": claim_status,
        "unresolved": unresolved,
        "unresolved_status": "unresolved" if unresolved else "resolved",
        "unresolved_reason": unresolved_reason,
        "final_score": primary["final_score"],
        "item_credit": primary["item_credit"],
        "zeroed": primary["zeroed"],
        "judge_model": primary["judge_model"],
        "judge_fallback": primary["judge_fallback"],
        "harness_capture": primary["harness_capture"],
        "judge_schema_repaired": primary["judge_schema_repaired"],
        "duration": primary["duration"],
        "agent_model": primary["agent_model"],
        "agent_provider": primary["agent_provider"],
        "judge_provider": primary["judge_provider"],
        "agent_fallback": primary["agent_fallback"],
        "agent_reasoning_effort": primary["agent_reasoning_effort"],
        "judge_reasoning_effort": primary["judge_reasoning_effort"],
        "reasoning_consistent": reasoning_consistent,
        "usage": primary["usage"],
        "task_timeout_seconds": primary["task_timeout_seconds"],
        "tool_exec_timeout_seconds": primary["tool_exec_timeout_seconds"],
        "no_time_limit": primary["no_time_limit"],
        "task_no_time_limit": primary["task_no_time_limit"],
        "tool_no_time_limit": primary["tool_no_time_limit"],
        "harness_evidence": primary["harness_evidence"],
        "execution_identity": primary["execution_identity"],
        "execution_identity_complete": primary["execution_identity_complete"],
        "release_pinned": release.get("pinned") is True,
        "release_provenance_valid": primary["release_provenance_valid"],
        "score_integrity": primary["score_integrity"],
        "score_integrity_ok": primary["score_integrity_ok"],
        "score_valid": primary["score_valid"],
        "status_ok": primary["status_ok"],
        "provenance_valid": primary["provenance_valid"],
        "publishable_score": primary["publishable_score"],
        "publishable_item_credit": primary["publishable_item_credit"],
        "verified_perfect": verified_perfect,
        "pending_confirmation": pending_confirmation,
        "validation_errors": validation_errors,
        "media": media,
        "video": media["video"] if media is not None else None,
        "frames": media["frames"] if media is not None else None,
        "media_run_id": media["run_id"] if media is not None else None,
        "media_source": media["source"] if media is not None else None,
        "media_label": media["label"] if media is not None else None,
        "verified_run_ids": (
            [task_runs[original_index].run_id, task_runs[confirmation_index].run_id]
            if verified_perfect and confirmation_index is not None
            else []
        ),
        "verified_execution_identities": (
            [list(primary_identity), list(confirmation_identity)]
            if verified_perfect
            and confirmation_index is not None
            and primary_identity is not None
            and confirmation_identity is not None
            else []
        ),
        "runs": evaluations,
    }


def _mean(values: Sequence[int | float]) -> float | None:
    if not values:
        return None
    return math.fsum(float(value) for value in values) / len(values)


def _usage_totals(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    totals = {"input_tokens": 0, "output_tokens": 0, "reasoning_output_tokens": 0, "total_tokens": 0}
    for row in rows:
        usage_raw = row.get("usage")
        usage: dict[str, Any] = usage_raw if isinstance(usage_raw, dict) else {}
        for key in totals:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] += int(value)
    if totals["total_tokens"] == 0:
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    return totals


def _transport_aggregate(rows: Sequence[dict[str, Any]], runs: Sequence[RunData]) -> dict[str, Any]:
    present = [row for row in rows if row["present"]]
    missing = [row for row in rows if not row["present"]]
    scored = [row for row in rows if row["publishable_score"] is not None]
    final_scores = [row["publishable_score"] for row in scored]
    item_credits = [row["publishable_item_credit"] for row in scored]
    durations = [row["duration"] for row in present if row["duration"] is not None]
    unresolved = [row for row in rows if row["unresolved"]]
    verified = [row for row in rows if row["verified_perfect"]]
    pending = [row for row in rows if row["pending_confirmation"]]
    status_counts = dict(sorted(Counter(str(row["status"]) for row in rows).items()))
    score_100 = [row for row in rows if row["final_score"] == 100]
    zeroed = [row for row in present if row["zeroed"] is True]
    fallback = [row for row in present if row["judge_fallback"] is True]
    harness = [row for row in present if row["harness_capture"] is True]
    repaired = [row for row in present if row["judge_schema_repaired"] is True]
    mean_final_score = _mean(final_scores)
    mean_item_credit = _mean(item_credits)
    total_duration = math.fsum(float(value) for value in durations) if durations else 0.0

    return {
        "task_count": len(rows),
        "tasks": len(rows),
        "run_count": len(runs),
        "run_id": runs[0].run_id if runs else None,
        "run_ids": [run.run_id for run in runs],
        "runs": [
            {
                "run_id": run.run_id,
                "results_path": _display_path(run.results_path),
                "run_dir": _display_path(run.run_dir),
                "scheduled_task_count": len(run.scheduled_ids),
            }
            for run in runs
        ],
        "present": len(present),
        "missing": len(missing),
        "scored": len(scored),
        "unscored": len(rows) - len(scored),
        "unresolved": len(unresolved),
        "resolved": len(rows) - len(unresolved),
        "verified_perfect": len(verified),
        "perfect": len(verified),
        "perfect_count": len(verified),
        "pending_confirmation": len(pending),
        "score_100": len(score_100),
        "zeroed": len(zeroed),
        "zeroed_count": len(zeroed),
        "judge_fallback": len(fallback),
        "fallback_count": len(fallback),
        "harness_capture": len(harness),
        "harness_capture_count": len(harness),
        "judge_schema_repaired": len(repaired),
        "final_score_sum": math.fsum(float(value) for value in final_scores),
        "item_credit_sum": math.fsum(float(value) for value in item_credits),
        "mean_final_score": mean_final_score,
        "final_score_mean": mean_final_score,
        "mean_score": mean_final_score,
        "score_mean": mean_final_score,
        "mean_item_credit": mean_item_credit,
        "item_credit_mean": mean_item_credit,
        "total_duration": total_duration,
        "duration_total": total_duration,
        "mean_duration": _mean(durations),
        **_usage_totals(present),
        "status_counts": status_counts,
        "verified_perfect_task_ids": [row["task_id"] for row in verified],
        "pending_confirmation_task_ids": [row["task_id"] for row in pending],
        "unresolved_task_ids": [row["task_id"] for row in unresolved],
        "missing_task_ids": [row["task_id"] for row in missing],
    }


def _overall_aggregate(transport_rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    all_rows = [row for transport in TRANSPORTS for row in transport_rows[transport]]
    scored = [row for row in all_rows if row["publishable_score"] is not None]
    final_scores = [row["publishable_score"] for row in scored]
    item_credits = [row["publishable_item_credit"] for row in scored]
    verified = [row for row in all_rows if row["verified_perfect"]]
    pending = [row for row in all_rows if row["pending_confirmation"]]
    unresolved = [row for row in all_rows if row["unresolved"]]
    missing = [row for row in all_rows if not row["present"]]
    mean_final_score = _mean(final_scores)
    mean_item_credit = _mean(item_credits)
    present_rows = [row for row in all_rows if row["present"]]
    usage_totals = _usage_totals(present_rows)
    total_duration = math.fsum(float(row["duration"]) for row in present_rows if row["duration"] is not None)
    any_verified = sorted(
        {row["task_id"] for transport in TRANSPORTS for row in transport_rows[transport] if row["verified_perfect"]}
    )
    both_verified = sorted(
        task_id
        for task_id in {row["task_id"] for row in all_rows}
        if all(
            next(row for row in transport_rows[transport] if row["task_id"] == task_id)["verified_perfect"]
            for transport in TRANSPORTS
        )
    )
    return {
        "task_count": EXPECTED_TASK_COUNT,
        "transport_rows": len(all_rows),
        "scored": len(scored),
        "unscored": len(all_rows) - len(scored),
        "unresolved": len(unresolved),
        "missing": len(missing),
        "verified_perfect": len(verified),
        "perfect": len(verified),
        "pending_confirmation": len(pending),
        "verified_perfect_tasks_any_transport": len(any_verified),
        "verified_perfect_tasks_both_transports": len(both_verified),
        "verified_perfect_task_ids_any_transport": any_verified,
        "verified_perfect_task_ids_both_transports": both_verified,
        "final_score_sum": math.fsum(float(value) for value in final_scores),
        "item_credit_sum": math.fsum(float(value) for value in item_credits),
        "mean_final_score": mean_final_score,
        "final_score_mean": mean_final_score,
        "mean_score": mean_final_score,
        "score_mean": mean_final_score,
        "mean_item_credit": mean_item_credit,
        "item_credit_mean": mean_item_credit,
        "total_duration": total_duration,
        "duration_total": total_duration,
        **usage_totals,
    }


def _reasoning_efforts(runs: Sequence[RunData], role: str) -> list[str]:
    efforts = {
        str(config.get("reasoning_effort"))
        for run in runs
        if isinstance((config := run.config.get(role)), dict) and config.get("reasoning_effort") is not None
    }
    return sorted(efforts)


def _agent_provenance(runs: Sequence[RunData], transport_rows: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    source = next((run for run in runs if run.agent_model), None)
    config = source.config.get("agent") if source is not None else None
    provider = config.get("provider") if isinstance(config, dict) else None
    fallback_seen = any(row.get("agent_fallback") is True for row in transport_rows) or any(
        isinstance(run.config.get("agent"), dict) and run.config["agent"].get("model_fallback") is True for run in runs
    )
    efforts = _reasoning_efforts(runs, "agent")
    return {
        "provider": provider,
        "model": AGENT_MODEL,
        "model_full": AGENT_MODEL,
        "model_label": AGENT_MODEL.rsplit("/", 1)[-1],
        "model_sha256": hashlib.sha256(AGENT_MODEL.encode("utf-8")).hexdigest(),
        "model_id_sha256": hashlib.sha256(AGENT_MODEL.encode("utf-8")).hexdigest(),
        "model_artifact_sha256": None,
        "model_fallback": fallback_seen,
        "fallbacks": sum(row.get("agent_fallback") is True for row in transport_rows),
        "reasoning_effort": efforts[0] if len(efforts) == 1 else ("mixed" if efforts else None),
        "reasoning_efforts": efforts,
    }


def _judge_provenance(runs: Sequence[RunData], transport_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    source = next((run for run in runs if run.judge_model), None)
    config = source.config.get("judge") if source is not None else None
    provider = config.get("provider") if isinstance(config, dict) else None
    fallback_seen = any(row["judge_fallback"] is True for row in transport_rows)
    efforts = _reasoning_efforts(runs, "judge")
    return {
        "type": "codex_findings_subagent",
        "official": False,
        "provider": provider,
        "model": JUDGE_MODEL,
        "model_full": JUDGE_MODEL,
        "model_label": JUDGE_MODEL.rsplit("/", 1)[-1],
        "model_sha256": hashlib.sha256(JUDGE_MODEL.encode("utf-8")).hexdigest(),
        "model_id_sha256": hashlib.sha256(JUDGE_MODEL.encode("utf-8")).hexdigest(),
        "model_artifact_sha256": None,
        "fresh_subagent": True,
        "model_fallback": fallback_seen,
        "fallbacks": sum(row["judge_fallback"] is True for row in transport_rows),
        "reasoning_effort": efforts[0] if len(efforts) == 1 else ("mixed" if efforts else None),
        "reasoning_efforts": efforts,
    }


def _resolve_output_paths(output: str | Path) -> tuple[Path, Path]:
    path = Path(output).expanduser()
    if path.exists() and path.is_dir():
        return path / FULL_CATALOG_FILENAME, path / PUBLIC_MANIFEST_FILENAME
    if path.suffix.lower() != ".json":
        return path / FULL_CATALOG_FILENAME, path / PUBLIC_MANIFEST_FILENAME
    if path.name == FULL_CATALOG_FILENAME:
        return path, path.with_name(PUBLIC_MANIFEST_FILENAME)
    return path.with_name(FULL_CATALOG_FILENAME), path


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_remaining_batches(task_ids: Sequence[str]) -> list[list[str]]:
    """Return the 88 non-first-wave IDs as 8 batches of 10 and one of 8."""
    known = set(task_ids)
    missing = [task_id for task_id in FIRST_WAVE_TASK_IDS if task_id not in known]
    if missing:
        raise ValueError(f"Release is missing first-wave task IDs: {missing}")
    first_wave = set(FIRST_WAVE_TASK_IDS)
    remaining = [task_id for task_id in task_ids if task_id not in first_wave]
    if len(remaining) != REMAINING_TASK_COUNT:
        raise ValueError(f"Expected {REMAINING_TASK_COUNT} remaining task IDs, found {len(remaining)}")
    return [remaining[index : index + BATCH_SIZE] for index in range(0, len(remaining), BATCH_SIZE)]


def _transport_media_rank(transport: str, row: dict[str, Any]) -> tuple[Any, ...]:
    score = row["final_score"] if isinstance(row["final_score"], (int, float)) else -1
    duration = row["duration"] if isinstance(row["duration"], (int, float)) else math.inf
    return (
        not row["verified_perfect"],
        -float(score),
        float(duration),
        0 if transport == "mcp" else 1,
    )


def _task_media(task_id: str, rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    media_candidates = [
        (transport, row)
        for transport, row in rows.items()
        if row.get("media") is not None and (row.get("video") or row.get("frames"))
    ]
    if media_candidates:
        transport, selected = min(
            media_candidates,
            key=lambda item: _transport_media_rank(item[0], item[1]),
        )
        media = selected["media"]
        media_verified = isinstance(media, dict) and media.get("verified_perfect") is True
        score = media.get("score") if media_verified else None
        selected_run_score = media.get("selected_run_score") if isinstance(media, dict) else None
        if selected_run_score is None:
            selected_run_score = selected["final_score"]
        score_provenance = media.get("score_provenance") if isinstance(media, dict) else None
        if not isinstance(score_provenance, dict):
            score_provenance = {
                "run_id": selected.get("media_run_id"),
                "result_path": selected.get("result_path"),
                "selected_run_score": selected_run_score,
                "verified_perfect": media_verified,
            }
        return {
            "video": selected["video"],
            "frames": selected["frames"],
            "score": score,
            "selected_run_score": selected_run_score,
            "score_provenance": {**score_provenance, "transport": transport},
            "label": (selected.get("media_label") or ""),
            "media_transport": transport,
            "media_run_id": selected.get("media_run_id"),
        }

    _best_transport, best_row = min(
        rows.items(),
        key=lambda item: _transport_media_rank(item[0], item[1]),
    )
    return {
        "video": None,
        "frames": None,
        "score": None,
        "selected_run_score": best_row["final_score"],
        "score_provenance": {
            "transport": _best_transport,
            "run_id": best_row.get("run_id"),
            "result_path": best_row.get("result_path"),
            "selected_run_score": best_row["final_score"],
            "verified_perfect": best_row["verified_perfect"],
        },
        "label": f"TITLE CARD - NO AGENT CAPTURE - {task_id}",
        "media_transport": None,
        "media_run_id": None,
    }


def build_public_report(
    mcp_runs: Sequence[str | Path] | str | Path = (),
    cli_runs: Sequence[str | Path] | str | Path = (),
    release_root: str | Path | None = None,
    output: str | Path | None = None,
    *,
    mcp_run: Sequence[str | Path] | str | Path | None = None,
    cli_run: Sequence[str | Path] | str | Path | None = None,
    benchmark_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    allow_unpinned_release: bool = False,
) -> dict[str, Any]:
    """Build both manifests and return their paths and decoded payloads."""
    if release_root is None:
        release_root = benchmark_root
    if output is None:
        output = output_dir
    if release_root is None:
        raise ValueError("release_root is required")
    if output is None:
        raise ValueError("output is required")
    if mcp_run is not None:
        mcp_runs = [*_as_path_list(mcp_runs), *_as_path_list(mcp_run)]
    if cli_run is not None:
        cli_runs = [*_as_path_list(cli_runs), *_as_path_list(cli_run)]
    mcp_paths = _as_path_list(mcp_runs)
    cli_paths = _as_path_list(cli_runs)
    if not mcp_paths and not cli_paths:
        raise ValueError("At least one --mcp-run or --cli-run directory is required")

    release = _load_release(Path(release_root), allow_unpinned=allow_unpinned_release)
    task_ids: list[str] = release["task_ids"]
    known_ids = set(task_ids)
    runs_by_transport = {
        "mcp": [_load_run("mcp", path) for path in mcp_paths],
        "cli": [_load_run("cli", path) for path in cli_paths],
    }
    for _transport, runs in runs_by_transport.items():
        for run in runs:
            extra = sorted(set(run.tasks_by_id) - known_ids)
            if extra:
                raise ValueError(f"{run.results_path} contains task IDs outside the release: {extra[:5]}")

    transport_rows: dict[str, list[dict[str, Any]]] = {
        transport: [_transport_row(task_id, runs_by_transport[transport], release) for task_id in task_ids]
        for transport in TRANSPORTS
    }
    tasks: dict[str, dict[str, Any]] = {}
    for index, task_id in enumerate(task_ids):
        rows = {
            "mcp": transport_rows["mcp"][index],
            "cli": transport_rows["cli"][index],
        }
        media = _task_media(task_id, rows)
        tasks[task_id] = {
            "task_id": task_id,
            "title": release["task_titles"].get(task_id) or task_id,
            "transports": rows,
            **media,
        }
    if len(tasks) != EXPECTED_TASK_COUNT:
        raise AssertionError(f"Expected {EXPECTED_TASK_COUNT} task rows, built {len(tasks)}")
    remaining_task_ids = [task_id for task_id in task_ids if task_id not in set(FIRST_WAVE_TASK_IDS)]
    batches = build_remaining_batches(task_ids)
    batch_sizes = [len(batch) for batch in batches]

    aggregates = {
        transport: _transport_aggregate(transport_rows[transport], runs_by_transport[transport])
        for transport in TRANSPORTS
    }
    overall = _overall_aggregate(transport_rows)
    agent = _agent_provenance(
        [*runs_by_transport["mcp"], *runs_by_transport["cli"]],
        [*transport_rows["mcp"], *transport_rows["cli"]],
    )
    judge = _judge_provenance(
        [*runs_by_transport["mcp"], *runs_by_transport["cli"]],
        [*transport_rows["mcp"], *transport_rows["cli"]],
    )

    full_catalog = {
        "schema_version": "1.0",
        "kind": "odysseys2_full_catalog",
        "benchmark": "Odysseys2",
        "release_commit": RELEASE_COMMIT,
        "release_root": release["release_root"],
        "task_file_sha256": release["task_file_sha256"],
        "rubric_file_sha256": release["rubric_file_sha256"],
        "judge_prompt_sha256": release["judge_prompt_sha256"],
        "release_pinned": release["pinned"],
        "rubric_count": release["rubric_count"],
        "task_count": EXPECTED_TASK_COUNT,
        "row_count": len(tasks),
        "transports": list(TRANSPORTS),
        "task_ids": task_ids,
        "remaining_task_ids": remaining_task_ids,
        "batches": batches,
        "remaining_batches": batches,
        "batch_task_ids": batches,
        "batch_sizes": batch_sizes,
        "agent": agent,
        "judge": judge,
        "tasks": tasks,
    }
    public_manifest = {
        "schema_version": "1.0",
        "kind": "odysseys2_codex",
        "benchmark": "Odysseys2",
        "release_commit": RELEASE_COMMIT,
        "task_file_sha256": release["task_file_sha256"],
        "rubric_file_sha256": release["rubric_file_sha256"],
        "judge_prompt_sha256": release["judge_prompt_sha256"],
        "release_pinned": release["pinned"],
        "rubric_count": release["rubric_count"],
        "task_count": EXPECTED_TASK_COUNT,
        "task_ids": task_ids,
        "remaining_task_ids": remaining_task_ids,
        "batches": batches,
        "remaining_batches": batches,
        "batch_task_ids": batches,
        "batch_sizes": batch_sizes,
        "agent": agent,
        "judge": judge,
        "transports": aggregates,
        "entries": aggregates,
        "aggregates": {**aggregates, "overall": overall},
        "summary": {**aggregates, "overall": overall},
        "overall": overall,
        "tasks": tasks,
    }

    full_path, public_path = _resolve_output_paths(output)
    _write_json(full_path, full_catalog)
    _write_json(public_path, public_manifest)
    logger.info(
        "Wrote %d task rows to %s and %s",
        len(tasks),
        _display_path(full_path),
        _display_path(public_path),
    )
    return {
        "full_catalog_path": str(full_path),
        "public_manifest_path": str(public_path),
        "full_catalog": full_catalog,
        "public_manifest": public_manifest,
    }


def build_report(
    mcp_runs: Sequence[str | Path] | str | Path = (),
    cli_runs: Sequence[str | Path] | str | Path = (),
    release_root: str | Path | None = None,
    output: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compatibility alias for callers that use the shorter builder name."""
    return build_public_report(mcp_runs, cli_runs, release_root, output, **kwargs)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mcp-run",
        action="append",
        nargs="+",
        default=[],
        help="MCP run directory containing results.json. Repeat for confirmation runs.",
    )
    parser.add_argument(
        "--cli-run",
        action="append",
        nargs="+",
        default=[],
        help="CLI run directory containing results.json. Repeat for confirmation runs.",
    )
    parser.add_argument(
        "--mcp-confirmation-run",
        action="append",
        nargs="+",
        default=[],
        help="Additional MCP confirmation run directory. Equivalent to a repeated --mcp-run.",
    )
    parser.add_argument(
        "--cli-confirmation-run",
        action="append",
        nargs="+",
        default=[],
        help="Additional CLI confirmation run directory. Equivalent to a repeated --cli-run.",
    )
    parser.add_argument(
        "--allow-unpinned-release",
        action="store_true",
        help="Allow a self-consistent release with a different hash. Tests only.",
    )
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=(
            "Output directory, public manifest .json path, or full-catalog .json path. "
            f"The two files are {FULL_CATALOG_FILENAME} and {PUBLIC_MANIFEST_FILENAME}."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    mcp_runs = [*args.mcp_run, *args.mcp_confirmation_run]
    cli_runs = [*args.cli_run, *args.cli_confirmation_run]
    if not mcp_runs and not cli_runs:
        print("error: at least one --mcp-run or --cli-run is required", file=sys.stderr)
        return 2
    try:
        result = build_public_report(
            mcp_runs=mcp_runs,
            cli_runs=cli_runs,
            release_root=args.release_root,
            output=args.output,
            allow_unpinned_release=args.allow_unpinned_release,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "full_catalog": result["full_catalog_path"],
                "public_manifest": result["public_manifest_path"],
                "task_rows": result["full_catalog"]["row_count"],
                "verified_perfect": {
                    transport: result["public_manifest"]["transports"][transport]["verified_perfect"]
                    for transport in TRANSPORTS
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
