#!/usr/bin/env python3
"""Build the deterministic 100-task Odysseys2 montage capture manifest.

The builder scans one or more run roots for real agent recordings and frame
sequences, reads the independent harness receipts and screenshots, and selects
one capture per release task. Independent harness screenshots are evidence, not
video, and are never emitted as montage media. A task without a real recording
uses an explicit ``TITLE CARD - NO AGENT CAPTURE`` entry.

Selection order is:

1. A capture from a verified-perfect run.
2. Any other real agent capture.
3. An explicit title card.

The deterministic input fixture is emitted separately as ``input_demo`` and is
always labeled as non-agent footage. Output paths are resolved to existing
absolute paths and the completed manifest is checked with ``build_montage.py``
before it is written.

Usage:
    uv run --locked python examples/benchmarks/odysseys2/build_capture_manifest.py \
        --run-root local_docs/verification/odysseys2 \
        --release-root local_docs/external/odysseys2-benchmark \
        --input-demo local_docs/verification/odysseys2/<fixture>/harness-video \
        --out local_docs/odysseys2/capture-manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("odysseys2.capture_manifest")

REPO = Path(__file__).resolve().parents[3]
DEFAULT_RELEASE_ROOT = REPO / "local_docs" / "external" / "odysseys2-benchmark"
TASKS_FILENAME = "odysseys2-tasks.json"
EXPECTED_TASK_COUNT = 100
AGENT_MODEL = "rits/Amazon-FMR/Ergo"
JUDGE_MODEL = "rits/deepseek-ai/DeepSeek-V4.1-Flash-1017"
TRANSPORTS = ("mcp", "cli")
BAD_RESULT_STATUSES = frozenset({"error", "judge_error", "unjudged", "running", "unresolved"})
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MEDIA_KEYS = ("video", "frames", "frame_dir", "path")
STILL_DIRECTORY_NAMES = frozenset({"screenshots", "harness-screenshots"})
PRUNED_DIRECTORY_NAMES = frozenset(
    {
        ".git",
        "node_modules",
        "openbrowser-profiles",
        "workspace",
        "judge",
        "screenshots",
        "harness-screenshots",
        "harness-video",
        "frames",
    }
)
DETERMINISTIC_FIXTURE_NAME = "odysseys2-deterministic-fixture"
TITLE_CARD_PREFIX = "TITLE CARD - NO AGENT CAPTURE -"


@dataclass(frozen=True)
class RunRecord:
    """One saved runner results directory."""

    transport: str
    run_id: str
    run_dir: Path
    results_path: Path
    config: dict[str, Any]
    tasks_by_id: dict[str, dict[str, Any]]


@dataclass
class CaptureCandidate:
    """One real media source that can be used for a task segment."""

    task_id: str
    transport: str
    run_id: str
    run_dir: Path
    media_kind: str
    media_path: Path
    capture_source: str
    media_rank: int
    capture_manifest: Path | None = None
    source_label: str = ""
    row: dict[str, Any] | None = None
    evaluation: dict[str, Any] = field(default_factory=dict)
    score: int | float | None = None
    duration: int | float | None = None
    valid_perfect: bool = False
    verified_perfect: bool = False
    verification_source: str | None = None
    claim_status: str = "unresolved"
    score_provenance: dict[str, Any] = field(default_factory=dict)
    harness_evidence: dict[str, Any] = field(default_factory=dict)
    catalog_provenance: dict[str, Any] | None = None


@dataclass(frozen=True)
class DemoMedia:
    """Resolved deterministic input-demo media."""

    media_kind: str
    media_path: Path
    source: Path


def _load_montage_module():
    """Load the sibling montage module without requiring package installation."""
    name = "odysseys2_build_montage_for_capture_manifest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).with_name("build_montage.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load montage builder from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_report_module():
    """Load the public-report gate so montage labels use the same contract."""
    name = "odysseys2_build_public_report_for_capture_manifest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).with_name("build_public_report.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load public report gate from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module._capture_media = lambda *_args, **_kwargs: None
    return module


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return value


def _display_path(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(REPO).as_posix()
    except ValueError:
        return str(resolved)


def _transport_rank(transport: str | None) -> int:
    if transport == "mcp":
        return 0
    if transport == "cli":
        return 1
    return 2


def _has_images(path: Path) -> bool:
    return path.is_dir() and any(item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES for item in path.iterdir())


def _image_count(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES)


def _is_still_directory(path: Path) -> bool:
    return path.name.lower() in STILL_DIRECTORY_NAMES


def _is_deterministic_fixture_dir(name: str) -> bool:
    lowered = name.lower()
    return name == DETERMINISTIC_FIXTURE_NAME or ("deterministic" in lowered and "fixture" in lowered)


def _resolve_existing(
    value: Any,
    bases: Sequence[Path],
    *,
    expect: str,
) -> Path | None:
    """Resolve an existing file or directory against several deterministic bases."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = Path(value).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(base / raw for base in bases)
        candidates.append(Path.cwd() / raw)
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            if expect == "file" and candidate.is_file():
                return candidate.resolve()
            if expect == "directory" and candidate.is_dir():
                return candidate.resolve()
        except OSError:
            continue
    return None


def _load_release(release_root: str | Path) -> tuple[list[str], dict[str, str], str]:
    root = Path(release_root).expanduser()
    tasks_path = root if root.is_file() else root / TASKS_FILENAME
    if not tasks_path.is_file():
        raise ValueError(f"Odysseys2 release is missing {TASKS_FILENAME}: {tasks_path}")
    payload = _read_json(tasks_path)
    raw_tasks = payload.get("tasks") if isinstance(payload, dict) else payload
    if not isinstance(raw_tasks, list):
        raise ValueError(f"{tasks_path} must contain a tasks list")
    if len(raw_tasks) != EXPECTED_TASK_COUNT:
        raise ValueError(f"Expected {EXPECTED_TASK_COUNT} release tasks, found {len(raw_tasks)}")
    task_ids: list[str] = []
    titles: dict[str, str] = {}
    seen: set[str] = set()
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
        titles[task_id] = str(task.get("title") or task_id)
    digest = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    return task_ids, titles, digest


def _is_run_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    config = payload.get("config")
    tasks = payload.get("tasks")
    return isinstance(config, dict) and config.get("transport") in TRANSPORTS and isinstance(tasks, list)


def _discover_runs(run_roots: Sequence[Path]) -> list[RunRecord]:
    """Find valid runner results files below the supplied roots."""
    selected: dict[Path, Path] = {}
    for root in run_roots:
        root = root.expanduser()
        candidates: list[Path] = []
        if root.is_file():
            candidates.append(root)
        elif root.is_dir():
            candidates.extend(root.rglob("results.json"))
            candidates.extend(root.rglob("results.rescored.json"))
            candidates.extend(root.rglob("results.normalized.json"))
        priority = {"results.json": 1, "results.rescored.json": 2, "results.normalized.json": 3}
        for candidate in candidates:
            run_dir = candidate.parent.resolve()
            current = selected.get(run_dir)
            if current is None or priority.get(candidate.name, 0) > priority.get(current.name, 0):
                selected[run_dir] = candidate.resolve()

    runs: list[RunRecord] = []
    for run_dir, results_path in sorted(selected.items(), key=lambda item: str(item[0])):
        try:
            payload = _read_json(results_path)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable results file %s: %s", results_path, exc)
            continue
        if not _is_run_payload(payload):
            continue
        config = payload["config"]
        transport = str(config["transport"])
        run_id = config.get("run_id") or config.get("id") or run_dir.name
        if not isinstance(run_id, str) or not run_id:
            run_id = run_dir.name
        tasks_by_id: dict[str, dict[str, Any]] = {}
        valid = True
        for row in payload["tasks"]:
            if not isinstance(row, dict):
                valid = False
                break
            task_id = row.get("task_id") or row.get("id")
            if not isinstance(task_id, str) or not task_id or task_id in tasks_by_id:
                valid = False
                break
            tasks_by_id[task_id] = row
        if not valid:
            logger.warning("Skipping malformed task rows in %s", results_path)
            continue
        runs.append(
            RunRecord(
                transport=transport,
                run_id=run_id,
                run_dir=run_dir,
                results_path=results_path,
                config=config,
                tasks_by_id=tasks_by_id,
            )
        )
    runs.sort(key=lambda run: (_transport_rank(run.transport), run.run_id, str(run.run_dir)))
    return runs


def _iter_task_dirs(run_roots: Sequence[Path], task_ids: set[str]) -> list[Path]:
    """Find release task directories without walking large evidence folders."""
    found: dict[str, Path] = {}
    for root in run_roots:
        root = root.expanduser()
        base = root.parent if root.is_file() else root
        if not base.is_dir():
            continue
        if base.name in task_ids:
            found[str(base.resolve())] = base.resolve()
        for dirpath, dirnames, _filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(name for name in dirnames if name not in PRUNED_DIRECTORY_NAMES)
            current = Path(dirpath)
            if current.name in task_ids:
                found[str(current.resolve())] = current.resolve()
    return [found[key] for key in sorted(found)]


def _run_dir_for_task_dir(task_dir: Path) -> Path:
    if task_dir.parent.name == "captures":
        return task_dir.parent.parent.resolve()
    return task_dir.parent.resolve()


def _find_run_for_task_dir(
    task_dir: Path,
    run_by_dir: dict[Path, RunRecord],
) -> RunRecord | None:
    run_dir = _run_dir_for_task_dir(task_dir)
    direct = run_by_dir.get(run_dir)
    if direct is not None:
        return direct
    for ancestor in task_dir.parents:
        record = run_by_dir.get(ancestor.resolve())
        if record is not None:
            return record
    return None


def _configured_model(config: dict[str, Any], role: str) -> str | None:
    direct = config.get(role)
    if isinstance(direct, dict):
        for key in ("model_full", "model_id", "model"):
            value = direct.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    for key in (f"{role}_model", f"{role}_model_full"):
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    if role == "agent":
        for key in ("model_full", "model_id", "model"):
            value = config.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _row_model(row: dict[str, Any], run: RunRecord, role: str) -> str | None:
    if role == "agent":
        for key in ("agent_model_full", "agent_model", "model_full", "model_id", "model"):
            value = row.get(key)
            if isinstance(value, str) and "/" in value:
                return value.strip()
    else:
        for container_key in ("judge", "judge_provenance"):
            container = row.get(container_key)
            if isinstance(container, dict):
                for key in ("model_full", "model_id", "model"):
                    value = container.get(key)
                    if isinstance(value, str) and "/" in value:
                        return value.strip()
        for key in ("judge_model_full", "judge_model"):
            value = row.get(key)
            if isinstance(value, str) and "/" in value:
                return value.strip()
    return _configured_model(run.config, role)


def _judge_fallback(row: dict[str, Any], run: RunRecord) -> bool | None:
    judge = row.get("judge")
    value = judge.get("model_fallback") if isinstance(judge, dict) else None
    if value is None:
        value = row.get("judge_fallback")
    if isinstance(value, bool):
        return value
    config_judge = run.config.get("judge")
    if isinstance(config_judge, dict) and isinstance(config_judge.get("model_fallback"), bool):
        return config_judge["model_fallback"]
    return None


def _evaluate_row(
    run: RunRecord,
    task_id: str,
    release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one run/task with the same gate as the public report."""
    report = _load_report_module()
    if release is None:
        release = report._load_release(DEFAULT_RELEASE_ROOT)
    scheduled = run.config.get("task_ids")
    run_data = report.RunData(
        transport=run.transport,
        run_id=run.run_id,
        run_dir=run.run_dir,
        results_path=run.results_path,
        config=run.config,
        tasks_by_id=run.tasks_by_id,
        scheduled_ids=frozenset(item for item in scheduled if isinstance(item, str))
        if isinstance(scheduled, list)
        else frozenset(),
    )
    evaluation = report._evaluate_run_row(run_data, task_id, release)
    evaluation["transport"] = run.transport
    evaluation["run_dir"] = str(run.run_dir)
    evaluation["results_path"] = evaluation.get("run_results_path") or _display_path(run.results_path)
    task_result = run.run_dir / task_id / "result.json"
    evaluation["task_result_path"] = _display_path(task_result) if task_result.is_file() else None
    return evaluation


def _empty_harness_evidence() -> dict[str, Any]:
    return {
        "screenshots": None,
        "screenshot_count": 0,
        "receipts": [],
        "harness_video": None,
        "harness_video_frame_count": 0,
    }


def _merge_harness_evidence(target: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    screenshots = source.get("screenshots")
    count = int(source.get("screenshot_count") or 0)
    if screenshots and count > int(target.get("screenshot_count") or 0):
        target["screenshots"] = screenshots
        target["screenshot_count"] = count
    receipts = list(target.get("receipts") or [])
    for receipt in source.get("receipts") or []:
        if receipt not in receipts:
            receipts.append(receipt)
    target["receipts"] = sorted(receipts)
    video = source.get("harness_video")
    video_count = int(source.get("harness_video_frame_count") or 0)
    if video and video_count > int(target.get("harness_video_frame_count") or 0):
        target["harness_video"] = video
        target["harness_video_frame_count"] = video_count
    return target


def _inspect_harness_dirs(task_dir: Path, run_dir: Path, task_id: str) -> dict[str, Any]:
    evidence = _empty_harness_evidence()
    bases = [task_dir, run_dir / task_id, run_dir / "captures" / task_id]
    seen: set[str] = set()
    for base in bases:
        key = str(base)
        if key in seen:
            continue
        seen.add(key)
        screenshots = base / "harness-screenshots"
        count = _image_count(screenshots)
        if count:
            candidate = {"screenshots": _display_path(screenshots), "screenshot_count": count}
            _merge_harness_evidence(evidence, candidate)
        receipt = base / "harness-capture.json"
        if receipt.is_file():
            evidence["receipts"] = sorted({*evidence["receipts"], _display_path(receipt)})
        video = base / "harness-video"
        video_count = _image_count(video)
        if video_count:
            candidate = {
                "harness_video": _display_path(video),
                "harness_video_frame_count": video_count,
            }
            _merge_harness_evidence(evidence, candidate)
    return evidence


def _capture_media_candidates(
    *,
    task_id: str,
    task_dir: Path,
    run_dir: Path,
    capture_path: Path,
    capture: dict[str, Any],
    transport: str,
    run_id: str,
    run: RunRecord | None,
) -> list[CaptureCandidate]:
    bases = [
        capture_path.parent,
        task_dir,
        run_dir,
        run_dir / task_id,
        run_dir / "captures" / task_id,
        Path.cwd(),
    ]
    candidates: list[CaptureCandidate] = []
    video = _resolve_existing(capture.get("video") or capture.get("video_path"), bases, expect="file")
    if video is not None and video.suffix.lower() in VIDEO_SUFFIXES:
        candidates.append(
            CaptureCandidate(
                task_id=task_id,
                transport=transport,
                run_id=run_id,
                run_dir=run_dir,
                media_kind="video",
                media_path=video,
                capture_source="record_run_video",
                media_rank=0,
                capture_manifest=capture_path,
                source_label=str(capture.get("label") or ""),
            )
        )

    frames_value: Any = capture.get("frames_dir")
    if not isinstance(frames_value, str):
        frames_value = capture.get("frame_dir")
    if not isinstance(frames_value, str):
        raw_frames = capture.get("frames")
        frames_value = raw_frames if isinstance(raw_frames, str) else None
    frames = _resolve_existing(frames_value, bases, expect="directory")
    if frames is not None and _has_images(frames) and not _is_still_directory(frames):
        is_harness_video = frames.name.lower() == "harness-video"
        candidates.append(
            CaptureCandidate(
                task_id=task_id,
                transport=transport,
                run_id=run_id,
                run_dir=run_dir,
                media_kind="frames",
                media_path=frames,
                capture_source="harness_video" if is_harness_video else "record_run_frames",
                media_rank=2 if is_harness_video else 1,
                capture_manifest=capture_path,
                source_label=str(capture.get("label") or ""),
            )
        )
    return candidates


def _direct_media_candidates(
    *,
    task_id: str,
    task_dir: Path,
    run_dir: Path,
    transport: str,
    run_id: str,
) -> list[CaptureCandidate]:
    candidates: list[CaptureCandidate] = []
    for name in ("video.mp4", "capture.mp4", "recording.mp4", f"{task_id}.mp4"):
        video = task_dir / name
        if video.is_file() and video.suffix.lower() in VIDEO_SUFFIXES:
            candidates.append(
                CaptureCandidate(
                    task_id=task_id,
                    transport=transport,
                    run_id=run_id,
                    run_dir=run_dir,
                    media_kind="video",
                    media_path=video.resolve(),
                    capture_source="run_directory_video",
                    media_rank=0,
                )
            )
            break
    frames = task_dir / "frames"
    if _has_images(frames) and not _is_still_directory(frames):
        candidates.append(
            CaptureCandidate(
                task_id=task_id,
                transport=transport,
                run_id=run_id,
                run_dir=run_dir,
                media_kind="frames",
                media_path=frames.resolve(),
                capture_source="run_directory_frames",
                media_rank=1,
            )
        )
    harness_video = task_dir / "harness-video"
    if _has_images(harness_video):
        candidates.append(
            CaptureCandidate(
                task_id=task_id,
                transport=transport,
                run_id=run_id,
                run_dir=run_dir,
                media_kind="frames",
                media_path=harness_video.resolve(),
                capture_source="harness_video",
                media_rank=2,
            )
        )
    return candidates


def _infer_transport(run_dir: Path, capture: dict[str, Any] | None = None) -> str:
    if isinstance(capture, dict) and capture.get("transport") in TRANSPORTS:
        return str(capture["transport"])
    name = run_dir.name.lower()
    if "-mcp-" in f"-{name}-" or name.startswith("mcp-") or name.endswith("-mcp"):
        return "mcp"
    if "-cli-" in f"-{name}-" or name.startswith("cli-") or name.endswith("-cli"):
        return "cli"
    return "unknown"


def _candidate_key(candidate: CaptureCandidate) -> tuple[Any, ...]:
    # The same media file can be discovered through a run directory and the
    # public catalog. Keep one candidate so the run-local evaluation, which
    # knows the media run's own status, wins over catalog-level selection.
    return (
        candidate.task_id,
        candidate.media_kind,
        str(candidate.media_path),
    )


def _merge_candidate(existing: CaptureCandidate, new: CaptureCandidate) -> CaptureCandidate:
    if new.media_rank < existing.media_rank:
        existing.media_rank = new.media_rank
        existing.capture_source = new.capture_source
    if existing.capture_manifest is None:
        existing.capture_manifest = new.capture_manifest
    if not existing.source_label:
        existing.source_label = new.source_label
    if existing.catalog_provenance is not None and new.catalog_provenance is None:
        existing.transport = new.transport
        existing.run_id = new.run_id
        existing.run_dir = new.run_dir
        existing.row = new.row
        existing.evaluation = new.evaluation
        existing.harness_evidence = new.harness_evidence
    return existing


def _discover_candidates(
    run_roots: Sequence[Path],
    task_ids: Sequence[str],
    runs: Sequence[RunRecord],
) -> tuple[list[CaptureCandidate], dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    release_ids = set(task_ids)
    run_by_dir = {run.run_dir: run for run in runs}
    candidates: dict[tuple[Any, ...], CaptureCandidate] = {}
    evidence_by_run_task: dict[tuple[str, str], dict[str, Any]] = {}
    evidence_by_task: dict[str, dict[str, Any]] = defaultdict(_empty_harness_evidence)

    for task_dir in _iter_task_dirs(run_roots, release_ids):
        task_id = task_dir.name
        run_dir = _run_dir_for_task_dir(task_dir)
        run = _find_run_for_task_dir(task_dir, run_by_dir)
        if run is not None:
            run_dir = run.run_dir
        transport = run.transport if run is not None else _infer_transport(run_dir)
        run_id = run.run_id if run is not None else run_dir.name

        evidence = _inspect_harness_dirs(task_dir, run_dir, task_id)
        key = (str(run_dir), task_id)
        merged = _merge_harness_evidence(evidence_by_run_task.get(key, _empty_harness_evidence()), evidence)
        evidence_by_run_task[key] = merged
        _merge_harness_evidence(evidence_by_task[task_id], evidence)

        capture_path = task_dir / "capture.json"
        if capture_path.is_file():
            try:
                capture = _read_json(capture_path)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping unreadable capture %s: %s", capture_path, exc)
                capture = None
            if isinstance(capture, dict):
                capture_task_id = capture.get("task_id")
                if isinstance(capture_task_id, str) and capture_task_id != task_id:
                    logger.warning("Skipping capture with task id %s in %s", capture_task_id, task_dir)
                    capture = None
                elif isinstance(capture_task_id, str) and capture_task_id not in release_ids:
                    capture = None
                if capture is None:
                    continue
                if run is None:
                    transport = _infer_transport(run_dir, capture)
                    capture_run_id = capture.get("run_id")
                    if isinstance(capture_run_id, str) and capture_run_id:
                        run_id = capture_run_id
                for candidate in _capture_media_candidates(
                    task_id=task_id,
                    task_dir=task_dir,
                    run_dir=run_dir,
                    capture_path=capture_path,
                    capture=capture,
                    transport=transport,
                    run_id=run_id,
                    run=run,
                ):
                    candidate.row = run.tasks_by_id.get(task_id) if run is not None else None
                    candidate.harness_evidence = dict(merged)
                    existing = candidates.get(_candidate_key(candidate))
                    candidates[_candidate_key(candidate)] = (
                        _merge_candidate(existing, candidate) if existing is not None else candidate
                    )

        for candidate in _direct_media_candidates(
            task_id=task_id,
            task_dir=task_dir,
            run_dir=run_dir,
            transport=transport,
            run_id=run_id,
        ):
            candidate.row = run.tasks_by_id.get(task_id) if run is not None else None
            candidate.harness_evidence = dict(merged)
            existing = candidates.get(_candidate_key(candidate))
            candidates[_candidate_key(candidate)] = (
                _merge_candidate(existing, candidate) if existing is not None else candidate
            )

    return list(candidates.values()), evidence_by_run_task, evidence_by_task


def _verification_index(
    runs: Sequence[RunRecord],
    task_ids: Sequence[str],
    release: dict[str, Any],
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    report = _load_report_module()
    evaluations: dict[tuple[str, str], dict[str, Any]] = {}
    run_data_by_transport: dict[str, list[Any]] = defaultdict(list)
    for run in runs:
        scheduled = run.config.get("task_ids")
        run_data = report.RunData(
            transport=run.transport,
            run_id=run.run_id,
            run_dir=run.run_dir,
            results_path=run.results_path,
            config=run.config,
            tasks_by_id=run.tasks_by_id,
            scheduled_ids=frozenset(item for item in scheduled if isinstance(item, str))
            if isinstance(scheduled, list)
            else frozenset(),
        )
        run_data_by_transport[run.transport].append(run_data)
        for task_id in task_ids:
            if task_id in run.tasks_by_id:
                evaluations[(str(run.run_dir), task_id)] = _evaluate_row(run, task_id, release)

    verified: dict[tuple[str, str], dict[str, Any]] = {}
    for transport, transport_runs in run_data_by_transport.items():
        for task_id in task_ids:
            row = report._transport_row(task_id, transport_runs, release)
            if row.get("verified_perfect") is True:
                run_ids = [row.get("run_id"), *(row.get("confirmation_run_ids") or [])]
                selected_ids = {run_id for run_id in run_ids if isinstance(run_id, str)}
                run_dirs = [
                    str(run.run_dir)
                    for run in transport_runs
                    if run.run_id in selected_ids and task_id in run.tasks_by_id
                ]
                verified[(task_id, transport)] = {
                    "source": "public_gate",
                    "run_ids": [run_id for run_id in run_ids if isinstance(run_id, str)],
                    "run_dirs": run_dirs,
                }
    return evaluations, verified


def _catalog_data(path: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    if path is None:
        return {}, {}
    payload = _read_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), dict):
        raise ValueError(f"catalog must contain a tasks object: {path}")
    return payload, payload["tasks"]


def _catalog_verified_for_candidate(
    catalog_tasks: dict[str, Any],
    candidate: CaptureCandidate,
) -> tuple[bool, str | None]:
    task = catalog_tasks.get(candidate.task_id)
    if not isinstance(task, dict):
        return False, None
    transports = task.get("transports")
    if not isinstance(transports, dict):
        return False, None
    row = transports.get(candidate.transport)
    if not isinstance(row, dict) or row.get("verified_perfect") is not True:
        return False, None
    selected_run_ids = [row.get("run_id"), *(row.get("confirmation_run_ids") or [])]
    if candidate.run_id not in selected_run_ids:
        return False, None
    return True, "catalog_verified_perfect"


def _add_catalog_candidates(
    catalog_path: Path | None,
    catalog_tasks: dict[str, Any],
    task_ids: Sequence[str],
    candidates: dict[tuple[Any, ...], CaptureCandidate],
    runs: Sequence[RunRecord],
    evidence_by_run_task: dict[tuple[str, str], dict[str, Any]],
) -> list[str]:
    if catalog_path is None:
        return []
    rejected: list[str] = []
    bases = [catalog_path.parent, Path.cwd(), REPO]
    run_by_id: dict[str, list[RunRecord]] = defaultdict(list)
    for run in runs:
        run_by_id[run.run_id].append(run)
    for task_id in task_ids:
        task = catalog_tasks.get(task_id)
        if not isinstance(task, dict):
            continue
        catalog_transport = task.get("media_transport") if task.get("media_transport") in TRANSPORTS else "unknown"
        catalog_run_id = task.get("media_run_id") if isinstance(task.get("media_run_id"), str) else "catalog"
        matching_runs = [
            run
            for run in run_by_id.get(catalog_run_id, [])
            if task_id in run.tasks_by_id and run.transport == catalog_transport
        ]
        provenance = {
            "catalog": _display_path(catalog_path),
            "media_run_id": catalog_run_id,
            "media_transport": catalog_transport,
            "media_source": task.get("media_source"),
            "result_path": None,
            "run_results_path": None,
        }
        media_specs = (("video", task.get("video")), ("frames", task.get("frames")))
        for media_kind, raw in media_specs:
            if media_kind == "video":
                media = _resolve_existing(raw, bases, expect="file")
                valid = media is not None and media.suffix.lower() in VIDEO_SUFFIXES
            else:
                media = _resolve_existing(raw, bases, expect="directory")
                valid = media is not None and _has_images(media)
            if not valid or media is None:
                continue
            if media_kind == "frames" and _is_still_directory(media):
                rejected.append(f"{task_id}: catalog still-frame directory is not video: {media}")
                continue
            run = next((item for item in matching_runs if media.is_relative_to(item.run_dir)), None)
            transport = run.transport if run is not None else catalog_transport
            run_id = run.run_id if run is not None else catalog_run_id
            run_dir = run.run_dir if run is not None else catalog_path.parent
            is_harness_video = media_kind == "frames" and media.name.lower() == "harness-video"
            candidate = CaptureCandidate(
                task_id=task_id,
                transport=transport,
                run_id=run_id,
                run_dir=run_dir,
                media_kind=media_kind,
                media_path=media,
                capture_source="harness_video" if is_harness_video else "catalog_media",
                media_rank=2 if is_harness_video else (0 if media_kind == "video" else 1),
                capture_manifest=catalog_path,
                source_label=str(task.get("label") or ""),
                score=None,
                duration=None,
                valid_perfect=False,
                verified_perfect=False,
                verification_source=None,
                claim_status="unresolved",
                score_provenance={
                    "run_id": run_id,
                    "transport": transport,
                    "score": None,
                    "claim_status": "unresolved",
                    "verified_perfect": False,
                    "result_path": None,
                    "run_results_path": None,
                    "source": "catalog",
                },
                harness_evidence=dict(evidence_by_run_task.get((str(run_dir), task_id), _empty_harness_evidence())),
                catalog_provenance=provenance,
            )
            existing = candidates.get(_candidate_key(candidate))
            candidates[_candidate_key(candidate)] = (
                _merge_candidate(existing, candidate) if existing is not None else candidate
            )
    return rejected


def _candidate_sort_key(candidate: CaptureCandidate) -> tuple[Any, ...]:
    score = candidate.score if isinstance(candidate.score, (int, float)) else -1.0
    duration = candidate.duration if isinstance(candidate.duration, (int, float)) else math.inf
    return (
        0 if candidate.verified_perfect else 1,
        -float(score),
        float(duration),
        _transport_rank(candidate.transport),
        candidate.media_rank,
        candidate.run_id,
        str(candidate.media_path),
        str(candidate.run_dir),
    )


def _status_label(candidate: CaptureCandidate) -> str:
    if candidate.verified_perfect:
        return "VERIFIED PERFECT"
    if candidate.valid_perfect:
        return "PERFECT SCORE - PENDING CONFIRMATION"
    if candidate.claim_status == "scored" and candidate.score is not None:
        return "SCORED"
    if candidate.claim_status == "unjudged":
        return "UNJUDGED CAPTURE"
    if candidate.claim_status in {"error", "judge_error", "unresolved", "running"}:
        return candidate.claim_status.upper().replace("_", " ")
    return "UNVERIFIED CAPTURE"


def _media_label(candidate: CaptureCandidate) -> str:
    return {
        "record_run_video": "RECORDED VIDEO",
        "record_run_frames": "RECORDED FRAMES",
        "run_directory_video": "RECORDED VIDEO",
        "run_directory_frames": "RECORDED FRAMES",
        "harness_video": "INDEPENDENT HARNESS FRAMES",
        "catalog_media": "CATALOG CAPTURE",
    }.get(candidate.capture_source, "AGENT CAPTURE")


def _score_provenance_for_candidate(candidate: CaptureCandidate) -> dict[str, Any]:
    if candidate.score_provenance:
        return candidate.score_provenance
    evaluation = candidate.evaluation
    return {
        "run_id": candidate.run_id,
        "transport": candidate.transport,
        "score": candidate.score,
        "claim_status": candidate.claim_status,
        "verified_perfect": candidate.verified_perfect,
        "verification_source": candidate.verification_source,
        "valid_perfect": candidate.valid_perfect,
        "result_path": evaluation.get("task_result_path"),
        "run_results_path": evaluation.get("results_path"),
        "agent_model": evaluation.get("agent_model"),
        "judge_model": evaluation.get("judge_model"),
        "judge_fallback": evaluation.get("judge_fallback"),
        "harness_capture": evaluation.get("harness_capture"),
        "judge_schema_repaired": evaluation.get("judge_schema_repaired"),
        "duration": candidate.duration,
        "source": "run_results" if evaluation else "capture_only",
    }


def _capture_entry(candidate: CaptureCandidate, title: str) -> dict[str, Any]:
    status = _status_label(candidate)
    media = _media_label(candidate)
    label = f"{status} - {media} - {candidate.transport.upper()} - {candidate.run_id}"
    display_score = candidate.score if candidate.verified_perfect else None
    entry: dict[str, Any] = {
        "task_id": candidate.task_id,
        "title": title,
        "score": display_score,
        "selected_run_score": candidate.score,
        "label": label,
        "capture_kind": candidate.media_kind,
        "capture_source": candidate.capture_source,
        "media_transport": candidate.transport,
        "media_run_id": candidate.run_id,
        "verified_perfect": candidate.verified_perfect,
        "claim_status": candidate.claim_status,
        "score_provenance": _score_provenance_for_candidate(candidate),
        "capture_provenance": {
            "capture_manifest": _display_path(candidate.capture_manifest)
            if candidate.capture_manifest is not None
            else None,
            "source_label": candidate.source_label,
            "media_path": str(candidate.media_path),
            "media_kind": candidate.media_kind,
            "capture_source": candidate.capture_source,
            "catalog": candidate.catalog_provenance,
        },
        "independent_harness": {
            **candidate.harness_evidence,
            "used_as_video": False,
            "note": "Harness screenshots are independent evidence and are never montage media.",
        },
    }
    if candidate.media_kind == "video":
        entry["video"] = str(candidate.media_path)
    else:
        entry["frames"] = str(candidate.media_path)
    return entry


def _best_score_evaluation(
    task_id: str,
    runs: Sequence[RunRecord],
    evaluations: dict[tuple[str, str], dict[str, Any]],
    verified: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    choices: list[dict[str, Any]] = []
    for run in runs:
        evaluation = evaluations.get((str(run.run_dir), task_id))
        if evaluation is None:
            continue
        item = dict(evaluation)
        verification = verified.get((task_id, run.transport))
        item["verified_perfect"] = bool(
            evaluation["valid_perfect"] and verification is not None and run.run_id in verification["run_ids"]
        )
        if item["verified_perfect"]:
            item["status"] = "verified_perfect"
        choices.append(item)
    if not choices:
        return None

    def key(item: dict[str, Any]) -> tuple[Any, ...]:
        score = item.get("publishable_score")
        score_value = float(score) if isinstance(score, (int, float)) else -1.0
        duration = item.get("duration")
        duration_value = float(duration) if isinstance(duration, (int, float)) else math.inf
        if item["verified_perfect"]:
            rank = 0
        elif item["valid_perfect"]:
            rank = 1
        elif item.get("publishable_score") is not None:
            rank = 2
        else:
            rank = 3
        return (
            rank,
            -score_value,
            duration_value,
            _transport_rank(item.get("transport")),
            str(item.get("run_id") or ""),
        )

    return min(choices, key=key)


def _title_card_entry(
    task_id: str,
    title: str,
    score_evaluation: dict[str, Any] | None,
    evidence: dict[str, Any],
    catalog_task: dict[str, Any] | None,
) -> dict[str, Any]:
    score = score_evaluation.get("publishable_score") if score_evaluation else None
    claim_status = str(score_evaluation.get("status") or "unresolved") if score_evaluation else "unresolved"
    score_provenance: dict[str, Any] = {
        "run_id": score_evaluation.get("run_id") if score_evaluation else None,
        "transport": score_evaluation.get("transport") if score_evaluation else None,
        "score": score,
        "claim_status": claim_status,
        "verified_perfect": bool(score_evaluation and score_evaluation.get("verified_perfect")),
        "result_path": score_evaluation.get("task_result_path") if score_evaluation else None,
        "run_results_path": score_evaluation.get("results_path") if score_evaluation else None,
        "source": "run_results" if score_evaluation else "none",
    }
    if isinstance(catalog_task, dict):
        catalog_rows: list[tuple[str, dict[str, Any]]] = []
        transports = catalog_task.get("transports")
        if isinstance(transports, dict):
            catalog_rows = [(transport, row) for transport, row in transports.items() if isinstance(row, dict)]

        def catalog_row_key(item: tuple[str, dict[str, Any]]) -> tuple[Any, ...]:
            transport, row = item
            row_score = _number(row.get("publishable_score"))
            if row_score is None:
                row_score = _number(row.get("final_score"))
            duration = _number(row.get("duration"))
            return (
                0 if row.get("verified_perfect") is True else 1,
                -float(row_score) if row_score is not None else 1.0,
                float(duration) if duration is not None else math.inf,
                _transport_rank(transport),
            )

        best_catalog_row = min(catalog_rows, key=catalog_row_key) if catalog_rows else None
        catalog_score = _number(catalog_task.get("score"))
        catalog_claim_status = claim_status
        catalog_verified = False
        catalog_run_id = catalog_task.get("media_run_id")
        catalog_transport = catalog_task.get("media_transport")
        catalog_result_path = None
        catalog_results_path = None
        if best_catalog_row is not None:
            row_transport, row = best_catalog_row
            row_score = _number(row.get("publishable_score"))
            if row_score is None:
                row_score = _number(row.get("final_score"))
            if catalog_score is None:
                catalog_score = row_score
            catalog_verified = row.get("verified_perfect") is True
            if catalog_verified:
                catalog_claim_status = "verified_perfect"
            elif isinstance(row.get("status"), str) and row["status"]:
                catalog_claim_status = row["status"]
            catalog_run_id = row.get("run_id") or catalog_run_id
            catalog_transport = row_transport
            catalog_result_path = row.get("result_path")
            catalog_results_path = row.get("run_results_path")
        if catalog_score is not None and (score is None or float(catalog_score) > float(score)):
            score = catalog_score
            claim_status = catalog_claim_status
            score_provenance = {
                "run_id": catalog_run_id,
                "transport": catalog_transport,
                "score": catalog_score,
                "claim_status": claim_status,
                "verified_perfect": catalog_verified,
                "result_path": catalog_result_path,
                "run_results_path": catalog_results_path,
                "source": "catalog",
            }
        elif catalog_verified and score == 100:
            claim_status = "verified_perfect"
            score_provenance["claim_status"] = claim_status
            score_provenance["verified_perfect"] = True
            score_provenance["catalog_verified_perfect"] = True
    verified_perfect = claim_status == "verified_perfect" and score == 100
    display_score = score if verified_perfect else None
    harness_found = bool(evidence.get("screenshots") or evidence.get("harness_video"))
    return {
        "task_id": task_id,
        "title": title,
        "title_card": True,
        "capture_kind": "title_card",
        # A title card has no agent footage. Never present an unverified
        # selected-run score as though it were an achieved result. The exact
        # selected-run value remains available in score_provenance.
        "score": display_score,
        "selected_run_score": score,
        "label": f"{TITLE_CARD_PREFIX} {task_id}",
        "claim_status": claim_status,
        "score_provenance": score_provenance,
        "capture_provenance": {
            "capture_source": "none",
            "reason": "only_independent_harness_stills" if harness_found else "no_real_agent_recording",
            "harness_screenshots_are_not_video": True,
        },
        "independent_harness": {
            **evidence,
            "used_as_video": False,
            "note": "Harness screenshots are independent evidence and are never montage media.",
        },
    }


def _resolve_demo_path(value: Path, run_roots: Sequence[Path]) -> DemoMedia:
    raw = value.expanduser()
    bases = [Path.cwd(), *(root.parent if root.is_file() else root for root in run_roots)]

    def from_file(path: Path) -> DemoMedia:
        resolved = path.resolve()
        if resolved.suffix.lower() == ".json":
            capture = _read_json(resolved)
            if not isinstance(capture, dict):
                raise ValueError(f"input demo capture must be a JSON object: {resolved}")
            capture_bases = [resolved.parent, *bases]
            video = _resolve_existing(capture.get("video"), capture_bases, expect="file")
            if video is not None and video.suffix.lower() in VIDEO_SUFFIXES:
                return DemoMedia("video", video, resolved)
            frames_value = capture.get("frames_dir") if isinstance(capture.get("frames_dir"), str) else None
            if frames_value is None and isinstance(capture.get("frames"), str):
                frames_value = capture["frames"]
            frames = _resolve_existing(frames_value, capture_bases, expect="directory")
            if frames is not None and _has_images(frames) and not _is_still_directory(frames):
                return DemoMedia("frames", frames, resolved)
            raise ValueError(f"input demo capture has no existing video or frame directory: {resolved}")
        if resolved.suffix.lower() in VIDEO_SUFFIXES:
            return DemoMedia("video", resolved, resolved)
        raise ValueError(f"input demo file must be a video or capture.json: {resolved}")

    if raw.is_file():
        return from_file(raw)
    if not raw.is_dir():
        relative_file = _resolve_existing(str(raw), bases, expect="file")
        if relative_file is not None:
            return from_file(relative_file)
    directory = raw.resolve() if raw.is_dir() else _resolve_existing(str(raw), bases, expect="directory")
    if directory is None:
        raise ValueError(f"input demo path does not exist: {value}")
    capture_path = directory / "capture.json"
    if capture_path.is_file():
        return from_file(capture_path)
    if _has_images(directory) and not _is_still_directory(directory):
        return DemoMedia("frames", directory, directory)
    raise ValueError(f"input demo directory has no image frames: {directory}")


def _discover_demo(run_roots: Sequence[Path]) -> DemoMedia | None:
    found: dict[str, Path] = {}
    for root in run_roots:
        root = root.expanduser()
        base = root.parent if root.is_file() else root
        if not base.is_dir():
            continue
        if _is_deterministic_fixture_dir(base.name):
            found[str(base.resolve())] = base.resolve()
        for dirpath, dirnames, _filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(
                name for name in dirnames if name not in PRUNED_DIRECTORY_NAMES or _is_deterministic_fixture_dir(name)
            )
            current = Path(dirpath)
            if _is_deterministic_fixture_dir(current.name):
                found[str(current.resolve())] = current.resolve()
    for path in [found[key] for key in sorted(found)]:
        for candidate in (path, path / "harness-video", path / "frames"):
            if not candidate.exists():
                continue
            try:
                return _resolve_demo_path(candidate, run_roots)
            except ValueError:
                continue
    return None


def _demo_entry(demo: DemoMedia) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "title": "Deterministic input overlay demonstration",
        "label": "Deterministic input overlay demo - non-agent footage",
        "deterministic": True,
        "agent_footage": False,
        "source": _display_path(demo.source),
        "capture_kind": demo.media_kind,
    }
    if demo.media_kind == "video":
        entry["video"] = str(demo.media_path)
    else:
        entry["frames"] = str(demo.media_path)
    return entry


def _validate_manifest(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate all-ID coverage, truthful media claims, and montage compatibility."""
    task_ids = payload["task_ids"]
    tasks = payload["tasks"]
    if len(task_ids) != EXPECTED_TASK_COUNT or len(set(task_ids)) != EXPECTED_TASK_COUNT:
        raise ValueError("capture manifest must contain exactly 100 unique release IDs")
    if list(tasks) != list(task_ids) or len(tasks) != EXPECTED_TASK_COUNT:
        raise ValueError("capture manifest tasks must match release IDs exactly once and in order")

    capture_count = 0
    title_count = 0
    for task_id in task_ids:
        entry = tasks[task_id]
        if entry.get("title_card") or entry.get("capture_kind") == "title_card":
            title_count += 1
            if any(entry.get(key) for key in MEDIA_KEYS):
                raise ValueError(f"{task_id}: title card cannot contain media")
            if entry.get("label") != f"{TITLE_CARD_PREFIX} {task_id}":
                raise ValueError(f"{task_id}: title card label must state NO AGENT CAPTURE")
            if entry.get("score") is not None and not (
                entry.get("claim_status") == "verified_perfect"
                and entry.get("score") == 100
                and entry.get("score_provenance", {}).get("verified_perfect") is True
            ):
                raise ValueError(f"{task_id}: title card score requires verified-perfect evidence")
            if entry.get("independent_harness", {}).get("used_as_video") is not False:
                raise ValueError(f"{task_id}: harness stills must not be marked as video")
            continue
        capture_count += 1
        media_kind = entry.get("capture_kind")
        media_value = entry.get("video") if media_kind == "video" else entry.get("frames")
        if media_kind not in {"video", "frames"} or not isinstance(media_value, str):
            raise ValueError(f"{task_id}: capture entry requires one real media path")
        media_path = Path(media_value)
        if not media_path.is_absolute() or not media_path.exists():
            raise ValueError(f"{task_id}: capture media must be an existing absolute path")
        if media_kind == "frames" and _is_still_directory(media_path):
            raise ValueError(f"{task_id}: independent still screenshots cannot be montage frames")
        if entry.get("capture_source") in {"harness_screenshots", "agent_screenshots"}:
            raise ValueError(f"{task_id}: still screenshots cannot be claimed as a capture")
        if entry.get("verified_perfect") is True:
            provenance = entry.get("score_provenance")
            if not (
                entry.get("claim_status") == "verified_perfect"
                and entry.get("score") == 100
                and isinstance(provenance, dict)
                and provenance.get("verified_perfect") is True
                and provenance.get("run_id") == entry.get("media_run_id")
            ):
                raise ValueError(f"{task_id}: verified capture label requires matching run provenance")
        elif entry.get("score") is not None:
            raise ValueError(f"{task_id}: unverified capture cannot display a score")
        if entry.get("independent_harness", {}).get("used_as_video") is not False:
            raise ValueError(f"{task_id}: harness evidence must not be marked as video")

    demo = payload.get("input_demo")
    if not isinstance(demo, dict) or demo.get("agent_footage") is not False:
        raise ValueError("input_demo must be explicitly marked as non-agent footage")
    if not (demo.get("video") or demo.get("frames")):
        raise ValueError("input_demo requires real deterministic media")

    montage = _load_montage_module()
    manifest = montage.Manifest(
        tasks=tasks,
        input_demo=demo,
        title=str(payload.get("title") or "OpenBrowser Odysseys2"),
        task_ids=list(task_ids),
    )
    expected = montage.resolve_expected_ids(manifest)
    segments = montage.plan_segments(manifest, expected)
    if len(segments) != EXPECTED_TASK_COUNT + 1:
        raise ValueError("montage must contain 100 task segments and one input demo")
    if sum(segment.frames for segment in segments) != montage.MAX_FRAMES:
        raise ValueError("montage frame budget does not match build_montage.py")
    if segments[-1].role != "demo" or "NOT AGENT-RUN FOOTAGE" not in segments[-1].label:
        raise ValueError("input demo must be labeled NOT AGENT-RUN FOOTAGE")
    for segment in segments[:-1]:
        if segment.kind == "title" and "NO AGENT CAPTURE" not in segment.label:
            raise ValueError(f"{segment.task_id}: title card lost its no-capture label")
    return {
        "task_count": len(task_ids),
        "capture_tasks": capture_count,
        "title_cards": title_count,
        "montage_segments": len(segments),
        "montage_frames": sum(segment.frames for segment in segments),
    }


def build_capture_manifest(
    run_roots: Sequence[str | Path] | str | Path,
    *,
    release_root: str | Path = DEFAULT_RELEASE_ROOT,
    output: str | Path,
    input_demo: str | Path | None = None,
    catalog: str | Path | None = None,
    allow_unpinned_release: bool = False,
) -> dict[str, Any]:
    """Build, validate, and write the deterministic montage manifest."""
    if isinstance(run_roots, (str, Path)):
        run_roots = [run_roots]
    roots_by_path: dict[str, Path] = {}
    for root in run_roots:
        path = Path(root).expanduser()
        roots_by_path[str(path.resolve())] = path
    roots = [roots_by_path[key] for key in sorted(roots_by_path)]
    if not roots:
        raise ValueError("at least one run root is required")
    for root in roots:
        if not root.exists():
            raise ValueError(f"run root does not exist: {root}")

    task_ids, titles, task_file_sha256 = _load_release(release_root)
    runs = _discover_runs(roots)

    catalog_path = Path(catalog).expanduser().resolve() if catalog is not None else None
    _catalog_payload, catalog_tasks = _catalog_data(catalog_path)
    report = _load_report_module()
    release = report._load_release(Path(release_root), allow_unpinned=allow_unpinned_release)
    evaluations, verified = _verification_index(runs, task_ids, release)
    candidates_list, evidence_by_run_task, evidence_by_task = _discover_candidates(roots, task_ids, runs)
    if not runs and not candidates_list:
        raise ValueError("no Odysseys2 run results or real captures found under the supplied run roots")
    candidates = {_candidate_key(candidate): candidate for candidate in candidates_list}
    rejected_catalog_stills = _add_catalog_candidates(
        catalog_path, catalog_tasks, task_ids, candidates, runs, evidence_by_run_task
    )

    by_task: dict[str, list[CaptureCandidate]] = defaultdict(list)
    for candidate in candidates.values():
        if candidate.task_id not in set(task_ids):
            continue
        run_eval = evaluations.get((str(candidate.run_dir), candidate.task_id))
        if run_eval is not None:
            candidate.evaluation = run_eval
            candidate.score = run_eval.get("publishable_score")
            candidate.duration = run_eval.get("duration")
            candidate.valid_perfect = bool(run_eval.get("valid_perfect"))
            candidate.claim_status = str(run_eval.get("status") or "unresolved")
            verification = verified.get((candidate.task_id, candidate.transport))
            if (
                candidate.valid_perfect
                and verification is not None
                and candidate.run_id in verification["run_ids"]
                and str(candidate.run_dir) in verification.get("run_dirs", [])
            ):
                candidate.verified_perfect = True
                candidate.verification_source = verification["source"]
                candidate.claim_status = "verified_perfect"
            elif candidate.valid_perfect:
                candidate.claim_status = "pending_confirmation"
        elif candidate.evaluation:
            candidate.score = candidate.evaluation.get("publishable_score")
            candidate.duration = candidate.evaluation.get("duration")
        if not candidate.harness_evidence:
            candidate.harness_evidence = dict(
                evidence_by_run_task.get(
                    (str(candidate.run_dir), candidate.task_id),
                    evidence_by_task.get(candidate.task_id, _empty_harness_evidence()),
                )
            )
        by_task[candidate.task_id].append(candidate)

    tasks: dict[str, dict[str, Any]] = {}
    verified_capture_count = 0
    for task_id in task_ids:
        task_candidates = by_task.get(task_id, [])
        if task_candidates:
            selected = min(task_candidates, key=_candidate_sort_key)
            tasks[task_id] = _capture_entry(selected, titles[task_id])
            if selected.verified_perfect:
                verified_capture_count += 1
        else:
            score_evaluation = _best_score_evaluation(task_id, runs, evaluations, verified)
            tasks[task_id] = _title_card_entry(
                task_id,
                titles[task_id],
                score_evaluation,
                evidence_by_task.get(task_id, _empty_harness_evidence()),
                catalog_tasks.get(task_id) if isinstance(catalog_tasks.get(task_id), dict) else None,
            )

    if input_demo is not None:
        demo_media = _resolve_demo_path(Path(input_demo), roots)
    else:
        demo_media = _discover_demo(roots)
        if demo_media is None:
            raise ValueError("deterministic input demo not found under run roots; pass --input-demo explicitly")
    demo_entry = _demo_entry(demo_media)

    capture_sources = [entry.get("capture_source") for entry in tasks.values() if not entry.get("title_card")]
    harness_still_only = sum(
        1
        for entry in tasks.values()
        if entry.get("title_card")
        and entry.get("capture_provenance", {}).get("reason") == "only_independent_harness_stills"
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "odysseys2_capture_manifest",
        "title": "OpenBrowser Odysseys2 - all 100 tasks",
        "task_count": EXPECTED_TASK_COUNT,
        "task_ids": task_ids,
        "release": {
            "task_file_sha256": task_file_sha256,
            "task_count": len(task_ids),
        },
        "tasks": tasks,
        "input_demo": demo_entry,
        "metadata": {
            "task_count": EXPECTED_TASK_COUNT,
            "run_count": len(runs),
            "capture_candidate_count": len(candidates),
            "capture_tasks": len(capture_sources),
            "video_capture_tasks": sum(1 for entry in tasks.values() if entry.get("capture_kind") == "video"),
            "frame_capture_tasks": sum(1 for entry in tasks.values() if entry.get("capture_kind") == "frames"),
            "record_run_capture_tasks": sum(
                1 for source in capture_sources if source in {"record_run_video", "record_run_frames"}
            ),
            "harness_video_tasks": sum(1 for source in capture_sources if source == "harness_video"),
            "verified_perfect_captures": verified_capture_count,
            "title_cards": EXPECTED_TASK_COUNT - len(capture_sources),
            "independent_harness_screenshot_tasks": sum(
                1 for task_id in task_ids if evidence_by_task.get(task_id, {}).get("screenshots")
            ),
            "harness_still_only_title_cards": harness_still_only,
            "rejected_catalog_stills": rejected_catalog_stills,
            "selection_priority": [
                "verified_perfect_capture",
                "real_agent_capture",
                "explicit_title_card",
            ],
            "harness_screenshots_used_as_video": False,
            "input_demo_agent_footage": False,
            "video_is_time_lapse": True,
            "task_runs_limited_by_video_length": False,
            "montage_max_seconds": 60,
            "score_label_policy": "Scores are post-production labels from saved result rows.",
            "catalog": _display_path(catalog_path) if catalog_path is not None else None,
        },
    }
    validation = _validate_manifest(payload)
    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "Wrote capture manifest with %d captures and %d title cards to %s",
        validation["capture_tasks"],
        validation["title_cards"],
        output_path,
    )
    return {
        "output_path": str(output_path),
        "manifest": payload,
        "validation": validation,
    }


def build_manifest(
    run_roots: Sequence[str | Path] | str | Path,
    *,
    release_root: str | Path = DEFAULT_RELEASE_ROOT,
    output: str | Path,
    input_demo: str | Path | None = None,
    catalog: str | Path | None = None,
) -> dict[str, Any]:
    """Compatibility alias used by callers that name the artifact a manifest."""
    return build_capture_manifest(
        run_roots,
        release_root=release_root,
        output=output,
        input_demo=input_demo,
        catalog=catalog,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_root_args",
        nargs="*",
        metavar="RUN_ROOT",
        help="Optional positional run directories. --run-root is equivalent.",
    )
    parser.add_argument(
        "--run-root",
        "--run-dir",
        dest="run_roots",
        action="append",
        nargs="+",
        default=[],
        help="Run directory or parent directory to scan. Repeat or pass multiple paths.",
    )
    parser.add_argument(
        "--release-root",
        "--benchmark-root",
        dest="release_root",
        type=Path,
        default=DEFAULT_RELEASE_ROOT,
        help="Odysseys2 release directory containing odysseys2-tasks.json.",
    )
    parser.add_argument(
        "--input-demo",
        type=Path,
        default=None,
        help="Deterministic fixture video, frame directory, task directory, or capture.json.",
    )
    parser.add_argument(
        "--catalog",
        "--public-report",
        "--full-catalog",
        dest="catalog",
        type=Path,
        default=None,
        help="Optional full-catalog or public manifest used for verified score provenance.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output montage manifest JSON path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    run_roots = [Path(value) for value in args.run_root_args]
    run_roots.extend(Path(value) for group in args.run_roots for value in group)
    if not run_roots:
        print("error: at least one run root is required", file=sys.stderr)
        return 2
    try:
        result = build_capture_manifest(
            run_roots,
            release_root=args.release_root,
            output=args.out,
            input_demo=args.input_demo,
            catalog=args.catalog,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "output": result["output_path"],
                **result["validation"],
                "title_cards": result["manifest"]["metadata"]["title_cards"],
                "verified_perfect_captures": result["manifest"]["metadata"]["verified_perfect_captures"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
