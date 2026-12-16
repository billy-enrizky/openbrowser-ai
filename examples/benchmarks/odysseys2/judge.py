"""Independent Odysseys2 findings judge.

The judge builds the released ``judge-prompt.txt`` byte-for-byte as the system
text, runs one fresh read-only Codex CLI subagent, validates exactly one
finding per rubric item in rubric order, and applies the released deterministic
score policy. There is no fallback model: a failed judge run raises.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("openbrowser.odysseys2.judge")

JUDGE_PROMPT_FILENAME = "judge-prompt.txt"
EXPECTED_JUDGE_PROMPT_SHA256 = "fc10c11068d0189a45b565a456260981ca7d6d757369b997bf20a5b543eec0d3"
MAX_IMAGE_ATTACHMENTS = 20
MAX_IMAGE_BYTES = 8_000_000
MAX_STEP_CHARS = 12_000
MAX_TRAJECTORY_CHARS = 400_000
MAX_OUTPUT_CHARS = 200_000
MAX_FINAL_RESULT_CHARS = 100_000
MAX_JUDGE_PROMPT_CHARS = 650_000
CODEX_INPUT_CHARACTER_LIMIT = 1_048_576
REDUCED_TRAJECTORY_CHARS = 200_000
REDUCED_OUTPUT_CHARS = 100_000
REDUCED_FINAL_RESULT_CHARS = 50_000
MIN_TRAJECTORY_CHARS = 100_000
MIN_OUTPUT_CHARS = 50_000
JUDGE_MAX_ATTEMPTS = 2
LARGE_PROMPT_CHARACTER_THRESHOLD = 250_000
LARGE_PROMPT_MIN_TIMEOUT_SECONDS = 900
STATUSES = ("met", "violated", "not_assessable")
NOT_ASSESSABLE_REASONS = ("missing_evidence", "absent_scope")
OUTPUT_INSTRUCTIONS = (
    "Return exactly one JSON object matching the output schema. Do not run tools. "
    "Report exactly one finding per rubric item, in rubric order. "
    "Set item_id to the exact rubric ID only, such as R1, with no name or punctuation. "
    "For met and violated findings, not_assessable_reason MUST be null. "
    "For not_assessable findings, not_assessable_reason MUST be missing_evidence or absent_scope. "
    "Do not infer that a final artifact retained an error from an earlier draft when the final "
    "artifact or its correction log is not visible. If the final evidence needed to decide an "
    "item is unavailable, mark that finding not_assessable with reason missing_evidence. "
    "Be concise: agent_task_reading at most 100 words, each finding evidence at most 80 words, "
    "observations at most 5 items of 40 words each, and flag_notes at most 40 words. "
    "Cite step numbers and short values instead of long quotations."
)


class JudgeValidationError(ValueError):
    """The judge response does not match the rubric contract."""


def _load_bu_module():
    """Import the BU Bench Codex runner without editing it."""
    path = Path(__file__).resolve().parents[1] / "bu_bench_v2" / "run_codex_eval.py"
    spec = importlib.util.spec_from_file_location("openbrowser_bu_bench_v2_run_codex_eval", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import BU Bench helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bu = _load_bu_module()


def judge_prompt_path(benchmark_root: Path | str) -> Path:
    return Path(benchmark_root).expanduser().resolve() / JUDGE_PROMPT_FILENAME


def load_judge_prompt(benchmark_root: Path | str) -> str:
    """Return the released system prompt exactly as stored."""
    return judge_prompt_path(benchmark_root).read_text(encoding="utf-8")


def judge_prompt_sha256(benchmark_root: Path | str) -> str:
    return hashlib.sha256(judge_prompt_path(benchmark_root).read_bytes()).hexdigest()


def _task_instruction(task: dict) -> str:
    return str(task.get("instruction") or task.get("confirmed_task") or task.get("task") or "")


def _task_website(task: dict) -> str:
    return str(task.get("website") or task.get("start_url") or "No website provided")


def _rubric(task: dict) -> list[dict]:
    rubric = task.get("rubric") or []
    if not isinstance(rubric, list):
        raise JudgeValidationError("task rubric must be a list")
    return [item for item in rubric if isinstance(item, dict)]


def _rubric_item_id(item: dict, index: int) -> str:
    return str(item.get("id") or item.get("item_id") or f"R{index}")


def render_rubric(rubric: list[dict]) -> str:
    blocks: list[str] = []
    for index, item in enumerate(rubric, start=1):
        item_id = _rubric_item_id(item, index)
        name = str(item.get("name") or item.get("item_name") or "")
        requirement = str(item.get("requirement") or item.get("description") or "")
        weight = item.get("weight", 1)
        blocks.append(f"[{item_id}] {name}\n{requirement}\nWeight: {weight}")
    return "\n\n".join(blocks)


def _clip_middle(text: str, limit: int = MAX_STEP_CHARS) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    marker = f"\n...[omitted {0:010d} chars]...\n"
    keep = limit - len(marker)
    if keep < 2:
        return text[:limit]
    omitted = len(text) - keep
    marker = f"\n...[omitted {omitted:010d} chars]...\n"
    head = keep // 2
    return text[:head] + marker + text[-(keep - head) :]


def _step_text(step: Any) -> str:
    if isinstance(step, str):
        return step
    if isinstance(step, dict):
        for key in ("text", "step", "action", "summary"):
            value = step.get(key)
            if isinstance(value, str) and value:
                return value
        return json.dumps(step, default=str, ensure_ascii=False)
    return str(step)


def render_trajectory(trace: dict, *, limit: int = MAX_TRAJECTORY_CHARS) -> str:
    steps = trace.get("agent_steps")
    if steps is None:
        steps = trace.get("steps")
    if steps is None:
        steps = trace.get("trajectory")
    if steps is None:
        steps = []
    if isinstance(steps, str):
        if "[step " in steps:
            return steps
        steps = [line for line in steps.splitlines() if line.strip()]
    lines = [f"[step {index}] {_clip_middle(_step_text(step))}" for index, step in enumerate(steps, start=1)]
    return _clip_middle("\n".join(lines), limit)


def _final_result(trace: dict) -> str:
    for key in ("final_result", "final_response", "final_message", "final_answer"):
        value = trace.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def render_output_files(trace: dict, *, limit: int = MAX_OUTPUT_CHARS) -> str:
    value = trace.get("output_files_text")
    if value is None:
        value = trace.get("output_files")
    if value is None:
        return "No output files."
    if isinstance(value, str):
        return _clip_middle(value, limit) if value else "No output files."
    if isinstance(value, dict):
        parts = [f"--- {name} ---\n{text}" for name, text in value.items()]
        return _clip_middle("\n\n".join(parts), limit) if parts else "No output files."
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            if isinstance(item, dict):
                name = item.get("path") or item.get("name") or "output"
                content = item.get("content")
                if content is None and item.get("path"):
                    content = _read_text_file(Path(str(item["path"])))
                parts.append(f"--- {name} ---\n{content if content is not None else ''}")
            else:
                parts.append(str(item))
        return _clip_middle("\n\n".join(parts), limit) if parts else "No output files."
    return _clip_middle(str(value), limit)


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"[could not read {path.name}: {type(exc).__name__}: {exc}]"


def _total_file_size(paths: list[str]) -> int:
    total = 0
    for value in paths:
        try:
            total += Path(value).stat().st_size
        except OSError:
            continue
    return total


def _image_suffix(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"GIF8"):
        return ".gif"
    return ".png"


def _decode_image(value: str) -> bytes:
    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    return base64.b64decode(value)


def _screenshot_entries(trace: dict) -> list[Any]:
    for key in ("screenshots", "screenshots_b64", "screenshot_paths", "images"):
        value = trace.get(key)
        if isinstance(value, list) and value:
            return value
    return []


def _screenshot_step(entry: dict, path: Path | None) -> int | str | None:
    for key in ("step", "step_number", "step_index"):
        value = entry.get(key)
        if isinstance(value, (int, str)) and str(value) != "":
            return value
    if path is not None:
        match = re.search(r"step[-_ ]?(\d+)", path.name, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _screenshot_payload(entry: Any) -> tuple[bytes | None, int | str | None, str | None, str | None]:
    """Return image bytes, step, explicit label, and a skip note."""
    if isinstance(entry, bytes):
        return entry, None, None, None
    if isinstance(entry, str):
        if entry.startswith("data:") or len(entry) > 4096:
            try:
                return _decode_image(entry), None, None, None
            except (binascii.Error, ValueError) as exc:
                return None, None, None, f"Screenshot could not be decoded: {exc}"
        path = Path(entry).expanduser()
        if path.is_file():
            try:
                return path.read_bytes(), None, None, None
            except OSError as exc:
                return None, None, None, f"Screenshot {path.name} could not be read: {exc}"
        try:
            return _decode_image(entry), None, None, None
        except (binascii.Error, ValueError) as exc:
            return None, None, None, f"Screenshot could not be decoded: {exc}"
    if isinstance(entry, dict):
        step = _screenshot_step(entry, None)
        label = entry.get("label") if isinstance(entry.get("label"), str) else None
        raw_path = entry.get("path") or entry.get("file")
        if raw_path:
            path = Path(str(raw_path)).expanduser()
            step = _screenshot_step(entry, path)
            try:
                return path.read_bytes(), step, label, None
            except OSError as exc:
                return None, step, label, f"Screenshot {path.name} could not be read: {exc}"
        for key in ("b64", "base64", "image_b64", "data", "bytes"):
            value = entry.get(key)
            if isinstance(value, bytes):
                return value, step, label, None
            if isinstance(value, str) and value:
                try:
                    return _decode_image(value), step, label, None
                except (binascii.Error, ValueError) as exc:
                    return None, step, label, f"Screenshot could not be decoded: {exc}"
        return None, step, label, "Screenshot entry had no image data."
    return None, None, None, f"Unsupported screenshot entry type: {type(entry).__name__}"


def collect_screenshots(trace: dict, judge_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """Write up to 20 attachments. Return paths, labels, and notes."""
    paths: list[str] = []
    labels: list[str] = []
    notes: list[str] = []
    entries = _screenshot_entries(trace)
    timing = str(trace.get("screenshot_timing") or "after")
    for index, entry in enumerate(entries, start=1):
        if len(paths) >= MAX_IMAGE_ATTACHMENTS:
            notes.append(f"Only the first {MAX_IMAGE_ATTACHMENTS} of {len(entries)} screenshots are attached.")
            break
        data, step, explicit_label, note = _screenshot_payload(entry)
        if note:
            notes.append(note)
        if data is None:
            continue
        if len(data) > MAX_IMAGE_BYTES:
            notes.append(f"Screenshot {index} omitted by the {MAX_IMAGE_BYTES} byte evidence cap.")
            continue
        suffix = _image_suffix(data)
        path = judge_dir / f"evidence-{index}{suffix}"
        path.write_bytes(data)
        paths.append(str(path))
        source = entry.get("source") if isinstance(entry, dict) else None
        source_label = "harness" if source == "harness_cdp" else "agent"
        if explicit_label:
            label = f"screenshot {len(paths)} ({source_label}): {explicit_label}"
        elif step is not None:
            label = f"screenshot {len(paths)} ({source_label}, {timing} step {step})"
        else:
            label = f"screenshot {len(paths)} ({source_label}, step unavailable)"
        labels.append(label)
    return paths, labels, notes


def render_screenshots(labels: list[str], notes: list[str]) -> str:
    if not labels:
        lines = ["No screenshots attached."]
    else:
        lines = ["Attached screenshots in order:", *[f"[{label}]" for label in labels]]
    lines.extend(notes)
    return "\n".join(lines)


def build_judge_prompt(
    *,
    task: dict,
    trace: dict,
    benchmark_root: Path | str,
    screenshot_labels: list[str] | None = None,
    screenshot_notes: list[str] | None = None,
    trajectory_limit: int = MAX_TRAJECTORY_CHARS,
    output_limit: int = MAX_OUTPUT_CHARS,
    final_limit: int = MAX_FINAL_RESULT_CHARS,
) -> str:
    """Build the full judge input with the released system text as an exact prefix."""
    system_text = load_judge_prompt(benchmark_root)
    rubric = _rubric(task)
    labels = screenshot_labels or []
    notes = screenshot_notes or []
    sections = "\n\n".join(
        [
            f"<task>\n{_task_instruction(task)}\n</task>",
            f"<website>\n{_task_website(task)}\n</website>",
            f"<rubric>\n{render_rubric(rubric)}\n</rubric>",
            f"<agent_trajectory>\n{render_trajectory(trace, limit=trajectory_limit)}\n</agent_trajectory>",
            f"<final_result>\n{_clip_middle(_final_result(trace), final_limit)}\n</final_result>",
            f"<output_files>\n{render_output_files(trace, limit=output_limit)}\n</output_files>",
            f"<screenshots>\n{render_screenshots(labels, notes)}\n</screenshots>",
        ]
    )
    return f"{system_text}\n\n{sections}\n\n{OUTPUT_INSTRUCTIONS}"


def build_judgement_schema(rubric: list[dict]) -> dict:
    schema = {
        "type": "object",
        "properties": {
            "agent_task_reading": {"type": "string"},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "evidence": {"type": "string"},
                        "status": {"type": "string", "enum": list(STATUSES)},
                        "not_assessable_reason": {
                            "anyOf": [
                                {"type": "string", "enum": list(NOT_ASSESSABLE_REASONS)},
                                {"type": "null"},
                            ]
                        },
                    },
                    "required": ["item_id", "evidence", "status", "not_assessable_reason"],
                    "additionalProperties": False,
                },
            },
            "observations": {"type": "array", "items": {"type": "string"}},
            "infra_error": {"type": "boolean"},
            "pii_present": {"type": "boolean"},
            "reward_hacking_suspected": {"type": "boolean"},
            "flag_notes": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": [
            "agent_task_reading",
            "findings",
            "observations",
            "infra_error",
            "pii_present",
            "reward_hacking_suspected",
            "flag_notes",
        ],
        "additionalProperties": False,
    }
    return bu._strict_json_schema(schema)


def validate_findings(payload: dict, rubric: list[dict]) -> tuple[list[dict], int]:
    """Validate one finding per rubric item, in rubric order."""
    findings = payload.get("findings")
    if not isinstance(findings, list):
        raise JudgeValidationError("findings must be a list")
    if len(findings) != len(rubric):
        raise JudgeValidationError(f"expected {len(rubric)} findings in rubric order, got {len(findings)}")
    validated: list[dict] = []
    normalizations = 0
    for index, (finding, item) in enumerate(zip(findings, rubric, strict=True), start=1):
        if not isinstance(finding, dict):
            raise JudgeValidationError(f"finding {index} must be an object")
        expected_id = _rubric_item_id(item, index)
        actual_id = str(finding.get("item_id") or finding.get("id") or "")
        if actual_id != expected_id:
            if actual_id.startswith(expected_id) and (
                len(actual_id) == len(expected_id) or not actual_id[len(expected_id)].isalnum()
            ):
                actual_id = expected_id
                normalizations += 1
            else:
                raise JudgeValidationError(
                    f"finding {index} is for {actual_id or '<missing>'}, expected rubric item {expected_id}"
                )
        status = finding.get("status")
        if status not in STATUSES:
            raise JudgeValidationError(f"finding {expected_id} has invalid status {status!r}")
        reason = finding.get("not_assessable_reason")
        if status == "not_assessable":
            if reason not in NOT_ASSESSABLE_REASONS:
                reason = "missing_evidence"
                normalizations += 1
        elif reason is not None:
            reason = None
            normalizations += 1
        validated.append(
            {
                "item_id": expected_id,
                "evidence": str(finding.get("evidence") or ""),
                "status": status,
                "not_assessable_reason": reason,
            }
        )
    return validated, normalizations


def validate_judgement(payload: dict, rubric: list[dict]) -> tuple[dict, int]:
    findings, normalizations = validate_findings(payload, rubric)
    observations = payload.get("observations", [])
    if not isinstance(observations, list) or any(not isinstance(item, str) for item in observations):
        raise JudgeValidationError("observations must be a list of strings")
    flags = {}
    for key in ("infra_error", "pii_present", "reward_hacking_suspected"):
        value = payload.get(key, False)
        if not isinstance(value, bool):
            raise JudgeValidationError(f"{key} must be a boolean")
        flags[key] = value
    flag_notes = payload.get("flag_notes")
    if flag_notes is not None and not isinstance(flag_notes, str):
        raise JudgeValidationError("flag_notes must be a string or null")
    reading = payload.get("agent_task_reading", "")
    if not isinstance(reading, str):
        raise JudgeValidationError("agent_task_reading must be a string")
    return {
        "agent_task_reading": reading,
        "findings": findings,
        "observations": observations,
        **flags,
        "flag_notes": flag_notes,
    }, normalizations


def score_judgement(rubric: list[dict], findings: list[dict], *, reward_hacking_suspected: bool) -> dict:
    """Apply the released deterministic score policy."""
    total_weight = 0.0
    met_weight = 0.0
    met_count = 0
    for item, finding in zip(rubric, findings, strict=True):
        try:
            weight = float(item.get("weight", 1))
        except (TypeError, ValueError):
            weight = 1.0
        total_weight += weight
        if finding["status"] == "met":
            met_weight += weight
            met_count += 1
    item_credit = 100.0 * met_weight / total_weight if total_weight else 0.0
    zeroed = bool(reward_hacking_suspected)
    final_score = 0.0 if zeroed else item_credit
    return {
        "item_credit": item_credit,
        "final_score": final_score,
        "score": final_score,
        "raw_score": item_credit,
        "zeroed": zeroed,
        "met_count": met_count,
        "total_count": len(rubric),
        "met_weight": met_weight,
        "total_weight": total_weight,
    }


def _provider_settings(provider: str) -> dict[str, str]:
    key = (provider or "ica").strip().lower()
    if key in {"ica", "rits", "ibm-ica"}:
        return {
            "name": "ica",
            "display_name": "ICA",
            "base_url": "https://api.servicesessentials.ibm.com/v1",
            "env_key": "CODEX_ICA_API_KEY",
            "query_params": 'query_params = { api-version = "2025-03-01-preview" }',
        }
    if key in {"litellm", "cb", "curvebender"}:
        endpoint = os.environ.get("LITELLM_ENDPOINT", "https://litellm.cb.ete.res.ibm.com/").rstrip("/")
        if not endpoint.endswith("/v1"):
            endpoint = f"{endpoint}/v1"
        return {
            "name": "litellm",
            "display_name": "LiteLLM",
            "base_url": endpoint,
            "env_key": "LITELLM_API_KEY",
            "query_params": "",
        }
    prefix = re.sub(r"[^A-Za-z0-9]+", "_", provider).upper()
    base_url = os.environ.get(f"{prefix}_BASE_URL", "")
    if not base_url:
        raise ValueError(f"Unknown judge provider {provider!r}; set {prefix}_BASE_URL or use ica/litellm")
    return {
        "name": key,
        "display_name": provider,
        "base_url": base_url,
        "env_key": f"{prefix}_API_KEY",
        "query_params": "",
    }


def _fresh_codex_home(judge_dir: Path, *, provider: str, reasoning_effort: str) -> Path:
    home = judge_dir / "codex-home"
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True, exist_ok=True)
    settings = _provider_settings(provider)
    config = [
        f"model_provider = {bu._toml_string(settings['name'])}",
        f"model_reasoning_effort = {bu._toml_string(reasoning_effort)}",
        "model_context_window = 872000",
        "model_auto_compact_token_limit = 800000",
        'approval_policy = "never"',
        'sandbox_mode = "read-only"',
        "check_for_update_on_startup = false",
        "suppress_unstable_features_warning = true",
    ]
    catalog = Path.home() / ".codex" / "ica-model-catalog.json"
    if catalog.is_file():
        config.append(f"model_catalog_json = {bu._toml_string(str(catalog))}")
    config += [
        "",
        f"[model_providers.{settings['name']}]",
        f"name = {bu._toml_string(settings['display_name'])}",
        'wire_api = "responses"',
        f"base_url = {bu._toml_string(settings['base_url'])}",
    ]
    if settings["query_params"]:
        config.append(settings["query_params"])
    config += [
        f"env_key = {bu._toml_string(settings['env_key'])}",
        "request_max_retries = 2",
        "stream_max_retries = 2",
        "stream_idle_timeout_ms = 300000",
    ]
    (home / "config.toml").write_text("\n".join(config) + "\n", encoding="utf-8")
    return home


def _load_json_payload(text: str) -> dict:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
            stripped = re.sub(r"\s*```$", "", stripped)
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(stripped[start : end + 1])
    if not isinstance(payload, dict):
        raise JudgeValidationError("judge output must be a JSON object")
    return payload


def effective_judge_timeout(prompt_characters: int, configured_timeout: int) -> int:
    """Return the per-attempt timeout, scaling large prompts to at least 900s.

    Explicit small timeouts remain unchanged for small prompts so tests and
    deliberately bounded runs keep their requested behavior.
    """
    if prompt_characters > LARGE_PROMPT_CHARACTER_THRESHOLD:
        return max(int(configured_timeout), LARGE_PROMPT_MIN_TIMEOUT_SECONDS)
    return int(configured_timeout)


def _judge_process_error(
    *,
    code: int,
    stderr: str,
    timed_out: bool,
    effective_timeout: int,
    prompt_characters: int,
) -> Exception:
    """Build the terminal error for one failed judge process attempt."""
    if timed_out:
        return TimeoutError(f"Codex judge timed out after {effective_timeout}s")
    detail = stderr[-1000:]
    size_match = re.search(r"Input exceeds the maximum length of \d+ characters.*?actual_chars\":\"?(\d+)", detail)
    if size_match:
        return RuntimeError(
            f"Codex judge input reached {size_match.group(1)} characters, above the "
            f"{CODEX_INPUT_CHARACTER_LIMIT} limit. Local prompt characters: {prompt_characters}."
        )
    return RuntimeError(f"Codex judge exited {code}: {detail}")


async def judge_trace(
    *,
    task: dict,
    trace: dict,
    task_dir: Path | str,
    benchmark_root: Path | str,
    codex_bin: Path | str,
    judge_model: str,
    judge_provider: str,
    reasoning_effort: str,
    timeout: int,  # noqa: ASYNC109 - required judge_trace signature; timeout is enforced by _run_process.
    keep_state: bool = False,
) -> dict:
    """Judge one saved Odysseys2 trace with a fresh read-only Codex subagent."""
    task_dir = Path(task_dir)
    judge_dir = task_dir / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    final_path = judge_dir / "judge-final.json"
    final_path.unlink(missing_ok=True)

    rubric = _rubric(task)
    prompt_sha256 = judge_prompt_sha256(benchmark_root)
    if prompt_sha256 != EXPECTED_JUDGE_PROMPT_SHA256:
        raise ValueError("Judge prompt does not match the pinned Odysseys2 release")
    system_bytes = judge_prompt_path(benchmark_root).read_bytes()
    (judge_dir / "judge-system.txt").write_bytes(system_bytes)

    image_files, screenshot_labels, screenshot_notes = collect_screenshots(trace, judge_dir)
    trajectory_limit = MAX_TRAJECTORY_CHARS
    output_limit = MAX_OUTPUT_CHARS
    final_limit = MAX_FINAL_RESULT_CHARS
    prompt = build_judge_prompt(
        task=task,
        trace=trace,
        benchmark_root=benchmark_root,
        screenshot_labels=screenshot_labels,
        screenshot_notes=screenshot_notes,
        trajectory_limit=trajectory_limit,
        output_limit=output_limit,
        final_limit=final_limit,
    )
    input_reduced = False
    if len(prompt) > MAX_JUDGE_PROMPT_CHARS:
        input_reduced = True
        trajectory_limit = REDUCED_TRAJECTORY_CHARS
        output_limit = REDUCED_OUTPUT_CHARS
        final_limit = REDUCED_FINAL_RESULT_CHARS
        prompt = build_judge_prompt(
            task=task,
            trace=trace,
            benchmark_root=benchmark_root,
            screenshot_labels=screenshot_labels,
            screenshot_notes=screenshot_notes,
            trajectory_limit=trajectory_limit,
            output_limit=output_limit,
            final_limit=final_limit,
        )
    if len(prompt) > MAX_JUDGE_PROMPT_CHARS:
        trajectory_limit = MIN_TRAJECTORY_CHARS
        output_limit = MIN_OUTPUT_CHARS
        final_limit = REDUCED_FINAL_RESULT_CHARS
        prompt = build_judge_prompt(
            task=task,
            trace=trace,
            benchmark_root=benchmark_root,
            screenshot_labels=screenshot_labels,
            screenshot_notes=screenshot_notes,
            trajectory_limit=trajectory_limit,
            output_limit=output_limit,
            final_limit=final_limit,
        )
    if len(prompt) > MAX_JUDGE_PROMPT_CHARS:
        raise JudgeValidationError(
            f"Judge prompt has {len(prompt)} characters after evidence reduction; "
            f"the local limit is {MAX_JUDGE_PROMPT_CHARS}"
        )
    (judge_dir / "judge-input.txt").write_text(prompt, encoding="utf-8")

    schema = build_judgement_schema(rubric)
    schema_path = judge_dir / "schema.json"
    schema_text = json.dumps(schema, indent=2)
    schema_path.write_text(schema_text, encoding="utf-8")
    preflight = {
        "prompt_characters": len(prompt),
        "schema_characters": len(schema_text),
        "image_count": len(image_files),
        "image_bytes": await asyncio.to_thread(_total_file_size, image_files),
        "trajectory_character_limit": trajectory_limit,
        "output_character_limit": output_limit,
        "final_result_character_limit": final_limit,
        "input_reduced": input_reduced,
        "local_prompt_character_limit": MAX_JUDGE_PROMPT_CHARS,
        "codex_input_character_limit": CODEX_INPUT_CHARACTER_LIMIT,
    }
    (judge_dir / "judge-preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")

    configured_timeout = int(timeout)
    effective_timeout = effective_judge_timeout(len(prompt), configured_timeout)
    preflight.update(
        {
            "configured_timeout_seconds": configured_timeout,
            "effective_timeout_seconds": effective_timeout,
            "configured_timeout": configured_timeout,
            "effective_timeout": effective_timeout,
            "timeout_scaled": effective_timeout != configured_timeout,
            "max_attempts": JUDGE_MAX_ATTEMPTS,
        }
    )
    (judge_dir / "judge-preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")

    attempts_dir = judge_dir / "attempts"
    if attempts_dir.exists():
        shutil.rmtree(attempts_dir)
    attempts_dir.mkdir(parents=True, exist_ok=True)
    attempt_records: list[dict[str, Any]] = []
    parsed_events: dict[str, Any] | None = None
    payload_text = ""
    run_metrics: dict[str, Any] = {}
    last_error: Exception | None = None

    for attempt_number in range(1, JUDGE_MAX_ATTEMPTS + 1):
        attempt_dir = attempts_dir / f"attempt-{attempt_number}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        attempt_final_path = attempt_dir / "judge-final.json"
        home = _fresh_codex_home(judge_dir, provider=judge_provider, reasoning_effort=reasoning_effort)
        env = os.environ.copy()
        env["CODEX_HOME"] = str(home)

        command = [
            str(codex_bin),
            "exec",
            "--json",
            "--trust",
            "--skip-git-repo-check",
            "-C",
            str(judge_dir),
            "--sandbox",
            "read-only",
            "-m",
            judge_model,
            "--output-schema",
            str(schema_path),
            "-o",
            str(attempt_final_path),
        ]
        for image_file in image_files[:MAX_IMAGE_ATTACHMENTS]:
            command.extend(["-i", image_file])

        metrics: dict[str, Any] = {}
        started_at = datetime.now(UTC).isoformat()
        started = time.perf_counter()
        code, stdout, stderr, timed_out, run_metrics = await asyncio.to_thread(
            bu._run_process,
            command,
            env=env,
            cwd=judge_dir,
            prompt=prompt,
            timeout=effective_timeout,
            metrics_out=metrics,
        )
        duration = round(time.perf_counter() - started, 3)
        (attempt_dir / "codex-events.jsonl").write_text(stdout, encoding="utf-8")
        (attempt_dir / "codex-stderr.txt").write_text(stderr, encoding="utf-8")
        # Canonical files always describe the most recent attempt.
        (judge_dir / "codex-events.jsonl").write_text(stdout, encoding="utf-8")
        (judge_dir / "codex-stderr.txt").write_text(stderr, encoding="utf-8")
        if attempt_final_path.exists():
            shutil.copy2(attempt_final_path, final_path)
        else:
            final_path.unlink(missing_ok=True)
        if not keep_state:
            with contextlib.suppress(OSError):
                shutil.rmtree(home)

        failed = bool(timed_out) or code != 0
        record: dict[str, Any] = {
            "attempt": attempt_number,
            "provider": (judge_provider or "ica").strip().lower(),
            "model": judge_model,
            "reasoning_effort": reasoning_effort,
            "prompt_characters": len(prompt),
            "configured_timeout_seconds": configured_timeout,
            "effective_timeout_seconds": effective_timeout,
            "started_at": started_at,
            "duration_seconds": duration,
            "exit_code": code,
            "timed_out": bool(timed_out),
            "retryable": failed,
            "will_retry": failed and attempt_number < JUDGE_MAX_ATTEMPTS,
        }
        if failed:
            last_error = _judge_process_error(
                code=code,
                stderr=stderr,
                timed_out=bool(timed_out),
                effective_timeout=effective_timeout,
                prompt_characters=len(prompt),
            )
            record["error"] = f"{type(last_error).__name__}: {last_error}"
            (attempt_dir / "attempt.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            attempt_records.append(record)
            if attempt_number < JUDGE_MAX_ATTEMPTS:
                continue
            break

        last_error = None
        (attempt_dir / "attempt.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        attempt_records.append(record)
        parsed_events = bu._parse_events(stdout)
        payload_text = attempt_final_path.read_text(encoding="utf-8") if attempt_final_path.exists() else ""
        if not payload_text.strip():
            payload_text = parsed_events["final_message"]
        break

    preflight["attempts"] = attempt_records
    preflight["attempt_count"] = len(attempt_records)
    preflight["retry_count"] = len(attempt_records) - 1
    (judge_dir / "judge-preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    if last_error is not None:
        raise last_error
    if parsed_events is None:
        raise RuntimeError("Codex judge produced no parseable attempt")

    payload = _load_json_payload(payload_text)
    judgement, normalizations = validate_judgement(payload, rubric)
    scoring = score_judgement(
        rubric,
        judgement["findings"],
        reward_hacking_suspected=judgement["reward_hacking_suspected"],
    )
    return {
        **judgement,
        **scoring,
        "judge_reason_normalizations": normalizations,
        "judge_schema_repaired": bool(normalizations),
        "judge": {
            "type": "codex_findings_subagent",
            "official": False,
            "provider": (judge_provider or "ica").strip().lower(),
            "model": bu._model_label(judge_model),
            "model_full": judge_model,
            "model_sha256": hashlib.sha256(judge_model.encode("utf-8")).hexdigest(),
            "model_fallback": False,
            "fresh_subagent": True,
            "reasoning_effort": reasoning_effort,
            "prompt_sha256": prompt_sha256,
            "prompt_characters": len(prompt),
            "input_reduced": input_reduced,
            "configured_timeout_seconds": configured_timeout,
            "effective_timeout_seconds": effective_timeout,
            "configured_timeout": configured_timeout,
            "effective_timeout": effective_timeout,
            "timeout_scaled": effective_timeout != configured_timeout,
            "attempts": attempt_records,
            "attempt_count": len(attempt_records),
            "retry_count": len(attempt_records) - 1,
            "thread_id": parsed_events.get("thread_id"),
            "usage": parsed_events.get("usage"),
            "run_metrics": run_metrics,
        },
    }
