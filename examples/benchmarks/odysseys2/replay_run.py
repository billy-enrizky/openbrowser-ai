#!/usr/bin/env python3
"""Extract a deterministic OpenBrowser replay from a saved Odysseys2 trace.

The extractor reads ``trace.json`` and keeps the code-bearing steps in order:

- MCP ``execute_code`` calls, using the ``code`` argument.
- OpenBrowser CLI shell calls of the form ``openbrowser-ai -c - <<'PY'``.

It writes ``replay.py`` for the OpenBrowser code namespace (``navigate``,
``evaluate``, ``click``, ``fill``, ``scroll``, and the other namespace helpers)
and ``replay-manifest.json`` with the extracted blocks and unsupported steps.
Private task metadata and rubric text are never copied into the replay.

Usage::

    python replay_run.py extract path/to/trace.json --output-dir path/to/replay
    python replay_run.py verify path/to/replay

``verify`` checks that the replay directory contains non-empty code, no
``task.json`` or rubric references, and a valid ``result.txt`` or
``interaction.json`` oracle when either file is present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

REPLAY_FILENAME = "replay.py"
MANIFEST_FILENAME = "replay-manifest.json"
TRACE_FILENAME = "trace.json"
CODE_BEGIN_MARKER = "# --- BEGIN OPENBROWSER REPLAY CODE ---"
CODE_END_MARKER = "# --- END OPENBROWSER REPLAY CODE ---"

OPENBROWSER_NAMESPACE = (
    "browser",
    "click",
    "click_element",
    "click_selector",
    "click_text",
    "click_xy",
    "close",
    "done",
    "dropdown_options",
    "evaluate",
    "fill",
    "fill_by_label",
    "fill_element",
    "fill_selector",
    "find_element",
    "get_selector_from_index",
    "get_tabs",
    "go_back",
    "hover_xy",
    "human_click_selector",
    "human_click_text",
    "human_type",
    "input_text",
    "navigate",
    "page_text",
    "page_title",
    "scrape",
    "scrape_page",
    "scrape_pages",
    "scroll",
    "scroll_xy",
    "select_dropdown",
    "send_keys",
    "switch",
    "upload_file",
    "wait",
    "wait_for_selector",
    "web_search",
)

_NAMESPACE_RE = re.compile(r"\b(" + "|".join(re.escape(name) for name in OPENBROWSER_NAMESPACE) + r")\b")
_RUBRIC_REFERENCE_RE = re.compile(r"task\.json|rubric|judge[-_ ]?prompt", re.IGNORECASE)
_FORBIDDEN_AUTOMATION_RE = re.compile(
    r"^\s*(?:from|import)\s+(?:playwright|selenium|pyppeteer|webdriver)\b",
    re.IGNORECASE | re.MULTILINE,
)
_MCP_PREFIX = "MCP "
_SHELL_PREFIX_RE = re.compile(r"^SHELL\s+exit=(?P<exit>-?\d+)\s+")
_CLI_INVOCATION_RE = re.compile(r"openbrowser(?:-ai)?\b.*?\s-c(?:\s|$)", re.DOTALL)
_HEREDOC_START_RE = re.compile(r"<<(?P<dash>-?)[ \t]*(?P<quote>['\"]?)(?P<delimiter>[A-Za-z_][A-Za-z0-9_]*)(?P=quote)")
_ORACLE_FIELD_TYPES: dict[str, tuple[type, ...]] = {
    "typed_text": (str,),
    "trusted_clicks": (int,),
    "drag_state": (str,),
    "scroll_y": (int, float),
    "delayed_ready": (bool,),
}


class _CodeBlock(NamedTuple):
    """One code-bearing step that can be replayed."""

    step_index: int
    transport: str
    tool: str
    status: str
    code: str
    exit_code: int | None = None


class _UnsupportedStep(NamedTuple):
    """One step that cannot be replayed, with a stable reason."""

    step_index: int
    kind: str
    reason: str
    preview: str
    tool: str | None = None
    status: str = "unknown"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""

    return _sha256_bytes(path.read_bytes())


def _normalize_space(text: str) -> str:
    return " ".join(text.split())


def _preview(text: str, limit: int = 240) -> str:
    compact = _normalize_space(text)
    return compact[:limit]


def _safe_header_value(value: Any) -> str:
    return _normalize_space(str(value))


def _resolve_trace_path(path: Path) -> Path:
    trace_path = path / TRACE_FILENAME if path.is_dir() else path
    if not trace_path.is_file():
        raise FileNotFoundError(f"trace.json not found: {trace_path}")
    return trace_path


def _compile_in_code_namespace(code: str) -> bool:
    """Check syntax with the same top-level-await wrapper the executor uses."""

    indented = "\n".join(f"    {line}" for line in code.split("\n"))
    wrapped = f"async def __openbrowser_replay_block__():\n{indented}\n"
    try:
        compile(wrapped, "<odysseys2-replay>", "exec")
    except SyntaxError:
        return False
    return True


def _mcp_outcome_status(outcome: str) -> str:
    text = outcome.strip()
    if not text:
        return "unknown"
    if text.startswith(("Error:", "Traceback", "Invalid arguments:")):
        return "error"
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return "error" if text.lower().startswith(("error", "traceback")) else "unknown"
    if isinstance(payload, str):
        return "error" if payload.startswith(("Error:", "Traceback", "Invalid arguments:")) else "ok"
    if not isinstance(payload, dict):
        return "ok"
    if payload.get("isError") is True or payload.get("is_error") is True:
        return "error"
    if payload.get("error"):
        return "error"
    content = payload.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_value = str(item.get("text") or "")
                if text_value.startswith(("Error:", "Traceback", "Invalid arguments:")):
                    return "error"
                break
        return "ok"
    if "content" not in payload and any(key in payload for key in ("code", "message")):
        return "error"
    return "ok"


def _parse_mcp_step(step: str, step_index: int) -> tuple[_CodeBlock | None, _UnsupportedStep | None]:
    rest = step[len(_MCP_PREFIX) :]
    tool, separator, tail = rest.partition(" ")
    if not separator:
        return None, _UnsupportedStep(step_index, "mcp", "malformed_mcp_step", _preview(step))
    tool_name = tool.split(".")[-1]
    if tool_name != "execute_code":
        return None, _UnsupportedStep(
            step_index,
            "mcp",
            "non_execute_code_tool",
            _preview(step),
            tool=tool,
        )
    tail = tail.lstrip()
    try:
        arguments, end = json.JSONDecoder().raw_decode(tail)
    except json.JSONDecodeError:
        reason = "truncated_arguments" if tail[2000:2004] == " -> " else "malformed_arguments"
        return None, _UnsupportedStep(step_index, "mcp", reason, _preview(step), tool=tool)
    outcome = tail[end:]
    if outcome.startswith(" -> "):
        outcome = outcome[4:]
    elif outcome.startswith("->"):
        outcome = outcome[2:]
    status = _mcp_outcome_status(outcome)
    if not isinstance(arguments, dict):
        return None, _UnsupportedStep(
            step_index,
            "mcp",
            "malformed_arguments",
            _preview(step),
            tool=tool,
            status=status,
        )
    code = arguments.get("code")
    if not isinstance(code, str) or not code.strip():
        return None, _UnsupportedStep(
            step_index,
            "mcp",
            "missing_code",
            _preview(step),
            tool=tool,
            status=status,
        )
    return _CodeBlock(step_index, "mcp", tool, status, code), None


def _inside_double_quotes(text: str) -> bool:
    escaped = False
    inside = False
    for char in text:
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            inside = not inside
    return inside


def _unescape_shell_double_quotes(text: str) -> str:
    """Undo the backslash processing zsh applies inside double quotes."""

    output: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            if following == "\n":
                index += 2
                continue
            if following in '$`"\\':
                output.append(following)
                index += 2
                continue
        output.append(char)
        index += 1
    return "".join(output)


def _is_heredoc_terminator(line: str, delimiter: str, strip_tabs: bool) -> bool:
    candidate = line.lstrip("\t") if strip_tabs else line
    if candidate == delimiter:
        return True
    if candidate == f'{delimiter}"':
        return True
    if candidate.startswith(f'{delimiter}" -> '):
        return True
    return candidate.startswith(f"{delimiter} -> ")


def _shell_command_text(command: str) -> str:
    """Return the command portion of a SHELL step, excluding runner output."""

    stripped = command.lstrip()
    wrapper = re.match(r'\S*(?:zsh|bash|sh)\s+(?:-\S+\s+)*-c\s+"', stripped)
    if wrapper is not None:
        index = wrapper.end()
        while index < len(stripped):
            char = stripped[index]
            if char == "\\":
                index += 2
                continue
            if char == '"':
                return stripped[:index]
            index += 1
        return command
    first_arrow = command.find(" -> ")
    if first_arrow < 0:
        return command
    prefix = command[:first_arrow]
    if _HEREDOC_START_RE.search(prefix) and _CLI_INVOCATION_RE.search(prefix):
        return command
    return prefix


def _extract_cli_heredoc(command: str) -> tuple[str | None, str | None]:
    """Return (code, error_reason) for the first OpenBrowser CLI heredoc."""

    saw_heredoc = False
    saw_cli = bool(_CLI_INVOCATION_RE.search(command))
    for match in _HEREDOC_START_RE.finditer(command):
        saw_heredoc = True
        prefix = command[: match.start()]
        if not _CLI_INVOCATION_RE.search(prefix):
            continue
        body_start = command.find("\n", match.end())
        if body_start < 0:
            return None, "truncated_heredoc"
        body_start += 1
        delimiter = match.group("delimiter")
        strip_tabs = match.group("dash") == "-"
        position = body_start
        body_end: int | None = None
        for line in command[body_start:].splitlines(keepends=True):
            content = line.rstrip("\r\n")
            if _is_heredoc_terminator(content, delimiter, strip_tabs):
                body_end = position
                break
            position += len(line)
        if body_end is None:
            return None, "truncated_heredoc"
        body = command[body_start:body_end]
        if body.endswith("\n"):
            body = body[:-1]
        if _inside_double_quotes(prefix):
            body = _unescape_shell_double_quotes(body)
        if not body.strip():
            return None, "empty_code"
        return body, None
    if saw_heredoc and not saw_cli:
        return None, "not_openbrowser_cli"
    if saw_cli:
        return None, "no_heredoc"
    return None, "not_openbrowser_cli"


def _parse_shell_step(step: str, step_index: int) -> tuple[_CodeBlock | None, _UnsupportedStep | None]:
    match = _SHELL_PREFIX_RE.match(step)
    if match is None:
        return None, _UnsupportedStep(step_index, "shell", "malformed_shell_step", _preview(step))
    exit_code = int(match.group("exit"))
    status = "ok" if exit_code == 0 else "error"
    command = _shell_command_text(step[match.end() :])
    code, reason = _extract_cli_heredoc(command)
    if code is None:
        return None, _UnsupportedStep(
            step_index,
            "shell",
            reason or "no_heredoc",
            _preview(step),
            tool="openbrowser-ai -c",
            status=status,
        )
    return _CodeBlock(step_index, "cli", "openbrowser-ai -c", status, code, exit_code), None


def load_rubric_strings(trace_dir: Path) -> tuple[str, ...]:
    """Load private rubric names/requirements used only for leak checks."""

    task_path = trace_dir / "task.json"
    if not task_path.is_file():
        return ()
    try:
        task = json.loads(task_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    rubric = task.get("rubric") if isinstance(task, dict) else None
    if not isinstance(rubric, list):
        return ()
    values: list[str] = []
    for item in rubric:
        if not isinstance(item, dict):
            continue
        for key in ("name", "requirement"):
            value = item.get(key)
            if isinstance(value, str) and len(value.strip()) >= 8:
                values.append(value)
    return tuple(dict.fromkeys(values))


def _contains_rubric_text(code: str, rubric_strings: Sequence[str]) -> bool:
    if not rubric_strings:
        return False
    normalized_code = _normalize_space(code)
    return any(value in code or _normalize_space(value) in normalized_code for value in rubric_strings)


def extract_steps(
    agent_steps: Sequence[Any],
    *,
    include_failed: bool = False,
    rubric_strings: Sequence[str] = (),
) -> tuple[list[_CodeBlock], list[_UnsupportedStep]]:
    """Split trace steps into replayable code blocks and unsupported steps."""

    blocks: list[_CodeBlock] = []
    unsupported: list[_UnsupportedStep] = []
    for step_index, raw_step in enumerate(agent_steps):
        if not isinstance(raw_step, str) or not raw_step.strip():
            unsupported.append(_UnsupportedStep(step_index, "unknown", "unrecognized_step", _preview(str(raw_step))))
            continue
        step = raw_step
        if step.startswith(_MCP_PREFIX):
            block, skipped = _parse_mcp_step(step, step_index)
        elif step.startswith("SHELL"):
            block, skipped = _parse_shell_step(step, step_index)
        else:
            block = None
            skipped = _UnsupportedStep(
                step_index,
                "unknown",
                "unrecognized_step",
                _preview(step),
            )
        if block is None:
            if skipped is not None:
                if _RUBRIC_REFERENCE_RE.search(skipped.preview) or _contains_rubric_text(
                    skipped.preview, rubric_strings
                ):
                    skipped = skipped._replace(preview="")
                unsupported.append(skipped)
            continue
        if _RUBRIC_REFERENCE_RE.search(block.code):
            unsupported.append(
                _UnsupportedStep(
                    step_index,
                    block.transport,
                    "rubric_reference",
                    "",
                    tool=block.tool,
                    status=block.status,
                )
            )
            continue
        if _contains_rubric_text(block.code, rubric_strings):
            unsupported.append(
                _UnsupportedStep(
                    step_index,
                    block.transport,
                    "rubric_text",
                    "",
                    tool=block.tool,
                    status=block.status,
                )
            )
            continue
        if _FORBIDDEN_AUTOMATION_RE.search(block.code):
            unsupported.append(
                _UnsupportedStep(
                    step_index,
                    block.transport,
                    "non_openbrowser_automation",
                    _preview(block.code),
                    tool=block.tool,
                    status=block.status,
                )
            )
            continue
        if not _compile_in_code_namespace(block.code):
            unsupported.append(
                _UnsupportedStep(
                    step_index,
                    block.transport,
                    "syntax_error",
                    _preview(block.code),
                    tool=block.tool,
                    status=block.status,
                )
            )
            continue
        if block.status == "error" and not include_failed:
            unsupported.append(
                _UnsupportedStep(
                    step_index,
                    block.transport,
                    "execution_failed",
                    _preview(block.code),
                    tool=block.tool,
                    status=block.status,
                )
            )
            continue
        blocks.append(block)
    return blocks, unsupported


def _namespace_calls(code: str) -> list[str]:
    return sorted(set(_NAMESPACE_RE.findall(code)))


def _block_manifest_entry(block: _CodeBlock, block_index: int) -> dict[str, Any]:
    return {
        "block_index": block_index,
        "step_index": block.step_index,
        "transport": block.transport,
        "tool": block.tool,
        "status": block.status,
        "exit_code": block.exit_code,
        "code": block.code,
        "code_sha256": _sha256_bytes(block.code.encode("utf-8")),
        "code_chars": len(block.code),
        "namespace_calls": _namespace_calls(block.code),
    }


def _unsupported_manifest_entry(step: _UnsupportedStep) -> dict[str, Any]:
    return {
        "step_index": step.step_index,
        "kind": step.kind,
        "tool": step.tool,
        "status": step.status,
        "reason": step.reason,
        "preview": step.preview,
    }


def _render_replay(manifest: dict[str, Any]) -> str:
    lines = [
        "#!/usr/bin/env python3",
        "# Deterministic Odysseys2 replay generated by replay_run.py.",
        f"# task_id: {_safe_header_value(manifest['task_id'])}",
        f"# start_url: {_safe_header_value(manifest['start_url'])}",
        f"# source_trace_sha256: {manifest['source_trace_sha256']}",
        f"# extracted_blocks: {manifest['counts']['extracted_blocks']}",
        f"# unsupported_steps: {manifest['counts']['unsupported_steps']}",
        "# target: OpenBrowser code namespace (navigate, evaluate, click, fill, scroll, ...).",
        "# Run: openbrowser-ai -c - < replay.py  (or pass the code to MCP execute_code).",
        "# Only public task inputs and extracted browser code are included.",
        CODE_BEGIN_MARKER,
        "",
    ]
    for block in manifest["extracted_blocks"]:
        lines.append(
            f"# --- block {block['block_index']} | step {block['step_index']} | "
            f"{block['transport']} | {block['tool']} ---"
        )
        lines.append(block["code"].rstrip("\n"))
        lines.append("")
    lines.append(CODE_END_MARKER)
    lines.append("")
    return "\n".join(lines)


def extract_replay(
    trace_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    include_failed: bool = False,
) -> dict[str, Any]:
    """Extract ``replay.py`` and ``replay-manifest.json`` from a trace."""

    trace_path = _resolve_trace_path(Path(trace_path))
    trace_bytes = trace_path.read_bytes()
    trace_hash = _sha256_bytes(trace_bytes)
    try:
        trace = json.loads(trace_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid trace JSON: {trace_path}") from exc
    if not isinstance(trace, dict):
        raise ValueError("trace.json must contain a JSON object")
    agent_steps = trace.get("agent_steps") or []
    if not isinstance(agent_steps, list):
        raise ValueError("trace.json agent_steps must be a list")

    task_id = str(trace.get("task_id") or trace.get("taskId") or trace_path.parent.name)
    start_url = str(trace.get("start_url") or trace.get("startUrl") or "")
    if not start_url:
        task_path = trace_path.parent / "task.json"
        if task_path.is_file():
            try:
                task = json.loads(task_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                task = {}
            if isinstance(task, dict):
                start_url = str(task.get("start_url") or "")

    rubric_strings = load_rubric_strings(trace_path.parent)
    blocks, unsupported = extract_steps(
        agent_steps,
        include_failed=include_failed,
        rubric_strings=rubric_strings,
    )
    destination = Path(output_dir) if output_dir is not None else trace_path.parent / "replay"
    destination.mkdir(parents=True, exist_ok=True)

    block_entries = [_block_manifest_entry(block, index) for index, block in enumerate(blocks)]
    unsupported_entries = [_unsupported_manifest_entry(step) for step in unsupported]
    namespace_targeted = any(entry["namespace_calls"] for entry in block_entries)
    warnings: list[str] = []
    if not block_entries:
        warnings.append("no replayable code blocks were found")
    if block_entries and not namespace_targeted:
        warnings.append("no extracted block references the OpenBrowser code namespace")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "replay_dir": str(destination),
        "task_id": task_id,
        "start_url": start_url,
        "source_trace": str(trace_path),
        "source_trace_sha256": trace_hash,
        "source_trace_hash": trace_hash,
        "trace_sha256": trace_hash,
        "replay_script": REPLAY_FILENAME,
        "replay_path": str(destination / REPLAY_FILENAME),
        "include_failed": include_failed,
        "namespace": list(OPENBROWSER_NAMESPACE),
        "namespace_targeted": namespace_targeted,
        "rubric_strings_loaded": len(rubric_strings),
        "extracted_blocks": block_entries,
        "unsupported_steps": unsupported_entries,
        "blocks": block_entries,
        "unsupported": unsupported_entries,
        "counts": {
            "agent_steps": len(agent_steps),
            "extracted_blocks": len(block_entries),
            "unsupported_steps": len(unsupported_entries),
            "code_chars": sum(len(block.code) for block in blocks),
        },
        "warnings": warnings,
    }
    (destination / REPLAY_FILENAME).write_text(_render_replay(manifest), encoding="utf-8")
    (destination / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return manifest


def _replay_code_section(replay_text: str) -> str | None:
    begin = replay_text.find(CODE_BEGIN_MARKER)
    end = replay_text.rfind(CODE_END_MARKER)
    if begin < 0 or end < 0 or end < begin:
        return None
    return replay_text[begin + len(CODE_BEGIN_MARKER) : end].strip("\n")


def _has_executable_line(code: str) -> bool:
    for line in code.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return True
    return False


def _matches_oracle_type(value: Any, expected: tuple[type, ...]) -> bool:
    if expected == (int,):
        return type(value) is int
    if expected == (int, float):
        return type(value) in (int, float)
    return isinstance(value, expected)


def _check_oracle(replay_dir: Path) -> dict[str, Any]:
    present: list[str] = []
    errors: list[str] = []
    result_text: str | None = None

    result_path = replay_dir / "result.txt"
    if result_path.is_file():
        present.append("result.txt")
        try:
            result_text = result_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            errors.append(f"result.txt could not be read: {exc}")
        else:
            if not result_text.strip():
                errors.append("result.txt is empty")

    interaction_path = replay_dir / "interaction.json"
    if interaction_path.is_file():
        present.append("interaction.json")
        try:
            payload = json.loads(interaction_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"interaction.json is not valid JSON: {exc}")
        else:
            if not isinstance(payload, dict):
                errors.append("interaction.json must contain a JSON object")
            elif not payload:
                errors.append("interaction.json is empty")
            else:
                for field, expected in _ORACLE_FIELD_TYPES.items():
                    if field in payload and not _matches_oracle_type(payload[field], expected):
                        errors.append(f"interaction.json field {field} has the wrong type")
                final_code = payload.get("final_code")
                if (
                    result_text is not None
                    and result_text.strip()
                    and isinstance(final_code, str)
                    and final_code.strip()
                    and result_text.strip() != final_code.strip()
                ):
                    errors.append("result.txt does not match interaction.json final_code")

    return {"present": present, "valid": not errors, "errors": errors}


def verify_replay(replay_dir: str | Path) -> dict[str, Any]:
    """Verify a replay directory without executing the replay."""

    replay_dir = Path(replay_dir)
    replay_path = replay_dir / REPLAY_FILENAME
    manifest_path = replay_dir / MANIFEST_FILENAME
    errors: list[str] = []
    warnings: list[str] = []

    checks: dict[str, bool] = {
        "replay_script_present": replay_path.is_file(),
        "manifest_present": manifest_path.is_file(),
        "manifest_valid": False,
        "non_empty_code": False,
        "no_task_json_reference": True,
        "no_rubric_reference": True,
        "no_rubric_text": True,
        "oracle_valid": True,
    }
    replay_text = ""
    if checks["replay_script_present"]:
        try:
            replay_text = replay_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"replay.py could not be read: {exc}")
            checks["replay_script_present"] = False

    manifest: dict[str, Any] = {}
    if checks["manifest_present"]:
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"replay-manifest.json is invalid: {exc}")
        else:
            if isinstance(loaded, dict):
                manifest = loaded
                checks["manifest_valid"] = True
            else:
                errors.append("replay-manifest.json must contain a JSON object")

    code = _replay_code_section(replay_text) if replay_text else None
    scan_text = code
    if replay_text and code is None:
        candidate = "\n".join(line for line in replay_text.splitlines() if not line.lstrip().startswith("#"))
        code = candidate if _compile_in_code_namespace(candidate) else ""
        scan_text = replay_text
    checks["non_empty_code"] = bool(code and _has_executable_line(code))
    if not checks["non_empty_code"]:
        errors.append("replay.py has no non-empty code")

    if re.search(r"task\.json", replay_text, re.IGNORECASE):
        checks["no_task_json_reference"] = False
        errors.append("replay.py references task.json")
    if (replay_dir / "task.json").exists():
        checks["no_task_json_reference"] = False
        errors.append("replay directory contains task.json")
    if _RUBRIC_REFERENCE_RE.search(replay_text):
        checks["no_rubric_reference"] = False
        errors.append("replay.py references rubric or judge-prompt data")

    rubric_strings: tuple[str, ...] = ()
    source_trace = manifest.get("source_trace") if checks["manifest_valid"] else None
    if isinstance(source_trace, str) and source_trace:
        source_path = Path(source_trace)
        if source_path.is_file():
            rubric_strings = load_rubric_strings(source_path.parent)
            expected_hash = manifest.get("source_trace_sha256")
            if isinstance(expected_hash, str) and sha256_file(source_path) != expected_hash:
                warnings.append("source trace hash differs from replay-manifest.json")
    if scan_text and _contains_rubric_text(scan_text, rubric_strings):
        checks["no_rubric_text"] = False
        errors.append("replay.py contains private rubric text")

    oracle = _check_oracle(replay_dir)
    checks["oracle_valid"] = oracle["valid"]
    errors.extend(oracle["errors"])

    return {
        "ok": all(checks.values()),
        "replay_dir": str(replay_dir),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "code_chars": len(code or ""),
        "oracle": oracle,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")

    extract_parser = subparsers.add_parser("extract", help="extract replay.py from trace.json")
    extract_parser.add_argument("trace", type=Path, help="trace.json path or its task directory")
    extract_parser.add_argument("--output-dir", type=Path, default=None, help="replay output directory")
    extract_parser.add_argument(
        "--include-failed",
        action="store_true",
        help="include code blocks whose trace step recorded an execution error",
    )

    verify_parser = subparsers.add_parser("verify", help="verify a replay directory")
    verify_parser.add_argument("replay_dir", type=Path, help="directory containing replay.py")

    parser.add_argument(
        "--verify",
        dest="verify_dir",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and not args_list[0].startswith("-") and args_list[0] not in {"extract", "verify"}:
        args_list.insert(0, "extract")
    parser = _build_parser()
    args = parser.parse_args(args_list)

    if args.verify_dir is not None:
        report = verify_replay(args.verify_dir)
        print(json.dumps(report, indent=2, default=str))
        return 0 if report["ok"] else 1

    if args.command == "extract":
        try:
            manifest = extract_replay(
                args.trace,
                args.output_dir,
                include_failed=args.include_failed,
            )
        except (OSError, ValueError) as exc:
            print(f"replay extraction failed: {exc}", file=sys.stderr)
            return 2
        destination = Path(manifest["replay_dir"])
        print(
            json.dumps(
                {
                    "replay_dir": str(destination),
                    "replay_script": str(destination / REPLAY_FILENAME),
                    "manifest": str(destination / MANIFEST_FILENAME),
                    "extracted_blocks": manifest["counts"]["extracted_blocks"],
                    "unsupported_steps": manifest["counts"]["unsupported_steps"],
                },
                indent=2,
            )
        )
        return 0 if manifest["counts"]["extracted_blocks"] else 1

    if args.command == "verify":
        report = verify_replay(args.replay_dir)
        print(json.dumps(report, indent=2, default=str))
        return 0 if report["ok"] else 1

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
