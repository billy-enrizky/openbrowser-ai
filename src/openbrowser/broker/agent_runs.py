"""Broker-owned agent runs with normalized harness streaming and durable receipts."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from .protocol import canonical, new_id, now_ms
from .store import ensure_private_dir, read_versioned, write_versioned
from .terminal import Terminal, TerminalManager, process_alive, process_group_alive

MAX_RUN_ASSISTANT_CHARS = 131072
MAX_RUN_ASSISTANT_BYTES = 262144
MAX_RUN_RAW_CHARS = 65536
MAX_RUN_RAW_BYTES = 65536
MAX_RUN_TOOLS = 200
MAX_RUN_SUBAGENTS = 64
MAX_RECORDED_RUNS = 200
RUN_RECORD_CHECKPOINT_MS = 250
RUN_RECORD_CHECKPOINT_CHARS = 16384
RUN_INDEX_SCHEMA = "openbrowser-agent-runs-v2"
RUN_RECORD_SCHEMA = "openbrowser-agent-run-record-v1"
MAX_PARSER_BUFFER_CHARS = 65536
MAX_PARSER_TRACKED_TOOLS = 512
MAX_PARSER_TRACKED_PARTS = 512
MAX_PARSER_TOOL_INPUT_CHARS = 8192
MAX_TOOL_SUMMARY_CHARS = 500
MAX_TOOL_SUMMARY_JSON_BYTES = 1024
MAX_RUN_TOOLS_JSON_BYTES = 128 * 1024
MAX_SUBAGENT_NAME_CHARS = 80
MAX_SUBAGENT_TASK_CHARS = 500
MAX_SUBAGENT_SUMMARY_CHARS = 500
MAX_SUBAGENT_MODEL_CHARS = 120
MAX_SUBAGENT_STEPS = 24
MAX_SUBAGENT_STEP_TEXT_CHARS = 2000
MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS = 500
MAX_SUBAGENT_STEP_TOOL_CALLS = 8
MAX_RUN_SUBAGENT_STEPS_JSON_BYTES = 12 * 1024
MAX_RUN_SUBAGENTS_JSON_BYTES = 32 * 1024
MAX_RUN_ASSISTANT_JSON_BYTES = 262144
MAX_RUN_RAW_JSON_BYTES = 65536
# An accepted assistant delta may serialize to MAX_RUN_ASSISTANT_JSON_BYTES.
# One JSONL event line carries that text plus envelope fields, so a partial
# JSON object line may assemble up to twice the accepted JSON byte budget
# before it is spilled as raw text. Plain text keeps MAX_PARSER_BUFFER_CHARS.
MAX_PARSER_JSON_LINE_CHARS = MAX_RUN_ASSISTANT_JSON_BYTES * 2
MAX_RUN_RECORD_BYTES = 512 * 1024
ACTIVE_STATUSES = {"starting", "running", "streaming", "stopping"}
TERMINAL_STATUSES = {"completed", "failed", "stopped"}
SUBAGENT_ACTIVE_STATUSES = {"starting", "working"}
SUBAGENT_TERMINAL_STATUSES = {"completed", "failed", "interrupted", "stopped"}
SUBAGENT_STATUSES = SUBAGENT_ACTIVE_STATUSES | SUBAGENT_TERMINAL_STATUSES


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _bounded_text(value: Any, limit: int) -> str:
    return str(value)[:limit] if value is not None else ""


def _json_char_bytes(character: str) -> int:
    """Serialized JSON size of one character with ensure_ascii=False, excluding quotes."""
    code = ord(character)
    if character in ('"', "\\"):
        return 2
    if code < 0x20:
        return 2 if character in "\b\t\n\f\r" else 6
    return len(character.encode("utf-8"))


_C0_CONTROL_RE = re.compile(r"[\x00-\x1f]")


def _json_string_bytes(value: str) -> int:
    """Serialized JSON size of a string with ensure_ascii=False, excluding quotes."""
    total = len(value.encode("utf-8"))
    if '"' in value:
        total += value.count('"')
    if "\\" in value:
        total += value.count("\\")
    if _C0_CONTROL_RE.search(value) is not None:
        short = value.count("\b") + value.count("\t") + value.count("\n") + value.count("\f") + value.count("\r")
        control = len(_C0_CONTROL_RE.findall(value))
        total += short + 5 * (control - short)
    return total


def _bounded_json_text(value: Any, max_chars: int, max_json_bytes: int) -> str:
    text = str(value)[:max_chars] if value is not None else ""
    if _json_string_bytes(text) <= max_json_bytes:
        return text
    kept: list[str] = []
    used = 0
    for character in text:
        size = _json_char_bytes(character)
        if used + size > max_json_bytes:
            break
        kept.append(character)
        used += size
    return "".join(kept)


def _json_summary(value: Any, limit: int = MAX_TOOL_SUMMARY_CHARS) -> str:
    if isinstance(value, str):
        return value[:limit]
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)[:limit]
    except (TypeError, ValueError):
        return str(value)[:limit]


def _normalise_subagent_status(value: Any) -> str | None:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "pending": "starting",
        "pending_init": "starting",
        "init": "starting",
        "starting": "starting",
        "in_progress": "working",
        "started": "working",
        "running": "working",
        "working": "working",
        "completed": "completed",
        "complete": "completed",
        "done": "completed",
        "failed": "failed",
        "errored": "failed",
        "error": "failed",
        "interrupted": "interrupted",
        "cancelled": "interrupted",
        "canceled": "interrupted",
        "stopped": "stopped",
        "shutdown": "stopped",
        "not_found": "stopped",
    }
    return mapping.get(text)


_TRACING_LOG_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})\s+(?:TRACE|DEBUG|INFO|WARN|ERROR)\s+"
)


def _is_harness_stderr_noise(harness_id: str, line: str) -> bool:
    if harness_id not in ("codex", "claude-code", "opencode"):
        return False
    trimmed = line.strip()
    if not trimmed:
        return True
    if trimmed.startswith("Reading additional input from stdin."):
        return True
    return bool(_TRACING_LOG_RE.match(trimmed))


class HarnessStreamParser:
    """Convert harness JSONL streams into assistant deltas and tool events.

    The parser receives redacted text from the terminal layer. It never executes
    or interprets model output as a command.
    """

    def __init__(self, harness_id: str) -> None:
        self.harness_id = harness_id
        self.buffer = ""
        self.parts: dict[str, str] = {}
        self.anonymous_parts = 0
        self.seen_tools: set[str] = set()
        self.tool_states: dict[str, dict[str, str]] = {}
        self.tool_input_json: dict[str, str] = {}
        self.stream_tool_indices: dict[int, str] = {}
        self.subagent_names: dict[str, str] = {}
        self.subagent_calls: dict[str, str] = {}
        self.subagent_last_message: dict[str, str] = {}
        self.subagent_counter = 0
        self.saw_text = False
        self.saw_stream_delta = False

    @staticmethod
    def _trim_mapping(mapping: dict, limit: int) -> None:
        while len(mapping) > limit:
            mapping.pop(next(iter(mapping)))

    def _buffer_limit(self) -> int:
        """Return the partial-line budget for the bytes buffered so far.

        Terminal reads arrive in PTY-sized chunks, so one JSONL event line can
        be split across several feed() calls. A partial JSON object keeps
        assembling until its newline or MAX_PARSER_JSON_LINE_CHARS so a valid
        long assistant reply is parsed instead of spilled as raw JSON. Plain
        text still spills at MAX_PARSER_BUFFER_CHARS.
        """
        candidate = self.buffer.lstrip()
        if not candidate or candidate.startswith("{"):
            return MAX_PARSER_JSON_LINE_CHARS
        return MAX_PARSER_BUFFER_CHARS

    def feed(self, text: str) -> list[dict[str, Any]]:
        if not text:
            return []
        events: list[dict[str, Any]] = []
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            events.extend(self._parse_line(line.rstrip("\r")))
        if len(self.buffer) > self._buffer_limit():
            events.append({"type": "delta", "text": self.buffer})
            self.buffer = ""
            self.saw_text = True
        return events

    def flush(self) -> list[dict[str, Any]]:
        if not self.buffer:
            return []
        line = self.buffer.rstrip("\r")
        self.buffer = ""
        return self._parse_line(line)

    def _parse_line(self, line: str) -> list[dict[str, Any]]:
        if not line.strip():
            return []
        try:
            event = json.loads(line)
        except ValueError:
            if _is_harness_stderr_noise(self.harness_id, line):
                return []
            self.saw_text = True
            return [{"type": "delta", "text": line + "\n"}]
        if not isinstance(event, dict):
            self.saw_text = True
            return [{"type": "delta", "text": line + "\n"}]
        if self.harness_id == "codex":
            return self._parse_codex(event)
        if self.harness_id == "claude-code":
            return self._parse_claude(event)
        if self.harness_id == "opencode":
            return self._parse_opencode(event)
        return self._parse_generic(event)

    def _delta(self, text: Any) -> list[dict[str, Any]]:
        if not isinstance(text, str) or not text:
            return []
        self.saw_text = True
        return [{"type": "delta", "text": text}]

    @staticmethod
    def _tool_summary(tool: dict[str, Any]) -> str:
        command = tool.get("command")
        if isinstance(command, str):
            return command[:MAX_TOOL_SUMMARY_CHARS]
        input_value = tool.get("input")
        if isinstance(input_value, dict):
            for key in ("command", "description", "path", "file_path", "query", "pattern"):
                value = input_value.get(key)
                if isinstance(value, str) and value:
                    return value[:MAX_TOOL_SUMMARY_CHARS]
        for key in ("description", "summary", "title"):
            value = tool.get(key)
            if isinstance(value, str) and value:
                return value[:MAX_TOOL_SUMMARY_CHARS]
        return _json_summary(input_value if input_value is not None else tool)

    def _remember_tool_input(self, call_id: str, partial_json: str) -> None:
        if not partial_json:
            return
        value = (self.tool_input_json.get(call_id, "") + partial_json)[-MAX_PARSER_TOOL_INPUT_CHARS:]
        self.tool_input_json[call_id] = value
        self._trim_mapping(self.tool_input_json, MAX_PARSER_TRACKED_TOOLS)

    @staticmethod
    def _tool_result_summary(content: Any) -> str:
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return _bounded_text("\n".join(parts), MAX_TOOL_SUMMARY_CHARS)
        return _bounded_text(content, MAX_TOOL_SUMMARY_CHARS)

    def _tool(self, *, name: str, status: str, call_id: str | None, summary: str) -> list[dict[str, Any]]:
        normalized_name = (name or "tool")[:100]
        normalized_status = status if status in ("started", "completed", "failed") else "completed"
        normalized_summary = summary[:MAX_TOOL_SUMMARY_CHARS]
        normalized_call_id = call_id[:120] if call_id else None
        if normalized_call_id:
            existing = self.tool_states.get(normalized_call_id, {})
            if normalized_name == "tool" and existing.get("name"):
                normalized_name = existing["name"]
            if not normalized_summary and existing.get("summary"):
                normalized_summary = existing["summary"]
            if (
                normalized_status == "started"
                and existing
                and existing.get("name") == normalized_name
                and existing.get("summary") == normalized_summary
            ):
                return []
            self.tool_states[normalized_call_id] = {
                "name": normalized_name,
                "summary": normalized_summary,
                "status": normalized_status,
            }
            self._trim_mapping(self.tool_states, MAX_PARSER_TRACKED_TOOLS)
            self.seen_tools.add(normalized_call_id)
            if len(self.seen_tools) > MAX_PARSER_TRACKED_TOOLS:
                self.seen_tools = set(list(self.seen_tools)[-MAX_PARSER_TRACKED_TOOLS:])
        return [
            {
                "type": "tool",
                "name": normalized_name,
                "status": normalized_status,
                "call_id": normalized_call_id,
                "summary": normalized_summary,
            }
        ]

    @staticmethod
    def _normalise_collab_tool(value: Any) -> str:
        text = str(value or "").strip()
        aliases = {
            "spawnAgent": "spawn_agent",
            "sendInput": "send_input",
            "sendMessage": "send_message",
            "followupTask": "followup_task",
            "interruptAgent": "interrupt_agent",
            "listAgents": "list_agents",
            "resumeAgent": "resume_agent",
            "closeAgent": "close_agent",
        }
        return (aliases.get(text) or text.replace("-", "_").lower() or "collab")[:60]

    def _next_subagent_name(self, agent_id: str) -> str:
        existing = self.subagent_names.get(agent_id)
        if existing:
            return existing
        self.subagent_counter += 1
        name = f"worker-{self.subagent_counter}"
        self.subagent_names[agent_id] = name
        self._trim_mapping(self.subagent_names, MAX_PARSER_TRACKED_TOOLS)
        return name

    def _subagent(
        self,
        *,
        agent_id: Any,
        name: Any,
        action: Any,
        call_id: Any,
        status: Any,
        task: Any = None,
        summary: Any = None,
        model_id: Any = None,
        harness_id: Any = None,
    ) -> list[dict[str, Any]]:
        normalized_agent_id = str(agent_id or "").strip()[:160]
        if not normalized_agent_id:
            return []
        candidate_name = str(name or "").strip()[:MAX_SUBAGENT_NAME_CHARS]
        normalized_name = candidate_name or self._next_subagent_name(normalized_agent_id)
        self.subagent_names[normalized_agent_id] = normalized_name
        self._trim_mapping(self.subagent_names, MAX_PARSER_TRACKED_TOOLS)
        normalized_status = _normalise_subagent_status(status)
        return [
            {
                "type": "subagent",
                "agent_id": normalized_agent_id,
                "name": normalized_name,
                "action": self._normalise_collab_tool(action),
                "call_id": str(call_id)[:200] if call_id is not None else None,
                "status": normalized_status,
                "task": _bounded_text(task, 1000) if task is not None else None,
                "summary": _bounded_text(summary, 1000) if summary is not None else None,
                "model_id": _bounded_text(model_id, MAX_SUBAGENT_MODEL_CHARS) if model_id else None,
                "harness_id": _bounded_text(harness_id, 80) if harness_id else None,
            }
        ]

    def _subagent_step(
        self,
        *,
        agent_id: Any,
        step_type: str,
        status: str | None = None,
        text: Any = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        normalized_agent_id = str(agent_id or "").strip()[:160]
        if not normalized_agent_id:
            return []
        normalized_text = (
            _bounded_text(text, MAX_SUBAGENT_STEP_TEXT_CHARS) if isinstance(text, str) and text.strip() else None
        )
        normalized_calls: list[dict[str, Any]] = []
        for call in (tool_calls or [])[:MAX_SUBAGENT_STEP_TOOL_CALLS]:
            if not isinstance(call, dict):
                continue
            name = str(call.get("name") or "tool").strip()[:100] or "tool"
            raw_input = call.get("input")
            normalized_calls.append(
                {
                    "name": name,
                    "input": _bounded_text(
                        raw_input if isinstance(raw_input, str) else "", MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS
                    ),
                }
            )
        if normalized_text is None and not normalized_calls:
            return []
        return [
            {
                "type": "subagent_step",
                "agent_id": normalized_agent_id,
                "step_type": step_type,
                "status": status,
                "text": normalized_text,
                "tool_calls": normalized_calls,
            }
        ]

    def _parse_collab_item(self, event: dict[str, Any], item: dict[str, Any], item_kind: str) -> list[dict[str, Any]]:
        call_id = item.get("id") if item.get("id") is not None else event.get("id")
        tool = self._normalise_collab_tool(item.get("tool") or item.get("name") or "collab")
        raw_tool_status = str(item.get("status") or ("in_progress" if item_kind == "item.started" else "completed"))
        tool_status = _normalise_subagent_status(raw_tool_status) or "working"
        receiver_ids: list[str] = []
        for value in item.get("receiver_thread_ids") or []:
            if isinstance(value, str) and value and value not in receiver_ids and len(receiver_ids) < 32:
                receiver_ids.append(value)
        receiver_names: dict[str, str] = {}
        for receiver in item.get("receiver_agents") or []:
            if not isinstance(receiver, dict):
                continue
            thread_id = receiver.get("thread_id")
            nickname = receiver.get("agent_nickname") or receiver.get("name")
            if isinstance(thread_id, str) and thread_id:
                if thread_id not in receiver_ids and len(receiver_ids) < 32:
                    receiver_ids.append(thread_id)
                if isinstance(nickname, str) and nickname.strip():
                    receiver_names[thread_id] = nickname.strip()[:MAX_SUBAGENT_NAME_CHARS]
        if not receiver_ids:
            return []
        raw_states = item.get("agents_states")
        agents_states = raw_states if isinstance(raw_states, dict) else {}
        prompt = item.get("prompt")
        model_id = item.get("model")
        harness_id = item.get("harness_id") or item.get("harness")
        events: list[dict[str, Any]] = []
        for agent_id in receiver_ids:
            raw_state = agents_states.get(agent_id)
            state_status: str | None = None
            state_message: str | None = None
            if isinstance(raw_state, dict):
                state_status = _normalise_subagent_status(raw_state.get("status"))
                if isinstance(raw_state.get("message"), str):
                    state_message = raw_state["message"]
            elif isinstance(raw_state, str):
                state_status = _normalise_subagent_status(raw_state)
            if state_status is not None:
                status: str | None = state_status
            elif tool_status == "failed":
                status = "failed"
            elif tool_status == "interrupted":
                status = "interrupted"
            elif tool == "close_agent" and tool_status == "completed":
                status = "completed"
            elif tool == "spawn_agent":
                status = "starting" if raw_tool_status in ("in_progress", "started", "pending_init") else "working"
            elif tool == "resume_agent":
                status = "starting" if raw_tool_status in ("in_progress", "started") else "working"
            elif tool in ("send_input", "send_message", "followup_task") and tool_status == "working":
                status = "working"
            else:
                status = None
            task = prompt if tool in ("spawn_agent", "resume_agent", "followup_task") else None
            summary = state_message
            if summary is None and tool in ("send_input", "send_message") and isinstance(prompt, str):
                summary = prompt
            events.extend(
                self._subagent(
                    agent_id=agent_id,
                    name=receiver_names.get(agent_id),
                    action=tool,
                    call_id=call_id,
                    status=status,
                    task=task,
                    summary=summary,
                    model_id=model_id,
                    harness_id=harness_id,
                )
            )
            if isinstance(state_message, str) and state_message.strip():
                trimmed = state_message.strip()
                if self.subagent_last_message.get(agent_id) != trimmed:
                    self.subagent_last_message[agent_id] = trimmed
                    self._trim_mapping(self.subagent_last_message, MAX_PARSER_TRACKED_TOOLS)
                    events.extend(
                        self._subagent_step(
                            agent_id=agent_id,
                            step_type="status",
                            status=status,
                            text=trimmed,
                        )
                    )
        return events

    def _parse_codex(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        kind = str(event.get("type") or "")
        if kind == "thread.started":
            session_id = event.get("thread_id")
            return [{"type": "session", "session_id": session_id}] if isinstance(session_id, str) else []
        if kind in ("item.started", "item.completed"):
            item = _mapping(event.get("item"))
            item_type = str(item.get("type") or "")
            if item_type in ("collab_tool_call", "collab_agent_tool_call", "CollabAgentToolCall"):
                return self._parse_collab_item(event, item, kind)
            if item_type == "agent_message" and kind == "item.completed":
                return self._delta(item.get("text"))
            if item_type in ("reasoning", "todo_list"):
                return []
            if item_type == "error" and item.get("severity") == "warning":
                return []
            if item_type:
                status = "completed" if kind == "item.completed" else "started"
                if status == "completed" and item.get("exit_code") not in (None, 0):
                    status = "failed"
                name = "shell" if item_type == "command_execution" else item_type
                return self._tool(
                    name=name,
                    status=status,
                    call_id=str(item.get("id")) if item.get("id") is not None else None,
                    summary=self._tool_summary(item),
                )
            return []
        if kind == "turn.completed":
            usage = event.get("usage")
            return [{"type": "usage", "usage": usage}] if isinstance(usage, dict) else []
        if kind in ("turn.failed", "error"):
            error = event.get("error")
            message = error.get("message") if isinstance(error, dict) else event.get("message")
            return [{"type": "error", "message": str(message or event.get("type") or "Codex reported an error")}]
        return []

    def _parse_content_blocks(
        self, blocks: Any, *, record_tools: bool, text_only_when_no_stream: bool
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if not isinstance(blocks, list):
            return events
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "")
            if block_type == "text" and (not text_only_when_no_stream or not self.saw_stream_delta):
                events.extend(self._delta(block.get("text")))
            elif block_type == "tool_use" and record_tools:
                call_id = str(block.get("id")) if block.get("id") is not None else None
                input_value = block.get("input")
                tool_name = str(block.get("name") or "tool")
                if call_id and tool_name.lower() in ("task", "agent", "subagent", "delegate"):
                    input_map = input_value if isinstance(input_value, dict) else {}
                    worker_name = (
                        input_map.get("description") or input_map.get("subagent_type") or input_map.get("name")
                    )
                    worker_task = input_map.get("prompt") or input_map.get("description")
                    self.subagent_calls[call_id] = call_id
                    self._trim_mapping(self.subagent_calls, MAX_PARSER_TRACKED_TOOLS)
                    events.extend(
                        self._subagent(
                            agent_id=call_id,
                            name=worker_name,
                            action="spawn_agent",
                            call_id=call_id,
                            status="starting",
                            task=worker_task,
                        )
                    )
                    continue
                if call_id and isinstance(input_value, dict) and not input_value and self.tool_input_json.get(call_id):
                    summary = _json_summary(self.tool_input_json[call_id])
                else:
                    summary = self._tool_summary(block)
                events.extend(
                    self._tool(
                        name=tool_name,
                        status="started",
                        call_id=call_id,
                        summary=summary,
                    )
                )
            elif block_type == "tool_result":
                call_id = str(block.get("tool_use_id")) if block.get("tool_use_id") is not None else None
                is_error = block.get("is_error") is True
                if call_id and call_id in self.subagent_calls:
                    events.extend(
                        self._subagent(
                            agent_id=call_id,
                            name=self.subagent_names.get(call_id),
                            action="worker_result",
                            call_id=call_id,
                            status="failed" if is_error else "completed",
                            summary=self._tool_result_summary(block.get("content")),
                        )
                    )
                    continue
                known_name = self.tool_states.get(call_id or "", {}).get("name", "tool")
                events.extend(
                    self._tool(
                        name=known_name,
                        status="failed" if is_error else "completed",
                        call_id=call_id,
                        summary=self._tool_result_summary(block.get("content")),
                    )
                )
        return events

    def _parse_claude_child(self, parent_id: str, kind: str, event: dict[str, Any]) -> list[dict[str, Any]]:
        message = _mapping(event.get("message"))
        blocks = message.get("content")
        if not isinstance(blocks, list):
            return []
        if kind == "assistant":
            texts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                block_type = str(block.get("type") or "")
                if block_type == "text":
                    text = block.get("text")
                    if isinstance(text, str) and text.strip():
                        texts.append(text)
                elif block_type == "tool_use":
                    raw_input = block.get("input")
                    tool_calls.append(
                        {
                            "name": str(block.get("name") or "tool"),
                            "input": _json_summary(raw_input) if raw_input is not None else "",
                        }
                    )
            return self._subagent_step(
                agent_id=parent_id,
                step_type="assistant",
                text="\n".join(texts) if texts else None,
                tool_calls=tool_calls,
            )
        if kind == "user":
            events: list[dict[str, Any]] = []
            for block in blocks:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                events.extend(
                    self._subagent_step(
                        agent_id=parent_id,
                        step_type="tool_result",
                        status="failed" if block.get("is_error") is True else "completed",
                        text=self._tool_result_summary(block.get("content")),
                    )
                )
            return events
        return []

    def _parse_claude(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        kind = str(event.get("type") or "")
        parent_id = event.get("parent_tool_use_id")
        if isinstance(parent_id, str) and parent_id.strip():
            if kind == "stream_event":
                return []
            if kind in ("assistant", "user"):
                return self._parse_claude_child(parent_id.strip(), kind, event)
        if kind == "system":
            session_id = event.get("session_id")
            return [{"type": "session", "session_id": session_id}] if isinstance(session_id, str) else []
        if kind == "stream_event":
            inner = _mapping(event.get("event"))
            inner_type = str(inner.get("type") or "")
            if inner_type == "content_block_delta":
                delta = _mapping(inner.get("delta"))
                if delta.get("type") == "text_delta":
                    self.saw_stream_delta = True
                    return self._delta(delta.get("text"))
                if delta.get("type") == "input_json_delta":
                    index = inner.get("index")
                    call_id = self.stream_tool_indices.get(index) if isinstance(index, int) else None
                    if call_id and isinstance(delta.get("partial_json"), str):
                        self._remember_tool_input(call_id, delta["partial_json"])
                return []
            if inner_type == "content_block_start":
                block = _mapping(inner.get("content_block"))
                if block.get("type") == "tool_use":
                    call_id = str(block.get("id")) if block.get("id") is not None else None
                    index = inner.get("index")
                    if isinstance(index, int) and call_id:
                        self.stream_tool_indices[index] = call_id
                        self._trim_mapping(self.stream_tool_indices, MAX_PARSER_TRACKED_TOOLS)
                    tool_name = str(block.get("name") or "tool")
                    raw_input = block.get("input")
                    input_map = raw_input if isinstance(raw_input, dict) else {}
                    if call_id and tool_name.lower() in ("task", "agent", "subagent", "delegate"):
                        self.subagent_calls[call_id] = call_id
                        self._trim_mapping(self.subagent_calls, MAX_PARSER_TRACKED_TOOLS)
                        return self._subagent(
                            agent_id=call_id,
                            name=(
                                input_map.get("description") or input_map.get("subagent_type") or input_map.get("name")
                            ),
                            action="spawn_agent",
                            call_id=call_id,
                            status="starting",
                            task=input_map.get("prompt") or input_map.get("description"),
                        )
                    return self._tool(
                        name=tool_name,
                        status="started",
                        call_id=call_id,
                        summary=self._tool_summary(block),
                    )
            return []
        if kind == "assistant":
            message = _mapping(event.get("message"))
            return self._parse_content_blocks(message.get("content"), record_tools=True, text_only_when_no_stream=True)
        if kind == "user":
            message = _mapping(event.get("message"))
            return self._parse_content_blocks(
                message.get("content"), record_tools=False, text_only_when_no_stream=False
            )
        if kind == "result":
            events: list[dict[str, Any]] = []
            subtype = str(event.get("subtype") or "success")
            if subtype != "success":
                events.append({"type": "error", "message": _bounded_text(event.get("result") or subtype, 1000)})
            elif not self.saw_text and isinstance(event.get("result"), str):
                events.extend(self._delta(event.get("result")))
            usage = event.get("usage")
            if isinstance(usage, dict):
                events.append({"type": "usage", "usage": usage, "cost_usd": event.get("total_cost_usd")})
            session_id = event.get("session_id")
            if isinstance(session_id, str):
                events.append({"type": "session", "session_id": session_id})
            return events
        return []

    def _parse_opencode(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        kind = str(event.get("type") or "")
        if kind == "step_start":
            return []
        if kind == "text":
            part = _mapping(event.get("part"))
            text = part.get("text")
            if not isinstance(text, str):
                return []
            part_id = str(part.get("id")) if part.get("id") is not None else f"anonymous-{self.anonymous_parts}"
            if part.get("id") is None:
                self.anonymous_parts += 1
            previous = self.parts.get(part_id, "")
            delta = text[len(previous) :] if previous and text.startswith(previous) else text
            self.parts[part_id] = text
            self._trim_mapping(self.parts, MAX_PARSER_TRACKED_PARTS)
            return self._delta(delta)
        if kind in ("tool_use", "tool", "tool_call"):
            part = _mapping(event.get("part"))
            tool = _mapping(event.get("tool")) if isinstance(event.get("tool"), dict) else part
            raw_state = event.get("state")
            state = _mapping(raw_state) if isinstance(raw_state, dict) else _mapping(part.get("state"))
            status = str(state.get("status") or event.get("status") or "completed")
            if status in ("pending", "running", "in_progress"):
                status = "started"
            elif status in ("error", "errored"):
                status = "failed"
            else:
                status = "completed"
            call_id = event.get("id") or part.get("id") or event.get("call_id")
            name = event.get("name") or part.get("tool") or tool.get("name") or "tool"
            return self._tool(
                name=str(name),
                status=status,
                call_id=str(call_id) if call_id is not None else None,
                summary=self._tool_summary({"command": event.get("command"), "input": state.get("input") or tool}),
            )
        if kind in ("step_finish", "usage"):
            usage = event.get("usage")
            if not isinstance(usage, dict):
                part = _mapping(event.get("part"))
                usage = part.get("tokens") if isinstance(part.get("tokens"), dict) else part.get("usage")
            return [{"type": "usage", "usage": usage}] if isinstance(usage, dict) else []
        if kind == "error":
            error = _mapping(event.get("error"))
            data = _mapping(error.get("data"))
            message = data.get("message") or error.get("message") or error.get("name") or "OpenCode reported an error"
            return [{"type": "error", "message": _bounded_text(message, 1000)}]
        return []

    def _parse_generic(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        kind = str(event.get("type") or "")
        if kind in ("subagent", "worker", "subagent.updated", "worker.updated", "subagent.started", "worker.started"):
            default_status = "starting" if kind.endswith(".started") else None
            agent_id = event.get("agent_id") or event.get("thread_id") or event.get("id") or event.get("call_id")
            return self._subagent(
                agent_id=agent_id,
                name=event.get("name") or event.get("agent_nickname"),
                action=event.get("action") or event.get("tool") or "subagent",
                call_id=event.get("call_id") or event.get("id"),
                status=event.get("status") or default_status,
                task=event.get("task") or event.get("prompt"),
                summary=event.get("summary") or event.get("message"),
                model_id=event.get("model_id") or event.get("model"),
                harness_id=event.get("harness_id") or event.get("harness"),
            )
        if kind in ("system", "init"):
            session_id = event.get("session_id") or event.get("thread_id")
            return [{"type": "session", "session_id": session_id}] if isinstance(session_id, str) else []
        if kind in ("stream_event",):
            return self._parse_claude(event)
        if kind in ("content_block_delta", "text_delta"):
            delta = _mapping(event.get("delta"))
            return self._delta(delta.get("text") or event.get("text"))
        if kind in ("text", "delta", "message"):
            text = event.get("text") or event.get("delta")
            if isinstance(text, dict):
                text = text.get("text")
            if isinstance(text, str):
                return self._delta(text)
            part = _mapping(event.get("part"))
            return self._delta(part.get("text"))
        if kind in ("assistant", "message_delta"):
            message = _mapping(event.get("message"))
            blocks = message.get("content")
            if blocks is not None:
                return self._parse_content_blocks(blocks, record_tools=True, text_only_when_no_stream=True)
            return self._delta(event.get("text") or message.get("text"))
        if kind in ("tool_use", "tool_call", "tool_result", "tool"):
            call_id = event.get("id") or event.get("tool_use_id") or event.get("call_id")
            status = str(event.get("status") or ("failed" if event.get("is_error") else "completed"))
            if status in ("pending", "running", "in_progress"):
                status = "started"
            elif status not in ("started", "completed", "failed"):
                status = "completed"
            return self._tool(
                name=str(event.get("name") or event.get("tool") or "tool"),
                status=status,
                call_id=str(call_id) if call_id is not None else None,
                summary=self._tool_summary(event),
            )
        if kind in ("result", "finished"):
            events: list[dict[str, Any]] = []
            if isinstance(event.get("result"), str) and not self.saw_text:
                events.extend(self._delta(event.get("result")))
            usage = event.get("usage")
            if isinstance(usage, dict):
                events.append({"type": "usage", "usage": usage, "cost_usd": event.get("total_cost_usd")})
            session_id = event.get("session_id")
            if isinstance(session_id, str):
                events.append({"type": "session", "session_id": session_id})
            return events
        if kind in ("error", "failed"):
            error = event.get("error")
            message = error.get("message") if isinstance(error, dict) else event.get("message")
            return [{"type": "error", "message": _bounded_text(message or "Harness reported an error", 1000)}]
        return []


class AgentRunManager:
    def __init__(
        self,
        *,
        state_path: Path,
        emit,
        thread_store,
        registry,
        terminals: TerminalManager,
        redactor,
    ) -> None:
        self.state_path = state_path
        self.records_dir = state_path.with_suffix(".d")
        self.split_storage = False
        self._checkpoint_ms: dict[str, int] = {}
        self._checkpoint_chars: dict[str, int] = {}
        self.emit = emit
        self.thread_store = thread_store
        self.registry = registry
        self.terminals = terminals
        self.redactor = redactor
        self.runs: dict[str, dict[str, Any]] = {}
        self.terminal_runs: dict[str, str] = {}
        self.parsers: dict[str, HarnessStreamParser] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.worker_task: asyncio.Task | None = None
        self.reconciled_ids: list[str] = []
        self._load()
        self._reconcile()

    @staticmethod
    def _safe_run_id(run_id: Any) -> str:
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", run_id) or run_id in (".", ".."):
            raise RuntimeError("malformed agent run id")
        return run_id

    def _record_path(self, run_id: str) -> Path:
        return self.records_dir / f"{self._safe_run_id(run_id)}.json"

    def _adopt_record(self, record: dict[str, Any]) -> None:
        run_id = str(record.get("run_id"))
        self.runs[run_id] = record
        terminal_id = record.get("terminal_id")
        if isinstance(terminal_id, str) and terminal_id:
            self.terminal_runs[terminal_id] = run_id
        if record.get("thread_restore_pending") and run_id not in self.reconciled_ids:
            self.reconciled_ids.append(run_id)

    def _adopt_record_files(self, *, prune_unindexed: bool) -> None:
        if not self.records_dir.is_dir():
            return
        for record_path in sorted(self.records_dir.glob("*.json")):
            run_id = record_path.stem
            if run_id in self.runs:
                continue
            try:
                self._safe_run_id(run_id)
                _record_version, record_data = read_versioned(record_path)
                if not isinstance(record_data, dict) or record_data.get("schema") != RUN_RECORD_SCHEMA:
                    continue
                record = record_data.get("run")
                if not isinstance(record, dict) or record.get("run_id") != run_id:
                    continue
            except Exception:
                continue
            pending_restore = bool(record.get("thread_restore_pending"))
            if pending_restore or record.get("status") in ACTIVE_STATUSES or not prune_unindexed:
                self._adopt_record(record)
                continue
            with contextlib.suppress(OSError):
                record_path.unlink()

    def _load(self) -> None:
        index_present = False
        if self.state_path.exists():
            _version, data = read_versioned(self.state_path)
            if not isinstance(data, dict):
                raise RuntimeError(f"malformed agent run state in {self.state_path}")
            if data.get("schema") == RUN_INDEX_SCHEMA:
                self.split_storage = True
                index_present = True
                entries = data.get("runs")
                if not isinstance(entries, list):
                    raise RuntimeError(f"malformed agent run index in {self.state_path}")
                for entry in entries:
                    if not isinstance(entry, dict):
                        raise RuntimeError(f"malformed agent run index entry in {self.state_path}")
                    run_id = self._safe_run_id(entry.get("run_id"))
                    record_path = self._record_path(run_id)
                    if not record_path.exists():
                        continue
                    _record_version, record_data = read_versioned(record_path)
                    if not isinstance(record_data, dict) or record_data.get("schema") != RUN_RECORD_SCHEMA:
                        raise RuntimeError(f"malformed agent run record for {run_id}")
                    record = record_data.get("run")
                    if not isinstance(record, dict) or record.get("run_id") != run_id:
                        raise RuntimeError(f"malformed agent run record for {run_id}")
                    self._adopt_record(record)
            else:
                for run_id, record in data.items():
                    self._safe_run_id(run_id)
                    if not isinstance(record, dict) or record.get("run_id") != run_id:
                        raise RuntimeError(f"malformed agent run record in {self.state_path}")
                    self._adopt_record(record)
        self._adopt_record_files(prune_unindexed=index_present)

    def _reconcile(self) -> None:
        changed: list[str] = []
        for run_id, run in self.runs.items():
            if run.get("status") not in ACTIVE_STATUSES:
                continue
            run["status"] = "failed"
            run["error"] = "broker_restarted"
            run["finished_at_ms"] = now_ms()
            run["updated_at_ms"] = now_ms()
            run["receipt"] = {"reconciled": True, "reason": "broker_restarted"}
            run["thread_restore_pending"] = True
            if run_id not in self.reconciled_ids:
                self.reconciled_ids.append(run_id)
            changed.append(run_id)
        if changed:
            self._save_records(changed, prune=False)

    def _index_payload(self) -> dict[str, Any]:
        entries = [
            {
                "run_id": run_id,
                "thread_id": run.get("thread_id"),
                "status": run.get("status"),
                "created_at_ms": run.get("created_at_ms"),
                "updated_at_ms": run.get("updated_at_ms"),
                "terminal_id": run.get("terminal_id"),
            }
            for run_id, run in sorted(self.runs.items())
        ]
        return {"schema": RUN_INDEX_SCHEMA, "runs": entries}

    def _redacted_record_bytes(self, run: dict[str, Any]) -> int:
        return len(canonical(self.redactor.value(run)).encode("utf-8"))

    def _enforce_run_budget(self, run: dict[str, Any]) -> bool:
        """Trim bounded fields until the redacted record fits the response budget.

        Processed text can expand up to six times under JSON control-character
        escaping, so the character and UTF-8 limits alone do not bound the
        serialized record returned by run.get and run.stop. Tools and raw output
        are trimmed before the assistant reply.
        """
        if self._redacted_record_bytes(run) <= MAX_RUN_RECORD_BYTES:
            return False
        changed = False
        tools = run.get("tools")
        if isinstance(tools, list) and tools:
            while tools and self._redacted_record_bytes(run) > MAX_RUN_RECORD_BYTES:
                tools.pop(0)
                run["tools_truncated"] = True
                changed = True
        if self._redacted_record_bytes(run) <= MAX_RUN_RECORD_BYTES:
            return changed
        subagents = run.get("subagents")
        if isinstance(subagents, list) and subagents:
            while subagents and self._redacted_record_bytes(run) > MAX_RUN_RECORD_BYTES:
                subagents.pop(0)
                run["subagents_truncated"] = True
                changed = True
        if self._redacted_record_bytes(run) <= MAX_RUN_RECORD_BYTES:
            return changed
        raw = str(run.get("raw_output") or "")
        if raw:
            low, high = 0, len(raw)
            while low < high:
                mid = (low + high + 1) // 2
                run["raw_output"] = raw[len(raw) - mid :] if mid else ""
                if self._redacted_record_bytes(run) <= MAX_RUN_RECORD_BYTES:
                    low = mid
                else:
                    high = mid - 1
            run["raw_output"] = raw[len(raw) - low :] if low else ""
            run["raw_truncated"] = True
            changed = True
            if self._redacted_record_bytes(run) <= MAX_RUN_RECORD_BYTES:
                return changed
        text = str(run.get("assistant_text") or "")
        if text:
            allowed = 0
            used_json = 0
            for character in text:
                size = _json_char_bytes(character)
                if used_json + size > MAX_RUN_ASSISTANT_JSON_BYTES:
                    break
                used_json += size
                allowed += 1
            if allowed < len(text):
                run["assistant_text"] = text[:allowed]
                run["assistant_chars"] = allowed
                run["output_truncated"] = True
                changed = True
                text = run["assistant_text"]
            if self._redacted_record_bytes(run) > MAX_RUN_RECORD_BYTES:
                low, high = 0, len(text)
                while low < high:
                    mid = (low + high + 1) // 2
                    run["assistant_text"] = text[:mid]
                    if self._redacted_record_bytes(run) <= MAX_RUN_RECORD_BYTES:
                        low = mid
                    else:
                        high = mid - 1
                run["assistant_text"] = text[:low]
                run["assistant_chars"] = low
                run["output_truncated"] = True
                changed = True
        return changed

    def _write_record(self, run_id: str) -> None:
        run = self.runs.get(run_id)
        if run is None:
            return
        self._enforce_run_budget(run)
        ensure_private_dir(self.records_dir)
        payload = self.redactor.value({"schema": RUN_RECORD_SCHEMA, "run": copy.deepcopy(run)})
        write_versioned(self._record_path(run_id), payload)

    def _write_index(self) -> None:
        write_versioned(self.state_path, self.redactor.value(self._index_payload()))

    def _ensure_split(self) -> None:
        if self.split_storage:
            return
        ensure_private_dir(self.records_dir)
        for run_id in list(self.runs):
            self._write_record(run_id)
        self.split_storage = True
        self._write_index()

    def _save_records(self, run_ids: list[str], *, prune: bool = True) -> None:
        removed_ids = self._prune() if prune else []
        self._ensure_split()
        saved: list[str] = []
        for run_id in run_ids:
            if run_id in self.runs:
                self._write_record(run_id)
                saved.append(run_id)
        self._write_index()
        for run_id in removed_ids:
            with contextlib.suppress(OSError):
                self._record_path(run_id).unlink()
        timestamp = now_ms()
        for run_id in saved:
            run = self.runs.get(run_id)
            if run is not None:
                self._checkpoint_ms[run_id] = timestamp
                self._checkpoint_chars[run_id] = int(run.get("assistant_chars") or 0)

    def _checkpoint_run(self, run_id: str, outgoing: list[tuple[str, dict[str, Any]]]) -> None:
        run = self.runs.get(run_id)
        if run is None:
            return
        timestamp = now_ms()
        chars = int(run.get("assistant_chars") or 0)
        non_delta = any(not event_type.startswith("run.delta") for event_type, _ in outgoing)
        due = (
            timestamp - self._checkpoint_ms.get(run_id, 0) >= RUN_RECORD_CHECKPOINT_MS
            or chars - self._checkpoint_chars.get(run_id, 0) >= RUN_RECORD_CHECKPOINT_CHARS
        )
        if non_delta or due:
            self._save_records([run_id])

    def _prune(self) -> list[str]:
        if len(self.runs) <= MAX_RECORDED_RUNS:
            return []
        ordered = sorted(self.runs.items(), key=lambda item: int(item[1].get("created_at_ms", 0)))
        remove_count = len(ordered) - MAX_RECORDED_RUNS
        removed: list[str] = []
        for run_id, run in ordered:
            if len(removed) >= remove_count:
                break
            if run.get("status") in ACTIVE_STATUSES:
                continue
            self.runs.pop(run_id, None)
            terminal_id = run.get("terminal_id")
            if isinstance(terminal_id, str):
                self.terminal_runs.pop(terminal_id, None)
            self.locks.pop(run_id, None)
            self._checkpoint_ms.pop(run_id, None)
            self._checkpoint_chars.pop(run_id, None)
            removed.append(run_id)
        return removed

    def notify(self, event: dict[str, Any]) -> None:
        kind = str(event.get("event") or "")
        if kind.startswith("terminal."):
            self.queue.put_nowait(event)

    async def start_worker(self) -> None:
        if self.worker_task is not None:
            return
        self.worker_task = asyncio.create_task(self._consume())
        cleared: list[str] = []
        for run_id in list(self.reconciled_ids):
            run = self.runs.get(run_id)
            if not run:
                continue
            durable = await self._restore_thread_status(run, "active")
            if durable and run.get("thread_restore_pending"):
                run.pop("thread_restore_pending", None)
                cleared.append(run_id)
            with contextlib.suppress(Exception):
                await self.emit("run.failed", self._event_payload(run))
        self.reconciled_ids.clear()
        if cleared:
            with contextlib.suppress(Exception):
                self._save_records(cleared, prune=False)

    async def shutdown(self) -> None:
        if self.worker_task is None:
            return
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.queue.join(), timeout=2.0)
        self.worker_task.cancel()
        with contextlib.suppress(BaseException):
            await self.worker_task
        self.worker_task = None

    def _lock(self, run_id: str) -> asyncio.Lock:
        lock = self.locks.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            self.locks[run_id] = lock
        return lock

    def _event_payload(self, run: dict[str, Any], **extra: Any) -> dict[str, Any]:
        payload = {
            "run_id": run["run_id"],
            "thread_id": run.get("thread_id"),
            "harness_id": run.get("harness_id"),
            "model_id": run.get("model_id"),
            "effort_id": run.get("effort_id"),
            "permission_mode": run.get("permission_mode"),
            "status": run.get("status"),
            "exit_code": run.get("exit_code"),
            "error": run.get("error"),
            "usage": copy.deepcopy(run.get("usage") or {}),
            "assistant_chars": run.get("assistant_chars", len(run.get("assistant_text", ""))),
            "assistant_sha256": run.get("assistant_sha256"),
            "harness_session_id": run.get("harness_session_id"),
            "output_truncated": bool(run.get("output_truncated")),
            "raw_truncated": bool(run.get("raw_truncated")),
            "tools_truncated": bool(run.get("tools_truncated")),
            "subagents_truncated": bool(run.get("subagents_truncated")),
            "subagent_count": len(run.get("subagents") or []) if isinstance(run.get("subagents"), list) else 0,
            "subagents": copy.deepcopy(run.get("subagents") or []),
            "timed_out": bool(run.get("timed_out")),
            "timeout_seconds": run.get("timeout_seconds"),
            "receipt": copy.deepcopy(run.get("receipt")),
            "started_at_ms": run.get("started_at_ms"),
            "finished_at_ms": run.get("finished_at_ms"),
        }
        payload.update(extra)
        return payload

    async def prepare(self, payload: dict[str, Any]) -> dict[str, Any]:
        run_id = new_id()
        created = now_ms()
        prompt = str(payload.get("prompt") or "")
        record = {
            "run_id": run_id,
            "thread_id": payload.get("thread_id"),
            "harness_id": payload.get("harness_id"),
            "model_id": payload.get("model_id"),
            "effort_id": payload.get("effort_id"),
            "permission_mode": payload.get("permission_mode"),
            "provider_id": payload.get("provider_id"),
            "cwd": payload.get("cwd"),
            "timeout_seconds": payload.get("timeout_seconds", 0.0),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "prompt_chars": len(prompt),
            "provenance": copy.deepcopy(payload.get("provenance") or {"kind": "user"}),
            "command_preview": copy.deepcopy(payload.get("display_argv") or []),
            "status": "starting",
            "created_at_ms": created,
            "updated_at_ms": created,
            "started_at_ms": None,
            "finished_at_ms": None,
            "terminal_id": None,
            "pid": None,
            "pgid": None,
            "exit_code": None,
            "assistant_text": "",
            "assistant_chars": 0,
            "assistant_sha256": None,
            "raw_output": "",
            "output_truncated": False,
            "raw_truncated": False,
            "tools_truncated": False,
            "subagents_truncated": False,
            "timed_out": False,
            "tools": [],
            "subagents": [],
            "usage": {},
            "harness_session_id": None,
            "error": None,
            "receipt": None,
            "assistant_message_id": None,
        }
        self.runs[run_id] = record
        self._save_records([run_id])
        with contextlib.suppress(Exception):
            await self.emit("run.requested", self._event_payload(record))
        return copy.deepcopy(record)

    async def attach_terminal(self, run_id: str, terminal: Terminal, display_argv: list[str]) -> dict[str, Any]:
        late_stop = False
        async with self._lock(run_id):
            run = self.runs.get(run_id)
            if run is None:
                raise ValueError("unknown run")
            if run.get("status") != "starting":
                late_stop = True
            else:
                run.update(
                    {
                        "status": "running",
                        "terminal_id": terminal.terminal_id,
                        "pid": terminal.process.pid,
                        "pgid": terminal.pgid,
                        "started_at_ms": terminal.started_at_ms,
                        "updated_at_ms": now_ms(),
                        "command_preview": display_argv,
                    }
                )
                self.terminal_runs[terminal.terminal_id] = run_id
                self.parsers[run_id] = HarnessStreamParser(str(run.get("harness_id") or ""))
                self._save_records([run_id])
                result = copy.deepcopy(run)
        if late_stop:
            with contextlib.suppress(Exception):
                await self.terminals.stop(terminal.terminal_id)
            current = self.runs.get(run_id)
            if current is None:
                raise ValueError("unknown run")
            return copy.deepcopy(current)
        with contextlib.suppress(Exception):
            await self.emit("run.started", self._event_payload(result))
        return result

    async def fail_before_start(self, run_id: str, error: str) -> dict[str, Any]:
        async with self._lock(run_id):
            run = self.runs.get(run_id)
            if run is None:
                raise ValueError("unknown run")
            if run.get("status") in TERMINAL_STATUSES:
                self._enforce_run_budget(run)
                return copy.deepcopy(run)
            message = error[:1000]
            durable = await self._restore_thread_status(run, "active")
            if durable:
                run.pop("thread_restore_pending", None)
            else:
                run["thread_restore_pending"] = True
            run["status"] = "failed"
            run["error"] = message
            run["finished_at_ms"] = now_ms()
            run["updated_at_ms"] = now_ms()
            run["receipt"] = {
                "terminal_status": "not_started",
                "status": "failed",
                "error": message,
                "process_group_alive": False,
                "leader_alive": False,
                "escaped_processes_alive": False,
                "output_bytes": 0,
                "output_truncated": False,
            }
            self._save_records([run_id])
            result = copy.deepcopy(run)
        with contextlib.suppress(Exception):
            await self.emit("run.failed", self._event_payload(result))
        return result

    def has_active_for_thread(self, thread_id: str) -> bool:
        return any(
            run.get("thread_id") == thread_id and run.get("status") in ACTIVE_STATUSES for run in self.runs.values()
        )

    async def _consume(self) -> None:
        while True:
            event = await self.queue.get()
            try:
                await self._handle_terminal_event(event)
            except asyncio.CancelledError:
                self.queue.task_done()
                raise
            except Exception as error:
                run_id = self.terminal_runs.get(str((event.get("payload") or {}).get("terminal_id") or ""))
                run = self.runs.get(run_id or "")
                if run is not None and run.get("status") in ACTIVE_STATUSES and run_id:
                    run["error"] = f"run stream processing failed: {error}"[:1000]
                    run["updated_at_ms"] = now_ms()
                    with contextlib.suppress(Exception):
                        self._save_records([run_id])
                self.queue.task_done()
            else:
                self.queue.task_done()

    def _apply_parser_events(
        self, run: dict[str, Any], events: list[dict[str, Any]]
    ) -> list[tuple[str, dict[str, Any]]]:
        outgoing: list[tuple[str, dict[str, Any]]] = []
        for item in events:
            kind = item.get("type")
            if kind == "delta":
                text = str(item.get("text") or "")
                if not text:
                    continue
                current_text = str(run.get("assistant_text") or "")
                offset = len(current_text)
                remaining_chars = max(0, MAX_RUN_ASSISTANT_CHARS - len(current_text))
                remaining_bytes = max(0, MAX_RUN_ASSISTANT_BYTES - len(current_text.encode("utf-8")))
                remaining_json = max(0, MAX_RUN_ASSISTANT_JSON_BYTES - _json_string_bytes(current_text))
                candidate = text[:remaining_chars]
                candidate_bytes = len(candidate.encode("utf-8"))
                candidate_json = _json_string_bytes(candidate)
                if candidate_bytes <= remaining_bytes and candidate_json <= remaining_json:
                    accepted = candidate
                else:
                    accepted_parts: list[str] = []
                    used_bytes = 0
                    used_json = 0
                    for character in candidate:
                        size = len(character.encode("utf-8"))
                        json_size = _json_char_bytes(character)
                        if used_bytes + size > remaining_bytes or used_json + json_size > remaining_json:
                            break
                        accepted_parts.append(character)
                        used_bytes += size
                        used_json += json_size
                    accepted = "".join(accepted_parts)
                if len(accepted) < len(text):
                    run["output_truncated"] = True
                if accepted:
                    run["assistant_text"] = str(run.get("assistant_text") or "") + accepted
                    run["assistant_chars"] = offset + len(accepted)
                    if run.get("status") == "running":
                        run["status"] = "streaming"
                    outgoing.append(
                        (
                            "run.delta",
                            {
                                "run_id": run["run_id"],
                                "thread_id": run.get("thread_id"),
                                "text": accepted,
                                "offset": offset,
                            },
                        )
                    )
            elif kind == "tool":
                tools = run.setdefault("tools", [])
                if not isinstance(tools, list):
                    tools = []
                    run["tools"] = tools
                if len(tools) >= MAX_RUN_TOOLS:
                    tools = tools[-(MAX_RUN_TOOLS - 1) :]
                    run["tools"] = tools
                    run["tools_truncated"] = True
                raw_call_id = item.get("call_id")
                call_id = raw_call_id[:200] if isinstance(raw_call_id, str) else raw_call_id
                entry = {
                    "name": str(item.get("name") or "tool")[:100],
                    "status": str(item.get("status") or "completed")[:40],
                    "call_id": call_id,
                    "summary": _bounded_json_text(
                        item.get("summary") or "", MAX_TOOL_SUMMARY_CHARS, MAX_TOOL_SUMMARY_JSON_BYTES
                    ),
                    "ts": now_ms(),
                }
                replaced = False
                if call_id:
                    for index, existing in enumerate(tools):
                        if existing.get("call_id") == call_id:
                            tools[index] = entry
                            replaced = True
                            break
                if not replaced:
                    tools.append(entry)
                while (
                    len(tools) > 1
                    and len(json.dumps(tools, ensure_ascii=False).encode("utf-8")) > MAX_RUN_TOOLS_JSON_BYTES
                ):
                    tools.pop(0)
                    run["tools_truncated"] = True
                if len(json.dumps(tools, ensure_ascii=False).encode("utf-8")) > MAX_RUN_TOOLS_JSON_BYTES:
                    entry["summary"] = _bounded_json_text(
                        entry.get("summary") or "", MAX_TOOL_SUMMARY_CHARS, MAX_TOOL_SUMMARY_JSON_BYTES // 2
                    )
                    run["tools_truncated"] = True
                outgoing.append(
                    ("run.tool", {"run_id": run["run_id"], "thread_id": run.get("thread_id"), "tool": entry})
                )
            elif kind == "subagent":
                entry = self._merge_subagent(run, item)
                if entry is not None:
                    outgoing.append(
                        (
                            "run.subagent",
                            {
                                "run_id": run["run_id"],
                                "thread_id": run.get("thread_id"),
                                "subagent": copy.deepcopy(entry),
                            },
                        )
                    )
            elif kind == "subagent_step":
                entry = self._append_subagent_step(run, item)
                if entry is not None:
                    outgoing.append(
                        (
                            "run.subagent",
                            {
                                "run_id": run["run_id"],
                                "thread_id": run.get("thread_id"),
                                "subagent": copy.deepcopy(entry),
                            },
                        )
                    )
            elif kind == "usage":
                usage = item.get("usage")
                if isinstance(usage, dict):
                    normalized = self._normalise_usage(usage, item.get("cost_usd"))
                    raw_usage = run.get("usage")
                    merged_usage: dict[str, Any] = dict(raw_usage) if isinstance(raw_usage, dict) else {}
                    merged_usage.update(normalized)
                    run["usage"] = merged_usage
                    outgoing.append(
                        (
                            "run.usage",
                            {"run_id": run["run_id"], "thread_id": run.get("thread_id"), "usage": merged_usage},
                        )
                    )
            elif kind == "session":
                session_id = item.get("session_id")
                if isinstance(session_id, str) and session_id:
                    run["harness_session_id"] = session_id[:200]
                    outgoing.append(
                        (
                            "run.session",
                            {
                                "run_id": run["run_id"],
                                "thread_id": run.get("thread_id"),
                                "session_id": session_id[:200],
                            },
                        )
                    )
            elif kind == "error":
                message = str(item.get("message") or "Harness reported an error")[:1000]
                run["error"] = message
                outgoing.append(
                    ("run.error", {"run_id": run["run_id"], "thread_id": run.get("thread_id"), "message": message})
                )
        run["updated_at_ms"] = now_ms()
        return outgoing

    @staticmethod
    def _subagent_json_bytes(subagents: list[dict[str, Any]]) -> int:
        try:
            return len(json.dumps(subagents, ensure_ascii=False).encode("utf-8"))
        except (TypeError, ValueError):
            return MAX_RUN_SUBAGENTS_JSON_BYTES + 1

    def _merge_subagent(self, run: dict[str, Any], item: dict[str, Any]) -> dict[str, Any] | None:
        raw_agent_id = item.get("agent_id")
        if not isinstance(raw_agent_id, str) or not raw_agent_id.strip():
            return None
        agent_id = raw_agent_id.strip()[:160]
        subagents = run.setdefault("subagents", [])
        if not isinstance(subagents, list):
            subagents = []
            run["subagents"] = subagents
        existing_index = next(
            (index for index, entry in enumerate(subagents) if entry.get("agent_id") == agent_id),
            -1,
        )
        existing = copy.deepcopy(subagents[existing_index]) if existing_index >= 0 else {}
        timestamp = now_ms()
        incoming_action = str(item.get("action") or "")[:60]
        action = incoming_action or str(existing.get("action") or "subagent")
        incoming_status = _normalise_subagent_status(item.get("status"))
        existing_status = str(existing.get("status") or "")
        status = incoming_status or existing_status or "starting"
        if run.get("status") in TERMINAL_STATUSES and status in SUBAGENT_ACTIVE_STATUSES:
            if run.get("status") == "stopped":
                status = "stopped"
            elif run.get("status") == "failed":
                status = "failed"
            else:
                status = "interrupted"
        if existing_status in SUBAGENT_TERMINAL_STATUSES and status in SUBAGENT_ACTIVE_STATUSES:
            if action == "resume_agent":
                existing["finished_at_ms"] = None
            else:
                status = existing_status
        if status not in SUBAGENT_STATUSES:
            status = existing_status if existing_status in SUBAGENT_STATUSES else "starting"
        incoming_name = _bounded_json_text(item.get("name") or "", MAX_SUBAGENT_NAME_CHARS, MAX_SUBAGENT_NAME_CHARS * 4)
        incoming_task = _bounded_json_text(item.get("task") or "", MAX_SUBAGENT_TASK_CHARS, MAX_SUBAGENT_TASK_CHARS * 4)
        incoming_summary = _bounded_json_text(
            item.get("summary") or "", MAX_SUBAGENT_SUMMARY_CHARS, MAX_SUBAGENT_SUMMARY_CHARS * 4
        )
        incoming_model = _bounded_json_text(
            item.get("model_id") or "", MAX_SUBAGENT_MODEL_CHARS, MAX_SUBAGENT_MODEL_CHARS * 4
        )
        incoming_harness = _bounded_json_text(item.get("harness_id") or "", 80, 320)
        raw_call_id = item.get("call_id")
        existing_model = str(existing.get("model_id") or "")[:MAX_SUBAGENT_MODEL_CHARS]
        entry = {
            "agent_id": agent_id,
            "name": incoming_name
            or str(existing.get("name") or f"worker-{len(subagents) + 1}")[:MAX_SUBAGENT_NAME_CHARS],
            "harness_id": incoming_harness or str(existing.get("harness_id") or run.get("harness_id") or "")[:80],
            "model_id": incoming_model or (existing_model or None),
            "task": incoming_task or str(existing.get("task") or "")[:MAX_SUBAGENT_TASK_CHARS],
            "status": status,
            "summary": incoming_summary or str(existing.get("summary") or "")[:MAX_SUBAGENT_SUMMARY_CHARS],
            "action": action,
            "call_id": str(raw_call_id)[:200] if raw_call_id is not None else existing.get("call_id"),
            "permission_mode": run.get("permission_mode"),
            "started_at_ms": int(existing.get("started_at_ms") or timestamp),
            "updated_at_ms": timestamp,
            "finished_at_ms": (
                int(existing.get("finished_at_ms") or timestamp) if status in SUBAGENT_TERMINAL_STATUSES else None
            ),
        }
        existing_steps = existing.get("steps")
        if isinstance(existing_steps, list) and existing_steps:
            entry["steps"] = copy.deepcopy(existing_steps)
        if existing.get("steps_truncated") is True:
            entry["steps_truncated"] = True
        if existing_index >= 0:
            subagents[existing_index] = entry
        else:
            subagents.append(entry)
        while len(subagents) > MAX_RUN_SUBAGENTS:
            subagents.pop(0)
            run["subagents_truncated"] = True
        while len(subagents) > 1 and self._subagent_json_bytes(subagents) > MAX_RUN_SUBAGENTS_JSON_BYTES:
            subagents.pop(0)
            run["subagents_truncated"] = True
        if self._subagent_json_bytes(subagents) > MAX_RUN_SUBAGENTS_JSON_BYTES:
            entry["task"] = _bounded_json_text(entry.get("task") or "", MAX_SUBAGENT_TASK_CHARS // 2, 512)
            entry["summary"] = _bounded_json_text(entry.get("summary") or "", MAX_SUBAGENT_SUMMARY_CHARS // 2, 512)
            entry["name"] = _bounded_json_text(entry.get("name") or "", MAX_SUBAGENT_NAME_CHARS // 2, 128)
            run["subagents_truncated"] = True
        return entry

    @staticmethod
    def _subagent_steps_json_bytes(subagents: list[dict[str, Any]]) -> int:
        total = 0
        for entry in subagents:
            steps = entry.get("steps") if isinstance(entry, dict) else None
            if steps is None:
                continue
            try:
                total += len(json.dumps(steps, ensure_ascii=False).encode("utf-8"))
            except (TypeError, ValueError):
                return MAX_RUN_SUBAGENT_STEPS_JSON_BYTES + 1
        return total

    @staticmethod
    def _trim_oldest_subagent_step(subagents: list[dict[str, Any]]) -> bool:
        for entry in subagents:
            if not isinstance(entry, dict):
                continue
            steps = entry.get("steps")
            if not isinstance(steps, list) or not steps:
                continue
            steps.pop(0)
            if not steps:
                entry.pop("steps", None)
            entry["steps_truncated"] = True
            return True
        return False

    def _append_subagent_step(self, run: dict[str, Any], item: dict[str, Any]) -> dict[str, Any] | None:
        raw_agent_id = item.get("agent_id")
        if not isinstance(raw_agent_id, str) or not raw_agent_id.strip():
            return None
        agent_id = raw_agent_id.strip()[:160]
        subagents = run.get("subagents")
        if not isinstance(subagents, list):
            return None
        index = next(
            (
                position
                for position, entry in enumerate(subagents)
                if isinstance(entry, dict) and entry.get("agent_id") == agent_id
            ),
            -1,
        )
        if index < 0:
            return None
        step_type = str(item.get("step_type") or "step").strip()[:40] or "step"
        raw_status = item.get("status")
        status = str(raw_status).strip()[:40] if isinstance(raw_status, str) and raw_status.strip() else None
        raw_text = item.get("text")
        text = (
            _bounded_text(raw_text, MAX_SUBAGENT_STEP_TEXT_CHARS)
            if isinstance(raw_text, str) and raw_text.strip()
            else None
        )
        tool_calls: list[dict[str, Any]] = []
        raw_calls = item.get("tool_calls")
        if isinstance(raw_calls, list):
            for call in raw_calls[:MAX_SUBAGENT_STEP_TOOL_CALLS]:
                if not isinstance(call, dict):
                    continue
                name = str(call.get("name") or "tool").strip()[:100] or "tool"
                raw_input = call.get("input")
                tool_calls.append(
                    {
                        "name": name,
                        "input": _bounded_text(
                            raw_input if isinstance(raw_input, str) else "", MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS
                        ),
                    }
                )
        if text is None and not tool_calls:
            return None
        entry = copy.deepcopy(subagents[index])
        existing_steps = entry.get("steps")
        steps = copy.deepcopy(existing_steps) if isinstance(existing_steps, list) else []
        next_index = 0
        if steps and isinstance(steps[-1], dict) and isinstance(steps[-1].get("index"), int):
            next_index = steps[-1]["index"] + 1
        step = {"index": next_index, "type": step_type, "status": status, "text": text, "tool_calls": tool_calls}
        if steps:
            last = steps[-1]
            if (
                isinstance(last, dict)
                and last.get("type") == step["type"]
                and last.get("status") == step["status"]
                and last.get("text") == step["text"]
                and last.get("tool_calls") == step["tool_calls"]
            ):
                return None
        steps.append(step)
        truncated = entry.get("steps_truncated") is True
        while len(steps) > MAX_SUBAGENT_STEPS:
            steps.pop(0)
            truncated = True
        entry["steps"] = steps
        if truncated:
            entry["steps_truncated"] = True
        entry["updated_at_ms"] = now_ms()
        subagents[index] = entry
        guard = 0
        while self._subagent_steps_json_bytes(subagents) > MAX_RUN_SUBAGENT_STEPS_JSON_BYTES and guard < 10_000:
            guard += 1
            if not self._trim_oldest_subagent_step(subagents):
                break
        while self._subagent_json_bytes(subagents) > MAX_RUN_SUBAGENTS_JSON_BYTES:
            if not self._trim_oldest_subagent_step(subagents):
                break
        return subagents[index]

    @staticmethod
    def _finalize_subagents(run: dict[str, Any], final_status: str) -> None:
        subagents = run.get("subagents")
        if not isinstance(subagents, list):
            return
        timestamp = now_ms()
        terminal_worker_status = (
            "stopped" if final_status == "stopped" else "failed" if final_status == "failed" else "interrupted"
        )
        for entry in subagents:
            if isinstance(entry, dict) and entry.get("status") in SUBAGENT_ACTIVE_STATUSES:
                entry["status"] = terminal_worker_status
                entry["finished_at_ms"] = timestamp
                entry["updated_at_ms"] = timestamp

    @staticmethod
    def _tail_within_bounds(text: str, max_chars: int, max_bytes: int, max_json_bytes: int | None = None) -> str:
        if len(text) > max_chars:
            text = text[-max_chars:]
        limit = max_bytes if max_json_bytes is None else min(max_bytes, max_json_bytes)
        if limit <= 0:
            return ""
        if len(text) > limit:
            text = text[-limit:]
        if not text:
            return text
        utf8_bytes = len(text.encode("utf-8"))
        json_bytes = _json_string_bytes(text)
        if utf8_bytes <= max_bytes and (max_json_bytes is None or json_bytes <= max_json_bytes):
            return text
        excess_bytes = utf8_bytes - max_bytes
        excess_json = 0 if max_json_bytes is None else json_bytes - max_json_bytes
        low = max((excess_bytes + 3) // 4, (excess_json + 5) // 6)
        high = min(len(text), max(excess_bytes, excess_json))
        while low < high:
            mid = (low + high) // 2
            candidate = text[mid:]
            candidate_utf8 = len(candidate.encode("utf-8"))
            candidate_json = _json_string_bytes(candidate)
            if candidate_utf8 <= max_bytes and (max_json_bytes is None or candidate_json <= max_json_bytes):
                high = mid
            else:
                low = mid + 1
        return text[low:]

    @staticmethod
    def _normalise_usage(usage: dict[str, Any], cost_usd: Any = None) -> dict[str, Any]:
        result: dict[str, Any] = {}
        input_tokens = usage.get("input_tokens", usage.get("input"))
        output_tokens = usage.get("output_tokens", usage.get("output"))
        total_tokens = usage.get("total_tokens")
        for key, value in (
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
            ("total_tokens", total_tokens),
        ):
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                result[key] = value
        if "total_tokens" not in result and "input_tokens" in result and "output_tokens" in result:
            result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
        if isinstance(cost_usd, (int, float)) and not isinstance(cost_usd, bool) and math.isfinite(float(cost_usd)):
            result["cost_usd"] = cost_usd
        return result

    async def _emit_parser_events(self, run: dict[str, Any], events: list[dict[str, Any]]) -> None:
        outgoing = self._apply_parser_events(run, events)
        if outgoing:
            self._checkpoint_run(str(run["run_id"]), outgoing)
        for event_type, payload in outgoing:
            with contextlib.suppress(Exception):
                await self.emit(event_type, payload)

    async def _handle_terminal_event(self, event: dict[str, Any]) -> None:
        kind = str(event.get("event") or "")
        payload = _mapping(event.get("payload"))
        terminal_id = payload.get("terminal_id")
        if not isinstance(terminal_id, str):
            return
        run_id = self.terminal_runs.get(terminal_id)
        if not run_id:
            return
        async with self._lock(run_id):
            run = self.runs.get(run_id)
            if run is None:
                return
            if kind == "terminal.output":
                text = payload.get("data")
                if not isinstance(text, str) or not text:
                    return
                raw = str(run.get("raw_output") or "") + text
                bounded = self._tail_within_bounds(raw, MAX_RUN_RAW_CHARS, MAX_RUN_RAW_BYTES, MAX_RUN_RAW_JSON_BYTES)
                if bounded != raw:
                    run["raw_truncated"] = True
                run["raw_output"] = bounded
                parser = self.parsers.get(run_id)
                if parser is None:
                    parser = HarnessStreamParser(str(run.get("harness_id") or ""))
                    self.parsers[run_id] = parser
                await self._emit_parser_events(run, parser.feed(text))
                return
            if kind == "terminal.timeout":
                run["timed_out"] = True
                run["updated_at_ms"] = now_ms()
                self._save_records([run_id])
                return
            if kind == "terminal.exited":
                parser = self.parsers.pop(run_id, None)
                if parser is not None:
                    await self._emit_parser_events(run, parser.flush())
                if run.get("status") in TERMINAL_STATUSES:
                    return
                terminal_status = str(payload.get("status") or "")
                if run.get("status") == "stopping" or terminal_status == "stopping":
                    self._save_records([run_id])
                    return
                exit_code = payload.get("exit_code")
                run["exit_code"] = exit_code if isinstance(exit_code, int) and not isinstance(exit_code, bool) else None
                if terminal_status == "failed" and not run.get("error"):
                    detail = payload.get("error")
                    run["error"] = str(detail)[:1000] if isinstance(detail, str) and detail else "terminal failed"
                run["receipt"] = self._terminal_receipt(run, terminal_status=terminal_status)
                failed = (
                    bool(run.get("error"))
                    or (run.get("exit_code") not in (None, 0))
                    or terminal_status in ("failed", "orphaned")
                )
                await self._finalize(run, "failed" if failed else "completed")
                return
            if kind == "terminal.stopped":
                parser = self.parsers.pop(run_id, None)
                if parser is not None:
                    await self._emit_parser_events(run, parser.flush())
                if run.get("status") in TERMINAL_STATUSES:
                    return
                exit_code = payload.get("exit_code")
                if isinstance(exit_code, int) and not isinstance(exit_code, bool):
                    run["exit_code"] = exit_code
                await self._finalize(run, "stopped", receipt=self._stop_receipt(run, payload))

    def _terminal_receipt(self, run: dict[str, Any], *, terminal_status: str) -> dict[str, Any]:
        terminal_id = run.get("terminal_id")
        terminal = self.terminals.terminals.get(terminal_id) if isinstance(terminal_id, str) else None
        if terminal is None:
            return {"terminal_status": terminal_status}
        return {
            "terminal_id": terminal.terminal_id,
            "pid": terminal.process.pid,
            "pgid": terminal.pgid,
            "exit_code": terminal.exit_code,
            "status": terminal.status,
            "process_group_alive": process_group_alive(terminal.pgid),
            "leader_alive": process_alive(terminal.process.pid),
            "escaped_processes_alive": terminal.escaped_processes_alive,
            "peak_rss_bytes": terminal.peak_rss_bytes,
            "output_bytes": terminal.output_bytes,
            "output_truncated": terminal.output_truncated,
        }

    @staticmethod
    def _stop_receipt(run: dict[str, Any], stop_result: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "terminal_id",
            "pid",
            "pgid",
            "exit_code",
            "status",
            "process_group_alive",
            "leader_alive",
            "escaped_processes_alive",
            "peak_rss_bytes",
            "output_bytes",
            "output_truncated",
            "ownership",
            "stop_duration_ms",
            "reap_duration_ms",
        )
        return {key: stop_result.get(key) for key in keys if key in stop_result}

    async def _restore_thread_status(self, run: dict[str, Any], status: str) -> bool:
        thread_id = run.get("thread_id")
        if not isinstance(thread_id, str):
            return True
        thread = self.thread_store.threads.get(thread_id)
        if thread is None or thread.get("status") != "working":
            return True
        try:
            await self.thread_store.update(thread_id, {"status": status})
            return True
        except Exception:
            # Journal quota exhaustion must not leave the in-memory thread stuck in
            # working after its run has finalized. The run record keeps a durable
            # thread_restore_pending obligation so the restore retries on restart.
            if thread.get("status") == "working":
                thread["status"] = status
                thread["updated_at_ms"] = now_ms()
            return False

    async def _append_assistant_message(self, run: dict[str, Any], final_status: str) -> bool:
        thread_id = run.get("thread_id")
        if not isinstance(thread_id, str) or run.get("assistant_message_id"):
            return True
        text = str(run.get("assistant_text") or "")
        if not text.strip():
            return True
        metadata: dict[str, Any] = {
            "run_id": run["run_id"],
            "harness_id": run.get("harness_id"),
            "model_id": run.get("model_id"),
            "effort_id": run.get("effort_id"),
            "status": final_status,
        }
        if final_status == "stopped":
            metadata["partial"] = True
        try:
            message = await self.thread_store.append_message(
                thread_id,
                {"role": "assistant", "kind": "chat", "content": text, "metadata": metadata},
            )
        except Exception as error:
            run["error"] = f"assistant message append failed: {error}"[:1000]
            return False
        run["assistant_message_id"] = message.get("message_id")
        return True

    async def _finalize(
        self, run: dict[str, Any], status: str, *, receipt: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if run.get("status") in TERMINAL_STATUSES:
            return copy.deepcopy(run)
        final_status = status
        run["finished_at_ms"] = now_ms()
        if receipt is not None:
            run["receipt"] = receipt
        self._enforce_run_budget(run)
        text = str(run.get("assistant_text") or "")
        run["assistant_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None
        appended = await self._append_assistant_message(run, final_status)
        if not appended and final_status == "completed":
            final_status = "failed"
        self._finalize_subagents(run, final_status)
        durable = await self._restore_thread_status(run, "settled" if final_status == "stopped" else "active")
        if durable:
            run.pop("thread_restore_pending", None)
        else:
            run["thread_restore_pending"] = True
        run["status"] = final_status
        run["updated_at_ms"] = run["finished_at_ms"]
        self._save_records([str(run["run_id"])])
        if final_status == "completed":
            event_type = "run.completed"
        elif final_status == "stopped":
            event_type = "run.stopped"
        else:
            event_type = "run.failed"
        with contextlib.suppress(Exception):
            await self.emit(event_type, self._event_payload(run))
        return copy.deepcopy(run)

    def get(self, run_id: str) -> dict[str, Any]:
        run = self.runs.get(run_id)
        if run is None:
            raise ValueError("unknown run")
        self._enforce_run_budget(run)
        return copy.deepcopy(run)

    def list(self, *, thread_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        runs = list(self.runs.values())
        if thread_id is not None:
            runs = [run for run in runs if run.get("thread_id") == thread_id]
        runs.sort(key=lambda item: int(item.get("created_at_ms", 0)), reverse=True)
        limit = min(max(int(limit), 1), 500)
        return copy.deepcopy(runs[:limit])

    @staticmethod
    def summary(run: dict[str, Any]) -> dict[str, Any]:
        omitted = {"assistant_text", "raw_output", "tools", "subagents", "provenance"}
        return copy.deepcopy({key: value for key, value in run.items() if key not in omitted})

    def list_summaries(self, *, thread_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        return [self.summary(run) for run in self.list(thread_id=thread_id, limit=limit)]

    async def stop(self, run_id: str) -> dict[str, Any]:
        async with self._lock(run_id):
            run = self.runs.get(run_id)
            if run is None:
                raise ValueError("unknown run")
            if run.get("status") in TERMINAL_STATUSES:
                self._enforce_run_budget(run)
                return copy.deepcopy(run)
            run["status"] = "stopping"
            run["updated_at_ms"] = now_ms()
            terminal_id = run.get("terminal_id")
            self._save_records([run_id])
        stop_result: dict[str, Any] = {}
        if isinstance(terminal_id, str) and terminal_id:
            stop_result = await self.terminals.stop(terminal_id)
        async with self._lock(run_id):
            current = self.runs.get(run_id)
            if current is None:
                raise ValueError("unknown run")
            if current.get("status") in TERMINAL_STATUSES:
                self._enforce_run_budget(current)
                return copy.deepcopy(current)
            if stop_result:
                current["receipt"] = self._stop_receipt(current, stop_result)
                current["exit_code"] = stop_result.get("exit_code")
            else:
                current["receipt"] = {
                    "terminal_status": "not_started",
                    "status": "stopped",
                    "process_group_alive": False,
                    "leader_alive": False,
                    "escaped_processes_alive": False,
                    "output_bytes": 0,
                    "output_truncated": False,
                    "reason": "stopped_before_attach",
                }
            return await self._finalize(current, "stopped")
