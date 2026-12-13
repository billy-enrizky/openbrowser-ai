"""Behavior checks for the Codex session failure miner."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from scripts import mine_sessions


def _record(kind: str, payload: dict, timestamp: str) -> dict:
    return {"timestamp": timestamp, "type": "response_item", "payload": {"type": kind, **payload}}


def test_scan_filters_by_record_timestamp_not_file_mtime(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    records = [
        _record(
            "function_call",
            {"call_id": "old", "name": "exec_command", "arguments": json.dumps({"cmd": "openbrowser-ai --version"})},
            "2026-12-13T00:00:00.000Z",
        ),
        _record(
            "function_call_output",
            {"call_id": "old", "output": "Process exited with code 1\nError: old failure"},
            "2026-12-13T00:00:00.000Z",
        ),
        _record(
            "function_call",
            {"call_id": "new", "name": "exec_command", "arguments": json.dumps({"cmd": "openbrowser-ai --version"})},
            "2026-12-13T01:00:00.000Z",
        ),
        _record(
            "function_call_output",
            {"call_id": "new", "output": "Process exited with code 1\nError: new failure"},
            "2026-12-13T01:00:00.000Z",
        ),
    ]
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    cutoff = datetime(2026, 12, 13, 0, 30, tzinfo=UTC).timestamp()
    findings = mine_sessions.scan(path, cutoff)
    assert len(findings) == 1
    assert findings[0]["signature"] == "Error: new failure"
    assert findings[0]["timestamp"] == "2026-12-13T01:00:00.000Z"


def test_redact_normalizes_paths_ports_and_ids() -> None:
    text = "openbrowser-ai failed at /Users/billy/x.py pid=1234 127.0.0.1:8765 id 01234567-89ab-cdef-0123-456789abcdef"
    redacted = mine_sessions.redact(text)
    assert "/Users/<user>" in redacted
    assert "pid=<pid>" in redacted
    assert ":<port>" in redacted
    assert "<uuid>" in redacted
