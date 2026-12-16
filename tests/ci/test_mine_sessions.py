"""Contracts for the session error-signature miner.

The miner decides which failures are product failures. A misattribution bug
counted every command as a product call because the repository path contains
the product name, so these tests pin the attribution rules.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ci.mine_sessions import (
    attribute_surface,
    cluster,
    extract_signature,
    main,
    normalize,
)


def write_session(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def call(call_id: str, name: str, arguments: str) -> dict:
    return {
        "timestamp": "2026-12-16T12:00:00Z",
        "type": "response_item",
        "payload": {"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments},
    }


def output(call_id: str, text: str) -> dict:
    return {
        "timestamp": "2026-12-16T12:00:01Z",
        "type": "response_item",
        "payload": {"type": "function_call_output", "call_id": call_id, "output": text},
    }


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("openbrowser-ai scrape https://example.com", "cli"),
        ("openbrowser-ai -c 'print(1)'", "cli"),
        ("scrape_web(url='https://example.com')", "mcp"),
        ("send_keys(selector='#q', text='hi')", "mcp"),
        ("pytest tests/ -q", "tests"),
        ("npm run build", "js"),
        ("git status --porcelain", "git"),
        ("python -m build", "python"),
        ("ls -la", "other"),
    ],
)
def test_surface_attribution(arguments: str, expected: str) -> None:
    assert attribute_surface(arguments) == expected


def test_repository_path_does_not_make_a_test_command_a_product_call() -> None:
    """Regression: a path containing the product name must not win attribution."""
    arguments = "cd /Users/billy/Documents/openbrowser-production && uv run pytest tests/ci -q"
    assert attribute_surface(arguments) == "tests"


def test_repository_path_does_not_make_a_python_command_a_product_call() -> None:
    arguments = "cd /Users/billy/Documents/openbrowser-production && python scripts/ci/mine_sessions.py"
    assert attribute_surface(arguments) == "python"


def test_extract_signature_prefers_the_exception_line() -> None:
    text = 'Traceback (most recent call last):\n  File "x.py", line 1\nValueError: bad input\nlater noise'
    assert extract_signature(text) == "ValueError: bad input"


def test_extract_signature_falls_back_to_the_last_line() -> None:
    assert extract_signature("line one\nlast line\n") == "unclassified: last line"


def test_normalize_removes_identifiers_and_secrets() -> None:
    text = (
        "failed for 8f3c1f0e-1111-2222-3333-444455556666 at /Users/billy/work/report.txt:8080 "
        "request 12345678901234567890 code 9876543 owner billy@example.com Authorization: Bearer abcdefghijklmnop"
    )
    cleaned = normalize(text)
    for leaked in (
        "8f3c1f0e",
        "/Users/billy",
        "12345678901234567890",
        "9876543",
        "billy@example.com",
        "abcdefghijklmnop",
    ):
        assert leaked not in cleaned
    assert "<uuid>" in cleaned and "<path>" in cleaned and "<secret>" in cleaned and "<email>" in cleaned


def test_cluster_counts_identical_signatures_and_keeps_evidence(tmp_path: Path) -> None:
    session = write_session(
        tmp_path / "rollout-2026-12-16T12-00-00-aaaa.jsonl",
        [
            call("1", "exec_command", "openbrowser-ai scrape https://example.com"),
            output("1", "RuntimeError: boom"),
            call("2", "exec_command", "openbrowser-ai scrape https://example.org"),
            output("2", "RuntimeError: boom"),
            call("3", "exec_command", "pytest tests/"),
            output("3", "AssertionError: nope"),
        ],
    )
    report = cluster([session])
    assert report["files"] == 1
    assert report["error_outputs"] == 3
    assert report["by_surface"] == {"cli": 2, "tests": 1}
    top = report["signatures"][0]
    assert (top["surface"], top["signature"], top["count"]) == ("cli", "RuntimeError: boom", 2)
    assert len(top["examples"]) == 2


def test_cluster_product_only_filters_non_product_surfaces(tmp_path: Path) -> None:
    session = write_session(
        tmp_path / "rollout-2026-12-16T12-00-00-bbbb.jsonl",
        [
            call("1", "exec_command", "pytest tests/"),
            output("1", "AssertionError: nope"),
            call("2", "exec_command", "openbrowser-ai scrape https://example.com"),
            output("2", "RuntimeError: boom"),
        ],
    )
    report = cluster([session], product_only=True)
    assert [row["surface"] for row in report["signatures"]] == ["cli"]


def test_non_error_outputs_are_ignored(tmp_path: Path) -> None:
    session = write_session(
        tmp_path / "rollout-2026-12-16T12-00-00-cccc.jsonl",
        [
            call("1", "exec_command", "openbrowser-ai --version"),
            output("1", "0.1.199"),
        ],
    )
    assert cluster([session])["error_outputs"] == 0


def test_main_rejects_a_missing_directory(tmp_path: Path) -> None:
    assert main(["--sessions-dir", str(tmp_path / "absent")]) == 2


def test_main_rejects_a_missing_file(tmp_path: Path) -> None:
    assert main([str(tmp_path / "absent.jsonl")]) == 2


def test_main_writes_a_report(tmp_path: Path) -> None:
    session = write_session(
        tmp_path / "rollout-2026-12-16T12-00-00-dddd.jsonl",
        [
            call("1", "exec_command", "openbrowser-ai scrape https://example.com"),
            output("1", "RuntimeError: boom"),
        ],
    )
    destination = tmp_path / "report.json"
    assert main([str(session), "--output", str(destination)]) == 0
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["files"] == 1
    assert payload["signatures"][0]["signature"] == "RuntimeError: boom"
