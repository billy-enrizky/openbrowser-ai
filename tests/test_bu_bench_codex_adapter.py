from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "examples" / "benchmarks" / "bu_bench_v2" / "run_codex_eval.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("codex_bench_runner", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixture_cannot_use_official_judge():
    runner = _load_runner()
    with pytest.raises(SystemExit):
        runner.parse_args(
            [
                "--transport",
                "mcp",
                "--fixture-task",
                "/tmp/task.json",
                "--judge",
                "official",
            ]
        )


def test_select_tasks_preserves_order_and_limit():
    runner = _load_runner()
    tasks = [{"task_id": "a"}, {"task_id": "b"}, {"task_id": "c"}]
    args = runner.parse_args(["--transport", "mcp", "--task-ids", "c", "a", "--tasks", "1"])
    assert runner._select_tasks(tasks, args) == [{"task_id": "c"}]


def test_parse_events_collects_mcp_shell_and_final_message():
    runner = _load_runner()
    events = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "t1"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "mcp_tool_call",
                        "server": "openbrowser",
                        "tool": "execute_code",
                        "arguments": {"code": "print(1)"},
                        "result": {"content": [{"type": "text", "text": "1"}]},
                    },
                }
            ),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "command_execution", "command": "openbrowser-ai -c -", "exit_code": 0},
                }
            ),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "done"}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3}}),
        ]
    )
    parsed = runner._parse_events(events)
    assert parsed["thread_id"] == "t1"
    assert parsed["final_message"] == "done"
    assert parsed["usage"] == {"input_tokens": 3}
    assert len(parsed["steps"]) == 2
    assert "openbrowser.execute_code" in parsed["steps"][0]
    assert "openbrowser-ai -c -" in parsed["steps"][1]


def test_cli_prompt_uses_stdin_code_mode_and_api_contract(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "cli"])
    prompt = runner._prompt({"confirmed_task": "Do the task."}, args, tmp_path)
    assert "openbrowser-ai -c -" in prompt
    assert "await browser.take_screenshot" in prompt
    assert "Do not read `task.json`" in prompt
    assert "Do not run discovery commands" in prompt


def test_mcp_prompt_requires_context_creation_or_direct_execute(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp"])
    prompt = runner._prompt({"confirmed_task": "Do the task."}, args, tmp_path)
    assert "create_context" in prompt
    assert "execute_code" in prompt
    assert "Do not use shell commands to control a browser" in prompt


def test_codex_home_writes_mcp_environment(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp"])
    home = runner._codex_home(tmp_path, args)
    config = (home / "config.toml").read_text()
    assert "[mcp_servers.openbrowser]" in config
    assert "OPENBROWSER_MCP_WORKSPACE_DIR" in config
    assert "OPENBROWSER_MCP_CODEX_COMPAT" in config


def test_summary_marks_unjudged_runs_unscored():
    runner = _load_runner()
    summary = runner._summary(
        [
            {"task_id": "a", "status": "unjudged", "duration": 10.0, "steps": 2, "score": None},
            {"task_id": "b", "status": "unjudged", "duration": 20.0, "steps": 3, "score": None},
        ]
    )
    assert summary["tasks_scored"] == 0
    assert summary["mean_score"] is None
    assert summary["unjudged"] is True
    assert summary["total_duration"] == 30.0


def test_rescore_requires_a_judge():
    runner = _load_runner()
    with pytest.raises(SystemExit):
        runner.parse_args(["--transport", "mcp", "--rescore-dir", "/tmp/run", "--judge", "none"])


def test_rescore_accepts_codex_judge():
    runner = _load_runner()
    args = runner.parse_args(
        ["--transport", "mcp", "--rescore-dir", "/tmp/run", "--judge", "codex"]
    )
    assert args.judge == "codex"


def test_image_parts_detects_png_and_jpeg():
    pytest.importorskip("browser_use")
    runner = _load_runner()
    parts = runner._image_parts({"screenshots_b64": ["iVBORw0KGgo=", "/9j/4AAQ"]})
    assert len(parts) == 2
    assert parts[0].image_url.media_type == "image/png"
    assert parts[1].image_url.media_type == "image/jpeg"


def test_summary_tolerates_missing_raw_score():
    runner = _load_runner()
    summary = runner._summary(
        [{"task_id": "a", "status": "judged_nonofficial", "score": 1.0, "duration": 1.0, "steps": 1}]
    )
    assert summary["mean_score"] == 1.0
    assert summary["mean_raw_score"] == 1.0


def test_judge_reason_normalization_preserves_status():
    runner = _load_runner()
    payload = {
        "findings": [
            {"item": "A", "status": "met", "not_assessable_reason": "missing_evidence"},
            {"item": "B", "status": "not_assessable", "not_assessable_reason": None},
            {"item": "C", "status": "violated", "not_assessable_reason": None},
        ]
    }
    assert runner._normalize_judgement_reasons(payload) == 2
    assert payload["findings"][0]["not_assessable_reason"] is None
    assert payload["findings"][1]["not_assessable_reason"] == "missing_evidence"
    assert payload["findings"][2]["not_assessable_reason"] is None
