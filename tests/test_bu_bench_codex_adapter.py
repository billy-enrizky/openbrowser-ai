from __future__ import annotations

import asyncio
import importlib.util
import json
import time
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


def test_cli_stepwise_prompt_uses_stdin_code_mode_and_api_contract(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "cli", "--prompt-style", "stepwise"])
    prompt = runner._prompt({"confirmed_task": "Do the task."}, args, tmp_path)
    assert "openbrowser-ai -c -" in prompt
    assert "await browser.take_screenshot" in prompt
    assert "Do not read `task.json`" in prompt
    assert "Do not run discovery commands" in prompt


def test_mcp_stepwise_prompt_requires_context_creation_or_direct_execute(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp", "--prompt-style", "stepwise"])
    prompt = runner._prompt({"confirmed_task": "Do the task."}, args, tmp_path)
    assert "create_context" in prompt
    assert "execute_code" in prompt
    assert "Do not use shell commands to control a browser" in prompt


def test_oneshot_is_the_default_prompt_style():
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp"])
    assert args.prompt_style == "oneshot"


def test_mcp_oneshot_prompt_demands_a_single_execute_code_call(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp"])
    prompt = runner._prompt({"confirmed_task": "Do the task."}, args, tmp_path)
    assert "Your only browser tool is `execute_code`" in prompt
    assert "ONE `execute_code` call" in prompt
    assert "at most one more `execute_code`" in prompt
    assert "do not call them for this task" in prompt
    assert "Do not hardcode selectors you have never seen" in prompt
    assert "await browser.take_screenshot" in prompt
    assert "Do not read `task.json`" in prompt
    assert "create_context" not in prompt


def test_cli_oneshot_prompt_keeps_stdin_code_mode(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "cli"])
    prompt = runner._prompt({"confirmed_task": "Do the task."}, args, tmp_path)
    assert "openbrowser-ai -c -" in prompt
    assert "Run the whole task as one" in prompt
    assert "ONE `execute_code` call" in prompt
    assert "Do not use the `-p` prompt mode" in prompt


def test_codex_home_writes_mcp_environment(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp"])
    home = runner._codex_home(tmp_path, args)
    config = (home / "config.toml").read_text()
    assert "[mcp_servers.openbrowser]" in config
    assert "OPENBROWSER_MCP_WORKSPACE_DIR" in config
    assert "OPENBROWSER_MCP_CODEX_COMPAT" in config


def test_agent_processes_overlap_when_concurrency_is_two(tmp_path, monkeypatch):
    runner = _load_runner()
    seen: list[Path] = []

    def fake_run_process(command, *, env, cwd, prompt, timeout, metrics_out=None):
        seen.append(cwd)
        time.sleep(0.4)
        return 0, "", "", False, {"first_event_seconds": 0.0}

    monkeypatch.setattr(runner, "_run_process", fake_run_process)
    monkeypatch.setattr(runner, "_prompt", lambda task, args, task_dir: "prompt")
    monkeypatch.setattr(runner, "_codex_home", lambda task_dir, args, **kwargs: tmp_path)
    monkeypatch.setattr(runner, "_cleanup", lambda task_dir, args, env: [])
    monkeypatch.setattr(runner, "_collect_images", lambda task_dir, notes: [])
    monkeypatch.setattr(runner, "_collect_outputs", lambda workspace, notes: "")
    monkeypatch.setattr(
        runner,
        "_parse_events",
        lambda stdout: {"steps": ["step"], "thread_id": "t", "usage": {}, "final_message": "done"},
    )
    args = runner.parse_args(["--transport", "mcp", "--concurrency", "2", "--output-dir", str(tmp_path / "out")])

    async def run_two() -> float:
        sem = asyncio.Semaphore(2)
        started = time.perf_counter()
        await asyncio.gather(
            *[runner._run_one({"task_id": f"task-{i}", "confirmed_task": "x"}, args, None, None, sem) for i in range(2)]
        )
        return time.perf_counter() - started

    elapsed = asyncio.run(run_two())
    assert len(seen) == 2
    assert elapsed < 0.72, f"concurrency two serialized: {elapsed:.2f}s for two 0.4s tasks"


def test_tool_exec_timeout_stays_inside_the_task_budget():
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp", "--task-timeout", "60", "--exec-timeout-reserve", "18"])
    assert runner._tool_exec_timeout(args) == 42.0
    tiny = runner.parse_args(["--transport", "mcp", "--task-timeout", "20", "--exec-timeout-reserve", "18"])
    assert runner._tool_exec_timeout(tiny) == 5.0


def test_codex_home_bounds_the_tool_deadline(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp", "--task-timeout", "60"])
    home = runner._codex_home(tmp_path, args)
    config = (home / "config.toml").read_text()
    assert 'OPENBROWSER_MCP_EXEC_TIMEOUT = "42"' in config
    assert 'OPENBROWSER_EXEC_TIMEOUT = "42"' in config


def test_oneshot_prompt_states_the_tool_deadline(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp", "--task-timeout", "60"])
    prompt = runner._prompt({"confirmed_task": "Do the task."}, args, tmp_path)
    assert "cut off near 42 seconds" in prompt
    assert "Checkpoint partial deliverables" in prompt


def test_model_provenance_keeps_the_id_out_of_artifacts():
    runner = _load_runner()
    prov = runner._model_provenance("provider/vendor/Model-X")
    assert prov["model"] == "Model-X"
    assert len(prov["model_sha256"]) == 16
    assert "provider" not in prov["model"]
    assert "vendor" not in json.dumps(prov)


def test_main_requires_a_model_id(monkeypatch):
    runner = _load_runner()
    monkeypatch.delenv("OPENBROWSER_CODEX_MODEL", raising=False)
    monkeypatch.setenv("CODEX_ICA_API_KEY", "x")
    with pytest.raises(SystemExit) as excinfo:
        asyncio.run(runner.main(["--transport", "mcp", "--task-timeout", "1"]))
    assert "OPENBROWSER_CODEX_MODEL" in str(excinfo.value)


def test_generated_config_does_not_embed_the_model_id(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp", "--model", "provider/vendor/Model-X"])
    home = runner._codex_home(tmp_path, args)
    config = (home / "config.toml").read_text()
    assert "provider/vendor" not in config
    assert "Model-X" not in config


def test_codex_home_sets_an_absolute_task_deadline(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp", "--task-timeout", "60"])
    home = runner._codex_home(tmp_path, args, deadline_epoch=1_800_000_000.0)
    config = (home / "config.toml").read_text()
    assert 'OPENBROWSER_MCP_DEADLINE_EPOCH = "1800000000.000"' in config
    assert 'OPENBROWSER_DEADLINE_EPOCH = "1800000000.000"' in config


def test_judge_defaults_to_a_separate_model():
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp"])
    assert args.judge_model == runner.DEFAULT_JUDGE_MODEL
    assert args.judge_model != args.model


def test_judge_model_unavailable_detection():
    runner = _load_runner()
    assert runner._judge_model_unavailable("403 Forbidden: The requested model 'x' is not available for this API key")
    assert runner._judge_model_unavailable("the model name is invalid")
    assert not runner._judge_model_unavailable("Execution timed out after 60s")
    assert not runner._judge_model_unavailable("")


def test_verifier_pass_is_off_by_default():
    runner = _load_runner()
    assert runner.parse_args(["--transport", "mcp"]).verifier_pass is False


def test_verifier_prompt_is_repair_only(tmp_path):
    runner = _load_runner()
    args = runner.parse_args(["--transport", "mcp"])
    prompt = runner._verifier_prompt({"confirmed_task": "Do the task."}, args, tmp_path)
    assert "Fix only" in prompt
    assert "Do not add a claim unless you load its source" in prompt
    assert "Do not rewrite content that already satisfies its requirement" in prompt
    assert "coverage_log.json" in prompt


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
    args = runner.parse_args(["--transport", "mcp", "--rescore-dir", "/tmp/run", "--judge", "codex"])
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


def test_requirements_prompt_requires_inline_result():
    runner = _load_runner()
    prompt = runner.REQUIREMENTS_RULES
    assert "final answer must contain the requested result itself" in prompt
    assert "Paste the complete list" in prompt
    assert "state the exact file path for the" in prompt


def test_requirements_prompt_requires_one_count_per_moment():
    runner = _load_runner()
    prompt = runner.REQUIREMENTS_RULES
    assert "Counts are observations with a moment" in prompt
    assert "Never put different first-paint counts in two files" in prompt


def test_requirements_prompt_treats_robot_check_as_blocked_content():
    runner = _load_runner()
    prompt = runner.REQUIREMENTS_RULES
    assert "robot check, CAPTCHA, or human-verification interstitial is blocked content" in prompt
    assert "never claim that every page loaded" in prompt


def test_requirements_prompt_respects_named_boundary():
    runner = _load_runner()
    prompt = runner.REQUIREMENTS_RULES
    assert "Respect the exact boundary the task names" in prompt
    assert "clearly synthetic test values" in prompt
    assert "Stop at" in prompt


def test_requirements_prompt_requires_named_fields():
    runner = _load_runner()
    prompt = runner.REQUIREMENTS_RULES
    assert "Every requested field carries its own answer" in prompt
    assert "Never mark a field `undisclosed`" in prompt


def test_requirements_prompt_treats_verification_checkbox_as_robot_check():
    runner = _load_runner()
    prompt = runner.REQUIREMENTS_RULES
    assert 'Check the box to continue' in prompt
    assert "even when the page presents it as" in prompt


def test_requirements_prompt_requires_one_clock():
    runner = _load_runner()
    prompt = runner.REQUIREMENTS_RULES
    assert "Use one clock" in prompt
    assert "Never report a finish time later than the last recorded action" in prompt
