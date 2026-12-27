import json
from pathlib import Path

import pytest

from openbrowser.broker.agent_runs import HarnessStreamParser
from openbrowser.broker.harnesses import MAX_RUN_PROMPT_BYTES, HarnessRegistry
from openbrowser.broker.response_contract import (
    RESPONSE_FORMAT_CONTRACT,
    RESPONSE_FORMAT_CONTRACT_MARKER,
    RESPONSE_FORMAT_CONTRACT_SEPARATOR,
)
from openbrowser.broker.store import write_versioned


def fake_binaries(tmp_path: Path) -> dict[str, str]:
    binaries = tmp_path / "bin"
    binaries.mkdir()
    result = {}
    specs = (
        ("codex", "codex"),
        ("claude-code", "claude"),
        ("opencode", "opencode"),
        ("cursor", "cursor-agent"),
    )
    for harness_id, name in specs:
        path = binaries / name
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
        result[harness_id] = str(path)
    return result


def test_capability_discovery_switches_models_and_never_leaks_config_secrets(tmp_path):
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    codex_config = home / ".codex" / "config.toml"
    codex_config.write_text('model = "gpt-6.1-sol"\napi_key = "sk-config-secret-should-not-leak"\n')
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "settings.json").write_text(
        json.dumps({"model": "opus", "env": {"ANTHROPIC_API_KEY": "sk-ant-config-secret-should-not-leak"}})
    )
    (home / ".config" / "opencode").mkdir(parents=True)
    (home / ".config" / "opencode" / "opencode.json").write_text(
        json.dumps(
            {
                "model": "openrouter/anthropic/claude-sonnet-4",
                "provider": {
                    "openrouter": {
                        "apiKey": "sk-opencode-secret-should-not-leak",
                        "models": {"meta/llama": {}},
                    }
                },
            }
        )
    )
    (home / ".cursor").mkdir(parents=True)
    (home / ".cursor" / "cli-config.json").write_text(json.dumps({"model": "gpt-5.3-codex"}))

    registry = HarnessRegistry(home=home, discover_local=True, executables=fake_binaries(tmp_path))
    capabilities = registry.capabilities()
    harnesses = capabilities["harnesses"]
    ids = [item["id"] for item in harnesses]
    assert ids[:4] == ["codex", "claude-code", "opencode", "cursor"]
    assert ids[-2:] == ["openbrowser-code", "local-terminal"]

    codex = next(item for item in harnesses if item["id"] == "codex")
    claude = next(item for item in harnesses if item["id"] == "claude-code")
    opencode = next(item for item in harnesses if item["id"] == "opencode")
    cursor = next(item for item in harnesses if item["id"] == "cursor")

    assert "gpt-6.1-sol" in {model["id"] for model in codex["models"]}
    assert "gpt-5.6-sol" in {model["id"] for model in codex["models"]}
    assert "opus" in {model["id"] for model in claude["models"]}
    opencode_models = {model["id"] for model in opencode["models"]}
    assert "default" in opencode_models
    assert "openrouter/anthropic/claude-sonnet-4" in opencode_models
    assert "openrouter/meta/llama" in opencode_models
    cursor_models = {model["id"] for model in cursor["models"]}
    assert {"auto", "gpt-5.3-codex", "claude-opus-4-8"} <= cursor_models

    for provider_id in ("codex", "claude-code", "opencode", "cursor"):
        provider = capabilities["providers"][provider_id]
        assert provider["auth"]["native"]["supported"] is True
        assert provider["auth"]["oauth"]["supported"] is False
        assert provider["auth"]["api_key"]["supported"] is False

    encoded = json.dumps(capabilities)
    assert "should-not-leak" not in encoded

    with pytest.raises(ValueError, match="model is not in the harness capability descriptor"):
        registry.resolve("codex", "opus", "high", "supervised")
    with pytest.raises(ValueError, match="effort is not in the model capability descriptor"):
        registry.resolve("codex", "gpt-5.6-luna", "persistent", "supervised")
    with pytest.raises(ValueError, match="permission mode is not in the harness capability descriptor"):
        registry.resolve("opencode", "default", "default", "auto-accept-edits")


def test_unverified_local_adapters_stay_experimental_until_authenticated(tmp_path):
    home = tmp_path / "home"
    registry = HarnessRegistry(home=home, discover_local=True, executables=fake_binaries(tmp_path))
    harnesses = {item["id"]: item for item in registry.capabilities()["harnesses"]}
    codex = harnesses["codex"]
    assert codex["experimental"] is False
    assert codex["verification"]["adapter"] == "fixture-run-verified"
    for harness_id in ("claude-code", "opencode", "cursor"):
        descriptor = harnesses[harness_id]
        assert descriptor["experimental"] is True, harness_id
        assert descriptor["verification"] == {
            "adapter": "cli-help-and-parser-verified",
            "authenticated_run_verified": False,
        }, harness_id


def test_run_argv_mapping_is_shell_free_and_harness_specific(tmp_path):
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "settings.json").write_text(json.dumps({"model": "opus"}))
    registry = HarnessRegistry(home=home, discover_local=True, executables=fake_binaries(tmp_path))
    prompt = "hello; touch nope && $(printf bad)"

    codex = registry.build_run_argv("codex", "gpt-5.6-luna", "max", "full-access", prompt)
    assert codex["argv"][1:3] == ["exec", "--json"]
    assert "--ephemeral" in codex["argv"]
    assert "--skip-git-repo-check" in codex["argv"]
    assert "--no-subagents" not in codex["argv"]
    assert codex["argv"][codex["argv"].index("-m") + 1] == "gpt-5.6-luna"
    assert codex["argv"][codex["argv"].index("-c") + 1] == "model_reasoning_effort=max"
    assert "--dangerously-bypass-approvals-and-sandbox" in codex["argv"]
    assert codex["argv"][-2:] == ["--", prompt + RESPONSE_FORMAT_CONTRACT_SEPARATOR + RESPONSE_FORMAT_CONTRACT]
    assert codex["display_argv"][-1] == "<prompt>"
    assert prompt not in json.dumps(codex["display_argv"])
    assert RESPONSE_FORMAT_CONTRACT_MARKER not in json.dumps(codex["display_argv"])

    supervised_codex = registry.build_run_argv("codex", "gpt-5.6-luna", "max", "supervised", prompt)
    assert "--no-subagents" in supervised_codex["argv"]
    assert "--ephemeral" in supervised_codex["argv"]
    assert "--skip-git-repo-check" in supervised_codex["argv"]

    claude = registry.build_run_argv("claude-code", "opus", "xhigh", "auto-accept-edits", prompt)
    assert "-p" in claude["argv"]
    assert "--no-session-persistence" in claude["argv"]
    assert claude["argv"][claude["argv"].index("--model") + 1] == "opus"
    assert claude["argv"][claude["argv"].index("--effort") + 1] == "xhigh"
    assert claude["argv"][claude["argv"].index("--permission-mode") + 1] == "acceptEdits"
    assert claude["argv"][claude["argv"].index("--permission-prompts") + 1] == "none"
    assert claude["argv"][-2:] == ["--", prompt + RESPONSE_FORMAT_CONTRACT_SEPARATOR + RESPONSE_FORMAT_CONTRACT]

    opencode = registry.build_run_argv("opencode", "default", "default", "full-access", prompt)
    assert opencode["argv"][1:4] == ["run", "--format", "json"]
    assert "-m" not in opencode["argv"]
    assert "--variant" not in opencode["argv"]
    assert "--auto" in opencode["argv"]
    assert opencode["argv"][-2:] == ["--", prompt + RESPONSE_FORMAT_CONTRACT_SEPARATOR + RESPONSE_FORMAT_CONTRACT]

    cursor = registry.build_run_argv("cursor", "claude-opus-4-8", "high", "auto", prompt)
    assert cursor["argv"][cursor["argv"].index("--model") + 1] == "claude-opus-4-8-thinking-high"
    assert "--auto-review" in cursor["argv"]
    assert "--stream-partial-output" in cursor["argv"]
    assert cursor["argv"][-2:] == ["--", prompt + RESPONSE_FORMAT_CONTRACT_SEPARATOR + RESPONSE_FORMAT_CONTRACT]

    for built in (codex, supervised_codex, claude, opencode, cursor):
        assert built["argv"][-1].count(RESPONSE_FORMAT_CONTRACT_MARKER) == 1
        assert built["display_argv"][-1] == "<prompt>"
        assert prompt not in json.dumps(built["display_argv"])
        assert RESPONSE_FORMAT_CONTRACT_MARKER not in json.dumps(built["display_argv"])

    with pytest.raises(ValueError, match="prompt exceeds"):
        registry.build_run_argv("codex", "gpt-5.6-luna", "high", "supervised", "x" * (MAX_RUN_PROMPT_BYTES + 1))
    with pytest.raises(ValueError, match="NUL"):
        registry.build_run_argv("codex", "gpt-5.6-luna", "high", "supervised", "bad\x00prompt")
    with pytest.raises(ValueError, match="does not support agent runs"):
        registry.build_run_argv("local-terminal", "none", "fixed", "supervised", "hello")


def test_stream_parsers_cover_codex_claude_opencode_and_cursor_shapes():
    codex = HarnessStreamParser("codex")
    lines = [
        json.dumps({"type": "thread.started", "thread_id": "t-1"}),
        json.dumps({"type": "item.started", "item": {"id": "c1", "type": "command_execution", "command": "pwd"}}),
        json.dumps(
            {
                "type": "item.completed",
                "item": {"id": "c1", "type": "command_execution", "command": "pwd", "exit_code": 0},
            }
        ),
        json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "hello"}}),
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 2}}),
    ]
    payload = "\n".join(lines) + "\n"
    events = codex.feed(payload[:17]) + codex.feed(payload[17:]) + codex.flush()
    assert {"type": "session", "session_id": "t-1"} in events
    assert [event for event in events if event["type"] == "delta"] == [{"type": "delta", "text": "hello"}]
    tools = [event for event in events if event["type"] == "tool"]
    assert [tool["status"] for tool in tools] == ["started", "completed"]
    assert any(event["type"] == "usage" for event in events)

    claude = HarnessStreamParser("claude-code")
    claude_events = []
    for line in [
        {"type": "system", "subtype": "init", "session_id": "s-1"},
        {
            "type": "stream_event",
            "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi "}},
        },
        {
            "type": "stream_event",
            "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "there"}},
        },
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Hi there"},
                    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
                ]
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "result": "Hi there",
            "usage": {"input_tokens": 3},
            "total_cost_usd": 0.01,
            "session_id": "s-1",
        },
    ]:
        claude_events.extend(claude.feed(json.dumps(line) + "\n"))
    claude_events.extend(claude.flush())
    assert [event["text"] for event in claude_events if event["type"] == "delta"] == ["Hi ", "there"]
    assert any(event["type"] == "tool" and event["name"] == "Bash" for event in claude_events)
    usage = next(event for event in claude_events if event["type"] == "usage")
    assert usage["usage"] == {"input_tokens": 3}
    assert usage["cost_usd"] == 0.01

    opencode = HarnessStreamParser("opencode")
    opencode_events = []
    for line in [
        {"type": "step_start"},
        {"type": "text", "part": {"id": "p1", "text": "Hel"}},
        {"type": "text", "part": {"id": "p1", "text": "Hello"}},
        {
            "type": "tool_use",
            "id": "call-1",
            "name": "bash",
            "state": {"status": "running", "input": {"command": "pwd"}},
        },
        {"type": "text", "part": {"id": "p2", "text": " world"}},
        {"type": "step_finish", "part": {"tokens": {"input": 4, "output": 2}}},
    ]:
        opencode_events.extend(opencode.feed(json.dumps(line) + "\n"))
    assert "".join(event["text"] for event in opencode_events if event["type"] == "delta") == "Hello world"
    tool = next(event for event in opencode_events if event["type"] == "tool")
    assert tool["status"] == "started"
    assert tool["summary"] == "pwd"
    assert any(event["type"] == "usage" for event in opencode_events)

    cursor = HarnessStreamParser("cursor")
    cursor_events = []
    for line in [
        {"type": "system", "session_id": "c-1"},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "First "}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "second"}]}},
        {"type": "tool_call", "id": "x1", "name": "read_file", "status": "completed", "input": {"path": "README.md"}},
        {"type": "result", "result": "First second", "usage": {"total_tokens": 9}},
    ]:
        cursor_events.extend(cursor.feed(json.dumps(line) + "\n"))
    assert "".join(event["text"] for event in cursor_events if event["type"] == "delta") == "First second"
    assert any(event["type"] == "tool" and event["name"] == "read_file" for event in cursor_events)


def test_claude_stream_tool_lifecycle_preserves_name_and_final_input():
    parser = HarnessStreamParser("claude-code")
    events = []
    for line in [
        {"type": "system", "subtype": "init", "session_id": "s-tool"},
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {}},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"command": "echo hi"}'},
            },
        },
        {
            "type": "assistant",
            "message": {
                "content": [{"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {"command": "echo hi"}}]
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": "tool-1", "content": [{"type": "text", "text": "hi"}]}
                ]
            },
        },
    ]:
        events.extend(parser.feed(json.dumps(line) + "\n"))
    tools = [event for event in events if event["type"] == "tool"]
    assert tools[-1]["status"] == "completed"
    assert tools[-1]["name"] == "Bash"
    assert tools[-1]["summary"] == "hi"
    assert any(tool["status"] == "started" and "echo hi" in tool["summary"] for tool in tools)


@pytest.mark.asyncio
async def test_active_run_state_reconciles_after_broker_restart(tmp_path):
    from openbrowser.broker.agent_runs import AgentRunManager
    from openbrowser.broker.terminal import TerminalManager

    class Emit:
        def __init__(self):
            self.events = []

        async def __call__(self, event_type, payload):
            self.events.append((event_type, payload))
            return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    runs_path = tmp_path / "runs.json"
    write_versioned(
        runs_path,
        {
            "run-1": {
                "run_id": "run-1",
                "status": "running",
                "created_at_ms": 1,
                "thread_id": "thread-1",
                "terminal_id": "terminal-1",
            }
        },
    )

    class Threads:
        def __init__(self):
            self.threads = {"thread-1": {"thread_id": "thread-1", "status": "working"}}

        async def update(self, thread_id, patch):
            self.threads[thread_id].update(patch)
            return self.threads[thread_id]

    emit = Emit()
    threads = Threads()
    manager = AgentRunManager(
        state_path=runs_path,
        emit=emit,
        thread_store=threads,
        registry=None,
        terminals=TerminalManager(emit, Redactor()),
        redactor=Redactor(),
    )
    reconciled = manager.get("run-1")
    assert reconciled["status"] == "failed"
    assert reconciled["error"] == "broker_restarted"
    assert reconciled["receipt"]["reconciled"] is True
    await manager.start_worker()
    assert threads.threads["thread-1"]["status"] == "active"
    assert emit.events[-1][0] == "run.failed"
    await manager.shutdown()
