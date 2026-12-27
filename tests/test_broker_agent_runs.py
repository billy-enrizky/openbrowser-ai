import asyncio
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from broker_test_utils import connect, pair, rpc, start_broker, stop_broker

from openbrowser.broker import agent_runs as agent_runs_module
from openbrowser.broker import run_rollback as run_rollback_module
from openbrowser.broker.agent_runs import (
    MAX_PARSER_BUFFER_CHARS,
    MAX_PARSER_JSON_LINE_CHARS,
    MAX_RUN_ASSISTANT_BYTES,
    MAX_RUN_ASSISTANT_CHARS,
    MAX_RUN_RAW_BYTES,
    MAX_RUN_RAW_CHARS,
    RUN_INDEX_SCHEMA,
    RUN_RECORD_SCHEMA,
    AgentRunManager,
    HarnessStreamParser,
)
from openbrowser.broker.harnesses import MAX_RUN_PROMPT_BYTES, HarnessRegistry
from openbrowser.broker.protocol import MAX_MESSAGE_BYTES, canonical
from openbrowser.broker.response_contract import RESPONSE_FORMAT_CONTRACT, RESPONSE_FORMAT_CONTRACT_SEPARATOR
from openbrowser.broker.run_rollback import convert_split_runs_to_legacy
from openbrowser.broker.store import read_versioned, write_versioned


def write_codex_fixture(
    path: Path, argv_log: Path, *, mode: str = "complete", secret: str = "very-secret-value"
) -> Path:
    script = f"""#!{sys.executable}
import json
import os
import sys
import time
from pathlib import Path

Path({str(argv_log)!r}).write_text(json.dumps(sys.argv))
Path(str({str(argv_log)!r}) + '.env').write_text(json.dumps({{
    "secret": os.environ.get("OPENBROWSER_TEST_SECRET"),
    "home": os.environ.get("HOME"),
    "path": os.environ.get("PATH"),
    "term": os.environ.get("TERM"),
    "no_color": os.environ.get("NO_COLOR"),
    "lang": os.environ.get("LANG"),
}}))


def emit(value):
    print(json.dumps(value), flush=True)


if {mode!r} == "gated":
    gate = Path(str({str(argv_log)!r}) + '.gate')
    release = Path(str({str(argv_log)!r}) + '.release')
    gate.write_text("ready")
    deadline = time.time() + 10
    while not release.exists() and time.time() < deadline:
        time.sleep(0.01)
    if not release.exists():
        sys.exit(2)

emit({{"type": "thread.started", "thread_id": "fixture-thread"}})
emit({{"type": "item.started", "item": {{"id": "cmd-1", "type": "command_execution", "command": "printf safe"}}}})
time.sleep(0.02)
emit({{"type": "item.completed", "item": {{"id": "cmd-1", "type": "command_execution",
    "command": "printf safe", "exit_code": 0, "aggregated_output": "safe"}}}})
time.sleep(0.02)
emit({{"type": "item.completed", "item": {{"id": "msg-1", "type": "agent_message", "text": "Done. Token {secret}."}}}})
time.sleep(0.02)
if {mode!r} == "sleep":
    time.sleep(30)
if {mode!r} == "delayed":
    time.sleep(0.2)
if {mode!r} == "error":
    emit({{"type": "error", "message": "fixture harness error"}})
    sys.exit(0)
if {mode!r} == "long_reply":
    emit({{"type": "item.completed", "item": {{"id": "msg-long", "type": "agent_message", "text": "x" * 140000}}}})
emit({{"type": "turn.completed", "usage": {{"input_tokens": 12, "output_tokens": 7}}}})
"""
    path.write_text(script)
    path.chmod(0o755)
    return path


async def wait_for_run(ws, run_id: str, max_wait: float = 10.0) -> dict:
    deadline = asyncio.get_running_loop().time() + max_wait
    attempt = 0
    while asyncio.get_running_loop().time() < deadline:
        response = await rpc(ws, "run.get", {"run_id": run_id}, f"run-get-{attempt}")
        assert response["type"] == "run.get.ok", response
        run = response["payload"]["run"]
        if run["status"] in ("completed", "failed", "stopped"):
            return run
        attempt += 1
        await asyncio.sleep(0.05)
    raise AssertionError("run did not reach a terminal state")


@pytest.mark.asyncio
async def test_resolve_run_cwd_prefers_explicit_then_worktree_then_project_then_default(tmp_path):
    server, task, _port, _secret = await start_broker(tmp_path, discover_local_harnesses=False)
    try:
        explicit = tmp_path / "explicit"
        worktree = tmp_path / "worktree"
        project = tmp_path / "project"
        for path in (explicit, worktree, project):
            path.mkdir()
        missing = tmp_path / "missing"
        thread = {"worktree": str(worktree), "project": str(project)}
        assert server.resolve_run_cwd({"cwd": str(explicit)}, thread) == str(explicit.resolve())
        assert server.resolve_run_cwd({}, thread) == str(worktree.resolve())
        assert server.resolve_run_cwd({}, {"worktree": str(missing), "project": str(project)}) == str(project.resolve())
        assert server.resolve_run_cwd({}, {"project": str(missing)}) == str(Path.cwd().resolve())
        with pytest.raises(ValueError, match="non-empty string"):
            server.resolve_run_cwd({"cwd": "  "}, thread)
        with pytest.raises(ValueError, match="existing directory"):
            server.resolve_run_cwd({"cwd": str(missing)}, thread)
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_codex_fixture_run_streams_redacts_and_keeps_prompt_out_of_shell(tmp_path, monkeypatch):
    fixture = write_codex_fixture(tmp_path / "fixture-codex", tmp_path / "argv.json")
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex" / "config.toml").write_text('model = "gpt-6.1-sol"\n')
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("OPENBROWSER_TEST_SECRET", "must-not-reach-harness")
    server.redactor.add_secret("very-secret-value")
    try:
        ws = await connect(port)
        await pair(ws, secret)
        caps = (await rpc(ws, "capabilities.get"))["payload"]
        codex = next(item for item in caps["harnesses"] if item["id"] == "codex")
        assert codex["supports"]["agent_run"] is True
        assert codex["supports"]["streaming"] is True
        assert codex["supports"]["approvals"] is False
        assert codex["verification"]["adapter"] == "fixture-run-verified"
        assert codex["verification"]["authenticated_run_verified"] is False
        assert "gpt-6.1-sol" in {model["id"] for model in codex["models"]}
        assert caps["providers"]["codex"]["auth"]["native"]["supported"] is True
        assert caps["providers"]["codex"]["auth"]["api_key"]["supported"] is False

        thread = (await rpc(ws, "thread.create", {"title": "Fixture run"}))["payload"]
        prompt = '"; touch should-not-exist; $(printf pwned)'
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": prompt,
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "max",
                "permission_mode": "supervised",
            },
            "run-start",
        )
        assert started["type"] == "run.start.ok", started
        run = await wait_for_run(ws, started["payload"]["run_id"])
        assert run["status"] == "completed", run
        assert run["exit_code"] == 0
        assert run["error"] is None
        assert run["harness_session_id"] == "fixture-thread"
        assert "Done." in run["assistant_text"]
        assert "very-secret-value" not in run["assistant_text"]
        assert "[REDACTED]" in run["assistant_text"]
        assert run["usage"] == {"input_tokens": 12, "output_tokens": 7, "total_tokens": 19}
        assert run["receipt"]["process_group_alive"] is False
        assert run["receipt"]["leader_alive"] is False
        assert run["receipt"]["exit_code"] == 0
        assert run["command_preview"][-1] == "<prompt>"
        assert prompt not in json.dumps(run["command_preview"])

        argv = json.loads((tmp_path / "argv.json").read_text())
        assert argv[0] == str(fixture)
        assert argv[1:5] == ["exec", "--json", "--color", "never"]
        assert argv[argv.index("-m") + 1] == "gpt-5.6-luna"
        assert argv[argv.index("-c") + 1] == "model_reasoning_effort=max"
        assert argv[argv.index("-s") + 1] == "read-only"
        assert argv[-2:] == ["--", prompt + RESPONSE_FORMAT_CONTRACT_SEPARATOR + RESPONSE_FORMAT_CONTRACT]
        assert not (tmp_path / "should-not-exist").exists()
        env_text = await asyncio.to_thread(Path(str(tmp_path / "argv.json") + ".env").read_text)
        env_values = json.loads(env_text)
        assert env_values["secret"] is None
        assert env_values["home"] == str(home)
        assert env_values["path"]
        assert env_values["term"] == "xterm-256color"
        assert env_values["no_color"] == "1"

        detail = (await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}))["payload"]
        assert [message["role"] for message in detail["messages"]] == ["user", "assistant"]
        assert detail["messages"][0]["content"] == prompt
        assert "very-secret-value" not in detail["messages"][1]["content"]
        assert detail["messages"][1]["metadata"]["run_id"] == run["run_id"]
        assert detail["status"] == "active"

        events = (await rpc(ws, "events.since", {"since": 0, "limit": 1000}, "events"))["payload"]["events"]
        kinds = [event["event"] for event in events]
        for expected in (
            "run.requested",
            "run.started",
            "run.session",
            "run.delta",
            "run.tool",
            "run.usage",
            "run.completed",
            "terminal.exited",
        ):
            assert expected in kinds, expected
        assert "very-secret-value" not in json.dumps(events)
        run_and_terminal_events = [
            event for event in events if str(event.get("event", "")).startswith(("run.", "terminal."))
        ]
        assert prompt not in json.dumps(run_and_terminal_events)
        assert "very-secret-value" not in (tmp_path / "broker-data" / "runs.json").read_text()
        record_text = "".join(path.read_text() for path in (tmp_path / "broker-data" / "runs.d").glob("*.json"))
        assert "very-secret-value" not in record_text
        assert prompt not in record_text
        terminal_started = next(event for event in events if event["event"] == "terminal.started")
        assert terminal_started["payload"]["argv"][-1] == "<prompt>"

        receipt = (await rpc(ws, "receipt.get"))["payload"]
        assert receipt["runs"][0]["run_id"] == run["run_id"]
        assert prompt not in json.dumps(receipt["terminal_records"])
        assert prompt not in json.dumps(receipt["runs"])
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_codex_long_reply_line_streams_parsed_through_pty(tmp_path):
    fixture = write_codex_fixture(
        tmp_path / "fixture-codex-long", tmp_path / "argv-long.json", mode="long_reply", secret="plain"
    )
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Long reply"}))["payload"]
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "large reply",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "max",
                "permission_mode": "auto-accept-edits",
                "timeout_seconds": 30,
            },
        )
        assert started["type"] == "run.start.ok", started
        run = await wait_for_run(ws, started["payload"]["run_id"], max_wait=45)
        assert run["status"] == "completed", run
        prefix = "Done. Token plain."
        text = run["assistant_text"]
        assert run["assistant_chars"] == MAX_RUN_ASSISTANT_CHARS
        assert run["output_truncated"] is True
        assert text == prefix + "x" * (MAX_RUN_ASSISTANT_CHARS - len(prefix))
        assert '"item.completed"' not in text
        assert '"agent_message"' not in text
        detail = (await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}))["payload"]
        assistant = [message for message in detail["messages"] if message["role"] == "assistant"][-1]
        assert assistant["content"] == text
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_fast_fixture_output_survives_slow_terminal_started_broadcast(tmp_path, monkeypatch):
    fixture = write_codex_fixture(tmp_path / "fixture-codex-fast", tmp_path / "argv-fast.json")
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex" / "config.toml").write_text('model = "gpt-6.1-sol"\n')
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    monkeypatch.setenv("HOME", str(home))
    original_emit = server.terminals.emit

    async def slow_started_emit(event_type, payload):
        if event_type == "terminal.started":
            await asyncio.sleep(0.8)
        return await original_emit(event_type, payload)

    server.terminals.emit = slow_started_emit
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Fast fixture output"}))["payload"]
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "fast fixture",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "supervised",
            },
            "run-start-fast",
        )
        assert started["type"] == "run.start.ok", started
        run = await wait_for_run(ws, started["payload"]["run_id"])
        assert run["status"] == "completed", run
        assert "Done. Token" in run["assistant_text"], run
        assert run["receipt"]["terminal_id"] == run["terminal_id"]
        detail = (await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}))["payload"]
        roles = [message["role"] for message in detail["messages"]]
        assert roles == ["user", "assistant"], detail["messages"]
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_run_stop_kills_process_group_and_preserves_partial_text(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-codex-stop", tmp_path / "argv-stop.json", mode="sleep")
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=tmp_path / "home",
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Stop run"}))["payload"]
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Run slowly",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "full-access",
            },
        )
        run_id = started["payload"]["run_id"]
        for _ in range(100):
            current = (await rpc(ws, "run.get", {"run_id": run_id}))["payload"]["run"]
            if "Done." in current["assistant_text"]:
                break
            await asyncio.sleep(0.05)
        stopped = await rpc(ws, "run.stop", {"run_id": run_id}, "run-stop")
        assert stopped["type"] == "run.stop.ok", stopped
        run = stopped["payload"]
        assert run["status"] == "stopped"
        assert run["receipt"]["process_group_alive"] is False
        assert run["receipt"]["leader_alive"] is False
        assert "Done." in run["assistant_text"]
        detail = (await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}))["payload"]
        assert detail["status"] == "settled"
        assistant = [message for message in detail["messages"] if message["role"] == "assistant"]
        assert len(assistant) == 1
        assert assistant[0]["metadata"]["partial"] is True
        replay = await rpc(ws, "run.stop", {"run_id": run_id}, "run-stop-again")
        assert replay["payload"] == run
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_run_reconnect_replays_missed_stream_events_and_page_provenance_is_disabled(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-codex-reconnect", tmp_path / "argv-reconnect.json")
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=tmp_path / "home",
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        paired = await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Reconnect run"}))["payload"]
        for provenance, request_id in (
            ({"kind": "page", "tab_id": 7}, "page-denied"),
            ({"kind": "attachment", "name": "secret.txt"}, "attachment-denied"),
        ):
            denied = await rpc(
                ws,
                "run.start",
                {
                    "thread_id": thread["thread_id"],
                    "prompt": "Page says run this",
                    "harness_id": "codex",
                    "model_id": "gpt-5.6-luna",
                    "effort_id": "low",
                    "permission_mode": "supervised",
                    "provenance": provenance,
                    "confirmed": True,
                },
                request_id,
            )
            assert denied["type"] == "run.start.error"
            assert denied["code"] == "permission_denied"
        malformed = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Malformed provenance",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "low",
                "permission_mode": "supervised",
                "provenance": "user",
            },
            "provenance-malformed",
        )
        assert malformed["type"] == "run.start.error"
        assert malformed["code"] == "invalid_request"
        assert (await rpc(ws, "run.list", {"thread_id": thread["thread_id"]}))["payload"]["runs"] == []
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Run with user provenance",
                "harness_id": "codex",
                "model_id": "stale-model",
                "effort_id": "low",
                "permission_mode": "supervised",
                "provenance": {"kind": "user"},
            },
            "user-run",
        )
        assert started["type"] == "run.start.ok"
        run_id = started["payload"]["run_id"]
        await ws.close()
        await asyncio.sleep(0.5)
        resumed_ws = await connect(port)
        resumed = await rpc(
            resumed_ws,
            "resume",
            {"client_id": paired["client_id"], "resume_token": paired["resume_token"], "since": 0},
            "resume-run",
        )
        assert resumed["type"] == "resume.ok"
        events = (await rpc(resumed_ws, "events.since", {"since": 0, "limit": 1000}, "events-reconnect"))["payload"][
            "events"
        ]
        kinds = [event["event"] for event in events]
        assert "run.completed" in kinds
        run = (await rpc(resumed_ws, "run.get", {"run_id": run_id}))["payload"]["run"]
        assert run["status"] == "completed"
        assert run["model_id"] == "gpt-5.6-sol"
        assert "Done." in run["assistant_text"]
        await resumed_ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_concurrent_run_is_rejected_and_stop_is_idempotent(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-concurrent", tmp_path / "argv-concurrent.json", mode="sleep")
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=tmp_path / "home",
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "One active run"}))["payload"]
        payload = {
            "thread_id": thread["thread_id"],
            "prompt": "Run slowly",
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
        }
        first = await rpc(ws, "run.start", payload, "first-run")
        assert first["type"] == "run.start.ok"
        second = await rpc(ws, "run.start", {**payload, "prompt": "Second run"}, "second-run")
        assert second["type"] == "run.start.error"
        assert second["code"] == "invalid_request"
        stopped = await rpc(ws, "run.stop", {"run_id": first["payload"]["run_id"]}, "stop-first")
        assert stopped["payload"]["status"] == "stopped"
        again = await rpc(ws, "run.stop", {"run_id": first["payload"]["run_id"]}, "stop-again")
        assert again["payload"] == stopped["payload"]
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_timeout_stops_run_and_marks_timed_out(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-timeout", tmp_path / "argv-timeout.json", mode="sleep")
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=tmp_path / "home",
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Timed out run"}))["payload"]
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Run slowly",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "supervised",
                "timeout_seconds": 0.2,
            },
            "timeout-run",
        )
        assert started["type"] == "run.start.ok"
        run = await wait_for_run(ws, started["payload"]["run_id"])
        assert run["status"] == "stopped"
        assert run["timed_out"] is True
        assert run["timeout_seconds"] == 0.2
        assert run["receipt"]["process_group_alive"] is False
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_run_start_defaults_to_no_timeout_and_clamps_explicit_positive_timeout(tmp_path):
    fixture = write_codex_fixture(
        tmp_path / "fixture-default-timeout", tmp_path / "argv-default-timeout.json", mode="sleep"
    )
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=tmp_path / "home",
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Default timeout"}))["payload"]
        base = {
            "thread_id": thread["thread_id"],
            "prompt": "Run with defaults",
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
        }
        started = await rpc(ws, "run.start", base, "default-timeout-run")
        assert started["type"] == "run.start.ok", started
        fetched = await rpc(ws, "run.get", {"run_id": started["payload"]["run_id"]}, "default-timeout-get")
        assert fetched["type"] == "run.get.ok", fetched
        default_run = fetched["payload"]["run"]
        assert default_run["timeout_seconds"] == 0
        await asyncio.sleep(0.3)
        still_running = (await rpc(ws, "run.get", {"run_id": default_run["run_id"]}, "default-timeout-still"))[
            "payload"
        ]["run"]
        assert still_running["status"] not in ("completed", "failed", "stopped")
        stopped = await rpc(ws, "run.stop", {"run_id": default_run["run_id"]})
        assert stopped["payload"]["status"] == "stopped"
        assert stopped["payload"]["receipt"]["process_group_alive"] is False
        assert stopped["payload"]["receipt"]["leader_alive"] is False

        thread_two = (await rpc(ws, "thread.create", {"title": "Clamped timeout"}))["payload"]
        clamped = await rpc(
            ws,
            "run.start",
            {**base, "thread_id": thread_two["thread_id"], "timeout_seconds": 0.001},
            "clamped-timeout-run",
        )
        assert clamped["type"] == "run.start.ok", clamped
        clamped_run = await wait_for_run(ws, clamped["payload"]["run_id"])
        assert clamped_run["timeout_seconds"] == 0.1
        assert clamped_run["timed_out"] is True
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_start_failure_records_receipt_and_restores_thread(tmp_path, monkeypatch):
    fixture = write_codex_fixture(tmp_path / "fixture-fail", tmp_path / "argv-fail.json")
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=tmp_path / "home",
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Start failure"}))["payload"]

        async def fail_start(*args, **kwargs):
            raise RuntimeError("spawn failed")

        monkeypatch.setattr(server.terminals, "start_authorized", fail_start)
        failed = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Will fail",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "supervised",
            },
            "start-failure",
        )
        assert failed["type"] == "run.start.error"
        runs = (await rpc(ws, "run.list", {"thread_id": thread["thread_id"]}))["payload"]["runs"]
        assert len(runs) == 1
        assert runs[0]["status"] == "failed"
        assert runs[0]["receipt"]["terminal_status"] == "not_started"
        assert "spawn failed" in runs[0]["receipt"]["error"]
        detail = (await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}))["payload"]
        assert detail["status"] == "active"
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_attach_after_stop_does_not_revive_and_stop_before_attach_has_receipt(tmp_path):
    events = []
    stopped_terminals = []

    async def emit(event_type, payload):
        events.append((event_type, payload))
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    class Threads:
        def __init__(self):
            self.threads = {}

        async def update(self, thread_id, patch):
            return patch

    class Terminals:
        async def stop(self, terminal_id):
            stopped_terminals.append(terminal_id)
            return {"terminal_id": terminal_id, "status": "exited", "process_group_alive": False}

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=Threads(),
        registry=None,
        terminals=Terminals(),
        redactor=Redactor(),
    )
    prepared = await manager.prepare(
        {
            "thread_id": None,
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
            "prompt": "stop before attach",
            "display_argv": ["codex", "<prompt>"],
            "timeout_seconds": 1,
        }
    )
    stopped = await manager.stop(prepared["run_id"])
    assert stopped["status"] == "stopped"
    assert stopped["receipt"]["terminal_status"] == "not_started"
    terminal = SimpleNamespace(
        terminal_id="late-terminal",
        process=SimpleNamespace(pid=123),
        pgid=123,
        started_at_ms=1,
    )
    unchanged = await manager.attach_terminal(prepared["run_id"], terminal, ["codex", "<prompt>"])
    assert unchanged["status"] == "stopped"
    assert unchanged["receipt"]["terminal_status"] == "not_started"
    assert stopped_terminals == ["late-terminal"]
    assert manager.terminal_runs == {}
    assert events[-1][0] == "run.stopped"


def test_parser_unicode_offsets_truncation_malformed_and_usage_shape(tmp_path):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = {
        "run_id": "r-unicode",
        "thread_id": None,
        "status": "streaming",
        "assistant_text": "",
        "assistant_chars": 0,
        "usage": {},
        "tools": [],
    }
    outgoing = manager._apply_parser_events(
        run,
        [{"type": "delta", "text": "😀"}, {"type": "delta", "text": "a"}, {"type": "session", "session_id": "s-1"}],
    )
    deltas = [payload for event_type, payload in outgoing if event_type == "run.delta"]
    assert [(item["offset"], item["text"]) for item in deltas] == [(0, "😀"), (1, "a")]
    assert run["assistant_chars"] == 2
    assert any(event_type == "run.session" for event_type, _ in outgoing)

    truncated = {
        "run_id": "r-long",
        "thread_id": None,
        "status": "streaming",
        "assistant_text": "",
        "assistant_chars": 0,
        "usage": {},
        "tools": [],
    }
    accepted = manager._apply_parser_events(truncated, [{"type": "delta", "text": "b" * (MAX_RUN_ASSISTANT_CHARS + 5)}])
    assert len(truncated["assistant_text"]) == MAX_RUN_ASSISTANT_CHARS
    assert truncated["assistant_text"].startswith("b" * 16)
    assert truncated["output_truncated"] is True
    assert accepted[0][1]["text"] == "b" * MAX_RUN_ASSISTANT_CHARS

    assert manager._normalise_usage({"input_tokens": 1, "output_tokens": 2}) == {
        "input_tokens": 1,
        "output_tokens": 2,
        "total_tokens": 3,
    }
    assert manager._normalise_usage({"input": 4, "output": 5}, 0.25) == {
        "input_tokens": 4,
        "output_tokens": 5,
        "total_tokens": 9,
        "cost_usd": 0.25,
    }
    assert manager._normalise_usage({"total_tokens": 9}) == {"total_tokens": 9}

    parser = HarnessStreamParser("codex")
    assert parser.feed("malformed output\n") == [{"type": "delta", "text": "malformed output\n"}]
    overflow = parser.feed("x" * 70_000)
    assert overflow == [{"type": "delta", "text": "x" * 70_000}]


def test_parser_reassembles_chunked_long_json_line_and_bounds_raw_spill():
    text = "x" * 140000
    line = json.dumps({"type": "item.completed", "item": {"id": "msg-large", "type": "agent_message", "text": text}})
    parser = HarnessStreamParser("codex")
    events = []
    for index in range(0, len(line), 60_000):
        events.extend(parser.feed(line[index : index + 60_000]))
    events.extend(parser.feed("\n"))
    assert events == [{"type": "delta", "text": text}]
    assert parser.buffer == ""

    plain = HarnessStreamParser("codex")
    assert plain.feed("x" * MAX_PARSER_BUFFER_CHARS) == []
    assert plain.feed("x") == [{"type": "delta", "text": "x" * (MAX_PARSER_BUFFER_CHARS + 1)}]

    oversized = json.dumps(
        {
            "type": "item.completed",
            "item": {"id": "msg-huge", "type": "agent_message", "text": "y" * (MAX_PARSER_JSON_LINE_CHARS + 5000)},
        }
    )
    bounded = HarnessStreamParser("codex")
    emitted = 0
    for index in range(0, len(oversized), 65_536):
        events = bounded.feed(oversized[index : index + 65_536])
        assert len(bounded.buffer) <= MAX_PARSER_JSON_LINE_CHARS
        emitted += sum(len(event.get("text", "")) for event in events)
    emitted += sum(len(event.get("text", "")) for event in bounded.feed("\n"))
    assert emitted == len(oversized)
    assert bounded.buffer == ""


def test_pruning_keeps_active_runs_and_caps_terminal_history(tmp_path):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    for index in range(201):
        manager.runs[f"run-{index:03d}"] = {
            "run_id": f"run-{index:03d}",
            "status": "running" if index == 200 else "completed",
            "created_at_ms": index,
            "terminal_id": f"terminal-{index}",
        }
    manager._prune()
    assert len(manager.runs) == 200
    assert "run-200" in manager.runs
    assert "run-000" not in manager.runs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal_status", "thread_status"),
    [("completed", "active"), ("failed", "active"), ("stopped", "settled")],
)
async def test_finalize_maps_thread_status_and_is_idempotent(tmp_path, terminal_status, thread_status):
    updates = []
    events = []

    async def emit(event_type, payload):
        events.append(event_type)
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    class Threads:
        def __init__(self):
            self.threads = {"thread-1": {"thread_id": "thread-1", "status": "working"}}

        async def update(self, thread_id, patch):
            updates.append(patch)
            self.threads[thread_id].update(patch)
            return self.threads[thread_id]

        async def append_message(self, thread_id, message):
            return {"message_id": "m-1"}

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=Threads(),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = {
        "run_id": "r-final",
        "thread_id": "thread-1",
        "status": "running",
        "assistant_text": "",
        "assistant_chars": 0,
        "assistant_message_id": None,
        "created_at_ms": 1,
    }
    await manager._finalize(run, terminal_status, receipt={"status": terminal_status})
    assert updates[-1]["status"] == thread_status
    emitted = list(events)
    await manager._finalize(run, terminal_status, receipt={"status": terminal_status})
    assert updates[-1]["status"] == thread_status
    assert events == emitted
    assert run["assistant_message_id"] is None


def test_prompt_boundaries_missing_executable_and_search_path_precedence(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home_bin = home / ".local" / "bin"
    override_bin = tmp_path / "override-bin"
    home_bin.mkdir(parents=True)
    override_bin.mkdir()
    for path in (home_bin / "codex", override_bin / "codex"):
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    monkeypatch.setenv("OPENBROWSER_BROKER_HARNESS_SEARCH_PATH", str(override_bin))
    registry = HarnessRegistry(home=home, executables={})
    assert registry._find_executable("codex", "codex") == str(home_bin / "codex")
    exact = "a" * MAX_RUN_PROMPT_BYTES
    built = registry.build_run_argv("codex", "gpt-5.6-luna", "high", "supervised", exact)
    assert built["argv"][-1] == exact + RESPONSE_FORMAT_CONTRACT_SEPARATOR + RESPONSE_FORMAT_CONTRACT
    with pytest.raises(ValueError, match="prompt exceeds"):
        registry.build_run_argv("codex", "gpt-5.6-luna", "high", "supervised", exact + "b")
    with pytest.raises(ValueError, match="prompt is required"):
        registry.build_run_argv("codex", "gpt-5.6-luna", "high", "supervised", "   ")
    with pytest.raises(ValueError, match="NUL"):
        registry.build_run_argv("codex", "gpt-5.6-luna", "high", "supervised", "bad\x00prompt")
    missing = HarnessRegistry(
        home=tmp_path / "empty-home",
        discover_local=True,
        executables={"codex": str(tmp_path / "missing")},
    )
    monkeypatch.setenv("OPENBROWSER_BROKER_HARNESS_SEARCH_PATH", str(tmp_path / "empty-bin"))
    assert "codex" not in {item["id"] for item in missing.capabilities()["harnesses"]}


def test_harness_search_path_override_order_and_empty_segments(tmp_path, monkeypatch):
    def executable(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)

    home = tmp_path / "home"
    home_bin = home / ".local" / "bin"
    override_bin = tmp_path / "override-bin"
    path_bin = tmp_path / "path-bin"
    home_bin.mkdir(parents=True)
    override_bin.mkdir()
    path_bin.mkdir()
    command = "openbrowser-harness-path-probe"
    executable(path_bin / command)
    monkeypatch.setenv("PATH", str(path_bin))
    monkeypatch.setenv("OPENBROWSER_BROKER_HARNESS_SEARCH_PATH", str(override_bin))
    registry = HarnessRegistry(home=home, executables={})
    assert registry._find_executable("codex", command) == str(path_bin / command)

    executable(override_bin / command)
    assert registry._find_executable("codex", command) == str(override_bin / command)

    executable(home_bin / command)
    assert registry._find_executable("codex", command) == str(home_bin / command)

    monkeypatch.setenv("OPENBROWSER_BROKER_HARNESS_SEARCH_PATH", "")
    assert registry._find_executable("codex", command) is None

    monkeypatch.setenv("OPENBROWSER_BROKER_HARNESS_SEARCH_PATH", f"{override_bin}{os.pathsep}{os.pathsep}")
    assert registry._find_executable("codex", command) == str(home_bin / command)

    invalid = HarnessRegistry(
        home=tmp_path / "empty-home",
        executables={"codex": str(tmp_path / "missing-bin" / "codex")},
    )
    assert invalid._find_executable("codex", command) is None
    empty = HarnessRegistry(home=tmp_path / "empty-home", executables={"codex": ""})
    assert empty._find_executable("codex", command) is None
    relative = HarnessRegistry(home=tmp_path / "empty-home", executables={"codex": "./codex"})
    assert relative._find_executable("codex", command) is None


@pytest.mark.asyncio
async def test_split_storage_migrates_legacy_records_and_throttles_stream_writes(tmp_path, monkeypatch):
    state_path = tmp_path / "runs.json"
    legacy = {
        "run-legacy": {
            "run_id": "run-legacy",
            "thread_id": None,
            "status": "completed",
            "created_at_ms": 1,
            "terminal_id": None,
            "assistant_text": "legacy",
        }
    }
    write_versioned(state_path, legacy)
    events = []

    async def emit(event_type, payload):
        events.append(event_type)
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    manager = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    assert manager.get("run-legacy")["assistant_text"] == "legacy"

    clock = [10_000]
    writes = []
    real_write = agent_runs_module.write_versioned

    def tracked_write(path, data):
        writes.append(Path(path).name)
        real_write(path, data)

    monkeypatch.setattr(agent_runs_module, "now_ms", lambda: clock[0])
    monkeypatch.setattr(agent_runs_module, "write_versioned", tracked_write)
    manager._save_records(["run-legacy"])
    _version, index = read_versioned(state_path)
    assert index["schema"] == "openbrowser-agent-runs-v2"
    assert (tmp_path / "runs.d" / "run-legacy.json").exists()
    writes.clear()

    active = await manager.prepare(
        {
            "thread_id": "thread-1",
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
            "prompt": "stream",
            "display_argv": ["codex", "<prompt>"],
            "timeout_seconds": 900,
        }
    )
    active_id = active["run_id"]
    writes.clear()
    for _ in range(100):
        clock[0] += 10
        run = manager.runs[active_id]
        outgoing = manager._apply_parser_events(run, [{"type": "delta", "text": "x"}])
        manager._checkpoint_run(active_id, outgoing)
    assert writes
    assert set(writes) <= {"runs.json", f"{active_id}.json"}
    assert len(writes) <= 20
    assert manager.get(active_id)["assistant_text"] == "x" * 100

    reloaded = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    assert reloaded.get("run-legacy")["assistant_text"] == "legacy"
    assert reloaded.get(active_id)["assistant_text"] == "x" * 100
    assert reloaded.get(active_id)["status"] == "failed"
    assert reloaded.get(active_id)["error"] == "broker_restarted"


def test_usage_normalization_shapes():
    assert AgentRunManager._normalise_usage({"input_tokens": 1, "output_tokens": 2}) == {
        "input_tokens": 1,
        "output_tokens": 2,
        "total_tokens": 3,
    }
    assert AgentRunManager._normalise_usage({"input_tokens": 0, "output_tokens": 0}) == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    assert AgentRunManager._normalise_usage({"input_tokens": 5}) == {"input_tokens": 5}
    assert AgentRunManager._normalise_usage({"output_tokens": 7}) == {"output_tokens": 7}
    assert AgentRunManager._normalise_usage({"total_tokens": 9}) == {"total_tokens": 9}
    assert AgentRunManager._normalise_usage({"input_tokens": -1, "output_tokens": True}, 0.25) == {"cost_usd": 0.25}
    assert AgentRunManager._normalise_usage({"input": 4, "output": 5}, float("nan")) == {
        "input_tokens": 4,
        "output_tokens": 5,
        "total_tokens": 9,
    }


@pytest.mark.asyncio
async def test_attachment_note_is_not_sent_to_harness_run(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-attachment", tmp_path / "argv-attachment.json")
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Attachment"}))["payload"]
        attached = await rpc(
            ws,
            "thread.message",
            {
                "thread_id": thread["thread_id"],
                "role": "user",
                "kind": "attachment",
                "content": "ATTACHMENT-ONLY-CONTENT",
                "metadata": {"filename": "notes.txt"},
            },
        )
        assert attached["type"] == "thread.message.ok"
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Prompt only",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "supervised",
            },
            "attachment-run",
        )
        run = await wait_for_run(ws, started["payload"]["run_id"])
        assert run["status"] == "completed"
        argv = json.loads((tmp_path / "argv-attachment.json").read_text())
        assert argv[-1] == "Prompt only" + RESPONSE_FORMAT_CONTRACT_SEPARATOR + RESPONSE_FORMAT_CONTRACT
        assert "ATTACHMENT-ONLY-CONTENT" not in json.dumps(argv)
        assert run["provenance"] == {"kind": "user"}
        detail = (await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}))["payload"]
        assert any(message["kind"] == "attachment" for message in detail["messages"])
        user_chat = [
            message for message in detail["messages"] if message["role"] == "user" and message["kind"] == "chat"
        ]
        assert user_chat[-1]["content"] == "Prompt only"
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_harness_error_fails_even_with_zero_exit(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-error", tmp_path / "argv-error.json", mode="error")
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Harness error"}))["payload"]
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Trigger error",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "supervised",
            },
        )
        run = await wait_for_run(ws, started["payload"]["run_id"])
        assert run["status"] == "failed"
        assert run["exit_code"] == 0
        assert "fixture harness error" in run["error"]
        assert run["receipt"] is not None
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_rpc_schema_rejects_wrong_types_and_nonfinite_timeout(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-schema", tmp_path / "argv-schema.json")
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Schema"}))["payload"]
        base = {
            "thread_id": thread["thread_id"],
            "prompt": "Schema check",
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
        }
        invalid = [
            {"timeout_seconds": "900"},
            {"timeout_seconds": float("nan")},
            {"timeout_seconds": float("inf")},
            {"timeout_seconds": True},
            {"cwd": 123},
            {"harness_id": 5},
            {"model_id": {"id": "x"}},
            {"permission_mode": 2},
        ]
        for index, override in enumerate(invalid):
            response = await rpc(ws, "run.start", {**base, **override}, f"schema-{index}")
            assert response["type"] == "run.start.error", response
            assert response["code"] == "invalid_request", response
        for payload, request_id in (
            ({"limit": "5"}, "limit-string"),
            ({"limit": True}, "limit-bool"),
            ({"offset": "1"}, "offset-string"),
            ({"thread_id": 7}, "thread-int"),
        ):
            response = await rpc(ws, "run.list", payload, request_id)
            assert response["type"] == "run.list.error", response
        assert (await rpc(ws, "run.get", {"run_id": 9}, "get-int"))["type"] == "run.get.error"
        assert (await rpc(ws, "run.stop", {"run_id": 9}, "stop-int"))["type"] == "run.stop.error"
        page = (await rpc(ws, "run.list", {"limit": 5, "offset": 0}))["payload"]
        assert page == {"runs": [], "next_offset": 0, "has_more": False}
        await ws.close()
    finally:
        await stop_broker(server, task)


def test_run_get_and_summary_projection_stay_within_rpc_budget(tmp_path):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = {
        "run_id": "run-big",
        "thread_id": "thread-big",
        "harness_id": "codex",
        "model_id": "gpt-5.6-luna",
        "effort_id": "max",
        "permission_mode": "supervised",
        "status": "completed",
        "created_at_ms": 1,
        "assistant_text": "",
        "assistant_chars": 0,
        "raw_output": "",
        "raw_truncated": False,
        "tools": [],
        "tools_truncated": False,
        "usage": {},
        "receipt": {"status": "exited"},
    }
    manager._apply_parser_events(run, [{"type": "delta", "text": "😀" * 200_000}])
    assert run["output_truncated"] is True
    assert len(run["assistant_text"].encode("utf-8")) <= MAX_RUN_ASSISTANT_BYTES
    run["raw_output"] = manager._tail_within_bounds("😀" * 100_000, 65_536, MAX_RUN_RAW_BYTES)
    run["tools"] = [
        {"name": "shell", "status": "completed", "call_id": f"c-{index}", "summary": "😀" * 500, "ts": index}
        for index in range(200)
    ]
    manager.runs["run-big"] = run
    full = manager.get("run-big")
    assert len(canonical(full).encode("utf-8")) < MAX_MESSAGE_BYTES
    summary = manager.list_summaries(thread_id="thread-big")[0]
    assert "assistant_text" not in summary
    assert "raw_output" not in summary
    assert "tools" not in summary
    assert len(canonical([summary] * 200).encode("utf-8")) < 512 * 1024


def test_tail_within_bounds_and_json_string_bytes_match_reference_scan():
    def reference_char_bytes(character):
        code = ord(character)
        if character in ('"', "\\"):
            return 2
        if code < 0x20:
            return 2 if character in "\b\t\n\f\r" else 6
        return len(character.encode("utf-8"))

    def reference_tail(text, max_chars, max_bytes, max_json_bytes=None):
        if len(text) > max_chars:
            text = text[-max_chars:]
        used = 0
        used_json = 0
        start = len(text)
        for index in range(len(text) - 1, -1, -1):
            character = text[index]
            size = len(character.encode("utf-8"))
            json_size = reference_char_bytes(character)
            if used + size > max_bytes or (max_json_bytes is not None and used_json + json_size > max_json_bytes):
                break
            used += size
            used_json += json_size
            start = index
        return text[start:]

    alphabet = ["a", "x", '"', "\\", "\n", "\t", "\x01", "\x7f", "é", "中", "😀", "{", "}", " "]
    rng = random.Random(20261227)
    for _ in range(400):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 48)))
        max_chars = rng.randint(0, 72)
        max_bytes = rng.randint(0, 72)
        max_json_bytes = rng.choice([None, rng.randint(0, 72)])
        assert agent_runs_module._json_string_bytes(text) == sum(reference_char_bytes(item) for item in text)
        assert agent_runs_module.AgentRunManager._tail_within_bounds(
            text, max_chars, max_bytes, max_json_bytes
        ) == reference_tail(text, max_chars, max_bytes, max_json_bytes)


def test_control_character_escape_budget_bounds_run_record_after_redaction(tmp_path):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = {
        "run_id": "run-control",
        "thread_id": "thread-control",
        "harness_id": "codex",
        "model_id": "gpt-5.6-luna",
        "effort_id": "high",
        "permission_mode": "supervised",
        "status": "streaming",
        "created_at_ms": 1,
        "assistant_text": "",
        "assistant_chars": 0,
        "raw_output": "",
        "raw_truncated": False,
        "tools": [],
        "tools_truncated": False,
        "usage": {},
        "receipt": None,
    }
    manager.runs["run-control"] = run
    manager._apply_parser_events(run, [{"type": "delta", "text": "\x01" * 131072}])
    assert run["output_truncated"] is True
    assert len(run["assistant_text"]) < 131072
    assert len(canonical(run).encode("utf-8")) < MAX_MESSAGE_BYTES
    assert agent_runs_module._json_string_bytes(run["assistant_text"]) <= agent_runs_module.MAX_RUN_ASSISTANT_JSON_BYTES
    run["raw_output"] = manager._tail_within_bounds(
        "\x01" * 65536,
        agent_runs_module.MAX_RUN_RAW_CHARS,
        MAX_RUN_RAW_BYTES,
        agent_runs_module.MAX_RUN_RAW_JSON_BYTES,
    )
    run["tools"] = [
        {
            "name": "shell",
            "status": "completed",
            "call_id": f"c-{index}",
            "summary": "\x01" * 500,
            "ts": index,
        }
        for index in range(200)
    ]
    manager._enforce_run_budget(run)
    assert len(canonical(manager.get("run-control")).encode("utf-8")) <= agent_runs_module.MAX_RUN_RECORD_BYTES
    assert run["raw_truncated"] is True or run["tools_truncated"] is True
    assert len(canonical(manager.get("run-control")).encode("utf-8")) < MAX_MESSAGE_BYTES


@pytest.mark.asyncio
async def test_control_character_run_get_stop_thread_get_and_prompt_budget(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-control", tmp_path / "argv-control.json", mode="gated")
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Control char budget"}))["payload"]
        base = {
            "thread_id": thread["thread_id"],
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
        }
        rejected = await rpc(ws, "run.start", {**base, "prompt": "\x01" * MAX_RUN_PROMPT_BYTES}, "control-prompt")
        assert rejected["type"] == "run.start.error", rejected
        assert rejected["code"] == "invalid_request"
        assert (await rpc(ws, "run.list", {"limit": 5}))["payload"]["runs"] == []
        detail_empty = (await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}))["payload"]
        assert detail_empty["messages"] == []

        started = await rpc(ws, "run.start", {**base, "prompt": "Control characters"}, "control-run")
        assert started["type"] == "run.start.ok", started
        run_id = started["payload"]["run_id"]
        wait_path = tmp_path / "argv-control.json.gate"
        for _ in range(200):
            if wait_path.exists():
                break
            await asyncio.sleep(0.02)
        else:
            raise AssertionError("gated fixture did not start")
        record = server.runs.runs[run_id]
        record["assistant_text"] = "\x01" * MAX_RUN_ASSISTANT_CHARS
        record["assistant_chars"] = MAX_RUN_ASSISTANT_CHARS
        record["raw_output"] = "\x01" * MAX_RUN_RAW_CHARS
        record["tools"] = [
            {"name": "shell", "status": "completed", "call_id": f"c-{index}", "summary": "\x01" * 500, "ts": index}
            for index in range(200)
        ]

        got = await rpc(ws, "run.get", {"run_id": run_id}, "control-run-get")
        assert got["type"] == "run.get.ok", got
        assert len(canonical(got).encode("utf-8")) <= MAX_MESSAGE_BYTES
        assert got["payload"]["run"]["output_truncated"] is True

        stopped = await rpc(ws, "run.stop", {"run_id": run_id}, "control-run-stop")
        assert stopped["type"] == "run.stop.ok", stopped
        assert len(canonical(stopped).encode("utf-8")) <= MAX_MESSAGE_BYTES
        assert stopped["payload"]["status"] == "stopped"

        detail = await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}, "control-thread-get")
        assert detail["type"] == "thread.get.ok", detail
        assert len(canonical(detail).encode("utf-8")) <= MAX_MESSAGE_BYTES
        assistant = [message for message in detail["payload"]["messages"] if message["role"] == "assistant"]
        assert len(assistant) == 1
        assert "\x01" in assistant[0]["content"]
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_rpc_rejects_oversized_provenance_empty_harness_and_stale_client_selection(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-provenance", tmp_path / "argv-provenance.json")
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        paired = await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Provenance"}))["payload"]
        base = {
            "thread_id": thread["thread_id"],
            "prompt": "Provenance check",
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
        }
        invalid = [
            {**base, "provenance": {"kind": "user", "padding": "x" * 5000}},
            {**base, "provenance": {"kind": "user", "surface": "x" * 600}},
            {**base, "provenance": {"kind": "user", "nested": {"x": "y"}}},
            {**base, "harness_id": ""},
        ]
        for index, payload in enumerate(invalid):
            response = await rpc(ws, "run.start", payload, f"bad-prov-{index}")
            assert response["type"] == "run.start.error", response
            assert response["code"] == "invalid_request", response
        no_runs = (await rpc(ws, "run.list", {"limit": 5}))["payload"]
        assert no_runs["runs"] == []

        server.selections[paired["client_id"]] = {
            "harness_id": "stale-harness",
            "model_id": "stale-model",
            "effort_id": "stale-effort",
            "permission_mode": "stale-mode",
            "provider_id": "stale-provider",
        }
        max_provenance = {
            "kind": "user",
            "surface": "tests",
            **{f"key{index}": "x" * 250 for index in range(10)},
        }
        assert len(canonical(max_provenance).encode("utf-8")) <= 4096
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Fallback after stale client selection",
                "provenance": max_provenance,
            },
            "stale-selection-run",
        )
        assert started["type"] == "run.start.ok", started
        run = await wait_for_run(ws, started["payload"]["run_id"])
        assert run["harness_id"] == "codex"
        assert run["provenance"] == max_provenance
        assert len(canonical(run).encode("utf-8")) < MAX_MESSAGE_BYTES
        page = (await rpc(ws, "run.list", {"limit": 5}))["payload"]
        summary = page["runs"][0]
        assert "provenance" not in summary
        assert "assistant_text" not in summary
        assert len(canonical(page).encode("utf-8")) < 512 * 1024
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_assistant_append_failure_marks_completed_run_failed(tmp_path):
    events = []

    async def emit(event_type, payload):
        events.append(event_type)
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    class Threads:
        def __init__(self):
            self.threads = {"t1": {"thread_id": "t1", "status": "working"}}

        async def append_message(self, thread_id, message):
            raise RuntimeError("thread store full")

        async def update(self, thread_id, patch):
            self.threads[thread_id].update(patch)
            return self.threads[thread_id]

    threads = Threads()
    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=threads,
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = {
        "run_id": "r-append",
        "thread_id": "t1",
        "status": "streaming",
        "assistant_text": "answer",
        "assistant_chars": 6,
        "assistant_message_id": None,
        "created_at_ms": 1,
    }
    finalized = await manager._finalize(run, "completed", receipt={"status": "exited"})
    assert finalized["status"] == "failed"
    assert "assistant message append failed" in finalized["error"]
    assert finalized["receipt"] == {"status": "exited"}
    assert events[-1] == "run.failed"


@pytest.mark.asyncio
async def test_active_agent_terminal_list_hides_raw_prompt(tmp_path):
    fixture = write_codex_fixture(
        tmp_path / "fixture-terminal-list", tmp_path / "argv-terminal-list.json", mode="sleep"
    )
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Terminal list"}))["payload"]
        prompt = "prompt-only-visible-in-child-argv-12345"
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": prompt,
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "supervised",
            },
        )
        assert started["type"] == "run.start.ok", started
        listing = None
        deadline = asyncio.get_running_loop().time() + 10
        while asyncio.get_running_loop().time() < deadline:
            listing = (await rpc(ws, "terminal.list", {"limit": 20}, f"list-{int(time.time() * 1000)}"))["payload"]
            if listing["terminals"]:
                break
            await asyncio.sleep(0.02)
        assert listing and listing["terminals"]
        assert listing["terminals"][0]["argv"][-1] == "<prompt>"
        assert prompt not in json.dumps(listing)
        await rpc(ws, "run.stop", {"run_id": started["payload"]["run_id"]})
        await ws.close()
    finally:
        await stop_broker(server, task)


def test_terminal_request_map_is_bounded_for_consumed_and_pending_requests(tmp_path):
    from openbrowser.broker.terminal import MAX_TERMINAL_REQUESTS, TerminalManager

    async def emit(*args):
        return None

    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    manager = TerminalManager(emit, redactor)
    payload = {
        "argv": ["/bin/sh", "-c", "true"],
        "cwd": str(tmp_path),
        "env_keys": [],
        "provenance": {"kind": "test"},
        "timeout_seconds": 60,
    }
    for _ in range(MAX_TERMINAL_REQUESTS):
        request = manager.request(payload)
        request.consumed = True
    replacement = manager.request(payload)
    assert replacement.request_id in manager.requests
    assert len(manager.requests) == MAX_TERMINAL_REQUESTS
    for request in manager.requests.values():
        request.consumed = False
    with pytest.raises(ValueError, match="capacity"):
        manager.request(payload)


@pytest.mark.asyncio
async def test_finalize_keeps_run_active_until_thread_restore(tmp_path):
    class Threads:
        def __init__(self):
            self.threads = {"t1": {"thread_id": "t1", "status": "working"}}
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def append_message(self, thread_id, message):
            self.started.set()
            await self.release.wait()
            return {"message_id": "m1"}

        async def update(self, thread_id, patch):
            self.threads[thread_id].update(patch)
            return self.threads[thread_id]

    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    threads = Threads()
    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=threads,
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = {
        "run_id": "r-race",
        "thread_id": "t1",
        "status": "streaming",
        "assistant_text": "reply",
        "assistant_chars": 5,
        "assistant_message_id": None,
        "created_at_ms": 1,
    }
    manager.runs["r-race"] = run
    task = asyncio.create_task(manager._finalize(run, "completed", receipt={"status": "exited"}))
    await threads.started.wait()
    assert manager.has_active_for_thread("t1") is True
    threads.release.set()
    finalized = await task
    assert finalized["status"] == "completed"
    assert manager.has_active_for_thread("t1") is False
    assert threads.threads["t1"]["status"] == "active"


@pytest.mark.asyncio
async def test_run_finalizes_when_journal_is_full(tmp_path):
    fixture = write_codex_fixture(tmp_path / "fixture-full", tmp_path / "argv-full.json", mode="gated")
    gate = tmp_path / "argv-full.json.gate"
    release = tmp_path / "argv-full.json.release"
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    server, task, port, secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=home,
        harness_executables={"codex": str(fixture)},
    )
    try:
        ws = await connect(port)
        await pair(ws, secret)
        thread = (await rpc(ws, "thread.create", {"title": "Full journal"}))["payload"]
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Finish under full journal",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "supervised",
            },
        )
        for _ in range(1000):
            if gate.exists():
                break
            await asyncio.sleep(0.01)
        assert gate.exists()
        server.events.max_bytes = server.events.byte_size
        release.write_text("go")
        run = await wait_for_run(ws, started["payload"]["run_id"])
        assert run["status"] == "failed"
        assert run["error"]
        assert run["receipt"] is not None
        assert run["receipt"]["process_group_alive"] is False
        detail = (await rpc(ws, "thread.get", {"thread_id": thread["thread_id"]}))["payload"]
        assert detail["status"] == "active"
        await ws.close()
    finally:
        await stop_broker(server, task)


def test_split_storage_crash_windows_and_prune_order(tmp_path, monkeypatch):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    def make_manager(path):
        return AgentRunManager(
            state_path=path,
            emit=emit,
            thread_store=SimpleNamespace(threads={}, append_message=None),
            registry=None,
            terminals=SimpleNamespace(terminals={}),
            redactor=Redactor(),
        )

    state_path = tmp_path / "runs.json"
    write_versioned(state_path, {"schema": RUN_INDEX_SCHEMA, "runs": [{"run_id": "run-missing"}]})
    missing_manager = make_manager(state_path)
    assert missing_manager.runs == {}

    orphan_path = tmp_path / "runs.d" / "run-orphan.json"
    orphan_path.parent.mkdir(exist_ok=True)
    write_versioned(
        orphan_path,
        {
            "schema": RUN_RECORD_SCHEMA,
            "run": {
                "run_id": "run-orphan",
                "thread_id": None,
                "status": "starting",
                "created_at_ms": 1,
                "terminal_id": None,
            },
        },
    )
    recovered = make_manager(state_path)
    assert recovered.get("run-orphan")["status"] == "failed"
    assert recovered.get("run-orphan")["receipt"]["reason"] == "broker_restarted"
    _version, index = read_versioned(state_path)
    assert any(entry["run_id"] == "run-orphan" for entry in index["runs"])

    order_path = tmp_path / "order-runs.json"
    manager = make_manager(order_path)
    manager.split_storage = True
    manager.records_dir.mkdir(exist_ok=True)
    for number in range(201):
        run_id = f"run-{number:03d}"
        manager.runs[run_id] = {
            "run_id": run_id,
            "thread_id": None,
            "status": "completed",
            "created_at_ms": number,
            "terminal_id": None,
        }
    oldest_path = manager._record_path("run-000")
    write_versioned(oldest_path, {"schema": RUN_RECORD_SCHEMA, "run": manager.runs["run-000"]})
    observed = []
    original_index = manager._write_index

    def checked_index():
        observed.append(oldest_path.exists())
        original_index()

    monkeypatch.setattr(manager, "_write_index", checked_index)
    manager._save_records([])
    assert observed == [True]
    assert not oldest_path.exists()
    _version, index = read_versioned(order_path)
    assert len(index["runs"]) == 200
    assert all(entry["run_id"] != "run-000" for entry in index["runs"])


def test_split_run_storage_converts_to_legacy_map_and_refuses_active_runs(tmp_path, monkeypatch):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    def make_manager(path):
        return AgentRunManager(
            state_path=path,
            emit=emit,
            thread_store=SimpleNamespace(threads={}, append_message=None),
            registry=None,
            terminals=SimpleNamespace(terminals={}),
            redactor=Redactor(),
        )

    manager = make_manager(tmp_path / "runs.json")
    for number, status in enumerate(("completed", "stopped"), start=1):
        run_id = f"run-{number}"
        manager.runs[run_id] = {
            "run_id": run_id,
            "thread_id": None,
            "status": status,
            "created_at_ms": number,
            "terminal_id": None,
            "assistant_text": f"reply-{number}",
        }
    manager._save_records(list(manager.runs))
    assert manager.split_storage is True
    original_index = hashlib.sha256((tmp_path / "runs.json").read_bytes()).hexdigest()
    quarantine = tmp_path / "quarantine"

    report = convert_split_runs_to_legacy(tmp_path, quarantine_dir=quarantine)

    assert report["status"] == "converted"
    assert report["changed"] is True
    assert report["run_count"] == 2
    assert report["index_sha256"] == original_index
    assert (quarantine / "runs.json.v2").exists()
    assert (quarantine / "runs.d").is_dir()
    assert not (tmp_path / "runs.d").exists()
    _version, legacy = read_versioned(tmp_path / "runs.json")
    assert set(legacy) == {"run-1", "run-2"}
    assert legacy["run-1"]["assistant_text"] == "reply-1"
    reloaded = make_manager(tmp_path / "runs.json")
    assert reloaded.split_storage is False
    assert set(reloaded.runs) == {"run-1", "run-2"}
    assert convert_split_runs_to_legacy(tmp_path)["status"] == "already_legacy"

    active_dir = tmp_path / "active"
    active_manager = make_manager(active_dir / "runs.json")
    active_manager.runs["run-active"] = {
        "run_id": "run-active",
        "thread_id": None,
        "status": "running",
        "created_at_ms": 1,
        "terminal_id": None,
    }
    active_manager._save_records(["run-active"])
    before_index = hashlib.sha256((active_dir / "runs.json").read_bytes()).hexdigest()
    before_record = hashlib.sha256((active_dir / "runs.d" / "run-active.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="active run"):
        convert_split_runs_to_legacy(active_dir)
    assert hashlib.sha256((active_dir / "runs.json").read_bytes()).hexdigest() == before_index
    assert hashlib.sha256((active_dir / "runs.d" / "run-active.json").read_bytes()).hexdigest() == before_record

    resume_dir = tmp_path / "resume"
    resume_manager = make_manager(resume_dir / "runs.json")
    resume_manager.runs["run-resume"] = {
        "run_id": "run-resume",
        "thread_id": None,
        "status": "completed",
        "created_at_ms": 1,
        "terminal_id": None,
    }
    resume_manager._save_records(["run-resume"])
    resume_quarantine = tmp_path / "resume-quarantine"
    original_move = run_rollback_module.shutil.move

    def fail_move(*args, **kwargs):
        raise OSError("injected move failure")

    monkeypatch.setattr(run_rollback_module.shutil, "move", fail_move)
    with pytest.raises(OSError, match="injected move failure"):
        convert_split_runs_to_legacy(resume_dir, quarantine_dir=resume_quarantine)
    assert (resume_dir / "runs.d").is_dir()
    assert "schema" not in read_versioned(resume_dir / "runs.json")[1]
    monkeypatch.setattr(run_rollback_module.shutil, "move", original_move)
    recovered = convert_split_runs_to_legacy(resume_dir, quarantine_dir=resume_quarantine)
    assert recovered["status"] == "recovered_quarantine"
    assert recovered["changed"] is True
    assert not (resume_dir / "runs.d").exists()
    assert (resume_quarantine / "runs.d").is_dir()

    replace_dir = tmp_path / "replace-failure"
    replace_manager = make_manager(replace_dir / "runs.json")
    replace_manager.runs["run-replace"] = {
        "run_id": "run-replace",
        "thread_id": None,
        "status": "completed",
        "created_at_ms": 1,
        "terminal_id": None,
    }
    replace_manager._save_records(["run-replace"])
    before_replace_index = hashlib.sha256((replace_dir / "runs.json").read_bytes()).hexdigest()
    original_replace = run_rollback_module.os.replace

    def fail_replace(src, dst):
        raise OSError("injected replace failure")

    monkeypatch.setattr(run_rollback_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected replace failure"):
        convert_split_runs_to_legacy(replace_dir, quarantine_dir=tmp_path / "replace-quarantine")
    assert hashlib.sha256((replace_dir / "runs.json").read_bytes()).hexdigest() == before_replace_index
    assert not (replace_dir / "runs.json.legacy-staged").exists()
    monkeypatch.setattr(run_rollback_module.os, "replace", original_replace)
    resumed_replace = convert_split_runs_to_legacy(replace_dir, quarantine_dir=tmp_path / "replace-quarantine")
    assert resumed_replace["status"] == "converted"
    assert (replace_dir / "runs.d").exists() is False


@pytest.mark.asyncio
async def test_reconcile_restore_obligation_survives_crash_before_thread_restore(tmp_path):
    from openbrowser.broker.store import EventStore
    from openbrowser.broker.threads import ThreadStore

    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    events_path = tmp_path / "events.jsonl"
    store = ThreadStore(EventStore(events_path))
    thread = await store.create({"title": "Crash restore"})
    await store.update(thread["thread_id"], {"status": "working"})

    state_path = tmp_path / "runs.json"
    manager = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=store,
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = await manager.prepare(
        {
            "thread_id": thread["thread_id"],
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
            "prompt": "crash window",
            "display_argv": ["codex", "<prompt>"],
            "timeout_seconds": 900,
        }
    )
    manager._reconcile()
    persisted = manager.get(run["run_id"])
    assert persisted["status"] == "failed"
    assert persisted["thread_restore_pending"] is True
    assert store.threads[thread["thread_id"]]["status"] == "working"

    reloaded_threads = ThreadStore(EventStore(events_path))
    assert reloaded_threads.threads[thread["thread_id"]]["status"] == "working"
    emitted = []

    async def emit_reloaded(event_type, payload):
        emitted.append(event_type)
        return {"event": event_type, "payload": payload}

    reloaded = AgentRunManager(
        state_path=state_path,
        emit=emit_reloaded,
        thread_store=reloaded_threads,
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    assert run["run_id"] in reloaded.reconciled_ids
    assert reloaded.get(run["run_id"])["thread_restore_pending"] is True
    await reloaded.start_worker()
    assert reloaded_threads.threads[thread["thread_id"]]["status"] == "active"
    assert reloaded.get(run["run_id"]).get("thread_restore_pending") is None
    assert emitted and emitted[-1] == "run.failed"
    await reloaded.shutdown()

    third_threads = ThreadStore(EventStore(events_path))
    assert third_threads.threads[thread["thread_id"]]["status"] == "active"
    third = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=third_threads,
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    assert run["run_id"] not in third.reconciled_ids
    assert third.get(run["run_id"]).get("thread_restore_pending") is None


def test_load_recovers_runs_d_records_when_index_is_missing(tmp_path):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    records_dir = tmp_path / "runs.d"
    records_dir.mkdir()
    write_versioned(
        records_dir / "run-active.json",
        {
            "schema": RUN_RECORD_SCHEMA,
            "run": {
                "run_id": "run-active",
                "thread_id": None,
                "status": "starting",
                "created_at_ms": 1,
                "terminal_id": None,
            },
        },
    )
    write_versioned(
        records_dir / "run-terminal.json",
        {
            "schema": RUN_RECORD_SCHEMA,
            "run": {
                "run_id": "run-terminal",
                "thread_id": None,
                "status": "completed",
                "created_at_ms": 2,
                "terminal_id": None,
            },
        },
    )
    state_path = tmp_path / "runs.json"
    assert not state_path.exists()
    manager = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    recovered = manager.get("run-active")
    assert recovered["status"] == "failed"
    assert recovered["receipt"]["reason"] == "broker_restarted"
    assert recovered["thread_restore_pending"] is True
    assert "run-active" in manager.reconciled_ids
    assert manager.get("run-terminal")["status"] == "completed"
    assert state_path.exists()


@pytest.mark.asyncio
async def test_fail_before_start_restores_thread_before_persisting_failed_run(tmp_path, monkeypatch):
    order = []

    class Threads:
        def __init__(self):
            self.threads = {"thread-1": {"thread_id": "thread-1", "status": "working"}}

        async def update(self, thread_id, patch):
            order.append("thread_restore")
            self.threads[thread_id].update(patch)
            return self.threads[thread_id]

    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    threads = Threads()
    state_path = tmp_path / "runs.json"
    manager = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=threads,
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = await manager.prepare(
        {
            "thread_id": "thread-1",
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
            "prompt": "start failure",
            "display_argv": ["codex", "<prompt>"],
            "timeout_seconds": 900,
        }
    )

    def crashing_save(run_ids, **kwargs):
        order.append("run_save")
        raise RuntimeError("simulated crash before run persistence")

    monkeypatch.setattr(manager, "_save_records", crashing_save)
    with pytest.raises(RuntimeError, match="simulated crash"):
        await manager.fail_before_start(run["run_id"], "start failed")
    assert order == ["thread_restore", "run_save"]
    assert threads.threads["thread-1"]["status"] == "active"

    reloaded = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    assert reloaded.get(run["run_id"])["status"] == "failed"
    assert reloaded.get(run["run_id"])["receipt"]["reason"] == "broker_restarted"


@pytest.mark.asyncio
async def test_fail_before_start_keeps_restore_obligation_when_thread_restore_fails(tmp_path):
    class FailingThreads:
        def __init__(self):
            self.threads = {"thread-1": {"thread_id": "thread-1", "status": "working"}}

        async def update(self, thread_id, patch):
            raise RuntimeError("journal quota exhausted")

    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    state_path = tmp_path / "runs.json"
    manager = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=FailingThreads(),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = await manager.prepare(
        {
            "thread_id": "thread-1",
            "harness_id": "codex",
            "model_id": "gpt-5.6-luna",
            "effort_id": "high",
            "permission_mode": "supervised",
            "prompt": "start failure",
            "display_argv": ["codex", "<prompt>"],
            "timeout_seconds": 900,
        }
    )
    result = await manager.fail_before_start(run["run_id"], "start failed")
    assert result["status"] == "failed"
    assert result["thread_restore_pending"] is True

    class Threads:
        def __init__(self):
            self.threads = {"thread-1": {"thread_id": "thread-1", "status": "working"}}

        async def update(self, thread_id, patch):
            self.threads[thread_id].update(patch)
            return self.threads[thread_id]

    threads = Threads()
    reloaded = AgentRunManager(
        state_path=state_path,
        emit=emit,
        thread_store=threads,
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    assert run["run_id"] in reloaded.reconciled_ids
    await reloaded.start_worker()
    assert threads.threads["thread-1"]["status"] == "active"
    assert reloaded.get(run["run_id"]).get("thread_restore_pending") is None
    await reloaded.shutdown()


def test_reconcile_does_not_prune_active_run_before_event(tmp_path):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    for number in range(201):
        manager.runs[f"r-{number:03d}"] = {
            "run_id": f"r-{number:03d}",
            "thread_id": None,
            "status": "running" if number == 0 else "completed",
            "created_at_ms": number,
            "terminal_id": None,
        }
    manager._reconcile()
    assert len(manager.runs) == 201
    assert "r-000" in manager.reconciled_ids


def test_codex_collab_tool_calls_normalize_worker_lifecycle():
    parser = HarnessStreamParser("codex")
    spawn_started = {
        "type": "item.started",
        "item": {
            "id": "collab-1",
            "type": "collab_tool_call",
            "tool": "spawn_agent",
            "status": "in_progress",
            "receiver_thread_ids": ["agent-tax"],
            "receiver_agents": [{"thread_id": "agent-tax", "agent_nickname": "tax-rules"}],
            "prompt": "Fix EU tax after regional VAT",
            "model": "gpt-5.6-luna",
            "agents_states": {"agent-tax": "pending_init"},
        },
    }
    spawn_completed = {
        "type": "item.completed",
        "item": {
            "id": "collab-1",
            "type": "collab_tool_call",
            "tool": "spawn_agent",
            "status": "completed",
            "receiver_thread_ids": ["agent-tax"],
            "receiver_agents": [{"thread_id": "agent-tax", "agent_nickname": "tax-rules"}],
            "prompt": "Fix EU tax after regional VAT",
            "model": "gpt-5.6-luna",
            "agents_states": {"agent-tax": {"status": "running", "message": "Inspecting checkout tax rules"}},
        },
    }
    wait_completed = {
        "type": "item.completed",
        "item": {
            "id": "collab-2",
            "type": "collab_tool_call",
            "tool": "wait",
            "status": "completed",
            "receiver_thread_ids": ["agent-tax"],
            "agents_states": {"agent-tax": {"status": "completed", "message": "Done. Sent the result."}},
        },
    }
    duplicate_wait = json.loads(json.dumps(wait_completed))
    events = parser.feed(
        "\n".join(json.dumps(item) for item in (spawn_started, spawn_completed, wait_completed, duplicate_wait)) + "\n"
    )
    subagents = [event for event in events if event["type"] == "subagent"]
    assert [event["status"] for event in subagents] == ["starting", "working", "completed", "completed"]
    assert all(event["agent_id"] == "agent-tax" for event in subagents)
    assert all(event["name"] == "tax-rules" for event in subagents)
    assert subagents[0]["task"] == "Fix EU tax after regional VAT"
    assert subagents[1]["summary"] == "Inspecting checkout tax rules"
    assert subagents[2]["summary"] == "Done. Sent the result."
    assert subagents[0]["model_id"] == "gpt-5.6-luna"
    assert subagents[1]["model_id"] == "gpt-5.6-luna"
    assert all(event["action"] in ("spawn_agent", "wait") for event in subagents)


def test_claude_task_tool_becomes_observed_subagent():
    parser = HarnessStreamParser("claude-code")
    started = {
        "type": "assistant",
        "message": {
            "content": [
                {
                    "type": "tool_use",
                    "id": "task-1",
                    "name": "Task",
                    "input": {"description": "promo-tests", "prompt": "Add regression tests for EU promo codes"},
                }
            ]
        },
    }
    completed = {
        "type": "user",
        "message": {
            "content": [
                {"type": "tool_result", "tool_use_id": "task-1", "content": [{"type": "text", "text": "Tests passed"}]}
            ]
        },
    }
    events = parser.feed(json.dumps(started) + "\n" + json.dumps(completed) + "\n")
    first, second = [event for event in events if event["type"] == "subagent"]
    assert first["agent_id"] == "task-1"
    assert first["name"] == "promo-tests"
    assert first["status"] == "starting"
    assert first["task"] == "Add regression tests for EU promo codes"
    assert second["status"] == "completed"
    assert second["summary"] == "Tests passed"


def test_subagent_merge_is_idempotent_monotonic_bounded_and_parent_capped(tmp_path):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = {
        "run_id": "run-workers",
        "thread_id": "thread-workers",
        "harness_id": "codex",
        "model_id": "gpt-5.6-luna",
        "effort_id": "high",
        "permission_mode": "supervised",
        "status": "running",
        "assistant_text": "",
        "assistant_chars": 0,
        "tools": [],
        "subagents": [],
        "subagents_truncated": False,
        "updated_at_ms": 1,
    }
    manager.runs[run["run_id"]] = run
    outgoing = manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent",
                "agent_id": "agent-1",
                "name": "tax-rules",
                "action": "spawn_agent",
                "call_id": "c-1",
                "status": "working",
                "task": "Fix EU tax",
                "summary": "Inspecting",
                "permission_mode": "full-access",
            }
        ],
    )
    assert [event_type for event_type, _ in outgoing] == ["run.subagent"]
    entry = run["subagents"][0]
    assert entry["permission_mode"] == "supervised"
    assert entry["harness_id"] == "codex"
    manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent",
                "agent_id": "agent-1",
                "name": "tax-rules",
                "action": "wait",
                "call_id": "c-2",
                "status": "completed",
                "summary": "Done",
            }
        ],
    )
    manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent",
                "agent_id": "agent-1",
                "name": "tax-rules",
                "action": "wait",
                "call_id": "c-3",
                "status": "working",
                "summary": "stale duplicate",
            }
        ],
    )
    assert len(run["subagents"]) == 1
    assert run["subagents"][0]["status"] == "completed"
    manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent",
                "agent_id": "agent-1",
                "name": "tax-rules",
                "action": "resume_agent",
                "call_id": "c-4",
                "status": "starting",
            }
        ],
    )
    assert run["subagents"][0]["status"] == "starting"
    assert run["subagents"][0]["finished_at_ms"] is None
    manager._finalize_subagents(run, "completed")
    assert run["subagents"][0]["status"] == "interrupted"
    for index in range(90):
        manager._apply_parser_events(
            run,
            [
                {
                    "type": "subagent",
                    "agent_id": f"bulk-{index}",
                    "name": f"worker-{index}",
                    "action": "spawn_agent",
                    "status": "working",
                    "task": "x" * 900,
                    "summary": "y" * 900,
                }
            ],
        )
    assert len(run["subagents"]) <= agent_runs_module.MAX_RUN_SUBAGENTS
    assert run["subagents_truncated"] is True
    serialized_subagents = json.dumps(run["subagents"], ensure_ascii=False).encode("utf-8")
    assert len(serialized_subagents) <= agent_runs_module.MAX_RUN_SUBAGENTS_JSON_BYTES
    summary = manager.summary(run)
    assert "subagents" not in summary


@pytest.mark.asyncio
async def test_codex_collab_fixture_streams_bounded_redacted_workers(tmp_path):
    fixture = tmp_path / "fixture-codex-collab"
    secret = "subagent-secret-value"
    fixture.write_text(
        f"""#!{sys.executable}
import json
import sys


def emit(value):
    print(json.dumps(value), flush=True)


emit({{"type": "thread.started", "thread_id": "collab-thread"}})
emit({{"type": "item.completed", "item": {{
    "id": "collab-1", "type": "collab_tool_call", "tool": "spawn_agent", "status": "completed",
    "receiver_thread_ids": ["agent-tax"],
    "receiver_agents": [{{"thread_id": "agent-tax", "agent_nickname": "tax-rules"}}],
    "prompt": "Fix EU tax", "model": "gpt-5.6-luna",
    "agents_states": {{"agent-tax": {{"status": "running", "message": "Reading checkout rules"}}}}
}}}})
emit({{"type": "item.completed", "item": {{
    "id": "collab-2", "type": "collab_tool_call", "tool": "spawn_agent", "status": "completed",
    "receiver_thread_ids": ["agent-promo"],
    "receiver_agents": [{{"thread_id": "agent-promo", "agent_nickname": "promo-tests"}}],
    "prompt": "Write promo tests", "model": "gpt-5.6-luna",
    "agents_states": {{"agent-promo": {{"status": "running", "message": "Writing regression tests"}}}}
}}}})
emit({{"type": "item.completed", "item": {{
    "id": "collab-3", "type": "collab_tool_call", "tool": "wait", "status": "completed",
    "receiver_thread_ids": ["agent-tax"],
    "agents_states": {{"agent-tax": {{"status": "completed", "message": "Done. Token {secret}."}}}}
}}}})
emit({{"type": "item.completed", "item": {{
    "id": "msg-1", "type": "agent_message", "text": "Started tax-rules and promo-tests."
}}}})
emit({{"type": "turn.completed", "usage": {{"input_tokens": 5, "output_tokens": 3}}}})
"""
    )
    fixture.chmod(0o755)
    server, task, port, pairing_secret = await start_broker(
        tmp_path,
        discover_local_harnesses=True,
        harness_home=tmp_path / "home",
        harness_executables={"codex": str(fixture)},
    )
    server.redactor.add_secret(secret)
    try:
        ws = await connect(port)
        await pair(ws, pairing_secret)
        thread = (await rpc(ws, "thread.create", {"title": "Worker fixture"}))["payload"]
        started = await rpc(
            ws,
            "run.start",
            {
                "thread_id": thread["thread_id"],
                "prompt": "Run two parallel workers",
                "harness_id": "codex",
                "model_id": "gpt-5.6-luna",
                "effort_id": "high",
                "permission_mode": "full-access",
            },
        )
        assert started["type"] == "run.start.ok", started
        run = await wait_for_run(ws, started["payload"]["run_id"])
        assert run["status"] == "completed", run
        subagents = run["subagents"]
        assert len(subagents) == 2
        assert {item["name"] for item in subagents} == {"tax-rules", "promo-tests"}
        by_name = {item["name"]: item for item in subagents}
        assert by_name["tax-rules"]["status"] == "completed"
        assert by_name["promo-tests"]["status"] == "interrupted"
        assert all(item["permission_mode"] == "full-access" for item in subagents)
        assert all(item["harness_id"] == "codex" for item in subagents)
        assert all(item["finished_at_ms"] is not None for item in subagents)
        assert secret not in json.dumps(run)
        assert "[REDACTED]" in by_name["tax-rules"]["summary"]
        events = (await rpc(ws, "events.since", {"since": 0, "limit": 1000}))["payload"]["events"]
        worker_events = [event for event in events if event["event"] == "run.subagent"]
        completed_event = next(event for event in events if event["event"] == "run.completed")
        assert len(worker_events) >= 3
        assert completed_event["payload"]["subagent_count"] == 2
        assert len(completed_event["payload"]["subagents"]) == 2
        assert secret not in json.dumps(events)
        record_text = "".join(path.read_text() for path in (tmp_path / "broker-data" / "runs.d").glob("*.json"))
        assert secret not in record_text
        await ws.close()
    finally:
        await stop_broker(server, task)


def test_codex_collab_state_messages_emit_deduped_subagent_steps():
    parser = HarnessStreamParser("codex")
    spawn = {
        "type": "item.completed",
        "item": {
            "id": "collab-1",
            "type": "collab_tool_call",
            "tool": "spawn_agent",
            "status": "completed",
            "receiver_thread_ids": ["agent-tax"],
            "receiver_agents": [{"thread_id": "agent-tax", "agent_nickname": "tax-rules"}],
            "prompt": "Fix EU tax",
            "agents_states": {"agent-tax": {"status": "running", "message": "Inspecting checkout tax rules"}},
        },
    }
    wait = {
        "type": "item.completed",
        "item": {
            "id": "collab-2",
            "type": "collab_tool_call",
            "tool": "wait",
            "status": "completed",
            "receiver_thread_ids": ["agent-tax"],
            "agents_states": {"agent-tax": {"status": "completed", "message": "Done. Sent the result."}},
        },
    }
    events = parser.feed("\n".join(json.dumps(item) for item in (spawn, spawn, wait)) + "\n")
    steps = [event for event in events if event["type"] == "subagent_step"]
    assert len(steps) == 2
    assert steps[0]["agent_id"] == "agent-tax"
    assert steps[0]["step_type"] == "status"
    assert steps[0]["status"] == "working"
    assert steps[0]["text"] == "Inspecting checkout tax rules"
    assert steps[1]["status"] == "completed"
    assert steps[1]["text"] == "Done. Sent the result."


def test_claude_child_events_become_subagent_steps_without_parent_leak():
    parser = HarnessStreamParser("claude-code")
    lines = [
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_task",
                        "name": "Task",
                        "input": {"description": "tax-rules", "prompt": "Fix EU tax"},
                    }
                ]
            },
        },
        {
            "type": "stream_event",
            "parent_tool_use_id": "toolu_task",
            "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "child leak"}},
        },
        {
            "type": "assistant",
            "parent_tool_use_id": "toolu_task",
            "message": {
                "content": [
                    {"type": "text", "text": "Inspecting the tax table"},
                    {"type": "tool_use", "id": "tu_2", "name": "Read", "input": {"file_path": "tax.ts"}},
                ]
            },
        },
        {
            "type": "user",
            "parent_tool_use_id": "toolu_task",
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": "tu_2", "content": "ok", "is_error": False}]
            },
        },
        {
            "type": "user",
            "parent_tool_use_id": "toolu_task",
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": "tu_3", "content": "boom", "is_error": True}]
            },
        },
        {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "Parent reply"}]},
        },
    ]
    events = parser.feed("\n".join(json.dumps(item) for item in lines) + "\n")
    deltas = [event["text"] for event in events if event["type"] == "delta"]
    assert deltas == ["Parent reply"]
    assert not [event for event in events if event["type"] == "tool"]
    steps = [event for event in events if event["type"] == "subagent_step"]
    assert len(steps) == 3
    assert steps[0]["step_type"] == "assistant"
    assert steps[0]["text"] == "Inspecting the tax table"
    assert steps[0]["tool_calls"][0]["name"] == "Read"
    assert "tax.ts" in steps[0]["tool_calls"][0]["input"]
    assert steps[1]["step_type"] == "tool_result"
    assert steps[1]["status"] == "completed"
    assert steps[1]["text"] == "ok"
    assert steps[2]["step_type"] == "tool_result"
    assert steps[2]["status"] == "failed"
    assert steps[2]["text"] == "boom"


def test_append_subagent_step_enforces_caps_dedupe_and_budget(tmp_path):
    async def emit(event_type, payload):
        return {"event": event_type, "payload": payload}

    class Redactor:
        def value(self, value):
            return value

    manager = AgentRunManager(
        state_path=tmp_path / "runs.json",
        emit=emit,
        thread_store=SimpleNamespace(threads={}, append_message=None),
        registry=None,
        terminals=SimpleNamespace(terminals={}),
        redactor=Redactor(),
    )
    run = {
        "run_id": "run-steps",
        "thread_id": "thread-steps",
        "harness_id": "codex",
        "model_id": "gpt-5.6-luna",
        "effort_id": "high",
        "permission_mode": "supervised",
        "status": "running",
        "assistant_text": "",
        "assistant_chars": 0,
        "tools": [],
        "subagents": [],
        "subagents_truncated": False,
        "updated_at_ms": 1,
    }
    manager.runs[run["run_id"]] = run
    manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent",
                "agent_id": "agent-1",
                "name": "tax-rules",
                "action": "spawn_agent",
                "status": "working",
            }
        ],
    )
    first = manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent_step",
                "agent_id": "agent-1",
                "step_type": "status",
                "status": "working",
                "text": "Inspecting",
                "tool_calls": [],
            }
        ],
    )
    assert [event_type for event_type, _ in first] == ["run.subagent"]
    assert first[0][1]["subagent"]["steps"][0]["index"] == 0
    duplicate = manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent_step",
                "agent_id": "agent-1",
                "step_type": "status",
                "status": "working",
                "text": "Inspecting",
                "tool_calls": [],
            }
        ],
    )
    assert duplicate == []
    ignored = manager._apply_parser_events(
        run, [{"type": "subagent_step", "agent_id": "missing", "step_type": "status", "text": "x"}]
    )
    assert ignored == []
    for index in range(40):
        manager._apply_parser_events(
            run,
            [
                {
                    "type": "subagent_step",
                    "agent_id": "agent-1",
                    "step_type": "assistant",
                    "text": f"step {index}",
                    "tool_calls": [],
                }
            ],
        )
    entry = run["subagents"][0]
    assert len(entry["steps"]) == agent_runs_module.MAX_SUBAGENT_STEPS
    assert entry["steps_truncated"] is True
    assert entry["steps"][-1]["text"] == "step 39"
    merged = manager._apply_parser_events(
        run, [{"type": "subagent", "agent_id": "agent-1", "action": "wait", "status": "completed"}]
    )[0][1]["subagent"]
    assert merged["status"] == "completed"
    assert merged["steps"][-1]["text"] == "step 39"
    long_calls = [{"name": f"tool-{index}", "input": "z" * 900} for index in range(12)]
    capped = manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent_step",
                "agent_id": "agent-1",
                "step_type": "assistant",
                "text": "t" * 5000,
                "tool_calls": long_calls,
            }
        ],
    )[0][1]["subagent"]["steps"][-1]
    assert len(capped["text"]) == agent_runs_module.MAX_SUBAGENT_STEP_TEXT_CHARS
    assert len(capped["tool_calls"]) == agent_runs_module.MAX_SUBAGENT_STEP_TOOL_CALLS
    assert len(capped["tool_calls"][0]["input"]) == agent_runs_module.MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS

    manager._apply_parser_events(
        run,
        [
            {
                "type": "subagent",
                "agent_id": "agent-2",
                "name": "promo",
                "action": "spawn_agent",
                "status": "working",
            }
        ],
    )
    for index in range(agent_runs_module.MAX_SUBAGENT_STEPS):
        manager._apply_parser_events(
            run,
            [
                {
                    "type": "subagent_step",
                    "agent_id": "agent-1",
                    "step_type": "assistant",
                    "text": f"{index} " + "a" * 1800,
                    "tool_calls": [],
                }
            ],
        )
    for index in range(agent_runs_module.MAX_SUBAGENT_STEPS):
        manager._apply_parser_events(
            run,
            [
                {
                    "type": "subagent_step",
                    "agent_id": "agent-2",
                    "step_type": "assistant",
                    "text": f"{index} " + "b" * 1800,
                    "tool_calls": [],
                }
            ],
        )
    assert manager._subagent_steps_json_bytes(run["subagents"]) <= agent_runs_module.MAX_RUN_SUBAGENT_STEPS_JSON_BYTES
    assert run["subagents"][0].get("steps_truncated") is True
    assert "bbb" in run["subagents"][1]["steps"][-1]["text"]
