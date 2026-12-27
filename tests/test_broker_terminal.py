import asyncio
import contextlib
import json
import os
import sys
import time

import pytest
from broker_test_utils import connect, pair, rpc, start_broker, stop_broker


@pytest.mark.asyncio
async def test_terminal_approval_binding_and_process_tree_cleanup(tmp_path):
    server, task, port, secret = await start_broker(tmp_path)
    try:
        ws = await connect(port)
        await pair(ws, secret)
        selection = await rpc(
            ws,
            "selection.set",
            {"harness_id": "local-terminal", "model_id": "none", "effort_id": "fixed", "permission_mode": "supervised"},
        )
        assert selection["type"] == "selection.set.ok"
        request = await rpc(
            ws,
            "terminal.request",
            {
                "argv": ["/bin/sh", "-c", "printf broker-test; sleep 30"],
                "cwd": str(tmp_path),
                "env_keys": [],
                "provenance": {"kind": "test"},
                "timeout_seconds": 60,
            },
        )
        payload = request["payload"]
        assert payload["requires_approval"] is True
        bad = await rpc(
            ws,
            "approval.decide",
            {"request_id": payload["request_id"], "command_hash": "wrong", "decision": "approved"},
        )
        assert bad["type"] == "approval.decide.error"
        started = await rpc(ws, "terminal.start", {"request_id": payload["request_id"]})
        assert started["type"] == "terminal.start.error"
        decided = await rpc(
            ws,
            "approval.decide",
            {"request_id": payload["request_id"], "command_hash": payload["command_hash"], "decision": "approved"},
        )
        assert decided["payload"]["decision"] == "approved"
        started = await rpc(ws, "terminal.start", {"request_id": payload["request_id"]})
        assert started["type"] == "terminal.start.ok"
        terminal = started["payload"]
        stopped = await rpc(ws, "terminal.stop", {"terminal_id": terminal["terminal_id"]})
        assert stopped["payload"]["process_group_alive"] is False
        assert stopped["payload"]["leader_alive"] is False
        try:
            os.killpg(terminal["pgid"], 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert alive is False
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_stop_control_lane_during_output_flood_and_idempotent_effects(tmp_path):
    import asyncio
    import time

    server, task, port, secret = await start_broker(tmp_path)
    try:
        ws = await connect(port)
        await pair(ws, secret)
        await rpc(
            ws,
            "selection.set",
            {"harness_id": "local-terminal", "model_id": "none", "effort_id": "fixed", "permission_mode": "supervised"},
        )
        request = await rpc(
            ws,
            "terminal.request",
            {
                "argv": ["/bin/sh", "-c", "while true; do printf flood; done"],
                "cwd": str(tmp_path),
                "env_keys": [],
                "provenance": {"kind": "test"},
                "timeout_seconds": 60,
            },
        )
        payload = request["payload"]
        await rpc(
            ws,
            "approval.decide",
            {"request_id": payload["request_id"], "command_hash": payload["command_hash"], "decision": "approved"},
        )
        started = await rpc(ws, "terminal.start", {"request_id": payload["request_id"]})
        assert started["type"] == "terminal.start.ok"
        terminal = started["payload"]
        await asyncio.sleep(0.4)
        begin = time.monotonic()
        stopped = await asyncio.wait_for(rpc(ws, "terminal.stop", {"terminal_id": terminal["terminal_id"]}), timeout=10)
        elapsed = time.monotonic() - begin
        assert stopped["type"] == "terminal.stop.ok"
        assert stopped["payload"]["process_group_alive"] is False
        assert stopped["payload"]["leader_alive"] is False
        assert elapsed < 5, elapsed

        # The same start and stop intents return the recorded result without a second effect.
        started_again = await rpc(ws, "terminal.start", {"request_id": payload["request_id"]}, "start-again")
        assert started_again["type"] == "terminal.start.ok"
        assert started_again["payload"]["terminal_id"] == terminal["terminal_id"]
        stopped_again = await rpc(ws, "terminal.stop", {"terminal_id": terminal["terminal_id"]}, "stop-again")
        assert stopped_again["type"] == "terminal.stop.ok"
        assert stopped_again["payload"]["process_group_alive"] is False
        assert stopped_again["payload"] == stopped["payload"]

        outbox = await rpc(ws, "outbox.list")
        effects = {item["effect_type"]: item for item in outbox["payload"]["effects"]}
        assert effects["terminal.start"]["status"] == "succeeded"
        assert "terminal.stop" not in effects
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_terminal_records_reconcile_surviving_process_group(tmp_path):
    from openbrowser.broker.terminal import TerminalManager

    state = tmp_path / "terminals.json"

    async def emit(*args):
        return None

    manager = TerminalManager(emit, type("R", (), {"text": staticmethod(lambda value: value)})(), state_path=state)
    request = manager.request(
        {
            "argv": ["/bin/sh", "-c", "sleep 30"],
            "cwd": str(tmp_path),
            "env_keys": [],
            "provenance": {"kind": "test"},
            "timeout_seconds": 60,
        }
    )
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    assert state.exists()
    record = json.loads(state.read_text())["data"][terminal.terminal_id]
    assert record["pid"] == terminal.process.pid
    assert record["pgid"] == terminal.pgid
    assert record["process_start_time"] is not None

    restarted = TerminalManager(emit, type("R", (), {"text": staticmethod(lambda value: value)})(), state_path=state)
    changed = restarted.reconcile()
    assert [item["terminal_id"] for item in changed] == [terminal.terminal_id]
    assert changed[0]["status"] == "orphaned"
    try:
        os.killpg(terminal.pgid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    except PermissionError:
        alive = True
    assert alive is False


def _terminal_manager(tmp_path):
    from openbrowser.broker.terminal import TerminalManager

    async def emit(*args):
        return None

    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    return TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")


def _request_payload(argv, tmp_path):
    return {
        "argv": argv,
        "cwd": str(tmp_path),
        "env_keys": [],
        "provenance": {"kind": "test"},
        "timeout_seconds": 60,
    }


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), float("-inf"), "60", True])
def test_terminal_request_rejects_nonfinite_timeout(tmp_path, timeout):
    manager = _terminal_manager(tmp_path)
    payload = _request_payload(["/bin/sh", "-c", "true"], tmp_path)
    payload["timeout_seconds"] = timeout
    with pytest.raises(ValueError, match="finite number"):
        manager.request(payload)


def test_terminal_timeout_normalization_keeps_zero_unbounded_and_clamps_positive(tmp_path):
    manager = _terminal_manager(tmp_path)
    payload = _request_payload(["/bin/sh", "-c", "true"], tmp_path)
    payload["timeout_seconds"] = 0
    assert manager.request(payload).timeout_seconds == 0.0
    payload["timeout_seconds"] = 0.01
    assert manager.request(payload).timeout_seconds == 0.1
    payload["timeout_seconds"] = 99999
    assert manager.request(payload).timeout_seconds == 3600.0
    payload["timeout_seconds"] = -1
    with pytest.raises(ValueError, match="zero or a positive"):
        manager.request(payload)


@pytest.mark.asyncio
async def test_zero_timeout_terminal_has_no_timeout_task_and_stops_cleanly(tmp_path):
    from openbrowser.broker.terminal import process_group_alive

    manager = _terminal_manager(tmp_path)
    payload = _request_payload(["/bin/sh", "-c", "sleep 30"], tmp_path)
    payload["timeout_seconds"] = 0
    request = manager.request(payload)
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        assert terminal.timeout_task is None
        await asyncio.sleep(0.2)
        assert terminal.status == "running"
        result = await manager.stop(terminal.terminal_id)
        assert result["status"] == "exited"
        assert result["process_group_alive"] is False
        assert result["leader_alive"] is False
        assert process_group_alive(terminal.pgid) is False
    finally:
        await manager.shutdown()


def test_terminal_state_prunes_completed_objects_records_and_stop_results(tmp_path):
    from types import SimpleNamespace

    from openbrowser.broker.terminal import (
        MAX_STOP_RESULTS,
        MAX_TERMINAL_OBJECTS,
        MAX_TERMINAL_RECORDS,
    )

    manager = _terminal_manager(tmp_path)
    for index in range(MAX_TERMINAL_OBJECTS + 10):
        manager.terminals[f"terminal-{index}"] = SimpleNamespace(status="exited", started_at_ms=index)
    manager.terminals["terminal-active"] = SimpleNamespace(status="running", started_at_ms=0)
    for index in range(MAX_TERMINAL_RECORDS + 10):
        manager.records[f"record-{index}"] = {"updated_at_ms": index}
    for index in range(MAX_STOP_RESULTS + 10):
        manager.stop_results[f"stop-{index}"] = {"terminal_id": f"stop-{index}"}

    manager._prune_terminal_state()

    assert len(manager.terminals) == MAX_TERMINAL_OBJECTS
    assert "terminal-active" in manager.terminals
    assert len(manager.records) == MAX_TERMINAL_RECORDS
    assert len(manager.stop_results) == MAX_STOP_RESULTS
    assert "stop-0" not in manager.stop_results
    assert f"stop-{MAX_STOP_RESULTS + 9}" in manager.stop_results


def test_discard_request_removes_pending_request(tmp_path):
    manager = _terminal_manager(tmp_path)
    request = manager.request(_request_payload(["/bin/sh", "-c", "exit 0"], tmp_path))

    assert manager.discard_request(request.request_id) is True
    assert request.request_id not in manager.requests
    assert manager.discard_request(request.request_id) is False


@pytest.mark.asyncio
async def test_decide_emit_failure_leaves_request_undecided_and_start_blocked(tmp_path):
    from openbrowser.broker.terminal import TerminalManager

    class AuditFailure(RuntimeError):
        pass

    async def emit(event_type, payload):
        if event_type == "approval.decided":
            raise AuditFailure("audit append failed")

    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "exit 0"], tmp_path))

    with pytest.raises(AuditFailure):
        await manager.decide(request.request_id, request.command_hash, "approved")

    assert request.decision is None
    assert request.decided_at_ms is None
    with pytest.raises(PermissionError):
        await manager.start(request.request_id)

    async def emit_ok(event_type, payload):
        return None

    manager.emit = emit_ok
    decided = await manager.decide(request.request_id, request.command_hash, "approved")
    assert decided.decision == "approved"
    assert decided.decided_at_ms is not None


@pytest.mark.asyncio
async def test_terminal_env_keys_are_allowlisted_and_secret_not_inherited(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROWSER_TEST_SECRET", "must-not-leak-to-child")
    manager = _terminal_manager(tmp_path)
    payload = _request_payload(["/bin/sh", "-c", 'printf "%s" "$OPENBROWSER_TEST_SECRET"'], tmp_path)
    payload["env_keys"] = ["OPENBROWSER_TEST_SECRET"]
    with pytest.raises(ValueError, match="allowlisted"):
        manager.request(payload)
    payload["env_keys"] = []
    terminal = await manager.start_authorized(
        {
            **payload,
            "permission_mode": "full-access",
            "provenance": {"kind": "user"},
        },
        reason="test",
    )
    for _ in range(500):
        if terminal.status in ("exited", "failed"):
            break
        await asyncio.sleep(0.02)
    assert terminal.status in ("exited", "failed")
    assert "must-not-leak-to-child" not in terminal.output


@pytest.mark.parametrize("executable", ["/bin/sh", "sh"])
def test_terminal_executable_validation_accepts_absolute_path_and_path_command(tmp_path, executable):
    manager = _terminal_manager(tmp_path)
    request = manager.request(_request_payload([executable, "-c", "true"], tmp_path))
    assert request.argv[0] == executable


def test_terminal_executable_validation_accepts_executable_file(tmp_path):
    tool = tmp_path / "tool"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    manager = _terminal_manager(tmp_path)
    request = manager.request(_request_payload([str(tool)], tmp_path))
    assert request.argv[0] == str(tool)


@pytest.mark.parametrize(
    "executable",
    [
        "relative/tool",
        "../tool",
        "./tool",
        "/bin/./sh",
        "/bin/../bin/sh",
        "/definitely/missing/tool",
        "definitely-not-a-real-command",
    ],
)
def test_terminal_executable_validation_rejects_invalid_paths(tmp_path, executable):
    manager = _terminal_manager(tmp_path)
    with pytest.raises(ValueError):
        manager.request(_request_payload([executable], tmp_path))


def test_terminal_executable_validation_rejects_non_executable_file(tmp_path):
    tool = tmp_path / "tool"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o644)
    manager = _terminal_manager(tmp_path)
    with pytest.raises(ValueError):
        manager.request(_request_payload([str(tool)], tmp_path))


def test_terminal_executable_validation_rejects_existing_relative_path(tmp_path):
    tool = tmp_path / "tool"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    manager = _terminal_manager(tmp_path)
    with pytest.raises(ValueError):
        manager.request(_request_payload(["./tool"], tmp_path))


def test_process_group_alive_ignores_zombie_only_group():
    import subprocess

    import psutil

    from openbrowser.broker.terminal import process_group_alive

    proc = subprocess.Popen(["/bin/sh", "-c", "exit 0"], start_new_session=True)
    pid = proc.pid
    try:
        deadline = time.monotonic() + 30
        observed_exit = False
        while time.monotonic() < deadline:
            try:
                status = psutil.Process(pid).status()
            except psutil.NoSuchProcess:
                observed_exit = True
                break
            if status == psutil.STATUS_ZOMBIE:
                observed_exit = True
                break
            time.sleep(0.01)
        assert observed_exit, "spawned process did not exit"
        assert process_group_alive(pid) is False
    finally:
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)


LEADER_DEAD_CHILD_ALIVE = 'trap "" HUP; sleep 30 >/dev/null 2>&1 & exit 0'


def test_reconcile_refuses_to_signal_live_leader_with_mismatched_identity(tmp_path):
    import subprocess
    import sys

    from openbrowser.broker.terminal import TerminalManager, process_alive, process_group_alive

    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        state = tmp_path / "terminals.json"
        state.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "data": {
                        "terminal": {
                            "terminal_id": "terminal",
                            "request_id": "request",
                            "pid": process.pid,
                            "pgid": process.pid,
                            "process_start_time": 1.0,
                            "argv": ["sleep", "30"],
                            "cwd": str(tmp_path),
                            "status": "running",
                            "started_at_ms": 1,
                            "updated_at_ms": 1,
                        }
                    },
                }
            )
        )
        manager = TerminalManager(
            lambda *args: None, type("R", (), {"text": staticmethod(lambda value: value)})(), state_path=state
        )

        changed = manager.reconcile()

        assert [item["terminal_id"] for item in changed] == ["terminal"]
        assert changed[0]["status"] == "orphaned"
        assert "identity mismatch" in changed[0]["error"]
        assert changed[0]["ownership"] == "leader_identity_mismatch"
        assert changed[0]["leader_alive"] is True
        assert changed[0]["process_group_alive"] is True
        assert changed[0]["escaped_processes_alive"] is False
        assert process_alive(process.pid) is True
        assert process_group_alive(process.pid) is True
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


@pytest.mark.asyncio
async def test_stop_terminates_process_group_when_leader_exits_first(tmp_path):
    import asyncio

    from openbrowser.broker.terminal import process_group_alive

    manager = _terminal_manager(tmp_path)
    request = manager.request(_request_payload(["/bin/sh", "-c", LEADER_DEAD_CHILD_ALIVE], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(200):
            if terminal.process.poll() is not None:
                break
            await asyncio.sleep(0.01)
        assert terminal.process.poll() is not None
        assert process_group_alive(terminal.pgid) is True
        await asyncio.sleep(0.2)
        assert terminal.status == "running"

        result = await manager.stop(terminal.terminal_id)

        assert result["status"] == "exited"
        assert result["ownership"] == "owned_group"
        assert result["process_group_alive"] is False
        assert result["leader_alive"] is False
        assert result["escaped_processes_alive"] is False
        assert process_group_alive(terminal.pgid) is False
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_reconcile_terminates_process_group_when_leader_exits_first(tmp_path):
    import asyncio

    from openbrowser.broker.terminal import TerminalManager, process_group_alive

    state = tmp_path / "terminals.json"
    manager = _terminal_manager(tmp_path)
    request = manager.request(_request_payload(["/bin/sh", "-c", LEADER_DEAD_CHILD_ALIVE], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    for _ in range(200):
        if terminal.process.poll() is not None:
            break
        await asyncio.sleep(0.01)
    assert terminal.process.poll() is not None
    assert process_group_alive(terminal.pgid) is True

    for task in (terminal.reader_task, terminal.timeout_task):
        if task is not None:
            task.cancel()
    for task in (terminal.reader_task, terminal.timeout_task):
        if task is not None:
            with contextlib.suppress(BaseException):
                await task

    restarted = TerminalManager(
        manager.emit,
        manager.redactor,
        state_path=state,
    )
    changed = restarted.reconcile()

    assert [item["terminal_id"] for item in changed] == [terminal.terminal_id]
    record = changed[0]
    assert record["status"] == "orphaned"
    assert record["ownership"] == "owned_group"
    assert record["process_group_alive"] is False
    assert record["leader_alive"] is False
    assert record["escaped_processes_alive"] is False
    assert process_group_alive(terminal.pgid) is False


@pytest.mark.asyncio
async def test_stop_does_not_signal_reused_process_group_after_normal_exit(tmp_path):
    import asyncio
    import subprocess
    import sys

    from openbrowser.broker.terminal import process_alive

    manager = _terminal_manager(tmp_path)
    request = manager.request(_request_payload(["/bin/sh", "-c", "exit 0"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    for _ in range(200):
        if terminal.status == "exited":
            break
        await asyncio.sleep(0.01)
    assert terminal.status == "exited"

    unrelated = await asyncio.to_thread(
        subprocess.Popen,
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        terminal.pgid = unrelated.pid
        result = await manager.stop(terminal.terminal_id)
        assert result["status"] == "exited"
        assert result["ownership"] == "reused_or_unowned_group"
        assert result["process_group_alive"] is True
        assert result["escaped_processes_alive"] is False
        assert process_alive(unrelated.pid) is True
    finally:
        unrelated.terminate()
        try:
            unrelated.wait(timeout=5)
        except subprocess.TimeoutExpired:
            unrelated.kill()
            unrelated.wait(timeout=5)
        await manager.shutdown()


@pytest.mark.asyncio
async def test_start_uses_child_session_pgid_when_leader_exits_immediately(tmp_path, monkeypatch):
    from openbrowser.broker import terminal as terminal_module
    from openbrowser.broker.terminal import TerminalManager

    def missing_group(pid):
        raise ProcessLookupError(pid)

    events = []

    async def emit(event_type, payload):
        events.append(event_type)

    monkeypatch.setattr(terminal_module.os, "getpgid", missing_group)
    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf hi"], tmp_path))
    request.decision = "approved"

    terminal = await manager.start(request.request_id)

    assert terminal.pgid == terminal.process.pid
    for _ in range(200):
        if terminal.status == "exited":
            break
        await asyncio.sleep(0.01)
    assert terminal.status == "exited"
    monkeypatch.undo()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_stop_emit_failure_returns_durable_result_with_audit_error(tmp_path):
    from openbrowser.broker.terminal import TerminalManager

    events = []

    async def emit(event_type, payload):
        events.append(event_type)
        if event_type == "terminal.stopped":
            raise RuntimeError("journal quota exceeded")

    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf hi"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    for _ in range(200):
        if terminal.status == "exited":
            break
        await asyncio.sleep(0.01)
    assert terminal.status == "exited"

    result = await manager.stop(terminal.terminal_id)

    assert result["status"] == "exited"
    assert result["output"] == "hi"
    assert "journal quota exceeded" in result["audit_error"]
    assert result["ownership"] == "group_dead"
    assert result["escaped_processes_alive"] is False
    assert events.count("terminal.stopped") == 1

    replay = await manager.stop(terminal.terminal_id)
    assert replay == result
    assert events.count("terminal.stopped") == 1


@pytest.mark.asyncio
async def test_stop_result_replay_after_restart_uses_versioned_0600_file(tmp_path):
    import stat

    from openbrowser.broker.terminal import TerminalManager

    class Redactor:
        @staticmethod
        def text(value):
            return value.replace("topsecret", "[redacted]")

    async def emit(event_type, payload):
        return None

    state = tmp_path / "terminals.json"
    manager = TerminalManager(emit, Redactor(), state_path=state)
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf topsecret; sleep 30"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    for _ in range(300):
        if terminal.output:
            break
        await asyncio.sleep(0.01)
    assert terminal.output
    first = await manager.stop(terminal.terminal_id)

    assert first["output"] == "[redacted]"
    assert "topsecret" not in first["output"]
    results_path = tmp_path / "terminal-results.json"
    raw = json.loads(results_path.read_text())
    assert raw["schema_version"] == 1
    assert raw["data"][terminal.terminal_id] == first
    assert stat.S_IMODE(results_path.stat().st_mode) == 0o600

    restarted = TerminalManager(emit, Redactor(), state_path=state)
    replay = await restarted.stop(terminal.terminal_id)
    assert replay == first
    with pytest.raises(ValueError, match="unknown terminal"):
        await restarted.stop("missing-terminal")


@pytest.mark.asyncio
async def test_reader_output_audit_failure_marks_failed_and_kills_owned_group(tmp_path):
    from openbrowser.broker.terminal import TerminalManager, process_alive

    events = []

    async def emit(event_type, payload):
        events.append(event_type)
        if event_type == "terminal.output":
            raise RuntimeError("journal quota exceeded")

    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf hello; sleep 30"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.audit_failed and terminal.reader_task is not None and terminal.reader_task.done():
                break
            await asyncio.sleep(0.01)
        assert terminal.audit_failed is True
        assert terminal.status == "failed"
        assert "journal quota exceeded" in terminal.audit_error
        assert terminal.reader_task is not None
        assert terminal.reader_task.done()
        assert terminal.reader_task.exception() is None
        assert process_alive(terminal.process.pid) is False
        assert "terminal.exited" not in events

        result = await manager.stop(terminal.terminal_id)
        assert result["status"] == "failed"
        assert result["process_group_alive"] is False
        assert result["leader_alive"] is False
        assert result["output"] == "hello"
        assert "journal quota exceeded" in result["audit_error"]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_reader_exited_audit_failure_marks_failed(tmp_path):
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        if event_type == "terminal.exited":
            raise RuntimeError("audit append failed")

    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf done"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.reader_task is not None and terminal.reader_task.done():
                break
            await asyncio.sleep(0.01)
        assert terminal.reader_task is not None
        assert terminal.reader_task.done()
        assert terminal.reader_task.exception() is None
        assert terminal.status == "failed"
        assert terminal.audit_error == "audit append failed"

        result = await manager.stop(terminal.terminal_id)
        assert result["status"] == "failed"
        assert result["exit_code"] == 0
        assert result["audit_error"] == "audit append failed"
        assert result["process_group_alive"] is False
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_stop_refuses_to_signal_live_leader_with_mismatched_identity(tmp_path):
    import sys

    from openbrowser.broker.terminal import process_alive, process_group_alive

    manager = _terminal_manager(tmp_path)
    script = (
        "import signal, time; signal.signal(signal.SIGHUP, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)"
    )
    request = manager.request(_request_payload([sys.executable, "-c", script], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if "ready" in terminal.output:
                break
            await asyncio.sleep(0.01)
        assert "ready" in terminal.output
        for task in (terminal.reader_task, terminal.timeout_task):
            if task is not None:
                task.cancel()
        for task in (terminal.reader_task, terminal.timeout_task):
            if task is not None:
                with contextlib.suppress(BaseException):
                    await task
        terminal.process_start_time = 1.0

        result = await manager.stop(terminal.terminal_id)

        assert result["ownership"] == "leader_identity_mismatch"
        assert result["leader_alive"] is True
        assert result["process_group_alive"] is True
        assert result["escaped_processes_alive"] is False
        assert process_alive(terminal.process.pid) is True
        assert process_group_alive(terminal.pgid) is True
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(terminal.pgid, 9)
        await manager.shutdown()


@pytest.mark.asyncio
async def test_stop_reaps_observed_setsid_escape(tmp_path):
    import shlex
    import sys

    from openbrowser.broker.terminal import process_alive

    manager = _terminal_manager(tmp_path)
    pid_path = tmp_path / "escaped.pid"
    tmp_pid = f"{pid_path}.tmp"
    child_code = (
        f"import os, time; os.setsid(); "
        f"f = open({tmp_pid!r}, 'w'); f.write(str(os.getpid())); f.close(); "
        f"os.replace({tmp_pid!r}, {str(pid_path)!r}); time.sleep(30)"
    )
    script = f"{shlex.quote(sys.executable)} -c {shlex.quote(child_code)} & wait"
    request = manager.request(_request_payload(["/bin/sh", "-c", script], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    child_pid = None
    try:
        for _ in range(300):
            if pid_path.exists():
                text = pid_path.read_text().strip()
                if text.isdigit():
                    child_pid = int(text)
                    break
            await asyncio.sleep(0.01)
        assert child_pid is not None
        for _ in range(300):
            if child_pid in terminal.known_processes:
                break
            await asyncio.sleep(0.01)
        assert child_pid in terminal.known_processes
        assert os.getpgid(child_pid) != terminal.pgid

        result = await manager.stop(terminal.terminal_id)

        assert result["status"] == "exited"
        assert result["process_group_alive"] is False
        assert result["escaped_processes_alive"] is False
        assert process_alive(child_pid) is False
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        record = json.loads((tmp_path / "terminals.json").read_text())["data"][terminal.terminal_id]
        assert any(entry["pid"] == child_pid for entry in record["known_processes"])
    finally:
        if child_pid is not None and process_alive(child_pid):
            with contextlib.suppress(OSError):
                os.kill(child_pid, 9)
        await manager.shutdown()


def test_terminal_state_and_results_reject_future_schema_versions(tmp_path):
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    state = tmp_path / "terminals.json"
    state.write_text(json.dumps({"schema_version": 2, "data": {}}))
    with pytest.raises(RuntimeError, match="unsupported state schema version"):
        TerminalManager(emit, redactor, state_path=state)

    state.write_text(json.dumps({"schema_version": 1, "data": {}}))
    (tmp_path / "terminal-results.json").write_text(json.dumps({"schema_version": 2, "data": {}}))
    with pytest.raises(RuntimeError, match="unsupported state schema version"):
        TerminalManager(emit, redactor, state_path=state)


@pytest.mark.asyncio
async def test_stop_control_lane_survives_streaming_and_stop_audit_outage(tmp_path):
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        if event_type in ("terminal.output", "terminal.stopped"):
            raise RuntimeError("journal quota exceeded")

    redactor = type("R", (), {"text": staticmethod(lambda value: value)})()
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf control-lane; sleep 30"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.audit_failed:
                break
            await asyncio.sleep(0.01)
        assert terminal.audit_failed is True

        result = await manager.stop(terminal.terminal_id)

        assert result["status"] == "failed"
        assert result["output"] == "control-lane"
        assert result["process_group_alive"] is False
        assert result["leader_alive"] is False
        assert "journal quota exceeded" in result["audit_error"]
        assert await manager.stop(terminal.terminal_id) == result
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_reconcile_reaps_observed_setsid_escape_after_restart(tmp_path):
    import shlex
    import sys

    from openbrowser.broker.terminal import TerminalManager, process_alive

    manager = _terminal_manager(tmp_path)
    pid_path = tmp_path / "reconciled-escape.pid"
    tmp_pid = f"{pid_path}.tmp"
    child_code = (
        f"import os, time; os.setsid(); "
        f"f = open({tmp_pid!r}, 'w'); f.write(str(os.getpid())); f.close(); "
        f"os.replace({tmp_pid!r}, {str(pid_path)!r}); time.sleep(30)"
    )
    script = f"{shlex.quote(sys.executable)} -c {shlex.quote(child_code)} & wait"
    request = manager.request(_request_payload(["/bin/sh", "-c", script], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    child_pid = None
    try:
        for _ in range(300):
            if pid_path.exists():
                text = pid_path.read_text().strip()
                if text.isdigit():
                    child_pid = int(text)
                    break
            await asyncio.sleep(0.01)
        assert child_pid is not None
        for _ in range(300):
            if child_pid in terminal.known_processes:
                break
            await asyncio.sleep(0.01)
        assert child_pid in terminal.known_processes

        for task in (terminal.reader_task, terminal.timeout_task):
            if task is not None:
                task.cancel()
        for task in (terminal.reader_task, terminal.timeout_task):
            if task is not None:
                with contextlib.suppress(BaseException):
                    await task

        restarted = TerminalManager(manager.emit, manager.redactor, state_path=tmp_path / "terminals.json")
        changed = restarted.reconcile()

        assert [item["terminal_id"] for item in changed] == [terminal.terminal_id]
        assert changed[0]["status"] == "orphaned"
        assert changed[0]["process_group_alive"] is False
        assert changed[0]["leader_alive"] is False
        assert changed[0]["escaped_processes_alive"] is False
        assert process_alive(child_pid) is False
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        if child_pid is not None and process_alive(child_pid):
            with contextlib.suppress(OSError):
                os.kill(child_pid, 9)
        await manager.shutdown()


@pytest.mark.asyncio
async def test_stop_output_is_bounded_and_replay_identical(tmp_path):
    from openbrowser.broker.protocol import MAX_MESSAGE_BYTES, canonical

    server, task, port, secret = await start_broker(tmp_path)
    try:
        ws = await connect(port)
        await pair(ws, secret)
        await rpc(
            ws,
            "selection.set",
            {"harness_id": "local-terminal", "model_id": "none", "effort_id": "fixed", "permission_mode": "supervised"},
        )
        request = await rpc(
            ws,
            "terminal.request",
            {
                "argv": ["/bin/sh", "-c", "head -c 300000 /dev/zero"],
                "cwd": str(tmp_path),
                "env_keys": [],
                "provenance": {"kind": "test"},
                "timeout_seconds": 60,
            },
        )
        payload = request["payload"]
        await rpc(
            ws,
            "approval.decide",
            {"request_id": payload["request_id"], "command_hash": payload["command_hash"], "decision": "approved"},
        )
        started = await rpc(ws, "terminal.start", {"request_id": payload["request_id"]})
        exit_deadline = time.monotonic() + 180
        while time.monotonic() < exit_deadline:
            listing = await rpc(ws, "terminal.list", {})
            current = next(
                item
                for item in listing["payload"]["terminals"]
                if item["terminal_id"] == started["payload"]["terminal_id"]
            )
            if current["status"] in ("exited", "failed"):
                break
            await asyncio.sleep(0.1)
        stopped = await rpc(ws, "terminal.stop", {"terminal_id": started["payload"]["terminal_id"]})
        assert stopped["type"] == "terminal.stop.ok"
        result = stopped["payload"]
        assert result["output_truncated"] is True
        assert result["output_bytes"] >= 300_000
        assert len(canonical(result).encode("utf-8")) <= MAX_MESSAGE_BYTES
        replay = await rpc(ws, "terminal.stop", {"terminal_id": started["payload"]["terminal_id"]}, "stop-replay")
        assert replay["payload"] == result
        await ws.close()
    finally:
        await stop_broker(server, task)


@pytest.mark.asyncio
async def test_natural_leader_exit_reaps_observed_setsid_child(tmp_path):
    import shlex
    import sys

    from openbrowser.broker.terminal import process_alive

    manager = _terminal_manager(tmp_path)
    pid_path = tmp_path / "natural-escape.pid"
    tmp_pid = f"{pid_path}.tmp"
    child_code = (
        f"import os, time; os.setsid(); "
        f"f = open({tmp_pid!r}, 'w'); f.write(str(os.getpid())); f.close(); "
        f"os.replace({tmp_pid!r}, {str(pid_path)!r}); time.sleep(30)"
    )
    script = f"{shlex.quote(sys.executable)} -c {shlex.quote(child_code)} >/dev/null 2>&1 & sleep 1"
    request = manager.request(_request_payload(["/bin/sh", "-c", script], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    child_pid = None
    try:
        for _ in range(300):
            if pid_path.exists():
                text = pid_path.read_text().strip()
                if text.isdigit():
                    child_pid = int(text)
                    break
            await asyncio.sleep(0.01)
        assert child_pid is not None
        for _ in range(300):
            if child_pid in terminal.known_processes:
                break
            await asyncio.sleep(0.01)
        assert child_pid in terminal.known_processes
        for _ in range(500):
            if terminal.status in ("exited", "orphaned", "failed"):
                break
            await asyncio.sleep(0.01)
        assert terminal.status == "orphaned"
        assert terminal.escaped_processes_alive is False
        assert process_alive(child_pid) is False
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        if child_pid is not None and process_alive(child_pid):
            os.kill(child_pid, 9)
        await manager.shutdown()


@pytest.mark.asyncio
async def test_concurrent_approval_decisions_have_one_winner(tmp_path):
    manager = _terminal_manager(tmp_path)
    request = manager.request(_request_payload(["/bin/echo", "approval"], tmp_path))
    results = await asyncio.gather(
        manager.decide(request.request_id, request.command_hash, "approved"),
        manager.decide(request.request_id, request.command_hash, "declined"),
        return_exceptions=True,
    )
    assert sum(not isinstance(result, Exception) for result in results) == 1
    assert sum(isinstance(result, ValueError) for result in results) == 1
    assert request.decision in ("approved", "declined")
    await manager.shutdown()


@pytest.mark.asyncio
async def test_stop_reaps_sigterm_ignoring_tree_within_slo(tmp_path):
    import shlex
    import sys

    from openbrowser.broker.terminal import process_alive

    manager = _terminal_manager(tmp_path)
    child_code = "import os, signal, time; os.setsid(); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    script = f"trap '' TERM; {shlex.quote(sys.executable)} -c {shlex.quote(child_code)} & wait"
    request = manager.request(_request_payload(["/bin/sh", "-c", script], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.known_processes:
                break
            await asyncio.sleep(0.01)
        result = await manager.stop(terminal.terminal_id)
        assert result["process_group_alive"] is False
        assert result["escaped_processes_alive"] is False
        assert result["stop_duration_ms"] < 5000
        assert result["reap_duration_ms"] < 5000
        assert result["process_start_time"] is not None
        for pid, start in terminal.known_processes.items():
            assert not process_alive(pid) or manager._process_start_time(pid) != start
    finally:
        await manager.shutdown()


def test_process_group_liveness_waits_for_slow_zombie_confirmation(monkeypatch):
    from openbrowser.broker import terminal as terminal_module

    def slow_ps(*args, **kwargs):
        if kwargs.get("timeout", 0) < 1.0:
            raise terminal_module.subprocess.TimeoutExpired(args[0], kwargs["timeout"])
        return terminal_module.subprocess.CompletedProcess(args[0], 0, stdout="4242 Z\n", stderr="")

    def deny_killpg(pgid, signal_number):
        raise PermissionError(pgid)

    monkeypatch.setattr(terminal_module.subprocess, "run", slow_ps)
    monkeypatch.setattr(terminal_module.psutil, "process_iter", lambda *args, **kwargs: [])
    monkeypatch.setattr(terminal_module.os, "killpg", deny_killpg)

    assert terminal_module.process_group_alive(4242) is False


@pytest.mark.asyncio
async def test_start_failure_kills_spawned_process(tmp_path):
    from openbrowser.broker.terminal import process_alive, process_group_alive

    manager = _terminal_manager(tmp_path)
    captured = {}
    original = manager._record

    def fail_record(terminal, status):
        captured["terminal"] = terminal
        raise OSError("record failed")

    manager._record = fail_record
    request = manager.request(_request_payload(["/bin/sh", "-c", "sleep 30"], tmp_path))
    request.decision = "approved"
    try:
        with pytest.raises(OSError, match="record failed"):
            await manager.start(request.request_id)
        terminal = captured["terminal"]
        assert terminal.terminal_id not in manager.terminals
        assert process_alive(terminal.process.pid) is False
        assert process_group_alive(terminal.pgid) is False
    finally:
        manager._record = original
        await manager.shutdown()


@pytest.mark.asyncio
async def test_corrupt_terminal_state_fails_startup(tmp_path):
    from openbrowser.broker.terminal import TerminalManager

    state = tmp_path / "terminals.json"
    state.write_text("{not json")
    with pytest.raises(RuntimeError, match="malformed terminal state"):
        TerminalManager(
            lambda *args: None,
            type("R", (), {"text": staticmethod(lambda value: value)})(),
            state_path=state,
        )


@pytest.mark.asyncio
async def test_stop_marks_orphaned_when_escaped_process_survives(tmp_path):
    manager = _terminal_manager(tmp_path)
    request = manager.request(_request_payload(["/bin/sh", "-c", "sleep 30"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    manager._reap_escaped_processes = lambda known, leader: True
    try:
        result = await manager.stop(terminal.terminal_id)
        assert result["escaped_processes_alive"] is True
        assert result["status"] == "orphaned"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_idle_split_secret_is_redacted_across_chunks(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    events = []

    async def emit(event_type, payload):
        events.append((event_type, payload))

    redactor = Redactor()
    redactor.add_secret("topsecret")
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf top; sleep 0.5; printf secret"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        streamed = "".join(str(payload.get("data", "")) for event, payload in events if event == "terminal.output")
        assert terminal.output == "[REDACTED]"
        assert "topsecret" not in streamed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_real_redactor_streams_benign_output_before_exit(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf hello; sleep 30"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.output:
                break
            await asyncio.sleep(0.01)
        assert terminal.output == "hello"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_overlapping_secret_prefixes_do_not_split_complete_secret(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    events = []

    async def emit(event_type, payload):
        events.append((event_type, payload))

    redactor = Redactor()
    redactor.add_secret("topsecret")
    redactor.add_secret("secretary")
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf xxtopsecret; sleep 0.5; printf yy"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        streamed = "".join(str(payload.get("data", "")) for event, payload in events if event == "terminal.output")
        assert terminal.output == "xx[REDACTED]yy"
        assert "topsecret" not in streamed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_split_jwt_marker_is_redacted(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    request = manager.request(
        _request_payload(
            ["/bin/sh", "-c", "printf e; sleep 0.5; printf '%s' 'yJabcdefghijk.eyJabcdefghijk.abcdefghijk'"],
            tmp_path,
        )
    )
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert terminal.output.endswith("[REDACTED_JWT]")
        assert "eyJ" not in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_split_private_key_marker_is_redacted(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = (
        "printf '%s' '--'; sleep 0.5; printf '%s\\n' '---BEGIN PRIVATE KEY-----' 'abc' '-----END PRIVATE KEY-----'"
    )
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert terminal.output.strip() == "[REDACTED_PRIVATE_KEY]"
        assert "PRIVATE KEY" not in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_variable_length_token_extension_is_redacted(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    events = []

    async def emit(event_type, payload):
        events.append((event_type, payload))

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    request = manager.request(
        _request_payload(
            ["/bin/sh", "-c", "printf 'sk-abcdefghijklmnop'; sleep 0.5; printf '1234'"],
            tmp_path,
        )
    )
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        streamed = "".join(str(payload.get("data", "")) for event, payload in events if event == "terminal.output")
        assert terminal.output == "[REDACTED_API_KEY]"
        assert "1234" not in streamed
    finally:
        await manager.shutdown()


def test_streaming_redaction_matches_one_shot_at_every_split():
    from openbrowser.broker.redaction import Redactor

    def stream(redactor, chunks):
        buffer = ""
        output = ""
        for chunk in chunks:
            buffer += chunk
            cut = redactor.safe_prefix_length(buffer)
            output += redactor.text(buffer[:cut])
            buffer = buffer[cut:]
        return output + redactor.text(buffer)

    cases = [
        (["topsecret", "secretary"], "xxtopsecretyy"),
        (["topsecret"], "xx topxxsecret yy topsecret"),
        ([], "e" + "yJabcdefghijk.eyJabcdefghijk.abcdefghijk"),
        ([], "--" + "---BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----"),
        ([], "sk-abcdefghijklmnop" + "1234"),
        ([], "sk-abcdefghijklmno" + "p"),
        ([], "ghp_abcdefghijklmnopqrst" + "EXTRA"),
        ([], "AKIAABCDEFGHIJKLMNOP" + "EXTRA"),
        ([], "Bearer abcdefghijklmnop" + "EXTRA"),
        ([], "xoxb-abcdefghij" + "EXTRA"),
        ([], "AIzaabcdefghijklmnopqrst" + "EXTRA"),
        ([], "github_pat_abcdefghijklmnopqrst" + "EXTRA"),
        ([], "Bearer AKIAABCDEFGHIJKLMNOPBearer abcdefghijklmnoe"),
        ([], "Bearer AKIAABCDEFGHIJKLMNOPBearer abcdefghijklmnoe trailing"),
        ([], "-----BEGIN PRIVATE KEY-----\nSECRET MATERIAL"),
        (["topsecret"], "topsecret"),
        (["topsecret"], "topsecrettop"),
    ]
    for secrets, text in cases:
        redactor = Redactor()
        for secret in secrets:
            redactor.add_secret(secret)
        expected = redactor.text(text)
        for split in range(len(text) + 1):
            assert stream(redactor, [text[:split], text[split:]]) == expected


@pytest.mark.asyncio
async def test_redaction_created_bearer_boundary_is_redacted(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    events = []

    async def emit(event_type, payload):
        events.append((event_type, payload))

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = "printf '%s' 'Bearer AKIAABCDEFGHIJKLMNOPBearer abcdefghijklmnoe'"
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        exit_deadline = time.monotonic() + 30
        while time.monotonic() < exit_deadline:
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        streamed = "".join(str(payload.get("data", "")) for event, payload in events if event == "terminal.output")
        assert terminal.output == "Bearer [REDACTED_AWS_KEY]Bearer [REDACTED]"
        assert "abcdefghijklmnoe" not in streamed
    finally:
        await manager.shutdown()


def _block_until_child_exits_or_timeout(terminal, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and terminal.process.poll() is None:
        time.sleep(0.005)


def test_fast_exit_output_survives_reader_starting_after_exit(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def scenario():
        for attempt in range(3):
            events = []

            async def emit(event_type, payload, events=events):
                events.append((event_type, payload))

            manager = TerminalManager(emit, Redactor(), state_path=tmp_path / f"terminals-{attempt}.json")
            request = manager.request(_request_payload(["/bin/sh", "-c", "printf '%s' fast-exit-output"], tmp_path))
            request.decision = "approved"
            terminal = await manager.start(request.request_id)
            try:
                # Keep the event loop blocked so the reader cannot start yet. When the
                # manager holds the slave fd open the child stays in exit until the
                # reader drains the PTY; when the slave fd is closed early the child
                # exits and macOS discards the unread output. The wait is bounded
                # because the fixed code never lets the child finish while blocked.
                _block_until_child_exits_or_timeout(terminal, 3)
                exit_deadline = time.monotonic() + 10
                while time.monotonic() < exit_deadline:
                    if terminal.status in {"exited", "failed", "orphaned"}:
                        break
                    await asyncio.sleep(0.01)
                streamed = "".join(
                    str(payload.get("data", "")) for event, payload in events if event == "terminal.output"
                )
                assert terminal.status == "exited", attempt
                assert terminal.output == "fast-exit-output", attempt
                assert "fast-exit-output" in streamed, attempt
            finally:
                await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_benign_certificate_marker_streams_before_exit(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    request = manager.request(
        _request_payload(
            ["/bin/sh", "-c", "printf '%s' '-----BEGIN CERTIFICATE-----'; sleep 30"],
            tmp_path,
        )
    )
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.output:
                break
            await asyncio.sleep(0.01)
        assert terminal.output == "-----BEGIN CERTIFICATE-----"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_private_key_after_benign_header_is_redacted(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = (
        "printf '%s' '-----BEGIN CERTIFICATE-----'; sleep 0.5; "
        "printf '%s\n' 'BEGIN PRIVATE KEY-----' 'SECRET MATERIAL' '-----END PRIVATE KEY-----'"
    )
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert terminal.output.startswith("-----BEGIN CERTIFICATE-----")
        assert "[REDACTED_PRIVATE_KEY]" in terminal.output
        assert "SECRET MATERIAL" not in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_redaction_created_bearer_growth_is_redacted(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    events = []

    async def emit(event_type, payload):
        events.append((event_type, payload))

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = "printf '%s' 'Bearer AKIAABCDEFGHIJKLMNOPBearer abcdefghijklmnoo'; sleep 0.5; printf X"
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        streamed = "".join(str(payload.get("data", "")) for event, payload in events if event == "terminal.output")
        assert terminal.output == "Bearer [REDACTED_AWS_KEY]Bearer [REDACTED]"
        assert "abcdefghijklmnooX" not in streamed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_benign_header_with_digits_streams_before_exit(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    request = manager.request(
        _request_payload(
            ["/bin/sh", "-c", "printf '%s' '-----BEGIN X509 CRL-----'; sleep 30"],
            tmp_path,
        )
    )
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.output:
                break
            await asyncio.sleep(0.01)
        assert terminal.output == "-----BEGIN X509 CRL-----"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_private_key_carry_survives_split_begin_prefix(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = (
        "printf '%s' '-----BEGIN CERTIFICATE-----'; sleep 0.2; printf B; sleep 0.2; "
        "printf '%s\n' 'EGIN PRIVATE KEY-----' 'SECRET MATERIAL' '-----END PRIVATE KEY-----'"
    )
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert terminal.output.startswith("-----BEGIN CERTIFICATE-----")
        assert "[REDACTED_PRIVATE_KEY]" in terminal.output
        assert "SECRET MATERIAL" not in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_full_private_key_after_benign_header_streams_remainder(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = (
        "printf '%s' '-----BEGIN CERTIFICATE-----'; sleep 0.3; "
        "printf '%s\n' '-----BEGIN PRIVATE KEY-----' 'SECRET' '-----END PRIVATE KEY-----' 'AFTER'; "
        "sleep 30"
    )
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if "AFTER" in terminal.output:
                break
            await asyncio.sleep(0.01)
        assert "AFTER" in terminal.output
        assert "SECRET" not in terminal.output
        assert "[REDACTED_PRIVATE_KEY]" in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_literal_marker_text_streams_before_exit(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf '%s' 'hello [REDACTED]'; sleep 30"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.output:
                break
            await asyncio.sleep(0.01)
        assert terminal.output == "hello [REDACTED]"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_fixed_aws_key_streams_before_exit(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    request = manager.request(
        _request_payload(
            ["/bin/sh", "-c", "printf '%s' 'key AKIAABCDEFGHIJKLMNOP'; sleep 30"],
            tmp_path,
        )
    )
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(300):
            if terminal.output:
                break
            await asyncio.sleep(0.01)
        assert terminal.output == "key [REDACTED_AWS_KEY]"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_short_literal_prefix_is_carried_without_full_secret(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    events = []

    async def emit(event_type, payload):
        events.append((event_type, payload))

    redactor = Redactor()
    redactor.add_secret("ksecret")
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf k; sleep 0.5; printf secret"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        streamed = "".join(str(payload.get("data", "")) for event, payload in events if event == "terminal.output")
        assert terminal.output == "k[REDACTED]"
        assert "ksecret" not in streamed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_short_pattern_prefix_is_carried_without_full_token(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    events = []

    async def emit(event_type, payload):
        events.append((event_type, payload))

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    request = manager.request(
        _request_payload(
            ["/bin/sh", "-c", "printf s; sleep 0.5; printf 'k-abcdefghijklmnop'"],
            tmp_path,
        )
    )
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        streamed = "".join(str(payload.get("data", "")) for event, payload in events if event == "terminal.output")
        assert terminal.output == "s[REDACTED_API_KEY]"
        assert "sk-abcdefghijklmnop" not in streamed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_unterminated_private_key_is_redacted_at_exit(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = "printf '%s' '-----BEGIN PRIVATE KEY-----'; sleep 0.2; printf '%s' 'SECRET MATERIAL'"
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert terminal.output == "[REDACTED_PRIVATE_KEY]"
        assert "SECRET MATERIAL" not in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_short_carry_does_not_expose_secret_spanning_boundary(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    redactor = Redactor()
    redactor.add_secret("abXD")
    redactor.add_secret("bCDE")
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(_request_payload(["/bin/sh", "-c", "printf ab; sleep 0.3; printf CDE"], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert "bCDE" not in terminal.output
        assert "abXD" not in terminal.output
        assert "[REDACTED]" in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_short_pattern_carry_does_not_expose_token_spanning_boundary(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    redactor = Redactor()
    redactor.add_secret("sAXYZ")
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    request = manager.request(
        _request_payload(
            ["/bin/sh", "-c", "printf sA; sleep 0.3; printf 'KIAABCDEFGHIJKLMNOP'"],
            tmp_path,
        )
    )
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert "KIAABCDEFGHIJKLMNOP" not in terminal.output
        assert "sAXYZ" not in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_private_key_tail_preserves_output_after_end(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    script = (
        "import sys,time; "
        "sys.stdout.write('-----BEGIN CERTIFICATE-----'); sys.stdout.flush(); time.sleep(0.2); "
        "sys.stdout.write('-----BEGIN PRIVATE KEY-----'); sys.stdout.flush(); time.sleep(0.2); "
        "sys.stdout.write('SECRET'); sys.stdout.flush(); time.sleep(0.2); "
        "sys.stdout.write('-----END PRIVATE KEY-----\\n' + 'A' * 1000 + 'AFTER'); sys.stdout.flush(); "
        "time.sleep(30)"
    )
    request = manager.request(_request_payload([sys.executable, "-c", script], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(1000):
            if "A" * 1000 + "AFTER" in terminal.output:
                break
            await asyncio.sleep(0.01)
        assert "A" * 1000 + "AFTER" in terminal.output
        assert "SECRET" not in terminal.output
    finally:
        await manager.shutdown()


def test_private_key_cap_preserves_complete_suffix(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import openbrowser.broker.terminal as terminal_module
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    monkeypatch.setattr(terminal_module, "MAX_REDACTION_BUFFER", 1024)
    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    terminal = SimpleNamespace(
        redaction_buffer="-----BEGIN PRIVATE KEY-----" + "A" * 1010,
        redaction_carry="",
        secret_carry="",
        redaction_private_key=False,
        redaction_sentinel="",
    )
    output = manager._emit_safe(terminal, "-----END PRIVATE KEY-----\nAFTER")

    assert "AFTER" in output
    assert "[REDACTED_PRIVATE_KEY]" in output


@pytest.mark.asyncio
async def test_short_carry_preserves_new_partial_secret(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    redactor = Redactor()
    redactor.add_secret("secret")
    manager = TerminalManager(emit, redactor, state_path=tmp_path / "terminals.json")
    command = "printf s; sleep 0.3; printf xxsec; sleep 0.3; printf ret"
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert "secret" not in terminal.output
        assert terminal.output.startswith("sxx")
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_short_pattern_carry_preserves_new_partial_token(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = "printf s; sleep 0.3; printf xxsk-abcdefghij; sleep 0.3; printf klmnop"
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert "sk-abcdefghijklmnop" not in terminal.output
    finally:
        await manager.shutdown()


def test_fake_end_marker_does_not_disable_tail_cap(tmp_path):
    from types import SimpleNamespace

    import openbrowser.broker.terminal as terminal_module
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    terminal = SimpleNamespace(
        redaction_buffer="",
        redaction_carry="",
        secret_carry="",
        redaction_private_key=True,
        redaction_sentinel="",
    )
    manager._redact_stream(terminal, "-----END")
    for _ in range(10):
        manager._redact_stream(terminal, "A" * 100_000)

    assert len(terminal.redaction_buffer) <= terminal_module.MAX_PRIVATE_KEY_END_TAIL


@pytest.mark.asyncio
async def test_coalesced_benign_header_and_begin_prefix(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    barrier = tmp_path / "first-chunk-processed"
    script = (
        "import os, time\n"
        "os.write(1, b'-----BEGIN CERTIFICATE-----B')\n"
        "deadline = time.monotonic() + 10\n"
        f"while not os.path.exists({str(barrier)!r}) and time.monotonic() < deadline:\n"
        "    time.sleep(0.005)\n"
        "os.write(1, b'EGIN PRIVATE KEY-----\\nSECRET\\n-----END PRIVATE KEY-----\\n')\n"
    )
    request = manager.request(_request_payload([sys.executable, "-c", script], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(500):
            if terminal.output.startswith("-----BEGIN CERTIFICATE-----B"):
                break
            await asyncio.sleep(0.01)
        assert terminal.output.startswith("-----BEGIN CERTIFICATE-----B")
        barrier.write_text("go", encoding="utf-8")
        for _ in range(500):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert terminal.output.startswith("-----BEGIN CERTIFICATE-----B")
        assert "[REDACTED_PRIVATE_KEY]" in terminal.output
        assert "SECRET" not in terminal.output
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_three_chunk_jwt_split_is_redacted(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = "printf ey; sleep 0.2; printf J; sleep 0.2; printf '%s' 'abcdefghijk.eyJabcdefghijk.abcdefghijk'"
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert "eyJabcdefghijk.eyJabcdefghijk.abcdefghijk" not in terminal.output
        assert terminal.output.endswith("[REDACTED_JWT]")
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_short_carry_before_private_header_redacts_body(tmp_path):
    from openbrowser.broker.redaction import Redactor
    from openbrowser.broker.terminal import TerminalManager

    async def emit(event_type, payload):
        return None

    manager = TerminalManager(emit, Redactor(), state_path=tmp_path / "terminals.json")
    command = (
        "printf B; sleep 0.2; printf '%s' '-----BEGIN PRIVATE KEY-----'; sleep 0.2; "
        "printf '%s' 'SECRET'; sleep 0.2; printf '%s' '-----END PRIVATE KEY-----'"
    )
    request = manager.request(_request_payload(["/bin/sh", "-c", command], tmp_path))
    request.decision = "approved"
    terminal = await manager.start(request.request_id)
    try:
        for _ in range(400):
            if terminal.status in {"exited", "failed", "orphaned"}:
                break
            await asyncio.sleep(0.01)
        assert terminal.output.startswith("B[REDACTED_PRIVATE_KEY]")
        assert "SECRET" not in terminal.output
    finally:
        await manager.shutdown()
