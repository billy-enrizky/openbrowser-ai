"""Browser-free tests for warm launch proofs and OpenBrowser adapter wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from benchmarks.interactive.adapters.base import RunContext


def proof_module():
    from benchmarks.interactive.adapters import launch_proof

    return launch_proof


@pytest.fixture(autouse=True)
def no_native_io(monkeypatch):
    import socket
    import subprocess

    def forbidden(*args, **kwargs):
        raise AssertionError("native I/O is forbidden in fake tests")

    monkeypatch.setattr(psutil, "Process", forbidden)
    monkeypatch.setattr(psutil, "process_iter", forbidden)
    monkeypatch.setattr(proof_module(), "_process_table", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "bind", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


MARKER = "/tmp/launch-proof-test/config/profiles/daemon"


def lightweight_receipt(*, surface: str = "cli", context_id: str = "1" * 32) -> dict:
    receipt = {
        "schema": "openbrowser-native-runtime-receipt-v4",
        "engine": "lightweight-interactive",
        "recognizer_version": "native-program-v2",
        "program_sha256": "a" * 64,
        "program_template_sha256": "b" * 64,
        "binary_sha256": "c" * 64,
        "spec_sha256": "d" * 64,
        "native_executed": True,
        "fallback_reason": None,
        "surface": surface,
    }
    if surface == "mcp":
        receipt["context_id"] = context_id
    return receipt


def context(task: str = "download") -> RunContext:
    root = Path("/tmp/launch-proof-test")
    return RunContext(
        task=task,
        arm="openbrowser-fast",
        sample=0,
        base_url="http://127.0.0.1:1",
        root=root,
        downloads=root / "downloads",
        profile=root / "profile",
        home=root / "home",
        tmp=root / "tmp",
        config=root / "config",
        session="bench",
    )


def temp_context(tmp_path: Path, *, arm: str = "openbrowser-fast", task: str = "download") -> RunContext:
    root = tmp_path / "run"
    for name in ("downloads", "profile", "home", "tmp", "config"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return RunContext(
        task=task,
        arm=arm,
        sample=0,
        base_url="http://127.0.0.1:1",
        root=root,
        downloads=root / "downloads",
        profile=root / "profile",
        home=root / "home",
        tmp=root / "tmp",
        config=root / "config",
        session="bench",
    )


class FakePopen:
    def __init__(self, command, **kwargs):
        self.command = list(command)
        self.kwargs = kwargs
        self.pid = 4242
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.waited = True
        return self.returncode


class FakeProcess:
    def __init__(self, created_at, *, running=True, state: str | None = psutil.STATUS_RUNNING):
        self.created_at = created_at
        self.running = running
        self.state = state

    def create_time(self):
        return self.created_at

    def is_running(self):
        return self.running

    def status(self):
        return self.state


class SequenceProcess(FakeProcess):
    def __init__(self, created_times):
        self.created_times = list(created_times)
        super().__init__(self.created_times[0])

    def create_time(self):
        if len(self.created_times) > 1:
            return self.created_times.pop(0)
        return self.created_times[0]


def process_factory(mapping):
    def make(pid):
        value = mapping.get(pid)
        if value is None:
            raise psutil.NoSuchProcess(pid)
        if isinstance(value, BaseException):
            raise value
        if isinstance(value, FakeProcess):
            return value
        return FakeProcess(value)

    return make


def command_table(rows):
    return lambda: list(rows)


def sequence_table(*tables):
    iterator = iter(tables)

    def next_table():
        try:
            return list(next(iterator))
        except StopIteration:
            return list(tables[-1])

    return next_table


def sample_proof(*, context_id: str | None = None):
    module = proof_module()
    marker = module.canonical_profile_marker(MARKER)
    assert marker is not None
    return module.LaunchProof(
        server=module.ProcessIdentity(10, 1.0),
        browser=module.ProcessIdentity(20, 2.0),
        profile_marker=marker,
        context_id=context_id,
        keychain_verified=True,
    )


def test_capture_requires_positive_keychain_and_one_main_browser():
    module = proof_module()
    rows = [
        (10, "python3.12 -m openbrowser.daemon.server"),
        (20, "Google Chrome --user-data-dir=" + MARKER + " --use-mock-keychain"),
        (21, "Google Chrome Helper --type=renderer --user-data-dir=" + MARKER),
        (22, "chrome_crashpad_handler --user-data-dir=" + MARKER),
    ]
    factory = process_factory({10: 1.0, 20: 2.0, 21: 3.0, 22: 4.0})

    proof = module.capture_launch_proof(
        MARKER,
        10,
        keychain_verified=True,
        command_table=command_table(rows),
        process_factory=factory,
    )

    assert proof is not None
    assert proof.profile_marker == module.canonical_profile_marker(MARKER)
    assert proof.server == module.ProcessIdentity(10, 1.0)
    assert proof.browser == module.ProcessIdentity(20, 2.0)
    assert proof.keychain_verified is True
    assert (
        module.capture_launch_proof(
            MARKER,
            10,
            keychain_verified=False,
            command_table=command_table(rows),
            process_factory=factory,
        )
        is None
    )
    assert (
        module.capture_launch_proof(
            MARKER,
            10,
            keychain_verified=None,
            command_table=command_table(rows),
            process_factory=factory,
        )
        is None
    )
    assert (
        module.capture_launch_proof(
            MARKER,
            10,
            keychain_verified=True,
            command_table=command_table(
                [*rows, (23, "Google Chrome --user-data-dir=" + MARKER + " --use-mock-keychain")]
            ),
            process_factory=process_factory({10: 1.0, 20: 2.0, 21: 3.0, 22: 4.0, 23: 5.0}),
        )
        is None
    )
    assert (
        module.capture_launch_proof(
            MARKER,
            10,
            keychain_verified=True,
            command_table=command_table([(10, "python3.12")]),
            process_factory=factory,
        )
        is None
    )


def test_proof_status_returns_closed_reasons():
    module = proof_module()
    proof = sample_proof(context_id="ctx")

    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: 1.0, 20: 2.0}),
        )
        == "valid"
    )
    assert (
        module.proof_status(
            proof,
            profile_marker="/tmp/other",
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: 1.0, 20: 2.0}),
        )
        == "profile_changed"
    )
    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="other",
            process_factory=process_factory({10: 1.0, 20: 2.0}),
        )
        == "context_changed"
    )
    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({20: 2.0}),
        )
        == "server_missing"
    )
    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: 9.0, 20: 2.0}),
        )
        == "server_replaced"
    )
    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: 1.0}),
        )
        == "browser_missing"
    )
    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: 1.0, 20: 9.0}),
        )
        == "browser_replaced"
    )
    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: psutil.AccessDenied(10), 20: 2.0}),
        )
        == "identity_unknown"
    )
    unproven = module.LaunchProof(
        server=proof.server,
        browser=proof.browser,
        profile_marker=proof.profile_marker,
        context_id=proof.context_id,
        keychain_verified=False,
    )
    assert (
        module.proof_status(
            unproven,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: 1.0, 20: 2.0}),
        )
        == "keychain_unproven"
    )


def test_read_pid_file_is_bounded(tmp_path):
    module = proof_module()
    path = tmp_path / "daemon.pid"

    assert module.read_pid_file(path) is None
    path.write_text("42\n")
    assert module.read_pid_file(path) == 42
    path.write_text("bad")
    assert module.read_pid_file(path) is None


def test_cli_warm_proof_hit_skips_full_keychain_scan(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    proof = sample_proof()
    arm._launch_proof = proof
    calls = []

    def invoke(ctx, code, timeout):
        calls.append("invoke")
        arm._result.stdout += '{"ok": true}\n'

    monkeypatch.setattr(arm, "_invoke", invoke)
    monkeypatch.setattr(openbrowser, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(openbrowser, "read_pid_file", lambda path: 10)
    monkeypatch.setattr(openbrowser, "proof_status", lambda *args, **kwargs: "valid")
    monkeypatch.setattr(
        openbrowser,
        "verify_mock_keychain",
        lambda *args, **kwargs: pytest.fail("full keychain scan must not run on a proof hit"),
    )

    result = arm.run(ctx, cleanup=False)

    assert result.ok is True
    assert result.keychain_verified is True
    assert calls == ["invoke"]
    assert arm._launch_proof == proof


def test_cli_warm_proof_change_before_task_fails_without_running(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    arm._launch_proof = sample_proof()
    calls = []

    monkeypatch.setattr(arm, "_invoke", lambda *args, **kwargs: calls.append("invoke"))
    monkeypatch.setattr(openbrowser, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(openbrowser, "read_pid_file", lambda path: 10)
    monkeypatch.setattr(openbrowser, "proof_status", lambda *args, **kwargs: "browser_missing")

    result = arm.run(ctx, cleanup=False)

    assert result.ok is False
    assert result.keychain_verified is None
    assert calls == []
    assert "launch proof invalid before task" in result.error
    assert arm._launch_proof is None


def test_cli_warm_proof_change_after_task_fails_and_never_recaches(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    proof = sample_proof()
    arm._launch_proof = proof
    calls = []
    statuses = iter(["valid", "browser_missing"])

    def invoke(ctx, code, timeout):
        calls.append("invoke")
        arm._result.stdout += '{"ok": true}\n'

    monkeypatch.setattr(arm, "_invoke", invoke)
    monkeypatch.setattr(openbrowser, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(openbrowser, "read_pid_file", lambda path: 10)
    monkeypatch.setattr(openbrowser, "proof_status", lambda *args, **kwargs: next(statuses))

    result = arm.run(ctx, cleanup=False)

    assert result.ok is False
    assert result.keychain_verified is None
    assert calls == ["invoke"]
    assert "launch proof invalid after task" in result.error
    assert arm._launch_proof is None


def test_cli_cold_run_keeps_full_keychain_verification(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    calls = []
    verified = []

    def invoke(ctx, code, timeout):
        calls.append("invoke")
        arm._result.stdout += '{"ok": true}\n'

    def verify(marker):
        verified.append(marker)
        return True

    monkeypatch.setattr(arm, "_invoke", invoke)
    monkeypatch.setattr(openbrowser, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(openbrowser, "verify_mock_keychain", verify)
    monkeypatch.setattr(
        openbrowser,
        "proof_status",
        lambda *args, **kwargs: pytest.fail("cold run must not use the warm proof"),
    )

    result = arm.run(ctx, cleanup=False)

    assert result.ok is True
    assert result.keychain_verified is True
    assert calls == ["invoke"]
    assert verified == [str(ctx.config / "profiles" / "daemon")]


def test_env_enables_lightweight_only_for_the_fast_arms(tmp_path, monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    monkeypatch.setenv("OPENBROWSER_LIGHTWEIGHT_INTERACTIVE", "1")
    fast = openbrowser._env(temp_context(tmp_path / "fast", arm="openbrowser-fast"))
    mcp_fast = openbrowser._env(temp_context(tmp_path / "mcp", arm="openbrowser-mcp-fast"))
    normal = openbrowser._env(temp_context(tmp_path / "normal", arm="openbrowser"))
    normal_mcp = openbrowser._env(temp_context(tmp_path / "normal-mcp", arm="openbrowser-mcp"))

    assert fast["OPENBROWSER_LIGHTWEIGHT_INTERACTIVE"] == "1"
    assert mcp_fast["OPENBROWSER_LIGHTWEIGHT_INTERACTIVE"] == "1"
    assert "OPENBROWSER_LIGHTWEIGHT_INTERACTIVE" not in normal
    assert "OPENBROWSER_LIGHTWEIGHT_INTERACTIVE" not in normal_mcp


def test_cli_lightweight_warmup_starts_idle_native_service_without_chrome(tmp_path, monkeypatch):
    from benchmarks.interactive.adapters import openbrowser
    from benchmarks.interactive.arms import KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT

    ctx = temp_context(tmp_path)
    monkeypatch.setenv("OPENBROWSER_NATIVE_SPEC", str(tmp_path / "native-spec.json"))
    monkeypatch.setattr(openbrowser, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(openbrowser, "_wait_for_idle_native_service", lambda *args, **kwargs: None)
    monkeypatch.setattr(openbrowser, "verify_mock_keychain", lambda *args: pytest.fail("no Chrome keychain wait"))
    monkeypatch.setattr(openbrowser, "capture_launch_proof", lambda *args, **kwargs: pytest.fail("no Chrome proof"))
    processes: list[FakePopen] = []

    def popen(command, **kwargs):
        process = FakePopen(command, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(openbrowser.subprocess, "Popen", popen)
    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    payload, elapsed = arm.warmup(ctx)

    assert len(processes) == 1
    process = processes[0]
    assert process.command == ["/fake/openbrowser", "__native-serve"]
    assert process.kwargs["env"]["OPENBROWSER_LIGHTWEIGHT_INTERACTIVE"] == "1"
    assert process.kwargs["env"]["OPENBROWSER_NATIVE_SPEC"] == str(tmp_path / "native-spec.json")
    assert process.kwargs["start_new_session"] is True
    assert Path(process.kwargs["stdout"].name) == ctx.config / "native-service.log"
    assert elapsed >= 0.0
    assert payload == {
        "ok": True,
        "engine": "lightweight-interactive",
        "service": "native-idle",
        "keychain_verified": None,
        "keychain_status": KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT["openbrowser-fast"],
        "launch_proof_captured": False,
    }
    assert arm._launch_proof is None
    assert arm._native_service_process is process

    monkeypatch.setattr(openbrowser, "run_process", lambda *args, **kwargs: (0, "", "", 0.0))
    monkeypatch.setattr(openbrowser, "kill_pidfile", lambda *args: None)
    monkeypatch.setattr(openbrowser, "terminate_matching", lambda *args: None)
    arm.cleanup(ctx)
    assert process.terminated is True and process.waited is True
    assert arm._native_service_process is None


def test_cli_lightweight_warmup_requires_a_native_spec(tmp_path, monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    ctx = temp_context(tmp_path)
    monkeypatch.delenv("OPENBROWSER_NATIVE_SPEC", raising=False)
    assert openbrowser.lightweight_warmup_requested(ctx, fast=True) is False
    monkeypatch.setenv("OPENBROWSER_NATIVE_SPEC", str(tmp_path / "native-spec.json"))
    assert openbrowser.lightweight_warmup_requested(ctx, fast=True) is True
    normal = temp_context(tmp_path / "normal", arm="openbrowser")
    assert openbrowser.lightweight_warmup_requested(normal, fast=True) is False
    assert openbrowser.lightweight_warmup_requested(ctx, fast=False) is False


def test_idle_native_service_requires_matching_pid_socket_and_marker(tmp_path, monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    ctx = temp_context(tmp_path)
    process = FakePopen(["/fake/openbrowser", "__native-serve"])
    log_path = tmp_path / "service.log"
    log_path.write_text("service log")
    openbrowser._pid_path(ctx).parent.mkdir(parents=True, exist_ok=True)
    openbrowser._pid_path(ctx).write_text(str(process.pid))
    openbrowser._socket_path(ctx).write_text("socket")
    openbrowser._native_marker_path(ctx).write_text('{"pid": 1}')
    clock = iter([0.0, 0.0, 1.0])
    monkeypatch.setattr(openbrowser.time, "monotonic", lambda: next(clock, 1.0))
    monkeypatch.setattr(openbrowser.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="was not ready"):
        openbrowser._wait_for_idle_native_service(ctx, process, log_path, timeout=0.5)

    process.returncode = None
    openbrowser._native_marker_path(ctx).write_text('{"pid": 4242}')
    openbrowser._wait_for_idle_native_service(ctx, process, log_path, timeout=1.0)


def test_cli_run_v4_receipts_skip_keychain_and_report_lightweight(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser
    from benchmarks.interactive.arms import KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT

    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    calls: list[str] = []

    def invoke(ctx, code, timeout, **kwargs):
        role = kwargs.get("role", "execute")
        calls.append(role)
        arm._result.invocation_roles.append(role)
        arm._result.stdout += json.dumps({"quote": "Q-1", "_native_runtime": lightweight_receipt()}) + "\n"

    monkeypatch.setattr(arm, "_invoke", invoke)
    monkeypatch.setattr(openbrowser, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(openbrowser, "verify_mock_keychain", lambda *args: pytest.fail("no Chrome scan"))
    monkeypatch.setattr(
        openbrowser,
        "proof_status",
        lambda *args, **kwargs: pytest.fail("lightweight row must not use a Chrome proof"),
    )

    result = arm.run(ctx, cleanup=False)

    assert result.ok is True
    assert result.keychain_verified is None
    assert result.keychain_status == KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT["openbrowser-fast"]
    assert result.reported["quote"] == "Q-1"
    assert calls == ["execute"]


def test_cli_lightweight_auth_skips_browser_restart_checkpoint(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser
    from benchmarks.interactive.arms import KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT

    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context(task="auth")
    roles: list[str] = []

    def invoke(ctx, code, timeout, **kwargs):
        role = kwargs.get("role", "execute")
        roles.append(role)
        arm._result.invocation_roles.append(role)
        payload = {"quote": "Q-1"} if role == "login" else {"secret": "bench-secret"}
        arm._result.stdout += json.dumps({**payload, "_native_runtime": lightweight_receipt()}) + "\n"

    monkeypatch.setattr(arm, "_invoke", invoke)
    monkeypatch.setattr(openbrowser, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        openbrowser,
        "browser_launch_checkpoint",
        lambda *args, **kwargs: pytest.fail("lightweight auth must not restart Chrome"),
    )
    monkeypatch.setattr(openbrowser, "verify_mock_keychain", lambda *args: pytest.fail("no Chrome scan"))

    result = arm.run(ctx, cleanup=False, restart_for_auth=True)

    assert result.ok is True
    assert roles == ["login", "read"]
    assert result.keychain_verified is None
    assert result.keychain_status == KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT["openbrowser-fast"]


def test_cli_warmup_captures_positive_proof(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    proof = sample_proof()
    monkeypatch.setattr(openbrowser, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(openbrowser, "run_process", lambda *args, **kwargs: (0, '{"ok": true}', "", 0.0))
    monkeypatch.setattr(openbrowser, "verify_mock_keychain", lambda marker: True)
    monkeypatch.setattr(openbrowser, "read_pid_file", lambda path: 10)
    monkeypatch.setattr(openbrowser, "capture_launch_proof", lambda *args, **kwargs: proof)

    payload, _ = arm.warmup(ctx)

    assert payload["keychain_verified"] is True
    assert payload["launch_proof_captured"] is True
    assert arm._launch_proof == proof


def test_cli_cleanup_and_reset_clear_proof(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser

    arm = openbrowser.OpenBrowserArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    arm._launch_proof = sample_proof()

    def run_process(command, **kwargs):
        if "reset" in command:
            return 0, '{"browser":{"phase":"stopped"}}', "", 0.0
        return 0, "", "", 0.0

    monkeypatch.setattr(openbrowser, "run_process", run_process)
    monkeypatch.setattr(openbrowser, "kill_pidfile", lambda path: None)
    monkeypatch.setattr(openbrowser, "terminate_matching", lambda marker: None)

    arm.cleanup(ctx)
    assert arm._launch_proof is None

    arm._launch_proof = sample_proof()
    arm._reset_browser(ctx)
    assert arm._launch_proof is None


def test_mcp_warm_proof_hit_skips_full_keychain_scan(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser_mcp

    arm = openbrowser_mcp.OpenBrowserMcpArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    proof = sample_proof(context_id="ctx")
    arm._launch_proof = proof
    arm._context_id = "ctx"
    client = SimpleNamespace(process=SimpleNamespace(pid=10))
    calls = []

    def execute(client, context_id, code, timeout):
        calls.append(context_id)
        return '{"ok": true}'

    monkeypatch.setattr(openbrowser_mcp, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(arm, "_start", lambda ctx: client)
    monkeypatch.setattr(arm, "_ensure_context", lambda client: "ctx")
    monkeypatch.setattr(arm, "_execute", execute)
    monkeypatch.setattr(openbrowser_mcp, "proof_status", lambda *args, **kwargs: "valid")
    monkeypatch.setattr(
        openbrowser_mcp,
        "verify_mock_keychain",
        lambda *args, **kwargs: pytest.fail("full keychain scan must not run on a proof hit"),
    )

    result = arm.run(ctx, cleanup=False)

    assert result.ok is True
    assert result.keychain_verified is True
    assert calls == ["ctx"]
    assert arm._launch_proof == proof


def test_mcp_context_change_fails_before_task(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser_mcp

    arm = openbrowser_mcp.OpenBrowserMcpArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    arm._launch_proof = sample_proof(context_id="ctx")
    arm._context_id = "other"
    client = SimpleNamespace(process=SimpleNamespace(pid=10))
    calls = []

    monkeypatch.setattr(openbrowser_mcp, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(arm, "_start", lambda ctx: client)
    monkeypatch.setattr(arm, "_ensure_context", lambda client: "other")
    monkeypatch.setattr(arm, "_execute", lambda *args, **kwargs: calls.append("execute"))
    monkeypatch.setattr(openbrowser_mcp, "proof_status", lambda *args, **kwargs: "context_changed")

    result = arm.run(ctx, cleanup=False)

    assert result.ok is False
    assert result.keychain_verified is None
    assert calls == []
    assert "launch proof invalid before task" in result.error
    assert arm._launch_proof is None


def test_mcp_warmup_captures_positive_proof(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser_mcp

    arm = openbrowser_mcp.OpenBrowserMcpArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    proof = sample_proof(context_id="ctx")
    client = SimpleNamespace(process=SimpleNamespace(pid=10))
    monkeypatch.setattr(openbrowser_mcp, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(arm, "_start", lambda ctx: client)
    monkeypatch.setattr(arm, "_create_context", lambda client: "ctx")
    monkeypatch.setattr(arm, "_execute", lambda *args, **kwargs: "pass")
    monkeypatch.setattr(openbrowser_mcp, "verify_mock_keychain", lambda marker: True)
    monkeypatch.setattr(openbrowser_mcp, "capture_launch_proof", lambda *args, **kwargs: proof)

    payload, _ = arm.warmup(ctx)

    assert payload["launch_proof_captured"] is True
    assert payload["keychain_verified"] is True
    assert payload["context_id"] == "ctx"
    assert arm._launch_proof == proof


def test_mcp_lightweight_warmup_creates_context_without_pass_or_chrome(tmp_path, monkeypatch):
    from benchmarks.interactive.adapters import openbrowser_mcp
    from benchmarks.interactive.arms import KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT

    ctx = temp_context(tmp_path, arm="openbrowser-mcp-fast")
    monkeypatch.setenv("OPENBROWSER_NATIVE_SPEC", str(tmp_path / "native-spec.json"))
    arm = openbrowser_mcp.OpenBrowserMcpArm(binary="/fake/openbrowser", fast_selectors=True)
    client = SimpleNamespace(process=SimpleNamespace(pid=10))
    calls: list[str] = []
    monkeypatch.setattr(openbrowser_mcp, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(arm, "_start", lambda ctx: calls.append("start") or client)
    monkeypatch.setattr(arm, "_create_context", lambda client: calls.append("context") or "ctx")
    monkeypatch.setattr(arm, "_execute", lambda *args, **kwargs: pytest.fail("lightweight warmup must not run pass"))
    monkeypatch.setattr(openbrowser_mcp, "verify_mock_keychain", lambda *args: pytest.fail("no Chrome scan"))
    monkeypatch.setattr(openbrowser_mcp, "capture_launch_proof", lambda *args, **kwargs: pytest.fail("no Chrome proof"))

    payload, elapsed = arm.warmup(ctx)

    assert calls == ["start", "context"]
    assert elapsed >= 0.0
    assert arm._context_id == "ctx"
    assert arm._launch_proof is None
    assert payload == {
        "server": "started",
        "context_id": "ctx",
        "engine": "lightweight-interactive",
        "keychain_verified": None,
        "keychain_status": KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT["openbrowser-mcp-fast"],
        "launch_proof_captured": False,
    }


def test_mcp_run_v4_receipt_skips_keychain(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser_mcp
    from benchmarks.interactive.arms import KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT

    arm = openbrowser_mcp.OpenBrowserMcpArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    arm._context_id = "ctx"

    def execute(client, context_id, code, timeout, **kwargs):
        role = kwargs.get("role", "execute")
        arm._result.invocation_roles.append(role)
        return json.dumps({"quote": "Q-1", "_native_runtime": lightweight_receipt(surface="mcp")})

    monkeypatch.setattr(openbrowser_mcp, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(arm, "_start", lambda ctx: SimpleNamespace(process=SimpleNamespace(pid=10)))
    monkeypatch.setattr(arm, "_ensure_context", lambda client: "ctx")
    monkeypatch.setattr(arm, "_execute", execute)
    monkeypatch.setattr(openbrowser_mcp, "verify_mock_keychain", lambda *args: pytest.fail("no Chrome scan"))

    result = arm.run(ctx, cleanup=False)

    assert result.ok is True
    assert result.keychain_verified is None
    assert result.keychain_status == KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT["openbrowser-mcp-fast"]
    assert result.reported["quote"] == "Q-1"


def test_identity_status_rejects_nonrunning_zombie_and_nonfinite():
    module = proof_module()

    assert module.identity_status(10, process_factory({10: FakeProcess(1.0, running=False)}))[1] == "missing"
    assert (
        module.identity_status(
            10,
            process_factory({10: FakeProcess(1.0, state=psutil.STATUS_ZOMBIE)}),
        )[1]
        == "missing"
    )
    assert (
        module.identity_status(
            10,
            process_factory({10: FakeProcess(1.0, state=psutil.STATUS_DEAD)}),
        )[1]
        == "missing"
    )
    assert module.identity_status(10, process_factory({10: FakeProcess(1.0, state=None)}))[1] == "unknown"
    assert module.identity_status(10, process_factory({10: FakeProcess(1.0, state="mystery")}))[1] == "unknown"
    for value in (float("nan"), float("inf"), 0.0, -1.0):
        assert module.identity_status(10, process_factory({10: FakeProcess(value)}))[1] == "unknown"


def test_main_browser_identity_requires_mock_flag_and_stable_table():
    module = proof_module()
    flagless = [(20, "Google Chrome --user-data-dir=" + MARKER)]
    flagged = [(20, "Google Chrome --user-data-dir=" + MARKER + " --use-mock-keychain")]
    replacement = [(21, "Google Chrome --user-data-dir=" + MARKER + " --use-mock-keychain")]

    assert (
        module.main_browser_identity(
            MARKER,
            command_table=command_table(flagless),
            process_factory=process_factory({20: 2.0}),
        )
        is None
    )
    assert (
        module.main_browser_identity(
            MARKER,
            command_table=sequence_table(flagged, replacement),
            process_factory=process_factory({20: 2.0, 21: 3.0}),
        )
        is None
    )
    assert (
        module.main_browser_identity(
            MARKER,
            command_table=command_table(flagged),
            process_factory=process_factory({20: SequenceProcess([2.0, 9.0])}),
        )
        is None
    )


def test_main_browser_identity_accepts_helper_in_profile_path():
    module = proof_module()
    marker = "/tmp/helper-run/profiles/daemon"
    rows = [(20, "Google Chrome --user-data-dir=" + marker + " --use-mock-keychain")]

    identity = module.main_browser_identity(
        marker,
        command_table=command_table(rows),
        process_factory=process_factory({20: 2.0}),
    )

    assert identity == module.ProcessIdentity(20, 2.0)


def test_capture_rejects_server_identity_change_after_browser_capture():
    module = proof_module()
    rows = [(20, "Google Chrome --user-data-dir=" + MARKER + " --use-mock-keychain")]
    factory = process_factory({10: SequenceProcess([1.0, 9.0]), 20: 2.0})

    assert (
        module.capture_launch_proof(
            MARKER,
            10,
            keychain_verified=True,
            command_table=command_table(rows),
            process_factory=factory,
        )
        is None
    )


def test_proof_status_treats_zombie_and_nonfinite_identity_as_missing_or_unknown():
    module = proof_module()
    proof = sample_proof(context_id="ctx")

    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: 1.0, 20: FakeProcess(2.0, state=psutil.STATUS_ZOMBIE)}),
        )
        == "browser_missing"
    )
    assert (
        module.proof_status(
            proof,
            profile_marker=MARKER,
            server_pid=10,
            context_id="ctx",
            process_factory=process_factory({10: FakeProcess(float("nan")), 20: 2.0}),
        )
        == "identity_unknown"
    )


def test_capture_rejects_browser_identity_change_after_capture():
    module = proof_module()
    rows = [(20, "Google Chrome --user-data-dir=" + MARKER + " --use-mock-keychain")]
    factory = process_factory({10: 1.0, 20: SequenceProcess([2.0, 2.0, 9.0])})

    assert (
        module.capture_launch_proof(
            MARKER,
            10,
            keychain_verified=True,
            command_table=command_table(rows),
            process_factory=factory,
        )
        is None
    )


def test_mcp_cleanup_run_clears_warm_proof_before_fresh_context(monkeypatch):
    from benchmarks.interactive.adapters import openbrowser_mcp

    arm = openbrowser_mcp.OpenBrowserMcpArm(binary="/fake/openbrowser", fast_selectors=True)
    ctx = context()
    arm._launch_proof = sample_proof(context_id="ctx")
    arm._context_id = "ctx"
    client = SimpleNamespace(process=SimpleNamespace(pid=10), close=lambda: None)
    calls = []

    monkeypatch.setattr(openbrowser_mcp, "_write_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(arm, "_start", lambda ctx: client)
    monkeypatch.setattr(arm, "_create_context", lambda client: "fresh")
    monkeypatch.setattr(arm, "_execute", lambda *args, **kwargs: calls.append("execute") or '{"ok": true}')
    monkeypatch.setattr(arm, "_close_context", lambda *args, **kwargs: None)
    monkeypatch.setattr(arm, "_mock_keychain_profile", lambda ctx: MARKER)
    monkeypatch.setattr(openbrowser_mcp, "verify_mock_keychain", lambda marker: True)
    monkeypatch.setattr(openbrowser_mcp, "terminate_matching", lambda marker: None)
    monkeypatch.setattr(
        openbrowser_mcp,
        "proof_status",
        lambda *args, **kwargs: pytest.fail("expected cleanup run must not use the warm proof"),
    )

    result = arm.run(ctx, cleanup=True)

    assert result.ok is True
    assert result.keychain_verified is True
    assert calls == ["execute"]
    assert arm._launch_proof is None


def test_fake_guard_blocks_host_process_lookup():
    with pytest.raises(AssertionError, match="native I/O"):
        psutil.Process(1)
    with pytest.raises(AssertionError, match="native I/O"):
        proof_module()._process_table()


def test_canonical_profile_marker_resolves_symlink_alias(tmp_path):
    module = proof_module()
    assert module.canonical_profile_marker("relative") is None
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    marker = str(alias)
    canonical = module.canonical_profile_marker(marker)
    assert canonical == str(real.resolve())
    rows = [(20, f"Google Chrome --user-data-dir={real} --use-mock-keychain")]

    proof = module.capture_launch_proof(
        marker,
        10,
        keychain_verified=True,
        command_table=command_table(rows),
        process_factory=process_factory({10: 1.0, 20: 2.0}),
    )

    assert proof is not None
    assert proof.profile_marker == canonical


def test_main_browser_identity_rejects_path_prefix_not_exact():
    module = proof_module()
    marker = "/tmp/launch-proof-test/config/profiles/daemon"
    rows = [(20, f"Google Chrome --user-data-dir={marker}-extra --use-mock-keychain")]

    assert (
        module.main_browser_identity(
            marker,
            command_table=command_table(rows),
            process_factory=process_factory({20: 2.0}),
        )
        is None
    )


def test_proof_status_invalidates_on_symlink_retarget(tmp_path):
    module = proof_module()
    real_a = tmp_path / "a"
    real_b = tmp_path / "b"
    real_a.mkdir()
    real_b.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(real_a, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    marker = str(alias)
    rows = [(20, f"Google Chrome --user-data-dir={real_a} --use-mock-keychain")]
    proof = module.capture_launch_proof(
        marker,
        10,
        keychain_verified=True,
        command_table=command_table(rows),
        process_factory=process_factory({10: 1.0, 20: 2.0}),
    )
    assert proof is not None
    alias.unlink()
    alias.symlink_to(real_b, target_is_directory=True)

    status = module.proof_status(
        proof,
        profile_marker=marker,
        server_pid=10,
        context_id=None,
        process_factory=process_factory({10: 1.0, 20: 2.0}),
    )

    assert status == "profile_changed"
