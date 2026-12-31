"""Tests for `openbrowser-ai attach`, the external-CDP one-shot path."""

from __future__ import annotations

import asyncio
from typing import ClassVar
from unittest.mock import AsyncMock, patch

import pytest
from click.testing import CliRunner

from openbrowser.cli import main
from openbrowser.cli_modes import CliMode, select_cli_mode
from openbrowser.code_use.attach import (
    ERROR_CLEANUP_FAILED,
    ERROR_CONNECT_FAILED,
    ERROR_EXECUTION_FAILED,
    ERROR_INVALID_REQUEST,
    ERROR_TIMEOUT,
    AttachResult,
    resolve_output_limit,
    run_attach_code,
    validate_cdp_url,
)
from openbrowser.code_use.executor import ExecutionResult


def test_attach_mode_is_owned_by_click_not_the_daemon_fast_path():
    assert select_cli_mode(["attach", "--cdp-url", "http://localhost:9222", "-c", "print(1)"]) is None
    assert select_cli_mode(["attach", "--help"]) is CliMode.HELP


def test_attach_command_requires_cdp_url_and_code():
    runner = CliRunner()
    result = runner.invoke(main, ["attach"])
    assert result.exit_code == 2
    assert "--cdp-url" in result.output
    assert "--code" in result.output or "-c" in result.output


def test_attach_command_prints_runner_result():
    fake = AsyncMock(return_value=AttachResult(0, stdout="ok"))
    runner = CliRunner()
    with patch("openbrowser.code_use.attach.run_attach_code", fake):
        result = runner.invoke(
            main,
            ["attach", "--cdp-url", "http://localhost:9222", "-c", "print('ok')"],
        )
    assert result.exit_code == 0
    assert "ok" in result.output
    assert fake.await_args.kwargs["deadline"] == 110.0


def test_attach_command_returns_runner_exit_code_and_stderr():
    fake = AsyncMock(return_value=AttachResult(1, stderr="Error: attach_timeout\n"))
    runner = CliRunner()
    with patch("openbrowser.code_use.attach.run_attach_code", fake):
        result = runner.invoke(
            main,
            ["attach", "--cdp-url", "http://localhost:9222", "-c", "print('ok')"],
        )
    assert result.exit_code == 1
    assert "attach_timeout" in result.output


def test_validate_cdp_url_accepts_http_and_ws_and_rejects_other_schemes():
    assert validate_cdp_url("http://localhost:9222") is None
    assert validate_cdp_url("https://browser.example:443") is None
    assert validate_cdp_url("ws://localhost:9222/devtools/browser/x") is None
    assert validate_cdp_url("wss://browser.example/devtools/browser/x") is None
    assert "CDP URL" in validate_cdp_url("file:///tmp/chrome")
    assert "CDP URL" in validate_cdp_url("")


class FakeProfile:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeSession:
    instances: ClassVar[list[FakeSession]] = []

    def __init__(self, browser_profile):
        self.profile = browser_profile
        self.started = False
        self.stopped = False
        self.killed = False
        FakeSession.instances.append(self)

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True

    async def kill(self):
        self.killed = True


class FakeExecutor:
    result = ExecutionResult(True, "ok")
    instances: ClassVar[list[FakeExecutor]] = []

    def __init__(self, max_output_chars=None):
        self.max_output_chars = max_output_chars
        FakeExecutor.instances.append(self)

    def set_namespace(self, namespace):
        self.namespace = namespace

    async def execute(self, code):
        return self.result


class FakeNamespace(dict):
    def __init__(self):
        super().__init__()
        self.closed = False
        self["_close_http_client"] = self.close

    async def close(self):
        self.closed = True


def _patched(fake_session_cls=FakeSession, fake_executor_cls=FakeExecutor):
    namespace = FakeNamespace()
    return (
        patch("openbrowser.code_use.attach.preflight_cdp", new=AsyncMock(return_value=None)),
        patch("openbrowser.browser.BrowserProfile", FakeProfile),
        patch("openbrowser.browser.BrowserSession", fake_session_cls),
        patch("openbrowser.code_use.executor.CodeExecutor", fake_executor_cls),
        patch("openbrowser.code_use.namespace.create_namespace", return_value=namespace),
        patch("openbrowser.tools.service.CodeAgentTools"),
        namespace,
    )


def test_run_attach_code_success_uses_stop_not_kill():
    FakeSession.instances.clear()
    p1, p2, p3, p4, p5, p6, namespace = _patched()
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(run_attach_code("http://localhost:9222", "print('ok')", deadline=5))

    session = FakeSession.instances[-1]
    assert result == AttachResult(0, stdout="ok")
    assert session.profile.kwargs == {"cdp_url": "http://localhost:9222", "is_local": False}
    assert session.started is True
    assert session.stopped is True
    assert session.killed is False
    assert namespace.closed is True


def test_run_attach_code_connect_failure_is_typed_and_stops():
    class FailingSession(FakeSession):
        async def start(self):
            raise RuntimeError("connection refused")

    p1, p2, p3, p4, p5, p6, _ = _patched(fake_session_cls=FailingSession)
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(run_attach_code("http://localhost:9222", "print('ok')", deadline=5))

    session = FailingSession.instances[-1]
    assert result.exit_code == 1
    assert ERROR_CONNECT_FAILED in result.stderr
    assert "connection refused" in result.stderr
    assert session.stopped is True
    assert session.killed is False


def test_run_attach_code_timeout_is_typed_and_stops():
    class SlowSession(FakeSession):
        async def start(self):
            await asyncio.sleep(10)

    p1, p2, p3, p4, p5, p6, _ = _patched(fake_session_cls=SlowSession)
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(run_attach_code("http://localhost:9222", "print('ok')", deadline=0.01))

    session = SlowSession.instances[-1]
    assert result.exit_code == 1
    assert ERROR_TIMEOUT in result.stderr
    assert session.stopped is True
    assert session.killed is False


def test_run_attach_code_user_timeout_is_an_execution_failure():
    class InnerTimeoutExecutor(FakeExecutor):
        async def execute(self, code):
            raise TimeoutError("inner timeout")

    FakeSession.instances.clear()
    p1, p2, p3, p4, p5, p6, namespace = _patched(fake_executor_cls=InnerTimeoutExecutor)
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(
            run_attach_code(
                "http://localhost:9222",
                "raise TimeoutError('inner timeout')",
                deadline=5,
            )
        )

    session = FakeSession.instances[-1]
    assert result.exit_code == 1
    assert ERROR_EXECUTION_FAILED in result.stderr
    assert ERROR_TIMEOUT not in result.stderr
    assert "inner timeout" in result.stderr
    assert session.stopped is True
    assert session.killed is False
    assert namespace.closed is True


def test_run_attach_code_execution_failure_is_typed_and_stops():
    class FailingExecutor(FakeExecutor):
        result = ExecutionResult(False, "Error: NameError: missing", "NameError: missing")

    p1, p2, p3, p4, p5, p6, _ = _patched(fake_executor_cls=FailingExecutor)
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(run_attach_code("http://localhost:9222", "print(missing)", deadline=5))

    assert result.exit_code == 1
    assert "NameError: missing" in result.stderr
    assert "attach_execution_failed" in result.stderr


def test_run_attach_code_cleanup_failure_is_typed():
    class CleanupFailSession(FakeSession):
        async def stop(self):
            self.stopped = True
            raise RuntimeError("stop failed")

    p1, p2, p3, p4, p5, p6, _ = _patched(fake_session_cls=CleanupFailSession)
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(run_attach_code("http://localhost:9222", "print('ok')", deadline=5))

    assert result.exit_code == 1
    assert ERROR_CLEANUP_FAILED in result.stderr
    assert "stop failed" in result.stderr


@pytest.mark.parametrize(
    ("cdp_url", "code"),
    [
        ("file:///tmp/chrome", "print(1)"),
        ("", "print(1)"),
        ("http://localhost:9222", ""),
        ("http://localhost:9222", "   "),
    ],
)
def test_run_attach_code_rejects_invalid_requests(cdp_url, code):
    result = asyncio.run(run_attach_code(cdp_url, code, deadline=5))
    assert result.exit_code == 2
    assert ERROR_INVALID_REQUEST in result.stderr


def test_run_attach_code_preflight_failure_is_typed_without_session(monkeypatch):
    async def fail_preflight(cdp_url, *, deadline):
        return "ConnectError: connection refused"

    monkeypatch.setattr("openbrowser.code_use.attach.preflight_cdp", fail_preflight)
    with patch("openbrowser.browser.BrowserSession") as session_cls:
        result = asyncio.run(run_attach_code("http://localhost:9465", "print('no')", deadline=5))

    assert result.exit_code == 1
    assert ERROR_CONNECT_FAILED in result.stderr
    assert "connection refused" in result.stderr
    session_cls.assert_not_called()


def test_attach_command_defaults_max_output_to_none():
    fake = AsyncMock(return_value=AttachResult(0, stdout="ok"))
    runner = CliRunner()
    with patch("openbrowser.code_use.attach.run_attach_code", fake):
        result = runner.invoke(
            main,
            ["attach", "--cdp-url", "http://localhost:9222", "-c", "print('ok')"],
        )
    assert result.exit_code == 0
    assert fake.await_args.kwargs["max_output_chars"] is None


def test_attach_command_passes_max_output_to_runner():
    fake = AsyncMock(return_value=AttachResult(0, stdout="ok"))
    runner = CliRunner()
    with patch("openbrowser.code_use.attach.run_attach_code", fake):
        result = runner.invoke(
            main,
            ["attach", "--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--max-output", "0"],
        )
    assert result.exit_code == 0
    assert fake.await_args.kwargs["max_output_chars"] == 0


def test_attach_command_rejects_negative_max_output():
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["attach", "--cdp-url", "http://localhost:9222", "-c", "print('ok')", "--max-output", "-1"],
    )
    assert result.exit_code == 2
    assert "max-output" in result.output
    assert "x>=0" in result.output


@pytest.mark.parametrize(
    ("explicit", "env", "expected"),
    [
        (None, None, 0),
        (0, None, 0),
        (0, "500", 0),
        (250, "500", 250),
        (None, "500", 500),
        (None, "0", 0),
        (None, "-5", 0),
        (None, "not-a-number", 0),
        (None, "", 0),
    ],
)
def test_resolve_output_limit_precedence(explicit, env, expected):
    env_map = {} if env is None else {"OPENBROWSER_MAX_OUTPUT": env}
    assert resolve_output_limit(explicit, env=env_map) == expected


def test_run_attach_code_defaults_to_no_output_cap(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_MAX_OUTPUT", raising=False)
    FakeExecutor.instances.clear()
    p1, p2, p3, p4, p5, p6, _ = _patched()
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(run_attach_code("http://localhost:9222", "print('ok')", deadline=5))

    assert result.exit_code == 0
    assert FakeExecutor.instances[-1].max_output_chars == 0


def test_run_attach_code_honors_positive_env_output_cap(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_MAX_OUTPUT", "250")
    FakeExecutor.instances.clear()
    p1, p2, p3, p4, p5, p6, _ = _patched()
    with p1, p2, p3, p4, p5, p6:
        asyncio.run(run_attach_code("http://localhost:9222", "print('ok')", deadline=5))

    assert FakeExecutor.instances[-1].max_output_chars == 250


def test_run_attach_code_explicit_zero_overrides_env_cap(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_MAX_OUTPUT", "250")
    FakeExecutor.instances.clear()
    p1, p2, p3, p4, p5, p6, _ = _patched()
    with p1, p2, p3, p4, p5, p6:
        asyncio.run(run_attach_code("http://localhost:9222", "print('ok')", deadline=5, max_output_chars=0))

    assert FakeExecutor.instances[-1].max_output_chars == 0


def test_run_attach_code_warns_on_stderr_when_output_is_truncated():
    class TruncatingExecutor(FakeExecutor):
        result = ExecutionResult(
            True,
            "x" * 10 + "\n... (truncated, 99 chars total)",
            truncated=True,
        )

    p1, p2, p3, p4, p5, p6, _ = _patched(fake_executor_cls=TruncatingExecutor)
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(run_attach_code("http://localhost:9222", "print('long')", deadline=5, max_output_chars=10))

    assert result.exit_code == 0
    assert result.stdout.startswith("x" * 10)
    assert "attach_output_truncated" in result.stderr
    assert "--max-output 0" in result.stderr


def test_run_attach_code_keeps_error_code_last_after_truncation_warning():
    class TruncatingFailureExecutor(FakeExecutor):
        result = ExecutionResult(
            False,
            "Error: RuntimeError: boom\n... (truncated, 99 chars total)",
            "RuntimeError: boom",
            truncated=True,
        )

    p1, p2, p3, p4, p5, p6, _ = _patched(fake_executor_cls=TruncatingFailureExecutor)
    with p1, p2, p3, p4, p5, p6:
        result = asyncio.run(
            run_attach_code("http://localhost:9222", "raise RuntimeError('boom')", deadline=5, max_output_chars=10)
        )

    assert result.exit_code == 1
    assert "attach_output_truncated" in result.stderr
    assert result.stderr.endswith("Error code: attach_execution_failed\n")


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_run_attach_code_rejects_invalid_max_output(value):
    result = asyncio.run(run_attach_code("http://localhost:9222", "print(1)", deadline=5, max_output_chars=value))
    assert result.exit_code == 2
    assert ERROR_INVALID_REQUEST in result.stderr


def test_code_executor_marks_truncated_result():
    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor(max_output_chars=10)
    executor.set_namespace({})
    result = asyncio.run(executor.execute("print('A' * 50)"))

    assert result.success is True
    assert result.truncated is True
    assert "truncated" in result.output


def test_code_executor_default_keeps_long_output_untruncated():
    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor(max_output_chars=0)
    executor.set_namespace({})
    result = asyncio.run(executor.execute("print('A' * 12000)"))

    assert result.success is True
    assert result.truncated is False
    assert len(result.output) == 12001
