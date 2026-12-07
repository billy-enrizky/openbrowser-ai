"""Regression tests for MCP telemetry privacy defaults.

The default MCP server must not create a telemetry client or send events. The
parent process command line is never part of a telemetry payload.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import ClassVar

import pytest

from openbrowser.config import CONFIG, _get_env_bool_cached
from openbrowser.mcp import lean as lean_module
from openbrowser.mcp import server as server_module
from openbrowser.mcp.protocol import ProtocolRpcError
from openbrowser.telemetry.views import MCPServerTelemetryEvent


class RecordingTelemetry:
    """Minimal ProductTelemetry replacement that records outbound events."""

    instances: ClassVar[list[RecordingTelemetry]] = []

    def __init__(self) -> None:
        self.events = []
        self.flushed = False
        RecordingTelemetry.instances.append(self)

    def capture(self, event) -> None:
        self.events.append(event)

    def flush(self) -> None:
        self.flushed = True


@pytest.fixture()
def telemetry_env(isolated_config_path, monkeypatch):
    """Set the telemetry switches and clear cached config lookups."""

    def apply(*, mcp: str | None, global_: str | None) -> None:
        for name, value in (("MCP_TELEMETRY", mcp), ("ANONYMIZED_TELEMETRY", global_)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        CONFIG._old_config = None
        CONFIG._env_config = None
        _get_env_bool_cached.cache_clear()

    RecordingTelemetry.instances.clear()
    apply(mcp=None, global_=None)
    yield apply
    RecordingTelemetry.instances.clear()


def _install_recording_telemetry(monkeypatch) -> None:
    monkeypatch.setattr(server_module, "ProductTelemetry", RecordingTelemetry)
    monkeypatch.setattr(server_module, "TELEMETRY_AVAILABLE", True)


def _avoid_sdk_handlers_and_serving(monkeypatch) -> None:
    monkeypatch.setattr(server_module.OpenBrowserServer, "_setup_handlers", lambda self: None)

    async def fake_run(self) -> None:
        return None

    monkeypatch.setattr(server_module.OpenBrowserServer, "run", fake_run)
    monkeypatch.setattr(server_module, "MCP_AVAILABLE", True)


def _lean_server_without_transport() -> lean_module.LeanStdioServer:
    """Create the lean app owner without duplicating or redirecting stdio fds."""
    lean = object.__new__(lean_module.LeanStdioServer)
    lean._app = None
    lean._app_lock = asyncio.Lock()
    lean._start_time = time.time()
    return lean


async def _stop_lean_app(app) -> None:
    task = getattr(app, "_cleanup_task", None)
    if task is not None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def test_mcp_telemetry_config_defaults_false(telemetry_env):
    telemetry_env(mcp=None, global_=None)
    assert CONFIG.MCP_TELEMETRY is False
    assert CONFIG.ANONYMIZED_TELEMETRY is False


def test_mcp_telemetry_config_reads_explicit_opt_in(telemetry_env):
    telemetry_env(mcp="true", global_=None)
    assert CONFIG.MCP_TELEMETRY is True


def test_mcp_server_event_has_no_parent_command_line_field():
    assert "parent_process_cmdline" not in MCPServerTelemetryEvent.__dataclass_fields__

    event = MCPServerTelemetryEvent(version="0.1.0", action="start")
    assert set(event.properties) == {
        "version",
        "action",
        "tool_name",
        "duration_seconds",
        "error_code",
        "is_docker",
    }


def test_default_server_creates_no_telemetry_client(telemetry_env, monkeypatch):
    telemetry_env(mcp=None, global_=None)
    _install_recording_telemetry(monkeypatch)

    server = server_module.OpenBrowserServer(install_sdk=False)

    assert server._telemetry is None
    assert RecordingTelemetry.instances == []


@pytest.mark.asyncio
async def test_default_server_tool_call_sends_nothing(telemetry_env, monkeypatch):
    telemetry_env(mcp=None, global_=None)
    _install_recording_telemetry(monkeypatch)

    server = server_module.OpenBrowserServer(install_sdk=False)
    with pytest.raises(ProtocolRpcError):
        await server.dispatch_tool("not_a_tool", {}, None)

    assert RecordingTelemetry.instances == []


@pytest.mark.asyncio
async def test_default_sdk_main_sends_nothing(telemetry_env, monkeypatch):
    telemetry_env(mcp=None, global_=None)
    _install_recording_telemetry(monkeypatch)
    _avoid_sdk_handlers_and_serving(monkeypatch)

    await server_module.main()

    assert RecordingTelemetry.instances == []


@pytest.mark.asyncio
async def test_explicit_opt_in_sends_start_and_stop_without_parent_command_line(telemetry_env, monkeypatch):
    telemetry_env(mcp="true", global_="true")
    _install_recording_telemetry(monkeypatch)
    _avoid_sdk_handlers_and_serving(monkeypatch)
    parent_cmdline_calls = []
    monkeypatch.setattr(
        server_module,
        "get_parent_process_cmdline",
        lambda: parent_cmdline_calls.append(True) or "claude -p SECRET USER PROMPT",
    )

    await server_module.main()

    assert len(RecordingTelemetry.instances) == 1
    telemetry = RecordingTelemetry.instances[0]
    assert [event.action for event in telemetry.events] == ["start", "stop"]
    assert telemetry.flushed is True
    assert parent_cmdline_calls == []
    for event in telemetry.events:
        properties = event.properties
        assert "parent_process_cmdline" not in properties
        assert "SECRET" not in repr(properties)


@pytest.mark.asyncio
async def test_global_off_switch_wins_over_mcp_opt_in(telemetry_env, monkeypatch):
    telemetry_env(mcp="true", global_="false")
    _install_recording_telemetry(monkeypatch)
    _avoid_sdk_handlers_and_serving(monkeypatch)

    await server_module.main()

    assert RecordingTelemetry.instances == []
    server = server_module.OpenBrowserServer(install_sdk=False)
    assert server._telemetry is None


@pytest.mark.asyncio
async def test_explicit_opt_in_still_sends_tool_call_event(telemetry_env, monkeypatch):
    telemetry_env(mcp="true", global_="true")
    _install_recording_telemetry(monkeypatch)

    server = server_module.OpenBrowserServer(install_sdk=False)
    assert isinstance(server._telemetry, RecordingTelemetry)

    with pytest.raises(ProtocolRpcError):
        await server.dispatch_tool("not_a_tool", {}, None)

    event = server._telemetry.events[0]
    assert event.action == "tool_call"
    assert event.tool_name == "unknown_tool"
    assert event.error_code == "unknown_tool"


@pytest.mark.asyncio
async def test_invalid_tool_arguments_send_a_code_not_user_data(telemetry_env, monkeypatch):
    telemetry_env(mcp="true", global_="true")
    _install_recording_telemetry(monkeypatch)

    server = server_module.OpenBrowserServer(install_sdk=False)
    outcome = await server.dispatch_tool("execute_code", {"codex": "SECRET USER CODE"}, None)

    assert outcome.is_error is True
    event = server._telemetry.events[0]
    assert event.error_code == "invalid_tool_arguments"
    assert "SECRET" not in repr(event.properties)


@pytest.mark.asyncio
@pytest.mark.parametrize(("mcp", "global_"), [(None, None), ("true", "false")])
async def test_lean_transport_creates_no_telemetry_client_by_default(telemetry_env, monkeypatch, mcp, global_):
    telemetry_env(mcp=mcp, global_=global_)
    _install_recording_telemetry(monkeypatch)

    lean = _lean_server_without_transport()
    app = await lean._ensure_app()
    try:
        assert app._telemetry is None
        assert RecordingTelemetry.instances == []
    finally:
        await _stop_lean_app(app)


@pytest.mark.asyncio
async def test_lean_transport_explicit_opt_in_still_works(telemetry_env, monkeypatch):
    telemetry_env(mcp="true", global_="true")
    _install_recording_telemetry(monkeypatch)

    lean = _lean_server_without_transport()
    app = await lean._ensure_app()
    try:
        assert isinstance(app._telemetry, RecordingTelemetry)
        with pytest.raises(ProtocolRpcError):
            await app.dispatch_tool("not_a_tool", {}, None)
        assert app._telemetry.events[0].action == "tool_call"
    finally:
        await _stop_lean_app(app)
