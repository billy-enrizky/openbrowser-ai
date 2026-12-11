"""Auth uses execute_code reset_before inside one native context and profile."""

from __future__ import annotations

import json
import socket
import subprocess
from types import SimpleNamespace

import pytest

from benchmarks.interactive.adapters import openbrowser_mcp
from benchmarks.interactive.adapters.base import RunContext
from benchmarks.interactive.fixtures.server import ACCOUNT_SECRET


@pytest.fixture(autouse=True)
def no_native_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("auth tests require fake native I/O")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def context(tmp_path):
    return RunContext(
        task="auth",
        arm="openbrowser-mcp-fast",
        sample=0,
        base_url="http://fixture.invalid",
        root=tmp_path,
        downloads=tmp_path / "downloads",
        profile=tmp_path / "profile",
        home=tmp_path / "home",
        tmp=tmp_path / "tmp",
        config=tmp_path / "config",
        session="auth",
    )


def setup_arm(monkeypatch, ctx, *, read_error=None):
    events = []

    def call(name, args, **kwargs):
        events.append((name, dict(args)))
        if name == "create_context":
            return json.dumps({"context_id": "context"})
        if name == "close_context":
            return json.dumps({"status": "closed"})
        if name == "execute_code":
            if args.get("reset_before") is True and read_error is not None:
                raise openbrowser_mcp.ModernMcpError(read_error)
            return json.dumps({"secret": ACCOUNT_SECRET})
        raise AssertionError(f"unexpected tool {name}")

    client = SimpleNamespace(process=None, call_tool_text=call)
    arm = openbrowser_mcp.OpenBrowserMcpArm(binary="/fake/openbrowser-ai", fast_selectors=True)
    monkeypatch.setattr(openbrowser_mcp, "_write_config", lambda *a, **kw: None)
    monkeypatch.setattr(openbrowser_mcp, "verify_mock_keychain", lambda *a: True)
    monkeypatch.setattr(openbrowser_mcp, "browser_launch_checkpoint", lambda marker: events.append(("checkpoint", {})))
    monkeypatch.setattr(arm, "_start", lambda *a: client)
    monkeypatch.setattr(arm, "_mock_keychain_profile", lambda *a: str(ctx.profile))
    return arm, events


def test_auth_resets_browser_in_same_context(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    arm, events = setup_arm(monkeypatch, ctx)
    result = arm.run(ctx, cleanup=False)
    assert result.ok is True
    names = [name for name, _ in events]
    assert names == ["create_context", "execute_code", "checkpoint", "execute_code"]
    executes = [args for name, args in events if name == "execute_code"]
    assert [args["context_id"] for args in executes] == ["context", "context"]
    assert "reset_before" not in executes[0]
    assert executes[1]["reset_before"] is True
    assert arm._context_id == "context"
    assert result.tool_calls == 3


def test_auth_without_restart_does_not_set_reset_before(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    arm, events = setup_arm(monkeypatch, ctx)
    result = arm.run(ctx, cleanup=False, restart_for_auth=False)
    assert result.ok is True
    names = [name for name, _ in events]
    assert names == ["create_context", "execute_code", "execute_code"]
    executes = [args for name, args in events if name == "execute_code"]
    assert executes[1]["reset_before"] is False
    assert result.tool_calls == 3


def test_auth_rejects_failed_reset_before(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    arm, events = setup_arm(monkeypatch, ctx, read_error="reset_before failed")
    result = arm.run(ctx, cleanup=False)
    assert result.ok is False
    assert "reset_before failed" in result.error
    assert sum(name == "execute_code" for name, _ in events) == 2
