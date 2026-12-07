"""Regression tests for managed MCP profile cleanup and stale sweeping."""

from __future__ import annotations

import asyncio
import json
import os
import time
from unittest.mock import AsyncMock, MagicMock, patch

import psutil
import pytest

from openbrowser.browser.watchdogs.profile_lease import ProfileLease
from openbrowser.mcp import server as mcp_mod
from openbrowser.mcp.server import OpenBrowserContext, _CleanupOutcome


def _make_profile(owner):
    path = owner._get_managed_profile_dir()
    (path / "marker.txt").write_text("profile data", encoding="utf-8")
    return path


def _age(path, *, days: float = 8) -> None:
    old = time.time() - days * 24 * 60 * 60
    os.utime(path, (old, old))


def _cookie(name: str, value: str) -> dict[str, object]:
    return {
        "name": name,
        "value": value,
        "domain": "example.com",
        "path": "/",
    }


@pytest.mark.asyncio
async def test_modern_context_close_removes_managed_profile(mcp_server):
    owner = OpenBrowserContext(mcp_server, "ctx-close")
    profile = _make_profile(owner)

    await owner._close_owned()

    assert not profile.exists()


@pytest.mark.asyncio
async def test_legacy_server_shutdown_removes_managed_profile(mcp_server):
    profile = _make_profile(mcp_server)

    await mcp_server._shutdown_locked()

    assert not profile.exists()


@pytest.mark.asyncio
async def test_login_state_survives_managed_profile_removal(mcp_server):
    profile = _make_profile(mcp_server)
    (profile / "storage_state.json").write_text(
        json.dumps({"cookies": [_cookie("managed", "new")], "origins": []}),
        encoding="utf-8",
    )
    default_state = profile.parent / "default" / "storage_state.json"
    default_state.parent.mkdir(parents=True)
    default_state.write_text(
        json.dumps({"cookies": [_cookie("existing", "old")], "origins": []}),
        encoding="utf-8",
    )

    await mcp_server._shutdown_locked()

    assert not profile.exists()
    merged = json.loads(default_state.read_text(encoding="utf-8"))
    cookies = {cookie["name"]: cookie["value"] for cookie in merged["cookies"]}
    assert cookies == {"existing": "old", "managed": "new"}


@pytest.mark.asyncio
async def test_persistent_storage_keeps_legacy_profile(mcp_server, tmp_path):
    mcp_server.config = {
        "browser_profile": {
            "storage_state": str(tmp_path / "persistent-state.json"),
        }
    }
    profile = _make_profile(mcp_server)

    await mcp_server._shutdown_locked()

    assert profile.exists()


@pytest.mark.asyncio
async def test_explicit_profile_persistence_opt_out_keeps_profile(mcp_server, monkeypatch):
    monkeypatch.setenv("OPENBROWSER_MCP_PROFILE_PERSISTENCE", "true")
    mcp_server.config = {"browser_profile": {}}
    profile = _make_profile(mcp_server)

    await mcp_server._shutdown_locked()

    assert profile.exists()


@pytest.mark.asyncio
async def test_failed_close_retains_managed_profile(mcp_server):
    profile = _make_profile(mcp_server)
    mcp_server.browser_session = MagicMock()

    with (
        patch.object(
            mcp_server,
            "_kill_session_safely",
            new_callable=AsyncMock,
            return_value=_CleanupOutcome(False),
        ),
        pytest.raises(RuntimeError, match="Unable to safely close"),
    ):
        await mcp_server._shutdown_owner_locked()

    assert profile.exists()


@pytest.mark.asyncio
async def test_live_profile_lease_prevents_cleanup(mcp_server):
    profile = _make_profile(mcp_server)
    lease = ProfileLease(profile)
    lease.acquire()
    try:
        await mcp_server._shutdown_locked()
        assert profile.exists()
    finally:
        lease.release()


@pytest.mark.asyncio
async def test_start_cleanup_task_runs_the_stale_sweep(mcp_server, monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_mod, "_sweep_stale_managed_profiles", lambda: calls.append(True))

    await mcp_server._start_cleanup_task()
    mcp_server._cleanup_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await mcp_server._cleanup_task

    assert calls == [True]


@pytest.mark.asyncio
async def test_profile_persistence_does_not_disable_the_stale_sweep(mcp_server, monkeypatch):
    calls = []
    monkeypatch.setenv("OPENBROWSER_MCP_PROFILE_PERSISTENCE", "true")
    monkeypatch.setattr(mcp_mod, "_sweep_stale_managed_profiles", lambda: calls.append(True))

    await mcp_server._start_cleanup_task()
    mcp_server._cleanup_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await mcp_server._cleanup_task

    assert calls == [True]


def test_stale_sweep_keeps_marked_persistent_profile(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    persistent = profiles / "mcp-persistent"
    persistent.mkdir()
    (persistent / mcp_mod._MCP_PROFILE_PERSISTENCE_MARKER).touch()
    _age(persistent, days=30)

    assert mcp_mod._sweep_stale_managed_profiles(profiles) == []
    assert persistent.exists()


def test_get_managed_profile_dir_marks_persistence(mcp_server, monkeypatch):
    monkeypatch.setenv("OPENBROWSER_MCP_PROFILE_PERSISTENCE", "true")

    profile = mcp_server._get_managed_profile_dir()

    assert (profile / mcp_mod._MCP_PROFILE_PERSISTENCE_MARKER).exists()


def test_stale_sweep_removes_old_mcp_profiles_and_keeps_recent_ones(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    old = profiles / "mcp-old"
    recent = profiles / "mcp-recent"
    other = profiles / "custom-old"
    default = profiles / "default"
    for path in (old, recent, other, default):
        path.mkdir()
        (path / "marker.txt").write_text("data", encoding="utf-8")
    _age(old)
    _age(other)
    _age(default)

    removed = mcp_mod._sweep_stale_managed_profiles(profiles)

    assert removed == [old]
    assert not old.exists()
    assert recent.exists()
    assert other.exists()
    assert default.exists()


def test_stale_sweep_honors_count_and_byte_budgets(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    first = profiles / "mcp-first"
    second = profiles / "mcp-second"
    for path in (first, second):
        path.mkdir()
        (path / "marker.txt").write_text("data", encoding="utf-8")
        _age(path)

    removed = mcp_mod._sweep_stale_managed_profiles(profiles, max_count=1)
    assert len(removed) == 1
    remaining = second if removed[0] == first else first
    assert remaining.exists()

    assert mcp_mod._sweep_stale_managed_profiles(profiles, max_bytes=1) == []
    assert remaining.exists()


def test_stale_sweep_selects_oldest_profile_beyond_scan_cap(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    old = profiles / "mcp-zz-old"
    old.mkdir()
    (old / "marker.txt").write_text("old", encoding="utf-8")
    _age(old, days=30)
    for index in range(33):
        recent = profiles / f"mcp-recent-{index:02d}"
        recent.mkdir()
        (recent / "marker.txt").write_text("recent", encoding="utf-8")

    removed = mcp_mod._sweep_stale_managed_profiles(profiles, max_count=1)

    assert removed == [old]
    assert not old.exists()


def test_stale_sweep_does_not_merge_old_login_state(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    old = profiles / "mcp-old"
    old.mkdir()
    (old / "storage_state.json").write_text(
        json.dumps({"cookies": [_cookie("stale", "old")], "origins": []}),
        encoding="utf-8",
    )
    default_state = profiles / "default" / "storage_state.json"
    default_state.parent.mkdir()
    default_state.write_text(
        json.dumps({"cookies": [_cookie("current", "new")], "origins": []}),
        encoding="utf-8",
    )
    _age(old, days=30)

    removed = mcp_mod._sweep_stale_managed_profiles(profiles)

    assert removed == [old]
    merged = json.loads(default_state.read_text(encoding="utf-8"))
    cookies = {cookie["name"]: cookie["value"] for cookie in merged["cookies"]}
    assert cookies == {"current": "new"}


def test_close_waits_for_the_cleanup_lock(tmp_path):
    from filelock import FileLock

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    managed = profiles / "mcp-locked"
    managed.mkdir()
    (managed / "storage_state.json").write_text(
        json.dumps({"cookies": [_cookie("managed", "value")], "origins": []}),
        encoding="utf-8",
    )
    lock = FileLock(str(profiles / mcp_mod._MCP_PROFILE_CLEANUP_LOCK))
    lock.acquire(timeout=0)
    try:
        removed = mcp_mod._remove_managed_profile_dir(
            managed,
            profiles_root=profiles,
            skip_live_owner=False,
        )
    finally:
        lock.release()

    assert removed is False
    assert managed.exists()


def test_stale_sweep_skips_symlinks_and_live_ownership(tmp_path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    target = tmp_path / "outside"
    target.mkdir()
    (target / "marker.txt").write_text("outside", encoding="utf-8")
    link = profiles / "mcp-link"
    link.symlink_to(target, target_is_directory=True)

    owned = profiles / "mcp-owned"
    owned.mkdir()
    (owned / "marker.txt").write_text("data", encoding="utf-8")
    metadata = {
        "schema_version": ProfileLease.SCHEMA_VERSION,
        "profile_dir": str(owned.resolve()),
        "instance_id": "live-owner",
        "owner_pid": os.getpid(),
        "owner_start_time": psutil.Process().create_time(),
        "browser": None,
    }
    (owned / ProfileLease.METADATA_FILENAME).write_text(json.dumps(metadata), encoding="utf-8")
    _age(owned)

    removed = mcp_mod._sweep_stale_managed_profiles(profiles)

    assert removed == []
    assert link.exists()
    assert target.exists()
    assert owned.exists()


def test_stale_sweep_skips_when_creation_lock_is_held(tmp_path):
    from filelock import FileLock

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    old = profiles / "mcp-old"
    old.mkdir()
    _age(old)
    lock = FileLock(str(profiles / mcp_mod._MCP_PROFILE_CLEANUP_LOCK))
    lock.acquire(timeout=0)
    try:
        assert mcp_mod._sweep_stale_managed_profiles(profiles) == []
        assert old.exists()
    finally:
        lock.release()


def test_mcp_profile_disables_default_extensions_by_default(mcp_server):
    mcp_server.config = {"browser_profile": {}}

    profile = mcp_server._build_browser_profile()

    assert profile.enable_default_extensions is False


def test_mcp_profile_allows_explicit_default_extension_opt_in(mcp_server):
    mcp_server.config = {"browser_profile": {"enable_default_extensions": True}}

    profile = mcp_server._build_browser_profile()

    assert profile.enable_default_extensions is True
