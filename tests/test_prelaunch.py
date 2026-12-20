"""Unit tests for cold-start optimizations: prelaunch, chrome_args parity, lazy telemetry, thin cold start."""

from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openbrowser.browser import prelaunch as prelaunch_module
from openbrowser.browser.chrome_args import (
    CHROME_DEFAULT_ARGS,
    CHROME_HEADLESS_ARGS,
    CHROME_MACOS_ARGS,
    headless_disabled_feature_args,
    headless_gpu_args,
    merge_and_dedupe_chrome_args,
    without_stealth_unsafe_defaults,
    without_stealth_unsafe_features,
)
from openbrowser.browser.prelaunch import (
    PrelaunchedBrowser,
    try_prelaunch_for_daemon,
    try_prelaunch_for_mcp,
)
from openbrowser.browser.profile import BrowserProfile
from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog
from openbrowser.browser.watchdogs.profile_lease import ProfileLease


@pytest.mark.parametrize("stealth_mode", [False, True])
def test_chrome_args_match_browser_profile_headless(tmp_path, monkeypatch, stealth_mode):
    """Prelaunch headless Chrome args must stay identical to BrowserProfile.get_args()."""
    monkeypatch.delenv("OPENBROWSER_HEADLESS_WEBUI_OMNIBOX", raising=False)
    monkeypatch.delenv("OPENBROWSER_STEALTH", raising=False)
    profile_dir = (tmp_path / "profile").resolve()
    profile = BrowserProfile(
        headless=True,
        stealth_mode=stealth_mode,
        user_data_dir=str(profile_dir),
        downloads_path=str(tmp_path / "downloads"),
        args=["--use-mock-keychain", "--openbrowser-instance-id=test-id"],
        enable_default_extensions=False,
        window_size={"width": 1280, "height": 800},
    )
    expected = set(profile.get_args())
    default_args = (
        CHROME_DEFAULT_ARGS
        if not stealth_mode
        else without_stealth_unsafe_features(without_stealth_unsafe_defaults(CHROME_DEFAULT_ARGS))
    )
    actual = set(
        merge_and_dedupe_chrome_args(
            [
                *default_args,
                "--use-mock-keychain",
                "--openbrowser-instance-id=test-id",
                f"--user-data-dir={profile_dir}",
                "--profile-directory=Default",
                *CHROME_HEADLESS_ARGS,
                *headless_disabled_feature_args({}),
                *headless_gpu_args({}, stealth=stealth_mode),
                *(CHROME_MACOS_ARGS if sys.platform == "darwin" else []),
            ]
        )
    )
    assert expected == actual


@pytest.mark.parametrize(("stealth_mode", "expect_unsafe"), [(None, False), (False, True)])
def test_prelaunch_launch_args_follow_stealth_flag_policy(tmp_path, monkeypatch, stealth_mode, expect_unsafe):
    from openbrowser.browser.chrome_args import (
        CHROME_STEALTH_UNSAFE_DEFAULT_ARGS,
        CHROME_STEALTH_UNSAFE_FEATURES,
    )

    monkeypatch.delenv("OPENBROWSER_STEALTH", raising=False)
    fake_chrome = tmp_path / "chrome"
    fake_chrome.write_text("#!/bin/sh\n")
    fake_chrome.chmod(0o755)
    prepared = prelaunch_module._prepare_prelaunch_handle(
        {
            "executable_path": str(fake_chrome),
            "enable_default_extensions": False,
            "stealth_mode": stealth_mode,
        },
        user_data_dir=tmp_path / "profile",
        instance_id="test-instance",
        headless=True,
        env={},
    )
    assert prepared is not None
    _, launch_args, base_launch_args, _, _, _, _, lease = prepared
    try:
        for unsafe_arg in CHROME_STEALTH_UNSAFE_DEFAULT_ARGS:
            assert (unsafe_arg in base_launch_args) is expect_unsafe
            assert (unsafe_arg in launch_args) is expect_unsafe
        for args in (base_launch_args, launch_args):
            disabled = {
                feature
                for argument in args
                if argument.startswith("--disable-features=")
                for feature in argument.split("=", 1)[1].split(",")
            }
            for unsafe_feature in CHROME_STEALTH_UNSAFE_FEATURES:
                assert (unsafe_feature in disabled) is expect_unsafe
    finally:
        lease.release()


@pytest.mark.asyncio
async def test_prelaunch_for_daemon_fails_closed_on_missing_or_invalid_config(tmp_path):
    env = {"OPENBROWSER_CONFIG_DIR": str(tmp_path), "OPENBROWSER_HEADLESS": "true"}
    assert await try_prelaunch_for_daemon(env) is None

    (tmp_path / "config.json").write_text("NOT VALID JSON {{{")
    assert await try_prelaunch_for_daemon(env) is None


@pytest.mark.asyncio
async def test_prelaunch_for_daemon_fails_closed_on_unsupported_profile_keys(tmp_path):
    fake_chrome = tmp_path / "chrome"
    fake_chrome.write_text("#!/bin/sh\n")
    fake_chrome.chmod(0o755)

    for extra in (
        {"cdp_url": "http://127.0.0.1:9222"},
        {"proxy": {"server": "http://proxy.local:8080"}},
        {"enable_default_extensions": True},
    ):
        cfg = {
            "browser_profile": {
                "bench": {
                    "id": "bench",
                    "default": True,
                    "headless": True,
                    "executable_path": str(fake_chrome),
                    "enable_default_extensions": False,
                    **extra,
                }
            }
        }
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        env = {"OPENBROWSER_CONFIG_DIR": str(tmp_path), "OPENBROWSER_HEADLESS": "true"}
        assert await try_prelaunch_for_daemon(env) is None


@pytest.mark.asyncio
async def test_prelaunch_for_mcp_skips_when_executable_missing(tmp_path):
    cfg = {
        "browser_profile": {
            "id": "bench",
            "default": True,
            "headless": True,
            "executable_path": str(tmp_path / "nonexistent-chrome"),
            "enable_default_extensions": False,
        }
    }
    res = await try_prelaunch_for_mcp(
        cfg,
        managed_default_dir=tmp_path / "mcp-ctx",
        owner_id="ctx-1",
        profiles_dir=tmp_path / "profiles",
        env={"OPENBROWSER_HEADLESS": "true"},
    )
    assert res is None


@pytest.mark.asyncio
async def test_try_adopt_prelaunched_aborts_on_arg_mismatch(tmp_path):
    profile_dir = (tmp_path / "profile").resolve()
    profile_dir.mkdir()
    lease = ProfileLease(profile_dir, instance_id="inst-1", owner_pid=1234, owner_start_time=10.0)
    lease.acquire()
    fake_subproc = SimpleNamespace(
        pid=9999,
        returncode=None,
        terminate=MagicMock(),
        kill=MagicMock(),
        wait=AsyncMock(return_value=0),
    )
    pre = PrelaunchedBrowser(
        subprocess=fake_subproc,  # type: ignore[arg-type]
        debug_port=9223,
        user_data_dir=str(profile_dir),
        profile_directory="Default",
        executable_path="/native/chrome",
        ownership_marker="--openbrowser-instance-id=inst-1",
        instance_id="inst-1",
        profile_lease=lease,
        base_launch_args=("--headless=new", "--user-data-dir=" + str(profile_dir)),
    )
    profile = SimpleNamespace(
        user_data_dir=str(profile_dir),
        executable_path="/native/chrome",
        get_args=lambda: ["--headless=new", "--different-flag", f"--user-data-dir={profile_dir}"],
    )
    session = SimpleNamespace(browser_profile=profile, id="sess", logger=MagicMock())
    watchdog = LocalBrowserWatchdog.model_construct(browser_session=session, event_bus=MagicMock())

    adopted = await watchdog._try_adopt_prelaunched(pre, profile)
    assert adopted is None
    fake_subproc.terminate.assert_called_once()
    assert lease.acquired is False


@pytest.mark.asyncio
async def test_prelaunch_abort_keeps_lease_when_process_does_not_exit(tmp_path):
    profile_dir = (tmp_path / "profile").resolve()
    profile_dir.mkdir()
    lease = ProfileLease(profile_dir, instance_id="inst-1", owner_pid=1234, owner_start_time=10.0)
    lease.acquire()
    fake_subproc = SimpleNamespace(
        pid=9999,
        returncode=None,
        terminate=MagicMock(),
        kill=MagicMock(),
        wait=AsyncMock(side_effect=(TimeoutError(), TimeoutError())),
    )
    pre = PrelaunchedBrowser(
        subprocess=fake_subproc,  # type: ignore[arg-type]
        debug_port=9223,
        user_data_dir=str(profile_dir),
        profile_directory="Default",
        executable_path="/native/chrome",
        ownership_marker="--openbrowser-instance-id=inst-1",
        instance_id="inst-1",
        profile_lease=lease,
        base_launch_args=(),
    )

    assert await pre.abort() is False
    assert lease.acquired is True
    fake_subproc.terminate.assert_called_once()
    fake_subproc.kill.assert_called_once()


@pytest.mark.asyncio
async def test_prelaunch_abort_retires_helpers_after_root_exit(tmp_path):
    profile_dir = (tmp_path / "profile").resolve()
    profile_dir.mkdir()
    lease = ProfileLease(profile_dir, instance_id="inst-1", owner_pid=1234, owner_start_time=10.0)
    lease.acquire()
    fake_subproc = SimpleNamespace(
        pid=9999,
        returncode=0,
        terminate=MagicMock(),
        kill=MagicMock(),
        wait=AsyncMock(return_value=0),
    )
    pre = PrelaunchedBrowser(
        subprocess=fake_subproc,  # type: ignore[arg-type]
        debug_port=9223,
        user_data_dir=str(profile_dir),
        profile_directory="Default",
        executable_path="/native/chrome",
        ownership_marker="--openbrowser-instance-id=inst-1",
        instance_id="inst-1",
        profile_lease=lease,
        base_launch_args=(),
        process_group=True,
    )
    checks = 0

    def killpg(_pid, sig):
        nonlocal checks
        if sig == 0:
            checks += 1
            if checks >= 2:
                raise ProcessLookupError
        return None

    with (
        patch("openbrowser.browser.prelaunch.os.killpg", side_effect=killpg),
        patch("openbrowser.browser.prelaunch.asyncio.sleep", new_callable=AsyncMock),
    ):
        assert await pre.abort() is True
    assert lease.acquired is False


@pytest.mark.asyncio
async def test_prelaunch_abort_kills_the_owned_process_group(tmp_path):
    profile_dir = (tmp_path / "profile").resolve()
    profile_dir.mkdir()
    lease = ProfileLease(profile_dir, instance_id="inst-1", owner_pid=1234, owner_start_time=10.0)
    lease.acquire()
    fake_subproc = SimpleNamespace(
        pid=9999,
        returncode=None,
        terminate=MagicMock(),
        kill=MagicMock(),
        wait=AsyncMock(side_effect=(TimeoutError(), 0)),
    )
    pre = PrelaunchedBrowser(
        subprocess=fake_subproc,  # type: ignore[arg-type]
        debug_port=9223,
        user_data_dir=str(profile_dir),
        profile_directory="Default",
        executable_path="/native/chrome",
        ownership_marker="--openbrowser-instance-id=inst-1",
        instance_id="inst-1",
        profile_lease=lease,
        base_launch_args=(),
        process_group=True,
    )

    checks = 0

    def killpg(_pid, sig):
        nonlocal checks
        if sig == 0:
            checks += 1
            if checks >= 2:
                raise ProcessLookupError
        return None

    with (
        patch("openbrowser.browser.prelaunch.os.killpg", side_effect=killpg) as killpg_mock,
        patch("openbrowser.browser.prelaunch.asyncio.sleep", new_callable=AsyncMock),
    ):
        assert await pre.abort() is True
    assert killpg_mock.call_args_list[0].args[0] == 9999
    assert lease.acquired is False


@pytest.mark.asyncio
async def test_failed_prelaunch_abort_through_adoption_keeps_ownership(tmp_path):
    from openbrowser.browser.prelaunch import PrelaunchCleanupError

    profile_dir = (tmp_path / "profile").resolve()
    profile_dir.mkdir()
    lease = ProfileLease(profile_dir, instance_id="inst-1", owner_pid=1234, owner_start_time=10.0)
    lease.acquire()
    pre = SimpleNamespace(
        user_data_dir=str(profile_dir / "other"),
        executable_path="/native/chrome",
        subprocess=SimpleNamespace(returncode=None),
        base_launch_args=(),
        abort=AsyncMock(return_value=False),
    )
    profile = SimpleNamespace(
        user_data_dir=str(profile_dir),
        executable_path="/native/chrome",
        get_args=lambda: [f"--user-data-dir={profile_dir}"],
    )
    session = SimpleNamespace(browser_profile=profile, id="sess", logger=MagicMock())
    watchdog = LocalBrowserWatchdog.model_construct(browser_session=session, event_bus=MagicMock())

    with pytest.raises(PrelaunchCleanupError):
        await watchdog._try_adopt_prelaunched(pre, profile)
    assert lease.acquired is True


def test_thin_client_start_and_execute_sync_declines_when_socket_or_pid_exists(tmp_path, monkeypatch):
    from openbrowser.daemon.thin_client import start_and_execute_sync

    sock = tmp_path / "daemon.sock"
    pid = tmp_path / "daemon.pid"
    monkeypatch.setenv("OPENBROWSER_SOCKET", str(sock))

    pid.write_text("12345")
    assert start_and_execute_sync("print(1)") is None

    pid.unlink()
    sock.write_text("not-a-socket")
    assert start_and_execute_sync("print(1)") is None


def test_product_telemetry_defers_posthog_import_until_flush(monkeypatch):
    """Initializing ProductTelemetry with telemetry enabled must not eagerly import posthog."""
    from openbrowser.telemetry.service import ProductTelemetry

    closure_cells = ProductTelemetry.__closure__
    assert closure_cells is not None
    closure = dict(zip(ProductTelemetry.__code__.co_freevars, closure_cells, strict=True))
    instance_cache = closure["instance"].cell_contents
    fake_posthog_client = MagicMock()
    fake_posthog_mod = SimpleNamespace(Posthog=MagicMock(return_value=fake_posthog_client))

    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "true")
    monkeypatch.setattr(
        "openbrowser.telemetry.service.CONFIG",
        SimpleNamespace(ANONYMIZED_TELEMETRY=True, OPENBROWSER_LOGGING_LEVEL="warning"),
    )
    monkeypatch.delitem(sys.modules, "posthog", raising=False)

    with patch.dict(sys.modules, {"posthog": fake_posthog_mod}):
        previous_instance = instance_cache[0]
        instance_cache[0] = None
        telemetry = None
        try:
            telemetry = ProductTelemetry()
            # Posthog constructor must not have been called synchronously in __init__.
            fake_posthog_mod.Posthog.assert_not_called()
            assert telemetry._posthog_client is None
            # flush() with no queued events also avoids importing posthog.
            telemetry.flush()
            fake_posthog_mod.Posthog.assert_not_called()

            event = SimpleNamespace(name="test_event", properties={"k": "v"})
            telemetry.capture(event)  # type: ignore[arg-type]
            telemetry.flush()
            fake_posthog_mod.Posthog.assert_called_once()
            fake_posthog_client.capture.assert_called_once()
            fake_posthog_client.flush.assert_called_once()
        finally:
            if telemetry is not None and telemetry._init_thread is not None and telemetry._init_thread.is_alive():
                telemetry.flush()
            instance_cache[0] = previous_instance


def test_prelaunch_rejects_container_sandbox_opt_ins(monkeypatch):
    from openbrowser.browser.prelaunch import _validate_simple_profile

    profile = {"enable_default_extensions": False}
    assert _validate_simple_profile(profile, {"OPENBROWSER_ALLOW_NO_SANDBOX": "true"}) is False
    assert _validate_simple_profile(profile, {"IN_DOCKER": "true"}) is False

    import openbrowser.browser.prelaunch as prelaunch_module

    monkeypatch.setattr(prelaunch_module.sys, "platform", "linux")
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    assert _validate_simple_profile(profile, {"OPENBROWSER_HEADLESS": "true"}) is False


def test_prelaunch_fast_detector_sees_nested_pid_namespace(monkeypatch):
    import openbrowser.browser.prelaunch as prelaunch_module

    class FakePath:
        def __init__(self, value):
            self.value = str(value)

        def exists(self):
            return False

        def read_text(self, *args, **kwargs):
            if self.value == "/proc/self/status":
                return "Name:\tpython\nNSpid:\t4321\t1\n"
            if self.value == "/proc/1/cgroup":
                return "0::/\n"
            if self.value == "/proc/self/mountinfo":
                return ""
            raise FileNotFoundError(self.value)

    monkeypatch.setattr(prelaunch_module.sys, "platform", "linux")
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(prelaunch_module, "Path", FakePath)

    assert prelaunch_module._is_in_docker_fast() is True


@pytest.mark.asyncio
async def test_prelaunch_subprocess_uses_devnull_stdout(tmp_path):
    """The prelaunch path must not leave Chromium stdout on an undrained pipe."""
    import openbrowser.browser.prelaunch as prelaunch_module

    lease = MagicMock()
    prepared = (
        str(tmp_path / "chrome"),
        ("--headless=new",),
        ("--headless=new",),
        tmp_path,
        "Default",
        "--openbrowser-instance-id=test",
        9222,
        lease,
    )
    process = MagicMock()
    process.pid = 12345
    with (
        patch.object(prelaunch_module, "_prepare_prelaunch_handle", return_value=prepared),
        patch.object(
            prelaunch_module.asyncio,
            "create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=process,
        ) as spawn,
    ):
        result = await prelaunch_module._prelaunch_with_profile_data(
            {},
            user_data_dir=tmp_path,
            instance_id="test",
            headless=True,
            env={},
        )

    assert result is not None
    assert spawn.await_args.kwargs["stdout"] is asyncio.subprocess.DEVNULL
    assert spawn.await_args.kwargs["stderr"] is asyncio.subprocess.PIPE


@pytest.mark.parametrize(("restore", "expect_blank"), [(5, True), (None, True), (1, False), (4, False)])
def test_prelaunch_existing_profile_blank_follows_startup_preferences(tmp_path, restore, expect_blank):
    fake_chrome = tmp_path / "chrome"
    fake_chrome.write_text("#!/bin/sh\n")
    fake_chrome.chmod(0o755)
    profile_dir = tmp_path / "profile"
    default = profile_dir / "Default"
    default.mkdir(parents=True)
    session = {} if restore is None else {"restore_on_startup": restore}
    (default / "Preferences").write_text(json.dumps({"session": session}))
    prepared = prelaunch_module._prepare_prelaunch_handle(
        {"executable_path": str(fake_chrome), "enable_default_extensions": False},
        user_data_dir=profile_dir,
        instance_id="test-instance",
        headless=True,
        env={},
    )
    assert prepared is not None
    _, launch_args, _, _, _, _, _, lease = prepared
    try:
        assert (launch_args[-1] == "about:blank") is expect_blank
    finally:
        lease.release()


def test_prelaunch_resolves_installed_browser_when_config_omits_executable(tmp_path, monkeypatch):
    fake_chrome = tmp_path / "chrome"
    fake_chrome.write_text("#!/bin/sh\n")
    fake_chrome.chmod(0o755)
    calls: list[bool] = []

    def resolver(*, prefer_headless_shell: bool = False) -> str:
        calls.append(prefer_headless_shell)
        return str(fake_chrome)

    monkeypatch.setattr(prelaunch_module, "find_installed_browser_path", resolver)
    prepared = prelaunch_module._prepare_prelaunch_handle(
        {"enable_default_extensions": False},
        user_data_dir=tmp_path / "profile",
        instance_id="resolve-instance",
        headless=True,
        env={},
    )
    assert prepared is not None
    executable_path, _, _, _, _, ownership_marker, _, lease = prepared
    try:
        assert executable_path == str(fake_chrome)
        assert ownership_marker == "--openbrowser-instance-id=resolve-instance"
        assert calls == [False]
    finally:
        lease.release()


def test_prelaunch_resolution_prefers_headless_shell_when_profile_requests_it(tmp_path, monkeypatch):
    fake_shell = tmp_path / "chrome-headless-shell"
    fake_shell.write_text("#!/bin/sh\n")
    fake_shell.chmod(0o755)
    calls: list[bool] = []

    def resolver(*, prefer_headless_shell: bool = False) -> str:
        calls.append(prefer_headless_shell)
        return str(fake_shell)

    monkeypatch.setattr(prelaunch_module, "find_installed_browser_path", resolver)
    prepared = prelaunch_module._prepare_prelaunch_handle(
        {"enable_default_extensions": False, "use_headless_shell": True},
        user_data_dir=tmp_path / "profile",
        instance_id="shell-instance",
        headless=True,
        env={},
    )
    assert prepared is not None
    executable_path, _, _, _, _, _, _, lease = prepared
    try:
        assert executable_path == str(fake_shell)
        assert calls == [True]
    finally:
        lease.release()


def test_prelaunch_declines_low_memory_and_locale_profiles(tmp_path):
    fake_chrome = tmp_path / "chrome"
    fake_chrome.write_text("#!/bin/sh\n")
    fake_chrome.chmod(0o755)
    for extra in ({"low_memory": True}, {"locale": "en-US"}):
        prepared = prelaunch_module._prepare_prelaunch_handle(
            {"executable_path": str(fake_chrome), "enable_default_extensions": False, **extra},
            user_data_dir=tmp_path / "profile",
            instance_id="declined",
            headless=True,
            env={},
        )
        assert prepared is None


def test_prelaunch_declines_low_memory_env(tmp_path):
    fake_chrome = tmp_path / "chrome"
    fake_chrome.write_text("#!/bin/sh\n")
    fake_chrome.chmod(0o755)
    prepared = prelaunch_module._prepare_prelaunch_handle(
        {"executable_path": str(fake_chrome), "enable_default_extensions": False},
        user_data_dir=tmp_path / "profile",
        instance_id="declined",
        headless=True,
        env={"OPENBROWSER_LOW_MEMORY": "1"},
    )
    assert prepared is None


@pytest.mark.asyncio
async def test_prelaunch_for_daemon_respects_profile_headless_false(tmp_path, monkeypatch):
    cfg = {
        "browser_profile": {
            "bench": {
                "id": "bench",
                "default": True,
                "headless": False,
                "enable_default_extensions": False,
            }
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    resolver = MagicMock(return_value=None)
    monkeypatch.setattr(prelaunch_module, "find_installed_browser_path", resolver)
    env = {"OPENBROWSER_CONFIG_DIR": str(tmp_path)}
    assert await try_prelaunch_for_daemon(env) is None
    resolver.assert_not_called()


@pytest.mark.asyncio
async def test_prelaunch_for_daemon_headless_env_override_wins(tmp_path, monkeypatch):
    cfg = {
        "browser_profile": {
            "bench": {
                "id": "bench",
                "default": True,
                "headless": False,
                "enable_default_extensions": False,
            }
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    resolver = MagicMock(return_value=None)
    monkeypatch.setattr(prelaunch_module, "find_installed_browser_path", resolver)
    env = {"OPENBROWSER_CONFIG_DIR": str(tmp_path), "OPENBROWSER_HEADLESS": "true"}
    assert await try_prelaunch_for_daemon(env) is None
    resolver.assert_called_once_with(prefer_headless_shell=False)


@pytest.mark.asyncio
async def test_try_adopt_prelaunched_resolves_missing_profile_executable(tmp_path, monkeypatch):
    profile_dir = (tmp_path / "profile").resolve()
    profile_dir.mkdir()
    lease = ProfileLease(profile_dir, instance_id="inst-1", owner_pid=1234, owner_start_time=10.0)
    lease.acquire()
    fake_subproc = SimpleNamespace(
        pid=9999,
        returncode=None,
        terminate=MagicMock(),
        kill=MagicMock(),
        wait=AsyncMock(return_value=0),
    )
    pre = PrelaunchedBrowser(
        subprocess=fake_subproc,  # type: ignore[arg-type]
        debug_port=9223,
        user_data_dir=str(profile_dir),
        profile_directory="Default",
        executable_path="/resolved/chrome",
        ownership_marker="--openbrowser-instance-id=inst-1",
        instance_id="inst-1",
        profile_lease=lease,
        base_launch_args=("--headless=new", "--user-data-dir=" + str(profile_dir)),
    )
    profile = SimpleNamespace(
        user_data_dir=str(profile_dir),
        executable_path=None,
        use_headless_shell=True,
        get_args=lambda: ["--headless=new", "--different-flag", f"--user-data-dir={profile_dir}"],
    )
    resolver = MagicMock(return_value="/resolved/chrome")
    monkeypatch.setattr(LocalBrowserWatchdog, "_find_installed_browser_path", staticmethod(resolver))
    session = SimpleNamespace(browser_profile=profile, id="sess", logger=MagicMock())
    watchdog = LocalBrowserWatchdog.model_construct(browser_session=session, event_bus=MagicMock())

    adopted = await watchdog._try_adopt_prelaunched(pre, profile)
    assert adopted is None
    resolver.assert_called_once_with(prefer_headless_shell=True)
    fake_subproc.terminate.assert_called_once()
    assert lease.acquired is False


def test_expected_spawn_args_include_stealth_user_agent(monkeypatch):
    from openbrowser.browser import chrome_args as chrome_args_module

    monkeypatch.setattr(
        chrome_args_module,
        "with_stealth_user_agent",
        lambda args, executable: [*args, f"--user-agent=normalized:{executable}"],
    )
    profile = SimpleNamespace(
        get_args=lambda: ["--headless=new", "--openbrowser-instance-id=x"],
        stealth_enabled=lambda: True,
    )
    args = LocalBrowserWatchdog._expected_spawn_args(profile, "/native/chrome")
    assert args == {"--headless=new", "--user-agent=normalized:/native/chrome"}


def test_expected_spawn_args_filter_ownership_marker_without_stealth():
    profile = SimpleNamespace(
        get_args=lambda: ["--headless=new", "--openbrowser-instance-id=x"],
        stealth_enabled=lambda: False,
    )
    assert LocalBrowserWatchdog._expected_spawn_args(profile, None) == {"--headless=new"}
