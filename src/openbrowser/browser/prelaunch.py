"""Lightweight local Chromium pre-launch helper.

Starts Chromium with the exact profile lease, pristine blank-page fence,
ownership marker, and launch arguments *before* heavy Python stacks
(``pydantic``, ``openbrowser.config``, ``bubus``, ``BrowserSession``) finish
importing, overlapping ~120 ms of Python startup with Chrome's ~300 ms C++
initialization.

Fail-closed by design: any unusual option, unresolvable executable, invalid
config, contended lease, or stale browser returns ``None`` so the standard
``BrowserProfile`` + ``LocalBrowserWatchdog`` path handles it unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import socket
import stat
import sys
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openbrowser.browser.chrome_args import (
    CHROME_DEFAULT_ARGS,
    CHROME_HEADLESS_ARGS,
    CHROME_MACOS_ARGS,
    headless_disabled_feature_args,
    headless_gpu_args,
    merge_and_dedupe_chrome_args,
    stealth_enabled,
    with_stealth_user_agent,
    without_stealth_unsafe_defaults,
    without_stealth_unsafe_features,
)
from openbrowser.browser.executable_resolution import find_installed_browser_path
from openbrowser.browser.parent_death import parent_death_preexec
from openbrowser.browser.watchdogs.profile_lease import ProfileInUseError, ProfileLease

_UNSUPPORTED_PROFILE_KEYS = frozenset(
    {
        "cdp_url",
        "ws_endpoint",
        "proxy",
        "ignore_default_args",
        "locale",
        "low_memory",
        "disable_security",
        "deterministic_rendering",
        "render_mode",
        "record_video_dir",
        "use_cloud",
        "cloud_browser",
        "user_agent",
        "window_position",
        "chromium_sandbox",
        "is_local",
        "lightweight",
        "block_resources",
    }
)

_UNSUPPORTED_ENV_KEYS = frozenset(
    {
        "IN_DOCKER",
        "OPENBROWSER_LOW_MEMORY",
        "OPENBROWSER_ALLOW_NO_SANDBOX",
        "OPENBROWSER_PROXY_URL",
        "OPENBROWSER_NO_PROXY",
        "OPENBROWSER_PROXY_USERNAME",
        "OPENBROWSER_PROXY_PASSWORD",
        "OPENBROWSER_CHROME_EXECUTABLE",
        "OPENBROWSER_BROWSER_EXECUTABLE",
        "OPENBROWSER_CDP_URL",
        "OPENBROWSER_RENDER_MODE",
    }
)


def _process_group_exists(process_group_id: int) -> bool:
    """Return True while the owned process group still has any member."""
    try:
        os.killpg(process_group_id, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class PrelaunchCleanupError(RuntimeError):
    """The prelaunched browser could not be retired with confirmed ownership."""


@dataclass
class PrelaunchedBrowser:
    """Ownership handle for a Chrome process forked ahead of BrowserSession."""

    subprocess: asyncio.subprocess.Process
    debug_port: int
    user_data_dir: str
    profile_directory: str
    executable_path: str
    ownership_marker: str
    instance_id: str
    profile_lease: ProfileLease
    base_launch_args: tuple[str, ...]
    process_group: bool = False

    async def abort(self) -> bool:
        """Terminate the prelaunched browser; release the lease only after confirmed exit."""
        if self.process_group:
            exited = await self._abort_process_group()
        else:
            exited = await self._abort_root_process()
        if exited:
            with contextlib.suppress(Exception):
                self.profile_lease.release()
        return exited

    async def _abort_process_group(self) -> bool:
        """Retire the whole owned group, including helpers after the root exits."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.subprocess.pid, signal.SIGTERM)
        if self.subprocess.returncode is None:
            with contextlib.suppress(TimeoutError, ProcessLookupError):
                await asyncio.wait_for(self.subprocess.wait(), timeout=3.0)
        # Process-group liveness has no async edge, so poll the owned group.
        deadline = time.monotonic() + 3.0
        while _process_group_exists(self.subprocess.pid) and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.02)
        if _process_group_exists(self.subprocess.pid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.subprocess.pid, signal.SIGKILL)
            deadline = time.monotonic() + 3.0
            while _process_group_exists(self.subprocess.pid) and time.monotonic() < deadline:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
        return not _process_group_exists(self.subprocess.pid)

    async def _abort_root_process(self) -> bool:
        """Retire only the root process for prelaunch handles without a group."""
        if self.subprocess.returncode is not None:
            return True
        try:
            self.subprocess.terminate()
            try:
                await asyncio.wait_for(self.subprocess.wait(), timeout=3.0)
                return True
            except TimeoutError:
                self.subprocess.kill()
                try:
                    await asyncio.wait_for(self.subprocess.wait(), timeout=3.0)
                    return True
                except TimeoutError:
                    return False
        except ProcessLookupError:
            return True
        except OSError:
            return False


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        return int(s.getsockname()[1])


def _should_start_on_blank_page(
    lease: ProfileLease,
    user_data_dir: Path,
    launch_args: list[str],
    profile_directory: str = "Default",
) -> bool:
    """Exact startup-tab fence matching LocalBrowserWatchdog._should_start_on_blank_page."""
    if not lease.acquired or any(
        not arg.startswith("--")
        or arg.split("=", 1)[0] in ("--app", "--app-id", "--restore-last-session", "--no-startup-window", "--kiosk")
        for arg in launch_args
    ):
        return False
    try:
        if lease.profile_dir != user_data_dir.expanduser().resolve() or lease.profile_dir.is_symlink():
            return False
        if lease.profile_pristine is not True:
            # Prelaunch only runs for OpenBrowser-managed profiles. Keep a
            # restored session or URL list intact; otherwise the blank page
            # avoids the chrome://newtab WebUI startup and swap.
            from openbrowser.browser.chrome_args import startup_preferences_allow_blank_page

            return startup_preferences_allow_blank_page(lease.profile_dir, profile_directory)
        if lease.pristine_lease_unchanged() is not True:
            return False
        seed_signature = lease.pristine_seed_signature
        expected_names = {ProfileLease.LOCK_FILENAME, ProfileLease.METADATA_FILENAME}
        if seed_signature is not None:
            expected_names.add(ProfileLease.STORAGE_SEED_FILENAME)
            if not lease.pristine_seed_unchanged():
                return False
        before = lease.profile_dir.stat(follow_symlinks=False)
        if not stat.S_ISDIR(before.st_mode):
            return False
        with os.scandir(lease.profile_dir) as entries:
            observed = tuple(entries)
            if {entry.name for entry in observed} != expected_names:
                return False
            if not all(entry.is_file(follow_symlinks=False) for entry in observed):
                return False
        closing = lease.profile_dir.stat(follow_symlinks=False)
        unchanged = (before.st_dev, before.st_ino, before.st_mode, before.st_mtime_ns, before.st_ctime_ns) == (
            closing.st_dev,
            closing.st_ino,
            closing.st_mode,
            closing.st_mtime_ns,
            closing.st_ctime_ns,
        )
        if not unchanged or lease.pristine_lease_unchanged(before) is not True:
            return False
        return seed_signature is None or lease.pristine_seed_identity_unchanged() is True
    except (OSError, RuntimeError):
        return False


def _resolve_config_dir(env: Mapping[str, str]) -> Path:
    config_dir_env = env.get("OPENBROWSER_CONFIG_DIR")
    if config_dir_env:
        return Path(config_dir_env).expanduser().resolve()
    xdg_config = env.get("XDG_CONFIG_HOME")
    if xdg_config:
        return Path(xdg_config).expanduser().resolve() / "openbrowser"
    return Path("~/.config").expanduser().resolve() / "openbrowser"


def _resolve_config_path(env: Mapping[str, str]) -> Path:
    explicit = env.get("OPENBROWSER_CONFIG_PATH")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return _resolve_config_dir(env) / "config.json"


def _read_default_profile_from_config(config_path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    profiles = raw.get("browser_profile")
    if not isinstance(profiles, dict) or not profiles:
        return None
    selected: dict[str, Any] | None = None
    for entry in profiles.values():
        if isinstance(entry, dict) and entry.get("default"):
            selected = entry
            break
    if selected is None:
        first = next(iter(profiles.values()))
        selected = first if isinstance(first, dict) else None
    return dict(selected) if selected is not None else None


def _is_in_docker_fast() -> bool:
    """Return a cheap container signal for the synchronous prelaunch path."""
    if sys.platform == "darwin" or os.name == "nt":
        return False
    if os.environ.get("KUBERNETES_SERVICE_HOST"):
        return True
    for marker in ("/.dockerenv", "/run/.containerenv"):
        try:
            if Path(marker).exists():
                return True
        except OSError:
            continue
    for path in ("/proc/1/cgroup", "/proc/self/mountinfo"):
        try:
            text = Path(path).read_text().lower()
        except (OSError, UnicodeError):
            continue
        markers = ("kubepods", "containerd", "libpod", "kubelet")
        if path == "/proc/1/cgroup":
            markers = ("docker", *markers)
        if any(marker in text for marker in markers):
            return True
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("NSpid:") and len(line.split()) > 2:
                return True
    except (OSError, UnicodeError):
        pass
    # Keep the prelaunch decline aligned with config.is_running_in_docker.
    try:
        import psutil

        init_cmd = " ".join(psutil.Process(1).cmdline())
        if ("py" in init_cmd) or ("uv" in init_cmd) or ("app" in init_cmd):
            return True
        if len(psutil.pids()) < 10:
            return True
    except Exception:
        pass
    return False


def _validate_simple_profile(profile_dict: dict[str, Any], env: Mapping[str, str]) -> bool:
    if _is_in_docker_fast():
        return False
    for key in _UNSUPPORTED_ENV_KEYS:
        if env.get(key):
            return False
    for key in _UNSUPPORTED_PROFILE_KEYS:
        value = profile_dict.get(key)
        if value is not None and value is not False:
            return False
    return profile_dict.get("enable_default_extensions", False) is False


def _prefers_headless_shell(profile_dict: Mapping[str, Any], env: Mapping[str, str]) -> bool:
    """Mirror BrowserProfile.prefers_headless_shell() for executable resolution.

    Low-memory profiles are declined by ``_validate_simple_profile`` because
    they add ``--single-process`` to the real launch arguments, so only the
    explicit switch remains here.
    """
    override = env.get("OPENBROWSER_USE_HEADLESS_SHELL", "").strip().lower()
    if override in ("0", "false", "no"):
        return False
    if override in ("1", "true", "yes"):
        return True
    return bool(profile_dict.get("use_headless_shell", False))


def _prepare_prelaunch_handle(
    profile_dict: dict[str, Any],
    *,
    user_data_dir: Path,
    instance_id: str,
    headless: bool,
    env: Mapping[str, str],
) -> tuple[str, list[str], tuple[str, ...], Path, str, str, int, ProfileLease] | None:
    """Synchronously validate, lease, and build Chrome launch args (fail-closed)."""
    if not headless or not _validate_simple_profile(profile_dict, env):
        return None

    configured_executable = profile_dict.get("executable_path")
    if configured_executable is None or configured_executable == "":
        executable_path = find_installed_browser_path(prefer_headless_shell=_prefers_headless_shell(profile_dict, env))
        if executable_path is None:
            return None
    elif isinstance(configured_executable, str):
        executable_path = configured_executable
    else:
        return None
    if not os.path.isfile(executable_path) or not os.access(executable_path, os.X_OK):
        return None

    profile_directory = str(profile_dict.get("profile_directory") or "Default")
    extra_args = list(profile_dict.get("args") or [])
    if not all(isinstance(arg, str) for arg in extra_args):
        return None

    resolved_dir = user_data_dir.expanduser().resolve()
    ownership_marker = f"--openbrowser-instance-id={instance_id}"
    if not any(arg.startswith("--openbrowser-instance-id=") for arg in extra_args):
        extra_args.append(ownership_marker)

    stealth = stealth_enabled(profile_dict.get("stealth_mode"), headless, env)
    default_args = (
        without_stealth_unsafe_features(without_stealth_unsafe_defaults(CHROME_DEFAULT_ARGS))
        if stealth
        else CHROME_DEFAULT_ARGS
    )
    # In headless mode BrowserProfile.detect_display_configuration clears
    # window_size (and sets viewport via CDP instead), so no --window-size flag
    # is passed on the Chrome command line.
    pre_conversion_args = [
        *default_args,
        *extra_args,
        f"--user-data-dir={resolved_dir}",
        f"--profile-directory={profile_directory}",
        *CHROME_HEADLESS_ARGS,
        *headless_disabled_feature_args(env),
        *headless_gpu_args(env, stealth=stealth),
        *(CHROME_MACOS_ARGS if sys.platform == "darwin" else []),
    ]
    if stealth:
        pre_conversion_args = with_stealth_user_agent(pre_conversion_args, executable_path)
    base_launch_args = merge_and_dedupe_chrome_args(pre_conversion_args)

    # Acquire the profile lease synchronously without reclaiming stale browsers;
    # any contention or stale browser falls back cleanly to LocalBrowserWatchdog.
    lease = ProfileLease(
        resolved_dir,
        instance_id=instance_id,
        owner_pid=os.getpid(),
    )
    try:
        existing_meta = lease.acquire()
        if existing_meta and isinstance(existing_meta.get("browser"), dict):
            lease.release()
            return None
        lease.write_metadata()
    except (ProfileInUseError, OSError):
        with contextlib.suppress(Exception):
            lease.release()
        return None

    debug_port = _find_free_port()
    launch_args = [*base_launch_args, f"--remote-debugging-port={debug_port}"]
    if _should_start_on_blank_page(lease, resolved_dir, launch_args, profile_directory):
        launch_args.append("about:blank")

    return (
        executable_path,
        launch_args,
        tuple(base_launch_args),
        resolved_dir,
        profile_directory,
        ownership_marker,
        debug_port,
        lease,
    )


async def _prelaunch_with_profile_data(
    profile_dict: dict[str, Any],
    *,
    user_data_dir: Path,
    instance_id: str,
    headless: bool,
    env: Mapping[str, str],
) -> PrelaunchedBrowser | None:
    prepared = _prepare_prelaunch_handle(
        profile_dict,
        user_data_dir=user_data_dir,
        instance_id=instance_id,
        headless=headless,
        env=env,
    )
    if prepared is None:
        return None
    (
        executable_path,
        launch_args,
        base_launch_args,
        resolved_dir,
        profile_directory,
        ownership_marker,
        debug_port,
        lease,
    ) = prepared

    try:
        proc = await asyncio.create_subprocess_exec(
            executable_path,
            *launch_args,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            preexec_fn=parent_death_preexec(),
        )
    except BaseException:
        with contextlib.suppress(Exception):
            lease.release()
        return None

    return PrelaunchedBrowser(
        subprocess=proc,
        debug_port=debug_port,
        user_data_dir=str(resolved_dir),
        profile_directory=profile_directory,
        executable_path=executable_path,
        ownership_marker=ownership_marker,
        instance_id=instance_id,
        profile_lease=lease,
        base_launch_args=base_launch_args,
        process_group=True,
    )


def _ensure_downloads_dir(profile_dict: dict[str, Any]) -> None:
    downloads_path = profile_dict.get("downloads_path")
    if isinstance(downloads_path, str) and downloads_path:
        with contextlib.suppress(OSError):
            Path(downloads_path).expanduser().resolve().mkdir(parents=True, exist_ok=True)


def _seed_mcp_storage_state(profile_dict: dict[str, Any], managed_default_dir: Path, profiles_dir: Path) -> None:
    configured_storage = profile_dict.get("storage_state")
    if configured_storage is None or isinstance(configured_storage, (str, Path)):
        dest = managed_default_dir / "storage_state.json"
        if not dest.exists():
            source_path = (
                Path(configured_storage).expanduser()
                if configured_storage
                else profiles_dir / "default" / "storage_state.json"
            )
            if source_path.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, dest)


async def try_prelaunch_for_daemon(env: Mapping[str, str] | None = None) -> PrelaunchedBrowser | None:
    """Attempt a fast fail-closed local Chrome fork for cold daemon startup."""
    if os.name == "nt":
        return None
    active_env = os.environ if env is None else env
    if active_env.get("OPENBROWSER_USER_DATA_DIR") or active_env.get("OPENBROWSER_DAEMON_PROFILE_DIR"):
        return None
    if active_env.get("OPENBROWSER_DAEMON_PROFILE_ISOLATION", "").lower() in ("true", "1", "yes"):
        return None
    env_headless = active_env.get("OPENBROWSER_HEADLESS", "").lower()
    if env_headless in ("false", "0", "no"):
        return None

    config_path = _resolve_config_path(active_env)
    profile_dict = _read_default_profile_from_config(config_path)
    if profile_dict is None or profile_dict.get("user_data_dir"):
        return None
    headless = True if env_headless in ("true", "1", "yes") else bool(profile_dict.get("headless", True))
    if not headless:
        return None

    managed_dir = _resolve_config_dir(active_env) / "profiles" / "daemon"
    _ensure_downloads_dir(profile_dict)

    return await _prelaunch_with_profile_data(
        profile_dict,
        user_data_dir=managed_dir,
        instance_id=uuid.uuid4().hex,
        headless=headless,
        env=active_env,
    )


async def try_prelaunch_for_mcp(
    config_dict: dict[str, Any],
    *,
    managed_default_dir: Path,
    owner_id: str,
    profiles_dir: Path,
    env: Mapping[str, str] | None = None,
) -> PrelaunchedBrowser | None:
    """Attempt a fast fail-closed local Chrome fork for cold MCP browser start."""
    if os.name == "nt":
        return None
    active_env = os.environ if env is None else env
    if active_env.get("OPENBROWSER_USER_DATA_DIR") or active_env.get("OPENBROWSER_STORAGE_STATE"):
        return None

    profiles = config_dict.get("browser_profile") if isinstance(config_dict, dict) else None
    if not isinstance(profiles, dict) or not profiles:
        return None
    profile_dict: dict[str, Any] | None = None
    if any(key in profiles for key in ("id", "default", "headless", "executable_path", "user_data_dir")):
        profile_dict = dict(profiles)
    else:
        for entry in profiles.values():
            if isinstance(entry, dict) and entry.get("default"):
                profile_dict = dict(entry)
                break
        if profile_dict is None:
            first = next(iter(profiles.values()))
            profile_dict = dict(first) if isinstance(first, dict) else None
    if profile_dict is None or profile_dict.get("user_data_dir"):
        return None

    env_headless = active_env.get("OPENBROWSER_HEADLESS", "").lower()
    if env_headless in ("false", "0", "no"):
        headless = False
    elif env_headless in ("true", "1", "yes"):
        headless = True
    else:
        headless = bool(profile_dict.get("headless", True))

    _seed_mcp_storage_state(profile_dict, managed_default_dir, profiles_dir)
    _ensure_downloads_dir(profile_dict)

    return await _prelaunch_with_profile_data(
        profile_dict,
        user_data_dir=managed_default_dir,
        instance_id=owner_id,
        headless=headless,
        env=active_env,
    )
