"""Cross-platform Chrome Native Messaging host (`com.openbrowser.broker`) and manifest installer.

Allows clicking the OpenBrowser Chrome extension to automatically discover or spawn
the local OpenBrowser broker with the user's resolved shell/OS environment
(macOS ~/.zshrc, Linux shell/environment.d/fish configs, Windows Registry/PowerShell)
and establish an authenticated loopback session without manual pairing copy-paste.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .protocol import MAX_MESSAGE_BYTES, PROTOCOL_VERSION, canonical, error_response, response
from .server import is_loopback_bind, write_pairing_renewal
from .shell_env import ShellEnvLoader, normalize_platform

NATIVE_HOST_NAME = "com.openbrowser.broker"


def valid_extension_id(value: str) -> bool:
    return len(value) == 32 and all(ch in "abcdefghijklmnop" for ch in value)


def build_native_manifest(extension_id: str, binary_path: str) -> dict[str, Any]:
    if not valid_extension_id(extension_id):
        raise ValueError("extension_id must be 32 characters in the range a-p")
    cleaned = binary_path.strip()
    is_abs = Path(cleaned).is_absolute() or cleaned.startswith("/") or (len(cleaned) >= 3 and cleaned[1] == ":")
    if not cleaned or not is_abs:
        raise ValueError("binary_path must be an absolute path")
    return {
        "name": NATIVE_HOST_NAME,
        "description": "OpenBrowser native messaging bridge for local execution broker",
        "path": cleaned,
        "type": "stdio",
        "allowed_origins": [f"chrome-extension://{extension_id}/"],
    }


def native_manifest_dirs(home: Path, platform: str | None = None, browser: str = "all") -> list[Path]:
    plat = normalize_platform(platform)
    wanted = browser.strip().lower()

    def include(name: str) -> bool:
        return wanted == "all" or wanted == name

    dirs: list[Path] = []
    if plat == "darwin":
        base = home / "Library" / "Application Support"
        if include("chrome"):
            dirs.append(base / "Google" / "Chrome" / "NativeMessagingHosts")
        if include("chrome-for-testing"):
            dirs.append(base / "Google" / "Chrome for Testing" / "NativeMessagingHosts")
        if include("chromium"):
            dirs.append(base / "Chromium" / "NativeMessagingHosts")
        if include("brave"):
            dirs.append(base / "BraveSoftware" / "Brave-Browser" / "NativeMessagingHosts")
        if include("edge"):
            dirs.append(base / "Microsoft Edge" / "NativeMessagingHosts")
    elif plat == "windows":
        dirs.append(home / "AppData" / "Local" / "OpenBrowser" / "NativeMessagingHosts")
    else:
        base = home / ".config"
        if include("chrome"):
            dirs.append(base / "google-chrome" / "NativeMessagingHosts")
        if include("chrome-for-testing"):
            dirs.append(base / "google-chrome-for-testing" / "NativeMessagingHosts")
        if include("chromium"):
            dirs.append(base / "chromium" / "NativeMessagingHosts")
        if include("brave"):
            dirs.append(base / "BraveSoftware" / "Brave-Browser" / "NativeMessagingHosts")
        if include("edge"):
            dirs.append(base / "microsoft-edge" / "NativeMessagingHosts")
    return dirs


def _write_python_host_launcher(home: Path, platform: str) -> Path:
    bin_dir = home / ".openbrowser" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    if platform == "windows":
        launcher = bin_dir / "openbrowser-native-host.cmd"
        launcher.write_text(f'@echo off\r\n"{py}" -m openbrowser.broker.native_host %*\r\n', encoding="utf-8")
        return launcher
    launcher = bin_dir / "openbrowser-native-host"
    launcher.write_text(f'#!/bin/sh\nexec "{py}" -m openbrowser.broker.native_host "$@"\n', encoding="utf-8")
    launcher.chmod(0o755)
    return launcher


def _register_windows_registry_hosts(manifest_path: Path, browser: str = "all") -> list[str]:
    if sys.platform != "win32":
        return []
    try:
        import importlib

        winreg: Any = importlib.import_module("winreg")
    except ImportError:
        return []
    wanted = browser.strip().lower()
    targets: list[tuple[str, str]] = [
        ("chrome", rf"Software\Google\Chrome\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
        ("chromium", rf"Software\Chromium\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
        ("brave", rf"Software\BraveSoftware\Brave-Browser\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
        ("edge", rf"Software\Microsoft\Edge\NativeMessagingHosts\{NATIVE_HOST_NAME}"),
    ]
    registered: list[str] = []
    for name, subkey in targets:
        if wanted != "all" and wanted != name:
            continue
        try:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                winreg.SetValueEx(key, "", 0, winreg.REG_SZ, str(manifest_path))
            registered.append(f"HKCU\\{subkey}")
        except OSError:
            continue
    return registered


def install_native_host(
    extension_id: str,
    *,
    binary_path: Path | None = None,
    browser: str = "all",
    manifest_dir: Path | None = None,
    home: Path | None = None,
    platform: str | None = None,
) -> dict[str, Any]:
    resolved_home = Path(home).expanduser() if home is not None else Path.home()
    plat = normalize_platform(platform)
    host_bin: Path | None = binary_path
    if host_bin is None:
        rust_name = "openbrowser-native-host.exe" if plat == "windows" else "openbrowser-native-host"
        repo_rust = Path(__file__).resolve().parents[3] / "rust" / "target" / "release" / rust_name
        which_rust = shutil.which(rust_name)
        if repo_rust.is_file() and os.access(repo_rust, os.X_OK):
            host_bin = repo_rust
        elif which_rust:
            host_bin = Path(which_rust)
        else:
            host_bin = _write_python_host_launcher(resolved_home, plat)

    manifest = build_native_manifest(extension_id, str(host_bin))
    body = json.dumps(manifest, indent=2) + "\n"
    target_dirs = [manifest_dir] if manifest_dir is not None else native_manifest_dirs(resolved_home, plat, browser)
    written: list[str] = []
    for directory in target_dirs:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{NATIVE_HOST_NAME}.json"
        target.write_text(body, encoding="utf-8")
        written.append(str(target))
    registry_keys = (
        _register_windows_registry_hosts(Path(written[0]), browser=browser)
        if plat == "windows" and written and manifest_dir is None
        else []
    )
    return {
        "ok": True,
        "host": NATIVE_HOST_NAME,
        "extension_id": extension_id,
        "binary": str(host_bin),
        "manifests": written,
        "registry_keys": registry_keys,
    }


def read_native_message(stream: Any) -> dict[str, Any] | None:
    raw_len = stream.read(4)
    if not raw_len:
        return None
    if len(raw_len) < 4:
        raise ValueError("truncated native messaging length header")
    length = struct.unpack("<I", raw_len)[0]
    if length <= 0 or length > MAX_MESSAGE_BYTES:
        raise ValueError(f"native message length {length} outside 1..={MAX_MESSAGE_BYTES}")
    raw_payload = stream.read(length)
    if len(raw_payload) != length:
        raise ValueError("truncated native messaging payload")
    decoded = json.loads(raw_payload.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("native message must be a JSON object")
    return decoded


def write_native_message(stream: Any, message: dict[str, Any]) -> None:
    encoded = canonical(message).encode("utf-8")
    if len(encoded) > MAX_MESSAGE_BYTES:
        raise ValueError("outbound native message exceeds Chrome 1 MiB host limit")
    stream.write(struct.pack("<I", len(encoded)))
    stream.write(encoded)
    stream.flush()


def _tcp_listening(host: str, port: int) -> bool:
    connect_host = "127.0.0.1" if host == "localhost" else host
    try:
        with socket.create_connection((connect_host, port), timeout=0.15):
            return True
    except OSError:
        return False


def _read_runtime_json(data_dir: Path) -> dict[str, Any] | None:
    path = data_dir / "runtime.json"
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("data"), dict):
        return parsed["data"]
    return parsed if isinstance(parsed, dict) else None


def _resolve_broker_command(shell_env: Any) -> tuple[list[str], str]:
    explicit = os.environ.get("OPENBROWSER_BROKER_BIN", "").strip()
    if explicit and Path(explicit).is_file() and os.access(explicit, os.X_OK):
        return [explicit], "openbrowser-broker-rust"
    exe_name = "openbrowser-broker.exe" if sys.platform == "win32" else "openbrowser-broker"
    repo_rust = Path(__file__).resolve().parents[3] / "rust" / "target" / "release" / exe_name
    if repo_rust.is_file() and os.access(repo_rust, os.X_OK):
        return [str(repo_rust)], "openbrowser-broker-rust"
    which_rust = shutil.which(exe_name, path=shell_env.resolved_path(dict(os.environ)))
    if which_rust:
        return [which_rust], "openbrowser-broker-rust"
    return [sys.executable, "-m", "openbrowser.broker"], "openbrowser-broker-python"


def _extract_caller_extension_id(argv: list[str]) -> str | None:
    for arg in argv:
        if arg.startswith("chrome-extension://"):
            candidate = arg.removeprefix("chrome-extension://").rstrip("/")
            if valid_extension_id(candidate):
                return candidate
        if valid_extension_id(arg):
            return arg
    return None


def ensure_runtime(payload: dict[str, Any], *, caller_ext_id: str | None = None) -> dict[str, Any]:
    explicit_home = os.environ.get("OPENBROWSER_BROKER_HOME")
    home = Path(explicit_home).expanduser() if explicit_home else Path.home()
    shell_env = ShellEnvLoader(home=home if explicit_home else None).load()

    ext_id = payload.get("extension_id") or caller_ext_id or os.environ.get("OPENBROWSER_EXTENSION_ID")
    if not isinstance(ext_id, str) or not valid_extension_id(ext_id):
        raise ValueError("extension_id must be 32 characters in the range a-p")
    if caller_ext_id and caller_ext_id != ext_id:
        raise PermissionError("extension_id does not match the native messaging caller origin")

    host = str(payload.get("host") or "127.0.0.1")
    port = int(payload.get("port") or 8765)
    raw_url = payload.get("url")
    if isinstance(raw_url, str) and raw_url.strip():
        parsed = urlparse(raw_url.strip())
        if parsed.hostname:
            host = parsed.hostname
        if parsed.port:
            port = parsed.port
    if not is_loopback_bind(host):
        raise ValueError("only loopback broker hosts are allowed")

    raw_data_dir = payload.get("data_dir") or os.environ.get("OPENBROWSER_BROKER_DATA_DIR")
    data_dir = Path(raw_data_dir).expanduser() if raw_data_dir else home / ".openbrowser" / "broker"
    data_dir.mkdir(parents=True, exist_ok=True)

    runtime = _read_runtime_json(data_dir)
    if runtime:
        rt_host = str(runtime.get("host") or "127.0.0.1")
        rt_port = runtime.get("port")
        rt_ext = runtime.get("extension_id")
        if (
            isinstance(rt_port, int)
            and rt_ext == ext_id
            and is_loopback_bind(rt_host)
            and _tcp_listening(rt_host, rt_port)
        ):
            grant = write_pairing_renewal(data_dir, ttl_seconds=120)
            return {
                "url": f"ws://{rt_host}:{rt_port}",
                "pairing_code": grant["pairing_code"],
                "host_id": runtime.get("host_id"),
                "started": False,
                "engine": runtime.get("engine") or "openbrowser-broker",
                "env_summary": shell_env.sanitized_summary(),
            }

    if _tcp_listening(host, port):
        grant = write_pairing_renewal(data_dir, ttl_seconds=120)
        return {
            "url": f"ws://{host}:{port}",
            "pairing_code": grant["pairing_code"],
            "host_id": None,
            "started": False,
            "engine": "detected",
            "env_summary": shell_env.sanitized_summary(),
        }

    cmd_prefix, engine = _resolve_broker_command(shell_env)
    ready_file = data_dir / f"ready-{uuid.uuid4()}.json"
    log_path = data_dir / "broker-autostart.log"
    child_env = {**shell_env.env, "PATH": shell_env.resolved_path(dict(os.environ))}
    argv = [
        *cmd_prefix,
        "--host",
        host,
        "--port",
        str(port),
        "--data-dir",
        str(data_dir),
        "--extension-id",
        ext_id,
        "--ready-file",
        str(ready_file),
    ]
    if explicit_home:
        argv.extend(["--harness-home", str(home)])
    spawn_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "env": child_env,
        "close_fds": True,
    }
    if sys.platform == "win32":
        spawn_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
    else:
        spawn_kwargs["start_new_session"] = True

    with log_path.open("a", encoding="utf-8") as log_handle:
        subprocess.Popen(argv, stdout=log_handle, stderr=log_handle, **spawn_kwargs)

    deadline = time.monotonic() + 8.0
    ready_data: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        if ready_file.is_file():
            try:
                parsed = json.loads(ready_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    ready_data = parsed
                    break
            except (OSError, ValueError):
                pass
        time.sleep(0.04)
    ready_file.unlink(missing_ok=True)

    if ready_data is None:
        raise RuntimeError(f"local broker did not become ready within 8s; inspect {log_path}")

    grant = write_pairing_renewal(data_dir, ttl_seconds=120)
    return {
        "url": str(ready_data.get("url") or f"ws://{host}:{port}"),
        "pairing_code": grant["pairing_code"],
        "host_id": ready_data.get("host_id"),
        "pid": ready_data.get("pid"),
        "started": True,
        "engine": str(ready_data.get("engine") or engine),
        "env_summary": shell_env.sanitized_summary(),
    }


def handle_native_request(message: dict[str, Any], *, caller_ext_id: str | None = None) -> dict[str, Any]:
    req_id = message.get("id") if isinstance(message.get("id"), str) else None
    msg_type = str(message.get("type") or "")
    if message.get("v") != PROTOCOL_VERSION:
        return error_response(msg_type, req_id, "protocol version mismatch", "invalid_request")
    raw_payload = message.get("payload")
    payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
    try:
        if msg_type in ("native.ping", "ping"):
            return response(
                msg_type,
                req_id,
                {
                    "pong": True,
                    "host": NATIVE_HOST_NAME,
                    "engine": "openbrowser-native-host-python",
                    "protocol": PROTOCOL_VERSION,
                    "pid": os.getpid(),
                },
            )
        if msg_type == "native.capabilities":
            return response(
                msg_type,
                req_id,
                {
                    "host": NATIVE_HOST_NAME,
                    "framing": "chrome-native-messaging-4byte-le",
                    "max_message_bytes": MAX_MESSAGE_BYTES,
                    "protocol": PROTOCOL_VERSION,
                    "supports": {
                        "broker_discovery": True,
                        "broker_autostart": True,
                        "shell_env_loader": True,
                        "origin_pinned_manifest": True,
                        "terminal_delegation": True,
                    },
                },
            )
        if msg_type == "native.env_info":
            explicit_home = os.environ.get("OPENBROWSER_BROKER_HOME")
            home = Path(explicit_home).expanduser() if explicit_home else Path.home()
            snap = ShellEnvLoader(home=home if explicit_home else None).load()
            return response(msg_type, req_id, snap.sanitized_payload())
        if msg_type == "native.ensure_runtime":
            return response(msg_type, req_id, ensure_runtime(payload, caller_ext_id=caller_ext_id))
        return error_response(msg_type, req_id, f"unsupported native host message type: {msg_type}", "invalid_request")
    except PermissionError as err:
        return error_response(msg_type, req_id, str(err), "permission_denied")
    except ValueError as err:
        return error_response(msg_type, req_id, str(err), "invalid_request")
    except Exception as err:
        return error_response(msg_type, req_id, str(err), "internal_error")


def main(argv: list[str] | None = None) -> None:
    caller_ext_id = _extract_caller_extension_id(argv if argv is not None else sys.argv[1:])
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        try:
            message = read_native_message(stdin)
        except Exception as err:
            write_native_message(stdout, error_response("native", None, str(err), "invalid_request"))
            break
        if message is None:
            break
        reply = handle_native_request(message, caller_ext_id=caller_ext_id)
        try:
            write_native_message(stdout, reply)
        except OSError:
            break


if __name__ == "__main__":
    main()
