"""Tests for cross-platform shell/OS env loading and zero-click native host auto-connect."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import signal
import socket
from pathlib import Path

import pytest
import websockets

from openbrowser.broker.native_host import (
    NATIVE_HOST_NAME,
    build_native_manifest,
    handle_native_request,
    install_native_host,
    native_manifest_dirs,
    read_native_message,
    write_native_message,
)
from openbrowser.broker.server import BrokerServer
from openbrowser.broker.shell_env import ShellEnvLoader, is_secret_var


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_shell_env_loader_macos_zshrc_and_precedence(tmp_path: Path) -> None:
    (tmp_path / ".zprofile").write_text(
        'export PATH="/opt/homebrew/bin:$PATH"\nexport STAGE_VAR="from-zprofile"\nexport REMOVED_VAR="to-unset"\n',
        encoding="utf-8",
    )
    (tmp_path / ".zshrc").write_text(
        "# User zsh configuration\n"
        'export STAGE_VAR="from-zshrc"\n'
        "unset REMOVED_VAR\n"
        'export OPENAI_API_KEY="sk-proj-macos-secret-1234567890"\n'
        'export CUSTOM_AGENT_NOTE="hello-macos-zsh"\n'
        "path=($HOME/.zsh-tools $path)\n",
        encoding="utf-8",
    )
    loader = ShellEnvLoader(
        home=tmp_path,
        platform="darwin",
        probe_shell=False,
        include_system=False,
        base_env={"PATH": "/usr/bin:/bin"},
    )
    snap = loader.load()

    assert snap.platform == "darwin"
    assert snap.get("STAGE_VAR") == "from-zshrc"
    assert snap.get("REMOVED_VAR") is None
    assert snap.get("CUSTOM_AGENT_NOTE") == "hello-macos-zsh"
    assert snap.get("OPENAI_API_KEY") == "sk-proj-macos-secret-1234567890"
    assert f"{tmp_path}/.zsh-tools" in snap.resolved_path()
    assert "/opt/homebrew/bin" in snap.resolved_path()
    assert "~/.zshrc" in snap.sources_loaded
    assert snap.provider_api_key("openai") == (
        "OPENAI_API_KEY",
        "sk-proj-macos-secret-1234567890",
        "~/.zshrc",
    )

    payload = snap.sanitized_payload()
    serialized = json.dumps(payload)
    assert "sk-proj-macos-secret-1234567890" not in serialized
    assert payload["provider_keys_detected"]["openai"] == {
        "detected": True,
        "env_var": "OPENAI_API_KEY",
        "source": "~/.zshrc",
    }
    by_key = {item["key"]: item for item in payload["variables"]}
    assert by_key["OPENAI_API_KEY"]["is_secret"] is True
    assert by_key["OPENAI_API_KEY"]["value_preview"] == "[REDACTED]"
    assert by_key["CUSTOM_AGENT_NOTE"]["value_preview"] == "hello-macos-zsh"


def test_shell_env_loader_linux_systemd_bashrc_and_fish(tmp_path: Path) -> None:
    env_d = tmp_path / ".config" / "environment.d"
    fish_dir = tmp_path / ".config" / "fish"
    env_d.mkdir(parents=True)
    fish_dir.mkdir(parents=True)
    (env_d / "10-openbrowser.conf").write_text(
        "ANTHROPIC_API_KEY=sk-ant-linux-secret-987654321\nSYSTEMD_VAR=from-environment-d\n",
        encoding="utf-8",
    )
    (tmp_path / ".bashrc").write_text(
        'export LINUX_BASH_FLAG="enabled"\nexport PATH="$HOME/.linux-bin:$PATH"\n',
        encoding="utf-8",
    )
    (fish_dir / "config.fish").write_text(
        "set -gx FISH_TOKEN_CFG fish-value\nfish_add_path ~/.fish-tools\n",
        encoding="utf-8",
    )
    loader = ShellEnvLoader(
        home=tmp_path,
        platform="linux",
        probe_shell=False,
        include_system=False,
        base_env={"PATH": "/usr/bin:/bin"},
    )
    snap = loader.load()

    assert snap.platform == "linux"
    assert snap.get("SYSTEMD_VAR") == "from-environment-d"
    assert snap.get("LINUX_BASH_FLAG") == "enabled"
    assert snap.get("FISH_TOKEN_CFG") == "fish-value"
    assert f"{tmp_path}/.linux-bin" in snap.resolved_path()
    assert f"{tmp_path}/.fish-tools" in snap.resolved_path()
    assert snap.provider_api_key("anthropic") == (
        "ANTHROPIC_API_KEY",
        "sk-ant-linux-secret-987654321",
        "~/.config/environment.d/10-openbrowser.conf",
    )
    assert "sk-ant-linux-secret-987654321" not in json.dumps(snap.sanitized_payload())


def test_shell_env_loader_windows_registry_powershell_and_dotenv(tmp_path: Path) -> None:
    ps_dir = tmp_path / "Documents" / "PowerShell"
    appdata_dir = tmp_path / "AppData" / "Roaming" / "openbrowser"
    ps_dir.mkdir(parents=True)
    appdata_dir.mkdir(parents=True)
    (ps_dir / "Microsoft.PowerShell_profile.ps1").write_text(
        '$env:GEMINI_API_KEY = "AIzaSyWindowsSecretKey123456789"\n'
        '$env:PATH += ";C:\\Tools\\OpenBrowser"\n'
        '[Environment]::SetEnvironmentVariable("PS_CUSTOM", "from-powershell", "User")\n',
        encoding="utf-8",
    )
    (appdata_dir / ".env").write_text(
        "APPDATA_FLAG=from-appdata-dotenv\n",
        encoding="utf-8",
    )
    loader = ShellEnvLoader(
        home=tmp_path,
        platform="windows",
        probe_shell=False,
        include_system=False,
        base_env={},
        windows_registry_env={
            "HKLM\\Environment": {
                "Path": r"C:\Windows\System32",
                "MACHINE_ENV": "hklm-value",
            },
            "HKCU\\Environment": {
                "Path": r"%USERPROFILE%\bin",
                "USER_ENV": "hkcu-value",
            },
        },
    )
    snap = loader.load()

    assert snap.platform == "windows"
    assert snap.get("MACHINE_ENV") == "hklm-value"
    assert snap.get("USER_ENV") == "hkcu-value"
    assert snap.get("PS_CUSTOM") == "from-powershell"
    assert snap.get("APPDATA_FLAG") == "from-appdata-dotenv"
    assert r"C:\Tools\OpenBrowser" in snap.resolved_path()
    assert r"C:\Windows\System32" in snap.resolved_path()
    assert f"{tmp_path}\\bin" in snap.resolved_path()
    assert snap.provider_api_key("google") == (
        "GEMINI_API_KEY",
        "AIzaSyWindowsSecretKey123456789",
        "~/Documents/PowerShell/Microsoft.PowerShell_profile.ps1",
    )
    assert "AIzaSyWindowsSecretKey123456789" not in json.dumps(snap.sanitized_payload())
    assert is_secret_var("GEMINI_API_KEY", "AIzaSyWindowsSecretKey123456789") is True


@pytest.mark.asyncio
async def test_broker_recognizes_zshrc_provider_key_custom_path_and_redacts_secrets(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    custom_bin = fake_home / ".custom-agent-bin"
    custom_bin.mkdir(parents=True)
    fake_codex = custom_bin / "codex"
    fake_codex.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_codex.chmod(0o755)
    secret_val = "sk-proj-zshrc-broker-e2e-secret-4242"
    (fake_home / ".zshrc").write_text(
        f'export PATH="$HOME/.custom-agent-bin:$PATH"\n'
        f'export OPENAI_API_KEY="{secret_val}"\n'
        'export MY_ZSH_FLAG="zshrc-active"\n',
        encoding="utf-8",
    )
    data_dir = tmp_path / "broker-data"
    ext_id = "a" * 32
    port = _free_port()
    server = BrokerServer(
        data_dir=data_dir,
        host="127.0.0.1",
        port=port,
        extension_id=ext_id,
        pairing_secret="pair-secret-test-value-123456",
        harness_home=fake_home,
        auto_import=False,
    )
    try:
        # 1. Harness discovery finds codex from ~/.zshrc PATH!
        caps = server.capabilities()
        harness_ids = [h["id"] for h in caps["harnesses"]]
        assert "codex" in harness_ids
        assert "~/.zshrc" in caps["environment"]["sources_loaded"]
        assert "openai" in caps["environment"]["provider_keys"]

        # 2. auth.status recognizes OPENAI_API_KEY from ~/.zshrc!
        api_status = server.api_keys.status("openai")
        assert api_status["authenticated"] is True
        assert api_status["method"] == "env"
        assert api_status["env_var"] == "OPENAI_API_KEY"
        assert api_status["source"] == "~/.zshrc"

        # 3. Redactor automatically redacts secrets loaded from ~/.zshrc!
        assert secret_val not in server.redactor.text(f"leaked {secret_val} here")

        # 4. env.get and env.refresh never expose raw secret values!
        env_payload = await server.handle_rpc(None, "client-1", {"type": "env.get", "payload": {}})
        assert secret_val not in json.dumps(env_payload)
        assert any(v["key"] == "MY_ZSH_FLAG" and v["value_preview"] == "zshrc-active" for v in env_payload["variables"])

        (fake_home / ".zshrc").write_text(
            f'export PATH="$HOME/.custom-agent-bin:$PATH"\n'
            f'export OPENAI_API_KEY="{secret_val}"\n'
            'export MY_ZSH_FLAG="zshrc-refreshed"\n',
            encoding="utf-8",
        )
        refreshed = await server.handle_rpc(None, "client-1", {"type": "env.refresh", "payload": {}})
        assert any(
            v["key"] == "MY_ZSH_FLAG" and v["value_preview"] == "zshrc-refreshed" for v in refreshed["variables"]
        )
    finally:
        await server.shutdown()


def test_native_host_manifest_install_cross_platform(tmp_path: Path) -> None:
    ext_id = "b" * 32
    assert any("Google/Chrome/NativeMessagingHosts" in str(p) for p in native_manifest_dirs(tmp_path, "darwin"))
    assert any("google-chrome/NativeMessagingHosts" in str(p) for p in native_manifest_dirs(tmp_path, "linux"))
    assert any("OpenBrowser/NativeMessagingHosts" in str(p) for p in native_manifest_dirs(tmp_path, "windows"))

    manifest = build_native_manifest(ext_id, "/usr/local/bin/openbrowser-native-host")
    assert manifest["name"] == NATIVE_HOST_NAME
    assert manifest["allowed_origins"] == [f"chrome-extension://{ext_id}/"]

    custom_dir = tmp_path / "NativeMessagingHosts"
    installed = install_native_host(
        ext_id,
        binary_path=Path("/usr/local/bin/openbrowser-native-host"),
        manifest_dir=custom_dir,
        home=tmp_path,
    )
    assert installed["ok"] is True
    manifest_file = custom_dir / f"{NATIVE_HOST_NAME}.json"
    assert manifest_file.is_file()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["allowed_origins"] == [f"chrome-extension://{ext_id}/"]


def test_native_host_framing_and_ensure_runtime_autostart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 4-byte LE framing roundtrip
    buf = io.BytesIO()
    req = {"v": 1, "type": "native.ping", "id": "ping-1"}
    write_native_message(buf, req)
    buf.seek(0)
    decoded = read_native_message(buf)
    assert decoded == req
    reply = handle_native_request(decoded)
    assert reply["type"] == "native.ping.ok"
    assert reply["payload"]["pong"] is True

    # Auto-start local broker via native.ensure_runtime and connect over real WebSocket!
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    (fake_home / ".zshrc").write_text('export ZSH_AUTO_TEST="ok-from-zshrc"\n', encoding="utf-8")
    data_dir = tmp_path / "broker-data"
    ext_id = "c" * 32
    port = _free_port()
    monkeypatch.setenv("OPENBROWSER_BROKER_HOME", str(fake_home))
    monkeypatch.setenv("OPENBROWSER_BROKER_SECRET_BACKEND", "file")
    monkeypatch.setenv("OPENBROWSER_BROKER_AUTO_IMPORT", "0")

    started_pid: int | None = None
    try:
        first = handle_native_request(
            {
                "v": 1,
                "type": "native.ensure_runtime",
                "id": "ens-1",
                "payload": {
                    "extension_id": ext_id,
                    "host": "127.0.0.1",
                    "port": port,
                    "data_dir": str(data_dir),
                },
            },
            caller_ext_id=ext_id,
        )
        assert first["type"] == "native.ensure_runtime.ok", first
        payload = first["payload"]
        assert payload["started"] is True
        assert payload["url"] == f"ws://127.0.0.1:{port}"
        assert len(payload["pairing_code"]) >= 20
        started_pid = payload.get("pid")

        # Second call reuses the already-running broker without spawning another!
        second = handle_native_request(
            {
                "v": 1,
                "type": "native.ensure_runtime",
                "id": "ens-2",
                "payload": {
                    "extension_id": ext_id,
                    "host": "127.0.0.1",
                    "port": port,
                    "data_dir": str(data_dir),
                },
            },
            caller_ext_id=ext_id,
        )
        assert second["type"] == "native.ensure_runtime.ok", second
        assert second["payload"]["started"] is False
        pairing_code = second["payload"]["pairing_code"]

        # Verify real WebSocket pair + env.get succeeds against the auto-started broker!
        async def _verify_ws() -> None:
            async with websockets.connect(
                f"ws://127.0.0.1:{port}",
                origin=f"chrome-extension://{ext_id}",
            ) as ws:
                await ws.send(json.dumps({"v": 1, "type": "pair", "id": "p-1", "payload": {"secret": pairing_code}}))
                pair_resp = json.loads(await ws.recv())
                assert pair_resp["type"] == "pair.ok", pair_resp
                await ws.send(json.dumps({"v": 1, "type": "env.get", "id": "e-1", "payload": {}}))
                env_resp = json.loads(await ws.recv())
                assert env_resp["type"] == "env.get.ok", env_resp
                vars_list = env_resp["payload"]["variables"]
                assert any(v["key"] == "ZSH_AUTO_TEST" and v["value_preview"] == "ok-from-zshrc" for v in vars_list)

        asyncio.run(_verify_ws())
    finally:
        if isinstance(started_pid, int):
            try:
                os.killpg(started_pid, signal.SIGTERM)
            except OSError:
                with contextlib.suppress(OSError):
                    os.kill(started_pid, signal.SIGTERM)


def test_codex_profile_discovery_and_cascade_argv(tmp_path: Path) -> None:
    from openbrowser.broker.harnesses import HarnessRegistry

    fake_home = tmp_path / "home"
    codex_dir = fake_home / ".codex"
    codex_dir.mkdir(parents=True)
    bin_dir = fake_home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    fake_codex = bin_dir / "codex"
    fake_codex.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_codex.chmod(0o755)

    litellm_catalog = codex_dir / "litellm-model-catalog.json"
    litellm_catalog.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "team/example-large",
                        "display_name": "Example Large",
                        "supported_reasoning_levels": [{"effort": "high"}, {"effort": "max"}],
                    },
                    {
                        "slug": "team/example-small",
                        "display_name": "GLM-5.3",
                        "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "high"}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (codex_dir / "config.toml").write_text(
        'model = "gpt-6.1-sol"\n'
        'model_provider = "gateway"\n'
        'model_reasoning_effort = "low"\n\n'
        "[model_providers.gateway]\n"
        'env_key = "CODEX_GATEWAY_API_KEY"\n\n'
        "[model_providers.litellm]\n"
        'env_key = "LITELLM_API_KEY"\n',
        encoding="utf-8",
    )
    (codex_dir / "litellm-team.config.toml").write_text(
        'model = "team/example-large"\n'
        'model_provider = "litellm"\n'
        'model_reasoning_effort = "max"\n'
        f'model_catalog_json = "{litellm_catalog}"\n',
        encoding="utf-8",
    )
    (fake_home / ".zshrc").write_text(
        'export LITELLM_API_KEY="sk-litellm-test-secret-0123456789"\n'
        'export CODEX_GATEWAY_API_KEY="sk-gateway-test-secret-0123456789"\n',
        encoding="utf-8",
    )

    shell_env = ShellEnvLoader(
        platform="darwin", home=fake_home, base_env={"HOME": str(fake_home)}, probe_shell=False
    ).load()
    registry = HarnessRegistry(home=fake_home, executables={"codex": str(fake_codex)}, shell_env=shell_env)
    caps = registry.capabilities()
    codex = next(h for h in caps["harnesses"] if h["id"] == "codex")
    profiles = {p["id"]: p for p in codex["profiles"]}
    assert "default" in profiles
    assert "litellm-team" in profiles
    ergo = profiles["litellm-team"]
    assert ergo["model_provider"] == "litellm"
    assert ergo["env_key"] == "LITELLM_API_KEY"
    assert ergo["env_key_detected"] is True
    assert ergo["default_model"] == "team/example-large"
    assert ergo["default_effort"] == "max"
    assert [m["id"] for m in ergo["models"]] == ["team/example-large", "team/example-small"]

    built = registry.build_run_argv(
        "codex",
        "team/example-large",
        "max",
        "supervised",
        "say ok",
        profile_id="litellm-team",
    )
    assert built["argv"][1:4] == ["exec", "-p", "litellm-team"]
    assert "-m" in built["argv"] and "team/example-large" in built["argv"]
    assert "model_reasoning_effort=max" in built["argv"]


def test_codex_stream_parser_filters_stdin_notice_and_tracing_stderr() -> None:
    from openbrowser.broker.agent_runs import HarnessStreamParser

    parser = HarnessStreamParser("codex")
    rejected_line = (
        "2026-12-26T05:41:05.379716Z ERROR codex_core::tools::router: "
        'error=exec_command failed: CreateProcess { message: "Rejected(\\"python3 -c ...\\")" }\n'
    )
    warn_item = '{"type":"item.completed","item":{"id":"item_0","type":"error","message":"old","severity":"warning"}}\n'
    events = parser.feed(
        "Reading additional input from stdin. Close stdin to start the turn.\n"
        + rejected_line
        + "2026-12-26T05:38:55.632699Z  WARN codex_mcp_startup: MCP server unavailable\n"
        + warn_item
        + '{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"Clean reply"}}\n'
    )
    deltas = [ev["text"] for ev in events if ev.get("type") == "delta"]
    assert deltas == ["Clean reply"]
    assert not any(ev.get("type") == "tool" for ev in events)


def test_project_registry_new_project_creates_dir_and_auto_validates(tmp_path: Path) -> None:
    from openbrowser.broker.projects import ProjectRegistry

    base = tmp_path / "base"
    base.mkdir()
    reg = ProjectRegistry(base, config_path=tmp_path / "projects.json")

    new_dir = tmp_path / "brand-new-project"
    preview = reg.add_source_preview({"source_kind": "new_project", "target": str(new_dir)})
    assert preview["valid"] is True
    assert preview["will_create"] is True

    created = reg.add_source_commit({"source_kind": "new_project", "target": str(new_dir), "confirmed": True})
    assert created["name"] == "brand-new-project"
    assert new_dir.is_dir()
    assert (new_dir / ".git").exists()

    auto_existing = reg.add_source_preview({"source_kind": "auto", "target": str(new_dir)})
    assert auto_existing["source_kind"] == "local_folder"
    assert auto_existing["valid"] is True

    traversal = reg.add_source_preview({"source_kind": "auto", "target": "../escape-project"})
    assert traversal["valid"] is False
    assert "traversal" in traversal["reason"]

    blocked_root = reg.add_source_preview({"source_kind": "local_folder", "target": "/"})
    assert blocked_root["valid"] is False
    assert "filesystem root" in blocked_root["reason"]
