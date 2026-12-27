"""Harness and provider capability registry.

The UI renders from these descriptors. Provider names are data, not layout branches.
Installed local harnesses are discovered without starting a login flow or a provider request.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import tomllib
from pathlib import Path
from typing import Any

from openbrowser.broker.response_contract import compose_harness_prompt

MAX_CONFIG_BYTES = 1024 * 1024
MAX_CONFIGURED_MODELS = 40
MAX_RUN_PROMPT_BYTES = 131072
MAX_RUN_PROMPT_JSON_BYTES = MAX_RUN_PROMPT_BYTES + 4096
CATALOG_SOURCE = "local-config-and-orca-reference"
ORCA_REFERENCE = "orca@e9a0f9eab658983db650026ded69870ff4b82b75"

_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+\-\[\]]{0,119}$")
_PROFILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _efforts(ids: tuple[str, ...], default: str | None = None) -> list[dict[str, str]]:
    labels = {
        "none": "None",
        "minimal": "Minimal",
        "low": "Low",
        "medium": "Medium",
        "high": "High",
        "xhigh": "Extra high",
        "max": "Max",
        "ultra": "Ultra",
        "persistent": "Persistent",
        "default": "Default",
        "provider-default": "Provider default",
    }
    result: list[dict[str, str]] = []
    for effort_id in ids:
        if default is not None and effort_id != default:
            # Keep the declared ladder intact; callers pick the first value.
            pass
        result.append({"id": effort_id, "name": labels.get(effort_id, effort_id)})
    return result


def _model(model_id: str, name: str, provider: str, effort_ids: tuple[str, ...]) -> dict[str, Any]:
    return {
        "id": model_id,
        "name": name,
        "provider": provider,
        "efforts": _efforts(effort_ids),
        "image_support": False,
    }


def _safe_model_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or not _MODEL_ID.fullmatch(text):
        return None
    return text


class HarnessRegistry:
    def __init__(
        self,
        config_path: Path | None = None,
        *,
        home: Path | None = None,
        discover_local: bool = True,
        executables: dict[str, str] | None = None,
        shell_env: Any | None = None,
    ) -> None:
        self.config_path = config_path
        self.home = Path(home).expanduser() if home is not None else Path.home()
        self.discover_local = discover_local
        self.shell_env = shell_env
        self.executable_overrides = {
            str(key): "" if value is None else str(value)
            for key, value in (executables or {}).items()
            if isinstance(key, str)
        }
        self.provider_config: dict[str, Any] = {}
        if config_path and config_path.exists():
            try:
                raw = json.loads(config_path.read_text())
                if isinstance(raw, dict):
                    self.provider_config = raw
            except ValueError:
                self.provider_config = {}
        self._discovery_cache: tuple[float, list[dict[str, Any]], dict[str, str]] | None = None
        self._discovery_ttl_seconds = 5.0

    def set_shell_env(self, shell_env: Any | None) -> None:
        self.shell_env = shell_env
        self._discovery_cache = None

    def _oauth(self, provider: str) -> dict[str, Any]:
        config = (
            self.provider_config.get(provider, {}) if isinstance(self.provider_config.get(provider, {}), dict) else {}
        )
        oauth = config.get("oauth", {}) if isinstance(config.get("oauth", {}), dict) else {}
        required = ["client_id", "authorization_endpoint", "token_endpoint", "redirect_uri"]
        configured = all(isinstance(oauth.get(key), str) and oauth.get(key) for key in required)
        return {
            "supported": True,
            "configured": configured,
            "pkce": "S256",
            "client_id": oauth.get("client_id") if configured else None,
            "authorization_endpoint": oauth.get("authorization_endpoint") if configured else None,
            "token_endpoint": oauth.get("token_endpoint") if configured else None,
            "revocation_endpoint": oauth.get("revocation_endpoint"),
            "redirect_uri": oauth.get("redirect_uri") if configured else None,
            "scopes": oauth.get("scopes", []) if configured else [],
            "issuer": oauth.get("issuer") if configured else None,
            "jwks_uri": oauth.get("jwks_uri") if configured else None,
        }

    def _api(self, provider: str) -> dict[str, Any]:
        config = (
            self.provider_config.get(provider, {}) if isinstance(self.provider_config.get(provider, {}), dict) else {}
        )
        defaults = {
            "openai": "https://api.openai.com/v1/models",
            "anthropic": "https://api.anthropic.com/v1/models",
            "google": "https://generativelanguage.googleapis.com/v1beta/models",
        }
        return {
            "supported": True,
            "validation_url": config.get("validation_url", defaults.get(provider)),
            "storage": "os-keychain",
        }

    def _provider(self, provider: str, name: str) -> dict[str, Any]:
        return {
            "id": provider,
            "name": name,
            "auth": {
                "oauth": self._oauth(provider),
                "api_key": self._api(provider),
                "native": {"supported": False},
            },
        }

    def _native_provider(self, harness_id: str, name: str) -> dict[str, Any]:
        return {
            "id": harness_id,
            "name": name,
            "auth": {
                "oauth": {"supported": False, "configured": False},
                "api_key": {"supported": False},
                "native": {
                    "supported": True,
                    "description": (
                        "Uses the harness CLI's existing local sign-in. OpenBrowser does not copy or store its tokens."
                    ),
                },
            },
        }

    def _config_path(self, relative: str) -> Path:
        return self.home / relative

    def _read_config(self, relative: str) -> Any:
        path = self._config_path(relative)
        try:
            if not path.is_file():
                return None
            if path.stat().st_size > MAX_CONFIG_BYTES:
                return None
            raw = path.read_bytes()
        except OSError:
            return None
        try:
            if path.suffix == ".toml":
                return tomllib.loads(raw.decode("utf-8", errors="replace"))
            if path.suffix == ".jsonc":
                from .imports import _loads_json_config

                return _loads_json_config(raw, jsonc=True)
            return json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            return None

    def _configured_models(self, harness_id: str) -> list[str]:
        found: list[str] = []

        def add(value: Any) -> None:
            model_id = _safe_model_id(value)
            if model_id and model_id not in found and len(found) < MAX_CONFIGURED_MODELS:
                found.append(model_id)

        if harness_id == "codex":
            config = self._read_config(".codex/config.toml")
            if isinstance(config, dict):
                add(config.get("model"))
                profiles = config.get("profiles")
                if isinstance(profiles, dict):
                    for profile in list(profiles.values())[:50]:
                        if isinstance(profile, dict):
                            add(profile.get("model"))
        elif harness_id == "claude-code":
            for relative in (".claude/settings.json", ".claude/settings.local.json", ".claude.json"):
                config = self._read_config(relative)
                if isinstance(config, dict):
                    add(config.get("model"))
                    env = config.get("env")
                    if isinstance(env, dict):
                        add(env.get("ANTHROPIC_MODEL"))
        elif harness_id == "opencode":
            for relative in (".config/opencode/opencode.json", ".config/opencode/opencode.jsonc"):
                config = self._read_config(relative)
                if not isinstance(config, dict):
                    continue
                add(config.get("model"))
                providers = config.get("provider")
                if isinstance(providers, dict):
                    for provider_name, provider in list(providers.items())[:50]:
                        if not isinstance(provider, dict):
                            continue
                        prefix = str(provider_name) if isinstance(provider_name, str) else ""
                        provider_model = _safe_model_id(provider.get("model"))
                        if provider_model:
                            qualified = (
                                provider_model
                                if not prefix or provider_model.startswith(prefix + "/")
                                else f"{prefix}/{provider_model}"
                            )
                            add(qualified)
                        models = provider.get("models")
                        if isinstance(models, dict):
                            for model_id in list(models.keys())[:100]:
                                candidate = _safe_model_id(model_id)
                                if candidate and prefix and not candidate.startswith(prefix + "/"):
                                    add(f"{prefix}/{candidate}")
                                elif candidate:
                                    add(candidate)
        elif harness_id == "cursor":
            for relative in (".cursor/cli-config.json", ".cursor/config.json"):
                config = self._read_config(relative)
                if isinstance(config, dict):
                    add(config.get("model"))
        return found

    def _find_executable(self, harness_id: str, command: str) -> str | None:
        env_key = f"OPENBROWSER_BROKER_{harness_id.upper().replace('-', '_')}_BIN"
        override: str | None = None
        if harness_id in self.executable_overrides:
            override = self.executable_overrides[harness_id]
        elif env_key in os.environ:
            override = os.environ.get(env_key)
        if override is not None:
            override = override.strip()
            if not override:
                return None
            candidate = Path(override).expanduser()
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate) if candidate.is_absolute() else None
            if "/" in override or "\\" in override:
                return None
            located = shutil.which(override)
            return located if located else None
        home_local = str(self.home / ".local" / "bin")
        raw_path = (
            self.shell_env.resolved_path(dict(os.environ))
            if self.shell_env is not None and callable(getattr(self.shell_env, "resolved_path", None))
            else os.environ.get("PATH", "/usr/bin:/bin")
        )
        path_segments = [item for item in raw_path.split(os.pathsep) if item.strip()]
        search_override = os.environ.get("OPENBROWSER_BROKER_HARNESS_SEARCH_PATH")
        if search_override is not None:
            segments = [item for item in search_override.split(os.pathsep) if item.strip()]
            if not segments:
                return None
            search = os.pathsep.join([home_local, *segments, *path_segments])
        else:
            search = os.pathsep.join(
                [
                    home_local,
                    str(self.home / ".cargo" / "bin"),
                    str(self.home / "bin"),
                    "/opt/homebrew/bin",
                    "/usr/local/bin",
                    *path_segments,
                ]
            )
        return shutil.which(command, path=search)

    def _local_catalog(self, harness_id: str) -> list[dict[str, Any]]:
        configured = self._configured_models(harness_id)
        if harness_id == "codex":
            known = [
                ("gpt-5.6-sol", "GPT-5.6 Sol", ("minimal", "low", "medium", "high", "xhigh", "max", "ultra")),
                ("gpt-5.6-terra", "GPT-5.6 Terra", ("minimal", "low", "medium", "high", "xhigh", "max", "ultra")),
                ("gpt-5.6-luna", "GPT-5.6 Luna", ("minimal", "low", "medium", "high", "xhigh", "max")),
                ("gpt-5.5", "GPT-5.5", ("minimal", "low", "medium", "high", "xhigh")),
                ("gpt-5.2-codex", "GPT-5.2 Codex", ("minimal", "low", "medium", "high", "xhigh")),
            ]
            codex_efforts = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent")
            models = [_model(cid, cid, "codex", codex_efforts) for cid in configured]
            seen = set(configured)
            for mid, label, effort_ids in known:
                if mid not in seen:
                    models.append(_model(mid, label, "codex", effort_ids))
                    seen.add(mid)
            return models
        if harness_id == "claude-code":
            known = [
                ("fable", "Fable"),
                ("opus", "Opus"),
                ("sonnet", "Sonnet"),
                ("haiku", "Haiku"),
            ]
            models = [_model(cid, cid, "claude-code", ("low", "medium", "high", "xhigh", "max")) for cid in configured]
            seen = set(configured)
            for mid, label in known:
                if mid not in seen:
                    models.append(_model(mid, label, "claude-code", ("low", "medium", "high", "xhigh", "max")))
                    seen.add(mid)
            return models
        if harness_id == "opencode":
            effort_ids = ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max")
            models = [_model(cid, cid, "opencode", effort_ids) for cid in configured]
            if "default" not in configured:
                models.insert(0, _model("default", "OpenCode default", "opencode", effort_ids))
            return models
        if harness_id == "cursor":
            known = [
                ("auto", "Auto", ("provider-default",)),
                ("gpt-5.3-codex", "GPT-5.3 Codex", ("low", "medium", "high")),
                ("claude-opus-4-8", "Claude Opus 4.8", ("low", "medium", "high")),
            ]
            models = [_model(cid, cid, "cursor", ("low", "medium", "high")) for cid in configured]
            seen = set(configured)
            for mid, label, effort_ids in known:
                if mid not in seen:
                    models.append(_model(mid, label, "cursor", effort_ids))
                    seen.add(mid)
            return models
        return []

    def _permission_modes(self, harness_id: str) -> list[dict[str, str]]:
        full = {"id": "full-access", "name": "Full access", "terminal": "no-approval"}
        if harness_id == "codex":
            return [
                {"id": "supervised", "name": "Read-only", "terminal": "cli-read-only"},
                {"id": "auto-accept-edits", "name": "Workspace write", "terminal": "cli-workspace-write"},
                {"id": "auto", "name": "Auto review", "terminal": "cli-auto-review"},
                full,
            ]
        if harness_id == "claude-code":
            return [
                {"id": "supervised", "name": "Manual", "terminal": "cli-permission-prompts-denied"},
                {"id": "auto-accept-edits", "name": "Accept edits", "terminal": "cli-accept-edits"},
                {"id": "auto", "name": "Auto", "terminal": "cli-auto"},
                full,
            ]
        if harness_id == "cursor":
            return [
                {"id": "supervised", "name": "Sandboxed", "terminal": "cli-sandbox"},
                {"id": "auto", "name": "Auto-review", "terminal": "cli-auto-review"},
                full,
            ]
        return [
            {"id": "supervised", "name": "CLI policy", "terminal": "cli-default-policy"},
            full,
        ]

    def _has_env_key(self, env_key: str | None) -> bool:
        if not env_key or not env_key.strip():
            return False
        key = env_key.strip()
        if self.shell_env is not None and callable(getattr(self.shell_env, "get", None)) and self.shell_env.get(key):
            return True
        return bool(os.environ.get(key))

    def _load_codex_catalog(self, raw_path: Any) -> list[dict[str, Any]]:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return []
        trimmed = raw_path.strip()
        path = (self.home / trimmed[2:]) if trimmed.startswith("~/") else Path(trimmed)
        try:
            if not path.is_file() or path.stat().st_size > MAX_CONFIG_BYTES:
                return []
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return []
        items = data.get("models") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return []
        default_efforts = ("minimal", "low", "medium", "high", "xhigh", "max")
        models: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items[:60]:
            if not isinstance(item, dict):
                continue
            slug = _safe_model_id(item.get("slug"))
            if not slug or slug in seen:
                continue
            seen.add(slug)
            display = item.get("display_name")
            label = display.strip() if isinstance(display, str) and display.strip() else slug
            levels = item.get("supported_reasoning_levels")
            eff_ids: list[str] = []
            if isinstance(levels, list):
                for lvl in levels:
                    if isinstance(lvl, dict) and isinstance(lvl.get("effort"), str) and lvl["effort"].strip():
                        eff_ids.append(lvl["effort"].strip())
            models.append(_model(slug, label, "codex", tuple(eff_ids) if eff_ids else default_efforts))
        return models

    @staticmethod
    def _extract_codex_provider_env_keys(config: Any) -> dict[str, str]:
        result: dict[str, str] = {}
        if not isinstance(config, dict):
            return result
        providers = config.get("model_providers")
        if isinstance(providers, dict):
            for name, val in providers.items():
                if isinstance(name, str) and isinstance(val, dict):
                    ek = val.get("env_key")
                    if isinstance(ek, str) and ek.strip():
                        result[name] = ek.strip()
        return result

    @staticmethod
    def _ensure_model_first(
        models: list[dict[str, Any]], model_id: str | None, provider: str, effort_ids: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        safe = _safe_model_id(model_id)
        if not safe:
            return list(models)
        items = list(models)
        for idx, item in enumerate(items):
            if item["id"] == safe:
                return [items.pop(idx), *items]
        return [_model(safe, safe, provider, effort_ids), *items]

    def _discover_codex_profiles(self, fallback_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        codex_efforts = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent")
        base_cfg = self._read_config(".codex/config.toml")
        base_env_keys = self._extract_codex_provider_env_keys(base_cfg)
        raw_base_provider = base_cfg.get("model_provider") if isinstance(base_cfg, dict) else None
        base_provider = raw_base_provider if isinstance(raw_base_provider, str) else None
        base_model = _safe_model_id(base_cfg.get("model")) if isinstance(base_cfg, dict) else None
        raw_base_effort = base_cfg.get("model_reasoning_effort") if isinstance(base_cfg, dict) else None
        base_effort = raw_base_effort if isinstance(raw_base_effort, str) else None
        base_catalog_models = (
            self._load_codex_catalog(base_cfg.get("model_catalog_json")) if isinstance(base_cfg, dict) else []
        )

        def build(
            pid: str,
            label: str,
            cfg: Any,
            *,
            is_default: bool,
            source: str | None,
        ) -> dict[str, Any]:
            prov_keys = {**base_env_keys, **self._extract_codex_provider_env_keys(cfg)}
            raw_provider = cfg.get("model_provider") if isinstance(cfg, dict) else None
            model_provider = raw_provider if isinstance(raw_provider, str) else base_provider
            env_key = prov_keys.get(model_provider) if model_provider else None
            if env_key is None and (model_provider is None or model_provider == "openai"):
                env_key = "OPENAI_API_KEY"
            default_model = _safe_model_id(cfg.get("model")) if isinstance(cfg, dict) else None
            if default_model is None and is_default:
                default_model = base_model
            raw_effort = cfg.get("model_reasoning_effort") if isinstance(cfg, dict) else None
            if isinstance(raw_effort, str) and raw_effort.strip():
                default_effort: str | None = raw_effort.strip()
            else:
                default_effort = base_effort if is_default else None
            loaded_catalog = self._load_codex_catalog(cfg.get("model_catalog_json")) if isinstance(cfg, dict) else []
            models = loaded_catalog or base_catalog_models or list(fallback_models)
            models = self._ensure_model_first(models, default_model, "codex", codex_efforts)
            resolved_model = default_model or (models[0]["id"] if models else None)
            resolved_effort = None
            if resolved_model:
                target = next((m for m in models if m["id"] == resolved_model), None)
                if target and target["efforts"]:
                    if default_effort and any(e["id"] == default_effort for e in target["efforts"]):
                        resolved_effort = default_effort
                    else:
                        resolved_effort = target["efforts"][0]["id"]
            return {
                "id": pid,
                "name": label,
                "model_provider": model_provider,
                "env_key": env_key,
                "env_key_detected": self._has_env_key(env_key),
                "default_model": resolved_model,
                "default_effort": resolved_effort,
                "models": models,
                "is_default": is_default,
                "source": source,
            }

        profiles = [
            build(
                "default",
                f"Default ({base_provider})" if base_provider else "Default",
                base_cfg,
                is_default=True,
                source="~/.codex/config.toml" if isinstance(base_cfg, dict) else None,
            )
        ]
        seen = {"default"}
        codex_dir = self.home / ".codex"
        if codex_dir.is_dir():
            for path in sorted(codex_dir.glob("*.config.toml"))[:50]:
                stem = path.name.removesuffix(".config.toml")
                if not stem or stem in seen or not _PROFILE_ID.fullmatch(stem):
                    continue
                parsed = self._read_config(f".codex/{path.name}")
                if isinstance(parsed, dict):
                    seen.add(stem)
                    profiles.append(build(stem, stem, parsed, is_default=False, source=f"~/.codex/{path.name}"))
        if isinstance(base_cfg, dict) and isinstance(base_cfg.get("profiles"), dict):
            for name, val in list(base_cfg["profiles"].items())[:50]:
                if (
                    not isinstance(name, str)
                    or name in seen
                    or not _PROFILE_ID.fullmatch(name)
                    or not isinstance(val, dict)
                ):
                    continue
                seen.add(name)
                profiles.append(build(name, name, val, is_default=False, source="~/.codex/config.toml"))
        return profiles

    def _discover_profiles(self, harness_id: str, fallback_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if harness_id == "codex":
            return self._discover_codex_profiles(fallback_models)
        default_model = fallback_models[0]["id"] if fallback_models else None
        first_efforts = fallback_models[0].get("efforts") if fallback_models else None
        default_effort = first_efforts[0]["id"] if first_efforts else None
        if harness_id == "claude-code":
            return [
                {
                    "id": "default",
                    "name": "Default",
                    "model_provider": "anthropic",
                    "env_key": "ANTHROPIC_API_KEY",
                    "env_key_detected": self._has_env_key("ANTHROPIC_API_KEY"),
                    "default_model": default_model,
                    "default_effort": default_effort,
                    "models": list(fallback_models),
                    "is_default": True,
                    "source": "~/.claude/settings.json",
                }
            ]
        return [
            {
                "id": "default",
                "name": "Default",
                "model_provider": None,
                "env_key": None,
                "env_key_detected": False,
                "default_model": default_model,
                "default_effort": default_effort,
                "models": list(fallback_models),
                "is_default": True,
                "source": None,
            }
        ]

    def _local_harness(self, harness_id: str, name: str, command: str, executable: str) -> dict[str, Any]:
        base_models = self._local_catalog(harness_id)
        if not base_models:
            raise ValueError(f"no model catalog for local harness {harness_id}")
        profiles = self._discover_profiles(harness_id, base_models)
        models: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for prof in profiles:
            for item in prof.get("models", []):
                if item["id"] not in seen_ids:
                    models.append(item)
                    seen_ids.add(item["id"])
        for item in base_models:
            if item["id"] not in seen_ids:
                models.append(item)
                seen_ids.add(item["id"])
        return {
            "id": harness_id,
            "name": name,
            "kind": "local-code-agent",
            "available": True,
            "experimental": harness_id != "codex",
            "verification": {
                "adapter": "fixture-run-verified" if harness_id == "codex" else "cli-help-and-parser-verified",
                "authenticated_run_verified": False,
            },
            "catalog": {
                "source": CATALOG_SOURCE,
                "reference": ORCA_REFERENCE,
                "configured_models": self._configured_models(harness_id),
            },
            "profiles": profiles,
            "models": models,
            "permission_modes": self._permission_modes(harness_id),
            "supports": {
                "streaming": True,
                "terminal_streaming": True,
                "tools": True,
                "approvals": False,
                "native_permission_flags": True,
                "subagents": harness_id in ("codex", "claude-code"),
                "images": False,
                "terminal": True,
                "worktrees": True,
                "agent_run": True,
                "native_auth": True,
                "profiles": len(profiles) > 1,
            },
            "rate_limits": {"source": "harness-json-events-if-reported"},
            "execution": {
                "adapter": f"{harness_id}-json-stream",
                "prompt_transport": "argv",
            },
        }

    def _discover(self) -> tuple[list[dict[str, Any]], dict[str, str]]:
        now = time.monotonic()
        if self._discovery_cache and now - self._discovery_cache[0] < self._discovery_ttl_seconds:
            return self._discovery_cache[1], self._discovery_cache[2]
        if not self.discover_local:
            self._discovery_cache = (now, [], {})
            return [], {}
        specs = [
            ("codex", "Codex", "codex"),
            ("claude-code", "Claude Code", "claude"),
            ("opencode", "OpenCode", "opencode"),
            ("cursor", "Cursor", "cursor-agent"),
        ]
        harnesses: list[dict[str, Any]] = []
        binaries: dict[str, str] = {}
        for harness_id, name, command in specs:
            executable = self._find_executable(harness_id, command)
            if not executable:
                continue
            try:
                harness = self._local_harness(harness_id, name, command, executable)
            except ValueError:
                continue
            harnesses.append(harness)
            binaries[harness_id] = executable
        self._discovery_cache = (now, harnesses, binaries)
        return harnesses, binaries

    def capabilities(self) -> dict[str, Any]:
        providers = {
            "google": self._provider("google", "Google"),
            "openai": self._provider("openai", "OpenAI"),
            "anthropic": self._provider("anthropic", "Anthropic"),
        }
        local_harnesses, _binaries = self._discover()
        for harness in local_harnesses:
            providers[harness["id"]] = self._native_provider(harness["id"], harness["name"])
        models = [
            {
                "id": "gemini-2.5-flash",
                "name": "Gemini 2.5 Flash",
                "provider": "google",
                "efforts": [{"id": "provider-default", "name": "Provider default"}],
                "image_support": True,
            },
            {
                "id": "gpt-5-mini",
                "name": "GPT-5 mini",
                "provider": "openai",
                "efforts": [
                    {"id": "low", "name": "Low"},
                    {"id": "medium", "name": "Medium"},
                    {"id": "high", "name": "High"},
                ],
                "image_support": True,
            },
            {
                "id": "claude-3-5-sonnet-latest",
                "name": "Claude 3.5 Sonnet",
                "provider": "anthropic",
                "efforts": [{"id": "provider-default", "name": "Provider default"}],
                "image_support": True,
            },
        ]
        terminal_models = [
            {
                "id": "none",
                "name": "No model",
                "provider": "none",
                "efforts": [{"id": "fixed", "name": "Fixed"}],
                "image_support": False,
            }
        ]
        fallback = [
            {
                "id": "openbrowser-code",
                "name": "OpenBrowser Code",
                "kind": "control-plane-adapter",
                "available": True,
                "profiles": self._discover_profiles("openbrowser-code", models),
                "models": models,
                "permission_modes": [
                    {"id": "supervised", "name": "Supervised", "terminal": "approval-required"},
                    {"id": "auto-accept-edits", "name": "Auto-accept edits", "terminal": "approval-required"},
                    {"id": "auto", "name": "Auto", "terminal": "approval-required-no-provider-review"},
                    {"id": "full-access", "name": "Full access", "terminal": "no-approval"},
                ],
                "supports": {
                    "streaming": False,
                    "terminal_streaming": True,
                    "tools": True,
                    "approvals": True,
                    "subagents": False,
                    "images": True,
                    "terminal": True,
                    "worktrees": True,
                    "agent_run": False,
                    "native_auth": False,
                },
                "rate_limits": {"source": "provider-response-headers"},
            },
            {
                "id": "local-terminal",
                "name": "Local terminal",
                "kind": "terminal-only",
                "available": True,
                "profiles": self._discover_profiles("local-terminal", terminal_models),
                "models": terminal_models,
                "permission_modes": [
                    {"id": "supervised", "name": "Supervised", "terminal": "approval-required"},
                    {"id": "full-access", "name": "Full access", "terminal": "no-approval"},
                ],
                "supports": {
                    "streaming": False,
                    "terminal_streaming": True,
                    "tools": False,
                    "approvals": True,
                    "subagents": False,
                    "images": False,
                    "terminal": True,
                    "worktrees": False,
                    "agent_run": False,
                    "native_auth": False,
                },
                "rate_limits": {"source": "not-applicable"},
            },
        ]
        harnesses = [*local_harnesses, *fallback] if local_harnesses else fallback
        return {"providers": providers, "harnesses": harnesses}

    def resolve(
        self,
        harness_id: str,
        model_id: str,
        effort_id: str,
        permission_mode: str,
        *,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        capabilities = self.capabilities()
        harness = next((item for item in capabilities["harnesses"] if item["id"] == harness_id), None)
        if harness is None:
            raise ValueError("unknown harness")
        profiles = harness.get("profiles") or []
        profile: dict[str, Any] | None = None
        if profile_id:
            if profiles:
                profile = next((item for item in profiles if item["id"] == profile_id), None)
                if profile is None:
                    raise ValueError(f"profile '{profile_id}' is not in the harness capability descriptor")
        elif profiles:
            profile = next((item for item in profiles if item.get("is_default")), profiles[0])
        active_models = profile["models"] if profile and profile.get("models") else harness["models"]
        model = next((item for item in active_models if item["id"] == model_id), None)
        if model is None and not profile_id:
            model = next((item for item in harness["models"] if item["id"] == model_id), None)
        if model is None:
            raise ValueError("model is not in the harness capability descriptor")
        effort = next((item for item in model["efforts"] if item["id"] == effort_id), None)
        if effort is None:
            raise ValueError("effort is not in the model capability descriptor")
        mode = next((item for item in harness["permission_modes"] if item["id"] == permission_mode), None)
        if mode is None:
            raise ValueError("permission mode is not in the harness capability descriptor")
        provider = capabilities["providers"].get(
            model["provider"],
            {
                "id": "none",
                "name": "None",
                "auth": {
                    "oauth": {"supported": False, "configured": False},
                    "api_key": {"supported": False},
                    "native": {"supported": False},
                },
            },
        )
        return {
            "harness": harness,
            "profile": profile,
            "model": model,
            "effort": effort,
            "permission_mode": mode,
            "provider": provider,
        }

    @staticmethod
    def _cursor_model(model_id: str, effort_id: str) -> str:
        if model_id == "auto" or effort_id in ("", "default", "provider-default"):
            return model_id
        suffix = f"-{effort_id}"
        if model_id.endswith(suffix):
            return model_id
        if model_id.startswith("claude-"):
            return f"{model_id}-thinking{suffix}"
        return f"{model_id}{suffix}"

    def build_run_argv(
        self,
        harness_id: str,
        model_id: str,
        effort_id: str,
        permission_mode: str,
        prompt: str,
        *,
        profile_id: str | None = None,
    ) -> dict[str, list[str]]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt is required")
        if "\x00" in prompt:
            raise ValueError("prompt must not contain NUL bytes")
        if len(prompt.encode("utf-8")) > MAX_RUN_PROMPT_BYTES:
            raise ValueError(f"prompt exceeds the {MAX_RUN_PROMPT_BYTES}-byte run budget")
        if len(json.dumps(prompt, ensure_ascii=False).encode("utf-8")) - 2 > MAX_RUN_PROMPT_JSON_BYTES:
            raise ValueError(f"prompt exceeds the {MAX_RUN_PROMPT_JSON_BYTES}-byte serialized JSON prompt budget")
        resolved = self.resolve(harness_id, model_id, effort_id, permission_mode, profile_id=profile_id)
        harness = resolved["harness"]
        if not harness.get("supports", {}).get("agent_run"):
            raise ValueError("selected harness does not support agent runs")
        _local, binaries = self._discover()
        executable = binaries.get(harness_id)
        if not executable:
            raise ValueError("selected local harness is not installed")
        harness_prompt = compose_harness_prompt(prompt)
        active_profile = (
            resolved["profile"]["id"]
            if resolved.get("profile")
            and resolved["profile"].get("id") not in (None, "", "default")
            and _PROFILE_ID.fullmatch(str(resolved["profile"]["id"]))
            else None
        )
        argv: list[str] = []
        if harness_id == "codex":
            argv = [executable, "exec"]
            if active_profile:
                argv.extend(["-p", active_profile])
            argv.extend(["--json", "--color", "never", "--ephemeral", "--skip-git-repo-check"])
            if permission_mode != "full-access":
                argv.append("--no-subagents")
            if model_id != "default":
                argv.extend(["-m", model_id])
            if effort_id not in ("default", "provider-default"):
                argv.extend(["-c", f"model_reasoning_effort={effort_id}"])
            if permission_mode == "supervised":
                argv.extend(["-s", "read-only"])
            elif permission_mode == "auto-accept-edits":
                argv.extend(["-s", "workspace-write"])
            elif permission_mode == "auto":
                argv.append("--approve-for-me")
            elif permission_mode == "full-access":
                argv.append("--dangerously-bypass-approvals-and-sandbox")
            argv.extend(["--", harness_prompt])
        elif harness_id == "claude-code":
            argv = [
                executable,
                "-p",
                "--output-format",
                "stream-json",
                "--verbose",
                "--include-partial-messages",
                "--no-session-persistence",
                "--model",
                model_id,
            ]
            if effort_id not in ("default", "provider-default"):
                argv.extend(["--effort", effort_id])
            if permission_mode == "supervised":
                argv.extend(["--permission-mode", "manual", "--permission-prompts", "none"])
            elif permission_mode == "auto-accept-edits":
                argv.extend(["--permission-mode", "acceptEdits", "--permission-prompts", "none"])
            elif permission_mode == "auto":
                argv.extend(["--permission-mode", "auto", "--permission-prompts", "none"])
            elif permission_mode == "full-access":
                argv.append("--dangerously-skip-permissions")
            argv.extend(["--", harness_prompt])
        elif harness_id == "opencode":
            argv = [executable, "run", "--format", "json"]
            if model_id != "default":
                argv.extend(["-m", model_id])
            if effort_id not in ("default", "provider-default"):
                argv.extend(["--variant", effort_id])
            if permission_mode == "full-access":
                argv.append("--auto")
            argv.extend(["--", harness_prompt])
        elif harness_id == "cursor":
            argv = [
                executable,
                "-p",
                "--output-format",
                "stream-json",
                "--stream-partial-output",
                "--model",
                self._cursor_model(model_id, effort_id),
            ]
            if permission_mode == "supervised":
                argv.extend(["--sandbox", "enabled"])
            elif permission_mode == "auto":
                argv.append("--auto-review")
            elif permission_mode == "full-access":
                argv.append("--yolo")
            argv.extend(["--", harness_prompt])
        else:
            raise ValueError("selected harness has no run adapter")
        display = list(argv)
        display[-1] = "<prompt>"
        return {"argv": argv, "display_argv": display}
