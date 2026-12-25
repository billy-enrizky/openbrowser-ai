"""Cross-platform user shell and OS configuration environment loader.

Loads environment variables and PATH entries from:
- macOS: ~/.zshenv, ~/.zprofile, ~/.profile, ~/.bash_profile, ~/.bashrc, ~/.zshrc,
  ~/.openbrowser/.env, plus optional bounded login/interactive shell probe.
- Linux: /etc/environment, ~/.config/environment.d/*.conf, ~/.profile, ~/.bash_profile,
  ~/.bashrc, ~/.zshenv, ~/.zprofile, ~/.zshrc, ~/.config/fish/config.fish,
  ~/.openbrowser/.env, plus optional bounded shell probe.
- Windows: HKLM/HKCU Environment registry keys, PowerShell 5.1/7+ profile scripts,
  AppData/LocalAppData openbrowser .env files, and optional Git Bash dotfiles.

All secret-shaped values are classified and registered with the broker redactor.
Raw secret values are never exposed over RPC payloads.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_CONFIG_FILE_BYTES = 512 * 1024
MAX_SOURCE_DEPTH = 3
SHELL_PROBE_TIMEOUT_SECONDS = 2.5
PROBE_MARKER = "__OPENBROWSER_SHELL_ENV_BEGIN_9F3A__"

PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
    "azure": ("AZURE_OPENAI_API_KEY",),
}

TOOL_CONFIG_PREFIXES = (
    "CODEX_",
    "CLAUDE_",
    "CURSOR_",
    "OPENCODE_",
    "OPENBROWSER_",
    "HOMEBREW_",
    "NVM_",
    "FNM_",
    "VOLTA_",
    "CARGO_",
    "RUSTUP_",
    "PYENV_",
    "UV_",
    "CONDA_",
    "VIRTUAL_ENV",
    "GOPATH",
    "GOROOT",
    "NODE_",
    "NPM_",
    "PNPM_",
    "BUN_",
    "XDG_",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "SSL_CERT_",
    "REQUESTS_CA_BUNDLE",
    "AWS_PROFILE",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "GOOGLE_CLOUD_",
    "ANTHROPIC_BASE_URL",
    "OPENAI_BASE_URL",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT",
)

_SECRET_NAME_RE = re.compile(
    r"(?:^|_)(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_?KEY|ACCESS_?KEY|"
    r"AUTH_?KEY|CLIENT_?SECRET|CREDENTIAL|BEARER|COOKIE|SIGNING_?KEY|SESSION_?SECRET)(?:$|_)",
    re.IGNORECASE,
)
_NON_SECRET_SUFFIX_RE = re.compile(
    r"_(?:BACKEND|MODE|PATH|DIR|FILE|ENABLED|DISABLED|URL|HOST|PORT|TYPE|FORMAT|STRATEGY|STORE|PROVIDER|COUNT|LIMIT|TIMEOUT)$",
    re.IGNORECASE,
)
_SECRET_VALUE_PREFIXES = (
    "sk-",
    "sk-ant-",
    "AIza",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "xapp-",
    "AKIA",
    "ASIA",
    "eyJ",
)

_POSIX_ASSIGN_RE = re.compile(
    r"^\s*(?:(?:export|typeset\s+-[a-zA-Z]*x[a-zA-Z]*|declare\s+-[a-zA-Z]*x[a-zA-Z]*)\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$"
)
_POSIX_UNSET_RE = re.compile(r"^\s*unset\s+([A-Za-z_][A-Za-z0-9_\s]*)$")
_POSIX_SOURCE_RE = re.compile(r"^\s*(?:source|\.)\s+(.+?)\s*$")
_ZSH_PATH_ARRAY_RE = re.compile(r"^\s*path\s*(\+?=)\s*\(([^)]*)\)\s*$")
_FISH_SET_RE = re.compile(r"^\s*set\s+(?:-[a-zA-Z]+\s+)*([A-Za-z_][A-Za-z0-9_]*)\s+(.+?)\s*$")
_FISH_ADD_PATH_RE = re.compile(r"^\s*fish_add_path\s+(?:-[a-zA-Z]+\s+)*(.+?)\s*$")
_PS_ENV_ASSIGN_RE = re.compile(r"^\s*\$env:([A-Za-z_][A-Za-z0-9_]*)\s*(\+?=)\s*(.+?)\s*$", re.IGNORECASE)
_PS_SET_ENV_RE = re.compile(
    r"^\s*\[(?:System\.)?Environment\]::SetEnvironmentVariable\(\s*"
    r"(['\"])([A-Za-z_][A-Za-z0-9_]*)\1\s*,\s*(['\"])(.*?)\3(?:\s*,.*)?\)\s*$",
    re.IGNORECASE,
)
_VAR_EXPANSION_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_WIN_VAR_RE = re.compile(r"%([A-Za-z_][A-Za-z0-9_]*)%")


def normalize_platform(raw: str | None = None) -> str:
    value = (raw or sys.platform).lower()
    if value.startswith("darwin") or value == "macos":
        return "darwin"
    if value.startswith("win") or value in ("nt", "cygwin", "msys"):
        return "windows"
    return "linux"


def is_secret_var(key: str, value: str = "") -> bool:
    stripped = value.strip()
    if len(stripped) >= 12 and any(stripped.startswith(prefix) for prefix in _SECRET_VALUE_PREFIXES):
        return True
    if _NON_SECRET_SUFFIX_RE.search(key):
        return False
    return bool(_SECRET_NAME_RE.search(key))


def classify_var(key: str, value: str = "") -> str:
    upper = key.upper()
    if upper == "PATH":
        return "path"
    for keys in PROVIDER_ENV_VARS.values():
        if key in keys:
            return "provider_credential"
    if is_secret_var(key, value):
        return "secret"
    if any(key.startswith(prefix) or upper.startswith(prefix.upper()) for prefix in TOOL_CONFIG_PREFIXES):
        return "tool_config"
    return "custom"


def _strip_inline_comment(raw: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "#" and not in_single and not in_double and (idx == 0 or raw[idx - 1].isspace()):
            return raw[:idx].rstrip()
    return raw.strip()


def _expand_vars(text: str, env: dict[str, str], *, home: Path, windows: bool = False) -> str:
    def lookup(name: str, default: str = "") -> str:
        if name == "HOME":
            return env.get("HOME", str(home))
        if name == "USERPROFILE":
            return env.get("USERPROFILE", str(home))
        if windows:
            for existing_k, existing_v in env.items():
                if existing_k.lower() == name.lower():
                    return existing_v
            return default
        return env.get(name, default)

    def repl_posix(match: re.Match[str]) -> str:
        if match.group(1):
            name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            val = lookup(name, "")
            return val if val else default
        return lookup(match.group(3), "")

    expanded = _VAR_EXPANSION_RE.sub(repl_posix, text)
    if windows:
        expanded = re.sub(
            r"\$env:([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: lookup(m.group(1), ""),
            expanded,
            flags=re.IGNORECASE,
        )
        expanded = _WIN_VAR_RE.sub(lambda m: lookup(m.group(1), m.group(0)), expanded)
    if expanded == "~":
        expanded = str(home)
    elif expanded.startswith("~/") or (windows and expanded.startswith("~\\")):
        expanded = str(home) + expanded[1:]
    return expanded


def _unquote_value(raw: str, env: dict[str, str], *, home: Path, windows: bool = False) -> tuple[str, bool]:
    cleaned = _strip_inline_comment(raw).rstrip(";").strip()
    if not cleaned:
        return "", True
    # Skip dynamic command substitutions in static parser (live shell probe handles those safely).
    if cleaned.startswith("'") and cleaned.endswith("'") and len(cleaned) >= 2:
        return cleaned[1:-1], True
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        inner = cleaned[1:-1]
        if "$(" in inner or "`" in inner:
            return "", False
        inner = inner.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
        return _expand_vars(inner, env, home=home, windows=windows), True
    if "$(" in cleaned or "`" in cleaned:
        return "", False
    return _expand_vars(cleaned, env, home=home, windows=windows), True


def _dedupe_path(path_value: str, sep: str) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for item in path_value.split(sep):
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower() if sep == ";" else cleaned
        if key not in seen:
            seen.add(key)
            parts.append(cleaned)
    return sep.join(parts)


def _display_source(path: Path, home: Path) -> str:
    try:
        rel = path.resolve().relative_to(home.resolve())
        return f"~/{rel.as_posix()}"
    except Exception:
        try:
            rel = path.relative_to(home)
            return f"~/{rel.as_posix()}"
        except Exception:
            return str(path)


def _read_bounded_lines(path: Path) -> list[str] | None:
    try:
        if not path.is_file() or path.stat().st_size > MAX_CONFIG_FILE_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None


@dataclass
class ShellEnvSnapshot:
    platform: str
    shell: str
    home: Path
    env: dict[str, str] = field(default_factory=dict)
    user_vars: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    sources_loaded: list[str] = field(default_factory=list)
    probed_shell: bool = False

    @property
    def path_sep(self) -> str:
        return ";" if self.platform == "windows" else ":"

    def get(self, key: str, default: str | None = None) -> str | None:
        if key in self.env:
            return self.env[key]
        if self.platform == "windows":
            lower = key.lower()
            for existing_k, existing_v in self.env.items():
                if existing_k.lower() == lower:
                    return existing_v
        return default

    def resolved_path(self, base_env: dict[str, str] | None = None) -> str:
        sep = self.path_sep
        segments: list[str] = []
        shell_path = self.get("PATH") or self.get("Path") or ""
        if shell_path:
            segments.append(shell_path)
        if base_env:
            base_path = base_env.get("PATH") or base_env.get("Path") or ""
            if base_path:
                segments.append(base_path)
        if not segments:
            return "/usr/bin:/bin" if self.platform != "windows" else ""
        return _dedupe_path(sep.join(segments), sep)

    def provider_api_key(self, provider: str) -> tuple[str, str, str] | None:
        """Return (env_var, value, source) when a provider API key exists in shell/OS config."""
        candidates = PROVIDER_ENV_VARS.get(provider, ())
        for key in candidates:
            value = self.get(key)
            if value and value.strip():
                source = self.sources.get(key, "process-env")
                return key, value.strip(), source
        return None

    def provider_keys_summary(self) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for provider, keys in PROVIDER_ENV_VARS.items():
            found = self.provider_api_key(provider)
            if found:
                env_var, _, source = found
                summary[provider] = {
                    "detected": True,
                    "env_var": env_var,
                    "source": source,
                }
            else:
                summary[provider] = {
                    "detected": False,
                    "env_var": keys[0],
                    "source": None,
                }
        return summary

    def register_secrets(self, redactor: Any) -> int:
        if redactor is None or not callable(getattr(redactor, "add_secret", None)):
            return 0
        count = 0
        for key, value in self.env.items():
            trimmed = value.strip()
            if len(trimmed) >= 8 and is_secret_var(key, trimmed):
                redactor.add_secret(trimmed)
                count += 1
        return count

    def user_config_env(self) -> dict[str, str]:
        """Variables explicitly recognized from user shell/OS config files (not arbitrary process env)."""
        return dict(self.user_vars)

    def sanitized_summary(self) -> dict[str, Any]:
        provider_summary = self.provider_keys_summary()
        detected_providers = [p for p, info in provider_summary.items() if info["detected"]]
        path_val = self.resolved_path()
        path_entries = [p for p in path_val.split(self.path_sep) if p]
        return {
            "platform": self.platform,
            "shell": self.shell,
            "sources_loaded": list(self.sources_loaded),
            "probed_shell": self.probed_shell,
            "variable_count": len(self.user_vars),
            "path_entries_count": len(path_entries),
            "provider_keys": detected_providers,
        }

    def sanitized_payload(self, limit: int = 200) -> dict[str, Any]:
        variables: list[dict[str, Any]] = []
        for key in sorted(self.user_vars.keys())[:limit]:
            value = self.user_vars[key]
            secret = is_secret_var(key, value)
            variables.append(
                {
                    "key": key,
                    "source": self.sources.get(key, "config"),
                    "category": classify_var(key, value),
                    "is_secret": secret,
                    "value_preview": "[REDACTED]" if secret else value[:512],
                }
            )
        return {
            **self.sanitized_summary(),
            "provider_keys_detected": self.provider_keys_summary(),
            "variables": variables,
        }


class ShellEnvLoader:
    """Resolve user shell and OS configuration variables across macOS, Linux, and Windows."""

    def __init__(
        self,
        *,
        home: Path | None = None,
        platform: str | None = None,
        probe_shell: bool | None = None,
        include_system: bool | None = None,
        base_env: dict[str, str] | None = None,
        windows_registry_env: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.platform = normalize_platform(platform)
        self.home = Path(home).expanduser() if home is not None else Path.home()
        self._is_real_home = home is None
        if probe_shell is None:
            env_flag = os.environ.get("OPENBROWSER_BROKER_SHELL_PROBE", "1").strip().lower()
            self.probe_shell = self._is_real_home and env_flag not in ("0", "false", "no")
        else:
            self.probe_shell = probe_shell
        self.include_system = self._is_real_home if include_system is None else include_system
        self.base_env = dict(base_env) if base_env is not None else dict(os.environ)
        self.windows_registry_env = windows_registry_env

    def load(self) -> ShellEnvSnapshot:
        sep = ";" if self.platform == "windows" else ":"
        working: dict[str, str] = dict(self.base_env)
        if self._is_real_home:
            working.setdefault("HOME", str(self.home))
            if self.platform == "windows":
                working.setdefault("USERPROFILE", str(self.home))
        else:
            working["HOME"] = str(self.home)
            if self.platform == "windows":
                working["USERPROFILE"] = str(self.home)
        user_vars: dict[str, str] = {}
        sources: dict[str, str] = {}
        sources_loaded: list[str] = []

        def record(key: str, value: str, source: str) -> None:
            if not key:
                return
            canonical_key = "PATH" if key.upper() == "PATH" else key
            if canonical_key == "PATH":
                merged = _dedupe_path(value, sep)
                working["PATH"] = merged
                user_vars["PATH"] = merged
                sources["PATH"] = source
            else:
                working[canonical_key] = value
                user_vars[canonical_key] = value
                sources[canonical_key] = source

        def unrecord(key: str) -> None:
            working.pop(key, None)
            user_vars.pop(key, None)
            sources.pop(key, None)

        if self.platform == "darwin":
            self._load_posix_files(
                [
                    self.home / ".zshenv",
                    self.home / ".zprofile",
                    self.home / ".profile",
                    self.home / ".bash_profile",
                    self.home / ".bashrc",
                    self.home / ".zshrc",
                    self.home / ".openbrowser" / ".env",
                ],
                working,
                record,
                unrecord,
                sources_loaded,
                windows=False,
            )
            self._append_standard_unix_bins(working, record)
        elif self.platform == "linux":
            files: list[Path] = []
            if self.include_system:
                files.append(Path("/etc/environment"))
            env_d = self.home / ".config" / "environment.d"
            if env_d.is_dir():
                files.extend(sorted(p for p in env_d.glob("*.conf") if p.is_file()))
            files.extend(
                [
                    self.home / ".profile",
                    self.home / ".bash_profile",
                    self.home / ".bashrc",
                    self.home / ".zshenv",
                    self.home / ".zprofile",
                    self.home / ".zshrc",
                    self.home / ".openbrowser" / ".env",
                ]
            )
            self._load_posix_files(files, working, record, unrecord, sources_loaded, windows=False)
            fish_cfg = self.home / ".config" / "fish" / "config.fish"
            self._load_fish_file(fish_cfg, working, record, sources_loaded)
            self._append_standard_unix_bins(working, record)
        else:
            # Windows: Registry -> PowerShell profiles -> AppData/.openbrowser dotenv -> Git Bash dotfiles
            self._load_windows_registry(working, record, sources_loaded)
            ps_files = [
                self.home / "Documents" / "PowerShell" / "profile.ps1",
                self.home / "Documents" / "PowerShell" / "Microsoft.PowerShell_profile.ps1",
                self.home / "Documents" / "WindowsPowerShell" / "profile.ps1",
                self.home / "Documents" / "WindowsPowerShell" / "Microsoft.PowerShell_profile.ps1",
            ]
            for ps_file in ps_files:
                self._load_powershell_file(ps_file, working, record, sources_loaded)
            win_posix_files = [
                self.home / "AppData" / "Roaming" / "openbrowser" / ".env",
                self.home / "AppData" / "Local" / "openbrowser" / ".env",
                self.home / ".profile",
                self.home / ".bash_profile",
                self.home / ".bashrc",
                self.home / ".zshrc",
                self.home / ".openbrowser" / ".env",
            ]
            self._load_posix_files(win_posix_files, working, record, unrecord, sources_loaded, windows=True)
            self._append_standard_windows_bins(working, record)

        shell_name = self._detect_shell(working)
        probed = False
        if self.probe_shell and self.platform in ("darwin", "linux") and sys.platform != "win32":
            probed_env = self._probe_unix_shell(shell_name)
            if probed_env:
                probed = True
                probe_source = f"shell:{Path(shell_name).name}"
                if probe_source not in sources_loaded:
                    sources_loaded.append(probe_source)
                for key, value in probed_env.items():
                    if key.startswith("OPENBROWSER_BROKER_") and key in self.base_env:
                        continue
                    if key == "PATH":
                        merged = _dedupe_path(f"{value}:{working.get('PATH', '')}", ":")
                        working["PATH"] = merged
                        user_vars["PATH"] = merged
                        sources.setdefault("PATH", probe_source)
                    elif key not in self.base_env or self.base_env.get(key) != value:
                        working[key] = value
                        user_vars[key] = value
                        sources.setdefault(key, probe_source)

        # Keep explicit OPENBROWSER_BROKER_* overrides from the invoking process authoritative.
        for key, value in self.base_env.items():
            if key.startswith("OPENBROWSER_BROKER_"):
                working[key] = value

        return ShellEnvSnapshot(
            platform=self.platform,
            shell=shell_name,
            home=self.home,
            env=working,
            user_vars=user_vars,
            sources=sources,
            sources_loaded=sources_loaded,
            probed_shell=probed,
        )

    def _detect_shell(self, env: dict[str, str]) -> str:
        if self.platform == "windows":
            return env.get("COMSPEC", "powershell.exe")
        if env.get("SHELL"):
            return env["SHELL"]
        return "/bin/zsh" if self.platform == "darwin" else "/bin/bash"

    def _load_posix_files(
        self,
        paths: list[Path],
        working: dict[str, str],
        record: Any,
        unrecord: Any,
        sources_loaded: list[str],
        *,
        windows: bool,
        depth: int = 0,
        visited: set[Path] | None = None,
    ) -> None:
        if depth > MAX_SOURCE_DEPTH:
            return
        seen = visited if visited is not None else set()
        sep = ";" if windows else ":"
        for path in paths:
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved in seen:
                continue
            lines = _read_bounded_lines(path)
            if lines is None:
                continue
            seen.add(resolved)
            source_label = _display_source(path, self.home)
            if source_label not in sources_loaded:
                sources_loaded.append(source_label)
            for raw_line in lines:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                src_match = _POSIX_SOURCE_RE.match(line)
                if src_match and depth < MAX_SOURCE_DEPTH:
                    target_raw, ok = _unquote_value(src_match.group(1), working, home=self.home, windows=windows)
                    if ok and target_raw:
                        target_token = target_raw.split()[0]
                        target_path = Path(target_token)
                        if not target_path.is_absolute():
                            target_path = path.parent / target_path
                        self._load_posix_files(
                            [target_path],
                            working,
                            record,
                            unrecord,
                            sources_loaded,
                            windows=windows,
                            depth=depth + 1,
                            visited=seen,
                        )
                    continue
                unset_match = _POSIX_UNSET_RE.match(line)
                if unset_match:
                    for key in unset_match.group(1).split():
                        unrecord(key)
                    continue
                zsh_path_match = _ZSH_PATH_ARRAY_RE.match(line)
                if zsh_path_match:
                    op, body = zsh_path_match.group(1), zsh_path_match.group(2)
                    items: list[str] = []
                    for token in body.split():
                        if token in ("$path", "${path}"):
                            if working.get("PATH"):
                                items.append(working["PATH"])
                        else:
                            val, ok = _unquote_value(token, working, home=self.home, windows=windows)
                            if ok and val:
                                items.append(val)
                    if op == "+=" and working.get("PATH"):
                        items.insert(0, working["PATH"])
                    if items:
                        record("PATH", sep.join(items), source_label)
                    continue
                assign_match = _POSIX_ASSIGN_RE.match(line)
                if assign_match:
                    key, raw_val = assign_match.group(1), assign_match.group(2)
                    val, ok = _unquote_value(raw_val, working, home=self.home, windows=windows)
                    if ok:
                        record(key, val, source_label)

    def _load_fish_file(
        self,
        path: Path,
        working: dict[str, str],
        record: Any,
        sources_loaded: list[str],
    ) -> None:
        lines = _read_bounded_lines(path)
        if lines is None:
            return
        source_label = _display_source(path, self.home)
        if source_label not in sources_loaded:
            sources_loaded.append(source_label)
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            add_path = _FISH_ADD_PATH_RE.match(line)
            if add_path:
                val, ok = _unquote_value(add_path.group(1), working, home=self.home, windows=False)
                if ok and val:
                    current = working.get("PATH", "")
                    record("PATH", f"{val}:{current}" if current else val, source_label)
                continue
            set_match = _FISH_SET_RE.match(line)
            if set_match and ("-x" in line or "-gx" in line or "-xg" in line):
                key, raw_val = set_match.group(1), set_match.group(2)
                val, ok = _unquote_value(raw_val, working, home=self.home, windows=False)
                if ok:
                    record(key, val, source_label)

    def _load_windows_registry(
        self,
        working: dict[str, str],
        record: Any,
        sources_loaded: list[str],
    ) -> None:
        registry_maps: list[tuple[str, dict[str, str]]] = []
        if self.windows_registry_env is not None:
            for hive_name in ("HKLM\\Environment", "HKCU\\Environment"):
                if hive_name in self.windows_registry_env:
                    registry_maps.append((hive_name, dict(self.windows_registry_env[hive_name])))
            for hive_name, entries in self.windows_registry_env.items():
                if hive_name not in ("HKLM\\Environment", "HKCU\\Environment"):
                    registry_maps.append((hive_name, dict(entries)))
        elif sys.platform == "win32":
            registry_maps.extend(self._read_live_windows_registry())

        path_parts: list[str] = []
        for hive_name, entries in registry_maps:
            if not entries:
                continue
            if hive_name not in sources_loaded:
                sources_loaded.append(hive_name)
            for key, raw_val in entries.items():
                expanded = _expand_vars(str(raw_val), working, home=self.home, windows=True)
                if key.upper() == "PATH":
                    if expanded:
                        path_parts.append(expanded)
                else:
                    record(key, expanded, hive_name)
        if path_parts:
            existing = working.get("PATH") or working.get("Path") or ""
            merged = ";".join([*path_parts, existing]) if existing else ";".join(path_parts)
            record("PATH", merged, registry_maps[-1][0])

    @staticmethod
    def _read_live_windows_registry() -> list[tuple[str, dict[str, str]]]:
        results: list[tuple[str, dict[str, str]]] = []
        try:
            import importlib

            winreg: Any = importlib.import_module("winreg")
        except ImportError:
            return results
        hives = [
            (
                "HKLM\\Environment",
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
            ("HKCU\\Environment", winreg.HKEY_CURRENT_USER, r"Environment"),
        ]
        for label, root, subkey in hives:
            entries: dict[str, str] = {}
            try:
                with winreg.OpenKey(root, subkey) as handle:
                    idx = 0
                    while True:
                        try:
                            name, value, _ = winreg.EnumValue(handle, idx)
                            if isinstance(name, str) and isinstance(value, str):
                                entries[name] = value
                            idx += 1
                        except OSError:
                            break
            except OSError:
                continue
            if entries:
                results.append((label, entries))
        return results

    def _load_powershell_file(
        self,
        path: Path,
        working: dict[str, str],
        record: Any,
        sources_loaded: list[str],
    ) -> None:
        lines = _read_bounded_lines(path)
        if lines is None:
            return
        source_label = _display_source(path, self.home)
        if source_label not in sources_loaded:
            sources_loaded.append(source_label)
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            set_env = _PS_SET_ENV_RE.match(line)
            if set_env:
                key, raw_val = set_env.group(2), set_env.group(4)
                val = _expand_vars(raw_val, working, home=self.home, windows=True)
                record(key, val, source_label)
                continue
            assign = _PS_ENV_ASSIGN_RE.match(line)
            if assign:
                key, op, raw_val = assign.group(1), assign.group(2), assign.group(3)
                val, ok = _unquote_value(raw_val, working, home=self.home, windows=True)
                if not ok:
                    continue
                if op == "+=" and key.upper() == "PATH":
                    existing = working.get("PATH", "")
                    record("PATH", f"{existing}{val}" if val.startswith(";") else f"{existing};{val}", source_label)
                elif op == "+=":
                    record(key, f"{working.get(key, '')}{val}", source_label)
                else:
                    record(key, val, source_label)

    def _append_standard_unix_bins(self, working: dict[str, str], record: Any) -> None:
        candidates = [
            self.home / ".local" / "bin",
            self.home / ".cargo" / "bin",
            self.home / ".bun" / "bin",
            self.home / "bin",
        ]
        if self.platform == "darwin":
            candidates.extend([Path("/opt/homebrew/bin"), Path("/opt/homebrew/sbin"), Path("/usr/local/bin")])
        else:
            candidates.extend([Path("/usr/local/bin"), Path("/snap/bin")])
        existing_dirs = [str(p) for p in candidates if p.is_dir()]
        if existing_dirs:
            current = working.get("PATH", "")
            combined = ":".join([current, *existing_dirs]) if current else ":".join(existing_dirs)
            working["PATH"] = _dedupe_path(combined, ":")

    def _append_standard_windows_bins(self, working: dict[str, str], record: Any) -> None:
        candidates = [
            self.home / ".local" / "bin",
            self.home / ".cargo" / "bin",
            self.home / "AppData" / "Roaming" / "npm",
            self.home / "scoop" / "shims",
        ]
        existing_dirs = [str(p) for p in candidates if p.is_dir()]
        if existing_dirs:
            current = working.get("PATH", "")
            combined = ";".join([current, *existing_dirs]) if current else ";".join(existing_dirs)
            working["PATH"] = _dedupe_path(combined, ";")

    def _probe_unix_shell(self, shell_path: str) -> dict[str, str]:
        shell_bin = Path(shell_path)
        if not shell_bin.is_file() or not os.access(shell_bin, os.X_OK):
            return {}
        name = shell_bin.name
        command = f"printf '{PROBE_MARKER}\\0'; env -0"
        if name in ("zsh", "bash"):
            argv = [str(shell_bin), "-l", "-i", "-c", command]
        else:
            argv = [str(shell_bin), "-l", "-c", command]
        probe_env = {
            **self.base_env,
            "HOME": str(self.home),
            "TERM": "dumb",
            "NONINTERACTIVE": "1",
            "ZSH_DISABLE_COMPFIX": "true",
            "CI": "1",
        }
        try:
            completed = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=SHELL_PROBE_TIMEOUT_SECONDS,
                env=probe_env,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return {}
        raw = completed.stdout
        marker = (PROBE_MARKER + "\0").encode("utf-8")
        idx = raw.find(marker)
        if idx < 0:
            return {}
        payload = raw[idx + len(marker) :]
        parsed: dict[str, str] = {}
        for entry in payload.split(b"\0"):
            if b"=" not in entry:
                continue
            k_bytes, v_bytes = entry.split(b"=", 1)
            key = k_bytes.decode("utf-8", errors="replace")
            if not key or key in ("_", "SHLVL", "OLDPWD", "PWD", "PS1", "PS2", "PROMPT"):
                continue
            parsed[key] = v_bytes.decode("utf-8", errors="replace")
        return parsed
