"""OS-backed secret storage for provider credentials."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Protocol


class SecretStore(Protocol):
    def set(self, account: str, value: str) -> None: ...

    def get(self, account: str) -> str | None: ...

    def delete(self, account: str) -> bool: ...

    def has(self, account: str) -> bool: ...


def _quote_security(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _reject_control(value: str, field: str) -> str:
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise ValueError(f"{field} must not contain control characters")
    return value


class MacOSKeychainStore:
    """Store generic passwords in the user's login keychain via Security.framework CLI."""

    def __init__(self, service: str = "ai.openbrowser.broker") -> None:
        self.service = service

    def set(self, account: str, value: str) -> None:
        service = _reject_control(self.service, "service")
        account = _reject_control(account, "account")
        value = _reject_control(value, "value")
        command = (
            f"add-generic-password -U -s {_quote_security(service)} "
            f"-a {_quote_security(account)} -w {_quote_security(value)}\n"
        )
        result = subprocess.run(
            ["security", "-i"],
            input=command,
            text=True,
            capture_output=True,
            timeout=15,
        )
        if result.returncode != 0:
            raise RuntimeError("keychain write failed")

    def get(self, account: str) -> str | None:
        account = _reject_control(account, "account")
        result = subprocess.run(
            ["security", "find-generic-password", "-s", self.service, "-a", account, "-w"],
            text=True,
            capture_output=True,
            timeout=15,
        )
        if result.returncode == 44:
            return None
        if result.returncode != 0:
            raise RuntimeError("keychain read failed")
        return result.stdout.rstrip("\n")

    def delete(self, account: str) -> bool:
        account = _reject_control(account, "account")
        result = subprocess.run(
            ["security", "delete-generic-password", "-s", self.service, "-a", account],
            text=True,
            capture_output=True,
            timeout=15,
        )
        return result.returncode == 0

    def has(self, account: str) -> bool:
        return self.get(account) is not None


class FileSecretStore:
    """Owner-only fallback for platforms without a supported OS keychain."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            self.root.chmod(0o700)

    def _path(self, account: str) -> Path:
        safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in account)
        return self.root / f"{safe}.json"

    def set(self, account: str, value: str) -> None:
        account = _reject_control(account, "account")
        value = _reject_control(value, "value")
        path = self._path(account)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"account": account, "value": value}))
        temporary.chmod(0o600)
        temporary.replace(path)

    def get(self, account: str) -> str | None:
        path = self._path(account)
        try:
            raw = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        if not isinstance(raw, dict):
            raise ValueError("secret file is malformed")
        return raw.get("value")

    def delete(self, account: str) -> bool:
        try:
            self._path(account).unlink()
            return True
        except FileNotFoundError:
            return False

    def has(self, account: str) -> bool:
        return self._path(account).exists()


def default_secret_store(data_dir: Path) -> SecretStore:
    if os.environ.get("OPENBROWSER_BROKER_SECRET_BACKEND", "").strip().lower() == "file":
        return FileSecretStore(data_dir / "secrets")
    if sys.platform == "darwin":
        return MacOSKeychainStore()
    return FileSecretStore(data_dir / "secrets")
