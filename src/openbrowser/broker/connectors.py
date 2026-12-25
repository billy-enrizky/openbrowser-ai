"""Connector registry and credential custody."""

from __future__ import annotations

import ipaddress
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .protocol import now_ms
from .store import read_versioned, write_versioned

CONNECTORS = [
    {"id": "slack", "name": "Slack", "auth": "api_key"},
    {"id": "linear", "name": "Linear", "auth": "api_key"},
    {"id": "github", "name": "GitHub", "auth": "api_key"},
    {"id": "gmail", "name": "Gmail", "auth": "oauth"},
    {"id": "calendar", "name": "Google Calendar", "auth": "oauth"},
    {"id": "sentry", "name": "Sentry", "auth": "api_key"},
    {"id": "vercel", "name": "Vercel", "auth": "api_key"},
    {"id": "notion", "name": "Notion", "auth": "api_key"},
    {"id": "webhooks", "name": "Webhooks", "auth": "webhook"},
]

LOOPBACK_WEBHOOK_HOSTS = ("127.0.0.1", "localhost", "::1")
SECRET_CONFIG_KEYS = ("secret", "token")


class ConnectorStore:
    def __init__(self, path: Path, secret_store, redactor, allow_remote_webhooks: bool = False) -> None:
        self.path = path
        self.secret_store = secret_store
        self.redactor = redactor
        self.allow_remote_webhooks = allow_remote_webhooks
        self.config: dict[str, Any] = {}
        _, data = read_versioned(path)
        if isinstance(data, dict):
            self.config = self._without_secrets(data)
        self._validate_loaded_webhooks()

    def _save(self) -> None:
        write_versioned(self.path, self._without_secrets(self.config))

    @classmethod
    def _without_secrets(cls, config: dict[str, Any]) -> dict[str, Any]:
        """Drop legacy inline credentials so they are never re-persisted."""
        clean: dict[str, Any] = {}
        for connector_id, value in config.items():
            if isinstance(value, dict):
                clean[connector_id] = {key: item for key, item in value.items() if key not in SECRET_CONFIG_KEYS}
            else:
                clean[connector_id] = value
        return clean

    def _validate_webhook_url(self, url: str) -> str:
        parsed = urlparse(url)
        if parsed.scheme not in ("https", "http") or not parsed.hostname:
            raise ValueError("webhook URL must be absolute HTTP or HTTPS")
        if parsed.scheme == "http" and parsed.hostname not in LOOPBACK_WEBHOOK_HOSTS:
            raise ValueError("plain HTTP webhooks are allowed only for loopback")
        if parsed.hostname not in LOOPBACK_WEBHOOK_HOSTS and not self.allow_remote_webhooks:
            raise PermissionError("remote webhooks are disabled until a DNS-pinning transport is available")
        return url

    def _validate_loaded_webhooks(self) -> None:
        webhooks = self.config.get("webhooks")
        if webhooks is None:
            return
        if not isinstance(webhooks, dict):
            raise ValueError("webhooks config must be an object")
        url = webhooks.get("url")
        if url is not None:
            if not isinstance(url, str):
                raise ValueError("webhook URL must be absolute HTTP or HTTPS")
            self._validate_webhook_url(url)

    def list(self) -> list[dict[str, Any]]:
        result = []
        for connector in CONNECTORS:
            entry: dict[str, Any] = dict(connector)
            entry["configured"] = self.secret_store.has(f"connector:{connector['id']}:credential") or bool(
                self.config.get(connector["id"])
            )
            entry["verified"] = bool(self.config.get(connector["id"], {}).get("verified"))
            entry["config"] = {
                key: value
                for key, value in self.config.get(connector["id"], {}).items()
                if key not in ("secret", "token")
            }
            result.append(entry)
        return result

    async def configure(self, payload: dict[str, Any]) -> dict[str, Any]:
        connector_id = str(payload.get("connector_id"))
        connector = next((item for item in CONNECTORS if item["id"] == connector_id), None)
        if connector is None:
            raise ValueError("unknown connector")
        if connector_id == "webhooks":
            url = self._validate_webhook_url(str(payload.get("webhook_url") or ""))
            self.config[connector_id] = {"url": url, "verified": False, "updated_at_ms": now_ms()}
            secret = payload.get("secret")
            if isinstance(secret, str) and secret:
                self.secret_store.set(f"connector:{connector_id}:credential", secret)
                self.redactor.add_secret(secret)
            self._save()
            return {"connector_id": connector_id, "configured": True, "verified": False}
        api_key = str(payload.get("api_key") or "")
        if not api_key.strip():
            raise ValueError("API key is required")
        self.redactor.add_secret(api_key)
        verified = False
        if connector_id == "github":
            try:
                async with httpx.AsyncClient(timeout=15) as client:
                    response = await client.get(
                        "https://api.github.com/user",
                        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/vnd.github+json"},
                    )
                if response.status_code == 200:
                    verified = True
                elif response.status_code in (401, 403):
                    raise PermissionError("GitHub rejected the token")
                else:
                    return {
                        "connector_id": connector_id,
                        "configured": False,
                        "verified": False,
                        "retryable": True,
                        "error": f"GitHub returned {response.status_code}",
                    }
            except httpx.HTTPError:
                return {
                    "connector_id": connector_id,
                    "configured": False,
                    "verified": False,
                    "retryable": True,
                    "error": "GitHub validation unavailable",
                }
        self.secret_store.set(f"connector:{connector_id}:credential", api_key.strip())
        self.config[connector_id] = {"verified": verified, "updated_at_ms": now_ms()}
        self._save()
        return {"connector_id": connector_id, "configured": True, "verified": verified}

    def clear(self, connector_id: str) -> dict[str, Any]:
        self.secret_store.delete(f"connector:{connector_id}:credential")
        self.config.pop(connector_id, None)
        self._save()
        return {"connector_id": connector_id, "configured": False}

    async def test_webhook(self) -> dict[str, Any]:
        config = self.config.get("webhooks", {})
        url = config.get("url")
        if not isinstance(url, str):
            raise ValueError("webhook is not configured")
        self._validate_webhook_url(url)
        parsed = urlparse(url)
        if parsed.hostname:
            try:
                addresses = {
                    item[4][0]
                    for item in socket.getaddrinfo(
                        parsed.hostname,
                        parsed.port or (443 if parsed.scheme == "https" else 80),
                        type=socket.SOCK_STREAM,
                    )
                }
            except OSError:
                addresses = set()
            for address in addresses:
                ip = ipaddress.ip_address(address)
                if (ip.is_private or ip.is_link_local or ip.is_loopback) and (
                    parsed.hostname not in LOOPBACK_WEBHOOK_HOSTS
                ):
                    raise PermissionError("webhook resolves to a non-public address")
        secret = self.secret_store.get("connector:webhooks:credential") or ""
        headers = {"Content-Type": "application/json"}
        if secret:
            headers["X-OpenBrowser-Token"] = secret
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            response = await client.post(
                url,
                json={"type": "openbrowser.connector.test", "ts": now_ms()},
                headers=headers,
                follow_redirects=False,
            )
        return {"delivered": 200 <= response.status_code < 300, "status": response.status_code}
