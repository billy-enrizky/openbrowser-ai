"""Transport-neutral lean MCP protocol state and pure request handling.

The stdio prelude answers discovery, initialization, ping, the tool catalog,
the empty list methods, notifications, and protocol errors through these
methods before the event loop is imported, so nothing here may import
``asyncio``.
"""

from __future__ import annotations

import time

from .catalog import load_tool_definitions
from .protocol import (
    CLIENT_CAPABILITIES_META,
    LEGACY_PROTOCOL_VERSIONS,
    MODERN_PROTOCOL_VERSION,
    PROTOCOL_VERSION_META,
    SERVER_INFO_META,
    SERVER_NAME,
    ProtocolRpcError,
)

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Any

CACHE_TTL_MS = 60_000


def _distribution_version() -> str:
    from openbrowser._dist_version import installed_version

    try:
        return installed_version()
    except Exception:
        return "0+unknown"


class LeanProtocolState:
    """Era, server identity, and every request method that needs no event loop."""

    def __init__(self, server_version: str, *, started_at: float | None = None) -> None:
        self._server_version = server_version
        self._start_time = time.time() if started_at is None else started_at
        self._era: str | None = None
        self._protocol_version: str | None = None

    @property
    def _server_info(self) -> dict[str, str]:
        return {"name": SERVER_NAME, "version": self._server_version}

    @property
    def _meta(self) -> dict[str, dict[str, str]]:
        return {SERVER_INFO_META: self._server_info}

    def _tools_for(self, modern: bool) -> list[dict[str, Any]]:
        return list(load_tool_definitions(modern=modern))

    def _modern_request_version(self, params: dict[str, Any]) -> str:
        meta = params.get("_meta")
        if not isinstance(meta, dict):
            raise ProtocolRpcError(-32602, "Modern requests require a _meta envelope")
        version = meta.get(PROTOCOL_VERSION_META)
        if not isinstance(version, str) or not version:
            raise ProtocolRpcError(-32602, "Modern _meta requires a protocolVersion string")
        if not isinstance(meta.get(CLIENT_CAPABILITIES_META), dict):
            raise ProtocolRpcError(-32602, "Modern _meta requires clientCapabilities as an object")
        if version != MODERN_PROTOCOL_VERSION:
            raise ProtocolRpcError(-32022, f"Unsupported protocol version: {version}")
        return version

    def _activate_modern(self, params: dict[str, Any]) -> None:
        version = self._modern_request_version(params)
        if self._era == "legacy":
            raise ProtocolRpcError(-32600, "Modern request arrived on a legacy connection")
        self._era = "modern"
        self._protocol_version = version

    def _require_legacy(self) -> None:
        if self._era is None:
            raise ProtocolRpcError(-32600, "Legacy session is not initialized")
        if self._era != "legacy":
            raise ProtocolRpcError(-32600, "Legacy request arrived on a modern connection")

    def _metadata(self, *, modern: bool) -> dict[str, Any]:
        if not modern:
            return {}
        return {"resultType": "complete", "_meta": self._meta}

    def _cache_metadata(self, *, modern: bool, ttl_ms: int = CACHE_TTL_MS) -> dict[str, Any]:
        if not modern:
            return {}
        return {"ttlMs": ttl_ms, "cacheScope": "private", **self._metadata(modern=True)}

    def _catalog_result(self, *, modern: bool) -> dict[str, Any]:
        return {
            "tools": self._tools_for(modern),
            **self._cache_metadata(modern=modern),
        }

    def _discover_result(self) -> dict[str, Any]:
        return {
            "supportedVersions": [MODERN_PROTOCOL_VERSION],
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"listChanged": False, "subscribe": False},
                "prompts": {"listChanged": False},
            },
            **self._cache_metadata(modern=True, ttl_ms=0),
        }

    def _initialize_result(self, params: dict[str, Any]) -> dict[str, Any]:
        if self._era is not None:
            raise ProtocolRpcError(-32022, "initialize is only allowed once per connection")
        if not isinstance(params.get("capabilities"), dict):
            raise ProtocolRpcError(-32602, "initialize requires capabilities as an object")
        if not isinstance(params.get("clientInfo"), dict):
            raise ProtocolRpcError(-32602, "initialize requires clientInfo as an object")
        requested = params.get("protocolVersion")
        if requested == MODERN_PROTOCOL_VERSION:
            chosen = MODERN_PROTOCOL_VERSION
            era = "modern"
        elif isinstance(requested, str) and requested in LEGACY_PROTOCOL_VERSIONS:
            chosen = requested
            era = "legacy"
        else:
            raise ProtocolRpcError(-32602, f"Unsupported initialize protocolVersion: {requested!r}")
        # A modern initialize negotiates the connection era. Follow-up methods
        # may use the standard params envelope, while the stateless _meta path
        # remains available for clients that start with tools/list or discover.
        self._era = era
        self._protocol_version = chosen
        return {
            "protocolVersion": chosen,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"listChanged": False, "subscribe": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": self._server_info,
        }

    def _request_era(self, params: dict[str, Any]) -> bool:
        """Return True for a modern request and False for an initialized legacy request.

        Legacy JSON-RPC clients may attach a ``_meta`` object carrying only a
        progress token. Only the modern protocol-version key changes the era.
        """
        meta = params.get("_meta")
        modern_meta = isinstance(meta, dict) and isinstance(meta.get(PROTOCOL_VERSION_META), str)
        if self._era is None:
            if modern_meta:
                self._activate_modern(params)
                return True
            raise ProtocolRpcError(-32600, "Session is not initialized")
        if self._era == "legacy":
            if modern_meta:
                raise ProtocolRpcError(-32600, "Modern request arrived on a legacy connection")
            self._require_legacy()
            return False
        if modern_meta:
            self._activate_modern(params)
        return True

    def _handle_pure_request(self, method: str, params: dict[str, Any]) -> Any:
        """Return the result for every request method except ``tools/call``."""
        if method == "server/discover":
            if self._era is None or isinstance(params.get("_meta"), dict):
                self._activate_modern(params)
            elif self._era == "legacy":
                raise ProtocolRpcError(-32600, "Modern request arrived on a legacy connection")
            return self._discover_result()
        if method == "initialize":
            return self._initialize_result(params)
        if method == "ping":
            if self._era == "modern":
                if isinstance(params.get("_meta"), dict):
                    self._activate_modern(params)
                return {"resultType": "complete", "_meta": self._meta}
            return {}
        if method == "logging/setLevel":
            raise LookupError(f"Method not found: {method}")
        modern = self._request_era(params)
        if method == "tools/list":
            return self._catalog_result(modern=modern)
        if method == "resources/list":
            return {"resources": [], **self._cache_metadata(modern=modern)}
        if method == "resources/templates/list":
            return {"resourceTemplates": [], **self._cache_metadata(modern=modern)}
        if method == "prompts/list":
            return {"prompts": [], **self._cache_metadata(modern=modern)}
        raise LookupError(f"Method not found: {method}")
