"""Authenticated local OpenBrowser broker for the extension workspace."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import fcntl
import gc
import hashlib
import ipaddress
import json
import math
import os
import secrets
import signal
import socket
import sys
from pathlib import Path
from typing import Any

import psutil
from websockets.asyncio.server import serve

from .agent_runs import AgentRunManager
from .auth import ApiKeyManager, OAuthManager
from .automations import AutomationStore
from .browser_audit import TabActionAuditLedger, tab_action_event_type
from .connectors import CONNECTORS, ConnectorStore
from .harnesses import HarnessRegistry
from .imports import HarnessImportManager
from .projects import ProjectRegistry
from .protocol import (
    EVENT_PAGE_BYTES,
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    canonical,
    digest,
    error_response,
    new_id,
    now_ms,
    raw_response,
    response,
)
from .redaction import Redactor
from .secrets import SecretStore, default_secret_store
from .shell_env import ShellEnvLoader
from .skills import SkillInstaller
from .store import (
    SCHEMA_VERSION,
    EventStore,
    HostIdentity,
    OutboxStore,
    SessionStore,
    ensure_private_dir,
    read_versioned,
    write_versioned,
)
from .terminal import SAFE_RUN_ENV_KEYS, TerminalManager, process_alive, process_group_alive
from .threads import ThreadStore

PAIRING_RENEWAL_FILENAME = "pairing-renew.json"
MAX_PAIRING_TTL_MS = 15 * 60 * 1000


class RetryableEffectError(RuntimeError):
    """An effect is in flight; retry the same idempotency key."""


def write_pairing_renewal(data_dir: Path, ttl_seconds: int = 900) -> dict[str, Any]:
    """Create a local, short-lived pairing grant for an already-running broker.

    The broker reads this mode-0600 file on the next pair attempt. The caller
    prints the code; the file is never accepted after its absolute expiry.
    """
    ensure_private_dir(data_dir)
    ttl_ms = min(max(int(ttl_seconds), 30), MAX_PAIRING_TTL_MS // 1000) * 1000
    created = now_ms()
    data = {
        "request_id": new_id(),
        "pairing_code": secrets.token_urlsafe(18),
        "created_at_ms": created,
        "expires_at_ms": created + ttl_ms,
    }
    payload = {"schema_version": SCHEMA_VERSION, "data": data}
    target = data_dir / PAIRING_RENEWAL_FILENAME
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1, sort_keys=True))
    temporary.chmod(0o600)
    temporary.replace(target)
    return data


def release_memory_pressure() -> None:
    gc.collect()
    if sys.platform == "darwin":
        with contextlib.suppress(Exception):
            ctypes.CDLL(None).malloc_zone_pressure_relief(None, 0)


def paginate_items(
    items: list[Any], limit: int, offset: int, byte_budget: int = 512 * 1024
) -> tuple[list[Any], int, bool]:
    limit = min(max(int(limit), 1), 500)
    offset = max(int(offset), 0)
    page: list[Any] = []
    encoded_bytes = 0
    for item in items[offset:]:
        if len(page) >= limit:
            break
        size = len(canonical(item).encode("utf-8"))
        if page and encoded_bytes + size > byte_budget:
            break
        if not page and size > byte_budget:
            raise ValueError("item exceeds the page budget")
        page.append(item)
        encoded_bytes += size
    next_offset = offset + len(page)
    return page, next_offset, next_offset < len(items)


def is_loopback_bind(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


MAX_RUN_PROVENANCE_KEYS = 16
MAX_RUN_PROVENANCE_BYTES = 4096
MAX_RUN_PROVENANCE_KEY_CHARS = 64
MAX_RUN_PROVENANCE_VALUE_CHARS = 512


def _validated_run_provenance(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {"kind": "user"}
    if not isinstance(raw, dict):
        raise ValueError("provenance must be an object")
    if len(raw) > MAX_RUN_PROVENANCE_KEYS:
        raise ValueError("provenance has too many keys")
    clean: dict[str, Any] = {}
    for key, value in raw.items():
        if (
            not isinstance(key, str)
            or not key
            or len(key) > MAX_RUN_PROVENANCE_KEY_CHARS
            or any(not (char.isalnum() or char in "._-") for char in key)
        ):
            raise ValueError("provenance contains an invalid key")
        if isinstance(value, str):
            if len(value) > MAX_RUN_PROVENANCE_VALUE_CHARS:
                raise ValueError("provenance value exceeds the character limit")
            clean[key] = value
        elif value is None or isinstance(value, (bool, int)):
            clean[key] = value
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("provenance numbers must be finite")
            clean[key] = value
        else:
            raise ValueError("provenance values must be flat scalars")
    kind = clean.get("kind")
    if kind not in ("user", "automation", "page", "attachment"):
        raise ValueError("invalid run provenance")
    if kind in ("page", "attachment"):
        raise PermissionError("page and attachment provenance are disabled for harness runs")
    if len(canonical(clean).encode("utf-8")) > MAX_RUN_PROVENANCE_BYTES:
        raise ValueError(f"provenance exceeds the {MAX_RUN_PROVENANCE_BYTES}-byte limit")
    return clean


class BrokerServer:
    def __init__(
        self,
        *,
        data_dir: Path,
        host: str,
        port: int,
        extension_id: str,
        pairing_secret: str,
        provider_config: Path | None = None,
        allowed_origins: list[str] | None = None,
        secret_store: SecretStore | None = None,
        skill_target_roots: list[Path] | None = None,
        pairing_ttl_seconds: int = 900,
        auto_import: bool | None = None,
        import_home: Path | None = None,
        discover_local_harnesses: bool = True,
        harness_home: Path | None = None,
        harness_executables: dict[str, str] | None = None,
    ) -> None:
        if not is_loopback_bind(host):
            raise ValueError("non-loopback broker binding requires a TLS control plane that is not implemented")
        self.data_dir = data_dir
        self.emit_lock = asyncio.Lock()
        self.worktree_lock = asyncio.Lock()
        self.run_thread_locks: dict[str, asyncio.Lock] = {}
        self.host = host
        self.port = port
        self.extension_id = extension_id
        self.pairing_secret = pairing_secret
        ensure_private_dir(self.data_dir)
        self._lock_fd = self._acquire_data_lock()
        self.redactor = Redactor()
        self.redactor.add_secret(pairing_secret)
        quota_raw = os.environ.get("OPENBROWSER_BROKER_MAX_JOURNAL_BYTES", str(1024**3))
        try:
            self.journal_quota_bytes = int(quota_raw)
        except ValueError as error:
            raise ValueError("OPENBROWSER_BROKER_MAX_JOURNAL_BYTES must be an integer") from error
        if self.journal_quota_bytes < 0:
            raise ValueError("OPENBROWSER_BROKER_MAX_JOURNAL_BYTES must be non-negative")
        self.events = EventStore(data_dir / "events.jsonl", max_bytes=self.journal_quota_bytes)
        self.tab_audits = TabActionAuditLedger(self.events)
        self.tab_audit_lock = asyncio.Lock()
        self.host_identity = HostIdentity(data_dir / "host.json")
        self.sessions = SessionStore(data_dir / "sessions.json")
        self.secret_store = secret_store or default_secret_store(data_dir)
        env_import_home = os.environ.get("OPENBROWSER_BROKER_IMPORT_HOME")
        resolved_import_home = import_home or (Path(env_import_home) if env_import_home else Path.home())
        resolved_harness_home = harness_home or resolved_import_home
        explicit_home = harness_home is not None or import_home is not None or env_import_home is not None
        self.shell_env_loader = ShellEnvLoader(home=resolved_harness_home if explicit_home else None)
        self.shell_env = self.shell_env_loader.load()
        self.shell_env.register_secrets(self.redactor)
        self.registry = HarnessRegistry(
            provider_config,
            home=resolved_harness_home,
            discover_local=discover_local_harnesses,
            executables=harness_executables,
            shell_env=self.shell_env,
        )
        self._preload_secret_redactor()
        self.outbox = OutboxStore(self.events, emit=self.emit_event)
        self.oauth = OAuthManager(self.secret_store, self.redactor)
        self.api_keys = ApiKeyManager(self.secret_store, self.redactor, shell_env=self.shell_env)
        self.terminals = TerminalManager(
            self.emit_event,
            self.redactor,
            state_path=data_dir / "terminals.json",
            notify=self._notify_terminal_event,
            shell_env=self.shell_env,
        )
        for record in self.terminals.reconcile():
            self.events.append("terminal.reconciled", self.redactor.value({"terminal": record}))
        self._cancel_unresolved_approvals()
        self.thread_store = ThreadStore(self.events, self.emit_event, redactor=self.redactor)
        self.runs = AgentRunManager(
            state_path=data_dir / "runs.json",
            emit=self.emit_event,
            thread_store=self.thread_store,
            registry=self.registry,
            terminals=self.terminals,
            redactor=self.redactor,
        )
        if auto_import is None:
            auto_import = os.environ.get("OPENBROWSER_BROKER_AUTO_IMPORT", "1").strip().lower() not in (
                "0",
                "false",
                "no",
            )
        self.imports = HarnessImportManager(
            data_dir=data_dir / "imports",
            home=resolved_import_home,
            thread_store=self.thread_store,
            events=self.events,
            redactor=self.redactor,
            emit=self.emit_event,
            auto_import=auto_import,
            auto_import_ready=lambda: bool(self.clients),
        )
        repo_root = Path(__file__).resolve().parents[3]
        self.projects = ProjectRegistry(Path.cwd(), data_dir / "projects.json")
        self.skills = SkillInstaller(
            repo_root / "plugin" / "skills",
            repo_root / "plugin" / ".claude-plugin" / "plugin.json",
            data_dir / "receipts",
            target_roots=skill_target_roots,
        )
        self.automations = AutomationStore(
            data_dir / "automations.json", self.emit_event, self.thread_store, self.terminals
        )
        self.connectors = ConnectorStore(data_dir / "connectors.json", self.secret_store, self.redactor)
        self.clients: dict[str, Any] = {}
        self.replaying: dict[str, dict[str, Any]] = {}
        self.replay_buffer_limit = 64 * 1024 * 1024
        self.client_owners: dict[str, str] = {}
        self.selections: dict[str, dict[str, Any]] = {}
        self.browser_waiters: dict[str, asyncio.Future] = {}
        self.rpc_tasks: set[asyncio.Task] = set()
        self.started_at_ms = now_ms()
        self.pairing_ttl_ms = min(max(30, int(pairing_ttl_seconds)), 900) * 1000
        self.pairing_state_path = data_dir / "pairing.json"
        self.pairing_generation = 0
        self.pairing_expires_at_ms = self.started_at_ms + self.pairing_ttl_ms
        self.pairing_request_id: str | None = None
        _, pairing_state = read_versioned(self.pairing_state_path)
        if isinstance(pairing_state, dict):
            expires = pairing_state.get("expires_at_ms")
            generation = pairing_state.get("generation")
            request_id = pairing_state.get("request_id")
            secret = pairing_state.get("secret")
            if isinstance(expires, int):
                self.pairing_expires_at_ms = expires
            if isinstance(generation, int):
                self.pairing_generation = generation
            if isinstance(request_id, str):
                self.pairing_request_id = request_id
            if isinstance(secret, str) and secret:
                self.pairing_secret = secret
                self.redactor.add_secret(secret)
        else:
            self._persist_pairing_state()
        self._refresh_pairing_renewal()
        self.auth_failures: dict[str, list[int]] = {}
        release_memory_pressure()
        self.allowed_origins = set(allowed_origins or [f"chrome-extension://{extension_id}"])
        self.allowed_hosts = {f"{host}:{port}", f"localhost:{port}"}
        self.shutdown_event = asyncio.Event()
        self.server = None

    def _cancel_unresolved_approvals(self) -> None:
        """Cancel approval intents whose in-memory request died with the broker."""
        requested: dict[str, dict[str, Any]] = {}
        resolved: set[str] = set()
        for event in self.events.iter_events({"approval.requested", "approval.cancelled", "terminal.started"}):
            kind = event.get("event")
            payload = event.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            request_id = payload.get("request_id")
            if not isinstance(request_id, str):
                continue
            if kind == "approval.requested":
                requested[request_id] = payload
            elif kind in ("approval.cancelled", "terminal.started"):
                resolved.add(request_id)
        for entry in self.outbox.entries.values():
            if entry.get("effect_type") == "terminal.start" and entry.get("status") == "succeeded":
                payload = entry.get("payload") or {}
                request_id = payload.get("request_id")
                if isinstance(request_id, str):
                    resolved.add(request_id)
        for record in self.terminals.records.values():
            request_id = record.get("request_id")
            if isinstance(request_id, str):
                resolved.add(request_id)
        for request_id, payload in requested.items():
            if request_id in resolved:
                continue
            self.events.append(
                "approval.cancelled",
                {
                    "request_id": request_id,
                    "command_hash": payload.get("command_hash"),
                    "reason": "broker_restarted",
                    "cancelled_at_ms": now_ms(),
                },
            )

    def _worktree_active(self, raw_path: str) -> bool:
        target = Path(raw_path).expanduser().resolve()
        for terminal in self.terminals.terminals.values():
            if terminal.status not in ("running", "stopping"):
                continue
            try:
                cwd = Path(terminal.request.cwd).resolve()
            except OSError:
                continue
            if cwd == target or target in cwd.parents:
                return True
        return False

    def _preload_secret_redactor(self) -> None:
        accounts = []
        for provider in self.registry.capabilities().get("providers", {}):
            accounts.extend((f"api-key:{provider}", f"oauth:{provider}:tokens"))
        accounts.extend(f"connector:{connector['id']}:credential" for connector in CONNECTORS)
        for account in accounts:
            value = self.secret_store.get(account)
            if not isinstance(value, str) or not value:
                continue
            self.redactor.add_secret(value)
            try:
                parsed = json.loads(value)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                self.redactor.add_secret(parsed.get("access_token"))
                self.redactor.add_secret(parsed.get("refresh_token"))

    def _acquire_data_lock(self) -> int:
        path = self.data_dir / "broker.lock"
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(descriptor)
            raise RuntimeError(f"another broker is already using {self.data_dir}") from error
        return descriptor

    def close(self) -> None:
        descriptor = getattr(self, "_lock_fd", None)
        if descriptor is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(descriptor)
            self._lock_fd = None

    def _persist_pairing_state(self) -> None:
        write_versioned(
            self.pairing_state_path,
            {
                "expires_at_ms": self.pairing_expires_at_ms,
                "generation": self.pairing_generation,
                "request_id": self.pairing_request_id,
                "secret": self.pairing_secret,
            },
        )

    def _refresh_pairing_renewal(self) -> None:
        path = self.data_dir / PAIRING_RENEWAL_FILENAME
        if not path.exists() or path.is_symlink():
            return
        try:
            raw = json.loads(path.read_text())
            if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
                return
            data = raw.get("data")
            if not isinstance(data, dict):
                return
            request_id = data.get("request_id")
            code = data.get("pairing_code")
            created = int(data.get("created_at_ms", 0))
            expires = int(data.get("expires_at_ms", 0))
            if not isinstance(request_id, str) or not request_id or request_id == self.pairing_request_id:
                return
            if not isinstance(code, str) or len(code) < 20:
                return
            if created > now_ms() or expires <= now_ms() or expires <= created:
                return
            if expires - created > MAX_PAIRING_TTL_MS:
                return
        except (OSError, ValueError, TypeError):
            return
        self.pairing_request_id = request_id
        self.pairing_secret = code
        self.pairing_expires_at_ms = expires
        self.pairing_generation += 1
        self.redactor.add_secret(code)
        self._persist_pairing_state()

    def _pairing_expired(self) -> bool:
        expires = self.pairing_expires_at_ms
        if expires is None:
            expires = self.started_at_ms + self.pairing_ttl_ms
        return now_ms() > expires

    def _notify_terminal_event(self, event: dict[str, Any]) -> None:
        runs = getattr(self, "runs", None)
        if runs is not None:
            runs.notify(event)

    async def emit_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        redacted = self.redactor.value(payload)
        event: dict[str, Any] | None = None
        failure: Exception | None = None
        try:
            async with self.emit_lock:
                event = self.events.append(event_type, redacted)
                await self.broadcast(event)
        except Exception as error:
            failure = error
            event = {
                "v": PROTOCOL_VERSION,
                "schema": SCHEMA_VERSION,
                "type": "event",
                "event": event_type,
                "seq": None,
                "ts": now_ms(),
                "payload": redacted,
            }
        finally:
            runs = getattr(self, "runs", None)
            if runs is not None and event is not None:
                runs.notify(event)
        if failure is not None:
            raise failure
        if event is None:
            raise RuntimeError("event was not created")
        return event

    async def broadcast(self, event: dict[str, Any]) -> None:
        encoded = canonical(event)
        for client_id, websocket in list(self.clients.items()):
            replay = self.replaying.get(client_id)
            if replay is not None:
                replay["buffer"].append(event)
                replay["bytes"] = int(replay.get("bytes", 0)) + len(encoded)
                if replay["bytes"] > self.replay_buffer_limit:
                    self.replaying.pop(client_id, None)
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(websocket.close(code=1013, reason="replay buffer overflow"), timeout=1)
                continue
            with contextlib.suppress(Exception):
                await asyncio.wait_for(websocket.send(encoded), timeout=1)

    async def maybe_finish_replay(self, client_id: str, next_since: int) -> None:
        replay = self.replaying.get(client_id)
        if replay is None:
            return
        replay["last_sent"] = max(int(replay.get("last_sent", 0)), int(next_since))
        if replay["last_sent"] < replay["high_water"]:
            return
        async with self.emit_lock:
            replay = self.replaying.get(client_id)
            if replay is None:
                return
            encoded = [
                canonical(event) for event in replay["buffer"] if int(event.get("seq", 0)) > replay["high_water"]
            ]
            for item in encoded:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(replay["websocket"].send(item), timeout=1)
            self.replaying.pop(client_id, None)

    async def process_request(self, connection, request):
        origin = request.headers.get("Origin")
        host = request.headers.get("Host")
        if origin not in self.allowed_origins or host not in self.allowed_hosts:
            return connection.respond(403, "Forbidden\n")
        return None

    async def send(self, websocket, message: dict[str, Any]) -> None:
        await websocket.send(canonical(self.redactor.value(message)))

    def connection_origin(self, websocket) -> str:
        request = getattr(websocket, "request", None)
        headers = getattr(request, "headers", None)
        origin = headers.get("Origin") if headers is not None else None
        if not isinstance(origin, str):
            legacy_headers = getattr(websocket, "request_headers", None)
            origin = legacy_headers.get("Origin") if legacy_headers is not None else None
        if not isinstance(origin, str) or origin.rstrip("/") not in {
            allowed.rstrip("/") for allowed in self.allowed_origins
        }:
            raise PermissionError("authenticated extension origin is required")
        return origin.rstrip("/")

    async def handle_browser_response(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        future = self.browser_waiters.pop(request_id, None) if isinstance(request_id, str) else None
        if future is not None and not future.done():
            future.set_result(message)

    async def request_browser(
        self, websocket, method: str, params: dict[str, Any], timeout_seconds: float = 10
    ) -> dict[str, Any]:
        request_id = new_id()
        future = asyncio.get_running_loop().create_future()
        self.browser_waiters[request_id] = future
        await self.send(
            websocket,
            {"v": PROTOCOL_VERSION, "type": "browser.request", "id": request_id, "method": method, "params": params},
        )
        try:
            message = await asyncio.wait_for(future, timeout_seconds)
        finally:
            self.browser_waiters.pop(request_id, None)
        if message.get("error"):
            raise PermissionError(str(message["error"]))
        return message.get("payload", {})

    @staticmethod
    def _event_page(pending: list[dict[str, Any]], since: int, limit: int) -> tuple[list[dict[str, Any]], int, bool]:
        """Bound replay by encoded bytes as well as count so a page fits one frame."""
        batch: list[dict[str, Any]] = []
        encoded_bytes = 0
        for event in pending[:limit]:
            size = len(canonical(event).encode("utf-8"))
            if batch and encoded_bytes + size > EVENT_PAGE_BYTES:
                break
            if not batch and size > EVENT_PAGE_BYTES:
                raise ValueError("event exceeds the replay page budget")
            batch.append(event)
            encoded_bytes += size
        next_since = int(batch[-1]["seq"]) if batch else since
        return batch, next_since, len(batch) < len(pending)

    def host_payload(self) -> dict[str, Any]:
        return {
            "id": self.host_identity.host_id,
            "name": socket.gethostname(),
            "platform": os.uname().sysname,
            "release": os.uname().release,
            "pid": os.getpid(),
            "default_cwd": str(Path.cwd()),
            "broker_rss_bytes": int(psutil.Process(os.getpid()).memory_info().rss),
        }

    def capabilities(self) -> dict[str, Any]:
        payload = self.registry.capabilities()
        payload["host"] = self.host_payload()
        payload["environment"] = self.shell_env.sanitized_summary()
        payload["protocol"] = PROTOCOL_VERSION
        return payload

    def refresh_shell_env(self) -> dict[str, Any]:
        self.shell_env = self.shell_env_loader.load()
        self.shell_env.register_secrets(self.redactor)
        self.registry.set_shell_env(self.shell_env)
        self.api_keys.set_shell_env(self.shell_env)
        self.terminals.set_shell_env(self.shell_env)
        return self.shell_env.sanitized_payload()

    async def run_effect(
        self,
        effect_type: str,
        idempotency_key: str,
        payload: dict[str, Any],
        operation,
        *,
        stored_result=None,
    ) -> Any:
        entry = await self.outbox.acreate(effect_type, payload, idempotency_key)
        if entry["status"] == "succeeded":
            return entry.get("result")
        if entry["status"] == "running":
            raise RetryableEffectError("effect is already running")
        await self.outbox.astart(idempotency_key)
        try:
            result = self.redactor.value(await operation())
        except Exception as error:
            await self.outbox.afail(idempotency_key, str(error))
            raise
        await self.outbox.asucceed(idempotency_key, stored_result(result) if stored_result else result)
        return result

    def resolve_run_cwd(self, payload: dict[str, Any], thread: dict[str, Any]) -> str:
        explicit_cwd = payload.get("cwd")
        if explicit_cwd is not None:
            if not isinstance(explicit_cwd, str) or not explicit_cwd.strip():
                raise ValueError("cwd must be a non-empty string")
            cwd_path = Path(explicit_cwd).expanduser().resolve()
            if not cwd_path.is_dir():
                raise ValueError("cwd must be an existing directory")
            return str(cwd_path)
        cwd = str(Path(self.host_payload()["default_cwd"]).resolve())
        for candidate in (thread.get("worktree"), thread.get("project")):
            if not isinstance(candidate, str) or not candidate:
                continue
            candidate_path = Path(candidate).expanduser()
            if candidate_path.is_dir():
                return str(candidate_path.resolve())
        return cwd

    def resolve_run_selection(
        self, payload: dict[str, Any], client_id: str, thread: dict[str, Any] | None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        capabilities = self.registry.capabilities()
        candidate: dict[str, Any] | None = None
        requested_harness_value = payload.get("harness_id")
        if requested_harness_value is not None and (
            not isinstance(requested_harness_value, str) or not requested_harness_value.strip()
        ):
            raise ValueError("harness_id must be a non-empty string")
        if isinstance(requested_harness_value, str) and requested_harness_value.strip():
            requested_harness = requested_harness_value
            harness = next(
                (item for item in capabilities["harnesses"] if item["id"] == requested_harness),
                None,
            )
            if harness is None:
                raise ValueError("unknown harness")
            profiles = harness.get("profiles") or []
            requested_profile = payload.get("profile_id")
            profile = None
            if isinstance(requested_profile, str) and requested_profile.strip():
                profile = next((item for item in profiles if item["id"] == requested_profile), None)
                if profile is None and profiles:
                    raise ValueError(f"profile '{requested_profile}' is not in the harness capability descriptor")
            elif profiles:
                profile = next((item for item in profiles if item.get("is_default")), profiles[0])
            active_models = profile["models"] if profile and profile.get("models") else harness["models"]
            requested_model = payload.get("model_id")
            profile_default_model = (
                next((item for item in active_models if item["id"] == profile.get("default_model")), None)
                if profile
                else None
            )
            model = (
                next((item for item in active_models if item["id"] == requested_model), None)
                or profile_default_model
                or active_models[0]
            )
            requested_effort = payload.get("effort_id")
            profile_default_effort = (
                next((item for item in model["efforts"] if item["id"] == profile.get("default_effort")), None)
                if profile
                else None
            )
            effort = (
                next((item for item in model["efforts"] if item["id"] == requested_effort), None)
                or profile_default_effort
                or model["efforts"][0]
            )
            mode = (
                next(
                    (item for item in harness["permission_modes"] if item["id"] == payload.get("permission_mode")),
                    None,
                )
                or harness["permission_modes"][0]
            )
            candidate = {
                "harness_id": harness["id"],
                "profile_id": profile["id"] if profile else None,
                "model_id": model["id"],
                "effort_id": effort["id"],
                "permission_mode": mode["id"],
            }
        if candidate is None and thread is not None:
            try:
                thread_profile = thread.get("profile_id") or None
                self.registry.resolve(
                    str(thread.get("harness_id") or ""),
                    str(thread.get("model_id") or ""),
                    str(thread.get("effort_id") or ""),
                    str(thread.get("permission_mode") or ""),
                    profile_id=thread_profile,
                )
                candidate = {
                    "harness_id": thread.get("harness_id"),
                    "profile_id": thread_profile,
                    "model_id": thread.get("model_id"),
                    "effort_id": thread.get("effort_id"),
                    "permission_mode": thread.get("permission_mode"),
                }
            except ValueError:
                candidate = None
        if candidate is None:
            saved_selection = self.selections.get(client_id)
            if saved_selection is not None:
                try:
                    self.registry.resolve(
                        str(saved_selection.get("harness_id")),
                        str(saved_selection.get("model_id")),
                        str(saved_selection.get("effort_id")),
                        str(saved_selection.get("permission_mode")),
                        profile_id=saved_selection.get("profile_id"),
                    )
                    candidate = saved_selection
                except ValueError:
                    candidate = None
        if candidate is None:
            harness = next(
                (item for item in capabilities["harnesses"] if item.get("supports", {}).get("agent_run")),
                capabilities["harnesses"][0],
            )
            profiles = harness.get("profiles") or []
            profile = next((item for item in profiles if item.get("is_default")), profiles[0]) if profiles else None
            active_models = profile["models"] if profile and profile.get("models") else harness["models"]
            model = (
                next((item for item in active_models if item["id"] == profile.get("default_model")), None)
                if profile
                else None
            ) or active_models[0]
            effort = (
                next((item for item in model["efforts"] if item["id"] == profile.get("default_effort")), None)
                if profile
                else None
            ) or model["efforts"][0]
            mode = harness["permission_modes"][0]
            candidate = {
                "harness_id": harness["id"],
                "profile_id": profile["id"] if profile else None,
                "model_id": model["id"],
                "effort_id": effort["id"],
                "permission_mode": mode["id"],
            }
        resolved = self.registry.resolve(
            str(candidate.get("harness_id")),
            str(candidate.get("model_id")),
            str(candidate.get("effort_id")),
            str(candidate.get("permission_mode")),
            profile_id=candidate.get("profile_id"),
        )
        selection = {
            "harness_id": resolved["harness"]["id"],
            "profile_id": resolved["profile"]["id"] if resolved.get("profile") else None,
            "model_id": resolved["model"]["id"],
            "effort_id": resolved["effort"]["id"],
            "permission_mode": resolved["permission_mode"]["id"],
            "provider_id": resolved["model"]["provider"],
        }
        return selection, resolved

    def _run_thread_lock(self, thread_id: str) -> asyncio.Lock:
        lock = self.run_thread_locks.get(thread_id)
        if lock is None:
            lock = asyncio.Lock()
            self.run_thread_locks[thread_id] = lock
        return lock

    async def start_run(self, payload: dict[str, Any], client_id: str) -> dict[str, Any]:
        thread_id = payload.get("thread_id")
        if not isinstance(thread_id, str) or not thread_id:
            raise ValueError("thread_id is required")
        async with self._run_thread_lock(thread_id):
            thread = self.thread_store.threads.get(thread_id)
            if thread is None:
                raise ValueError("unknown thread")
            if self.runs.has_active_for_thread(thread_id):
                raise ValueError("thread already has an active run")
            prompt = payload.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt is required")
            for field in ("harness_id", "profile_id", "model_id", "effort_id", "permission_mode", "provider_id"):
                value = payload.get(field)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{field} must be a string")
            selection, resolved = self.resolve_run_selection(payload, client_id, thread)
            if not resolved["harness"].get("supports", {}).get("agent_run"):
                raise ValueError("selected harness does not support agent runs")
            provenance = _validated_run_provenance(payload.get("provenance"))
            kind = provenance.get("kind")
            cwd = self.resolve_run_cwd(payload, thread)
            built = self.registry.build_run_argv(
                selection["harness_id"],
                selection["model_id"],
                selection["effort_id"],
                selection["permission_mode"],
                prompt,
                profile_id=selection.get("profile_id"),
            )
            env_keys = [key for key in SAFE_RUN_ENV_KEYS if self.shell_env.get(key) or os.environ.get(key)]
            raw_timeout = payload.get("timeout_seconds", 900)
            if (
                isinstance(raw_timeout, bool)
                or not isinstance(raw_timeout, (int, float))
                or not math.isfinite(float(raw_timeout))
            ):
                raise ValueError("timeout_seconds must be a finite number")
            timeout_seconds = min(max(float(raw_timeout), 0.1), 3600.0)
            run = await self.runs.prepare(
                {
                    **selection,
                    "thread_id": thread_id,
                    "cwd": cwd,
                    "prompt": prompt,
                    "provenance": provenance,
                    "display_argv": built["display_argv"],
                    "timeout_seconds": timeout_seconds,
                }
            )
            self.selections[client_id] = selection
            try:
                await self.thread_store.append_message(
                    thread_id,
                    {
                        "role": "user",
                        "kind": "chat",
                        "content": prompt,
                        "metadata": {
                            "run_id": run["run_id"],
                            "harness_id": selection["harness_id"],
                            "model_id": selection["model_id"],
                            "effort_id": selection["effort_id"],
                            "permission_mode": selection["permission_mode"],
                            "provenance": provenance,
                        },
                    },
                )
                await self.thread_store.update(
                    thread_id,
                    {
                        "status": "working",
                        "harness_id": selection["harness_id"],
                        "profile_id": selection.get("profile_id") or "",
                        "model_id": selection["model_id"],
                        "effort_id": selection["effort_id"],
                        "permission_mode": selection["permission_mode"],
                    },
                )
                run_extra_env = dict(self.shell_env.user_config_env())
                profile_env_key = (resolved.get("profile") or {}).get("env_key")
                if isinstance(profile_env_key, str) and profile_env_key and profile_env_key not in run_extra_env:
                    env_val = self.shell_env.get(profile_env_key) or os.environ.get(profile_env_key)
                    if env_val:
                        run_extra_env[profile_env_key] = env_val
                terminal = await self.terminals.start_authorized(
                    {
                        "argv": built["argv"],
                        "display_argv": built["display_argv"],
                        "cwd": cwd,
                        "env_keys": env_keys,
                        "permission_mode": selection["permission_mode"],
                        "provenance": {
                            "kind": "agent-run",
                            "run_id": run["run_id"],
                            "harness_id": selection["harness_id"],
                            "requested_by": str(kind),
                        },
                        "timeout_seconds": timeout_seconds,
                        "thread_id": thread_id,
                    },
                    reason="agent_run",
                    extra_env=run_extra_env,
                )
            except Exception as error:
                await self.runs.fail_before_start(run["run_id"], str(error))
                raise
            return await self.runs.attach_terminal(run["run_id"], terminal, built["display_argv"])

    async def handle_rpc(self, websocket, client_id: str, message: dict[str, Any]) -> dict[str, Any]:
        message_type = str(message.get("type"))
        if "payload" in message:
            payload = message["payload"]
            if not isinstance(payload, dict):
                raise ValueError("payload must be an object")
        else:
            payload = {}
        if message_type == "ping":
            return {"pong": True, "ts": now_ms()}
        if message_type == "capabilities.get":
            return self.capabilities()
        if message_type == "env.get":
            return self.shell_env.sanitized_payload()
        if message_type == "env.refresh":
            result = self.refresh_shell_env()
            await self.emit_event("env.refreshed", self.shell_env.sanitized_summary())
            return result
        if message_type == "selection.resolve":
            raw_profile = payload.get("profile_id")
            return self.registry.resolve(
                str(payload.get("harness_id")),
                str(payload.get("model_id")),
                str(payload.get("effort_id")),
                str(payload.get("permission_mode")),
                profile_id=str(raw_profile) if isinstance(raw_profile, str) and raw_profile.strip() else None,
            )
        if message_type == "selection.set":
            raw_profile = payload.get("profile_id")
            resolved = self.registry.resolve(
                str(payload.get("harness_id")),
                str(payload.get("model_id")),
                str(payload.get("effort_id")),
                str(payload.get("permission_mode")),
                profile_id=str(raw_profile) if isinstance(raw_profile, str) and raw_profile.strip() else None,
            )
            selection = {
                "harness_id": resolved["harness"]["id"],
                "profile_id": resolved["profile"]["id"] if resolved.get("profile") else None,
                "model_id": resolved["model"]["id"],
                "effort_id": resolved["effort"]["id"],
                "permission_mode": resolved["permission_mode"]["id"],
                "provider_id": resolved["model"]["provider"],
            }
            await self.emit_event("selection.changed", {"client_id": client_id, **selection})
            self.selections[client_id] = selection
            return {"selection": selection, "profile": resolved.get("profile")}
        if message_type == "auth.status":
            provider = str(payload.get("provider"))
            return {"oauth": self.oauth.status(provider), "api_key": self.api_keys.status(provider)}
        if message_type == "auth.api_key.validate":
            provider = str(payload.get("provider"))
            descriptor = self.registry.capabilities()["providers"].get(provider)
            if descriptor is None:
                raise ValueError("unknown provider")
            await self.emit_event("auth.api_key.validation_requested", {"provider": provider})
            result = await self.api_keys.validate_and_store(provider, str(payload.get("api_key", "")), descriptor)
            await self.emit_event(
                "auth.api_key.validated",
                {"provider": provider, "valid": result.get("valid"), "stored": result.get("stored", False)},
            )
            return result
        if message_type == "auth.api_key.clear":
            provider = str(payload.get("provider"))
            await self.emit_event("auth.api_key.clear_requested", {"provider": provider})
            return self.api_keys.clear(provider)
        if message_type == "auth.oauth.start":
            provider = str(payload.get("provider"))
            descriptor = self.registry.capabilities()["providers"].get(provider)
            if descriptor is None:
                raise ValueError("unknown provider")
            return self.oauth.start(provider, descriptor)
        if message_type == "auth.oauth.complete":
            provider = str(payload.get("provider"))
            descriptor = self.registry.capabilities()["providers"].get(provider)
            if descriptor is None:
                raise ValueError("unknown provider")
            await self.emit_event("auth.oauth.complete_requested", {"provider": provider})
            return await self.oauth.complete(provider, str(payload.get("callback_url", "")), descriptor)
        if message_type == "auth.oauth.refresh":
            provider = str(payload.get("provider"))
            descriptor = self.registry.capabilities()["providers"].get(provider)
            if descriptor is None:
                raise ValueError("unknown provider")
            await self.emit_event("auth.oauth.refresh_requested", {"provider": provider})
            return await self.oauth.refresh(provider, descriptor)
        if message_type == "auth.oauth.revoke":
            provider = str(payload.get("provider"))
            descriptor = self.registry.capabilities()["providers"].get(provider)
            if descriptor is None:
                raise ValueError("unknown provider")
            await self.emit_event("auth.oauth.revoke_requested", {"provider": provider})
            return await self.oauth.revoke(provider, descriptor)
        if message_type == "terminal.request":
            selection = self.selections.get(client_id)
            if selection is None:
                selection_payload = {
                    "harness_id": payload.get("harness_id"),
                    "model_id": payload.get("model_id"),
                    "effort_id": payload.get("effort_id"),
                    "permission_mode": payload.get("permission_mode", "supervised"),
                }
                resolved = self.registry.resolve(
                    str(selection_payload["harness_id"]),
                    str(selection_payload["model_id"]),
                    str(selection_payload["effort_id"]),
                    str(selection_payload["permission_mode"]),
                )
                selection = {
                    "harness_id": resolved["harness"]["id"],
                    "model_id": resolved["model"]["id"],
                    "effort_id": resolved["effort"]["id"],
                    "permission_mode": resolved["permission_mode"]["id"],
                    "provider_id": resolved["model"]["provider"],
                }
                self.selections[client_id] = selection
            if not self.registry.resolve(
                selection["harness_id"], selection["model_id"], selection["effort_id"], selection["permission_mode"]
            )["harness"]["supports"]["terminal"]:
                raise PermissionError("selected harness does not support terminal")
            request = self.terminals.request(
                {
                    "argv": payload.get("argv"),
                    "cwd": payload.get("cwd") or self.host_payload()["default_cwd"],
                    "env_keys": payload.get("env_keys", []),
                    "permission_mode": selection["permission_mode"],
                    "provenance": payload.get("provenance", {"kind": "user"}),
                    "timeout_seconds": payload.get("timeout_seconds", 60),
                    "thread_id": payload.get("thread_id"),
                }
            )
            try:
                await self.emit_event(
                    "approval.requested",
                    {
                        "request_id": request.request_id,
                        "command_hash": request.command_hash,
                        "argv": request.argv,
                        "cwd": request.cwd,
                        "env_keys": request.env_keys,
                        "permission_mode": request.permission_mode,
                        "provenance": request.provenance,
                    },
                )
            except Exception:
                self.terminals.discard_request(request.request_id)
                raise
            return request.payload()
        if message_type == "approval.decide":
            request = await self.terminals.decide(
                str(payload.get("request_id")), str(payload.get("command_hash")), str(payload.get("decision"))
            )
            return {
                "request_id": request.request_id,
                "decision": request.decision,
                "decided_at_ms": request.decided_at_ms,
            }
        if message_type == "terminal.start":
            request_id = str(payload.get("request_id"))

            async def start_terminal():
                async with self.worktree_lock:
                    terminal = await self.terminals.start(request_id)
                    return {
                        "terminal_id": terminal.terminal_id,
                        "pid": terminal.process.pid,
                        "pgid": terminal.pgid,
                        "started_at_ms": terminal.started_at_ms,
                    }

            return await self.run_effect(
                "terminal.start", f"terminal.start:{request_id}", {"request_id": request_id}, start_terminal
            )
        if message_type == "terminal.stop":
            # Control lane: the manager kills and persists the result before
            # any audit write. A full journal must never prevent stop.
            return await self.terminals.stop(str(payload.get("terminal_id")))
        if message_type == "browser.tab.record":
            origin = self.connection_origin(websocket)
            async with self.tab_audit_lock:
                row, duplicate = self.tab_audits.prepare(payload, connection_origin=origin)
                if duplicate:
                    return {"row": row, "duplicate": True}
                event = await self.emit_event(tab_action_event_type(str(row["outcome"])), row)
                event_payload = event.get("payload")
                persisted: dict[str, Any] = event_payload if isinstance(event_payload, dict) else row
                self.tab_audits.remember(persisted)
                return {"row": persisted, "duplicate": False}
        if message_type == "browser.tabs.list":
            await self.emit_event(
                "browser.action.requested",
                {"operation_id": message.get("id") or new_id(), "method": "tabs.list"},
            )
            result = await self.request_browser(websocket, "tabs.list", {})
            await self.emit_event(
                "browser.tabs.listed",
                {"count": len(result.get("tabs", [])), "window_count": len(result.get("windows", []))},
            )
            return result
        if message_type in ("browser.tab.focus", "browser.tab.read", "browser.tab.screenshot"):
            method = message_type.removeprefix("browser.tab.")
            audit = {"tab_id": payload.get("tab_id"), "window_id": payload.get("window_id"), "method": method}
            await self.emit_event(
                "browser.action.requested",
                {**audit, "operation_id": message.get("id") or new_id()},
            )
            result = await self.request_browser(websocket, f"tab.{method}", payload)
            if method == "read":
                audit["title"] = result.get("title")
                audit["url"] = result.get("url")
            if method == "screenshot":
                encoded = result.get("base64", "")
                audit["mime"] = result.get("mime")
                try:
                    raw = base64.b64decode(encoded, validate=True) if isinstance(encoded, str) else b""
                except Exception:
                    raw = b""
                audit["sha256"] = hashlib.sha256(raw).hexdigest() if raw else None
                audit["bytes"] = len(raw)
            await self.emit_event("browser.action", audit)
            return result
        if message_type == "events.since":
            since = int(payload.get("since", 0))
            if since < 0 or since > self.events.sequence:
                raise ValueError("since is outside the broker event log")
            limit = min(max(int(payload.get("limit", 500)), 1), 1000)
            replay = self.replaying.get(client_id)
            if replay is not None:
                available = max(0, int(replay["high_water"]) - since)
                if available == 0:
                    batch, next_since, has_more = [], since, False
                else:
                    batch, next_since, has_more = self.events.page_encoded(
                        since, min(limit, available), EVENT_PAGE_BYTES
                    )
                    if next_since >= replay["high_water"]:
                        has_more = False
            else:
                batch, next_since, has_more = self.events.page_encoded(since, limit, EVENT_PAGE_BYTES)
            return {
                "__raw_events__": batch,
                "next_seq": self.events.sequence,
                "next_since": next_since,
                "has_more": has_more,
            }
        if message_type == "receipt.get":
            active_terminals = list(self.terminals.terminals.items())
            terminal_records = list(self.terminals.records.items())
            return {
                "host": self.host_payload(),
                "event_count": len(self.events.events),
                "next_seq": self.events.sequence,
                "event_log_sha256": self.events.sha256(),
                "outbox_sha256": self.outbox.sha256(),
                "schema_version": SCHEMA_VERSION,
                "journal_bytes": self.events.byte_size,
                "journal_quota_bytes": self.journal_quota_bytes,
                "journal_meta_sha256": (
                    hashlib.sha256(self.events.meta_path.read_bytes()).hexdigest()
                    if self.events.meta_path.exists()
                    else None
                ),
                "journal_meta_healthy": self.events.meta_healthy,
                "journal_meta_warning": self.events.meta_warning,
                "terminals": {
                    key: {
                        "status": value.status,
                        "exit_code": value.exit_code,
                        "pid": value.process.pid,
                        "pgid": value.pgid,
                        "process_group_alive": process_group_alive(value.pgid),
                        "leader_alive": process_alive(value.process.pid),
                        "ownership": value.ownership,
                        "escaped_processes_alive": value.escaped_processes_alive,
                        "audit_error": value.audit_error,
                    }
                    for key, value in active_terminals[:100]
                },
                "terminals_has_more": len(active_terminals) > 100,
                "terminal_records": dict(terminal_records[:100]),
                "terminal_records_has_more": len(terminal_records) > 100,
                "selection": self.selections.get(client_id),
                "runs": self.runs.list_summaries(limit=20),
            }
        if message_type == "run.start":
            return await self.start_run(payload, client_id)
        if message_type == "run.stop":
            run_id = payload.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("run_id is required")
            run = self.runs.get(run_id)
            thread_id = str(run.get("thread_id") or "")
            async with self._run_thread_lock(thread_id):
                return await self.runs.stop(run_id)
        if message_type == "run.get":
            run_id = payload.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("run_id is required")
            return {"run": self.runs.get(run_id)}
        if message_type == "run.list":
            thread_id = payload.get("thread_id")
            if thread_id is not None and not isinstance(thread_id, str):
                raise ValueError("thread_id must be a string")
            limit = payload.get("limit", 200)
            offset = payload.get("offset", 0)
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ValueError("limit must be an integer")
            if isinstance(offset, bool) or not isinstance(offset, int):
                raise ValueError("offset must be an integer")
            summaries = self.runs.list_summaries(thread_id=thread_id if thread_id else None, limit=500)
            page, next_offset, has_more = paginate_items(summaries, limit, max(offset, 0))
            return {"runs": page, "next_offset": next_offset, "has_more": has_more}
        if message_type == "thread.create":
            return await self.thread_store.create(payload)
        if message_type == "thread.list":
            threads = self.thread_store.list()
            limit = min(max(int(payload.get("limit", 200)), 1), 500)
            offset = max(int(payload.get("offset", 0)), 0)
            page = threads[offset : offset + limit]
            return {
                "threads": page,
                "next_offset": offset + len(page),
                "has_more": offset + len(page) < len(threads),
            }
        if message_type == "thread.get":
            return self.thread_store.get(
                str(payload.get("thread_id")),
                message_limit=int(payload.get("message_limit", 100)),
                before_ts=int(payload["before_ts"]) if payload.get("before_ts") is not None else None,
                before_index=int(payload["before_index"]) if payload.get("before_index") is not None else None,
            )
        if message_type == "thread.update":
            thread_id = str(payload.get("thread_id"))
            patch = payload.get("patch") or {}
            if not isinstance(patch, dict):
                raise ValueError("patch must be an object")
            selection_fields = {"harness_id", "model_id", "effort_id", "permission_mode"}
            if selection_fields & set(patch):
                thread = self.thread_store.threads.get(thread_id)
                if thread is None:
                    raise ValueError("unknown thread")
                merged = {**thread, **patch}
                resolved = self.registry.resolve(
                    str(merged.get("harness_id") or ""),
                    str(merged.get("model_id") or ""),
                    str(merged.get("effort_id") or ""),
                    str(merged.get("permission_mode") or ""),
                )
                patch = {
                    **patch,
                    "harness_id": resolved["harness"]["id"],
                    "model_id": resolved["model"]["id"],
                    "effort_id": resolved["effort"]["id"],
                    "permission_mode": resolved["permission_mode"]["id"],
                }
            return await self.thread_store.update(thread_id, patch)
        if message_type == "thread.message":
            return await self.thread_store.append_message(str(payload.get("thread_id")), payload)
        if message_type == "thread.search":
            results = self.thread_store.search(str(payload.get("query") or ""))
            page, next_offset, has_more = paginate_items(
                results, int(payload.get("limit", 100)), int(payload.get("offset", 0))
            )
            return {"threads": page, "next_offset": next_offset, "has_more": has_more}
        if message_type == "project.list":
            page, next_offset, has_more = paginate_items(
                self.projects.list(), int(payload.get("limit", 100)), int(payload.get("offset", 0))
            )
            return {"projects": page, "next_offset": next_offset, "has_more": has_more}
        if message_type == "project.pick_folder":
            return await asyncio.to_thread(
                self.projects.pick_local_folder,
                str(payload.get("initial_dir") or "") or None,
                str(payload.get("prompt") or "") or None,
            )
        if message_type == "project.add_source.preview":
            return await asyncio.to_thread(self.projects.add_source_preview, payload)
        if message_type == "project.add_source.commit":
            rec = await asyncio.to_thread(self.projects.add_source_commit, payload)
            await self.emit_event("project.source.added", rec)
            return {"project": rec}
        if message_type == "project.files":
            return self.projects.files(str(payload.get("root")), str(payload.get("path") or ""))
        if message_type == "project.read":
            return self.projects.read(str(payload.get("root")), str(payload.get("path")))
        if message_type == "project.diff":
            return self.projects.diff(str(payload.get("root")))
        if message_type == "project.pull_request":
            return self.projects.pull_request(str(payload.get("root")))
        if message_type == "worktree.create":
            root = str(payload.get("root"))
            name = str(payload.get("name"))
            branch = payload.get("branch")
            base = str(payload.get("base") or "HEAD")

            async def create_worktree():
                return await asyncio.to_thread(self.projects.create_worktree, root, name, branch, base)

            create_payload = {"root": root, "name": name, "branch": branch, "base": base}
            return await self.run_effect(
                "worktree.create",
                f"worktree.create:{digest(create_payload)}",
                create_payload,
                create_worktree,
            )
        if message_type == "worktree.cleanup":
            root = str(payload.get("root"))
            path = str(payload.get("path"))
            operation_id = payload.get("operation_id")
            if not isinstance(operation_id, str) or not 1 <= len(operation_id) <= 128:
                raise ValueError("worktree.cleanup requires a caller-stable operation_id")

            async def cleanup_worktree():
                async with self.worktree_lock:
                    if self._worktree_active(path):
                        raise PermissionError("worktree has an active terminal")
                    return await asyncio.to_thread(
                        self.projects.cleanup_worktree, root, path, self.data_dir / "archives"
                    )

            cleanup_payload = {"root": root, "path": path, "operation_id": operation_id}
            return await self.run_effect(
                "worktree.cleanup",
                f"worktree.cleanup:{digest(cleanup_payload)}",
                cleanup_payload,
                cleanup_worktree,
            )
        if message_type == "approval.list":
            requests = []
            for request in self.terminals.requests.values():
                if request.consumed:
                    continue
                item = request.payload()
                item["decision"] = request.decision
                item["decided_at_ms"] = request.decided_at_ms
                requests.append(item)
            page, next_offset, has_more = paginate_items(
                requests, int(payload.get("limit", 100)), int(payload.get("offset", 0))
            )
            return {"approvals": page, "next_offset": next_offset, "has_more": has_more}
        if message_type == "terminal.list":
            terminals = [
                {
                    "terminal_id": terminal.terminal_id,
                    "pid": terminal.process.pid,
                    "pgid": terminal.pgid,
                    "status": terminal.status,
                    "exit_code": terminal.exit_code,
                    "argv": terminal.request.display_argv or terminal.request.argv,
                    "cwd": terminal.request.cwd,
                    "thread_id": terminal.request.thread_id,
                    "started_at_ms": terminal.started_at_ms,
                }
                for terminal in self.terminals.terminals.values()
            ]
            records = list(self.terminals.records.values())
            limit = min(max(int(payload.get("limit", 200)), 1), 500)
            offset = max(int(payload.get("offset", 0)), 0)
            return {
                "terminals": terminals[offset : offset + limit],
                "reconciled": records[offset : offset + limit],
                "next_offset": offset + limit,
                "has_more": offset + limit < max(len(terminals), len(records)),
            }
        if message_type == "sessions.list":
            sessions = [
                {
                    "client_id": client_id,
                    "owner": session.get("owner"),
                    "created_at_ms": session.get("created_at_ms"),
                    "last_seen_at_ms": session.get("last_seen_at_ms"),
                    "connected": client_id in self.clients,
                }
                for client_id, session in self.sessions.sessions.items()
            ]
            limit = min(max(int(payload.get("limit", 200)), 1), 500)
            offset = max(int(payload.get("offset", 0)), 0)
            return {
                "sessions": sessions[offset : offset + limit],
                "next_offset": offset + limit,
                "has_more": offset + limit < len(sessions),
            }
        if message_type == "sessions.revoke":
            target = str(payload.get("client_id"))
            await self.emit_event("session.revoke_requested", {"client_id": target, "requested_by": client_id})
            self.sessions.revoke(target)
            await self.emit_event("session.revoked", {"client_id": target, "revoked_by": client_id})
            websocket_to_close = self.clients.get(target)
            if websocket_to_close is not None:
                await websocket_to_close.close(code=4403, reason="session revoked")
            return {"client_id": target, "revoked": True}
        if message_type == "skills.inventory":
            inventory = self.skills.inventory()
            skills, skills_next, skills_more = paginate_items(
                inventory["skills"], int(payload.get("limit", 100)), int(payload.get("offset", 0))
            )
            targets, targets_next, targets_more = paginate_items(
                inventory["targets"], int(payload.get("limit", 100)), int(payload.get("offset", 0))
            )
            return {
                **inventory,
                "skills": skills,
                "targets": targets,
                "skills_next_offset": skills_next,
                "skills_has_more": skills_more,
                "targets_next_offset": targets_next,
                "targets_has_more": targets_more,
            }
        if message_type == "skills.install":
            inventory = self.skills.inventory()

            async def install_skills():
                return await asyncio.to_thread(self.skills.install)

            target_roots = [str(root) for root in self.skills.target_roots]
            key = f"skills.install:{digest({'sha256': inventory['sha256'], 'targets': target_roots})}"
            return await self.run_effect(
                "skills.install", key, {"sha256": inventory["sha256"], "targets": target_roots}, install_skills
            )
        if message_type == "automation.list":
            page, next_offset, has_more = paginate_items(
                self.automations.list(), int(payload.get("limit", 100)), int(payload.get("offset", 0))
            )
            return {"automations": page, "next_offset": next_offset, "has_more": has_more}
        if message_type == "automation.create":
            return await self.automations.create(payload)
        if message_type == "automation.update":
            return await self.automations.update(str(payload.get("automation_id")), payload.get("patch") or {})
        if message_type == "automation.delete":
            return await self.automations.delete(str(payload.get("automation_id")))
        if message_type == "connector.list":
            page, next_offset, has_more = paginate_items(
                self.connectors.list(), int(payload.get("limit", 100)), int(payload.get("offset", 0))
            )
            return {"connectors": page, "next_offset": next_offset, "has_more": has_more}
        if message_type == "connector.configure":
            connector_id = str(payload.get("connector_id"))

            async def configure_connector():
                return await self.connectors.configure(payload)

            return await self.run_effect(
                "connector.configure",
                f"connector.configure:{connector_id}:{digest(payload)}",
                {"connector_id": connector_id},
                configure_connector,
            )
        if message_type == "connector.clear":
            connector_id = str(payload.get("connector_id"))
            await self.emit_event("connector.clear_requested", {"connector_id": connector_id})
            return self.connectors.clear(connector_id)
        if message_type == "connector.test_webhook":
            operation_id = payload.get("operation_id")
            if not isinstance(operation_id, str) or not 1 <= len(operation_id) <= 128:
                raise ValueError("connector.test_webhook requires a caller-stable operation_id")

            async def test_webhook():
                return await self.connectors.test_webhook()

            effect_payload = {"connector_id": "webhooks", "operation_id": operation_id}
            return await self.run_effect(
                "connector.test_webhook",
                f"connector.test_webhook:{digest(effect_payload)}",
                effect_payload,
                test_webhook,
            )
        if message_type == "search.query":
            query = str(payload.get("query") or "")
            limit = int(payload.get("limit", 100))
            offset = int(payload.get("offset", 0))
            threads, threads_next, threads_more = paginate_items(self.thread_store.search(query), limit, offset)
            projects, projects_next, projects_more = paginate_items(
                [
                    project
                    for project in self.projects.list()
                    if query.lower() in project["name"].lower() or query.lower() in project["path"].lower()
                ],
                limit,
                offset,
            )
            skills, skills_next, skills_more = paginate_items(
                [skill for skill in self.skills.inventory()["skills"] if query.lower() in skill["path"].lower()],
                limit,
                offset,
            )
            return {
                "threads": threads,
                "projects": projects,
                "skills": skills,
                "next_offset": max(threads_next, projects_next, skills_next),
                "has_more": threads_more or projects_more or skills_more,
            }
        if message_type == "imports.discover":
            return await asyncio.to_thread(self.imports.discover)
        if message_type == "imports.status":
            return self.imports.status()
        if message_type == "imports.run":
            harness_ids = None
            if "harnesses" in payload:
                raw_harnesses = payload["harnesses"]
                if (
                    not isinstance(raw_harnesses, list)
                    or not raw_harnesses
                    or not all(isinstance(item, str) and item for item in raw_harnesses)
                ):
                    raise ValueError("harnesses must be a non-empty list of strings")
                harness_ids = [str(item) for item in raw_harnesses]
            for key in ("sessions", "configs", "reimport"):
                if key in payload and not isinstance(payload[key], bool):
                    raise ValueError(f"{key} must be a boolean")
            return await self.imports.run(
                harness_ids=harness_ids,
                sessions=payload.get("sessions", True),
                configs=payload.get("configs", True),
                reimport=payload.get("reimport", False),
            )
        if message_type == "imports.sessions":
            limit = payload.get("limit", 100)
            offset = payload.get("offset", 0)
            if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
                raise ValueError("limit must be an integer from 1 to 500")
            if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
                raise ValueError("offset must be a non-negative integer")
            return self.imports.sessions(limit=limit, offset=offset)
        if message_type == "imports.purge":
            harness_ids = None
            if "harnesses" in payload:
                raw_harnesses = payload["harnesses"]
                if (
                    not isinstance(raw_harnesses, list)
                    or not raw_harnesses
                    or not all(isinstance(item, str) and item for item in raw_harnesses)
                ):
                    raise ValueError("harnesses must be a non-empty list of strings")
                harness_ids = [str(item) for item in raw_harnesses]
            return await self.imports.purge(harness_ids)
        if message_type == "imports.auto.set":
            if not isinstance(payload.get("enabled"), bool):
                raise ValueError("enabled must be a boolean")
            return self.imports.set_auto_import(payload["enabled"])
        if message_type == "imports.harness.set":
            if not isinstance(payload.get("harness_id"), str) or not payload.get("harness_id"):
                raise ValueError("harness_id is required")
            if not isinstance(payload.get("enabled"), bool):
                raise ValueError("enabled must be a boolean")
            return self.imports.set_harness_enabled(payload["harness_id"], payload["enabled"])
        if message_type == "settings.get":
            return {
                "host": self.host_payload(),
                "extension_id": self.extension_id,
                "data_dir": str(self.data_dir),
                "provider_config": str(self.registry.config_path) if self.registry.config_path else None,
                "protocol": PROTOCOL_VERSION,
                "imports": self.imports.settings_summary(),
            }
        if message_type == "audit.list":
            limit = min(max(int(payload.get("limit", 200)), 1), 1000)
            before = int(payload.get("before_seq", self.events.sequence + 1))
            end = min(max(before - 1, 0), self.events.sequence)
            start = max(0, end - limit)
            batch, next_since, _ = self.events.page_encoded(start, end - start, EVENT_PAGE_BYTES)
            return {
                "__raw_events__": batch,
                "next_since": next_since,
                "next_before_seq": start + 1 if start > 0 else None,
                "has_more": start > 0,
            }
        if message_type == "outbox.list":
            effects = self.outbox.list()
            limit = min(max(int(payload.get("limit", 200)), 1), 500)
            offset = max(int(payload.get("offset", 0)), 0)
            return {
                "effects": effects[offset : offset + limit],
                "sha256": self.outbox.sha256(),
                "schema_version": SCHEMA_VERSION,
                "next_offset": offset + limit,
                "has_more": offset + limit < len(effects),
            }
        raise ValueError(f"unsupported message type: {message_type}")

    async def process_rpc(self, websocket, client_id: str, message: dict[str, Any]) -> None:
        message_type = str(message.get("type"))
        request_id = message.get("id")
        try:
            payload = await self.handle_rpc(websocket, client_id, message)
            raw_events = payload.pop("__raw_events__", None) if isinstance(payload, dict) else None
            outgoing = response(message_type, request_id, payload)
            if raw_events is not None:
                encoded = raw_response(message_type, request_id, payload, raw_events)
            elif message_type in ("events.since", "audit.list", "outbox.list"):
                encoded = canonical(outgoing)
            else:
                encoded = canonical(self.redactor.value(outgoing))
            if len(encoded.encode("utf-8")) > MAX_MESSAGE_BYTES:
                await self.send(
                    websocket,
                    error_response(
                        message_type,
                        request_id,
                        "response exceeds the 1 MiB budget; narrow the request",
                        "invalid_request",
                    ),
                )
                return
            await websocket.send(encoded)
            if message_type == "events.since" and isinstance(payload, dict):
                await self.maybe_finish_replay(client_id, int(payload.get("next_since", 0)))
        except RetryableEffectError as error:
            await self.send(
                websocket,
                error_response(message_type, request_id, str(error), "retryable", retry_after_ms=100),
            )
        except PermissionError as error:
            await self.send(websocket, error_response(message_type, request_id, str(error), "permission_denied"))
        except ValueError as error:
            await self.send(websocket, error_response(message_type, request_id, str(error), "invalid_request"))
        except Exception as error:
            await self.send(websocket, error_response(message_type, request_id, str(error), "internal_error"))

    def _auth_failure(self, websocket) -> bool:
        address = getattr(websocket, "remote_address", None)
        key = str(address[0]) if isinstance(address, tuple) and address else "local"
        now = now_ms()
        recent = [stamp for stamp in self.auth_failures.get(key, []) if now - stamp < 60_000]
        recent.append(now)
        self.auth_failures[key] = recent
        return len(recent) >= 10

    def _auth_success(self, websocket) -> None:
        address = getattr(websocket, "remote_address", None)
        key = str(address[0]) if isinstance(address, tuple) and address else "local"
        self.auth_failures.pop(key, None)

    async def handler(self, websocket) -> None:
        client_id = None
        try:
            first_raw = await asyncio.wait_for(websocket.recv(), timeout=15)
            try:
                first = json.loads(first_raw)
            except ValueError:
                await websocket.close(code=1003, reason="invalid JSON")
                return
            if not isinstance(first, dict):
                await websocket.close(code=1003, reason="invalid JSON")
                return
            if first.get("v") != PROTOCOL_VERSION:
                await self.send(
                    websocket,
                    error_response(
                        str(first.get("type")),
                        first.get("id"),
                        "protocol version mismatch",
                        "invalid_request",
                    ),
                )
                await websocket.close(code=4400, reason="protocol version mismatch")
                return
            if first.get("type") not in ("pair", "resume"):
                await websocket.close(code=4401, reason="authentication required")
                return
            payload = first.get("payload") or {}
            replaced_socket = None
            if first["type"] == "pair":
                self._refresh_pairing_renewal()
                supplied = payload.get("secret")
                if self._pairing_expired():
                    await websocket.close(code=4403, reason="pairing code expired")
                    return
                if not isinstance(supplied, str) or not secrets.compare_digest(supplied, self.pairing_secret):
                    if self._auth_failure(websocket):
                        await websocket.close(code=4429, reason="too many authentication attempts")
                    else:
                        await websocket.close(code=4403, reason="pairing denied")
                    return
                client_id = new_id()
                resume_token = self.sessions.create(client_id, self.host_identity.host_id)
                await websocket.send(
                    canonical(
                        {
                            "v": PROTOCOL_VERSION,
                            "type": "pair.ok",
                            "id": first.get("id"),
                            "payload": {
                                "client_id": client_id,
                                "resume_token": resume_token,
                                "host_id": self.host_identity.host_id,
                                "protocol": PROTOCOL_VERSION,
                            },
                        }
                    )
                )
                self.redactor.add_secret(resume_token)
                self._auth_success(websocket)
            else:
                client_id = str(payload.get("client_id", ""))
                resume_token = str(payload.get("resume_token", ""))
                if not client_id or not self.sessions.verify(client_id, resume_token):
                    if self._auth_failure(websocket):
                        await websocket.close(code=4429, reason="too many authentication attempts")
                    else:
                        await websocket.close(code=4403, reason="resume denied")
                    return
                self.redactor.add_secret(resume_token)
                rotated_token = self.sessions.rotate(client_id)
                self._auth_success(websocket)
                since = int(payload.get("since", 0))
                if since < 0 or since > self.events.sequence:
                    await self.send(
                        websocket,
                        error_response(
                            "resume",
                            first.get("id"),
                            "since is outside the broker event log",
                            "invalid_request",
                        ),
                    )
                    await websocket.close(code=4400, reason="invalid resume cursor")
                    return
                replaced_socket = self.clients.get(client_id)
                self.clients[client_id] = websocket
                self.client_owners[client_id] = self.host_identity.host_id
                self.replaying.pop(client_id, None)
                self.replaying[client_id] = {
                    "websocket": websocket,
                    "high_water": self.events.sequence,
                    "buffer": [],
                    "bytes": 0,
                    "last_sent": since,
                }
                batch, next_since, has_more = self.events.page(since, 500, EVENT_PAGE_BYTES)
                await websocket.send(
                    canonical(
                        {
                            "v": PROTOCOL_VERSION,
                            "type": "resume.ok",
                            "id": first.get("id"),
                            "payload": {
                                "client_id": client_id,
                                "resume_token": rotated_token,
                                "host_id": self.host_identity.host_id,
                                "protocol": PROTOCOL_VERSION,
                                "events": batch,
                                "next_seq": self.events.sequence,
                                "next_since": next_since,
                                "has_more": has_more,
                            },
                        }
                    )
                )
                self.redactor.add_secret(rotated_token)
                if not has_more:
                    await self.maybe_finish_replay(client_id, next_since)
            old = replaced_socket if first["type"] == "resume" else self.clients.get(client_id)
            self.clients[client_id] = websocket
            self.client_owners[client_id] = self.host_identity.host_id
            if old is not None and old is not websocket:
                with contextlib.suppress(Exception):
                    await old.close(code=4000, reason="replaced by a newer connection")
            async for raw in websocket:
                raw_bytes = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
                if raw_bytes > MAX_MESSAGE_BYTES:
                    await websocket.close(code=1009, reason="message too large")
                    return
                try:
                    message = json.loads(raw)
                except ValueError:
                    await websocket.close(code=1003, reason="invalid JSON")
                    return
                if message.get("v") != PROTOCOL_VERSION:
                    await self.send(
                        websocket,
                        error_response(
                            str(message.get("type")),
                            message.get("id"),
                            "protocol version mismatch",
                            "invalid_request",
                        ),
                    )
                    await websocket.close(code=4400, reason="protocol version mismatch")
                    return
                if message.get("type") == "browser.response":
                    await self.handle_browser_response(message)
                    continue
                task = asyncio.create_task(self.process_rpc(websocket, client_id, message))
                self.rpc_tasks.add(task)
                task.add_done_callback(self.rpc_tasks.discard)
        except Exception:
            pass
        finally:
            if client_id and self.clients.get(client_id) is websocket:
                self.clients.pop(client_id, None)
                self.client_owners.pop(client_id, None)
                self.selections.pop(client_id, None)
                self.replaying.pop(client_id, None)

    async def run(self, ready_file: Path | None = None) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, self.shutdown_event.set)
        self.automations.start()
        self.imports.start()
        await self.runs.start_worker()
        await self.outbox.areconcile()
        self.server = await serve(
            self.handler,
            self.host,
            self.port,
            process_request=self.process_request,
            max_size=MAX_MESSAGE_BYTES,
            ping_interval=20,
            ping_timeout=20,
        )
        runtime_path = self.data_dir / "runtime.json"
        write_versioned(
            runtime_path,
            {
                "pid": os.getpid(),
                "host": self.host,
                "port": self.port,
                "url": f"ws://{self.host}:{self.port}",
                "extension_id": self.extension_id,
                "host_id": self.host_identity.host_id,
                "engine": "openbrowser-broker-python",
                "started_at_ms": self.started_at_ms,
            },
        )
        if ready_file:
            ready_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = ready_file.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {"url": f"ws://{self.host}:{self.port}", "host_id": self.host_identity.host_id, "pid": os.getpid()}
                )
            )
            temporary.chmod(0o600)
            temporary.replace(ready_file)
        await self.shutdown_event.wait()
        await self.shutdown()

    def _remove_runtime_metadata(self) -> None:
        runtime_path = self.data_dir / "runtime.json"
        with contextlib.suppress(OSError, ValueError):
            _, data = read_versioned(runtime_path)
            if isinstance(data, dict) and data.get("pid") == os.getpid():
                runtime_path.unlink(missing_ok=True)

    async def shutdown(self) -> None:
        try:
            self._remove_runtime_metadata()
            await self.imports.stop()
            if self.server is not None:
                self.server.close()
                await self.server.wait_closed()
            for websocket in list(self.clients.values()):
                with contextlib.suppress(Exception):
                    await websocket.close(code=1001, reason="broker shutting down")
            tasks = list(self.rpc_tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await self.automations.stop()
            await self.terminals.shutdown()
            await self.runs.shutdown()
        finally:
            self.close()
