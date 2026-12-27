"""Idempotent audit rows for extension-local Chrome tab actions."""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from typing import Any
from urllib.parse import urlsplit

from .protocol import canonical, digest, now_ms

TAB_AUDIT_EVENT_TYPES = frozenset({"browser.tab.action_recorded", "browser.tab.action_rejected"})
TAB_ACTION_INTENTS = frozenset(
    {
        "open_url",
        "open_search",
        "navigate_tab",
        "rename_tab",
        "close_tab",
        "close_tabs_matching",
        "move_tab",
        "group_tabs",
        "pin_tab",
        "mute_tab",
        "reload_tab",
        "discard_tab",
        "duplicate_tab",
        "restore_closed_tab",
    }
)
TAB_ACTION_APPROVALS = frozenset({"user_confirmed", "same_turn_empty_tab", "declined"})
TAB_ACTION_OUTCOMES = frozenset({"ok", "declined", "failed"})
TAB_ACTION_UNDO_STATES = frozenset({"sessions_restore_available", "unavailable_with_reason", "not_applicable"})
TAB_ACTION_ERROR_CODES = frozenset(
    {
        "user_declined",
        "outside_scope",
        "tab_changed",
        "tab_not_found",
        "window_not_found",
        "permission_denied",
        "group_unavailable",
        "chrome_action_failed",
        "result_unknown_after_interruption",
    }
)

MAX_TARGETS = 32
MAX_RECORD_BYTES = 8192
MAX_RECENT_ROWS = 2048
MAX_SAFE_INTEGER = (1 << 53) - 1
CLOCK_SKEW_MS = 5 * 60 * 1000
_OPERATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")
_TURN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_RECORD_KEYS = frozenset(
    {
        "operation_id",
        "intent",
        "browser_surface",
        "origin",
        "targets",
        "approval",
        "command_source",
        "started_at_ms",
        "finished_at_ms",
        "outcome",
        "error_code",
        "undo",
    }
)


def _strict_int(value: Any, name: str, *, minimum: int, maximum: int = MAX_SAFE_INTEGER) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum or value > maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
    return value


def _target_origin(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not 1 <= len(value) <= 256:
        raise ValueError("target origin must be null or a bounded HTTP(S) origin")
    if _CONTROL.search(value) or any(character.isspace() for character in value):
        raise ValueError("target origin contains control or whitespace characters")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("target origin must contain only scheme, host, and optional port")
    return value


def _command_source(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"kind", "turn_id"}:
        raise ValueError("command_source must contain kind and turn_id")
    kind = value.get("kind")
    turn_id = value.get("turn_id")
    if kind == "user_command":
        if turn_id is not None:
            raise ValueError("user_command command_source cannot include turn_id")
        return {"kind": "user_command", "turn_id": None}
    if kind == "turn":
        if not isinstance(turn_id, str) or not _TURN_ID.fullmatch(turn_id):
            raise ValueError("turn command_source requires a bounded turn_id")
        return {"kind": "turn", "turn_id": turn_id}
    raise ValueError("command_source kind must be user_command or turn")


def validate_tab_action_record(
    payload: Any,
    *,
    connection_origin: str,
    current_ms: int | None = None,
) -> dict[str, Any]:
    """Return a bounded action row that contains no URL path, query, or page text."""
    if not isinstance(payload, dict):
        raise ValueError("browser.tab.record payload must be an object")
    if set(payload) != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - set(payload))
        extra = sorted(set(payload) - _RECORD_KEYS)
        raise ValueError(
            f"browser.tab.record payload fields do not match the contract; missing={missing}, extra={extra}"
        )
    operation_id = payload.get("operation_id")
    if not isinstance(operation_id, str) or not _OPERATION_ID.fullmatch(operation_id):
        raise ValueError("operation_id must be 8 to 128 bounded identifier characters")
    intent = payload.get("intent")
    if intent not in TAB_ACTION_INTENTS:
        raise ValueError("unsupported tab action intent")
    if payload.get("browser_surface") != "user_chrome":
        raise ValueError("browser_surface must be user_chrome")
    origin = payload.get("origin")
    if not isinstance(origin, str) or not origin or len(origin) > 256:
        raise ValueError("origin must be a bounded extension origin")
    normalized_origin = origin.rstrip("/")
    if normalized_origin != connection_origin.rstrip("/"):
        raise PermissionError("tab action origin does not match the authenticated extension connection")
    if not normalized_origin.startswith("chrome-extension://"):
        raise PermissionError("tab action origin must be the Chrome extension origin")

    raw_targets = payload.get("targets")
    if not isinstance(raw_targets, list) or len(raw_targets) > MAX_TARGETS:
        raise ValueError(f"targets must be a list of at most {MAX_TARGETS} entries")
    targets: list[dict[str, Any]] = []
    seen_targets: set[tuple[int, int]] = set()
    for index, raw_target in enumerate(raw_targets):
        if not isinstance(raw_target, dict) or set(raw_target) != {"tab_id", "window_id", "origin"}:
            raise ValueError(f"targets[{index}] must contain tab_id, window_id, and origin")
        tab_id = _strict_int(raw_target.get("tab_id"), f"targets[{index}].tab_id", minimum=1, maximum=(1 << 31) - 1)
        window_id = _strict_int(
            raw_target.get("window_id"), f"targets[{index}].window_id", minimum=1, maximum=(1 << 31) - 1
        )
        key = (tab_id, window_id)
        if key in seen_targets:
            raise ValueError("targets must not repeat the same tab and window")
        seen_targets.add(key)
        targets.append(
            {
                "tab_id": tab_id,
                "window_id": window_id,
                "origin": _target_origin(raw_target.get("origin")),
            }
        )

    approval = payload.get("approval")
    if approval not in TAB_ACTION_APPROVALS:
        raise ValueError("unsupported tab action approval")
    if approval == "same_turn_empty_tab" and intent != "close_tab":
        raise ValueError("same_turn_empty_tab approval is valid only for close_tab")
    command_source = _command_source(payload.get("command_source"))
    started_at_ms = _strict_int(payload.get("started_at_ms"), "started_at_ms", minimum=0)
    finished_at_ms = _strict_int(payload.get("finished_at_ms"), "finished_at_ms", minimum=started_at_ms)
    now = now_ms() if current_ms is None else _strict_int(current_ms, "current_ms", minimum=0)
    if finished_at_ms > now + CLOCK_SKEW_MS:
        raise ValueError("finished_at_ms cannot be more than five minutes in the future")

    outcome = payload.get("outcome")
    if outcome not in TAB_ACTION_OUTCOMES:
        raise ValueError("unsupported tab action outcome")
    error_code = payload.get("error_code")
    if outcome == "ok":
        if error_code is not None:
            raise ValueError("successful tab actions cannot include error_code")
    else:
        if error_code not in TAB_ACTION_ERROR_CODES:
            raise ValueError("failed or declined tab actions require a typed error_code")
        if outcome == "declined" and (approval != "declined" or error_code != "user_declined"):
            raise ValueError("declined tab actions must record declined approval and user_declined")
        if outcome == "failed" and approval == "declined":
            raise ValueError("declined approval cannot record a failed outcome")
    if approval == "declined" and outcome != "declined":
        raise ValueError("declined approval requires a declined outcome")
    undo = payload.get("undo")
    if undo not in TAB_ACTION_UNDO_STATES:
        raise ValueError("unsupported tab action undo state")
    if outcome == "ok" and intent != "restore_closed_tab" and not targets:
        raise ValueError("successful tab actions require at least one bounded target")

    clean = {
        "operation_id": operation_id,
        "intent": intent,
        "browser_surface": "user_chrome",
        "origin": normalized_origin,
        "targets": targets,
        "approval": approval,
        "command_source": command_source,
        "started_at_ms": started_at_ms,
        "finished_at_ms": finished_at_ms,
        "outcome": outcome,
        "error_code": error_code,
        "undo": undo,
    }
    if len(canonical(clean).encode("utf-8")) > MAX_RECORD_BYTES:
        raise ValueError(f"tab action record exceeds the {MAX_RECORD_BYTES}-byte limit")
    return clean


def tab_action_event_type(outcome: str) -> str:
    return "browser.tab.action_recorded" if outcome == "ok" else "browser.tab.action_rejected"


class TabActionAuditLedger:
    """Durable idempotency lookup over the broker event journal.

    Recent rows stay in a bounded in-memory cache. A cache miss scans the
    journal by event type, so a replay after restart still resolves to the
    original row without retaining every audit row in memory.
    """

    def __init__(self, events: Any) -> None:
        self.events = events
        self._recent: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._seen_hashes: set[bytes] | None = None

    @staticmethod
    def _operation_hash(operation_id: str) -> bytes:
        return hashlib.blake2b(operation_id.encode("utf-8"), digest_size=16).digest()

    def _ensure_seen_hashes(self) -> set[bytes]:
        if self._seen_hashes is None:
            seen: set[bytes] = set()
            for event in self.events.iter_events(set(TAB_AUDIT_EVENT_TYPES)):
                row = event.get("payload")
                operation_id = row.get("operation_id") if isinstance(row, dict) else None
                if isinstance(operation_id, str):
                    seen.add(self._operation_hash(operation_id))
                    self.remember(row)
            self._seen_hashes = seen
        return self._seen_hashes

    def remember(self, row: dict[str, Any]) -> None:
        operation_id = row.get("operation_id")
        if not isinstance(operation_id, str):
            return
        if self._seen_hashes is not None:
            self._seen_hashes.add(self._operation_hash(operation_id))
        self._recent[operation_id] = row
        self._recent.move_to_end(operation_id)
        while len(self._recent) > MAX_RECENT_ROWS:
            self._recent.popitem(last=False)

    def find(self, operation_id: str) -> dict[str, Any] | None:
        cached = self._recent.get(operation_id)
        if cached is not None:
            self._recent.move_to_end(operation_id)
            return cached
        seen = self._ensure_seen_hashes()
        if self._operation_hash(operation_id) not in seen:
            return None
        for event in self.events.iter_events(set(TAB_AUDIT_EVENT_TYPES)):
            row = event.get("payload")
            if isinstance(row, dict) and row.get("operation_id") == operation_id:
                self.remember(row)
                return row
        return None

    def prepare(
        self,
        payload: Any,
        *,
        connection_origin: str,
        current_ms: int | None = None,
    ) -> tuple[dict[str, Any], bool]:
        clean = validate_tab_action_record(
            payload,
            connection_origin=connection_origin,
            current_ms=current_ms,
        )
        request_sha256 = digest(clean)
        existing = self.find(clean["operation_id"])
        if existing is not None:
            if existing.get("request_sha256") != request_sha256:
                raise ValueError("operation_id was already recorded with a different tab action")
            return existing, True
        row = {
            **clean,
            "recorded_at_ms": now_ms() if current_ms is None else current_ms,
            "request_sha256": request_sha256,
        }
        if len(canonical(row).encode("utf-8")) > MAX_RECORD_BYTES:
            raise ValueError(f"tab action record exceeds the {MAX_RECORD_BYTES}-byte limit")
        return row, False
