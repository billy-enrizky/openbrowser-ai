"""Durable broker state: host identity, event log, and paired sessions."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import stat
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeGuard, overload

from .protocol import MAX_EVENT_BYTES, canonical, new_id, now_ms

SCHEMA_VERSION = 1
SESSION_ABSOLUTE_TTL_MS = 30 * 24 * 60 * 60 * 1000
SESSION_IDLE_TTL_MS = 24 * 60 * 60 * 1000
SESSION_ROTATION_GRACE_MS = 30 * 1000
PREVIOUS_TOKEN_GRACE_MS = SESSION_ROTATION_GRACE_MS
JOURNAL_MIGRATION_TYPE = "journal.migration"
JOURNAL_META_SUFFIX = ".meta"
GENESIS_CHAIN_HASH = "0" * 64


def read_versioned(path: Path) -> tuple[int, Any]:
    """Read a versioned state file, returning ``(schema_version, data)``.

    Legacy files that contain a bare JSON value are treated as schema
    version 1. The next :func:`write_versioned` call migrates them to the
    versioned envelope. A file written by a newer schema is rejected.
    """
    if not path.exists():
        return SCHEMA_VERSION, None
    try:
        raw = json.loads(path.read_text())
    except ValueError:
        return SCHEMA_VERSION, None
    if isinstance(raw, dict) and isinstance(raw.get("schema_version"), int):
        version = int(raw["schema_version"])
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"unsupported state schema version {version} in {path}")
        return version, raw.get("data")
    return 1, raw


def write_versioned(path: Path, data: Any) -> None:
    """Atomically write ``data`` in the versioned envelope with mode 0600."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"schema_version": SCHEMA_VERSION, "data": data}, indent=1, sort_keys=True)
    _write_atomic_0600(path, payload)


# Explicit aliases for callers that prefer state-oriented names.
read_versioned_state = read_versioned
write_versioned_state = write_versioned


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _event_core(event: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in event.items() if key != "chain_hash"}


def _chain_advance(chain_hash: str, core: dict[str, Any]) -> str:
    return hashlib.sha256((chain_hash + canonical(core)).encode("utf-8")).hexdigest()


def _legacy_digest(events: list[dict[str, Any]]) -> str:
    cores = [_event_core(event) for event in events]
    return hashlib.sha256(canonical(cores).encode("utf-8")).hexdigest()


def _constant_time_equal(left: str, right: str) -> bool:
    return secrets.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def _journal_meta_path(journal_path: Path) -> Path:
    return journal_path.with_name(journal_path.name + JOURNAL_META_SUFFIX)


def ensure_private_dir(path: Path) -> Path:
    """Create a directory owner-only and reject an existing shared directory."""
    path = Path(path)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        os.chmod(path, 0o700)
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            raise RuntimeError(f"unsafe directory permissions {oct(mode)} on {path}; expected 0700")
    return path


def _ensure_private_file(path: Path) -> None:
    if path.exists():
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            os.chmod(path, 0o600)
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode & 0o077:
                raise RuntimeError(f"unsafe file permissions {oct(mode)} on {path}; expected 0600")
        return
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)


def _append_private(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "ab") as handle:
            descriptor = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _write_atomic_0600(path: Path, text: str) -> None:
    """Write a file atomically, never leaving a group/world-readable file."""
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    temporary.replace(path)


class JournalQuotaExceeded(RuntimeError):
    """Raised when an append would exceed the EventStore byte quota."""

    def __init__(self, path: Path, current_bytes: int, append_bytes: int, max_bytes: int) -> None:
        self.path = path
        self.current_bytes = current_bytes
        self.append_bytes = append_bytes
        self.max_bytes = max_bytes
        super().__init__(
            f"journal quota exceeded for {path}: {current_bytes} existing bytes plus "
            f"{append_bytes} encoded bytes exceeds max_bytes={max_bytes}"
        )


class OutboxStore:
    """Effect intents projected from the same journal as durable events.

    The event and the effect intent are one append to events.jsonl, so a
    crash cannot leave an event without its effect or an effect without its
    event. The projection is rebuilt on startup.
    """

    def __init__(self, events: EventStore, redactor: Any | None = None, emit: Any | None = None) -> None:
        self.events = events
        self.redactor = redactor
        self.emit = emit
        self.entries: dict[str, dict[str, Any]] = {}
        for event in events.iter_events({"effect.pending", "effect.started", "effect.succeeded", "effect.failed"}):
            self._apply(event)

    def _apply(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        payload = event.get("payload", {})
        if not isinstance(payload, dict):
            return
        key = payload.get("idempotency_key")
        if not isinstance(key, str):
            return
        if kind == "effect.pending" or (
            kind in ("effect.started", "effect.succeeded", "effect.failed") and key in self.entries
        ):
            self.entries[key] = payload

    def _append(self, event_type: str, entry: dict[str, Any]) -> None:
        """Append an effect event with secrets removed from the durable journal."""
        payload: Any = entry
        if self.redactor is not None:
            redact = getattr(self.redactor, "value", None)
            if callable(redact):
                payload = redact(entry)
        self.events.append(event_type, payload)

    async def _aappend(self, event_type: str, entry: dict[str, Any]) -> None:
        if self.emit is None:
            raise RuntimeError("async outbox append requires an emitter")
        await self.emit(event_type, entry)

    async def acreate(self, effect_type: str, payload: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        existing = self.entries.get(idempotency_key)
        if existing is not None:
            return existing
        entry = {
            "effect_id": new_id(),
            "effect_type": effect_type,
            "idempotency_key": idempotency_key,
            "payload": payload,
            "status": "pending",
            "attempts": 0,
            "result": None,
            "error": None,
            "created_at_ms": now_ms(),
            "updated_at_ms": now_ms(),
        }
        await self._aappend("effect.pending", entry)
        self.entries[idempotency_key] = entry
        return entry

    async def astart(self, idempotency_key: str) -> dict[str, Any]:
        entry = dict(self.entries[idempotency_key])
        entry["status"] = "running"
        entry["attempts"] = int(entry.get("attempts", 0)) + 1
        entry["updated_at_ms"] = now_ms()
        await self._aappend("effect.started", entry)
        self.entries[idempotency_key] = entry
        return entry

    async def asucceed(self, idempotency_key: str, result: Any) -> dict[str, Any]:
        entry = dict(self.entries[idempotency_key])
        entry["status"] = "succeeded"
        entry["result"] = result
        entry["error"] = None
        entry["updated_at_ms"] = now_ms()
        await self._aappend("effect.succeeded", entry)
        self.entries[idempotency_key] = entry
        return entry

    async def afail(self, idempotency_key: str, error: str) -> dict[str, Any]:
        entry = dict(self.entries[idempotency_key])
        entry["status"] = "failed"
        entry["error"] = error[:500]
        entry["updated_at_ms"] = now_ms()
        await self._aappend("effect.failed", entry)
        self.entries[idempotency_key] = entry
        return entry

    async def areconcile(self) -> list[dict[str, Any]]:
        changed = []
        for key, current in list(self.entries.items()):
            if current.get("status") == "running":
                changed.append(await self.afail(key, "broker restarted before effect completed"))
        return changed

    def create(self, effect_type: str, payload: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        existing = self.entries.get(idempotency_key)
        if existing is not None:
            return existing
        entry = {
            "effect_id": new_id(),
            "effect_type": effect_type,
            "idempotency_key": idempotency_key,
            "payload": payload,
            "status": "pending",
            "attempts": 0,
            "result": None,
            "error": None,
            "created_at_ms": now_ms(),
            "updated_at_ms": now_ms(),
        }
        self._append("effect.pending", entry)
        self.entries[idempotency_key] = entry
        return entry

    def start(self, idempotency_key: str) -> dict[str, Any]:
        entry = dict(self.entries[idempotency_key])
        entry["status"] = "running"
        entry["attempts"] = int(entry.get("attempts", 0)) + 1
        entry["updated_at_ms"] = now_ms()
        self._append("effect.started", entry)
        self.entries[idempotency_key] = entry
        return entry

    def succeed(self, idempotency_key: str, result: Any) -> dict[str, Any]:
        entry = dict(self.entries[idempotency_key])
        entry["status"] = "succeeded"
        entry["result"] = result
        entry["error"] = None
        entry["updated_at_ms"] = now_ms()
        self._append("effect.succeeded", entry)
        self.entries[idempotency_key] = entry
        return entry

    def fail(self, idempotency_key: str, error: str) -> dict[str, Any]:
        entry = dict(self.entries[idempotency_key])
        entry["status"] = "failed"
        entry["error"] = error[:500]
        entry["updated_at_ms"] = now_ms()
        self._append("effect.failed", entry)
        self.entries[idempotency_key] = entry
        return entry

    def reconcile(self) -> list[dict[str, Any]]:
        changed = []
        for key, current in list(self.entries.items()):
            if current.get("status") == "running":
                changed.append(self.fail(key, "broker restarted before effect completed"))
        return changed

    def list(self) -> list[dict[str, Any]]:
        return sorted(self.entries.values(), key=lambda item: int(item.get("created_at_ms", 0)))

    def sha256(self) -> str:
        return hashlib.sha256(canonical(self.entries).encode()).hexdigest()


class _LegacyJournalFallback(Exception):
    pass


class EventCollection:
    """Lazy sequence over journal events; loaded events are read from spans."""

    def __init__(self, store: EventStore) -> None:
        self.store = store
        self.appended: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return self.store._loaded_count + len(self.appended)

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if index < self.store._loaded_count:
            return self.store._load_event_at(index)
        return self.appended[index - self.store._loaded_count]

    def append(self, event: dict[str, Any]) -> None:
        self.appended.append(event)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (list, tuple)):
            return list(self) == list(other)
        return NotImplemented


class EventStore:
    """Append-only hash-chained event journal.

    Integrity guarantees and limits:

    - Every non-empty JSONL record must parse as a JSON object and be either
      an event or the single migration marker. Malformed lines, including a
      truncated final line, raise RuntimeError; nothing is silently skipped.
    - Event sequence numbers must be gapless and start at 1. Duplicates, gaps,
      and reordering are rejected.
    - Chained events are verified from the genesis hash. Once a chained event
      or migration marker is present, no later event may be unchained.
    - A legacy unchained prefix is migrated exactly once by appending a
      ``journal.migration`` marker that records its length, digest, and chain
      state. A mode-0600 sidecar (``<journal>.meta``) records the same
      migration metadata, so the identical legacy prefix can reopen while a
      modified prefix, a removed marker, or a legacy downgrade is rejected.
    - The sidecar also records the last appended sequence, chain hash, and
      event-byte offset. This detects truncation or replacement of any valid
      prefix already recorded in the sidecar. It cannot detect loss of appends
      that reached the journal but not the sidecar before a crash, deletion or
      replacement of the sidecar itself, or a coordinated rewrite of both
      files. A journal copied without its sidecar is still chain-checked, but
      valid-prefix truncation is undetectable in that copy.
    - Once an append is durable, a sidecar write failure is reported through
      ``meta_healthy``/``meta_warning`` instead of failing the append. The
      next successful append or restart rolls the sidecar forward. Startup
      sidecar failures remain fatal.

    ``max_bytes`` is an optional journal quota. ``None`` (the default) is
    unlimited. A rejected append raises JournalQuotaExceeded before touching
    the journal or in-memory state. The one-time migration marker is metadata
    and is written even when it pushes the journal past the quota.
    """

    def __init__(self, path: Path, max_bytes: int | None = None) -> None:
        self.path = Path(path)
        ensure_private_dir(self.path.parent)
        _ensure_private_file(self.path)
        if max_bytes is not None and (not _is_int(max_bytes) or max_bytes < 0):
            raise ValueError("max_bytes must be a non-negative integer or None")
        self.max_bytes = max_bytes
        self._loaded_count = 0
        self._event_types: dict[int, str] = {}
        self.events = EventCollection(self)
        self.sequence = 0
        self.schema_version = SCHEMA_VERSION
        self.chain_hash = GENESIS_CHAIN_HASH
        self._event_bytes = 0
        self._migration: dict[str, Any] | None = None
        self._meta_healthy = True
        self._meta_warning: str | None = None
        self._failed = False
        self._failure: str | None = None
        self._load()

    @property
    def byte_size(self) -> int:
        """Current journal size in bytes, excluding the sidecar."""
        try:
            return self.path.stat().st_size
        except FileNotFoundError:
            return 0

    @property
    def current_bytes(self) -> int:
        return self.byte_size

    @property
    def quota(self) -> int | None:
        return self.max_bytes

    @property
    def meta_healthy(self) -> bool:
        """False when the sidecar write after a durable append failed."""
        return self._meta_healthy

    @property
    def meta_warning(self) -> str | None:
        """Warning from the last failed post-append sidecar write, if any."""
        return self._meta_warning

    @property
    def meta_path(self) -> Path:
        return _journal_meta_path(self.path)

    def _load(self) -> None:
        if self.path.exists() and self.path.stat().st_size > 512 * 1024 * 1024:
            try:
                self._load_streaming()
                return
            except _LegacyJournalFallback:
                self._raw_spans = {}
                self._loaded_count = 0
                self._migration = None
        raw = self.path.read_bytes() if self.path.exists() else b""
        self._digest = hashlib.sha256(raw)
        meta = self._read_meta()
        records = self._parse_records(raw)
        events, marker = self._classify_records(records)
        self._raw_spans: dict[int, tuple[int, int]] = {}
        for _, record, _ in records:
            span = record.pop("__span__", None)
            if isinstance(record.get("seq"), int) and isinstance(span, tuple):
                self._raw_spans[int(record["seq"])] = (int(span[0]), int(span[1]))
        self._validate_event_shape(events)
        marker_info = self._validate_marker(marker, events)
        legacy_count = (
            self._validate_unchained_prefix(events) if marker_info is None else int(marker_info["legacy_count"])
        )
        self._check_meta_migration(meta, marker_info)
        chain, chain_at_target, bytes_at_target = self._validate_chain(records, meta)
        self._loaded_count = 0
        self.events.appended = [record for _, record, _ in events]
        self._event_types = {
            int(record["seq"]): str(record.get("event"))
            for _, record, _ in events
            if isinstance(record.get("seq"), int)
        }
        self.sequence = len(self.events)
        self.chain_hash = chain
        self._event_bytes = events[-1][2] if events else 0
        self._migration = marker_info
        self._check_meta_append(meta, chain_at_target, bytes_at_target)
        if marker is None and legacy_count > 0:
            self._migrate_legacy(raw, legacy_count, chain)
        elif self.path.exists():
            self._write_meta()

    def _load_streaming(self) -> None:
        """Load a large, fully chained journal without retaining every event dict."""
        meta = self._read_meta()
        append_meta = meta.get("append") if meta else None
        target_sequence = append_meta.get("sequence") if append_meta else None
        chain_at_target: str | None = GENESIS_CHAIN_HASH if target_sequence == 0 else None
        bytes_at_target: int | None = 0 if target_sequence == 0 else None
        chain = GENESIS_CHAIN_HASH
        digest = hashlib.sha256()
        spans: dict[int, tuple[int, int]] = {}
        event_types: dict[int, str] = {}
        count = 0
        offset = 0
        last_content_end = 0
        with self.path.open("rb") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                digest.update(raw_line)
                has_newline = raw_line.endswith(b"\n")
                line = raw_line[:-1] if has_newline else raw_line
                if not line.strip():
                    raise RuntimeError(f"malformed journal line {line_no} in {self.path}: empty record")
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError) as error:
                    raise RuntimeError(
                        f"malformed journal line {line_no} in {self.path}: invalid JSON: {error}"
                    ) from error
                if not isinstance(record, dict):
                    raise RuntimeError(f"malformed journal line {line_no} in {self.path}: expected a JSON object")
                if record.get("type") == JOURNAL_MIGRATION_TYPE:
                    raise _LegacyJournalFallback()
                if record.get("type") not in (None, "event") or "seq" not in record or "event" not in record:
                    raise RuntimeError(f"malformed journal record at line {line_no} in {self.path}: expected an event")
                version = record.get("schema", 1)
                if not _is_int(version):
                    raise RuntimeError(f"malformed event at line {line_no} in {self.path}: invalid schema")
                if version > SCHEMA_VERSION:
                    raise RuntimeError(f"unsupported event schema version {version} in {self.path}")
                sequence = record.get("seq")
                if not _is_int(sequence) or sequence != count + 1:
                    raise RuntimeError(
                        f"journal sequence mismatch at line {line_no} in {self.path}: "
                        f"expected seq {count + 1}, found {sequence}"
                    )
                sequence = int(sequence)
                if "chain_hash" not in record:
                    raise _LegacyJournalFallback()
                supplied = record["chain_hash"]
                expected = _chain_advance(chain, _event_core(record))
                if not isinstance(supplied, str) or not _constant_time_equal(supplied, expected):
                    raise RuntimeError(f"event chain mismatch at seq {sequence} in {self.path}")
                chain = expected
                content_end = offset + len(line)
                spans[sequence] = (offset, len(line))
                event_types[sequence] = str(record.get("event"))
                count += 1
                last_content_end = content_end
                offset = content_end + (1 if has_newline else 0)
                if target_sequence is not None and sequence == target_sequence:
                    chain_at_target = chain
                    bytes_at_target = content_end
        self._check_meta_migration(meta, None)
        self._digest = digest
        self._raw_spans = spans
        self._event_types = event_types
        self._loaded_count = count
        self.sequence = count
        self.chain_hash = chain
        self._event_bytes = last_content_end
        self._migration = None
        self._check_meta_append(meta, chain_at_target, bytes_at_target)
        if self.path.exists():
            self._write_meta()

    @lru_cache(maxsize=128)  # noqa: B019 - bounded cache over this store's immutable spans
    def _load_event_at(self, index: int) -> dict[str, Any]:
        sequence = index + 1
        span = self._raw_spans.get(sequence)
        if span is None:
            raise IndexError(index)
        with self.path.open("rb") as handle:
            handle.seek(span[0])
            return json.loads(handle.read(span[1]).decode("utf-8"))

    def _parse_records(self, raw: bytes) -> list[tuple[int, dict[str, Any], int]]:
        if not raw:
            return []
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise RuntimeError(f"malformed journal {self.path}: not valid UTF-8: {error}") from error
        trailing_newline = text.endswith("\n")
        lines = text.split("\n")
        if trailing_newline:
            lines.pop()
        records: list[tuple[int, dict[str, Any], int]] = []
        offset = 0
        last_index = len(lines)
        for index, line in enumerate(lines, start=1):
            line_start = offset
            content_end = line_start + len(line.encode("utf-8"))
            offset = content_end + (1 if index < last_index or trailing_newline else 0)
            if not line.strip():
                raise RuntimeError(f"malformed journal line {index} in {self.path}: empty record")
            try:
                record = json.loads(line)
            except ValueError as error:
                if index == last_index and not trailing_newline:
                    raise RuntimeError(
                        f"truncated journal tail at line {index} in {self.path}: incomplete JSON record"
                    ) from error
                raise RuntimeError(f"malformed journal line {index} in {self.path}: invalid JSON: {error}") from error
            if not isinstance(record, dict):
                raise RuntimeError(f"malformed journal line {index} in {self.path}: expected a JSON object")
            # Keep the canonical journal line so replay can avoid re-serializing.
            record["__span__"] = (line_start, content_end - line_start)
            # Sidecar offsets point at the end of the JSON content, not the
            # line terminator, so a missing final newline is not a rewrite.
            records.append((index, record, content_end))
        return records

    def _classify_records(
        self, records: list[tuple[int, dict[str, Any], int]]
    ) -> tuple[list[tuple[int, dict[str, Any], int]], tuple[int, dict[str, Any], int] | None]:
        events: list[tuple[int, dict[str, Any], int]] = []
        marker: tuple[int, dict[str, Any], int] | None = None
        for line_no, record, end_offset in records:
            record_type = record.get("type")
            if record_type == JOURNAL_MIGRATION_TYPE:
                if marker is not None:
                    raise RuntimeError(f"duplicate journal migration marker at line {line_no} in {self.path}")
                if "seq" in record:
                    raise RuntimeError(
                        f"malformed journal migration marker at line {line_no} in {self.path}: "
                        "marker must not have a sequence number"
                    )
                marker = (line_no, record, end_offset)
            elif record_type in (None, "event") and "seq" in record and "event" in record:
                events.append((line_no, record, end_offset))
            else:
                raise RuntimeError(
                    f"malformed journal record at line {line_no} in {self.path}: expected an event or migration marker"
                )
        return events, marker

    def _validate_event_shape(self, events: list[tuple[int, dict[str, Any], int]]) -> None:
        expected_sequence = 1
        for line_no, event, _ in events:
            version = event.get("schema", 1)
            if not _is_int(version):
                raise RuntimeError(f"malformed event at line {line_no} in {self.path}: invalid schema")
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"unsupported event schema version {version} in {self.path}")
            sequence = event.get("seq")
            if not _is_int(sequence):
                raise RuntimeError(f"malformed event at line {line_no} in {self.path}: seq must be an integer")
            if sequence != expected_sequence:
                raise RuntimeError(
                    f"journal sequence mismatch at line {line_no} in {self.path}: "
                    f"expected seq {expected_sequence}, found {sequence}"
                )
            expected_sequence += 1

    def _validate_marker(
        self,
        marker: tuple[int, dict[str, Any], int] | None,
        events: list[tuple[int, dict[str, Any], int]],
    ) -> dict[str, Any] | None:
        if marker is None:
            return None
        line_no, record, _ = marker
        raw_version = record.get("schema", 1)
        if not _is_int(raw_version) or raw_version < 1:
            raise RuntimeError(f"malformed journal migration marker at line {line_no} in {self.path}: invalid schema")
        version = int(raw_version)
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"unsupported event schema version {version} in {self.path}")
        raw_legacy_count = record.get("legacy_count")
        legacy_sha256 = record.get("legacy_sha256")
        chain_hash = record.get("chain_hash")
        if not _is_int(raw_legacy_count) or raw_legacy_count < 0:
            raise RuntimeError(
                f"malformed journal migration marker at line {line_no} in {self.path}: invalid legacy_count"
            )
        legacy_count = int(raw_legacy_count)
        if not isinstance(legacy_sha256, str) or not isinstance(chain_hash, str):
            raise RuntimeError(
                f"malformed journal migration marker at line {line_no} in {self.path}: "
                "missing legacy digest or chain hash"
            )
        if legacy_count > len(events):
            raise RuntimeError(
                f"journal migration marker at line {line_no} in {self.path}: "
                f"legacy_count {legacy_count} exceeds {len(events)} events"
            )
        events_before_marker = sum(1 for event_line, _, _ in events if event_line < line_no)
        if events_before_marker < legacy_count:
            raise RuntimeError(
                f"journal migration marker at line {line_no} in {self.path}: marker precedes the legacy prefix"
            )
        for index, (event_line, event, _) in enumerate(events):
            if index < legacy_count:
                if "chain_hash" in event:
                    raise RuntimeError(
                        f"journal migration legacy prefix at line {event_line} in {self.path}: "
                        "legacy events must be unchained"
                    )
            elif "chain_hash" not in event:
                raise RuntimeError(
                    f"unchained event after migrated prefix at seq {event.get('seq')} "
                    f"(line {event_line}) in {self.path}"
                )
        legacy_events = [event for _, event, _ in events[:legacy_count]]
        actual_digest = _legacy_digest(legacy_events)
        if not _constant_time_equal(actual_digest, legacy_sha256):
            raise RuntimeError(
                f"journal legacy prefix mismatch at line {line_no} in {self.path}: "
                "legacy events do not match the migration marker"
            )
        return {
            "legacy_count": legacy_count,
            "legacy_sha256": legacy_sha256,
            "chain_hash": chain_hash,
        }

    def _validate_unchained_prefix(self, events: list[tuple[int, dict[str, Any], int]]) -> int:
        legacy_count = 0
        for _, event, _ in events:
            if "chain_hash" in event:
                break
            legacy_count += 1
        for line_no, event, _ in events[legacy_count:]:
            if "chain_hash" not in event:
                raise RuntimeError(
                    f"unchained event after chained prefix at seq {event.get('seq')} (line {line_no}) in {self.path}"
                )
        return legacy_count

    def _validate_chain(
        self,
        records: list[tuple[int, dict[str, Any], int]],
        meta: dict[str, Any] | None,
    ) -> tuple[str, str | None, int | None]:
        chain = GENESIS_CHAIN_HASH
        append_meta = meta.get("append") if meta else None
        target_sequence = append_meta.get("sequence") if append_meta else None
        chain_at_target: str | None = GENESIS_CHAIN_HASH if target_sequence == 0 else None
        bytes_at_target: int | None = 0 if target_sequence == 0 else None
        for line_no, record, end_offset in records:
            if record.get("type") == JOURNAL_MIGRATION_TYPE:
                marker_chain = record.get("chain_hash")
                if not isinstance(marker_chain, str) or not _constant_time_equal(marker_chain, chain):
                    raise RuntimeError(f"journal migration marker chain mismatch at line {line_no} in {self.path}")
                continue
            expected = _chain_advance(chain, _event_core(record))
            if "chain_hash" in record:
                supplied = record["chain_hash"]
                if not isinstance(supplied, str) or not _constant_time_equal(supplied, expected):
                    raise RuntimeError(f"event chain mismatch at seq {record['seq']} in {self.path}")
            chain = expected
            if target_sequence is not None and record["seq"] == target_sequence:
                chain_at_target = chain
                bytes_at_target = end_offset
        return chain, chain_at_target, bytes_at_target

    def _read_meta(self) -> dict[str, Any] | None:
        path = self.meta_path
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RuntimeError(f"invalid journal metadata in {path}: {error}") from error
        if not isinstance(raw, dict) or not _is_int(raw.get("schema_version")):
            raise RuntimeError(f"invalid journal metadata in {path}: expected a versioned object")
        version = int(raw["schema_version"])
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"unsupported journal metadata schema version {version} in {path}")
        data = raw.get("data")
        if not isinstance(data, dict):
            raise RuntimeError(f"invalid journal metadata in {path}: missing data object")
        migration = data.get("migration")
        if migration is not None:
            if not isinstance(migration, dict):
                raise RuntimeError(f"invalid journal metadata in {path}: malformed migration record")
            if (
                not _is_int(migration.get("legacy_count"))
                or migration.get("legacy_count", -1) < 0
                or not isinstance(migration.get("legacy_sha256"), str)
                or not isinstance(migration.get("chain_hash"), str)
            ):
                raise RuntimeError(f"invalid journal metadata in {path}: malformed migration record")
        append = data.get("append")
        if append is not None:
            if not isinstance(append, dict):
                raise RuntimeError(f"invalid journal metadata in {path}: malformed append record")
            if (
                not _is_int(append.get("sequence"))
                or append.get("sequence", -1) < 0
                or not isinstance(append.get("chain_hash"), str)
                or not _is_int(append.get("event_bytes"))
                or append.get("event_bytes", -1) < 0
            ):
                raise RuntimeError(f"invalid journal metadata in {path}: malformed append record")
        return data

    def _check_meta_migration(
        self,
        meta: dict[str, Any] | None,
        marker_info: dict[str, Any] | None,
    ) -> None:
        if meta is None:
            return
        recorded = meta.get("migration")
        if recorded is None:
            if marker_info is not None:
                raise RuntimeError(
                    f"journal migration marker is not recorded in {self.meta_path}: "
                    "refusing a possibly downgraded journal"
                )
            return
        if marker_info is None:
            raise RuntimeError(
                f"journal migration metadata exists in {self.meta_path} but the journal has no "
                "migration marker: refusing legacy downgrade or replacement"
            )
        for key in ("legacy_count", "legacy_sha256", "chain_hash"):
            if recorded.get(key) != marker_info[key]:
                raise RuntimeError(
                    f"journal migration metadata mismatch in {self.meta_path}: "
                    "legacy prefix or migration marker was replaced"
                )

    def _check_meta_append(
        self,
        meta: dict[str, Any] | None,
        chain_at_target: str | None,
        bytes_at_target: int | None,
    ) -> None:
        if not meta:
            return
        append = meta.get("append")
        if append is None:
            return
        target_sequence = int(append["sequence"])
        if target_sequence > self.sequence:
            raise RuntimeError(
                f"journal truncation detected in {self.path}: metadata records seq "
                f"{target_sequence} but the journal ends at seq {self.sequence}"
            )
        if chain_at_target is None or bytes_at_target is None:
            raise RuntimeError(
                f"journal truncation detected in {self.path}: metadata records seq "
                f"{target_sequence} which is missing from the journal"
            )
        if not _constant_time_equal(chain_at_target, append["chain_hash"]) or bytes_at_target != append["event_bytes"]:
            raise RuntimeError(
                f"journal truncation or replacement detected in {self.path}: "
                f"valid prefix at seq {target_sequence} does not match append metadata"
            )

    def _migrate_legacy(self, raw: bytes, legacy_count: int, chain: str) -> None:
        legacy_events = self.events[:legacy_count]
        legacy_sha256 = _legacy_digest(legacy_events)
        current_bytes = self.current_bytes
        marker = {
            "v": 1,
            "schema": SCHEMA_VERSION,
            "type": JOURNAL_MIGRATION_TYPE,
            "ts": now_ms(),
            "legacy_count": legacy_count,
            "legacy_sha256": legacy_sha256,
            "chain_hash": chain,
        }
        separator = b"" if not raw or raw.endswith(b"\n") else b"\n"
        encoded = separator + canonical(marker).encode("utf-8") + b"\n"
        try:
            _append_private(self.path, encoded)
        except Exception as error:
            self._failed = True
            self._failure = str(error)
            with contextlib.suppress(OSError), self.path.open("r+b") as handle:
                handle.truncate(current_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            raise RuntimeError(f"journal append failed; restart required: {error}") from error
        self._digest.update(encoded)
        self._migration = {
            "legacy_count": legacy_count,
            "legacy_sha256": legacy_sha256,
            "chain_hash": chain,
        }
        self._write_meta()

    def _write_meta(self) -> None:
        data = {
            "migration": self._migration,
            "append": {
                "sequence": self.sequence,
                "chain_hash": self.chain_hash,
                "event_bytes": self._event_bytes,
                "bytes": self.byte_size,
            },
        }
        payload = json.dumps({"schema_version": SCHEMA_VERSION, "data": data}, indent=1, sort_keys=True)
        _write_atomic_0600(self.meta_path, payload)

    def _write_meta_after_append(self) -> None:
        """The journal is already durable, so a sidecar failure is a warning.

        Raising here would make callers retry an append that is already in the
        journal, duplicating events and outbox effects. Keep serving from the
        durable journal and let the next successful append or restart roll the
        sidecar forward.
        """
        try:
            self._write_meta()
        except Exception as error:
            self._meta_healthy = False
            self._meta_warning = f"journal metadata write failed after durable append: {error}"
        else:
            self._meta_healthy = True
            self._meta_warning = None

    def _ends_with_newline(self) -> bool:
        if self.byte_size == 0:
            return True
        with self.path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            return handle.read(1) == b"\n"

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def failure(self) -> str | None:
        return self._failure

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self._failed:
            raise RuntimeError(f"journal is unavailable after an append failure: {self._failure}")
        sequence = self.sequence + 1
        core = {
            "v": 1,
            "schema": SCHEMA_VERSION,
            "type": "event",
            "event": event_type,
            "seq": sequence,
            "ts": now_ms(),
            "payload": payload,
        }
        chain_hash = _chain_advance(self.chain_hash, core)
        event = {**core, "chain_hash": chain_hash}
        encoded_event = canonical(event).encode("utf-8")
        if len(encoded_event) > MAX_EVENT_BYTES:
            raise ValueError("event exceeds the replay page budget")
        separator = b"" if self._ends_with_newline() else b"\n"
        encoded = separator + encoded_event + b"\n"
        current_bytes = self.byte_size
        if self.max_bytes is not None and current_bytes + len(encoded) > self.max_bytes:
            raise JournalQuotaExceeded(self.path, current_bytes, len(encoded), self.max_bytes)
        _append_private(self.path, encoded)
        self._digest.update(encoded)
        self._raw_spans[sequence] = (current_bytes + len(separator), len(encoded_event))
        self._event_types[sequence] = event_type
        self.events.append(event)
        self.sequence = sequence
        self.chain_hash = chain_hash
        self._event_bytes = current_bytes + len(separator) + len(encoded_event)
        self._write_meta_after_append()
        return event

    async def append_async(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.append(event_type, payload)

    def iter_events(self, types: set[str] | None = None):
        if types is None:
            yield from self.events
            return
        for sequence in range(1, len(self.events) + 1):
            if self._event_types.get(sequence) in types:
                yield self.events[sequence - 1]

    def since(self, sequence: int) -> list[dict[str, Any]]:
        return self.events[sequence:]

    def page(self, sequence: int, limit: int, byte_budget: int) -> tuple[list[dict[str, Any]], int, bool]:
        """Return one gapless page without rescanning or copying the whole journal."""
        batch: list[dict[str, Any]] = []
        encoded_bytes = 0
        for index in range(sequence, len(self.events)):
            if len(batch) >= limit:
                break
            span = self._raw_spans.get(index + 1)
            size = span[1] if span is not None else len(canonical(self.events[index]).encode("utf-8"))
            if batch and encoded_bytes + size > byte_budget:
                break
            if not batch and size > byte_budget:
                raise ValueError("event exceeds the replay page budget")
            batch.append(self.events[index])
            encoded_bytes += size
        next_since = int(batch[-1]["seq"]) if batch else sequence
        return batch, next_since, sequence + len(batch) < len(self.events)

    def page_encoded(self, sequence: int, limit: int, byte_budget: int) -> tuple[list[str], int, bool]:
        """Return canonical event lines for a replay frame without re-serializing."""
        batch: list[str] = []
        encoded_bytes = 0
        with self.path.open("rb") as handle:
            for index in range(sequence, len(self.events)):
                if len(batch) >= limit:
                    break
                span = self._raw_spans.get(index + 1)
                if span is None:
                    raw = canonical(self.events[index])
                else:
                    handle.seek(span[0])
                    raw = handle.read(span[1]).decode("utf-8")
                size = len(raw.encode("utf-8"))
                if batch and encoded_bytes + size > byte_budget:
                    break
                if not batch and size > byte_budget:
                    raise ValueError("event exceeds the replay page budget")
                batch.append(raw)
                encoded_bytes += size
        next_since = sequence + len(batch)
        return batch, next_since, sequence + len(batch) < len(self.events)

    def sha256(self) -> str | None:
        if not self.path.exists():
            return None
        return self._digest.hexdigest()


class HostIdentity:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                self.value = json.loads(path.read_text())
            except ValueError:
                self.value = {}
        else:
            self.value = {}
        _, data = read_versioned(path)
        if isinstance(data, dict):
            self.value = data
        if not isinstance(self.value.get("host_id"), str):
            self.value = {"host_id": new_id(), "created_at_ms": now_ms()}
            self._write()

    def _write(self) -> None:
        write_versioned(self.path, self.value)

    @property
    def host_id(self) -> str:
        return str(self.value["host_id"])


class SessionStore:
    """Persist only hashes of resume tokens, never the token itself."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, dict[str, Any]] = {}
        _, data = read_versioned(path)
        if isinstance(data, dict):
            self.sessions = data

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def create(self, client_id: str, owner: str) -> str:
        token = secrets.token_urlsafe(32)
        now = now_ms()
        self.sessions[client_id] = {
            "token_sha256": self._hash(token),
            "owner": owner,
            "created_at_ms": now,
            "last_seen_at_ms": now,
            "expires_at_ms": now + SESSION_ABSOLUTE_TTL_MS,
            "idle_expires_at_ms": now + SESSION_IDLE_TTL_MS,
            "rotated_at_ms": now,
        }
        self._write()
        return token

    def verify(self, client_id: str, token: str) -> bool:
        session = self.sessions.get(client_id)
        if not session:
            return False
        now = now_ms()
        if now >= int(session.get("expires_at_ms", 0)) or now >= int(session.get("idle_expires_at_ms", 0)):
            self.sessions.pop(client_id, None)
            self._write()
            return False
        token_hash = self._hash(token)
        current_hash = str(session.get("token_sha256", ""))
        valid_current = secrets.compare_digest(current_hash, token_hash)
        previous_hash = session.get("previous_token_sha256")
        previous_expires_at_ms = session.get("previous_expires_at_ms", session.get("previous_token_expires_at_ms", 0))
        valid_previous = (
            isinstance(previous_hash, str)
            and _is_int(previous_expires_at_ms)
            and now < int(previous_expires_at_ms)
            and secrets.compare_digest(previous_hash, token_hash)
        )
        if not (valid_current or valid_previous):
            return False
        session["last_seen_at_ms"] = now
        session["idle_expires_at_ms"] = now + SESSION_IDLE_TTL_MS
        self._write()
        return True

    def rotate(self, client_id: str) -> str:
        session = self.sessions.get(client_id)
        if session is None:
            raise ValueError("unknown session")
        token = secrets.token_urlsafe(32)
        now = now_ms()
        current_hash = session.get("token_sha256")
        if isinstance(current_hash, str):
            previous_expires_at_ms = now + SESSION_ROTATION_GRACE_MS
            session["previous_token_sha256"] = current_hash
            session["previous_expires_at_ms"] = previous_expires_at_ms
            session["previous_token_expires_at_ms"] = previous_expires_at_ms
        session["token_sha256"] = self._hash(token)
        session["rotated_at_ms"] = now
        session["last_seen_at_ms"] = now
        session["idle_expires_at_ms"] = now + SESSION_IDLE_TTL_MS
        self._write()
        return token

    def revoke(self, client_id: str) -> None:
        self.sessions.pop(client_id, None)
        self._write()

    def _write(self) -> None:
        write_versioned(self.path, self.sessions)
