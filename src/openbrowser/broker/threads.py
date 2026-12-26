"""Durable thread and message projections for the workspace."""

from __future__ import annotations

import hashlib
from typing import Any

from .protocol import canonical, new_id, now_ms

MAX_MESSAGE_CONTENT_CHARS = 262144 + 4096
MAX_MESSAGE_CONTENT_BYTES = MAX_MESSAGE_CONTENT_CHARS
CONTENT_LIMIT = MAX_MESSAGE_CONTENT_CHARS
MAX_CONTENT_CHARS = MAX_MESSAGE_CONTENT_CHARS
MAX_MESSAGE_JSON_BYTES = 384 * 1024
MAX_THREAD_FIELD_CHARS = 1024
MAX_THREAD_JSON_BYTES = 64 * 1024


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


class ThreadStore:
    def __init__(self, events, emit=None, redactor=None) -> None:
        self.events = events
        self.emit = emit or events.append_async
        self.redactor = redactor
        self.threads: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.import_keys: set[str] = set()
        for event in events.iter_events({"thread.created", "thread.updated", "thread.message", "thread.deleted"}):
            self._apply(event)
        self._rebuild_import_keys()

    def _redacted(self, value: Any) -> Any:
        return self.redactor.value(value) if self.redactor is not None else value

    def _json_bytes(self, value: Any) -> int:
        """Serialized size after redaction, matching the RPC response encoding."""
        return len(canonical(self._redacted(value)).encode("utf-8"))

    def _apply(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        payload = event.get("payload", {})
        if kind == "thread.created":
            thread = payload.get("thread")
            if isinstance(thread, dict) and isinstance(thread.get("thread_id"), str):
                self.threads[thread["thread_id"]] = thread
                self.messages.setdefault(thread["thread_id"], [])
        elif kind == "thread.updated":
            thread_id = payload.get("thread_id")
            patch = payload.get("patch", {})
            if thread_id in self.threads and isinstance(patch, dict):
                self.threads[thread_id].update(patch)
        elif kind == "thread.message":
            thread_id = payload.get("thread_id")
            message = payload.get("message")
            if isinstance(message, dict):
                self.messages.setdefault(thread_id, []).append(message)
                metadata = _mapping(message.get("metadata"))
                imported = _mapping(metadata.get("import"))
                import_key = imported.get("key")
                if isinstance(import_key, str):
                    self.import_keys.add(import_key)
                if thread_id in self.threads:
                    self.threads[thread_id]["updated_at_ms"] = message.get("ts", now_ms())
        elif kind == "thread.deleted":
            thread_id = payload.get("thread_id")
            self.threads.pop(thread_id, None)
            self.messages.pop(thread_id, None)

    @staticmethod
    def imported_thread_id(source: str, session_id: str) -> str:
        digest = hashlib.sha256(f"{source}:{session_id}".encode()).hexdigest()
        return f"imp-{digest[:24]}"

    @staticmethod
    def imported_message_id(thread_id: str, import_key: str) -> str:
        digest = hashlib.sha256(f"{thread_id}:{import_key}".encode()).hexdigest()
        return f"impm-{digest[:32]}"

    def build_imported_thread(self, payload: dict[str, Any]) -> dict[str, Any]:
        source = str(payload.get("source") or "")
        session_id = str(payload.get("session_id") or "")
        if not source or not session_id:
            raise ValueError("imported thread requires source and session_id")
        thread_id = self.imported_thread_id(source, session_id)
        raw_source_ts = payload.get("source_ts")
        source_ts = (
            int(raw_source_ts)
            if isinstance(raw_source_ts, (int, float)) and not isinstance(raw_source_ts, bool)
            else now_ms()
        )
        return {
            "thread_id": thread_id,
            "title": str(payload.get("title") or "Imported session")[:200],
            "project": str(payload.get("project") or "")[:1000],
            "branch": str(payload.get("branch") or "")[:200],
            "worktree": "",
            "pr_url": "",
            "harness_id": source,
            "model_id": str(payload.get("model_id") or "")[:200],
            "effort_id": "",
            "permission_mode": "supervised",
            "status": "settled",
            "pinned": False,
            "snoozed_until_ms": None,
            "archived": False,
            "created_at_ms": source_ts,
            "updated_at_ms": source_ts,
            "imported": {
                "source": source,
                "session_id": session_id,
                "group_id": str(payload.get("group_id") or session_id)[:200],
                "source_path": str(payload.get("source_path") or "")[:1000],
            },
        }

    async def import_thread(self, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Create a deterministic thread for an imported harness session."""
        thread = self.build_imported_thread(payload)
        if self._json_bytes(thread) > MAX_THREAD_JSON_BYTES:
            raise ValueError("imported thread metadata exceeds the thread budget")
        thread_id = thread["thread_id"]
        existing = self.threads.get(thread_id)
        if existing is not None:
            return existing, False
        event = await self.emit("thread.created", {"thread": thread})
        stored = event.get("payload", {}).get("thread", thread) if isinstance(event, dict) else thread
        self.threads[stored["thread_id"]] = stored
        self.messages.setdefault(stored["thread_id"], [])
        return stored, True

    async def import_message(self, thread_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Append an imported message once, preserving source timestamps."""
        if thread_id not in self.threads:
            raise ValueError("unknown thread")
        metadata = _mapping(payload.get("metadata"))
        imported = _mapping(metadata.get("import"))
        import_key = imported.get("key")
        if not isinstance(import_key, str) or not import_key:
            raise ValueError("imported message requires an import key")
        if import_key in self.import_keys:
            return None
        content = str(payload.get("content") or "")
        if not content.strip():
            raise ValueError("message content is required")
        if len(content) > MAX_MESSAGE_CONTENT_CHARS:
            raise ValueError("imported message exceeds the character limit")
        if len(content.encode("utf-8")) > MAX_MESSAGE_CONTENT_BYTES:
            raise ValueError("imported message exceeds the byte limit")
        raw_ts = payload.get("ts")
        message = {
            "message_id": self.imported_message_id(thread_id, import_key),
            "thread_id": thread_id,
            "role": str(payload.get("role") or "user"),
            "kind": str(payload.get("kind") or "chat"),
            "content": content,
            "metadata": metadata,
            "ts": (int(raw_ts) if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) else now_ms()),
        }
        if self._json_bytes(message) > MAX_MESSAGE_JSON_BYTES:
            raise ValueError("imported message exceeds the serialized JSON budget")
        event = await self.emit("thread.message", {"thread_id": thread_id, "message": message})
        stored = event.get("payload", {}).get("message", message) if isinstance(event, dict) else message
        self.messages.setdefault(thread_id, []).append(stored)
        self.import_keys.add(import_key)
        self.threads[thread_id]["updated_at_ms"] = stored["ts"]
        return stored

    async def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        title = str(payload.get("title") or "New thread").strip()[:200]
        if not title:
            raise ValueError("thread title is required")
        thread = {
            "thread_id": new_id(),
            "title": title,
            "project": str(payload.get("project") or "")[:MAX_THREAD_FIELD_CHARS],
            "branch": str(payload.get("branch") or "")[:MAX_THREAD_FIELD_CHARS],
            "worktree": str(payload.get("worktree") or "")[:MAX_THREAD_FIELD_CHARS],
            "pr_url": str(payload.get("pr_url") or "")[:MAX_THREAD_FIELD_CHARS],
            "harness_id": str(payload.get("harness_id") or "")[:MAX_THREAD_FIELD_CHARS],
            "profile_id": str(payload.get("profile_id") or "")[:MAX_THREAD_FIELD_CHARS],
            "model_id": str(payload.get("model_id") or "")[:MAX_THREAD_FIELD_CHARS],
            "effort_id": str(payload.get("effort_id") or "")[:MAX_THREAD_FIELD_CHARS],
            "permission_mode": str(payload.get("permission_mode") or "supervised")[:MAX_THREAD_FIELD_CHARS],
            "status": "active",
            "pinned": False,
            "snoozed_until_ms": None,
            "archived": False,
            "created_at_ms": now_ms(),
            "updated_at_ms": now_ms(),
        }
        if self._json_bytes(thread) > MAX_THREAD_JSON_BYTES:
            raise ValueError("thread metadata exceeds the thread budget")
        event = await self.emit("thread.created", {"thread": thread})
        stored = event.get("payload", {}).get("thread", thread) if isinstance(event, dict) else thread
        self.threads[stored["thread_id"]] = stored
        self.messages[stored["thread_id"]] = []
        return stored

    async def update(self, thread_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        thread = self.threads.get(thread_id)
        if thread is None:
            raise ValueError("unknown thread")
        allowed = {
            "title",
            "pinned",
            "status",
            "snoozed_until_ms",
            "archived",
            "pr_url",
            "branch",
            "worktree",
            "project",
            "harness_id",
            "profile_id",
            "model_id",
            "effort_id",
            "permission_mode",
        }
        clean = {key: value for key, value in patch.items() if key in allowed}
        for key in (
            "title",
            "project",
            "branch",
            "worktree",
            "pr_url",
            "harness_id",
            "profile_id",
            "model_id",
            "effort_id",
            "permission_mode",
        ):
            if key in clean and isinstance(clean[key], str):
                clean[key] = clean[key][:MAX_THREAD_FIELD_CHARS]
        if "status" in clean and clean["status"] not in ("active", "working", "settled", "snoozed", "archived"):
            raise ValueError("invalid thread status")
        if self._json_bytes({**thread, **clean}) > MAX_THREAD_JSON_BYTES:
            raise ValueError("thread metadata exceeds the thread budget")
        clean["updated_at_ms"] = now_ms()
        event = await self.emit("thread.updated", {"thread_id": thread_id, "patch": clean})
        stored = event.get("payload", {}).get("patch", clean) if isinstance(event, dict) else clean
        thread.update(stored)
        return thread

    async def append_message(self, thread_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if thread_id not in self.threads:
            raise ValueError("unknown thread")
        content = str(payload.get("content") or "")
        if not content.strip():
            raise ValueError("message content is required")
        if len(content) > MAX_MESSAGE_CONTENT_CHARS:
            raise ValueError(
                f"message content too large: exceeds the {MAX_MESSAGE_CONTENT_CHARS}-character limit "
                "(256 KiB plus metadata)"
            )
        if len(content.encode("utf-8")) > MAX_MESSAGE_CONTENT_BYTES:
            raise ValueError("message content exceeds the 256 KiB UTF-8 byte limit")
        message = {
            "message_id": new_id(),
            "thread_id": thread_id,
            "role": str(payload.get("role") or "user"),
            "kind": str(payload.get("kind") or "chat"),
            "content": content,
            "metadata": payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
            "ts": now_ms(),
        }
        if self._json_bytes(message) > MAX_MESSAGE_JSON_BYTES:
            raise ValueError("message exceeds the serialized JSON budget")
        event = await self.emit("thread.message", {"thread_id": thread_id, "message": message})
        stored = event.get("payload", {}).get("message", message) if isinstance(event, dict) else message
        self.messages.setdefault(thread_id, []).append(stored)
        self.threads[thread_id]["updated_at_ms"] = stored["ts"]
        return stored

    def _rebuild_import_keys(self) -> None:
        keys: set[str] = set()
        for messages in self.messages.values():
            for message in messages:
                metadata = _mapping(message.get("metadata"))
                imported = _mapping(metadata.get("import"))
                import_key = imported.get("key")
                if isinstance(import_key, str):
                    keys.add(import_key)
        self.import_keys = keys

    def imported_threads(self, source: str | None = None) -> list[dict[str, Any]]:
        result = []
        for thread in self.threads.values():
            imported = thread.get("imported") if isinstance(thread.get("imported"), dict) else {}
            if imported and (source is None or imported.get("source") == source):
                result.append(thread)
        return result

    def _journal_imported_thread_ids(self, source: str) -> list[str]:
        """Return imported thread ids that are live in the journal for source."""
        live: dict[str, bool] = {}
        for event in self.events.iter_events({"thread.created", "thread.deleted"}):
            kind = event.get("event")
            payload = event.get("payload")
            if not isinstance(payload, dict):
                continue
            if kind == "thread.created":
                thread = payload.get("thread")
                if not isinstance(thread, dict):
                    continue
                imported = thread.get("imported")
                if not isinstance(imported, dict) or imported.get("source") != source:
                    continue
                thread_id = thread.get("thread_id")
                if isinstance(thread_id, str):
                    live[thread_id] = True
            elif kind == "thread.deleted":
                thread_id = payload.get("thread_id")
                if isinstance(thread_id, str):
                    live.pop(thread_id, None)
        return sorted(live)

    async def delete_imported(self, source: str | None = None) -> dict[str, Any]:
        targets = self.imported_threads(source)
        thread_ids: list[str] = []
        thread_sources: dict[str, Any] = {}
        for thread in targets:
            thread_id = str(thread["thread_id"])
            if thread_id not in thread_sources:
                thread_ids.append(thread_id)
            thread_sources[thread_id] = thread.get("imported", {}).get("source")
        if source is not None:
            for thread_id in self._journal_imported_thread_ids(source):
                if thread_id not in thread_sources:
                    thread_ids.append(thread_id)
                    thread_sources[thread_id] = source
        for thread_id in thread_ids:
            await self.emit(
                "thread.deleted",
                {"thread_id": thread_id, "source": thread_sources[thread_id]},
            )
            self.threads.pop(thread_id, None)
            self.messages.pop(thread_id, None)
        self._rebuild_import_keys()
        return {"deleted": len(thread_ids), "thread_ids": thread_ids}

    def list(self) -> list[dict[str, Any]]:
        return sorted(
            self.threads.values(), key=lambda item: (not item.get("pinned", False), -int(item.get("updated_at_ms", 0)))
        )

    def get(
        self,
        thread_id: str,
        message_limit: int = 100,
        before_ts: int | None = None,
        before_index: int | None = None,
        byte_budget: int = 512 * 1024,
    ) -> dict[str, Any]:
        thread = self.threads.get(thread_id)
        if thread is None:
            raise ValueError("unknown thread")
        messages = self.messages.get(thread_id, [])
        if before_index is not None:
            messages = messages[: max(0, int(before_index))]
        elif before_ts is not None:
            messages = [message for message in messages if int(message.get("ts", 0)) < before_ts]
        limit = min(max(int(message_limit), 1), 500)
        page: list[dict[str, Any]] = []
        encoded_bytes = 0
        for message in reversed(messages):
            size = len(canonical(message).encode("utf-8"))
            if page and (len(page) >= limit or encoded_bytes + size > byte_budget):
                break
            if not page and size > byte_budget:
                raise ValueError("message exceeds the thread page budget")
            page.append(message)
            encoded_bytes += size
        page.reverse()
        start_index = len(messages) - len(page)
        has_more = start_index > 0
        return {
            **thread,
            "messages": page,
            "has_more": has_more,
            "next_before_ts": page[0].get("ts") if has_more and page else None,
            "next_before_index": start_index if has_more else None,
        }

    def search(self, query: str) -> list[dict[str, Any]]:
        needle = query.strip().lower()
        if not needle:
            return self.list()
        results = []
        for thread in self.threads.values():
            fields = [
                thread.get("title", ""),
                thread.get("branch", ""),
                thread.get("pr_url", ""),
                thread.get("project", ""),
            ]
            matching_messages = [
                message
                for message in self.messages.get(thread["thread_id"], [])
                if needle in message.get("content", "").lower()
            ]
            if any(needle in str(value).lower() for value in fields) or matching_messages:
                results.append({**thread, "matching_messages": matching_messages[-5:]})
        return sorted(results, key=lambda item: -int(item.get("updated_at_ms", 0)))
