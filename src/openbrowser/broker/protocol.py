"""Wire protocol helpers for the extension broker."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Any

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 1024 * 1024
EVENT_PAGE_BYTES = MAX_MESSAGE_BYTES - 65536
MAX_EVENT_BYTES = EVENT_PAGE_BYTES - 4096


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def new_id() -> str:
    return str(uuid.uuid4())


def now_ms() -> int:
    return int(time.time() * 1000)


def response(message_type: str, request_id: str | None, payload: dict[str, Any]) -> dict[str, Any]:
    return {"v": PROTOCOL_VERSION, "type": f"{message_type}.ok", "id": request_id, "payload": payload}


def raw_response(
    message_type: str,
    request_id: str | None,
    payload: dict[str, Any],
    raw_events: list[str],
) -> str:
    """Build a response with pre-serialized event objects, preserving canonical bytes."""
    parts = [f"{json.dumps(key)}:{canonical(value)}" for key, value in payload.items()]
    parts.append(f'"events":[{",".join(raw_events)}]')
    return (
        f'{{"v":{PROTOCOL_VERSION},"type":{json.dumps(message_type + ".ok")},'
        f'"id":{json.dumps(request_id)},"payload":{{{",".join(parts)}}}}}'
    )


def error_response(
    message_type: str,
    request_id: str | None,
    error: str,
    code: str = "request_failed",
    retry_after_ms: int | None = None,
) -> dict[str, Any]:
    payload = {
        "v": PROTOCOL_VERSION,
        "type": f"{message_type}.error",
        "id": request_id,
        "error": str(error)[:2000],
        "code": code,
    }
    if retry_after_ms is not None:
        payload["retry_after_ms"] = retry_after_ms
    return payload
