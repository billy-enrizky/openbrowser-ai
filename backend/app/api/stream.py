"""SSE streaming API for real-time task events.

Replaces WebSocket for production where API Gateway HTTP API
does not support WebSocket protocol upgrade.

Flow:
  1. POST /api/v1/tasks/start  -> creates task, returns {task_id}
  2. GET  /api/v1/tasks/{task_id}/stream  -> SSE event stream
  3. POST /api/v1/tasks/{task_id}/cancel  -> cancel running task
"""

import asyncio
import json
import logging
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.api.deps import principal_to_identity
from app.core.auth import AuthPrincipal, get_current_user, verify_token_string
from app.core.config import settings
from app.db.session import get_session_factory, is_database_configured
from app.models.schemas import (
    CreateTaskRequest,
    FileAttachment,
    WSLogData,
    WSOutputData,
    WSScreenshotData,
    WSTaskCompletedData,
    WSVncInfoData,
)
from app.services.agent_service import agent_manager
from app.services.chat_service import ChatService
from app.services.event_buffer import event_buffer
from app.services.task_terminal import (
    cancellation_display_content,
    classify_task_terminal,
)
from app.websocket.handler import (
    _persist_assistant_message,
    _persist_task_user_message,
    _principal_to_identity,
)

logger = logging.getLogger(__name__)


async def _load_conversation_history(
    principal: AuthPrincipal | None,
    conversation_id: str | None,
    max_messages: int = 20,
) -> str:
    """Load previous messages from the conversation and format as context.

    Returns a string like:
        Previous conversation:
        User: search for flights to tokyo
        Assistant: I found several flights...
        User: now check hotels

    Returns empty string if no history is available.
    """
    if not conversation_id or not is_database_configured():
        return ""

    try:
        session_factory = get_session_factory()
        async with session_factory() as db:
            service = ChatService(db)
            sub, email, username = _principal_to_identity(principal)
            user = await service.ensure_user(cognito_sub=sub, email=email, username=username)
            conversation = await service.get_conversation(
                user=user, conversation_id=conversation_id
            )
            if conversation is None:
                return ""

            messages = await service.get_messages(
                user=user, conversation_id=conversation_id, limit=max_messages
            )
            if not messages:
                return ""

            lines = ["Previous conversation:"]
            for msg in messages:
                role_label = "User" if msg.role == "user" else "Assistant"
                # Truncate very long messages to avoid blowing up the prompt
                content = msg.content
                if len(content) > 500:
                    content = content[:500] + "..."
                lines.append(f"{role_label}: {content}")

            return "\n".join(lines)
    except Exception as e:
        logger.warning("Failed to load conversation history: %s", e)
        return ""

router = APIRouter()


def _session_owner(session: Any) -> str:
    """Return the owner recorded on a task session."""
    return getattr(session, "owner", "anonymous-local-user")


def _owner_matches(principal: AuthPrincipal | None, session: Any) -> bool:
    """Return True when the caller owns the task session."""
    return principal_to_identity(principal)[0] == _session_owner(session)


# ---------------------------------------------------------------------------
# POST /api/v1/tasks/start
# ---------------------------------------------------------------------------

@router.post("/tasks/start")
async def start_task(
    req: CreateTaskRequest,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Start a new agent task and return its ID.

    The caller should then open an SSE stream on
    ``GET /api/v1/tasks/{task_id}/stream`` to receive real-time events.
    """
    task_id = str(uuid4())
    conversation_id = req.conversation_id

    # ---- build callbacks that push to the event buffer ----

    def on_step(step_data: dict[str, Any]):
        event_buffer.push(task_id, "step_update", step_data)

    def on_output(content: str, is_final: bool):
        event_buffer.push(
            task_id,
            "output",
            WSOutputData(content=content, is_final=is_final).model_dump(),
        )

    def on_screenshot(screenshot_base64: str | None, step_number: int):
        if screenshot_base64:
            event_buffer.push(
                task_id,
                "screenshot",
                WSScreenshotData(
                    base64=screenshot_base64, step_number=step_number
                ).model_dump(),
            )

    def on_thinking(thinking: str):
        event_buffer.push(task_id, "thinking", {"thinking": thinking})

    def on_error(error: str):
        event_buffer.push(task_id, "error", {"error": error})

    def on_log(
        level: str,
        message_text: str,
        source: str | None = None,
        step_number: int | None = None,
    ):
        event_buffer.push(
            task_id,
            "log",
            WSLogData(
                level=level,
                message=message_text,
                source=source,
                step_number=step_number,
            ).model_dump(),
        )

    def on_vnc_info(vnc_data: dict[str, Any]):
        event_buffer.push(
            task_id,
            "vnc_info",
            WSVncInfoData(**vnc_data).model_dump(),
        )

    # ---- load conversation history for context ----

    task_with_context = req.task
    if conversation_id:
        history = await _load_conversation_history(principal, conversation_id)
        if history:
            task_with_context = f"{history}\n\nCurrent request:\n{req.task}"

    # ---- create session ----

    session = await agent_manager.create_session_with_id(
        task_id=task_id,
        task=task_with_context,
        agent_type=req.agent_type.value,
        max_steps=req.max_steps,
        use_vision=req.use_vision,
        llm_model=req.llm_model,
        use_current_browser=req.use_current_browser,
        on_step_callback=on_step,
        on_output_callback=on_output,
        on_screenshot_callback=on_screenshot,
        on_thinking_callback=on_thinking,
        on_error_callback=on_error,
        on_log_callback=on_log,
        on_vnc_info_callback=on_vnc_info,
        owner=principal_to_identity(principal)[0],
    )

    # ---- persist user message ----
    try:
        conversation_id = await _persist_task_user_message(
            principal=principal,
            task_id=task_id,
            task=req.task,
            conversation_id=conversation_id,
        )
    except Exception as persistence_error:
        logger.exception("Failed to persist start_task message: %s", persistence_error)

    # Push the initial "task_started" event (include conversation_id)
    event_buffer.push(
        task_id,
        "task_started",
        {
            "task": req.task,
            "agent_type": req.agent_type.value,
            "conversation_id": conversation_id,
        },
    )

    # Run agent in background
    asyncio.create_task(
        _run_agent(session, principal=principal, conversation_id=conversation_id)
    )

    return {"task_id": task_id}


async def _run_agent(
    session,
    principal: AuthPrincipal | None = None,
    conversation_id: str | None = None,
) -> None:
    """Run the agent task and push completion/failure events."""
    task_id = session.task_id
    try:
        result = await session.start()

        # Convert attachments
        raw_attachments = result.get("attachments", [])
        attachments = []
        for att in raw_attachments:
            if isinstance(att, dict):
                attachments.append(
                    FileAttachment(
                        name=att.get("name", "file"),
                        content=att.get("content"),
                        url=att.get("url"),
                        type=att.get("type"),
                        mime_type=att.get("mime_type"),
                        size=att.get("size"),
                    ).model_dump()
                )
            elif isinstance(att, str):
                attachments.append(
                    FileAttachment(name=att.split("/")[-1], url=att).model_dump()
                )

        task_metadata = {
            "success": result.get("success", False),
            "total_steps": result.get("total_steps", 0),
            "duration_seconds": result.get("duration_seconds", 0),
            "phase": result.get("phase"),
            "terminal_phase": result.get("terminal_phase"),
            "terminal_reason": result.get("terminal_reason"),
            "attachments": attachments,
        }
        terminal = classify_task_terminal(result)
        content = terminal.content
        persisted_content = (
            cancellation_display_content(content) if terminal.kind == "cancelled" else content
        )
        if terminal.kind == "cancelled":
            event_buffer.push(task_id, "task_cancelled", {"reason": content})
            task_metadata = {**task_metadata, "cancelled": True}
        elif terminal.kind == "failed":
            event_buffer.push(task_id, "task_failed", {"error": content})
            task_metadata = {**task_metadata, "is_error": True}
        else:
            event_buffer.push(
                task_id,
                "task_completed",
                WSTaskCompletedData(
                    result=terminal.content,
                    success=bool(result.get("success", False)),
                    total_steps=result.get("total_steps", 0),
                    duration_seconds=result.get("duration_seconds", 0),
                    attachments=[FileAttachment(**a) for a in attachments],
                ).model_dump(),
            )

        try:
            await _persist_assistant_message(
                principal=principal,
                task_id=task_id,
                conversation_id=conversation_id,
                content=persisted_content,
                metadata=task_metadata,
            )
        except Exception as persistence_error:
            logger.exception("Failed to persist task result: %s", persistence_error)

    except asyncio.CancelledError:
        event_buffer.push(
            task_id, "task_cancelled", {"reason": "Task was cancelled"}
        )
        try:
            await _persist_assistant_message(
                principal=principal,
                task_id=task_id,
                conversation_id=conversation_id,
                content="Task was cancelled",
                metadata={"cancelled": True},
            )
        except Exception as persistence_error:
            logger.exception("Failed to persist cancellation: %s", persistence_error)

    except Exception as e:
        logger.exception("Task %s failed: %s", task_id, e)
        event_buffer.push(task_id, "task_failed", {"error": str(e)})
        try:
            await _persist_assistant_message(
                principal=principal,
                task_id=task_id,
                conversation_id=conversation_id,
                content=f"Error: {e}",
                metadata={"is_error": True},
            )
        except Exception as persistence_error:
            logger.exception("Failed to persist error: %s", persistence_error)

    finally:
        event_buffer.mark_complete(task_id)
        # Delayed cleanup
        asyncio.create_task(event_buffer.cleanup_task(task_id))
        # Also clean up agent session after a delay
        await asyncio.sleep(60)
        await agent_manager.remove_session(task_id)


# ---------------------------------------------------------------------------
# GET /api/v1/tasks/{task_id}/events  (polling)
# ---------------------------------------------------------------------------

@router.get("/tasks/{task_id}/events")
async def poll_task_events(
    task_id: str,
    since: int = Query(default=0),
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Return new events for a task since the given event ID.

    This is the polling alternative to the SSE stream endpoint.
    API Gateway HTTP API has a 30s integration timeout which kills
    long-lived SSE connections, so the frontend polls this endpoint
    every ~1.5 seconds instead.

    Response::

        {
            "events": [
                {"id": 1, "type": "task_started", "data": {...}},
                {"id": 2, "type": "log", "data": {...}},
                ...
            ],
            "complete": false
        }
    """
    session = await agent_manager.get_session(task_id)
    if not session or not _owner_matches(principal, session) or not event_buffer.has_task(task_id):
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=404,
            content={"detail": f"No active task {task_id}"},
        )

    events, complete = event_buffer.get_events_since(task_id, since)

    return {
        "events": [
            {"id": e.id, "type": e.event_type, "data": e.data}
            for e in events
        ],
        "complete": complete,
    }


# ---------------------------------------------------------------------------
# GET /api/v1/tasks/{task_id}/stream  (SSE -- kept for local dev)
# ---------------------------------------------------------------------------

@router.get("/tasks/{task_id}/stream")
async def stream_task_events(
    task_id: str,
    request: Request,
    token: str | None = Query(default=None),
    last_event_id: int = Query(default=0, alias="lastEventId"),
):
    """Server-Sent Events stream for a running task.

    Auth: pass ``?token=<jwt>`` as query parameter (EventSource cannot
    send custom headers).

    Reconnection: pass ``?lastEventId=<id>`` to resume from a previous
    position (the browser does this automatically via ``Last-Event-ID``).
    """
    # Authenticate via query-string token
    principal: AuthPrincipal | None = None
    if settings.AUTH_ENABLED:
        if not token:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing token query parameter"},
            )
        try:
            principal = await verify_token_string(token)
        except Exception:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or expired token"},
            )

    # Also check the standard Last-Event-ID header (SSE reconnection)
    header_last_id = request.headers.get("Last-Event-ID")
    if header_last_id is not None:
        try:
            last_event_id = int(header_last_id)
        except ValueError:
            pass

    session = await agent_manager.get_session(task_id)
    if not session or not _owner_matches(principal, session) or not event_buffer.has_task(task_id):
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=404,
            content={"detail": f"No active stream for task {task_id}"},
        )

    async def generate():
        """Yield SSE-formatted events."""
        try:
            async for event in event_buffer.stream(task_id, last_event_id):
                # SSE format: id, event, data fields separated by newlines
                yield f"id: {event.id}\n"
                yield f"event: {event.event_type}\n"
                yield f"data: {json.dumps(event.data)}\n\n"

            # Send a final "done" event so the client knows the stream ended
            yield "event: done\ndata: {}\n\n"
        except asyncio.CancelledError:
            # Client disconnected
            return

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# POST /api/v1/tasks/{task_id}/cancel
# ---------------------------------------------------------------------------

@router.post("/tasks/{task_id}/cancel")
async def cancel_task(
    task_id: str,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Cancel a running task."""
    session = await agent_manager.get_session(task_id)
    if not session or not _owner_matches(principal, session):
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=404,
            content={"detail": f"No active session for task {task_id}"},
        )
    if session.completed_at is not None:
        return {"status": "not_running", "task_id": task_id}

    accepted = await session.cancel()
    # The run task owns the terminal event after cooperative cleanup.
    next_status = "stopping" if accepted and session.is_running else "cancelled" if accepted else "not_running"
    return {"status": next_status, "task_id": task_id}
