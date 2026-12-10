"""API routes for tasks."""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import principal_to_identity
from app.core.auth import AuthPrincipal, get_current_user
from app.models.schemas import (
    TaskListItem,
    TaskListResponse,
    TaskResponse,
    TaskStatus,
)
from app.services.agent_service import agent_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.get("", response_model=TaskListResponse)
async def list_tasks(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status: Optional[TaskStatus] = None,
    project_id: Optional[str] = None,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """List the caller's tasks with pagination and filtering."""
    owner = principal_to_identity(principal)[0]
    # For now, return tasks from active sessions
    # In production, this would query a database
    tasks = []
    for task_id, session in agent_manager.sessions.items():
        if getattr(session, "owner", "anonymous-local-user") != owner:
            continue
        status_val = TaskStatus(session.task_status)
        if status and status_val != status:
            continue
            
        tasks.append(TaskListItem(
            id=task_id,
            task=session.task,
            status=status_val,
            agent_type=session.agent_type,
            created_at=session.started_at or session.completed_at,
            preview=session.result[:100] if session.result else None,
        ))
    
    # Paginate
    start = (page - 1) * page_size
    end = start + page_size
    paginated = tasks[start:end]
    
    return TaskListResponse(
        tasks=paginated,
        total=len(tasks),
        page=page,
        page_size=page_size,
    )


@router.get("/{task_id}", response_model=TaskResponse)
async def get_task(
    task_id: str,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Get details of a task owned by the caller."""
    session = await agent_manager.get_session(task_id)
    if not session or getattr(session, "owner", "anonymous-local-user") != principal_to_identity(principal)[0]:
        raise HTTPException(status_code=404, detail="Task not found")
    
    status = TaskStatus(session.task_status)
    
    return TaskResponse(
        id=task_id,
        task=session.task,
        status=status,
        agent_type=session.agent_type,
        created_at=session.started_at,
        updated_at=session.completed_at or session.started_at,
        completed_at=session.completed_at,
        result=session.result,
        success=session.success,
        error=session.error,
    )


@router.delete("/{task_id}")
async def cancel_task(
    task_id: str,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Cancel a running task owned by the caller."""
    session = await agent_manager.get_session(task_id)
    if not session or getattr(session, "owner", "anonymous-local-user") != principal_to_identity(principal)[0]:
        raise HTTPException(status_code=404, detail="Task not found")
    
    if session.completed_at is not None:
        raise HTTPException(status_code=400, detail="Task is not running")
    
    accepted = await session.cancel()
    next_status = "stopping" if accepted and session.is_running else "cancelled" if accepted else "not_running"
    return {"status": next_status, "task_id": task_id}

