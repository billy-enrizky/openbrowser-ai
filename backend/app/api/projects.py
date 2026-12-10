"""API routes for projects."""

import logging
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import principal_to_identity
from app.core.auth import AuthPrincipal, get_current_user
from app.models.schemas import (
    CreateProjectRequest,
    ProjectListResponse,
    ProjectResponse,
    UpdateProjectRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/projects", tags=["projects"])

# In-memory storage for demo (use database in production)
_projects: dict[str, dict] = {}


def _owner_key(principal: AuthPrincipal | None) -> str:
    """Return the identity that owns projects for this caller."""
    return principal_to_identity(principal)[0]


def _owned_project(project_id: str, principal: AuthPrincipal | None) -> dict:
    """Return a project owned by the caller, or 404 for missing or foreign ids."""
    project = _projects.get(project_id)
    if project is None or project.get("owner") != _owner_key(principal):
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def _to_response(project: dict) -> ProjectResponse:
    """Build a response model without the internal owner field."""
    return ProjectResponse(**{key: value for key, value in project.items() if key != "owner"})


@router.post("", response_model=ProjectResponse)
async def create_project(
    request: CreateProjectRequest,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Create a new project for the caller."""
    project_id = str(uuid4())
    now = datetime.now(timezone.utc)

    project = {
        "id": project_id,
        "name": request.name,
        "description": request.description,
        "created_at": now,
        "updated_at": now,
        "task_count": 0,
        "owner": _owner_key(principal),
    }
    _projects[project_id] = project

    return _to_response(project)


@router.get("", response_model=ProjectListResponse)
async def list_projects(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """List the caller's projects."""
    owner = _owner_key(principal)
    projects = [project for project in _projects.values() if project.get("owner") == owner]

    # Paginate
    start = (page - 1) * page_size
    end = start + page_size
    paginated = projects[start:end]

    return ProjectListResponse(
        projects=[_to_response(project) for project in paginated],
        total=len(projects),
    )


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: str,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Get a specific project owned by the caller."""
    return _to_response(_owned_project(project_id, principal))


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: str,
    request: UpdateProjectRequest,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Update a project owned by the caller."""
    project = _owned_project(project_id, principal)

    if request.name is not None:
        project["name"] = request.name
    if request.description is not None:
        project["description"] = request.description

    project["updated_at"] = datetime.now(timezone.utc)

    return _to_response(project)


@router.delete("/{project_id}")
async def delete_project(
    project_id: str,
    principal: AuthPrincipal | None = Depends(get_current_user),
):
    """Delete a project owned by the caller."""
    _owned_project(project_id, principal)

    del _projects[project_id]
    return {"status": "deleted", "project_id": project_id}
