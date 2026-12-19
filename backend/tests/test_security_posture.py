"""Security posture, task ownership, and project ownership regression tests."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException, WebSocket
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api import projects, tasks
from app.api.deps import principal_to_identity
from app.api.stream import _owner_matches, _session_owner
from app.services.agent_service import _resolve_headless
from app.core.auth import AuthPrincipal, get_current_user
from app.core.config import LOOPBACK_HOSTS, Settings, settings, validate_security_posture
from app.models.schemas import CreateProjectRequest, UpdateProjectRequest

ROOT = Path(__file__).resolve().parents[2]


def _principal(subject: str) -> AuthPrincipal:
    return AuthPrincipal(subject=subject, email=None, username=None, claims={})


def _session(owner: str, task_id: str = "task-1") -> SimpleNamespace:
    return SimpleNamespace(
        task_id=task_id,
        task="test task",
        task_status="running",
        agent_type="code",
        started_at=datetime(2026, 12, 9, tzinfo=UTC),
        completed_at=None,
        result=None,
        success=None,
        error=None,
        owner=owner,
    )


class _Manager:
    def __init__(self, session: SimpleNamespace | None) -> None:
        self.session = session
        self.sessions = {session.task_id: session} if session else {}

    async def get_session(self, task_id: str):
        return self.session if self.session and self.session.task_id == task_id else None


def test_auth_is_enabled_by_default() -> None:
    assert Settings.model_fields["AUTH_ENABLED"].default is True
    assert Settings.model_fields["ALLOW_INSECURE_LOCAL"].default is False


def test_loopback_hosts_are_explicit() -> None:
    assert LOOPBACK_HOSTS == frozenset({"127.0.0.1", "::1", "localhost"})


def test_missing_bearer_token_is_rejected_when_auth_enabled(monkeypatch) -> None:
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_current_user(SimpleNamespace(headers={})))
    assert exc.value.status_code == 401


def test_local_mode_has_no_principal(monkeypatch) -> None:
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    assert asyncio.run(get_current_user(SimpleNamespace(headers={}))) is None


def test_auth_off_requires_loopback_or_explicit_override(monkeypatch) -> None:
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "HOST", "0.0.0.0")
    monkeypatch.setattr(settings, "ALLOW_INSECURE_LOCAL", False)
    with pytest.raises(RuntimeError, match="Refusing to start"):
        validate_security_posture()

    monkeypatch.setattr(settings, "HOST", "127.0.0.1")
    validate_security_posture()

    monkeypatch.setattr(settings, "HOST", "0.0.0.0")
    monkeypatch.setattr(settings, "ALLOW_INSECURE_LOCAL", True)
    validate_security_posture()

    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    validate_security_posture()


def test_task_list_is_scoped_to_the_owner(monkeypatch) -> None:
    session = _session(owner="alice")
    monkeypatch.setattr(tasks, "agent_manager", _Manager(session))

    alice = asyncio.run(tasks.list_tasks(page=1, page_size=20, status=None, project_id=None, principal=_principal("alice")))
    bob = asyncio.run(tasks.list_tasks(page=1, page_size=20, status=None, project_id=None, principal=_principal("bob")))

    assert [task.id for task in alice.tasks] == ["task-1"]
    assert bob.tasks == []
    assert bob.total == 0


def test_task_get_and_cancel_require_ownership(monkeypatch) -> None:
    session = _session(owner="alice")
    monkeypatch.setattr(tasks, "agent_manager", _Manager(session))

    with pytest.raises(HTTPException) as get_error:
        asyncio.run(tasks.get_task("task-1", principal=_principal("bob")))
    assert get_error.value.status_code == 404

    with pytest.raises(HTTPException) as cancel_error:
        asyncio.run(tasks.cancel_task("task-1", principal=_principal("bob")))
    assert cancel_error.value.status_code == 404

    detail = asyncio.run(tasks.get_task("task-1", principal=_principal("alice")))
    assert detail.id == "task-1"


def test_project_list_is_scoped_to_the_owner() -> None:
    projects._projects.clear()
    alice_project = asyncio.run(
        projects.create_project(CreateProjectRequest(name="alice-project"), principal=_principal("alice"))
    )
    bob_project = asyncio.run(
        projects.create_project(CreateProjectRequest(name="bob-project"), principal=_principal("bob"))
    )

    alice_list = asyncio.run(projects.list_projects(page=1, page_size=20, principal=_principal("alice")))
    bob_list = asyncio.run(projects.list_projects(page=1, page_size=20, principal=_principal("bob")))

    assert [project.id for project in alice_list.projects] == [alice_project.id]
    assert [project.id for project in bob_list.projects] == [bob_project.id]
    assert alice_list.total == 1
    assert bob_list.total == 1
    projects._projects.clear()


def test_project_get_update_delete_require_ownership() -> None:
    projects._projects.clear()
    created = asyncio.run(projects.create_project(CreateProjectRequest(name="secret"), principal=_principal("alice")))

    with pytest.raises(HTTPException) as get_error:
        asyncio.run(projects.get_project(created.id, principal=_principal("bob")))
    assert get_error.value.status_code == 404

    with pytest.raises(HTTPException) as patch_error:
        asyncio.run(
            projects.update_project(
                created.id,
                UpdateProjectRequest(name="stolen"),
                principal=_principal("bob"),
            )
        )
    assert patch_error.value.status_code == 404

    with pytest.raises(HTTPException) as delete_error:
        asyncio.run(projects.delete_project(created.id, principal=_principal("bob")))
    assert delete_error.value.status_code == 404

    detail = asyncio.run(projects.get_project(created.id, principal=_principal("alice")))
    assert detail.name == "secret"
    projects._projects.clear()


def test_vnc_rejects_a_task_owned_by_someone_else() -> None:
    from fastapi import FastAPI

    from app.api import vnc

    app = FastAPI()
    app.include_router(vnc.router)
    session = _make_vnc_session("task-1")
    task_session = SimpleNamespace(owner="bob")
    with (
        patch.object(vnc.settings, "AUTH_ENABLED", True),
        patch.object(vnc, "verify_token_string", AsyncMock(return_value=_principal("alice"))),
        patch.object(vnc.vnc_service, "get_session", AsyncMock(return_value=session)),
        patch.object(vnc.agent_manager, "get_session", AsyncMock(return_value=task_session)),
    ):
        with TestClient(app).websocket_connect("/vnc/ws?task_id=task-1&token=ok") as websocket:
            with pytest.raises(WebSocketDisconnect) as exc:
                websocket.receive_text()
    assert exc.value.code == 4003


def _make_vnc_session(task_id: str, websockify_port: int = 6080) -> SimpleNamespace:
    return SimpleNamespace(task_id=task_id, websockify_port=websockify_port)


def test_public_surfaces_are_fail_closed() -> None:
    env_example = (ROOT / "backend/env.example").read_text()
    assert "AUTH_ENABLED=true" in env_example
    assert "ALLOW_INSECURE_LOCAL=false" in env_example
    assert "AGENT_ALLOW_PRIVATE_NETWORKS=false" in env_example
    assert "OPENBROWSER_BLOCK_PRIVATE_NETWORKS=false" in env_example
    assert "OPENBROWSER_BLOCK_PRIVATE_NETWORK_REQUESTS=false" in env_example

    compose = (ROOT / "docker-compose.yml").read_text()
    assert "127.0.0.1:8000:8000" in compose
    assert "127.0.0.1:6080-6090:6080-6090" not in compose
    assert "VNC_ENABLED=false" in compose
    assert "BROWSER_HEADLESS=true" in compose
    assert "ALLOW_INSECURE_LOCAL=true" in compose


def test_start_task_requires_auth_when_enabled(monkeypatch) -> None:
    from fastapi import FastAPI

    from app.api import stream

    app = FastAPI()
    app.include_router(stream.router, prefix="/api/v1")
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)

    response = TestClient(app).post("/api/v1/tasks/start", json={"task": "open example.com"})

    assert response.status_code == 401


def test_websocket_handler_rejects_auth_failure(monkeypatch) -> None:
    from fastapi import FastAPI

    from app.core.auth import AuthTokenError
    from app.websocket import handler

    app = FastAPI()

    @app.websocket("/ws")
    async def _websocket(websocket: WebSocket) -> None:
        await handler.handle_websocket(websocket, "client-1")

    async def _deny(_websocket):
        raise AuthTokenError("Missing bearer token")

    monkeypatch.setattr(handler, "authenticate_websocket", _deny)

    with pytest.raises(WebSocketDisconnect) as exc:
        with TestClient(app).websocket_connect("/ws"):
            pass
    assert exc.value.code == 4401


def test_anonymous_local_identity_is_stable() -> None:
    assert principal_to_identity(None) == ("anonymous-local-user", None, "local")
    local = SimpleNamespace(owner="anonymous-local-user")
    assert _session_owner(local) == "anonymous-local-user"
    assert _owner_matches(None, local)
    assert not _owner_matches(None, SimpleNamespace(owner="alice"))


def test_headless_is_the_default_when_vnc_is_off() -> None:
    assert _resolve_headless(False, None) is True
    assert _resolve_headless(True, None) is False
    assert _resolve_headless(False, False) is False
    assert _resolve_headless(True, True) is True


def test_agent_private_network_access_is_opt_in() -> None:
    assert Settings.model_fields["AGENT_ALLOW_PRIVATE_NETWORKS"].default is False


def test_agent_private_network_policy_blocks_by_default(monkeypatch) -> None:
    from app.services.agent_service import _private_network_policy

    monkeypatch.setattr(settings, "AGENT_ALLOW_PRIVATE_NETWORKS", False)
    assert _private_network_policy() == {
        "block_private_networks": True,
        "block_private_network_requests": True,
    }

    monkeypatch.setattr(settings, "AGENT_ALLOW_PRIVATE_NETWORKS", True)
    assert _private_network_policy() == {
        "block_private_networks": False,
        "block_private_network_requests": False,
    }


def test_new_browser_profile_receives_private_network_policy(monkeypatch) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from app.services.agent_service import AgentSession

    monkeypatch.setattr(settings, "AGENT_ALLOW_PRIVATE_NETWORKS", False)

    session = AgentSession(task_id="task-1", task="test", enable_vnc=False)
    profile_calls = []
    profile = MagicMock(side_effect=lambda **kwargs: profile_calls.append(kwargs) or MagicMock())
    browser_session = MagicMock()
    browser_session.start = AsyncMock()
    session_factory = MagicMock(return_value=browser_session)

    asyncio.run(session._setup_new_browser(session_factory, profile))

    assert profile_calls[0]["block_private_networks"] is True
    assert profile_calls[0]["block_private_network_requests"] is True
    session_factory.assert_called_once()
    browser_session.start.assert_awaited_once()


def test_extension_bridge_requires_auth_when_enabled(monkeypatch) -> None:
    import app.main as backend_main

    class _WebSocket:
        def __init__(self) -> None:
            self.closed = None

        async def close(self, code: int | None = None, reason: str | None = None) -> None:
            self.closed = (code, reason)

    async def _deny(_websocket):
        return None

    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(backend_main, "authenticate_websocket", _deny)

    websocket = _WebSocket()
    assert asyncio.run(backend_main._extension_ws_owner(websocket)) is None
    assert websocket.closed == (4001, "Authentication required")


def test_extension_bridge_returns_the_principal_subject(monkeypatch) -> None:
    import app.main as backend_main

    async def _allow(_websocket):
        return _principal("alice")

    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(backend_main, "authenticate_websocket", _allow)

    assert asyncio.run(backend_main._extension_ws_owner(SimpleNamespace())) == "alice"


def test_extension_bridge_local_mode_is_anonymous(monkeypatch) -> None:
    import app.main as backend_main

    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    assert asyncio.run(backend_main._extension_ws_owner(SimpleNamespace())) == "anonymous-local-user"


def test_extension_registry_is_owner_scoped() -> None:
    from app.websocket.extension_handler import ExtensionConnectionManager

    class _WebSocket:
        async def accept(self) -> None:
            return None

        async def close(self, code: int | None = None, reason: str | None = None) -> None:
            return None

    manager = ExtensionConnectionManager()
    asyncio.run(manager.connect(_WebSocket(), "extension-1", "alice"))

    assert manager.get_any_extension_id("alice") == "extension-1"
    assert manager.get_any_extension_id("bob") is None

    with pytest.raises(PermissionError):
        asyncio.run(manager.connect(_WebSocket(), "extension-1", "bob"))


def test_current_browser_lookup_is_owner_scoped(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from app.services.agent_service import AgentSession
    from app.websocket import extension_handler

    manager = MagicMock()
    manager.get_any_extension_id.return_value = None
    monkeypatch.setattr(extension_handler, "extension_manager", manager)

    session = AgentSession(task_id="task-1", task="test", use_current_browser=True, owner="alice")
    with pytest.raises(RuntimeError, match="Chrome extension not connected"):
        asyncio.run(session._setup_current_browser(MagicMock(), MagicMock()))

    manager.get_any_extension_id.assert_called_once_with("alice")
