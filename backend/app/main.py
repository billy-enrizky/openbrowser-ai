"""Main FastAPI application."""

import logging
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import Depends, FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from app.api import chats, projects, stream, tasks, vnc
from app.core.auth import _ensure_auth_configured, authenticate_websocket, get_current_user
from app.core.config import settings, validate_security_posture
from app.db.init_db import init_database
from app.models.schemas import AvailableModelsResponse, LLMModel
from app.websocket.handler import handle_websocket
from app.websocket.extension_handler import handle_extension_websocket

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    validate_security_posture()
    _ensure_auth_configured()
    logger.info("Starting OpenBrowser Backend API")
    await init_database()
    yield
    logger.info("Shutting down OpenBrowser Backend API")


app = FastAPI(
    title="OpenBrowser API",
    description="Backend API for OpenBrowser AI Chat Interface",
    version="0.1.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
# SSE stream router MUST come before tasks router so that literal paths like
# POST /tasks/start are matched before the parameterised GET /tasks/{task_id}
# (otherwise FastAPI returns 405 because the path matches but the method doesn't).
app.include_router(stream.router, prefix="/api/v1")
app.include_router(tasks.router, prefix="/api/v1", dependencies=[Depends(get_current_user)])
app.include_router(projects.router, prefix="/api/v1", dependencies=[Depends(get_current_user)])
# VNC WebSocket proxy (auth handled inside the endpoint via query-param token,
# since WebSocket connections cannot send custom HTTP headers).
app.include_router(vnc.router, prefix="/api/v1")
app.include_router(chats.router, prefix="/api/v1")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "OpenBrowser API",
        "version": "0.1.0",
        "status": "running",
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/api/v1/models", response_model=AvailableModelsResponse, dependencies=[Depends(get_current_user)])
async def get_available_models():
    """Get available LLM models based on configured API keys."""
    available_models = settings.get_available_models()
    available_providers = settings.get_available_providers()
    
    models = [
        LLMModel(id=m["id"], name=m["name"], provider=m["provider"])
        for m in available_models
    ]
    
    # Determine default model
    default_model = None
    if available_models:
        # Prefer the configured default if its provider is available
        default_provider = None
        if "gemini" in settings.DEFAULT_LLM_MODEL.lower() or "google" in settings.DEFAULT_LLM_MODEL.lower():
            default_provider = "google"
        elif "gpt" in settings.DEFAULT_LLM_MODEL.lower() or "openai" in settings.DEFAULT_LLM_MODEL.lower():
            default_provider = "openai"
        elif "claude" in settings.DEFAULT_LLM_MODEL.lower() or "anthropic" in settings.DEFAULT_LLM_MODEL.lower():
            default_provider = "anthropic"
        
        if default_provider in available_providers:
            default_model = settings.DEFAULT_LLM_MODEL
        else:
            # Use first available model as default
            default_model = available_models[0]["id"]
    
    return AvailableModelsResponse(
        models=models,
        providers=available_providers,
        default_model=default_model,
    )


async def _extension_ws_owner(websocket: WebSocket) -> str | None:
    """Return the principal subject for the extension bridge, or None.

    The Chrome extension is a local CDP bridge. When auth is enabled it must
    present a valid Cognito JWT. Local auth-off stacks keep the anonymous
    loopback bridge.
    """
    if not settings.AUTH_ENABLED:
        return "anonymous-local-user"
    try:
        principal = await authenticate_websocket(websocket)
    except Exception:
        await websocket.close(code=4001, reason="Authentication required")
        return None
    if principal is None:
        await websocket.close(code=4001, reason="Authentication required")
        return None
    return principal.subject


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time agent communication."""
    client_id = str(uuid4())
    await handle_websocket(websocket, client_id)


# Extension routes must be registered before the dynamic /ws/{client_id} route
# to prevent "extension" from being captured as a client_id
@app.websocket("/ws/extension")
async def extension_websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for Chrome extension connections."""
    owner = await _extension_ws_owner(websocket)
    if owner is None:
        return
    extension_id = str(uuid4())
    await handle_extension_websocket(websocket, extension_id, owner=owner)


@app.websocket("/ws/extension/{extension_id}")
async def extension_websocket_endpoint_with_id(websocket: WebSocket, extension_id: str):
    """WebSocket endpoint for Chrome extension with specific ID."""
    owner = await _extension_ws_owner(websocket)
    if owner is None:
        return
    await handle_extension_websocket(websocket, extension_id, owner=owner)


@app.websocket("/ws/{client_id}")
async def websocket_endpoint_with_id(websocket: WebSocket, client_id: str):
    """WebSocket endpoint with client-specified ID."""
    await handle_websocket(websocket, client_id)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
