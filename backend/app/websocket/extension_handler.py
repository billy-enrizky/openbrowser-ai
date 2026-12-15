"""WebSocket handler for Chrome extension connections."""

import asyncio
import json
import logging
from typing import Any, Callable

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


class ExtensionConnectionManager:
    """Manages WebSocket connections from Chrome extensions."""

    def __init__(self):
        self.active_extensions: dict[str, WebSocket] = {}
        self._owners: dict[str, str] = {}
        self._message_callbacks: dict[str, Callable] = {}  # extension_id -> callback for CDP bridge
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket, extension_id: str, owner: str | None = None):
        """Accept a new extension WebSocket connection for one owner."""
        owner = owner or "anonymous-local-user"
        async with self._lock:
            existing_owner = self._owners.get(extension_id)
            if existing_owner is not None and existing_owner != owner:
                raise PermissionError("extension id belongs to another principal")
            await websocket.accept()
            # Close existing connection if any
            if extension_id in self.active_extensions:
                try:
                    await self.active_extensions[extension_id].close()
                except Exception:
                    pass
            self.active_extensions[extension_id] = websocket
            self._owners[extension_id] = owner
        logger.info(f"Extension {extension_id} connected for owner {owner}")

    async def disconnect(self, extension_id: str, websocket: WebSocket | None = None):
        """Remove an extension WebSocket connection.

        When a websocket is given, remove the registration only if that socket
        is still the registered one. A replaced socket's cleanup must not
        remove its replacement.
        """
        async with self._lock:
            if websocket is not None and self.active_extensions.get(extension_id) is not websocket:
                return
            if extension_id in self.active_extensions:
                del self.active_extensions[extension_id]
            self._owners.pop(extension_id, None)
            if extension_id in self._message_callbacks:
                del self._message_callbacks[extension_id]
        logger.info(f"Extension {extension_id} disconnected")

    def is_connected(self, extension_id: str | None = None) -> bool:
        """Check if any extension (or specific one) is connected."""
        if extension_id:
            return extension_id in self.active_extensions
        return len(self.active_extensions) > 0

    def get_any_extension_id(self, owner: str | None = None) -> str | None:
        """Get a connected extension ID, optionally scoped to one owner."""
        for extension_id, extension_owner in self._owners.items():
            if owner is None or extension_owner == owner:
                return extension_id
        return None

    async def send_command(self, extension_id: str, command: dict[str, Any]) -> None:
        """Send a command to a specific extension."""
        websocket = self.active_extensions.get(extension_id)
        if websocket:
            try:
                await websocket.send_json(command)
            except Exception as e:
                logger.error(f"Failed to send command to extension {extension_id}: {e}")
                await self.disconnect(extension_id, websocket)

    def register_message_callback(self, extension_id: str, callback: Callable):
        """Register a callback for messages from a specific extension."""
        self._message_callbacks[extension_id] = callback

    def unregister_message_callback(self, extension_id: str):
        """Unregister message callback for an extension."""
        self._message_callbacks.pop(extension_id, None)

    async def _handle_message(self, extension_id: str, message: dict[str, Any]):
        """Route incoming extension message to registered callback."""
        callback = self._message_callbacks.get(extension_id)
        if callback:
            if asyncio.iscoroutinefunction(callback):
                await callback(message)
            else:
                callback(message)


# Global extension manager
extension_manager = ExtensionConnectionManager()


async def handle_extension_websocket(websocket: WebSocket, extension_id: str, owner: str | None = None):
    """Handle WebSocket connection from a Chrome extension."""
    owner = owner or "anonymous-local-user"
    try:
        await extension_manager.connect(websocket, extension_id, owner)
    except PermissionError:
        await websocket.close(code=4003, reason="Extension id belongs to another principal")
        return

    # Import here to avoid circular imports
    from app.websocket.handler import connection_manager as frontend_manager
    from app.models.schemas import WSMessage, WSMessageType

    # Notify all frontend clients that extension is connected
    await frontend_manager.broadcast(
        WSMessage(
            type=WSMessageType.EXTENSION_STATUS,
            data={"connected": True, "extension_id": extension_id},
        )
    )

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "")

            if msg_type == "ping":
                # Keepalive ping from extension
                await websocket.send_json({"type": "pong"})
            elif msg_type == "extension_connected":
                logger.info(f"Extension {extension_id} reported connected: {data.get('info', {})}")
            else:
                # Route to CDP bridge callback
                await extension_manager._handle_message(extension_id, data)

    except WebSocketDisconnect:
        logger.info(f"Extension {extension_id} disconnected")
    except Exception as e:
        logger.exception(f"Extension WebSocket error for {extension_id}: {e}")
    finally:
        await extension_manager.disconnect(extension_id, websocket)
        # Notify frontend clients
        await frontend_manager.broadcast(
            WSMessage(
                type=WSMessageType.EXTENSION_STATUS,
                data={"connected": False, "extension_id": extension_id},
            )
        )
