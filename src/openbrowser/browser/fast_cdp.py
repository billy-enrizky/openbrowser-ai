"""Lightweight Chrome DevTools Protocol client without eager domain codegen imports.

Provides the exact runtime surface used by OpenBrowser (``start``, ``stop``,
``send.<Domain>.<method>``, ``send(method, params)``, ``register.<Domain>.<event>``,
``send_raw``, ``ws``, ``pending_requests``, ``_event_registry``) while avoiding:
- importing hundreds of generated ``cdp_use.cdp.<domain>.*`` TypedDict modules,
- importing ``websockets`` (21 modules, ~20ms CPU) for loopback ``ws://`` CDP URLs,
- attaching regex log filters to every WebSocket frame.

Remote ``wss://`` or non-loopback URLs automatically fall back to ``websockets``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import inspect
import json
import logging
import os
import socket
import struct
from collections.abc import Callable
from typing import Any, Protocol
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# Chrome exposes these domains on the browser target only; a sessionId makes them fail.
_BROWSER_LEVEL_DOMAINS = frozenset({"Browser", "Target", "SystemInfo"})


def _session_id_for_method(method: str, session_id: str) -> str | None:
    """Return the session id a CDP method needs, or None for browser-level domains."""
    domain = method.split(".", 1)[0]
    return None if domain in _BROWSER_LEVEL_DOMAINS else session_id


def _page_scope_hint(error: RuntimeError, method: str, session_id: str | None) -> RuntimeError | None:
    """Wrap a missing page-session error with the route that supplies one."""
    if session_id is not None or "wasn't found" not in str(error):
        return None
    domain = method.split(".", 1)[0]
    if domain in _BROWSER_LEVEL_DOMAINS:
        return None
    return RuntimeError(
        f"{error}. The {domain} domain is page-target scoped; pass "
        "session_id=<CDPSession.session_id> or call it through CDPSession.send."
    )


class _RawSender(Protocol):
    """The send_raw surface shared by FastCDPClient and cdp_use.CDPClient."""

    async def send_raw(self, method: str, params: Any = None, session_id: str | None = None) -> dict[str, Any]: ...


def _mask_payload(payload: bytes, mask: bytes) -> bytes:
    """Apply RFC 6455 4-byte XOR mask quickly using C-level int XOR."""
    n = len(payload)
    if n == 0:
        return b""
    # Repeat 4-byte mask to cover payload length and XOR as big-endian integers
    # (runs in C inside CPython's longobject XOR, ~50x faster than Python loops).
    full_mask = (mask * ((n + 3) // 4))[:n]
    return (int.from_bytes(payload, "big") ^ int.from_bytes(full_mask, "big")).to_bytes(n, "big")


class _LoopbackWebSocket:
    """Minimal RFC 6455 client transport for local loopback Chrome CDP."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        max_size: int = 100 * 1024 * 1024,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self.transport = writer.transport
        self._max_size = max_size
        self._closed = False
        self._send_lock = asyncio.Lock()

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        additional_headers: dict[str, str] | None = None,
        max_size: int = 100 * 1024 * 1024,
    ) -> _LoopbackWebSocket:
        parsed = urlsplit(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        reader, writer = await asyncio.open_connection(host, port, limit=max(max_size, 4 * 1024 * 1024))
        sock = writer.get_extra_info("socket")
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_header = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        lines = [
            f"GET {target} HTTP/1.1",
            f"Host: {host_header}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        if additional_headers:
            for h_name, h_val in additional_headers.items():
                lines.append(f"{h_name}: {h_val}")
        request = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
        writer.write(request)
        await writer.drain()

        try:
            status_line = await reader.readline()
            if not status_line:
                raise ConnectionError("WebSocket handshake closed before status line")
            parts = status_line.decode("latin-1").strip().split(" ", 2)
            if len(parts) < 2 or parts[1] != "101":
                raise ConnectionError(f"WebSocket handshake failed: {status_line.decode('latin-1', 'replace').strip()}")

            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if not line or line in (b"\r\n", b"\n"):
                    break
                if b":" in line:
                    k, v = line.decode("latin-1").split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            expected_accept = base64.b64encode(hashlib.sha1(key.encode("ascii") + _WS_GUID).digest()).decode("ascii")
            if headers.get("sec-websocket-accept") != expected_accept:
                raise ConnectionError("Invalid Sec-WebSocket-Accept in WebSocket handshake")
        except BaseException:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            raise

        return cls(reader, writer, max_size=max_size)

    async def _write_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        masked = _mask_payload(payload, mask)
        n = len(payload)
        first = 0x80 | (opcode & 0x0F)
        if n < 126:
            header = struct.pack("!BB", first, 0x80 | n)
        elif n < 65536:
            header = struct.pack("!BBH", first, 0x80 | 126, n)
        else:
            header = struct.pack("!BBQ", first, 0x80 | 127, n)
        async with self._send_lock:
            if self._closed:
                raise ConnectionError("WebSocket connection closed")
            self._writer.write(header + mask + masked)
            await self._writer.drain()

    async def send(self, message: str | bytes) -> None:
        if isinstance(message, str):
            await self._write_frame(0x1, message.encode("utf-8"))
        else:
            await self._write_frame(0x2, message)

    async def recv(self) -> str | bytes:
        fragments: list[bytes] | None = None
        first_opcode = 0
        total_len = 0

        while True:
            try:
                hdr = await self._reader.readexactly(2)
            except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, OSError) as exc:
                self._closed = True
                raise ConnectionError("WebSocket connection closed") from exc

            b1, b2 = hdr[0], hdr[1]
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F

            try:
                if length == 126:
                    length = struct.unpack("!H", await self._reader.readexactly(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", await self._reader.readexactly(8))[0]
                mask_key = await self._reader.readexactly(4) if masked else b""
                if self._max_size and (total_len + length) > self._max_size:
                    raise ConnectionError(f"WebSocket frame exceeds max_size ({self._max_size})")
                payload = await self._reader.readexactly(length) if length else b""
            except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, OSError) as exc:
                self._closed = True
                raise ConnectionError("WebSocket connection closed") from exc

            if masked and payload:
                payload = _mask_payload(payload, mask_key)

            # Control frames (may be interleaved inside fragmented data frames)
            if opcode == 0x8:  # Close
                self._closed = True
                raise ConnectionError("WebSocket connection closed")
            if opcode == 0x9:  # Ping -> send Pong
                with contextlib.suppress(Exception):
                    await self._write_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue

            # Data frames
            if opcode != 0x0:
                first_opcode = opcode
                if fin:
                    return payload.decode("utf-8") if opcode == 0x1 else payload
                fragments = [payload]
                total_len = len(payload)
            else:
                if fragments is None:
                    raise ConnectionError("Unexpected WebSocket continuation frame")
                fragments.append(payload)
                total_len += len(payload)
                if fin:
                    data = b"".join(fragments)
                    return data.decode("utf-8") if first_opcode == 0x1 else data

    async def close(self) -> None:
        if not self._closed:
            with contextlib.suppress(Exception):
                await self._write_frame(0x8, b"")
            self._closed = True
        self._writer.close()
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()


class FastEventRegistry:
    """Drop-in replacement for cdp_use.cdp.registry.EventRegistry without per-event imports."""

    __slots__ = ("_handlers",)

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[[Any, str | None], Any]] = {}

    def register(self, method: str, callback: Callable[[Any, str | None], Any]) -> None:
        self._handlers[method] = callback

    def unregister(self, method: str) -> None:
        self._handlers.pop(method, None)

    async def handle_event(self, method: str, params: Any, session_id: str | None = None) -> bool:
        handler = self._handlers.get(method)
        if handler is None:
            return False
        try:
            if inspect.iscoroutinefunction(handler):
                await handler(params, session_id)
            else:
                # A returned task may need a reply from the reader dispatching
                # this event. Match cdp_use by ignoring synchronous returns.
                handler(params, session_id)
            return True
        except Exception as exc:
            logger.error("Error in event handler for %s: %s", method, exc)
            return False

    def clear(self) -> None:
        self._handlers.clear()

    def get_registered_methods(self) -> list[str]:
        return list(self._handlers.keys())


class _DynamicSendDomain:
    __slots__ = ("_client", "_domain", "_methods")

    def __init__(self, client: FastCDPClient, domain: str) -> None:
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_domain", domain)
        object.__setattr__(self, "_methods", {})

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self._methods[name] = value

    def __delattr__(self, name: str) -> None:
        if name.startswith("_"):
            object.__delattr__(self, name)
        else:
            self._methods.pop(name, None)

    def __getattr__(self, method: str) -> Callable[..., Any]:
        if method.startswith("__") and method.endswith("__"):
            raise AttributeError(method)
        fn = self._methods.get(method)
        if fn is None:
            full_method = f"{self._domain}.{method}"
            client = self._client

            async def _call(params: Any = None, session_id: str | None = None) -> Any:
                try:
                    return await client.send_raw(full_method, params, session_id=session_id)
                except RuntimeError as error:
                    hint = _page_scope_hint(error, full_method, session_id)
                    if hint is not None:
                        raise hint from error
                    raise

            _call.__name__ = method
            self._methods[method] = _call
            fn = _call
        return fn


class _DynamicSendLibrary:
    __slots__ = ("_client", "_domains")

    def __init__(self, client: FastCDPClient) -> None:
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_domains", {})

    async def __call__(
        self,
        method: str,
        params: Any = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Send a raw CDP command through the callable client.send(method, params) form."""
        if not isinstance(method, str) or not method:
            raise TypeError("send() requires a non-empty CDP method string")
        try:
            return await self._client.send_raw(method, params, session_id=session_id)
        except RuntimeError as error:
            hint = _page_scope_hint(error, method, session_id)
            if hint is not None:
                raise hint from error
            raise

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self._domains[name] = value

    def __delattr__(self, name: str) -> None:
        if name.startswith("_"):
            object.__delattr__(self, name)
        else:
            self._domains.pop(name, None)

    def __getattr__(self, domain: str) -> _DynamicSendDomain:
        if domain.startswith("__") and domain.endswith("__"):
            raise AttributeError(domain)
        dom = self._domains.get(domain)
        if dom is None:
            dom = _DynamicSendDomain(self._client, domain)
            self._domains[domain] = dom
        return dom


class _SessionSendDomain:
    """A single CDP domain bound to one session id."""

    __slots__ = ("_client", "_domain", "_methods", "_session_id")

    def __init__(self, client: _RawSender, domain: str, session_id: str) -> None:
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_domain", domain)
        object.__setattr__(self, "_session_id", session_id)
        object.__setattr__(self, "_methods", {})

    def __getattr__(self, method: str) -> Callable[..., Any]:
        if method.startswith("__") and method.endswith("__"):
            raise AttributeError(method)
        fn = self._methods.get(method)
        if fn is None:
            full_method = f"{self._domain}.{method}"
            client = self._client
            session_id = _session_id_for_method(full_method, self._session_id)

            async def _call(params: Any = None) -> Any:
                return await client.send_raw(full_method, params, session_id=session_id)

            _call.__name__ = method
            self._methods[method] = _call
            fn = _call
        return fn


class SessionSendLibrary:
    """CDP send bound to one CDPSession.

    Page-target domains carry the session id automatically. Browser, Target, and
    SystemInfo commands stay on the browser-level connection, where Chrome exposes them.
    """

    __slots__ = ("_client", "_domains", "_session_id")

    def __init__(self, client: _RawSender, session_id: str) -> None:
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_session_id", session_id)
        object.__setattr__(self, "_domains", {})

    async def __call__(self, method: str, params: Any = None) -> dict[str, Any]:
        """Send a raw CDP command, scoped by domain."""
        if not isinstance(method, str) or not method:
            raise TypeError("send() requires a non-empty CDP method string")
        return await self._client.send_raw(method, params, session_id=_session_id_for_method(method, self._session_id))

    def __getattr__(self, domain: str) -> _SessionSendDomain:
        if domain.startswith("__") and domain.endswith("__"):
            raise AttributeError(domain)
        dom = self._domains.get(domain)
        if dom is None:
            dom = _SessionSendDomain(self._client, domain, self._session_id)
            self._domains[domain] = dom
        return dom


class _DynamicRegisterDomain:
    __slots__ = ("_domain", "_methods", "_registry")

    def __init__(self, registry: FastEventRegistry, domain: str) -> None:
        object.__setattr__(self, "_registry", registry)
        object.__setattr__(self, "_domain", domain)
        object.__setattr__(self, "_methods", {})

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self._methods[name] = value

    def __delattr__(self, name: str) -> None:
        if name.startswith("_"):
            object.__delattr__(self, name)
        else:
            self._methods.pop(name, None)

    def __getattr__(self, event_name: str) -> Callable[..., None]:
        if event_name.startswith("__") and event_name.endswith("__"):
            raise AttributeError(event_name)
        fn = self._methods.get(event_name)
        if fn is None:
            full_event = f"{self._domain}.{event_name}"
            registry = self._registry

            def _register(callback: Callable[[Any, str | None], Any]) -> None:
                registry.register(full_event, callback)

            _register.__name__ = event_name
            self._methods[event_name] = _register
            fn = _register
        return fn


class _DynamicRegisterLibrary:
    __slots__ = ("_domains", "_registry")

    def __init__(self, registry: FastEventRegistry) -> None:
        object.__setattr__(self, "_registry", registry)
        object.__setattr__(self, "_domains", {})

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self._domains[name] = value

    def __delattr__(self, name: str) -> None:
        if name.startswith("_"):
            object.__delattr__(self, name)
        else:
            self._domains.pop(name, None)

    def __getattr__(self, domain: str) -> _DynamicRegisterDomain:
        if domain.startswith("__") and domain.endswith("__"):
            raise AttributeError(domain)
        dom = self._domains.get(domain)
        if dom is None:
            dom = _DynamicRegisterDomain(self._registry, domain)
            self._domains[domain] = dom
        return dom


class FastCDPClient:
    """Drop-in, zero-bloat Chrome DevTools Protocol client."""

    def __init__(
        self,
        url: str,
        additional_headers: dict[str, str] | None = None,
        max_ws_frame_size: int = 100 * 1024 * 1024,
    ) -> None:
        self.url = url
        self.additional_headers = additional_headers
        self.max_ws_frame_size = max_ws_frame_size
        self.ws: Any = None
        self.msg_id: int = 0
        self.pending_requests: dict[int, asyncio.Future[Any]] = {}
        self._message_handler_task: asyncio.Task[Any] | None = None
        self.send: Any = _DynamicSendLibrary(self)
        self._event_registry = FastEventRegistry()
        self.register: Any = _DynamicRegisterLibrary(self._event_registry)

    async def __aenter__(self) -> FastCDPClient:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.stop()

    async def start(self) -> None:
        if self.ws is not None:
            raise RuntimeError("Client is already started")

        parsed = urlsplit(self.url)
        if parsed.scheme == "ws" and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS:
            self.ws = await _LoopbackWebSocket.connect(
                self.url,
                additional_headers=self.additional_headers,
                max_size=self.max_ws_frame_size,
            )
        else:
            import websockets

            connect_kwargs: dict[str, Any] = {"max_size": self.max_ws_frame_size}
            if self.additional_headers:
                connect_kwargs["additional_headers"] = self.additional_headers
            self.ws = await websockets.connect(self.url, **connect_kwargs)

        self._message_handler_task = asyncio.create_task(self._handle_messages())

    async def stop(self) -> None:
        if self._message_handler_task is not None:
            self._message_handler_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._message_handler_task
            self._message_handler_task = None

        for future in self.pending_requests.values():
            if not future.done():
                future.set_exception(ConnectionError("Client is stopping"))
        self.pending_requests.clear()

        if self.ws is not None:
            ws = self.ws
            self.ws = None
            await ws.close()

    async def _handle_messages(self) -> None:
        try:
            while True:
                ws = self.ws
                if ws is None:
                    break
                raw = await ws.recv()
                data = json.loads(raw)

                msg_id = data.get("id")
                if msg_id is not None and msg_id in self.pending_requests:
                    future = self.pending_requests.pop(msg_id)
                    if not future.done():
                        if "error" in data:
                            future.set_exception(RuntimeError(data["error"]))
                        else:
                            future.set_result(data["result"])
                elif "method" in data:
                    await self._event_registry.handle_event(
                        data["method"],
                        data.get("params", {}),
                        data.get("sessionId"),
                    )
        except ConnectionError as exc:
            logger.debug("WebSocket connection closed: %s", exc)
            for future in self.pending_requests.values():
                if not future.done():
                    future.set_exception(ConnectionError("WebSocket connection closed"))
            self.pending_requests.clear()
        except Exception as exc:
            if type(exc).__name__.startswith("ConnectionClosed"):
                logger.debug("WebSocket connection closed: %s", exc)
                err: Exception = ConnectionError("WebSocket connection closed")
            else:
                logger.error("Error in message handler: %s", exc)
                err = exc
            for future in self.pending_requests.values():
                if not future.done():
                    future.set_exception(err)
            self.pending_requests.clear()

    async def send_raw(
        self,
        method: str,
        params: Any = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if self.ws is None:
            raise RuntimeError("Client is not started. Call start() first or use as async context manager.")

        self.msg_id += 1
        msg_id = self.msg_id
        msg: dict[str, Any] = {
            "id": msg_id,
            "method": method,
            "params": params or {},
        }
        if session_id:
            msg["sessionId"] = session_id

        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self.pending_requests[msg_id] = future

        await self.ws.send(json.dumps(msg))
        return await future
