"""Unit tests for FastCDPClient and loopback RFC 6455 transport."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import struct
from typing import Any

import pytest

from openbrowser.browser.fast_cdp import FastCDPClient, FastEventRegistry, _mask_payload

_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _encode_server_frame(opcode: int, payload: bytes, *, fin: bool = True) -> bytes:
    first = (0x80 if fin else 0x00) | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        header = struct.pack("!BB", first, n)
    elif n < 65536:
        header = struct.pack("!BBH", first, 126, n)
    else:
        header = struct.pack("!BBQ", first, 127, n)
    return header + payload


async def _read_client_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    hdr = await reader.readexactly(2)
    opcode = hdr[0] & 0x0F
    masked = bool(hdr[1] & 0x80)
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if masked else b""
    payload = await reader.readexactly(length) if length else b""
    if masked and payload:
        payload = _mask_payload(payload, mask)
    return opcode, payload


@pytest.mark.asyncio
async def test_fast_cdp_loopback_roundtrip_events_and_fragmentation() -> None:
    received_events: list[tuple[dict[str, Any], str | None]] = []

    async def handle_ws(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            key = ""
            while True:
                line = await reader.readline()
                if not line or line in (b"\r\n", b"\n"):
                    break
                if line.lower().startswith(b"sec-websocket-key:"):
                    key = line.split(b":", 1)[1].decode("latin-1").strip()
            accept = base64.b64encode(hashlib.sha1(key.encode("ascii") + _WS_GUID).digest()).decode("ascii")
            writer.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("latin-1")
            )
            await writer.drain()

            # Send an interleaved ping before answering the first command
            writer.write(_encode_server_frame(0x9, b"hi"))
            await writer.drain()

            while True:
                opcode, payload = await _read_client_frame(reader)
                if opcode == 0xA:  # Pong
                    continue
                if opcode == 0x8:  # Close
                    break
                msg = json.loads(payload.decode("utf-8"))
                if msg["method"] == "Page.navigate":
                    # Emit a fragmented CDP event first
                    evt = json.dumps(
                        {
                            "method": "Page.lifecycleEvent",
                            "params": {"name": "load"},
                            "sessionId": msg.get("sessionId"),
                        }
                    ).encode("utf-8")
                    mid = len(evt) // 2
                    writer.write(_encode_server_frame(0x1, evt[:mid], fin=False))
                    writer.write(_encode_server_frame(0x0, evt[mid:], fin=True))
                    # Then reply to the command
                    resp = json.dumps({"id": msg["id"], "result": {"frameId": "F1"}}).encode("utf-8")
                    writer.write(_encode_server_frame(0x1, resp))
                    await writer.drain()
                elif msg["method"] == "Runtime.fail":
                    resp = json.dumps({"id": msg["id"], "error": {"code": -32000, "message": "boom"}}).encode("utf-8")
                    writer.write(_encode_server_frame(0x1, resp))
                    await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle_ws, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        async with FastCDPClient(f"ws://127.0.0.1:{port}/devtools/browser/test") as client:
            assert client.ws is not None
            assert client.ws.transport is not None
            client.register.Page.lifecycleEvent(lambda params, sid: received_events.append((params, sid)))

            result = await client.send.Page.navigate(params={"url": "https://example.com"}, session_id="S1")
            assert result == {"frameId": "F1"}
            assert received_events == [({"name": "load"}, "S1")]

            callable_result = await client.send("Page.navigate", {"url": "https://example.com/2"}, session_id="S2")
            assert callable_result == {"frameId": "F1"}
            assert received_events == [({"name": "load"}, "S1"), ({"name": "load"}, "S2")]

            with pytest.raises(RuntimeError, match="boom"):
                await client.send.Runtime.fail()
    finally:
        server.close()
        await server.wait_closed()


def test_fast_cdp_send_is_callable_and_introspectable() -> None:
    client = FastCDPClient("ws://127.0.0.1:1")

    assert callable(client.send)
    signature = inspect.signature(client.send)
    assert list(signature.parameters) == ["method", "params", "session_id"]

    with pytest.raises(RuntimeError, match="Client is not started"):
        asyncio.run(client.send("Page.navigate", {"url": "about:blank"}))

    with pytest.raises(TypeError, match="non-empty CDP method string"):
        asyncio.run(client.send("", {}))


@pytest.mark.asyncio
async def test_session_send_library_scopes_page_domains_and_skips_browser_domains() -> None:
    calls: list[tuple[str, Any, str | None]] = []

    class _Client:
        async def send_raw(self, method: str, params: Any = None, session_id: str | None = None) -> dict[str, Any]:
            calls.append((method, params, session_id))
            return {"ok": True}

    from openbrowser.browser.fast_cdp import SessionSendLibrary

    send = SessionSendLibrary(_Client(), "SID")  # type: ignore[arg-type]
    assert await send.Network.setUserAgentOverride({"userAgent": "x"}) == {"ok": True}
    assert await send.Browser.getVersion() == {"ok": True}
    assert await send.SystemInfo.getProcessInfo() == {"ok": True}
    assert await send("Runtime.evaluate", {"expression": "1"}) == {"ok": True}
    assert await send("Browser.getVersion") == {"ok": True}
    assert calls == [
        ("Network.setUserAgentOverride", {"userAgent": "x"}, "SID"),
        ("Browser.getVersion", None, None),
        ("SystemInfo.getProcessInfo", None, None),
        ("Runtime.evaluate", {"expression": "1"}, "SID"),
        ("Browser.getVersion", None, None),
    ]


@pytest.mark.asyncio
async def test_dynamic_send_hints_missing_session_for_page_domain() -> None:
    class _Client:
        async def send_raw(self, method: str, params: Any = None, session_id: str | None = None) -> dict[str, Any]:
            if session_id is None:
                raise RuntimeError(f"{{'code': -32601, 'message': \"'{method}' wasn't found\"}}")
            return {"ok": True}

    from openbrowser.browser.fast_cdp import _DynamicSendLibrary

    send = _DynamicSendLibrary(_Client())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="page-target scoped"):
        await send.Network.setUserAgentOverride({"userAgent": "x"})
    assert await send.Network.setUserAgentOverride({"userAgent": "x"}, session_id="SID") == {"ok": True}
    with pytest.raises(RuntimeError, match="page-target scoped"):
        await send("Network.setUserAgentOverride", {"userAgent": "x"})
    assert await send("Network.setUserAgentOverride", {"userAgent": "x"}, session_id="SID") == {"ok": True}
    with pytest.raises(RuntimeError) as browser_error:
        await send.Browser.getVersion()
    assert "page-target scoped" not in str(browser_error.value)
    with pytest.raises(RuntimeError) as browser_raw_error:
        await send("Browser.getVersion")
    assert "page-target scoped" not in str(browser_raw_error.value)


@pytest.mark.asyncio
async def test_fast_event_registry_sync_and_async() -> None:
    reg = FastEventRegistry()
    seen: list[str] = []

    async def async_cb(params: dict[str, Any], sid: str | None) -> None:
        seen.append(f"async:{params['v']}:{sid}")

    reg.register("Test.evt", async_cb)
    assert await reg.handle_event("Test.evt", {"v": 1}, "s1") is True
    assert seen == ["async:1:s1"]
    assert await reg.handle_event("Test.missing", {}, None) is False
    reg.unregister("Test.evt")
    assert reg.get_registered_methods() == []
