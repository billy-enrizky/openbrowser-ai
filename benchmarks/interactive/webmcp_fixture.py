"""Owned loopback WebMCP fixture, separate from the five interactive UI tasks.

Construction and import do not open a listener. Call start explicitly or use a
context manager. Oracles use controller-owned HTTP records, never page DOM state.
"""

from __future__ import annotations

import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "webmcp_echo",
            "description": "Echo text with the controller-owned nonce.",
            "inputSchema": {
                "type": "object",
                "properties": {"nonce": {"type": "string"}, "text": {"type": "string"}},
                "required": ["nonce", "text"],
                "additionalProperties": False,
            },
        },
        {
            "name": "webmcp_sum",
            "description": "Add two integers with the controller-owned nonce.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "nonce": {"type": "string"},
                    "left": {"type": "integer"},
                    "right": {"type": "integer"},
                },
                "required": ["nonce", "left", "right"],
                "additionalProperties": False,
            },
        },
    ]


TOOLS = _definitions()
MAX_REQUEST_BYTES = 16384


def _copy(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _same(left: Any, right: Any) -> bool:
    try:
        return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False


class WebMCPFixture:
    """One isolated, non-restartable fixture run with an explicit ready barrier."""

    def __init__(self, nonce: str | None = None) -> None:
        if nonce is not None and (not isinstance(nonce, str) or not nonce):
            raise ValueError("invalid_nonce")
        self.nonce = nonce if nonce is not None else secrets.token_hex(16)
        self._tools = _definitions()
        self._lock = threading.Lock()
        self._readiness: list[Any] = []
        self._invocations: list[dict[str, Any]] = []
        self._failures: list[str] = []
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self._origin: str | None = None
        self._started = False

    @property
    def origin(self) -> str:
        if self._origin is None:
            raise RuntimeError("fixture_not_started")
        return self._origin

    @property
    def url(self) -> str:
        return self.origin + "/"

    def start(self, *, server_factory: Any = None) -> WebMCPFixture:
        if self._started:
            raise RuntimeError("already_started")
        self._started = True
        server = (server_factory or ThreadingHTTPServer)(("127.0.0.1", 0), self._handler())
        self._server = server
        self._origin = f"http://127.0.0.1:{server.server_address[1]}"
        self._thread = threading.Thread(target=server.serve_forever, name="webmcp-fixture", daemon=True)
        try:
            self._thread.start()
        except Exception:
            server.server_close()
            self._server = None
            self._thread = None
            raise
        return self

    def close(self) -> None:
        server, thread = self._server, self._thread
        if server is None:
            return
        try:
            server.shutdown()
        finally:
            server.server_close()
            if thread is not None:
                thread.join(timeout=5)
            self._server = None
            self._thread = None
        if thread is not None and thread.is_alive():
            raise RuntimeError("fixture_thread_alive")

    def __enter__(self) -> WebMCPFixture:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return _copy(
                {
                    "ready": len(self._readiness) == 1 and not self._failures,
                    "readiness": self._readiness,
                    "invocations": self._invocations,
                    "failures": self._failures,
                }
            )

    def expected_catalog(self) -> list[dict[str, Any]]:
        return [
            dict(_copy(tool), title="", origin=self.origin, outputSchema=None, annotations=None) for tool in self._tools
        ]

    def _catalog_matches(self, catalog: Any) -> bool:
        if self._origin is None or not isinstance(catalog, list):
            return False
        try:
            return _same(sorted(catalog, key=lambda row: row["name"]), self.expected_catalog())
        except (TypeError, KeyError):
            return False

    def catalog_valid(self, catalog: Any) -> bool:
        state = self.snapshot()
        return state["ready"] and not state["invocations"] and self._catalog_matches(catalog)

    def invocation_valid(self, catalog: Any, result: Any, *, tool: str, arguments: dict[str, Any]) -> bool:
        state = self.snapshot()
        if not state["ready"] or not self._catalog_matches(catalog) or len(state["invocations"]) != 1:
            return False
        record = state["invocations"][0]
        return (
            record["accepted"] is True
            and record["tool"] == tool
            and _same(record["arguments"], arguments)
            and _same(record["result"], result)
        )

    def dispatch(self, method: str, path: str, payload: Any = None) -> tuple[int, Any]:
        """Handle a parsed request; also provides a network-free unit-test seam."""
        if method == "GET":
            return (200, self.html()) if path == "/" else (404, {"error": "not_found"})
        if method != "POST" or path not in ("/ready", "/invoke", "/error"):
            return 404, {"error": "not_found"}
        try:
            payload = _copy(payload)
        except (TypeError, ValueError, RecursionError):
            payload = None
        with self._lock:
            if path == "/ready":
                self._readiness.append(payload)
                expected = {"nonce": self.nonce, "tools": [tool["name"] for tool in self._tools]}
                if len(self._readiness) != 1 or not _same(payload, expected):
                    self._failures.append("invalid_readiness")
                    return 400, {"error": "invalid_readiness"}
                return 200, {"ready": True}
            if path == "/error":
                self._failures.append("registration_failed")
                return 400, {"error": "registration_failed"}
            tool = payload.get("tool") if isinstance(payload, dict) else None
            arguments = payload.get("arguments") if isinstance(payload, dict) else None
            valid = (
                len(self._readiness) == 1
                and not self._failures
                and isinstance(payload, dict)
                and set(payload) == {"tool", "arguments"}
                and isinstance(arguments, dict)
                and arguments.get("nonce") == self.nonce
            )
            extra: dict[str, Any] = {}
            if valid and isinstance(arguments, dict) and tool == "webmcp_echo":
                valid = set(arguments) == {"nonce", "text"} and type(arguments["text"]) is str
                if valid:
                    extra = {"text": arguments["text"]}
            elif valid and isinstance(arguments, dict) and tool == "webmcp_sum":
                valid = set(arguments) == {"nonce", "left", "right"} and all(
                    type(arguments.get(key)) is int and abs(arguments[key]) <= 2**53 - 1 for key in ("left", "right")
                )
                if valid:
                    total = arguments["left"] + arguments["right"]
                    valid = abs(total) <= 2**53 - 1
                    extra = {"sum": total}
            else:
                valid = False
            result = dict(extra, nonce=self.nonce, count=len(self._invocations) + 1) if valid else None
            self._invocations.append({"tool": tool, "arguments": arguments, "accepted": valid, "result": result})
            if not valid:
                self._failures.append("invalid_invocation")
                return 400, {"error": "invalid_invocation"}
            return 200, _copy(result)

    def html(self) -> str:
        # Escape '<' as this JSON is embedded in a script element, not evaluated
        # directly through CDP like the product helper's argument serialization.
        definitions = json.dumps(self._tools, ensure_ascii=True).replace("<", "\\u003c")
        nonce = json.dumps(self.nonce, ensure_ascii=True).replace("<", "\\u003c")
        return """<!doctype html><meta charset="utf-8"><title>Owned WebMCP fixture</title>
<script>
globalThis.webmcpFixtureReady = (async () => {
 const mc = document.modelContext;
 if (!globalThis.isSecureContext || !mc) throw new Error('webmcp_unavailable');
 const tools = TOOLS;
 for (const tool of tools) {
   await mc.registerTool({...tool, execute: async (args) => {
     const response = await fetch('/invoke', {method:'POST',headers:{'Content-Type':'application/json'},
       body:JSON.stringify({tool:tool.name,arguments:args})});
     if (!response.ok) throw new Error('invocation_rejected');
     return await response.json();
   }});
 }
 const response = await fetch('/ready', {method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({nonce:NONCE,tools:tools.map(t=>t.name)})});
 if (!response.ok) throw new Error('readiness_rejected');
 return true;
})().catch(async () => {
 await fetch('/error',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
 return false;
});
</script>""".replace("TOOLS", definitions).replace("NONCE", nonce)

    def _http_failure(self, code: str) -> None:
        with self._lock:
            self._failures.append(code)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 5

            def log_message(self, *_: Any) -> None:
                pass

            def do_GET(self) -> None:
                self._respond(*fixture.dispatch("GET", self.path))

            def do_POST(self) -> None:
                lengths = self.headers.get_all("Content-Length", [])
                if (
                    len(lengths) != 1
                    or len(lengths[0]) > 5
                    or not lengths[0].isascii()
                    or not lengths[0].isdecimal()
                    or self.headers.get("Transfer-Encoding") is not None
                ):
                    fixture._http_failure("invalid_length")
                    self._respond(400, {"error": "invalid_length"})
                    return
                length = int(lengths[0])
                if length > MAX_REQUEST_BYTES:
                    fixture._http_failure("request_too_large")
                    self._respond(413, {"error": "request_too_large"})
                    return
                try:
                    payload = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeError):
                    payload = None
                self._respond(*fixture.dispatch("POST", self.path, payload))

            def _respond(self, status: int, value: Any) -> None:
                html = isinstance(value, str)
                body = (value if html else json.dumps(value, allow_nan=False)).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        return Handler
