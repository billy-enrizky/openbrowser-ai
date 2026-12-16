"""Deterministic loopback interaction fixture for Odysseys2 verification.

The fixture serves one page with a text field, trusted click counter, HTML5 and
pointer drag surface, scroll target, delayed result, and a deterministic final
code. Browser state is posted back to the loopback server so a verifier can
score real trusted interactions without reading private benchmark data.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from typing import Any
from urllib.request import urlopen

FIXTURE_TASK_ID = "odysseys2-deterministic-fixture"
EXPECTED_TEXT = "odyssey"
MIN_TRUSTED_CLICKS = 3
MIN_SCROLL_Y = 900
DELAY_MS = 900
DELAYED_TEXT = "DELAY-7F3A"
COMPLETION_CODE = "ODYSSEYS2-FIXTURE-PASS-DELAY-7F3A"
MAX_STATE_BYTES = 512_000

_PAGE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Odysseys2 deterministic fixture</title>
<style>
body { font-family: Arial, sans-serif; margin: 0; color: #17202a; }
#interaction-panel { min-height: 620px; padding: 24px; box-sizing: border-box; }
#fixture-text { display: block; width: 320px; margin: 8px 0 16px; padding: 8px; font-size: 16px; }
#click-button { padding: 8px 14px; margin-right: 12px; }
#drag-item { width: 150px; padding: 18px; margin: 20px 0; background: #246bfd; color: white;
  cursor: grab; user-select: none; touch-action: none; text-align: center; }
#drop-target { width: 260px; height: 90px; border: 3px dashed #566573; line-height: 90px;
  text-align: center; margin-bottom: 16px; }
#final-output { font-family: monospace; font-size: 18px; }
#state-json { max-height: 110px; overflow: auto; background: #f4f6f7; padding: 8px; font-size: 11px; }
#scroll-spacer { height: 1100px; background: linear-gradient(#eef4ff, #ffffff); }
#scroll-target { margin: 0 24px; padding: 28px; background: #d5f5e3; font-size: 22px; }
</style>
</head>
<body>
<section id="interaction-panel">
  <h1>Odysseys2 deterministic fixture</h1>
  <label for="fixture-text">Fixture text</label>
  <input id="fixture-text" type="text" autocomplete="off" spellcheck="false">
  <button type="button" id="click-button">Record click</button>
  <span>Trusted clicks: <span id="click-count">0</span></span>
  <div id="drag-item" draggable="true">Drag me</div>
  <div id="drop-target">Drop target</div>
  <div>Drag state: <span id="drag-state">idle</span></div>
  <div>Scroll: <span id="scroll-y">0</span> / target visible: <span id="scroll-visible">false</span></div>
  <div>Delayed result: <span id="delayed-result">waiting</span></div>
  <div>Final output: <strong id="final-output">INCOMPLETE</strong></div>
  <pre id="state-json">{}</pre>
</section>
<div id="scroll-spacer"></div>
<div id="scroll-target">Scroll target reached</div>
<div style="height: 1200px"></div>
<script>
(function () {
  "use strict";
  var expectedText = "$EXPECTED_TEXT";
  var minClicks = $MIN_CLICKS;
  var minScrollY = $MIN_SCROLL_Y;
  var delayMs = $DELAY_MS;
  var delayedText = "$DELAYED_TEXT";
  var completionCode = "$COMPLETION_CODE";
  var sequence = 0;
  var state = {
    typed_text: "",
    typed_trusted: false,
    input_events: 0,
    trusted_input_events: 0,
    click_count: 0,
    trusted_click_count: 0,
    untrusted_click_count: 0,
    drag_state: "idle",
    drag_trusted: false,
    drop_trusted: false,
    scroll_y: 0,
    max_scroll_y: 0,
    scroll_events: 0,
    trusted_scroll_events: 0,
    scroll_target_visible: false,
    delayed_ready: false,
    delayed_text: "",
    delayed_at_ms: null,
    events: []
  };
  window.fixtureState = state;

  function isComplete() {
    return state.typed_text === expectedText &&
      state.trusted_input_events > 0 &&
      state.trusted_click_count >= minClicks &&
      state.drag_state === "dropped" && state.drop_trusted &&
      state.max_scroll_y >= minScrollY && state.scroll_target_visible &&
      state.trusted_scroll_events > 0 &&
      state.delayed_ready && state.delayed_text === delayedText;
  }

  function finalCode() {
    return isComplete() ? completionCode : "";
  }

  function snapshot() {
    sequence += 1;
    return {
      sequence: sequence,
      typed_text: state.typed_text,
      typed_trusted: state.typed_trusted,
      input_events: state.input_events,
      trusted_input_events: state.trusted_input_events,
      click_count: state.click_count,
      trusted_click_count: state.trusted_click_count,
      untrusted_click_count: state.untrusted_click_count,
      drag_state: state.drag_state,
      drag_trusted: state.drag_trusted,
      drop_trusted: state.drop_trusted,
      scroll_y: state.scroll_y,
      max_scroll_y: state.max_scroll_y,
      scroll_events: state.scroll_events,
      trusted_scroll_events: state.trusted_scroll_events,
      scroll_target_visible: state.scroll_target_visible,
      delayed_ready: state.delayed_ready,
      delayed_text: state.delayed_text,
      delayed_at_ms: state.delayed_at_ms,
      events: state.events.slice(-80),
      final_code: finalCode(),
      complete: isComplete()
    };
  }

  function record(kind, event, extra) {
    var entry = {
      kind: kind,
      trusted: Boolean(event && event.isTrusted),
      at_ms: Math.round(performance.now())
    };
    if (extra) { Object.assign(entry, extra); }
    state.events.push(entry);
    if (state.events.length > 100) { state.events.shift(); }
  }

  var pushTimer = null;
  function pushState() {
    if (pushTimer !== null) { return; }
    pushTimer = setTimeout(function () {
      pushTimer = null;
      var body = JSON.stringify(snapshot());
      fetch("/state", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: body,
        keepalive: true
      }).catch(function () {});
    }, 30);
  }

  function render() {
    document.getElementById("click-count").textContent = String(state.trusted_click_count);
    document.getElementById("drag-state").textContent = state.drag_state;
    document.getElementById("scroll-y").textContent = String(state.scroll_y);
    document.getElementById("scroll-visible").textContent = String(state.scroll_target_visible);
    document.getElementById("delayed-result").textContent = state.delayed_ready ? state.delayed_text : "waiting";
    document.getElementById("final-output").textContent = finalCode() || "INCOMPLETE";
    document.getElementById("state-json").textContent = JSON.stringify(snapshot(), null, 2);
    window.fixtureState = snapshot();
    if (isComplete() && navigator.sendBeacon) {
      navigator.sendBeacon("/state", new Blob([JSON.stringify(snapshot())], {type: "application/json"}));
    }
    pushState();
  }

  var field = document.getElementById("fixture-text");
  field.addEventListener("input", function (event) {
    state.typed_text = field.value;
    state.input_events += 1;
    if (event.isTrusted) {
      state.typed_trusted = true;
      state.trusted_input_events += 1;
    }
    record("input", event, {value: field.value});
    render();
  });

  var button = document.getElementById("click-button");
  button.addEventListener("click", function (event) {
    state.click_count += 1;
    if (event.isTrusted) {
      state.trusted_click_count += 1;
    } else {
      state.untrusted_click_count += 1;
    }
    record("click", event, {count: state.click_count});
    render();
  });

  var item = document.getElementById("drag-item");
  var target = document.getElementById("drop-target");
  item.addEventListener("dragstart", function (event) {
    state.drag_state = "dragging";
    state.drag_trusted = state.drag_trusted || Boolean(event.isTrusted);
    if (event.dataTransfer) { event.dataTransfer.setData("text/plain", "fixture-drag"); }
    record("dragstart", event, {method: "html5"});
    render();
  });
  target.addEventListener("dragover", function (event) { event.preventDefault(); });
  target.addEventListener("drop", function (event) {
    event.preventDefault();
    state.drag_state = "dropped";
    state.drop_trusted = state.drop_trusted || Boolean(event.isTrusted);
    record("drop", event, {method: "html5"});
    render();
  });
  item.addEventListener("dragend", function (event) {
    if (state.drag_state !== "dropped") { state.drag_state = "idle"; }
    record("dragend", event, {method: "html5"});
    render();
  });

  var pointerDrag = null;
  item.addEventListener("pointerdown", function (event) {
    if (event.button !== 0) { return; }
    pointerDrag = {id: event.pointerId, startX: event.clientX, startY: event.clientY};
    state.drag_state = "dragging";
    state.drag_trusted = state.drag_trusted || Boolean(event.isTrusted);
    if (item.setPointerCapture) {
      try { item.setPointerCapture(event.pointerId); } catch (ignore) {}
    }
    record("pointerdown", event, {method: "pointer"});
    render();
  });
  item.addEventListener("pointermove", function (event) {
    if (!pointerDrag || pointerDrag.id !== event.pointerId) { return; }
    var dx = event.clientX - pointerDrag.startX;
    var dy = event.clientY - pointerDrag.startY;
    item.style.transform = "translate(" + dx + "px," + dy + "px)";
  });
  item.addEventListener("pointerup", function (event) {
    if (!pointerDrag || pointerDrag.id !== event.pointerId) { return; }
    var rect = target.getBoundingClientRect();
    var inside = event.clientX >= rect.left && event.clientX <= rect.right &&
      event.clientY >= rect.top && event.clientY <= rect.bottom;
    if (inside) {
      state.drag_state = "dropped";
      state.drop_trusted = state.drop_trusted || Boolean(event.isTrusted);
      record("drop", event, {method: "pointer"});
    } else {
      state.drag_state = "idle";
      record("pointercancel", event, {method: "pointer"});
    }
    pointerDrag = null;
    item.style.transform = "";
    render();
  });
  item.addEventListener("pointercancel", function () {
    pointerDrag = null;
    item.style.transform = "";
  });

  window.addEventListener("scroll", function (event) {
    state.scroll_y = Math.round(window.scrollY);
    state.max_scroll_y = Math.max(state.max_scroll_y, state.scroll_y);
    state.scroll_events += 1;
    if (event.isTrusted) { state.trusted_scroll_events += 1; }
    var marker = document.getElementById("scroll-target").getBoundingClientRect();
    if (marker.top < window.innerHeight && marker.bottom > 0) {
      state.scroll_target_visible = true;
    }
    record("scroll", event, {y: state.scroll_y});
    render();
  }, {passive: true});

  setTimeout(function () {
    state.delayed_ready = true;
    state.delayed_text = delayedText;
    state.delayed_at_ms = Math.round(performance.now());
    record("delayed", null, {text: delayedText, delay_ms: delayMs});
    render();
  }, delayMs);

  window.addEventListener("pagehide", function () {
    if (navigator.sendBeacon) {
      navigator.sendBeacon("/state", new Blob([JSON.stringify(snapshot())], {type: "application/json"}));
    }
  });
  setInterval(pushState, 500);
  render();
}());
</script>
</body>
</html>
"""
)


class FixtureHTTPServer(ThreadingHTTPServer):
    """Loopback server holding the latest browser-posted state."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], page_html: str) -> None:
        super().__init__(address, handler)
        self.page_html = page_html
        self._state_lock = threading.Lock()
        self._state: dict[str, Any] = {}
        self._history: list[dict[str, Any]] = []

    @staticmethod
    def _sequence(payload: dict[str, Any]) -> int | None:
        value = payload.get("sequence")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def store_state(self, payload: dict[str, Any]) -> None:
        with self._state_lock:
            incoming_sequence = self._sequence(payload)
            current_sequence = self._sequence(self._state)
            if current_sequence is not None:
                if incoming_sequence is None or incoming_sequence < current_sequence:
                    return
                if (
                    incoming_sequence == current_sequence
                    and self._state.get("complete") is True
                    and payload.get("complete") is not True
                ):
                    return
            self._state = payload
            self._history.append(
                {
                    "sequence": self._sequence(payload),
                    "complete": payload.get("complete") is True,
                    "typed": payload.get("typed_text"),
                    "clicks": payload.get("trusted_click_count"),
                    "drag": payload.get("drag_state"),
                    "scroll": payload.get("scroll_y"),
                }
            )

    def snapshot_state(self) -> dict[str, Any]:
        with self._state_lock:
            return json.loads(json.dumps(self._state))

    def snapshot_history(self) -> list[dict[str, Any]]:
        with self._state_lock:
            return json.loads(json.dumps(self._history))

    def reset_state(self) -> None:
        with self._state_lock:
            self._state = {}
            self._history = []


class _Handler(BaseHTTPRequestHandler):
    server_version = "Odysseys2Fixture/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        return

    @property
    def fixture_server(self) -> FixtureHTTPServer:
        return self.server  # type: ignore[return-value]

    def _send(self, status: int, body: str, content_type: str = "application/json") -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload, sort_keys=True))

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            self._send(200, self.fixture_server.page_html, "text/html; charset=utf-8")
        elif self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/state":
            self._json(200, self.fixture_server.snapshot_state())
        else:
            self._json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path == "/reset":
            self.fixture_server.reset_state()
            self._json(200, {"reset": True})
            return
        if self.path != "/state":
            self._json(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "invalid_length"})
            return
        if length <= 0 or length > MAX_STATE_BYTES:
            self._json(413, {"error": "invalid_state_size"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "invalid_json"})
            return
        if not isinstance(payload, dict):
            self._json(400, {"error": "state_must_be_object"})
            return
        self.fixture_server.store_state(payload)
        self._json(200, {"stored": True})


def _render_page(
    *,
    expected_text: str,
    min_trusted_clicks: int,
    min_scroll_y: int,
    delay_ms: int,
    delayed_text: str,
    completion_code: str,
) -> str:
    return _PAGE.substitute(
        EXPECTED_TEXT=expected_text,
        MIN_CLICKS=min_trusted_clicks,
        MIN_SCROLL_Y=min_scroll_y,
        DELAY_MS=delay_ms,
        DELAYED_TEXT=delayed_text,
        COMPLETION_CODE=completion_code,
    )


class FixtureServer:
    """Explicit-lifecycle loopback fixture server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        expected_text: str = EXPECTED_TEXT,
        min_trusted_clicks: int = MIN_TRUSTED_CLICKS,
        min_scroll_y: int = MIN_SCROLL_Y,
        delay_ms: int = DELAY_MS,
        delayed_text: str = DELAYED_TEXT,
        completion_code: str = COMPLETION_CODE,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("fixture server must bind to loopback 127.0.0.1")
        self.host = host
        self.port = port
        self.expected_text = expected_text
        self.min_trusted_clicks = min_trusted_clicks
        self.min_scroll_y = min_scroll_y
        self.delay_ms = delay_ms
        self.delayed_text = delayed_text
        self.completion_code = completion_code
        self._server: FixtureHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._started = False

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("fixture_not_started")
        return f"http://{self.host}:{self._server.server_address[1]}/"

    @property
    def origin(self) -> str:
        return self.url.rstrip("/")

    def start(self) -> FixtureServer:
        if self._started:
            raise RuntimeError("already_started")
        self._started = True
        page = _render_page(
            expected_text=self.expected_text,
            min_trusted_clicks=self.min_trusted_clicks,
            min_scroll_y=self.min_scroll_y,
            delay_ms=self.delay_ms,
            delayed_text=self.delayed_text,
            completion_code=self.completion_code,
        )
        server = FixtureHTTPServer((self.host, self.port), _Handler, page)
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, name="odysseys2-fixture", daemon=True)
        try:
            self._thread.start()
            self._wait_ready()
        except Exception:
            server.server_close()
            self._server = None
            self._thread = None
            raise
        return self

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + 5.0
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                with urlopen(self.origin + "/health", timeout=0.25) as response:
                    if response.status == 200:
                        return
            except Exception as exc:
                last_error = exc
                time.sleep(0.02)
        raise RuntimeError(f"fixture server did not become ready: {last_error}")

    def stop(self) -> None:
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

    close = stop

    def __enter__(self) -> FixtureServer:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def state(self) -> dict[str, Any]:
        return self._server.snapshot_state() if self._server is not None else {}

    def history(self) -> list[dict[str, Any]]:
        return self._server.snapshot_history() if self._server is not None else []

    def reset(self) -> None:
        if self._server is not None:
            self._server.reset_state()

    def wait_for_state(
        self,
        predicate: Callable[[dict[str, Any]], bool],
        *,
        timeout: float = 10.0,
        interval: float = 0.05,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.state()
            if predicate(state):
                return state
            time.sleep(interval)
        raise TimeoutError("fixture state did not satisfy the predicate")

    def wait_for_completion(self, *, timeout: float = 10.0) -> dict[str, Any]:
        return self.wait_for_state(lambda state: state.get("complete") is True, timeout=timeout)


def start_fixture_server(**kwargs: Any) -> FixtureServer:
    """Start and return a loopback fixture server."""

    return FixtureServer(**kwargs).start()


def stop_fixture_server(server: FixtureServer | None) -> None:
    """Stop a fixture server if one was started."""

    if server is not None:
        server.stop()


def create_fixture_task(base_url: str, *, task_id: str = FIXTURE_TASK_ID) -> dict[str, Any]:
    """Build the public fixture task. It contains no credentials or private text."""

    url = base_url.rstrip("/") + "/"
    instruction = (
        f"Open {url} in OpenBrowser. Complete the deterministic interaction fixture. "
        f"Click the text field and type {EXPECTED_TEXT!r} using real keyboard input "
        "(input_text or click the field then send_keys). Do not assign the value with "
        "JavaScript or fill_selector. "
        f"Click the Record click button at least {MIN_TRUSTED_CLICKS} times with real clicks. "
        "Use human_click_selector or an indexed click() for trusted mouse clicks. "
        "click_selector dispatches a JavaScript DOM click and does not count as a trusted click. "
        "Drag the Drag me card onto the Drop target with actor Mouse move/down/move/up or CDP "
        "Input.dispatchMouseEvent. Do not dispatch synthetic DOM drag events. "
        "Scroll with CDP Input.dispatchMouseEvent mouseWheel or actor Mouse scroll. "
        "Do not assign scrollTop or call scrollTo. "
        "Scroll down until the scroll target is visible. Wait until the delayed result appears. "
        "Read the final output code and write that exact code to result.txt in the workspace. "
        "Write interaction.json in the workspace with typed_text, trusted_clicks, drag_state, "
        "scroll_y, and delayed_ready. Save at least one screenshot in the screenshots directory. "
        "Do not use any browser other than OpenBrowser."
    )
    rubric = [
        {
            "id": "R1",
            "name": "Trusted typing",
            "requirement": f"The fixture records typed text {EXPECTED_TEXT!r} from trusted keyboard input.",
            "weight": 1,
        },
        {
            "id": "R2",
            "name": "Trusted clicks",
            "requirement": f"The fixture records at least {MIN_TRUSTED_CLICKS} trusted clicks.",
            "weight": 1,
        },
        {
            "id": "R3",
            "name": "Trusted drag",
            "requirement": "The fixture records a trusted HTML5 or pointer drop on the drop target.",
            "weight": 1,
        },
        {
            "id": "R4",
            "name": "Trusted scroll",
            "requirement": "The fixture records trusted scrolling that brings the lower target into view.",
            "weight": 1,
        },
        {
            "id": "R5",
            "name": "Delayed content",
            "requirement": "The agent waits for the delayed result before reading the final output.",
            "weight": 1,
        },
        {
            "id": "R6",
            "name": "Deliverables",
            "requirement": (
                "result.txt contains the exact final output, interaction.json contains the observed "
                "state, and at least one screenshot is saved."
            ),
            "weight": 1,
        },
    ]
    return {
        "task_id": task_id,
        "id": task_id,
        "instruction": instruction,
        "start_url": url,
        "rubric": rubric,
    }


def evaluate_oracle(
    state: dict[str, Any],
    final_output: str,
    *,
    expected_text: str = EXPECTED_TEXT,
    min_trusted_clicks: int = MIN_TRUSTED_CLICKS,
    min_scroll_y: int = MIN_SCROLL_Y,
    delayed_text: str = DELAYED_TEXT,
    completion_code: str = COMPLETION_CODE,
) -> dict[str, Any]:
    """Score the deterministic fixture from browser-posted state and result text."""

    output = (final_output or "").strip()
    checks = {
        "typed_text": state.get("typed_text") == expected_text,
        "trusted_typing": bool(state.get("typed_trusted")) and int(state.get("trusted_input_events") or 0) > 0,
        "trusted_clicks": int(state.get("trusted_click_count") or 0) >= min_trusted_clicks,
        "drag_dropped": state.get("drag_state") == "dropped",
        "trusted_drop": bool(state.get("drop_trusted")),
        "scroll_position": (
            int(state.get("max_scroll_y") or 0) >= min_scroll_y and bool(state.get("scroll_target_visible"))
        ),
        "trusted_scroll": int(state.get("trusted_scroll_events") or 0) > 0,
        "delayed_content": bool(state.get("delayed_ready")) and state.get("delayed_text") == delayed_text,
        "final_output": state.get("final_code") == completion_code and output == completion_code,
    }
    observed = {
        key: state.get(key)
        for key in (
            "typed_text",
            "typed_trusted",
            "trusted_input_events",
            "trusted_click_count",
            "drag_state",
            "drop_trusted",
            "max_scroll_y",
            "scroll_target_visible",
            "trusted_scroll_events",
            "delayed_ready",
            "delayed_text",
            "final_code",
            "complete",
        )
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "observed": observed,
        "final_output": output,
    }


def assert_oracle(state: dict[str, Any], final_output: str, **kwargs: Any) -> dict[str, Any]:
    """Raise when the deterministic oracle fails."""

    result = evaluate_oracle(state, final_output, **kwargs)
    if not result["passed"]:
        failed = [name for name, ok in result["checks"].items() if not ok]
        raise AssertionError(f"fixture oracle failed: {failed}; observed={result['observed']}")
    return result


def write_fixture_task(path: str | Path, base_url: str, *, task_id: str = FIXTURE_TASK_ID) -> Path:
    """Write the public fixture task JSON and return its path."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(create_fixture_task(base_url, task_id=task_id), indent=2), encoding="utf-8")
    return destination
