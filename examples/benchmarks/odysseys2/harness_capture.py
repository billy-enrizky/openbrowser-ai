"""Independent CDP screencast evidence for Odysseys2 task runs.

The capture attaches to the browser started by the agent, records screencast
frames, and saves a frame whenever the Codex event timeline completes a browser
tool call. The agent does not choose these harness screenshots.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import psutil
import websockets

logger = logging.getLogger("odysseys2.harness_capture")

VIDEO_FRAME_INTERVAL_SECONDS = 0.1


OVERLAY = r"""
(() => {
  const labelText = __LABEL__;
  if (window.__obHarnessOverlayInstalled) {
    const existing = document.getElementById('__ob_harness_overlay');
    if (existing) return;
  }
  window.__obHarnessOverlayInstalled = true;
  const root = document.createElement('div');
  root.id = '__ob_harness_overlay';
  root.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647;' +
    'font:600 13px system-ui,sans-serif';
  const cursor = document.createElement('div');
  cursor.style.cssText = 'position:fixed;width:24px;height:24px;margin:-12px 0 0 -12px;' +
    'border:3px solid white;border-radius:50%;background:#ff3b30;' +
    'box-shadow:0 0 0 2px #111,0 2px 10px #0008;transition:transform .08s linear';
  const hud = document.createElement('div');
  hud.style.cssText = 'position:fixed;left:18px;bottom:18px;padding:7px 10px;' +
    'border-radius:8px;background:#111e;color:white;max-width:75vw;' +
    'white-space:nowrap;overflow:hidden';
  const label = document.createElement('div');
  label.style.cssText = 'position:fixed;right:18px;top:18px;padding:7px 10px;' +
    'border-radius:8px;background:#111e;color:white';
  label.textContent = labelText;
  root.append(cursor, hud, label);
  const mount = () => {
    const parent = document.body || document.documentElement;
    if (parent && !root.isConnected) parent.appendChild(root);
  };
  mount();
  document.addEventListener('DOMContentLoaded', mount, true);
  document.addEventListener('readystatechange', mount, true);
  setInterval(mount, 1000);
  const move = (x, y) => { cursor.style.transform = `translate(${x}px,${y}px)`; };
  move(innerWidth / 2, innerHeight / 2);
  addEventListener('mousemove', event => move(event.clientX, event.clientY), true);
  addEventListener('mousedown', event => {
    move(event.clientX, event.clientY);
    const ring = document.createElement('div');
    ring.style.cssText = `position:fixed;left:${event.clientX - 10}px;` +
      `top:${event.clientY - 10}px;width:20px;height:20px;border:3px solid #ffd166;` +
      'border-radius:50%;pointer-events:none;z-index:2147483647';
    root.appendChild(ring);
    setTimeout(() => ring.remove(), 450);
    hud.textContent = 'click';
  }, true);
  const trail = (from, to) => {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const length = Math.hypot(dx, dy);
    if (length < 4) return;
    const line = document.createElement('div');
    const angle = Math.atan2(dy, dx) * 180 / Math.PI;
    line.style.cssText = `position:fixed;left:${from.x}px;top:${from.y}px;` +
      `width:${length}px;height:4px;background:#ffd166;transform-origin:0 50%;` +
      `transform:rotate(${angle}deg);pointer-events:none`;
    root.appendChild(line);
    setTimeout(() => line.remove(), 1200);
  };
  let drag = null;
  let pointerDrag = null;
  addEventListener('pointerdown', event => {
    pointerDrag = {x: event.clientX, y: event.clientY};
  }, true);
  addEventListener('pointermove', event => {
    move(event.clientX, event.clientY);
    if (event.buttons) hud.textContent = 'drag';
  }, true);
  addEventListener('pointerup', event => {
    if (pointerDrag) trail(pointerDrag, {x: event.clientX, y: event.clientY});
    pointerDrag = null;
  }, true);
  addEventListener('dragstart', event => {
    drag = {x: event.clientX, y: event.clientY};
    hud.textContent = 'drag start';
  }, true);
  addEventListener('drop', event => {
    if (drag) trail(drag, {x: event.clientX, y: event.clientY});
    drag = null;
    hud.textContent = 'drop';
  }, true);
  let typed = '';
  addEventListener('keydown', event => {
    if (event.key === 'Enter') typed = '';
    else if (event.key === 'Backspace') typed = typed.slice(0, -1);
    else if (event.key.length === 1) typed = (typed + event.key).slice(-28);
    hud.textContent = 'type: ' + typed;
  }, true);
  addEventListener('scroll', () => { hud.textContent = 'scroll ' + Math.round(scrollY) + 'px'; }, true);
})();
"""


def find_browser_port(task_dir: Path) -> int | None:
    needles = (
        str(task_dir / "openbrowser-profiles"),
        str(task_dir / "openbrowser-config" / "profiles"),
    )
    for process in psutil.process_iter(["cmdline"]):
        cmdline = process.info.get("cmdline") or []
        if not any(needle in part for needle in needles for part in cmdline):
            continue
        for part in cmdline:
            if part.startswith("--remote-debugging-port="):
                with contextlib.suppress(ValueError):
                    return int(part.split("=", 1)[1])
    return None


async def wait_for_browser_port(
    task_dir: Path,
    timeout_seconds: float,
    *,
    stop_event: asyncio.Event | None = None,
) -> int:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("capture stopped before the browser started")
        port = find_browser_port(task_dir)
        if port:
            return port
        await asyncio.sleep(0.2)
    raise TimeoutError("task browser did not expose a CDP port")


def page_targets(port: int, timeout: float = 20.0) -> list[dict]:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/json", timeout=2) as response:
                targets = json.load(response)
            pages = [
                target for target in targets if target.get("type") == "page" and target.get("webSocketDebuggerUrl")
            ]
            if pages:
                return pages
        except Exception as exc:
            last_error = exc
        time.sleep(0.1)
    raise RuntimeError(f"no CDP page target: {last_error}")


def page_target(port: int, timeout: float = 20.0, *, target_url: str | None = None) -> str:
    pages = page_targets(port, timeout)

    def score(target: dict) -> int:
        url = str(target.get("url") or "")
        if target_url and url.startswith(target_url):
            return 3
        if url.startswith(("http://", "https://")):
            return 2
        if url and url != "about:blank" and not url.startswith(("chrome://", "devtools://", "chrome-extension://")):
            return 1
        return 0

    return max(pages, key=score)["webSocketDebuggerUrl"]


def _completed_tool_step(line: str) -> bool:
    try:
        outer = json.loads(line)
        inner = json.loads(outer.get("line", ""))
    except (json.JSONDecodeError, TypeError, AttributeError):
        return False
    if inner.get("type") != "item.completed":
        return False
    item = inner.get("item") or {}
    return item.get("type") in {"mcp_tool_call", "command_execution"}


class HarnessCapture:
    """Capture harness-selected screenshots for one task."""

    def __init__(
        self,
        task_dir: Path,
        *,
        browser_timeout: float = 900.0,
        label: str = "Odysseys2",
        video: bool = False,
        state_expression: str | None = None,
        target_url: str | None = None,
    ) -> None:
        self.task_dir = task_dir
        self.output_dir = task_dir / "harness-screenshots"
        self.video_dir = task_dir / "harness-video"
        self.browser_timeout = browser_timeout
        self.label = label
        self.video_enabled = video
        self.state_expression = state_expression
        self.target_url = target_url
        self.state_path = task_dir / "harness-state.json"
        self.entries: list[dict] = []
        self.errors: list[str] = []
        self.video_frames: list[dict] = []
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._timeline_offset = 0
        self._step = 0

    def start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> dict:
        self._stop.set()
        if self._task is not None:
            await self._task
        if self.video_enabled:
            self.video_dir.mkdir(parents=True, exist_ok=True)
            (self.video_dir / "frames.jsonl").write_text(
                "".join(json.dumps(frame) + "\n" for frame in self.video_frames),
                encoding="utf-8",
            )
            (self.task_dir / "capture.json").write_text(
                json.dumps(
                    {
                        "task_id": self.label,
                        "label": self.label,
                        "frames_dir": str(self.video_dir),
                        "video": None,
                        "score_label": "post-production",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        receipt = {
            "ok": bool(self.entries),
            "screenshot_count": len(self.entries),
            "video_frame_count": len(self.video_frames),
            "steps_captured": sorted({entry["step"] for entry in self.entries if isinstance(entry.get("step"), int)}),
            "entries": self.entries,
            "errors": self.errors,
            "state_path": str(self.state_path) if self.state_path.is_file() else None,
        }
        (self.task_dir / "harness-capture.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return receipt

    def _save_frame(self, data: bytes, *, step: int | None, label: str) -> None:
        if not data:
            return
        name = f"step-{step:03d}.jpg" if step is not None else "final.jpg"
        path = self.output_dir / name
        path.write_bytes(data)
        self.entries.append(
            {
                "path": str(path),
                "step": step,
                "label": label,
                "source": "harness_cdp",
            }
        )

    def _read_new_steps(self) -> list[int]:
        timeline = self.task_dir / "codex-timeline.jsonl"
        if not timeline.is_file():
            return []
        lines = timeline.read_text(encoding="utf-8", errors="replace").splitlines()
        new_lines = lines[self._timeline_offset :]
        self._timeline_offset = len(lines)
        steps: list[int] = []
        for line in new_lines:
            if _completed_tool_step(line):
                self._step += 1
                steps.append(self._step)
        return steps

    def _write_state(self, value: Any) -> None:
        if value is None:
            return
        self.state_path.write_text(
            json.dumps(
                {
                    "source": "harness_cdp",
                    "expression": self.state_expression,
                    "value": value,
                    "captured_at": time.time(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    async def _capture_state(self, port: int) -> None:
        if not self.state_expression:
            return
        best: Any = None
        try:
            targets = await asyncio.to_thread(page_targets, port)
        except Exception as exc:
            self.errors.append(f"state_targets: {type(exc).__name__}: {exc}")
            return
        for target in targets:
            try:
                async with websockets.connect(target["webSocketDebuggerUrl"], max_size=64_000_000) as ws:
                    await ws.send(
                        json.dumps(
                            {
                                "id": 1,
                                "method": "Runtime.evaluate",
                                "params": {
                                    "expression": self.state_expression,
                                    "returnByValue": True,
                                    "awaitPromise": True,
                                },
                            }
                        )
                    )
                    while True:
                        message = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
                        if message.get("id") != 1:
                            continue
                        value = (message.get("result") or {}).get("result", {}).get("value")
                        if isinstance(value, str):
                            value = json.loads(value)
                        if value is not None:
                            best = value
                        break
            except Exception as exc:
                self.errors.append(f"state_capture: {type(exc).__name__}: {exc}")
                continue
            if isinstance(best, dict) and best.get("complete") is True:
                break
        self._write_state(best)

    async def _run(self) -> None:
        latest = b""
        port: int | None = None
        try:
            port = await wait_for_browser_port(
                self.task_dir,
                self.browser_timeout,
                stop_event=self._stop,
            )
            last_video_save = 0.0
            while not self._stop.is_set():
                ws_url = await asyncio.to_thread(page_target, port, target_url=self.target_url)
                try:
                    async with websockets.connect(ws_url, max_size=64_000_000) as ws:
                        next_id = 1

                        async def send(method: str, params: dict | None = None) -> int:
                            nonlocal next_id
                            message_id = next_id
                            next_id += 1
                            await ws.send(json.dumps({"id": message_id, "method": method, "params": params or {}}))
                            return message_id

                        async def call(method: str, params: dict | None = None) -> dict:
                            message_id = await send(method, params)
                            while True:
                                raw_message = await asyncio.wait_for(ws.recv(), timeout=10.0)
                                message = json.loads(raw_message)
                                if message.get("method") == "Page.screencastFrame":
                                    frame = message.get("params") or {}
                                    if frame.get("sessionId") is not None:
                                        await send(
                                            "Page.screencastFrameAck",
                                            {"sessionId": frame["sessionId"]},
                                        )
                                    continue
                                if message.get("id") == message_id:
                                    return message.get("result") or {}

                        await send("Page.enable")
                        overlay = OVERLAY.replace("__LABEL__", json.dumps(self.label))
                        await send("Page.addScriptToEvaluateOnNewDocument", {"source": overlay})
                        await send("Runtime.evaluate", {"expression": overlay})
                        if self.video_enabled:
                            self.video_dir.mkdir(parents=True, exist_ok=True)
                        await send(
                            "Page.startScreencast",
                            {
                                "format": "jpeg",
                                "quality": 80,
                                "maxWidth": 1280,
                                "maxHeight": 720,
                                "everyNthFrame": 1,
                            },
                        )
                        pending_steps: list[int] = []
                        latest = b""
                        last_target_check = time.monotonic()
                        last_state_capture = 0.0
                        while not self._stop.is_set():
                            pending_steps.extend(self._read_new_steps())
                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=0.1)
                            except TimeoutError:
                                raw = ""
                            except websockets.exceptions.ConnectionClosed:
                                break
                            if raw:
                                message = json.loads(raw)
                                if message.get("method") == "Page.screencastFrame":
                                    params = message["params"]
                                    latest = base64.b64decode(params["data"])
                                    await send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
                            if latest and pending_steps:
                                for step in pending_steps:
                                    self._save_frame(latest, step=step, label=f"after step {step}")
                                pending_steps.clear()
                            now = time.monotonic()
                            if self.video_enabled and latest and now - last_video_save >= VIDEO_FRAME_INTERVAL_SECONDS:
                                frame_index = len(self.video_frames)
                                frame_path = self.video_dir / f"frame-{frame_index:05d}.jpg"
                                frame_path.write_bytes(latest)
                                self.video_frames.append({"frame": frame_index, "path": str(frame_path), "time": now})
                                last_video_save = now
                            if now - last_target_check >= 1.0:
                                last_target_check = now
                                try:
                                    new_url = await asyncio.to_thread(page_target, port, target_url=self.target_url)
                                except Exception:
                                    new_url = ws_url
                                if new_url != ws_url:
                                    break
                            if self.state_expression and now - last_state_capture >= 1.0:
                                last_state_capture = now
                                try:
                                    result = await call(
                                        "Runtime.evaluate",
                                        {
                                            "expression": self.state_expression,
                                            "returnByValue": True,
                                            "awaitPromise": True,
                                        },
                                    )
                                    value = (result.get("result") or {}).get("value")
                                    if isinstance(value, str):
                                        value = json.loads(value)
                                    self._write_state(value)
                                except Exception as exc:
                                    self.errors.append(f"state_capture: {type(exc).__name__}: {exc}")
                        pending_steps.extend(self._read_new_steps())
                        if latest and pending_steps:
                            for step in pending_steps:
                                self._save_frame(latest, step=step, label=f"after step {step}")
                        if latest:
                            self._save_frame(latest, step=None, label="final harness frame")
                        with contextlib.suppress(Exception):
                            await send("Page.stopScreencast")
                except websockets.exceptions.ConnectionClosed:
                    pass
                if not self._stop.is_set():
                    await asyncio.sleep(0.2)
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            logger.warning("Harness capture unavailable for %s: %s", self.task_dir, exc)
        finally:
            if port is not None:
                await self._capture_state(port)
