#!/usr/bin/env python3
"""Record a scripted, non-agent input demonstration on the deterministic fixture.

The recorder starts the loopback fixture and a real headless Chrome, attaches the
independent CDP harness, then drives trusted mouse, keyboard, drag, and scroll
input through raw CDP. No Codex process or benchmark task is involved. The
resulting capture is labeled ``INPUT DEMO`` and can be passed to
``build_capture_manifest.py --input-demo``.

Usage:
    uv run --locked python examples/benchmarks/odysseys2/record_input_demo.py \
        --out local_docs/verification/odysseys2/input-demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import websockets
from deterministic_fixture import EXPECTED_TEXT, start_fixture_server
from harness_capture import HarnessCapture
from record_run import build_encode_command, page_target, write_frame_concat

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("odysseys2.input_demo")

WIDTH = 1280
HEIGHT = 720
FPS = 30


def chrome_binary() -> str:
    candidates = [
        os.environ.get("OPENBROWSER_CHROME_PATH"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError("Chrome binary not found; set OPENBROWSER_CHROME_PATH")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class CDP:
    def __init__(self, websocket: Any) -> None:
        self.websocket = websocket
        self.next_id = 0

    async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.next_id += 1
        message_id = self.next_id
        await self.websocket.send(json.dumps({"id": message_id, "method": method, "params": params or {}}))
        while True:
            message = json.loads(await self.websocket.recv())
            if message.get("id") != message_id:
                continue
            if message.get("error"):
                raise RuntimeError(f"{method}: {message['error']}")
            return message.get("result") or {}

    async def evaluate(self, expression: str) -> Any:
        result = await self.send(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        if result.get("exceptionDetails"):
            raise RuntimeError(f"Runtime.evaluate failed: {result['exceptionDetails']}")
        return (result.get("result") or {}).get("value")


async def center(cdp: CDP, selector: str) -> tuple[float, float]:
    rect = await cdp.evaluate(
        "(() => {"
        f"const r = document.querySelector({json.dumps(selector)}).getBoundingClientRect();"
        "return {x:r.left + r.width / 2, y:r.top + r.height / 2};"
        "})()"
    )
    if not isinstance(rect, dict):
        raise RuntimeError(f"missing element: {selector}")
    return float(rect["x"]), float(rect["y"])


async def mouse(cdp: CDP, kind: str, x: float, y: float, **extra: Any) -> None:
    await cdp.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, **extra})


async def click(cdp: CDP, x: float, y: float) -> None:
    await mouse(cdp, "mouseMoved", x, y)
    await mouse(cdp, "mousePressed", x, y, button="left", buttons=1, clickCount=1)
    await mouse(cdp, "mouseReleased", x, y, button="left", buttons=0, clickCount=1)


async def type_text(cdp: CDP, text: str) -> None:
    for char in text:
        await cdp.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": char, "text": char})
        await cdp.send("Input.dispatchKeyEvent", {"type": "keyUp", "key": char})
        await asyncio.sleep(0.03)


async def drag(cdp: CDP, start: tuple[float, float], end: tuple[float, float]) -> None:
    await mouse(cdp, "mouseMoved", *start)
    await mouse(cdp, "mousePressed", *start, button="left", buttons=1, clickCount=1)
    for step in range(1, 13):
        x = start[0] + (end[0] - start[0]) * step / 12
        y = start[1] + (end[1] - start[1]) * step / 12
        await mouse(cdp, "mouseMoved", x, y, button="left", buttons=1)
        await asyncio.sleep(0.03)
    await mouse(cdp, "mouseReleased", *end, button="left", buttons=0, clickCount=1)


async def wait_ready(cdp: CDP, timeout_seconds: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if await cdp.evaluate("document.readyState") == "complete":
            return
        await asyncio.sleep(0.1)
    raise TimeoutError("fixture page did not load")


def prepare_output(out_dir: Path) -> Path:
    resolved = out_dir.expanduser().resolve()
    if resolved.exists():
        shutil.rmtree(resolved)
    (resolved / "openbrowser-profiles" / "input-demo").mkdir(parents=True, exist_ok=True)
    return resolved


async def record(out_dir: Path, *, video: Path | None = None) -> dict[str, Any]:
    out_dir = await asyncio.to_thread(prepare_output, out_dir)
    profile_root = out_dir / "openbrowser-profiles" / "input-demo"
    video = (video or out_dir / "input-demo.mp4").expanduser().resolve()
    server = start_fixture_server()
    port = free_port()
    log_path = out_dir / "chrome.log"
    log = await asyncio.to_thread(log_path.open, "w", encoding="utf-8")
    process = await asyncio.to_thread(
        subprocess.Popen,
        [
            chrome_binary(),
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile_root}",
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-component-update",
            f"--window-size={WIDTH},{HEIGHT}",
            "about:blank",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    capture = HarnessCapture(out_dir, browser_timeout=30.0, label="INPUT DEMO", video=True)
    capture.start()
    started = time.monotonic()
    try:
        ws_url = page_target(port)
        async with websockets.connect(ws_url, max_size=64_000_000) as websocket:
            cdp = CDP(websocket)
            await cdp.send("Page.enable")
            await cdp.send("Runtime.enable")
            await cdp.send("Page.navigate", {"url": server.url})
            await wait_ready(cdp)
            await asyncio.sleep(1.0)

            field = await center(cdp, "#fixture-text")
            await click(cdp, *field)
            await type_text(cdp, EXPECTED_TEXT)

            button = await center(cdp, "#click-button")
            for _ in range(3):
                await click(cdp, *button)
                await asyncio.sleep(0.15)

            item = await center(cdp, "#drag-item")
            target = await center(cdp, "#drop-target")
            await drag(cdp, item, target)
            await asyncio.sleep(0.4)

            await mouse(cdp, "mouseWheel", WIDTH / 2, HEIGHT / 2, deltaX=0, deltaY=1200)
            await asyncio.sleep(1.5)
            state = server.wait_for_completion(timeout=10.0)
            await asyncio.sleep(0.5)
    finally:
        receipt = await capture.stop()
        await asyncio.to_thread(process.terminate)
        try:
            await asyncio.to_thread(process.wait, timeout=10)
        except subprocess.TimeoutExpired:
            await asyncio.to_thread(process.kill)
            await asyncio.to_thread(process.wait, timeout=10)
        await asyncio.to_thread(log.close)
        server.stop()
    elapsed = max(time.monotonic() - started, 1.0 / FPS)
    frames = [frame["time"] for frame in capture.video_frames]
    if not frames:
        raise RuntimeError(f"no input-demo frames captured: {receipt}")
    first = frames[0]
    timestamps = [stamp - first for stamp in frames]
    concat = write_frame_concat(capture.video_dir, timestamps, elapsed, FPS)
    await asyncio.to_thread(video.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(subprocess.run, build_encode_command(concat, video, fps=FPS, duration=elapsed), check=True)
    manifest = {
        "task_id": "input-demo",
        "label": "INPUT DEMO - scripted trusted input, not an Odysseys2 agent run",
        "source": "deterministic_fixture",
        "agent_run": False,
        "frames": len(frames),
        "capture_seconds": round(elapsed, 3),
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "codec": "h264",
        "video": str(video),
        "frames_dir": str(capture.video_dir),
        "capture_receipt": receipt,
        "state": state,
    }
    (out_dir / "capture.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", type=Path, default=None)
    args = parser.parse_args()
    result = asyncio.run(record(args.out, video=args.video))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
