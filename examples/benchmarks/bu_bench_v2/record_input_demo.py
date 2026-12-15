"""Record a labeled input-overlay demo on a live BU Bench target page.

This is not an agent run. It opens the same Target product page used by the
BU Bench review task in headless Chrome, injects a pointer and input HUD, and
drives real CDP mouse and keyboard input so the clip shows pointer movement,
typing, a drag with a visible trail, and scrolling.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import shutil
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

import websockets

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
TARGET = "https://www.target.com/p/irobot-roomba-vac-robot-vacuum-autoempty-dock/-/A-94371649"
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
)

OVERLAY = r"""
(() => {
  if (window.__obDemoOverlay && document.getElementById('ob-hud')) return;
  window.__obDemoOverlay = true;
  const css = `
  #ob-cur{position:fixed;left:0;top:0;width:30px;height:30px;margin:-2px 0 0 -2px;
  z-index:2147483647;pointer-events:none;filter:drop-shadow(0 2px 3px rgba(0,0,0,.55));
  transition:transform .09s linear}
  #ob-cur svg{width:30px;height:30px;display:block}
  #ob-halo{position:fixed;left:0;top:0;width:44px;height:44px;margin:-22px 0 0 -22px;border-radius:50%;
  border:3px solid rgba(255,209,102,.9);box-shadow:0 0 14px rgba(255,209,102,.65);
  z-index:2147483646;pointer-events:none;transition:transform .09s linear}
  #ob-hud{position:fixed;left:24px;bottom:24px;padding:9px 13px;border-radius:9px;
  background:rgba(17,17,17,.9);color:#fff;font:600 15px/1.25 -apple-system,system-ui,sans-serif;
  z-index:2147483647;pointer-events:none;max-width:76vw;white-space:nowrap;overflow:hidden}
  .ob-dot{position:fixed;width:10px;height:10px;margin:-5px 0 0 -5px;border-radius:50%;
  background:#ffd166;box-shadow:0 0 8px rgba(255,209,102,.9);z-index:2147483646;pointer-events:none;
  animation:ob-fade 1.6s ease-out forwards}
  @keyframes ob-fade{from{opacity:.95}to{opacity:0}}
  `;
  const style = document.createElement('style'); style.textContent = css;
  (document.head || document.documentElement).appendChild(style);
  const halo = document.createElement('div'); halo.id = 'ob-halo';
  const cur = document.createElement('div'); cur.id = 'ob-cur';
  cur.innerHTML = '<svg viewBox="0 0 24 24"><path d="M4 2 L4 20 L9 15.5 L12.5 22 L15.5 20.5 L12 14 L19 14 Z" fill="#111" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/></svg>';
  const hud = document.createElement('div'); hud.id = 'ob-hud';
  hud.textContent = 'BU Bench V2.1 input overlay demo';
  const mount = () => { (document.body || document.documentElement).appendChild(halo);
                        (document.body || document.documentElement).appendChild(cur);
                        (document.body || document.documentElement).appendChild(hud); };
  mount();
  const place = (x, y) => { const t = `translate(${x}px, ${y}px)`;
    cur.style.transform = t; halo.style.transform = t; };
  place(innerWidth / 2, innerHeight / 2);
  const dot = (x, y) => {
    const d = document.createElement('div'); d.className = 'ob-dot';
    d.style.left = x + 'px'; d.style.top = y + 'px';
    (document.body || document.documentElement).appendChild(d);
    setTimeout(() => d.remove(), 1600);
  };
  addEventListener('pointermove', (e) => {
    place(e.clientX, e.clientY);
    if (e.buttons) { dot(e.clientX, e.clientY); hud.textContent = 'drag'; }
  }, true);
  addEventListener('pointerdown', (e) => {
    place(e.clientX, e.clientY); dot(e.clientX, e.clientY); hud.textContent = 'drag';
  }, true);
  addEventListener('pointerup', () => { hud.textContent = 'drag released'; }, true);
  addEventListener('focusin', (e) => {
    const r = e.target && e.target.getBoundingClientRect ? e.target.getBoundingClientRect() : null;
    if (r && r.width) place(r.left + Math.min(r.width - 16, Math.max(16, r.width / 2)), r.top + r.height / 2);
  }, true);
  let typed = '';
  addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'Enter') typed = '';
    else if (e.key.length === 1) typed = (typed + e.key).slice(-24);
    hud.textContent = 'type: ' + typed;
  }, true);
  addEventListener('scroll', () => { hud.textContent = 'scroll ' + Math.round(scrollY) + 'px'; }, true);
})();
"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def page_target(port: int, timeout: float = 30.0) -> str:
    deadline = time.monotonic() + timeout
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as response:
                targets = json.load(response)
            for target in targets:
                if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                    return target["webSocketDebuggerUrl"]
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(0.25)
    raise RuntimeError(f"no page target: {last}")


async def run(out: Path, work: Path, seconds: float) -> dict:
    if work.exists():
        shutil.rmtree(work)
    frames = work / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    port = free_port()
    chrome = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={work / 'chrome'}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--hide-scrollbars",
            "--window-size=1280,720",
            f"--user-agent={UA}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = page_target(port)
        async with websockets.connect(ws_url, max_size=64_000_000) as ws:
            counter = 0

            async def send(method: str, params: dict | None = None) -> None:
                nonlocal counter
                counter += 1
                await ws.send(json.dumps({"id": counter, "method": method, "params": params or {}}))

            await send("Page.enable")
            await send("Page.addScriptToEvaluateOnNewDocument", {"source": OVERLAY})
            await send("Page.navigate", {"url": TARGET})
            await asyncio.sleep(7)
            await send("Runtime.evaluate", {"expression": OVERLAY})
            await send("Page.startScreencast", {"format": "jpeg", "quality": 82, "maxWidth": 1280, "maxHeight": 720, "everyNthFrame": 1})
            started = time.monotonic()
            count = 0
            times: list[float] = []
            stop = asyncio.Event()

            async def receive() -> None:
                nonlocal count
                while not stop.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    except websockets.exceptions.ConnectionClosed:
                        return
                    msg = json.loads(raw)
                    if msg.get("method") == "Page.screencastFrame":
                        params = msg["params"]
                        (frames / f"frame-{count:05d}.jpg").write_bytes(base64.b64decode(params["data"]))
                        times.append(time.monotonic() - started)
                        count += 1
                        await send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})

            receiver = asyncio.create_task(receive())

            async def mouse(kind: str, x: float, y: float, **extra: object) -> None:
                params = {"type": kind, "x": x, "y": y, **extra}
                await send("Input.dispatchMouseEvent", params)

            async def glide(x1: float, y1: float, x2: float, y2: float, steps: int = 18, buttons: int = 0) -> None:
                for i in range(1, steps + 1):
                    await mouse(
                        "mouseMoved",
                        x1 + (x2 - x1) * i / steps,
                        y1 + (y2 - y1) * i / steps,
                        buttons=buttons,
                    )
                    await asyncio.sleep(0.03)

            await glide(640, 360, 720, 87, steps=20)
            await mouse("mousePressed", 720, 87, button="left", buttons=1, clickCount=1)
            await mouse("mouseReleased", 720, 87, button="left", buttons=0, clickCount=1)
            await asyncio.sleep(0.3)
            await send("Input.dispatchKeyEvent", {"type": "rawKeyDown", "modifiers": 4, "key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65})
            await send("Input.dispatchKeyEvent", {"type": "keyUp", "modifiers": 4, "key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65})
            for ch in "robot vacuum":
                await send("Input.dispatchKeyEvent", {"type": "keyDown", "text": ch, "key": ch, "unmodifiedText": ch})
                await send("Input.dispatchKeyEvent", {"type": "keyUp", "key": ch})
                await asyncio.sleep(0.07)
            await asyncio.sleep(0.6)
            await send("Input.dispatchKeyEvent", {"type": "rawKeyDown", "key": "Escape", "code": "Escape", "windowsVirtualKeyCode": 27})
            await send("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Escape", "code": "Escape", "windowsVirtualKeyCode": 27})
            await asyncio.sleep(0.7)
            await glide(760, 322, 420, 322, steps=10)
            await mouse("mousePressed", 760, 322, button="left", buttons=1, clickCount=1)
            for i in range(1, 25):
                await mouse("mouseMoved", 760 - 340 * i / 24, 322, buttons=1)
                await asyncio.sleep(0.025)
            await mouse("mouseReleased", 420, 322, button="left", buttons=0, clickCount=1)
            await asyncio.sleep(0.8)
            await mouse("mousePressed", 900, 520, button="left", buttons=1, clickCount=1)
            await mouse("mouseReleased", 900, 520, button="left", buttons=0, clickCount=1)
            await send("Input.synthesizeScrollGesture", {"x": 900, "y": 520, "yDistance": -620, "speed": 900, "gestureSourceType": "mouse"})
            await asyncio.sleep(1.6)
            await send("Input.synthesizeScrollGesture", {"x": 900, "y": 520, "yDistance": 320, "speed": 900, "gestureSourceType": "mouse"})
            await asyncio.sleep(1.2)
            elapsed = time.monotonic() - started
            stop.set()
            with contextlib.suppress(Exception):
                await receiver
            await send("Page.stopScreencast")

        if count == 0:
            raise RuntimeError("no frames captured")
        concat = frames / "list.txt"
        lines: list[str] = []
        for i in range(count):
            end = times[i + 1] if i + 1 < count else elapsed
            lines.append(f"file '{(frames / f'frame-{i:05d}.jpg').as_posix()}'")
            lines.append(f"duration {max(end - times[i], 1 / 30):.4f}")
        lines.append(f"file '{(frames / f'frame-{count - 1:05d}.jpg').as_posix()}'")
        concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
                "-t", f"{min(seconds, elapsed):.3f}", "-vf",
                "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(out),
            ],
            check=True,
        )
        return {"frames": count, "seconds": round(min(seconds, elapsed), 2), "video": str(out)}
    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=10)
        except subprocess.TimeoutExpired:
            chrome.kill()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("/tmp/input-demo.mp4"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/input-demo-work"))
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    result = asyncio.run(run(args.out, args.work, args.seconds))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
