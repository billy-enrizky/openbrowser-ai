"""Record a real BU Bench agent run through a CDP screencast.

The runner starts a headless Chrome with a fixed remote-debugging port. This
recorder attaches to that browser, injects a cursor and input HUD into every
document, captures the page while the agent works, and encodes the frames with
music. The overlay reflects real DOM mouse, keyboard, and scroll events produced
by the agent's CDP input.

Usage:
    python record_run.py --task-id bu2-092 --budget 120 --out /tmp/bench.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import psutil
import websockets

REPO = Path(__file__).resolve().parents[3]
BENCH = Path(os.environ.get("BROWSER_USE_BENCHMARK_ROOT", "/Users/billy/Documents/browser-use-benchmark"))
BENCH_PY = BENCH / ".venv" / "bin" / "python3"
RUNNER = Path(__file__).with_name("run_codex_eval.py")
MUSIC = REPO / "docs" / "images" / "not-a-robot-speedrun.mp4"
OPENBROWSER_BIN = Path(os.environ.get("OPENBROWSER_BIN", REPO / ".venv" / "bin" / "openbrowser-ai"))

OVERLAY = r"""
(() => {
  if (window.__obBenchOverlay && document.getElementById('ob-hud')) return;
  window.__obBenchOverlay = true;
  const css = `
  #ob-cur{position:fixed;left:0;top:0;width:32px;height:32px;margin:-3px 0 0 -3px;
  z-index:2147483647;pointer-events:none;filter:drop-shadow(0 2px 3px rgba(0,0,0,.6));
  transition:transform .08s linear}
  #ob-cur svg{width:32px;height:32px;display:block}
  #ob-halo{position:fixed;left:0;top:0;width:46px;height:46px;margin:-23px 0 0 -23px;border-radius:50%;
  border:3px solid rgba(255,209,102,.95);box-shadow:0 0 16px rgba(255,209,102,.75);
  z-index:2147483646;pointer-events:none;transition:transform .08s linear}
  #ob-hud{position:fixed;left:24px;bottom:24px;padding:10px 14px;border-radius:9px;
  background:rgba(17,17,17,.92);color:#fff;font:600 16px/1.3 -apple-system,system-ui,sans-serif;
  z-index:2147483647;pointer-events:none;max-width:76vw;white-space:nowrap;overflow:hidden}
  #ob-key{position:fixed;left:0;top:0;padding:5px 9px;border-radius:7px;background:#ffd166;color:#111;
  font:700 14px/1.2 -apple-system,system-ui,sans-serif;z-index:2147483647;pointer-events:none;
  box-shadow:0 2px 6px rgba(0,0,0,.35);opacity:0;transition:opacity .12s}
  #ob-scroll{position:fixed;right:22px;top:50%;padding:6px 10px;border-radius:8px;
  background:rgba(17,17,17,.9);color:#ffd166;font:700 14px/1.2 -apple-system,system-ui,sans-serif;
  z-index:2147483647;pointer-events:none;opacity:0;transition:opacity .2s}
  .ob-rip{position:fixed;width:20px;height:20px;margin:-10px 0 0 -10px;border-radius:50%;
  border:3px solid #ffd166;z-index:2147483646;pointer-events:none;
  animation:ob-rip .6s ease-out forwards}
  @keyframes ob-rip{from{transform:scale(.4);opacity:1}to{transform:scale(3.4);opacity:0}}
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
  hud.textContent = 'BU Bench V2.1';
  const key = document.createElement('div'); key.id = 'ob-key';
  const scrollPill = document.createElement('div'); scrollPill.id = 'ob-scroll';
  const mount = () => { const root = document.body || document.documentElement;
    root.appendChild(halo); root.appendChild(cur); root.appendChild(hud); root.appendChild(key); root.appendChild(scrollPill); };
  mount();
  const place = (x, y) => {
    const t = `translate(${x}px, ${y}px)`;
    cur.style.transform = t; halo.style.transform = t;
    key.style.transform = `translate(${x + 18}px, ${y - 46}px)`;
  };
  place(innerWidth / 2, innerHeight / 2);
  let typed = '';
  let keyTimer = 0;
  let scrollTimer = 0;
  const showKey = (text) => { key.textContent = text; key.style.opacity = 1;
    clearTimeout(keyTimer); keyTimer = setTimeout(() => { key.style.opacity = 0; }, 900); };
  const dot = (x, y) => { const d = document.createElement('div'); d.className = 'ob-dot';
    d.style.left = x + 'px'; d.style.top = y + 'px';
    (document.body || document.documentElement).appendChild(d);
    setTimeout(() => d.remove(), 1600); };
  addEventListener('mousemove', (e) => place(e.clientX, e.clientY), true);
  addEventListener('pointermove', (e) => {
    place(e.clientX, e.clientY);
    if (e.buttons) { dot(e.clientX, e.clientY); hud.textContent = 'drag'; }
  }, true);
  addEventListener('mousedown', (e) => {
    place(e.clientX, e.clientY);
    const r = document.createElement('div'); r.className = 'ob-rip';
    r.style.left = e.clientX + 'px'; r.style.top = e.clientY + 'px';
    (document.body || document.documentElement).appendChild(r);
    setTimeout(() => r.remove(), 650);
    hud.textContent = 'click'; showKey('CLICK');
  }, true);
  addEventListener('pointerup', () => { hud.textContent = 'drag released'; }, true);
  addEventListener('focusin', (e) => {
    const r = e.target && e.target.getBoundingClientRect ? e.target.getBoundingClientRect() : null;
    if (r && r.width) place(r.left + Math.min(r.width - 18, Math.max(18, r.width / 2)), r.top + r.height / 2);
  }, true);
  addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'Enter') { typed = ''; showKey('ENTER'); hud.textContent = 'type: '; return; }
    if (e.key.length === 1) { typed = (typed + e.key).slice(-32); showKey(e.key === ' ' ? 'SPACE' : e.key); }
    hud.textContent = 'type: ' + typed;
  }, true);
  addEventListener('scroll', () => {
    hud.textContent = 'scroll ' + Math.round(scrollY) + 'px';
    scrollPill.textContent = 'SCROLL ' + Math.round(scrollY);
    scrollPill.style.opacity = 1;
    clearTimeout(scrollTimer); scrollTimer = setTimeout(() => { scrollPill.style.opacity = 0; }, 900);
  }, true);
})();
"""


def find_port(task_dir: Path) -> int | None:
    candidates = {str(task_dir), str(task_dir.resolve())}
    needles = {f"--user-data-dir={value.rstrip('/')}" for value in candidates}
    for process in psutil.process_iter(["cmdline"]):
        cmdline = process.info.get("cmdline") or []
        if not any(needle in part for part in cmdline for needle in needles):
            continue
        for part in cmdline:
            if part.startswith("--remote-debugging-port="):
                try:
                    return int(part.split("=", 1)[1])
                except ValueError:
                    return None
    return None


async def wait_for_port(task_dir: Path, timeout: float = 90.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        port = find_port(task_dir)
        if port:
            return port
        await asyncio.sleep(0.25)
    raise TimeoutError("browser port not found")


def page_target(port: int, timeout: float = 20.0) -> str:
    deadline = time.monotonic() + timeout
    last: Exception | None = None
    fallback: str | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as response:
                targets = json.load(response)
            pages = [
                target for target in targets
                if target.get("type") == "page" and target.get("webSocketDebuggerUrl")
            ]
            for target in pages:
                if target.get("url") not in ("", "about:blank"):
                    return target["webSocketDebuggerUrl"]
            if pages and fallback is None:
                fallback = pages[0]["webSocketDebuggerUrl"]
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(0.25)
    if fallback is not None:
        return fallback
    raise RuntimeError(f"no page target: {last}")


async def record(task_id: str, out_dir: Path, budget: int, video: Path, max_seconds: float, prompt_style: str = "requirements", reserve: int = 18) -> dict:
    task_dir = out_dir / task_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OPENBROWSER_CODEX_MODEL"] = env.get("OPENBROWSER_CODEX_MODEL", "")
    command = [
        str(BENCH_PY), str(RUNNER),
        "--benchmark-root", str(BENCH),
        "--output-dir", str(out_dir),
        "--transport", "mcp",
        "--prompt-style", prompt_style,
        "--task-timeout", str(budget),
        "--exec-timeout-reserve", str(reserve),
        "--reasoning-effort", "medium",
        "--concurrency", "1",
        "--judge", "none",
        "--task-ids", task_id,
        "--openbrowser-bin", str(OPENBROWSER_BIN),
    ]
    log = open(out_dir / "runner.log", "w", encoding="utf-8")
    runner = subprocess.Popen(command, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    try:
        port = await wait_for_port(task_dir)
        ws_url = page_target(port)
        count = 0
        times: list[float] = []
        started = time.monotonic()
        async with websockets.connect(ws_url, max_size=64_000_000) as ws:
            async def send(method: str, params: dict | None = None, msg_id: int = 1) -> None:
                await ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))

            await send("Page.enable", msg_id=1)
            await send("Page.addScriptToEvaluateOnNewDocument", {"source": OVERLAY}, msg_id=2)
            await send("Runtime.evaluate", {"expression": OVERLAY}, msg_id=3)

            async def reinject() -> None:
                await asyncio.sleep(0.35)
                with contextlib.suppress(Exception):
                    await send("Runtime.evaluate", {"expression": OVERLAY})
            await send(
                "Page.startScreencast",
                {"format": "jpeg", "quality": 82, "maxWidth": 1280, "maxHeight": 720, "everyNthFrame": 1},
                msg_id=4,
            )
            last_save = time.monotonic()
            while True:
                if (task_dir / "result.json").exists() or runner.poll() is not None:
                    break
                if time.monotonic() - started > max_seconds + 15:
                    break
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed:
                    break
                message = json.loads(raw)
                method = message.get("method")
                if method == "Page.screencastFrame":
                    params = message["params"]
                    (frames_dir / f"frame-{count:05d}.jpg").write_bytes(base64.b64decode(params["data"]))
                    times.append(time.monotonic() - started)
                    count += 1
                    last_save = time.monotonic()
                    try:
                        await send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}, msg_id=1000 + count)
                    except Exception:  # noqa: BLE001
                        break
                elif method == "Page.frameNavigated":
                    frame = (message.get("params") or {}).get("frame") or {}
                    if not frame.get("parentId"):
                        asyncio.create_task(reinject())
                elif method == "Page.screencastFrameStop":
                    break
            with contextlib.suppress(Exception):
                await send("Page.stopScreencast", msg_id=900000)
        elapsed = max(time.monotonic() - started, 0.001)
        if count == 0:
            raise RuntimeError("no frames captured")
        fps = round(count / elapsed, 3)
        concat = frames_dir / "list.txt"
        lines: list[str] = []
        for index in range(count):
            end = times[index + 1] if index + 1 < count else elapsed
            duration = max(end - times[index], 1 / 30)
            lines.append(f"file '{frames_dir / f'frame-{index:05d}.jpg'}'")
            lines.append(f"duration {duration:.4f}")
        lines.append(f"file '{frames_dir / f'frame-{count - 1:05d}.jpg'}'")
        concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
        silent = out_dir / "capture-silent.mp4"
        limit = min(max_seconds, elapsed)
        await asyncio.to_thread(
            subprocess.run,
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
             "-t", f"{limit:.3f}", "-vf", "fps=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(silent)],
            check=True,
        )
        audio = out_dir / "music.m4a"
        await asyncio.to_thread(
            subprocess.run,
            ["ffmpeg", "-y", "-v", "error", "-i", str(MUSIC), "-vn", "-c:a", "aac", str(audio)],
            check=True,
        )
        await asyncio.to_thread(
            subprocess.run,
            ["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-stream_loop", "-1", "-i", str(audio),
             "-map", "0:v:0", "-map", "1:a:0", "-shortest", "-c:v", "copy", "-c:a", "aac", str(video)],
            check=True,
        )
        return {"task_id": task_id, "frames": count, "capture_seconds": round(elapsed, 2), "fps": fps, "video": str(video)}
    finally:
        if runner.poll() is None:
            runner.terminate()
            try:
                runner.wait(timeout=10)
            except subprocess.TimeoutExpired:
                runner.kill()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--budget", type=int, default=120)
    parser.add_argument("--prompt-style", default="requirements", choices=["requirements", "oneshot"])
    parser.add_argument("--reserve", type=int, default=18)
    parser.add_argument("--max-seconds", type=float, default=59.5)
    parser.add_argument("--out", type=Path, default=Path("/tmp/bu-bench-run.mp4"))
    parser.add_argument("--dir", type=Path, default=Path("/tmp/bu-bench-record"))
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(record(args.task_id, args.dir, args.budget, args.out, args.max_seconds, args.prompt_style, args.reserve))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
