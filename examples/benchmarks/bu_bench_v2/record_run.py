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
  if (window.__obBenchOverlay) return;
  window.__obBenchOverlay = true;
  const css = `
  #ob-cur{position:fixed;left:0;top:0;width:26px;height:26px;margin:-13px 0 0 -13px;border-radius:50%;
  border:3px solid #fff;background:rgba(255,255,255,.18);
  box-shadow:0 0 0 2px rgba(0,0,0,.55),0 3px 10px rgba(0,0,0,.4);
  transition:transform .22s cubic-bezier(.2,.7,.2,1);z-index:2147483647;pointer-events:none}
  #ob-cur:after{content:"";position:absolute;left:50%;top:50%;width:6px;height:6px;margin:-3px 0 0 -3px;
  border-radius:50%;background:#fff}
  .ob-rip{position:fixed;width:18px;height:18px;margin:-9px 0 0 -9px;border-radius:50%;
  border:3px solid #ffd166;z-index:2147483646;pointer-events:none;
  animation:ob-rip .55s ease-out forwards}
  @keyframes ob-rip{from{transform:scale(.4);opacity:1}to{transform:scale(3.2);opacity:0}}
  #ob-hud{position:fixed;left:24px;bottom:24px;padding:8px 12px;border-radius:8px;
  background:rgba(17,17,17,.86);color:#fff;font:600 14px/1.25 -apple-system,system-ui,sans-serif;
  z-index:2147483647;pointer-events:none;max-width:70vw;white-space:nowrap;overflow:hidden}
  `;
  const style = document.createElement('style'); style.textContent = css;
  (document.head || document.documentElement).appendChild(style);
  const cur = document.createElement('div'); cur.id = 'ob-cur';
  const hud = document.createElement('div'); hud.id = 'ob-hud';
  hud.textContent = 'BU Bench V2.1';
  const mount = () => { (document.body || document.documentElement).appendChild(cur);
                        (document.body || document.documentElement).appendChild(hud); };
  mount();
  let typed = '';
  const place = (x, y) => { cur.style.transform = `translate(${x}px, ${y}px)`; };
  place(innerWidth / 2, innerHeight / 2);
  addEventListener('mousemove', (e) => place(e.clientX, e.clientY), true);
  addEventListener('mousedown', (e) => {
    place(e.clientX, e.clientY);
    const r = document.createElement('div'); r.className = 'ob-rip';
    r.style.left = e.clientX + 'px'; r.style.top = e.clientY + 'px';
    (document.body || document.documentElement).appendChild(r);
    setTimeout(() => r.remove(), 600);
    hud.textContent = 'click';
  }, true);
  addEventListener('keydown', (e) => {
    if (e.key === 'Enter') typed = '';
    else if (e.key.length === 1) typed = (typed + e.key).slice(-24);
    hud.textContent = 'type: ' + typed;
  }, true);
  addEventListener('scroll', () => { hud.textContent = 'scroll ' + Math.round(scrollY) + 'px'; }, true);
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
