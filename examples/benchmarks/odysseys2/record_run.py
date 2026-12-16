"""Record a real Odysseys2 agent run through a CDP screencast.

The Odysseys2 runner starts an isolated Chrome whose ``--user-data-dir`` lives
under ``<output-dir>/<task-id>/openbrowser-profiles``. This recorder discovers
that browser by profile path, injects a persistent input overlay before and
after navigation, captures timestamped screencast frames, and encodes H.264.

Score labels are post-production metadata. They are intentionally not part of
the recording overlay; the overlay carries only the task ID and a caller-supplied
label.

Usage:
    python record_run.py --task-id cmub-001 --task-timeout 0 \
        --benchmark-root local_docs/external/odysseys2-benchmark \
        --dir /tmp/odysseys2-record --out /tmp/cmub-001.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import psutil
import websockets

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("odysseys2.record")

REPO = Path(__file__).resolve().parents[3]
RUNNER = Path(__file__).with_name("run_codex_eval.py")
DEFAULT_BENCHMARK_ROOT = REPO / "local_docs" / "external" / "odysseys2-benchmark"
FPS = 30
WIDTH = 1280
HEIGHT = 720

OVERLAY_TEMPLATE = r"""
(() => {
  const TASK_ID = __OB_TASK_ID__;
  const LABEL = __OB_LABEL__;
  if (window.__obOdysseyOverlay && document.getElementById('ob-cur')) return;
  window.__obOdysseyOverlay = true;
  const css = `
  #ob-cur{position:fixed;left:0;top:0;width:30px;height:30px;margin:-2px 0 0 -2px;
  z-index:2147483647;pointer-events:none;filter:drop-shadow(0 2px 3px rgba(0,0,0,.65));
  transition:transform .07s linear}
  #ob-cur svg{width:30px;height:30px;display:block}
  #ob-halo{position:fixed;left:0;top:0;width:46px;height:46px;margin:-23px 0 0 -23px;border-radius:50%;
  border:3px solid rgba(255,209,102,.95);box-shadow:0 0 16px rgba(255,209,102,.75);
  z-index:2147483646;pointer-events:none;transition:transform .07s linear}
  #ob-task{position:fixed;left:18px;top:18px;padding:8px 12px;border-radius:8px;
  background:rgba(17,17,17,.9);color:#fff;font:700 15px/1.3 -apple-system,system-ui,sans-serif;
  z-index:2147483647;pointer-events:none;max-width:80vw;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis;border:1px solid rgba(255,255,255,.35)}
  #ob-hud{position:fixed;left:24px;bottom:24px;padding:9px 13px;border-radius:9px;
  background:rgba(17,17,17,.9);color:#fff;font:600 15px/1.25 -apple-system,system-ui,sans-serif;
  z-index:2147483647;pointer-events:none;max-width:76vw;white-space:nowrap;overflow:hidden}
  .ob-ring{position:fixed;width:20px;height:20px;margin:-10px 0 0 -10px;border-radius:50%;
  border:4px solid #ffd166;box-shadow:0 0 0 2px rgba(0,0,0,.55);z-index:2147483646;pointer-events:none;
  animation:ob-ring .55s ease-out forwards}
  @keyframes ob-ring{from{transform:scale(.4);opacity:1}to{transform:scale(3.4);opacity:0}}
  .ob-dot{position:fixed;width:10px;height:10px;margin:-5px 0 0 -5px;border-radius:50%;
  background:#ffd166;box-shadow:0 0 8px rgba(255,209,102,.95);z-index:2147483646;pointer-events:none;
  animation:ob-fade 1.6s ease-out forwards}
  @keyframes ob-fade{from{opacity:.95}to{opacity:0}}
  `;
  const style = document.createElement('style'); style.textContent = css;
  (document.head || document.documentElement).appendChild(style);
  const halo = document.createElement('div'); halo.id = 'ob-halo';
  const cur = document.createElement('div'); cur.id = 'ob-cur';
  cur.innerHTML = '<svg viewBox="0 0 24 24"><path d="M4 2 L4 20 L9 15.5 L12.5 22 '
    + 'L15.5 20.5 L12 14 L19 14 Z" fill="#111" stroke="#fff" stroke-width="1.8" '
    + 'stroke-linejoin="round"/></svg>';
  const task = document.createElement('div'); task.id = 'ob-task';
  task.textContent = TASK_ID + ' | ' + LABEL;
  const hud = document.createElement('div'); hud.id = 'ob-hud';
  hud.textContent = 'ready';
  const mount = () => {
    const root = document.body || document.documentElement;
    if (!document.getElementById('ob-halo')) root.appendChild(halo);
    if (!document.getElementById('ob-cur')) root.appendChild(cur);
    if (!document.getElementById('ob-task')) root.appendChild(task);
    if (!document.getElementById('ob-hud')) root.appendChild(hud);
  };
  mount();
  const place = (x, y) => {
    const t = `translate(${x}px, ${y}px)`;
    cur.style.transform = t; halo.style.transform = t;
  };
  place(innerWidth / 2, innerHeight / 2);
  const ring = (x, y) => {
    const node = document.createElement('div'); node.className = 'ob-ring';
    node.style.left = x + 'px'; node.style.top = y + 'px';
    (document.body || document.documentElement).appendChild(node);
    setTimeout(() => node.remove(), 600);
  };
  const dot = (x, y) => {
    const node = document.createElement('div'); node.className = 'ob-dot';
    node.style.left = x + 'px'; node.style.top = y + 'px';
    (document.body || document.documentElement).appendChild(node);
    setTimeout(() => node.remove(), 1600);
  };
  let dragActive = false;
  addEventListener('pointermove', (e) => {
    place(e.clientX, e.clientY);
    if (e.buttons) {
      dragActive = true; dot(e.clientX, e.clientY); hud.textContent = 'drag';
    }
  }, true);
  addEventListener('pointerdown', (e) => {
    place(e.clientX, e.clientY); ring(e.clientX, e.clientY); dot(e.clientX, e.clientY);
    dragActive = false; hud.textContent = 'click';
  }, true);
  addEventListener('pointerup', () => {
    hud.textContent = dragActive ? 'drag released' : 'click';
    dragActive = false;
  }, true);
  addEventListener('focusin', (e) => {
    const r = e.target && e.target.getBoundingClientRect ? e.target.getBoundingClientRect() : null;
    if (r && r.width) {
      place(r.left + Math.min(r.width - 16, Math.max(16, r.width / 2)), r.top + r.height / 2);
    }
  }, true);
  let typed = '';
  addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'Enter') typed = '';
    else if (e.key === 'Backspace') typed = typed.slice(0, -1);
    else if (e.key.length === 1) typed = (typed + e.key).slice(-28);
    hud.textContent = 'type: ' + typed;
  }, true);
  addEventListener('scroll', () => {
    hud.textContent = 'scroll ' + Math.round(scrollY) + 'px';
  }, true);
  setInterval(mount, 1000);
})();
"""


def build_overlay(task_id: str, label: str) -> str:
    """Return the overlay script with the task ID and post-recording label."""
    return OVERLAY_TEMPLATE.replace("__OB_TASK_ID__", json.dumps(task_id)).replace("__OB_LABEL__", json.dumps(label))


def build_runner_command(
    *,
    task_id: str,
    benchmark_root: Path,
    transport: str,
    task_timeout: int,
    judge: str,
    output_dir: Path,
    runner: Path = RUNNER,
    python_bin: Path | None = None,
    openbrowser_bin: Path | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build the Odysseys2 runner command for one recorded task."""
    command = [
        str(python_bin or Path(sys.executable)),
        str(runner),
        "--benchmark-root",
        str(benchmark_root),
        "--transport",
        transport,
        "--task-ids",
        task_id,
        "--task-timeout",
        str(task_timeout),
        "--judge",
        judge,
        "--output-dir",
        str(output_dir),
    ]
    if openbrowser_bin is not None:
        command.extend(["--openbrowser-bin", str(openbrowser_bin)])
    command.extend(extra_args)
    return command


def _resolved(path: Path) -> str:
    try:
        return str(path.expanduser().resolve())
    except OSError:
        return str(path.expanduser().absolute())


def profile_matches(user_data_dir: str, profile_root: Path) -> bool:
    """True when a Chrome profile directory belongs to this task's profile root."""
    root = _resolved(profile_root).rstrip(os.sep)
    candidate = _resolved(Path(user_data_dir)).rstrip(os.sep)
    return candidate == root or candidate.startswith(root + os.sep)


def find_browser_port(profile_root: Path) -> int | None:
    """Find the task Chrome DevTools port by its ``--user-data-dir`` profile path."""
    roots = [profile_root]
    if profile_root.name == "openbrowser-profiles":
        roots.append(profile_root.parent / "openbrowser-config" / "profiles")
    for process in psutil.process_iter(["cmdline"]):
        cmdline = process.info.get("cmdline") or []
        user_data_dir = next(
            (part.split("=", 1)[1] for part in cmdline if part.startswith("--user-data-dir=")),
            None,
        )
        if not user_data_dir or not any(profile_matches(user_data_dir, root) for root in roots):
            continue
        for part in cmdline:
            if part.startswith("--remote-debugging-port="):
                try:
                    return int(part.split("=", 1)[1])
                except ValueError:
                    return None
    return None


async def wait_for_port(profile_root: Path, max_wait: float = 120.0) -> int:
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        port = find_browser_port(profile_root)
        if port:
            return port
        await asyncio.sleep(0.25)
    raise TimeoutError(f"browser port not found for profile root {profile_root}")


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
        except Exception as exc:
            last = exc
        time.sleep(0.25)
    raise RuntimeError(f"no page target: {last}")


def build_encode_command(
    concat_file: Path,
    output: Path,
    *,
    fps: int = FPS,
    duration: float | None = None,
) -> list[str]:
    """Build the H.264 encode command for timestamped screencast frames."""
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-vf",
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},"
        "format=yuv420p,setrange=tv",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        "-an",
    ]
    if duration is not None:
        command.extend(["-t", f"{duration:.6f}"])
    command.append(str(output))
    return command


def write_frame_concat(frames_dir: Path, timestamps: Sequence[float], elapsed: float, fps: int = FPS) -> Path:
    """Write an ffconcat file whose durations follow measured frame timestamps."""
    concat = frames_dir / "list.txt"
    lines: list[str] = []
    minimum = 1.0 / fps
    for index, stamp in enumerate(timestamps):
        end = timestamps[index + 1] if index + 1 < len(timestamps) else elapsed
        duration = max(end - stamp, minimum)
        lines.append(f"file '{(frames_dir / f'frame-{index:05d}.jpg').as_posix()}'")
        lines.append(f"duration {duration:.6f}")
    if timestamps:
        lines.append(f"file '{(frames_dir / f'frame-{len(timestamps) - 1:05d}.jpg').as_posix()}'")
    concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return concat


async def record(
    *,
    task_id: str,
    benchmark_root: Path,
    out_dir: Path,
    video: Path,
    transport: str = "mcp",
    task_timeout: int = 0,
    judge: str = "none",
    label: str = "Odysseys2 agent run",
    max_seconds: float = 300.0,
    fps: int = FPS,
    runner: Path = RUNNER,
    openbrowser_bin: Path | None = None,
) -> dict[str, Any]:
    """Record one Odysseys2 task and return its capture manifest."""
    task_dir = out_dir / task_id
    capture_dir = out_dir / "captures" / task_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    if capture_dir.exists():
        shutil.rmtree(capture_dir)
    frames_dir = capture_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    command = build_runner_command(
        task_id=task_id,
        benchmark_root=benchmark_root,
        transport=transport,
        task_timeout=task_timeout,
        judge=judge,
        output_dir=out_dir,
        runner=runner,
        openbrowser_bin=openbrowser_bin,
    )
    log_path = capture_dir / "runner.log"
    log = await asyncio.to_thread(open, log_path, "w", encoding="utf-8")
    runner_process = await asyncio.to_thread(subprocess.Popen, command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    timestamps: list[float] = []
    started = time.monotonic()
    try:
        profile_root = task_dir / "openbrowser-profiles"
        port = await wait_for_port(profile_root)
        ws_url = page_target(port)
        async with websockets.connect(ws_url, max_size=64_000_000) as ws:
            counter = 0

            async def send(method: str, params: dict | None = None) -> int:
                nonlocal counter
                counter += 1
                await ws.send(json.dumps({"id": counter, "method": method, "params": params or {}}))
                return counter

            overlay = build_overlay(task_id, label)
            await send("Page.enable")
            await send("Page.addScriptToEvaluateOnNewDocument", {"source": overlay})
            await send("Runtime.evaluate", {"expression": overlay})
            await send(
                "Page.startScreencast",
                {
                    "format": "jpeg",
                    "quality": 82,
                    "maxWidth": WIDTH,
                    "maxHeight": HEIGHT,
                    "everyNthFrame": 1,
                },
            )
            frames_index = frames_dir / "frames.jsonl"
            with frames_index.open("w", encoding="utf-8") as index_file:
                while True:
                    if (task_dir / "result.json").exists() or runner_process.poll() is not None:
                        break
                    if time.monotonic() - started > max_seconds:
                        break
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except TimeoutError:
                        continue
                    except websockets.exceptions.ConnectionClosed:
                        break
                    message = json.loads(raw)
                    method = message.get("method")
                    if method == "Page.screencastFrame":
                        params = message["params"]
                        index = len(timestamps)
                        name = f"frame-{index:05d}.jpg"
                        (frames_dir / name).write_bytes(base64.b64decode(params["data"]))
                        stamp = time.monotonic() - started
                        timestamps.append(stamp)
                        index_file.write(
                            json.dumps(
                                {
                                    "index": index,
                                    "file": name,
                                    "t": round(stamp, 6),
                                    "epoch": round(time.time(), 6),
                                }
                            )
                            + "\n"
                        )
                        index_file.flush()
                        with contextlib.suppress(Exception):
                            await send(
                                "Page.screencastFrameAck",
                                {"sessionId": params["sessionId"]},
                            )
                    elif method == "Page.frameNavigated":
                        frame = (message.get("params") or {}).get("frame") or {}
                        if not frame.get("parentId"):
                            with contextlib.suppress(Exception):
                                await send("Runtime.evaluate", {"expression": overlay})
                    elif method == "Page.screencastFrameStop":
                        break
            with contextlib.suppress(Exception):
                await send("Page.stopScreencast")
    finally:
        if runner_process.poll() is None:
            runner_process.terminate()
            try:
                await asyncio.to_thread(runner_process.wait, timeout=10)
            except subprocess.TimeoutExpired:
                runner_process.kill()
        await asyncio.to_thread(log.close)

    if not timestamps:
        raise RuntimeError("no frames captured")
    elapsed = max(timestamps[-1], 1.0 / fps)
    concat = write_frame_concat(frames_dir, timestamps, elapsed, fps)
    video.parent.mkdir(parents=True, exist_ok=True)
    duration = min(max_seconds, elapsed)
    await asyncio.to_thread(subprocess.run, build_encode_command(concat, video, fps=fps, duration=duration), check=True)
    manifest = {
        "task_id": task_id,
        "label": label,
        "transport": transport,
        "task_timeout": task_timeout,
        "judge": judge,
        "frames": len(timestamps),
        "capture_seconds": round(elapsed, 3),
        "encoded_seconds": round(duration, 3),
        "fps": fps,
        "width": WIDTH,
        "height": HEIGHT,
        "codec": "h264",
        "video": str(video),
        "frames_dir": str(frames_dir),
        "timestamps": str(frames_dir / "frames.jsonl"),
        "runner_command": command,
        "runner_log": str(log_path),
        "score_label": None,
        "note": "Score labels are post-production metadata, not known during recording.",
    }
    (capture_dir / "capture.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    parser.add_argument("--transport", choices=["mcp", "cli"], default="mcp")
    parser.add_argument("--task-timeout", type=int, default=0)
    parser.add_argument("--judge", choices=["none", "codex"], default="none")
    parser.add_argument("--label", default="Odysseys2 agent run")
    parser.add_argument("--max-seconds", type=float, default=300.0)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--out", type=Path, default=Path("/tmp/odysseys2-run.mp4"))
    parser.add_argument("--dir", type=Path, default=Path("/tmp/odysseys2-record"))
    parser.add_argument("--runner", type=Path, default=RUNNER)
    parser.add_argument("--openbrowser-bin", type=Path, default=None)
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(
        record(
            task_id=args.task_id,
            benchmark_root=args.benchmark_root,
            out_dir=args.dir,
            video=args.out,
            transport=args.transport,
            task_timeout=args.task_timeout,
            judge=args.judge,
            label=args.label,
            max_seconds=args.max_seconds,
            fps=args.fps,
            runner=args.runner,
            openbrowser_bin=args.openbrowser_bin,
        )
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
