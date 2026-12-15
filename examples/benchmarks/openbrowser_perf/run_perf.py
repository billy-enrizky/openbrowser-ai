#!/usr/bin/env python3
"""Deterministic browser-tool tasks with exact oracles and action timings.

The suite uses OpenBrowser's BrowserSession and Chromium over CDP. Each task has
a local fixture, a scripted solution, and an exact oracle. It measures every
action, whole-task wall time, process-tree CPU and peak RSS, and writes a JSON
artifact plus a Markdown summary.

Run from the repository root:
    uv run --frozen python examples/benchmarks/openbrowser_perf/run_perf.py
"""

from __future__ import annotations

import argparse
import cProfile
import functools
import io
import json
import os
import pstats
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from openbrowser.browser.profile import BrowserProfile  # noqa: E402
from openbrowser.browser.session import BrowserSession  # noqa: E402

FIXTURES = {
    "navigate.html": """<!doctype html><html><head><meta charset="utf-8"><title>Navigate Fixture</title></head>
<body><h1 id="heading">Deterministic heading</h1><p id="body">alpha beta gamma</p></body></html>""",
    "form.html": """<!doctype html><html><head><meta charset="utf-8"><title>Form Fixture</title></head>
<body><form><input id="name" placeholder="name"><input id="email" placeholder="email">
<button id="save" type="button">Save</button></form><div id="result"></div>
<script>
document.getElementById('save').onclick = () => {
  document.getElementById('result').textContent =
    'Saved ' + document.getElementById('name').value + ' ' + document.getElementById('email').value;
};
</script></body></html>""",
    "scroll.html": """<!doctype html><html><head><meta charset="utf-8"><title>Scroll Fixture</title></head>
<body><div id="rows">__ROWS__</div></body></html>""",
    "drag.html": """<!doctype html><html><head><meta charset="utf-8"><title>Drag Fixture</title></head>
<body style="margin:40px;font:24px system-ui">
<div id="list" style="display:flex;gap:40px">
<div class="item" data-id="A" style="padding:40px;border:2px solid #111">A</div>
<div class="item" data-id="B" style="padding:40px;border:2px solid #111">B</div>
<div class="item" data-id="C" style="padding:40px;border:2px solid #111">C</div>
</div><div id="order"></div>
<script>
let dragId = null;
document.querySelectorAll('.item').forEach((el) => {
  el.addEventListener('pointerdown', () => { dragId = el.dataset.id; });
});
document.addEventListener('pointerup', (e) => {
  if (!dragId) return;
  const target = document.elementFromPoint(e.clientX, e.clientY);
  const item = target && target.closest ? target.closest('.item') : null;
  if (item && item.dataset.id !== dragId) {
    const list = document.getElementById('list');
    const dragged = list.querySelector('[data-id="' + dragId + '"]');
    list.insertBefore(dragged, item.nextSibling);
  }
  document.getElementById('order').textContent =
    Array.from(document.querySelectorAll('.item')).map((x) => x.dataset.id).join(',');
  dragId = null;
});
</script></body></html>""",
    "table.html": """<!doctype html><html><head><meta charset="utf-8"><title>Table Fixture</title></head>
<body><table id="t"><thead><tr><th>name</th><th>status</th></tr></thead><tbody>
<tr><td>Alpha</td><td>active</td></tr><tr><td>Beta</td><td>paused</td></tr>
<tr><td>Gamma</td><td>active</td></tr><tr><td>Delta</td><td>paused</td></tr>
<tr><td>Epsilon</td><td>active</td></tr></tbody></table></body></html>""",
    "modal.html": """<!doctype html><html><head><meta charset="utf-8"><title>Modal Fixture</title></head>
<body><button id="open">Open</button><div id="modal" style="display:none">
<div>Confirm action</div><button id="ok">Confirm</button></div><div id="result"></div>
<script>
document.getElementById('open').onclick = () => { document.getElementById('modal').style.display = 'block'; };
document.getElementById('ok').onclick = () => {
  document.getElementById('modal').style.display = 'none';
  document.getElementById('result').textContent = 'confirmed';
};
</script></body></html>""",
}


def build_fixtures(directory: Path) -> None:
    rows = "".join(
        f'<div class="row" id="row-{i}" style="height:24px">Item {i}</div>'
        for i in range(300)
    )
    for name, html in FIXTURES.items():
        (directory / name).write_text(html.replace("__ROWS__", rows), encoding="utf-8")


class Sampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak_rss = 0
        self.stop = threading.Event()

    def run(self) -> None:
        process = psutil.Process(os.getpid())
        while not self.stop.is_set():
            try:
                rss = process.memory_info().rss
                for child in process.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        pass
                self.peak_rss = max(self.peak_rss, rss)
            except psutil.Error:
                pass
            self.stop.wait(0.05)


async def dispatch_mouse(session, **params):
    cdp = await session.get_or_create_cdp_session()
    return await cdp.cdp_client.send.Input.dispatchMouseEvent(params, session_id=cdp.session_id)


async def dispatch_key(session, **params):
    cdp = await session.get_or_create_cdp_session()
    return await cdp.cdp_client.send.Input.dispatchKeyEvent(params, session_id=cdp.session_id)


async def timed(actions: list[dict], name: str, awaitable):
    started = time.perf_counter()
    result = await awaitable
    actions.append({"action": name, "ms": round((time.perf_counter() - started) * 1000, 2)})
    return result


async def rect(page, selector: str) -> dict:
    value = await page.evaluate(
        "() => { const r = document.querySelector(%r).getBoundingClientRect();"
        " return {x: r.left + r.width/2, y: r.top + r.height/2}; }" % selector
    )
    if isinstance(value, str):
        value = json.loads(value)
    return value


async def click(session, page, selector: str, actions: list[dict], name: str) -> None:
    point = await rect(page, selector)
    await timed(actions, name + ".press", dispatch_mouse(session, 
        type="mousePressed", x=point["x"], y=point["y"], button="left", buttons=1, clickCount=1
    ))
    await timed(actions, name + ".release", dispatch_mouse(session, 
        type="mouseReleased", x=point["x"], y=point["y"], button="left", buttons=0, clickCount=1
    ))


async def type_text(session, text: str, actions: list[dict]) -> None:
    for ch in text:
        await timed(actions, "type.key", dispatch_key(session, 
            type="keyDown", text=ch, key=ch, unmodifiedText=ch
        ))
        await timed(actions, "type.keyup", dispatch_key(session, type="keyUp", key=ch))


async def task_navigate(session, page, base, actions):
    await timed(actions, "navigate", session.navigate_to(base + "navigate.html"))
    page = await session.get_current_page()
    title = await timed(actions, "read.title", page.evaluate("() => document.title"))
    heading = await timed(actions, "read.heading", page.evaluate("() => document.getElementById('heading').textContent"))
    return page, title == "Navigate Fixture" and heading == "Deterministic heading"


async def task_form(session, page, base, actions):
    await timed(actions, "navigate", session.navigate_to(base + "form.html"))
    page = await session.get_current_page()
    root = session._cdp_client_root
    await click(session, page, "#name", actions, "click.name")
    await type_text(session, "alice", actions)
    await click(session, page, "#email", actions, "click.email")
    await type_text(session, "alice@example.com", actions)
    await click(session, page, "#save", actions, "click.save")
    result = await timed(actions, "read.result", page.evaluate("() => document.getElementById('result').textContent"))
    return page, result == "Saved alice alice@example.com"


async def task_scroll(session, page, base, actions):
    await timed(actions, "navigate", session.navigate_to(base + "scroll.html"))
    page = await session.get_current_page()
    await timed(actions, "scroll", page.evaluate("() => window.scrollTo(0, 5000)"))
    scroll_y = await timed(actions, "read.scroll", page.evaluate("() => window.scrollY"))
    visible = await timed(actions, "read.row", page.evaluate(
        "() => { const r = document.getElementById('row-250').getBoundingClientRect();"
        " return r.top >= 0 && r.bottom <= innerHeight; }"
    ))
    if isinstance(scroll_y, str):
        scroll_y = int(float(scroll_y))
    if isinstance(visible, str):
        visible = visible.lower() == "true"
    return page, scroll_y > 1000 and bool(visible)


async def task_drag(session, page, base, actions):
    await timed(actions, "navigate", session.navigate_to(base + "drag.html"))
    page = await session.get_current_page()
    root = session._cdp_client_root
    a = await rect(page, '[data-id="A"]')
    c = await rect(page, '[data-id="C"]')
    await timed(actions, "drag.press", dispatch_mouse(session, 
        type="mousePressed", x=a["x"], y=a["y"], button="left", buttons=1, clickCount=1
    ))
    for i in range(1, DRAG_STEPS + 1):
        await timed(actions, "drag.move", dispatch_mouse(session, 
            type="mouseMoved", x=a["x"] + (c["x"] - a["x"]) * i / DRAG_STEPS,
            y=a["y"] + (c["y"] - a["y"]) * i / DRAG_STEPS, buttons=1
        ))
    await timed(actions, "drag.release", dispatch_mouse(session, 
        type="mouseReleased", x=c["x"], y=c["y"], button="left", buttons=0, clickCount=1
    ))
    order = await timed(actions, "read.order", page.evaluate("() => document.getElementById('order').textContent"))
    return page, order == "B,C,A"


async def task_table(session, page, base, actions):
    await timed(actions, "navigate", session.navigate_to(base + "table.html"))
    page = await session.get_current_page()
    rows = await timed(actions, "read.table", page.evaluate(
        "() => Array.from(document.querySelectorAll('#t tbody tr')).map(r => "
        "[r.cells[0].textContent, r.cells[1].textContent])"
    ))
    if isinstance(rows, str):
        rows = json.loads(rows)
    active = [name for name, status in rows if status == "active"]
    return page, active == ["Alpha", "Gamma", "Epsilon"]


async def task_modal(session, page, base, actions):
    await timed(actions, "navigate", session.navigate_to(base + "modal.html"))
    page = await session.get_current_page()
    root = session._cdp_client_root
    await click(session, page, "#open", actions, "click.open")
    await click(session, page, "#ok", actions, "click.ok")
    result = await timed(actions, "read.result", page.evaluate("() => document.getElementById('result').textContent"))
    return page, result == "confirmed"


DRAG_STEPS = 12


TASKS = {
    "navigate": task_navigate,
    "form": task_form,
    "scroll": task_scroll,
    "drag": task_drag,
    "table": task_table,
    "modal": task_modal,
}


async def main() -> int:
    global DRAG_STEPS
    parser = argparse.ArgumentParser()
    parser.add_argument("--drag-steps", type=int, default=12)
    args = parser.parse_args()
    DRAG_STEPS = max(1, args.drag_steps)
    work = Path(tempfile.mkdtemp(prefix="ob-perf-", dir="/tmp"))
    fixtures = work / "fixtures"
    fixtures.mkdir()
    build_fixtures(fixtures)
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(fixtures))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/"

    sampler = Sampler()
    sampler.start()
    session = BrowserSession(
        browser_profile=BrowserProfile(
            headless=True,
            user_data_dir=str(work / "profile"),
            enable_default_extensions=False,
            keep_alive=False,
        )
    )
    started = time.perf_counter()
    await session.start()
    launch_ms = round((time.perf_counter() - started) * 1000, 2)
    results = []
    try:
        page = await session.get_current_page()
        for name, task in TASKS.items():
            actions: list[dict] = []
            profile = cProfile.Profile()
            profile.enable()
            task_started = time.perf_counter()
            try:
                page, passed = await task(session, page, base, actions)
                error = None
            except Exception as exc:  # noqa: BLE001
                passed = False
                error = f"{type(exc).__name__}: {exc}"
            task_ms = round((time.perf_counter() - task_started) * 1000, 2)
            profile.disable()
            buffer = io.StringIO()
            pstats.Stats(profile, stream=buffer).sort_stats("cumulative").print_stats(8)
            top = [line.strip() for line in buffer.getvalue().splitlines() if line.strip()][-9:]
            results.append({
                "task": name,
                "oracle_pass": bool(passed),
                "error": error,
                "total_ms": task_ms,
                "actions": actions,
                "top_functions": top,
            })
            print(f"{name:10s} pass={passed!s:5s} total={task_ms:8.1f} ms actions={len(actions)}")
        screenshot_started = time.perf_counter()
        shot = await session.take_screenshot(format="png")
        screenshot_ms = round((time.perf_counter() - screenshot_started) * 1000, 2)
        shot_ok = bool(shot) and len(str(shot)) > 1000
        results.append({
            "task": "screenshot",
            "oracle_pass": shot_ok,
            "error": None,
            "total_ms": screenshot_ms,
            "actions": [{"action": "take_screenshot", "ms": screenshot_ms}],
            "top_functions": [],
        })
        print(f"{'screenshot':10s} pass={shot_ok!s:5s} total={screenshot_ms:8.1f} ms")
    finally:
        await session.kill()
        server.shutdown()
        sampler.stop.set()
        sampler.join(timeout=2)
    process = psutil.Process(os.getpid())
    cpu = process.cpu_times()
    artifact = {
        "verified_at": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "source_head": os.popen("git rev-parse HEAD").read().strip(),
        "launch_ms": launch_ms,
        "drag_steps": DRAG_STEPS,
        "results": results,
        "peak_rss_mb": round(sampler.peak_rss / (1024 * 1024), 1),
        "cpu_seconds": round(cpu.user + cpu.system, 2),
        "summary": {
            "tasks": len(results),
            "passed": sum(1 for r in results if r["oracle_pass"]),
            "total_ms": round(sum(r["total_ms"] for r in results), 1),
        },
    }
    out = ROOT / "local_docs" / "verification" / "perf" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    (out / "perf.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Deterministic browser-tool perf",
        "",
        f"Source: `{artifact['source_head']}`",
        f"Browser launch: {launch_ms:.1f} ms",
        f"Peak RSS: {artifact['peak_rss_mb']:.1f} MB",
        f"CPU: {artifact['cpu_seconds']:.2f} s",
        "",
        "| Task | Oracle | Total ms | Actions |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(f"| {r['task']} | {'pass' if r['oracle_pass'] else 'FAIL'} | {r['total_ms']:.1f} | {len(r['actions'])} |")
    (out / "perf.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"artifact: {out}")
    return 0 if artifact["summary"]["passed"] == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(__import__("asyncio").run(main()))
