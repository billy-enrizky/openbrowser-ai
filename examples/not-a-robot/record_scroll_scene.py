"""Record a real page scroll with a visible cursor through a CDP screencast.

The Not a Robot page has no scroll range at 1280 by 720, so the scrolling part of
the combined speedrun video is recorded on a long documentation page and joined
to the challenge run with ffmpeg. Output: /tmp/ob-scroll-cast.mp4.
"""
import asyncio, base64, contextlib, json, subprocess, tempfile, time
from pathlib import Path

from openbrowser.browser import BrowserProfile, BrowserSession
from openbrowser.code_use.namespace import evaluate

OUT = Path('/tmp/ob-scroll-cast.mp4')
FRAMES = Path('/tmp/ob-scroll-cast-frames')

CSS = """
#ob-cursor{position:fixed;left:0;top:0;width:26px;height:26px;margin:-13px 0 0 -13px;border-radius:50%;
border:3px solid #fff;background:rgba(255,255,255,.18);
box-shadow:0 0 0 2px rgba(0,0,0,.55),0 3px 10px rgba(0,0,0,.4);
transition:transform .45s cubic-bezier(.2,.7,.2,1);z-index:2147483647;pointer-events:none}
#ob-cursor:after{content:"";position:absolute;left:50%;top:50%;width:6px;height:6px;margin:-3px 0 0 -3px;
border-radius:50%;background:#fff}
#ob-hud{position:fixed;left:24px;bottom:24px;padding:8px 12px;border-radius:8px;
background:rgba(17,17,17,.85);color:#fff;font:600 14px/1.2 -apple-system,system-ui,sans-serif;
z-index:2147483647;pointer-events:none}
"""

INJECT = """(() => {
  const style = document.createElement('style');
  style.textContent = %s;
  document.head.appendChild(style);
  const cursor = document.createElement('div');
  cursor.id = 'ob-cursor';
  document.body.appendChild(cursor);
  const hud = document.createElement('div');
  hud.id = 'ob-hud';
  hud.textContent = 'openbrowser scroll';
  document.body.appendChild(hud);
  cursor.style.transform = 'translate(640px, 420px)';
})()""" % json.dumps(CSS)


async def run() -> dict:
    FRAMES.mkdir(parents=True, exist_ok=True)
    for old in FRAMES.glob('frame-*.jpg'):
        old.unlink()
    session = BrowserSession(
        browser_profile=BrowserProfile(
            headless=True,
            user_data_dir=tempfile.mkdtemp(prefix='ob-scroll-cast-'),
            enable_default_extensions=False,
        )
    )
    await session.start()
    frames: asyncio.Queue[str] = asyncio.Queue()
    ack_tasks = []
    stopped = asyncio.Event()

    def on_frame(event, session_id):
        if not stopped.is_set():
            frames.put_nowait(event['data'])
        ack_tasks.append(asyncio.create_task(_ack(event, session_id)))

    async def _ack(event, session_id):
        with contextlib.suppress(Exception):
            await session.cdp_client.send.Page.screencastFrameAck(
                params={'sessionId': event['sessionId']}, session_id=session_id
            )

    async def write_frames():
        count = 0
        while True:
            data = await frames.get()
            try:
                (FRAMES / f'frame-{count:05d}.jpg').write_bytes(base64.b64decode(data))
                count += 1
            finally:
                frames.task_done()

    try:
        await session.navigate_to(
            'https://docs.python.org/3/library/asyncio-task.html',
            wait_until='domcontentloaded',
            timeout_ms=15000,
        )
        await asyncio.sleep(0.3)
        await evaluate(INJECT, session)
        session.cdp_client.register.Page.screencastFrame(on_frame)
        cdp = await session.get_or_create_cdp_session()
        started = time.monotonic()
        await cdp.cdp_client.send.Page.startScreencast(
            params={'format': 'jpeg', 'quality': 80, 'maxWidth': 1280, 'maxHeight': 720, 'everyNthFrame': 1},
            session_id=cdp.session_id,
        )
        writer = asyncio.create_task(write_frames())
        await asyncio.sleep(0.4)
        await evaluate("document.getElementById('ob-cursor').style.transform='translate(700px,300px)'", session)
        await asyncio.sleep(0.5)
        for top, hold in ((900, 0.9), (1800, 0.9), (0, 0.8)):
            await evaluate("window.scrollTo({top:%d,behavior:'smooth'})" % top, session)
            await asyncio.sleep(hold)
        await cdp.cdp_client.send.Page.stopScreencast(session_id=cdp.session_id)
        elapsed = time.monotonic() - started
        await asyncio.sleep(0.2)
        stopped.set()
        await frames.join()
        await asyncio.gather(*ack_tasks, return_exceptions=True)
        writer.cancel()
        count = len(list(FRAMES.glob('frame-*.jpg')))
        fps = round(count / max(elapsed, 0.001), 3)
        await asyncio.to_thread(
            subprocess.run,
            ['ffmpeg', '-y', '-framerate', f'{fps:.3f}', '-i', str(FRAMES / 'frame-%05d.jpg'),
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-r', f'{fps:.3f}', str(OUT)],
            check=True, capture_output=True,
        )
        return {'frames': count, 'capture_seconds': round(elapsed, 3), 'fps': fps, 'video': str(OUT)}
    finally:
        stopped.set()
        await session.kill()


if __name__ == '__main__':
    print(json.dumps(asyncio.run(run()), indent=2))
