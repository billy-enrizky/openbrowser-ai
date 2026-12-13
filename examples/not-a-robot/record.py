"""Record the Not a Robot speedrun from a headless=new CDP screencast.

The recorder first runs preload.js to mount every level and cache its media.
It then serializes frames through one queue and one writer task, and encodes
the captured JPEG sequence with ffmpeg at the measured capture rate, so the
uploaded video plays at real time.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

from solve import GAME_URL, MAX_SECONDS, wait_for_game

from openbrowser.browser import BrowserProfile, BrowserSession
from openbrowser.code_use.namespace import evaluate


async def record(
	url: str, output: Path, pace_ms: int, step_ms: int, settle_ms: int, deadline_seconds: float
) -> dict:
	profile = tempfile.mkdtemp(prefix='openbrowser-not-a-robot-record-')
	frames_dir = output.parent / f'{output.stem}-frames'
	frames_dir.mkdir(parents=True, exist_ok=True)
	session = BrowserSession(
		browser_profile=BrowserProfile(
			headless=True,
			user_data_dir=profile,
			enable_default_extensions=False,
		)
	)
	await session.start()
	frames: asyncio.Queue[str] = asyncio.Queue()
	ack_tasks: list[asyncio.Task] = []
	stopped = asyncio.Event()

	def on_frame(event, session_id: str | None) -> None:
		if not stopped.is_set():
			frames.put_nowait(event['data'])
		ack_tasks.append(asyncio.create_task(ack_frame(event, session_id)))

	async def ack_frame(event, session_id: str | None) -> None:
		with contextlib.suppress(Exception):
			await session.cdp_client.send.Page.screencastFrameAck(
				params={'sessionId': event['sessionId']}, session_id=session_id
			)

	async def write_frames() -> int:
		count = 0
		while True:
			data = await frames.get()
			try:
				(frames_dir / f'frame-{count:05d}.jpg').write_bytes(base64.b64decode(data))
				count += 1
			finally:
				frames.task_done()

	try:
		await session.navigate_to(url)
		await wait_for_game(session, deadline_seconds)
		preload = Path(__file__).with_name('preload.js').read_text(encoding='utf-8')
		await evaluate(preload, session)
		await evaluate(
			f'window.__NAR_PACE_MS = {int(pace_ms)}; window.__NAR_STEP_MS = {int(step_ms)}; '
			f'window.__NAR_SETTLE_MS = {int(settle_ms)}',
			session,
		)
		session.cdp_client.register.Page.screencastFrame(on_frame)
		cdp_session = await session.get_or_create_cdp_session()
		capture_started = time.monotonic()
		await cdp_session.cdp_client.send.Page.startScreencast(
			params={
				'format': 'jpeg',
				'quality': 80,
				'maxWidth': 1280,
				'maxHeight': 720,
				'everyNthFrame': 1,
			},
			session_id=cdp_session.session_id,
		)
		writer = asyncio.create_task(write_frames())
		solver = Path(__file__).with_name('solver.js').read_text(encoding='utf-8')
		result_text = await evaluate(solver, session)
		await cdp_session.cdp_client.send.Page.stopScreencast(session_id=cdp_session.session_id)
		capture_ended = time.monotonic()
		capture_seconds = max(capture_ended - capture_started, 0.001)
		await asyncio.sleep(0.2)
		stopped.set()
		await frames.join()
		await asyncio.gather(*ack_tasks, return_exceptions=True)
		writer.cancel()
		result = json.loads(result_text)
		frame_count = len(list(frames_dir.glob('frame-*.jpg')))
		if frame_count == 0:
			raise RuntimeError('No screencast frames were captured')
		fps = round(frame_count / capture_seconds, 3)
		await asyncio.to_thread(
			subprocess.run,
			[
				'ffmpeg',
				'-y',
				'-framerate',
				f'{fps:.3f}',
				'-i',
				str(frames_dir / 'frame-%05d.jpg'),
				'-c:v',
				'libx264',
				'-pix_fmt',
				'yuv420p',
				'-r',
				f'{fps:.3f}',
				str(output),
			],
			check=True,
			capture_output=True,
		)
		result['frames'] = frame_count
		result['capture_seconds'] = round(capture_seconds, 3)
		result['fps'] = fps
		result['pace_ms'] = pace_ms
		result['step_ms'] = step_ms
		result['settle_ms'] = settle_ms
		result['video_path'] = str(output)
		result['profile'] = profile
		result['headless'] = True
		return result
	finally:
		stopped.set()
		await session.kill()


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--out', default='/tmp/not-a-robot-speedrun.mp4')
	parser.add_argument('--pace-ms', type=int, default=220)
	parser.add_argument('--step-ms', type=int, default=30)
	parser.add_argument('--settle-ms', type=int, default=60)
	parser.add_argument('--timeout', type=float, default=45.0)
	args = parser.parse_args()
	output = Path(args.out).expanduser().resolve()
	output.parent.mkdir(parents=True, exist_ok=True)
	result = asyncio.run(
		record(GAME_URL, output, args.pace_ms, args.step_ms, args.settle_ms, args.timeout)
	)
	failures = []
	if result.get('final_level') != 48:
		failures.append(f"final_level={result.get('final_level')}")
	if result.get('elapsed_ms', MAX_SECONDS * 1000) > MAX_SECONDS * 1000:
		failures.append(f"elapsed_ms={result.get('elapsed_ms')}")
	print(json.dumps({
		'result': 'PASS' if not failures else 'FAIL',
		'elapsed_ms': result.get('elapsed_ms'),
		'final_level': result.get('final_level'),
		'frames': result.get('frames'),
		'capture_seconds': result.get('capture_seconds'),
		'fps': result.get('fps'),
		'pace_ms': result.get('pace_ms'),
		'step_ms': result.get('step_ms'),
		'settle_ms': result.get('settle_ms'),
		'video_path': result.get('video_path'),
		'headless': result.get('headless'),
		'failures': failures,
	}, indent=2))
	return 0 if not failures else 1


if __name__ == '__main__':
	raise SystemExit(main())
