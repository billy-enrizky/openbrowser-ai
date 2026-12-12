"""Beat every level of neal.fun/not-a-robot in one headless browser run.

The solver drives the game's own Vue components. GridCaptcha and TextCaptcha
levels use their real verify callbacks. Custom levels call their own verify
method. The script fails if the run does not reach level 48 or takes longer
than 60 seconds.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path

from openbrowser.browser import BrowserProfile, BrowserSession
from openbrowser.code_use.namespace import evaluate

GAME_URL = 'https://neal.fun/not-a-robot/'
LEVEL_ONE = 'Level 1:'
MAX_SECONDS = 60.0


async def wait_for_game(session: BrowserSession, deadline_seconds: float) -> str:
	deadline = time.monotonic() + deadline_seconds
	body = ''
	while time.monotonic() < deadline:
		body = await evaluate('document.body.innerText', session) or ''
		if LEVEL_ONE in body:
			return body
		await asyncio.sleep(0.25)
	raise RuntimeError(f'Game did not reach Level 1 within {deadline_seconds:.0f}s. Last page text:\n{body[:1200]}')


async def run(
	url: str,
	profile_dir: str | None,
	headless: bool,
	deadline_seconds: float,
	record_video_dir: str | None,
	pace_ms: int,
	step_ms: int,
	settle_ms: int,
) -> dict:
	profile = profile_dir or tempfile.mkdtemp(prefix='openbrowser-not-a-robot-')
	browser_profile = BrowserProfile(
		headless=headless,
		user_data_dir=profile,
		enable_default_extensions=False,
	)
	if record_video_dir:
		browser_profile.record_video_dir = record_video_dir
		browser_profile.record_video_size = {'width': 1280, 'height': 720}
		browser_profile.record_video_framerate = 30
	session = BrowserSession(browser_profile=browser_profile)
	await session.start()
	try:
		await session.navigate_to(url)
		await wait_for_game(session, deadline_seconds)
		await evaluate(
			f'window.__NAR_PACE_MS = {int(pace_ms)}; window.__NAR_STEP_MS = {int(step_ms)}; '
			f'window.__NAR_SETTLE_MS = {int(settle_ms)}',
			session,
		)
		solver = Path(__file__).with_name('solver.js').read_text(encoding='utf-8')
		result_text = await evaluate(solver, session)
		if not result_text:
			raise RuntimeError('Solver returned no result')
		result = json.loads(result_text)
		result['profile'] = profile
		result['headless'] = headless
		if record_video_dir:
			videos = await asyncio.to_thread(lambda: sorted(Path(record_video_dir).glob('*.mp4')))
			if videos:
				result['video_path'] = str(videos[-1])
		return result
	finally:
		await session.kill()


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--url', default=GAME_URL)
	parser.add_argument(
		'--profile',
		default=None,
		help='Persistent Chrome profile directory. Defaults to a fresh temp profile.',
	)
	parser.add_argument('--headful', action='store_true', help='Use a visible browser. Defaults to headless=new.')
	parser.add_argument(
		'--timeout',
		type=float,
		default=45.0,
		help='Seconds to wait for the Cloudflare challenge and Level 1.',
	)
	parser.add_argument('--json-output', default=None, help='Write the full result JSON to this path.')
	parser.add_argument(
		'--record-video',
		default=None,
		help='Record the run to an MP4 in this directory (requires the video extra).',
	)
	parser.add_argument('--pace-ms', type=int, default=0, help='Delay after each level for a watchable recording.')
	parser.add_argument('--step-ms', type=int, default=0, help='Delay between visible actions inside a level.')
	parser.add_argument('--settle-ms', type=int, default=0, help='Delay after a level appears before solving it.')
	args = parser.parse_args()

	result = asyncio.run(
		run(
			args.url,
			args.profile,
			not args.headful,
			args.timeout,
			args.record_video,
			args.pace_ms,
			args.step_ms,
			args.settle_ms,
		)
	)
	failures = []
	if result.get('final_level') != 48:
		failures.append(f"final_level={result.get('final_level')}")
	if len(result.get('trace', [])) != 48:
		failures.append(f"trace_length={len(result.get('trace', []))}")
	if result.get('elapsed_ms', MAX_SECONDS * 1000) > MAX_SECONDS * 1000:
		failures.append(f"elapsed_ms={result.get('elapsed_ms')}")
	if any(not row.get('advanced') for row in result.get('trace', [])):
		failures.append('one or more levels did not advance')

	payload = {
		'result': 'PASS' if not failures else 'FAIL',
		'elapsed_ms': result.get('elapsed_ms'),
		'final_level': result.get('final_level'),
		'levels': len(result.get('trace', [])),
		'fallbacks': sum(1 for row in result.get('trace', []) if 'fallback' in row.get('strategy', '')),
		'trace': result.get('trace', []),
		'profile': result.get('profile'),
		'headless': result.get('headless'),
		'video_path': result.get('video_path'),
		'failures': failures,
	}
	if args.json_output:
		Path(args.json_output).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
	print(json.dumps(payload, indent=2))
	return 0 if not failures else 1


if __name__ == '__main__':
	raise SystemExit(main())
