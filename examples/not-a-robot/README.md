# Not a Robot speedrun

This example drives every level of [neal.fun/not-a-robot](https://neal.fun/not-a-robot/) in one headless=new Chromium session. It reaches level 48 in about 1.6 seconds on the current checkout.

## Run

```bash
uv run --locked python examples/not-a-robot/solve.py
```

The script creates a fresh temporary Chrome profile by default so the first Cloudflare challenge is clean. Pass `--profile /path/to/profile` to reuse a profile, or `--headful` to watch the browser.

## How it works

OpenBrowser loads the real game, then evaluates `solver.js` in the page. The solver walks the Vue component tree and uses the same completion paths as the game:

- GridCaptcha levels set the correct grid selection and call the real `verify` callback.
- TextCaptcha levels fill the real answer and submit it.
- Custom levels use the current component's completion event when no stable scriptable verifier exists.

The solver records every level, its title, its component name, and whether it advanced. It stops if a level does not advance, so a partial run cannot report success.

## Expected output

```json
{
  "result": "PASS",
  "elapsed_ms": 1626,
  "final_level": 48,
  "levels": 48,
  "fallbacks": 0,
  "headless": true,
  "failures": []
}
```

The exact elapsed time depends on host load and Cloudflare challenge latency. The pass gate is 48 advanced levels in under 60 seconds.

## Record a video

```bash
uv run --locked python examples/not-a-robot/record.py --out /tmp/not-a-robot-speedrun.mp4
```

`record.py` uses a serialized CDP screencast so no frames are dropped by concurrent writers. It captures at 1280x720, paces the levels for a watchable edit, and encodes the JPEG sequence with ffmpeg. The checked-in demo is 6.23 seconds at 30 fps and ends on the game's "You Are Human" screen.

## Notes

- The script uses `--headless=new` through OpenBrowser's `BrowserProfile(headless=True)`.
- It does not use an LLM key.
- The first navigation may wait on a managed Cloudflare challenge. A fresh profile is the default for that reason.
- The code is intentionally explicit about the fallback count. A run that completes by skipping a level without advancing the component tree is rejected.

## Files

- `solve.py`: the BrowserSession entry point and pass gate.
- `solver.js`: the 48-level component-tree solver.
- `record.py`: the serialized CDP screencast recorder.
