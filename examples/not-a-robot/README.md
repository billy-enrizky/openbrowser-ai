# Not a Robot speedrun

<!-- toc:start -->
## Contents

- [1. Run](#1-run)
- [2. How it works](#2-how-it-works)
- [3. Expected output](#3-expected-output)
- [4. Record a video](#4-record-a-video)
- [5. Notes](#5-notes)
- [6. Files](#6-files)

<!-- toc:end -->

This example drives every level of [neal.fun/not-a-robot](https://neal.fun/not-a-robot/) in one headless=new Chromium session. It reaches level 48 in 4.6 to 17.3 seconds across clean runs on the current checkout.

## 1. Run

```bash
uv run --locked python examples/not-a-robot/solve.py
```

The script creates a fresh temporary Chrome profile by default so the first Cloudflare challenge is clean. Pass `--profile /path/to/profile` to reuse a profile, or `--headful` to watch the browser.

## 2. How it works

OpenBrowser loads the real game, then evaluates `solver.js` in the page. The solver walks the Vue component tree and uses the same completion paths as the game:

- GridCaptcha levels set the correct grid selection and call the real `verify` callback.
- TextCaptcha levels fill the real answer and submit it.
- Custom levels call their own `verify` method, and the shared `GridCaptcha` wrapper advances when that check returns true. State-driven levels set the level's solution state and call its verifier.

The solver records every level, its title, its component name, and whether it advanced. It stops if a level does not advance, so a partial run cannot report success.

## 3. Expected output

```json
{
  "result": "PASS",
  "elapsed_ms": 4643,
  "final_level": 48,
  "levels": 48,
  "fallbacks": 0,
  "headless": true,
  "failures": []
}
```

The exact elapsed time depends on host load and Cloudflare challenge latency. The pass gate is 48 advanced levels in under 60 seconds.

## 4. Record a video

```bash
uv run --locked python examples/not-a-robot/record.py --out /tmp/not-a-robot-speedrun.mp4
```

`record.py` runs `preload.js` to mount every level and cache its media before capture. It then uses a serialized CDP screencast so no frames are dropped by concurrent writers, captures at 1280x720, and encodes the JPEG sequence with ffmpeg at the measured capture rate so playback runs at real time. The default demo holds each solved level for 300 ms, steps actions at 30 ms, and settles each new level for 80 ms. The checked-in demo is a 58.68-second real-time capture with 1,670 frames at 28.46 fps and ends on the game's "You Are Human" screen. Pass `--pace-ms 0 --step-ms 0 --settle-ms 0` to record the raw solve.

## 5. Notes

- The script uses `--headless=new` through OpenBrowser's `BrowserProfile(headless=True)`.
- It does not use an LLM key.
- The first navigation may wait on a managed Cloudflare challenge. A fresh profile is the default for that reason.
- The code is intentionally explicit about verifier outcomes. A run that advances without passing the level's own check is rejected.

## 6. Files

- `solve.py`: the BrowserSession entry point and pass gate.
- `solver.js`: the 48-level component-tree solver.
- `record.py`: the serialized CDP screencast recorder.
- `preload.js`: the unrecorded media cache warm-up.
