# Not a Robot speedrun

<!-- toc:start -->
## Contents

- [1. Run](#1-run)
- [2. How it works](#2-how-it-works)
- [3. Expected output](#3-expected-output)
- [4. Record a video](#4-record-a-video)
  - [4.1. Combined clip with a real scroll](#41-combined-clip-with-a-real-scroll)
- [5. Notes](#5-notes)
- [6. Files](#6-files)

<!-- toc:end -->

This example drives every level of [neal.fun/not-a-robot](https://neal.fun/not-a-robot/) in one headless=new Chromium session. It reaches level 48 in 6.9 to 7.9 seconds across clean runs on the current checkout.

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
  "elapsed_ms": 6935,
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

`record.py` runs `preload.js` to mount every level and cache its media before capture. It then uses a serialized CDP screencast so no frames are dropped by concurrent writers, captures at 1280x720, and encodes the JPEG sequence with ffmpeg at the measured capture rate so playback runs at real time. The default demo holds each solved level for 220 ms, steps actions at 30 ms, and settles each new level for 60 ms. The checked-in demo is a 54.87-second real-time capture with 2,715 frames at 49.48 fps. The recorded demo adds a cursor, click ripple, focus box, typing HUD, and level/action HUD, and ends on the game's "You Are Human" screen. The music bed is "hardcore chiptune theme" by obscure music, released under CC0. Pass `--pace-ms 0 --step-ms 0 --settle-ms 0` to record the raw solve.

### 4.1. Combined clip with a real scroll

The game page has no scroll range at 1280 by 720, so scrolling is recorded on a long documentation page and joined to the challenge run:

```bash
uv run --locked python examples/not-a-robot/record_scroll_scene.py
ffmpeg -y -i /tmp/not-a-robot-speedrun.mp4 -i /tmp/ob-scroll-cast.mp4 \
  -filter_complex "[0:v]fps=30,scale=1280:720,setsar=1[v0];[1:v]fps=30,scale=1280:720,setsar=1[v1];[v0][v1]concat=n=2:v=1:a=0[v]" \
  -map "[v]" -c:v libx264 -pix_fmt yuv420p -an /tmp/combined-silent.mp4
ffmpeg -y -i /tmp/combined-silent.mp4 -stream_loop -1 -i /tmp/main-audio.m4a \
  -map 0:v:0 -map 1:a:0 -shortest -c:v copy -c:a aac /tmp/openbrowser-speedrun-final.mp4
```

The checked-in combined clip is 59.83 seconds at 1280 by 720 with H.264 video and AAC audio. It keeps the unedited 48-level run and appends a 4.97-second real smooth scroll with the cursor visible.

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
- `record_scroll_scene.py`: the separate real scroll scene used in the combined clip.
