<p align="center">
  <img src="docs/logo/icon.svg" alt="OpenBrowser" width="120" height="120" />
</p>

<h1 align="center">OpenBrowser</h1>

<p align="center"><strong>AI browser automation, powered by code.</strong></p>

---

**OpenBrowserAI All Benchmarks Comparison:**

https://github.com/user-attachments/assets/141d4cab-8157-40e6-a213-82a4990e1ce4

[Read the technical breakdown](https://docs.openbrowser.me/comparison)


**OpenBrowserAI Not a Robot 48-Level Speedrun:**

https://github.com/user-attachments/assets/88be9986-b14e-4310-8912-9e7e1c284aca

[Read the technical breakdown](https://docs.openbrowser.me/blog/not-a-robot-speedrun)


**Cloud dashboard for saved cookies and scheduled tasks is available in the hosted version. Join the waitlist for early access: https://openbrowser.me** :

https://github.com/user-attachments/assets/b17f97f3-f9f8-4707-8e39-abbbbe1a693b

**Automating Walmart Product Scraping:**

https://github.com/user-attachments/assets/c517c739-9199-47b0-bac7-c2c642a21094

**OpenBrowserAI Automatic Flight Booking:**

https://github.com/user-attachments/assets/632128f6-3d09-497f-9e7d-e29b9cb65e0f

**OpenBrowserAI Automatic Form Filling:**

https://github.com/user-attachments/assets/16f7ef1a-beb1-45e2-a733-9592536e0ef7


[![PyPI version](https://badge.fury.io/py/openbrowser-ai.svg)](https://pypi.org/project/openbrowser-ai/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/openbrowser-ai?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/openbrowser-ai)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/billy-enrizky/openbrowser-ai/actions/workflows/test.yml/badge.svg)](https://github.com/billy-enrizky/openbrowser-ai/actions)
[![Coverage](https://codecov.io/gh/billy-enrizky/openbrowser-ai/branch/main/graph/badge.svg)](https://codecov.io/gh/billy-enrizky/openbrowser-ai)

<!-- mcp-name: me.openbrowser/openbrowser-ai -->

**AI-powered browser automation using CodeAgent and CDP (Chrome DevTools Protocol)**

OpenBrowser is a framework for intelligent browser automation. The framework combines direct CDP communication with a CodeAgent architecture. In that architecture, the LLM writes Python code that runs in a persistent namespace. The code navigates, interacts with, and extracts information from web pages autonomously.

<!-- toc:start -->
## Contents

- [1. Documentation](#1-documentation)
- [2. Key Features](#2-key-features)
- [3. Installation](#3-installation)
  - [3.1. Quick install (macOS / Linux)](#31-quick-install-macos-linux)
  - [3.2. Quick install (Windows PowerShell)](#32-quick-install-windows-powershell)
  - [3.3. Homebrew (macOS / Linux)](#33-homebrew-macos-linux)
  - [3.4. pip](#34-pip)
  - [3.5. uv (recommended)](#35-uv-recommended)
  - [3.6. uvx (zero install)](#36-uvx-zero-install)
  - [3.7. pipx](#37-pipx)
  - [3.8. From source](#38-from-source)
  - [3.9. Optional Dependencies](#39-optional-dependencies)
- [4. Quick Start](#4-quick-start)
  - [4.1. Basic Usage](#41-basic-usage)
  - [4.2. With Different LLM Providers](#42-with-different-llm-providers)
  - [4.3. Using Browser Session Directly](#43-using-browser-session-directly)
- [5. Configuration](#5-configuration)
  - [5.1. Config file lifecycle](#51-config-file-lifecycle)
  - [5.2. Environment Variables](#52-environment-variables)
  - [5.3. BrowserProfile Options](#53-browserprofile-options)
- [6. Supported LLM Providers](#6-supported-llm-providers)
- [7. Claude Code Plugin](#7-claude-code-plugin)
- [8. skills.sh](#8-skillssh)
- [9. Codex](#9-codex)
  - [9.1. Quick Install](#91-quick-install)
  - [9.2. Manual Install](#92-manual-install)
- [10. OpenCode](#10-opencode)
  - [10.1. Quick Install](#101-quick-install)
  - [10.2. Manual Install](#102-manual-install)
- [11. OpenClaw](#11-openclaw)
- [12. MCP Server](#12-mcp-server)
  - [12.1. Quick Setup](#121-quick-setup)
  - [12.2. Tools](#122-tools)
  - [12.3. Configuration](#123-configuration)
- [13. Benchmark: Native Local Lanes](#13-benchmark-native-local-lanes)
  - [13.1. Native Local Benchmarks](#131-native-local-benchmarks)
  - [13.2. What the measured paths do](#132-what-the-measured-paths-do)
- [14. CLI Usage](#14-cli-usage)
- [15. Project Structure](#15-project-structure)
- [16. Testing](#16-testing)
  - [16.1. Benchmarks](#161-benchmarks)
- [17. Backend and Frontend Deployment](#17-backend-and-frontend-deployment)
  - [17.1. Prerequisites](#171-prerequisites)
  - [17.2. Local Development (Docker Compose)](#172-local-development-docker-compose)
  - [17.3. Full Stack (Docker Compose)](#173-full-stack-docker-compose)
  - [17.4. Backend](#174-backend)
  - [17.5. Frontend](#175-frontend)
  - [17.6. Environment Variables](#176-environment-variables)
- [18. Research: Reinforcement Fine-Tuning for Browser Agents](#18-research-reinforcement-fine-tuning-for-browser-agents)
  - [18.1. Study 1: Browser-in-the-Loop (Autoregressive RL)](#181-study-1-browser-in-the-loop-autoregressive-rl)
  - [18.2. Study 2: Diffusion Language Models for Web Action Planning](#182-study-2-diffusion-language-models-for-web-action-planning)
  - [18.3. Reproducing RL Experiments](#183-reproducing-rl-experiments)
- [19. Chrome extension agent workspace](#19-chrome-extension-agent-workspace)
- [20. Contributing](#20-contributing)
- [21. License](#21-license)
- [22. Contact](#22-contact)

<!-- toc:end -->

## 1. Documentation

**Full documentation**: [https://docs.openbrowser.me](https://docs.openbrowser.me)

## 2. Key Features

- **CodeAgent Architecture** - LLM writes Python code in a persistent Jupyter-like namespace for browser automation
- **Raw CDP Communication** - Direct Chrome DevTools Protocol for maximum control and speed
- **Native Web Search** - The package-native DDGS client with a relevance-checked, deadline-bounded provider fallback and a headless Bing fallback when keyless providers miss, in Python, the CLI, CodeAgent, and MCP. Search snippets are discovery previews.
- **Vision Support** - Screenshot analysis for visual understanding of pages
- **15 LLM Providers** - OpenAI, Anthropic, Google, Groq, AWS Bedrock, Azure, Ollama, DeepSeek, Cerebras, OpenRouter, OCI, and more
- **MCP Server** - Model Context Protocol for Claude Desktop, Claude Code, Codex, OpenCode, and other AI assistants.
  Modern clients use explicit contexts and isolated profiles. The server includes read-only status and reset tools.
- **CAPTCHA handoff** - `detect_captcha()` classifies the challenge locally across the focused document, open shadow roots, and every reachable cross-origin frame, `wait_for_captcha()` waits for a human or provider, and explicit `solve_captcha()` can first try the local `interactive` provider, which clicks reCAPTCHA v2, hCaptcha, and managed Turnstile checkboxes with trusted CDP input and needs no key, or it uses an authorized 2Captcha or CapSolver key for Turnstile, reCAPTCHA v2, reCAPTCHA v3 score, hCaptcha, Friendly Captcha, Arkose FunCaptcha, MTCaptcha (CapSolver), Prosopo Procaptcha (2Captcha), GeeTest v3 or v4, and AWS WAF, or the `audio` provider for reCAPTCHA v2 audio challenges. hCaptcha serves no current audio challenge, so an hCaptcha-only page with `provider=audio` returns `captcha_audio_provider_unsupported` without starting a solver driver. With the `interactive` provider, an opened hCaptcha visual challenge opens the site-enabled Accessibility Challenge menu for the user and returns a typed manual handoff; the accessibility cookie signup stays user-owned and is never automated. Detection routing is verified on live hCaptcha, reCAPTCHA v2, reCAPTCHA v3, Turnstile, Friendly Captcha, and GeeTest demos, plus loopback fixtures for Arkose, Prosopo, MTCaptcha, and AWS WAF. The local audio backend needs the `captcha-audio` extra; the remote backend uses the base dependencies and uses the extra for trimming when available. For a smaller install and faster short-clip decoding, install `captcha-audio-onnx`, extract the pinned sherpa-onnx `tiny.en` archive to `~/.cache/openbrowser/models/sherpa-onnx-whisper-tiny.en`, and set `OPENBROWSER_CAPTCHA_ASR_PROVIDER=sherpa`; the default stays faster-whisper, and the ONNX backend is English-only with that model and reports no Whisper confidence. Its local default needs no API key and uses local Whisper transcription; model files may download on first use. Set `OPENBROWSER_CAPTCHA_ASR_PROVIDER=groq` and `GROQ_API_KEY` for the explicit remote Whisper backend, which sends the challenge audio and request metadata, never cookies or page data, and makes one bounded 429 retry per transcription. The local backend trims the challenge tone edges before recognition, and the remote backend trims when the decoder is available. The audio path compacts spaced digit runs and digit words in 17 supported languages into one digit string for numeric challenges, and preserves non-Latin word answers, opens the checkbox challenge when only the anchor is present, follows the challenge page language, clicks play and verify with trusted CDP input, types the answer as trusted per-character CDP key events with a bounded 2 to 8 ms jitter and verifies the exact value before submit, falls back to a single trusted `Input.insertText` and then to JavaScript only when a trusted path is unavailable (`OPENBROWSER_CAPTCHA_TYPING_MODE=insert` restores the single-insertion mode), follows the real parent frame chain, and binds to the selected sitekey, including enterprise and multi-widget frames, mutes playback on the `playing` event and restores it on `ended` or a 10 second fallback, waits with a frame-local MutationObserver with a bounded timeout, calls top-page `grecaptcha.reset` for the selected widget before a retry reload, retries an empty transcript in English by default, can navigate the selected challenge frame to `hl=en` with `OPENBROWSER_CAPTCHA_AUDIO_FORCE_ENGLISH=true`, reports local Whisper confidence, and the local backend escalates a non-English partial numeric transcript once to the base model when it yields more digits, escalates a low-confidence non-English word transcript once to base when base confidence is higher, and offers an opt-in low-confidence retry gate that also retries in English, and the solve is bounded to three rounds. The default routes Korean and Vietnamese directly to the small primary; Hindi and every other language keep the tiny-to-base ladder, and Hindi caps the automatic small target at base. An explicit model is never replaced by the language route. A default Vietnamese transcript that is a short mix of exact digit words and measured homophones is retried once with a Vietnamese digit-word prompt, and the rescue replaces it only when the result is an equal-length digit string. A provider cookie or provider script alone is not a challenge; DataDome, PerimeterX, Akamai, and Kasada need a challenge frame or widget, and `solved` needs a solution form field. The opt-in humanized typing path supports checked typo recovery on selection-aware inputs and on email or number inputs that expose only a value. Solving is opt-in, with typed errors and bounded polling. The remote backend returns typed `captcha_audio_asr_*` errors and reports `asr.provider` and `asr.model` in the result.
- **CLI Daemon** - Persistent browser daemon with `-c` flag for direct code execution from Bash. It provides explicit startup ownership, health and recovery status, saved login state, and 10-minute auto-shutdown. A failing `-c` call reports the submitted source line and redacts obvious secret literals from the displayed source.
- **Attach to an existing Chrome** - `openbrowser-ai attach --cdp-url http://localhost:9222 -c CODE` runs one Python code block in-process against an already-running Chrome page. It uses the first real HTTP(S) page and skips blank pages, preflights HTTP(S) endpoints, never launches a managed browser, and never kills the external browser. Use it when the page is already logged in and the code should run once against that page. Stdout is uncapped by default; pass `--max-output N` (0 disables the cap) or set `OPENBROWSER_MAX_OUTPUT` to cap it, and a capped run warns on stderr when it truncates.
- **CLI frontends** - OpenBrowser 0.1.273 platform wheels send eligible warm `-c` calls through a native client. The native frontend also handles `daemon stop`, `daemon force-stop`, `daemon reset`, and `-c CODE --reset-before`. The native interpreter supports `Path(...).read_text()`, `Path(...).write_text(text)`, bounded `open(path, 'w').write(text)`, `open(path).read()`, `__import__('time').time()`, bounded `json.dumps(value)` with `indent`, `ensure_ascii`, and `sort_keys`, plain `import json` and the preloaded `json` name, standalone `await browser.take_screenshot(path=..., full_page=...)`, bounded current-session `browser._cdp_set_viewport(width, height, mobile=...)`, bounded `click_text(text, exact=..., timeout=..., role=...)` and `fill_by_label(label, text, exact=..., timeout=...)` for visible text or accessible-name targets and labeled form controls, zero-argument `page_title()` and `page_text()` for the current title and visible body text, bounded `send_keys(...)` for printable ASCII text, common special keys, and modifier combinations, and printable Unicode or multi-line string literals; unsupported keywords, modes, imports, JSON options, controls, format characters, screenshot value uses, viewport targets, custom scales, and key strings outside the native subset remain on the Python backend. The Python backend owns startup and the remaining CLI commands. Global options before `warm`, such as `--proxy-url`, `--headless`, and `--user-data-dir`, use the Python backend and apply to the daemon environment. See the [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli). `scrape --no-browser` uses OpenBrowser no-browser mode: a light console entry that starts no Chrome, Blink, or V8 process and does not import the browser or configuration stack
- **Batch scraping** - `scrape_pages` and the CLI batch scrape multiple URLs with bounded concurrency. An explicit `--no-browser` or `--engine http` batch starts no browser
- **Explicit Lifecycle State** - Browser, CDP, navigation, focus, storage, downloads, agent runs, and CodeAgent runs report typed phases that replace log inspection
- **Workflow Recording** - Record, replay, and export browser sessions to Jupyter notebooks or API crawler code
- **Video Recording** - Record browser sessions as video files with ffmpeg
- **Cloud Platform** - Full-stack web UI with real-time VNC streaming, saved logins (KMS-encrypted), scheduled workflows (EventBridge + SQS), and email notifications (SES)
- **Plugin System** - Claude Code plugin and skills.sh pack with 8 guided skills. The skills are setup, deep research, web scraping, form filling, e2e testing, page analysis, accessibility audit, and file download.

## 3. Installation

### 3.1. Quick install (macOS / Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/billy-enrizky/openbrowser-ai/main/install.sh | sh
```

### 3.2. Quick install (Windows PowerShell)

```powershell
irm https://raw.githubusercontent.com/billy-enrizky/openbrowser-ai/main/install.ps1 | iex
```

The installers require Python 3.12 or newer. They use `uv`, then `pipx`, then `pip`.

To request a pip user install with `--local`, run:

```bash
curl -fsSL https://raw.githubusercontent.com/billy-enrizky/openbrowser-ai/main/install.sh | sh -s -- --local
```

The installer still prefers `uv` or `pipx` when either is available. The flag changes the pip fallback to `pip install --user`.

For a reviewable install, download the script, inspect it, then run it:

```bash
curl -fsSL https://raw.githubusercontent.com/billy-enrizky/openbrowser-ai/main/install.sh -o /tmp/openbrowser-install.sh
less /tmp/openbrowser-install.sh
sh /tmp/openbrowser-install.sh
```

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/billy-enrizky/openbrowser-ai/main/install.ps1 -OutFile "$env:TEMP\openbrowser-install.ps1"
Get-Content "$env:TEMP\openbrowser-install.ps1"
& "$env:TEMP\openbrowser-install.ps1"
```

The v0.1.181 release assets publish SHA-256 digests. Compare the downloaded file with `gh release view v0.1.181 --repo billy-enrizky/openbrowser-ai --json assets` before running a pinned download. The one-line commands above remain convenience options.

### 3.3. Homebrew (macOS / Linux)

```bash
brew tap billy-enrizky/openbrowser
brew install openbrowser-ai
```

### 3.4. pip

```bash
pip install openbrowser-ai
```

### 3.5. uv (recommended)

```bash
uv tool install openbrowser-ai
```

### 3.6. uvx (zero install)

Run without installing the CLI. `uvx` downloads and caches the package.

OpenBrowser `0.1.273` provides the canonical `web-search` command. The examples below run the published package with `uvx`.

```bash
# MCP server mode
uvx openbrowser-ai --mcp

# CLI daemon mode
uvx openbrowser-ai -c "await navigate('https://example.com')"

# Native web search. This command does not start Chromium.
uvx openbrowser-ai web-search "OpenBrowser MCP docs"
uvx openbrowser-ai web-search "OpenBrowser MCP docs" --json --output web-search-results.json
uvx openbrowser-ai web-search "OpenBrowser MCP docs" --urls-only --output web-search-urls.txt
uvx openbrowser-ai scrape --urls-file web-search-urls.txt --no-browser --output scraped-pages.jsonl --output-format jsonl

# OpenBrowser no-browser mode: no Chrome, Blink, or V8 process
uvx openbrowser-ai scrape https://example.com --no-browser --format markdown
uvx openbrowser-ai scrape https://example.com --format json --selector "article"
uvx openbrowser-ai scrape https://example.com --render-mode no-render

# One-shot task with lightweight rendering
uvx openbrowser-ai --render-mode lightweight -p "Read the page title"

# One-shot task without screenshots or visual-only actions
uvx openbrowser-ai --no-render -p "Read the page title"

# Batch scrape with bounded HTTP concurrency
uvx openbrowser-ai scrape https://a.example https://b.example --jsonl --concurrency 8
uvx openbrowser-ai scrape --urls-file urls.txt --output results.jsonl
```

`scrape` accepts multiple URLs or a file with one URL per line; `--urls` is an alias for `--url`. `--format markdown` (the default) or `--format json` selects page content. Use `--output-format json` or `--output-format jsonl` to select batch serialization. A `.jsonl` output path selects JSONL by default. Each result records its URL, success state, engine, content or error, duration, and timing. One failed URL does not stop the batch.

`--no-browser` is OpenBrowser no-browser mode. It starts no Chrome, Blink, or V8 process and stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable on this path. The asset flags `--no-css`, `--no-images`, `--no-fonts`, `--no-media`, and `--render-mode` control the browser fallback and leave the no-browser HTTP path unchanged. Use the default `auto` engine or `--engine browser` when a page needs JavaScript.

In CodeAgent and MCP execution, call `await scrape_pages(urls, concurrency=4)`. HTTP requests run concurrently up to the limit. Browser fallbacks run sequentially, and each URL returns its own result.

`openbrowser-ai web-search` prints a compact table by default. Use `--json` for a JSON array or `--urls-only` to write one URL per line. Search snippets are discovery previews. Scrape and read each source page before you cite it. The package caps `max_results` at 20.

The Python API exports synchronous `web_search` and asynchronous `aweb_search` from `openbrowser.web_search`. The `openbrowser-ai web-search` command calls this client directly in process. The auto path tries the preferred DDGS backends in order under a short fast-chain budget, rejects rows that share no significant query token, then uses one headless Bing browser search when the keyless providers miss and no time limit is set. The whole search is bounded at five seconds. Set `OPENBROWSER_WEB_SEARCH_BROWSER_FALLBACK=0` to keep web search browserless; a keyless provider miss then returns an empty list. Both functions return typed `WebSearchResult` values with `title`, `url`, and `snippet` fields. Explicit backend failures raise `WebSearchError`; the auto path returns an empty list when every route misses. The error recommends browser web search as a fallback. The legacy `openbrowser.search` module and its `search` and `asearch` names remain as compatibility aliases.

```python
from openbrowser.web_search import web_search

results = web_search("OpenBrowser MCP", max_results=5)
```

Inside an async function, import and await `aweb_search`:

```python
from openbrowser.web_search import aweb_search

results = await aweb_search("OpenBrowser MCP", max_results=5)
```

The render modes are `full`, `lightweight`, and `no-render`. Full mode uses normal browser rendering. Lightweight mode blocks images, web fonts, and media. No-render mode disables screenshots and visual-only actions.

For one-shot prompt runs, pass `--render-mode` or use `--no-render` as a shortcut for `--render-mode no-render`. The `scrape` command accepts `--render-mode`. `--lightweight` selects lightweight rendering.

### 3.7. pipx

```bash
pipx install openbrowser-ai
```

### 3.8. From source

```bash
git clone https://github.com/billy-enrizky/openbrowser-ai.git
cd openbrowser-ai
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[all]"
```

Source and editable installs use the Python frontend by default. Native wheel builds require a supported Rust target. See the [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli) for build options and the output limit.

### 3.9. Optional Dependencies

```bash
pip install openbrowser-ai             # CLI, lean MCP server, and browser runtime
pip install openbrowser-ai[agent]      # Agent and CodeAgent with the LLM SDKs
pip install openbrowser-ai[mcp]        # MCP SDK transport for OPENBROWSER_MCP_TRANSPORT=sdk
pip install openbrowser-ai[telemetry]  # PostHog telemetry, off until you opt in
pip install openbrowser-ai[captcha-audio] # reCAPTCHA v2 audio with local Whisper and optional remote ASR
pip install openbrowser-ai[captcha-audio-onnx] # opt-in sherpa-onnx audio backend with a local ONNX Whisper model
pip install openbrowser-ai[all]        # Every optional provider, extra, and the interactive CLI
pip install openbrowser-ai[anthropic]  # Anthropic Claude
pip install openbrowser-ai[groq]       # Groq
pip install openbrowser-ai[ollama]     # Ollama (local models)
pip install openbrowser-ai[aws]        # AWS Bedrock
pip install openbrowser-ai[azure]      # Azure OpenAI
pip install openbrowser-ai[video]      # Video recording support
```

> **No separate browser install needed.** OpenBrowser auto-detects any installed Chromium-based browser (Chrome, Edge, Brave, Chromium) and uses it directly. If none is found and `uvx` is available, Chromium is installed automatically on first run. To pre-install manually (requires `uvx`): `openbrowser-ai install`

## 4. Quick Start

The CodeAgent examples below need `openbrowser-ai[agent]` and a matching provider key. Local models need no hosted provider key. BrowserSession examples and `openbrowser-ai -c` need no separate OpenAI, OpenBrowser, or MCP API key.

### 4.1. Basic Usage

```python
import asyncio
from openbrowser import CodeAgent, ChatGoogle

async def main():
    agent = CodeAgent(
        task="Go to google.com and search for 'Python tutorials'",
        llm=ChatGoogle(model="gemini-3-flash-preview"),
    )

    session = await agent.run()
    print(f"Result: {agent.status.result}")
    print(f"Executed cells: {len(session.cells)}")

asyncio.run(main())
```

By default, CodeAgent keeps generated files under a unique temporary agent
directory. Pass `file_system=FileSystem(base_dir=...)` when a stable path is
required. Constructing `FileSystem` clears `<base_dir>/openbrowser_agent_data`,
so keep that subdirectory disposable or use a fresh base directory per run.

### 4.2. With Different LLM Providers

```python
from openbrowser import CodeAgent, ChatOpenAI, ChatAnthropic, ChatGoogle

# OpenAI
agent = CodeAgent(task="...", llm=ChatOpenAI(model="gpt-5.2"))

# Anthropic
agent = CodeAgent(task="...", llm=ChatAnthropic(model="claude-sonnet-4-6"))

# Google Gemini
agent = CodeAgent(task="...", llm=ChatGoogle(model="gemini-3-flash-preview"))
```

### 4.3. Using Browser Session Directly

```python
import asyncio
from openbrowser import BrowserSession, BrowserProfile

async def main():
    profile = BrowserProfile(
        headless=True,
        viewport={"width": 1920, "height": 1080},
    )
    
    session = BrowserSession(browser_profile=profile)
    await session.start()
    
    await session.navigate_to("https://example.com")
    screenshot = await session.take_screenshot()
    
    await session.stop()

asyncio.run(main())
```

`await session.navigate_to(url)` waits for the document's `load` milestone. Use keyword options such as `wait_until="domcontentloaded"` and `timeout_ms=10000` to choose another milestone and deadline. Supported milestones are `commit`, `domcontentloaded`, `load`, and Chromium's `networkIdle` lifecycle event through `wait_until="networkidle"`. They do not establish application hydration or business-task completion.

Cancelling `navigate_to()` cancels that request without replaying navigation. An overlapping request raises `NavigationBusyError`. Wait for the active request to finish before trying again. A download handoff still returns `None` and is recorded as `download`. `session.lifecycle_snapshot()["navigation"]` reports the active or last operation, including its requested URL, observed URL, generation, phase, and error.

When CodeAgent extracts an initial URL from its task, it awaits the registered `navigate` action without an additional fixed delay. The default action awaits the navigation contract above. If you replace `navigate` with a custom action, that action must await the readiness your task needs before returning. CodeAgent does not add a load or hydration check after a custom action returns, even if the action waits only for `commit`.

## 5. Configuration

### 5.1. Config file lifecycle

OpenBrowser reads `config.json` from `OPENBROWSER_CONFIG_PATH`, then `OPENBROWSER_CONFIG_DIR/config.json`, then `XDG_CONFIG_HOME/openbrowser/config.json`. Run `uvx openbrowser-ai config status` to inspect the selected path and its state as JSON. If the selected file does not exist, the status check creates the default once.

OpenBrowser creates a missing file once with defaults. It never rewrites a legacy, invalid, or unreadable file automatically. The product blocks browser startup with a stable `config_*` error code and a fix hint. If you can fix the file in place, do that and restart any running daemon or MCP server.

If you want a fresh default, move the file to a unique backup name first. Moving it aside creates a new default on the next start and does not migrate the old settings. Keep the backup because it may contain proxy credentials or API keys.

```bash
uvx openbrowser-ai config status
# Move the exact "path" value reported by the command. Do not assume the default path.
mv <path-from-status> <path-from-status>.invalid.$(date +%Y%m%d%H%M%S)
uvx openbrowser-ai config status
```

`daemon status` and MCP `get_status` include an additive `config` block with the startup snapshot, current snapshot, and `restart_required`. A long-lived daemon or MCP process does not hot reload config.

When a profile is present, both status surfaces include `profile.resolution`. Daemon status resolves the profile before the first browser start. MCP `get_status` includes it after the context has resolved its profile. Each entry has a `source` key plus a `value`, or a `mode` and optional `count`.

The source is `default`, `config`, `environment`, `managed`, or `cli`. Paths, booleans, channel, executable, download path, action delay, scale factor, and security mode report a value. Storage state, proxy, and browser arguments report only a mode and source, with an argument count for `args`. This keeps cookies, proxy credentials, and argument values out of status.

When a browser session exists, status includes `browser.cdp`. The block reports the root connection phase, client presence, last probe time and latency, a closed error code, and any pending cleanup. `cdp.healthy` is the last accepted connect or probe observation while the lifecycle preserves an active health claim. An inactive snapshot can report `null` and keeps the history fields. Use `cdp.last_probe_at` to tell whether a probe ran and how recent it is.

`cdp.phase` is one of `disconnected`, `resolving`, `connecting`, `connected`, `degraded`, or `failed`. `cdp.last_error_code` is `null` or one of `not_connected`, `timeout`, `connection_closed`, `session_not_found`, `probe_failed`, `connect_failed`, or `cancelled`. `session_not_found` can come from target attachment during connect setup as well as the root probe. `cdp_connected` is a legacy pointer-presence alias.

Read `cdp.healthy` for the health result. Root CDP health covers the root connection. A target session, tab, or page can still fail. Daemon status reports the last observation without probing.

MCP probes an existing session before execution when time remains, while `get_status` itself stays read-only and does not probe or start a browser.

The same status surfaces add `browser.health` when a session exists. `health.phase` is `unknown`, `healthy`, `degraded`, `crashed`, `stopped`, or `failed`. The block records page-target crash history, the latest focus-recovery outcome, and a status-time local process check. `health.healthy=true` means setup or focus recovery was observed.

A page read shows the current page state. Hydration and target readiness can differ. `process_present` is `null` when the published CDP root is not bound to the recorded local owner, or when process identity is inconclusive. That includes remote browsers, stopped sessions, and ambiguous PID reuse.

`health` never performs a page probe or starts a browser. A status response without `health` means no browser session exists.

### 5.2. Environment Variables

Provider keys are for Agent and CodeAgent runs that use a hosted provider. Local models need no hosted provider key. MCP, `openbrowser-ai -c`, `scrape`, `web-search`, and the browser skills need no separate OpenAI, OpenBrowser, or MCP API key.

```bash
# Google (recommended)
export GOOGLE_API_KEY="..."

# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Groq
export GROQ_API_KEY="gsk_..."

# AWS Bedrock
export AWS_ACCESS_KEY_ID="..."
export AWS_SECRET_ACCESS_KEY="..."
export AWS_DEFAULT_REGION="us-west-2"

# Azure OpenAI
export AZURE_OPENAI_API_KEY="..."
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
```

### 5.3. BrowserProfile Options

```python
from openbrowser import BrowserProfile

profile = BrowserProfile(
    headless=True,
    viewport={"width": 1280, "height": 720},
    disable_security=False,
    extra_chromium_args=["--disable-gpu"],
    record_video_dir="./recordings",
    proxy={
        "server": "http://proxy.example.com:8080",
        "username": "user",
        "password": "pass",
    },
)
```

## 6. Supported LLM Providers

| Provider | Class | Models |
|----------|-------|--------|
| **Google** | `ChatGoogle` | gemini-3-flash-preview, gemini-3-pro |
| **OpenAI** | `ChatOpenAI` | gpt-5.2, o4-mini, o3 |
| **Anthropic** | `ChatAnthropic` | claude-sonnet-4-6, claude-opus-4-6 |
| **Groq** | `ChatGroq` | llama-4-scout, qwen3-32b |
| **AWS Bedrock** | `ChatAWSBedrock` | anthropic.claude-sonnet-4-6, amazon.nova-pro |
| **AWS Bedrock (Anthropic)** | `ChatAnthropicBedrock` | Claude models via Anthropic Bedrock SDK |
| **Azure OpenAI** | `ChatAzureOpenAI` | Any Azure-deployed model |
| **OpenRouter** | `ChatOpenRouter` | Any model on openrouter.ai |
| **DeepSeek** | `ChatDeepSeek` | deepseek-chat, deepseek-r1 |
| **Cerebras** | `ChatCerebras` | llama-4-scout, qwen-3-235b |
| **Ollama** | `ChatOllama` | llama-4-scout, deepseek-r1 (local) |
| **OCI** | `ChatOCIRaw` | Oracle Cloud GenAI models |
| **Browser-Use** | `ChatBrowserUse` | External LLM service |

## 7. Claude Code Plugin

Install OpenBrowser as a Claude Code plugin:

```bash
# Add the marketplace (one-time)
claude plugin marketplace add billy-enrizky/openbrowser-ai

# Install the plugin
claude plugin install openbrowser@openbrowser-ai
```

This installs the MCP server and 8 built-in skills:

| Skill | Description |
|-------|-------------|
| `setup` | Install the CLI and browser, configure MCP and profiles, and check a real session |
| `deep-research` | Conduct cited, multi-source web research and produce markdown and JSON reports |
| `web-scraping` | Extract structured data, handle pagination |
| `form-filling` | Fill forms, login flows, multi-step wizards |
| `e2e-testing` | Test web apps by simulating user interactions |
| `page-analysis` | Analyze page content, structure, metadata |
| `accessibility-audit` | Audit pages for WCAG compliance |
| `file-download` | Download files (PDFs, CSVs) using browser session |

See [plugin/README.md](plugin/README.md) for detailed tool parameter documentation.

## 8. skills.sh

Install the OpenBrowser skill pack with the [skills.sh](https://skills.sh) CLI:

```bash
npx skills add billy-enrizky/openbrowser-ai
```

Install only the first-time setup skill:

```bash
npx skills add billy-enrizky/openbrowser-ai --skill setup -a codex
```

The pack includes `setup`, `deep-research`, `web-scraping`, `form-filling`, `e2e-testing`, `page-analysis`, `accessibility-audit`, and `file-download`. These commands install skill definitions. They do not run the setup workflow. After installation, invoke the `setup` skill to install the CLI and Chromium, configure MCP and profiles, and check a real browser session. Skills are installed to the current project by default. Add `-g` for all projects.

## 9. Codex

OpenBrowser works with OpenAI Codex via native skill discovery.

### 9.1. Quick Install

Tell Codex:

```
Fetch and follow instructions from https://raw.githubusercontent.com/billy-enrizky/openbrowser-ai/refs/heads/main/.codex/INSTALL.md
```

### 9.2. Manual Install

```bash
# Clone the repository
git clone https://github.com/billy-enrizky/openbrowser-ai.git ~/.codex/openbrowser

# Symlink skills for native discovery
mkdir -p ~/.agents/skills
ln -s ~/.codex/openbrowser/plugin/skills ~/.agents/skills/openbrowser

# Restart Codex
```

Then configure the MCP server in your project (see [MCP Server](#12-mcp-server) below).

Detailed docs: [.codex/INSTALL.md](.codex/INSTALL.md)

## 10. OpenCode

OpenBrowser works with [OpenCode.ai](https://opencode.ai) via plugin and skill symlinks.

### 10.1. Quick Install

Tell OpenCode:

```
Fetch and follow instructions from https://raw.githubusercontent.com/billy-enrizky/openbrowser-ai/refs/heads/main/.opencode/INSTALL.md
```

### 10.2. Manual Install

```bash
# Clone the repository
git clone https://github.com/billy-enrizky/openbrowser-ai.git ~/.config/opencode/openbrowser

# Create directories
mkdir -p ~/.config/opencode/plugins ~/.config/opencode/skills

# Symlink plugin and skills
ln -s ~/.config/opencode/openbrowser/.opencode/plugins/openbrowser.js ~/.config/opencode/plugins/openbrowser.js
ln -s ~/.config/opencode/openbrowser/plugin/skills ~/.config/opencode/skills/openbrowser

# Restart OpenCode
```

Then configure the MCP server in your project (see [MCP Server](#12-mcp-server) below).

Detailed docs: [.opencode/INSTALL.md](.opencode/INSTALL.md)

## 11. OpenClaw

[OpenClaw](https://openclaw.ai) supports OpenBrowser via the CLI daemon. Install OpenBrowser,
then use `openbrowser-ai -c` from the Bash tool:

Before a sequence of calls, run `openbrowser-ai warm` once to start the daemon and browser.

```bash
openbrowser-ai warm
openbrowser-ai -c "await navigate('https://example.com')"
openbrowser-ai -c "print(await evaluate('document.title'))"
```

The daemon starts automatically on first use and persists variables across calls.

For OpenClaw plugin documentation, see [docs.openclaw.ai/tools/plugin](https://docs.openclaw.ai/tools/plugin).

## 12. MCP Server

[![MCP Registry](https://img.shields.io/badge/MCP-Registry-blue)](https://registry.modelcontextprotocol.io/?q=openbrowser)

OpenBrowser includes an MCP (Model Context Protocol) server that exposes browser automation as tools for AI assistants like Claude. Listed on the [MCP Registry](https://registry.modelcontextprotocol.io/?q=openbrowser) as `me.openbrowser/openbrowser-ai`. The default stdio transport is a lean JSON-RPC loop that answers discovery and the tool catalog before it imports the MCP SDK. It negotiates protocol version `2026-07-28` with modern clients.

Set `OPENBROWSER_MCP_TRANSPORT=sdk` to use the MCP SDK 2.3 escape hatch. Invalid values exit with code 2. No separate OpenAI, OpenBrowser, or MCP API key is required. The MCP client provides the intelligence.

By default, each modern MCP context uses an isolated managed profile under `~/.config/openbrowser/profiles/mcp-<owner-id>`. The legacy no-handle owner uses `mcp-<server-instance-id>`. The owner ID is internal. Read the resolved path from `get_status.profile.user_data_dir`.

The `context_id` handle is separate. The profile's `storage_state.json` is seeded once from `~/.config/openbrowser/profiles/default/storage_state.json`, so existing logins are available without allowing concurrent contexts to kill or corrupt one another's browser. After a confirmed `close_context`, OpenBrowser merges the managed login state into `profiles/default/storage_state.json` and removes the managed profile. A failed close keeps the profile for retry. Set `OPENBROWSER_MCP_PROFILE_PERSISTENCE=true`, or configure an explicit `OPENBROWSER_USER_DATA_DIR` or `OPENBROWSER_STORAGE_STATE`, to keep it. `OPENBROWSER_PROFILES_DIR` changes the managed-profile root and does not disable the stale sweep. Use `OPENBROWSER_MCP_PROFILE_PERSISTENCE=true` to keep the current owner's profile. The sweep removes old orphan profiles without merging their stale login state. It removes orphan `mcp-*` profiles older than seven days, capped at 32 profiles and 512 MiB, and skips live leases, persistent profiles, recent entries, `default`, non-`mcp-*` entries, and symlinks. A new MCP server process cannot resume a context handle, and it creates a new isolated profile unless you configure an explicit shared profile.

Configure `OPENBROWSER_USER_DATA_DIR` for a profile that survives restarts. `OPENBROWSER_STORAGE_STATE` is a one-time seed for managed profiles. Later changes are saved to the active profile copy. OpenBrowser also auto-cleans disposable Chromium caches in managed profiles, which keeps disk usage down without deleting cookies or login state.

If you explicitly configure the same `OPENBROWSER_USER_DATA_DIR` for multiple contexts or servers, the profile lease rejects the second owner with a clear error.

The native entry delegates `--mcp` to the Python server. Its stdio protocol and context lifecycle stay the same across CLI frontends. See the [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli).

### 12.1. Quick Setup

**Claude Code**: add to your project's `.mcp.json`:

```json
{
  "mcpServers": {
    "openbrowser": {
      "command": "uvx",
      "args": ["openbrowser-ai", "--mcp"]
    }
  }
}
```

**Claude Desktop**: add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "openbrowser": {
      "command": "uvx",
      "args": ["openbrowser-ai", "--mcp"],
      "env": {
        "OPENBROWSER_HEADLESS": "true"
      }
    }
  }
}
```

**Run directly:**

```bash
uvx openbrowser-ai --mcp
```

Set `OPENBROWSER_RENDER_MODE` to `full`, `lightweight`, or `no-render` to choose the policy for new MCP contexts. The default is `full`.

### 12.2. Tools

The MCP server exposes seven tools to modern `2026-07-28` clients. The legacy handshakes are `2024-11-05`, `2025-03-26`, `2025-06-18`, and `2025-11-25`. Those clients see four tools.

Both catalogs include stateless `web_search`. The modern catalog adds stateless `scrape_web`, which requests one HTTP(S) page in OpenBrowser no-browser mode. It starts no Chrome, Blink, or V8 process and stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable on this path.

- `create_context` creates an isolated context and returns a server-minted `context_id`. It accepts optional `locale` and `timezone_id` for that context and does not start a browser until the first `execute_code` call.
- `execute_code` runs Python code in the namespace for one context. Modern calls require `context_id`.
- `execute_code` accepts `reset_before=true` to close a stuck browser and rerun the code on the same profile in one call. Scalar variables and login state are preserved, and a reset failure returns an error without running the code.
- `get_status` returns server, context, browser, profile, tab, tools, downloads, storage-state, namespace-transfer, and config state as JSON. It includes `tools` availability and `downloads` (`count`, `pending`, `recent`, `pdf_detection`). It reads state and returns it without starting a browser.
- `reset_browser` closes a stuck browser and preserves scalar and scalar-only container variables unless `clear_variables` is true. Inspect `namespace_transfer.dropped` for names that could not be carried. Cookies and localStorage survive because the profile is reused.
- `close_context` closes one context and releases its browser and profile. The handle cannot be used after a successful close.
- `web_search` searches the web with the package-native DDGS client and a relevance-checked, deadline-bounded provider fallback, and returns a JSON array. It needs no `context_id`. The fast path is browserless; a keyless provider miss starts one headless Bing fallback for that search and closes it. Treat snippets as previews. Scrape and read source pages before citing them.
- `scrape_web` requests one static HTTP(S) page without a browser or `context_id`. This is OpenBrowser no-browser mode: it starts no Chrome, Blink, or V8 process and stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable on this path. Use `execute_code` for JavaScript pages.

A context is process-local. It lives until `close_context` or server exit. A new MCP server process cannot resume it.

The browser session closes after 10 minutes without an `execute_code` call. `get_status` does not refresh that timer. The context handle and scalar variables remain available. The next `execute_code` call starts a fresh browser.

A successful `close_context` invalidates the handle. If cleanup fails, the result is `close_failed` with a retryable flag. Retry `close_context` to finish cleanup. The handle cannot run `execute_code`, `get_status`, or `reset_browser` after a failed close. New calls while closing fail with `context_closing`. Calls after failed close fail with `context_close_failed`.

Clients that negotiate `2024-11-05`, `2025-03-26`, `2025-06-18`, or `2025-11-25` see four tools: `execute_code`, `get_status`, `reset_browser`, and `web_search`. The catalog includes stateless `web_search` and uses a legacy no-handle context. OpenBrowser rejects other protocol versions with MCP error `-32602`.

`execute_code` runs Python in the MCP server process with the permissions of the user that starts the server. It can read and write files, read environment variables, and open network connections. The MCP client's Bash permission rules do not apply to this path, and the client's tool log sees only the outer tool call. Set `OPENBROWSER_MCP_DISABLE_EXECUTE_CODE=true` to remove the tool, and run the server under a least-privilege account when the client is not fully trusted.

Pass optional `locale` and `timezone_id` to `create_context` to align `navigator.language`, `Accept-Language`, `Intl`, and `Date` with the proxy exit region for that context. `OPENBROWSER_LOCALE` and `OPENBROWSER_TIMEZONE` remain hard overrides when set.

A modern stateful request without `context_id` fails before it affects a browser. `create_context` does not need a handle. The default limit is 16 open contexts, including the legacy context. Set `OPENBROWSER_MCP_MAX_CONTEXTS` to change the limit.

If a browser connection fails, call `get_status` before retrying. Do not replay a page-changing action blindly because the first attempt may have partially run. An action failure ends with `[code=... retryable=... category=...]`; a closed CDP WebSocket reports `cdp_connection_lost` with `retryable=true` after the daemon recovers.

Read `browser.health` after a crash or connection failure. `phase=crashed` means the local process bound to the current root is missing or no longer matches its recorded identity. `phase=degraded` records a page-target crash and reports recovery as `not_attempted`, `pending`, `succeeded`, or `failed`. Wait while recovery is pending.

After a failed recovery, inspect `focus.last_error` and reset only when no usable target exists. Use `focus` and `tabs` for target-specific state. A missing `health` block means no context has a browser session.

**Available functions** (use `await` unless noted):

| Category | Functions |
|----------|-----------|
| **Navigation** | `navigate(url, new_tab)`, `go_back()`, `wait(seconds)` |
| **Interaction** | `find_element(role, name, element_id, tag, *, timeout)`, `click_element(...)`, `fill_element(text, ...)`, `click(index)`, `input_text(index, text, clear)`, `scroll(down, pages, index)`, `send_keys(keys)`, `upload_file(index, path)` |
| **Coordinate interaction** | `click_xy(x, y, button, click_count)`, `hover_xy(x, y)`, `scroll_xy(x, y, delta_x, delta_y)` for no-index canvas, PDF, embedded, and native-rendered targets |
| **Dropdowns** | `select_dropdown(index, text)`, `dropdown_options(index)` |
| **Tabs** | `get_tabs()` lists tabs without a DOM scan. `switch(tab_id)` and `close(tab_id)` accept the four-character suffix or the full CDP target ID |
| **Page context** | `page_title()` returns `document.title`. `page_text()` returns the visible body text |
| **JavaScript** | `evaluate(code)`: run JS in page context, returns Python objects |
| **Downloads** | `download_file(url, filename)` downloads a file with browser cookies. `wait_for_download(timeout, url, lookback, download_ref)` waits for a terminal phase. `download_outcomes()`, `download_failures()`, and `list_downloads()` show synchronous history and directory views |
| **State** | `browser.get_browser_state_summary()` returns page metadata and interactive elements. Helpers use a screenshotless read |
| **CSS** | `get_selector_from_index(index)`: get CSS selector for an element |
| **Completion** | `done(text, success, files_to_display)`: signal task completion |

Prefer indexed actions whenever an element index exists. Coordinate actions use CSS viewport pixels. If a screenshot uses a `devicePixelRatio` other than 1, divide its coordinates by `window.devicePixelRatio` before calling an `*_xy` function.

**Bundled libraries**: `json`, `csv`, `re`, `datetime`, `asyncio`, `Path`, `requests`, `numpy`, `pandas`. **Only if installed**: `matplotlib`, `BeautifulSoup`, `pypdf` (`openbrowser-ai[pdf]`), `tabulate`.

### 12.3. Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `OPENBROWSER_MCP_TRANSPORT` | Stdio implementation: `lean` or `sdk`. Invalid values exit with code 2 | `lean` |
| `OPENBROWSER_HEADLESS` | Run browser without GUI | `true` |
| `OPENBROWSER_LOCALE` | Locale for `navigator.language`, `navigator.languages`, `Accept-Language`, and `Intl` formatting, for example `ja-JP`. Adds `--lang` and `--accept-lang` so new tabs and workers start aligned | (system) |
| `OPENBROWSER_TIMEZONE` | IANA timezone for `Intl.DateTimeFormat` and `Date`, for example `Asia/Tokyo`. Align it with the proxy exit region | (system) |
| `OPENBROWSER_ALLOWED_DOMAINS` | Comma-separated domain whitelist | (none) |
| `OPENBROWSER_ALLOW_PRIVATE_SCRAPE` | Set to `true` to let `scrape_web` fetch loopback, private, link-local, multicast, or reserved addresses. Off by default | `false` |
| `OPENBROWSER_BLOCK_PRIVATE_NETWORKS` | Set to `true` to resolve navigation hostnames and block private, loopback, link-local, metadata, reserved, multicast, and unspecified destinations before any browser connection. Rechecked on redirects and new tabs. Off by default for local automation | `false` |
| `OPENBROWSER_BLOCK_PRIVATE_NETWORK_REQUESTS` | Set to `true` to intercept every document and subresource request and block private, loopback, link-local, metadata, reserved, multicast, and unspecified destinations before the network. Requires `OPENBROWSER_BLOCK_PRIVATE_NETWORKS=true`. Measured at 38 ms and 15.4 percent p50 on a 20-image synthetic page, so it is off by default | `false` |
| `OPENBROWSER_USER_DATA_DIR` | Optional explicit Chrome profile directory. Omit it for one managed profile per context. The lease rejects concurrent owners | (auto: `~/.config/openbrowser/profiles/mcp-<owner-id>`) |
| `OPENBROWSER_STORAGE_STATE` | Optional JSON file used as a one-time seed for cookies plus localStorage in managed MCP profiles | (auto: per-context copy, seeded from `profiles/default`) |
| `OPENBROWSER_COMPACT_DESCRIPTION` | Set to `0` to keep the full tool descriptions. Compact descriptions are the default | (compact) |
| `OPENBROWSER_FULL_DESCRIPTION` | Set to `true` for the full tool descriptions. Takes precedence when both description flags are set | `false` |
| `OPENBROWSER_MCP_DISABLE_EXECUTE_CODE` | Set to `true` to remove `execute_code` from both catalogs and reject direct calls | `false` |
| `OPENBROWSER_MCP_PROFILE_PERSISTENCE` | Set to `true` to keep managed profiles after a confirmed close | `false` |
| `OPENBROWSER_ALLOW_NO_SANDBOX` | Set to `true` to start Chromium without its sandbox in a detected container. `IN_DOCKER=true` is a legacy alias, and `chromium_sandbox=False` is the profile-level opt-in | `false` |
| `OPENBROWSER_MAX_OUTPUT` | Max output characters per execution | `10000` |
| `OPENBROWSER_MCP_START_TIMEOUT` | Browser startup bound in seconds for one attempt. A timed-out startup is retried once after verified cleanup | `30` |
| `OPENBROWSER_MCP_EXEC_TIMEOUT` | Seconds before a tool call returns a timeout result | `110` |
| `OPENBROWSER_MCP_MAX_CONTEXTS` | Maximum open contexts total, including the legacy no-handle context | `16` |
| `OPENBROWSER_MCP_WORKSPACE_DIR` | Base directory for per-context workspaces | `~/Downloads/openbrowser-mcp/workspace` |
| `OPENBROWSER_SHUTDOWN_TIMEOUT` | Browser and context cleanup bound in seconds | `20` |
| `MCP_TELEMETRY` | Set to `true` to enable MCP usage events. Events also require `ANONYMIZED_TELEMETRY=true` | `false` |
| `ANONYMIZED_TELEMETRY` | Global telemetry switch. Set to `true` to opt in. The default sends no events | `false` |

## 13. Benchmark: Native Local Lanes

Section 13.1 reports the current native local baseline on OpenBrowser `0.1.273`.

### 13.1. Native Local Benchmarks

Last updated: January 2, 2027.

The benchmark reports OpenBrowser `0.1.273`, the cohort release. This cohort measured the source candidate and its native benchmark binary (`6c9aaf1b`), so it has no published wheel hash. Raw artifacts preserve the measured version strings, measured source commit `5b605746`, and release source commit `5b605746`. Lane load peaks were `0.45` to `3.31` against the `4.0` threshold. The interactive lanes ran on `x86_64`, `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`, Python `3.12.3`. The scraping lanes ran on `x86_64`, `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`, Python `3.12.3`.

The interactive lanes use OpenBrowser `0.1.273`. Comparator versions are agent-browser CLI `0.45.1`, browser-use CLI `1.0.12`, Chrome DevTools MCP `1.17.0`, Playwright CLI `0.1.27`, Playwright MCP `0.0.88`, and ego lite `0.6.5.36`. Every Chromium harness arm measured in this cohort uses Chrome for Testing `159.0.8154.112`. The cohort runs ten arms: OpenBrowser CLI, OpenBrowser MCP, agent-browser CLI, browser-use CLI, Chrome DevTools MCP, Playwright CLI, Playwright MCP, ego lite `0.6.5.36`, Blood Browser `0.1.12`, and bareweb `0.1.0`. Blood Browser and bareweb are own-engine reference bars that stay in every table and chart and never enter the win gate.

The scraping lanes use OpenBrowser `0.1.273` from the same measured source. Scraping comparators are Firecrawl Local `0.1.1`, Lightpanda `1.0.11`, Playwright CLI `0.1.27`, Playwright MCP `0.0.88`, and ego lite `0.6.5.36`. The render path uses QuickJS `0.15.0`. The scraping cohort also runs Blood Browser `0.1.12` and bareweb `0.1.0` in the same tables. The scraping latency artifact records the source manifest version `0.1.273` at commit `5b605746`; the native resource lane runs the candidate binary (SHA-256 `6c9aaf1b`).

All lanes use local deterministic fixtures with exact oracles. The full method, raw artifacts, and caveats are in [benchmarks/scraping/README.md](benchmarks/scraping/README.md), [benchmarks/interactive/README.md](benchmarks/interactive/README.md), and [the comparison page](https://docs.openbrowser.me/comparison).

**Interactive cold.** N=5 scored. All 225 collected rows completed, with 25 own-engine reference task failures recorded as `n/a`. Over the five paired comparators, both OpenBrowser surfaces win 25 of 25 cold p50 groups and 25 of 25 cold p95 groups, with 125 scored pairs, and 25 of 25 pairs against each of the five matrix comparators. Within that matrix, OpenBrowser CLI holds the lowest cold p50 and p95 on `wizard`, `modal`, `download`, and `tabs`, and OpenBrowser MCP holds `auth` p50 and p95. The all-arm count is 34 of 35 for each surface and statistic, with the one loss to bareweb on `modal`. OpenBrowser CLI wins the 25-pair cold head-to-head 18 to 7.

**Warm-session readiness.** N=5 scored. All 180 collected rows completed, with 15 own-engine reference task failures recorded as `n/a`. Both surfaces win 20 of 20 warm p50 groups and 20 of 20 warm p95 groups over the five paired comparators, with 100 scored pairs, and 20 of 20 pairs against each of the five matrix comparators. OpenBrowser MCP holds the lowest warm p50 on all four tasks and the lowest warm p95 on `modal`, `download`, and `tabs` within the matrix; OpenBrowser CLI holds the lowest warm p95 on `wizard`. OpenBrowser MCP wins the 20-pair warm head-to-head 19 to 1.

**Cold resources.** The valid lane covers 225 of 225 observations plus 45 warmup observations. Over the five paired comparators, both surfaces win 25 of 25 median groups and 25 of 25 maximum groups for RSS and CPU, and 25 of 25 pairs against each paired comparator on both metrics. OpenBrowser CLI uses `67.9` to `70.1 MiB` cold RSS task medians and `0.36` to `0.38 s` CPU task medians; MCP uses `49.3` to `58.7 MiB` and `0.32` to `0.34 s`. ego lite spans `1,818.9` to `1,943.5 MiB` cold RSS and `5.48` to `5.95 s` cold CPU.

**Warm resources.** The valid lane covers 180 of 180 observations. Over the five paired comparators, both surfaces win 20 of 20 median groups and 20 of 20 maximum groups for RSS and CPU, and 20 of 20 pairs against each paired comparator on both metrics. OpenBrowser CLI uses `3.6` to `8.6 MiB` warm RSS task medians and `0.00` to `0.01 s` CPU task medians; MCP uses `4.2` to `5.3 MiB` and `0.00` to `0.01 s`. ego lite spans `1,406.5` to `1,493.0 MiB` warm RSS and `1.33` to `1.93 s` warm CPU.

**Scraping latency.** N=5 after one warmup, interleaved. All 225 rows passed. Each OpenBrowser mode wins 20 of 20 p50 groups and 20 of 20 p95 groups over the four paired scraping comparators, and 25 of 25 pairs against each of those four comparators. Against the own-engine reference bars, OpenBrowser full wins 25 of 25 pairs against Blood Browser and 24 of 25 against bareweb; OpenBrowser lightweight wins 25 of 25 and 23 of 25; OpenBrowser no-render wins 23 of 25 and 23 of 25. The all-arm p50 count is 35 of 35 for each mode; p95 is 34 of 35 for full and lightweight and 33 of 35 for no-render.

The `asset_heavy` oracle checks 20 JavaScript-rendered headlines. The render modes load different subresources. The task measures configured render policy. It makes no claim of equal asset transfer.

**Scraping resources.** N=5 after one warmup. The all-arm scoreboard has 420 cells: 413 wins, 7 losses, 0 ties, 0 unknowns, and 0 validation errors; the paired scoreboard has 240 cells: 240 wins, 0 losses, and 0 ties. OpenBrowser service-tree RSS has a `3.551 MiB` lowest task median and a `3.836 MiB` sample maximum. OpenBrowser service-tree CPU is `0.821` to `5.466 ms` median and `7.035 ms` sample maximum. Firecrawl Local service-tree RSS spans a `27.102 MiB` task median to a `3,020.602 MiB` task median. Lightpanda publishes `122.379 MiB` RSS across tasks. ego lite spans `1,673.234` to `1,942.109 MiB` RSS and `562.673` to `1,114.961 ms` CPU.

**Startup modes.** Interactive CLI and MCP sessions use full Chrome by default. The Playwright headless shell is an explicit opt-in for scraping, headless text work, and memory-constrained runs. On 2026-12-12, full Chrome (Chrome for Testing 159.0.8154.59) used `639.4` to `645.3 MiB` warm process-tree RSS and `372.0` to `381.9 MiB` child footprint on the four interactive tasks, while the shell used `356.3` to `359.8 MiB` RSS and `109.3` to `113.2 MiB` footprint. The shell was `123` to `372 ms` faster on cold starts, but failed five of six public anti-bot detectors; full Chrome passed six of six, including the system Chrome default. A separate 2026-12-13 external sweep passed all six original detector pages on the 0.1.154 native wheel at 390x844, 768x1024, and 1280x800 with Chrome for Testing. The 0.1.171 native wheel passed the same seven detector pages on attempt 1 and passed the DeviceAndBrowserInfo behavioral login three consecutive times with all 26 signals false. The 0.1.182 published wheel passed all eight pages, including BrowserLeaks, on attempt 1 at 390x844, 768x1024, and 1280x800 on 2026-12-14. The 0.1.183 published wheel passed the same eight pages on attempt 1 on 2026-12-15. The 0.1.183 behavioral login probe reported isBot false with zero failed signals, and the Pixelscan behavior page scored 100/100 with zero robotic patterns. An earlier 0.1.152 sweep also passed at 1280x800 with the system Chrome default. This is dated detector evidence scoped to these pages. Set `OPENBROWSER_USE_HEADLESS_SHELL=1` to opt into the shell, or `0` to force full Chrome. The opt-in single-process low-memory mode remains available for memory-constrained scripted work.

**Locale and timezone alignment.** Set `OPENBROWSER_LOCALE` and `OPENBROWSER_TIMEZONE` to match the proxy exit region. The locale is applied at launch with `--lang` and `--accept-lang`, so the main document and dedicated workers start aligned. The timezone is applied with CDP `Emulation.setTimezoneOverride` on the initial target and every new tab. A new tab opened while a page is already running can execute its first inline script before the tab handler applies the timezone, then aligns after attach. Every configured zone is checked against Python `zoneinfo` offsets across a DST and fractional-offset matrix.

**Deep research.** Retained checks record the low-memory fallback at `164.0 MiB` at rest, `194.4 MiB` after three tabs, and `43.9 MiB` scrape peak. The fast search chain has a `2.02 s` median and zero zero-result runs in the controlled A/B. The legacy route has a `17.81 s` median and two zero-result runs.

**Typing budget.** A paired interleaved N=10 A/B on the Python CLI to daemon `send_keys` path, against a 23-character email and an exact value oracle, measured baseline p50/p95/p99 `532.01` / `627.78` / `944.26 ms` and candidate `69.74` / `94.12` / `124.25 ms`. Candidate won 10 of 10 pairs; median paired saving `462.27 ms` with bootstrap 95% CI `451.27` to `510.27 ms`. All 20 values matched exactly.

Charts, full tables, and per-sample evidence are on [the comparison page](https://docs.openbrowser.me/comparison).

### 13.2. What the measured paths do

The measured paths use four areas of work. These are candidate explanations. The page assigns no causal share to one mechanism without an ablation.

Every interactive claim refers to the measured native fast-path arms. The default full Python surface is outside these lanes.

1. **Request grouping and lean runtime.** The interactive MCP and CLI arms group several browser actions into one Python request for most tasks. The `auth` task uses a login program and an account program around the browser restart.

   The native fast path starts Chrome over a CDP pipe. The Python daemon surface uses a stdlib loopback CDP WebSocket client. Watchdog, event-schema, `.env`, and optional namespace imports stay lazy until first use.

   The native CLI frontend sends warm `-c` requests directly over the local socket. Daemon stop occurs outside the task timer.

2. **Lean MCP entry.** The measured MCP rows accept `server/discover` and the four stateful tools without loading the full Python tool registry. The generated-catalog `tools/list` path and stateless tools remain outside these rows.

3. **Strict HTTP.** `--no-browser` and `engine="http"` request and parse static pages without a browser. CLI and namespace batches reuse one pooled HTTP client with bounded concurrency. The stateless MCP `scrape_web` call creates a one-shot client per call.

4. **Targeted browser work.** Task scripts use selector and CDP helpers for known targets. This avoids a full DOM scan for those operations. Navigation and download paths remove duplicate lifecycle events. Download waits wake on completion events.

   Lightweight and no-render policies block selected asset types. The browser still loads Chromium, Blink, and V8.

On 2026-12-03, OpenBrowser `0.1.62` produced one sample per command:

- `openbrowser-ai --version`: `22.84 MiB` peak RSS and `0.03 s` user CPU.
- `web-search --json`: `50.20 MiB` peak RSS, `0.18 s` user CPU, and `3.70 s` wall.
- `scrape --no-browser`: `53.20 MiB` peak RSS, `0.11 s` user CPU, and `0.22 s` wall.

No browser process ran during those three commands. The raw measurements are in [results-cli-profile-20261203.json](benchmarks/interactive/results/results-cli-profile-20261203.json).

The deep-research fallback starts no Chrome on its no-browser path. The first browser fallback starts the dedicated daemon and Chrome lazily. Retained checks record the low-memory fallback at `164.0 MiB` at rest, `194.4 MiB` after three tabs, and `43.9 MiB` scrape peak.

The warm lane reaches `71.9 ms` p50 on `wizard` with one long-lived MCP context. Across the ten interfaces, OpenBrowser CLI holds the lowest cold p50 on four of five tasks and OpenBrowser MCP holds `auth`.

These lanes do not ablate session reuse, request granularity, or batching. Model-driven Agent and CodeAgent lanes, matched request-granularity lanes, and matched HTTP-only and browser-only lanes remain open.

## 14. CLI Usage

OpenBrowser 0.1.273 compatible wheels provide a native frontend for the exact form `openbrowser-ai -c CODE` against a warm daemon. Source and editable installs use Python. Use `openbrowser-ai-py` to select the Python client explicitly. The [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli) covers platform tags, the JSON response limit, and recovery after a send or response failure.

```bash
# Run a browser automation task with an LLM agent
uvx openbrowser-ai -p "Search for Python tutorials on Google"

# Execute code directly via persistent daemon
uvx openbrowser-ai -c "await navigate('https://example.com')"
uvx openbrowser-ai -c "print(await evaluate('document.title'))"

# Daemon management
uvx openbrowser-ai warm             # Start the daemon and browser before the first timed call
uvx openbrowser-ai daemon ensure    # Start or restart a daemon that matches the requested headless and profile settings
uvx openbrowser-ai daemon start     # Start, or restart a daemon whose profile or headless mode differs (auto-starts on first -c call)
uvx openbrowser-ai daemon stop      # Request shutdown; poll status or use force-stop to verify
uvx openbrowser-ai daemon force-stop # Force-stop the current endpoint after verifying the owner
uvx openbrowser-ai daemon status    # Show lifecycle, profile, browser, and tab state
uvx openbrowser-ai daemon reset     # Close the browser but keep the daemon process
uvx openbrowser-ai daemon doctor    # Diagnose socket, PID, profile, and log state
uvx openbrowser-ai daemon list      # List sockets and this user's daemon processes
uvx openbrowser-ai daemon reap      # Stop verified daemons and reap orphaned daemon processes
uvx openbrowser-ai daemon restart   # Restart daemon

# OpenBrowser no-browser mode: no Chrome, Blink, or V8 process
uvx openbrowser-ai scrape https://example.com --no-browser --only-main-content
uvx openbrowser-ai map https://docs.example.com --max-urls 50
uvx openbrowser-ai crawl https://docs.example.com --max-pages 20 --max-depth 2

# Install browser
uvx openbrowser-ai install

# Run MCP server
uvx openbrowser-ai --mcp
```

Before a sequence of `-c` calls, run `openbrowser-ai warm` once to start the daemon and browser:

```bash
openbrowser-ai warm
```

Then run the calls in the same environment. The daemon keeps Python variables between calls while it remains running.

Use `--render-mode full`, `--render-mode lightweight`, or `--render-mode no-render` to choose a one-shot rendering policy. Use `--no-render` as a shortcut for the last one. No-render mode disables screenshots and visual-only actions. For asset control without a mode change, use `--text-only` to block external CSS, images, fonts, media, and text tracks while keeping scripts and screenshots. You can also use one of `--no-css`, `--no-images`, `--no-fonts`, `--no-media`, or `--no-scripts`. The `scrape` command accepts `--no-css`, `--no-images`, `--no-fonts`, `--no-media`, and `--render-mode`.

`--no-scripts` is available on the one-shot prompt interface. The `scrape` browser fallback uses the Playwright headless shell by default. Interactive CLI and MCP sessions use full Chrome. Set `OPENBROWSER_USE_HEADLESS_SHELL=1` to opt into the shell outside scrape, or `0` to force full Chrome.

The `-c` flag connects to a persistent browser daemon over a Unix socket (localhost TCP on Windows). Variables persist across calls while the daemon is running when `OPENBROWSER_NATIVE_SPEC` is unset. The measured fast path executes one cell per request and does not persist variables. The daemon starts automatically on first use and shuts down after 10 minutes of inactivity. The `-c` path needs no separate OpenAI, OpenBrowser, or MCP API key.

After a browser failure, run `openbrowser-ai daemon status` before retrying because the first call may have partially run. Read `browser.health` for the last crash, focus-recovery, and local process observation. `health` is not a live page-readiness probe. Wait while recovery is pending. After a failed recovery, use `openbrowser-ai daemon reset` only when no usable target exists. Reset clears the Python executor and namespace, so persist values first.

The CLI daemon stores its browser profile in `~/.config/openbrowser/profiles/daemon`, so cookies and login sessions survive daemon restarts through Chrome's user-data directory. An explicit `storage_state` path is still loaded when configured. Custom sockets share the default profile by default to preserve existing logins. Set `OPENBROWSER_DAEMON_PROFILE_ISOLATION=true` or `OPENBROWSER_DAEMON_PROFILE_DIR` when several daemons must run with separate profiles.

`OPENBROWSER_USER_DATA_DIR` takes precedence over both and always selects that explicit profile. One-shot `-p` runs use `~/.config/openbrowser/profiles/cli`. Managed profiles automatically clear disposable browser caches on startup and shutdown while keeping auth state.

Execution defaults to 110 seconds so an agent with a 120 second tool timeout receives a structured timeout response. Override it with `OPENBROWSER_EXEC_TIMEOUT` and set `OPENBROWSER_READ_TIMEOUT` above that value if you need longer calls. `OPENBROWSER_DAEMON_INIT_TIMEOUT` bounds browser startup. `OPENBROWSER_SHUTDOWN_TIMEOUT` bounds inner session cleanup, while the daemon reset/stop wrapper waits up to 5 seconds. `OPENBROWSER_IDLE_TIMEOUT` changes the 600-second idle shutdown. The daemon downloads to `~/Downloads/openbrowser-daemon` by default, and those files survive `daemon stop`.

## 15. Project Structure

```
openbrowser-ai/
├── .claude-plugin/            # Claude Code marketplace config
├── .codex/                    # Codex integration
│   └── INSTALL.md
├── .opencode/                 # OpenCode integration
│   ├── INSTALL.md
│   └── plugins/openbrowser.js
├── plugin/                    # Plugin package (skills + MCP config)
│   ├── .claude-plugin/
│   ├── .mcp.json
│   └── skills/                # 8 guided skills
├── src/openbrowser/
│   ├── __init__.py            # Main exports
│   ├── cli.py                 # CLI commands
│   ├── config.py              # Configuration
│   ├── actor/                 # Element interaction
│   ├── agent/                 # First-party agent loop
│   ├── browser/               # CDP browser control
│   ├── code_use/              # Code agent + shared executor
│   ├── daemon/                # Persistent browser daemon (Unix socket)
│   ├── dom/                   # DOM extraction
│   ├── llm/                   # LLM providers
│   ├── mcp/                   # MCP server
│   └── tools/                 # Action registry
├── benchmarks/                # Interactive and scraping harnesses
│   ├── interactive/           # Cold, warm, and resource lanes
│   └── scraping/              # Firecrawl, Lightpanda, and no-browser lanes
└── tests/                     # Test suite
```

## 16. Testing

```bash
# Run unit tests
pytest tests/

# Run with verbose output
pytest tests/ -v
```

### 16.1. Benchmarks

Run the current native harnesses. See the benchmark guides for tasks, exact oracles, raw evidence, and host-load caveats:

```bash
uv run --locked python -m benchmarks.interactive.run_benchmark --help
uv run --locked python -m benchmarks.scraping.scrape_compare --help
```

- [Scraping benchmark guide](benchmarks/scraping/README.md)
- [Interactive benchmark guide](benchmarks/interactive/README.md)

Current native evidence is on [Benchmark Comparison](https://docs.openbrowser.me/comparison).

## 17. Backend and Frontend Deployment

The project includes a FastAPI backend and a Next.js frontend, both containerized with Docker.

### 17.1. Prerequisites

- Docker and Docker Compose
- A `.env` file in the project root with `POSTGRES_PASSWORD` and any LLM API keys (see `backend/env.example`)

### 17.2. Local Development (Docker Compose)

```bash
# Start backend + PostgreSQL (frontend runs locally)
docker-compose -f docker-compose.dev.yml up --build

# In a separate terminal, start the frontend
cd frontend && npm install && npm run dev
```

| Service | URL | Description |
|---------|-----|-------------|
| Backend | http://localhost:8000 | FastAPI + WebSocket (headless) |
| Frontend | http://localhost:3000 | Next.js dev server |
| PostgreSQL | localhost:5432 | Chat persistence |

The dev compose mounts `backend/app/` and `src/` as volumes for hot-reload. API keys are loaded from `backend/.env` via `env_file`. The `POSTGRES_PASSWORD` is read from the root `.env` file.

### 17.3. Full Stack (Docker Compose)

```bash
# Start all services (backend + frontend + PostgreSQL)
docker-compose up --build
```

This builds and runs both the backend and frontend containers together with PostgreSQL.

### 17.4. Backend

The backend is a FastAPI application in `backend/` with a multi-stage Dockerfile at `backend/Dockerfile`. The default `docker build` target is the hardened runtime, which removes the OS package database, apt, dpkg, pip, and bash. The `base` target keeps package metadata for scanning; `scripts/security/scan-container.sh` and the `container-security` workflow scan it with Trivy and attach an SBOM. It includes:

- REST API on port 8000
- WebSocket endpoint at `/ws` for real-time agent communication
- Headless Chromium worker. The public image does not include Xvfb, x11vnc, or websockify; VNC remains in the production backend.
- Kiosk security: Chromium enterprise policies. The public image does not ship the Openbox/X11 kiosk stack.
- Health check at `/health`

> Security note: authentication is enabled by default. The backend refuses
> to start with `AUTH_ENABLED=false` on a non-loopback host unless
> `ALLOW_INSECURE_LOCAL=true` is explicitly set for a stack whose host ports
> are published on `127.0.0.1` only. Tasks, projects, and event streams
> are scoped to the authenticated owner. Hosted agent navigation blocks
> private, loopback, link-local, and metadata destinations by default,
> including redirects and new tabs. For any remote deployment, enable Cognito
> auth and keep `AGENT_ALLOW_PRIVATE_NETWORKS=false`.
>
> See [SECURITY.md](SECURITY.md) for the reporting process, supported versions, and security defaults.

```bash
# Build the backend image
docker build -f backend/Dockerfile -t openbrowser-backend .

# Run standalone for local single-user use only.
# Ports are published on 127.0.0.1 so the unauthenticated stack is not
# reachable from the network.
docker run -p 127.0.0.1:8000:8000 \
  --env-file backend/.env \
  -e VNC_ENABLED=false \
  -e BROWSER_HEADLESS=true \
  -e AUTH_ENABLED=false \
  -e ALLOW_INSECURE_LOCAL=true \
  --shm-size=2g \
  openbrowser-backend
```

### 17.5. Frontend

The frontend is a Next.js application in `frontend/` with a Dockerfile at `frontend/Dockerfile`.

```bash
# Build the frontend image
cd frontend && docker build -t openbrowser-frontend .

# Run standalone
docker run -p 3000:3000 \
  -e NEXT_PUBLIC_API_URL=http://localhost:8000 \
  -e NEXT_PUBLIC_WS_URL=ws://localhost:8000/ws \
  openbrowser-frontend
```

### 17.6. Environment Variables

Key environment variables for the backend (see `backend/env.example` for the full list):

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_API_KEY` | Google/Gemini API key | (required) |
| `DEFAULT_LLM_MODEL` | Default model for agents | `gemini-3-flash-preview` |
| `AUTH_ENABLED` | Require Cognito JWT auth | `true` |
| `ALLOW_INSECURE_LOCAL` | Allow auth-off on a non-loopback bind for loopback-published local stacks | `false` |
| `AGENT_ALLOW_PRIVATE_NETWORKS` | Allow hosted agent navigation to private, loopback, link-local, and metadata destinations. Blocks by default, including redirects and new tabs | `false` |
| `OPENBROWSER_BLOCK_PRIVATE_NETWORKS` | Block browser navigation to private, loopback, link-local, metadata, reserved, multicast, and unspecified destinations. Rechecked on redirects and new tabs. Enable for remote or multi-user deployments | `false` |
| `OPENBROWSER_BLOCK_PRIVATE_NETWORK_REQUESTS` | Opt-in interception of every document and subresource request. Requires `OPENBROWSER_BLOCK_PRIVATE_NETWORKS=true` | `false` |
| `VNC_ENABLED` | Enable VNC browser viewing. The public image does not include the VNC tools | `false` |
| `BROWSER_HEADLESS` | Force headless browser mode. Defaults to true when VNC is disabled | `true` |
| `DATABASE_URL` | PostgreSQL connection string | (optional) |
| `POSTGRES_PASSWORD` | PostgreSQL password (root `.env`) | (required for compose) |

## 18. Research: Reinforcement Fine-Tuning for Browser Agents

Beyond the framework, we conducted two independent research studies on browser agents with reinforcement learning. Both studies use the [FormFactory benchmark](https://arxiv.org/abs/2506.01520) and OpenBrowser's browser execution environment. The benchmark contains 1,250 form-filling tasks across 8 domains.

### 18.1. Study 1: Browser-in-the-Loop (Autoregressive RL)

We investigated whether reinforcement learning can improve a language model's ability to fill web forms beyond what supervised learning achieves.

- **Method**: Two-phase pipeline. First, SFT on Qwen3-8B with QLoRA (992 demonstrations). Then online GRPO with live browser execution rewards. The reward is 40% submission success, 40% field accuracy, and 20% execution completeness.
- **Result**: GRPO achieves 9.1% higher average reward than SFT alone on held-out validation (p=0.007, Wilcoxon signed-rank test). Form submission accounts for the reported improvement.
- **Key finding**: SFT is a prerequisite -- without it, the base model generates unstructured text and earns zero reward across all attempts.
- **Paper**: [Browser-in-the-Loop: Reinforcement Fine-Tuning LLM Agents for Web Form Filling](https://www.researchgate.net/profile/Muhammad-Enrizky-Brillian)
- **Models**: [Qwen3-8B-FormFactory-SFT-LoRA](https://huggingface.co/billyenrizky/Qwen3-8B-FormFactory-SFT-LoRA), [Qwen3-8B-FormFactory-GRPO-LoRA](https://huggingface.co/billyenrizky/Qwen3-8B-FormFactory-GRPO-LoRA)

### 18.2. Study 2: Diffusion Language Models for Web Action Planning

We investigated whether diffusion language models -- which generate text by iteratively denoising an entire sequence in parallel -- can learn web action planning.

- **Models tested**: ReFusion 8B (masked diffusion with causal LM backbone) and FS-DFM 1.3B (pure discrete flow matching)
- **Result**: After SFT, diffusion models solve 60-69% of tasks vs. 100% for the AR baseline. Token-level RL is universally fragile (2/16 comparisons improve, both insignificant). Sequence-level RL succeeds: MDPO pushes ReFusion to 91.9% (+31.4pp) and ESPO pushes FS-DFM to 87.1% (+18.6pp).
- **Key finding**: The appropriate RL formulation is architecture-dependent. ELBO-based optimization (ESPO) produces concentrated distributions across architectures, while per-step trajectory methods produce multimodal distributions.
- **Paper**: [Concentrate or Collapse: When Reinforcement Learning Meets Diffusion Language Models for Web Planning](https://www.researchgate.net/profile/Muhammad-Enrizky-Brillian)
- **Models**: [10 trained models on HuggingFace](https://huggingface.co/billyenrizky) including ReFusion-8B-MDPO, FS-DFM-1.3B-ESPO-mu8, and more

### 18.3. Reproducing RL Experiments

All training code is in `infra/training/`. Training runs on a single NVIDIA A10G GPU (24GB VRAM) via Anyscale.

```bash
# Study 1: Autoregressive RL (Qwen3-8B)
# SFT phase -- QLoRA fine-tuning on 992 FormFactory demonstrations (2-4 hours)
python infra/training/finetuning/sft_trainer.py

# Online GRPO phase -- browser-in-the-loop reward (4-8 hours per epoch)
# Requires headless Chromium + FormFactory forms server
python infra/training/shared/formfactory_server.py &   # Start form server
python infra/training/finetuning/online_grpo_trainer.py

# Evaluate SFT and GRPO checkpoints on val/test splits
python infra/training/finetuning/eval_sft.py

# Study 2: Diffusion LM RL (ReFusion 8B, FS-DFM 1.3B)
# SFT phase
python infra/training/flow_matching/fsdfm_sft_trainer.py    # FS-DFM SFT
python infra/training/flow_matching/flow_sft_trainer.py      # ReFusion SFT

# Sequence-level RL (best results)
python infra/training/flow_matching/espo_fsdfm_trainer.py    # ESPO on FS-DFM
python infra/training/flow_matching/espo_refusion_trainer.py # ESPO on ReFusion
python infra/training/flow_matching/mdpo_fsdfm_trainer.py    # MDPO on FS-DFM
python infra/training/flow_matching/mdpo_refusion_trainer.py # MDPO on ReFusion

# Submit jobs to Anyscale cloud
python infra/training/anyscale/submit_job.py --config infra/training/anyscale/online_grpo_job.yaml

# Push trained checkpoints to HuggingFace
python infra/training/anyscale/push_checkpoints_to_hf.py

# Serve trained model locally via vLLM or Ollama
python infra/training/serving/serve_vllm.py
python infra/training/serving/export_gguf.py   # Export to GGUF for Ollama
```

Reward function (in `infra/training/shared/reward_functions.py`): composite score = 0.4 * task completion + 0.4 * field accuracy + 0.2 * execution completeness. Online reward (`online_reward.py`) starts headless Chromium, executes the model's action plan, and computes the score from live browser state.

## 19. Chrome extension agent workspace

OpenBrowser Agent Workspace 0.2.0 is a full-tab Chrome extension for supervised agent work. It is a client of a local loopback OpenBrowser broker in this build: the extension owns browser grants, tab and window control, page context, and the workspace, while the broker owns terminal PTYs, worktrees, harness adapters, model routing, durable run state, and secrets.

- Full-tab workspace, threads, projects, worktrees, search, command palette, searchable Settings sheet, Add Project source sheet, collapsed-sidebar environment popover, icon-based right inspector with Workers, Files view/create/edit/delete, diagram rendering, and keyboard navigation.
- Rust execution broker (`rust/crates/openbrowser-broker`), Rust Chrome Native Messaging host (`rust/crates/openbrowser-native-host`), and locally bundled Rust WebAssembly policy core (`assets/openbrowser_core.wasm`, MV3 `'wasm-unsafe-eval'` CSP, no remote code).
- Capability-driven harness, model, effort, and permission-mode pickers. Switching harness replaces the model catalog and resets the selected model, effort, and permission mode together.
- Broker-owned local Codex, Claude Code, OpenCode, and Cursor execution with streamed assistant output, tool activity, stop, and process-group receipts. Codex is fixture-run verified; the other adapters are marked experimental until authenticated end-to-end runs are verified.
- Sign-in through the agent's own command, or an API key or company account that OpenBrowser passes to the agent only when it starts one, with no token in a WebSocket URL.
- Explicit per-tab HTTP(S) browser scope, commands that wait for you in the chat that asked, worktree diff and cleanup, and one-click CLI/MCP skill installation. Local harness runs reject page and attachment provenance fields separately from the bounded mention context. A `@tab:<id>` mention is per-message read consent for every existing mentioned tab while agent browser access is on. HTTP and HTTPS tabs return a bounded snapshot of at most 300 title characters, the sanitized origin, and 4,000 visible text characters through a short-lived debugger grant that detaches in `finally`; non-web tabs return title and origin metadata only, and missing tabs or mentions while access is off send status only. Mention reads never change workspace tab scope, and screenshots or agent browser actions still require an explicit per-tab grant. URL paths, queries, fragments, and credentials are never attached. The broker redacts known secret patterns and never stores the snapshot in run records. Screenshots are transient local captures that are not persisted in broker records or sent to models.
- Local harness discovery for Codex, Claude Code, Antigravity, Cursor, and OpenCode, with an automatic list of the sessions that these agents keep on this computer. Opening a session reads its newest messages from the agent's own file.

See [extension/README.md](extension/README.md), the [extension privacy policy](extension/privacy.html), and the [permission justifications](extension/permission-justifications.md).

## 20. Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
6. After CI passes, add the `merge-queue` label. The queue tests the merge tree with the full non-integration suite and all static, frontend, and backend checks, then merges it. Direct merges to `main` are blocked.

## 21. License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 22. Contact

- **Email**: billy.suharno@gmail.com
- **GitHub**: [@billy-enrizky](https://github.com/billy-enrizky)
- **Repository**: [github.com/billy-enrizky/openbrowser-ai](https://github.com/billy-enrizky/openbrowser-ai)
- **Documentation**: [https://docs.openbrowser.me](https://docs.openbrowser.me)

---

**Made with love for the AI automation community**
