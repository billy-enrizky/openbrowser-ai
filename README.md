<p align="center">
  <img src="docs/logo/icon.svg" alt="OpenBrowser" width="120" height="120" />
</p>

<h1 align="center">OpenBrowser</h1>

<p align="center"><strong>AI browser automation, powered by code.</strong></p>

---

**Cloud dashboard for saved cookies and scheduled tasks is available in the hosted version. Join the waitlist for early access: https://openbrowser.me** :

https://github.com/user-attachments/assets/b17f97f3-f9f8-4707-8e39-abbbbe1a693b

**Automating Walmart Product Scraping:**

https://github.com/user-attachments/assets/c517c739-9199-47b0-bac7-c2c642a21094

**OpenBrowserAI Automatic Flight Booking:**

https://github.com/user-attachments/assets/632128f6-3d09-497f-9e7d-e29b9cb65e0f

**OpenBrowserAI Automatic Form Filling:**

https://github.com/user-attachments/assets/16f7ef1a-beb1-45e2-a733-9592536e0ef7


[![PyPI version](https://badge.fury.io/py/openbrowser-ai.svg)](https://pypi.org/project/openbrowser-ai/)
[![Downloads](https://img.shields.io/pypi/dm/openbrowser-ai?color=brightgreen&label=downloads)](https://pepy.tech/projects/openbrowser-ai)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/billy-enrizky/openbrowser-ai/actions/workflows/test.yml/badge.svg)](https://github.com/billy-enrizky/openbrowser-ai/actions)
[![Coverage](https://codecov.io/gh/billy-enrizky/openbrowser-ai/branch/main/graph/badge.svg)](https://codecov.io/gh/billy-enrizky/openbrowser-ai)

<!-- mcp-name: me.openbrowser/openbrowser-ai -->

**AI-powered browser automation using CodeAgent and CDP (Chrome DevTools Protocol)**

OpenBrowser is a framework for intelligent browser automation. It combines direct CDP communication with a CodeAgent architecture, where the LLM writes Python code executed in a persistent namespace, to navigate, interact with, and extract information from web pages autonomously.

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
- [19. Contributing](#19-contributing)
- [20. License](#20-license)
- [21. Contact](#21-contact)

<!-- toc:end -->

## 1. Documentation

**Full documentation**: [https://docs.openbrowser.me](https://docs.openbrowser.me)

## 2. Key Features

- **CodeAgent Architecture** - LLM writes Python code in a persistent Jupyter-like namespace for browser automation
- **Raw CDP Communication** - Direct Chrome DevTools Protocol for maximum control and speed
- **Native Web Search** - The package-native DDGS client in Python, the CLI, CodeAgent, and MCP. Search snippets are discovery previews.
- **Vision Support** - Screenshot analysis for visual understanding of pages
- **15 LLM Providers** - OpenAI, Anthropic, Google, Groq, AWS Bedrock, Azure, Ollama, DeepSeek, Cerebras, OpenRouter, OCI, and more
- **MCP Server** - Model Context Protocol for Claude Desktop, Claude Code, Codex, OpenCode, and other AI assistants.
  Modern clients use explicit contexts and isolated profiles. The server includes read-only status and reset tools.
- **CLI Daemon** - Persistent browser daemon with `-c` flag for direct code execution from Bash, explicit startup ownership, health and recovery status, saved login state, and 10-minute auto-shutdown
- **CLI frontends** - OpenBrowser 0.1.63 platform wheels send eligible warm `-c` calls through a native client. The native frontend also handles `daemon stop`, `daemon force-stop`, `daemon reset`, and `-c CODE --reset-before`. The Python backend owns startup and the remaining CLI commands. See the [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli). `scrape --no-browser` uses OpenBrowser no-browser mode: a light console entry that starts no Chrome, Blink, or V8 process and does not import the browser or configuration stack
- **Batch scraping** - `scrape_pages` and the CLI batch scrape multiple URLs with bounded concurrency. An explicit `--no-browser` or `--engine http` batch starts no browser
- **Explicit Lifecycle State** - Browser, CDP, navigation, focus, storage, downloads, agent runs, and CodeAgent runs report typed phases that replace log inspection
- **Workflow Recording** - Record, replay, and export browser sessions to Jupyter notebooks or API crawler code
- **Video Recording** - Record browser sessions as video files with ffmpeg
- **Cloud Platform** - Full-stack web UI with real-time VNC streaming, saved logins (KMS-encrypted), scheduled workflows (EventBridge + SQS), and email notifications (SES)
- **Plugin System** - Claude Code plugin and skills.sh pack with 8 guided skills (setup, deep research, web scraping, form filling, e2e testing, page analysis, accessibility audit, file download)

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

OpenBrowser `0.1.63` provides the canonical `web-search` command. The examples below run the published package with `uvx`.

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

`scrape` accepts multiple URLs or a file with one URL per line. Use `--output-format json` or `--output-format jsonl` to select batch output. A `.jsonl` output path selects JSONL by default. Each result records its URL, success state, engine, content or error, duration, and timing. One failed URL does not stop the batch.

`--no-browser` is OpenBrowser no-browser mode. It starts no Chrome, Blink, or V8 process and stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable on this path. The asset flags `--no-css`, `--no-images`, `--no-fonts`, `--no-media`, and `--render-mode` control the browser fallback and leave the no-browser HTTP path unchanged. Use the default `auto` engine or `--engine browser` when a page needs JavaScript.

In CodeAgent and MCP execution, call `await scrape_pages(urls, concurrency=4)`. HTTP requests run concurrently up to the limit. Browser fallbacks run sequentially, and each URL returns its own result.

`openbrowser-ai web-search` prints a compact table by default. Use `--json` for a JSON array or `--urls-only` to write one URL per line. Search snippets are discovery previews. Scrape and read each source page before you cite it. The package caps `max_results` at 20.

The Python API exports synchronous `web_search` and asynchronous `aweb_search` from `openbrowser.web_search`. The `openbrowser-ai web-search` command calls this client directly in process. Both functions return typed `WebSearchResult` values with `title`, `url`, and `snippet` fields. Provider failures raise `WebSearchError`. The error recommends browser web search as a fallback. The legacy `openbrowser.search` module and its `search` and `asearch` names remain as compatibility aliases.

```python
from openbrowser.web_search import web_search

results = web_search("OpenBrowser MCP", max_results=5)
```

Inside an async function, import and await `aweb_search`:

```python
from openbrowser.web_search import aweb_search

results = await aweb_search("OpenBrowser MCP", max_results=5)
```

The render modes are `full`, `lightweight`, and `no-render`. Full mode uses normal browser rendering. Lightweight mode blocks images, web fonts, and media. No-render mode disables screenshots and visual-only actions. For one-shot prompt runs, pass `--render-mode` or use `--no-render` as a shortcut for `--render-mode no-render`. The `scrape` command accepts `--render-mode`. `--lightweight` selects lightweight rendering.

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
pip install openbrowser-ai             # CLI, MCP, Agent, and CodeAgent (base package)
pip install openbrowser-ai[all]        # Optional providers plus the interactive CLI
pip install openbrowser-ai[anthropic]  # Anthropic Claude
pip install openbrowser-ai[groq]       # Groq
pip install openbrowser-ai[ollama]     # Ollama (local models)
pip install openbrowser-ai[aws]        # AWS Bedrock
pip install openbrowser-ai[azure]      # Azure OpenAI
pip install openbrowser-ai[video]      # Video recording support
```

> **No separate browser install needed.** OpenBrowser auto-detects any installed Chromium-based browser (Chrome, Edge, Brave, Chromium) and uses it directly. If none is found and `uvx` is available, Chromium is installed automatically on first run. To pre-install manually (requires `uvx`): `openbrowser-ai install`

## 4. Quick Start

The CodeAgent examples below use hosted providers and need the matching provider key. Local models need no hosted provider key. BrowserSession examples and `openbrowser-ai -c` need no separate OpenAI, OpenBrowser, or MCP API key.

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

A missing file is created once with defaults. A legacy, invalid, or unreadable file is never rewritten automatically. Browser startup is blocked with a stable `config_*` error code and a repair hint. If you can fix the file in place, do that and restart any running daemon or MCP server. If you want a fresh default, move the file to a unique backup name first. Moving it aside creates a new default on the next start and does not migrate the old settings. Keep the backup because it may contain proxy credentials or API keys.

```bash
uvx openbrowser-ai config status
# Move the exact "path" value reported by the command. Do not assume the default path.
mv <path-from-status> <path-from-status>.invalid.$(date +%Y%m%d%H%M%S)
uvx openbrowser-ai config status
```

`daemon status` and MCP `get_status` include an additive `config` block with the startup snapshot, current snapshot, and `restart_required`. A long-lived daemon or MCP process does not hot reload config.

When a profile is present, both status surfaces include `profile.resolution`. Daemon status resolves the profile before the first browser start. MCP `get_status` includes it after the context has resolved its profile. Each entry has a `source` key plus a `value`, or a `mode` and optional `count`. The source is `default`, `config`, `environment`, `managed`, or `cli`. Paths, booleans, channel, executable, download path, action delay, scale factor, and security mode report a value. Storage state, proxy, and launch arguments report only a mode and source, with an argument count for `args`, so cookies, proxy credentials, and argument values stay out of status.

When a browser session exists, status includes `browser.cdp` with the root connection phase, client presence, last probe time and latency, a closed error code, and any pending cleanup. `cdp.healthy` is the last accepted connect or probe observation while the lifecycle preserves an active health claim. An inactive snapshot can report `null` and keeps the history fields. Use `cdp.last_probe_at` to tell whether a probe has run and how recent it is. `cdp.phase` is one of `disconnected`, `resolving`, `connecting`, `connected`, `degraded`, or `failed`. `cdp.last_error_code` is `null` or one of `not_connected`, `timeout`, `connection_closed`, `session_not_found`, `probe_failed`, `connect_failed`, or `cancelled`. `session_not_found` can come from target attachment during connect setup as well as the root probe. `cdp_connected` is a legacy pointer-presence alias. Read `cdp.healthy` for the health result. Root CDP health covers the root connection. A target session, tab, or page can still fail. Daemon status reports the last observation without probing. MCP probes an existing session before execution when time remains, while `get_status` itself stays read-only and does not probe or start a browser.

The same status surfaces add `browser.health` when a session exists. `health.phase` is `unknown`, `healthy`, `degraded`, `crashed`, `stopped`, or `failed`. The block records page-target crash history, the latest focus-recovery outcome, and a status-time local process check. `health.healthy=true` means setup or focus recovery was observed. A page read shows the current page state. Hydration and target readiness can differ. `process_present` is `null` when the published CDP root is not bound to the recorded local owner, or when process identity is inconclusive. That includes remote browsers, stopped sessions, and ambiguous PID reuse. `health` never performs a page probe or starts a browser. A status response without `health` means no browser session exists.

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
| `setup` | Install the CLI and browser, configure MCP and profiles, and verify a real session |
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

The pack includes `setup`, `deep-research`, `web-scraping`, `form-filling`, `e2e-testing`, `page-analysis`, `accessibility-audit`, and `file-download`. These commands install skill definitions. They do not run the setup workflow. After installation, invoke the `setup` skill to install the CLI and Chromium, configure MCP and profiles, and verify a real browser session. Skills are installed to the current project by default. Add `-g` for all projects.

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

OpenBrowser includes an MCP (Model Context Protocol) server that exposes browser automation as tools for AI assistants like Claude. Listed on the [MCP Registry](https://registry.modelcontextprotocol.io/?q=openbrowser) as `me.openbrowser/openbrowser-ai`. The default stdio transport is a lean JSON-RPC loop that answers discovery and the tool catalog before it imports the MCP SDK. It negotiates protocol version `2026-07-28` with modern clients. Set `OPENBROWSER_MCP_TRANSPORT=sdk` to use the MCP SDK 2.3 escape hatch. Invalid values exit with code 2. No separate OpenAI, OpenBrowser, or MCP API key is required. The MCP client provides the intelligence.

By default, each modern MCP context uses an isolated managed profile under `~/.config/openbrowser/profiles/mcp-<owner-id>`. The legacy no-handle owner uses `mcp-<server-instance-id>`. The owner ID is internal. Read the resolved path from `get_status.profile.user_data_dir`. The `context_id` handle is separate. The profile's `storage_state.json` is seeded once from `~/.config/openbrowser/profiles/default/storage_state.json`, so existing logins are available without allowing concurrent contexts to kill or corrupt one another's browser. Profiles are retained on disk after `close_context`. A new MCP server process cannot resume a context handle, and it creates a new isolated profile unless you configure an explicit shared profile. Configure `OPENBROWSER_USER_DATA_DIR` for a profile that survives restarts. `OPENBROWSER_STORAGE_STATE` is a one-time seed for managed profiles. Later changes are saved to the active profile copy. OpenBrowser also auto-cleans disposable Chromium caches in managed profiles, which keeps disk usage down without deleting cookies or login state. If you explicitly configure the same `OPENBROWSER_USER_DATA_DIR` for multiple contexts or servers, the profile lease rejects the second owner with a clear error.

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

The MCP server exposes seven tools to modern `2026-07-28` clients and four tools to the legacy handshakes `2024-11-05`, `2025-03-26`, `2025-06-18`, and `2025-11-25`. Both catalogs include the stateless `web_search` tool. The modern catalog adds stateless `scrape_web`, which fetches one HTTP(S) page in OpenBrowser no-browser mode: it starts no Chrome, Blink, or V8 process and stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable on this path.

- `create_context` creates an isolated context and returns a server-minted `context_id`. It does not start a browser until the first `execute_code` call.
- `execute_code` runs Python code in the namespace for one context. Modern calls require `context_id`.
- `get_status` returns server, context, browser, profile, tab, tools, downloads, storage-state, namespace-transfer, and config state as JSON. It includes `tools` availability and `downloads` (`count`, `pending`, `recent`, `pdf_detection`). It reads state and returns it without starting a browser.
- `reset_browser` closes a stuck browser and preserves scalar and scalar-only container variables unless `clear_variables` is true. Inspect `namespace_transfer.dropped` for names that could not be carried. Cookies and localStorage survive because the profile is reused.
- `close_context` closes one context and releases its browser and profile. The handle cannot be used after a successful close.
- `web_search` searches the web with the package-native DDGS client and returns a JSON array. It needs no `context_id` and does not start a browser. Treat snippets as previews. Scrape and read source pages before citing them.
- `scrape_web` fetches one static HTTP(S) page without a browser or `context_id`. This is OpenBrowser no-browser mode: it starts no Chrome, Blink, or V8 process and stays on the HTTP path. JavaScript, screenshots, and browser cookies are unavailable on this path. Use `execute_code` for JavaScript pages.

A context is process-local. It lives until `close_context` or server exit. A new MCP server process cannot resume it.

The browser session closes after 10 minutes without an `execute_code` call. `get_status` does not refresh that timer. The context handle and scalar variables remain available. The next `execute_code` call starts a fresh browser.

A successful `close_context` invalidates the handle. If cleanup fails, the result is `close_failed` with a retryable flag. Retry `close_context` to finish cleanup. The handle cannot run `execute_code`, `get_status`, or `reset_browser` after a failed close. New calls while closing fail with `context_closing`. Calls after failed close fail with `context_close_failed`.

Clients that negotiate `2024-11-05`, `2025-03-26`, `2025-06-18`, or `2025-11-25` see four tools: `execute_code`, `get_status`, `reset_browser`, and `web_search`. The catalog includes stateless `web_search` and uses a legacy no-handle context. OpenBrowser rejects other protocol versions with MCP error `-32602`.

A modern stateful request without `context_id` fails before it affects a browser. `create_context` does not need a handle. The default limit is 16 open contexts, including the legacy context. Set `OPENBROWSER_MCP_MAX_CONTEXTS` to change the limit.

If a browser connection fails, call `get_status` before retrying. Do not replay a page-changing action blindly because the first attempt may have partially run.

Read `browser.health` after a crash or connection failure. `phase=crashed` means the local process bound to the current root is missing or no longer matches its recorded identity. `phase=degraded` records a page-target crash and reports recovery as `not_attempted`, `pending`, `succeeded`, or `failed`. Wait while recovery is pending. After a failed recovery, inspect `focus.last_error` and reset only when no usable target exists. Use `focus` and `tabs` for target-specific state. A missing `health` block means no context has a browser session.

**Available functions** (use `await` unless noted):

| Category | Functions |
|----------|-----------|
| **Navigation** | `navigate(url, new_tab)`, `go_back()`, `wait(seconds)` |
| **Interaction** | `find_element(role, name, element_id, tag, *, timeout)`, `click_element(...)`, `fill_element(text, ...)`, `click(index)`, `input_text(index, text, clear)`, `scroll(down, pages, index)`, `send_keys(keys)`, `upload_file(index, path)` |
| **Coordinate interaction** | `click_xy(x, y, button, click_count)`, `hover_xy(x, y)`, `scroll_xy(x, y, delta_x, delta_y)` for no-index canvas, PDF, embedded, and native-rendered targets |
| **Dropdowns** | `select_dropdown(index, text)`, `dropdown_options(index)` |
| **Tabs** | `get_tabs()`: list tabs without a DOM scan; `switch(tab_id)`, `close(tab_id)`: accepts the four-character suffix or the full CDP target ID |
| **JavaScript** | `evaluate(code)`: run JS in page context, returns Python objects |
| **Downloads** | `download_file(url, filename)`: download a file using browser cookies; `wait_for_download(timeout, url, lookback, download_ref)`: wait for a terminal phase; `download_outcomes()`, `download_failures()`, `list_downloads()`: synchronous history and directory views |
| **State** | `browser.get_browser_state_summary()`: get page metadata and interactive elements; helpers use a screenshotless read |
| **CSS** | `get_selector_from_index(index)`: get CSS selector for an element |
| **Completion** | `done(text, success, files_to_display)`: signal task completion |

Prefer indexed actions whenever an element index exists. Coordinate actions use CSS viewport pixels. If a screenshot uses a `devicePixelRatio` other than 1, divide its coordinates by `window.devicePixelRatio` before calling an `*_xy` function.

**Bundled libraries**: `json`, `csv`, `re`, `datetime`, `asyncio`, `Path`, `requests`, `numpy`, `pandas`. **Only if installed**: `matplotlib`, `BeautifulSoup`, `pypdf` (`openbrowser-ai[pdf]`), `tabulate`.

### 12.3. Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `OPENBROWSER_MCP_TRANSPORT` | Stdio implementation: `lean` or `sdk`. Invalid values exit with code 2 | `lean` |
| `OPENBROWSER_HEADLESS` | Run browser without GUI | `true` |
| `OPENBROWSER_ALLOWED_DOMAINS` | Comma-separated domain whitelist | (none) |
| `OPENBROWSER_USER_DATA_DIR` | Optional explicit Chrome profile directory. Omit it for one managed profile per context; concurrent owners are rejected | (auto: `~/.config/openbrowser/profiles/mcp-<owner-id>`) |
| `OPENBROWSER_STORAGE_STATE` | Optional JSON file used as a one-time seed for cookies plus localStorage in managed MCP profiles | (auto: per-context copy, seeded from `profiles/default`) |
| `OPENBROWSER_COMPACT_DESCRIPTION` | Minimal tool description (~500 tokens) | `false` |
| `OPENBROWSER_MAX_OUTPUT` | Max output characters per execution | `10000` |
| `OPENBROWSER_MCP_START_TIMEOUT` | Browser startup bound in seconds | `30` |
| `OPENBROWSER_MCP_EXEC_TIMEOUT` | Seconds before a tool call returns a timeout result | `110` |
| `OPENBROWSER_MCP_MAX_CONTEXTS` | Maximum open contexts total, including the legacy no-handle context | `16` |
| `OPENBROWSER_MCP_WORKSPACE_DIR` | Base directory for per-context workspaces | `~/Downloads/openbrowser-mcp/workspace` |
| `OPENBROWSER_SHUTDOWN_TIMEOUT` | Browser and context cleanup bound in seconds | `20` |
| `ANONYMIZED_TELEMETRY` | Set to `false` to disable anonymized usage telemetry | `true` |

## 13. Benchmark: Native Local Lanes

Section 13.1 reports the current native local baseline. The current interactive lanes use `0.1.62`. The current scraping latency and resource lanes use `0.1.63.dev19+g4d75f8d45.d20261204` from the rebuilt native wheel, built from the same source that release `0.1.63` ships; the retained Firecrawl sequential, Lightpanda reference, and no-browser memory lanes remain on `0.1.61`.

### 13.1. Native Local Benchmarks

Last updated: December 3, 2026.

Current interactive lanes use OpenBrowser `0.1.62`, agent-browser CLI `0.45.0`, browser-use CLI `1.0.9`, Chrome DevTools MCP `1.15.0`, Playwright CLI `0.1.25`, Playwright MCP `0.0.86`, and Chrome for Testing `159.0.8154.6` (revision 1255). The current scraping lanes use OpenBrowser `0.1.63.dev19+g4d75f8d45.d20261204`, the measured native wheel built from the same source that release `0.1.63` ships, Firecrawl Local `0.1.1`, Lightpanda `1.0.6`, Playwright CLI `0.1.25`, and Playwright MCP `0.0.86`. The OpenBrowser resource rows run simple JavaScript pages in an embedded QuickJS `0.15.0` DOM and use the pinned Playwright headless shell `159.0.8154.6` (revision 1255) as the fallback for unsupported pages. The retained Firecrawl sequential lane used OpenBrowser `0.1.61` and Firecrawl Local `0.1.1`. The retained Lightpanda lane used OpenBrowser `0.1.61` and Lightpanda `1.0.5`.

In every benchmark table, interface columns are ordered by median result across tasks with the best on the left. The green cell identifies the lower p50 or median in that row; the p95 or maximum inside the same cell is not a best-value marker. Charts order their bars and legends from best to worst by median result.

Local deterministic fixtures, no LLM, and interleaved samples with exact oracles. The full method, raw JSONL, and host-load caveats are in [benchmarks/scraping/README.md](benchmarks/scraping/README.md) and [benchmarks/interactive/README.md](benchmarks/interactive/README.md). Build and host are recorded where the artifact provides them; the retained batch lane states its missing build. The figures below use the latest tracked N=5 interactive and scraping lanes.

These interactive figures describe the configured native workflows. The harness was configured with pinned Chrome for Testing `159.0.8154.6`, revision 1255. Per-row identity is recorded where the adapter exposes it: the OpenBrowser receipts record the browser executable hash, and Playwright rows record the Chrome for Testing version string. The agent-browser, browser-use, and Chrome DevTools rows leave a browser version blank or report their package version, so those cross-browser comparisons are approximate. All four interactive lanes were recorded sequentially in one frozen cohort on OpenBrowser `0.1.62`. Release `0.1.63` adds the native scraping worker reported in the scraping lanes; the interactive rows were not rerun for that release. Read the reference lanes with their method scopes.

Native fast-path surface: the measured interactive OpenBrowser CLI and MCP rows use the native fast path enabled by the harness launch spec. The scraping latency rows use the Python `scrape_page` paths. The scraping resource rows use the native scrape worker, which keeps static HTTP work in-process, runs simple JavaScript pages in an embedded QuickJS DOM, and launches one single-process headless shell only when that lane cannot execute the page. The interactive native MCP path implements the four measured MCP tools (`create_context`, `execute_code`, `reset_browser`, `close_context`) with one context, does not persist `-c` variables across calls, and does not honor `reset_browser` `clear_variables`. The full Python server (seven tools, up to sixteen contexts, variable persistence) remains outside the measured fast path. Without that spec, both entrypoints run the full Python surface, so ordinary user invocations keep the seven-tool, sixteen-context, variable-persisting behavior. The native fast path serves as an opt-in benchmark surface; the default product surface uses the full Python path.

Each scraping table lists the interfaces measured in that cohort, orders the columns by the best median result, and marks the best value in each task row in green bold.

Scraping latency, N=5. Cells show **p50 / p95 milliseconds**, **Lower is better** ↓. Seven arms, five tasks, five scored samples after one warmup, interleaved, exact oracles. All 175 measured samples passed.

| Task | OpenBrowser no-render | OpenBrowser full | OpenBrowser lightweight | Firecrawl Local | Playwright MCP | Playwright CLI | Lightpanda |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_article` | 1.204 / 1.985 | 1.173 / 2.286 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.121 / 1.315</strong> | 1.892 / 4.179 | 11.329 / 14.502 | 224.356 / 237.660 | 214.883 / 307.774 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">4.133 / 6.532</strong> | 4.535 / 4.570 | 4.626 / 5.887 | 6.110 / 12.856 | 228.488 / 229.740 | 423.791 / 432.500 | 1255.607 / 1267.366 |
| `table` | 1.694 / 2.345 | 1.704 / 1.976 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.664 / 1.857</strong> | 4.088 / 6.136 | 20.030 / 20.391 | 218.031 / 247.027 | 212.630 / 249.714 |
| `js_list` | 14.128 / 20.052 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">12.132 / 16.396</strong> | 13.775 / 22.910 | 547.667 / 552.308 | 24.841 / 27.469 | 225.541 / 249.550 | 246.298 / 292.677 |
| `asset_heavy` | 15.314 / 28.174 | 21.845 / 23.730 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">14.745 / 23.332</strong> | 563.832 / 569.042 | 32.076 / 55.601 | 248.748 / 314.911 | 229.601 / 288.929 |

All 60 p50 cells and 60 p95 cells are wins. OpenBrowser wins 298 of 300 paired samples. The two losses are full on `static_article` sample 1 (`2.286 ms` against Firecrawl Local `1.716 ms`) and lightweight on `js_list` sample 4 (`22.910 ms` against Playwright MCP `22.456 ms`). Against Firecrawl Local, full wins 24 of 25 pairs while lightweight and no-render each win 25 of 25. Every mode wins 25 of 25 pairs against Lightpanda and Playwright CLI. Against Playwright MCP, full and no-render win 25 of 25 pairs and lightweight wins 24 of 25. OpenBrowser uses HTTP for three tasks and a browser for two in each render mode, so read those pairs within the per-fetch startup and engine difference. The separate resource lane reports **180 of 180 published cells, 0 losses, and 0 unknowns** across RSS median, RSS maximum, and CPU median. The three OpenBrowser resource columns execute the same HTTP/QuickJS path on these five fixtures; collapsing those labels gives **60 of 60 unique-path cells**. The same-boundary Lightpanda child audit also wins **180 of 180** cells. CPU is a sampled lower bound. The published method compares OpenBrowser service-tree CPU with the Lightpanda live-tree fallback; the strict audit measures the Lightpanda child tree directly. See [the comparison page](https://docs.openbrowser.me/comparison).

Scraping evidence: [latency summary](benchmarks/scraping/results/results-scraping-latency-seven-arm-native-n5.json), [latency JSONL](benchmarks/scraping/results/results-scraping-latency-seven-arm-native-n5.jsonl), [latency provenance](benchmarks/scraping/results/results-scraping-latency-seven-arm-native-n5.provenance.json), [resource summary](benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.json), [resource JSONL](benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.jsonl), [all-arms scoreboard](benchmarks/scraping/results/results-scraping-resources-all-arms-native-scoreboard.json), [strict child scoreboard](benchmarks/scraping/results/results-scraping-resources-all-arms-strict-scoreboard.json), and [resource provenance](benchmarks/scraping/results/results-scraping-resources-seven-arm-native-n5.provenance.json). These rows use the verified `0.1.63.dev19+g4d75f8d45.d20261204` wheel built from source commit `4d75f8d45`, the same source that release `0.1.63` ships; the wheel and native entry digests are in the provenance sidecars.

Older sequential scraping reference cohort, N=10, Firecrawl Local `0.1.1`, outside the current seven-interface cohort (p50 ms, **Lower is better** ↓):

| Task | OpenBrowser full | OpenBrowser lightweight | Firecrawl Local |
| --- | ---: | ---: | ---: |
| `static_article` | 0.8 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">0.7</strong> | 1.2 |
| `pagination` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">2.8</strong> | 2.9 | 4.4 |
| `table` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">1.0</strong> | 1.1 | 2.9 |
| `js_list` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">13.1</strong> | 15.1 | 556.4 |
| `asset_heavy` | 56.8 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">17.1</strong> | 570.7 |

OpenBrowser lightweight won 50 of 50 paired samples. The full arm won 49 of 50, with one static sample 0.13 ms slower. The retained batch reference measured 2.834 ms against Firecrawl Local batch at 13.448 ms, about 4.7x at p50 in 10 of 10 pairs, with no browser started. The artifact does not record its OpenBrowser build or host load. The earlier Lightpanda `1.0.5` no-render reference cohort (N=10) is tabulated in [benchmarks/scraping/README.md](benchmarks/scraping/README.md).

The `scrape` browser fallback uses the Playwright headless shell by default. `OPENBROWSER_USE_HEADLESS_SHELL=0` restores full Chrome.

No-browser MCP memory reference. This single-product reference has no second-interface comparator and used OpenBrowser `0.1.61`. Peak process-tree RSS (MiB) ↓ **Lower is better**. Each observation starts a fresh MCP server.

| Mode | Peak process-tree RSS | Browser processes observed | Correct results |
| --- | ---: | ---: | ---: |
| One `scrape_web` call | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">46.188 MiB median (45.859 to 51.641, N=5)</strong> | 0 | 5 of 5 |
| 25 concurrent `scrape_web` calls | 63.188 MiB median (60.781 to 65.250, N=5) | 0 | 25 of 25 in 5 of 5 runs |

[Raw memory data](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-mcp-scrape-web-resource-n5.json) and [build provenance](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/scraping/results/results-mcp-scrape-web-resource-n5.provenance.json). These values describe one local static fixture and the observed MCP process tree.

Warm interactive, six collected samples per cell with sample 0 discarded and five scored, rotated arm order, seven interfaces. Table columns are ordered by the best median result. Latency (ms) ↓ **Lower is better**. Each cell is median / p95.

Warm-session readiness uses the native session workflow with OpenBrowser `0.1.62`. Each arm starts once and every task gets a fresh fixture page. All 140 scored observations passed the adapter, exact oracle, and keychain checks. The warm resource lane adds cleanup and provenance checks; the warm latency lane reports task time.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | agent-browser CLI | Playwright CLI | browser-use CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">60.356 / 64.742</strong> | 98.370 / 103.082 | 369.738 / 377.308 | 490.627 / 515.939 | 571.605 / 588.652 | 554.041 / 563.336 | 3522.062 / 3536.722 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">195.689 / 200.518</strong> | 238.221 / 245.275 | 312.544 / 323.380 | 1208.406 / 1229.963 | 519.051 / 523.551 | 840.395 / 1258.113 | 2807.536 / 2810.547 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">329.295 / 338.842</strong> | 361.397 / 375.815 | 393.899 / 402.658 | 438.666 / 448.147 | 618.208 / 627.110 | 675.341 / 688.213 | 792.112 / 808.083 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">55.590 / 71.063</strong> | 106.796 / 121.761 | 147.657 / 148.143 | 390.401 / 403.213 | 336.508 / 337.108 | 184.919 / 194.774 | 1505.757 / 1527.929 |

OpenBrowser MCP has the lowest warm p50 and p95 on all four tasks among all seven interfaces. OpenBrowser CLI is second by p50. Across all five other interfaces, both OpenBrowser surfaces win 40 of 40 median groups and 40 of 40 p95 groups, with each surface winning 100 of 100 pairs. The two OpenBrowser interfaces split their head-to-head warm pairs 20 to 0 in favor of MCP. Full methodology and charts are on [the comparison page](https://docs.openbrowser.me/comparison).

[Raw data](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-warm-seven-arm-n5.jsonl) and [collected-sample summary, includes sample 0](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-warm-seven-arm-n5.summary.json). The five scored samples are in the [scoreboard](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-seven-arm-n5.scoreboard.md).

Cold interactive, six collected samples per cell with sample 0 discarded and five scored, rotated arm order, seven interfaces. Table columns are ordered by the best median result. Latency (ms) ↓ **Lower is better**. Each cell is median / p95. The timer measures time to result, and final adapter cleanup runs once outside the timed interval for every arm.

| Task | OpenBrowser MCP | OpenBrowser CLI | Playwright MCP | browser-use CLI | agent-browser CLI | Playwright CLI | Chrome DevTools MCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wizard` | 470.221 / 481.341 | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">430.933 / 471.262</strong> | 906.020 / 913.547 | 1070.037 / 1079.602 | 1492.485 / 1551.871 | 1631.969 / 1689.844 | 4196.024 / 4217.713 |
| `modal` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">608.584 / 618.832</strong> | 610.620 / 631.154 | 849.592 / 872.881 | 1522.506 / 1665.103 | 2164.942 / 2287.374 | 1554.636 / 1592.004 | 3429.168 / 3451.009 |
| `download` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">723.681 / 759.413</strong> | 767.754 / 771.737 | 939.413 / 971.133 | 1123.127 / 1144.614 | 1368.528 / 1681.888 | 1628.137 / 1633.702 | 1424.057 / 1443.706 |
| `tabs` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">474.988 / 481.010</strong> | 479.386 / 491.082 | 665.436 / 686.255 | 745.973 / 759.570 | 1326.001 / 1451.626 | 1349.055 / 1444.088 | 2140.018 / 2148.233 |
| `auth` | <strong class="bench-best" style="background-color:#dcfce7;color:#14532d;font-weight:700;display:block;padding:0.4rem 0.6rem;margin:-0.4rem -0.6rem;border-radius:4px">823.918 / 836.386</strong> | 849.647 / 853.626 | 1009.648 / 1030.064 | 2418.271 / 2454.228 | 2307.186 / 2499.032 | 2811.297 / 2911.711 | 3475.894 / 3556.613 |

Across all five other interfaces, both OpenBrowser surfaces win 50 of 50 cold median groups, 50 of 50 cold p95 groups, and 250 of 250 cold sample pairs (125 of 125 for each surface). OpenBrowser MCP holds the lowest cold p50 and p95 on four tasks; OpenBrowser CLI holds them on `wizard` at `430.933 / 471.262 ms` against MCP `470.221 / 481.341 ms`. The head-to-head pairs split 15 to 10 in favor of MCP. Both surfaces stay below every other interface on all cold p50 and p95 groups.

[Raw data](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cold-seven-arm-n5.jsonl) and [collected-sample summary, includes sample 0](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cold-seven-arm-n5.summary.json). The five scored samples are in the [scoreboard](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-seven-arm-n5.scoreboard.md).

Interactive resource lane, five scored samples per cell: cold 175 scored observations and warm 140 across seven interfaces, from six collected samples per cell with sample 0 discarded. Both OpenBrowser surfaces win every interactive cold and warm resource cell. Cold: 50 of 50 median and 50 of 50 maximum groups and 250 of 250 pairs for native child footprint, native child-tree RSS, and sampled child CPU. Warm: 40 of 40 median and 40 of 40 maximum groups and 200 of 200 pairs for native child footprint, warm process-tree RSS, and observed task CPU. Per metric, cold and warm combined: 90 of 90 medians, 90 of 90 maxima, and 450 of 450 pairs, 1,350 pairs across the three metrics. Cold RSS and CPU exclude the worker; warm RSS and CPU are full process-tree measurements. Every scored resource row passed its oracle, keychain, resource gate, and cleanup; no row needed a lower-bound exception, and CPU remains a sampled lower bound. See [the charted comparison](https://docs.openbrowser.me/comparison).

### 13.2. What the measured paths do

The measured paths use four areas of work. These are candidate explanations, and the page assigns no causal share to one mechanism without an ablation. Every interactive claim refers to the measured native fast-path arms; the default full Python surface is outside these lanes.

1. **Request grouping and lean runtime.** The interactive MCP and CLI arms group several browser actions into one Python request for most tasks. The `auth` task uses a login program and an account program around the browser restart. The measured native fast path launches Chrome over a CDP pipe. The Python daemon surface on local Chromium sessions uses a stdlib loopback CDP WebSocket client that avoids importing generated protocol stubs and third-party WebSocket stacks, while watchdog, event-schema, `.env`, and optional namespace imports stay lazy until first use. The native CLI frontend sends warm `-c` requests directly over the local socket. Daemon stop occurs outside the task timer.
2. **Lean MCP entry.** The measured native fast-path MCP rows accept `server/discover` and the four stateful tools without loading the full Python tool registry. The generated-catalog `tools/list` path and stateless tools remain outside these rows. Stateful task startup still includes browser and application work.
3. **Strict HTTP.** Explicit `--no-browser` and `engine="http"` fetch and parse static pages in a Python process. CLI and namespace batches reuse one pooled HTTP client with bounded concurrency. The stateless MCP `scrape_web` call creates a one-shot client per call.
4. **Targeted browser work.** Task scripts use selector and CDP helpers for known targets, which avoids a full DOM scan for those operations. Navigation and download paths eliminate duplicate lifecycle events and wake download waits directly on completion events. Lightweight and no-render policies block selected asset types. The browser still loads Chromium, Blink, and V8.

Out-of-lane profiling on the benchmark macOS host records one sample per command: `openbrowser-ai --version` at 23,953,408 peak RSS bytes (22.84 MiB) and 0.03 s user CPU; `web-search --json` at 52,641,792 bytes (50.20 MiB), 0.18 s user CPU, and 3.70 s wall; and `scrape --no-browser` at 55,787,520 bytes (53.20 MiB), 0.11 s user CPU, and 0.22 s wall, with no browser process. The raw commands and measurements are in [results-cli-profile-20261203.json](https://github.com/billy-enrizky/openbrowser-ai/blob/77824e267a4efed431346f5addb56fd415eafc1f/benchmarks/interactive/results/results-cli-profile-20261203.json). The retained single-product `scrape_web` memory lane used OpenBrowser `0.1.61`; it was not rerun on the current build. The deep-research workflow starts no Chrome on its no-browser path; the first browser fallback starts the dedicated daemon and Chrome lazily. The same artifact records a descriptive fallback sample: 526.438 MiB for the warm dedicated daemon and Chrome, and 805.750 MiB with four additional tabs held open, one sample per state. These profile observations are separate from the timed benchmark lanes in this document.

The tables above show the effect. The warm lane reaches 60.356 ms p50 on `wizard` with one long-lived MCP context. In the cold lane OpenBrowser MCP has the lowest p50 on four tasks and OpenBrowser CLI on `wizard`; the two surfaces are first and second on every task, and both have the lowest memory footprint, RSS, and sampled CPU time on every cold and warm task across all seven interfaces. The Firecrawl Local batch is 2.834 ms against 13.448 ms, about 4.7x at p50 in an N=10 smoke-scale lane. OpenBrowser lightweight won 50 of 50 sequential scraping pairs against Firecrawl Local.

These lanes do not ablate session reuse, request granularity, or batching, so they do not attribute the result to one mechanism. The Firecrawl Local batch uses a 10 ms job-poll workflow and returns markdown pages; OpenBrowser returns selected row dictionaries. A matched single-call Firecrawl Local memory lane remains open, as do model-driven Agent and CodeAgent lanes, a matched request-granularity lane, and matched Lightpanda cold and warm lanes.

## 14. CLI Usage

OpenBrowser 0.1.63 compatible wheels provide a native frontend for the exact form `openbrowser-ai -c CODE` against a warm daemon. Source and editable installs use Python. Use `openbrowser-ai-py` to select the Python client explicitly. The [CLI frontend reference](https://docs.openbrowser.me/customize/integrations/native-cli) covers platform tags, the JSON response limit, and recovery after a send or response failure.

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

Use `--render-mode full`, `--render-mode lightweight`, or `--render-mode no-render` to choose a rendering policy for a one-shot run, or `--no-render` as a shortcut for the last one. No-render mode disables screenshots and visual-only actions. For asset control without changing the mode, use `--text-only` to block external CSS, images, fonts, media, and text tracks while keeping scripts and screenshots, or one of `--no-css`, `--no-images`, `--no-fonts`, `--no-media`, `--no-scripts`. The `scrape` command accepts `--no-css`, `--no-images`, `--no-fonts`, `--no-media`, and `--render-mode`. `--no-scripts` is available on the one-shot prompt interface. The `scrape` browser fallback uses the Playwright headless shell by default. Set `OPENBROWSER_USE_HEADLESS_SHELL=0` to force full Chrome.

The `-c` flag connects to a persistent browser daemon over a Unix socket (localhost TCP on Windows). Variables persist across calls while the daemon is running when `OPENBROWSER_NATIVE_SPEC` is unset. The measured fast path executes one cell per request and does not persist variables. The daemon starts automatically on first use and shuts down after 10 minutes of inactivity. The `-c` path needs no separate OpenAI, OpenBrowser, or MCP API key.

After a browser failure, run `openbrowser-ai daemon status` before retrying because the first call may have partially run. Read `browser.health` for the last crash, focus-recovery, and local process observation. `health` is not a live page-readiness probe. Wait while recovery is pending. After a failed recovery, use `openbrowser-ai daemon reset` only when no usable target exists. Reset clears the Python executor and namespace, so persist values first.

The CLI daemon stores its browser profile in `~/.config/openbrowser/profiles/daemon`, so cookies and login sessions survive daemon restarts through Chrome's user-data directory. An explicit `storage_state` path is still loaded when configured. Custom sockets share the default profile by default to preserve existing logins. Set `OPENBROWSER_DAEMON_PROFILE_ISOLATION=true` or `OPENBROWSER_DAEMON_PROFILE_DIR` when several daemons must run with separate profiles. `OPENBROWSER_USER_DATA_DIR` takes precedence over both and always selects that explicit profile. One-shot `-p` runs use `~/.config/openbrowser/profiles/cli`. Managed profiles automatically clear disposable browser caches on startup and shutdown while keeping auth state.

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
│   ├── agent/                 # LangGraph agent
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
uv run --locked python benchmarks/scraping/scrape_compare.py --help
```

- [Interactive benchmark guide](benchmarks/interactive/README.md)
- [Scraping benchmark guide](benchmarks/scraping/README.md)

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
| Backend | http://localhost:8000 | FastAPI + WebSocket + VNC |
| Frontend | http://localhost:3000 | Next.js dev server |
| PostgreSQL | localhost:5432 | Chat persistence |
| VNC | ws://localhost:6080 | Live browser view |

The dev compose mounts `backend/app/` and `src/` as volumes for hot-reload. API keys are loaded from `backend/.env` via `env_file`. The `POSTGRES_PASSWORD` is read from the root `.env` file.

### 17.3. Full Stack (Docker Compose)

```bash
# Start all services (backend + frontend + PostgreSQL)
docker-compose up --build
```

This builds and runs both the backend and frontend containers together with PostgreSQL.

### 17.4. Backend

The backend is a FastAPI application in `backend/` with a Dockerfile at `backend/Dockerfile`. It includes:

- REST API on port 8000
- WebSocket endpoint at `/ws` for real-time agent communication
- VNC support (Xvfb + x11vnc + websockify) for live browser viewing on ports 6080-6090
- Kiosk security: Openbox window manager, Chromium enterprise policies, X11 key grabber daemon
- Health check at `/health`

```bash
# Build the backend image
docker build -f backend/Dockerfile -t openbrowser-backend .

# Run standalone
docker run -p 8000:8000 -p 6080:6080 \
  --env-file backend/.env \
  -e VNC_ENABLED=true \
  -e AUTH_ENABLED=false \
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
| `AUTH_ENABLED` | Enable Cognito JWT auth | `false` |
| `VNC_ENABLED` | Enable VNC browser viewing | `true` |
| `DATABASE_URL` | PostgreSQL connection string | (optional) |
| `POSTGRES_PASSWORD` | PostgreSQL password (root `.env`) | (required for compose) |

## 18. Research: Reinforcement Fine-Tuning for Browser Agents

Beyond the framework, we conducted two independent research studies on improving browser agents through reinforcement learning, both using the [FormFactory benchmark](https://arxiv.org/abs/2506.01520) (1,250 form-filling tasks across 8 domains) and OpenBrowser's browser execution environment.

### 18.1. Study 1: Browser-in-the-Loop (Autoregressive RL)

We investigated whether reinforcement learning can improve a language model's ability to fill web forms beyond what supervised learning achieves.

- **Method**: Two-phase pipeline -- SFT on Qwen3-8B with QLoRA (992 demonstrations), then online GRPO with live browser execution rewards (composite: 40% submission success + 40% field accuracy + 20% execution completeness)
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

Reward function (in `infra/training/shared/reward_functions.py`): composite score = 0.4 * task completion + 0.4 * field accuracy + 0.2 * execution completeness. Online reward (`online_reward.py`) launches headless Chromium, executes the model's action plan, and computes the score from live browser state.

## 19. Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
6. After CI passes, add the `merge-queue` label. The queue tests the merge tree with the full non-integration suite and all static, frontend, and backend checks, then merges it. Direct merges to `main` are blocked.

## 20. License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 21. Contact

- **Email**: billy.suharno@gmail.com
- **GitHub**: [@billy-enrizky](https://github.com/billy-enrizky)
- **Repository**: [github.com/billy-enrizky/openbrowser-ai](https://github.com/billy-enrizky/openbrowser-ai)
- **Documentation**: [https://docs.openbrowser.me](https://docs.openbrowser.me)

---

**Made with love for the AI automation community**
