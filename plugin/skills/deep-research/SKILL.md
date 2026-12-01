---
name: deep-research
description: |
  Use when the user asks for /search, web search, source discovery, research, investigations, evidence gathering, comparisons, literature reviews, briefings, or cited reports.
  Uses host reasoning with keyless local MCP search and code tools (`web_search`, `scrape_web`, `create_context`, `execute_code`) plus the `openbrowser-ai web-search` and `-c` CLI. No separate API key is required. Standalone `-p` is an optional configured-provider route.
allowed-tools:
  - Bash(openbrowser-ai:*)
  - Bash(curl:*)
  - Bash(uv:*)
  - Bash(uvx:*)
  - Bash(python3:*)
  - Bash(sleep:*)
  - Bash(cat:*)
  - Bash(irm:*)
  - Bash(mkdir:*)
  - Bash(date:*)
  - Bash(grep:*)
  - Bash(rm:*)
  - Read
  - Write
  - mcp__plugin_openbrowser_openbrowser__create_context
  - mcp__plugin_openbrowser_openbrowser__execute_code
  - mcp__plugin_openbrowser_openbrowser__get_status
  - mcp__plugin_openbrowser_openbrowser__reset_browser
  - mcp__plugin_openbrowser_openbrowser__close_context
  - mcp__plugin_openbrowser_openbrowser__web_search
  - mcp__plugin_openbrowser_openbrowser__scrape_web
---

# Deep Research

<!-- toc:start -->
## Contents

- [1. Setup](#1-setup)
- [2. Workflow](#2-workflow)
  - [2.1. Step 0 -- Session check](#21-step-0----session-check)
  - [2.2. Step 0.5 -- Run /search to discover sources](#22-step-05----run-search-to-discover-sources)
  - [2.3. Step 1 -- Plan](#23-step-1----plan)
  - [2.4. Step 2a -- Dispatch parallel sub-agents (one tab per agent)](#24-step-2a----dispatch-parallel-sub-agents-one-tab-per-agent)
  - [2.5. Step 2b -- Retry weak sub-questions with broader sub-agents](#25-step-2b----retry-weak-sub-questions-with-broader-sub-agents)
  - [2.6. Step 3 -- Drilldown (drilldown mode only): second wave of parallel sub-agents](#26-step-3----drilldown-drilldown-mode-only-second-wave-of-parallel-sub-agents)
  - [2.7. Step 4 -- Aggregate and dedup](#27-step-4----aggregate-and-dedup)
  - [2.8. Step 5 -- Render report](#28-step-5----render-report)
  - [2.9. Step 6 -- Verify citations](#29-step-6----verify-citations)
  - [2.10. Step 7 -- Cleanup](#210-step-7----cleanup)
- [3. Tips](#3-tips)
- [4. Cleanup](#4-cleanup)

<!-- toc:end -->

Drive `openbrowser-ai` to investigate a topic across multiple web sources and produce a cited markdown report plus structured JSON. Two modes:

- **flat synthesis** (default) -- decompose query into 3-7 sub-questions, dispatch one parallel sub-agent per sub-question (each owns one tab), merge into one cited report.
- **drilldown** (auto-detected from prompt phrasing: "deep dive", "exhaustive", "recursive", "drilldown", "thorough") -- same as flat, plus a second wave of parallel sub-agents on findings flagged `needs_depth=true`. Hard cap depth=2, max 3 follow-up sub-agents per parent.

Output paths (relative to current project root):

- `local_docs/research/YYYY-MM-DD-<slug>.md`
- `local_docs/research/YYYY-MM-DD-<slug>.json`

**Architecture (mandatory):** the orchestrating Claude session (the one running this skill) MUST dispatch parallel sub-agents via `/dispatching-parallel-agents`, one sub-agent per sub-question. Each sub-agent owns exactly ONE tab. Sub-agents do not open additional tabs. The orchestrator merges per-agent findings into one report.

Why one tab per sub-agent and not `asyncio.gather` over tabs in a single `-c` call: a single Python coroutine driving N tabs through one daemon serializes navigation events at the CDP layer, contends for the LLM-extraction worker, and cannot make independent decisions about pagination or follow-up clicks per tab. Dispatching real Claude sub-agents (each with its own context window and its own browser tab) gives true parallelism, independent reasoning per tab, and isolates failures so one bad page doesn't poison the rest.

Hard rules:

- One sub-agent = one tab. Sub-agents must NOT call `navigate(url, new_tab=True)` to spawn additional tabs.
- All sub-agents share the same dedicated run daemon and Chrome process. Browser tabs are isolated targets, but the daemon has one global agent focus. Every sub-agent call must switch to its own tab before navigating.
- Each sub-agent writes its findings to its own JSON file under `$DEEP_RESEARCH_PARTIAL_DIR/<slug>-NN.json`. The orchestrator reads and merges these.
- The orchestrator never drives tabs itself. It only plans, dispatches, merges, renders, verifies, cleans up.

If a first-wave sub-agent returns <2 findings, the orchestrator dispatches a Step 2b retry sub-agent with broader search strategy (alternative engines, query reformulation, lower thresholds). Still `-c`-only: the skill never calls `openbrowser-ai -p`.

Variables persist across `-c` calls in the daemon namespace.

**Session reuse:** Step 0 creates a dedicated socket and profile for this research run. If that exact daemon is already running from an earlier step, the skill reuses it and operates in NEW tabs. It never attaches to or restarts the user's default daemon. If no daemon exists for this socket, the skill auto-starts one on the first `-c` call.

Every factual claim in the report carries a footnote citation `[N]`. Verifier fails the run if uncited prose is found.

## 1. Setup

Verify install:

```bash
openbrowser-ai --help
```

Install if missing:

```bash
# macOS / Linux
curl -fsSL https://openbrowser.me/install.sh | sh

# Windows PowerShell
irm https://openbrowser.me/install.ps1 | iex
```

No separate API key is required. The host assistant does the reasoning. The packaged `openbrowser-ai web-search` and `openbrowser-ai -c` routes execute directly, and local MCP `execute_code` also runs without a separate key. The `-p` prompt mode is a separate optional route that uses the provider configured for the agent. This skill avoids `-p`.

**Best route.** Use MCP `web_search` or `openbrowser-ai web-search --max-results 20 --backend auto` for discovery. Use `scrape_web` or `openbrowser-ai scrape --no-browser` for static source pages, and `map` or `crawl` for documentation sites. For a single browser branch, call `create_context` once, pass its `context_id` to every `execute_code` call, batch the branch into one call, and call `close_context` when the branch ends. For parallel multi-agent research, use the dedicated CLI daemon in this workflow, run `openbrowser-ai warm` once, and give each sub-agent one tab. One daemon and one Chrome process keep memory bounded while each sub-agent keeps its own tab. Use `openbrowser-ai -c` throughout that parallel workflow, and use MCP when a single context fits the branch. Both routes expose the same browser functions and need no separate API key. Read every source page before citing it. Search snippets are discovery previews. Use `get_status` after a failed or stalled call, and `reset_browser` only when no usable page target remains.

Set the headless env var so the daemon starts without a visible browser window. The daemon forces `headless=True` unless `OPENBROWSER_HEADLESS` is explicitly false; a config file alone does not opt into a visible window:

```bash
export OPENBROWSER_HEADLESS=true
```

Prepare output dir at the project root (NOT user home):

```bash
mkdir -p local_docs/research
```

## 2. Workflow

### 2.1. Step 0 -- Session check

Use a dedicated socket and profile for the research run so the user's existing daemon, tabs, and namespace are never restarted or touched. If this research run already started its own daemon, reuse it. Otherwise the next `-c` call auto-starts one.

Each shell block starts a new process, so bare `export` values do not carry across blocks. Step 0 creates a per-invocation run directory, writes a shell-escaped environment file, and prints its absolute path as `RUN_ENV_FILE=...`.

Every later shell block must begin by sourcing that exact path:

```bash
. "<RUN_ENV_FILE>"
```

Copy the printed path from Step 0. Do not substitute the project path or reuse another run's file.

```bash
RESEARCH_ROOT="$(pwd)"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)-$$"
RUN_DIR="$RESEARCH_ROOT/local_docs/research/.runs/$RUN_STAMP"
ENV_FILE="$RUN_DIR/env.sh"
mkdir -p "$RUN_DIR/partial" || { echo "Cannot create $RUN_DIR"; exit 1; }
{
    printf 'export OPENBROWSER_HEADLESS=true\n'
    printf 'export OPENBROWSER_SOCKET=%q\n' "${TMPDIR:-/tmp}/openbrowser-deep-research-${RUN_STAMP}.sock"
    printf 'export OPENBROWSER_DAEMON_PROFILE_DIR=%q\n' "${TMPDIR:-/tmp}/openbrowser-deep-research-profile-${RUN_STAMP}"
    printf 'export OPENBROWSER_DAEMON_PROFILE_ISOLATION=true\n'
    printf 'export OPENBROWSER_USER_DATA_DIR=\n'
    printf 'export DEEP_RESEARCH_RUN_DIR=%q\n' "$RUN_DIR"
    printf 'export DEEP_RESEARCH_PARTIAL_DIR=%q\n' "$RUN_DIR/partial"
    printf 'export DEEP_RESEARCH_PROJECT_ROOT=%q\n' "$RESEARCH_ROOT"
    printf 'export DEEP_RESEARCH_ENV_FILE=%q\n' "$ENV_FILE"
} > "$ENV_FILE" || { echo "Cannot write $ENV_FILE"; exit 1; }
[ -s "$ENV_FILE" ] || { echo "Empty run environment: $ENV_FILE"; exit 1; }
. "$ENV_FILE" || { echo "Cannot source $ENV_FILE"; exit 1; }
: "${OPENBROWSER_SOCKET:?dedicated socket was not loaded}"
case "$OPENBROWSER_SOCKET" in
    *openbrowser-deep-research-*) ;;
    *) echo "Refusing to continue without a dedicated research socket"; exit 1 ;;
esac

ensure_output=$(openbrowser-ai daemon ensure 2>&1) || { echo "$ensure_output"; exit 1; }
if printf '%s' "$ensure_output" | grep -q 'already matches'; then
    echo "Reusing this research run's daemon"
    DEEP_RESEARCH_REUSED=1
    DEEP_RESEARCH_OWNED=0
else
    echo "Started this research run's isolated daemon"
    DEEP_RESEARCH_REUSED=0
    DEEP_RESEARCH_OWNED=1
fi
printf 'export DEEP_RESEARCH_REUSED=%s\nexport DEEP_RESEARCH_OWNED=%s\n' \
    "$DEEP_RESEARCH_REUSED" "$DEEP_RESEARCH_OWNED" >> "$ENV_FILE"
export DEEP_RESEARCH_REUSED DEEP_RESEARCH_OWNED
warm_output=$(openbrowser-ai warm 2>&1) || { echo "$warm_output"; exit 1; }
printf 'Research browser warm: %s\n' "$warm_output"
echo "RUN_ENV_FILE=$ENV_FILE"
```

`OPENBROWSER_USER_DATA_DIR=` clears an inherited explicit profile so it cannot override the dedicated research profile. `daemon ensure` reuses a daemon only when its effective headless and profile settings match; otherwise it restarts this run's daemon.

Snapshot existing tabs so cleanup leaves them untouched:

```bash
openbrowser-ai -c - <<'EOF'
state = await browser.get_browser_state_summary(include_screenshot=False)
_preexisting_tab_ids = {t.target_id for t in state.tabs} if state.tabs else set()
print(f"Pre-existing tabs: {len(_preexisting_tab_ids)}")
EOF
```

### 2.2. Step 0.5 -- Run `/search` to discover sources

Run this step after Step 0 for `/search`, web search, or source-discovery requests. Use the run directory from Step 0. The search command calls the package-native DDGS client at `openbrowser.web_search`. It runs in-process with the package DDGS client and starts no Chromium.

Set `SEARCH_QUERY` to the user's exact query. Do not install DDGS separately.

OpenBrowser `0.1.61` provides the canonical `web-search` command. To make it available in your shell, run `uv tool install --upgrade openbrowser-ai`. For a one-off run, use `uvx openbrowser-ai web-search "OpenBrowser MCP docs"`.

```bash
. "<RUN_ENV_FILE>"
SEARCH_QUERY="<USER_QUERY>"
OPENBROWSER_WEB_SEARCH=(openbrowser-ai web-search)
SEARCH_RESULTS="$DEEP_RESEARCH_RUN_DIR/web-search-results.json"
SEARCH_URLS="$DEEP_RESEARCH_RUN_DIR/web-search-urls.txt"
SCRAPE_JSONL="$DEEP_RESEARCH_RUN_DIR/scraped-pages.jsonl"
: > "$SEARCH_RESULTS"
: > "$SEARCH_URLS"
: > "$SCRAPE_JSONL"

if [ -z "$SEARCH_QUERY" ]; then
    echo "Set SEARCH_QUERY before searching."
    exit 1
fi

if "${OPENBROWSER_WEB_SEARCH[@]}" "$SEARCH_QUERY" --max-results 10 --json --output "$SEARCH_RESULTS"; then
    if python3 - "$SEARCH_RESULTS" "$SEARCH_URLS" <<'PYTHON'
import json
import sys

results_path, urls_path = sys.argv[1:]
with open(results_path, encoding="utf-8") as source:
    results = json.load(source)
if not isinstance(results, list):
    raise SystemExit("Search output must be a JSON array.")

urls = [
    item["url"]
    for item in results
    if isinstance(item, dict) and isinstance(item.get("url"), str) and item["url"]
]
with open(urls_path, "w", encoding="utf-8") as output:
    for url in urls[:5]:
        output.write(url + "\n")
print(f"Selected {min(5, len(urls))} page URLs in {urls_path}")
PYTHON
    then
        if [ -s "$SEARCH_URLS" ]; then
            if openbrowser-ai scrape --urls-file "$SEARCH_URLS" --no-browser --output "$SCRAPE_JSONL" --output-format jsonl; then
                echo "Scraped search results. Read successful page content before citing it."
            else
                echo "Native scraping failed. Continue with browser navigation in Step 2a."
            fi
        else
            echo "OpenBrowser web search returned no results. Continue with browser navigation in Step 2a."
        fi
    else
        printf '[]\n' > "$SEARCH_RESULTS"
        : > "$SEARCH_URLS"
        echo "OpenBrowser web search output was invalid. Continue with browser navigation in Step 2a."
    fi
else
    printf '[]\n' > "$SEARCH_RESULTS"
    : > "$SEARCH_URLS"
    echo "OpenBrowser web search failed. Continue with browser navigation in Step 2a."
fi
```

The search JSON contains `title`, `url`, and `snippet` fields. The URL file contains up to five result URLs in provider order. OpenBrowser removes duplicate and non-HTTP URLs before it writes the JSON.

`openbrowser-ai scrape --no-browser` uses OpenBrowser no-browser mode for the selected URLs. It starts no Chrome, Blink, or V8 process, never falls back to a browser, and cannot run JavaScript, take screenshots, or use browser cookies. A JavaScript-only page is recorded as a failure, and the workflow continues with browser navigation in Step 2a.

Search snippets are discovery previews. Do not cite them. Read the scraped `content` field and cite its page URL. If OpenBrowser web search fails or returns no results, use the Google search in Step 2a. The package retries provider failures twice with short backoff. It retries a no-results response once. Two consecutive no-results responses produce an empty list.

The search backend lives in the package at `openbrowser.web_search`, so `openbrowser-ai web-search` and the CodeAgent `web_search()` helper use the same provider path. Nothing is installed at run time.

In a CodeAgent context, run the same flow with package functions: `await web_search(query)` calls `openbrowser.web_search`, then `await web_search_and_scrape(query)` or `await scrape_pages(urls, engine='http')` scrapes the selected URLs. `engine='http'` is OpenBrowser no-browser mode. Read the returned page content, then write the cited report with that content.

When a source is a documentation site or a wiki, discover its pages before scraping. This does not start a browser:

```bash
openbrowser-ai map https://docs.example.com --max-urls 50 --include '/guide/'
openbrowser-ai crawl https://docs.example.com --max-pages 20 --max-depth 2 --format markdown
```

Filter boilerplate when you scrape a long page. `--only-main-content` removes navigation, headers, footers, cookie banners, and ad blocks, which keeps citations focused and the report shorter.

Check each scraper row's `ok`, `url`, `content`, and `error` fields before you use it:

```bash
if [ -f "$SCRAPE_JSONL" ]; then
python3 - "$SCRAPE_JSONL" <<'PYTHON'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    for line in source:
        if not line.strip():
            continue
        result = json.loads(line)
        if result.get("ok") and result.get("content"):
            print(f"OK {result.get('url')}: {len(result['content'])} characters")
        else:
            print(f"FAILED {result.get('url')}: {result.get('error')}")
PYTHON
fi
```

### 2.3. Step 1 -- Plan

Decompose the user query into sub-questions and pick the mode. Daemon namespace persists `_plan` across later `-c` calls.

```bash
openbrowser-ai -c - <<'EOF'
import json, re, datetime, os

QUERY = """<USER_QUERY>"""  # paste exact user query here

# Daemon CWD often != shell CWD. Hard-code the absolute project root.
# Set this to the shell CWD at the start of the run; do NOT rely on os.getcwd().
PROJECT_ROOT = "<ABSOLUTE_PATH_TO_PROJECT_ROOT>"  # e.g. /Users/foo/myproject

# Auto-detect mode
DRILL_RE = re.compile(r"\b(deep ?dive|exhaustive|recursive|drill ?down|thorough)\b", re.I)
mode = "drilldown" if DRILL_RE.search(QUERY) else "flat"

# Slug = first 60 chars, lowercase, non-alnum -> '-', collapse repeats
def slugify(s):
    s = re.sub(r"[^a-z0-9]+", "-", s.lower())[:60]
    return s.strip("-") or "research"

today = datetime.date.today().isoformat()
slug = slugify(QUERY)
research_dir = os.path.join(PROJECT_ROOT, "local_docs", "research")
os.makedirs(research_dir, exist_ok=True)
base = os.path.join(research_dir, f"{today}-{slug}")
md_path, json_path = f"{base}.md", f"{base}.json"

# Bump suffix if collision
n = 2
while os.path.exists(md_path):
    md_path, json_path = f"{base}-{n}.md", f"{base}-{n}.json"
    n += 1

# Decompose: 3-7 sub-questions. Keep tight, non-overlapping, each answerable from web.
# This is a heuristic split; replace with your own decomposition for the actual query.
sub_questions = [
    # e.g.  "What is X?",
    #       "Who are the main actors / vendors / authors?",
    #       "What are recent (last 12 months) developments?",
    #       "What are the trade-offs / criticisms?",
    #       "What concrete numbers / benchmarks exist?",
]

assert 3 <= len(sub_questions) <= 7, "need 3-7 sub-questions"

_plan = {
    "query": QUERY,
    "mode": mode,
    "generated_at": datetime.datetime.now().astimezone().isoformat(),
    "sub_questions": sub_questions,
    "md_path": md_path,
    "json_path": json_path,
}
print(json.dumps(_plan, indent=2))
EOF
```

Edit the `QUERY`, `PROJECT_ROOT`, and `sub_questions` list before running. `PROJECT_ROOT` MUST be an absolute path: the daemon runs in its own working directory (usually wherever the daemon was first started), so relative paths land in the wrong place. Use the shell `pwd` output as the value. Verify output looks right before continuing.

### 2.4. Step 2a -- Dispatch parallel sub-agents (one tab per agent)

The orchestrator (the Claude session running this skill) MUST invoke `/dispatching-parallel-agents` and dispatch one sub-agent per sub-question. All sub-agents share the same `openbrowser-ai` daemon. Each sub-agent owns exactly one tab, the one it opens at the start of its run.

Give every sub-agent the exact absolute `RUN_ENV_FILE` path printed by Step 0 and require it to source that file before any `openbrowser-ai` command. Without those values a sub-agent would talk to the user's default daemon.

**Hard rules for the orchestrator:**

- Send ONE message containing N parallel `Agent` tool calls, where N = `len(_plan["sub_questions"])`.
- Each sub-agent gets the prompt template below, parameterized with: `SUB_QUESTION`, `AGENT_INDEX` (zero-padded 2 digits, used in output filename), `PROJECT_ROOT` (absolute path), and `DEEP_RESEARCH_RUN_DIR` (absolute path).
- After dispatch, wait for all sub-agents to return. Do not begin Step 4 until every partial JSON file under `$DEEP_RESEARCH_PARTIAL_DIR/` is on disk.
- The orchestrator does NOT drive any tab in this step.

**Sub-agent prompt template** (copy into each `Agent` tool call's `prompt` argument):

```
You are a deep-research sub-agent. Your job: investigate ONE sub-question
in ONE Chrome tab and write findings to a JSON file.

Sub-question: <SUB_QUESTION>
Agent index: <AGENT_INDEX>
Project root: <PROJECT_ROOT>
Deep-research run directory: <DEEP_RESEARCH_RUN_DIR>

OpenBrowser web search seeds:

- Read successful rows from `<DEEP_RESEARCH_RUN_DIR>/scraped-pages.jsonl` before Google search.
- Use only rows where `ok` is true and `content` is non-empty.
- Use page `content` as evidence. Cite the row's `url`.
- Use `web-search-results.json` only to find URLs. Do not cite its `snippet` values.
- If the files are missing or no page is relevant, continue with Google search.

Hard constraints:

- You own ONE tab. The tab is the one you open at the start of this task.
- The first navigation opens your one owned tab with new_tab=True. Never pass new_tab=True again. Reuse your one tab for every later page.
- Do not switch to other tabs.
- Do not call openbrowser-ai daemon stop. The orchestrator owns daemon lifecycle.
- Visit at least 3 result URLs from at least 3 different domains.
- For each URL, extract one finding with: claim (one sentence), exact url,
  supporting quote (verbatim, max 40 words), domain, confidence (low|medium|high),
  needs_depth (bool, true if a deeper follow-up would meaningfully sharpen the claim).
- Return at least 2 findings; 3 is ideal.
- Write the findings JSON array to:
  <DEEP_RESEARCH_PARTIAL_DIR>/agent-<AGENT_INDEX>.json

Workflow (run via openbrowser-ai -c - heredocs, all in this one bash session):

1. Read relevant scraped native-search pages without opening a browser tab:

   openbrowser-ai -c - <<'EOF'
   from pathlib import Path
   import json

   path = Path("<DEEP_RESEARCH_RUN_DIR>") / "scraped-pages.jsonl"
   if path.exists():
       pages = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
       for page in pages:
           if page.get("ok") and page.get("content"):
               print(json.dumps({"url": page["url"], "content": page["content"][:2500]}, ensure_ascii=False))
   EOF

2. Open exactly one tab on Google search:
   openbrowser-ai -c - <<'EOF'
   await navigate("https://www.google.com/search?q=<URL_ENCODED_SUB_QUESTION>", new_tab=True)
   await wait(2)
   tab_id = browser.agent_focus.target_id
   _MY_TAB_<AGENT_INDEX> = tab_id[-4:]
   print(f"my tab: {_MY_TAB_<AGENT_INDEX>}")
   EOF

3. Scrape the SERP for top 5 result URLs.

4. For each of the top 3 results, switch to your tab first, then navigate IN THE
   SAME TAB (no new_tab=True), wait 2s, capture body innerText, pick the sentence
   with the most word-overlap vs the sub-question (40-280 chars, >3-letter keyword
   overlap >= 1).
   Every later -c call must begin with:
   await switch(_MY_TAB_<AGENT_INDEX>)

5. Write the findings JSON array to the partial file.

6. Print a one-line summary: "agent <AGENT_INDEX>: <N> findings written".

Return: a one-line confirmation that the partial JSON file was written, and
its absolute path. Do not include the findings in your text reply -- the
orchestrator will read them from disk.
```

The orchestrator's pre-step (run once before dispatching agents):

```bash
openbrowser-ai -c - <<'EOF'
import os
partial_dir = os.environ["DEEP_RESEARCH_PARTIAL_DIR"]
os.makedirs(partial_dir, exist_ok=True)
# Wipe stale partials from prior runs of the same query
for f in os.listdir(partial_dir):
    if f.startswith("agent-") and f.endswith(".json"):
        os.remove(os.path.join(partial_dir, f))
print(f"partial dir ready: {partial_dir}")
EOF
```

After all sub-agents return, the orchestrator collects findings:

```bash
openbrowser-ai -c - <<'EOF'
import os, json
global _findings
partial_dir = os.environ["DEEP_RESEARCH_PARTIAL_DIR"]

_findings = []
for fname in sorted(os.listdir(partial_dir)):
    if not (fname.startswith("agent-") and fname.endswith(".json")):
        continue
    path = os.path.join(partial_dir, fname)
    try:
        with open(path) as fh:
            arr = json.load(fh)
        if isinstance(arr, list):
            # normalize exact_url -> url (sub-agents may use either key)
            for item in arr:
                if "exact_url" in item and "url" not in item:
                    item["url"] = item.pop("exact_url")
            _findings.extend(arr)
    except Exception as e:
        print(f"skip {path}: {e}")

print(f"merged {len(_findings)} findings from {len(os.listdir(partial_dir))} partials")
EOF
```

If any sub-question's partial file is missing or has <2 findings, fall through to Step 2b for that one.

### 2.5. Step 2b -- Retry weak sub-questions with broader sub-agents

If a sub-question came back with <2 findings, do NOT use `openbrowser-ai -p`. The `-p` mode runs the full Browser Agent loop with LLM-driven navigation through the optional provider configured for the agent. This skill is `-c`-only by design: the host assistant does the reasoning, and the daemon executes raw CDP / JS without a separate API key.

Identify weak sub-questions, then dispatch a fresh round of parallel sub-agents (same `/dispatching-parallel-agents` pattern as Step 2a) with a broader prompt. The retry sub-agents reuse the same single-tab discipline and write to `agent-retry-NN.json` partials.

```bash
openbrowser-ai -c - <<'EOF'
from collections import Counter
global _retry_subqs
counts = Counter(f.get("sub_question") for f in _findings)
_retry_subqs = [sq for sq in _plan["sub_questions"] if counts.get(sq, 0) < 2]
print(f"Retry targets: {len(_retry_subqs)}")
for sq in _retry_subqs:
    print(f"  - {sq}")
EOF
```

The orchestrator then dispatches one parallel sub-agent per weak sub-question with this retry prompt template (same single-tab rule, broader search strategy):

```
You are a deep-research RETRY sub-agent. Your job: investigate ONE sub-question
that the first-wave sub-agent could not satisfy. Use ONE Chrome tab and write
findings to a JSON file.

Sub-question: <SUB_QUESTION>
Agent index: <AGENT_INDEX> (filename agent-retry-<AGENT_INDEX>.json)
Project root: <PROJECT_ROOT>

Hard constraints:

- You own ONE tab. NEVER pass new_tab=True to navigate() after the first call.
- Use openbrowser-ai -c only. NEVER use openbrowser-ai -p. The -p route is a
  separate optional configured-provider path. This -c workflow needs no
  separate API key, and the host assistant does the reasoning.
- The first-wave attempt failed: heuristic sentence picker returned <2 findings.
  This means the page text either had no high-overlap sentences for the question,
  or the SERP returned thin sources. Try one or more of:
  1. Reformulate the search query (try 2-3 alternative phrasings, pick the one
     with the best SERP).
  2. Search a different engine: try Bing or DuckDuckGo if Google was thin.
     URLs: https://www.bing.com/search?q=... or https://duckduckgo.com/?q=...
  3. Lower the sentence-length floor for the heuristic (e.g. 30 chars instead
     of 40), or accept partial-match sentences with overlap >= 1 word.
  4. For factual sub-questions ("when was X released"), check Wikipedia
     directly: https://en.wikipedia.org/wiki/Special:Search?search=...
- Same JSON shape as Step 2a sub-agents.
- Write to: <DEEP_RESEARCH_PARTIAL_DIR>/agent-retry-<AGENT_INDEX>.json
- Return at least 2 findings. If still <2 after the broader strategy, write
  whatever you got (even 0-1) and surface the limitation in your reply.
```

After all retry sub-agents return, merge their partials into `_findings`:

```bash
openbrowser-ai -c - <<'EOF'
import os, json
global _findings
partial_dir = os.environ["DEEP_RESEARCH_PARTIAL_DIR"]
extra = []
for fname in sorted(os.listdir(partial_dir)):
    if not (fname.startswith("agent-retry-") and fname.endswith(".json")):
        continue
    path = os.path.join(partial_dir, fname)
    try:
        with open(path) as fh:
            arr = json.load(fh)
        if isinstance(arr, list):
            for item in arr:
                if "exact_url" in item and "url" not in item:
                    item["url"] = item.pop("exact_url")
            extra.extend(arr)
    except Exception as e:
        print(f"skip {path}: {e}")
_findings.extend(extra)
print(f"Retry added {len(extra)} findings -> total {len(_findings)}")
EOF
```

`_findings` lives in the daemon namespace for the next steps.

### 2.6. Step 3 -- Drilldown (drilldown mode only): second wave of parallel sub-agents

Skip this step in flat mode. In drilldown mode, dispatch a second wave of `/dispatching-parallel-agents` -- one sub-agent per `needs_depth=true` finding, max 3 follow-ups per parent sub-question. Each follow-up sub-agent owns ONE tab, exactly like Step 2a.

The orchestrator first picks targets:

```bash
openbrowser-ai -c - <<'EOF'
global _drill_targets
if _plan["mode"] != "drilldown":
    print("flat mode, skipping drilldown")
    _drill_targets = []
else:
    by_sq = {}
    for f in _findings:
        if f.get("needs_depth"):
            by_sq.setdefault(f["sub_question"], []).append(f)
    _drill_targets = []
    for sq, fs in by_sq.items():
        _drill_targets.extend(fs[:3])
    print(f"Drilldown targets: {len(_drill_targets)}")
    for t in _drill_targets:
        print(f"  - {t['claim'][:80]}  ({t['url']})")
EOF
```

Then dispatch one parallel sub-agent per drilldown target. Use the same single-tab-per-agent rule and the same partial-file output convention, but with this drilldown prompt template:

```
You are a deep-research drilldown sub-agent. Your job: investigate ONE claim
in ONE Chrome tab and write supporting/contradicting evidence to a JSON file.

Parent claim: <CLAIM>
Original source URL: <URL>
Agent index: <AGENT_INDEX> (use prefix "drill-" -> filename agent-drill-<AGENT_INDEX>.json)
Project root: <PROJECT_ROOT>

Hard constraints:

- You own ONE tab. NEVER pass new_tab=True to navigate() after the first call.
- Find at least 2 additional sources from at least 2 different domains
  (different from the original source URL above).
- needs_depth must be false on every finding you return (depth cap reached).
- Same JSON shape as Step 2a sub-agents: claim, url, quote, domain, confidence,
  needs_depth, plus add sub_question = "<PARENT_SUB_QUESTION>".
- Write to: <DEEP_RESEARCH_PARTIAL_DIR>/agent-drill-<AGENT_INDEX>.json
```

After all drilldown sub-agents return, merge their partials into `_findings`:

```bash
openbrowser-ai -c - <<'EOF'
import os, json
global _findings
partial_dir = os.environ["DEEP_RESEARCH_PARTIAL_DIR"]
extra = []
for fname in sorted(os.listdir(partial_dir)):
    if not (fname.startswith("agent-drill-") and fname.endswith(".json")):
        continue
    path = os.path.join(partial_dir, fname)
    try:
        with open(path) as fh:
            arr = json.load(fh)
        if isinstance(arr, list):
            for f in arr:
                f["needs_depth"] = False  # cap reached
                if "exact_url" in f and "url" not in f:
                    f["url"] = f.pop("exact_url")
            extra.extend(arr)
    except Exception as e:
        print(f"skip {path}: {e}")
_findings.extend(extra)
print(f"Drilldown added {len(extra)} findings -> total {len(_findings)}")
EOF
```

### 2.7. Step 4 -- Aggregate and dedup

Merge findings, dedup by URL, build the source index that footnote numbers will point to.

```bash
openbrowser-ai -c - <<'EOF'
from urllib.parse import urlparse

# `global` so reassignment of daemon-namespace var doesn't shadow it
global _findings, _sources

# Normalize exact_url -> url (sub-agents may use either key)
for f in _findings:
    if "exact_url" in f and "url" not in f:
        f["url"] = f.pop("exact_url")

# Dedup by URL, keep first occurrence
seen_urls = {}
deduped = []
for f in _findings:
    u = (f.get("url") or "").strip()
    if not u:
        continue  # drop uncited findings entirely
    if u in seen_urls:
        continue
    seen_urls[u] = True
    deduped.append(f)

# Build sources index, 1-based ids
_sources = []
url_to_id = {}
for f in deduped:
    u = f["url"]
    if u not in url_to_id:
        sid = len(_sources) + 1
        url_to_id[u] = sid
        domain = f.get("domain") or urlparse(u).netloc
        _sources.append({"id": sid, "url": u, "domain": domain, "title": f.get("title", "")})
    f["source_id"] = url_to_id[u]

_findings = deduped
print(f"After dedup: {len(_findings)} findings, {len(_sources)} unique sources")
EOF
```

### 2.8. Step 5 -- Render report

Write paired markdown + JSON. Every claim line in markdown ends with `[N]` cite. Summary cites top 3-5 sources.

```bash
openbrowser-ai -c - <<'EOF'
import json, datetime
from collections import defaultdict

# Group findings by sub-question (preserve plan order)
groups = defaultdict(list)
for f in _findings:
    groups[f["sub_question"]].append(f)

lines = []
lines.append(f"# Research: {_plan['query']}")
lines.append("")
gen = datetime.datetime.fromisoformat(_plan["generated_at"]).strftime("%Y-%m-%d %H:%M %Z").strip()
lines.append(f"Generated: {gen}  *  Mode: {_plan['mode']}  *  Sources: {len(_sources)}")
lines.append("")

# Summary: pick first finding from each sub-question, max 5 sentences
lines.append("## Summary")
lines.append("")
summary_sents = []
for sq in _plan["sub_questions"]:
    fs = groups.get(sq, [])
    if fs:
        f = fs[0]
        claim = " ".join(f["claim"].split()).rstrip(".")
        summary_sents.append(f"{claim}[{f['source_id']}].")
    if len(summary_sents) >= 5:
        break
lines.append(" ".join(summary_sents) or "_No findings._")
lines.append("")

# Per sub-question section
for sq in _plan["sub_questions"]:
    lines.append(f"## {sq}")
    lines.append("")
    fs = groups.get(sq, [])
    if not fs:
        lines.append("_No findings for this sub-question._")
        lines.append("")
        continue
    for f in fs:
        claim = " ".join(f["claim"].split()).rstrip(".")  # collapse all whitespace incl newlines
        lines.append(f"- {claim}[{f['source_id']}].")
        q = " ".join((f.get("quote") or "").split()).strip()
        if q:
            lines.append(f"  > {q}")
    lines.append("")

# Sources
lines.append("## Sources")
lines.append("")
for s in _sources:
    title = s.get("title") or s["domain"]
    lines.append(f"{s['id']}. [{title}]({s['url']})")
lines.append("")

md = "\n".join(lines)

with open(_plan["md_path"], "w") as fh:
    fh.write(md)

payload = {
    "query": _plan["query"],
    "mode": _plan["mode"],
    "generated_at": _plan["generated_at"],
    "sub_questions": _plan["sub_questions"],
    "findings": _findings,
    "sources": _sources,
}
with open(_plan["json_path"], "w") as fh:
    json.dump(payload, fh, indent=2, ensure_ascii=False)

print(f"Wrote {_plan['md_path']}")
print(f"Wrote {_plan['json_path']}")
EOF
```

### 2.9. Step 6 -- Verify citations

Fail loud if any prose sentence outside headings, quotes, code, or source list lacks a `[N]` cite. Fix by adding the missing source then rerendering, never by deleting prose silently.

Do the verify in plain shell `python3` (not the daemon). `sys.exit` inside the daemon namespace kills the daemon.

```bash
python3 - "$PROJECT_ROOT" <<'EOF'
import re, sys, os

project_root = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
research_dir = os.path.join(project_root, "local_docs", "research")

# Find latest report file -- use os.listdir + absolute path (glob fails on non-shell CWD)
files = sorted(
    [os.path.join(research_dir, f) for f in os.listdir(research_dir) if f.endswith(".md")],
    key=os.path.getmtime, reverse=True
)
if not files:
    print("No report found"); sys.exit(1)
md_path = files[0]

with open(md_path) as fh: md = fh.read()
md_no_code = re.sub(r"```.*?```", "", md, flags=re.S)

violations = []
in_sources = False
for i, line in enumerate(md_no_code.splitlines(), 1):
    s = line.strip()
    if not s: continue
    if s.startswith("## Sources"):
        in_sources = True
        continue
    if in_sources: continue
    if s.startswith("#"): continue
    if s.startswith(">"): continue
    if re.match(r"^\d+\.\s+\[", s): continue
    if s.startswith("Generated:"): continue
    if s in ("_No findings._", "_No findings for this sub-question._"): continue
    if not re.search(r"\[\d+\]", s):
        violations.append((i, s[:120]))

if violations:
    print("CITATION VIOLATIONS:")
    for ln, txt in violations:
        print(f"  L{ln}: {txt}")
    sys.exit(1)
print(f"OK: all prose cited in {md_path}")
EOF
```

### 2.10. Step 7 -- Cleanup

Two cases:

**Case A: daemon was already running before the skill started** (`DEEP_RESEARCH_REUSED=1`). Close ONLY the research tabs and leave the daemon + pre-existing tabs alone:

```bash
if [ "$DEEP_RESEARCH_REUSED" = "1" ]; then
openbrowser-ai -c - <<'EOF'
state = await browser.get_browser_state_summary(include_screenshot=False)
to_close = [t.target_id for t in state.tabs if t.target_id not in _preexisting_tab_ids]
print(f"Closing {len(to_close)} research tabs, preserving {len(_preexisting_tab_ids)} pre-existing")
for tid in to_close:
    try:
        await close(tab_id=tid)
    except Exception as e:
        print(f"  skip {tid[-4:]}: {e}")
EOF
fi
```

**Case B: daemon was started fresh by this skill** (`DEEP_RESEARCH_REUSED=0`). Full daemon stop, freeing the Chrome process. See Cleanup section below.

**Always:** the final cleanup below removes this run's partial directory and run directory after the report is written. If an owned daemon cannot be shut down, it keeps the run directory intact so the partials and environment remain available for recovery.

## 3. Tips

- **Source the run environment first:** every later Bash call must begin with `. "<RUN_ENV_FILE>"`, using the exact absolute path printed by Step 0. Bare exports do not survive separate shell blocks.
- **Headless by default:** `OPENBROWSER_HEADLESS=true` is written to `RUN_ENV_FILE` in Step 0 so the daemon starts without a visible browser window. The daemon forces `headless=True` unless `OPENBROWSER_HEADLESS` is explicitly false; a config file alone does not opt into a visible window. To debug with a visible window, edit `RUN_ENV_FILE` before the first `-c` call and change that line to `export OPENBROWSER_HEADLESS=false`. Changing it after the daemon starts does not reconfigure the running browser.
- **One tab per sub-agent:** the orchestrator dispatches via `/dispatching-parallel-agents` and each sub-agent must own exactly one tab. Multiple-tab sub-agents serialize navigation at the CDP layer and lose the parallelism benefit. Enforce in the agent prompt: "NEVER pass new_tab=True to navigate() after the first call." The daemon has one global agent focus, so every later sub-agent call must start with `await switch(_MY_TAB_<AGENT_INDEX>)` before navigating.
- **Single message, multiple Agent calls:** to actually parallelize, the orchestrator must put all N `Agent` tool calls in ONE message. Sequential `Agent` invocations across messages run serially.
- **Heredoc quoting:** always use `<<'EOF'` (single-quoted) so `$`, backticks, and `!` inside Python don't expand in the shell.
- **Daemon namespace:** `_plan`, `_findings`, `_sources` persist across orchestrator `-c` calls. Sub-agents share the same daemon and so see the same namespace, but each operates in its own tab. Don't restart the daemon mid-run.
- **Partial files as the contract:** sub-agents write to `$DEEP_RESEARCH_PARTIAL_DIR/agent-NN.json`, the orchestrator reads them back. Sub-agents do NOT communicate findings via stdout. If a partial file is missing or empty, that sub-agent failed; rerun it or fall through to Step 2b.
- **`exact_url` normalization:** the merge accepts `exact_url` as an alias for `url`. All merge steps (Step 2a, 2b, 3) normalize this automatically. Step 4 has a final safety pass. Never rely on `url` being set before the merge step runs.
- **Daemon restart recovery:** if the daemon restarts mid-session, `_plan`/`_findings`/`_sources` are lost from namespace. Partial JSON files under `$DEEP_RESEARCH_PARTIAL_DIR` survive. Source the same run environment and re-run the Step 2a merge block. Re-run Step 1 with the same `QUERY` and project root to restore `_plan`; the slug-collision bump avoids overwriting the existing output file.
- **No `-p`, ever:** this skill never shells out to `openbrowser-ai -p`. The `-p` mode runs the full Browser Agent loop with LLM-driven navigation through the optional provider configured for the agent. The `-c` daemon path needs no separate API key, and the host assistant does the reasoning. If you see `-p` anywhere in skill code, that is a bug.
- **Source diversity:** if dedup leaves <60% of findings (heavy domain repetition), rerun the affected sub-agent with explicit "prefer different domains than: <list>" appended to its prompt.
- **Drilldown cost:** drilldown dispatches up to `len(sub_questions) * 3` extra parallel sub-agents. Reserve for genuinely deep topics.
- **Rerun semantics:** rerunning Step 5 alone re-renders from current `_findings`, useful after manual edits.
- **Slug collisions:** Step 1 auto-bumps `-2`, `-3` if file exists, so rerunning the same query never overwrites.

## 4. Cleanup

**Mandatory.** Run after every workflow, success or failure.

**MCP route cleanup.** Call `close_context` with the same `context_id` after the last `execute_code` call. When the result is `close_failed` with `retryable: true`, call `close_context` again. Keep the close result in the task record.

If this skill started the daemon (`DEEP_RESEARCH_REUSED=0`), use `daemon force-stop`. It targets the current daemon endpoint (the configured Unix socket on macOS/Linux, the fixed loopback port on Windows) and verifies listener and owner absence before it reports success. Delete the profile and run directory only after that success:

```bash
. "$DEEP_RESEARCH_ENV_FILE"
DEEP_RESEARCH_CLEANUP_OK=0
if [ "$DEEP_RESEARCH_REUSED" = "0" ]; then
    if openbrowser-ai daemon force-stop; then
        rm -rf "$OPENBROWSER_DAEMON_PROFILE_DIR" 2>/dev/null || true
        rm -f "${OPENBROWSER_SOCKET%.sock}.log" "${OPENBROWSER_SOCKET%.sock}.pid" 2>/dev/null || true
        DEEP_RESEARCH_CLEANUP_OK=1
    else
        echo "Daemon shutdown could not be verified. Keeping $OPENBROWSER_DAEMON_PROFILE_DIR and $DEEP_RESEARCH_RUN_DIR for manual cleanup."
    fi
else
    DEEP_RESEARCH_CLEANUP_OK=1
fi
if [ "$DEEP_RESEARCH_CLEANUP_OK" = "1" ]; then
    rm -rf "$DEEP_RESEARCH_RUN_DIR" 2>/dev/null || true
fi
```

If daemon was reused (`DEEP_RESEARCH_REUSED=1`), Step 7 already closed only the research tabs. Do NOT call `daemon stop` or `daemon force-stop`, that kills the user's pre-existing browser session.

Install this trap only after Step 0 has sourced the dedicated environment and set `DEEP_RESEARCH_OWNED`. It never fires for an unset or default environment and never deletes the profile:

```bash
trap 'if [ "${DEEP_RESEARCH_OWNED:-0}" = "1" ] && [ -n "${OPENBROWSER_SOCKET:-}" ]; then openbrowser-ai daemon force-stop >/dev/null 2>&1 || true; fi' EXIT
```

Anti-patterns:

- Do NOT `daemon stop` when reusing an existing session; that kills the user's open tabs.
- Do NOT rely on the 600s idle timeout; that wastes a Chrome process for 10 minutes.
- Use `done()` only to end the agent loop. The browser stays open; stop the daemon to close it.
- Run `--mcp` mode and the daemon in separate workflows. They have separate persistent namespaces and browser profiles.
