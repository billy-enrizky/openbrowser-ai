# ruff: noqa: E501
# src/openbrowser/code_use/descriptions.py
"""Canonical description strings for the execute_code tool.

Imported by both the MCP server and the CLI so the function reference
is defined in exactly one place.  This module is intentionally
dependency-free (no openbrowser imports) so the CLI -c fast path can
load it without pulling in heavy packages.
"""

EXECUTE_CODE_DESCRIPTION_COMPACT = """Execute Python code with browser automation. Most functions are async (use await).
download_outcomes() and download_failures() are synchronous. Use print() to return output.
Variables and browser login state persist between calls.
After a browser error, use MCP `get_status` or CLI `openbrowser-ai daemon status`; `health` is not page readiness.
A failed action ends with `[code=... retryable=... category=...]`; user-code exceptions do not. The category is `retryable`, `fatal`, `cleanup_unverified`, or `user_action_required`.


## Start here

Complete a known multi-step sequence in one `execute_code` call. A single call keeps page state and avoids extra model turns. Prefer `click_selector()`, `fill_selector()`, and `wait_for_selector()` when a stable CSS selector exists. When selectors are unknown but visible labels or text are stable, use `fill_by_label(label, text)` and `click_text(text)`. Both paths avoid a full browser-state summary and automatically wait for triggered form submissions and page loads. Never add `await wait(...)` sleeps between clicks, fills, tab switches, or closes; pass `timeout=5.0` to helpers when waiting for dynamic elements instead. Read visible page text with `await evaluate('document.body.innerText')`. Use `browser.get_browser_state_summary(include_screenshot=False)` only when inspecting unknown controls, not before every action. Before submitting a form, call `await detect_captcha()`; it returns a typed state (`absent`, `needs_human`, `solved`) plus per-widget `details` with provider, kind, sitekey, token presence, and frame provenance from the focused document, open shadow roots, and every reachable frame. When a widget may load late, call `await wait_for_captcha(timeout=..., wait_for_present=True)`; otherwise `wait_for_captcha` polls a visible challenge until solved or the deadline and returns the last state. When behavioral realism matters more than speed, use `await human_click_text('Next')` or `await human_click_selector('#next')` (about 0.2 s) and `await human_type('text')` (about 0.2 s per character; set `typo_rate=0.02` to 0.05 for checked wrong-key and Backspace corrections, with ASCII text and a focused input or textarea, including email and number inputs that do not expose a text selection); keep `click_text` and `send_keys` for the fast path. For a local checkbox solve, call await solve_captcha(provider='interactive'); for an authorized provider, set OPENBROWSER_CAPTCHA_PROVIDER and OPENBROWSER_CAPTCHA_API_KEY, then call await solve_captcha(); see the CAPTCHA section.

## Core Functions
- `await navigate(url, new_tab=False)` -- Go to URL
- `await find_element(role=None, name=None, element_id=None, tag=None, timeout=0)` -- Resolve an index from a screenshotless state
- `await click_element(role=..., name=...)` -- Find and click in one call
- `await fill_element(text, role=..., name=...)` -- Find an input and type in one call
- `await click(index)` -- Click element by index
- `await input_text(index, text, clear=True)` -- Type into input field
- `await scroll(down=True, pages=1.0)` -- Scroll page
- `await click_xy(x, y, button="left", click_count=1)` -- Click a no-index canvas, PDF, embed, or native-rendered target
- `await hover_xy(x, y)` -- Move over a no-index canvas, PDF, embed, or native-rendered target
- `await scroll_xy(x, y, delta_x=0, delta_y=0)` -- Wheel-scroll a no-index surface
- `await send_keys(keys)` -- Keyboard input (e.g. "Enter", "Escape")
- `await get_tabs()` -- List open tabs without a DOM scan
- `await evaluate(code)` -- Run JavaScript, returns Python objects
- `await select_dropdown(index, text)` -- Select dropdown option
- `await done(text, success=True)` -- Signal task complete

## CSS selector fast path
- Use CSS selector helpers when a stable selector exists. Prefer indexed actions only when no stable selector exists or after one state inspection.
- `await click_text(text, exact=True, timeout=0.0, role=None)`: Click the first visible button, link, label, radio label, checkbox, option, or ARIA role whose text or accessible name matches. It reads the DOM directly without a state summary.
- `await fill_by_label(label, text, exact=True, timeout=0.0)`: Fill a visible standard input or textarea by its label, aria-label, placeholder, name, or id. It reads the DOM directly without a state summary.
- `await click_selector(selector, timeout=0.0, visible_only=True)`: Click the first visible CSS match through `evaluate()`. Hidden, disabled, zero-size, and hidden-ancestor matches are skipped. Add `:not([hidden])` only when you want an explicit selector-level filter. Set `visible_only=False` to use the first DOM match. A zero timeout makes one lookup. A positive finite timeout waits for a match. Contenteditable matches are focused with a trusted mouse click so a following send_keys() types into them. For an `<a>` with `target="_blank"` or `download`, the helper uses `click_element(element_id=...)` when the anchor has an id. Otherwise, use `click_element()` or `click(index=...)`.
- `await click_selector_and_wait_for_new_tab(selector, timeout=5.0)`: Click a visible `<a target="_blank">` with CDP mouse input, wait for the new page to load, and return its target ID. Set `rel="opener"` when the new page needs `window.opener`. Call `switch(tab_id=target_id)` and act immediately in the same `execute_code` call without `wait()`.
- `await fill_selector(selector, text, timeout=0.0)`: Set a standard `<input>` or `<textarea>` with the native value setter and dispatch bubbling `input` and `change` events. Use `input_text(index, text)` for rich editors and other controls.
- `await wait_for_selector(selector, timeout=10.0)`: Wait for a CSS match and return the number of matching elements. The timeout must be positive and finite.
- Invalid CSS selectors raise `ValueError`. Missing matches raise `LookupError` for click and fill helpers, and `TimeoutError` for `wait_for_selector()`.

## Downloads
- `waiter = asyncio.create_task(wait_for_download(timeout=30))` then click, then `await waiter`
  -- returns phase, path, file_size, file_type, stage, error, download_ref
- To wait for a prior outcome, pass its `download_ref`; it resolves only in the attached session's live registry
- `download_outcomes()` / `download_failures()` -- Synchronous recent attempts and failures

## CAPTCHA
- `await detect_captcha()` -- Typed state plus widget details from the focused document, open shadow roots, and every reachable frame; no network.
- `await wait_for_captcha(timeout=30.0, poll=0.5, wait_for_present=False)` -- Wait for a human or provider solve.
- `await solve_captcha(provider=None, timeout=120.0, poll=2.0, action=None, return_token=False, audio_fallback=None)` -- Explicit authorized solve. Set `OPENBROWSER_CAPTCHA_PROVIDER` to interactive for a local checkbox click on reCAPTCHA v2, hCaptcha, and managed Turnstile (no key; polls the frame tree for up to 10 s and returns typed captcha_interactive_frame_missing when the widget iframe never appears; for managed Turnstile whose checkbox sits inside a closed shadow root, it clicks the checkbox corner of the widget frame with trusted CDP input, reports method='coordinate' and click_point, and still requires a response token before reporting solved); when a reCAPTCHA visual challenge opens, it falls back to the audio challenge if the captcha-audio extra is installed, and `audio_fallback=False` keeps the typed `captcha_interactive_challenge` error; set it to 2captcha or capsolver with `OPENBROWSER_CAPTCHA_API_KEY`, or audio for reCAPTCHA v2 audio (local Whisper default; set OPENBROWSER_CAPTCHA_ASR_PROVIDER=groq and GROQ_API_KEY for remote Whisper). One task per call. Turnstile, reCAPTCHA v2, Friendly Captcha, MTCaptcha (CapSolver), and Prosopo Procaptcha (2Captcha); audio supports reCAPTCHA v2 only, compacts numeric answers in 17 supported languages and preserves non-Latin word answers, uses trusted play and verify clicks, waits with a frame-local MutationObserver, calls top-page `grecaptcha.reset` before a retry reload, retries an empty transcript in English by default (and a low-confidence transcript when the gate is enabled), the local backend escalates a non-English partial numeric transcript once to the base model when it yields more digits and escalates a low-confidence non-English word transcript once to base when base confidence is higher, and returns typed `captcha_audio_*` errors. It writes the response field and invokes a detected `data-callback`. Missing config returns `captcha_solver_not_configured` without a request.
- `await solve_image_text(image, provider=None, timeout=120.0, poll=2.0)` -- Image-to-text solve. Pass a base64 body or a base64 data URL, for example from `evaluate()` on a captcha image. Set `OPENBROWSER_CAPTCHA_PROVIDER` to `local` (ddddocr), `tesseract` (Tesseract CLI), or `auto` (both engines with the measured stability picker) for offline OCR; install the chosen engine separately and use no key. Or set it to `2captcha` or `capsolver` with `OPENBROWSER_CAPTCHA_API_KEY`. It creates at most one provider task per call, returns the recognized `text`, and returns a typed `captcha_*` error instead of raising. The image body is never logged. Fill the challenge input yourself.

## Web Search
- `await web_search(query, max_results=5, backend="auto", region="us-en", safe_search="moderate", timelimit=None)` returns dictionaries with `title`, `url`, and `snippet`.
- Snippets are discovery previews. Read the source page before you cite it. The package caps `max_results` at 20.
- `await web_search_and_scrape(query, max_results=5, concurrency=4, format="markdown", ...)` searches, then passes ordered URLs to `scrape_pages`.
- The result has `query`, `web_search_results`, and `page_results` fields.
- Use `engine="http"` to prevent browser fallback. The default `auto` mode can use the browser for pages that need it.

## Scraping
- `await scrape_page(url=None, format="markdown", selector=None, wait_for=None, engine="auto")`
  : Scrape one page without an LLM. Formats: markdown, text, html, links, json.
    `engine=auto` uses HTTP first and falls back to the browser.
    `scrape` is an alias for `scrape_page`.
- `await scrape_pages(urls, concurrency=4, format="markdown", wait_for=None, engine="auto")`
  : Scrape URLs without an LLM. HTTP requests run concurrently. Browser fallbacks
    run one at a time. Returns ok, engine_used, content, error, and duration_ms per URL.

## State
- `state = await browser.get_browser_state_summary()` -- Get page URL, title, interactive elements. Pass `cached=True` for repeat reads on the same document; the cache validates document identity and falls back to a fresh read when stale.
- Elements shown as `[i_N]` -- use the integer N for click/input_text when no stable selector exists. An element with `id="name"` is selectable as `#name`.
- Indexes belong to the latest browser state. A missing or invalid index raises `ActionReadinessError`; a stale index fails the action with an `element_index_stale` readiness message. Re-read browser state before retrying
- `evaluate()` can change the DOM without refreshing indexes. Re-read browser state after DOM-changing JavaScript or a navigation
- Use CSS selector helpers first when a stable selector exists. Otherwise prefer indexed actions whenever an index exists. For no-index targets, `x` and `y` are CSS viewport pixels. If converting screenshot pixels, divide by `window.devicePixelRatio` first.

## Libraries
json, asyncio, Path, csv, re, datetime, requests (pre-imported)
Optional: numpy/np, pandas/pd, BeautifulSoup, PdfReader
"""

EXECUTE_CODE_DESCRIPTION = """Execute Python code in a persistent namespace with browser automation functions. Most functions are async -- use `await`. The download helpers `download_outcomes()` and `download_failures()` are synchronous. Use print() to return output. Variables and browser login state persist between calls.


## Start here: choose the cheapest action

- Complete a known multi-step sequence in one `execute_code` call. A single call keeps page state and avoids extra model turns.
- Do NOT call `await wait(...)` sleeps after `navigate()`, `click_selector()`, `click_text()`, `fill_selector()`, `fill_by_label()`, `click_selector_and_wait_for_new_tab()`, `switch()`, or `close()`. Navigation, form submits, and new-tab clicks already wait for page load; for dynamic controls, pass `timeout=5.0` to the helper instead of sleeping.
- If a stable CSS selector exists, prefer `click_selector()`, `fill_selector()`, and `wait_for_selector()`. They avoid a full browser-state summary and complete in milliseconds.
- If selectors are unknown but visible labels or text are stable, use `fill_by_label('Full name', 'Alice')` and `click_text('Next')`. They read the visible DOM directly and also avoid a state summary. A DOM helper that finds no element raises `ElementLookupError`; retry once with `timeout=5.0` before falling back to `get_browser_state_summary(include_screenshot=False)`.
- Use index actions such as `click(index)` and `input_text(index, text)` only when no stable selector exists or after one state inspection.
- Avoid calling `browser.get_browser_state_summary()` before every action; when you do inspect controls, pass `include_screenshot=False` (unless visual confirmation is needed) and `cached=True` for repeat reads on the same document. To read visible page text or status messages, use `await evaluate('document.body.innerText')` instead of a full state summary.
- Combine follow-up reads and cleanup in the same call: for example, save `orig_tab = (await get_tabs())[0]['target_id']` before opening a popup, then `click_selector_and_wait_for_new_tab()` -> `switch()` -> act -> `switch(orig_tab)` -> `evaluate('document.body.innerText')` -> `close(new_tab)` in one call.
- When restarting the browser with `reset_browser`, cookies and login state are saved and restored automatically on the same profile; never export cookies manually.
- Before submitting a form, call `await detect_captcha()`; it returns a typed state (`absent`, `needs_human`, `solved`) plus per-widget `details` with provider, kind, sitekey, token presence, and frame provenance from the focused document, open shadow roots, and every reachable frame. Use `wait_for_captcha(timeout=..., wait_for_present=True)` when the widget may load late. For an authorized provider, set OPENBROWSER_CAPTCHA_PROVIDER and OPENBROWSER_CAPTCHA_API_KEY, then call await solve_captcha(); see the CAPTCHA section.

## CAPTCHA

- `await detect_captcha()`: Return a typed state (`absent`, `needs_human`, `solved`) plus per-widget provider, kind, sitekey, token presence, Friendly Captcha solution field, and frame provenance from the focused document, open shadow roots, and every reachable frame. Frame details include `frame_id`, `frame_target_id`, `frame_document_url`, and `frame_depth`. Detection only; it starts no network request.
- `await wait_for_captcha(timeout: float = 30.0, poll: float = 0.5, wait_for_present: bool = False)`: Wait for a human or provider solve. A timeout returns the last observed state.
- `await solve_captcha(provider: str | None = None, timeout: float = 120.0, poll: float = 2.0, action: str | None = None, return_token: bool = False, audio_fallback: bool | None = None)`: Explicit authorized solve. Set `OPENBROWSER_CAPTCHA_PROVIDER` to `interactive` for a local trusted checkbox click on reCAPTCHA v2, hCaptcha, and managed Turnstile (no key; polls the frame tree for the widget iframe for up to 10 s and returns typed `captcha_interactive_frame_missing` when it never appears; for managed Turnstile whose checkbox sits inside a closed shadow root, it clicks the checkbox corner of the widget frame with trusted CDP input, reports method='coordinate' and click_point, and still requires a response token before reporting solved; a reCAPTCHA visual challenge falls back to one bounded audio challenge when the captcha-audio extra is installed, `audio_fallback=False` keeps the typed `captcha_interactive_challenge` error, and it never reports solved without a response token), to `2captcha` or `capsolver` with an authorized `OPENBROWSER_CAPTCHA_API_KEY`, or `audio` for reCAPTCHA v2 audio (`captcha-audio` extra; local Whisper default; `OPENBROWSER_CAPTCHA_ASR_PROVIDER=groq` plus `GROQ_API_KEY` enables remote Whisper). It sends at most one createTask request per call, polls the task with a bounded deadline, injects the token into the page response field, and returns the post-solve detection state. Supported widgets are Turnstile (managed or invisible), reCAPTCHA v2 (checkbox or invisible), hCaptcha (checkbox or invisible), Arkose FunCaptcha (2Captcha or CapSolver), Friendly Captcha (v1 or v2), MTCaptcha (CapSolver), and Prosopo Procaptcha (2Captcha). Other widgets return `captcha_challenge_unsupported`. Missing configuration returns `captcha_solver_not_configured` without a network request. Provider errors, timeouts, and missing tokens return typed `captcha_provider_*` codes. It writes the response field and invokes a detected `data-callback`; `return_token=True` remains for caller-owned callback paths. The local path needs no key. The remote path sends audio plus request metadata, never cookies or page content, defaults to `whisper-large-v3`, retries 429 once per transcription, and returns `captcha_audio_asr_*` errors. The audio path supports reCAPTCHA v2 only, uses at most 3 rounds, compacts spaced digit runs and digit words in 17 supported languages into one digit string for numeric challenges and preserves non-Latin word answers, the local backend retries a non-English partial numeric transcript once with the base model and keeps it only when it contains more recognized digits, and retries a non-English word transcript below -0.7 average log probability once with the base model and keeps it only when base confidence is higher, and returns typed `captcha_audio_*` errors. An automated-query block returns `captcha_audio_blocked` without fetching audio. The solver clicks the challenge play control and verify button with trusted CDP input and falls back to JavaScript only when trusted input is unavailable. Audio waits use a frame-local MutationObserver with a bounded timeout, and a retry calls top-page `grecaptcha.reset` for the selected widget before reloading the challenge frame. An empty transcript, or a low-confidence transcript when the gate is enabled, retries the same audio in English by default; set `OPENBROWSER_CAPTCHA_AUDIO_ENGLISH_FALLBACK=false` to disable it. A missing audio source is retried with the challenge reload button and, after the round bound, returns `captcha_audio_unavailable`. A transient audio fetch failure or an empty transcript consumes a retry round; an exhausted fetch path returns `captcha_audio_unavailable`, and an exhausted empty transcript returns `captcha_audio_transcription_empty`. The key is never logged, and the token is returned only with `return_token=True`.
- `await solve_image_text(image, provider=None, timeout=120.0, poll=2.0)` -- Image-to-text solve. Pass a base64 body or a base64 data URL, for example from `evaluate()` on a captcha image. Set `OPENBROWSER_CAPTCHA_PROVIDER` to `local` (ddddocr), `tesseract` (Tesseract CLI), or `auto` (both engines with the measured stability picker) for offline OCR; install the chosen engine separately and use no key. Or set it to `2captcha` or `capsolver` with `OPENBROWSER_CAPTCHA_API_KEY`. It creates at most one provider task per call, returns the recognized `text`, and returns a typed `captcha_*` error instead of raising. The image body is never logged. Fill the challenge input yourself.

## CSS Selectors

- `await get_selector_from_index(index: int)`: Get the CSS selector for an element by its interactive index. Useful for building JS queries targeting specific elements. Returns a CSS selector string.
- `await click_text(text: str, *, exact: bool = True, timeout: float = 0.0, role: str | None = None)`: Click the first visible button, link, label, radio label, checkbox, option, or ARIA role whose text or accessible name matches. It reads the DOM directly without a state summary and automatically waits for triggered form-submit or link navigations.
- `await fill_by_label(label: str, text: str, *, exact: bool = True, timeout: float = 0.0)`: Fill a visible standard input or textarea by its label, aria-label, placeholder, name, or id. It reads the DOM directly without a state summary.
- `await click_selector(selector: str, *, timeout: float = 0.0, visible_only: bool = True)`: Click the first visible CSS match through `evaluate()`. Hidden, disabled, zero-size, and hidden-ancestor matches are skipped. Set `visible_only=False` to use the first DOM match. A zero timeout makes one lookup. A positive finite timeout waits for a match. Contenteditable matches are focused with a trusted mouse click so a following send_keys() types into them. Automatically waits for triggered form-submit or link navigations.
- `await click_selector_and_wait_for_new_tab(selector: str, *, timeout: float = 5.0) -> str`: Click a visible `<a target="_blank">` with CDP mouse input, wait for the new page target to finish loading, and return its full target ID. Set `rel="opener"` when the new page needs `window.opener`. The helper does not switch tabs; call `switch(tab_id=target_id)` and interact immediately in the same call without `wait()`.
- `await fill_selector(selector: str, text: str, *, timeout: float = 0.0)`: Set a standard `<input>` or `<textarea>` with the native value setter. The helper dispatches bubbling `input` and `change` events. Use `input_text()` for rich editors and other controls.
- `await wait_for_selector(selector: str, timeout: float = 10.0)`: Wait for a CSS match and return the match count. The timeout must be positive and finite.

For an `<a>` with `target="_blank"` or a `download` attribute, `click_selector()` uses `click_element(element_id=...)` when the anchor has an id. Use `click_selector_and_wait_for_new_tab()` for a visible blank-target link when you need its target ID. The helper supports links without an id. Use `click_element()` or `click()` for download links. Invalid selectors raise `ValueError`. Missing matches raise `LookupError`. Unsupported anchors raise `TypeError`. A timed-out wait raises `TimeoutError`.


## Navigation

- `await navigate(url: str, new_tab: bool = False)` -- Navigate to a URL. Set new_tab=True to open in a new tab.
- `await go_back()` -- Go back to the previous page in browser history. Returns a status message that includes the final URL. A document traversal waits for load; a same-document traversal waits for its commit.
- `await wait(seconds: float = 3)` -- Fixed sleep, capped at 30 seconds (rarely needed). Do NOT use after `navigate()`, `click_selector()`, `click_text()`, `click_selector_and_wait_for_new_tab()`, `switch()`, or `close()` -- they already wait for readiness. Prefer `wait_for_selector()` or a positive `timeout` on click/fill helpers instead of sleeping.

## Element Interaction

- `await click(index: int)` -- Click an element by its index from browser state. Index must be >= 1. Works for buttons, links, checkboxes, radio buttons. Does NOT work for <select> elements (use select_dropdown instead).
- `await input_text(index: int, text: str, clear: bool = True)` -- Type text into an input field. clear=True (default) clears the field first; clear=False appends.
- `await find_element(role=None, name=None, element_id=None, tag=None, timeout=0.0, poll_interval=0.1)` -- Return the current interactive index for a matching element. It matches by exact element id, accessibility role and name, or tag and name, and returns the first match in selector-map order. The lookup uses `get_browser_state_summary(include_screenshot=False)`. A positive timeout polls until the element appears.
- `await click_element(role=None, name=None, element_id=None, tag=None, timeout=10.0, **click_kwargs)` -- Find an element and click it in one call. The same filters as find_element() apply.
- `await fill_element(text, role=None, name=None, element_id=None, tag=None, timeout=10.0, **input_kwargs)` -- Find an input and type text into it in one call. The same filters as find_element() apply.
- `await scroll(down: bool = True, pages: float = 1.0, index: int | None = None)` -- Scroll the page. down=True scrolls down, down=False scrolls up. pages=0.5 for half page, 1 for full page, 10 for top/bottom. Pass index to scroll within a specific container element.
- `await click_xy(x: float, y: float, button: str = "left", click_count: int = 1)` -- Click a no-index canvas, PDF, embed, or native-rendered target.
- `await hover_xy(x: float, y: float)` -- Move over a no-index canvas, PDF, embed, or native-rendered target.
- `await scroll_xy(x: float, y: float, delta_x: int = 0, delta_y: int = 0)` -- Wheel-scroll a no-index surface. Positive `delta_y` scrolls down and positive `delta_x` scrolls right.
- Use CSS selector helpers first when a stable selector exists. Otherwise prefer indexed actions whenever an index exists. The `*_xy` coordinates are CSS viewport pixels. If `devicePixelRatio` is not 1, divide screenshot coordinates by `window.devicePixelRatio` first.
- `await send_keys(keys: str)` -- Send keyboard keys or shortcuts. Examples: "Escape", "Enter", "PageDown", "Control+o", "Control+a", "ArrowDown".
- `await human_click_text(text)` / `await human_click_selector(selector)` -- Use an opt-in pointer path and press hold when behavioral realism matters more than speed. `await human_type(text, typo_rate=0.0)` types with humanized timing; set `typo_rate` to 0.02 to 0.05 for checked wrong-key and Backspace corrections. Typo mode requires ASCII text and a focused input or textarea.
- `await upload_file(index: int, path: str)` -- Upload a file to a file input element. index is the file input element index, path is the local file path.

## Dropdowns

- `await select_dropdown(index: int, text: str)` -- Select an option in a <select> dropdown by its visible text. text must be the exact option text.
- `await dropdown_options(index: int)` -- Get all available options for a <select> dropdown. Returns the options as text. Call this first to see what options are available.

## Tab Management

- `await get_tabs()` -- Return open tabs with full target_id, url, title, parent_target_id, and active flag. It uses the CDP tab list instead of reading the full DOM.
- `await switch(tab_id: str)` -- Switch to a different browser tab. Pass the full target_id or its 4-character suffix from the browser state tabs list. If a suffix is ambiguous, retry with one of the returned full IDs.
- `await close(tab_id: str)` -- Close a browser tab. Pass the full target_id or its 4-character suffix. Closing an already closed tab is a no-op.

## JavaScript Execution

- `await evaluate(code: str)` -- Execute JavaScript in the browser page context and return the result as a Python object. Single expressions return automatically; multi-statement JS blocks must include an explicit `return` statement (otherwise `evaluate()` returns `None`). Returns Python dicts/lists/primitives directly. Raises EvaluateError on JS errors.
  Example: `data = await evaluate('document.title')` returns the page title string.
  Example: `items = await evaluate('Array.from(document.querySelectorAll(".item")).map(e => e.textContent)')` returns a Python list of strings.

## File Downloads

- `await download_file(url: str, filename: str | None = None)` -- Download a file from a URL using the browser's cookies and session. Returns the absolute path to the downloaded file. Preserves authentication -- uses the browser's JavaScript fetch internally, so cookies and login sessions carry over. Falls back to Python requests if browser fetch fails.
  IMPORTANT: When you need to download a PDF or any file, use download_file() -- do NOT use navigate() for downloads. navigate() opens the PDF in the browser viewer but does not save the file.
  Example: `path = await download_file('https://example.com/report.pdf')`
  Example: `path = await download_file('https://example.com/data', filename='export.csv')`
  After downloading, read PDFs with: `reader = PdfReader(path); text = reader.pages[0].extract_text()`
- `await wait_for_download(timeout: float = 30.0, url: str | None = None, lookback: float = 0.0,
  download_ref: str | None = None)` -- Wait for one download to reach a terminal phase. Start the wait
  before the click so a fast download cannot finish first. Returns a dict with `phase` (`completed`,
  `failed`, or `cancelled`), `path`, `file_size`, `file_type`, `stage`, `error`, and `download_ref`.
  To wait for a
  specific prior outcome, pass its `download_ref`. A reference resolves only in the attached session's
  live download registry; after the session stops or is replaced, read the completed history instead of
  waiting on that reference. Raises TimeoutError with the last observed phase when nothing finishes in
  time. If the download may already have finished, pass `lookback=5` to accept a terminal outcome from
  the last five seconds.
  Example: `waiter = asyncio.create_task(wait_for_download(timeout=30)); await click(12); outcome = await waiter; print(outcome['phase'], outcome['path'])`
  If it failed, `outcome['stage']` names where it stopped and `outcome['error']` says why.
- `download_outcomes()` -- Synchronous. Return recent download attempts, oldest first, with their last phase and terminal detail.
- `download_failures()` -- Synchronous. Return only the attempts that ended in `failed`, with `stage` and `error`.
- `list_downloads()` -- List all files in the downloads directory. Returns a list of absolute file paths.

## Web Search
- `await web_search(query, max_results=5, backend="auto", region="us-en", safe_search="moderate", timelimit=None)` returns dictionaries with `title`, `url`, and `snippet`.
- Snippets are discovery previews. Read the source page before you cite it. The package caps `max_results` at 20.
- `await web_search_and_scrape(query, max_results=5, concurrency=4, format="markdown", ...)` searches, then passes ordered URLs to `scrape_pages`.
- The result has `query`, `web_search_results`, and `page_results` fields.
- Use `engine="http"` to prevent browser fallback. The default `auto` mode can use the browser for pages that need it.

## Scraping

- `await scrape_page(url=None, *, format="markdown", selector=None, wait_for=None, ...)`
  Scrape the current page or a URL without an LLM.
  Formats: `markdown`, `text`, `html`, `links`, and selector `json`.
  `engine="auto"` tries HTTP first and falls back to the browser.
  Use `engine="http"` to forbid a browser and `engine="browser"` to require one.
  `scrape` is an alias for `scrape_page`.
- `await scrape_pages(urls, *, concurrency=4, format="markdown", ...)`
  Scrape many URLs without an LLM. HTTP requests run concurrently up to `concurrency`.
  Browser fallbacks run one at a time because one browser session has one global agent focus.
  Results keep input order and each item has `ok`, `engine_used`, `content`, `error`, and `duration_ms`.
  One URL failure does not abort the batch.

## Task Completion

- `await done(text: str, success: bool = True)` -- Signal that the task is complete. text is the final output/result. success=True if the task completed successfully. Call this only when the task is truly finished.

## Browser State

- `browser` -- The BrowserSession object. Use `state = await browser.get_browser_state_summary()` to get current page state. After the first uncached read on a document, pass `cached=True` for repeat reads; the document identity is validated and stale caches fall back. The state includes:
  - For index-only lookup, `find_element()` and both action helpers read `get_browser_state_summary(include_screenshot=False)`. Use a screenshot only when visual confirmation is part of the task.
  - `state.url` -- current URL
  - `state.title` -- page title
  - `state.tabs` -- list of open tabs (each has .target_id, .url, .title). For switch()/close(), use the last 4 chars of target_id or the full target_id.
  - `state.dom_state.selector_map` -- dict of {index: element} for all interactive elements
- Indexes belong to the latest browser state. `click`, `input_text`, `upload_file`, `dropdown_options`, and `select_dropdown` fail when the index is missing, invalid, or not in the current state. A missing or invalid index raises `ActionReadinessError`; a stale index fails the action with an `element_index_stale` readiness message, surfaced as `RuntimeError` in execute_code. `scroll(index=...)` follows the same rule for a supplied index; its index is optional, and 0 means the whole page. Re-read browser state before retrying
- `evaluate()` can change the DOM without refreshing indexes. Re-read browser state after DOM-changing JavaScript or a navigation
  - Each element has: `.tag_name`, `.attributes` (dict), `.get_all_children_text(max_depth=N)` (text content)

## File System

- `file_system` -- FileSystem object for file operations.

## Libraries (pre-imported)

- `json` -- JSON encoding/decoding
- `asyncio` -- async utilities
- `Path` -- pathlib.Path for file paths
- `csv` -- CSV reading/writing
- `re` -- regular expressions
- `datetime` -- date/time operations
- `requests` -- HTTP requests (synchronous)

## Optional Libraries (available if installed)

- `numpy` / `np` -- numerical computing
- `pandas` / `pd` -- data analysis and DataFrames
- `matplotlib` / `plt` -- plotting and charts
- `BeautifulSoup` / `bs4` -- HTML parsing
- `PdfReader` / `pypdf` -- PDF reading
- `tabulate` -- table formatting

## Typical Workflow

1. Navigate once: `await navigate('https://example.com')`.
2. If stable selectors or visible labels/text are known, act directly in the same call without `wait()` sleeps: `await fill_by_label('Name', 'Alice')`, `await click_text('Next')`, or `await fill_selector('#name', 'Alice')`, `await click_selector('#next')`.
3. If selectors are unknown, call `browser.get_browser_state_summary(include_screenshot=False)` once and read each element's `id` and attributes (an element with `id="name"` is selectable as `#name`), or inspect visible page text with `await evaluate('document.body.innerText')`.
4. Allocate indices only for elements without a usable selector, then use `click(index)` or `input_text(index, 'text')`.
5. Do not call `browser.get_browser_state_summary()` before every action and never insert `await wait(...)` sleeps between actions. DOM serialization and fixed sleeps dominate wasted tool time.
6. Extract data with `evaluate()`, combine cleanup (such as closing tabs) in the same call, and print the result.

## Recovery

If a call fails with a browser connection error, do not replay a page-changing action blindly. A failed action ends with `[code=... retryable=... category=...]`; user-code exceptions do not. The category is `retryable`, `fatal`, `cleanup_unverified`, or `user_action_required`.
Check `browser.lifecycle_snapshot()` for the current state.
Read the `health` key from that snapshot.
`health.phase` is `unknown`, `healthy`, `degraded`, `crashed`, `stopped`, or `failed`.
`health.healthy=true` means setup or focus recovery completed. It does not prove a page can accept commands.
Read `last_focus_recovery_outcome`, `target_crash_count`, and `process_present` before retrying.
`process_present` is `null` when the published root is not bound to the recorded local owner
or when process identity is inconclusive.
This includes remote, stopped, and ambiguous local sessions.
Read the `cdp` key from that snapshot, for example `cdp = browser.lifecycle_snapshot().get('cdp') or {}`.
Read `cdp.get('healthy')`, `cdp.get('phase')`, and `cdp.get('last_error_code')` when present.
`healthy` is the last accepted connect or probe observation while the lifecycle preserves an active health claim.
An inactive snapshot can report `null` and keeps the history fields.
`last_probe_at` tells you whether a probe ran.
`cdp_connected` is only pointer presence.
Root CDP health does not prove a target session, tab, or page can accept commands.
If crash recovery is `pending`, wait for it before starting another recovery.
If recovery `failed`, inspect `focus.last_error` and reset only when no usable target exists.
If `health.phase` is `crashed` or `failed` and no usable target exists,
use `reset_browser` through MCP or `openbrowser-ai daemon reset` through the CLI.
"""
