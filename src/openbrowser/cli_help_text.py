"""Static Click help snapshots for canonical help-only CLI invocations.

Click wraps help at ``max(min(terminal columns, 80) - 2, 50)`` characters, so
every terminal at least 80 columns wide renders the same 78-column text.
These snapshots let the console and module entries answer canonical help
invocations before importing Click, pydantic, dotenv, asyncio, shutil, or
``openbrowser.cli``. Narrower terminals keep the Click path because the
wrapping depends on their width, and an unsupported Click release keeps the
Click path so the text always matches.
Click 8.5 brackets the optional root command as ``[COMMAND] [ARGS]...``; the
root snapshot follows the installed minor so the fast path matches Click.

Keep ``tests/test_cli_static_help.py`` green: it compares every snapshot with
the live Click output at width 78 and pins the compatible Click range.
"""

from __future__ import annotations

import os
import sys

MIN_TERMINAL_COLUMNS = 80
PROGRAM_NAME = "openbrowser-ai"
HELP_FLAG = "--help"

ROOT_USAGE = "Usage: openbrowser-ai [OPTIONS] COMMAND [ARGS]..."
ROOT_USAGE_OPTIONAL = "Usage: openbrowser-ai [OPTIONS] [COMMAND] [ARGS]..."
ROOT_HELP = f"""\
{ROOT_USAGE}

  OpenBrowser - AI Agent for Web Automation

  Examples:

    openbrowser-ai -p "Search for the latest AI news"
    openbrowser-ai -c "await navigate('https://example.com')"
    openbrowser-ai --mcp
    openbrowser-ai --template default

Options:
  --version                       Print version and exit
  --template [default|advanced|tools]
                                  Generate a template file (default, advanced,
                                  or tools)
  -o, --output PATH               Output file path for template (default:
                                  openbrowser_<template>.py)
  -f, --force                     Overwrite existing files without asking
  --model TEXT                    Model to use (e.g., gpt-5-mini,
                                  claude-4-sonnet, gemini-2.5-flash)
  --debug                         Enable verbose startup logging
  --headless                      Run browser in headless mode
  --window-width INTEGER          Browser window width
  --window-height INTEGER         Browser window height
  --user-data-dir TEXT            Path to Chrome user data directory (e.g.
                                  ~/Library/Application Support/Google/Chrome)
  --profile-directory TEXT        Chrome profile directory name (e.g.
                                  "Default", "Profile 1")
  --cdp-url TEXT                  Connect to existing Chrome via CDP URL (e.g.
                                  http://localhost:9222)
  --render-mode [full|lightweight|no-render]
                                  Rendering policy: full, lightweight, or no-
                                  render.
  --no-render                     Shortcut for --render-mode no-render.
  --text-only                     Block external CSS, images, web fonts,
                                  media, and text tracks. Scripts and
                                  screenshots stay on.
  --no-css / --css                Block or allow external stylesheets.
  --no-images / --images          Block or allow image requests.
  --no-fonts / --fonts            Block or allow web font requests.
  --no-media / --media            Block or allow media and text track
                                  requests.
  --no-scripts / --scripts        Block and disable scripts. Use only for
                                  server-rendered pages.
  --proxy-url TEXT                Proxy server for Chromium traffic (e.g.
                                  http://host:8080 or socks5://host:1080)
  --no-proxy TEXT                 Comma-separated hosts to bypass proxy (e.g.
                                  localhost,127.0.0.1,*.internal)
  --proxy-username TEXT           Proxy auth username
  --proxy-password TEXT           Proxy auth password
  -p, --prompt TEXT               Run a single task in one-shot mode
  --mcp                           Run as MCP server (exposes JSON RPC via
                                  stdin/stdout)
  --help                          Show this message and exit.

Commands:
  attach      Run one Python code block against an existing CDP browser.
  crawl       Crawl same-origin links from URL and return page content.
  init        Generate an openbrowser template file to get started quickly.
  install     Install Chromium browser with system dependencies
  map         List URLs discovered from URL and its sitemap.
  scrape      Scrape one or more URLs without an LLM.
  warm        Start the daemon and browser, then print the current URL as...
  web-search  Run OpenBrowser web search.
"""

ROOT_HELP_OPTIONAL = ROOT_HELP.replace(ROOT_USAGE, ROOT_USAGE_OPTIONAL, 1)

# Root command names in registration order, matching ``openbrowser.cli.main.commands``.
# Click resolves the first positional token against these names, hidden commands
# included, and passes the keys to ``difflib`` for Click 8.4+ suggestions.
ROOT_COMMANDS = (
    "attach",
    "warm",
    "install",
    "web-search",
    "search",
    "scrape",
    "map",
    "crawl",
    "init",
)

MCP_HELP = f"""\
Usage: {PROGRAM_NAME} --mcp

  Run OpenBrowser as a Model Context Protocol server over stdio.

  The MCP client provides the model. No separate OpenAI, OpenBrowser, or MCP
  API key is required.

Transport:
  OPENBROWSER_MCP_TRANSPORT=lean  Lean JSON-RPC stdio transport (default).
  OPENBROWSER_MCP_TRANSPORT=sdk   Official MCP SDK transport. Requires the
                                  mcp extra: pip install "openbrowser-ai[mcp]"

  Invalid values for OPENBROWSER_MCP_TRANSPORT exit with code 2.

Examples:
  {PROGRAM_NAME} --mcp
  OPENBROWSER_MCP_TRANSPORT=sdk {PROGRAM_NAME} --mcp

Run `{PROGRAM_NAME} --help` for all CLI options.
"""

SUBCOMMAND_HELP = {
    "attach": """\
Usage: openbrowser-ai attach [OPTIONS]

  Run one Python code block against an existing CDP browser.

  The command attaches to the first real HTTP(S) page, runs the code in-
  process, and disconnects without killing the external browser or closing its
  page.

Options:
  --cdp-url TEXT              CDP endpoint of an existing Chrome, for example
                              http://localhost:9222  [required]
  -c, --code TEXT             Python code to run with await support
                              [required]
  --timeout FLOAT             Deadline in seconds for attach and execution
                              [default: 110.0]
  --max-output INTEGER RANGE  Max stdout characters; 0 disables the cap.
                              Defaults to OPENBROWSER_MAX_OUTPUT if set, else
                              no cap  [x>=0]
  --help                      Show this message and exit.
""",
    "crawl": """\
Usage: openbrowser-ai crawl [OPTIONS] URL

  Crawl same-origin links from URL and return page content. No browser starts.

Options:
  --max-pages INTEGER RANGE       Maximum pages to fetch.  [default: 10; x>=1]
  --max-depth INTEGER RANGE       Maximum link hops from the start URL.
                                  [default: 2; x>=0]
  --format [markdown|text|html|links]
                                  Output format for each page.  [default:
                                  markdown]
  --selector TEXT                 CSS selector to limit each page output.
  --include TEXT                  Only follow URLs that match this regular
                                  expression.
  --exclude TEXT                  Do not follow URLs that match this regular
                                  expression.
  --concurrency INTEGER RANGE     Maximum concurrent requests per depth level.
                                  [default: 4; x>=1]
  --timeout-ms INTEGER            Per-request timeout in milliseconds.
  -o, --output PATH               Write the JSON result to a file.
  --help                          Show this message and exit.
""",
    "init": """\
Usage: openbrowser-ai [OPTIONS]

  Generate an openbrowser template file to get started quickly.

  Examples:

  # Interactive mode - prompts for template selection
  uvx openbrowser-ai init
  uvx openbrowser-ai init --template

  # Generate default template
  uvx openbrowser-ai init --template default

  # Generate advanced template with custom filename
  uvx openbrowser-ai init --template advanced --output my_script.py

  # List available templates
  uvx openbrowser-ai init --list

Options:
  -t, --template TEXT  Template to use
  -o, --output PATH    Output file path (default: openbrowser_<template>.py)
  -f, --force          Overwrite existing files without asking
  -l, --list           List available templates
  --help               Show this message and exit.
""",
    "install": """\
Usage: openbrowser-ai install [OPTIONS]

  Install Chromium browser with system dependencies

Options:
  --help  Show this message and exit.
""",
    "map": """\
Usage: openbrowser-ai map [OPTIONS] URL

  List URLs discovered from URL and its sitemap. No browser starts.

Options:
  --max-urls INTEGER RANGE  Maximum URLs to return.  [default: 100; x>=1]
  --include TEXT            Only keep URLs that match this regular expression.
  --exclude TEXT            Drop URLs that match this regular expression.
  --no-sitemap              Skip /sitemap.xml discovery and map only links on
                            the page.
  --timeout-ms INTEGER      Per-request timeout in milliseconds.
  -o, --output PATH         Write the JSON result to a file.
  --help                    Show this message and exit.
""",
    "scrape": """\
Usage: openbrowser-ai scrape [OPTIONS] URL...

  Scrape one or more URLs without an LLM.

  Examples:

  # Markdown of a page
  openbrowser-ai scrape https://example.com

  # JSON list from a CSS selector
  openbrowser-ai scrape https://example.com --format json --selector "article"

  # Batch scrape with bounded HTTP concurrency and JSONL output
  openbrowser-ai scrape https://a.example https://b.example --jsonl --concurrency 8

  # Read URLs from a file and write a JSON array
  openbrowser-ai scrape --urls-file urls.txt --output results.json

  # Name the URL with a flag instead of a positional argument
  openbrowser-ai scrape --url https://example.com

Options:
  --url, --urls TEXT              URL to scrape. --urls is an alias.
                                  Repeatable; combines with positional URLs
                                  and --urls-file.
  --urls-file FILE                Read one URL per line from a file. Blank
                                  lines and lines starting with # are ignored.
  --format [markdown|text|html|links|json]
                                  Output format.  [default: markdown]
  --selector TEXT                 CSS selector to limit text, HTML, or JSON
                                  output.
  --engine [auto|http|browser]    Fetch with HTTP first, always use HTTP, or
                                  always use the browser.  [default: auto]
  --no-browser                    Fetch over HTTP only. Does not load Blink or
                                  V8 and never falls back to a browser.
  --wait-for TEXT                 CSS selector to wait for before scraping.
  --wait-until [load|domcontentloaded|networkidle|commit]
                                  Navigation readiness state.  [default:
                                  domcontentloaded]
  --timeout-ms INTEGER            Navigation and selector wait timeout in
                                  milliseconds.
  --extract-links                 Preserve links in markdown output.
  --max-chars INTEGER             Truncate string content to this many
                                  characters.
  --only-main-content             Remove navigation, header, footer, aside,
                                  cookie banners, and ad blocks before
                                  extraction.
  --include-tag TEXT              Keep only the first matching selector.
                                  Repeat to try several selectors.
  --exclude-tag TEXT              Remove matching elements before extraction.
                                  Repeat for several selectors.
  --lightweight                   Disable images, web fonts, GPU acceleration,
                                  and media.
  --render-mode [full|lightweight|no-render]
                                  Rendering policy. Overrides --lightweight.
  --text-only                     Block external CSS, images, web fonts,
                                  media, and text tracks for the browser
                                  fallback.
  --no-css / --css                Block or allow external stylesheets in the
                                  browser fallback.
  --no-images / --images          Block or allow image requests in the browser
                                  fallback.
  --no-fonts / --fonts            Block or allow web font requests in the
                                  browser fallback.
  --no-media / --media            Block or allow media requests in the browser
                                  fallback.
  --concurrency INTEGER RANGE     Maximum concurrent HTTP requests in batch
                                  mode.  [default: 4; x>=1]
  -o, --output PATH               Write the result to a file.
  --force                         Accepted for compatibility. Scrape output
                                  files are overwritten by default.
  --output-format [json|jsonl]    Batch serialization only: a JSON array or
                                  one JSON object per line. For page content,
                                  use --format markdown (the default) or
                                  --format json. A .jsonl output path selects
                                  JSONL.
  --jsonl                         Print one JSON object per line for a batch.
  --json                          Print the full result object as JSON.
  --help                          Show this message and exit.
""",
    "search": """\
Usage: openbrowser-ai search [OPTIONS] QUERY

  Deprecated alias for web-search.

Options:
  --output FILE                   Write OpenBrowser web search output to a
                                  file.
  --urls-only                     Print one OpenBrowser web search result URL
                                  per line.
  --json                          Print a JSON array of OpenBrowser web search
                                  results.
  --timelimit TEXT                Limit OpenBrowser web search results by age,
                                  for example d, w, m, or y.
  --safe-search [on|moderate|off]
                                  Safe search level for OpenBrowser web
                                  search.  [default: moderate]
  --region TEXT                   OpenBrowser web search region.  [default:
                                  us-en]
  --backend TEXT                  DDGS backend or comma-delimited backends for
                                  OpenBrowser web search.  [default: auto]
  --max-results INTEGER RANGE     Maximum OpenBrowser web search results to
                                  return. Values above 20 are capped at 20.
                                  [default: 5; x>=1]
  --help                          Show this message and exit.
""",
    "web-search": """\
Usage: openbrowser-ai web-search [OPTIONS] QUERY

  Run OpenBrowser web search. Read source pages before citing.

Options:
  --output FILE                   Write OpenBrowser web search output to a
                                  file.
  --urls-only                     Print one OpenBrowser web search result URL
                                  per line.
  --json                          Print a JSON array of OpenBrowser web search
                                  results.
  --timelimit TEXT                Limit OpenBrowser web search results by age,
                                  for example d, w, m, or y.
  --safe-search [on|moderate|off]
                                  Safe search level for OpenBrowser web
                                  search.  [default: moderate]
  --region TEXT                   OpenBrowser web search region.  [default:
                                  us-en]
  --backend TEXT                  DDGS backend or comma-delimited backends for
                                  OpenBrowser web search.  [default: auto]
  --max-results INTEGER RANGE     Maximum OpenBrowser web search results to
                                  return. Values above 20 are capped at 20.
                                  [default: 5; x>=1]
  --help                          Show this message and exit.
""",
}


SUPPORTED_CLICK_MINORS = frozenset((8, minor) for minor in range(1, 6))


def _parse_click_major_minor(version: str) -> tuple[int, int] | None:
    parts = version.split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    return int(parts[0]), int(parts[1])


def _click_major_minor() -> tuple[int, int] | None:
    """Return the installed Click major.minor without importing Click."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("click")
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    directories: list[str] = []
    if spec.submodule_search_locations:
        directories = [os.path.dirname(os.path.abspath(location)) for location in spec.submodule_search_locations]
    elif spec.origin:
        directories = [os.path.dirname(os.path.abspath(spec.origin))]
    versions: set[tuple[int, int]] = set()
    for directory in directories:
        try:
            entries = os.listdir(directory)
        except OSError:
            continue
        for entry in entries:
            prefix = "click-"
            suffix = ".dist-info"
            if entry.startswith(prefix) and entry.endswith(suffix):
                version = _parse_click_major_minor(entry[len(prefix) : -len(suffix)])
                if version is not None:
                    versions.add(version)
    if len(versions) == 1:
        return next(iter(versions))
    return None


def click_help_supported(version: tuple[int, int] | None = None) -> bool:
    """Return True when Click's help layout matches the pinned snapshots.

    Click 8.1 through 8.4 render the root usage with ``COMMAND [ARGS]...`` and
    Click 8.5 renders ``[COMMAND] [ARGS]...``. Both are pinned; newer Click
    versions fall back to Click until a snapshot is revalidated.
    """
    if version is None:
        version = _click_major_minor()
    return version in SUPPORTED_CLICK_MINORS


def program_name() -> str | None:
    """Return the usage-line program name Click would print, or None.

    Click prints ``basename(sys.argv[0])`` for a script entry point and a
    ``python -m <module>`` path for module execution. Only the script case is
    answered here; module execution keeps the Click path.
    """
    main = sys.modules.get("__main__")
    if getattr(main, "__package__", None) not in (None, ""):
        return None
    if not sys.argv or not sys.argv[0]:
        return None
    return os.path.basename(sys.argv[0])


def _terminal_columns() -> int:
    """Return ``shutil.get_terminal_size().columns`` without importing shutil."""
    try:
        columns = int(os.environ.get("COLUMNS", ""))
    except ValueError:
        columns = 0
    if columns > 0:
        return columns
    stdout = sys.__stdout__
    if stdout is None:
        return 80
    try:
        columns = os.get_terminal_size(stdout.fileno()).columns
    except (ValueError, OSError):
        return 80
    return columns or 80


def _with_program(text: str, program: str) -> str:
    if program == PROGRAM_NAME:
        return text
    return text.replace(f"Usage: {PROGRAM_NAME}", f"Usage: {program}", 1)


def mcp_help_text(args: list[str], program: str | None = None) -> str | None:
    """Return dedicated MCP transport help for `--mcp --help`, or None.

    Unlike the Click snapshots, the transport help is not Click output: Click
    would print the root help for `--mcp --help`. Module execution therefore
    answers with the canonical program name instead of falling back to Click,
    so `python -m openbrowser.cli_entry --mcp --help` documents the transport
    as well.
    """
    if args != ["--mcp", HELP_FLAG]:
        return None
    if program is None:
        program = program_name() or PROGRAM_NAME
    return _with_program(MCP_HELP, program)


def _static_help_shape(args: list[str]) -> tuple[bool, str | None] | None:
    if not args or (len(args) == 1 and args[0] == HELP_FLAG):
        return True, None
    if len(args) == 2 and args[1] == HELP_FLAG:
        text = SUBCOMMAND_HELP.get(args[0])
        if text is None:
            return None
        return False, text
    return None


def static_help_text(
    args: list[str],
    columns: int | None = None,
    program: str | None = None,
    click_version: tuple[int, int] | None = None,
) -> str | None:
    """Return static help for a canonical help invocation, or None."""
    shape = _static_help_shape(args)
    if shape is None:
        return None
    root, subcommand_help = shape
    if columns is None:
        columns = _terminal_columns()
    if columns < MIN_TERMINAL_COLUMNS:
        return None
    if program is None:
        program = program_name()
        if program is None:
            return None
    if root:
        version = click_version if click_version is not None else _click_major_minor()
        text = ROOT_HELP_OPTIONAL if version is not None and version >= (8, 5) else ROOT_HELP
    else:
        text = subcommand_help
        if text is None:
            return None
    return _with_program(text, program)


def installed_static_help_text(
    args: list[str],
    columns: int | None = None,
    program: str | None = None,
) -> str | None:
    """Return static help only when the installed Click release is pinned."""
    shape = _static_help_shape(args)
    if shape is None:
        return None
    root, subcommand_help = shape
    if columns is None:
        columns = _terminal_columns()
    if columns < MIN_TERMINAL_COLUMNS:
        return None
    if program is None:
        program = program_name()
        if program is None:
            return None
    version = _click_major_minor()
    if version not in SUPPORTED_CLICK_MINORS:
        return None
    if root:
        text = ROOT_HELP_OPTIONAL if version >= (8, 5) else ROOT_HELP
    else:
        text = subcommand_help
        if text is None:
            return None
    return _with_program(text, program)


def unknown_command_text(
    args: list[str],
    program: str | None = None,
    click_version: tuple[int, int] | None = None,
) -> str | None:
    """Return Click's stderr text for an unknown root command, or None.

    Click's root group runs with ``allow_interspersed_args=False``, so option
    parsing stops at the first positional token and the group resolves it as a
    command before it looks at any later token. A plain non-command token with
    an alphanumeric first character therefore always fails with ``UsageError``
    exit code 2, whatever follows it. This reproduces Click's text without
    importing Click: the usage line (8.1-8.4 ``COMMAND [ARGS]...``, 8.5
    ``[COMMAND] [ARGS]...``), the ``Try '... --help' for help.`` hint, and the
    ``No such command 'name'.`` message with Click 8.4+ suggestions.
    """
    if not args:
        return None
    name = args[0]
    if name == "mcp" or name in ROOT_COMMANDS:
        return None
    if name and not name[0].isalnum():
        # Option-like tokens go through Click's parser, which may report a
        # different error such as ``No such option`` or print help.
        return None
    if click_version is None:
        click_version = _click_major_minor()
    if click_version not in SUPPORTED_CLICK_MINORS:
        return None
    if program is None:
        program = program_name()
        if program is None:
            return None
    usage = (ROOT_USAGE_OPTIONAL if click_version >= (8, 5) else ROOT_USAGE).replace(PROGRAM_NAME, program, 1)
    message = f"No such command {name!r}."
    if click_version >= (8, 4) and name:
        from difflib import get_close_matches

        matches = get_close_matches(name, ROOT_COMMANDS)
        if matches:
            possibilities = ", ".join(repr(match) for match in sorted(matches))
            if len(matches) == 1:
                message = f"{message} Did you mean {possibilities}?"
            else:
                message = f"{message} (Did you mean one of: {possibilities}?)"
    return f"{usage}\nTry '{program} --help' for help.\n\nError: {message}\n"


_ROOT_SHORT_FLAGS = frozenset("f")
_ROOT_SHORT_VALUE_OPTIONS = frozenset("op")


def _unknown_short_option(args: list[str]) -> str | None:
    """Return the first unknown root short option in the first argv token.

    Mirrors Click's short-option cluster parsing for the first token: ``-f``
    is a known root flag, ``-o`` and ``-p`` take a value (the rest of the
    token or the next token), and any other character raises ``NoSuchOption``
    for that ``-<char>`` before Click reads later tokens. Tokens that match a
    known root option are left to Click so value errors and prompt handling
    stay unchanged.
    """
    if not args:
        return None
    token = args[0]
    if len(token) < 2 or token[0] != "-" or token[1] == "-":
        return None
    for char in token[1:]:
        if char in _ROOT_SHORT_FLAGS:
            continue
        if char in _ROOT_SHORT_VALUE_OPTIONS:
            return None
        return f"-{char}"
    return None


def unknown_option_text(
    args: list[str],
    program: str | None = None,
    click_version: tuple[int, int] | None = None,
) -> str | None:
    """Return Click's stderr text for an unknown root short option, or None.

    Click's ``OptionParser._match_short_opt`` raises ``NoSuchOption`` for the
    first character of a short-option cluster that is not on the root group
    (``-o``, ``-f``, ``-p``) and never attaches suggestions to short options.
    The text tracks the installed Click minor: 8.1-8.3 ``No such option: -x``,
    8.4+ ``No such option '-x'.``, and 8.5 flips the root usage to
    ``[COMMAND] [ARGS]...``.
    """
    name = _unknown_short_option(args)
    if name is None:
        return None
    if click_version is None:
        click_version = _click_major_minor()
    if click_version not in SUPPORTED_CLICK_MINORS:
        return None
    if program is None:
        program = program_name()
        if program is None:
            return None
    usage = (ROOT_USAGE_OPTIONAL if click_version >= (8, 5) else ROOT_USAGE).replace(PROGRAM_NAME, program, 1)
    message = f"No such option {name!r}." if click_version >= (8, 4) else f"No such option: {name}"
    return f"{usage}\nTry '{program} --help' for help.\n\nError: {message}\n"
