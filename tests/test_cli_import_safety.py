"""Import safety and explicit CLI mode selection."""

import os
import re
import subprocess
import sys
from importlib.metadata import EntryPoint, distribution
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from click.testing import CliRunner

from openbrowser.cli import CliMode, main, select_cli_mode
from openbrowser.cli_modes import classify_warm_args

ROOT = Path(__file__).parents[1]


def _run_python(source: str, *, timeout: int = 30) -> subprocess.CompletedProcess:
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
    return subprocess.run(
        [sys.executable, '-c', source],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.parametrize(
    ('args', 'expected'),
    [
        (['--mcp'], CliMode.MCP),
        (['-c', 'print(1)'], CliMode.EXECUTE_CODE),
        (['daemon', 'status'], CliMode.DAEMON),
        (['daemon', 'warm'], CliMode.DAEMON),
        (['warm'], CliMode.WARM),
        (['--proxy-url', 'http://127.0.0.1:9', 'warm'], None),
        (['--headless', 'warm'], None),
        (['web-search', 'query'], CliMode.WEB_SEARCH),
        (['search', 'query'], CliMode.WEB_SEARCH),
        (['scrape', 'https://a.example', '--no-browser'], CliMode.SCRAPE),
        (['scrape', 'https://a.example', '--engine', 'http'], CliMode.SCRAPE),
        (['scrape', 'https://a.example', '--no-browser', '--engine', 'auto'], CliMode.SCRAPE),
        (['scrape', 'https://a.example'], None),
        (['install'], CliMode.INSTALL),
        (['init'], CliMode.INIT),
        (['--template', 'default'], CliMode.TEMPLATE),
        (['-p', 'init'], None),
        (['-p', '--mcp'], None),
        (['-p', 'task', '--mcp'], CliMode.MCP),
        (['--prompt=init'], None),
        (['--prompt', '--template'], None),
        (['--version'], CliMode.VERSION),
        (['--help'], CliMode.HELP),
        (['-h'], CliMode.HELP),
        (['-c', '--help'], CliMode.EXECUTE_CODE),
        (['-p', '--help'], None),
        (['web-search', '--help'], CliMode.WEB_SEARCH),
        ([], None),
    ],
)
def test_select_cli_mode_is_explicit(args, expected):
    assert select_cli_mode(args) is expected


@pytest.mark.parametrize(
    ('args', 'expected'),
    [
        ([], 'run'),
        (['--help'], 'help'),
        (['-h'], 'help'),
        (['--help', 'extra'], 'help'),
        (['--headless'], 'error'),
        (['extra'], 'error'),
    ],
)
def test_classify_warm_args_is_explicit(args, expected):
    assert classify_warm_args(args) == expected


def test_top_level_help_skips_logging_setup():
    from openbrowser import _should_setup_logging

    assert _should_setup_logging(['openbrowser-ai', '--help'], {}) is False
    assert _should_setup_logging(['openbrowser-ai', '-h'], {}) is False
    assert _should_setup_logging(['openbrowser-ai', '-c', '--help'], {}) is False
    assert _should_setup_logging(['openbrowser-ai', '--version'], {}) is False
    assert _should_setup_logging(['python', 'script.py'], {}) is True


def test_top_level_help_does_not_import_logging_config():
    result = _run_python(
        "import os, sys, tempfile\n"
        "os.environ['XDG_CACHE_HOME'] = tempfile.mkdtemp()\n"
        "sys.argv = ['openbrowser-ai', '--help']\n"
        "import openbrowser.cli_entry as entry\n"
        "try:\n"
        "    entry.cli()\n"
        "except SystemExit:\n"
        "    pass\n"
        "print('logging_config' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == 'False'


def test_import_with_mcp_argv_is_side_effect_free():
    result = _run_python(
        "import sys, types\n"
        "fake = types.ModuleType('openbrowser.mcp.server')\n"
        "def fail(): raise RuntimeError('mcp fast path executed')\n"
        "fake.main = fail\n"
        "sys.modules['openbrowser.mcp.server'] = fake\n"
        "sys.argv = ['openbrowser-ai', '--mcp']\n"
        "import openbrowser.cli\n"
        "print('safe')\n"
    )
    assert result.returncode == 0, result.stderr
    assert 'safe' in result.stdout


def test_import_with_execute_argv_does_not_run_code():
    result = _run_python(
        "import sys, types\n"
        "fake = types.ModuleType('openbrowser.daemon.client')\n"
        "def fail(_code): raise RuntimeError('execute fast path executed')\n"
        "fake.execute_code_via_daemon = fail\n"
        "sys.modules['openbrowser.daemon.client'] = fake\n"
        "sys.argv = ['openbrowser-ai', '-c', 'print(999)']\n"
        "import openbrowser.cli\n"
        "print('safe')\n"
    )
    assert result.returncode == 0, result.stderr
    assert 'safe' in result.stdout
    assert '999' not in result.stdout


def test_import_with_init_argv_does_not_run_or_mutate():
    result = _run_python(
        "import sys, types\n"
        "fake = types.ModuleType('openbrowser.init_cmd')\n"
        "fake.INIT_TEMPLATES = {}\n"
        "def fail(): raise RuntimeError('init fast path executed')\n"
        "fake.main = fail\n"
        "sys.modules['openbrowser.init_cmd'] = fake\n"
        "sys.argv = ['openbrowser-ai', 'init']\n"
        "import openbrowser.cli\n"
        "print('argv=' + repr(sys.argv[1:]))\n"
        "print('safe')\n"
    )
    assert result.returncode == 0, result.stderr
    assert "argv=['init']" in result.stdout
    assert 'safe' in result.stdout


@pytest.mark.parametrize('module', ['openbrowser.cli', 'openbrowser.cli_entry'])
def test_version_paths_work_for_module_and_console_wrapper(module):
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
    result = subprocess.run(
        [sys.executable, '-m', module, '--version'],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert re.search(r'\d+\.\d+', result.stdout), result.stdout


@pytest.mark.parametrize('module', ['openbrowser.cli', 'openbrowser.cli_entry'])
def test_help_paths_work_for_module_and_console_wrapper(module):
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
    result = subprocess.run(
        [sys.executable, '-m', module, '--help'],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert 'Usage:' in result.stdout or 'Usage:' in result.stderr


@pytest.mark.parametrize('module', ['openbrowser.cli', 'openbrowser.cli_entry'])
def test_template_generation_creates_the_bundled_default(module, tmp_path):
    output = tmp_path / 'generated.py'
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            module,
            '--template',
            'default',
            '--output',
            str(output),
            '--force',
        ],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert output.exists()
    assert 'Agent' in output.read_text(encoding='utf-8')


@pytest.mark.parametrize('layout', [None, 'pure', 'native'])
def test_installed_console_script_maps_to_cli_entry(monkeypatch, layout):
    manifest_name = 'extra_metadata/openbrowser-native.json'
    if layout is not None:
        names = ['openbrowser-ai-py'] if layout == 'native' else ['openbrowser-ai', 'openbrowser-ai-py']
        metadata = SimpleNamespace(
            entry_points=[
                EntryPoint(name=name, value='openbrowser.cli_entry:cli', group='console_scripts') for name in names
            ],
            read_text=lambda path: '{}' if layout == 'native' and path == manifest_name else None,
        )
        monkeypatch.setattr(sys.modules[__name__], 'distribution', lambda _name: metadata)
    installed = distribution('openbrowser-ai')
    native = installed.read_text(manifest_name) is not None
    expected_names = ['openbrowser-ai-py'] if native else ['openbrowser-ai', 'openbrowser-ai-py']
    scripts = sorted((entry.name, entry.value) for entry in installed.entry_points if entry.group == 'console_scripts')
    assert scripts == [(name, 'openbrowser.cli_entry:cli') for name in expected_names]


def test_prompt_value_init_keeps_prompt_mode(monkeypatch):
    monkeypatch.setattr('openbrowser.cli.Agent', object())
    prompt = AsyncMock()
    with patch('openbrowser.cli.run_prompt_mode', prompt):
        result = CliRunner().invoke(main, ['-p', 'init'])
    assert result.exit_code == 0, result.output
    prompt.assert_awaited_once()
    assert prompt.await_args is not None
    assert prompt.await_args.args[0] == 'init'


def test_prompt_value_mcp_keeps_prompt_mode(monkeypatch):
    monkeypatch.setattr('openbrowser.cli.Agent', object())
    prompt = AsyncMock()
    with patch('openbrowser.cli.run_prompt_mode', prompt):
        result = CliRunner().invoke(main, ['-p', '--mcp'])
    assert result.exit_code == 0, result.output
    prompt.assert_awaited_once()
    assert prompt.await_args is not None
    assert prompt.await_args.args[0] == '--mcp'


def test_version_fast_path_skips_logging_config():
    result = _run_python(
        "import sys, types\n"
        "fake = types.ModuleType('openbrowser.logging_config')\n"
        "def fail(*args, **kwargs): raise RuntimeError('logging config imported')\n"
        "fake.setup_logging = fail\n"
        "sys.modules['openbrowser.logging_config'] = fake\n"
        "sys.argv = ['openbrowser-ai', '--version']\n"
        "import openbrowser.cli_entry as entry\n"
        "entry.cli()\n"
    )
    assert result.returncode == 0, result.stderr
    assert re.search(r'\d+\.\d+', result.stdout), result.stdout


def test_web_search_fast_path_skips_logging_and_browser_stack():
    result = _run_python(
        "import sys, types\n"
        "logging_config = types.ModuleType('openbrowser.logging_config')\n"
        "def fail_logging(*args, **kwargs): raise RuntimeError('logging config imported')\n"
        "logging_config.setup_logging = fail_logging\n"
        "sys.modules['openbrowser.logging_config'] = logging_config\n"
        "browser = types.ModuleType('openbrowser.browser')\n"
        "class Boom:\n"
        "    def __init__(self, *args, **kwargs): raise RuntimeError('browser stack imported')\n"
        "browser.BrowserSession = Boom\n"
        "browser.BrowserProfile = Boom\n"
        "sys.modules['openbrowser.browser'] = browser\n"
        "search = types.ModuleType('openbrowser.web_search')\n"
        "class WebSearchError(RuntimeError): pass\n"
        "class Result:\n"
        "    def as_dict(self): return {'title': 'x', 'url': 'https://x.example/', 'snippet': ''}\n"
        "search.WebSearchError = WebSearchError\n"
        "search.web_search = lambda *args, **kwargs: [Result()]\n"
        "sys.modules['openbrowser.web_search'] = search\n"
        "sys.argv = ['openbrowser-ai', 'web-search', 'query', '--json']\n"
        "import openbrowser.cli_entry as entry\n"
        "entry.cli()\n"
    )
    assert result.returncode == 0, result.stderr
    assert 'https://x.example/' in result.stdout


def test_web_search_table_fast_path_skips_click_and_logging():
    result = _run_python(
        "import sys, types\n"
        "logging_config = types.ModuleType('openbrowser.logging_config')\n"
        "def fail_logging(*args, **kwargs): raise RuntimeError('logging config imported')\n"
        "logging_config.setup_logging = fail_logging\n"
        "sys.modules['openbrowser.logging_config'] = logging_config\n"
        "search = types.ModuleType('openbrowser.web_search')\n"
        "class WebSearchError(RuntimeError): pass\n"
        "class Result:\n"
        "    title = 'Table title'\n"
        "    url = 'https://table.example/'\n"
        "    snippet = 'Table snippet'\n"
        "search.WebSearchError = WebSearchError\n"
        "search.web_search = lambda *args, **kwargs: [Result()]\n"
        "sys.modules['openbrowser.web_search'] = search\n"
        "sys.argv = ['openbrowser-ai', 'web-search', 'query']\n"
        "import openbrowser.cli_entry as entry\n"
        "entry.cli()\n"
        "assert 'openbrowser.cli' not in sys.modules, 'Click tree imported'\n"
    )
    assert result.returncode == 0, result.stderr
    assert 'Table title' in result.stdout
    assert 'https://table.example/' in result.stdout
