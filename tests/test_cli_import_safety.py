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


def test_cli_import_does_not_load_the_browser_stack():
    result = _run_python(
        "import sys\n"
        "import openbrowser.cli\n"
        "print('openbrowser.browser' in sys.modules)\n"
        "print('bubus' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "False"], result.stdout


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
        (['config', 'status'], CliMode.CONFIG),
        (['config', '--help'], CliMode.CONFIG),
        (['install', '--help'], CliMode.HELP),
        (['install', '-h'], CliMode.HELP),
        (['install'], CliMode.INSTALL),
        (['init'], CliMode.INIT),
        (['--mcp', '--help'], CliMode.HELP),
        (['--mcp', '-c', '--help'], CliMode.HELP),
        (['--mcp', '--version', '--help'], CliMode.HELP),
        (['--mcp', '--template', '--help'], None),
        (['--template', 'default'], CliMode.TEMPLATE),
        (['--template', 'default', '--help'], CliMode.HELP),
        (['--template', 'default', '-h'], CliMode.HELP),
        (['--template', 'default', '--help', '--mcp'], CliMode.HELP),
        (['--template', '--mcp'], CliMode.TEMPLATE),
        (['--template', '-c'], CliMode.TEMPLATE),
        (['--template', '--help'], None),
        (['--template', '-h'], None),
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
        ([], CliMode.HELP),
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


def test_cli_fast_path_import_skips_typing_collections_glob_and_socket():
    result = _run_python(
        "import sys\n"
        "sys.argv = ['openbrowser-ai', 'daemon', 'list']\n"
        "import openbrowser.cli_entry\n"
        "print('typing' in sys.modules, 'collections.abc' in sys.modules,"
        " 'glob' in sys.modules, 'socket' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False False False False"


@pytest.mark.parametrize(
    'args',
    [
        ['--version'],
        ['daemon', 'list'],
        ['daemon', 'status'],
        ['daemon', 'doctor'],
        ['config', '--help'],
        ['--help'],
    ],
)
def test_cli_fast_path_import_skips_enum(args):
    result = _run_python(
        "import sys\n"
        f"sys.argv = ['openbrowser-ai', *{args!r}]\n"
        "import openbrowser.cli_entry\n"
        "print('enum' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == 'False'


_CLI_MODE_VALUES = {
    'MCP': 'mcp',
    'EXECUTE_CODE': 'execute_code',
    'VERSION': 'version',
    'WEB_SEARCH': 'web_search',
    'SCRAPE': 'scrape',
    'CONFIG': 'config',
    'DAEMON': 'daemon',
    'WARM': 'warm',
    'INSTALL': 'install',
    'INIT': 'init',
    'TEMPLATE': 'template',
    'HELP': 'help',
}


@pytest.mark.parametrize(
    'args',
    [
        ['--version'],
        ['config', '--help'],
        ['daemon', '--help'],
        ['install', '--help'],
        ['--mcp', '--help'],
        ['--help'],
    ],
)
def test_cli_help_and_version_fast_paths_finish_without_enum(args):
    result = _run_python(
        "import contextlib, io, sys\n"
        f"sys.argv = ['openbrowser-ai', *{args!r}]\n"
        "import openbrowser.cli_entry as entry\n"
        "with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):\n"
        "    try:\n"
        "        entry.cli()\n"
        "    except SystemExit:\n"
        "        pass\n"
        "print('enum' in sys.modules, 'typing' in sys.modules,"
        " 'collections.abc' in sys.modules, 'openbrowser.cli' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == 'False False False False'


def test_cli_mode_members_keep_the_enum_surface():
    for name, value in _CLI_MODE_VALUES.items():
        mode = getattr(CliMode, name)
        assert isinstance(mode, str)
        assert isinstance(mode, CliMode)
        assert mode.name == name
        assert mode.value == value
        assert str(mode) == value
        assert repr(mode) == f'<CliMode.{name}: {value!r}>'
        assert mode == value
        assert hash(mode) == hash(value)


def test_cli_mode_members_are_singletons():
    for name in _CLI_MODE_VALUES:
        assert getattr(CliMode, name) is getattr(CliMode, name)
    assert select_cli_mode(['--mcp']) is CliMode.MCP
    assert select_cli_mode(['config', 'status']) is CliMode.CONFIG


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


def test_module_version_fast_path_skips_click_and_config():
    result = _run_python(
        "import runpy, sys\n"
        "sys.argv = ['openbrowser-ai', '--version']\n"
        "try:\n"
        "    runpy.run_module('openbrowser.cli', run_name='__main__')\n"
        "except SystemExit as error:\n"
        "    assert error.code == 0, error.code\n"
        "print('click_imported', 'click' in sys.modules)\n"
        "print('config_imported', 'openbrowser.config' in sys.modules)\n"
        "print('browser_imported', 'openbrowser.browser' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert re.search(r'\d+\.\d+', result.stdout), result.stdout
    assert result.stdout.split()[-6:] == [
        'click_imported',
        'False',
        'config_imported',
        'False',
        'browser_imported',
        'False',
    ], result.stdout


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

def test_daemon_ensure_fast_path_reuses_matching_daemon(monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    calls: list[str] = []

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(
                success=True,
                output='{"profile": {"headless": true}}',
                error=None,
            )

        async def force_stop(self):
            calls.append('force_stop')
            raise AssertionError('matching daemon must not restart')

        async def _start_daemon(self):
            calls.append('start')
            raise AssertionError('matching daemon must not start')

    for key in (
        'OPENBROWSER_USER_DATA_DIR',
        'OPENBROWSER_DAEMON_PROFILE_DIR',
        'OPENBROWSER_SOCKET',
        'OPENBROWSER_DAEMON_PROFILE_ISOLATION',
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, '_load_dotenv_if_present', lambda keys=None: None)
    monkeypatch.setattr(cli_entry, '_daemon_status_probe', lambda: None)
    monkeypatch.setenv('OPENBROWSER_HEADLESS', 'true')
    monkeypatch.setattr(client, 'DaemonClient', FakeClient)
    assert cli_entry._daemon_ensure_fast_path(['openbrowser-ai', 'daemon', 'ensure']) is True
    assert calls == []
    assert 'already matches' in capsys.readouterr().out


def test_daemon_ensure_fast_path_restarts_mismatched_daemon(monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    calls: list[str] = []

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(
                success=True,
                output='{"profile": {"headless": false}}',
                error=None,
            )

        async def force_stop(self):
            calls.append('force_stop')
            return client.DaemonResponse(success=True, output='stopped', error=None)

        async def _start_daemon(self):
            calls.append('start')

    for key in (
        'OPENBROWSER_USER_DATA_DIR',
        'OPENBROWSER_DAEMON_PROFILE_DIR',
        'OPENBROWSER_SOCKET',
        'OPENBROWSER_DAEMON_PROFILE_ISOLATION',
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, '_load_dotenv_if_present', lambda keys=None: None)
    monkeypatch.setattr(cli_entry, '_daemon_status_probe', lambda: None)
    monkeypatch.setenv('OPENBROWSER_HEADLESS', 'true')
    monkeypatch.setattr(client, 'DaemonClient', FakeClient)
    assert cli_entry._daemon_ensure_fast_path(['openbrowser-ai', 'daemon', 'ensure']) is True
    assert calls == ['force_stop', 'start']
    output = capsys.readouterr().out
    assert 'configuration differs; restarting' in output
    assert 'Daemon started' in output


def test_daemon_ensure_fast_path_stops_when_force_stop_fails(monkeypatch, capsys):
    from openbrowser import cli_entry
    from openbrowser.daemon import client

    calls: list[str] = []

    class FakeClient:
        async def status(self):
            return client.DaemonResponse(
                success=True,
                output='{"profile": {"headless": false}}',
                error=None,
            )

        async def force_stop(self):
            calls.append('force_stop')
            return client.DaemonResponse(
                success=False,
                output='',
                error='cleanup failed',
                error_code='browser_cleanup_failed',
                hint='Retry after the browser closes.',
            )

        async def _start_daemon(self):
            calls.append('start')

    for key in (
        'OPENBROWSER_USER_DATA_DIR',
        'OPENBROWSER_DAEMON_PROFILE_DIR',
        'OPENBROWSER_SOCKET',
        'OPENBROWSER_DAEMON_PROFILE_ISOLATION',
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli_entry, '_load_dotenv_if_present', lambda keys=None: None)
    monkeypatch.setattr(cli_entry, '_daemon_status_probe', lambda: None)
    monkeypatch.setenv('OPENBROWSER_HEADLESS', 'true')
    monkeypatch.setattr(client, 'DaemonClient', FakeClient)
    with pytest.raises(SystemExit) as error:
        cli_entry._daemon_ensure_fast_path(['openbrowser-ai', 'daemon', 'ensure'])
    assert error.value.code == 1
    assert calls == ['force_stop']
    stderr = capsys.readouterr().err
    assert 'cleanup failed' in stderr
    assert 'browser_cleanup_failed' in stderr


def test_daemon_ensure_fast_path_declines_other_daemon_commands():
    from openbrowser import cli_entry

    assert cli_entry._daemon_ensure_fast_path(['openbrowser-ai', 'daemon', 'status']) is False
    assert cli_entry._daemon_ensure_fast_path(['openbrowser-ai', 'daemon', 'ensure', '--help']) is False


def test_daemon_help_fast_path_prints_ensure_help_without_starting(monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, '_run_async', lambda _operation: pytest.fail('help must not start'))
    assert cli_entry._daemon_help_fast_path(['openbrowser-ai', 'daemon', 'ensure', '--help']) is True
    output = capsys.readouterr().out
    assert 'Usage: openbrowser-ai daemon ensure' in output
    assert 'Ensure a daemon with the requested configuration' in output
    assert 'Daemon started' not in output


def test_daemon_help_fast_path_prints_daemon_help(monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, '_run_async', lambda _operation: pytest.fail('help must not start'))
    assert cli_entry._daemon_help_fast_path(['openbrowser-ai', 'daemon', '--help']) is True
    output = capsys.readouterr().out
    assert 'Usage: openbrowser-ai daemon <command>' in output
    assert 'ensure' in output
    assert 'force-stop' in output


def test_daemon_help_fast_path_help_wins_over_extra_tokens(monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, '_run_async', lambda _operation: pytest.fail('help must not start'))
    assert cli_entry._daemon_help_fast_path(['openbrowser-ai', 'daemon', '--help', 'extra']) is True
    output = capsys.readouterr().out
    assert 'Usage: openbrowser-ai daemon <command>' in output


def test_daemon_help_fast_path_supports_help_after_options(monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, '_run_async', lambda _operation: pytest.fail('help must not start'))
    assert cli_entry._daemon_help_fast_path(['openbrowser-ai', 'daemon', 'reset', '--prewarm', '--help']) is True
    output = capsys.readouterr().out
    assert 'Usage: openbrowser-ai daemon reset' in output
    assert '--prewarm' in output


def test_daemon_help_fast_path_declines_non_help_commands():
    from openbrowser import cli_entry

    assert cli_entry._daemon_help_fast_path(['openbrowser-ai', 'daemon', 'ensure']) is False
    assert cli_entry._daemon_help_fast_path(['openbrowser-ai', 'daemon', 'status']) is False
    assert cli_entry._daemon_help_fast_path(['openbrowser-ai', 'warm', '--help']) is False


def test_warm_fast_path_prints_help_without_starting(monkeypatch, capsys):
    from openbrowser import cli_entry

    monkeypatch.setattr(cli_entry, '_run_async', lambda _operation: pytest.fail('help must not warm'))
    assert cli_entry._warm_fast_path(['openbrowser-ai', 'warm', '--help']) is True
    output = capsys.readouterr().out
    assert 'Usage: openbrowser-ai warm' in output
    assert 'Start the daemon and browser' in output


def test_warm_fast_path_declines_global_options():
    from openbrowser import cli_entry

    assert cli_entry._warm_fast_path(['openbrowser-ai', '--headless', 'warm']) is False
    assert cli_entry._warm_fast_path(['openbrowser-ai', 'warm', 'extra']) is False


def test_daemon_ensure_fast_path_avoids_full_cli():
    result = _run_python(
        "import os, sys, tempfile\n"
        "work = tempfile.mkdtemp()\n"
        "os.chdir(work)\n"
        "for key in ('OPENBROWSER_USER_DATA_DIR', 'OPENBROWSER_DAEMON_PROFILE_DIR',\n"
        "            'OPENBROWSER_DAEMON_PROFILE_ISOLATION'):\n"
        "    os.environ.pop(key, None)\n"
        "os.environ['OPENBROWSER_SOCKET'] = os.path.join(work, 'missing.sock')\n"
        "os.environ['OPENBROWSER_HEADLESS'] = 'true'\n"
        "from openbrowser.daemon import client\n"
        "class FakeClient:\n"
        "    async def status(self):\n"
        "        return client.DaemonResponse(True, '{\"profile\": {\"headless\": true}}', None)\n"
        "client.DaemonClient = FakeClient\n"
        "sys.argv = ['openbrowser-ai', 'daemon', 'ensure']\n"
        "from openbrowser import cli_entry\n"
        "cli_entry.cli()\n"
        "print('full_cli=' + str('openbrowser.cli' in sys.modules))\n"
    )
    assert result.returncode == 0, result.stderr
    assert 'already matches' in result.stdout
    assert 'full_cli=False' in result.stdout


def test_daemon_ensure_help_avoids_full_cli():
    result = _run_python(
        "import sys\n"
        "sys.argv = ['openbrowser-ai', 'daemon', 'ensure', '--help']\n"
        "from openbrowser import cli_entry\n"
        "cli_entry.cli()\n"
        "print('full_cli=' + str('openbrowser.cli' in sys.modules))\n"
    )
    assert result.returncode == 0, result.stderr
    assert 'Usage: openbrowser-ai daemon ensure' in result.stdout
    assert 'Daemon started' not in result.stdout
    assert 'full_cli=False' in result.stdout


def test_daemon_help_avoids_full_cli():
    result = _run_python(
        "import sys\n"
        "sys.argv = ['openbrowser-ai', 'daemon', '--help']\n"
        "from openbrowser import cli_entry\n"
        "cli_entry.cli()\n"
        "print('full_cli=' + str('openbrowser.cli' in sys.modules))\n"
    )
    assert result.returncode == 0, result.stderr
    assert 'Usage: openbrowser-ai daemon <command>' in result.stdout
    assert 'full_cli=False' in result.stdout


def test_warm_fast_path_avoids_full_cli():
    result = _run_python(
        "import os, sys, tempfile\n"
        "os.chdir(tempfile.mkdtemp())\n"
        "for key in ('OPENBROWSER_HEADLESS', 'OPENBROWSER_USER_DATA_DIR',\n"
        "            'OPENBROWSER_DAEMON_PROFILE_DIR', 'OPENBROWSER_DAEMON_PROFILE_ISOLATION',\n"
        "            'OPENBROWSER_SOCKET'):\n"
        "    os.environ.pop(key, None)\n"
        "from openbrowser.daemon import client, warm\n"
        "class FakeClient:\n"
        "    async def status(self):\n"
        "        return client.DaemonResponse(True, '{}', None)\n"
        "    async def force_stop(self):\n"
        "        raise AssertionError('matching daemon must not restart')\n"
        "async def fake_execute(code):\n"
        "    return client.DaemonResponse(True, 'https://example.test/\\n', None)\n"
        "warm.DaemonClient = FakeClient\n"
        "warm.execute_code_via_daemon = fake_execute\n"
        "sys.argv = ['openbrowser-ai', 'warm']\n"
        "from openbrowser import cli_entry\n"
        "cli_entry.cli()\n"
        "print('full_cli=' + str('openbrowser.cli' in sys.modules))\n"
    )
    assert result.returncode == 0, result.stderr
    assert '"ok": true' in result.stdout
    assert 'https://example.test/' in result.stdout
    assert 'full_cli=False' in result.stdout
