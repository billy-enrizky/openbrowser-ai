# tests/test_executor.py
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture
def mock_browser_session():
    session = MagicMock()
    session.start = AsyncMock()
    session.kill = AsyncMock()
    session.reset = AsyncMock()
    session.event_bus = MagicMock()
    session.event_bus.dispatch = AsyncMock()
    session.browser_profile = MagicMock()
    session.browser_profile.downloads_path = '/tmp/test-downloads'
    session.browser_profile.user_data_dir = '/tmp/test-profile'
    return session


@pytest.fixture
def mock_namespace(mock_browser_session):
    """A minimal namespace dict that mimics create_namespace() output."""
    return {
        'browser': mock_browser_session,
        'file_system': None,
        'json': __import__('json'),
        'asyncio': __import__('asyncio'),
    }


@pytest.mark.asyncio
async def test_cancelled_execution_keeps_partial_output(mock_namespace):
    import asyncio
    import io

    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor()
    executor._namespace = dict(mock_namespace)
    buffer = io.StringIO()

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(
            executor.execute(
                "print('kept-before-timeout')\nimport asyncio\nawait asyncio.sleep(30)",
                stdout=buffer,
            ),
            timeout=0.05,
        )

    assert "kept-before-timeout" in buffer.getvalue()


class TestCodeExecutor:
    """Tests for CodeExecutor code wrapping and execution."""

    @pytest.mark.asyncio
    async def test_execute_simple_print(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('print("hello world")')
        assert result.success is True
        assert 'hello world' in result.output

    @pytest.mark.asyncio
    async def test_execute_variable_assignment(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('x = 42')
        assert result.success is True
        assert mock_namespace.get('x') == 42

    @pytest.mark.asyncio
    async def test_execute_variable_persistence(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        await executor.execute('my_var = "persisted"')
        result = await executor.execute('print(my_var)')
        assert result.success is True
        assert 'persisted' in result.output

    @pytest.mark.asyncio
    async def test_execute_error_returns_traceback(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('raise ValueError("test error")')
        assert result.success is False
        assert 'ValueError' in result.output
        assert 'test error' in result.output
        assert 'Source line 1: raise ValueError("test error")' in result.output

    @pytest.mark.asyncio
    async def test_error_source_line_uses_submitted_line_numbers(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('x = 1\ny = 2\nraise ValueError("third")')
        assert result.success is False
        assert 'Source line 3: raise ValueError("third")' in result.output

    @pytest.mark.asyncio
    async def test_nested_error_traceback_shows_user_source(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('def inner():\n    raise RuntimeError("deep")\nawait inner()')
        assert result.success is False
        assert 'Source line 2: raise RuntimeError("deep")' in result.output
        assert 'raise RuntimeError("deep")' in result.output

    @pytest.mark.asyncio
    async def test_error_source_line_redacts_secret_literals(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('token = "supersecret" + missing')
        assert result.success is False
        assert 'Source line 1:' in result.output
        assert 'supersecret' not in result.output
        assert '<redacted>' in result.output

    @pytest.mark.asyncio
    async def test_execute_stop_iteration_gets_a_clear_hint(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('next(iter([]))')

        assert result.success is False
        assert 'StopIteration was raised by the executed code' in result.output
        assert 'next(iterable, None)' in result.output
        assert 'StopIteration' in result.output

    @pytest.mark.asyncio
    async def test_stop_iteration_hint_survives_shadowed_builtins(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute("StopIteration = 1\nRuntimeError = 1\nnext(iter([]))")

        assert result.success is False
        assert 'StopIteration was raised by the executed code' in result.output
        assert 'TypeError' not in result.output

    @pytest.mark.asyncio
    async def test_stop_iteration_hint_survives_shadowing_from_a_previous_run(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace
        await executor.execute('StopIteration = 1\nRuntimeError = 1')

        result = await executor.execute('next(iter([]))')

        assert result.success is False
        assert 'StopIteration was raised by the executed code' in result.output
        assert 'TypeError' not in result.output

    @pytest.mark.asyncio
    async def test_missing_page_title_gets_an_actionable_hint(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        namespace = dict(mock_namespace)

        async def evaluate(code: str):
            return 'Probe Title'

        async def navigate(url: str):
            return None

        namespace['evaluate'] = evaluate
        namespace['navigate'] = navigate
        executor = CodeExecutor()
        executor._namespace = namespace

        result = await executor.execute('await page_title()')

        assert result.success is False
        assert '`page_title` is not defined in the CodeAgent namespace' in result.output
        assert "Suggestion: use `await evaluate('document.title')`" in result.output
        assert result.error == "NameError: name 'page_title' is not defined"
        assert 'Traceback' in result.output

        recovery = await executor.execute('print(await evaluate("document.title"))')
        assert recovery.success is True
        assert 'Probe Title' in recovery.output

    @pytest.mark.asyncio
    async def test_missing_page_text_gets_the_inner_text_suggestion(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        namespace = dict(mock_namespace)

        async def evaluate(code: str):
            return 'Visible text'

        namespace['evaluate'] = evaluate
        executor = CodeExecutor()
        executor._namespace = namespace

        result = await executor.execute('await page_text()')

        assert result.success is False
        assert "Suggestion: use `await evaluate('document.body.innerText')`" in result.output

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('call', 'suggestion'),
        [
            ("await get_url()", "Suggestion: use `await evaluate('location.href')` to read the current URL"),
            ("await page_url()", "Suggestion: use `await evaluate('location.href')` to read the current URL"),
            ("await get_title()", "Suggestion: use `await evaluate('document.title')` to read the page title"),
            (
                "await current_page_title()",
                "Suggestion: use `await evaluate('document.title')` to read the page title",
            ),
            (
                "await get_text()",
                "Suggestion: use `await evaluate('document.body.innerText')` to read visible page text",
            ),
        ],
    )
    async def test_missing_url_title_and_text_helpers_get_suggestions(self, mock_namespace, call, suggestion):
        from openbrowser.code_use.executor import CodeExecutor

        namespace = dict(mock_namespace)

        async def evaluate(code: str):
            return 'probe'

        namespace['evaluate'] = evaluate
        executor = CodeExecutor()
        executor._namespace = namespace

        result = await executor.execute(call)

        assert result.success is False
        assert 'not defined in the CodeAgent namespace' in result.output
        assert suggestion in result.output

    @pytest.mark.asyncio
    async def test_missing_page_gets_a_codeagent_helpers_suggestion(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = dict(mock_namespace)

        result = await executor.execute('await page.title()')

        assert result.success is False
        assert '`page` is not defined in the CodeAgent namespace' in result.output
        assert 'Suggestion: use the CodeAgent helpers, not a Playwright Page' in result.output
        assert 'await page_text()' in result.output

    @pytest.mark.asyncio
    async def test_missing_variable_suggests_a_close_namespace_name(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = dict(mock_namespace)
        await executor.execute('my_variable = 1')

        result = await executor.execute('print(my_varible)')

        assert result.success is False
        assert '`my_variable`' in result.output
        assert 'Close namespace names' in result.output

    @pytest.mark.asyncio
    async def test_unbound_local_error_names_the_assignment_problem(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = dict(mock_namespace)

        result = await executor.execute('def f():\n    print(x)\n    x = 1\nf()')

        assert result.success is False
        assert 'local variable `x` is used before assignment' in result.output
        assert 'not defined in the CodeAgent namespace' not in result.output

    @pytest.mark.asyncio
    async def test_non_name_errors_do_not_get_a_name_hint(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = dict(mock_namespace)

        result = await executor.execute('raise ValueError("test error")')

        assert result.success is False
        assert 'Hint:' not in result.output

    @pytest.mark.asyncio
    async def test_execute_no_output(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('pass')
        assert result.success is True
        assert 'executed successfully' in result.output

    @pytest.mark.asyncio
    async def test_execute_stdout_before_error(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('print("before")\nraise RuntimeError("boom")')
        assert result.success is False
        assert 'before' in result.output
        assert 'RuntimeError' in result.output

    @pytest.mark.asyncio
    async def test_execute_return_value_display(self, mock_namespace):
        """Test that __ob_result__ triggers the return-value display path."""
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor()
        executor._namespace = mock_namespace

        result = await executor.execute('__ob_result__ = {"answer": 42}')
        assert result.success is True
        assert '42' in result.output
        assert 'answer' in result.output

    @pytest.mark.asyncio
    async def test_output_truncation(self, mock_namespace):
        from openbrowser.code_use.executor import CodeExecutor

        executor = CodeExecutor(max_output_chars=100)
        executor._namespace = mock_namespace

        result = await executor.execute('print("x" * 500)')
        assert result.success is True
        assert len(result.output) <= 200  # some overhead for truncation message
        assert 'truncated' in result.output


@pytest.mark.asyncio
async def test_clear_namespace_during_execution_does_not_break_cleanup(mock_namespace):
    import asyncio

    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor()
    namespace = dict(mock_namespace)
    started = asyncio.Event()
    release = asyncio.Event()

    async def pause() -> None:
        started.set()
        await release.wait()

    namespace['pause'] = pause
    executor.set_namespace(namespace)
    task = asyncio.create_task(executor.execute('await pause()'))
    await asyncio.wait_for(started.wait(), timeout=5)
    executor.clear_namespace()
    release.set()
    result = await asyncio.wait_for(task, timeout=5)
    assert result.success is True
    assert '__ob_exec__' not in namespace
    assert executor.namespace is None


@pytest.mark.asyncio
async def test_asyncio_run_inside_execute_code_returns_a_hint(mock_namespace):
    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor()
    executor.set_namespace(dict(mock_namespace))

    result = await executor.execute("import asyncio\nasyncio.run(asyncio.sleep(0))")

    assert result.success is False
    assert "asyncio.run() cannot be called from a running event loop" in result.output
    assert "execute_code already runs in an async context" in result.output
    assert "await main()" in result.output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'code',
    [
        'const tabs = await get_tabs();',
        'let tabs = await get_tabs();',
        'var tabs = await get_tabs();',
        'const pick = (tab) => tab.title;',
        "function click() { return 1; }",
        "async function click() { return 1; }",
        "if (ready) { console.log('hello'); }",
    ],
)
async def test_javascript_in_execute_code_gets_a_python_hint(mock_namespace, code):
    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor()
    executor.set_namespace(dict(mock_namespace))

    result = await executor.execute(code)

    assert result.success is False
    assert 'Hint: execute_code runs Python, not JavaScript.' in result.output
    assert "await evaluate('document.title')" in result.output


@pytest.mark.asyncio
async def test_plain_python_syntax_error_does_not_get_the_javascript_hint(mock_namespace):
    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor()
    executor.set_namespace(dict(mock_namespace))

    result = await executor.execute('def broken(:\n    pass')

    assert result.success is False
    assert 'SyntaxError' in result.error
    assert 'not JavaScript' not in result.output


@pytest.mark.asyncio
async def test_other_runtime_errors_do_not_get_the_asyncio_hint(mock_namespace):
    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor()
    executor.set_namespace(dict(mock_namespace))

    result = await executor.execute("raise RuntimeError('boom')")

    assert result.success is False
    assert "async context" not in result.output


@pytest.mark.asyncio
async def test_stale_frame_value_error_gets_the_frame_hint(mock_namespace):
    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor()
    executor.set_namespace(dict(mock_namespace))

    message = "Frame with ID 'STALE-FRAME-ID' not found in any target"
    result = await executor.execute(f'raise ValueError("{message}")')

    assert result.success is False
    assert 'Hint: the frame ID may be stale.' in result.output
    assert 'browser.get_all_frames()' in result.output
    assert 'browser.cdp_client_for_frame(' in result.output


@pytest.mark.asyncio
async def test_unrelated_value_error_does_not_get_the_frame_hint(mock_namespace):
    from openbrowser.code_use.executor import CodeExecutor

    executor = CodeExecutor()
    executor.set_namespace(dict(mock_namespace))

    result = await executor.execute("raise ValueError('boom')")

    assert result.success is False
    assert 'frame ID may be stale' not in result.output
