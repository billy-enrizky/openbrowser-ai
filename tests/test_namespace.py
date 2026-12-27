"""Tests for namespace helpers and daemon initialization."""

import logging
import os
import platform
from unittest.mock import patch

from openbrowser.code_use.namespace import _is_expression_source, _prepare_evaluate_code
from openbrowser.daemon import IS_WINDOWS, get_pid_path, get_socket_path
from openbrowser.js_source import (
    _is_declaration_context,
    _is_iife,
    _JsToken,
    _lex_javascript,
    _strip_js_comments,
)

logger = logging.getLogger(__name__)


class TestIsIife:
    """Tests for the IIFE detector used by evaluate_wrapper."""

    def test_detects_function_iife_with_and_without_spacing(self):
        assert _is_iife("(function(){return 1})()")
        assert _is_iife("(function () { return 1 })()")
        assert _is_iife("(async function(){return 1})()")
        assert _is_iife("(async function () {\n  return 1;\n})()")

    def test_detects_arrow_iife_forms(self):
        assert _is_iife("(() => 1)()")
        assert _is_iife("(async () => ({a: 1}))()")
        assert _is_iife("(async()=>{return 1})()")
        assert _is_iife("(x => x + 1)(1)")

    def test_detects_trailing_semicolon_and_whitespace(self):
        assert _is_iife("  (function(){return 1})();  ")

    def test_rejects_non_iife_code(self):
        assert not _is_iife("document.title")
        assert not _is_iife("(a + b)")
        assert not _is_iife("async function f() {}")
        assert not _is_iife("const x = (function(){return 1})()")


class TestStripJsComments:
    """Tests for _strip_js_comments helper function."""

    def test_strip_single_line_comment(self):
        """Removes lines that start with //."""
        code = "// This is a comment\nvar x = 1;"
        result = _strip_js_comments(code)
        assert "This is a comment" not in result
        assert "var x = 1;" in result

    def test_strip_multi_line_comment(self):
        """Removes /* ... */ block comments."""
        code = "var x = 1; /* this is\na comment */ var y = 2;"
        result = _strip_js_comments(code)
        assert "this is" not in result
        assert "var x = 1;" in result
        assert "var y = 2;" in result

    def test_preserves_url_with_double_slash(self):
        """Does not strip // inside URLs or string values."""
        code = 'var url = "https://example.com";'
        result = _strip_js_comments(code)
        assert "https://example.com" in result

    def test_preserves_inline_comment_not_at_start(self):
        """Does not strip // that appears mid-line (not at start)."""
        code = 'var path = "a//b";'
        result = _strip_js_comments(code)
        assert "a//b" in result

    def test_strip_indented_single_line_comment(self):
        """Strips // comments that are indented with whitespace."""
        code = "  // indented comment\nvar x = 1;"
        result = _strip_js_comments(code)
        assert "indented comment" not in result
        assert "var x = 1;" in result

    def test_no_comments(self):
        """No change when there are no comments."""
        code = "var x = 1;\nvar y = 2;"
        result = _strip_js_comments(code)
        assert "var x = 1;" in result
        assert "var y = 2;" in result

    def test_nested_multiline_in_single_line(self):
        """Handles /* */ within a single line."""
        code = "var x = /* inline */ 5;"
        result = _strip_js_comments(code)
        assert "inline" not in result
        assert "var x =" in result
        assert "5;" in result

    def test_mixed_comments(self):
        """Handles mix of single-line and multi-line comments."""
        code = """// top comment
var x = 1;
/* block
   comment */
   // another line comment
var y = 2;"""
        result = _strip_js_comments(code)
        assert "top comment" not in result
        assert "block" not in result
        assert "another line comment" not in result
        assert "var x = 1;" in result
        assert "var y = 2;" in result

    def test_empty_string(self):
        """Empty input returns empty output."""
        assert _strip_js_comments("") == ""


class TestDaemonInit:
    """Tests for openbrowser.daemon.__init__ helpers."""

    def test_get_socket_path_default(self):
        """get_socket_path returns default when env var unset."""
        from openbrowser.daemon import SOCKET_PATH

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENBROWSER_SOCKET", None)
            result = get_socket_path()
            assert result == SOCKET_PATH

    def test_get_socket_path_custom_env(self, tmp_path):
        """get_socket_path respects OPENBROWSER_SOCKET env var."""
        custom = str(tmp_path / "custom.sock")
        with patch.dict(os.environ, {"OPENBROWSER_SOCKET": custom}):
            result = get_socket_path()
            assert str(result) == custom

    def test_get_pid_path_default(self):
        """get_pid_path returns default PID_PATH when no env var."""
        from openbrowser.daemon import PID_PATH

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENBROWSER_SOCKET", None)
            result = get_pid_path()
            assert result == PID_PATH

    def test_get_pid_path_custom_env(self, tmp_path):
        """get_pid_path derives PID path from custom socket path."""
        custom_socket = str(tmp_path / "my_daemon.sock")
        with patch.dict(os.environ, {"OPENBROWSER_SOCKET": custom_socket}):
            result = get_pid_path()
            assert result == tmp_path / "my_daemon.pid"

    def test_is_windows_constant(self):
        """IS_WINDOWS is a boolean reflecting current platform."""
        assert IS_WINDOWS == (platform.system() == "Windows")


class TestJavaScriptAwareRegression:
    """Regression coverage for JavaScript lexical boundaries."""

    def test_iife_detector_rejects_compound_expression(self):
        code = "(function(){ return 1; })() + (function(){ return 2; })()"
        assert not _is_iife(code)

    def test_strip_preserves_comment_markers_in_string_literals(self):
        code = """const single = '/* keep single */';
const double = "// keep double";
const escaped = 'it\\'s /* keep escaped */';"""
        assert _strip_js_comments(code) == code

    def test_strip_preserves_comment_markers_in_template_literals(self):
        code = "const template = `outer /* keep */ ${`inner /* keep */ ${value}`}`;"
        assert _strip_js_comments(code) == code

    def test_strip_preserves_comment_markers_in_regex_literals(self):
        code = "const pattern = /[/* keep regex */]/;"
        assert _strip_js_comments(code) == code

    def test_strip_removes_real_inline_line_comments(self):
        code = "const x = 1; // remove this comment\nconst y = 2;"
        result = _strip_js_comments(code)
        assert "remove this comment" not in result
        assert "const x = 1;" in result
        assert "const y = 2;" in result

    def test_strip_replaces_block_comment_with_token_separator(self):
        assert _strip_js_comments("left/* remove */right") == "left right"


class TestJavaScriptLexerAdditional:
    def test_block_comment_newlines_are_preserved(self):
        assert _strip_js_comments("left/* one\ntwo */right") == "left \nright"

    def test_regex_after_class_declaration_is_preserved(self):
        code = 'class A {}\n/[/* keep */]/.test("/*");'
        assert _strip_js_comments(code) == code

    def test_comment_after_function_expression_division_is_removed(self):
        result = _strip_js_comments("const f = function() {} / 2; /* remove */")
        assert "remove" not in result
        assert "const f = function() {} / 2;" in result


class TestTemplateCommentBoundaries:
    def test_comments_inside_template_substitutions_are_removed(self):
        code = "const t = `value ${1 /* remove */}/* keep raw */`;"
        result = _strip_js_comments(code)
        assert "remove" not in result
        assert "/* keep raw */" in result
        assert "const t = `value ${1" in result


class TestUnterminatedComment:
    def test_unterminated_block_comment_is_not_silently_removed(self):
        code = "1 + 2 /* unterminated"
        assert _strip_js_comments(code) == code


class TestLineTerminators:
    def test_line_comment_stops_at_carriage_return(self):
        result = _strip_js_comments("// remove\rconst x = 1;")
        assert "remove" not in result
        assert "const x = 1;" in result

    def test_line_comment_stops_at_unicode_line_separator(self):
        result = _strip_js_comments("// remove\u2028const x = 1;")
        assert "remove" not in result
        assert "const x = 1;" in result


class TestEvaluateExpressionContinuations:
    def test_not_equal_operators_survive_line_breaks(self):
        for source in ("a\n!= b", "a\n!== b"):
            assert _is_expression_source(source)
            assert "return a" in _prepare_evaluate_code(source)

    def test_member_return_and_throw_are_property_names(self):
        for source in ("obj.return", "obj.throw", "obj.return + 1", "x => x.return"):
            assert _is_expression_source(source)
            assert "return " in _prepare_evaluate_code(source)

    def test_async_expression_continuations_are_not_rejected(self):
        for source in (
            "async\n(1)",
            "async\n+ 1",
            "async\n[0]",
            "async\n.b",
            "async\n? 1 : 2",
            "async\n`tpl`",
            "async\ninstanceof b",
        ):
            assert _is_expression_source(source)

    def test_async_arrow_with_line_break_remains_two_statements(self):
        assert not _is_expression_source("async\nx => x")

    def test_non_function_callables_are_iifes(self):
        assert _is_iife("(obj.method)()")
        assert _is_iife("(functionVar)()")

    def test_comment_prefixed_iifes_are_iifes(self):
        assert _is_iife("/* c */ (function(){ return 1; })()")
        assert _is_iife("// c\n(function(){ return 1; })()")


class _NoSliceList(list):
    def __getitem__(self, key):
        if isinstance(key, slice):
            raise AssertionError("history was copied with a slice")
        return super().__getitem__(key)


class TestLexerScaling:
    def test_declaration_context_uses_constant_time_lookback(self):
        async_token = _JsToken("word", "async", 0, 5)
        semicolon = _JsToken("punct", ";", 0, 1)
        word = _JsToken("word", "value", 0, 5)
        assert _is_declaration_context(_NoSliceList([semicolon, async_token]))
        assert _is_declaration_context(_NoSliceList([async_token]))
        assert not _is_declaration_context(_NoSliceList([word, async_token]))

    def test_repeated_async_declarations_lex_without_history_copies(self):
        source = "async function f(){} " * 2000
        tokens, _ = _lex_javascript(source)
        assert sum(1 for token in tokens if token.value == "function") == 2000

    def test_large_sources_bypass_the_bounded_cache(self):
        _strip_js_comments.cache_clear()
        _strip_js_comments("/*" + "x" * 5000 + "*/")
        assert _strip_js_comments.cache_info().currsize == 0
        _strip_js_comments("/* small */")
        assert _strip_js_comments.cache_info().currsize == 1
        _strip_js_comments.cache_clear()
