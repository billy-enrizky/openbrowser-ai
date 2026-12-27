"""Tests for shared JavaScript source classification."""

from openbrowser.js_source import classify_evaluate_source


class TestClassifyEvaluateSource:
    """The classifier separates arrow functions, IIFEs, and invalid sources."""

    def test_parenthesized_arrow_forms(self):
        for source in (
            "() => document.title",
            "(a, b) => a + b",
            "(x = 3) => x",
            "async () => 42",
            "async (x) => x",
            "() => ({ok: true})",
            "() => { return 1; }",
            "/* lead */ () => document.title",
        ):
            assert classify_evaluate_source(source) == "arrow", source

    def test_single_parameter_arrow_forms(self):
        for source in ("x => x", "async x => x", "x => (() => x)()"):
            assert classify_evaluate_source(source) == "arrow", source

    def test_parenthesized_arrow_expression(self):
        for source in ("((x) => x)", "((async () => 42))"):
            assert classify_evaluate_source(source) == "arrow", source

    def test_iife_forms(self):
        for source in (
            "(() => ({ok: true}))()",
            "( () => document.title )()",
            "(x => x)(5)",
            "(function () { return 1; })()",
            "(async () => 1)()",
            "(obj.method)()",
            "(functionVar)()",
            "(() => ({ok: true}))();",
            "/* lead */ (() => ({ok: true}))()",
            "// lead\n(() => 1)()",
        ):
            assert classify_evaluate_source(source) == "iife", source

    def test_rejects_non_callable_and_compound_sources(self):
        for source in (
            "",
            "   ",
            "document.body.innerText",
            "(document.body.innerText)",
            "(a + b)",
            "(() => 1)() + (() => 2)()",
            "(() => 1).call(null)",
            "(function () { return 1; })",
            "const x = () => 1",
        ):
            assert classify_evaluate_source(source) == "invalid", source

    def test_rejects_malformed_arrow_functions(self):
        for source in (
            "() =>",
            "(x) =>",
            "async () =>",
            "async\n() => 42",
            "(x)\n=> x",
            "() => ; 1",
            "(x) => x, 1",
            "() => 1;",
            "(x) => x;",
            "() => 1; // trailing statement terminator",
        ):
            assert classify_evaluate_source(source) == "invalid", source

    def test_comment_and_literal_boundaries_do_not_confuse_arrows(self):
        for source in (
            "() => `() => fake`",
            "() => /[/* fake */]/.test('() => fake')",
            "() => ({note: '(() => 1)()', text: \"async () => 42\"})",
            "() => (/* comment */ 1)",
        ):
            assert classify_evaluate_source(source) == "arrow", source

    def test_arrow_body_may_contain_an_iife_call(self):
        assert classify_evaluate_source("() => (() => 2)()") == "arrow"
        assert classify_evaluate_source("() => (x => x)(7)") == "arrow"
