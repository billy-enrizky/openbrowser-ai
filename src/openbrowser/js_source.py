"""JavaScript source classification shared by actor and code-use surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, wraps
from typing import Any, Literal, cast


@dataclass(frozen=True)
class _JsToken:
    """One JavaScript lexical token with source offsets."""

    kind: str
    value: str
    start: int
    end: int


_REGEX_PREFIX_WORDS = frozenset(
    {
        "await",
        "case",
        "delete",
        "do",
        "else",
        "in",
        "instanceof",
        "new",
        "of",
        "return",
        "throw",
        "typeof",
        "void",
        "yield",
    }
)
_CONTROL_PAREN_WORDS = frozenset({"catch", "for", "if", "switch", "while", "with"})
_BLOCK_BRACE_WORDS = frozenset({"do", "else", "finally", "try"})
_STATEMENT_START_WORDS = frozenset(
    {
        "break",
        "class",
        "const",
        "continue",
        "debugger",
        "do",
        "export",
        "for",
        "function",
        "if",
        "import",
        "let",
        "return",
        "switch",
        "throw",
        "try",
        "var",
        "while",
        "with",
    }
)
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_CLOSE_TO_OPEN = {")": "(", "]": "[", "}": "{"}


def _is_identifier_start(char: str) -> bool:
    return char in "_$" or char.isalpha() or ord(char) > 127


def _is_identifier_part(char: str) -> bool:
    return _is_identifier_start(char) or char.isdigit()


def _consume_string(source: str, index: int) -> int:
    quote = source[index]
    index += 1
    while index < len(source):
        char = source[index]
        if char == "\\":
            if source.startswith("\r\n", index + 1):
                index += 3
            else:
                index += 2
        elif char == quote:
            return index + 1
        elif char in "\r\n\u2028\u2029":
            return index
        else:
            index += 1
    return len(source)


def _consume_line_comment(source: str, index: int) -> int:
    index += 2
    while index < len(source) and source[index] not in "\r\n\u2028\u2029":
        index += 1
    return index


def _consume_block_comment(source: str, index: int) -> int:
    end = source.find("*/", index + 2)
    return len(source) if end == -1 else end + 2


def _consume_regex(source: str, index: int) -> int:
    index += 1
    in_character_class = False
    while index < len(source):
        char = source[index]
        if char == "\\":
            index += 2
            continue
        if char in "\r\n\u2028\u2029":
            return index
        if char == "[":
            in_character_class = True
        elif char == "]":
            in_character_class = False
        elif char == "/" and not in_character_class:
            index += 1
            while index < len(source) and _is_identifier_part(source[index]):
                index += 1
            return index
        index += 1
    return len(source)


def _consume_template(source: str, index: int) -> tuple[int, list[_JsToken]]:
    comments: list[_JsToken] = []
    index += 1
    while index < len(source):
        char = source[index]
        if char == "\\":
            index += 2
        elif char == "`":
            return index + 1, comments
        elif char == "$" and index + 1 < len(source) and source[index + 1] == "{":
            inner, index = _lex_javascript(source, index + 2, stop_on_brace=True)
            comments.extend(token for token in inner if token.kind == "comment")
        else:
            index += 1
    return len(source), comments


_MAX_CACHE_SOURCE_CHARS = 4096


def _bounded_source_cache(func):
    """Cache small sources only, so retained memory is bounded by bytes and entries."""
    cached = lru_cache(maxsize=64)(func)

    @wraps(func)
    def wrapper(source, *args, **kwargs):
        if isinstance(source, str) and len(source) > _MAX_CACHE_SOURCE_CHARS:
            return func(source, *args, **kwargs)
        return cached(source, *args, **kwargs)

    wrapper_any = cast(Any, wrapper)
    wrapper_any.cache_clear = cached.cache_clear
    wrapper_any.cache_info = cached.cache_info
    return wrapper


def _is_declaration_context(history: list[_JsToken]) -> bool:
    if history and history[-1].value == "async":
        if len(history) == 1:
            return True
        before = history[-2]
    elif history:
        before = history[-1]
    else:
        return True
    if before.value in {";", "{", "}", ")"}:
        return True
    return bool(before.kind == "word" and before.value in {"default", "do", "else", "export"})


def _lex_javascript(source: str, index: int = 0, stop_on_brace: bool = False) -> tuple[list[_JsToken], int]:
    """Tokenize JavaScript, optionally stopping after one template expression."""
    tokens: list[_JsToken] = []
    history: list[_JsToken] = []
    regex_allowed = True
    pending_control = False
    paren_stack: list[tuple[str, bool]] = []
    brace_stack: list[tuple[bool, bool]] = []
    bracket_depth = 0
    class_pending: list[tuple[int, bool]] = []
    function_pending: list[tuple[int, bool]] = []
    function_brace_pending: bool | None = None

    while index < len(source):
        char = source[index]
        if char.isspace():
            index += 1
            continue
        if char == "/" and index + 1 < len(source) and source[index + 1] == "/":
            end = _consume_line_comment(source, index)
            tokens.append(_JsToken("comment", source[index:end], index, end))
            index = end
            continue
        if char == "/" and index + 1 < len(source) and source[index + 1] == "*":
            end = _consume_block_comment(source, index)
            value = source[index:end]
            terminated = end - index >= 4 and source[end - 2 : end] == "*/"
            kind = "comment" if terminated else "invalid"
            tokens.append(_JsToken(kind, value, index, end))
            index = end
            continue
        if function_brace_pending is not None and char != "{":
            function_brace_pending = None
        if char in "'\"":
            end = _consume_string(source, index)
            token = _JsToken("string", source[index:end], index, end)
            tokens.append(token)
            history.append(token)
            index = end
            regex_allowed = False
            continue
        if char == "`":
            end, inner_comments = _consume_template(source, index)
            token = _JsToken("template", source[index:end], index, end)
            tokens.append(token)
            tokens.extend(inner_comments)
            history.append(token)
            index = end
            regex_allowed = False
            continue
        if char == "/" and regex_allowed:
            end = _consume_regex(source, index)
            token = _JsToken("regex", source[index:end], index, end)
            tokens.append(token)
            history.append(token)
            index = end
            regex_allowed = False
            continue
        if _is_identifier_start(char):
            end = index + 1
            while end < len(source) and _is_identifier_part(source[end]):
                end += 1
            value = source[index:end]
            token = _JsToken("word", value, index, end)
            tokens.append(token)
            depth = len(paren_stack) + bracket_depth + len(brace_stack)
            if value == "class":
                class_pending.append((depth, _is_declaration_context(history)))
            elif value == "function":
                function_pending.append((depth, _is_declaration_context(history)))
            history.append(token)
            if value in _CONTROL_PAREN_WORDS:
                pending_control = True
            elif not (pending_control and value == "await"):
                pending_control = False
            regex_allowed = value in _REGEX_PREFIX_WORDS
            index = end
            continue
        if char.isdigit() or (char == "." and index + 1 < len(source) and source[index + 1].isdigit()):
            end = index + 1
            while end < len(source) and (source[end].isalnum() or source[end] in "._"):
                end += 1
            token = _JsToken("number", source[index:end], index, end)
            tokens.append(token)
            history.append(token)
            regex_allowed = False
            pending_control = False
            index = end
            continue

        punct = char
        for candidate in (
            "!==",
            "===",
            ">>>",
            "...",
            "=>",
            "++",
            "--",
            "!=",
            "==",
            "<=",
            ">=",
            "&&",
            "||",
            "??",
            "+=",
            "-=",
            "*=",
            "/=",
            "%=",
            "&=",
            "|=",
            "^=",
            "**",
            "<<",
            ">>",
            "?.",
        ):
            if source.startswith(candidate, index):
                punct = candidate
                break
        end = index + len(punct)
        token = _JsToken("punct", punct, index, end)
        tokens.append(token)
        history.append(token)
        index = end
        depth = len(paren_stack) + bracket_depth + len(brace_stack)

        if punct == "(":
            if function_pending and function_pending[-1][0] == depth:
                _, declaration = function_pending.pop()
                paren_stack.append(("function", declaration))
            else:
                paren_stack.append(("control" if pending_control else "normal", False))
            pending_control = False
            regex_allowed = True
        elif punct == ")":
            context, declaration = paren_stack.pop() if paren_stack else ("normal", False)
            pending_control = False
            regex_allowed = context == "control"
            if context == "function":
                function_brace_pending = declaration
        elif punct == "[":
            bracket_depth += 1
            pending_control = False
            regex_allowed = True
        elif punct == "]":
            bracket_depth = max(0, bracket_depth - 1)
            pending_control = False
            regex_allowed = False
        elif punct == "{":
            if class_pending and class_pending[-1][0] == depth:
                _, declaration = class_pending.pop()
                context = (True, declaration)
            elif function_brace_pending is not None:
                context = (True, function_brace_pending)
                function_brace_pending = None
            elif len(history) <= 1:
                context = (True, True)
            else:
                previous = history[-2]
                if previous.value == "{":
                    parent = brace_stack[-1] if brace_stack else (True, True)
                    context = (parent[0], parent[0])
                elif previous.value in {"}", ")", ";"}:
                    context = (True, True)
                elif previous.value == "=>":
                    context = (True, False)
                elif previous.kind == "word" and previous.value in _BLOCK_BRACE_WORDS | {"static"}:
                    context = (True, True)
                else:
                    context = (False, False)
            brace_stack.append(context)
            pending_control = False
            regex_allowed = True
        elif punct == "}":
            if stop_on_brace and not brace_stack:
                return tokens, index
            _, regex_after = brace_stack.pop() if brace_stack else (True, True)
            pending_control = False
            regex_allowed = regex_after
        else:
            pending_control = False
            regex_allowed = punct not in {".", "++", "--"}

    return tokens, index


def _significant_js_tokens(source: str) -> list[_JsToken]:
    return [token for token in _lex_javascript(source)[0] if token.kind != "comment"]


@_bounded_source_cache
def _strip_js_comments(source: str) -> str:
    """Remove JavaScript comments without changing literals or token boundaries.

    Comment text is replaced by whitespace. Newlines inside block comments are
    retained because they can trigger automatic semicolon insertion.
    """
    if "//" not in source and "/*" not in source:
        return source
    comments = [token for token in _lex_javascript(source)[0] if token.kind == "comment"]
    if not comments:
        return source
    pieces: list[str] = []
    previous_end = 0
    for comment in comments:
        pieces.append(source[previous_end : comment.start])
        newlines = "".join(char for char in comment.value if char in "\r\n\u2028\u2029")
        pieces.append(" " + newlines)
        previous_end = comment.end
    pieces.append(source[previous_end:])
    return "".join(pieces)


def _matching_js_token(tokens: list[_JsToken], start: int) -> int | None:
    opening = tokens[start].value
    closing = _OPEN_TO_CLOSE[opening]
    depth = 0
    for index in range(start, len(tokens)):
        value = tokens[index].value
        if value == opening:
            depth += 1
        elif value == closing:
            depth -= 1
            if depth == 0:
                return index
    return None


def _is_iife_tokens(tokens: list[_JsToken]) -> bool:
    """Return whether significant tokens form one parenthesized callable followed by a call."""
    trimmed = list(tokens)
    while trimmed and trimmed[-1].value == ";":
        trimmed.pop()
    if len(trimmed) < 4 or trimmed[0].value != "(":
        return False
    callee_end = _matching_js_token(trimmed, 0)
    if callee_end is None or callee_end + 1 >= len(trimmed) or trimmed[callee_end + 1].value != "(":
        return False
    call_end = _matching_js_token(trimmed, callee_end + 1)
    return call_end == len(trimmed) - 1


@_bounded_source_cache
def _is_iife(source: str) -> bool:
    """Return whether source is one parenthesized callable followed by a call."""
    stripped = source.strip()
    if "(" not in stripped or ")" not in stripped:
        return False
    return _is_iife_tokens(_significant_js_tokens(source))


def _has_js_line_break(source: str, left: _JsToken, right: _JsToken) -> bool:
    between = source[left.end : right.start]
    return any(char in between for char in "\r\n\u2028\u2029")


def _is_single_expression_tokens(tokens: list[_JsToken]) -> bool:
    depth = 0
    for token in tokens:
        value = token.value
        if value in _OPEN_TO_CLOSE:
            depth += 1
        elif value in _CLOSE_TO_OPEN:
            if depth == 0:
                return False
            depth -= 1
        elif depth == 0 and value in {",", ";"}:
            return False
    return depth == 0


def _without_enclosing_parentheses(tokens: list[_JsToken]) -> list[_JsToken]:
    while len(tokens) >= 2 and tokens[0].value == "(":
        end = _matching_js_token(tokens, 0)
        if end != len(tokens) - 1:
            break
        tokens = tokens[1:-1]
    return tokens


@_bounded_source_cache
def classify_evaluate_source(source: str) -> Literal["arrow", "iife", "invalid"]:
    """Classify a Page.evaluate source as an arrow function, IIFE, or invalid.

    The classifier uses the same JavaScript lexer as the code-use evaluate wrapper,
    so comments, literals, template substitutions, and regex literals do not create
    false call or arrow boundaries.
    """
    stripped = source.strip()
    if not stripped:
        return "invalid"
    tokens = _significant_js_tokens(stripped)
    if not tokens:
        return "invalid"
    if _is_iife_tokens(tokens):
        return "iife"

    tokens = _without_enclosing_parentheses(tokens)
    if not tokens:
        return "invalid"
    index = 0
    if tokens[0].kind == "word" and tokens[0].value == "async":
        if len(tokens) < 2 or _has_js_line_break(stripped, tokens[0], tokens[1]):
            return "invalid"
        index = 1
    if index >= len(tokens):
        return "invalid"

    if tokens[index].value == "(":
        close = _matching_js_token(tokens, index)
        if close is None or close + 1 >= len(tokens) or tokens[close + 1].value != "=>":
            return "invalid"
        if _has_js_line_break(stripped, tokens[close], tokens[close + 1]):
            return "invalid"
        arrow_index = close + 1
    elif tokens[index].kind == "word":
        if index + 1 >= len(tokens) or tokens[index + 1].value != "=>":
            return "invalid"
        if _has_js_line_break(stripped, tokens[index], tokens[index + 1]):
            return "invalid"
        arrow_index = index + 1
    else:
        return "invalid"

    body = tokens[arrow_index + 1 :]
    if not body:
        return "invalid"
    if body[0].value == "{":
        if _matching_js_token(body, 0) != len(body) - 1:
            return "invalid"
    elif not _is_single_expression_tokens(body):
        return "invalid"
    return "arrow"
