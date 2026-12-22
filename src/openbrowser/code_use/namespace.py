"""Namespace initialization for code-use mode.

This module creates a namespace with all browser tools available as functions,
similar to a Jupyter notebook environment.
"""

import asyncio
import base64
import contextlib
import csv
import datetime
import importlib
import importlib.util
import json
import logging
import math
import re
import sys as _sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import lru_cache, wraps
from inspect import isawaitable, iscoroutinefunction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import unquote, urlparse

from pydantic import ValidationError

from openbrowser.browser import BrowserSession
from openbrowser.browser.navigation import WaitUntil

_LAZY_EXPORTS = frozenset(
    {"BaseChatModel", "CodeAgentTools", "FileSystem", "FileSystemType", "Tools", "_HttpClientOwner", "scrape_http"}
)

if TYPE_CHECKING:
    import openbrowser.code_use.namespace as _namespace_types
    from openbrowser.filesystem.file_system import FileSystem as _FileSystem
    from openbrowser.llm.base import BaseChatModel as BaseChatModel
    from openbrowser.tools.service import Tools as Tools

    FileSystemType = _FileSystem
else:
    for _lazy_export in _LAZY_EXPORTS:
        globals().pop(_lazy_export, None)
    _namespace_types = _sys.modules[__name__]

logger = logging.getLogger(__name__)


class _LazyHttpClientOwner:
    """Defer importing openbrowser.scrape.http until an HTTP scrape actually runs."""

    __slots__ = ("_owner",)

    def __init__(self) -> None:
        self._owner: Any = None

    def get(self, timeout: float) -> Any:
        if self._owner is None:
            from openbrowser.scrape.http import _HttpClientOwner

            self._owner = _HttpClientOwner()
        return self._owner.get(timeout)

    async def close(self) -> None:
        if self._owner is not None:
            await self._owner.close()


def _resolve_scrape_http() -> Callable[..., Any]:
    override = globals().get("scrape_http")
    if override is not None:
        return override
    from openbrowser.scrape.http import scrape_http as impl

    return impl


def _resolve_truncate_scrape_result() -> Callable[..., Any]:
    from openbrowser.scrape.http import _truncate_scrape_result

    return _truncate_scrape_result


def __getattr__(name: str) -> Any:
    if name == "BaseChatModel":
        from openbrowser.llm.base import BaseChatModel as model_cls

        globals()["BaseChatModel"] = model_cls
        return model_cls
    if name == "FileSystemType":
        try:
            from openbrowser.filesystem.file_system import FileSystem as fs_type
        except ImportError:
            fs_type = Any
        globals()["FileSystemType"] = fs_type
        return fs_type
    if name == "scrape_http":
        from openbrowser.scrape.http import scrape_http as impl

        globals()["scrape_http"] = impl
        return impl
    if name == "_HttpClientOwner":
        from openbrowser.scrape.http import _HttpClientOwner as owner_cls

        globals()["_HttpClientOwner"] = owner_cls
        return owner_cls
    if name == "FileSystem":
        try:
            from openbrowser.filesystem.file_system import FileSystem as fs_cls
        except ImportError:
            fs_cls = None
        globals()["FileSystem"] = fs_cls
        return fs_cls
    if name == "CodeAgentTools":
        from openbrowser.tools.service import CodeAgentTools as tools_cls

        globals()["CodeAgentTools"] = tools_cls
        return tools_cls
    if name == "Tools":
        from openbrowser.tools.service import Tools as tools_cls

        globals()["Tools"] = tools_cls
        return tools_cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS)


def _optional_module_available(module_name: str) -> bool:
    """Return whether an optional module can be imported, without importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


class _LazyOptionalBinding:
    """Resolve an optional namespace binding on first attribute access or call.

    The code-use namespace exposes data-science libraries for convenience, but
    most cells never touch them. Importing pandas, numpy, matplotlib, bs4, and
    reportlab eagerly costs several hundred milliseconds on a cold interpreter
    and competes with browser startup for the GIL. This proxy keeps the binding
    visible while deferring the import until the first real use.
    """

    __slots__ = ("_attribute", "_module_name", "_resolved")
    _openbrowser_lazy_binding = True

    def __init__(self, module_name: str, attribute: str | None = None) -> None:
        self._module_name = module_name
        self._attribute = attribute
        self._resolved = None

    def _resolve(self):
        resolved = self._resolved
        if resolved is None:
            module = importlib.import_module(self._module_name)
            resolved = getattr(module, self._attribute) if self._attribute else module
            self._resolved = resolved
        return resolved

    def __getattr__(self, name: str):
        return getattr(self._resolve(), name)

    def __call__(self, *args, **kwargs):
        from typing import Any, cast

        callable_binding = cast(Any, self._resolve())
        return callable_binding(*args, **kwargs)

    def __repr__(self) -> str:
        target = f"{self._module_name}.{self._attribute}" if self._attribute else self._module_name
        return f"<lazy optional binding {target}>"


class _LazyModuleBinding(_LazyOptionalBinding):
    """Lazy module binding that forwards attribute writes to the real module."""

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _LazyOptionalBinding.__slots__:
            object.__setattr__(self, name, value)
            return
        setattr(self._resolve(), name, value)

    def __delattr__(self, name: str) -> None:
        if name in _LazyOptionalBinding.__slots__:
            object.__delattr__(self, name)
            return
        delattr(self._resolve(), name)


requests = _LazyModuleBinding("requests")

# Optional data-science bindings are resolved on first use.
NUMPY_AVAILABLE = _optional_module_available("numpy")
np = _LazyOptionalBinding("numpy") if NUMPY_AVAILABLE else None

PANDAS_AVAILABLE = _optional_module_available("pandas")
pd = _LazyOptionalBinding("pandas") if PANDAS_AVAILABLE else None

MATPLOTLIB_AVAILABLE = _optional_module_available("matplotlib")
plt = _LazyOptionalBinding("matplotlib.pyplot") if MATPLOTLIB_AVAILABLE else None

BS4_AVAILABLE = _optional_module_available("bs4")
BeautifulSoup = _LazyOptionalBinding("bs4", "BeautifulSoup") if BS4_AVAILABLE else None

_PDF_INSTALL_HINT = "pypdf is not installed. Install it with: pip install 'openbrowser-ai[pdf]'"


class _MissingPdfReader:
    """Actionable placeholder when the optional PDF dependency is absent."""

    def __init__(self, *args, **kwargs):
        raise ImportError(_PDF_INSTALL_HINT)


class _MissingPypdfModule:
    """Module-like fallback so ``pypdf.PdfReader`` stays discoverable."""

    def __getattr__(self, name: str):
        if name == "PdfReader":
            return _MissingPdfReader
        raise AttributeError(name)


PYPDF_AVAILABLE = _optional_module_available("pypdf")
if PYPDF_AVAILABLE:
    pypdf = _LazyOptionalBinding("pypdf")  # type: ignore[assignment]
    PdfReader = _LazyOptionalBinding("pypdf", "PdfReader")  # type: ignore[assignment,misc]
else:
    pypdf = _MissingPypdfModule()  # type: ignore[assignment]
    PdfReader = _MissingPdfReader  # type: ignore[assignment,misc]

TABULATE_AVAILABLE = _optional_module_available("tabulate")
tabulate = _LazyOptionalBinding("tabulate", "tabulate") if TABULATE_AVAILABLE else None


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


def _lex_javascript(
    source: str, index: int = 0, stop_on_brace: bool = False
) -> tuple[list[_JsToken], int]:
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
            "!==", "===", ">>>", "...", "=>", "++", "--", "!=", "==", "<=", ">=",
            "&&", "||", "??", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
            "**", "<<", ">>", "?.",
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


@_bounded_source_cache
def _is_iife(source: str) -> bool:
    """Return whether source is one parenthesized callable followed by a call."""
    stripped = source.strip()
    if "(" not in stripped or ")" not in stripped:
        return False
    tokens = _significant_js_tokens(source)
    while tokens and tokens[-1].value == ";":
        tokens.pop()
    if len(tokens) < 4 or tokens[0].value != "(":
        return False
    callee_end = _matching_js_token(tokens, 0)
    if callee_end is None or callee_end + 1 >= len(tokens) or tokens[callee_end + 1].value != "(":
        return False
    call_end = _matching_js_token(tokens, callee_end + 1)
    return call_end == len(tokens) - 1


def _has_js_line_break(source: str, left: _JsToken, right: _JsToken) -> bool:
    between = source[left.end : right.start]
    return any(char in between for char in "\r\n\u2028\u2029")


def _can_end_js_expression(token: _JsToken) -> bool:
    if token.kind in {"number", "string", "template", "regex"}:
        return True
    if token.kind == "word":
        return token.value not in _REGEX_PREFIX_WORDS and token.value not in {
            "class",
            "const",
            "else",
            "function",
            "if",
            "let",
            "return",
            "switch",
            "throw",
            "try",
            "var",
            "while",
        }
    return token.value in {")", "]", "}", "++", "--"}


def _continues_js_expression(token: _JsToken) -> bool:
    if token.kind == "template":
        return True
    if token.kind == "word":
        return token.value in {"in", "instanceof"}
    if token.kind != "punct":
        return False
    return token.value not in {"!", "~", "++", "--", "{", "}"}


@_bounded_source_cache
def _is_expression_source(source: str) -> bool:
    """Return whether source is one expression with optional trailing semicolons."""
    tokens = _significant_js_tokens(source)
    while tokens and tokens[-1].value == ";":
        tokens.pop()
    if not tokens:
        return False

    depth = 0
    for index, token in enumerate(tokens):
        value = token.value
        if value in _OPEN_TO_CLOSE:
            depth += 1
            continue
        if value in _CLOSE_TO_OPEN:
            depth = max(0, depth - 1)
            continue
        if depth != 0:
            continue
        if value == ";":
            return False
        if value in {"return", "throw"} and not (
            index > 0 and tokens[index - 1].value in {".", "?."}
        ):
            return False
        if (
            index
            and _has_js_line_break(source, tokens[index - 1], token)
            and _can_end_js_expression(tokens[index - 1])
            and not _continues_js_expression(token)
        ):
            return False

    first = tokens[0].value
    if first == "function":
        if len(tokens) > 1 and tokens[1].kind == "word":
            return False
        return not (len(tokens) > 2 and tokens[1].value == "*" and tokens[2].kind == "word")
    if first == "async" and len(tokens) > 1 and tokens[1].value == "function":
        index = 2
        if index < len(tokens) and tokens[index].value == "*":
            index += 1
        return not (index < len(tokens) and tokens[index].kind == "word")
    if first == "class":
        return len(tokens) == 1 or tokens[1].kind != "word" or tokens[1].value == "extends"
    if first == "import" and len(tokens) > 1 and tokens[1].value in {".", "("}:
        return True
    if first in _STATEMENT_START_WORDS:
        return False
    if first == "{":
        if len(tokens) > 2 and tokens[1].value == "async" and tokens[2].value == "function":
            return False
        return len(tokens) == 1 or tokens[1].value not in _STATEMENT_START_WORDS
    return True


def _without_enclosing_parentheses(tokens: list[_JsToken]) -> list[_JsToken]:
    while len(tokens) >= 2 and tokens[0].value == "(":
        end = _matching_js_token(tokens, 0)
        if end != len(tokens) - 1:
            break
        tokens = tokens[1:-1]
    return tokens


def _strip_trailing_semicolons(source: str) -> str:
    tokens = _significant_js_tokens(source)
    end = len(source)
    while tokens and tokens[-1].value == ";":
        end = tokens[-1].start
        tokens.pop()
    return source[:end].rstrip()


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


@_bounded_source_cache
def _is_parameterized_function(source: str) -> bool:
    """Return whether source is one function or arrow expression taking one parameter."""
    if not _is_expression_source(source):
        return False
    source = _strip_trailing_semicolons(source)
    tokens = _without_enclosing_parentheses(_significant_js_tokens(source))
    if not tokens:
        return False
    if tokens[0].value == "async" and len(tokens) > 1:
        is_async_form = tokens[1].value in {"function", "("} or (
            tokens[1].kind == "word" and len(tokens) > 2 and tokens[2].value == "=>"
        )
        if is_async_form:
            tokens = tokens[1:]
            if not tokens:
                return False
    if tokens[0].value == "function":
        index = 1
        if index < len(tokens) and tokens[index].value == "*":
            index += 1
        if index < len(tokens) and tokens[index].kind == "word":
            index += 1
        if index + 3 >= len(tokens) or tokens[index].value != "(":
            return False
        if tokens[index + 1].kind != "word" or tokens[index + 2].value != ")" or tokens[index + 3].value != "{":
            return False
        return _matching_js_token(tokens, index + 3) == len(tokens) - 1
    if tokens[0].kind == "word" and len(tokens) >= 3 and tokens[1].value == "=>":
        body = tokens[2:]
    elif (
        len(tokens) >= 5
        and tokens[0].value == "("
        and tokens[1].kind == "word"
        and tokens[2].value == ")"
        and tokens[3].value == "=>"
    ):
        body = tokens[4:]
    else:
        return False
    if not body:
        return False
    if body[0].value == "{":
        return _matching_js_token(body, 0) == len(body) - 1
    return _is_single_expression_tokens(body)


@_bounded_source_cache
def _iife_injection_offset(source: str) -> int | None:
    """Return the body offset for a zero-parameter IIFE that can receive params."""
    if not _is_iife(source):
        return None
    tokens = _significant_js_tokens(source)
    index = 1
    if index < len(tokens) and tokens[index].value == "async":
        index += 1
    if index < len(tokens) and tokens[index].value == "function":
        index += 1
        if index < len(tokens) and tokens[index].value == "*":
            index += 1
        if index < len(tokens) and tokens[index].kind == "word":
            index += 1
        if (
            index + 2 < len(tokens)
            and tokens[index].value == "("
            and tokens[index + 1].value == ")"
            and tokens[index + 2].value == "{"
        ):
            return tokens[index + 2].end
        return None
    if (
        index + 3 < len(tokens)
        and tokens[index].value == "("
        and tokens[index + 1].value == ")"
        and tokens[index + 2].value == "=>"
        and tokens[index + 3].value == "{"
    ):
        return tokens[index + 3].end
    return None


def _prepare_evaluate_code(source: str, variables: dict[str, Any] | None = None) -> str:
    """Wrap JavaScript for evaluate() while preserving expression results.

    Single expressions are returned from the wrapper. Statement blocks keep
    their explicit return controls. Variables are exposed as ``params``.
    """
    source = _strip_js_comments(source)
    stripped = source.strip()
    if variables is None:
        if _is_iife(stripped):
            return source
        if _is_expression_source(stripped):
            return f"(function(){{return {stripped}}})()"
        return f"(function(){{{source}}})()"

    variables_json = json.dumps(variables)
    expression_source = _strip_trailing_semicolons(stripped)
    if _is_parameterized_function(expression_source):
        callee = expression_source if expression_source.startswith("(") else f"({expression_source})"
        return f"(function(){{ const params = {variables_json}; return {callee}(params); }})()"
    if _is_iife(stripped):
        offset = _iife_injection_offset(stripped)
        if offset is not None:
            return f"{stripped[:offset]} const params = {variables_json};{stripped[offset:]}"
        return f"(function(){{ const params = {variables_json}; return {stripped}; }})()"
    if _is_expression_source(stripped):
        return f"(function(){{ const params = {variables_json}; return {stripped}; }})()"
    return f"(function(){{ const params = {variables_json}; {source} }})()"


class EvaluateError(Exception):
    """Special exception raised by evaluate() to stop Python execution immediately."""

    pass


class ElementLookupError(LookupError):
    """A DOM helper could not find a visible element within its timeout."""

    def __init__(
        self,
        helper: str,
        target: str,
        timeout_seconds: float,
        details: str | None = None,
    ) -> None:
        self.helper = helper
        self.target = target
        self.timeout_seconds = timeout_seconds
        self.details = details
        hint = (
            f"Retry with {helper}(..., timeout=5.0) to poll for dynamic elements, "
            "pass exact=False when the visible label is part of a longer row, "
            "or call get_browser_state_summary(include_screenshot=False) to inspect the page."
        )
        message = f"{target} within {timeout_seconds:g} seconds."
        if details:
            message = f"{message} {details}"
        super().__init__(f"{message} {hint}")


def _format_click_text_diagnostics(result: Any) -> str | None:
    """Render the failure-only DOM diagnostics for a click_text lookup."""
    if not isinstance(result, dict):
        return None
    counts = [result.get(key) for key in ("scanned", "related", "visible", "hidden")]
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in counts):
        return None
    scanned, related, visible, hidden = counts
    url = str(result.get("url") or "")[:200]
    title = str(result.get("title") or "")[:120]
    ready = str(result.get("ready") or "")
    parts = [f"Page: {title!r} ({url}, readyState={ready})."]
    parts.append(
        f"Scanned {scanned} controls; {related} contain the query "
        f"({visible} visible, {hidden} hidden)."
    )
    examples = result.get("examples")
    rendered: list[str] = []
    if isinstance(examples, list):
        for item in examples[:4]:
            if not isinstance(item, dict):
                continue
            tag = str(item.get("tag") or "?")[:20]
            role = str(item.get("role") or "")[:20]
            label = str(item.get("label") or "")[:60]
            hidden_reason = item.get("hidden")
            text = f"<{tag}"
            if role:
                text += f" role={role}"
            text += f"> {label!r}"
            if hidden_reason:
                text += f" ({hidden_reason})"
            rendered.append(text)
    if rendered:
        parts.append("Candidates: " + "; ".join(rendered) + ".")
    signals = result.get("signals")
    if isinstance(signals, list) and signals:
        parts.append("Signals: " + ", ".join(str(signal)[:40] for signal in signals[:5]) + ".")
    return " ".join(parts)


async def validate_task_completion(
    task: str,
    output: str | None,
    llm: "_namespace_types.BaseChatModel",
) -> tuple[bool, str]:
    """
    Validate if task is truly complete by asking LLM without system prompt or history.

    Args:
            task: The original task description
            output: The output from the done() call
            llm: The LLM to use for validation

    Returns:
            Tuple of (is_complete, reasoning)
    """
    from openbrowser.llm.messages import UserMessage

    # Build validation prompt
    validation_prompt = f"""You are a task completion validator. Analyze if the agent has truly completed the user's task.

**Original Task:**
{task}

**Agent's Output:**
{output[:100000] if output else "(No output provided)"}

**Your Task:**
Determine if the agent has successfully completed the user's task. Consider:
1. Has the agent delivered what the user requested?
2. If data extraction was requested, is there actual data?
3. If the task is impossible (e.g., localhost website, login required but no credentials), is it truly impossible?
4. Could the agent continue and make meaningful progress?

**Response Format:**
Reasoning: [Your analysis of whether the task is complete]
Verdict: [YES or NO]

YES = Task is complete OR truly impossible to complete
NO = Agent should continue working"""

    try:
        # Call LLM with just the validation prompt (no system prompt, no history)
        response = await llm.ainvoke([UserMessage(content=validation_prompt)])
        response_text = response.completion

        # Parse the response
        reasoning = ""
        verdict = "NO"

        # Extract reasoning and verdict
        lines = response_text.split("\n")
        for line in lines:
            if line.strip().lower().startswith("reasoning:"):
                reasoning = line.split(":", 1)[1].strip()
            elif line.strip().lower().startswith("verdict:"):
                verdict_text = line.split(":", 1)[1].strip().upper()
                if "YES" in verdict_text:
                    verdict = "YES"
                elif "NO" in verdict_text:
                    verdict = "NO"

        # If we couldn't parse, try to find YES/NO in the response
        if not reasoning:
            reasoning = response_text

        is_complete = verdict == "YES"

        logger.info(f"Task validation: {verdict}")
        logger.debug(f"Validation reasoning: {reasoning}")

        return is_complete, reasoning

    except Exception as e:
        logger.warning(f"Failed to validate task completion: {e}")
        # On error, assume the agent knows what they're doing
        return True, f"Validation failed: {e}"


async def evaluate(code: str, browser_session: BrowserSession) -> Any:
    """
    Execute JavaScript code in the browser and return the result.

    Args:
            code: JavaScript code to execute (must be wrapped in IIFE)

    Returns:
            The result of the JavaScript execution

    Raises:
            EvaluateError: If JavaScript execution fails. This stops Python execution immediately.

    Example:
            result = await evaluate('''
            (function(){
                    return Array.from(document.querySelectorAll('.product')).map(p => ({
                            name: p.querySelector('.name').textContent,
                            price: p.querySelector('.price').textContent
                    }))
            })()
            ''')
    """
    # Strip JavaScript comments before CDP evaluation (CDP doesn't support them in all contexts)
    code = _strip_js_comments(code)

    # Fast path: when BrowserSession already holds an active, focused CDP session
    # and get_or_create_cdp_session has not been overridden/mocked, send
    # Runtime.evaluate directly instead of paying a redundant
    # Runtime.runIfWaitingForDebugger round-trip before every expression. If the
    # session turns out to be detached or missing, fall back to full resolution.
    fast_session = None
    if (
        isinstance(browser_session, BrowserSession)
        and type(browser_session).get_or_create_cdp_session is BrowserSession.get_or_create_cdp_session
        and "get_or_create_cdp_session" not in browser_session.__dict__
        and browser_session._cdp_client_root is not None
        and browser_session.agent_focus is not None
    ):
        focus_state = browser_session._focus_state
        focus = browser_session.agent_focus
        if (
            focus_state.phase.value == "focused"
            and focus.target_id == focus_state.target_id
            and focus.session_id == focus_state.session_id
            and focus.cdp_client is browser_session._cdp_client_root
        ):
            fast_session = focus

    if fast_session is not None:
        try:
            result = await fast_session.cdp_client.send.Runtime.evaluate(
                params={"expression": code, "returnByValue": True, "awaitPromise": True},
                session_id=fast_session.session_id,
            )
        except Exception as fast_error:
            if browser_session._is_missing_cdp_session_error(fast_error):
                cdp_session = await browser_session.get_or_create_cdp_session()
                result = None
            else:
                raise EvaluateError(
                    f"Failed to execute JavaScript: {type(fast_error).__name__}: {fast_error}"
                ) from fast_error
    else:
        cdp_session = await browser_session.get_or_create_cdp_session()
        result = None

    try:
        if result is None:
            # Execute JavaScript with proper error handling
            result = await cdp_session.cdp_client.send.Runtime.evaluate(
                params={"expression": code, "returnByValue": True, "awaitPromise": True},
                session_id=cdp_session.session_id,
            )

        # Check for JavaScript execution errors
        if result.get("exceptionDetails"):
            exception = result["exceptionDetails"]
            error_text = exception.get("text", "Unknown error")

            # Try to get more details from the exception
            error_details = []
            if "exception" in exception:
                exc_obj = exception["exception"]
                if "description" in exc_obj:
                    error_details.append(exc_obj["description"])
                elif "value" in exc_obj:
                    error_details.append(str(exc_obj["value"]))

            # Build comprehensive error message with full CDP context
            error_msg = f"JavaScript execution error: {error_text}"
            if error_details:
                error_msg += f"\nDetails: {' | '.join(error_details)}"

            # Raise special exception that will stop Python execution immediately
            raise EvaluateError(error_msg)

        # Get the result data
        result_data = result.get("result", {})

        # Get the actual value
        value = result_data.get("value")

        # Return the value directly
        if value is None:
            return None if "value" in result_data else "undefined"
        elif isinstance(value, (dict, list)):
            # Complex objects - already deserialized by returnByValue
            return value
        else:
            # Primitive values
            return value

    except EvaluateError:
        # Re-raise EvaluateError as-is to stop Python execution
        raise
    except Exception as e:
        # Wrap other exceptions in EvaluateError
        raise EvaluateError(f"Failed to execute JavaScript: {type(e).__name__}: {e}") from e


def create_namespace(
    browser_session: BrowserSession,
    tools: "_namespace_types.Tools | None" = None,
    page_extraction_llm: "_namespace_types.BaseChatModel | None" = None,
    file_system: "_namespace_types.FileSystemType | None" = None,
    available_file_paths: list[str] | None = None,
    sensitive_data: dict[str, str | dict[str, str]] | None = None,
    completion_callback: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """
    Create a namespace with all browser tools available as functions.

    This function creates a dictionary of functions that can be used to interact
    with the browser, similar to a Jupyter notebook environment.

    Args:
            browser_session: The browser session to use
            tools: Optional Tools instance (will create default if not provided)
            page_extraction_llm: Optional LLM for page extraction
            file_system: Optional file system for file operations
            available_file_paths: Optional list of available file paths
            sensitive_data: Optional sensitive data dictionary
            completion_callback: Optional sink for a done action result without an error

    Returns:
            Dictionary containing all available functions and objects

    Example:
            namespace = create_namespace(browser_session)
            await namespace['navigate'](url='https://google.com')
            result = await namespace['evaluate']('document.title')
    """
    if tools is None and "CodeAgentTools" in globals():
        tools = globals()["CodeAgentTools"]()
    lazy_tools_state: dict[str, Any] = {"tools": tools}

    def _get_or_create_tools() -> Any:
        resolved = lazy_tools_state["tools"]
        if resolved is None:
            from openbrowser.tools.service import CodeAgentTools as tools_cls

            resolved = tools_cls()
            lazy_tools_state["tools"] = resolved
        return resolved

    if available_file_paths is None:
        available_file_paths = []

    browser_scrape_lock = asyncio.Lock()
    http_client_owner = _LazyHttpClientOwner()

    namespace: dict[str, Any] = {
        # Core objects
        "browser": browser_session,
        "file_system": file_system,
        # Standard library modules (always available)
        "json": json,
        "asyncio": asyncio,
        "Path": Path,
        "csv": csv,
        "re": re,
        "datetime": datetime,
        "requests": requests,
    }

    # Add optional data science libraries if available
    if NUMPY_AVAILABLE:
        namespace["np"] = np
        namespace["numpy"] = np
    if PANDAS_AVAILABLE:
        namespace["pd"] = pd
        namespace["pandas"] = pd
    if MATPLOTLIB_AVAILABLE:
        namespace["plt"] = plt
        namespace["matplotlib"] = plt
    if BS4_AVAILABLE:
        namespace["BeautifulSoup"] = BeautifulSoup
        namespace["bs4"] = BeautifulSoup
    pdf_reader = PdfReader if PYPDF_AVAILABLE else _MissingPdfReader
    namespace["PdfReader"] = pdf_reader
    namespace["pypdf"] = pypdf if PYPDF_AVAILABLE else _MissingPypdfModule()
    if TABULATE_AVAILABLE:
        namespace["tabulate"] = tabulate

    # Track failed evaluate() calls to detect repeated failed approaches
    if "_evaluate_failures" not in namespace:
        namespace["_evaluate_failures"] = []

    # Add custom evaluate function that returns values directly
    async def evaluate_wrapper(
        code: str | None = None, variables: dict[str, Any] | None = None, *_args: Any, **kwargs: Any
    ) -> Any:
        active_tools = lazy_tools_state["tools"]
        if active_tools is not None:
            resolver = getattr(active_tools.registry, "resolve_availability_page_url", None)
            if iscoroutinefunction(resolver):
                page_url = await resolver("evaluate", browser_session, None)
                checker = getattr(active_tools.registry, "check_action_available", None)
                if callable(checker):
                    checker("evaluate", page_url=page_url, display_name="evaluate")

        # Handle both positional and keyword argument styles
        if code is None:
            # Check if code was passed as keyword arg
            code = kwargs.get("code", kwargs.get("js_code", kwargs.get("expression", "")))
        # Extract variables if passed as kwarg
        if variables is None:
            variables = kwargs.get("variables")

        if not code:
            raise ValueError("No JavaScript code provided to evaluate()")

        # Wrap the submitted code with the same JavaScript lexical rules used
        # by evaluate(), so comments and literals cannot change the wrapper.
        code = _prepare_evaluate_code(code, variables)

        # Execute and track failures
        try:
            result = await evaluate(code, browser_session)
            return result
        except Exception as e:
            # Track errors for pattern detection
            namespace["_evaluate_failures"].append({"error": str(e), "type": "exception"})
            raise

    excluded_actions = getattr(tools.registry, "exclude_actions", None) if tools is not None else None
    if isinstance(excluded_actions, (list, tuple, set, frozenset)) and "evaluate" in excluded_actions:

        async def excluded_evaluate_wrapper(*_args: Any, **_kwargs: Any) -> Any:
            from openbrowser.tools.action_availability import ActionAvailabilityCode, ActionAvailabilityError

            raise ActionAvailabilityError(
                ActionAvailabilityCode.ACTION_EXCLUDED,
                action="evaluate",
            )

        namespace["evaluate"] = excluded_evaluate_wrapper
    else:
        namespace["evaluate"] = evaluate_wrapper

    def validate_selector_input(selector: str, helper_name: str) -> None:
        if not isinstance(selector, str):
            raise TypeError(f"{helper_name}() selector must be a string")
        if not selector.strip():
            raise ValueError(f"{helper_name}() selector must not be empty")

    def validate_selector_timeout(timeout: float, helper_name: str, *, allow_zero: bool) -> float:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise TypeError(f"{helper_name}() timeout must be a number")
        try:
            timeout_seconds = float(timeout)
        except OverflowError as error:
            raise ValueError(f"{helper_name}() timeout must be finite") from error
        if not math.isfinite(timeout_seconds) or timeout_seconds < 0 or (not allow_zero and timeout_seconds == 0):
            constraint = "positive" if not allow_zero else "finite and non-negative"
            raise ValueError(f"{helper_name}() timeout must be {constraint}")
        return timeout_seconds

    async def evaluate_selector_until_match(
        selector: str,
        expression: str,
        timeout: float,  # noqa: ASYNC109 - CSS polling owns the deadline
        helper_name: str,
        *,
        variables: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        first_attempt = True
        while first_attempt or time.monotonic() < deadline:
            first_attempt = False
            result = await namespace["evaluate"](
                expression,
                variables=variables or {"selector": selector},
            )
            if not isinstance(result, dict):
                raise RuntimeError(f"{helper_name}() received an invalid selector result")

            status = result.get("status")
            if status == "invalid":
                message = str(result.get("message") or "the selector is not valid CSS")
                raise ValueError(f"Invalid CSS selector {selector!r} for {helper_name}(): {message}")
            if status == "unsupported":
                message = str(result.get("message") or "the selected element is not supported")
                raise TypeError(f"{helper_name}() cannot use {selector!r}: {message}")
            if status not in ("missing", "matched", "special", "editable"):
                raise RuntimeError(f"{helper_name}() received an unexpected selector status: {status!r}")
            if status != "missing":
                if helper_name != "wait_for_selector" or time.monotonic() <= deadline:
                    return result
                break

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # A 25 ms poll keeps a selector that appears mid-interval from
            # costing up to 100 ms of dead time. Each probe is one evaluate.
            await asyncio.sleep(min(0.025, remaining))

        if helper_name == "wait_for_selector":
            raise TimeoutError(f"No element matches CSS selector {selector!r} within {timeout:g} seconds")
        raise ElementLookupError(
            "click_selector",
            f"No element matches CSS selector {selector!r}",
            timeout_seconds=timeout,
        )

    async def _wait_for_click_navigation(nav_token: Any, timeout_seconds: float = 5.0) -> None:
        """Wait briefly for a non-prevented form submit or link navigation to commit and load."""
        if nav_token is None:
            return
        try:
            before_downloads = {
                str(outcome.get("download_id"))
                for outcome in browser_session.download_outcomes()
                if isinstance(outcome, dict) and outcome.get("download_id") is not None
            }
        except Exception:
            before_downloads = set()
        token_repr = json.dumps(nav_token)
        check_js = (
            f"(function() {{ "
            f'if (window.__obClickNavToken === {token_repr}) return "same"; '
            f'return document.readyState || "loading"; '
            f"}})()"
        )
        loop = asyncio.get_running_loop()
        start = loop.time()
        start_window = start + 0.15
        deadline = start + min(max(timeout_seconds, 2.0), 5.0)
        nav_started = False
        while loop.time() < deadline:
            try:
                outcomes = browser_session.download_outcomes()
            except Exception:
                outcomes = []
            if any(
                isinstance(outcome, dict)
                and outcome.get("download_id") is not None
                and str(outcome.get("download_id")) not in before_downloads
                for outcome in outcomes
            ):
                return
            try:
                state = await namespace["evaluate"](check_js)
            except Exception:
                # Execution context destroyed or detached during navigation commit.
                nav_started = True
                await asyncio.sleep(0.01)
                continue
            if state == "same":
                if not nav_started and loop.time() >= start_window:
                    return
            elif state in ("interactive", "complete"):
                return
            else:
                nav_started = True
            await asyncio.sleep(0.01)

    async def click_selector(
        selector: str,
        *,
        timeout: float = 0.0,  # noqa: ASYNC109 - CSS polling owns the deadline
        visible_only: bool = True,
    ) -> Any:
        """Click the first visible CSS match without reading browser state.

        By default hidden, disabled, zero-size, and hidden-ancestor matches are
        skipped. Set visible_only=False to preserve the legacy first-DOM-match
        behavior. Anchors that open a new tab or download a file use
        click_element() when the anchor has an id. Contenteditable matches are
        focused with a trusted mouse click so a following send_keys() types
        into rich editors such as Draft.js.
        """
        validate_selector_input(selector, "click_selector")
        timeout_seconds = validate_selector_timeout(timeout, "click_selector", allow_zero=True)
        result = await evaluate_selector_until_match(
            selector,
            """(function(params) {
				let candidates;
				try {
					candidates = Array.from(document.querySelectorAll(params.selector));
				} catch (error) {
					return {status: 'invalid', message: error.message};
				}
				if (!candidates.length) return {status: 'missing'};
				let element = candidates[0];
				if (params.visibleOnly) {
					element = candidates.find(candidate => {
						if (candidate.hidden || candidate.disabled) return false;
						if (candidate.closest('[hidden], [aria-hidden="true"]')) return false;
						const style = getComputedStyle(candidate);
						if (style.display === 'none' || style.visibility === 'hidden') return false;
						if (style.visibility === 'collapse') return false;
						const rect = candidate.getBoundingClientRect();
						return rect.width > 0 && rect.height > 0;
					});
					if (!element) return {status: 'missing'};
				}
				if (element.isContentEditable) {
					const rect = element.getBoundingClientRect();
					const x = rect.left + rect.width / 2;
					const y = rect.top + rect.height / 2;
					if (rect.width > 0 && rect.height > 0 &&
						x >= 0 && y >= 0 && x < window.innerWidth && y < window.innerHeight) {
						return {status: 'editable', x, y};
					}
					element.focus();
					return {status: 'matched', focused: true};
				}
				if (element instanceof HTMLAnchorElement &&
					(element.target.trim().toLowerCase() === '_blank' || element.hasAttribute('download'))) {
					return {status: 'special', element_id: element.id || null};
				}
				const form = element.form || element.closest('form');
				const isSubmit = (
					(element instanceof HTMLButtonElement &&
						(element.type || 'submit').toLowerCase() === 'submit' && !!form) ||
					(element instanceof HTMLInputElement &&
						(element.type || '').toLowerCase() === 'submit' && !!form)
				) && (typeof form.checkValidity !== 'function' || form.checkValidity());
				const href = element instanceof HTMLAnchorElement ? (element.getAttribute('href') || '').trim() : '';
				const isNavLink = !!href && !href.startsWith('#') && !href.toLowerCase().startsWith('javascript:');
				let mayNavigate = isSubmit || isNavLink;
				const navToken = mayNavigate
					? (window.__obClickNavToken = (window.__obClickNavToken || 0) + 1)
					: null;
				let clickEvent = null;
				let submitEvent = null;
				const captureClick = e => { clickEvent = e; };
				const captureSubmit = e => { submitEvent = e; };
				if (mayNavigate) {
					window.addEventListener('click', captureClick, true);
					document.addEventListener('submit', captureSubmit, true);
				}
				element.click();
				if (mayNavigate) {
					window.removeEventListener('click', captureClick, true);
					document.removeEventListener('submit', captureSubmit, true);
					const preventedByParent = Boolean(
						(clickEvent && clickEvent.defaultPrevented) ||
						(submitEvent && submitEvent.defaultPrevented)
					);
					if (preventedByParent) {
						mayNavigate = false;
					}
				}
				return mayNavigate ? {status: 'matched', mayNavigate: true, navToken} : {status: 'matched'};

			})""",
            timeout_seconds,
            "click_selector",
            variables={"selector": selector, "visibleOnly": visible_only},
        )
        if result.get("status") == "editable":
            x = result.get("x")
            y = result.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                raise RuntimeError("click_selector() received invalid contenteditable coordinates")
            click_xy_action = namespace.get("click_xy")
            if not callable(click_xy_action):
                raise RuntimeError("click_selector() needs click_xy() for a contenteditable target")
            trusted_click = cast(Callable[..., Awaitable[Any]], click_xy_action)
            await trusted_click(x=float(x), y=float(y))
            return True
        if result.get("status") == "special":
            element_id = result.get("element_id")
            if not isinstance(element_id, str) or not element_id:
                raise RuntimeError(
                    "click_selector() cannot safely handle an anchor that opens a new tab or download without an id. "
                    "Use click_element() or click() so the browser can manage the action."
                )
            click_action = namespace.get("click_element")
            if not callable(click_action):
                raise RuntimeError("click_selector() needs click_element() for this anchor")
            semantic_click = cast(Callable[..., Awaitable[Any]], click_action)
            return await semantic_click(element_id=element_id, timeout=timeout_seconds)
        if result.get("mayNavigate") is True:
            await _wait_for_click_navigation(result.get("navToken"), timeout_seconds=timeout_seconds)
        return True

    async def click_selector_and_wait_for_new_tab(
        selector: str,
        *,
        timeout: float = 5.0,  # noqa: ASYNC109 - target polling owns the deadline
    ) -> str:
        """Click a visible ``target="_blank"`` anchor and return its new page target ID.

        The helper sends CDP mouse input, so the browser handles the click and its
        opener relationship. Use ``rel="opener"`` when the new page needs
        ``window.opener``. The helper does not change agent focus. Call ``switch()``
        with the returned target ID when you need to act in the new tab.
        """
        validate_selector_input(selector, "click_selector_and_wait_for_new_tab")
        timeout_seconds = validate_selector_timeout(
            timeout,
            "click_selector_and_wait_for_new_tab",
            allow_zero=False,
        )
        focus_before_click = browser_session.focus_snapshot()
        source_target_id = focus_before_click.target_id
        if not source_target_id:
            raise RuntimeError("No focused page is available for the popup click")

        result = await evaluate_selector_until_match(
            selector,
            """(function(params) {
				let element;
				try {
					element = document.querySelector(params.selector);
				} catch (error) {
					return {status: 'invalid', message: error.message};
				}
				if (!element) return {status: 'missing'};
				if (!(element instanceof HTMLAnchorElement) ||
					element.target.trim().toLowerCase() !== '_blank' ||
					element.hasAttribute('download')) {
					return {status: 'unsupported', message: 'use a visible target="_blank" anchor'};
				}
				const rect = element.getBoundingClientRect();
				const x = rect.left + rect.width / 2;
				const y = rect.top + rect.height / 2;
				if (rect.width <= 0 || rect.height <= 0 || x < 0 || y < 0 ||
					x >= window.innerWidth || y >= window.innerHeight) {
					return {status: 'unsupported', message: 'the anchor is outside the viewport'};
				}
				const top = document.elementFromPoint(x, y);
				if (!top || (top !== element && !element.contains(top))) {
					return {status: 'unsupported', message: 'the anchor is covered by another element'};
				}
				return {status: 'special', x, y, href: element.getAttribute('href') || ''};
			})""",
            0.0,
            "click_selector_and_wait_for_new_tab",
        )
        raw_href = result.get("href")
        href_str = raw_href.strip() if isinstance(raw_href, str) else ""
        expects_navigation = bool(href_str) and not href_str.lower().startswith(("about:blank", "javascript:", "#"))

        current_focus = browser_session.focus_snapshot()
        if current_focus.target_id != source_target_id or current_focus.generation != focus_before_click.generation:
            raise RuntimeError("Browser focus changed before the popup click")

        cdp_session = await browser_session.get_or_create_cdp_session(
            target_id=source_target_id,
            focus=False,
        )
        if cdp_session.target_id != source_target_id:
            raise RuntimeError("Could not bind the popup click to the focused page")
        current_focus = browser_session.focus_snapshot()
        if current_focus.target_id != source_target_id or current_focus.generation != focus_before_click.generation:
            raise RuntimeError("Browser focus changed before the popup click")

        target_result = await browser_session.cdp_client.send.Target.getTargets()
        target_infos = target_result.get("targetInfos") if isinstance(target_result, dict) else None
        if not isinstance(target_infos, list):
            raise RuntimeError("Could not read browser page targets before the popup click")
        previous_page_ids = {
            info["targetId"]
            for info in target_infos
            if isinstance(info, dict) and info.get("type") == "page" and isinstance(info.get("targetId"), str)
        }
        if source_target_id not in previous_page_ids:
            raise RuntimeError("The focused page is not present in the browser target list")

        session_id = cdp_session.session_id
        cdp_client = cdp_session.cdp_client
        x_value = result.get("x")
        y_value = result.get("y")
        if (
            isinstance(x_value, bool)
            or not isinstance(x_value, (int, float))
            or not math.isfinite(x_value)
            or isinstance(y_value, bool)
            or not isinstance(y_value, (int, float))
            or not math.isfinite(y_value)
        ):
            raise RuntimeError("Selector evaluation returned invalid click coordinates")
        x = float(x_value)
        y = float(y_value)
        from contextlib import nullcontext, suppress
        from uuid import uuid4

        target_wake = asyncio.Event()

        def on_target_attached(event: Any, _session_id: Any = None) -> None:
            info = event.get("targetInfo") if isinstance(event, dict) else None
            if (
                isinstance(info, dict)
                and info.get("type") == "page"
                and isinstance(info.get("targetId"), str)
                and info["targetId"] not in previous_page_ids
            ):
                target_wake.set()

        manager = getattr(browser_session, "_session_manager", None)
        observe = getattr(manager, "observe_target_attached", None)
        observer_scope: Any = (
            observe(f"popup-wake-{uuid4().hex}", on_target_attached) if callable(observe) else nullcontext()
        )
        with observer_scope:
            # Pointer events stay ordered: move, press, release.
            await cdp_client.send.Input.dispatchMouseEvent(
                params={"type": "mouseMoved", "x": x, "y": y},
                session_id=session_id,
            )
            await cdp_client.send.Input.dispatchMouseEvent(
                params={
                    "type": "mousePressed",
                    "x": x,
                    "y": y,
                    "button": "left",
                    "clickCount": 1,
                },
                session_id=session_id,
            )
            release_task = asyncio.create_task(
                cdp_client.send.Input.dispatchMouseEvent(
                    params={
                        "type": "mouseReleased",
                        "x": x,
                        "y": y,
                        "button": "left",
                        "clickCount": 1,
                    },
                    session_id=session_id,
                )
            )
            from openbrowser.browser.humanize import remember_pointer_position

            remember_pointer_position(cdp_session, x, y)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_seconds
            try:
                await asyncio.sleep(0)
                while loop.time() < deadline:
                    # Clear before the authoritative snapshot so events during it are retained.
                    target_wake.clear()
                    remaining = deadline - loop.time()
                    try:
                        target_result = await asyncio.wait_for(
                            browser_session.cdp_client.send.Target.getTargets(),
                            timeout=remaining,
                        )
                    except TimeoutError:
                        break
                    target_infos = target_result.get("targetInfos") if isinstance(target_result, dict) else None
                    if not isinstance(target_infos, list):
                        raise RuntimeError("Could not read browser page targets after the popup click")
                    new_pages = [
                        info
                        for info in target_infos
                        if isinstance(info, dict)
                        and info.get("type") == "page"
                        and isinstance(info.get("targetId"), str)
                        and info["targetId"] not in previous_page_ids
                    ]
                    opener_pages = [info for info in new_pages if info.get("openerId") == source_target_id]
                    candidates = opener_pages or new_pages
                    if len(candidates) == 1:
                        new_target_id = candidates[0]["targetId"]
                        if expects_navigation:
                            # Attach and resume the popup target immediately; Chromium can hold
                            # rel="opener" popup navigation until runIfWaitingForDebugger runs.
                            resumed = False
                            while loop.time() < deadline:
                                try:
                                    new_cdp = await asyncio.wait_for(
                                        browser_session.get_or_create_cdp_session(
                                            target_id=new_target_id,
                                            focus=False,
                                        ),
                                        timeout=max(0.05, deadline - loop.time()),
                                    )
                                    if not resumed:
                                        resumed = True
                                        with contextlib.suppress(Exception):
                                            await asyncio.wait_for(
                                                new_cdp.cdp_client.send.Runtime.runIfWaitingForDebugger(
                                                    session_id=new_cdp.session_id,
                                                ),
                                                timeout=max(0.05, deadline - loop.time()),
                                            )
                                    eval_res = await asyncio.wait_for(
                                        new_cdp.cdp_client.send.Runtime.evaluate(
                                            params={
                                                "expression": (
                                                    '({url: location.href || "", state: document.readyState || ""})'
                                                ),
                                                "returnByValue": True,
                                            },
                                            session_id=new_cdp.session_id,
                                        ),
                                        timeout=max(0.05, deadline - loop.time()),
                                    )
                                    val = (
                                        eval_res.get("result", {}).get("value") if isinstance(eval_res, dict) else None
                                    )
                                    if (
                                        isinstance(val, dict)
                                        and str(val.get("url") or "").strip() not in ("", "about:blank")
                                        and val.get("state") in ("interactive", "complete")
                                    ):
                                        break
                                except Exception:
                                    pass
                                remaining = deadline - loop.time()
                                if remaining <= 0:
                                    break
                                await asyncio.sleep(min(0.002, remaining))
                        return new_target_id
                    if len(candidates) > 1:
                        raise RuntimeError("The click opened more than one new page target")
                    remaining = deadline - loop.time()
                    if remaining > 0:
                        # Events are only an early-wake hint. Poll after at most 5 ms
                        # even if an attach event is lost or the manager is rebound.
                        if callable(observe):
                            with suppress(TimeoutError):
                                await asyncio.wait_for(target_wake.wait(), timeout=min(0.005, remaining))
                        else:
                            await asyncio.sleep(min(0.005, remaining))
                raise TimeoutError(f"No new page target appeared within {timeout_seconds:g} seconds after the click")
            finally:
                if not release_task.done():
                    release_task.cancel()
                await asyncio.gather(release_task, return_exceptions=True)

    async def fill_selector(selector: str, text: str, *, timeout: float = 0.0) -> bool:  # noqa: ASYNC109 - CSS polling owns the deadline
        """Set a standard input value and dispatch bubbling input and change events.

        This fast path supports HTMLInputElement and HTMLTextAreaElement. Use
        input_text() for rich editors and controls that need indexed interaction.
        """
        validate_selector_input(selector, "fill_selector")
        if not isinstance(text, str):
            raise TypeError("fill_selector() text must be a string")
        timeout_seconds = validate_selector_timeout(timeout, "fill_selector", allow_zero=True)
        result = await evaluate_selector_until_match(
            selector,
            """(function(params) {
				let element;
				try {
					element = document.querySelector(params.selector);
				} catch (error) {
					return {status: 'invalid', message: error.message};
				}
				if (!element) return {status: 'missing'};
				if (!(element instanceof HTMLInputElement || element instanceof HTMLTextAreaElement)) {
					return {status: 'unsupported', message: 'use a standard input or textarea'};
				}
				const nonTextInputTypes = [
					'button', 'checkbox', 'file', 'hidden', 'image', 'radio', 'reset', 'submit'
				];
				if (element instanceof HTMLInputElement && nonTextInputTypes.includes(element.type)) {
					return {status: 'unsupported', message: 'use an indexed helper for this input type'};
				}
				const prototype = element instanceof HTMLTextAreaElement
					? HTMLTextAreaElement.prototype
					: HTMLInputElement.prototype;
				const setter = Object.getOwnPropertyDescriptor(prototype, 'value')?.set;
				if (!setter) return {status: 'unsupported', message: 'the native value setter is unavailable'};
				setter.call(element, params.text);
				element.dispatchEvent(new Event('input', {bubbles: true}));
				element.dispatchEvent(new Event('change', {bubbles: true}));
				return {status: 'matched'};
			})""",
            timeout_seconds,
            "fill_selector",
            variables={"selector": selector, "text": text},
        )
        if result.get("status") != "matched":
            raise RuntimeError("fill_selector() received an unexpected selector result")
        return True

    _reset_browser_lock = asyncio.Lock()

    async def reset_browser() -> str:
        """Restart the local browser with the same profile and keep this program running.

        The session object stays the same, so every other namespace function and
        any bound tools reference the restarted browser. Variables defined
        earlier in this program persist.
        """
        profile = getattr(browser_session, "browser_profile", None)
        if profile is not None and not getattr(profile, "is_local", True):
            raise RuntimeError("reset_browser is only available for local browser sessions")
        if _reset_browser_lock.locked():
            raise RuntimeError("reset_browser is already running")
        async with _reset_browser_lock:
            try:
                await browser_session.kill()
                await browser_session.start()
            except Exception as error:
                raise RuntimeError(f"reset_browser failed: {type(error).__name__}: {error}") from error
        return "Browser restarted with the same profile"

    async def detect_captcha() -> dict[str, Any]:
        """Detect a CAPTCHA widget and return a typed challenge state.

        Returns {"state": "absent" | "needs_human" | "solved", "present": bool, "solved": bool, "providers": [...]}.
        Detection only; solving stays with a human or a provider the user chooses.
        """
        from openbrowser.browser.captcha import (
            CAPTCHA_PROBE_JS,
            detect_captcha_in_frames,
            normalize_captcha_result,
        )

        try:
            result = await detect_captcha_in_frames(browser_session)
        except Exception:
            logger.debug("frame-aware CAPTCHA detection failed; falling back to the focused document", exc_info=True)
            result = await evaluate(CAPTCHA_PROBE_JS, browser_session)
        return normalize_captcha_result(result)

    async def wait_for_captcha(
        timeout: float = 30.0,  # noqa: ASYNC109 - polling owns the deadline
        poll: float = 0.5,
        wait_for_present: bool = False,
    ) -> dict[str, Any]:
        """Wait for a human or an external solve to clear the challenge.

        Returns the last detected state. A timeout returns the last observed state,
        which is ``needs_human`` for a visible challenge and ``absent`` when none was
        found. Set ``wait_for_present=True`` when the widget can load after the
        first probe; it returns as soon as the widget appears.
        """
        from openbrowser.browser.captcha import wait_for_captcha_state

        return await wait_for_captcha_state(
            detect_captcha, timeout=timeout, poll=poll, wait_for_present=wait_for_present
        )

    async def solve_captcha(
        provider: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109 - bounded polling owns the deadline
        poll: float = 2.0,
        action: str | None = None,
        return_token: bool = False,
        audio_fallback: bool | None = None,
    ) -> dict[str, Any]:
        """Solve a detected CAPTCHA through a local solver or a provider.

        Uses OPENBROWSER_CAPTCHA_PROVIDER (interactive, 2captcha, capsolver, or
        audio). The interactive path clicks reCAPTCHA v2, hCaptcha, and managed
        Turnstile checkboxes with trusted CDP input, waits for the response
        token, and needs no key. When the checkbox opens a visual reCAPTCHA
        challenge, it falls back to the audio challenge by default when the
        captcha-audio extra is installed and returns the audio result with
        fallback_from="interactive"; pass audio_fallback=False to keep the
        typed captcha_interactive_challenge error instead. The 2captcha and capsolver paths require
        OPENBROWSER_CAPTCHA_API_KEY and
        inject the returned token into the page response field. The audio path
        solves reCAPTCHA v2 audio challenges and requires the captcha-audio extra.
        It uses local faster-whisper by default. Set
        OPENBROWSER_CAPTCHA_ASR_PROVIDER=groq and GROQ_API_KEY only when an explicit
        remote Whisper backend is wanted. The provider default deadline is 120
        seconds and the audio default is 90 seconds, which stays under the daemon
        execution timeout. Without a provider or key the provider path returns a
        typed captcha_solver_not_configured error and sends no network request.
        """
        from openbrowser.browser.captcha_audio import is_audio_provider, solve_recaptcha_audio
        from openbrowser.browser.captcha_interactive import (
            interactive_provider_selected,
            solve_captcha_interactive,
        )

        if interactive_provider_selected(provider):
            return await solve_captcha_interactive(
                detect_captcha,
                browser_session=browser_session,
                timeout=30.0 if timeout is None else timeout,
                poll=min(max(poll, 0.05), 1.0),
                audio_fallback=True if audio_fallback is None else audio_fallback,
                audio_timeout=min(90.0, max(1.0, 120.0 if timeout is None else timeout)),
            )

        if is_audio_provider(provider):
            return await solve_recaptcha_audio(
                detect_captcha,
                browser_session=browser_session,
                timeout=90.0 if timeout is None else timeout,
                poll=min(max(poll, 0.2), 1.0),
            )

        from openbrowser.browser.captcha_solver import (
            inject_captcha_solution,
            solve_captcha_state,
        )

        page_url = str(await evaluate("location.href", browser_session))

        async def inject(values: dict[str, str], fields: tuple[str, ...], detail: dict[str, Any]) -> dict[str, Any]:
            return await inject_captcha_solution(
                browser_session,
                values,
                fields,
                detail,
                page_url=page_url,
            )

        return await solve_captcha_state(
            detect_captcha,
            inject,
            page_url=page_url,
            provider=provider,
            timeout=120.0 if timeout is None else timeout,
            poll=poll,
            action=action,
            return_token=return_token,
        )

    async def solve_image_text(
        image: str,
        provider: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109 - bounded polling owns the deadline
        poll: float = 2.0,
    ) -> dict[str, Any]:
        """Solve an image-to-text CAPTCHA from a base64 image or data URL.

        Use this only for an authorized challenge when the caller already holds
        the image, for example from ``evaluate`` on a captcha image element. It
        accepts OPENBROWSER_CAPTCHA_PROVIDER=local for offline OCR (install
        ddddocr separately; no key), or 2captcha or capsolver with
        OPENBROWSER_CAPTCHA_API_KEY. It creates at most one provider task per
        call, returns the recognized ``text`` on success, and returns a typed
        ``captcha_*`` error instead of raising. The image body is never logged.
        Fill the challenge input yourself with the returned text.
        """
        from openbrowser.browser.captcha_solver import solve_image_text as solve

        return await solve(
            image,
            provider=provider,
            timeout=120.0 if timeout is None else timeout,
            poll=poll,
        )

    async def wait_for_selector(selector: str, timeout: float = 10.0) -> int:  # noqa: ASYNC109 - CSS polling owns the deadline
        """Wait for a CSS match and return the number of matching elements."""
        validate_selector_input(selector, "wait_for_selector")
        timeout_seconds = validate_selector_timeout(timeout, "wait_for_selector", allow_zero=False)
        result = await evaluate_selector_until_match(
            selector,
            """(function(params) {
				try {
					const count = document.querySelectorAll(params.selector).length;
					return count ? {status: 'matched', count} : {status: 'missing'};
				} catch (error) {
					return {status: 'invalid', message: error.message};
				}
			})""",
            timeout_seconds,
            "wait_for_selector",
        )
        if result.get("status") != "matched":
            raise RuntimeError("wait_for_selector() received an unexpected selector result")
        count = result.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise RuntimeError("wait_for_selector() received an invalid match count")
        return count

    async def click_text(
        text: str,
        *,
        exact: bool = True,
        timeout: float = 0.0,  # noqa: ASYNC109 - text polling owns the deadline
        role: str | None = None,
    ) -> bool:
        """Click the first visible element whose text or accessible name matches.

        The helper reads the DOM directly. It does not request a browser-state
        summary, so it is the cheap path for buttons, links, labels, radio
        labels, checkboxes, and ARIA roles. It matches visible text, aria-label,
        title, alt text, and the action segment of count-prefixed labels such
        as "1 Reply. Reply". ``role`` optionally restricts the match to an ARIA
        role or tag name.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("click_text() text must be a non-empty string")
        if not isinstance(exact, bool):
            raise TypeError("click_text() exact must be a boolean")
        if role is not None and (not isinstance(role, str) or not role.strip()):
            raise ValueError("click_text() role must be a non-empty string or None")
        timeout_seconds = validate_selector_timeout(timeout, "click_text", allow_zero=True)
        deadline = time.monotonic() + timeout_seconds
        first_attempt = True
        while first_attempt or time.monotonic() < deadline:
            first_attempt = False
            result = await namespace["evaluate"](
                """(function(params) {
					const norm = value => String(value || '').replace(/\\s+/g, ' ').trim();
					const visible = element => {
						if (!element || element.hidden || element.disabled) return false;
						if (element.closest('[hidden], [aria-hidden="true"]')) return false;
						const style = getComputedStyle(element);
						if (style.display === 'none' || style.visibility === 'hidden' ||
							style.visibility === 'collapse') return false;
						const rect = element.getBoundingClientRect();
						return rect.width > 0 && rect.height > 0;
					};
					const target = norm(params.text);
					const wanted = params.exact ? target : target.toLowerCase();
					const candidates = Array.from(document.querySelectorAll(
						'button,a,label,input[type="submit"],input[type="button"],[role="button"],[role="option"],[role="radio"],[role="checkbox"],[role="tab"],[role="link"],[role="menuitem"],li'
					));
					const labelParts = value => String(value || '')
						.split(/[\\n|;]|\\.\\s+/).map(norm).filter(Boolean);
					const names = element => {
						const values = [];
						const seen = new Set();
						const add = value => {
							const normalized = norm(value);
							if (!normalized || seen.has(normalized)) return;
							seen.add(normalized);
							values.push(normalized);
						};
						for (const value of [
							element.innerText, element.textContent, element.value,
							element.getAttribute('aria-label'), element.getAttribute('title'),
							element.getAttribute('alt')
						]) add(value);
						const countLike = value => /^\\s*\\d[\\d,]*(?:\\s|$)/.test(String(value || ''));
						const actionSegment = value => {
							const parts = labelParts(value);
							if (parts.length < 2) return '';
							const first = parts[0];
							const last = parts[parts.length - 1];
							if (countLike(first) && !countLike(last)) return last;
							if (countLike(last) && !countLike(first)) return first;
							return '';
						};
						for (const value of [element.getAttribute('aria-label'), element.getAttribute('title')]) {
							add(actionSegment(value));
						}
						return values;
					};
					const matches = candidates.filter(element => {
						if (!visible(element)) return false;
						if (params.role) {
							const actual = element.getAttribute('role') || element.tagName.toLowerCase();
							if (actual !== params.role) return false;
						}
						const values = names(element);
						return params.exact
							? values.includes(target)
							: values.some(value => value.toLowerCase().includes(wanted));
					});
					if (!matches.length) return {status: 'missing'};
					const element = matches[0];
					if (element instanceof HTMLAnchorElement &&
						(element.target.trim().toLowerCase() === '_blank' || element.hasAttribute('download'))) {
						return {status: 'special', element_id: element.id || null};
					}
					const form = element.form || element.closest('form');
					const isSubmit = (
						(element instanceof HTMLButtonElement &&
							(element.type || 'submit').toLowerCase() === 'submit' && !!form) ||
						(element instanceof HTMLInputElement &&
							(element.type || '').toLowerCase() === 'submit' && !!form)
					) && (typeof form.checkValidity !== 'function' || form.checkValidity());
					const href = element instanceof HTMLAnchorElement
						? (element.getAttribute('href') || '').trim()
						: '';
					const isNavLink = (
						!!href && !href.startsWith('#') && !href.toLowerCase().startsWith('javascript:')
					);
					let mayNavigate = isSubmit || isNavLink;
					const navToken = mayNavigate
						? (window.__obClickNavToken = (window.__obClickNavToken || 0) + 1)
						: null;
					let clickEvent = null;
					let submitEvent = null;
					const captureClick = e => { clickEvent = e; };
					const captureSubmit = e => { submitEvent = e; };
					if (mayNavigate) {
						window.addEventListener('click', captureClick, true);
						document.addEventListener('submit', captureSubmit, true);
					}
					element.click();
					if (mayNavigate) {
						window.removeEventListener('click', captureClick, true);
						document.removeEventListener('submit', captureSubmit, true);
						const preventedByParent = Boolean(
							(clickEvent && clickEvent.defaultPrevented) ||
							(submitEvent && submitEvent.defaultPrevented)
						);
						if (preventedByParent) {
							mayNavigate = false;
						}
					}
					return mayNavigate ? {status: 'matched', mayNavigate: true, navToken} : {status: 'matched'};

				})""",
                variables={"text": text, "exact": exact, "role": role},
            )
            if not isinstance(result, dict):
                raise RuntimeError("click_text() received an invalid result")
            status = result.get("status")
            if status == "matched":
                if result.get("mayNavigate") is True:
                    await _wait_for_click_navigation(result.get("navToken"), timeout_seconds=timeout_seconds)
                return True
            if status == "special":
                element_id = result.get("element_id")
                if not isinstance(element_id, str) or not element_id:
                    raise RuntimeError(
                        "click_text() cannot safely handle an anchor that opens a new tab or download without an id. "
                        "Use click_element() or click() so the browser can manage the action."
                    )
                click_action = namespace.get("click_element")
                if not callable(click_action):
                    raise RuntimeError("click_text() needs click_element() for this anchor")
                semantic_click = cast(Callable[..., Awaitable[Any]], click_action)
                return await semantic_click(element_id=element_id, timeout=timeout_seconds)
            if status != "missing":
                raise RuntimeError(f"click_text() received an unexpected status: {status!r}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(0.025, remaining))
        details = None
        try:
            diagnostics = await namespace["evaluate"](
                """(function(params) {
                    const norm = value => String(value || '').replace(/\\s+/g, ' ').trim();
                    const target = norm(params.text).toLowerCase();
                    const candidates = Array.from(document.querySelectorAll(
                        'button,a,label,input[type="submit"],input[type="button"],[role="button"],[role="option"],[role="radio"],[role="checkbox"],[role="tab"],[role="link"],[role="menuitem"],li'
                    ));
                    const hiddenReason = element => {
                        if (element.hidden) return 'hidden attribute';
                        if (element.disabled) return 'disabled';
                        if (element.closest('[hidden], [aria-hidden="true"]')) return 'inside hidden ancestor';
                        const style = getComputedStyle(element);
                        if (style.display === 'none') return 'display:none';
                        if (style.visibility === 'hidden' || style.visibility === 'collapse') {
                            return 'visibility:' + style.visibility;
                        }
                        const rect = element.getBoundingClientRect();
                        if (!(rect.width > 0 && rect.height > 0)) return 'zero size';
                        return null;
                    };
                    const related = [];
                    for (const element of candidates) {
                        const values = [
                            element.innerText, element.textContent, element.value,
                            element.getAttribute('aria-label'), element.getAttribute('title'),
                            element.getAttribute('alt')
                        ].map(norm).filter(Boolean);
                        const lower = values.map(value => value.toLowerCase());
                        if (!lower.some(value => value.includes(target))) continue;
                        related.push({
                            tag: element.tagName.toLowerCase(),
                            role: element.getAttribute('role') || '',
                            label: (
                                values.find((value, index) => lower[index].includes(target)) ||
                                values[0] ||
                                ''
                            ).slice(0, 80),
                            hidden: hiddenReason(element)
                        });
                        if (related.length >= 60) break;
                    }
                    const visible = related.filter(item => !item.hidden);
                    const hidden = related.filter(item => item.hidden);
                    const body = norm(document.body ? document.body.innerText : '');
                    const head = body.slice(0, 4000).toLowerCase();
                    const signals = [];
                    if (document.querySelector('input[type="password"]')) signals.push('password field');
                    if (/log in|sign in|log in to|sign in to/.test(head)) signals.push('login text');
                    if (document.querySelector('[role="dialog"]')) signals.push('dialog open');
                    const challengeFrame = document.querySelector(
                        'iframe[src*="captcha"], iframe[src*="challenge"], [class*="captcha"]'
                    );
                    if (challengeFrame) {
                        signals.push('challenge widget');
                    }
                    if (!body) signals.push('empty body');
                    if (document.readyState !== 'complete') signals.push('readyState:' + document.readyState);
                    return {
                        url: location.href.slice(0, 200),
                        title: (document.title || '').slice(0, 120),
                        ready: document.readyState,
                        scanned: candidates.length,
                        related: related.length,
                        visible: visible.length,
                        hidden: hidden.length,
                        examples: (visible.length ? visible : related).slice(0, 4),
                        signals
                    };
                })""",
                variables={"text": text, "role": role},
            )
            details = _format_click_text_diagnostics(diagnostics)
        except Exception:
            logger.debug("click_text failure diagnostics are unavailable", exc_info=True)
        raise ElementLookupError(
            "click_text",
            f"No visible element with text {text!r}",
            timeout_seconds=timeout_seconds,
            details=details,
        )

    async def fill_by_label(
        label: str,
        text: str,
        *,
        exact: bool = True,
        timeout: float = 0.0,  # noqa: ASYNC109 - label polling owns the deadline
    ) -> bool:
        """Fill a visible standard input or textarea by its label, aria-label, placeholder, name, or id.

        The helper reads the DOM directly and avoids a browser-state summary.
        It dispatches bubbling input and change events. Use input_text() for
        rich editors and controls that need indexed interaction.
        """
        if not isinstance(label, str) or not label.strip():
            raise ValueError("fill_by_label() label must be a non-empty string")
        if not isinstance(text, str):
            raise TypeError("fill_by_label() text must be a string")
        if not isinstance(exact, bool):
            raise TypeError("fill_by_label() exact must be a boolean")
        timeout_seconds = validate_selector_timeout(timeout, "fill_by_label", allow_zero=True)
        deadline = time.monotonic() + timeout_seconds
        first_attempt = True
        while first_attempt or time.monotonic() < deadline:
            first_attempt = False
            result = await namespace["evaluate"](
                """(function(params) {
					const norm = value => String(value || '').replace(/\\s+/g, ' ').trim();
					const matches = (value) => {
						const actual = norm(value);
						return params.exact
							? actual === norm(params.label)
							: actual.toLowerCase().includes(norm(params.label).toLowerCase());
					};
					const visible = element => {
						if (!element || element.hidden || element.disabled) return false;
						if (element.closest('[hidden], [aria-hidden="true"]')) return false;
						const style = getComputedStyle(element);
						if (style.display === 'none' || style.visibility === 'hidden' ||
							style.visibility === 'collapse') return false;
						const rect = element.getBoundingClientRect();
						return rect.width > 0 && rect.height > 0;
					};
					const inputs = Array.from(
						document.querySelectorAll('input:not([type="hidden"]),textarea')
					).filter(visible);
					let element = null;
					for (const input of inputs) {
						for (const value of [input.getAttribute('aria-label'), input.getAttribute('placeholder')]) {
							if (value && matches(value)) { element = input; break; }
						}
						if (element) break;
						let labels = input.labels ? Array.from(input.labels) : [];
						if (!labels.length && input.id) {
							labels = Array.from(document.querySelectorAll('label[for="' + CSS.escape(input.id) + '"]'));
						}
						if (!labels.length) {
							const parent = input.closest('label');
							if (parent) labels = [parent];
						}
						if (labels.some(item => matches(item.innerText || item.textContent))) {
							element = input;
							break;
						}
						if (!element && (matches(input.getAttribute('name')) || matches(input.id))) element = input;
					}
					if (!element) return {status: 'missing'};
					if (!(element instanceof HTMLInputElement || element instanceof HTMLTextAreaElement)) {
						return {status: 'unsupported', message: 'use a standard input or textarea'};
					}
					const nonTextInputTypes = [
						'button', 'checkbox', 'file', 'hidden', 'image', 'radio', 'reset', 'submit'
					];
					if (element instanceof HTMLInputElement && nonTextInputTypes.includes(element.type)) {
						return {
							status: 'unsupported',
							message: 'use click_text() or an indexed helper for this input type'
						};
					}
					const prototype = element instanceof HTMLTextAreaElement
						? HTMLTextAreaElement.prototype
						: HTMLInputElement.prototype;
					const setter = Object.getOwnPropertyDescriptor(prototype, 'value')?.set;
					if (!setter) return {status: 'unsupported', message: 'the native value setter is unavailable'};
					setter.call(element, params.text);
					element.dispatchEvent(new Event('input', {bubbles: true}));
					element.dispatchEvent(new Event('change', {bubbles: true}));
					return {status: 'matched'};
				})""",
                variables={"label": label, "text": text, "exact": exact},
            )
            if not isinstance(result, dict):
                raise RuntimeError("fill_by_label() received an invalid result")
            status = result.get("status")
            if status == "matched":
                return True
            if status == "unsupported":
                message = result.get("message") or "unsupported control"
                raise TypeError(f"fill_by_label() cannot use {label!r}: {message}")
            if status != "missing":
                raise RuntimeError(f"fill_by_label() received an unexpected status: {status!r}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(0.025, remaining))
        raise ElementLookupError(
            "fill_by_label",
            f"No visible labeled input {label!r}",
            timeout_seconds=timeout_seconds,
        )

    namespace["click_selector"] = click_selector
    namespace["click_selector_and_wait_for_new_tab"] = click_selector_and_wait_for_new_tab

    async def page_title() -> str:
        """Return the current page title as a string."""
        value = await namespace["evaluate"]("document.title")
        return value if isinstance(value, str) else ""

    async def page_text() -> str:
        """Return the visible text of the current page body as a string."""
        value = await namespace["evaluate"]("document.body ? document.body.innerText : ''")
        return value if isinstance(value, str) else ""

    namespace["page_title"] = page_title
    namespace["page_text"] = page_text
    namespace["click_text"] = click_text
    namespace["fill_selector"] = fill_selector
    namespace["fill_by_label"] = fill_by_label
    namespace["wait_for_selector"] = wait_for_selector

    # Add get_selector_from_index helper for code_use mode
    async def get_selector_from_index_wrapper(index: int) -> str:
        """
        Get the CSS selector for an element by its interactive index.

        This allows you to use the element's index from the browser state to get
        its CSS selector for use in JavaScript evaluate() calls.

        Args:
                index: The interactive index from the browser state (e.g., [123])

        Returns:
                str: CSS selector that can be used in JavaScript

        Example:
                selector = await get_selector_from_index(123)
                await evaluate(f'''
                (function(){{
                        const el = document.querySelector({json.dumps(selector)});
                        if (el) el.click();
                }})()
                ''')
        """
        from openbrowser.dom.utils import generate_css_selector_for_element

        # Get element by index from browser session
        node = await browser_session.get_element_by_index(index)
        if node is None:
            msg = f"Element index {index} not available - page may have changed. Try refreshing browser state."
            logger.warning(f"⚠️ {msg}")
            raise RuntimeError(msg)

        # Check if element is in shadow DOM
        shadow_hosts = []
        current = node.parent_node
        while current:
            if current.shadow_root_type is not None:
                # This is a shadow host
                host_tag = current.tag_name.lower()
                host_id = current.attributes.get("id", "") if current.attributes else ""
                host_desc = f"{host_tag}#{host_id}" if host_id else host_tag
                shadow_hosts.insert(0, host_desc)
            current = current.parent_node

        # Check if in iframe
        in_iframe = False
        current = node.parent_node
        while current:
            if current.tag_name.lower() == "iframe":
                in_iframe = True
                break
            current = current.parent_node

        # Use the robust selector generation function (now handles special chars in IDs)
        selector = generate_css_selector_for_element(node)

        # Log shadow DOM/iframe info if detected
        if shadow_hosts:
            shadow_path = " > ".join(shadow_hosts)
            logger.info(f"Element [{index}] is inside Shadow DOM. Path: {shadow_path}")
            logger.info(f"    Selector: {selector}")
            logger.info(
                f'    To access: document.querySelector("{shadow_hosts[0].split("#")[0]}").shadowRoot.querySelector("{selector}")'
            )
        if in_iframe:
            logger.info(f"Element [{index}] is inside an iframe. Regular querySelector won't work.")

        if selector:
            return selector

        # Fallback: just use tag name if available
        if node.tag_name:
            return node.tag_name.lower()

        raise ValueError(f"Could not generate selector for element index {index}")

    namespace["get_selector_from_index"] = get_selector_from_index_wrapper

    # Add screenshotless element lookup and action helpers for interactive flows.
    async def find_element(
        role: str | None = None,
        name: str | None = None,
        element_id: str | None = None,
        tag: str | None = None,
        *,
        timeout: float = 0.0,  # noqa: ASYNC109 - polling owns the deadline
        poll_interval: float = 0.1,
    ) -> int:
        """Return the current interactive index for a matching element.

        Matches by element id, accessibility role and name, or tag and name.
        The first matching element in selector-map order is returned. The lookup
        reads a screenshotless browser state. Use timeout to wait for an element
        that appears after an action or navigation.

        Args:
                role: Accessibility role, for example button, textbox, or radio.
                name: Exact accessibility name or visible label when available.
                element_id: Exact HTML id attribute.
                tag: HTML tag name, case-insensitive.
                timeout: Seconds to keep polling. Zero performs one lookup.
                poll_interval: Seconds between lookups when timeout is positive.

        Returns:
                The integer index to pass to click(), input_text(), or another
                indexed action.
        """
        if role is None and name is None and element_id is None and tag is None:
            raise ValueError("find_element() needs role, name, element_id, or tag")
        deadline = time.monotonic() + max(0.0, timeout)
        first_lookup = True
        while True:
            if not first_lookup and time.monotonic() >= deadline:
                break
            first_lookup = False
            summary = await browser_session.get_browser_state_summary(include_screenshot=False)
            match: int | None = None
            for raw_index, node in summary.dom_state.selector_map.items():
                ax_node = getattr(node, "ax_node", None)
                node_id = node.attributes.get("id") if node.attributes else None
                node_tag = (node.tag_name or "").lower()
                if element_id is not None and node_id != element_id:
                    continue
                if role is not None and (ax_node is None or ax_node.role != role):
                    continue
                if name is not None and (ax_node is None or ax_node.name != name):
                    continue
                if tag is not None and node_tag != tag.lower():
                    continue
                match = int(raw_index)
                break
            if match is not None:
                if timeout <= 0 or time.monotonic() <= deadline:
                    return match
                break
            if timeout <= 0:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(max(0.01, poll_interval), remaining))
        selector = ", ".join(
            part
            for part in (
                f"role={role!r}" if role is not None else "",
                f"name={name!r}" if name is not None else "",
                f"element_id={element_id!r}" if element_id is not None else "",
                f"tag={tag!r}" if tag is not None else "",
            )
            if part
        )
        raise RuntimeError(
            f"Element not found after {timeout:g}s: {selector}. Read the current browser state or increase timeout."
        )

    async def get_tabs() -> list[dict[str, Any]]:
        """Return open tabs without reading the full DOM.

        Each entry includes the full target_id, url, title, parent_target_id,
        and active flag. Use target_id with switch() or close(). A four-character
        suffix is accepted by those actions when it is unique.
        """
        tabs = await browser_session.get_tabs()
        active_target_id = browser_session.current_target_id
        return [
            {
                "target_id": tab.target_id,
                "url": tab.url,
                "title": tab.title,
                "parent_target_id": tab.parent_target_id,
                "active": tab.target_id == active_target_id,
            }
            for tab in tabs
        ]

    async def click_element(
        role: str | None = None,
        name: str | None = None,
        element_id: str | None = None,
        tag: str | None = None,
        *,
        timeout: float = 10.0,  # noqa: ASYNC109 - polling owns the deadline
        poll_interval: float = 0.1,
        **click_kwargs: Any,
    ) -> Any:
        """Find an element and click it in one call.

        Uses find_element() to resolve the current index, then calls click().
        Pass the same role, name, element_id, or tag filters accepted by
        find_element(). The default timeout waits up to 10 seconds for an
        element that appears after navigation or another action.
        """
        action = namespace.get("click")
        if not callable(action):
            raise RuntimeError("click_element() requires the click action")
        click_action = cast(Callable[..., Awaitable[Any]], action)
        index = await find_element(
            role=role,
            name=name,
            element_id=element_id,
            tag=tag,
            timeout=timeout,
            poll_interval=poll_interval,
        )
        return await click_action(index=index, **click_kwargs)

    async def fill_element(
        text: str,
        role: str | None = None,
        name: str | None = None,
        element_id: str | None = None,
        tag: str | None = None,
        *,
        timeout: float = 10.0,  # noqa: ASYNC109 - polling owns the deadline
        poll_interval: float = 0.1,
        **input_kwargs: Any,
    ) -> Any:
        """Find an input element and type text into it in one call.

        Uses find_element() to resolve the current index, then calls
        input_text(). The default timeout waits up to 10 seconds for an
        element that appears after navigation or another action.
        """
        action = namespace.get("input_text")
        if not callable(action):
            raise RuntimeError("fill_element() requires the input_text action")
        input_action = cast(Callable[..., Awaitable[Any]], action)
        index = await find_element(
            role=role,
            name=name,
            element_id=element_id,
            tag=tag,
            timeout=timeout,
            poll_interval=poll_interval,
        )
        return await input_action(index=index, text=text, **input_kwargs)

    namespace["find_element"] = find_element
    namespace["click_element"] = click_element
    namespace["fill_element"] = fill_element
    namespace["get_tabs"] = get_tabs

    # Add download_file function for downloading files via browser session
    async def download_file(url: str, filename: str | None = None) -> str:
        """Download a file from a URL using the browser's cookies and session.

        Uses JavaScript fetch in the browser context to preserve authentication
        and cookies. Falls back to Python requests if browser fetch fails.

        Args:
                url: The URL to download
                filename: Optional filename. Auto-derived from URL if not provided.

        Returns:
                Absolute path to the downloaded file
        """
        # Validate URL
        parsed_url = urlparse(url)
        if not parsed_url.scheme or not parsed_url.netloc:
            raise ValueError(f"Invalid URL: {url}")
        if parsed_url.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed_url.scheme}")

        # Determine downloads directory
        dl_path = browser_session.browser_profile.downloads_path
        if not dl_path:
            dl_path = str(Path.home() / "Downloads" / "openbrowser-mcp")
        dl_dir = Path(str(dl_path)).expanduser().resolve()

        registry = getattr(browser_session, "downloads_registry", None)
        from openbrowser.browser.download_state import DownloadPhase, DownloadRegistry

        download_id = f"namespace:{url}:{time.time_ns()}"
        try:
            dl_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            if isinstance(registry, DownloadRegistry):
                registry.reject(
                    download_id,
                    stage="write",
                    error=f"{type(error).__name__}: {error}",
                    url=url,
                    source="namespace",
                )
            raise

        # Determine filename from URL if not provided
        if not filename:
            filename = Path(unquote(parsed_url.path)).name or "download"
            if "." not in filename:
                filename = filename + ".pdf"

        # Sanitize filename: strip path components to prevent traversal
        filename = Path(filename).name
        if not filename or filename in (".", ".."):
            filename = "download.pdf"

        # Resolve and verify final path stays inside downloads directory
        final_path = (dl_dir / filename).resolve()
        if not str(final_path).startswith(str(dl_dir)):
            raise ValueError("Invalid filename: path traversal detected")

        # Handle filename conflicts
        if final_path.exists():
            stem = final_path.stem
            ext = final_path.suffix
            counter = 1
            while (dl_dir / f"{stem} ({counter}){ext}").exists():
                counter += 1
            filename = f"{stem} ({counter}){ext}"
            final_path = dl_dir / filename

        if isinstance(registry, DownloadRegistry):
            active = registry.active_count()
            limit = registry.max_active
            if isinstance(active, int) and isinstance(limit, int) and active >= limit:
                raise RuntimeError(
                    f"Too many active downloads (limit {limit}). Wait for one to finish or inspect download_outcomes()."
                )
            registry.start(download_id, url=url, file_name=filename, source="namespace")

        # Strategy 1: Browser JS fetch (preserves cookies/auth)
        js_error = None
        try:
            cdp_session = await browser_session.get_or_create_cdp_session()
            escaped_url = json.dumps(url)

            result = await asyncio.wait_for(
                cdp_session.cdp_client.send.Runtime.evaluate(
                    params={
                        "expression": f"""(async () => {{
	const response = await fetch({escaped_url}, {{ cache: 'force-cache' }});
	if (!response.ok) throw new Error('HTTP ' + response.status);
	const buf = await response.arrayBuffer();
	const bytes = new Uint8Array(buf);
	let binary = '';
	const chunkSize = 32768;
	for (let i = 0; i < bytes.length; i += chunkSize) {{
		const chunk = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
		let s = '';
		for (let j = 0; j < chunk.length; j++) s += String.fromCharCode(chunk[j]);
		binary += s;
	}}
	return {{ base64: btoa(binary), size: bytes.length, type: response.headers.get('content-type') || '' }};
}})()""",
                        "awaitPromise": True,
                        "returnByValue": True,
                    },
                    session_id=cdp_session.session_id,
                ),
                timeout=120.0,
            )

            # Check for JS exception
            if result.get("exceptionDetails"):
                exc_details = result["exceptionDetails"]
                js_error = exc_details.get("text", "") or str(
                    exc_details.get("exception", {}).get("description", "Unknown JS error")
                )
            else:
                data = result.get("result", {}).get("value", {})
                base64_value = data.get("base64") if isinstance(data, dict) else None
                # An empty string is a valid zero-byte file, not missing data.
                if isinstance(base64_value, str):
                    try:
                        file_bytes = base64.b64decode(base64_value)
                    except Exception as b64_err:
                        js_error = f"Invalid base64 encoding: {b64_err}"
                    else:
                        with open(final_path, "wb") as f:
                            f.write(file_bytes)
                        if registry is not None:
                            registry.complete(
                                download_id,
                                path=str(final_path),
                                file_size=len(file_bytes),
                                file_name=final_path.name,
                                mime_type=data.get("type") or None,
                                url=url,
                                source="namespace",
                            )
                        size_kb = len(file_bytes) / 1024
                        if isinstance(registry, DownloadRegistry):
                            current = registry.get(download_id)
                            if current is not None and current.phase is DownloadPhase.CANCELLED:
                                raise asyncio.CancelledError("download cancelled during reset")
                        logger.info(f"Downloaded {filename} ({size_kb:.1f} KB) via browser fetch")
                        return str(final_path)
                else:
                    js_error = "No data received from browser fetch"
        except asyncio.CancelledError:
            if registry is not None:
                registry.cancel(download_id, detail="download_file cancelled")
            raise
        except asyncio.TimeoutError:
            js_error = "Browser fetch timed out after 120s"
        except Exception as e:
            js_error = f"{type(e).__name__}: {e}"

        if isinstance(registry, DownloadRegistry):
            current = registry.get(download_id)
            if current is not None and current.phase is DownloadPhase.CANCELLED:
                raise asyncio.CancelledError("download cancelled during reset")

        # Strategy 2: Python requests fallback (no browser cookies)
        try:
            response = requests.get(url, timeout=120, stream=True)
            response.raise_for_status()
            with open(final_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            file_size = final_path.stat().st_size
            if registry is not None:
                registry.complete(
                    download_id,
                    path=str(final_path),
                    file_size=file_size,
                    file_name=final_path.name,
                    url=url,
                    source="namespace",
                    detail="browser fetch failed; python requests fallback succeeded",
                )
            size_kb = file_size / 1024
            if isinstance(registry, DownloadRegistry):
                current = registry.get(download_id)
                if current is not None and current.phase is DownloadPhase.CANCELLED:
                    raise asyncio.CancelledError("download cancelled during reset")
            logger.info(f"Downloaded {filename} ({size_kb:.1f} KB) via Python requests (fallback)")
            return str(final_path)
        except asyncio.CancelledError:
            if registry is not None:
                registry.cancel(download_id, detail="download_file cancelled")
            raise
        except Exception as req_error:
            error_message = (
                f"Download failed.  Browser fetch error: {js_error}  Python requests error: {req_error}"
                if js_error
                else f"Download failed: {type(req_error).__name__}: {req_error}"
            )
            if registry is not None:
                registry.fail(
                    download_id,
                    stage="namespace_fetch",
                    error=error_message,
                    url=url,
                    source="namespace",
                )
            if js_error:
                raise RuntimeError(
                    f"Download failed.\n  Browser fetch error: {js_error}\n  Python requests error: {req_error}"
                )
            raise

    namespace["download_file"] = download_file

    # Add list_downloads helper
    def list_downloads() -> list[str]:
        """List all files in the downloads directory.

        Returns:
                List of absolute paths to downloaded files, sorted by name.
        """
        dl_path = browser_session.browser_profile.downloads_path
        if not dl_path:
            return []
        dl_dir = Path(str(dl_path)).expanduser().resolve()
        try:
            if not dl_dir.exists():
                return []
            return sorted([str(f) for f in dl_dir.iterdir() if f.is_file()])
        except (FileNotFoundError, PermissionError):
            return []

    namespace["list_downloads"] = list_downloads

    async def wait_for_download(
        timeout: float = 30.0,
        url: str | None = None,
        lookback: float = 0.0,
        download_ref: str | None = None,
    ) -> dict[str, Any]:
        """Wait for the next download to reach a terminal phase.

        Start the waiter before clicking a link or submitting a form so a fast
        download cannot finish first:
        `waiter = asyncio.create_task(wait_for_download(timeout=30))`.
        If the download may already have finished, pass `lookback=5` to accept
        a terminal outcome from the last five seconds. Returns the terminal
        outcome, including `path`, `file_size`, `phase`, `stage`, and `error`.
        If you have a prior outcome entry, pass its `download_ref` to wait for
        that specific attempt without exposing the internal download id.
        Raises TimeoutError with the last observed phase when no terminal
        outcome appears in time.
        """
        return await browser_session.wait_for_download(
            timeout=timeout,
            url=url,
            lookback=lookback,
            download_ref=download_ref,
        )

    def download_outcomes() -> list[dict[str, Any]]:
        """Return recent download attempts, oldest first, with their last phase."""
        return browser_session.download_outcomes()

    def download_failures() -> list[dict[str, Any]]:
        """Return download attempts that ended in the failed phase."""
        return [outcome for outcome in browser_session.download_outcomes() if outcome.get("phase") == "failed"]

    namespace["wait_for_download"] = wait_for_download
    namespace["download_outcomes"] = download_outcomes
    namespace["download_failures"] = download_failures

    async def scrape_page(
        url: str | None = None,
        *,
        format: str = "markdown",
        selector: str | None = None,
        wait_for: str | None = None,
        wait_until: WaitUntil = "domcontentloaded",
        timeout_ms: int | None = None,
        extract_links: bool = False,
        max_chars: int | None = None,
        engine: str = "auto",
        only_main_content: bool = False,
        include_tags: list[str] | None = None,
        exclude_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Scrape the current page or a URL without an LLM.

        Args:
                url: Optional URL to navigate to before scraping. Uses the current page when omitted.
                format: One of markdown, text, html, links, or json.
                selector: Optional CSS selector. Limits text, html, and json output to matching elements.
                wait_for: Optional CSS selector to wait for before scraping. Useful for SPAs.
                wait_until: Navigation readiness: load, domcontentloaded, networkidle, or commit.
                timeout_ms: Optional navigation and selector wait timeout in milliseconds.
                extract_links: Preserve links in markdown output.
                max_chars: Optional maximum content length. Adds truncated and total_chars fields.
                only_main_content: Remove navigation, header, footer, aside, and ad elements before extraction.
                include_tags: CSS selectors to keep. The first match becomes the extraction root.
                exclude_tags: CSS selectors to remove before extraction.

        Returns:
                A dict with url, title, format, content, content_type, and optional stats.
        """
        allowed_formats = {"markdown", "text", "html", "links", "json"}
        if format not in allowed_formats:
            raise ValueError(f"format must be one of {sorted(allowed_formats)}, got {format!r}")
        if engine not in {"auto", "http", "browser"}:
            raise ValueError(f"engine must be one of ['auto', 'browser', 'http'], got {engine!r}")
        if wait_for is not None and engine == "http":
            raise ValueError("wait_for requires engine='auto' or engine='browser'")

        # The HTTP path cannot run scripts or wait for a selector. A request
        # with wait_for goes straight to the browser path so the probe never
        # fetches a page that it cannot finish.
        if engine in {"auto", "http"} and url and wait_for is None:
            http_result = await _resolve_scrape_http()(
                url,
                format=format,
                selector=selector,
                extract_links=extract_links,
                timeout_ms=timeout_ms,
                engine=engine,
                client=http_client_owner.get((timeout_ms / 1000) if timeout_ms else 30.0),
                only_main_content=only_main_content,
                include_tags=include_tags,
                exclude_tags=exclude_tags,
            )
            if http_result is not None:
                return _resolve_truncate_scrape_result()(http_result, max_chars)
            if engine == "http":
                raise RuntimeError(f"HTTP scrape failed for {url}")

        if url:
            await browser_session.navigate_to(url, wait_until=wait_until, timeout_ms=timeout_ms)

        selector_js = json.dumps(selector) if selector is not None else None
        wait_selector_js = json.dumps(wait_for) if wait_for is not None else None
        deadline = time.monotonic() + ((timeout_ms / 1000) if timeout_ms else 30.0)

        if wait_selector_js is not None:
            while True:
                found = await namespace["evaluate"](f"document.querySelector({wait_selector_js}) !== null")
                if found:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"wait_for selector did not appear within {timeout_ms or 30000} ms: {wait_for}")
                await asyncio.sleep(0.05)

        title = await namespace["evaluate"]('document.title || ""')
        final_url = await browser_session.get_current_page_url()

        content: Any
        stats: dict[str, Any] = {}
        if format in {"markdown", "text", "html"} and (only_main_content or include_tags or exclude_tags):
            html = await namespace["evaluate"]('document.documentElement ? document.documentElement.outerHTML : ""')
            from openbrowser.dom.fast_html import apply_content_filters, parse_document

            document = parse_document(html or "")
            filter_stats = apply_content_filters(
                document,
                only_main_content=only_main_content,
                include_tags=include_tags,
                exclude_tags=exclude_tags,
            )
            root = selector if selector is not None else filter_stats.get("include_root")
            content = document.extract(format, root)
            stats = {"method": "browser_html_filtered", "content_filter": filter_stats}
        elif format == "markdown":
            if selector is None:
                from openbrowser.dom.markdown_extractor import extract_clean_markdown

                content, stats = await extract_clean_markdown(
                    browser_session=browser_session,
                    extract_links=extract_links,
                )
            else:
                html = await namespace["evaluate"](
                    f"(document.querySelector({selector_js}) || document.body).outerHTML"
                )
                from markdownify import markdownify as _markdownify

                content = _markdownify(
                    html or "",
                    heading_style="ATX",
                    strip=["script", "style"],
                    bullets="-",
                    escape_asterisks=False,
                    escape_underscores=False,
                ).strip()
                stats = {"method": "selector_html", "selector": selector}
        elif format == "text":
            expression = (
                f'(document.querySelector({selector_js}) || document.body)?.innerText || ""'
                if selector is not None
                else 'document.body ? document.body.innerText : ""'
            )
            content = await namespace["evaluate"](expression)
        elif format == "html":
            expression = (
                f"(document.querySelector({selector_js}) || document.documentElement).outerHTML"
                if selector is not None
                else 'document.documentElement ? document.documentElement.outerHTML : ""'
            )
            content = await namespace["evaluate"](expression)
        elif format == "links":
            content = await namespace["evaluate"](
                "Array.from(document.links).map(a => ("
                '{text: (a.innerText || "").trim(), href: a.href, title: a.title || null}'
                "))"
            )
        else:
            if selector is not None:
                content = await namespace["evaluate"](
                    f"Array.from(document.querySelectorAll({selector_js})).map(el => ({{"
                    'text: (el.innerText || "").trim(), '
                    "html: el.outerHTML, "
                    "attributes: Object.fromEntries(Array.from(el.attributes).map(a => [a.name, a.value]))"
                    "}))"
                )
            else:
                from openbrowser.dom.markdown_extractor import extract_clean_markdown

                content, stats = await extract_clean_markdown(
                    browser_session=browser_session,
                    extract_links=extract_links,
                )

        result: dict[str, Any] = {
            "url": final_url,
            "title": title,
            "format": format,
            "content_type": "application/json" if format in {"links", "json"} else f"text/{format}",
            "content": content,
            "stats": {**stats, "engine_used": "browser"},
            "engine_used": "browser",
        }
        if selector is not None:
            result["selector"] = selector
        return _resolve_truncate_scrape_result()(result, max_chars)

    async def scrape_pages(
        urls: list[str],
        *,
        concurrency: int = 4,
        format: str = "markdown",
        selector: str | None = None,
        wait_for: str | None = None,
        wait_until: WaitUntil = "domcontentloaded",
        timeout_ms: int | None = None,
        extract_links: bool = False,
        max_chars: int | None = None,
        engine: str = "auto",
        only_main_content: bool = False,
        include_tags: list[str] | None = None,
        exclude_tags: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Scrape multiple URLs without an LLM.

        HTTP requests run concurrently up to ``concurrency``. A URL that needs
        the browser falls back sequentially after the HTTP pass because one
        session has one global agent focus. Results keep input order. A failure
        for one URL is recorded in its result and never aborts the batch.

        Args:
                urls: URLs to scrape.
                concurrency: Maximum number of concurrent HTTP requests.
                format: One of markdown, text, html, links, or json.
                selector: Optional CSS selector. Limits text, html, and json output.
                wait_for: Optional CSS selector to wait for before browser scraping.
                wait_until: Navigation readiness for browser scraping.
                timeout_ms: Optional timeout for HTTP and browser scraping.
                extract_links: Preserve links in markdown output.
                max_chars: Optional maximum content length per result.
                engine: auto, http, or browser.
                only_main_content: Remove navigation, header, footer, aside, and ad elements.
                include_tags: CSS selectors to keep. The first match becomes the extraction root.
                exclude_tags: CSS selectors to remove before extraction.

        Returns:
                A list of per-URL dicts with url, ok, engine_used, content, error,
                duration_ms, and timing. Successful results also include title,
                format, content_type, and stats.
        """
        allowed_formats = {"markdown", "text", "html", "links", "json"}
        if format not in allowed_formats:
            raise ValueError(f"format must be one of {sorted(allowed_formats)}, got {format!r}")
        if engine not in {"auto", "http", "browser"}:
            raise ValueError(f"engine must be one of ['auto', 'browser', 'http'], got {engine!r}")
        if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if wait_for is not None and engine == "http":
            raise ValueError("wait_for requires engine='auto' or engine='browser'")

        if isinstance(urls, str):
            url_list = [urls]
        else:
            try:
                url_list = list(urls)
            except TypeError as error:
                raise ValueError("urls must be a sequence of URL strings") from error
        if not url_list:
            return []
        url_list = [str(url).strip() for url in url_list]
        started_at = [time.perf_counter() for _ in url_list]
        http_attempts: list[tuple[dict[str, Any] | None, str | None, float]] = [(None, None, 0.0) for _ in url_list]

        if engine in {"auto", "http"} and wait_for is None:
            semaphore = asyncio.Semaphore(concurrency)

            async def _fetch_http(url: str) -> tuple[dict[str, Any] | None, str | None, float]:
                async with semaphore:
                    http_started = time.perf_counter()
                    try:
                        result = await _resolve_scrape_http()(
                            url,
                            format=format,
                            selector=selector,
                            extract_links=extract_links,
                            timeout_ms=timeout_ms,
                            engine=engine,
                            client=http_client_owner.get((timeout_ms / 1000) if timeout_ms else 30.0),
                            only_main_content=only_main_content,
                            include_tags=include_tags,
                            exclude_tags=exclude_tags,
                        )
                        return result, None, (time.perf_counter() - http_started) * 1000.0
                    except Exception as exc:
                        return None, f"{type(exc).__name__}: {exc}", (time.perf_counter() - http_started) * 1000.0

            http_attempts = await asyncio.gather(*(_fetch_http(url) for url in url_list))

        def _batch_result(
            *,
            url: str,
            started: float,
            result: dict[str, Any] | None,
            error: str | None,
            engine_used: str,
            http_ms: float,
            browser_ms: float | None = None,
        ) -> dict[str, Any]:
            item = dict(result) if isinstance(result, dict) else {}
            final_url = item.pop("url", None)
            item["url"] = url
            if final_url and final_url != url:
                item["final_url"] = final_url
            item["ok"] = result is not None and error is None
            item["engine_used"] = engine_used
            item["content"] = item.get("content")
            item["error"] = error
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            duration_ms = elapsed_ms if browser_ms is not None or http_ms <= 0 else http_ms
            item["duration_ms"] = round(duration_ms, 3)
            timing = {"total_ms": item["duration_ms"]}
            if http_ms > 0:
                timing["http_ms"] = round(http_ms, 3)
            if browser_ms is not None:
                timing["browser_ms"] = round(browser_ms, 3)
            item["timing"] = timing
            return item

        results: list[dict[str, Any] | None] = [None] * len(url_list)
        browser_indices: list[int] = []
        for index, url in enumerate(url_list):
            http_result, http_error, http_ms = http_attempts[index]
            if http_result is not None:
                _resolve_truncate_scrape_result()(http_result, max_chars)
                results[index] = _batch_result(
                    url=url,
                    started=started_at[index],
                    result=http_result,
                    error=None,
                    engine_used=str(http_result.get("engine_used") or "http"),
                    http_ms=http_ms,
                )
                continue
            if engine == "http":
                results[index] = _batch_result(
                    url=url,
                    started=started_at[index],
                    result=None,
                    error=http_error or f"HTTP scrape failed for {url}",
                    engine_used="http",
                    http_ms=http_ms,
                )
                continue
            browser_indices.append(index)

        if browser_indices:
            async with browser_scrape_lock:
                start_error: str | None = None
                try:
                    starter = getattr(browser_session, "start", None)
                    if callable(starter):
                        start_result = starter()
                        if isawaitable(start_result):
                            await start_result
                except Exception as exc:
                    start_error = f"{type(exc).__name__}: {exc}"

                if start_error is not None:
                    for index in browser_indices:
                        url = url_list[index]
                        _, http_error, http_ms = http_attempts[index]
                        item = _batch_result(
                            url=url,
                            started=started_at[index],
                            result=None,
                            error=f"Browser start failed: {start_error}",
                            engine_used="browser",
                            http_ms=http_ms,
                        )
                        if http_error:
                            item["http_error"] = http_error
                        results[index] = item
                else:
                    for index in browser_indices:
                        url = url_list[index]
                        _, http_error, http_ms = http_attempts[index]
                        browser_started = time.perf_counter()
                        try:
                            result = await namespace["scrape_page"](
                                url,
                                format=format,
                                selector=selector,
                                wait_for=wait_for,
                                wait_until=wait_until,
                                timeout_ms=timeout_ms,
                                extract_links=extract_links,
                                max_chars=max_chars,
                                engine="browser",
                                only_main_content=only_main_content,
                                include_tags=include_tags,
                                exclude_tags=exclude_tags,
                            )
                        except Exception as exc:
                            item = _batch_result(
                                url=url,
                                started=started_at[index],
                                result=None,
                                error=f"{type(exc).__name__}: {exc}",
                                engine_used="browser",
                                http_ms=http_ms,
                                browser_ms=(time.perf_counter() - browser_started) * 1000.0,
                            )
                        else:
                            item = _batch_result(
                                url=url,
                                started=started_at[index],
                                result=result,
                                error=None if isinstance(result, dict) else "Browser scrape returned no result",
                                engine_used="browser",
                                http_ms=http_ms,
                                browser_ms=(time.perf_counter() - browser_started) * 1000.0,
                            )
                        if http_error:
                            item["http_error"] = http_error
                        results[index] = item

        complete: list[dict[str, Any]] = []
        for index, result in enumerate(results):
            if result is None:
                _, http_error, http_ms = http_attempts[index]
                result = _batch_result(
                    url=url_list[index],
                    started=started_at[index],
                    result=None,
                    error="Scrape finished without a result",
                    engine_used=engine if engine != "auto" else "browser",
                    http_ms=http_ms,
                )
                if http_error:
                    result["http_error"] = http_error
            complete.append(result)
        return complete

    async def web_search(
        query: str,
        max_results: int = 5,
        *,
        backend: str = "auto",
        region: str = "us-en",
        safe_search: Literal["on", "moderate", "off"] = "moderate",
        timelimit: str | None = None,
    ) -> list[dict[str, str]]:
        """Run OpenBrowser web search. Read source pages before citing."""
        from openbrowser.web_search import aweb_search

        results = await aweb_search(
            query,
            max_results=max_results,
            backend=backend,
            region=region,
            safe_search=safe_search,
            timelimit=timelimit,
        )
        return [result.as_dict() for result in results]

    async def web_search_and_scrape(
        query: str,
        max_results: int = 5,
        concurrency: int = 4,
        format: str = "markdown",
        *,
        backend: str = "auto",
        region: str = "us-en",
        safe_search: Literal["on", "moderate", "off"] = "moderate",
        timelimit: str | None = None,
        selector: str | None = None,
        wait_for: str | None = None,
        wait_until: WaitUntil = "domcontentloaded",
        timeout_ms: int | None = None,
        extract_links: bool = False,
        max_chars: int | None = None,
        engine: str = "auto",
    ) -> dict[str, Any]:
        """Search and scrape each result through the namespace scraper."""
        results = await web_search(
            query,
            max_results=max_results,
            backend=backend,
            region=region,
            safe_search=safe_search,
            timelimit=timelimit,
        )
        page_results = await scrape_pages(
            [result["url"] for result in results],
            concurrency=concurrency,
            format=format,
            selector=selector,
            wait_for=wait_for,
            wait_until=wait_until,
            timeout_ms=timeout_ms,
            extract_links=extract_links,
            max_chars=max_chars,
            engine=engine,
        )
        return {
            "query": query.strip(),
            "web_search_results": results,
            "page_results": page_results,
        }

    async def search_and_scrape(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """Legacy alias that returns the historical ``search_results`` key."""
        result = await web_search_and_scrape(*args, **kwargs)
        return {
            "query": result["query"],
            "search_results": result["web_search_results"],
            "page_results": result["page_results"],
        }

    async def list_webmcp_tools() -> list[dict[str, Any]]:
        """List page WebMCP tools through the current evaluate policy.

        The browser must enable WebMCP at launch, and the page must be a secure
        context. The returned metadata excludes native Window objects.
        """
        from openbrowser.code_use.webmcp import list_webmcp_tools as discover_tools

        return await discover_tools(namespace["evaluate"])

    async def call_webmcp_tool(name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Call one uniquely named page WebMCP tool and return its JSON result.

        The browser must enable WebMCP at launch. Discovery and invocation share
        one evaluation under the current availability policy. Calls have no retry.
        Python cancellation can leave the page invocation running.
        """
        from openbrowser.code_use.webmcp import call_webmcp_tool as invoke_tool

        return await invoke_tool(namespace["evaluate"], name, arguments)

    async def map_urls(
        url: str,
        *,
        max_urls: int = 100,
        include: str | None = None,
        exclude: str | None = None,
        timeout_ms: int | None = None,
        use_sitemap: bool = True,
    ) -> dict[str, Any]:
        """List URLs discovered from one page and, optionally, its sitemap."""
        from openbrowser.scrape.crawl import map_urls as discover

        return await discover(
            url,
            max_urls=max_urls,
            include=include,
            exclude=exclude,
            timeout_ms=timeout_ms,
            use_sitemap=use_sitemap,
        )

    async def crawl_site(
        url: str,
        *,
        max_pages: int = 10,
        max_depth: int = 2,
        format: str = "markdown",
        selector: str | None = None,
        include: str | None = None,
        exclude: str | None = None,
        timeout_ms: int | None = None,
        concurrency: int = 4,
    ) -> dict[str, Any]:
        """Crawl same-origin links from one URL and return page content."""
        from openbrowser.scrape.crawl import crawl_site as crawl

        return await crawl(
            url,
            max_pages=max_pages,
            max_depth=max_depth,
            format=format,
            selector=selector,
            include=include,
            exclude=exclude,
            timeout_ms=timeout_ms,
            concurrency=concurrency,
        )

    namespace["scrape_page"] = scrape_page
    namespace["scrape"] = scrape_page
    namespace["scrape_pages"] = scrape_pages
    namespace["web_search"] = web_search
    namespace["web_search_and_scrape"] = web_search_and_scrape
    namespace["search_web"] = web_search
    namespace["search_and_scrape"] = search_and_scrape
    namespace["list_webmcp_tools"] = list_webmcp_tools
    namespace["call_webmcp_tool"] = call_webmcp_tool
    namespace["map_urls"] = map_urls
    namespace["crawl_site"] = crawl_site
    namespace["_close_http_client"] = http_client_owner.close

    # Inject all tools as functions into the namespace
    # Skip 'evaluate' since we have a custom implementation above
    def _bind_tools_into_namespace(active_tools: Any) -> None:
        from openbrowser.tools.action_readiness import (
            readiness_error_from_validation_error,
            validate_index_value,
        )
        from openbrowser.tools.registry.views import RegisteredAction
        from openbrowser.tools.views import IndexedAction

        for action_name, action in active_tools.registry.registry.actions.items():
            if action_name == "evaluate":
                continue  # Skip - use custom evaluate that returns Python objects directly
            param_model = action.param_model
            action_function = (
                action.normalized_function
                if isinstance(action, RegisteredAction) and action.normalized_function
                else action.function
            )
            namespace_action_name = "input_text" if action_name == "input" else action_name

            # Create a closure to capture the registry key, public alias, param model, and action function.
            def make_action_wrapper(registry_name, public_name, par_model, act_func):
                async def action_wrapper(*args, **kwargs):
                    # Convert positional args to kwargs based on param model fields
                    if args:
                        # Get the field names from the pydantic model
                        field_names = list(par_model.model_fields.keys())
                        for i, arg in enumerate(args):
                            if i < len(field_names):
                                kwargs[field_names[i]] = arg

                    # Availability is checked before parameter validation so a stale
                    # or hidden action cannot report a misleading schema error.
                    supplied_page_url = kwargs.pop("page_url", None)
                    page_url = supplied_page_url
                    resolver = getattr(active_tools.registry, "resolve_availability_page_url", None)
                    if iscoroutinefunction(resolver):
                        page_url = await resolver(
                            registry_name,
                            browser_session,
                            supplied_page_url,
                        )
                        checker = getattr(active_tools.registry, "check_action_available", None)
                        if callable(checker):
                            checker(
                                registry_name,
                                page_url=page_url,
                                display_name=public_name,
                            )

                    # Readiness guard: indexed actions fail with a typed error and a
                    # refresh hint before Pydantic produces a raw schema error.
                    if "index" in kwargs:
                        if isinstance(par_model, type) and issubclass(par_model, IndexedAction):
                            kwargs["index"] = validate_index_value(kwargs["index"], action=public_name)
                        elif kwargs["index"] is None:
                            field_info = par_model.model_fields.get("index")
                            if field_info and field_info.is_required():
                                raise ValueError(
                                    f"{public_name}() requires a valid element index, got index=None. "
                                    f"Read the current browser state and use an [i_N] index from the DOM tree."
                                )

                    # Create params from kwargs
                    try:
                        params = par_model(**kwargs)
                    except ValidationError as e:
                        readiness = readiness_error_from_validation_error(e)
                        if readiness is not None:
                            raise readiness.with_action(public_name) from e
                        raise ValueError(f"Invalid parameters for {public_name}: {e}") from e
                    except Exception as e:
                        raise ValueError(f"Invalid parameters for {public_name}: {e}") from e

                    # Special validation for done() - enforce minimal code cell
                    if public_name == "done":
                        consecutive_failures = namespace.get("_consecutive_errors")
                        if consecutive_failures and consecutive_failures > 3:
                            pass

                        else:
                            # Check if there are multiple Python blocks in this response
                            all_blocks = namespace.get("_all_code_blocks", {})
                            python_blocks = [k for k in sorted(all_blocks.keys()) if k.startswith("python_")]

                            if len(python_blocks) > 1:
                                msg = (
                                    "done() should be the ONLY code block in the response.\n"
                                    "You have multiple Python blocks in this response. "
                                    "Consider calling done() in a separate response "
                                    "Now verify the last output and if it satisfies the task, "
                                    "call done(), else continue working."
                                )
                                print(msg)

                            # Get the current cell code from namespace (injected by service.py before execution)
                            current_code = namespace.get("_current_cell_code")
                            if current_code and isinstance(current_code, str):
                                # Count non-empty, non-comment lines
                                lines = [line.strip() for line in current_code.strip().split("\n")]
                                code_lines = [line for line in lines if line and not line.startswith("#")]

                                # Check if the line above await done() contains an if block
                                done_line_index = -1
                                for i, line in enumerate(reversed(code_lines)):
                                    if "await done()" in line or "await done(" in line:
                                        done_line_index = len(code_lines) - 1 - i
                                        break

                                has_if_above = False
                                has_else_above = False
                                has_elif_above = False
                                if done_line_index > 0:
                                    line_above = code_lines[done_line_index - 1]
                                    stripped_above = line_above.strip()
                                    has_if_above = stripped_above.startswith("if ") and stripped_above.endswith(":")
                                    has_else_above = stripped_above.startswith("else:")
                                    has_elif_above = stripped_above.startswith("elif ")
                                if has_if_above or has_else_above or has_elif_above:
                                    msg = (
                                        "done() should be called individually after verifying "
                                        "the result from any logic.\n"
                                        "Consider validating your output first, THEN call done() "
                                        "in a final step without if/else/elif blocks only if the "
                                        "task is truly complete."
                                    )
                                    logger.error(msg)
                                    print(msg)
                                    raise RuntimeError(msg)

                    # Build special context
                    special_context = {
                        "browser_session": browser_session,
                        "page_extraction_llm": page_extraction_llm,
                        "available_file_paths": available_file_paths,
                        "has_sensitive_data": False,  # Can be handled separately if needed
                        "file_system": file_system,
                    }

                    # Execute the action. Omit page_url when no value was supplied or
                    # resolved so an action's own default remains effective.
                    if page_url is not None:
                        special_context["page_url"] = page_url
                    result = await act_func(params=params, **special_context)

                    # For code-use mode, we want to return the result directly
                    # not wrapped in ActionResult
                    if hasattr(result, "extracted_content"):
                        # Special handling for done action - mark task as complete
                        if (
                            public_name == "done"
                            and hasattr(result, "is_done")
                            and result.is_done
                            and not getattr(result, "error", None)
                        ):
                            if completion_callback is not None:
                                completion_callback(result)
                            namespace["_task_done"] = True
                            namespace["_task_done_by_action"] = True
                            # Store the extracted content as the final result
                            if result.extracted_content:
                                namespace["_task_result"] = result.extracted_content
                            # Store the self-reported success status
                            if hasattr(result, "success"):
                                namespace["_task_success"] = result.success
                            # Store file attachments if present
                            if hasattr(result, "attachments") and result.attachments:
                                namespace["_task_attachments"] = result.attachments

                        # If there's extracted content, return it
                        if result.extracted_content:
                            return result.extracted_content
                        # If there's an error, raise it
                        if result.error:
                            raise RuntimeError(result.error)
                        # Otherwise return None
                        return None
                    return result

                return action_wrapper

            # Add the wrapper under its public alias while retaining the registry key.
            namespace[namespace_action_name] = make_action_wrapper(
                action_name,
                namespace_action_name,
                param_model,
                action_function,
            )

    async def human_click_text(text: str, *, exact: bool = True, role: str | None = None) -> str:
        """Click matching text with a stepped pointer path and a press hold.

        Costs about 0.9 to 1.3 s per click because the pointer stream carries
        human-like timing gaps. Use click_text() when speed matters more than
        behavioral realism.
        """
        from openbrowser.browser.humanize import humanized_click_text

        await humanized_click_text(browser_session, text, exact=exact, role=role)
        return f"Clicked {text!r} with a humanized pointer path"

    async def human_click_selector(selector: str, *, timeout: float = 5.0) -> str:  # noqa: ASYNC109 - polling owns the deadline
        """Click a CSS selector with a minimum-jerk pointer path and a press hold.

        Costs about 0.9 to 1.3 s per click because the pointer stream carries
        human-like timing gaps. Use click_selector() when speed matters more
        than behavioral realism.
        """
        from openbrowser.browser.humanize import humanized_click_selector

        validate_selector_input(selector, "human_click_selector")
        outcome = await humanized_click_selector(browser_session, selector, timeout=timeout)
        await _wait_for_click_navigation(outcome.get("nav_token"), timeout_seconds=timeout)
        return f"Clicked {selector!r} with a humanized pointer path"

    async def human_type(text: str, *, typo_rate: float = 0.0) -> str:
        """Type text with jittered per-character key events.

        Costs about 0.2 s per character. Set typo_rate to 0.02 to 0.05 for
        optional wrong-key and Backspace corrections. Typo mode verifies the
        wrong character and the restored field before continuing. Use
        send_keys() for bulk text.
        """
        from openbrowser.browser.humanize import humanized_type

        return await humanized_type(browser_session, text, typo_rate=typo_rate)

    if tools is not None:
        _bind_tools_into_namespace(tools)
    else:
        # Lazy default CodeAgentTools mode: avoid importing openbrowser.tools.service,
        # openbrowser.tools.views, and openbrowser.llm.* unless an indexed/dropdown/done
        # action is actually invoked. High-frequency navigation, tab, and keyboard actions
        # execute directly against BrowserSession with identical semantics.
        _tools_bound = False

        def _materialize_tools() -> Any:
            nonlocal _tools_bound
            resolved = _get_or_create_tools()
            if not _tools_bound:
                _tools_bound = True
                _bind_tools_into_namespace(resolved)
            return resolved

        async def _fast_navigate(url: str | None = None, new_tab: bool = False, **kwargs: Any) -> str:
            if url is None:
                url = kwargs.pop("url", None)
            if not isinstance(url, str) or type(new_tab) is not bool:
                _materialize_tools()
                return await namespace["navigate"](url=url, new_tab=new_tab, **kwargs)
            try:
                await browser_session.navigate_to(url, new_tab=new_tab, **kwargs)
                msg = f"🔗  Opened new tab with url {url}" if new_tab else f"🔗 Navigated to {url}"
                logger.info(msg)
                return msg
            except Exception as e:
                error_msg = str(e)
                browser_session.logger.error(f"❌ Navigation failed: {error_msg}")
                if isinstance(e, RuntimeError) and "CDP client not initialized" in error_msg:
                    raise RuntimeError(f"Browser connection error: {error_msg}") from e
                if "ERR_BLOCKED_BY_CLIENT" in error_msg:
                    raise RuntimeError(f"The browser blocked navigation to {url} ({error_msg})") from e
                if "ERR_CERT_" in error_msg:
                    raise RuntimeError(f"The browser rejected the TLS certificate for {url} ({error_msg})") from e
                from openbrowser.browser.navigation_errors import navigation_failure_message

                proxy_settings = getattr(getattr(browser_session, "browser_profile", None), "proxy", None)
                proxy_server = getattr(proxy_settings, "server", None) if proxy_settings is not None else None
                failure = navigation_failure_message(url, error_msg, proxy_server=proxy_server)
                if failure is not None:
                    raise RuntimeError(failure) from e
                raise RuntimeError(f"Navigation failed: {error_msg}") from e

        async def _fast_switch(tab_id: str | None = None, **kwargs: Any) -> str:
            if tab_id is None:
                tab_id = kwargs.pop("tab_id", None)
            if not isinstance(tab_id, str) or kwargs:
                _materialize_tools()
                return await namespace["switch"](tab_id=tab_id, **kwargs)
            from openbrowser.browser.events import SwitchTabEvent
            from openbrowser.browser.focus import FocusTargetError, FocusTransitionBudget
            from openbrowser.browser.tabs import TabError

            budget = FocusTransitionBudget.start()
            try:
                target_id = await asyncio.wait_for(
                    browser_session.get_target_id_from_tab_id(tab_id),
                    timeout=max(0.001, budget.remaining()),
                )
                switch_event = SwitchTabEvent(
                    target_id=target_id,
                    focus_deadline_monotonic=budget.deadline,
                )
                switch_event.event_timeout = max(
                    0.001,
                    min(switch_event.event_timeout or budget.remaining(), budget.remaining()),
                )
                event = browser_session.event_bus.dispatch(switch_event)
                new_target_id = await event.event_result(
                    timeout=max(0.001, budget.remaining()),
                    raise_if_any=True,
                    raise_if_none=False,
                )
                memory = f"Switched to tab #{new_target_id[-4:]}" if new_target_id else f"Switched to tab #{tab_id}"
                logger.info(f"🔄  {memory}")
                return memory
            except (TabError, TimeoutError, FocusTargetError):
                _materialize_tools()
                return await namespace["switch"](tab_id=tab_id)
            except Exception as error:
                raise RuntimeError(f"Failed to switch to tab {tab_id}: {type(error).__name__}: {error}") from error

        async def _fast_close(tab_id: str | None = None, **kwargs: Any) -> str:
            if tab_id is None:
                tab_id = kwargs.pop("tab_id", None)
            if not isinstance(tab_id, str) or kwargs:
                _materialize_tools()
                return await namespace["close"](tab_id=tab_id, **kwargs)
            from openbrowser.browser.events import CloseTabEvent
            from openbrowser.browser.focus import FocusTargetError, FocusTransitionBudget
            from openbrowser.browser.tabs import TabError

            budget = FocusTransitionBudget.start()
            try:
                target_id = await asyncio.wait_for(
                    browser_session.get_target_id_from_tab_id(tab_id),
                    timeout=max(0.001, budget.remaining()),
                )
                close_event = CloseTabEvent(
                    target_id=target_id,
                    focus_deadline_monotonic=budget.deadline,
                )
                close_event.event_timeout = max(
                    0.001,
                    min(close_event.event_timeout or budget.remaining(), budget.remaining()),
                )
                event = browser_session.event_bus.dispatch(close_event)
                await event.event_result(
                    timeout=max(0.001, budget.remaining()),
                    raise_if_any=True,
                    raise_if_none=False,
                )
                memory = f"Closed tab #{target_id[-4:]}"
                logger.info(f"❌  {memory}")
                return memory
            except (TabError, TimeoutError, FocusTargetError):
                _materialize_tools()
                return await namespace["close"](tab_id=tab_id)
            except Exception as error:
                raise RuntimeError(f"Failed to close tab {tab_id}: {type(error).__name__}: {error}") from error

        async def _fast_send_keys(keys: str | None = None, **kwargs: Any) -> str:
            if keys is None:
                keys = kwargs.pop("keys", None)
            if not isinstance(keys, str) or kwargs:
                _materialize_tools()
                return await namespace["send_keys"](keys=keys, **kwargs)
            from openbrowser.browser.events import SendKeysEvent

            try:
                event = browser_session.event_bus.dispatch(SendKeysEvent(keys=keys))
                await event
                await event.event_result(raise_if_any=True, raise_if_none=False)
                memory = f"Sent keys: {keys}"
                logger.info(f"⌨️  {memory}")
                return memory
            except Exception as e:
                logger.error(f"Failed to dispatch SendKeysEvent: {type(e).__name__}: {e}")
                raise RuntimeError(f"Failed to send keys: {e!s}") from e

        async def _fast_wait(seconds: float = 3, **kwargs: Any) -> str:
            if kwargs:
                _materialize_tools()
                return await namespace["wait"](seconds=seconds, **kwargs)
            requested_seconds = float(seconds)
            if math.isfinite(requested_seconds):
                actual_seconds = min(max(requested_seconds, 0.0), 30.0)
            else:
                actual_seconds = 30.0 if requested_seconds > 0 else 0.0
            if actual_seconds != requested_seconds:
                memory = f"Waited for {actual_seconds:g} seconds (capped from {requested_seconds:g})"
            else:
                memory = f"Waited for {actual_seconds:g} seconds"
            await asyncio.sleep(actual_seconds)
            return memory

        async def _fast_go_back(*args: Any, **kwargs: Any) -> str:
            if args or kwargs:
                _materialize_tools()
                return await namespace["go_back"](*args, **kwargs)
            from openbrowser.browser.events import GoBackEvent

            try:
                event = browser_session.event_bus.dispatch(GoBackEvent())
                await event
                final_url = await event.event_result(raise_if_any=True, raise_if_none=False)
                return (
                    f"Navigated back to {final_url}" if isinstance(final_url, str) and final_url else "Navigated back"
                )
            except Exception as e:
                raise RuntimeError(f"Failed to go back: {e!s}") from e

        def _make_lazy_action(public_name: str):
            async def _lazy_wrapper(*args: Any, **kwargs: Any) -> Any:
                _materialize_tools()
                return await namespace[public_name](*args, **kwargs)

            _lazy_wrapper.__name__ = public_name
            return _lazy_wrapper

        namespace["navigate"] = _fast_navigate
        namespace["switch"] = _fast_switch
        namespace["close"] = _fast_close
        namespace["send_keys"] = _fast_send_keys
        namespace["wait"] = _fast_wait
        namespace["human_click_text"] = human_click_text
        namespace["human_click_selector"] = human_click_selector
        namespace["human_type"] = human_type
        namespace["go_back"] = _fast_go_back
        for _lazy_name in (
            "click",
            "click_xy",
            "done",
            "dropdown_options",
            "hover_xy",
            "input_text",
            "scroll",
            "scroll_xy",
            "select_dropdown",
            "upload_file",
        ):
            namespace[_lazy_name] = _make_lazy_action(_lazy_name)

    namespace["human_click_text"] = human_click_text
    namespace["human_click_selector"] = human_click_selector
    namespace["human_type"] = human_type
    namespace["reset_browser"] = reset_browser
    namespace["detect_captcha"] = detect_captcha
    namespace["wait_for_captcha"] = wait_for_captcha
    namespace["solve_captcha"] = solve_captcha
    namespace["solve_image_text"] = solve_image_text

    return namespace


def get_namespace_documentation(namespace: dict[str, Any]) -> str:
    """
    Generate documentation for all available functions in the namespace.

    Args:
            namespace: The namespace dictionary

    Returns:
            Markdown-formatted documentation string
    """
    docs = ["# Available Functions\n"]

    # Document each function
    for name, obj in sorted(namespace.items()):
        if callable(obj) and not name.startswith("_"):
            # Get function signature and docstring
            if hasattr(obj, "__doc__") and obj.__doc__:
                docs.append(f"## {name}\n")
                docs.append(f"{obj.__doc__}\n")

    return "\n".join(docs)


__all__ = sorted(name for name in __dir__() if not name.startswith("_"))
