"""Python reference implementation of the native-program-v1 recognizer.

Mirrors the Rust recognizer in ../../src/openbrowser/native_client/rust/src/ir.rs:
the same liveness pruning, docstring stripping, subset validation, helper
preflight, serialization, template normalization, and canonical hashing. The
capture step asserts byte-for-byte hash equality between this implementation and
the native `__recognize-program` subcommand.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from typing import Any

RECOGNIZER_VERSION = "native-program-v2"
LOCAL_ORIGIN = re.compile(r"http://127\.0\.0\.1:\d{1,5}")
RUN_OWNED_STATE = re.compile(r"/[^\s\"']*/storage_state\.json")
EXCEPTION_CLASSES = {
    "Exception",
    "RuntimeError",
    "LookupError",
    "ValueError",
    "TypeError",
    "OverflowError",
    "OSError",
    "TimeoutError",
    "KeyError",
    "IndexError",
    "EvaluateError",
}
HELPER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "navigate": ("url",),
    "click_selector": ("timeout", "visible_only"),
    "fill_selector": ("timeout",),
    "wait_for_selector": ("timeout",),
    "evaluate": (),
    "send_keys": ("keys",),
    "get_tabs": (),
    "switch": ("tab_id",),
    "close": ("tab_id",),
    "click_selector_and_wait_for_new_tab": ("timeout",),
    "wait_for_download": ("timeout", "url", "lookback", "download_ref"),
}
HELPER_MAX_POSITIONAL = {
    "navigate": 1,
    "click_selector": 1,
    "fill_selector": 2,
    "wait_for_selector": 1,
    "evaluate": 1,
    "send_keys": 0,
    "get_tabs": 0,
    "switch": 1,
    "close": 1,
    "click_selector_and_wait_for_new_tab": 1,
    "wait_for_download": 0,
}
HELPER_REQUIRED_POSITIONAL = {
    "click_selector": 1,
    "fill_selector": 2,
    "wait_for_selector": 1,
    "evaluate": 1,
    "click_selector_and_wait_for_new_tab": 1,
}
BINOPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mult",
    ast.Div: "div",
    ast.Mod: "mod",
    ast.Pow: "pow",
    ast.LShift: "lshift",
    ast.RShift: "rshift",
    ast.BitOr: "bitor",
    ast.BitXor: "bitxor",
    ast.BitAnd: "bitand",
    ast.FloorDiv: "floordiv",
    ast.MatMult: "matmult",
}
UNARY = {ast.Invert: "invert", ast.Not: "not", ast.UAdd: "uadd", ast.USub: "usub"}
BOOLOPS = {ast.And: "and", ast.Or: "or"}
CMPOPS = {
    ast.Eq: "eq",
    ast.NotEq: "not_eq",
    ast.Lt: "lt",
    ast.LtE: "lt_e",
    ast.Gt: "gt",
    ast.GtE: "gt_e",
    ast.Is: "is",
    ast.IsNot: "is_not",
    ast.In: "in",
    ast.NotIn: "not_in",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def template_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: template_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [template_value(item) for item in value]
    if isinstance(value, str):
        return LOCAL_ORIGIN.sub(
            "http://127.0.0.1:<fixture>",
            RUN_OWNED_STATE.sub("<run>/storage_state.json", value),
        )
    return value


def program_template_sha256(ir: Any) -> str:
    return canonical_sha256(template_value(ir))


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def _target_names(target: ast.AST, names: set[str]) -> None:
    if isinstance(target, ast.Name):
        names.add(target.id)
        return
    if isinstance(target, ast.Tuple):
        for element in target.elts:
            _target_names(element, names)
        return
    _expr_names(target, names)


def _expr_names(node: ast.AST, names: set[str]) -> None:
    """Mirror collect_expr_names in ir.rs exactly (attribute adds only its base)."""
    if isinstance(node, ast.Name):
        names.add(node.id)
        return
    if isinstance(node, (ast.List, ast.Tuple)):
        for element in node.elts:
            _expr_names(element, names)
        return
    if isinstance(node, ast.Dict):
        for key in node.keys:
            if key is not None:
                _expr_names(key, names)
        for value in node.values:
            _expr_names(value, names)
        return
    if isinstance(node, ast.Subscript):
        _expr_names(node.value, names)
        _expr_names(node.slice, names)
        return
    if isinstance(node, ast.Attribute):
        _expr_names(node.value, names)
        return
    if isinstance(node, ast.Call):
        _expr_names(node.func, names)
        for argument in node.args:
            _expr_names(argument, names)
        for keyword in node.keywords:
            _expr_names(keyword.value, names)
        return
    if isinstance(node, ast.Await):
        _expr_names(node.value, names)
        return
    if isinstance(node, ast.UnaryOp):
        _expr_names(node.operand, names)
        return
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            _expr_names(value, names)
        return
    if isinstance(node, ast.Compare):
        _expr_names(node.left, names)
        for comparator in node.comparators:
            _expr_names(comparator, names)
        return
    if isinstance(node, ast.BinOp):
        _expr_names(node.left, names)
        _expr_names(node.right, names)
        return
    if isinstance(node, ast.IfExp):
        _expr_names(node.test, names)
        _expr_names(node.body, names)
        _expr_names(node.orelse, names)
        return
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        _expr_names(node.elt, names)
        _generator_names(node.generators, names)
        return
    if isinstance(node, ast.DictComp):
        _expr_names(node.key, names)
        _expr_names(node.value, names)
        _generator_names(node.generators, names)
        return


def _generator_names(generators: list[ast.comprehension], names: set[str]) -> None:
    for generator in generators:
        _expr_names(generator.iter, names)
        for condition in generator.ifs:
            _expr_names(condition, names)


def _stmt_names(statement: ast.stmt, names: set[str]) -> None:
    """Mirror collect_stmt_names in ir.rs exactly."""
    if isinstance(statement, ast.Assign):
        _expr_names(statement.value, names)
        for target in statement.targets:
            _target_names(target, names)
        return
    if isinstance(statement, ast.AugAssign):
        _expr_names(statement.target, names)
        _expr_names(statement.value, names)
        return
    if isinstance(statement, ast.Expr):
        _expr_names(statement.value, names)
        return
    if isinstance(statement, ast.If):
        _expr_names(statement.test, names)
        for item in statement.body:
            _stmt_names(item, names)
        for item in statement.orelse:
            _stmt_names(item, names)
        return
    if isinstance(statement, ast.While):
        _expr_names(statement.test, names)
        for item in statement.body:
            _stmt_names(item, names)
        return
    if isinstance(statement, ast.For):
        _expr_names(statement.iter, names)
        for item in statement.body:
            _stmt_names(item, names)
        return
    if isinstance(statement, ast.Try):
        for item in statement.body:
            _stmt_names(item, names)
        for handler in statement.handlers:
            if handler.type is not None:
                _expr_names(handler.type, names)
            for item in handler.body:
                _stmt_names(item, names)
        for item in statement.finalbody:
            _stmt_names(item, names)
        return
    if isinstance(statement, ast.Raise):
        if statement.exc is not None:
            _expr_names(statement.exc, names)
        return
    if isinstance(statement, ast.Return):
        if statement.value is not None:
            _expr_names(statement.value, names)
        return


def _names(node: ast.stmt) -> set[str]:
    found: set[str] = set()
    _stmt_names(node, found)
    return found


def _is_print_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"


def _validate_print_rule(body: list[ast.stmt]) -> None:
    prints = sum(1 for statement in body if isinstance(statement, ast.Expr) and _is_print_call(statement.value))
    if prints != 1:
        raise ValueError(f"exactly one module-level print statement is required, found {prints}")
    last = body[-1]
    if not isinstance(last, ast.Expr) or not isinstance(last.value, ast.Call):
        raise ValueError("the print statement must be the final module statement")
    call = last.value
    if not (isinstance(call.func, ast.Name) and call.func.id == "print"):
        raise ValueError("the final statement must be print(_json.dumps({...}))")
    if len(call.args) != 1 or call.keywords:
        raise ValueError("print must take exactly the json.dumps payload")
    dumps = call.args[0]
    if not isinstance(dumps, ast.Call) or not isinstance(dumps.func, ast.Attribute):
        raise ValueError("print must wrap _json.dumps(...)")
    if dumps.func.attr != "dumps" or not isinstance(dumps.func.value, ast.Name) or dumps.func.value.id != "_json":
        raise ValueError("print must wrap _json.dumps(...)")
    if len(dumps.args) != 1 or dumps.keywords or not isinstance(dumps.args[0], ast.Dict):
        raise ValueError("_json.dumps must take exactly one dict literal")


def _call_name(node: ast.Call) -> str | None:
    return node.func.id if isinstance(node.func, ast.Name) else None


def _validate_helper_call(node: ast.Call) -> None:
    name = _call_name(node)
    if name not in HELPER_MAX_POSITIONAL:
        return
    allowed = HELPER_KEYWORDS[name]
    if len(node.args) > HELPER_MAX_POSITIONAL[name]:
        raise ValueError(f"{name}() takes at most {HELPER_MAX_POSITIONAL[name]} positional arguments")
    required = HELPER_REQUIRED_POSITIONAL.get(name, 0)
    if len(node.args) < required:
        raise ValueError(f"{name}() requires {required} positional arguments")
    for keyword in node.keywords:
        if keyword.arg is None:
            raise ValueError("keyword unpacking is unsupported")
        if keyword.arg not in allowed:
            raise ValueError(f"{name}() got an unexpected keyword argument '{keyword.arg}'")


def _validate_attribute(node: ast.Attribute) -> None:
    attr = node.attr
    value = node.value
    if isinstance(value, ast.Name):
        base = value.id
        if (base, attr) in {
            ("asyncio", "get_event_loop"),
            ("asyncio", "get_running_loop"),
            ("asyncio", "sleep"),
            ("asyncio", "create_task"),
            ("_json", "dumps"),
            ("browser", "export_storage_state"),
        }:
            return
        if attr in ("get", "items", "lower"):
            return
        raise ValueError(f"unsupported attribute {attr!r} on name {base!r}")
    if isinstance(value, ast.Call):
        func = value.func
        if (
            isinstance(func, ast.Attribute)
            and attr == "time"
            and isinstance(func.value, ast.Name)
            and func.value.id == "asyncio"
            and func.attr in ("get_event_loop", "get_running_loop")
        ):
            return
        if attr in ("get", "items", "lower"):
            return
        raise ValueError(f"unsupported attribute {attr!r} on a call result")
    if attr in ("get", "items", "lower"):
        return
    raise ValueError(f"unsupported attribute {attr!r}")


def _serialize_target(node: ast.AST) -> dict:
    if isinstance(node, ast.Name):
        return {"kind": "name_target", "name": node.id}
    if isinstance(node, ast.Subscript):
        return {"kind": "subscript_target", "base": _serialize_expr(node.value), "index": _serialize_expr(node.slice)}
    if isinstance(node, ast.Tuple):
        return {"kind": "tuple_target", "items": [_serialize_target(item) for item in node.elts]}
    raise ValueError(f"unsupported assignment target: {type(node).__name__}")


def _serialize_generators(generators: list[ast.comprehension]) -> list[dict]:
    if len(generators) != 1:
        raise ValueError("comprehensions must have exactly one for clause")
    generator = generators[0]
    if generator.is_async:
        raise ValueError("async comprehensions are unsupported")
    return [
        {
            "kind": "generator",
            "target": _serialize_target(generator.target),
            "iter": _serialize_expr(generator.iter),
            "ifs": [_serialize_expr(condition) for condition in generator.ifs],
        }
    ]


def _serialize_expr(node: ast.AST) -> dict:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, str):
            if any(ord(character) < 0x20 or ord(character) > 0x7E for character in value):
                raise ValueError("string literals must be printable ASCII")
            return {"kind": "const", "value": value}
        if value is None or isinstance(value, bool):
            return {"kind": "const", "value": value}
        if isinstance(value, int):
            if not -(2**63) <= value < 2**63:
                raise ValueError("integer literal outside i64")
            return {"kind": "const", "value": value}
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("non-finite float literals are unsupported")
            return {"kind": "const", "value": value}
        raise ValueError("unsupported constant literal")
    if isinstance(node, ast.Name):
        return {"kind": "name", "id": node.id}
    if isinstance(node, (ast.List, ast.Tuple)):
        kind = "list" if isinstance(node, ast.List) else "tuple"
        return {"kind": kind, "elts": [_serialize_expr(item) for item in node.elts]}
    if isinstance(node, ast.Dict):
        if any(key is None for key in node.keys):
            raise ValueError("dict unpacking is unsupported")
        return {
            "kind": "dict",
            "keys": [_serialize_expr(key) for key in node.keys],
            "values": [_serialize_expr(value) for value in node.values],
        }
    if isinstance(node, ast.Subscript):
        return {"kind": "subscript", "value": _serialize_expr(node.value), "index": _serialize_expr(node.slice)}
    if isinstance(node, ast.Attribute):
        _validate_attribute(node)
        return {"kind": "attribute", "value": _serialize_expr(node.value), "attr": node.attr}
    if isinstance(node, ast.Call):
        _validate_helper_call(node)
        kwargs = []
        for keyword in node.keywords:
            if keyword.arg is None:
                raise ValueError("keyword unpacking is unsupported")
            kwargs.append({"name": keyword.arg, "value": _serialize_expr(keyword.value)})
        return {
            "kind": "call",
            "func": _serialize_expr(node.func),
            "args": [_serialize_expr(argument) for argument in node.args],
            "kwargs": kwargs,
        }
    if isinstance(node, ast.Await):
        return {"kind": "await", "value": _serialize_expr(node.value)}
    if isinstance(node, ast.UnaryOp):
        return {"kind": "unary", "op": UNARY[type(node.op)], "operand": _serialize_expr(node.operand)}
    if isinstance(node, ast.BoolOp):
        return {"kind": "boolop", "op": BOOLOPS[type(node.op)], "values": [_serialize_expr(value) for value in node.values]}
    if isinstance(node, ast.Compare):
        return {
            "kind": "compare",
            "left": _serialize_expr(node.left),
            "ops": [CMPOPS[type(op)] for op in node.ops],
            "comparators": [_serialize_expr(item) for item in node.comparators],
        }
    if isinstance(node, ast.BinOp):
        return {"kind": "binop", "left": _serialize_expr(node.left), "op": BINOPS[type(node.op)], "right": _serialize_expr(node.right)}
    if isinstance(node, ast.IfExp):
        return {"kind": "ifexp", "test": _serialize_expr(node.test), "body": _serialize_expr(node.body), "orelse": _serialize_expr(node.orelse)}
    if isinstance(node, ast.ListComp):
        return {"kind": "comprehension", "form": "list", "elt": _serialize_expr(node.elt), "generators": _serialize_generators(node.generators)}
    if isinstance(node, ast.GeneratorExp):
        return {"kind": "comprehension", "form": "generator", "elt": _serialize_expr(node.elt), "generators": _serialize_generators(node.generators)}
    if isinstance(node, ast.DictComp):
        return {
            "kind": "comprehension",
            "form": "dict",
            "key": _serialize_expr(node.key),
            "value": _serialize_expr(node.value),
            "generators": _serialize_generators(node.generators),
        }
    raise ValueError(f"unsupported expression: {type(node).__name__}")


def _serialize_stmt(node: ast.stmt) -> dict:
    if isinstance(node, ast.Assign):
        if len(node.targets) != 1:
            raise ValueError("chained assignment is unsupported")
        return {"kind": "assign", "target": _serialize_target(node.targets[0]), "value": _serialize_expr(node.value)}
    if isinstance(node, ast.AugAssign):
        return {"kind": "aug_assign", "target": _serialize_target(node.target), "op": BINOPS[type(node.op)], "value": _serialize_expr(node.value)}
    if isinstance(node, ast.Expr):
        return {"kind": "expr", "value": _serialize_expr(node.value)}
    if isinstance(node, ast.If):
        return {
            "kind": "if",
            "test": _serialize_expr(node.test),
            "body": [_serialize_stmt(item) for item in node.body],
            "orelse": [_serialize_stmt(item) for item in node.orelse],
        }
    if isinstance(node, ast.While):
        if node.orelse:
            raise ValueError("while-else is unsupported")
        return {"kind": "while", "test": _serialize_expr(node.test), "body": [_serialize_stmt(item) for item in node.body]}
    if isinstance(node, ast.For):
        if node.orelse:
            raise ValueError("for-else is unsupported")
        return {
            "kind": "for",
            "target": _serialize_target(node.target),
            "iter": _serialize_expr(node.iter),
            "body": [_serialize_stmt(item) for item in node.body],
        }
    if isinstance(node, ast.Try):
        if node.orelse:
            raise ValueError("try-else is unsupported")
        handlers = []
        for handler in node.handlers:
            if handler.type is None:
                handler_type = None
            elif isinstance(handler.type, ast.Name) and handler.type.id in EXCEPTION_CLASSES:
                handler_type = _serialize_expr(handler.type)
            else:
                raise ValueError("except type must be a documented exception class")
            handlers.append({
                "kind": "handler",
                "type": handler_type,
                "name": handler.name,
                "body": [_serialize_stmt(item) for item in handler.body],
            })
        return {
            "kind": "try",
            "body": [_serialize_stmt(item) for item in node.body],
            "handlers": handlers,
            "finalbody": [_serialize_stmt(item) for item in node.finalbody],
        }
    if isinstance(node, ast.Raise):
        if node.cause is not None:
            raise ValueError("raise-from is unsupported")
        return {"kind": "raise", "exc": _serialize_expr(node.exc) if node.exc is not None else None}
    if isinstance(node, ast.Return):
        return {"kind": "return", "value": _serialize_expr(node.value) if node.value is not None else None}
    if isinstance(node, ast.Break):
        return {"kind": "break"}
    if isinstance(node, ast.Continue):
        return {"kind": "continue"}
    if isinstance(node, ast.Pass):
        return {"kind": "pass"}
    raise ValueError(f"unsupported statement: {type(node).__name__}")


def _serialize_def(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict:
    args = node.args
    if args.posonlyargs or args.vararg or args.kwarg or args.kwonlyargs:
        raise ValueError("varargs and keyword-only parameters are unsupported")
    defaults = [None] * (len(args.args) - len(args.defaults)) + list(args.defaults)
    params = []
    for parameter, default in zip(args.args, defaults):
        params.append({
            "kind": "param",
            "name": parameter.arg,
            "default": _serialize_expr(default) if default is not None else None,
        })
    body = [_serialize_stmt(item) for item in _strip_docstring(node.body)]
    return {
        "kind": "def",
        "name": node.name,
        "params": params,
        "body": body,
        "async": isinstance(node, ast.AsyncFunctionDef),
    }


BUILTIN_CALLS = {
    "range", "reversed", "next", "str", "len", "round", "dict", "list", "print", "bool",
}
HELPER_CALLS = {
    "navigate", "click_selector", "fill_selector", "wait_for_selector", "evaluate", "send_keys",
    "get_tabs", "switch", "close", "click_selector_and_wait_for_new_tab", "wait_for_download",
}


def _known_call_name(name: str, defined: set[str]) -> bool:
    return name in HELPER_CALLS or name in BUILTIN_CALLS or name in EXCEPTION_CLASSES or name in defined


def _validate_call_expr(node: ast.AST, defined: set[str]) -> None:
    """Mirror validate_call_names_expr in ir.rs: only name calls are checked."""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and not _known_call_name(node.func.id, defined):
            raise ValueError(f"unsupported call: {node.func.id}")
        _validate_call_expr(node.func, defined)
        for argument in node.args:
            _validate_call_expr(argument, defined)
        for keyword in node.keywords:
            _validate_call_expr(keyword.value, defined)
        return
    for child in ast.iter_child_nodes(node):
        _validate_call_expr(child, defined)


def _validate_call_stmt(statement: ast.stmt, defined: set[str]) -> None:
    _validate_call_expr(statement, defined)


def recognize(code: str) -> dict:
    module = ast.parse(code, filename="<openbrowser-native>")
    imports: list[dict] = []
    defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    body: list[ast.stmt] = []
    for statement in module.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                alias_name = alias.asname or alias.name
                if (alias.name, alias_name) in {("asyncio", "asyncio"), ("json", "_json")}:
                    imports.append({"kind": "import", "module": alias.name, "alias": alias_name})
                else:
                    raise ValueError(f"unsupported import: {alias.name} as {alias_name}")
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs[statement.name] = statement
        else:
            body.append(statement)
    body = _strip_docstring(body)
    if not body:
        raise ValueError("empty program")
    _validate_print_rule(body)
    referenced: set[str] = set()
    for statement in body:
        referenced |= _names(statement)
    reachable: set[str] = set()
    while True:
        added = {name for name in referenced if name in defs and name not in reachable}
        if not added:
            break
        reachable |= added
        for name in reachable:
            for statement in defs[name].body:
                referenced |= _names(statement)
    for statement in body:
        _validate_call_stmt(statement, set(defs))
    for name in reachable:
        for statement in defs[name].body:
            _validate_call_stmt(statement, set(defs))
    ir = {
        "kind": "module",
        "imports": imports,
        "defs": [_serialize_def(defs[name]) for name in defs if name in reachable],
        "body": [_serialize_stmt(statement) for statement in body],
    }
    return {
        "recognizer_version": RECOGNIZER_VERSION,
        "ir": ir,
        "sha256": canonical_sha256(ir),
        "template_sha256": program_template_sha256(ir),
        "reachable": sorted(reachable),
    }
