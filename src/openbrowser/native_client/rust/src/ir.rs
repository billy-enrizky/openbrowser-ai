//! Native-program-v1: validation, liveness pruning, and canonical IR.
//!
//! The recognizer parses the documented M2 subset, drops unreachable
//! definitions before validating them, validates only reachable code, checks
//! every helper call's arity and keywords, and serializes the pruned module to
//! the normative IR whose canonical hash pins the program.

use std::collections::HashSet;

use rustpython_parser::ast::{self, Constant, Expr, Stmt};
use rustpython_parser::Parse;
use serde_json::{json, Value};

use crate::canonical::canonical_sha256;
use crate::send_keys::supported as send_keys_supported;

pub const RECOGNIZER_VERSION: &str = "native-program-v2";

#[derive(Debug)]
pub struct NativeProgram {
    pub reachable: HashSet<String>,
    pub ir: Value,
    pub sha256: String,
    pub structured_output: bool,
}

enum DefRef<'a> {
    Sync(&'a ast::StmtFunctionDef),
    Async(&'a ast::StmtAsyncFunctionDef),
}

impl<'a> DefRef<'a> {
    fn name(&self) -> &str {
        match self {
            DefRef::Sync(node) => node.name.as_str(),
            DefRef::Async(node) => node.name.as_str(),
        }
    }

    fn args(&self) -> &ast::Arguments {
        match self {
            DefRef::Sync(node) => &node.args,
            DefRef::Async(node) => &node.args,
        }
    }

    fn body(&self) -> &[Stmt] {
        match self {
            DefRef::Sync(node) => &node.body,
            DefRef::Async(node) => &node.body,
        }
    }

    fn is_async(&self) -> bool {
        matches!(self, DefRef::Async(_))
    }
}

fn strip_docstring_refs<'a>(body: &'a [&'a Stmt]) -> &'a [&'a Stmt] {
    if let Some(Stmt::Expr(node)) = body.first() {
        if matches!(
            node.value.as_ref(),
            Expr::Constant(ast::ExprConstant {
                value: Constant::Str(_),
                ..
            })
        ) {
            return &body[1..];
        }
    }
    body
}

fn strip_docstring(body: &[Stmt]) -> &[Stmt] {
    if let Some(Stmt::Expr(node)) = body.first() {
        if matches!(
            node.value.as_ref(),
            Expr::Constant(ast::ExprConstant {
                value: Constant::Str(_),
                ..
            })
        ) {
            return &body[1..];
        }
    }
    body
}

pub fn recognize_program(code: &str) -> Result<NativeProgram, String> {
    recognize_program_inner(code)
}

/// Recognize the broader native MCP program shape. The structured final JSON
/// print is not required because MCP returns the interpreter's text output.
pub fn recognize_mcp_program(code: &str) -> Result<NativeProgram, String> {
    recognize_program_inner(code)
}

fn recognize_program_inner(code: &str) -> Result<NativeProgram, String> {
    let suite = ast::Suite::parse(code, "<openbrowser-native>")
        .map_err(|error| format!("parse: {error}"))?;
    let mut imports: Vec<(String, String)> = Vec::new();
    let mut defs: Vec<DefRef> = Vec::new();
    let mut body: Vec<&Stmt> = Vec::new();
    for statement in &suite {
        match statement {
            Stmt::Import(node) => {
                for alias in &node.names {
                    let module = alias.name.as_str();
                    let alias_name = alias
                        .asname
                        .as_ref()
                        .map(|item| item.as_str().to_string())
                        .unwrap_or_else(|| module.to_string());
                    match (module, alias_name.as_str()) {
                        ("asyncio", "asyncio") | ("json", _) => {
                            imports.push((module.to_string(), alias_name));
                        }
                        _ => return Err(format!("unsupported import: {module} as {alias_name}")),
                    }
                }
            }
            Stmt::FunctionDef(node) => defs.push(DefRef::Sync(node)),
            Stmt::AsyncFunctionDef(node) => defs.push(DefRef::Async(node)),
            other => body.push(other),
        }
    }
    if body.is_empty() {
        return Err("empty program".to_string());
    }
    let body: Vec<&Stmt> = strip_docstring_refs(&body).to_vec();
    if body.is_empty() {
        return Err("empty program".to_string());
    }
    let structured_output = validate_print_rule(&body).is_ok();
    let defined: HashSet<String> = defs.iter().map(|def| def.name().to_string()).collect();
    let mut reachable: HashSet<String> = HashSet::new();
    let mut referenced = HashSet::new();
    for statement in &body {
        collect_stmt_names(statement, &mut referenced);
    }
    loop {
        let mut changed = false;
        for name in &referenced {
            if defined.contains(name) && reachable.insert(name.clone()) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut next = HashSet::new();
        for def in &defs {
            if reachable.contains(def.name()) {
                for statement in def.body() {
                    collect_stmt_names(statement, &mut next);
                }
            }
        }
        referenced.extend(next);
    }
    for statement in &body {
        validate_call_names_stmt(statement, &defined)?;
    }
    for def in &defs {
        if reachable.contains(def.name()) {
            for statement in def.body() {
                validate_call_names_stmt(statement, &defined)?;
            }
        }
    }

    let mut ir_imports = Vec::new();
    for (module, alias) in &imports {
        ir_imports.push(json!({"kind": "import", "module": module, "alias": alias}));
    }
    let mut ir_defs = Vec::new();
    for def in &defs {
        if !reachable.contains(def.name()) {
            continue;
        }
        ir_defs.push(serialize_def(def)?);
    }
    let mut ir_body = Vec::new();
    for statement in body {
        ir_body.push(serialize_stmt(statement)?);
    }
    let ir = json!({
        "kind": "module",
        "imports": ir_imports,
        "defs": ir_defs,
        "body": ir_body,
    });
    validate_screenshot_ir(&ir)?;
    let sha256 = canonical_sha256(&ir);
    Ok(NativeProgram {
        reachable,
        ir,
        sha256,
        structured_output,
    })
}

fn known_call_name(name: &str, defined: &HashSet<String>) -> bool {
    const BUILTINS: &[&str] = &[
        "range",
        "reversed",
        "next",
        "str",
        "len",
        "round",
        "dict",
        "list",
        "print",
        "bool",
        "int",
        "Path",
        "open",
        "__import__",
    ];
    const HELPERS: &[&str] = &[
        "navigate",
        "click_selector",
        "click_text",
        "human_click_selector",
        "human_type",
        "fill_selector",
        "fill_by_label",
        "wait_for_selector",
        "wait",
        "page_title",
        "page_text",
        "evaluate",
        "send_keys",
        "get_tabs",
        "switch",
        "close",
        "click_selector_and_wait_for_new_tab",
        "wait_for_download",
    ];
    HELPERS.contains(&name)
        || BUILTINS.contains(&name)
        || is_exception_class(name)
        || defined.contains(name)
}

fn validate_call_names_stmt(statement: &Stmt, defined: &HashSet<String>) -> Result<(), String> {
    match statement {
        Stmt::Assign(node) => {
            validate_call_names_target(&node.targets[0], defined)?;
            validate_call_names_expr(&node.value, defined)
        }
        Stmt::AugAssign(node) => {
            validate_call_names_expr(&node.target, defined)?;
            validate_call_names_expr(&node.value, defined)
        }
        Stmt::Expr(node) => validate_call_names_expr(&node.value, defined),
        Stmt::If(node) => {
            validate_call_names_expr(&node.test, defined)?;
            for item in node.body.iter().chain(node.orelse.iter()) {
                validate_call_names_stmt(item, defined)?;
            }
            Ok(())
        }
        Stmt::While(node) => {
            validate_call_names_expr(&node.test, defined)?;
            for item in &node.body {
                validate_call_names_stmt(item, defined)?;
            }
            Ok(())
        }
        Stmt::For(node) => {
            validate_call_names_expr(&node.iter, defined)?;
            for item in &node.body {
                validate_call_names_stmt(item, defined)?;
            }
            Ok(())
        }
        Stmt::Try(node) => {
            for item in node.body.iter().chain(node.finalbody.iter()) {
                validate_call_names_stmt(item, defined)?;
            }
            for handler in &node.handlers {
                let ast::ExceptHandler::ExceptHandler(handler) = handler;
                for item in &handler.body {
                    validate_call_names_stmt(item, defined)?;
                }
            }
            Ok(())
        }
        Stmt::Raise(node) => match &node.exc {
            Some(expression) => validate_call_names_expr(expression, defined),
            None => Ok(()),
        },
        Stmt::Return(node) => match &node.value {
            Some(expression) => validate_call_names_expr(expression, defined),
            None => Ok(()),
        },
        _ => Ok(()),
    }
}

fn validate_call_names_target(target: &Expr, defined: &HashSet<String>) -> Result<(), String> {
    match target {
        Expr::Tuple(node) => {
            for element in &node.elts {
                validate_call_names_target(element, defined)?;
            }
            Ok(())
        }
        other => validate_call_names_expr(other, defined),
    }
}

fn validate_call_names_expr(expression: &Expr, defined: &HashSet<String>) -> Result<(), String> {
    match expression {
        Expr::Call(node) => {
            if let Expr::Name(name) = node.func.as_ref() {
                if !known_call_name(name.id.as_str(), defined) {
                    return Err(format!("unsupported call: {}", name.id.as_str()));
                }
                if name.id.as_str() == "print" && !node.keywords.is_empty() {
                    return Err("print keyword arguments are unsupported".to_string());
                }
            }
            validate_call_names_expr(&node.func, defined)?;
            for argument in &node.args {
                validate_call_names_expr(argument, defined)?;
            }
            for keyword in &node.keywords {
                validate_call_names_expr(&keyword.value, defined)?;
            }
            Ok(())
        }
        Expr::List(node) => {
            for element in &node.elts {
                validate_call_names_expr(element, defined)?;
            }
            Ok(())
        }
        Expr::Tuple(node) => {
            for element in &node.elts {
                validate_call_names_expr(element, defined)?;
            }
            Ok(())
        }
        Expr::Dict(node) => {
            for key in node.keys.iter().flatten() {
                validate_call_names_expr(key, defined)?;
            }
            for value in &node.values {
                validate_call_names_expr(value, defined)?;
            }
            Ok(())
        }
        Expr::Slice(node) => {
            if let Some(expression) = node.lower.as_deref() {
                validate_call_names_expr(expression, defined)?;
            }
            if let Some(expression) = node.upper.as_deref() {
                validate_call_names_expr(expression, defined)?;
            }
            if let Some(expression) = node.step.as_deref() {
                validate_call_names_expr(expression, defined)?;
            }
            Ok(())
        }
        Expr::Subscript(node) => {
            validate_call_names_expr(&node.value, defined)?;
            validate_call_names_expr(&node.slice, defined)
        }
        Expr::Attribute(node) => validate_call_names_expr(&node.value, defined),
        Expr::Await(node) => validate_call_names_expr(&node.value, defined),
        Expr::UnaryOp(node) => validate_call_names_expr(&node.operand, defined),
        Expr::BoolOp(node) => {
            for value in &node.values {
                validate_call_names_expr(value, defined)?;
            }
            Ok(())
        }
        Expr::Compare(node) => {
            validate_call_names_expr(&node.left, defined)?;
            for comparator in &node.comparators {
                validate_call_names_expr(comparator, defined)?;
            }
            Ok(())
        }
        Expr::BinOp(node) => {
            validate_call_names_expr(&node.left, defined)?;
            validate_call_names_expr(&node.right, defined)
        }
        Expr::IfExp(node) => {
            validate_call_names_expr(&node.test, defined)?;
            validate_call_names_expr(&node.body, defined)?;
            validate_call_names_expr(&node.orelse, defined)
        }
        Expr::ListComp(node) => validate_call_names_expr(&node.elt, defined),
        Expr::GeneratorExp(node) => validate_call_names_expr(&node.elt, defined),
        Expr::DictComp(node) => {
            validate_call_names_expr(&node.key, defined)?;
            validate_call_names_expr(&node.value, defined)
        }
        _ => Ok(()),
    }
}

fn validate_print_rule(body: &[&Stmt]) -> Result<(), String> {
    let mut prints = 0;
    for statement in body {
        if let Stmt::Expr(node) = statement {
            if is_print_call(&node.value) {
                prints += 1;
            }
        }
    }
    if prints != 1 {
        return Err(format!(
            "exactly one module-level print statement is required, found {prints}"
        ));
    }
    let last = body.last().expect("non-empty body");
    let Stmt::Expr(node) = last else {
        return Err("the print statement must be the final module statement".to_string());
    };
    let Expr::Call(call) = node.value.as_ref() else {
        return Err("the final statement must be print(_json.dumps({...}))".to_string());
    };
    match call.func.as_ref() {
        Expr::Name(name) if name.id.as_str() == "print" => {}
        _ => return Err("the final statement must be print(_json.dumps({...}))".to_string()),
    }
    if call.args.len() != 1 || !call.keywords.is_empty() {
        return Err("print must take exactly the json.dumps payload".to_string());
    }
    let Expr::Call(dumps) = &call.args[0] else {
        return Err("print must wrap _json.dumps(...)".to_string());
    };
    match dumps.func.as_ref() {
        Expr::Attribute(attribute)
            if attribute.attr.as_str() == "dumps"
                && matches!(attribute.value.as_ref(), Expr::Name(name) if name.id.as_str() == "_json") =>
            {}
        _ => return Err("print must wrap _json.dumps(...)".to_string()),
    }
    if dumps.args.len() != 1 || !dumps.keywords.is_empty() {
        return Err("_json.dumps must take exactly one dict argument".to_string());
    }
    if !matches!(dumps.args[0], Expr::Dict(_)) {
        return Err("_json.dumps must take a dict literal".to_string());
    }
    Ok(())
}

fn is_print_call(expression: &Expr) -> bool {
    match expression {
        Expr::Call(call) => {
            matches!(call.func.as_ref(), Expr::Name(name) if name.id.as_str() == "print")
        }
        _ => false,
    }
}

fn serialize_def(def: &DefRef) -> Result<Value, String> {
    let args = def.args();
    if !args.posonlyargs.is_empty() {
        return Err("positional-only parameters are unsupported".to_string());
    }
    if args.vararg.is_some() || args.kwarg.is_some() || !args.kwonlyargs.is_empty() {
        return Err("varargs and keyword-only parameters are unsupported".to_string());
    }
    let mut params = Vec::new();
    for parameter in &args.args {
        let default = match &parameter.default {
            Some(expression) => serialize_expr(expression)?,
            None => Value::Null,
        };
        params.push(json!({
            "kind": "param",
            "name": parameter.def.arg.as_str(),
            "default": default,
        }));
    }
    let mut body = Vec::new();
    for statement in strip_docstring(def.body()) {
        body.push(serialize_stmt(statement)?);
    }
    Ok(json!({
        "kind": "def",
        "name": def.name(),
        "params": params,
        "body": body,
        "async": def.is_async(),
    }))
}

fn serialize_stmt(statement: &Stmt) -> Result<Value, String> {
    match statement {
        Stmt::Assign(node) => {
            if node.targets.len() != 1 {
                return Err("chained assignment is unsupported".to_string());
            }
            Ok(json!({
                "kind": "assign",
                "target": serialize_target(&node.targets[0])?,
                "value": serialize_expr(&node.value)?,
            }))
        }
        Stmt::AugAssign(node) => Ok(json!({
            "kind": "aug_assign",
            "target": serialize_target(&node.target)?,
            "op": operator_name(&node.op),
            "value": serialize_expr(&node.value)?,
        })),
        Stmt::Expr(node) => Ok(json!({
            "kind": "expr",
            "value": serialize_expr(&node.value)?,
        })),
        Stmt::If(node) => Ok(json!({
            "kind": "if",
            "test": serialize_expr(&node.test)?,
            "body": serialize_block(&node.body)?,
            "orelse": serialize_block(&node.orelse)?,
        })),
        Stmt::While(node) => {
            if !node.orelse.is_empty() {
                return Err("while-else is unsupported".to_string());
            }
            Ok(json!({
                "kind": "while",
                "test": serialize_expr(&node.test)?,
                "body": serialize_block(&node.body)?,
            }))
        }
        Stmt::For(node) => {
            if !node.orelse.is_empty() {
                return Err("for-else is unsupported".to_string());
            }
            Ok(json!({
                "kind": "for",
                "target": serialize_target(&node.target)?,
                "iter": serialize_expr(&node.iter)?,
                "body": serialize_block(&node.body)?,
            }))
        }
        Stmt::Try(node) => {
            if !node.orelse.is_empty() {
                return Err("try-else is unsupported".to_string());
            }
            let mut handlers = Vec::new();
            for handler in &node.handlers {
                let ast::ExceptHandler::ExceptHandler(handler) = handler;
                let (class, name) = handler_parts(handler)?;
                let mut body = Vec::new();
                for statement in &handler.body {
                    body.push(serialize_stmt(statement)?);
                }
                handlers.push(json!({
                    "kind": "handler",
                    "type": class,
                    "name": name,
                    "body": body,
                }));
            }
            Ok(json!({
                "kind": "try",
                "body": serialize_block(&node.body)?,
                "handlers": handlers,
                "finalbody": serialize_block(&node.finalbody)?,
            }))
        }
        Stmt::Raise(node) => {
            if node.cause.is_some() {
                return Err("raise-from is unsupported".to_string());
            }
            Ok(json!({
                "kind": "raise",
                "exc": match &node.exc {
                    Some(expression) => serialize_expr(expression)?,
                    None => Value::Null,
                },
            }))
        }
        Stmt::Return(node) => Ok(json!({
            "kind": "return",
            "value": match &node.value {
                Some(expression) => serialize_expr(expression)?,
                None => Value::Null,
            },
        })),
        Stmt::Break(_) => Ok(json!({"kind": "break"})),
        Stmt::Continue(_) => Ok(json!({"kind": "continue"})),
        Stmt::Pass(_) => Ok(json!({"kind": "pass"})),
        other => Err(format!(
            "unsupported statement: {}",
            statement_kind_name(other)
        )),
    }
}

fn serialize_block(statements: &[Stmt]) -> Result<Value, String> {
    let mut items = Vec::new();
    for statement in statements {
        items.push(serialize_stmt(statement)?);
    }
    Ok(Value::Array(items))
}

fn handler_parts(handler: &ast::ExceptHandlerExceptHandler) -> Result<(Value, Value), String> {
    let class = match &handler.type_ {
        Some(expression) => match expression.as_ref() {
            Expr::Name(name) if is_exception_class(name.id.as_str()) => serialize_expr(expression)?,
            _ => return Err("except type must be a documented exception class".to_string()),
        },
        None => Value::Null,
    };
    let name = match &handler.name {
        Some(name) => Value::String(name.as_str().to_string()),
        None => Value::Null,
    };
    Ok((class, name))
}

fn serialize_target(target: &Expr) -> Result<Value, String> {
    match target {
        Expr::Name(node) => Ok(json!({"kind": "name_target", "name": node.id.as_str()})),
        Expr::Subscript(node) => Ok(json!({
            "kind": "subscript_target",
            "base": serialize_expr(&node.value)?,
            "index": serialize_expr(&node.slice)?,
        })),
        Expr::Tuple(node) => {
            let mut items = Vec::new();
            for element in &node.elts {
                items.push(serialize_target(element)?);
            }
            Ok(json!({"kind": "tuple_target", "items": items}))
        }
        Expr::Starred(_) => Err("starred assignment targets are unsupported".to_string()),
        other => Err(format!(
            "unsupported assignment target: {}",
            expression_kind_name(other)
        )),
    }
}

fn serialize_expr(expression: &Expr) -> Result<Value, String> {
    match expression {
        Expr::Constant(node) => match &node.value {
            Constant::None => Ok(json!({"kind": "const", "value": Value::Null})),
            Constant::Bool(value) => Ok(json!({"kind": "const", "value": value})),
            Constant::Int(value) => {
                let text = value.to_string();
                let parsed: i64 = text
                    .parse()
                    .map_err(|_| "integer literal outside i64".to_string())?;
                Ok(json!({"kind": "const", "value": parsed}))
            }
            Constant::Float(value) => {
                if !value.is_finite() {
                    return Err("non-finite float literals are unsupported".to_string());
                }
                Ok(json!({"kind": "const", "value": value}))
            }
            Constant::Str(value) => {
                if let Some(ch) = value.chars().find(|ch| !is_supported_literal_char(*ch)) {
                    return Err(format!(
                        "string literals must contain supported characters in the native subset (found U+{:04X})",
                        ch as u32
                    ));
                }
                Ok(json!({"kind": "const", "value": value}))
            }
            _ => Err("unsupported constant literal".to_string()),
        },
        Expr::Name(node) => Ok(json!({"kind": "name", "id": node.id.as_str()})),
        Expr::List(node) => {
            let mut items = Vec::new();
            for element in &node.elts {
                items.push(serialize_expr(element)?);
            }
            Ok(json!({"kind": "list", "elts": items}))
        }
        Expr::Tuple(node) => {
            let mut items = Vec::new();
            for element in &node.elts {
                items.push(serialize_expr(element)?);
            }
            Ok(json!({"kind": "tuple", "elts": items}))
        }
        Expr::Dict(node) => {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for key in &node.keys {
                match key {
                    Some(key) => keys.push(serialize_expr(key)?),
                    None => return Err("dict unpacking is unsupported".to_string()),
                }
            }
            for value in &node.values {
                values.push(serialize_expr(value)?);
            }
            Ok(json!({"kind": "dict", "keys": keys, "values": values}))
        }
        Expr::Slice(node) => {
            let lower = match node.lower.as_deref() {
                Some(expression) => serialize_expr(expression)?,
                None => Value::Null,
            };
            let upper = match node.upper.as_deref() {
                Some(expression) => serialize_expr(expression)?,
                None => Value::Null,
            };
            let step = match node.step.as_deref() {
                Some(expression) => serialize_expr(expression)?,
                None => Value::Null,
            };
            Ok(json!({
                "kind": "slice",
                "lower": lower,
                "upper": upper,
                "step": step,
            }))
        }
        Expr::Subscript(node) => Ok(json!({
            "kind": "subscript",
            "value": serialize_expr(&node.value)?,
            "index": serialize_expr(&node.slice)?,
        })),
        Expr::Attribute(node) => {
            validate_attribute(node)?;
            Ok(json!({
                "kind": "attribute",
                "value": serialize_expr(&node.value)?,
                "attr": node.attr.as_str(),
            }))
        }
        Expr::Call(node) => serialize_call(node),
        Expr::Await(node) => Ok(json!({
            "kind": "await",
            "value": serialize_expr(&node.value)?,
        })),
        Expr::UnaryOp(node) => Ok(json!({
            "kind": "unary",
            "op": unary_name(&node.op),
            "operand": serialize_expr(&node.operand)?,
        })),
        Expr::BoolOp(node) => {
            let mut values = Vec::new();
            for value in &node.values {
                values.push(serialize_expr(value)?);
            }
            Ok(json!({
                "kind": "boolop",
                "op": boolop_name(&node.op),
                "values": values,
            }))
        }
        Expr::Compare(node) => {
            let mut ops = Vec::new();
            for op in &node.ops {
                ops.push(cmpop_name(op));
            }
            let mut comparators = Vec::new();
            for comparator in &node.comparators {
                comparators.push(serialize_expr(comparator)?);
            }
            Ok(json!({
                "kind": "compare",
                "left": serialize_expr(&node.left)?,
                "ops": ops,
                "comparators": comparators,
            }))
        }
        Expr::BinOp(node) => Ok(json!({
            "kind": "binop",
            "left": serialize_expr(&node.left)?,
            "op": operator_name(&node.op),
            "right": serialize_expr(&node.right)?,
        })),
        Expr::IfExp(node) => Ok(json!({
            "kind": "ifexp",
            "test": serialize_expr(&node.test)?,
            "body": serialize_expr(&node.body)?,
            "orelse": serialize_expr(&node.orelse)?,
        })),
        Expr::ListComp(node) => Ok(json!({
            "kind": "comprehension",
            "form": "list",
            "elt": serialize_expr(&node.elt)?,
            "generators": serialize_generators(&node.generators)?,
        })),
        Expr::GeneratorExp(node) => Ok(json!({
            "kind": "comprehension",
            "form": "generator",
            "elt": serialize_expr(&node.elt)?,
            "generators": serialize_generators(&node.generators)?,
        })),
        Expr::DictComp(node) => Ok(json!({
            "kind": "comprehension",
            "form": "dict",
            "key": serialize_expr(&node.key)?,
            "value": serialize_expr(&node.value)?,
            "generators": serialize_generators(&node.generators)?,
        })),
        other => Err(format!(
            "unsupported expression: {}",
            expression_kind_name(other)
        )),
    }
}

fn serialize_generators(generators: &[ast::Comprehension]) -> Result<Value, String> {
    if generators.len() != 1 {
        return Err("comprehensions must have exactly one for clause".to_string());
    }
    let generator = &generators[0];
    if generator.is_async {
        return Err("async comprehensions are unsupported".to_string());
    }
    let mut conditions = Vec::new();
    for condition in &generator.ifs {
        conditions.push(serialize_expr(condition)?);
    }
    Ok(Value::Array(vec![json!({
        "kind": "generator",
        "target": serialize_target(&generator.target)?,
        "iter": serialize_expr(&generator.iter)?,
        "ifs": conditions,
    })]))
}

fn serialize_call(node: &ast::ExprCall) -> Result<Value, String> {
    validate_path_method_call(node)?;
    validate_open_method_call(node)?;
    validate_screenshot_call(node)?;
    validate_send_keys_call(node)?;
    validate_viewport_call(node)?;
    validate_json_dumps_call(node)?;
    let mut keywords = Vec::new();
    for keyword in &node.keywords {
        let name = keyword
            .arg
            .as_ref()
            .ok_or_else(|| "keyword unpacking is unsupported".to_string())?;
        keywords.push(json!({
            "name": name.as_str(),
            "value": serialize_expr(&keyword.value)?,
        }));
    }
    if let Expr::Name(name) = node.func.as_ref() {
        validate_helper_call(name.id.as_str(), &node.args, &node.keywords)?;
    }
    let mut args = Vec::new();
    for argument in &node.args {
        args.push(serialize_expr(argument)?);
    }
    Ok(json!({
        "kind": "call",
        "func": serialize_expr(&node.func)?,
        "args": args,
        "kwargs": keywords,
    }))
}

fn is_path_constructor(expression: &Expr) -> bool {
    matches!(
        expression,
        Expr::Call(call)
            if matches!(
                call.func.as_ref(),
                Expr::Name(name) if name.id.as_str() == "Path"
            )
    )
}

fn is_supported_literal_char(ch: char) -> bool {
    if matches!(ch, ' ' | '\n' | '\r' | '\t') {
        return true;
    }
    if ch.is_control() || ch.is_whitespace() {
        return false;
    }
    !matches!(
        ch as u32,
        0x00AD
            | 0x061C
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0xE000..=0xF8FF
            | 0xF0000..=0xFFFFD
            | 0x100000..=0x10FFFD
    )
}

fn constant_str(expression: &Expr) -> Option<&str> {
    if let Expr::Constant(node) = expression {
        if let Constant::Str(value) = &node.value {
            return Some(value.as_str());
        }
    }
    None
}

fn constant_int(expression: &Expr) -> Option<i64> {
    if let Expr::Constant(node) = expression {
        if let Constant::Int(value) = &node.value {
            return value.to_string().parse::<i64>().ok();
        }
    }
    None
}

fn validate_viewport_call(node: &ast::ExprCall) -> Result<(), String> {
    let Expr::Attribute(attribute) = node.func.as_ref() else {
        return Ok(());
    };
    if !matches!(
        attribute.value.as_ref(),
        Expr::Name(name) if name.id.as_str() == "browser"
    ) || attribute.attr.as_str() != "_cdp_set_viewport"
    {
        return Ok(());
    }
    if node.args.len() != 2 {
        return Err(
            "browser._cdp_set_viewport() requires width and height integer literals".to_string(),
        );
    }
    for argument in &node.args {
        let Some(value) = constant_int(argument) else {
            return Err(
                "browser._cdp_set_viewport() width and height must be integer literals".to_string(),
            );
        };
        if !(1..=10_000).contains(&value) {
            return Err(
                "browser._cdp_set_viewport() width and height must be between 1 and 10000"
                    .to_string(),
            );
        }
    }
    let mut mobile_seen = false;
    for keyword in &node.keywords {
        let Some(name) = keyword.arg.as_ref() else {
            return Err("keyword unpacking is unsupported".to_string());
        };
        match name.as_str() {
            "mobile" if !mobile_seen => {
                mobile_seen = true;
                if constant_bool(&keyword.value).is_none() {
                    return Err(
                        "browser._cdp_set_viewport() mobile must be a bool literal".to_string()
                    );
                }
            }
            "mobile" => {
                return Err(
                    "browser._cdp_set_viewport() got duplicate keyword argument 'mobile'"
                        .to_string(),
                )
            }
            _ => {
                return Err(format!(
                    "browser._cdp_set_viewport() got an unexpected keyword argument '{}'",
                    name.as_str()
                ))
            }
        }
    }
    Ok(())
}

fn validate_send_keys_call(node: &ast::ExprCall) -> Result<(), String> {
    let Expr::Name(name) = node.func.as_ref() else {
        return Ok(());
    };
    if name.id.as_str() != "send_keys" {
        return Ok(());
    }
    if node.args.len() > 1 {
        return Err("send_keys() takes at most 1 positional argument".to_string());
    }
    let positional = match node.args.first() {
        Some(argument) => Some(
            constant_str(argument)
                .ok_or_else(|| "send_keys() argument must be a string literal".to_string())?,
        ),
        None => None,
    };
    let mut keyword_value: Option<&str> = None;
    for keyword in &node.keywords {
        let Some(argument) = keyword.arg.as_ref() else {
            return Err("keyword unpacking is unsupported".to_string());
        };
        if argument.as_str() != "keys" {
            return Err(format!(
                "send_keys() got an unexpected keyword argument '{}'",
                argument.as_str()
            ));
        }
        if keyword_value.is_some() {
            return Err("send_keys() got duplicate keyword argument 'keys'".to_string());
        }
        keyword_value = Some(
            constant_str(&keyword.value)
                .ok_or_else(|| "send_keys() keys must be a string literal".to_string())?,
        );
    }
    let value = match (positional, keyword_value) {
        (Some(_), Some(_)) => {
            return Err("send_keys() got multiple values for argument 'keys'".to_string())
        }
        (Some(value), None) | (None, Some(value)) => value,
        (None, None) => return Err("send_keys() requires a string literal argument".to_string()),
    };
    if !send_keys_supported(value) {
        return Err(format!(
            "send_keys() string is outside the native subset: {value:?}"
        ));
    }
    Ok(())
}

fn constant_bool(expression: &Expr) -> Option<bool> {
    if let Expr::Constant(node) = expression {
        if let Constant::Bool(value) = &node.value {
            return Some(*value);
        }
    }
    None
}

fn validate_json_dumps_call(node: &ast::ExprCall) -> Result<(), String> {
    let Expr::Attribute(attribute) = node.func.as_ref() else {
        return Ok(());
    };
    let Expr::Name(base) = attribute.value.as_ref() else {
        return Ok(());
    };
    if !matches!(base.id.as_str(), "json" | "_json") || attribute.attr.as_str() != "dumps" {
        return Ok(());
    }
    if node.args.len() != 1 {
        return Err("json.dumps() takes exactly one positional argument".to_string());
    }
    let mut indent_seen = false;
    let mut ensure_ascii_seen = false;
    let mut sort_keys_seen = false;
    for keyword in &node.keywords {
        let Some(name) = keyword.arg.as_ref() else {
            return Err("keyword unpacking is unsupported".to_string());
        };
        match name.as_str() {
            "indent" if !indent_seen => {
                indent_seen = true;
                let allowed = constant_none(&keyword.value)
                    || constant_int(&keyword.value).is_some_and(|value| value >= 0);
                if !allowed {
                    return Err(
                        "json.dumps() indent must be a non-negative integer or None".to_string()
                    );
                }
            }
            "ensure_ascii" if !ensure_ascii_seen => {
                ensure_ascii_seen = true;
                if constant_bool(&keyword.value).is_none() {
                    return Err("json.dumps() ensure_ascii must be a bool literal".to_string());
                }
            }
            "sort_keys" if !sort_keys_seen => {
                sort_keys_seen = true;
                if constant_bool(&keyword.value).is_none() {
                    return Err("json.dumps() sort_keys must be a bool literal".to_string());
                }
            }
            "indent" | "ensure_ascii" | "sort_keys" => {
                return Err(format!(
                    "json.dumps() got duplicate keyword argument '{name}'"
                ));
            }
            other => {
                return Err(format!(
                    "json.dumps() got an unexpected keyword argument '{other}'"
                ));
            }
        }
    }
    Ok(())
}

fn constant_none(expression: &Expr) -> bool {
    matches!(expression, Expr::Constant(node) if matches!(&node.value, Constant::None))
}

fn validate_screenshot_call(node: &ast::ExprCall) -> Result<(), String> {
    let Expr::Attribute(attribute) = node.func.as_ref() else {
        return Ok(());
    };
    if !matches!(
        attribute.value.as_ref(),
        Expr::Name(name) if name.id.as_str() == "browser"
    ) || attribute.attr.as_str() != "take_screenshot"
    {
        return Ok(());
    }
    if !node.args.is_empty() {
        return Err("browser.take_screenshot() takes keyword arguments only".to_string());
    }
    let mut path_seen = false;
    let mut full_page_seen = false;
    for keyword in &node.keywords {
        let Some(name) = keyword.arg.as_ref() else {
            return Err("keyword unpacking is unsupported".to_string());
        };
        match name.as_str() {
            "path" if !path_seen => {
                path_seen = true;
                match constant_str(&keyword.value) {
                    Some(path) if !path.is_empty() => {}
                    Some(_) => {
                        return Err("browser.take_screenshot() path must not be empty".to_string())
                    }
                    None => {
                        return Err(
                            "browser.take_screenshot() path must be a string literal".to_string()
                        )
                    }
                }
            }
            "full_page" if !full_page_seen => {
                full_page_seen = true;
                if constant_bool(&keyword.value).is_none() {
                    return Err(
                        "browser.take_screenshot() full_page must be a bool literal".to_string()
                    );
                }
            }
            "path" | "full_page" => {
                return Err(format!(
                    "browser.take_screenshot() got duplicate keyword argument '{}'",
                    name.as_str()
                ))
            }
            _ => {
                return Err(format!(
                    "browser.take_screenshot() got an unexpected keyword argument '{}'",
                    name.as_str()
                ))
            }
        }
    }
    if !path_seen {
        return Err("browser.take_screenshot() requires a path string".to_string());
    }
    Ok(())
}

fn is_screenshot_attribute(value: &Value) -> bool {
    value.get("kind").and_then(Value::as_str) == Some("attribute")
        && value.get("attr").and_then(Value::as_str) == Some("take_screenshot")
        && value
            .get("value")
            .and_then(|item| item.get("kind"))
            .and_then(Value::as_str)
            == Some("name")
        && value
            .get("value")
            .and_then(|item| item.get("id"))
            .and_then(Value::as_str)
            == Some("browser")
}

fn count_screenshot_attributes(value: &Value) -> usize {
    match value {
        Value::Array(items) => items.iter().map(count_screenshot_attributes).sum(),
        Value::Object(map) => {
            usize::from(is_screenshot_attribute(value))
                + map.values().map(count_screenshot_attributes).sum::<usize>()
        }
        _ => 0,
    }
}

fn is_allowed_screenshot_expr(value: &Value) -> bool {
    value.get("kind").and_then(Value::as_str) == Some("await")
        && value
            .get("value")
            .is_some_and(|inner| inner.get("kind").and_then(Value::as_str) == Some("call"))
        && value
            .get("value")
            .and_then(|inner| inner.get("func"))
            .is_some_and(is_screenshot_attribute)
        && value
            .get("value")
            .and_then(|inner| inner.get("args"))
            .and_then(Value::as_array)
            .is_some_and(|args| args.is_empty())
        && count_screenshot_attributes(value) == 1
}

fn count_allowed_screenshot_exprs(value: &Value) -> usize {
    match value {
        Value::Array(items) => items.iter().map(count_allowed_screenshot_exprs).sum(),
        Value::Object(map) => {
            if map.get("kind").and_then(Value::as_str) == Some("expr")
                && map.get("value").is_some_and(is_allowed_screenshot_expr)
            {
                return 1;
            }
            map.values().map(count_allowed_screenshot_exprs).sum()
        }
        _ => 0,
    }
}

fn validate_screenshot_ir(ir: &Value) -> Result<(), String> {
    let total = count_screenshot_attributes(ir);
    if total == 0 {
        return Ok(());
    }
    let allowed = count_allowed_screenshot_exprs(ir);
    if allowed != total {
        return Err(
            "browser.take_screenshot() is only supported as a standalone await statement"
                .to_string(),
        );
    }
    Ok(())
}

fn is_open_constructor(expression: &Expr) -> bool {
    matches!(
        expression,
        Expr::Call(call)
            if matches!(
                call.func.as_ref(),
                Expr::Name(name) if name.id.as_str() == "open"
            )
    )
}

fn open_mode(expression: &Expr) -> Option<&str> {
    let Expr::Call(call) = expression else {
        return None;
    };
    if !is_open_constructor(expression) || call.args.is_empty() || call.args.len() > 2 {
        return None;
    }
    if !call.keywords.is_empty() {
        return None;
    }
    let path_ok = constant_str(&call.args[0]).is_some() || is_path_constructor(&call.args[0]);
    if !path_ok {
        return None;
    }
    match call.args.get(1) {
        None => Some("r"),
        Some(mode) => constant_str(mode).filter(|value| matches!(*value, "r" | "w")),
    }
}

fn validate_open_method_call(node: &ast::ExprCall) -> Result<(), String> {
    let Expr::Attribute(attribute) = node.func.as_ref() else {
        return Ok(());
    };
    let Some(mode) = open_mode(&attribute.value) else {
        return Ok(());
    };
    if !node.keywords.is_empty() {
        return Err("open method keyword arguments are unsupported".to_string());
    }
    match attribute.attr.as_str() {
        "read" if node.args.is_empty() && mode == "r" => Ok(()),
        "write" if node.args.len() == 1 && mode == "w" => Ok(()),
        "read" => Err("read requires a read-only open() with no arguments".to_string()),
        "write" => Err("write requires a write-only open() with one argument".to_string()),
        _ => Ok(()),
    }
}

fn validate_path_method_call(node: &ast::ExprCall) -> Result<(), String> {
    let Expr::Attribute(attribute) = node.func.as_ref() else {
        return Ok(());
    };
    if !is_path_constructor(&attribute.value) {
        return Ok(());
    }
    if !node.keywords.is_empty() {
        return Err("Path method keyword arguments are unsupported".to_string());
    }
    match attribute.attr.as_str() {
        "read_text" if node.args.is_empty() => Ok(()),
        "write_text" if node.args.len() == 1 => Ok(()),
        "read_text" => Err("Path.read_text takes no arguments".to_string()),
        "write_text" => Err("Path.write_text takes exactly one argument".to_string()),
        _ => Ok(()),
    }
}

fn validate_attribute(node: &ast::ExprAttribute) -> Result<(), String> {
    let attr = node.attr.as_str();
    match node.value.as_ref() {
        Expr::Name(base) => match (base.id.as_str(), attr) {
            ("asyncio", "get_event_loop")
            | ("asyncio", "get_running_loop")
            | ("asyncio", "sleep")
            | ("asyncio", "create_task") => Ok(()),
            ("_json", "dumps") | ("json", "dumps") => Ok(()),
            ("browser", "export_storage_state")
            | ("browser", "take_screenshot")
            | ("browser", "_cdp_set_viewport") => Ok(()),
            (_, "get") | (_, "items") | (_, "lower") => Ok(()),
            (name, _) => Err(format!("unsupported attribute {attr:?} on name {name:?}")),
        },
        Expr::Call(call) => match (call.func.as_ref(), attr) {
            (Expr::Name(name), "read_text" | "write_text") if name.id.as_str() == "Path" => Ok(()),
            (Expr::Name(name), "read" | "write") if name.id.as_str() == "open" => Ok(()),
            (Expr::Name(name), "time") if name.id.as_str() == "__import__" => Ok(()),
            (Expr::Attribute(inner), "time")
                if matches!(inner.attr.as_str(), "get_event_loop" | "get_running_loop") =>
            {
                Ok(())
            }
            _ if matches!(attr, "get" | "items" | "lower") => Ok(()),
            _ => Err(format!("unsupported attribute {attr:?} on a call result")),
        },
        _ => match attr {
            "get" | "items" | "lower" => Ok(()),
            _ => Err(format!("unsupported attribute {attr:?}")),
        },
    }
}

fn validate_helper_call(
    name: &str,
    args: &[Expr],
    keywords: &[ast::Keyword],
) -> Result<(), String> {
    let allowed_keywords: &[&str] = match name {
        "navigate" => &["url"],
        "click_selector" => &["timeout", "visible_only"],
        "click_text" => &["exact", "timeout", "role"],
        "human_click_selector" => &["timeout"],
        "human_type" => &["typo_rate"],
        "fill_selector" => &["timeout"],
        "fill_by_label" => &["exact", "timeout"],
        "wait_for_selector" => &["timeout"],
        "wait" => &[],
        "page_title" => &[],
        "page_text" => &[],
        "evaluate" => &[],
        "send_keys" => &["keys"],
        "get_tabs" => &[],
        "switch" => &["tab_id"],
        "close" => &["tab_id"],
        "click_selector_and_wait_for_new_tab" => &["timeout"],
        "wait_for_download" => &["timeout", "url", "lookback", "download_ref"],
        "Path" => &[],
        "open" => &[],
        "__import__" => &[],
        _ => return Ok(()),
    };
    if name == "export_storage_state" {
        return Ok(());
    }
    let max_positional = match name {
        "navigate" => 1,
        "page_title" | "page_text" | "get_tabs" => 0,
        "click_selector"
        | "click_text"
        | "human_click_selector"
        | "human_type"
        | "wait_for_selector"
        | "wait"
        | "evaluate"
        | "switch"
        | "close"
        | "click_selector_and_wait_for_new_tab" => 1,
        "fill_selector" | "fill_by_label" => 2,
        "Path" => 1,
        "open" => 2,
        "__import__" => 1,
        "send_keys" => 1,
        "wait_for_download" => 0,
        _ => return Ok(()),
    };
    let required_positional = match name {
        "click_selector"
        | "click_text"
        | "human_click_selector"
        | "human_type"
        | "wait_for_selector"
        | "evaluate"
        | "click_selector_and_wait_for_new_tab" => 1,
        "fill_selector" | "fill_by_label" => 2,
        "Path" | "__import__" => 1,
        _ => 0,
    };
    if args.len() > max_positional {
        return Err(format!(
            "{name}() takes at most {max_positional} positional arguments"
        ));
    }
    if args.len() < required_positional {
        return Err(format!(
            "{name}() requires {required_positional} positional arguments"
        ));
    }
    if name == "__import__" {
        let module = args.first().and_then(constant_str);
        if module != Some("time") {
            return Err("__import__ is limited to the time module".to_string());
        }
    }
    if name == "open" {
        let path_ok = args.first().is_some_and(|expression| {
            constant_str(expression).is_some() || is_path_constructor(expression)
        });
        if !path_ok {
            return Err("open() path must be a string literal or Path(...)".to_string());
        }
        if let Some(mode) = args.get(1) {
            if !matches!(constant_str(mode), Some("r" | "w")) {
                return Err("open() mode must be the literal 'r' or 'w'".to_string());
            }
        }
    }
    for keyword in keywords {
        let Some(argument) = keyword.arg.as_ref() else {
            return Err("keyword unpacking is unsupported".to_string());
        };
        if !allowed_keywords.contains(&argument.as_str()) {
            return Err(format!(
                "{name}() got an unexpected keyword argument '{}'",
                argument.as_str()
            ));
        }
    }
    Ok(())
}

fn is_exception_class(name: &str) -> bool {
    matches!(
        name,
        "Exception"
            | "RuntimeError"
            | "LookupError"
            | "ValueError"
            | "TypeError"
            | "OverflowError"
            | "OSError"
            | "TimeoutError"
            | "KeyError"
            | "IndexError"
            | "EvaluateError"
    )
}

fn operator_name(op: &ast::Operator) -> &'static str {
    use ast::Operator::*;
    match op {
        Add => "add",
        Sub => "sub",
        Mult => "mult",
        Div => "div",
        Mod => "mod",
        Pow => "pow",
        LShift => "lshift",
        RShift => "rshift",
        BitOr => "bitor",
        BitXor => "bitxor",
        BitAnd => "bitand",
        FloorDiv => "floordiv",
        MatMult => "matmult",
    }
}

fn unary_name(op: &ast::UnaryOp) -> &'static str {
    use ast::UnaryOp::*;
    match op {
        Invert => "invert",
        Not => "not",
        UAdd => "uadd",
        USub => "usub",
    }
}

fn boolop_name(op: &ast::BoolOp) -> &'static str {
    use ast::BoolOp::*;
    match op {
        And => "and",
        Or => "or",
    }
}

fn cmpop_name(op: &ast::CmpOp) -> &'static str {
    use ast::CmpOp::*;
    match op {
        Eq => "eq",
        NotEq => "not_eq",
        Lt => "lt",
        LtE => "lt_e",
        Gt => "gt",
        GtE => "gt_e",
        Is => "is",
        IsNot => "is_not",
        In => "in",
        NotIn => "not_in",
    }
}

fn statement_kind_name(statement: &Stmt) -> &'static str {
    match statement {
        Stmt::AnnAssign(_) => "ann_assign",
        Stmt::Assert(_) => "assert",
        Stmt::Delete(_) => "delete",
        Stmt::Global(_) => "global",
        Stmt::Nonlocal(_) => "nonlocal",
        Stmt::ImportFrom(_) => "import_from",
        Stmt::Match(_) => "match",
        Stmt::With(_) => "with",
        Stmt::AsyncWith(_) => "async_with",
        Stmt::AsyncFor(_) => "async_for",
        Stmt::ClassDef(_) => "class",
        Stmt::TypeAlias(_) => "type_alias",
        _ => "other",
    }
}

fn expression_kind_name(expression: &Expr) -> &'static str {
    match expression {
        Expr::Slice(_) => "slice",
        Expr::Starred(_) => "starred",
        Expr::NamedExpr(_) => "named_expr",
        Expr::Lambda(_) => "lambda",
        Expr::JoinedStr(_) => "joined_str",
        Expr::FormattedValue(_) => "formatted_value",
        Expr::Yield(_) => "yield",
        Expr::YieldFrom(_) => "yield_from",
        Expr::Set(_) => "set",
        Expr::SetComp(_) => "set_comprehension",
        _ => "other",
    }
}

fn collect_stmt_names(statement: &Stmt, names: &mut HashSet<String>) {
    match statement {
        Stmt::Assign(node) => {
            collect_expr_names(&node.value, names);
            for target in &node.targets {
                collect_target_names(target, names);
            }
        }
        Stmt::AugAssign(node) => {
            collect_expr_names(&node.target, names);
            collect_expr_names(&node.value, names);
        }
        Stmt::Expr(node) => collect_expr_names(&node.value, names),
        Stmt::If(node) => {
            collect_expr_names(&node.test, names);
            for statement in &node.body {
                collect_stmt_names(statement, names);
            }
            for statement in &node.orelse {
                collect_stmt_names(statement, names);
            }
        }
        Stmt::While(node) => {
            collect_expr_names(&node.test, names);
            for statement in &node.body {
                collect_stmt_names(statement, names);
            }
        }
        Stmt::For(node) => {
            collect_expr_names(&node.iter, names);
            for statement in &node.body {
                collect_stmt_names(statement, names);
            }
        }
        Stmt::Try(node) => {
            for statement in &node.body {
                collect_stmt_names(statement, names);
            }
            for handler in &node.handlers {
                let ast::ExceptHandler::ExceptHandler(handler) = handler;
                if let Some(class) = &handler.type_ {
                    collect_expr_names(class, names);
                }
                for statement in &handler.body {
                    collect_stmt_names(statement, names);
                }
            }
            for statement in &node.finalbody {
                collect_stmt_names(statement, names);
            }
        }
        Stmt::Raise(node) => {
            if let Some(exception) = &node.exc {
                collect_expr_names(exception, names);
            }
        }
        Stmt::Return(node) => {
            if let Some(value) = &node.value {
                collect_expr_names(value, names);
            }
        }
        _ => {}
    }
}

fn collect_target_names(target: &Expr, names: &mut HashSet<String>) {
    match target {
        Expr::Name(node) => {
            names.insert(node.id.as_str().to_string());
        }
        Expr::Tuple(node) => {
            for element in &node.elts {
                collect_target_names(element, names);
            }
        }
        other => collect_expr_names(other, names),
    }
}

fn collect_expr_names(expression: &Expr, names: &mut HashSet<String>) {
    match expression {
        Expr::Name(node) => {
            names.insert(node.id.as_str().to_string());
        }
        Expr::List(node) => {
            for element in &node.elts {
                collect_expr_names(element, names);
            }
        }
        Expr::Tuple(node) => {
            for element in &node.elts {
                collect_expr_names(element, names);
            }
        }
        Expr::Dict(node) => {
            for key in node.keys.iter().flatten() {
                collect_expr_names(key, names);
            }
            for value in &node.values {
                collect_expr_names(value, names);
            }
        }
        Expr::Subscript(node) => {
            collect_expr_names(&node.value, names);
            collect_expr_names(&node.slice, names);
        }
        Expr::Attribute(node) => collect_expr_names(&node.value, names),
        Expr::Call(node) => {
            collect_expr_names(&node.func, names);
            for argument in &node.args {
                collect_expr_names(argument, names);
            }
            for keyword in &node.keywords {
                collect_expr_names(&keyword.value, names);
            }
        }
        Expr::Await(node) => collect_expr_names(&node.value, names),
        Expr::UnaryOp(node) => collect_expr_names(&node.operand, names),
        Expr::BoolOp(node) => {
            for value in &node.values {
                collect_expr_names(value, names);
            }
        }
        Expr::Compare(node) => {
            collect_expr_names(&node.left, names);
            for comparator in &node.comparators {
                collect_expr_names(comparator, names);
            }
        }
        Expr::BinOp(node) => {
            collect_expr_names(&node.left, names);
            collect_expr_names(&node.right, names);
        }
        Expr::IfExp(node) => {
            collect_expr_names(&node.test, names);
            collect_expr_names(&node.body, names);
            collect_expr_names(&node.orelse, names);
        }
        Expr::ListComp(node) => {
            collect_expr_names(&node.elt, names);
            collect_generator_names(&node.generators, names);
        }
        Expr::GeneratorExp(node) => {
            collect_expr_names(&node.elt, names);
            collect_generator_names(&node.generators, names);
        }
        Expr::DictComp(node) => {
            collect_expr_names(&node.key, names);
            collect_expr_names(&node.value, names);
            collect_generator_names(&node.generators, names);
        }
        _ => {}
    }
}

fn collect_generator_names(generators: &[ast::Comprehension], names: &mut HashSet<String>) {
    for generator in generators {
        collect_expr_names(&generator.iter, names);
        for condition in &generator.ifs {
            collect_expr_names(condition, names);
        }
    }
}

pub fn normalize_program_template(value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(normalize_template_string(text)),
        Value::Array(items) => Value::Array(items.iter().map(normalize_program_template).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| (key.clone(), normalize_program_template(item)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn normalize_template_string(text: &str) -> String {
    let mut normalized = normalize_origin(text);
    normalized = normalize_storage_state(&normalized);
    normalized
}

fn normalize_origin(text: &str) -> String {
    const PREFIX: &str = "http://127.0.0.1:";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(index) = rest.find(PREFIX) {
        out.push_str(&rest[..index]);
        out.push_str(PREFIX);
        let after = &rest[index + PREFIX.len()..];
        let digits = after.chars().take_while(|ch| ch.is_ascii_digit()).count();
        out.push_str("<fixture>");
        rest = &after[digits..];
    }
    out.push_str(rest);
    out
}

fn normalize_storage_state(text: &str) -> String {
    const SUFFIX: &str = "/storage_state.json";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(index) = rest.find(SUFFIX) {
        let before = &rest[..index];
        let mut start = index;
        let bytes = before.as_bytes();
        while start > 0 {
            let ch = bytes[start - 1] as char;
            if ch.is_whitespace() || ch == '"' || ch == '\'' {
                break;
            }
            start -= 1;
        }
        if start == index {
            out.push_str(before);
            out.push_str(SUFFIX);
        } else if bytes[start] == b'/' {
            out.push_str(&before[..start]);
            out.push_str("<run>/storage_state.json");
        } else {
            out.push_str(before);
            out.push_str(SUFFIX);
        }
        rest = &rest[index + SUFFIX.len()..];
    }
    out.push_str(rest);
    out
}

pub fn program_template_sha256(ir: &Value) -> String {
    canonical_sha256(&normalize_program_template(ir))
}

#[cfg(test)]
mod dom_helper_recognition_tests {
    use super::*;

    #[test]
    fn click_text_literal_recognizes() {
        assert!(recognize_program("await click_text('Next')").is_ok());
    }

    #[test]
    fn click_text_keywords_recognize() {
        assert!(recognize_program(
            "await click_text('Next', exact=False, timeout=1.5, role='button')"
        )
        .is_ok());
    }

    #[test]
    fn click_text_rejects_unknown_keyword() {
        let error = recognize_program("await click_text('Next', typo_rate=0.1)").unwrap_err();
        assert!(
            error.contains("unexpected keyword argument 'typo_rate'"),
            "{error}"
        );
    }

    #[test]
    fn click_text_requires_text() {
        let error = recognize_program("await click_text()").unwrap_err();
        assert!(error.contains("requires 1 positional"), "{error}");
    }

    #[test]
    fn fill_by_label_literal_recognizes() {
        assert!(recognize_program("await fill_by_label('Email', 'reader@example.test')").is_ok());
    }

    #[test]
    fn fill_by_label_keywords_recognize() {
        assert!(recognize_program(
            "await fill_by_label('Email', 'reader@example.test', exact=False, timeout=2)"
        )
        .is_ok());
    }

    #[test]
    fn fill_by_label_rejects_unknown_keyword() {
        let error =
            recognize_program("await fill_by_label('Email', 'x', role='button')").unwrap_err();
        assert!(
            error.contains("unexpected keyword argument 'role'"),
            "{error}"
        );
    }

    #[test]
    fn fill_by_label_requires_text_argument() {
        let error = recognize_program("await fill_by_label('Email')").unwrap_err();
        assert!(error.contains("requires 2 positional"), "{error}");
    }

    #[test]
    fn page_title_and_page_text_recognize() {
        assert!(recognize_program("print(await page_title())").is_ok());
        assert!(recognize_program("print(await page_text())").is_ok());
    }

    #[test]
    fn page_context_helpers_reject_arguments() {
        let title = recognize_program("await page_title('extra')").unwrap_err();
        assert!(title.contains("takes at most 0 positional"), "{title}");
        let text = recognize_program("await page_text('extra')").unwrap_err();
        assert!(text.contains("takes at most 0 positional"), "{text}");
    }

    #[test]
    fn get_tabs_rejects_arguments() {
        let error = recognize_program("await get_tabs('extra')").unwrap_err();
        assert!(error.contains("takes at most 0 positional"), "{error}");
    }
}

#[cfg(test)]
mod json_recognition_tests {
    use super::*;

    #[test]
    fn plain_json_import_recognizes() {
        assert!(recognize_program("import json; print(json.dumps({'a': 1}))").is_ok());
    }

    #[test]
    fn preloaded_json_indent_recognizes() {
        assert!(recognize_program("print(json.dumps({'a': 1}, indent=2))").is_ok());
    }

    #[test]
    fn unsupported_json_keyword_rejects() {
        let error = recognize_program("print(json.dumps({'a': 1}, default=str))").unwrap_err();
        assert!(
            error.contains("unexpected keyword argument 'default'"),
            "{error}"
        );
    }

    #[test]
    fn negative_indent_rejects() {
        let error = recognize_program("print(json.dumps({'a': 1}, indent=-1))").unwrap_err();
        assert!(
            error.contains("indent must be a non-negative integer or None"),
            "{error}"
        );
    }
}
