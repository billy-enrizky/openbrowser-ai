//! Strict recognizer for the milestone-1 native program surface.
//!
//! The accepted program is the documented helper preamble followed by a
//! linear statement list. Anything outside this grammar is rejected before any
//! side effect, and the caller falls back to Python.

use rustpython_parser::ast::{self, Constant, Expr, Stmt};
use rustpython_parser::Parse;

use crate::actions::{Action, PrintSource, PrintValue};

#[derive(Debug, Clone)]
pub struct Program {
    pub actions: Vec<Action>,
}

pub const PREAMBLE_HELPERS: &[&str] = &["find", "wait_js", "current_tabs"];

pub fn recognize(code: &str) -> Result<Program, String> {
    let suite = ast::Suite::parse(code, "<openbrowser-native>")
        .map_err(|error| format!("parse: {error}"))?;
    let mut index = 0;
    let mut defined: Vec<String> = Vec::new();
    while index < suite.len() {
        match &suite[index] {
            Stmt::Import(node) => {
                validate_import(node)?;
                index += 1;
            }
            Stmt::ImportFrom(_) => return Err("unsupported import form".to_string()),
            Stmt::FunctionDef(node) => {
                let name = node.name.as_str().to_string();
                if !PREAMBLE_HELPERS.contains(&name.as_str()) {
                    return Err(format!("unsupported function definition: {name}"));
                }
                defined.push(name);
                index += 1;
            }
            Stmt::AsyncFunctionDef(node) => {
                let name = node.name.as_str().to_string();
                if !PREAMBLE_HELPERS.contains(&name.as_str()) {
                    return Err(format!("unsupported function definition: {name}"));
                }
                defined.push(name);
                index += 1;
            }
            _ => break,
        }
    }
    let body = &suite[index..];
    if body.is_empty() {
        return Err("empty program".to_string());
    }
    let mut referenced = Vec::new();
    for statement in body {
        collect_names_stmt(statement, &mut referenced);
    }
    for name in &defined {
        if referenced.iter().any(|item| item == name) {
            return Err(format!("preamble helper is referenced: {name}"));
        }
    }
    let mut actions: Vec<Action> = Vec::new();
    let mut armed: Vec<(String, u64)> = Vec::new();
    let mut stored: Vec<String> = Vec::new();
    let mut saw_print = false;
    for (position, statement) in body.iter().enumerate() {
        if saw_print {
            return Err("statements after the final print are unsupported".to_string());
        }
        match statement {
            Stmt::Expr(node) => match node.value.as_ref() {
                Expr::Await(await_node) => {
                    let call = as_call(&await_node.value, "await expression")?;
                    actions.push(call_to_action(call)?);
                }
                Expr::Call(call) => {
                    let name = call_name(call)
                        .ok_or_else(|| "unsupported expression statement".to_string())?;
                    if name != "print" {
                        return Err(format!("unsupported expression statement: {name}"));
                    }
                    if position + 1 != body.len() {
                        return Err("print must be the final statement".to_string());
                    }
                    actions.push(print_to_action(call, &stored)?);
                    saw_print = true;
                }
                _ => return Err("unsupported expression statement".to_string()),
            },
            Stmt::Assign(node) => {
                if node.targets.len() != 1 {
                    return Err("multiple assignment targets are unsupported".to_string());
                }
                let target = match &node.targets[0] {
                    Expr::Name(name) => name.id.as_str().to_string(),
                    _ => return Err("assignment target must be a name".to_string()),
                };
                match node.value.as_ref() {
                    Expr::Call(call) => {
                        let name = call_name(call).ok_or_else(|| "unsupported call".to_string())?;
                        if name != "asyncio.create_task" {
                            return Err(format!("unsupported call in assignment: {name}"));
                        }
                        if call.args.len() != 1 {
                            return Err("create_task takes one task".to_string());
                        }
                        let inner = as_call(&call.args[0], "create_task argument")?;
                        let inner_name =
                            call_name(inner).ok_or_else(|| "unsupported task".to_string())?;
                        if inner_name != "wait_for_download" {
                            return Err(format!("unsupported task: {inner_name}"));
                        }
                        let timeout = keyword_number(inner, "timeout")?.unwrap_or(30_000);
                        actions.push(Action::DownloadArm {
                            task: target.clone(),
                            timeout_ms: timeout,
                        });
                        armed.push((target, timeout));
                    }
                    Expr::Await(await_node) => match await_node.value.as_ref() {
                        Expr::Name(name) => {
                            let task = name.id.as_str().to_string();
                            if !armed.iter().any(|(armed_name, _)| armed_name == &task) {
                                return Err(format!("await target is not an armed task: {task}"));
                            }
                            actions.push(Action::DownloadAwait {
                                task,
                                store_as: target.clone(),
                            });
                            stored.push(target);
                        }
                        Expr::Call(call) => {
                            let name = call_name(call)
                                .ok_or_else(|| "unsupported await target".to_string())?;
                            return Err(format!("unsupported await target in milestone 1: {name}"));
                        }
                        _ => return Err("unsupported await target".to_string()),
                    },
                    _ => return Err("unsupported assignment value".to_string()),
                }
            }
            Stmt::If(node) => {
                if !node.orelse.is_empty() {
                    return Err("if/else is unsupported".to_string());
                }
                if node.body.len() != 1 {
                    return Err("guard body must be one statement".to_string());
                }
                let tested = match node.test.as_ref() {
                    Expr::UnaryOp(unary) if matches!(unary.op, ast::UnaryOp::Not) => {
                        match unary.operand.as_ref() {
                            Expr::Name(name) => name.id.as_str().to_string(),
                            _ => return Err("guard must test a name".to_string()),
                        }
                    }
                    _ => return Err("only `if not name:` guards are supported".to_string()),
                };
                let message = match &node.body[0] {
                    Stmt::Raise(raise) => {
                        if raise.cause.is_some() {
                            return Err("raise cause is unsupported".to_string());
                        }
                        let call = raise
                            .exc
                            .as_ref()
                            .and_then(|exc| as_call(exc, "raise").ok())
                            .ok_or_else(|| "guard raise must call an exception".to_string())?;
                        let name = call_name(call)
                            .ok_or_else(|| "guard raise must call an exception".to_string())?;
                        if name != "RuntimeError" {
                            return Err(format!("unsupported guard exception: {name}"));
                        }
                        single_string_arg(call, "RuntimeError")?
                    }
                    _ => return Err("guard body must raise".to_string()),
                };
                actions.push(Action::Guard {
                    name: tested,
                    message,
                });
            }
            _ => return Err("unsupported statement".to_string()),
        }
    }
    if !saw_print {
        return Err("program must end with print(_json.dumps({...}))".to_string());
    }
    Ok(Program { actions })
}

fn validate_import(node: &ast::StmtImport) -> Result<(), String> {
    if node.names.len() != 1 {
        return Err("one import per statement".to_string());
    }
    let alias = &node.names[0];
    let module = alias.name.as_str();
    let bound = alias
        .asname
        .as_ref()
        .map(|name| name.as_str())
        .unwrap_or(module);
    match (module, bound) {
        ("asyncio", "asyncio") | ("json", "_json") => Ok(()),
        _ => Err(format!("unsupported import: {module}")),
    }
}

fn as_call<'a>(expression: &'a Expr, _context: &str) -> Result<&'a ast::ExprCall, String> {
    match expression {
        Expr::Call(call) => Ok(call),
        _ => Err("expected a call".to_string()),
    }
}

fn call_name(call: &ast::ExprCall) -> Option<String> {
    match call.func.as_ref() {
        Expr::Name(name) => Some(name.id.as_str().to_string()),
        Expr::Attribute(attribute) => {
            if let Expr::Name(base) = attribute.value.as_ref() {
                Some(format!("{}.{}", base.id.as_str(), attribute.attr.as_str()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn single_string_arg(call: &ast::ExprCall, name: &str) -> Result<String, String> {
    if !call.keywords.is_empty() || call.args.len() != 1 {
        return Err(format!("{name} takes one positional argument"));
    }
    let text = constant_string(&call.args[0])?;
    Ok(text)
}

fn constant_string(expression: &Expr) -> Result<String, String> {
    match expression {
        Expr::Constant(node) => match &node.value {
            Constant::Str(text) => Ok(text.clone()),
            _ => Err("argument must be a string literal".to_string()),
        },
        _ => Err("argument must be a string literal".to_string()),
    }
}

fn keyword_number(call: &ast::ExprCall, name: &str) -> Result<Option<u64>, String> {
    for keyword in &call.keywords {
        let key = keyword.arg.as_ref().map(|arg| arg.as_str()).unwrap_or("");
        if key == name {
            return Ok(Some(constant_number(&keyword.value)?));
        }
    }
    Ok(None)
}

fn constant_number(expression: &Expr) -> Result<u64, String> {
    match expression {
        Expr::Constant(node) => match &node.value {
            Constant::Int(value) => value
                .to_string()
                .parse::<u64>()
                .map(|number| number * 1000)
                .map_err(|_| "timeout is out of range".to_string()),
            Constant::Float(value) => {
                let seconds = *value;
                if !seconds.is_finite() || seconds < 0.0 || seconds > 86_400.0 {
                    return Err("timeout is out of range".to_string());
                }
                Ok((seconds * 1000.0).round() as u64)
            }
            _ => Err("timeout must be a number".to_string()),
        },
        _ => Err("timeout must be a number".to_string()),
    }
}

fn call_to_action(call: &ast::ExprCall) -> Result<Action, String> {
    let name = call_name(call).ok_or_else(|| "unsupported helper".to_string())?;
    match name.as_str() {
        "navigate" => Ok(Action::Navigate {
            url: single_string_arg(call, "navigate")?,
        }),
        "click_selector" => {
            if call.args.len() != 1 {
                return Err("click_selector takes one selector".to_string());
            }
            Ok(Action::Click {
                selector: constant_string(&call.args[0])?,
                timeout_ms: keyword_number(call, "timeout")?.unwrap_or(0),
            })
        }
        _ => Err(format!("unsupported helper in milestone 1: {name}")),
    }
}

fn print_to_action(call: &ast::ExprCall, stored: &[String]) -> Result<Action, String> {
    if call.args.len() != 1 || !call.keywords.is_empty() {
        return Err("print takes one argument".to_string());
    }
    let dumps = as_call(&call.args[0], "print argument")?;
    let name = call_name(dumps).ok_or_else(|| "print argument must be _json.dumps".to_string())?;
    if name != "_json.dumps" || dumps.args.len() != 1 || !dumps.keywords.is_empty() {
        return Err("print argument must be _json.dumps({...})".to_string());
    }
    let dict = match &dumps.args[0] {
        Expr::Dict(dict) => dict,
        _ => return Err("print argument must be a dict literal".to_string()),
    };
    if dict.values.is_empty() {
        return Err("print must include at least one value".to_string());
    }
    let mut values = Vec::new();
    for (key, value) in dict.keys.iter().zip(dict.values.iter()) {
        let key = key
            .as_ref()
            .and_then(|key| constant_string(key).ok())
            .ok_or_else(|| "dict keys must be strings".to_string())?;
        let source = match value {
            Expr::Name(name) => {
                let value = name.id.as_str().to_string();
                if !stored.iter().any(|item| item == &value) {
                    return Err(format!(
                        "dict value name is not an awaited task result: {value}"
                    ));
                }
                PrintSource::Value { name: value }
            }
            _ => return Err("unsupported dict value".to_string()),
        };
        values.push(PrintValue { key, source });
    }
    Ok(Action::Print { values })
}

fn collect_names_stmt(statement: &Stmt, names: &mut Vec<String>) {
    match statement {
        Stmt::Expr(node) => collect_names_expr(&node.value, names),
        Stmt::Assign(node) => {
            for target in &node.targets {
                collect_names_expr(target, names);
            }
            collect_names_expr(&node.value, names);
        }
        Stmt::If(node) => {
            collect_names_expr(&node.test, names);
            for item in &node.body {
                collect_names_stmt(item, names);
            }
            for item in &node.orelse {
                collect_names_stmt(item, names);
            }
        }
        Stmt::For(node) => {
            collect_names_expr(&node.target, names);
            collect_names_expr(&node.iter, names);
            for item in &node.body {
                collect_names_stmt(item, names);
            }
            for item in &node.orelse {
                collect_names_stmt(item, names);
            }
        }
        Stmt::While(node) => {
            collect_names_expr(&node.test, names);
            for item in &node.body {
                collect_names_stmt(item, names);
            }
            for item in &node.orelse {
                collect_names_stmt(item, names);
            }
        }
        Stmt::Return(node) => {
            if let Some(value) = &node.value {
                collect_names_expr(value, names);
            }
        }
        Stmt::Raise(node) => {
            if let Some(value) = &node.exc {
                collect_names_expr(value, names);
            }
            if let Some(value) = &node.cause {
                collect_names_expr(value, names);
            }
        }
        Stmt::Try(node) => {
            for item in &node.body {
                collect_names_stmt(item, names);
            }
            for handler in &node.handlers {
                let ast::ExceptHandler::ExceptHandler(handler) = handler;
                for item in &handler.body {
                    collect_names_stmt(item, names);
                }
            }
            for item in &node.orelse {
                collect_names_stmt(item, names);
            }
            for item in &node.finalbody {
                collect_names_stmt(item, names);
            }
        }
        _ => {}
    }
}

fn collect_names_expr(expression: &Expr, names: &mut Vec<String>) {
    match expression {
        Expr::Name(node) => names.push(node.id.as_str().to_string()),
        Expr::Await(node) => collect_names_expr(&node.value, names),
        Expr::Call(node) => {
            collect_names_expr(&node.func, names);
            for arg in &node.args {
                collect_names_expr(arg, names);
            }
            for keyword in &node.keywords {
                collect_names_expr(&keyword.value, names);
            }
        }
        Expr::Attribute(node) => collect_names_expr(&node.value, names),
        Expr::BinOp(node) => {
            collect_names_expr(&node.left, names);
            collect_names_expr(&node.right, names);
        }
        Expr::UnaryOp(node) => collect_names_expr(&node.operand, names),
        Expr::BoolOp(node) => {
            for value in &node.values {
                collect_names_expr(value, names);
            }
        }
        Expr::Compare(node) => {
            collect_names_expr(&node.left, names);
            for value in &node.comparators {
                collect_names_expr(value, names);
            }
        }
        Expr::IfExp(node) => {
            collect_names_expr(&node.body, names);
            collect_names_expr(&node.test, names);
            collect_names_expr(&node.orelse, names);
        }
        Expr::Subscript(node) => {
            collect_names_expr(&node.value, names);
            collect_names_expr(&node.slice, names);
        }
        Expr::List(node) => {
            for item in &node.elts {
                collect_names_expr(item, names);
            }
        }
        Expr::Tuple(node) => {
            for item in &node.elts {
                collect_names_expr(item, names);
            }
        }
        Expr::Dict(node) => {
            for key in node.keys.iter().flatten() {
                collect_names_expr(key, names);
            }
            for value in &node.values {
                collect_names_expr(value, names);
            }
        }
        Expr::ListComp(node) => {
            collect_names_expr(&node.elt, names);
            for generator in &node.generators {
                collect_names_expr(&generator.iter, names);
                for condition in &generator.ifs {
                    collect_names_expr(condition, names);
                }
            }
        }
        Expr::DictComp(node) => {
            collect_names_expr(&node.key, names);
            collect_names_expr(&node.value, names);
            for generator in &node.generators {
                collect_names_expr(&generator.iter, names);
                for condition in &generator.ifs {
                    collect_names_expr(condition, names);
                }
            }
        }
        Expr::GeneratorExp(node) => {
            collect_names_expr(&node.elt, names);
            for generator in &node.generators {
                collect_names_expr(&generator.iter, names);
                for condition in &generator.ifs {
                    collect_names_expr(condition, names);
                }
            }
        }
        Expr::JoinedStr(node) => {
            for value in &node.values {
                collect_names_expr(value, names);
            }
        }
        Expr::FormattedValue(node) => {
            collect_names_expr(&node.value, names);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = r#"
import asyncio
import json as _json

async def find(role=None, name=None, element_id=None, tag=None):
    summary = await browser.get_browser_state_summary(include_screenshot=False)
    for idx, node in summary.dom_state.selector_map.items():
        ax = node.ax_node
        if element_id and node.attributes.get('id') == element_id:
            return idx
        if role and ax and ax.role == role and (name is None or ax.name == name):
            return idx
        if tag and node.tag_name == tag and (name is None or (ax and ax.name == name)):
            return idx
    raise RuntimeError('element not found role=%s name=%s id=%s' % (role, name, element_id))

async def wait_js(expression, timeout=15.0, interval=0.025):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if await evaluate(expression):
            return True
        await asyncio.sleep(interval)
    raise RuntimeError('timeout waiting for: ' + expression)

async def current_tabs():
    return [(tab["target_id"], tab["url"], tab["title"]) for tab in await get_tabs()]
"#;

    fn download_program(url: &str) -> String {
        format!(
            "{HEADER}\nawait navigate({url:?})\nwaiter = asyncio.create_task(wait_for_download(timeout=90))\nawait click_selector('#download-report')\noutcome = await waiter\nprint(_json.dumps({{\"download\": outcome}}))\n"
        )
    }

    #[test]
    fn accepts_the_download_program() {
        let program =
            recognize(&download_program("http://127.0.0.1:9/download")).expect("accepted");
        assert_eq!(program.actions.len(), 5);
        assert!(matches!(
            program.actions[1],
            Action::DownloadArm {
                timeout_ms: 90_000,
                ..
            }
        ));
        assert!(matches!(program.actions[4], Action::Print { .. }));
    }

    #[test]
    fn accepts_without_preamble() {
        let code = "await navigate('http://x/download')\nwaiter = asyncio.create_task(wait_for_download())\nawait click_selector('#download-report')\noutcome = await waiter\nprint(_json.dumps({'download': outcome}))\n";
        let program = recognize(code).expect("accepted");
        assert_eq!(program.actions.len(), 5);
    }

    #[test]
    fn rejects_armed_task_in_print_and_empty_dict() {
        let code = "await navigate('http://x/download')\nwaiter = asyncio.create_task(wait_for_download())\nawait click_selector('#download-report')\nprint(_json.dumps({'download': waiter}))\n";
        assert!(recognize(code).is_err());
        let code = "await navigate('http://x/download')\nwaiter = asyncio.create_task(wait_for_download())\nawait click_selector('#download-report')\noutcome = await waiter\nprint(_json.dumps({}))\n";
        assert!(recognize(code).is_err());
    }

    #[test]
    fn rejects_wizard_program() {
        let code = format!(
            "{HEADER}\nawait navigate('http://x/wizard')\nawait fill_selector('#name', 'Alice Bench')\nprint(_json.dumps({{}}))\n"
        );
        assert!(recognize(&code).is_err());
    }

    #[test]
    fn rejects_modal_computed_selector() {
        let code = format!(
            "{HEADER}\nawait navigate('http://x/modal')\noption_id = await evaluate('x')\nawait click_selector('#' + option_id)\nprint(_json.dumps({{}}))\n"
        );
        assert!(recognize(&code).is_err());
    }

    #[test]
    fn rejects_referenced_preamble_helper() {
        let code = format!(
            "{HEADER}\nawait navigate('http://x/download')\nawait wait_js('true')\nprint(_json.dumps({{}}))\n"
        );
        let error = recognize(&code).unwrap_err();
        assert!(error.contains("preamble helper is referenced"), "{error}");
    }

    #[test]
    fn rejects_unknown_statements_and_imports() {
        assert!(recognize("import os\nprint(_json.dumps({}))").is_err());
        assert!(recognize("await go_back()\nprint(_json.dumps({}))").is_err());
        assert!(recognize("while True:\n    pass\n").is_err());
        assert!(recognize("").is_err());
    }

    #[test]
    fn rejects_out_of_scope_forms() {
        let code = "await navigate('http://x')\noption = await evaluate('document.title')\nprint(_json.dumps({'title': option}))\n";
        assert!(recognize(code).is_err());
        let code =
            "await navigate('http://x')\nawait send_keys(keys='Escape')\nprint(_json.dumps({}))\n";
        assert!(recognize(code).is_err());
        let code = "await navigate('http://x')\nprint(_json.dumps({'title': await evaluate('document.title')}))\n";
        assert!(recognize(code).is_err());
    }
}
