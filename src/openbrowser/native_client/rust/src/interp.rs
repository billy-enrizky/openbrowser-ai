//! Documented async-Python subset interpreter for the M2 program engine.
//!
//! This module starts with the synchronous semantics (values, exceptions,
//! expressions, statements) and is gated by CPython-computed vectors. Await and
//! async function execution are added with the helper runtime; until then they
//! return an InterpError so no program can silently mis-execute.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

use rustpython_parser::ast::{self, Constant, Expr, Stmt};
use rustpython_parser::Parse;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyException {
    pub class: &'static str,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterpError(pub String);

impl From<InterpError> for PyException {
    fn from(error: InterpError) -> Self {
        PyException {
            class: "InterpError",
            message: error.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub default: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileMode {
    Read,
    Write,
}

#[derive(Debug)]
pub struct TextFile {
    path: PathBuf,
    mode: FileMode,
}

#[derive(Debug)]
pub struct UserFunction {
    pub name: String,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
    pub is_async: bool,
    pub scope: usize,
}

#[derive(Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    Path(Rc<PathBuf>),
    TextFile(Rc<TextFile>),
    List(Rc<RefCell<Vec<Value>>>),
    Tuple(Rc<Vec<Value>>),
    Slice {
        start: Option<i64>,
        stop: Option<i64>,
        step: Option<i64>,
    },
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    Function(Rc<UserFunction>),
    Builtin(&'static str),
    Method(Box<Value>, &'static str),
    Exception(Rc<PyException>),
    Module(&'static str),
    Coroutine(Rc<Coroutine>),
    Task(u64),
    Loop,
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&py_repr(self))
    }
}

pub const EXCEPTION_HIERARCHY: &[(&str, &str)] = &[
    ("TimeoutError", "OSError"),
    ("KeyError", "LookupError"),
    ("IndexError", "LookupError"),
    ("ZeroDivisionError", "ArithmeticError"),
    ("LookupError", "Exception"),
    ("ValueError", "Exception"),
    ("TypeError", "Exception"),
    ("RuntimeError", "Exception"),
    ("OSError", "Exception"),
    ("ArithmeticError", "Exception"),
    ("EvaluateError", "Exception"),
    ("InterpError", "Exception"),
];

pub fn class_matches(raised: &str, caught: &str) -> bool {
    if raised == caught {
        return true;
    }
    let mut current = raised;
    loop {
        let parent = EXCEPTION_HIERARCHY
            .iter()
            .find(|(child, _)| *child == current)
            .map(|(_, parent)| *parent);
        match parent {
            Some(next) if next == caught => return true,
            Some(next) => current = next,
            None => return caught == "Exception" && raised != "BaseException",
        }
    }
}

pub fn truthy(value: &Value) -> bool {
    match value {
        Value::None => false,
        Value::Bool(item) => *item,
        Value::Int(item) => *item != 0,
        Value::Float(item) => *item != 0.0,
        Value::Str(item) => !item.is_empty(),
        Value::List(items) => !items.borrow().is_empty(),
        Value::Tuple(items) => !items.is_empty(),
        Value::Dict(items) => !items.borrow().is_empty(),
        _ => true,
    }
}

pub fn py_str(value: &Value) -> String {
    match value {
        Value::Str(item) => item.to_string(),
        Value::Path(item) => item.to_string_lossy().to_string(),
        Value::TextFile(file) => format!(
            "<_io.TextIOWrapper name={:?} mode='{}'>",
            file.path.to_string_lossy(),
            match file.mode {
                FileMode::Read => 'r',
                FileMode::Write => 'w',
            }
        ),
        Value::Exception(error) => error.message.clone(),
        other => py_repr(other),
    }
}

pub fn py_repr(value: &Value) -> String {
    match value {
        Value::None => "None".to_string(),
        Value::Bool(item) => if *item { "True" } else { "False" }.to_string(),
        Value::Int(item) => item.to_string(),
        Value::Float(item) => format_float(*item),
        Value::Str(item) => repr_string(item),
        Value::Path(item) => format!("PosixPath({})", repr_string(&item.to_string_lossy())),
        Value::TextFile(file) => format!(
            "<_io.TextIOWrapper name={:?} mode='{}'>",
            file.path.to_string_lossy(),
            match file.mode {
                FileMode::Read => 'r',
                FileMode::Write => 'w',
            }
        ),
        Value::List(items) => {
            let parts: Vec<String> = items.borrow().iter().map(py_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Tuple(items) => {
            let parts: Vec<String> = items.iter().map(py_repr).collect();
            if parts.len() == 1 {
                format!("({},)", parts[0])
            } else {
                format!("({})", parts.join(", "))
            }
        }
        Value::Dict(items) => {
            let parts: Vec<String> = items
                .borrow()
                .iter()
                .map(|(key, item)| format!("{}: {}", py_repr(key), py_repr(item)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Value::Function(function) => format!("<function {}>", function.name),
        Value::Builtin(name) => format!("<built-in {name}>"),
        Value::Method(_, name) => format!("<method {name}>"),
        Value::Exception(error) => format!("{}({})", error.class, repr_string(&error.message)),
        Value::Module(name) => format!("<module {name}>"),
        Value::Coroutine(_) => "<coroutine object>".to_string(),
        Value::Task(id) => format!("<Task id={id}>"),
        Value::Loop => "<loop>".to_string(),
        Value::Slice { start, stop, step } => format!(
            "slice({}, {}, {})",
            start
                .map(|value| value.to_string())
                .unwrap_or_else(|| "None".to_string()),
            stop.map(|value| value.to_string())
                .unwrap_or_else(|| "None".to_string()),
            step.map(|value| value.to_string())
                .unwrap_or_else(|| "None".to_string())
        ),
    }
}

fn format_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let text = format!("{value}");
    if text.contains('.') || text.contains('e') || text.contains('E') {
        text
    } else {
        format!("{text}.0")
    }
}

fn repr_string(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch == quote => {
                out.push('\\');
                out.push(ch);
            }
            ch => out.push(ch),
        }
    }
    out.push(quote);
    out
}

pub fn value_eq(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::None, Value::None) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Float(a), Value::Float(b)) => a == b,
        (Value::Int(a), Value::Float(b)) | (Value::Float(b), Value::Int(a)) => (*a as f64) == *b,
        (Value::Bool(a), Value::Int(b)) | (Value::Int(b), Value::Bool(a)) => i64::from(*a) == *b,
        (Value::Bool(a), Value::Float(b)) | (Value::Float(b), Value::Bool(a)) => {
            f64::from(u8::from(*a)) == *b
        }
        (Value::Str(a), Value::Str(b)) => a == b,
        (Value::Path(a), Value::Path(b)) => a == b,
        (Value::List(a), Value::List(b)) => {
            let (a, b) = (a.borrow(), b.borrow());
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| value_eq(x, y))
        }
        (Value::Tuple(a), Value::Tuple(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| value_eq(x, y))
        }
        (Value::Dict(a), Value::Dict(b)) => {
            let (a, b) = (a.borrow(), b.borrow());
            a.len() == b.len()
                && a.iter().all(|(key, item)| {
                    b.iter()
                        .any(|(other_key, other)| value_eq(key, other_key) && value_eq(item, other))
                })
        }
        (Value::Exception(a), Value::Exception(b)) => a == b,
        _ => false,
    }
}

pub fn compare(left: &Value, right: &Value, op: &ast::CmpOp) -> Result<bool, PyException> {
    use ast::CmpOp;
    match op {
        CmpOp::Eq => Ok(value_eq(left, right)),
        CmpOp::NotEq => Ok(!value_eq(left, right)),
        CmpOp::In => contains(right, left),
        CmpOp::NotIn => contains(right, left).map(|found| !found),
        CmpOp::Lt | CmpOp::LtE | CmpOp::Gt | CmpOp::GtE => {
            let ordering = order(left, right)?;
            Ok(match op {
                CmpOp::Lt => ordering == std::cmp::Ordering::Less,
                CmpOp::LtE => ordering != std::cmp::Ordering::Greater,
                CmpOp::Gt => ordering == std::cmp::Ordering::Greater,
                CmpOp::GtE => ordering != std::cmp::Ordering::Less,
                _ => unreachable!(),
            })
        }
        CmpOp::Is => {
            Ok(std::ptr::eq(left, right) || matches!((left, right), (Value::None, Value::None)))
        }
        CmpOp::IsNot => {
            Ok(!(std::ptr::eq(left, right) || matches!((left, right), (Value::None, Value::None))))
        }
    }
}

fn contains(container: &Value, needle: &Value) -> Result<bool, PyException> {
    match container {
        Value::Str(text) => match needle {
            Value::Str(part) => Ok(text.contains(&**part)),
            other => type_error("'in <string>' requires string as left operand", other),
        },
        Value::List(items) => Ok(items.borrow().iter().any(|item| value_eq(item, needle))),
        Value::Tuple(items) => Ok(items.iter().any(|item| value_eq(item, needle))),
        Value::Dict(items) => Ok(items.borrow().iter().any(|(key, _)| value_eq(key, needle))),
        other => type_error("argument of type is not iterable", other),
    }
}

fn order(left: &Value, right: &Value) -> Result<std::cmp::Ordering, PyException> {
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => Ok(a.cmp(b)),
        (Value::Float(a), Value::Float(b)) => a.partial_cmp(b).ok_or_else(|| PyException {
            class: "TypeError",
            message: "NaN is not orderable".to_string(),
        }),
        (Value::Int(a), Value::Float(b)) => (*a as f64).partial_cmp(b).ok_or_else(|| PyException {
            class: "TypeError",
            message: "NaN is not orderable".to_string(),
        }),
        (Value::Float(a), Value::Int(b)) => {
            a.partial_cmp(&(*b as f64)).ok_or_else(|| PyException {
                class: "TypeError",
                message: "NaN is not orderable".to_string(),
            })
        }
        (Value::Bool(a), Value::Int(b)) => Ok(i64::from(*a).cmp(b)),
        (Value::Int(a), Value::Bool(b)) => Ok(a.cmp(&i64::from(*b))),
        (Value::Str(a), Value::Str(b)) => Ok(a.cmp(b)),
        (Value::List(a), Value::List(b)) => {
            let (a, b) = (a.borrow(), b.borrow());
            for (x, y) in a.iter().zip(b.iter()) {
                if !value_eq(x, y) {
                    return order(x, y);
                }
            }
            Ok(a.len().cmp(&b.len()))
        }
        (left, right) => Err(PyException {
            class: "TypeError",
            message: format!(
                "'<' not supported between {} and {}",
                type_name(left),
                type_name(right)
            ),
        }),
    }
}

pub fn type_name(value: &Value) -> &'static str {
    match value {
        Value::None => "NoneType",
        Value::Bool(_) => "bool",
        Value::Int(_) => "int",
        Value::Float(_) => "float",
        Value::Str(_) => "str",
        Value::Path(_) => "PosixPath",
        Value::TextFile(_) => "TextIOWrapper",
        Value::List(_) => "list",
        Value::Tuple(_) => "tuple",
        Value::Dict(_) => "dict",
        Value::Function(_) => "function",
        Value::Builtin(_) => "builtin_function_or_method",
        Value::Method(_, _) => "builtin_function_or_method",
        Value::Exception(_) => "Exception",
        Value::Module(_) => "module",
        Value::Coroutine(_) => "coroutine",
        Value::Task(_) => "Task",
        Value::Loop => "loop",
        Value::Slice { .. } => "slice",
    }
}

fn type_error(message: &str, value: &Value) -> Result<bool, PyException> {
    Err(PyException {
        class: "TypeError",
        message: format!("{message}: {}", type_name(value)),
    })
}

pub fn exception(class: &'static str, message: impl Into<String>) -> PyException {
    PyException {
        class,
        message: message.into(),
    }
}

#[derive(Debug)]
pub enum Flow {
    Normal,
    Break,
    Continue,
    Return(Value),
}

#[derive(Debug)]
pub enum ExecError {
    Py(PyException),
    Unsupported(String),
}

impl From<PyException> for ExecError {
    fn from(error: PyException) -> Self {
        ExecError::Py(error)
    }
}

#[derive(Debug, Clone)]
pub struct HelperCall {
    pub name: String,
    pub args: Vec<Value>,
    pub kwargs: Vec<(String, Value)>,
}

#[derive(Debug)]
pub enum Coroutine {
    Helper(HelperCall),
    User(Rc<UserFunction>, Vec<Value>, Vec<(String, Value)>),
}

pub trait HelperRuntime {
    fn call(&mut self, call: HelperCall) -> Result<Value, PyException>;
    fn spawn(&mut self, call: HelperCall) -> Result<u64, PyException>;
    fn join(&mut self, id: u64) -> Result<Value, PyException>;
}

pub struct NoHelpers;

impl HelperRuntime for NoHelpers {
    fn call(&mut self, call: HelperCall) -> Result<Value, PyException> {
        Err(exception(
            "RuntimeError",
            format!("helper runtime is not available: {}", call.name),
        ))
    }
    fn spawn(&mut self, call: HelperCall) -> Result<u64, PyException> {
        Err(exception(
            "RuntimeError",
            format!("helper runtime is not available: {}", call.name),
        ))
    }
    fn join(&mut self, _id: u64) -> Result<Value, PyException> {
        Err(exception("RuntimeError", "helper task is not available"))
    }
}

pub struct Interp {
    scopes: Vec<HashMap<String, Value>>,
    output: Vec<String>,
    current_exceptions: Vec<PyException>,
    depth: usize,
    helpers: Box<dyn HelperRuntime>,
    reachable: Option<std::collections::HashSet<String>>,
}

const MAX_DEPTH: usize = 100;

impl Default for Interp {
    fn default() -> Self {
        Self::new()
    }
}

impl Interp {
    pub fn new() -> Self {
        let mut globals = HashMap::new();
        for class in [
            "Exception",
            "RuntimeError",
            "LookupError",
            "ValueError",
            "TypeError",
            "OSError",
            "TimeoutError",
            "KeyError",
            "IndexError",
            "ZeroDivisionError",
            "NameError",
            "StopIteration",
            "EvaluateError",
        ] {
            globals.insert(class.to_string(), Value::Builtin(class));
        }
        for builtin in [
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
        ] {
            globals.insert(builtin.to_string(), Value::Builtin(builtin));
        }
        globals.insert("browser".to_string(), Value::Module("browser"));
        globals.insert("json".to_string(), Value::Module("_json"));
        for helper in [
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
        ] {
            globals.insert(helper.to_string(), Value::Builtin(helper));
        }
        Self {
            scopes: vec![globals],
            output: Vec::new(),
            current_exceptions: Vec::new(),
            depth: 0,
            helpers: Box::new(NoHelpers),
            reachable: None,
        }
    }

    pub fn with_reachable(mut self, names: std::collections::HashSet<String>) -> Self {
        self.reachable = Some(names);
        self
    }

    pub fn with_helpers(mut self, helpers: Box<dyn HelperRuntime>) -> Self {
        self.helpers = helpers;
        self
    }

    pub fn output(&self) -> &[String] {
        &self.output
    }

    pub fn lookup(&self, name: &str) -> Option<Value> {
        if self.scopes.len() > 1 {
            if let Some(value) = self.scopes.last().and_then(|scope| scope.get(name)) {
                return Some(value.clone());
            }
        }
        self.scopes
            .first()
            .and_then(|scope| scope.get(name))
            .cloned()
    }

    fn assign_name(&mut self, name: &str, value: Value) {
        if self.scopes.len() == 1 {
            self.scopes[0].insert(name.to_string(), value);
        } else {
            self.scopes
                .last_mut()
                .expect("scope")
                .insert(name.to_string(), value);
        }
    }

    pub fn run_module(&mut self, source: &str, path: &str) -> Result<Flow, ExecError> {
        let suite = ast::Suite::parse(source, path)
            .map_err(|error| ExecError::Unsupported(format!("parse: {error}")))?;
        self.exec_block(&suite)
    }

    pub fn eval_source(&mut self, source: &str) -> Result<Value, ExecError> {
        let expr = Expr::parse(source, "<vector>")
            .map_err(|error| ExecError::Unsupported(format!("parse: {error}")))?;
        self.eval(&expr)
    }

    fn exec_block(&mut self, statements: &[Stmt]) -> Result<Flow, ExecError> {
        for statement in statements {
            match self.exec_stmt(statement)? {
                Flow::Normal => {}
                other => return Ok(other),
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_stmt(&mut self, statement: &Stmt) -> Result<Flow, ExecError> {
        match statement {
            Stmt::Expr(node) => {
                self.eval(&node.value)?;
                Ok(Flow::Normal)
            }
            Stmt::Assign(node) => {
                let value = self.eval(&node.value)?;
                for target in &node.targets {
                    self.assign_target(target, value.clone())?;
                }
                Ok(Flow::Normal)
            }
            Stmt::AugAssign(node) => {
                let right = self.eval(&node.value)?;
                let current = self.eval(&node.target)?;
                let value = binary_op(&node.op, &current, &right)?;
                self.assign_target(&node.target, value)?;
                Ok(Flow::Normal)
            }
            Stmt::If(node) => {
                if truthy(&self.eval(&node.test)?) {
                    self.exec_block(&node.body)
                } else {
                    self.exec_block(&node.orelse)
                }
            }
            Stmt::While(node) => {
                let mut broke = false;
                loop {
                    if !truthy(&self.eval(&node.test)?) {
                        break;
                    }
                    match self.exec_block(&node.body)? {
                        Flow::Break => {
                            broke = true;
                            break;
                        }
                        Flow::Continue | Flow::Normal => {}
                        other => return Ok(other),
                    }
                }
                if !broke {
                    self.exec_block(&node.orelse)
                } else {
                    Ok(Flow::Normal)
                }
            }
            Stmt::For(node) => {
                let iterable = self.eval(&node.iter)?;
                let items = iterate(&iterable)?;
                let mut broke = false;
                for item in items {
                    self.assign_target(&node.target, item)?;
                    match self.exec_block(&node.body)? {
                        Flow::Break => {
                            broke = true;
                            break;
                        }
                        Flow::Continue | Flow::Normal => {}
                        other => return Ok(other),
                    }
                }
                if !broke {
                    self.exec_block(&node.orelse)
                } else {
                    Ok(Flow::Normal)
                }
            }
            Stmt::Try(node) => self.exec_try(node),
            Stmt::Raise(node) => {
                if node.cause.is_some() {
                    return Err(ExecError::Unsupported(
                        "raise from is unsupported".to_string(),
                    ));
                }
                match &node.exc {
                    None => match self.current_exceptions.last().cloned() {
                        Some(error) => Err(ExecError::Py(error)),
                        None => Err(ExecError::Py(exception(
                            "RuntimeError",
                            "No active exception to re-raise",
                        ))),
                    },
                    Some(expression) => {
                        let value = self.eval(expression)?;
                        Err(ExecError::Py(raise_value(&value)?))
                    }
                }
            }
            Stmt::Return(node) => {
                let value = match &node.value {
                    Some(expression) => self.eval(expression)?,
                    None => Value::None,
                };
                Ok(Flow::Return(value))
            }
            Stmt::Break(_) => Ok(Flow::Break),
            Stmt::Continue(_) => Ok(Flow::Continue),
            Stmt::Pass(_) => Ok(Flow::Normal),
            Stmt::FunctionDef(node) => {
                if self.skips_definition(node.name.as_str()) {
                    return Ok(Flow::Normal);
                }
                self.define_function(node.name.as_str(), &node.args, &node.body, false)
            }
            Stmt::AsyncFunctionDef(node) => {
                if self.skips_definition(node.name.as_str()) {
                    return Ok(Flow::Normal);
                }
                self.define_function(node.name.as_str(), &node.args, &node.body, true)
            }
            Stmt::Import(node) => {
                for alias in &node.names {
                    let module = alias.name.as_str();
                    let bound = alias
                        .asname
                        .as_ref()
                        .map(|name| name.as_str())
                        .unwrap_or(module);
                    match (module, bound) {
                        ("asyncio", "asyncio") => {
                            self.assign_name("asyncio", Value::Module("asyncio"))
                        }
                        ("json", bound) => self.assign_name(bound, Value::Module("_json")),
                        _ => {
                            return Err(ExecError::Unsupported(format!(
                                "unsupported import: {module}"
                            )))
                        }
                    }
                }
                Ok(Flow::Normal)
            }
            other => Err(ExecError::Unsupported(format!(
                "unsupported statement: {other:?}"
            ))),
        }
    }

    fn exec_try(&mut self, node: &ast::StmtTry) -> Result<Flow, ExecError> {
        let mut outcome = self.exec_block(&node.body);
        let mut handled = false;
        if let Err(ExecError::Py(error)) = &outcome {
            for handler in &node.handlers {
                let ast::ExceptHandler::ExceptHandler(handler) = handler;
                let matches = match &handler.type_ {
                    None => true,
                    Some(expression) => {
                        let caught = self.eval(expression)?;
                        let class = match caught {
                            Value::Builtin(name) => name,
                            Value::Exception(inner) => inner.class,
                            other => {
                                return Err(ExecError::Unsupported(format!(
                                    "unsupported except type: {}",
                                    type_name(&other)
                                )))
                            }
                        };
                        class_matches(error.class, class)
                    }
                };
                if matches {
                    handled = true;
                    if let Some(name) = &handler.name {
                        self.assign_name(name.as_str(), Value::Exception(Rc::new(error.clone())));
                    }
                    self.current_exceptions.push(error.clone());
                    outcome = self.exec_block(&handler.body);
                    self.current_exceptions.pop();
                    if let Some(name) = &handler.name {
                        if self.scopes.len() == 1 {
                            self.scopes[0].remove(name.as_str());
                        } else if let Some(scope) = self.scopes.last_mut() {
                            scope.remove(name.as_str());
                        }
                    }
                    break;
                }
            }
        }
        let result = match outcome {
            Ok(flow) => {
                if !handled && matches!(flow, Flow::Normal) {
                    self.exec_block(&node.orelse)
                } else {
                    Ok(flow)
                }
            }
            Err(error) => Err(error),
        };
        let final_result = self.exec_block(&node.finalbody);
        match final_result {
            Ok(Flow::Normal) => result,
            other => other,
        }
    }

    fn define_function(
        &mut self,
        name: &str,
        arguments: &ast::Arguments,
        body: &[Stmt],
        is_async: bool,
    ) -> Result<Flow, ExecError> {
        if arguments.vararg.is_some()
            || arguments.kwarg.is_some()
            || !arguments.kwonlyargs.is_empty()
        {
            return Err(ExecError::Unsupported(
                "varargs, kwargs, and keyword-only parameters are unsupported".to_string(),
            ));
        }
        let mut params = Vec::new();
        for arg in arguments.posonlyargs.iter().chain(arguments.args.iter()) {
            let default = match &arg.default {
                Some(expression) => Some(self.eval(expression)?),
                None => None,
            };
            params.push(Param {
                name: arg.def.arg.as_str().to_string(),
                default,
            });
        }
        let function = UserFunction {
            name: name.to_string(),
            params,
            body: body.to_vec(),
            is_async,
            scope: 0,
        };
        self.assign_name(name, Value::Function(Rc::new(function)));
        Ok(Flow::Normal)
    }

    fn assign_target(&mut self, target: &Expr, value: Value) -> Result<(), ExecError> {
        match target {
            Expr::Name(name) => {
                self.assign_name(name.id.as_str(), value);
                Ok(())
            }
            Expr::Tuple(tuple) => {
                let items = iterate(&value)?;
                if items.len() != tuple.elts.len() {
                    return Err(ExecError::Py(exception("ValueError", "unpack mismatch")));
                }
                for (item, target) in items.into_iter().zip(tuple.elts.iter()) {
                    self.assign_target(target, item)?;
                }
                Ok(())
            }
            Expr::List(list) => {
                let items = iterate(&value)?;
                if items.len() != list.elts.len() {
                    return Err(ExecError::Py(exception("ValueError", "unpack mismatch")));
                }
                for (item, target) in items.into_iter().zip(list.elts.iter()) {
                    self.assign_target(target, item)?;
                }
                Ok(())
            }
            Expr::Subscript(subscript) => {
                let container = self.eval(&subscript.value)?;
                let key = self.eval(&subscript.slice)?;
                assign_item(&container, &key, value)
            }
            other => Err(ExecError::Unsupported(format!(
                "unsupported assignment target: {other:?}"
            ))),
        }
    }

    fn eval_optional_int(&mut self, expression: Option<&Expr>) -> Result<Option<i64>, ExecError> {
        let Some(expression) = expression else {
            return Ok(None);
        };
        match self.eval(expression)? {
            Value::Int(value) => Ok(Some(value)),
            Value::Bool(value) => Ok(Some(i64::from(value))),
            Value::None => Ok(None),
            other => Err(ExecError::Py(exception(
                "TypeError",
                format!(
                    "slice indices must be integers or None, not '{}'",
                    type_name(&other)
                ),
            ))),
        }
    }

    pub fn eval(&mut self, expression: &Expr) -> Result<Value, ExecError> {
        match expression {
            Expr::Constant(node) => constant_value(&node.value),
            Expr::Name(node) => self.lookup(node.id.as_str()).ok_or_else(|| {
                ExecError::Py(exception(
                    "NameError",
                    format!("name '{}' is not defined", node.id.as_str()),
                ))
            }),
            Expr::List(node) => {
                let mut items = Vec::new();
                for item in &node.elts {
                    items.push(self.eval(item)?);
                }
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            Expr::Tuple(node) => {
                let mut items = Vec::new();
                for item in &node.elts {
                    items.push(self.eval(item)?);
                }
                Ok(Value::Tuple(Rc::new(items)))
            }
            Expr::Dict(node) => {
                let mut items: Vec<(Value, Value)> = Vec::new();
                for (key, value) in node.keys.iter().zip(node.values.iter()) {
                    let key = match key {
                        Some(expression) => self.eval(expression)?,
                        None => {
                            return Err(ExecError::Unsupported(
                                "dict unpacking is unsupported".to_string(),
                            ))
                        }
                    };
                    let value = self.eval(value)?;
                    dict_set(&mut items, key, value);
                }
                Ok(Value::Dict(Rc::new(RefCell::new(items))))
            }
            Expr::Slice(node) => Ok(Value::Slice {
                start: self.eval_optional_int(node.lower.as_deref())?,
                stop: self.eval_optional_int(node.upper.as_deref())?,
                step: self.eval_optional_int(node.step.as_deref())?,
            }),
            Expr::Subscript(node) => {
                let container = self.eval(&node.value)?;
                let key = self.eval(&node.slice)?;
                get_item(&container, &key)
            }
            Expr::Attribute(node) => {
                let base = self.eval(&node.value)?;
                attribute(&base, node.attr.as_str())
            }
            Expr::BinOp(node) => {
                let left = self.eval(&node.left)?;
                let right = self.eval(&node.right)?;
                Ok(binary_op(&node.op, &left, &right)?)
            }
            Expr::UnaryOp(node) => {
                let operand = self.eval(&node.operand)?;
                match node.op {
                    ast::UnaryOp::Not => Ok(Value::Bool(!truthy(&operand))),
                    ast::UnaryOp::USub => match operand {
                        Value::Int(value) => Ok(Value::Int(-value)),
                        Value::Float(value) => Ok(Value::Float(-value)),
                        Value::Bool(value) => Ok(Value::Int(-i64::from(value))),
                        other => Err(ExecError::Py(exception(
                            "TypeError",
                            format!("bad operand type for unary -: '{}'", type_name(&other)),
                        ))),
                    },
                    _ => Err(ExecError::Unsupported(
                        "unsupported unary operator".to_string(),
                    )),
                }
            }
            Expr::BoolOp(node) => {
                let mut last = Value::None;
                for value in &node.values {
                    last = self.eval(value)?;
                    match node.op {
                        ast::BoolOp::And if !truthy(&last) => return Ok(last),
                        ast::BoolOp::Or if truthy(&last) => return Ok(last),
                        _ => {}
                    }
                }
                Ok(last)
            }
            Expr::Compare(node) => {
                let mut left = self.eval(&node.left)?;
                for (op, comparator) in node.ops.iter().zip(node.comparators.iter()) {
                    let right = self.eval(comparator)?;
                    if !compare(&left, &right, op)? {
                        return Ok(Value::Bool(false));
                    }
                    left = right;
                }
                Ok(Value::Bool(true))
            }
            Expr::IfExp(node) => {
                if truthy(&self.eval(&node.test)?) {
                    self.eval(&node.body)
                } else {
                    self.eval(&node.orelse)
                }
            }
            Expr::ListComp(node) => {
                let mut out = Vec::new();
                self.run_comprehension(&node.generators, &mut |interp| {
                    out.push(interp.eval(&node.elt)?);
                    Ok(())
                })?;
                Ok(Value::List(Rc::new(RefCell::new(out))))
            }
            Expr::DictComp(node) => {
                let mut out: Vec<(Value, Value)> = Vec::new();
                self.run_comprehension(&node.generators, &mut |interp| {
                    let key = interp.eval(&node.key)?;
                    let value = interp.eval(&node.value)?;
                    dict_set(&mut out, key, value);
                    Ok(())
                })?;
                Ok(Value::Dict(Rc::new(RefCell::new(out))))
            }
            Expr::Call(node) => self.eval_call(node),
            Expr::Await(node) => {
                let value = self.eval(&node.value)?;
                self.await_value(value)
            }
            other => Err(ExecError::Unsupported(format!(
                "unsupported expression: {other:?}"
            ))),
        }
    }

    fn run_comprehension(
        &mut self,
        generators: &[ast::Comprehension],
        body: &mut dyn FnMut(&mut Interp) -> Result<(), ExecError>,
    ) -> Result<(), ExecError> {
        if generators.len() != 1 {
            return Err(ExecError::Unsupported(
                "comprehensions with multiple for clauses are unsupported".to_string(),
            ));
        }
        let generator = &generators[0];
        if generator.is_async {
            return Err(ExecError::Unsupported(
                "async comprehensions are unsupported".to_string(),
            ));
        }
        let iterable = self.eval(&generator.iter)?;
        for item in iterate(&iterable)? {
            self.assign_target(&generator.target, item)?;
            let mut keep = true;
            for condition in &generator.ifs {
                if !truthy(&self.eval(condition)?) {
                    keep = false;
                    break;
                }
            }
            if keep {
                body(self)?;
            }
        }
        Ok(())
    }

    fn eval_call(&mut self, node: &ast::ExprCall) -> Result<Value, ExecError> {
        if let Expr::Name(name) = node.func.as_ref() {
            if name.id.as_str() == "next" {
                return self.eval_next(node);
            }
        }
        let function = self.eval(&node.func)?;
        let mut args = Vec::new();
        for argument in &node.args {
            args.push(self.eval(argument)?);
        }
        let mut kwargs: Vec<(String, Value)> = Vec::new();
        for keyword in &node.keywords {
            let key = keyword.arg.as_ref().ok_or_else(|| {
                ExecError::Unsupported("keyword unpacking is unsupported".to_string())
            })?;
            kwargs.push((key.as_str().to_string(), self.eval(&keyword.value)?));
        }
        self.call_value(&function, args, kwargs)
    }

    fn eval_next(&mut self, node: &ast::ExprCall) -> Result<Value, ExecError> {
        if node.args.is_empty() || node.args.len() > 2 || !node.keywords.is_empty() {
            return Err(ExecError::Unsupported(
                "next() takes an iterable and optional default".to_string(),
            ));
        }
        let default = if node.args.len() == 2 {
            Some(self.eval(&node.args[1])?)
        } else {
            None
        };
        match &node.args[0] {
            Expr::GeneratorExp(generator) => {
                if generator.generators.len() != 1 || generator.generators[0].is_async {
                    return Err(ExecError::Unsupported(
                        "unsupported generator expression".to_string(),
                    ));
                }
                let clause = &generator.generators[0];
                let iterable = self.eval(&clause.iter)?;
                for item in iterate(&iterable)? {
                    self.assign_target(&clause.target, item)?;
                    let mut keep = true;
                    for condition in &clause.ifs {
                        if !truthy(&self.eval(condition)?) {
                            keep = false;
                            break;
                        }
                    }
                    if keep {
                        return self.eval(&generator.elt);
                    }
                }
                default.ok_or_else(|| ExecError::Py(exception("StopIteration", "")))
            }
            expression => {
                let iterable = self.eval(expression)?;
                let items = iterate(&iterable)?;
                match items.into_iter().next() {
                    Some(value) => Ok(value),
                    None => default.ok_or_else(|| ExecError::Py(exception("StopIteration", ""))),
                }
            }
        }
    }

    pub fn call_value(
        &mut self,
        function: &Value,
        args: Vec<Value>,
        kwargs: Vec<(String, Value)>,
    ) -> Result<Value, ExecError> {
        match function {
            Value::Builtin(name) => self.call_builtin(name, args, kwargs),
            Value::Method(receiver, name) => self.call_method(receiver, name, args, kwargs),
            Value::Function(function) => {
                if function.is_async {
                    return Ok(Value::Coroutine(Rc::new(Coroutine::User(
                        function.clone(),
                        args,
                        kwargs,
                    ))));
                }
                self.run_function(function.clone(), args, kwargs)
            }
            other => Err(ExecError::Py(exception(
                "TypeError",
                format!("'{}' object is not callable", type_name(other)),
            ))),
        }
    }

    fn await_value(&mut self, value: Value) -> Result<Value, ExecError> {
        match value {
            Value::Coroutine(coroutine) => match coroutine.as_ref() {
                Coroutine::Helper(call) => Ok(self.helpers.call(call.clone())?),
                Coroutine::User(function, args, kwargs) => {
                    let args = args.clone();
                    let kwargs = kwargs.clone();
                    self.run_function(function.clone(), args, kwargs)
                }
            },
            Value::Task(id) => Ok(self.helpers.join(id)?),
            other => Err(ExecError::Py(exception(
                "TypeError",
                format!(
                    "object {} can't be used in 'await' expression",
                    type_name(&other)
                ),
            ))),
        }
    }

    fn skips_definition(&self, name: &str) -> bool {
        self.reachable
            .as_ref()
            .map(|set| !set.contains(name))
            .unwrap_or(false)
    }

    fn run_function(
        &mut self,
        function: Rc<UserFunction>,
        args: Vec<Value>,
        kwargs: Vec<(String, Value)>,
    ) -> Result<Value, ExecError> {
        if self.depth >= MAX_DEPTH {
            return Err(ExecError::Py(exception(
                "RuntimeError",
                "maximum recursion depth exceeded",
            )));
        }
        if args.len() > function.params.len() {
            return Err(ExecError::Py(exception(
                "TypeError",
                format!(
                    "{}() takes {} positional arguments but {} were given",
                    function.name,
                    function.params.len(),
                    args.len()
                ),
            )));
        }
        let mut bindings: Vec<Option<Value>> = function
            .params
            .iter()
            .enumerate()
            .map(|(index, _)| args.get(index).cloned())
            .collect();
        for (name, value) in kwargs {
            let index = function
                .params
                .iter()
                .position(|param| param.name == name)
                .ok_or_else(|| {
                    ExecError::Py(exception(
                        "TypeError",
                        format!(
                            "{}() got an unexpected keyword argument '{name}'",
                            function.name
                        ),
                    ))
                })?;
            if bindings[index].is_some() {
                return Err(ExecError::Py(exception(
                    "TypeError",
                    format!(
                        "{}() got multiple values for argument '{name}'",
                        function.name
                    ),
                )));
            }
            bindings[index] = Some(value);
        }
        let mut scope = HashMap::new();
        for (index, param) in function.params.iter().enumerate() {
            let value = if let Some(bound) = bindings[index].clone() {
                bound
            } else if let Some(default) = &param.default {
                default.clone()
            } else {
                return Err(ExecError::Py(exception(
                    "TypeError",
                    format!("missing argument: {}", param.name),
                )));
            };
            scope.insert(param.name.clone(), value);
        }
        self.scopes.push(scope);
        self.depth += 1;
        let outcome = self.exec_block(&function.body);
        self.depth -= 1;
        self.scopes.pop();
        match outcome? {
            Flow::Return(value) => Ok(value),
            Flow::Normal => Ok(Value::None),
            Flow::Break | Flow::Continue => Err(ExecError::Unsupported(
                "break/continue outside a loop".to_string(),
            )),
        }
    }

    fn call_builtin(
        &mut self,
        name: &str,
        args: Vec<Value>,
        kwargs: Vec<(String, Value)>,
    ) -> Result<Value, ExecError> {
        const HELPER_NAMES: &[&str] = &[
            "navigate",
            "click_selector",
            "click_text",
            "human_click_selector",
            "human_type",
            "fill_selector",
            "fill_by_label",
            "wait_for_selector",
            "wait",
            "evaluate",
            "send_keys",
            "get_tabs",
            "switch",
            "close",
            "click_selector_and_wait_for_new_tab",
            "wait_for_download",
        ];
        if !kwargs.is_empty() && name != "print" && !HELPER_NAMES.contains(&name) {
            return Err(ExecError::Unsupported(format!(
                "keyword arguments to {name} are unsupported"
            )));
        }
        match name {
            "Exception" | "RuntimeError" | "LookupError" | "ValueError" | "TypeError"
            | "OSError" | "TimeoutError" | "KeyError" | "IndexError" | "ZeroDivisionError"
            | "NameError" | "StopIteration" | "EvaluateError" => {
                let message = match args.len() {
                    0 => String::new(),
                    1 => py_str(&args[0]),
                    _ => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("{name} takes at most one argument"),
                        )))
                    }
                };
                Ok(Value::Exception(Rc::new(exception(
                    static_class(name),
                    message,
                ))))
            }
            "bool" => {
                if args.len() > 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "bool takes at most one argument",
                    )));
                }
                Ok(Value::Bool(args.first().map(truthy).unwrap_or(false)))
            }
            "str" => Ok(Value::Str(Rc::from(
                match args.len() {
                    0 => String::new(),
                    1 => py_str(&args[0]),
                    _ => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            "str takes at most one argument",
                        )))
                    }
                }
                .as_str(),
            ))),
            "int" => {
                if args.len() > 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "int takes at most one argument",
                    )));
                }
                let value = match args.first() {
                    None => 0,
                    Some(Value::Int(item)) => *item,
                    Some(Value::Bool(item)) => i64::from(u8::from(*item)),
                    Some(Value::Float(item)) => *item as i64,
                    Some(Value::Str(text)) => text.trim().parse::<i64>().map_err(|_| {
                        ExecError::Py(exception(
                            "ValueError",
                            format!(
                                "invalid literal for int() with base 10: {}",
                                py_repr(&args[0])
                            ),
                        ))
                    })?,
                    Some(other) => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!(
                                "int() argument must be a string, a bytes-like object or a number, not '{}'",
                                type_name(other)
                            ),
                        )))
                    }
                };
                Ok(Value::Int(value))
            }
            "len" => {
                if args.len() != 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "len takes one argument",
                    )));
                }
                let length = match &args[0] {
                    Value::Str(text) => text.chars().count(),
                    Value::List(items) => items.borrow().len(),
                    Value::Tuple(items) => items.len(),
                    Value::Dict(items) => items.borrow().len(),
                    other => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("object of type '{}' has no len()", type_name(other)),
                        )))
                    }
                };
                Ok(Value::Int(length as i64))
            }
            "range" => {
                let values = range_values(&args)?;
                Ok(Value::List(Rc::new(RefCell::new(values))))
            }
            "reversed" => {
                if args.len() != 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "reversed takes one argument",
                    )));
                }
                let mut items = iterate(&args[0])?;
                items.reverse();
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            "list" => {
                let items = if args.is_empty() {
                    Vec::new()
                } else {
                    iterate(&args[0])?
                };
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            "dict" => {
                let mut items: Vec<(Value, Value)> = Vec::new();
                if let Some(pairs) = args.first() {
                    for pair in iterate(pairs)? {
                        let parts = iterate(&pair)?;
                        if parts.len() != 2 {
                            return Err(ExecError::Py(exception(
                                "ValueError",
                                "dictionary update sequence element has length other than 2",
                            )));
                        }
                        dict_set(&mut items, parts[0].clone(), parts[1].clone());
                    }
                }
                Ok(Value::Dict(Rc::new(RefCell::new(items))))
            }
            "round" => {
                let value = match args.first() {
                    Some(Value::Int(item)) => *item as f64,
                    Some(Value::Float(item)) => *item,
                    Some(Value::Bool(item)) => f64::from(u8::from(*item)),
                    Some(other) => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("type {} doesn't define __round__", type_name(other)),
                        )))
                    }
                    None => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            "round takes at least one argument",
                        )))
                    }
                };
                let spec = match args.get(1) {
                    Some(Value::Int(item)) => RoundSpec::Digits(*item),
                    Some(other) => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!(
                                "'{}' object cannot be interpreted as an integer",
                                type_name(other)
                            ),
                        )))
                    }
                    None => RoundSpec::Omitted,
                };
                round_value(value, spec, matches!(args.first(), Some(Value::Int(_))))
            }
            "__import__" => {
                if args.len() != 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "__import__ takes exactly one argument",
                    )));
                }
                let module = match &args[0] {
                    Value::Str(name) if name.as_ref() == "time" => "time",
                    Value::Str(name) => {
                        return Err(ExecError::Unsupported(format!(
                            "__import__ is limited to time, got {name}"
                        )))
                    }
                    other => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("__import__ expects str, got {}", type_name(other)),
                        )))
                    }
                };
                Ok(Value::Module(module))
            }
            "open" => {
                if args.is_empty() || args.len() > 2 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "open takes one path and an optional mode",
                    )));
                }
                let path = match &args[0] {
                    Value::Str(text) => PathBuf::from(text.to_string()),
                    Value::Path(path) => (**path).clone(),
                    other => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("open expects str or Path, got {}", type_name(other)),
                        )))
                    }
                };
                let mode = match args.get(1) {
                    None => FileMode::Read,
                    Some(Value::Str(text)) if text.as_ref() == "r" => FileMode::Read,
                    Some(Value::Str(text)) if text.as_ref() == "w" => FileMode::Write,
                    Some(Value::Str(text)) => {
                        return Err(ExecError::Unsupported(format!(
                            "open mode {text:?} is unsupported"
                        )))
                    }
                    Some(other) => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("open mode must be str, got {}", type_name(other)),
                        )))
                    }
                };
                if mode == FileMode::Write {
                    std::fs::write(&path, "")
                        .map_err(|error| ExecError::Py(exception("OSError", error.to_string())))?;
                }
                Ok(Value::TextFile(Rc::new(TextFile { path, mode })))
            }
            "Path" => {
                if args.len() != 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "Path takes exactly one argument",
                    )));
                }
                let value = match &args[0] {
                    Value::Str(text) => text.to_string(),
                    Value::Path(path) => path.to_string_lossy().to_string(),
                    other => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("Path expects str or Path, got {}", type_name(other)),
                        )))
                    }
                };
                Ok(Value::Path(Rc::new(PathBuf::from(value))))
            }
            "print" => {
                let mut parts: Vec<String> = args.iter().map(py_str).collect();
                for (_, value) in kwargs {
                    parts.push(py_str(&value));
                }
                self.output.push(parts.join(" "));
                Ok(Value::None)
            }
            "navigate"
            | "click_selector"
            | "click_text"
            | "human_click_selector"
            | "human_type"
            | "fill_selector"
            | "fill_by_label"
            | "wait_for_selector"
            | "wait"
            | "page_title"
            | "page_text"
            | "evaluate"
            | "send_keys"
            | "get_tabs"
            | "switch"
            | "close"
            | "click_selector_and_wait_for_new_tab"
            | "wait_for_download" => Ok(Value::Coroutine(Rc::new(Coroutine::Helper(HelperCall {
                name: name.to_string(),
                args,
                kwargs,
            })))),
            other => Err(ExecError::Unsupported(format!(
                "unsupported builtin: {other}"
            ))),
        }
    }

    fn call_method(
        &mut self,
        receiver: &Value,
        name: &str,
        args: Vec<Value>,
        kwargs: Vec<(String, Value)>,
    ) -> Result<Value, ExecError> {
        let allows_keywords = (matches!(receiver, Value::Module("browser"))
            && matches!(name, "take_screenshot" | "_cdp_set_viewport"))
            || (matches!(receiver, Value::Module("_json")) && name == "dumps");
        if !kwargs.is_empty() && !allows_keywords {
            return Err(ExecError::Unsupported(
                "keyword arguments to methods are unsupported".to_string(),
            ));
        }
        match (receiver, name) {
            (Value::Dict(items), "get") => {
                if args.is_empty() || args.len() > 2 {
                    return Err(ExecError::Unsupported(
                        "dict.get takes a key and optional default".to_string(),
                    ));
                }
                let default = args.get(1).cloned().unwrap_or(Value::None);
                Ok(items
                    .borrow()
                    .iter()
                    .find(|(key, _)| value_eq(key, &args[0]))
                    .map(|(_, value)| value.clone())
                    .unwrap_or(default))
            }
            (Value::Dict(items), "items") => {
                if !args.is_empty() {
                    return Err(ExecError::Unsupported(
                        "dict.items takes no arguments".to_string(),
                    ));
                }
                let pairs: Vec<Value> = items
                    .borrow()
                    .iter()
                    .map(|(key, value)| Value::Tuple(Rc::new(vec![key.clone(), value.clone()])))
                    .collect();
                Ok(Value::List(Rc::new(RefCell::new(pairs))))
            }
            (Value::Module("time"), "time") => {
                if !args.is_empty() {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "time takes no arguments",
                    )));
                }
                Ok(Value::Float(
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|duration| duration.as_secs_f64())
                        .unwrap_or(0.0),
                ))
            }
            (Value::TextFile(file), "read") => {
                if !args.is_empty() {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "read takes no arguments",
                    )));
                }
                if file.mode != FileMode::Read {
                    return Err(ExecError::Unsupported(
                        "read on a write-only file is unsupported".to_string(),
                    ));
                }
                let text = std::fs::read_to_string(&file.path)
                    .map_err(|error| ExecError::Py(exception("OSError", error.to_string())))?;
                let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
                Ok(Value::Str(Rc::from(normalized.as_str())))
            }
            (Value::TextFile(file), "write") => {
                if args.len() != 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "write takes exactly one argument",
                    )));
                }
                if file.mode != FileMode::Write {
                    return Err(ExecError::Unsupported(
                        "write on a read-only file is unsupported".to_string(),
                    ));
                }
                let text = match &args[0] {
                    Value::Str(text) => text.to_string(),
                    other => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("write expects str, got {}", type_name(other)),
                        )))
                    }
                };
                let mut handle = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&file.path)
                    .map_err(|error| ExecError::Py(exception("OSError", error.to_string())))?;
                handle
                    .write_all(text.as_bytes())
                    .map_err(|error| ExecError::Py(exception("OSError", error.to_string())))?;
                Ok(Value::Int(text.chars().count() as i64))
            }
            (Value::Path(path), "read_text") => {
                if !args.is_empty() {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "read_text takes no arguments",
                    )));
                }
                let text = std::fs::read_to_string(&**path)
                    .map_err(|error| ExecError::Py(exception("OSError", error.to_string())))?;
                let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
                Ok(Value::Str(Rc::from(normalized.as_str())))
            }
            (Value::Path(path), "write_text") => {
                if args.len() != 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "write_text takes exactly one argument",
                    )));
                }
                let text = match &args[0] {
                    Value::Str(text) => text.to_string(),
                    other => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!("write_text expects str, got {}", type_name(other)),
                        )))
                    }
                };
                std::fs::write(&**path, &text)
                    .map_err(|error| ExecError::Py(exception("OSError", error.to_string())))?;
                Ok(Value::Int(text.chars().count() as i64))
            }
            (Value::Str(text), "lower") => {
                if !args.is_empty() {
                    return Err(ExecError::Unsupported(
                        "str.lower takes no arguments".to_string(),
                    ));
                }
                Ok(Value::Str(Rc::from(text.to_lowercase().as_str())))
            }
            (Value::Module("asyncio"), "create_task") => {
                if args.len() != 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "create_task takes one coroutine",
                    )));
                }
                match &args[0] {
                    Value::Coroutine(coroutine) => match coroutine.as_ref() {
                        Coroutine::Helper(call) => {
                            Ok(Value::Task(self.helpers.spawn(call.clone())?))
                        }
                        Coroutine::User(_, _, _) => Err(ExecError::Unsupported(
                            "create_task is limited to helper coroutines".to_string(),
                        )),
                    },
                    other => Err(ExecError::Py(exception(
                        "TypeError",
                        format!("create_task expects a coroutine, got {}", type_name(other)),
                    ))),
                }
            }
            (Value::Module("asyncio"), "sleep") => {
                Ok(Value::Coroutine(Rc::new(Coroutine::Helper(HelperCall {
                    name: "asyncio.sleep".to_string(),
                    args,
                    kwargs,
                }))))
            }
            (Value::Module("asyncio"), "get_event_loop")
            | (Value::Module("asyncio"), "get_running_loop") => {
                if !args.is_empty() {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "loop takes no arguments",
                    )));
                }
                Ok(Value::Loop)
            }
            (Value::Loop, "time") => {
                if !args.is_empty() {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "loop.time takes no arguments",
                    )));
                }
                Ok(Value::Float(monotonic_seconds()))
            }
            (Value::Module("_json"), "dumps") => {
                if args.len() != 1 {
                    return Err(ExecError::Py(exception(
                        "TypeError",
                        "dumps takes one argument",
                    )));
                }
                let mut indent: Option<usize> = None;
                let mut ensure_ascii = true;
                let mut sort_keys = false;
                for (key, value) in &kwargs {
                    match key.as_str() {
                        "indent" => match value {
                            Value::None => indent = None,
                            Value::Int(number) if *number >= 0 => indent = Some(*number as usize),
                            _ => {
                                return Err(ExecError::Py(exception(
                                    "TypeError",
                                    "indent must be a non-negative integer or None",
                                )))
                            }
                        },
                        "ensure_ascii" => match value {
                            Value::Bool(flag) => ensure_ascii = *flag,
                            _ => {
                                return Err(ExecError::Py(exception(
                                    "TypeError",
                                    "ensure_ascii must be a bool",
                                )))
                            }
                        },
                        "sort_keys" => match value {
                            Value::Bool(flag) => sort_keys = *flag,
                            _ => {
                                return Err(ExecError::Py(exception(
                                    "TypeError",
                                    "sort_keys must be a bool",
                                )))
                            }
                        },
                        other => {
                            return Err(ExecError::Unsupported(format!(
                                "unsupported json.dumps keyword: {other}"
                            )))
                        }
                    }
                }
                let text = json_dumps(&args[0], indent, ensure_ascii, sort_keys)?;
                Ok(Value::Str(Rc::from(text.as_str())))
            }
            (Value::Module("browser"), "export_storage_state") => {
                Ok(Value::Coroutine(Rc::new(Coroutine::Helper(HelperCall {
                    name: "export_storage_state".to_string(),
                    args,
                    kwargs,
                }))))
            }
            (Value::Module("browser"), "take_screenshot") => {
                Ok(Value::Coroutine(Rc::new(Coroutine::Helper(HelperCall {
                    name: "take_screenshot".to_string(),
                    args,
                    kwargs,
                }))))
            }
            (Value::Module("browser"), "_cdp_set_viewport") => {
                Ok(Value::Coroutine(Rc::new(Coroutine::Helper(HelperCall {
                    name: "_cdp_set_viewport".to_string(),
                    args,
                    kwargs,
                }))))
            }
            (_, other) => Err(ExecError::Unsupported(format!(
                "unsupported method: {other}"
            ))),
        }
    }
}

fn monotonic_seconds() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    let start = START.get_or_init(Instant::now);
    start.elapsed().as_secs_f64()
}

pub fn serde_to_py(value: &serde_json::Value) -> Value {
    match value {
        serde_json::Value::Null => Value::None,
        serde_json::Value::Bool(item) => Value::Bool(*item),
        serde_json::Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                Value::Int(int)
            } else {
                Value::Float(number.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(text) => Value::Str(Rc::from(text.as_str())),
        serde_json::Value::Array(items) => Value::List(Rc::new(RefCell::new(
            items.iter().map(serde_to_py).collect(),
        ))),
        serde_json::Value::Object(map) => {
            let mut pairs = Vec::new();
            for (key, item) in map {
                pairs.push((Value::Str(Rc::from(key.as_str())), serde_to_py(item)));
            }
            Value::Dict(Rc::new(RefCell::new(pairs)))
        }
    }
}

fn json_escape(text: &str, ensure_ascii: bool) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ch if (ch as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch if ensure_ascii && !ch.is_ascii() => {
                let code = ch as u32;
                if code <= 0xffff {
                    out.push_str(&format!("\\u{:04x}", code));
                } else {
                    let code = code - 0x10000;
                    let high = 0xd800 + (code >> 10);
                    let low = 0xdc00 + (code & 0x3ff);
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", high, low));
                }
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn json_push_indent(out: &mut String, level: usize, indent: Option<usize>) {
    if let Some(width) = indent {
        for _ in 0..level.saturating_mul(width) {
            out.push(' ');
        }
    }
}

fn json_write_value(
    value: &Value,
    out: &mut String,
    level: usize,
    indent: Option<usize>,
    ensure_ascii: bool,
    sort_keys: bool,
) -> Result<(), ExecError> {
    match value {
        Value::None => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(item) => out.push_str(&item.to_string()),
        Value::Float(item) => {
            let number = serde_json::Number::from_f64(*item)
                .ok_or_else(|| ExecError::Unsupported("non-finite float in JSON".to_string()))?;
            out.push_str(&number.to_string());
        }
        Value::Str(text) => out.push_str(&json_escape(text, ensure_ascii)),
        Value::List(items) => {
            let items = items.borrow();
            json_write_sequence(items.iter(), out, level, indent, ensure_ascii, sort_keys)?;
        }
        Value::Tuple(items) => {
            json_write_sequence(items.iter(), out, level, indent, ensure_ascii, sort_keys)?;
        }
        Value::Dict(items) => {
            let items = items.borrow();
            let mut pairs: Vec<(String, Value)> = Vec::with_capacity(items.len());
            for (key, item) in items.iter() {
                let name = match key {
                    Value::Str(text) => text.to_string(),
                    Value::Int(number) => number.to_string(),
                    Value::Bool(true) => "true".to_string(),
                    Value::Bool(false) => "false".to_string(),
                    Value::None => "null".to_string(),
                    Value::Float(number) => serde_json::Number::from_f64(*number)
                        .map(|value| value.to_string())
                        .ok_or_else(|| {
                            ExecError::Unsupported("non-finite float in JSON".to_string())
                        })?,
                    other => {
                        return Err(ExecError::Py(exception(
                            "TypeError",
                            format!(
                                "keys must be str, int, float, bool or None, not {}",
                                type_name(other)
                            ),
                        )))
                    }
                };
                pairs.push((name, item.clone()));
            }
            if sort_keys {
                pairs.sort_by(|left, right| left.0.cmp(&right.0));
            }
            json_write_object(&pairs, out, level, indent, ensure_ascii, sort_keys)?;
        }
        other => {
            return Err(ExecError::Py(exception(
                "TypeError",
                format!(
                    "Object of type {} is not JSON serializable",
                    type_name(other)
                ),
            )))
        }
    }
    Ok(())
}

fn json_write_sequence<'a>(
    items: impl Iterator<Item = &'a Value>,
    out: &mut String,
    level: usize,
    indent: Option<usize>,
    ensure_ascii: bool,
    sort_keys: bool,
) -> Result<(), ExecError> {
    let items: Vec<&Value> = items.collect();
    if items.is_empty() {
        out.push_str("[]");
        return Ok(());
    }
    out.push('[');
    if indent.is_some() {
        out.push('\n');
    }
    for (index, item) in items.into_iter().enumerate() {
        if index > 0 {
            out.push(',');
            if indent.is_some() {
                out.push('\n');
            } else {
                out.push(' ');
            }
        }
        if indent.is_some() {
            json_push_indent(out, level + 1, indent);
        }
        json_write_value(item, out, level + 1, indent, ensure_ascii, sort_keys)?;
    }
    if indent.is_some() {
        out.push('\n');
        json_push_indent(out, level, indent);
    }
    out.push(']');
    Ok(())
}

fn json_write_object(
    pairs: &[(String, Value)],
    out: &mut String,
    level: usize,
    indent: Option<usize>,
    ensure_ascii: bool,
    sort_keys: bool,
) -> Result<(), ExecError> {
    if pairs.is_empty() {
        out.push_str("{}");
        return Ok(());
    }
    out.push('{');
    if indent.is_some() {
        out.push('\n');
    }
    for (index, (key, item)) in pairs.iter().enumerate() {
        if index > 0 {
            out.push(',');
            if indent.is_some() {
                out.push('\n');
            } else {
                out.push(' ');
            }
        }
        if indent.is_some() {
            json_push_indent(out, level + 1, indent);
        }
        out.push_str(&json_escape(key, ensure_ascii));
        out.push_str(": ");
        json_write_value(item, out, level + 1, indent, ensure_ascii, sort_keys)?;
    }
    if indent.is_some() {
        out.push('\n');
        json_push_indent(out, level, indent);
    }
    out.push('}');
    Ok(())
}

pub fn json_dumps(
    value: &Value,
    indent: Option<usize>,
    ensure_ascii: bool,
    sort_keys: bool,
) -> Result<String, ExecError> {
    let mut out = String::new();
    json_write_value(value, &mut out, 0, indent, ensure_ascii, sort_keys)?;
    Ok(out)
}

pub fn value_to_json(value: &Value) -> Result<serde_json::Value, ExecError> {
    use serde_json::Value as Json;
    Ok(match value {
        Value::None => Json::Null,
        Value::Bool(item) => Json::Bool(*item),
        Value::Int(item) => Json::Number((*item).into()),
        Value::Float(item) => serde_json::Number::from_f64(*item)
            .map(Json::Number)
            .ok_or_else(|| ExecError::Unsupported("non-finite float in JSON".to_string()))?,
        Value::Str(text) => Json::String(text.to_string()),
        Value::List(items) => Json::Array(
            items
                .borrow()
                .iter()
                .map(value_to_json)
                .collect::<Result<_, _>>()?,
        ),
        Value::Tuple(items) => {
            Json::Array(items.iter().map(value_to_json).collect::<Result<_, _>>()?)
        }
        Value::Dict(items) => {
            let mut map = serde_json::Map::new();
            for (key, item) in items.borrow().iter() {
                let name = match key {
                    Value::Str(text) => text.to_string(),
                    other => {
                        return Err(ExecError::Unsupported(format!(
                            "JSON dict keys must be strings, got {}",
                            type_name(other)
                        )))
                    }
                };
                map.insert(name, value_to_json(item)?);
            }
            Json::Object(map)
        }
        other => {
            return Err(ExecError::Unsupported(format!(
                "value is not JSON serializable: {other:?}"
            )))
        }
    })
}

fn static_class(name: &str) -> &'static str {
    match name {
        "Exception" => "Exception",
        "RuntimeError" => "RuntimeError",
        "LookupError" => "LookupError",
        "ValueError" => "ValueError",
        "TypeError" => "TypeError",
        "OSError" => "OSError",
        "TimeoutError" => "TimeoutError",
        "KeyError" => "KeyError",
        "IndexError" => "IndexError",
        "ZeroDivisionError" => "ZeroDivisionError",
        "NameError" => "NameError",
        "StopIteration" => "StopIteration",
        "EvaluateError" => "EvaluateError",
        _ => "Exception",
    }
}

fn constant_value(constant: &Constant) -> Result<Value, ExecError> {
    match constant {
        Constant::None => Ok(Value::None),
        Constant::Bool(item) => Ok(Value::Bool(*item)),
        Constant::Int(item) => item
            .to_string()
            .parse::<i64>()
            .map(Value::Int)
            .map_err(|_| ExecError::Unsupported("integer literal out of range".to_string())),
        Constant::Float(item) => Ok(Value::Float(*item)),
        Constant::Str(item) => Ok(Value::Str(Rc::from(item.as_str()))),
        Constant::Tuple(items) => {
            let mut values = Vec::new();
            for item in items {
                values.push(constant_value(item)?);
            }
            Ok(Value::Tuple(Rc::new(values)))
        }
        other => Err(ExecError::Unsupported(format!(
            "unsupported constant: {other:?}"
        ))),
    }
}

fn raise_value(value: &Value) -> Result<PyException, ExecError> {
    match value {
        Value::Exception(error) => Ok((**error).clone()),
        Value::Builtin(name) => Ok(exception(static_class(name), "")),
        other => Err(ExecError::Py(exception(
            "TypeError",
            format!(
                "exceptions must derive from BaseException, got {}",
                type_name(other)
            ),
        ))),
    }
}

fn attribute(base: &Value, name: &str) -> Result<Value, ExecError> {
    match (base, name) {
        (Value::Dict(_), "get") | (Value::Dict(_), "items") | (Value::Str(_), "lower") => {
            Ok(Value::Method(
                Box::new(base.clone()),
                match name {
                    "get" => "get",
                    "items" => "items",
                    "lower" => "lower",
                    _ => {
                        return Err(ExecError::Unsupported(format!(
                            "unsupported attribute: {name}"
                        )))
                    }
                },
            ))
        }
        (Value::Loop, "time") => Ok(Value::Method(Box::new(Value::Loop), "time")),
        (Value::Path(_), "read_text") => Ok(Value::Method(Box::new(base.clone()), "read_text")),
        (Value::Path(_), "write_text") => Ok(Value::Method(Box::new(base.clone()), "write_text")),
        (Value::TextFile(_), "read") => Ok(Value::Method(Box::new(base.clone()), "read")),
        (Value::TextFile(_), "write") => Ok(Value::Method(Box::new(base.clone()), "write")),
        (Value::Module("time"), "time") => Ok(Value::Method(Box::new(base.clone()), "time")),
        (Value::Module("asyncio"), "sleep") => Ok(Value::Method(Box::new(base.clone()), "sleep")),
        (Value::Module("asyncio"), "create_task") => {
            Ok(Value::Method(Box::new(base.clone()), "create_task"))
        }
        (Value::Module("asyncio"), "get_event_loop") => {
            Ok(Value::Method(Box::new(base.clone()), "get_event_loop"))
        }
        (Value::Module("asyncio"), "get_running_loop") => {
            Ok(Value::Method(Box::new(base.clone()), "get_running_loop"))
        }
        (Value::Module("_json"), "dumps") => Ok(Value::Method(Box::new(base.clone()), "dumps")),
        (Value::Module("browser"), "export_storage_state") => Ok(Value::Method(
            Box::new(base.clone()),
            "export_storage_state",
        )),
        (Value::Module("browser"), "take_screenshot") => {
            Ok(Value::Method(Box::new(base.clone()), "take_screenshot"))
        }
        (Value::Module("browser"), "_cdp_set_viewport") => {
            Ok(Value::Method(Box::new(base.clone()), "_cdp_set_viewport"))
        }
        _ => Err(ExecError::Unsupported(format!(
            "unsupported attribute: {name}"
        ))),
    }
}

fn get_item(container: &Value, key: &Value) -> Result<Value, ExecError> {
    match (container, key) {
        (Value::List(items), Value::Int(index)) => {
            let items = items.borrow();
            let index = normalize_index(*index, items.len())
                .ok_or_else(|| ExecError::Py(exception("IndexError", "list index out of range")))?;
            Ok(items[index].clone())
        }
        (Value::Tuple(items), Value::Int(index)) => {
            let index = normalize_index(*index, items.len()).ok_or_else(|| {
                ExecError::Py(exception("IndexError", "tuple index out of range"))
            })?;
            Ok(items[index].clone())
        }
        (Value::Str(text), Value::Int(index)) => {
            let chars: Vec<char> = text.chars().collect();
            let index = normalize_index(*index, chars.len()).ok_or_else(|| {
                ExecError::Py(exception("IndexError", "string index out of range"))
            })?;
            Ok(Value::Str(Rc::from(chars[index].to_string().as_str())))
        }
        (Value::Str(text), Value::Slice { .. }) => {
            let chars: Vec<char> = text.chars().collect();
            let indices = slice_indices(chars.len(), key)?;
            Ok(Value::Str(Rc::from(
                indices
                    .into_iter()
                    .map(|index| chars[index])
                    .collect::<String>()
                    .as_str(),
            )))
        }
        (Value::List(items), Value::Slice { .. }) => {
            let items = items.borrow();
            let indices = slice_indices(items.len(), key)?;
            Ok(Value::List(Rc::new(RefCell::new(
                indices
                    .into_iter()
                    .map(|index| items[index].clone())
                    .collect(),
            ))))
        }
        (Value::Tuple(items), Value::Slice { .. }) => {
            let indices = slice_indices(items.len(), key)?;
            Ok(Value::Tuple(Rc::new(
                indices
                    .into_iter()
                    .map(|index| items[index].clone())
                    .collect(),
            )))
        }
        (Value::Dict(items), key) => items
            .borrow()
            .iter()
            .find(|(item_key, _)| value_eq(item_key, key))
            .map(|(_, value)| value.clone())
            .ok_or_else(|| ExecError::Py(exception("KeyError", py_repr(key)))),
        (other, _) => Err(ExecError::Py(exception(
            "TypeError",
            format!("'{}' object is not subscriptable", type_name(other)),
        ))),
    }
}

fn assign_item(container: &Value, key: &Value, value: Value) -> Result<(), ExecError> {
    match (container, key) {
        (Value::List(items), Value::Int(index)) => {
            let mut items = items.borrow_mut();
            let index = normalize_index(*index, items.len()).ok_or_else(|| {
                ExecError::Py(exception(
                    "IndexError",
                    "list assignment index out of range",
                ))
            })?;
            items[index] = value;
            Ok(())
        }
        (Value::Dict(items), key) => {
            let mut items = items.borrow_mut();
            dict_set(&mut items, key.clone(), value);
            Ok(())
        }
        (other, _) => Err(ExecError::Py(exception(
            "TypeError",
            format!(
                "'{}' object does not support item assignment",
                type_name(other)
            ),
        ))),
    }
}

fn dict_set(items: &mut Vec<(Value, Value)>, key: Value, value: Value) {
    if let Some((_, existing)) = items
        .iter_mut()
        .find(|(item_key, _)| value_eq(item_key, &key))
    {
        *existing = value;
    } else {
        items.push((key, value));
    }
}

fn normalize_index(index: i64, length: usize) -> Option<usize> {
    let length_i64 = length as i64;
    let index = if index < 0 { length_i64 + index } else { index };
    if index < 0 || index >= length_i64 {
        None
    } else {
        Some(index as usize)
    }
}

fn slice_indices(length: usize, key: &Value) -> Result<Vec<usize>, ExecError> {
    let Value::Slice { start, stop, step } = key else {
        return Err(ExecError::Py(exception("TypeError", "slice key required")));
    };
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err(ExecError::Py(exception(
            "ValueError",
            "slice step cannot be zero",
        )));
    }
    let length_i64 = length as i64;
    let mut indices = Vec::new();
    if step > 0 {
        let start = match start {
            Some(value) if *value < 0 => *value + length_i64,
            Some(value) => *value,
            None => 0,
        }
        .clamp(0, length_i64);
        let stop = match stop {
            Some(value) if *value < 0 => *value + length_i64,
            Some(value) => *value,
            None => length_i64,
        }
        .clamp(0, length_i64);
        let mut index = start;
        while index < stop {
            indices.push(index as usize);
            index += step;
        }
    } else {
        let start = match start {
            Some(value) if *value < 0 => *value + length_i64,
            Some(value) => *value,
            None => length_i64 - 1,
        }
        .clamp(-1, length_i64 - 1);
        let stop = match stop {
            Some(value) if *value < 0 => *value + length_i64,
            Some(value) => *value,
            None => -1,
        }
        .clamp(-1, length_i64 - 1);
        let mut index = start;
        while index > stop {
            indices.push(index as usize);
            index += step;
        }
    }
    Ok(indices)
}

fn iterate(value: &Value) -> Result<Vec<Value>, ExecError> {
    match value {
        Value::List(items) => Ok(items.borrow().clone()),
        Value::Tuple(items) => Ok((**items).clone()),
        Value::Str(text) => Ok(text
            .chars()
            .map(|ch| Value::Str(Rc::from(ch.to_string().as_str())))
            .collect()),
        Value::Dict(items) => Ok(items.borrow().iter().map(|(key, _)| key.clone()).collect()),
        other => Err(ExecError::Py(exception(
            "TypeError",
            format!("'{}' object is not iterable", type_name(other)),
        ))),
    }
}

fn range_values(args: &[Value]) -> Result<Vec<Value>, ExecError> {
    let numbers: Vec<i64> = args
        .iter()
        .map(|value| match value {
            Value::Int(item) => Ok(*item),
            Value::Bool(item) => Ok(i64::from(*item)),
            other => Err(ExecError::Py(exception(
                "TypeError",
                format!(
                    "'{}' object cannot be interpreted as an integer",
                    type_name(other)
                ),
            ))),
        })
        .collect::<Result<_, _>>()?;
    let (start, stop, step) = match numbers.as_slice() {
        [stop] => (0, *stop, 1),
        [start, stop] => (*start, *stop, 1),
        [start, stop, step] => (*start, *stop, *step),
        _ => {
            return Err(ExecError::Py(exception(
                "TypeError",
                "range expected 1 to 3 arguments",
            )))
        }
    };
    if step == 0 {
        return Err(ExecError::Py(exception(
            "ValueError",
            "range() arg 3 must not be zero",
        )));
    }
    let mut values = Vec::new();
    let mut current = start;
    while (step > 0 && current < stop) || (step < 0 && current > stop) {
        values.push(Value::Int(current));
        current += step;
    }
    Ok(values)
}

enum RoundSpec {
    Omitted,
    Digits(i64),
}

fn round_value(value: f64, spec: RoundSpec, was_int: bool) -> Result<Value, ExecError> {
    match spec {
        RoundSpec::Omitted => {
            let rounded = round_decimal(value, 0)?;
            Ok(Value::Int(rounded as i64))
        }
        RoundSpec::Digits(digits) if (-10..=10).contains(&digits) => {
            let rounded = round_decimal(value, digits)?;
            if was_int {
                Ok(Value::Int(rounded as i64))
            } else {
                Ok(Value::Float(rounded))
            }
        }
        RoundSpec::Digits(_) => Err(ExecError::Unsupported(
            "round ndigits outside -10..=10".to_string(),
        )),
    }
}

fn round_decimal(value: f64, digits: i64) -> Result<f64, ExecError> {
    if !value.is_finite() {
        return Ok(value);
    }
    let negative = value.is_sign_negative() && value != 0.0;
    let magnitude = value.abs();
    if magnitude >= 1e12 {
        return Err(ExecError::Unsupported(
            "round magnitude out of range".to_string(),
        ));
    }
    let text = format!("{magnitude:.30}");
    let (integer, fraction) = text
        .split_once('.')
        .ok_or_else(|| ExecError::Unsupported("round format".to_string()))?;
    let int_len = integer.len() as i64;
    let all_digits: Vec<u8> = integer
        .bytes()
        .chain(fraction.bytes())
        .map(|byte| byte - b'0')
        .collect();
    let keep_len = int_len + digits;
    if keep_len < 0 {
        return Ok(0.0);
    }
    let keep_len = keep_len as usize;
    if keep_len == 0 {
        let first = all_digits[0];
        let rest_nonzero = all_digits[1..].iter().any(|digit| *digit != 0);
        let round_up = first > 5 || (first == 5 && rest_nonzero);
        if round_up {
            let unit = 10f64.powi((-digits) as i32);
            return Ok(unit);
        }
        return Ok(0.0);
    }
    let round_up = if keep_len >= all_digits.len() {
        false
    } else {
        let first = all_digits[keep_len];
        if first > 5 {
            true
        } else if first < 5 {
            false
        } else if all_digits[keep_len + 1..].iter().any(|digit| *digit != 0) {
            true
        } else {
            let last = all_digits[keep_len - 1];
            last % 2 == 1
        }
    };
    let mut kept = all_digits[..keep_len].to_vec();
    let mut int_len = int_len;
    if round_up {
        let mut index = kept.len();
        loop {
            if index == 0 {
                kept.insert(0, 1);
                int_len += 1;
                break;
            }
            index -= 1;
            if kept[index] == 9 {
                kept[index] = 0;
            } else {
                kept[index] += 1;
                break;
            }
        }
    }
    let kept_text: String = kept.iter().map(|digit| (b'0' + digit) as char).collect();
    let value_text = if kept.len() > int_len as usize {
        let (whole, part) = kept_text.split_at(int_len as usize);
        format!("{whole}.{part}")
    } else {
        format!(
            "{kept_text}{}",
            "0".repeat((int_len as usize).saturating_sub(kept.len()))
        )
    };
    let parsed: f64 = value_text
        .parse()
        .map_err(|_| ExecError::Unsupported("round parse".to_string()))?;
    Ok(if negative { -parsed } else { parsed })
}

pub fn binary_op(op: &ast::Operator, left: &Value, right: &Value) -> Result<Value, ExecError> {
    use ast::Operator;
    match op {
        Operator::Add => match (left, right) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_add(*b))),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a + b)),
            (Value::Int(a), Value::Float(b)) => Ok(Value::Float(*a as f64 + b)),
            (Value::Float(a), Value::Int(b)) => Ok(Value::Float(a + *b as f64)),
            (Value::Bool(a), Value::Bool(b)) => Ok(Value::Int(i64::from(*a) + i64::from(*b))),
            (Value::Str(a), Value::Str(b)) => Ok(Value::Str(Rc::from(format!("{a}{b}").as_str()))),
            (Value::List(a), Value::List(b)) => {
                let mut items = a.borrow().clone();
                items.extend(b.borrow().iter().cloned());
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            (Value::Tuple(a), Value::Tuple(b)) => {
                let mut items = (**a).clone();
                items.extend(b.iter().cloned());
                Ok(Value::Tuple(Rc::new(items)))
            }
            (a, b) => Err(ExecError::Py(exception(
                "TypeError",
                format!(
                    "unsupported operand types for +: '{}' and '{}'",
                    type_name(a),
                    type_name(b)
                ),
            ))),
        },
        Operator::Sub => numeric_binop(left, right, |a, b| a - b, |a, b| a - b),
        Operator::Mult => match (left, right) {
            (Value::Str(text), Value::Int(count)) | (Value::Int(count), Value::Str(text)) => {
                if *count < 0 {
                    return Ok(Value::Str(Rc::from("")));
                }
                Ok(Value::Str(Rc::from(text.repeat(*count as usize).as_str())))
            }
            _ => numeric_binop(left, right, |a, b| a * b, |a, b| a * b),
        },
        Operator::Div => {
            let (a, b) = numeric_pair(left, right)?;
            if b == 0.0 {
                return Err(ExecError::Py(exception(
                    "ZeroDivisionError",
                    "division by zero",
                )));
            }
            Ok(Value::Float(a / b))
        }
        Operator::Mod => match (left, right) {
            (Value::Str(format), _) => Ok(Value::Str(Rc::from(
                format_percent(format, right)?.as_str(),
            ))),
            _ => modulo(left, right),
        },
        other => Err(ExecError::Unsupported(format!(
            "unsupported operator: {other:?}"
        ))),
    }
}

fn modulo(left: &Value, right: &Value) -> Result<Value, ExecError> {
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => {
            if *b == 0 {
                return Err(ExecError::Py(exception(
                    "ZeroDivisionError",
                    "integer modulo by zero",
                )));
            }
            let quotient = (*a as f64 / *b as f64).floor();
            Ok(Value::Int(*a - (quotient as i64) * *b))
        }
        _ => {
            let (a, b) = numeric_pair(left, right)?;
            if b == 0.0 {
                return Err(ExecError::Py(exception(
                    "ZeroDivisionError",
                    "float modulo",
                )));
            }
            Ok(Value::Float(a - (a / b).floor() * b))
        }
    }
}

fn numeric_pair(left: &Value, right: &Value) -> Result<(f64, f64), ExecError> {
    let a = match left {
        Value::Int(item) => *item as f64,
        Value::Float(item) => *item,
        Value::Bool(item) => f64::from(u8::from(*item)),
        other => {
            return Err(ExecError::Py(exception(
                "TypeError",
                format!("unsupported numeric type: {}", type_name(other)),
            )))
        }
    };
    let b = match right {
        Value::Int(item) => *item as f64,
        Value::Float(item) => *item,
        Value::Bool(item) => f64::from(u8::from(*item)),
        other => {
            return Err(ExecError::Py(exception(
                "TypeError",
                format!("unsupported numeric type: {}", type_name(other)),
            )))
        }
    };
    Ok((a, b))
}

fn numeric_binop(
    left: &Value,
    right: &Value,
    int_op: impl Fn(i64, i64) -> i64,
    float_op: impl Fn(f64, f64) -> f64,
) -> Result<Value, ExecError> {
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => {
            if int_op(0, 0) == i64::MIN {
                return Err(ExecError::Unsupported("integer op".to_string()));
            }
            Ok(Value::Int(int_op(*a, *b)))
        }
        (Value::Bool(a), Value::Bool(b)) => Ok(Value::Int(int_op(i64::from(*a), i64::from(*b)))),
        (Value::Int(a), Value::Bool(b)) => Ok(Value::Int(int_op(*a, i64::from(*b)))),
        (Value::Bool(a), Value::Int(b)) => Ok(Value::Int(int_op(i64::from(*a), *b))),
        _ => {
            let (a, b) = numeric_pair(left, right)?;
            Ok(Value::Float(float_op(a, b)))
        }
    }
}

fn format_percent(format: &str, value: &Value) -> Result<String, ExecError> {
    let operands: Vec<Value> = match value {
        Value::Tuple(items) => (**items).clone(),
        other => vec![other.clone()],
    };
    let mut out = String::new();
    let mut chars = format.chars().peekable();
    let mut index = 0;
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('%') => out.push('%'),
            Some('s') => {
                let operand = operands.get(index).ok_or_else(|| {
                    ExecError::Py(exception(
                        "TypeError",
                        "not enough arguments for format string",
                    ))
                })?;
                out.push_str(&py_str(operand));
                index += 1;
            }
            Some(other) => {
                return Err(ExecError::Unsupported(format!(
                    "unsupported format specifier: %{other}"
                )))
            }
            None => return Err(ExecError::Py(exception("ValueError", "incomplete format"))),
        }
    }
    if index < operands.len() {
        return Err(ExecError::Py(exception(
            "TypeError",
            "not all arguments converted during string formatting",
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod json_tests {
    use super::*;

    fn text(value: &str) -> Value {
        Value::Str(Rc::from(value))
    }

    fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(items)))
    }

    fn dict(pairs: Vec<(&str, Value)>) -> Value {
        Value::Dict(Rc::new(RefCell::new(
            pairs
                .into_iter()
                .map(|(key, value)| (text(key), value))
                .collect(),
        )))
    }

    #[test]
    fn compact_matches_python() {
        let value = dict(vec![
            ("a", Value::Int(1)),
            ("b", list(vec![Value::Int(1), Value::Int(2)])),
        ]);
        assert_eq!(
            json_dumps(&value, None, true, false).unwrap(),
            r#"{"a": 1, "b": [1, 2]}"#
        );
    }

    #[test]
    fn indent_matches_python() {
        let value = dict(vec![
            ("a", list(vec![Value::Int(1), Value::Int(2)])),
            ("b", dict(vec![("c", Value::Int(3))])),
        ]);
        assert_eq!(
            json_dumps(&value, Some(2), true, false).unwrap(),
            "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {\n    \"c\": 3\n  }\n}"
        );
    }

    #[test]
    fn sort_keys_matches_python() {
        let value = dict(vec![("b", Value::Int(1)), ("a", Value::Int(2))]);
        assert_eq!(
            json_dumps(&value, None, true, true).unwrap(),
            r#"{"a": 2, "b": 1}"#
        );
    }

    #[test]
    fn unicode_and_escapes_match_python() {
        let value = dict(vec![("é", text("✓")), ("emoji", text("😀"))]);
        assert_eq!(
            json_dumps(&value, None, true, false).unwrap(),
            r#"{"\u00e9": "\u2713", "emoji": "\ud83d\ude00"}"#
        );
        assert_eq!(
            json_dumps(&value, None, false, false).unwrap(),
            r#"{"é": "✓", "emoji": "😀"}"#
        );
        let escaped = dict(vec![("q", text("a\"b\\c\n\t"))]);
        assert_eq!(
            json_dumps(&escaped, None, true, false).unwrap(),
            r#"{"q": "a\"b\\c\n\t"}"#
        );
    }

    #[test]
    fn mixed_values_match_python() {
        let value = list(vec![
            Value::None,
            Value::Bool(true),
            Value::Bool(false),
            Value::Int(1),
            Value::Float(1.5),
            Value::Float(1.0),
            text("x"),
        ]);
        assert_eq!(
            json_dumps(&value, None, true, false).unwrap(),
            r#"[null, true, false, 1, 1.5, 1.0, "x"]"#
        );
    }

    #[test]
    fn integer_keys_are_stringified() {
        let value = Value::Dict(Rc::new(RefCell::new(vec![(Value::Int(1), text("a"))])));
        assert_eq!(
            json_dumps(&value, None, true, false).unwrap(),
            r#"{"1": "a"}"#
        );
    }
}
