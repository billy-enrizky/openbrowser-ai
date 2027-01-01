//! Small deterministic JavaScript and DOM lane for the native scrape worker.
//!
//! The lane executes same-page scripts against a compact HTML DOM backed by
//! QuickJS. It is intentionally separate from Chromium: a page that needs a
//! real rendering engine, module scripts, unsupported selectors, HTTPS, or a
//! browser-only API falls back to the existing CDP browser path.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rquickjs::{qjs, Context, Ctx, Function, Runtime};
use serde_json::{json, Value};

use crate::scrape_worker::{fetch_url, parse_html, resolve_location};

const BOOTSTRAP: &str = include_str!("lightweight_dom.js");
const ENGINE_NAME: &str = "quickjs";
const MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const MAX_FRAGMENT_BYTES: usize = 4 * 1024 * 1024;

thread_local! {
    /// QuickJS bytecode for the lightweight DOM bootstrap, compiled once per
    /// worker thread. Every scrape still runs in a fresh context so pages stay
    /// isolated; only the parse and compile work is reused.
    static BOOTSTRAP_BYTECODE: RefCell<Option<Rc<Vec<u8>>>> = const { RefCell::new(None) };
}

fn exception_text(ctx: &Ctx<'_>) -> String {
    let caught = ctx.catch();
    match ctx.json_stringify(caught) {
        Ok(Some(text)) => text.to_string().unwrap_or_else(|_| "exception".to_string()),
        _ => "exception".to_string(),
    }
}

fn compile_bootstrap(ctx: &Ctx<'_>) -> Result<Vec<u8>, String> {
    unsafe {
        let raw = ctx.as_raw().as_ptr();
        let mut source = BOOTSTRAP.as_bytes().to_vec();
        source.push(0);
        let value = qjs::JS_Eval(
            raw,
            source.as_ptr().cast(),
            (source.len() - 1) as qjs::size_t,
            c"<lightweight_dom>".as_ptr(),
            (qjs::JS_EVAL_TYPE_GLOBAL | qjs::JS_EVAL_FLAG_COMPILE_ONLY) as i32,
        );
        if qjs::JS_VALUE_GET_TAG(value) == qjs::JS_TAG_EXCEPTION {
            let detail = exception_text(ctx);
            return Err(format!("quickjs bootstrap compile failed: {detail}"));
        }
        let mut size: qjs::size_t = 0;
        let buffer = qjs::JS_WriteObject(raw, &mut size, value, qjs::JS_WRITE_OBJ_BYTECODE as i32);
        qjs::JS_FreeValue(raw, value);
        if buffer.is_null() {
            let _ = ctx.catch();
            return Err("quickjs bootstrap bytecode write failed".to_string());
        }
        let bytes = std::slice::from_raw_parts(buffer, size as usize).to_vec();
        qjs::js_free(raw, buffer.cast());
        Ok(bytes)
    }
}

fn bootstrap_bytecode(ctx: &Ctx<'_>) -> Result<Rc<Vec<u8>>, String> {
    if let Some(bytes) = BOOTSTRAP_BYTECODE.with(|slot| slot.borrow().clone()) {
        return Ok(bytes);
    }
    let bytes = Rc::new(compile_bootstrap(ctx)?);
    BOOTSTRAP_BYTECODE.with(|slot| *slot.borrow_mut() = Some(Rc::clone(&bytes)));
    Ok(bytes)
}

fn run_bootstrap(ctx: &Ctx<'_>, bytecode: &[u8]) -> Result<(), String> {
    unsafe {
        let raw = ctx.as_raw().as_ptr();
        let value = qjs::JS_ReadObject(
            raw,
            bytecode.as_ptr(),
            bytecode.len() as qjs::size_t,
            qjs::JS_READ_OBJ_BYTECODE as i32,
        );
        if qjs::JS_VALUE_GET_TAG(value) == qjs::JS_TAG_EXCEPTION {
            let detail = exception_text(ctx);
            return Err(format!("quickjs bootstrap bytecode load failed: {detail}"));
        }
        let result = qjs::JS_EvalFunction(raw, value);
        if qjs::JS_VALUE_GET_TAG(result) == qjs::JS_TAG_EXCEPTION {
            let detail = exception_text(ctx);
            return Err(format!("quickjs bootstrap execution failed: {detail}"));
        }
        qjs::JS_FreeValue(raw, result);
        Ok(())
    }
}

fn json_error(error: impl Into<String>) -> String {
    json!({"__error": error.into()}).to_string()
}

fn tree_for_document(html: &str) -> String {
    let document = parse_html(html);
    document.tree_json_string(0)
}

fn tree_for_fragment(fragment: &str) -> String {
    if fragment.len() > MAX_FRAGMENT_BYTES {
        return json_error("HTML fragment exceeds 4 MiB");
    }
    let wrapped = format!("<!doctype html><html><body>{fragment}</body></html>");
    let document = parse_html(&wrapped);
    document.children_json_string(document.body)
}

fn fetch_payload(url: &str, base: &str, timeout_ms: u64) -> String {
    let resolved = resolve_location(base, url);
    match fetch_url(&resolved, timeout_ms) {
        Ok(fetched) => json!({
            "ok": true,
            "status": fetched.status,
            "url": fetched.final_url,
            "body": fetched.body,
            "headers": {},
        })
        .to_string(),
        Err(error) => json!({"ok": false, "error": error}).to_string(),
    }
}

/// Run a page through the compact JavaScript DOM and return a scrape result.
///
/// The caller should use the result only when it succeeds. Any script, DOM,
/// selector, network, or interpreter failure returns an error so the worker
/// can fall back to the product browser path without changing the result
/// contract.
pub(crate) fn scrape(
    url: &str,
    format: &str,
    selector: Option<&str>,
    wait_for: &str,
    timeout_ms: u64,
) -> Result<Value, String> {
    let fetched = fetch_url(url, timeout_ms)?;
    if fetched.status >= 400 {
        return Err(format!("HTTP {} for {url}", fetched.status));
    }
    let document = parse_html(&fetched.body);
    let title = document.title();
    let document_json = document.tree_json_string(0);

    let runtime = Runtime::new().map_err(|error| format!("quickjs runtime: {error}"))?;
    runtime.set_memory_limit(MAX_MEMORY_BYTES);
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.clamp(250, 5_000));
    runtime.set_interrupt_handler(Some(Box::new(move || Instant::now() >= deadline)));
    let context = Context::full(&runtime).map_err(|error| format!("quickjs context: {error}"))?;
    let host_timeout = timeout_ms.clamp(50, 5_000);
    let output = context.with(|ctx| -> Result<String, String> {
        let parse_document = Function::new(ctx.clone(), |html: String| -> String {
            tree_for_document(&html)
        })
        .map_err(|error| format!("quickjs parse_document host: {error}"))?;
        let parse_fragment = Function::new(ctx.clone(), |fragment: String| -> String {
            tree_for_fragment(&fragment)
        })
        .map_err(|error| format!("quickjs parse_fragment host: {error}"))?;
        let fetch = Function::new(ctx.clone(), move |url: String, base: String| -> String {
            fetch_payload(&url, &base, host_timeout)
        })
        .map_err(|error| format!("quickjs fetch host: {error}"))?;
        ctx.globals()
            .set("__ob_parse_document", parse_document)
            .map_err(|error| format!("quickjs set parse_document: {error}"))?;
        ctx.globals()
            .set("__ob_parse_fragment", parse_fragment)
            .map_err(|error| format!("quickjs set parse_fragment: {error}"))?;
        ctx.globals()
            .set("__ob_fetch", fetch)
            .map_err(|error| format!("quickjs set fetch: {error}"))?;
        let bytecode = bootstrap_bytecode(&ctx)?;
        run_bootstrap(&ctx, bytecode.as_slice())?;
        let run: Function = ctx
            .globals()
            .get("__ob_lightweight")
            .map_err(|error| format!("quickjs extract function: {error}"))?;
        match run.call::<_, String>((
            document_json,
            fetched.final_url.clone(),
            selector.unwrap_or("").to_string(),
            format.to_string(),
            wait_for.to_string(),
        )) {
            Ok(value) => Ok(value),
            Err(error) => {
                let caught = ctx.catch();
                let formatter: Function = ctx
                    .eval("(function(value){ if (!value) return String(value); if (value.stack) return String(value.name || 'Error') + ': ' + String(value.message || '') + '\\n' + String(value.stack); return String(value); })")
                    .map_err(|format_error| format!("quickjs error formatter: {format_error}"))?;
                let detail: String = formatter
                    .call((caught,))
                    .unwrap_or_else(|_| format!("{error:?}"));
                Err(format!("quickjs execute: {detail}"))
            }
        }
    })?;
    let mut parsed: Value = serde_json::from_str(&output)
        .map_err(|error| format!("quickjs output is not JSON: {error}"))?;
    if let Some(error) = parsed.get("__error").and_then(Value::as_str) {
        return Err(error.to_string());
    }
    let scripts_executed = parsed
        .get("scripts_executed")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let dom_nodes = parsed.get("dom_nodes").and_then(Value::as_u64).unwrap_or(0);
    let content = parsed
        .as_object_mut()
        .and_then(|object| object.remove("content"))
        .unwrap_or(Value::Null);
    if content.is_null() {
        return Err("quickjs returned no content".to_string());
    }
    Ok(json!({
        "url": fetched.final_url,
        "title": title,
        "format": format,
        "content_type": if format == "json" { "application/json" } else { "text" },
        "content": content,
        "stats": {
            "engine_used": ENGINE_NAME,
            "status_code": fetched.status,
            "html_chars": fetched.body_len,
            "requested_url": fetched.request_url,
            "scripts_executed": scripts_executed,
            "dom_nodes": dom_nodes,
        },
        "engine_used": ENGINE_NAME,
        "status_code": fetched.status,
    }))
}

#[derive(Default)]
pub(crate) struct InteractiveBus {
    pub(crate) cookies: Vec<(String, String)>,
    pub(crate) storage: HashMap<String, String>,
    pub(crate) broadcasts: Vec<(String, String)>,
}

/// In-process interactive session: one QuickJS runtime, one shared tab bus,
/// and any number of live page contexts on that runtime.
pub(crate) struct InteractiveSession {
    runtime: Runtime,
    bus: Arc<Mutex<InteractiveBus>>,
    timeout_ms: u64,
}

/// One open page inside an [`InteractiveSession`].
pub(crate) struct InteractivePage {
    ctx: Context,
    timeout_ms: u64,
}

fn epoch_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

fn format_js_error(ctx: &Ctx<'_>, error: rquickjs::Error) -> String {
    let caught = ctx.catch();
    let formatter: Option<Function> = ctx
        .eval("(function(value){ if (!value) return String(value); if (value.stack) return String(value.name || 'Error') + ': ' + String(value.message || '') + '\\n' + String(value.stack); return String(value); })")
        .ok();
    match formatter {
        Some(formatter) => formatter
            .call::<_, String>((caught,))
            .unwrap_or_else(|_| format!("{error:?}")),
        None => format!("{error:?}"),
    }
}

fn cookie_header_of(bus: &Arc<Mutex<InteractiveBus>>) -> String {
    match bus.lock() {
        Ok(guard) => guard
            .cookies
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join("; "),
        Err(_) => String::new(),
    }
}

fn store_set_cookies(bus: &Arc<Mutex<InteractiveBus>>, headers: &[(String, String)]) {
    let pairs = crate::interactive::parse_set_cookies(headers);
    if pairs.is_empty() {
        return;
    }
    if let Ok(mut guard) = bus.lock() {
        for (name, value) in pairs {
            if let Some(existing) = guard.cookies.iter_mut().find(|(key, _)| *key == name) {
                existing.1 = value;
            } else {
                guard.cookies.push((name, value));
            }
        }
    }
}

fn http_from_js(
    url: &str,
    base: &str,
    init_json: &str,
    bus: &Arc<Mutex<InteractiveBus>>,
    timeout_ms: u64,
) -> String {
    let init: Value = serde_json::from_str(init_json).unwrap_or(Value::Null);
    let method = init
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("GET")
        .to_ascii_uppercase();
    let body = init.get("body").and_then(Value::as_str).unwrap_or("");
    let mut headers: Vec<(String, String)> = Vec::new();
    if let Some(map) = init.get("headers").and_then(Value::as_object) {
        for (name, value) in map {
            if let Some(value) = value.as_str() {
                headers.push((name.clone(), value.to_string()));
            }
        }
    }
    let resolved = crate::scrape_worker::resolve_location(base, url);
    let cookie = cookie_header_of(bus);
    let payload = if method == "GET" || method == "HEAD" {
        crate::interactive::http_request(&method, &resolved, None, &headers, &cookie, timeout_ms)
    } else {
        crate::interactive::http_request(
            &method,
            &resolved,
            Some(body),
            &headers,
            &cookie,
            timeout_ms,
        )
    };
    match payload {
        Ok(response) => {
            store_set_cookies(bus, &response.headers);
            json!({
                "ok": true,
                "status": response.status,
                "url": response.final_url,
                "body": response.body,
                "headers": {},
            })
            .to_string()
        }
        Err(error) => json!({"ok": false, "error": error}).to_string(),
    }
}

impl InteractiveSession {
    pub(crate) fn new(timeout_ms: u64) -> Result<Self, String> {
        let runtime = Runtime::new().map_err(|error| format!("quickjs runtime: {error}"))?;
        runtime.set_memory_limit(MAX_MEMORY_BYTES);
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.clamp(1_000, 120_000));
        runtime.set_interrupt_handler(Some(Box::new(move || Instant::now() >= deadline)));
        Ok(Self {
            runtime,
            bus: Arc::new(Mutex::new(InteractiveBus::default())),
            timeout_ms,
        })
    }

    pub(crate) fn cookie_header(&self) -> String {
        cookie_header_of(&self.bus)
    }

    pub(crate) fn cookies(&self) -> Vec<(String, String)> {
        self.bus
            .lock()
            .map(|guard| guard.cookies.clone())
            .unwrap_or_default()
    }

    pub(crate) fn set_cookies(&self, cookies: Vec<(String, String)>) {
        if let Ok(mut guard) = self.bus.lock() {
            guard.cookies = cookies;
        }
    }

    pub(crate) fn get(&self, url: &str) -> Result<(String, String), String> {
        let cookie = self.cookie_header();
        let response =
            crate::interactive::http_request("GET", url, None, &[], &cookie, self.timeout_ms)?;
        store_set_cookies(&self.bus, &response.headers);
        Ok((response.final_url, response.body))
    }

    pub(crate) fn post(&self, url: &str, body: &str) -> Result<(String, String), String> {
        let cookie = self.cookie_header();
        let headers = vec![(
            "Content-Type".to_string(),
            "application/x-www-form-urlencoded".to_string(),
        )];
        let response = crate::interactive::http_request(
            "POST",
            url,
            Some(body),
            &headers,
            &cookie,
            self.timeout_ms,
        )?;
        store_set_cookies(&self.bus, &response.headers);
        Ok((response.final_url, response.body))
    }

    pub(crate) fn open_page(
        &self,
        final_url: &str,
        html: &str,
        opener: bool,
    ) -> Result<InteractivePage, String> {
        let document = parse_html(html);
        let document_json = document.tree_json_string(0);
        let context =
            Context::full(&self.runtime).map_err(|error| format!("quickjs context: {error}"))?;
        let bus = Arc::clone(&self.bus);
        let timeout_ms = self.timeout_ms;
        context.with(|ctx| -> Result<(), String> {
            let parse_document = Function::new(ctx.clone(), |html: String| -> String {
                tree_for_document(&html)
            })
            .map_err(|error| format!("quickjs parse_document host: {error}"))?;
            let parse_fragment = Function::new(ctx.clone(), |fragment: String| -> String {
                tree_for_fragment(&fragment)
            })
            .map_err(|error| format!("quickjs parse_fragment host: {error}"))?;
            let fetch = Function::new(ctx.clone(), move |url: String, base: String| -> String {
                fetch_payload(&url, &base, timeout_ms)
            })
            .map_err(|error| format!("quickjs fetch host: {error}"))?;
            let bus_fetch = Arc::clone(&bus);
            let fetch_ex = Function::new(
                ctx.clone(),
                move |url: String, base: String, init: String| -> String {
                    http_from_js(&url, &base, &init, &bus_fetch, timeout_ms)
                },
            )
            .map_err(|error| format!("quickjs fetch_ex host: {error}"))?;
            let bus_post = Arc::clone(&bus);
            let broadcast_post =
                Function::new(ctx.clone(), move |name: String, data: String| -> String {
                    if let Ok(mut guard) = bus_post.lock() {
                        guard.broadcasts.push((name, data));
                    }
                    "true".to_string()
                })
                .map_err(|error| format!("quickjs broadcast host: {error}"))?;
            let bus_poll = Arc::clone(&bus);
            let broadcast_poll = Function::new(ctx.clone(), move || -> String {
                let drained: Vec<(String, String)> = match bus_poll.lock() {
                    Ok(mut guard) => std::mem::take(&mut guard.broadcasts),
                    Err(_) => Vec::new(),
                };
                let items: Vec<Value> = drained
                    .iter()
                    .map(|(name, data)| json!([name, data]))
                    .collect();
                serde_json::to_string(&items).unwrap_or_else(|_| "[]".to_string())
            })
            .map_err(|error| format!("quickjs broadcast poll host: {error}"))?;
            let bus_get = Arc::clone(&bus);
            let ls_get = Function::new(ctx.clone(), move |key: String| -> String {
                let found = bus_get
                    .lock()
                    .ok()
                    .and_then(|guard| guard.storage.get(&key).cloned());
                match found {
                    Some(value) => json!({"found": true, "value": value}).to_string(),
                    None => json!({"found": false}).to_string(),
                }
            })
            .map_err(|error| format!("quickjs storage get host: {error}"))?;
            let bus_set = Arc::clone(&bus);
            let ls_set = Function::new(ctx.clone(), move |key: String, value: String| -> String {
                if let Ok(mut guard) = bus_set.lock() {
                    guard.storage.insert(key, value);
                }
                "true".to_string()
            })
            .map_err(|error| format!("quickjs storage set host: {error}"))?;
            ctx.globals()
                .set("__ob_parse_document", parse_document)
                .map_err(|error| format!("quickjs set parse_document: {error}"))?;
            ctx.globals()
                .set("__ob_parse_fragment", parse_fragment)
                .map_err(|error| format!("quickjs set parse_fragment: {error}"))?;
            ctx.globals()
                .set("__ob_fetch", fetch)
                .map_err(|error| format!("quickjs set fetch: {error}"))?;
            ctx.globals()
                .set("__ob_fetch_ex", fetch_ex)
                .map_err(|error| format!("quickjs set fetch_ex: {error}"))?;
            ctx.globals()
                .set("__ob_broadcast_post", broadcast_post)
                .map_err(|error| format!("quickjs set broadcast_post: {error}"))?;
            ctx.globals()
                .set("__ob_broadcast_poll", broadcast_poll)
                .map_err(|error| format!("quickjs set broadcast_poll: {error}"))?;
            ctx.globals()
                .set("__ob_ls_get", ls_get)
                .map_err(|error| format!("quickjs set ls_get: {error}"))?;
            ctx.globals()
                .set("__ob_ls_set", ls_set)
                .map_err(|error| format!("quickjs set ls_set: {error}"))?;
            let bytecode = bootstrap_bytecode(&ctx)?;
            run_bootstrap(&ctx, bytecode.as_slice())?;
            let open: Function = ctx
                .globals()
                .get("__ob_interactive_open")
                .map_err(|error| format!("quickjs interactive open: {error}"))?;
            open.call::<_, String>((document_json, final_url.to_string(), opener))
                .map_err(|error| {
                    format!("quickjs interactive open: {}", format_js_error(&ctx, error))
                })?;
            Ok(())
        })?;
        Ok(InteractivePage {
            ctx: context,
            timeout_ms: self.timeout_ms,
        })
    }
}

impl InteractivePage {
    pub(crate) fn step(&self, step: &Value) -> Result<Value, String> {
        if step.get("op").and_then(Value::as_str) == Some("wait_timers") {
            return self.wait_timers();
        }
        let raw: String = self.ctx.with(|ctx| -> Result<String, String> {
            let step_fn: Function = ctx
                .globals()
                .get("__ob_interactive_step")
                .map_err(|error| format!("quickjs interactive step: {error}"))?;
            step_fn
                .call::<_, String>((step.to_string(),))
                .map_err(|error| {
                    format!("quickjs interactive step: {}", format_js_error(&ctx, error))
                })
        })?;
        serde_json::from_str(&raw)
            .map_err(|error| format!("quickjs step output is not JSON: {error}"))
    }

    pub(crate) fn steps(&self, steps: &[Value]) -> Result<Vec<Value>, String> {
        let mut outcomes = Vec::with_capacity(steps.len());
        for step in steps {
            outcomes.push(self.step(step)?);
        }
        Ok(outcomes)
    }

    pub(crate) fn wait_timers(&self) -> Result<Value, String> {
        let deadline = Instant::now() + Duration::from_millis(self.timeout_ms.max(5_000));
        let mut total = 0u64;
        loop {
            let due: Option<f64> = self.ctx.with(|ctx| -> Result<Option<f64>, String> {
                let due_fn: Function = ctx
                    .globals()
                    .get("__ob_timer_next_due")
                    .map_err(|error| format!("quickjs timer next: {error}"))?;
                let raw: String = due_fn.call(()).map_err(|error| {
                    format!("quickjs timer next: {}", format_js_error(&ctx, error))
                })?;
                let value: Value = serde_json::from_str(&raw).map_err(|error| error.to_string())?;
                Ok(value.get("due").and_then(Value::as_f64))
            })?;
            let Some(due) = due else {
                break;
            };
            let now = epoch_ms();
            if due > now {
                let wait = (due - now).ceil().clamp(1.0, 5_000.0) as u64;
                std::thread::sleep(Duration::from_millis(wait));
            }
            let ran: u64 = self.ctx.with(|ctx| -> Result<u64, String> {
                let run_fn: Function = ctx
                    .globals()
                    .get("__ob_timer_run")
                    .map_err(|error| format!("quickjs timer run: {error}"))?;
                let raw: String = run_fn.call(()).map_err(|error| {
                    format!("quickjs timer run: {}", format_js_error(&ctx, error))
                })?;
                let value: Value = serde_json::from_str(&raw).map_err(|error| error.to_string())?;
                Ok(value.get("ran").and_then(Value::as_u64).unwrap_or(0))
            })?;
            total += ran;
            if ran == 0 {
                break;
            }
            if Instant::now() > deadline {
                return Err("timer pump exceeded budget".to_string());
            }
        }
        Ok(json!({"ok": true, "ran": total}))
    }

    pub(crate) fn pump_due(&self) -> Result<Value, String> {
        self.call_global("__ob_timer_run")
    }

    pub(crate) fn deliver(&self) -> Result<Value, String> {
        self.call_global("__ob_interactive_deliver")
    }

    pub(crate) fn pagehide(&self) -> Result<Value, String> {
        self.call_global("__ob_interactive_pagehide")
    }

    fn call_global(&self, name: &str) -> Result<Value, String> {
        let raw: String = self.ctx.with(|ctx| -> Result<String, String> {
            let function: Function = ctx
                .globals()
                .get(name)
                .map_err(|error| format!("quickjs {name}: {error}"))?;
            function
                .call(())
                .map_err(|error| format!("quickjs {name}: {}", format_js_error(&ctx, error)))
        })?;
        serde_json::from_str(&raw)
            .map_err(|error| format!("quickjs {name} output is not JSON: {error}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn fixture(routes: Vec<(&'static str, &'static str)>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
        let address = listener.local_addr().expect("fixture address");
        let count = routes.len();
        thread::spawn(move || {
            let routes: HashMap<String, String> = routes
                .into_iter()
                .map(|(path, body)| (path.to_string(), body.to_string()))
                .collect();
            for stream in listener.incoming().take(count) {
                let Ok(mut stream) = stream else { continue };
                let mut request = Vec::new();
                let mut chunk = [0u8; 1024];
                while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                    let Ok(read) = stream.read(&mut chunk) else {
                        break;
                    };
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&chunk[..read]);
                    if request.len() > 64 * 1024 {
                        break;
                    }
                }
                let text = String::from_utf8_lossy(&request);
                let path = text
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/");
                let (status, body) = match routes.get(path) {
                    Some(body) => ("200 OK", body.clone()),
                    None => ("404 Not Found", "not found".to_string()),
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        format!("http://{address}")
    }

    #[test]
    fn executes_fetch_and_inner_html() {
        let base = fixture(vec![
            (
                "/page",
                "<!doctype html><html><body><div id=\"items\"></div><script>fetch('/api').then(r => r.json()).then(items => { const root = document.getElementById('items'); root.innerHTML = items.map(i => `<div data-sku=\"${i.sku}\"></div>`).join(''); root.dataset.count = String(items.length); });</script></body></html>",
            ),
            (
                "/api",
                "[{\"sku\":\"SKU-000\"},{\"sku\":\"SKU-001\"}]",
            ),
        ]);
        let result = scrape(
            &format!("{base}/page"),
            "json",
            Some("#items [data-sku]"),
            "#items[data-count=\"2\"]",
            2_000,
        )
        .expect("lightweight scrape");
        assert_eq!(result["engine_used"], "quickjs");
        assert_eq!(result["content"][0]["attributes"]["data-sku"], "SKU-000");
        assert_eq!(result["content"][1]["attributes"]["data-sku"], "SKU-001");
    }

    #[test]
    fn extracts_block_text_for_rendered_headlines() {
        const PAGE: &str = "<!doctype html><html><body><h1>Asset</h1><div id=\"headlines\"></div><script>const root = document.getElementById('headlines'); root.innerHTML = Array.from({length: 3}, (_, i) => `<h2>Headline ${i + 1}</h2>`).join(''); root.dataset.count = '3';</script></body></html>";
        let base = fixture(vec![("/page", PAGE)]);
        let result = scrape(
            &format!("{base}/page"),
            "text",
            None,
            "#headlines[data-count=\"3\"]",
            2_000,
        )
        .expect("lightweight scrape");
        let content = result["content"].as_str().unwrap_or("");
        assert!(
            content.contains("Headline 1\nHeadline 2\nHeadline 3"),
            "{content:?}"
        );
        let leaf_base = fixture(vec![("/page", PAGE)]);
        let leaf = scrape(
            &format!("{leaf_base}/page"),
            "text",
            Some("h1"),
            "#headlines[data-count=\"3\"]",
            2_000,
        )
        .expect("leaf block scrape");
        assert_eq!(leaf["content"], "Asset\n");
    }

    #[test]
    fn dom_fast_path_keeps_tag_attrs_title_and_node_count() {
        const BODY: &str = "<!doctype html><html><head><title>T</title></head><body><div id=\"card\" class=\"one two\" data-x=\"1\">Alpha<span>Beta</span></div><script>document.getElementById('card').dataset.y = '2';</script></body></html>";
        let base = fixture(vec![("/page", BODY)]);
        let result = scrape(
            &format!("{base}/page"),
            "json",
            Some("#card"),
            "#card[data-y=\"2\"]",
            2_000,
        )
        .expect("fast path scrape");
        assert_eq!(result["title"], "T");
        assert_eq!(result["stats"]["dom_nodes"], 11);
        let card = &result["content"][0];
        assert_eq!(card["attributes"]["id"], "card");
        assert_eq!(card["attributes"]["class"], "one two");
        assert_eq!(card["attributes"]["data-x"], "1");
        assert_eq!(card["attributes"]["data-y"], "2");
        assert_eq!(card["text"], "AlphaBeta");
    }

    #[test]
    fn repeated_scrapes_reuse_bytecode_without_sharing_context() {
        const BODY: &str = "<!doctype html><html><body><div id=\"ready\"></div><script>globalThis.__leak = (typeof globalThis.__leak === 'undefined') ? 1 : globalThis.__leak + 1; document.getElementById('ready').textContent = 'count:' + globalThis.__leak;</script></body></html>";
        let base = fixture(vec![("/a", BODY), ("/b", BODY), ("/c", BODY), ("/d", BODY)]);
        for path in ["/a", "/b", "/c", "/d"] {
            let result = scrape(
                &format!("{base}{path}"),
                "text",
                Some("#ready"),
                "#ready",
                2_000,
            )
            .expect("lightweight scrape");
            let content = result["content"].as_str().unwrap_or("");
            assert_eq!(content.trim(), "count:1", "{content:?}");
        }
        assert!(BOOTSTRAP_BYTECODE.with(|slot| slot.borrow().is_some()));
    }

    #[test]
    fn bootstrap_bytecode_is_compiled_once_per_thread() {
        let runtime = Runtime::new().expect("runtime");
        let context = Context::full(&runtime).expect("context");
        let first = context
            .with(|ctx| bootstrap_bytecode(&ctx))
            .expect("first compile");
        let second = context
            .with(|ctx| bootstrap_bytecode(&ctx))
            .expect("cached read");
        assert!(!first.is_empty());
        assert_eq!(first, second);
    }

    #[test]
    fn selector_queries_preserve_compiled_semantics() {
        const BODY: &str = r#"<!doctype html><html><body>
<div id="outer">
  <div id="a" class="one two" data-x="1" data-y="yes">
    <div id="inner"><span id="leaf1" class="leaf" data-sku="A">Alpha</span></div>
  </div>
  <div id="b" class="two"><span id="leaf2" class="leaf" data-sku="B" data-x="1">Beta</span></div>
</div>
<span id="out"></span>
<script>
(function () {
  function ids(nodes) {
    return nodes.map(function (node) { return node.id || node.getAttribute('data-sku') || node.textContent; });
  }
  var root = document.getElementById('outer');
  var result = {
    descendant: ids(root.querySelectorAll('div .leaf')),
    multiClass: ids(root.querySelectorAll('div.one.two')),
    wildcard: ids(root.querySelectorAll('*.leaf')),
    caseInsensitiveTag: ids(root.querySelectorAll('DIV#a')),
    attributePresence: ids(root.querySelectorAll('div[DATA-Y]')),
    attributeValue: ids(root.querySelectorAll('div[data-x="1"]')),
    attributeUnquoted: ids(root.querySelectorAll('div[data-x=1]')),
    multiAttribute: ids(root.querySelectorAll('.two[data-x="1"][data-y]')),
    repeatedSameId: ids(root.querySelectorAll('#a#a')),
    repeatedDifferentId: ids(root.querySelectorAll('#a#b')),
    first: document.querySelector('#outer .leaf') ? document.querySelector('#outer .leaf').id : null,
    selfExcluded: ids(root.querySelectorAll('#outer')),
    empty: ids(root.querySelectorAll('')),
    nothingToMatch: (function () {
      try { return document.querySelectorAll('section > span').length; }
      catch (error) { return 'threw ' + error.message; }
    })(),
    unsupported: (function () {
      try { root.querySelectorAll('div > span'); return 'missed'; }
      catch (error) { return String(error.message); }
    })(),
    malformedAttribute: (function () {
      try { root.querySelectorAll('[data-x'); return 'missed'; }
      catch (error) { return String(error.message); }
    })(),
    matchesSame: document.getElementById('a').matches('#a#a'),
    matchesDifferent: document.getElementById('a').matches('#a#b'),
    matchesClass: document.getElementById('a').matches('.one.two')
  };
  var out = document.getElementById('out');
  out.textContent = JSON.stringify(result);
  out.setAttribute('data-done', '1');
})();
</script>
</body></html>"#;
        let base = fixture(vec![("/selectors", BODY)]);
        let result = scrape(
            &format!("{base}/selectors"),
            "json",
            Some("#out"),
            "#out[data-done=\"1\"]",
            2_000,
        )
        .expect("selector scrape");
        let text = result["content"][0]["text"]
            .as_str()
            .expect("selector JSON text");
        let parsed: Value = serde_json::from_str(text).expect("selector JSON");
        assert_eq!(parsed["descendant"], json!(["leaf1", "leaf2"]));
        assert_eq!(parsed["multiClass"], json!(["a"]));
        assert_eq!(parsed["wildcard"], json!(["leaf1", "leaf2"]));
        assert_eq!(parsed["caseInsensitiveTag"], json!(["a"]));
        assert_eq!(parsed["attributePresence"], json!(["a"]));
        assert_eq!(parsed["attributeValue"], json!(["a"]));
        assert_eq!(parsed["attributeUnquoted"], json!(["a"]));
        assert_eq!(parsed["multiAttribute"], json!(["a"]));
        assert_eq!(parsed["repeatedSameId"], json!(["a"]));
        assert_eq!(parsed["repeatedDifferentId"], json!([]));
        assert_eq!(parsed["first"], json!("leaf1"));
        assert_eq!(parsed["selfExcluded"], json!([]));
        assert_eq!(parsed["empty"], json!([]));
        assert_eq!(parsed["nothingToMatch"], json!(0));
        assert!(
            parsed["unsupported"]
                .as_str()
                .is_some_and(|value| value.contains("unsupported selector combinator")),
            "{}",
            parsed["unsupported"]
        );
        assert!(
            parsed["malformedAttribute"]
                .as_str()
                .is_some_and(|value| value.contains("invalid attribute selector")),
            "{}",
            parsed["malformedAttribute"]
        );
        assert_eq!(parsed["matchesSame"], json!(true));
        assert_eq!(parsed["matchesDifferent"], json!(false));
        assert_eq!(parsed["matchesClass"], json!(true));
    }

    #[test]
    fn compact_json_extraction_escapes_and_drops_proto_attributes() {
        const BODY: &str = r#"<!doctype html><html><head><title>Esc &amp; "Test"</title></head><body>
<div id="card" data-q="A &amp; &quot;B&quot; &lt;C&gt; \ é😀" data-n="line&#10;tab&#9;" data-empty="">A &amp; &lt;B&gt;</div>
<div id="proto" __proto__="drop" data-keep="1">Proto</div>
<script>document.getElementById('proto').setAttribute('data-done', '1');</script>
</body></html>"#;
        let base = fixture(vec![("/edge", BODY)]);
        let result = scrape(&format!("{base}/edge"), "json", Some("div"), "body", 2_000)
            .expect("edge scrape");
        assert_eq!(result["title"], "Esc & \"Test\"");
        let card = &result["content"][0];
        assert_eq!(card["attributes"]["data-q"], "A & \"B\" <C> \\ é😀");
        assert_eq!(card["attributes"]["data-n"], "line\ntab\t");
        assert_eq!(card["attributes"]["data-empty"], "");
        assert_eq!(card["text"], "A & <B>");
        assert_eq!(
            card["html"],
            "<div data-empty=\"\" data-n=\"line\ntab\t\" data-q=\"A &amp; &quot;B&quot; &lt;C&gt; \\ é😀\" id=\"card\">A &amp; &lt;B&gt;</div>"
        );
        let proto = &result["content"][1];
        assert!(proto["attributes"].get("__proto__").is_none());
        assert_eq!(proto["attributes"]["data-keep"], "1");
        assert_eq!(proto["attributes"]["data-done"], "1");
    }

    #[test]
    fn compact_json_extraction_falls_back_for_non_string_attributes() {
        const BODY: &str = r#"<!doctype html><html><body>
<div id="proto" __proto__="drop" data-keep="1">Proto</div>
<script>
const el = document.getElementById('proto');
el.attributes.num = 5;
el.setAttribute('data-done', '1');
</script>
</body></html>"#;
        let base = fixture(vec![("/fallback", BODY)]);
        let result = scrape(
            &format!("{base}/fallback"),
            "json",
            Some("#proto"),
            "#proto[data-done=\"1\"]",
            2_000,
        )
        .expect("fallback scrape");
        let proto = &result["content"][0];
        assert_eq!(proto["attributes"]["num"], 5);
        assert_eq!(proto["attributes"]["data-keep"], "1");
        assert!(proto["attributes"].get("__proto__").is_none());
        assert!(proto["html"]
            .as_str()
            .is_some_and(|html| html.contains("num=\"5\"")));
    }

    #[test]
    fn unsupported_script_falls_back() {
        let base = fixture(vec![(
            "/page",
            "<!doctype html><html><body><div id=\"ready\"></div><script>setInterval(function () {}, 1); document.getElementById('ready').dataset.count = '1';</script></body></html>",
        )]);
        let error = scrape(
            &format!("{base}/page"),
            "text",
            None,
            "#ready[data-count=\"1\"]",
            2_000,
        )
        .expect_err("setInterval must not be silent");
        assert!(error.contains("setInterval"), "{error}");
    }
}
