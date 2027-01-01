//! Lightweight interpreter runtime for recognized interaction programs.
//!
//! `interp.rs` runs recognized Python programs against a `HelperRuntime`.
//! This module maps the supported helper subset onto the in-process QuickJS
//! DOM session (`lightweight_js.rs`) so simple flows never start Chrome.
//! `plan` rejects every program outside the subset by reading the recognized
//! IR before anything executes, so a program that is accepted here either
//! completes on the lightweight engine or fails as a lightweight failure.

use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

use serde_json::{json, Value as JsonValue};

use crate::interp::{
    self, exception, ExecError, HelperCall, HelperRuntime, Interp, PyException, Value,
};
use crate::ir::NativeProgram;
use crate::lightweight_js::{InteractivePage, InteractiveSession};

pub const ENGINE_NAME: &str = "lightweight-interactive";

const SUPPORTED_HELPERS: &[&str] = &[
    "navigate",
    "fill_selector",
    "click_selector",
    "wait_for_selector",
    "evaluate",
    "send_keys",
    "get_tabs",
    "switch",
    "close",
    "click_selector_and_wait_for_new_tab",
    "wait_for_download",
    "export_storage_state",
    "page_title",
    "page_text",
    "wait",
];

const KNOWN_HELPERS: &[&str] = &[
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

struct Tab {
    id: String,
    url: String,
    page: InteractivePage,
}

struct DownloadWaiter {
    id: u64,
    result: Option<JsonValue>,
}

pub struct LightweightOutcome {
    pub output: Vec<String>,
}

/// Eligibility guard over the recognized IR.
pub struct LightweightPlan;

fn contains_navigate(ir: &JsonValue) -> bool {
    match ir {
        JsonValue::Object(map) => {
            if map.get("kind").and_then(JsonValue::as_str) == Some("call") {
                if let Some(func) = map.get("func").and_then(JsonValue::as_object) {
                    if func.get("kind").and_then(JsonValue::as_str) == Some("name")
                        && func.get("id").and_then(JsonValue::as_str) == Some("navigate")
                    {
                        return true;
                    }
                }
            }
            map.values().any(contains_navigate)
        }
        JsonValue::Array(items) => items.iter().any(contains_navigate),
        _ => false,
    }
}

fn ir_is_supported(ir: &JsonValue) -> bool {
    match ir {
        JsonValue::Object(map) => {
            if map.get("kind").and_then(JsonValue::as_str) == Some("call") {
                if let Some(func) = map.get("func").and_then(JsonValue::as_object) {
                    match func.get("kind").and_then(JsonValue::as_str) {
                        Some("name") => {
                            let name = func.get("id").and_then(JsonValue::as_str).unwrap_or("");
                            if KNOWN_HELPERS.contains(&name) && !SUPPORTED_HELPERS.contains(&name) {
                                return false;
                            }
                        }
                        Some("attribute") => {
                            let attr = func.get("attr").and_then(JsonValue::as_str).unwrap_or("");
                            if let Some(receiver) = func.get("value").and_then(JsonValue::as_object)
                            {
                                let kind = receiver
                                    .get("kind")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("");
                                let id =
                                    receiver.get("id").and_then(JsonValue::as_str).unwrap_or("");
                                if kind == "name"
                                    && id == "browser"
                                    && attr != "export_storage_state"
                                {
                                    return false;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            map.values().all(ir_is_supported)
        }
        JsonValue::Array(items) => items.iter().all(ir_is_supported),
        _ => true,
    }
}

pub fn plan(ir: &JsonValue) -> Option<LightweightPlan> {
    if !ir_is_supported(ir) {
        return None;
    }
    let body = ir.get("body")?.as_array()?;
    if body.is_empty() || !contains_navigate(ir) {
        return None;
    }
    Some(LightweightPlan)
}

fn runtime_error(message: impl Into<String>) -> PyException {
    exception("RuntimeError", message)
}

fn arg_str(args: &[Value], index: usize) -> Result<String, PyException> {
    match args.get(index) {
        Some(Value::Str(text)) => Ok(text.to_string()),
        _ => Err(exception(
            "TypeError",
            format!("argument {index} must be a string"),
        )),
    }
}

fn arg_float(args: &[Value], index: usize) -> Option<f64> {
    match args.get(index) {
        Some(Value::Float(value)) => Some(*value),
        Some(Value::Int(value)) => Some(*value as f64),
        _ => None,
    }
}

fn kwarg_str(kwargs: &[(String, Value)], name: &str) -> Option<String> {
    kwargs
        .iter()
        .find(|(key, _)| key == name)
        .and_then(|(_, value)| match value {
            Value::Str(text) => Some(text.to_string()),
            _ => None,
        })
}

fn kwarg_seconds_ms(kwargs: &[(String, Value)], name: &str, default_ms: u64) -> u64 {
    match kwargs
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
    {
        Some(Value::Float(seconds)) if seconds.is_finite() && *seconds >= 0.0 => {
            (*seconds * 1000.0).round() as u64
        }
        Some(Value::Int(seconds)) if *seconds >= 0 => (*seconds as u64) * 1000,
        _ => default_ms,
    }
}

fn load_config_paths() -> (Option<PathBuf>, Option<String>) {
    let Some(config_dir) = std::env::var_os("OPENBROWSER_CONFIG_DIR") else {
        return (None, None);
    };
    let path = PathBuf::from(config_dir).join("config.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return (None, None);
    };
    let Ok(value) = serde_json::from_str::<JsonValue>(&text) else {
        return (None, None);
    };
    let Some(profiles) = value.get("browser_profile").and_then(JsonValue::as_object) else {
        return (None, None);
    };
    let chosen = profiles
        .values()
        .find(|profile| profile.get("default").and_then(JsonValue::as_bool) == Some(true))
        .or_else(|| profiles.values().next());
    let Some(profile) = chosen else {
        return (None, None);
    };
    let downloads = profile
        .get("downloads_path")
        .and_then(JsonValue::as_str)
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from);
    let storage = profile
        .get("storage_state")
        .and_then(JsonValue::as_str)
        .filter(|state| !state.is_empty())
        .map(str::to_string);
    (downloads, storage)
}

fn load_storage_cookies(session: &InteractiveSession, path: &str) -> Result<(), String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(_) => return Ok(()),
    };
    let value: JsonValue = serde_json::from_str(&text).unwrap_or(JsonValue::Null);
    let mut cookies = Vec::new();
    if let Some(items) = value.get("cookies").and_then(JsonValue::as_array) {
        for item in items {
            let name = item.get("name").and_then(JsonValue::as_str).unwrap_or("");
            let cookie_value = item.get("value").and_then(JsonValue::as_str).unwrap_or("");
            if !name.is_empty() {
                cookies.push((name.to_string(), cookie_value.to_string()));
            }
        }
    }
    session.set_cookies(cookies);
    Ok(())
}

fn js_string_literal(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| format!("{text:?}"))
}

pub struct LightweightRuntime {
    session: InteractiveSession,
    tabs: Vec<Tab>,
    active: usize,
    next_tab: u64,
    waiters: Vec<DownloadWaiter>,
    next_waiter: u64,
    downloads_dir: Option<PathBuf>,
}

impl LightweightRuntime {
    pub fn new() -> Result<Self, String> {
        let session = InteractiveSession::new(30_000)?;
        let (downloads_dir, storage_state_path) = load_config_paths();
        if let Some(path) = &storage_state_path {
            load_storage_cookies(&session, path)?;
        }
        Ok(Self {
            session,
            tabs: Vec::new(),
            active: 0,
            next_tab: 0,
            waiters: Vec::new(),
            next_waiter: 0,
            downloads_dir,
        })
    }

    fn active_index(&self) -> Result<usize, PyException> {
        if self.tabs.is_empty() {
            Err(runtime_error("no page is open in the lightweight session"))
        } else {
            Ok(self.active.min(self.tabs.len() - 1))
        }
    }

    fn page(&self) -> Result<&InteractivePage, PyException> {
        Ok(&self.tabs[self.active_index()?].page)
    }

    fn pump(&mut self) {
        for tab in self.tabs.iter_mut() {
            let _ = tab.page.deliver();
            let _ = tab.page.pump_due();
        }
    }

    fn find_tab(&self, tab_id: &str) -> Option<usize> {
        self.tabs
            .iter()
            .position(|tab| tab.id == tab_id)
            .or_else(|| self.tabs.iter().position(|tab| tab.id.ends_with(tab_id)))
    }

    fn navigate(&mut self, url: &str) -> Result<Value, PyException> {
        let (final_url, html) = self.session.get(url).map_err(runtime_error)?;
        let page = self
            .session
            .open_page(&final_url, &html, false)
            .map_err(runtime_error)?;
        if self.tabs.is_empty() {
            self.next_tab += 1;
            let id = format!("light-tab-{:04}", self.next_tab);
            self.tabs.push(Tab {
                id,
                url: final_url,
                page,
            });
            self.active = 0;
        } else {
            let index = self.active_index()?;
            self.tabs[index].url = final_url;
            self.tabs[index].page = page;
        }
        Ok(Value::None)
    }

    fn fill(&mut self, selector: &str, text: &str) -> Result<Value, PyException> {
        self.page()?
            .step(&json!({"op": "fill", "selector": selector, "text": text}))
            .map_err(runtime_error)?;
        Ok(Value::None)
    }

    fn click(&mut self, selector: &str) -> Result<Value, PyException> {
        let index = self.active_index()?;
        let outcome = self.tabs[index]
            .page
            .step(&json!({"op": "click", "selector": selector}))
            .map_err(runtime_error)?;
        if let Some(downloads) = outcome.get("downloads").and_then(JsonValue::as_array) {
            if !downloads.is_empty() {
                let page_url = self.tabs[index].url.clone();
                self.complete_downloads(&page_url, downloads)?;
            }
        }
        if outcome.get("action").and_then(JsonValue::as_str) == Some("submit") {
            self.follow_submit(index, &outcome)?;
        }
        Ok(Value::None)
    }

    fn follow_submit(&mut self, index: usize, outcome: &JsonValue) -> Result<(), PyException> {
        let current_url = self.tabs[index].url.clone();
        let method = outcome
            .get("method")
            .and_then(JsonValue::as_str)
            .unwrap_or("get");
        let action = outcome
            .get("url")
            .and_then(JsonValue::as_str)
            .unwrap_or(&current_url);
        let target = crate::scrape_worker::resolve_location(&current_url, action);
        let pairs =
            crate::interactive::pairs_from(outcome.get("pairs").unwrap_or(&JsonValue::Null));
        let (final_url, html) = if method == "post" {
            let body = crate::interactive::urlencode(&pairs);
            self.session.post(&target, &body).map_err(runtime_error)?
        } else {
            let mut url = target;
            if !pairs.is_empty() {
                let query = crate::interactive::urlencode(&pairs);
                url.push(if url.contains('?') { '&' } else { '?' });
                url.push_str(&query);
            }
            self.session.get(&url).map_err(runtime_error)?
        };
        let page = self
            .session
            .open_page(&final_url, &html, false)
            .map_err(runtime_error)?;
        self.tabs[index].url = final_url;
        self.tabs[index].page = page;
        Ok(())
    }

    fn complete_downloads(
        &mut self,
        page_url: &str,
        downloads: &[JsonValue],
    ) -> Result<(), PyException> {
        let mut outcomes = Vec::new();
        for item in downloads {
            let href = item.get("href").and_then(JsonValue::as_str).unwrap_or("");
            let target = crate::scrape_worker::resolve_location(page_url, href);
            let cookie = self.session.cookie_header();
            let response =
                crate::interactive::http_request("GET", &target, None, &[], &cookie, 30_000)
                    .map_err(runtime_error)?;
            let filename = item
                .get("download")
                .and_then(JsonValue::as_str)
                .filter(|name| !name.is_empty())
                .map(str::to_string)
                .or_else(|| target.rsplit('/').next().map(str::to_string))
                .unwrap_or_else(|| "download.bin".to_string());
            let dir = self
                .downloads_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("."));
            let path = dir.join(&filename);
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(&path, response.body.as_bytes())
                .map_err(|error| runtime_error(format!("write download {path:?}: {error}")))?;
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&response.body, &mut hasher);
            let reference = format!("light-{:016x}", std::hash::Hasher::finish(&hasher));
            outcomes.push(json!({
                "auto_download": false,
                "detail": JsonValue::Null,
                "download_ref": reference,
                "error": JsonValue::Null,
                "file_name": filename,
                "file_size": response.body.len(),
                "from_cache": false,
                "path": path.to_string_lossy(),
                "phase": "completed",
                "rejected": false,
                "source": ENGINE_NAME,
                "terminal": true,
                "url": target,
            }));
        }
        for outcome in outcomes {
            if let Some(waiter) = self.waiters.iter_mut().find(|item| item.result.is_none()) {
                waiter.result = Some(outcome);
            }
        }
        Ok(())
    }

    fn wait_for_selector(&mut self, selector: &str, timeout_ms: u64) -> Result<Value, PyException> {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
        let expr = format!("!!document.querySelector({})", js_string_literal(selector));
        loop {
            self.pump();
            let found = self
                .page()?
                .step(&json!({"op": "eval", "expr": expr}))
                .map_err(runtime_error)?;
            if found.get("value").and_then(JsonValue::as_bool) == Some(true) {
                return Ok(Value::None);
            }
            if Instant::now() >= deadline {
                return Err(exception(
                    "TimeoutError",
                    format!("timeout waiting for selector: {selector}"),
                ));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn evaluate(&mut self, expr: &str) -> Result<Value, PyException> {
        self.pump();
        let outcome = self
            .page()?
            .step(&json!({"op": "eval", "expr": expr}))
            .map_err(runtime_error)?;
        Ok(interp::serde_to_py(
            outcome.get("value").unwrap_or(&JsonValue::Null),
        ))
    }

    fn send_keys(&mut self, keys: &str) -> Result<Value, PyException> {
        if keys == "Escape" {
            self.pump();
            self.page()?
                .step(&json!({"op": "key", "key": "Escape"}))
                .map_err(runtime_error)?;
            return Ok(Value::None);
        }
        Err(runtime_error(format!(
            "lightweight engine does not support send_keys({keys:?})"
        )))
    }

    fn get_tabs(&mut self) -> Result<Value, PyException> {
        self.pump();
        let mut items = Vec::new();
        for (index, tab) in self.tabs.iter().enumerate() {
            let title = tab
                .page
                .step(&json!({"op": "eval", "expr": "document.title"}))
                .ok()
                .and_then(|value| {
                    value
                        .get("value")
                        .and_then(JsonValue::as_str)
                        .map(str::to_string)
                })
                .unwrap_or_default();
            items.push(json!({
                "target_id": tab.id,
                "url": tab.url,
                "title": title,
                "parent_target_id": JsonValue::Null,
                "active": index == self.active,
            }));
        }
        Ok(interp::serde_to_py(&JsonValue::Array(items)))
    }

    fn switch(&mut self, tab_id: &str) -> Result<Value, PyException> {
        let index = self
            .find_tab(tab_id)
            .ok_or_else(|| runtime_error(format!("tab not found: {tab_id}")))?;
        self.active = index;
        self.pump();
        let suffix: String = self.tabs[index]
            .id
            .chars()
            .rev()
            .take(4)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        Ok(Value::Str(Rc::from(
            format!("Switched to tab #{suffix}").as_str(),
        )))
    }

    fn close(&mut self, tab_id: &str) -> Result<Value, PyException> {
        let index = self
            .find_tab(tab_id)
            .ok_or_else(|| runtime_error(format!("tab not found: {tab_id}")))?;
        let _ = self.tabs[index].page.pagehide();
        self.tabs.remove(index);
        if self.tabs.is_empty() {
            self.active = 0;
        } else if index < self.active {
            self.active -= 1;
        } else if self.active >= self.tabs.len() {
            self.active = self.tabs.len() - 1;
        }
        Ok(Value::None)
    }

    fn click_new_tab(&mut self, selector: &str, timeout_ms: u64) -> Result<Value, PyException> {
        let index = self.active_index()?;
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
        let outcome = loop {
            let outcome = self.tabs[index]
                .page
                .step(&json!({"op": "click", "selector": selector}))
                .map_err(runtime_error)?;
            let opened = outcome
                .get("opened")
                .and_then(JsonValue::as_array)
                .cloned()
                .unwrap_or_default();
            if !opened.is_empty() {
                break outcome;
            }
            if Instant::now() >= deadline {
                return Err(runtime_error(format!(
                    "selector {selector} did not open a new tab"
                )));
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        let href = outcome
            .get("opened")
            .and_then(JsonValue::as_array)
            .and_then(|items| items.first())
            .and_then(|item| item.get("href"))
            .and_then(JsonValue::as_str)
            .ok_or_else(|| runtime_error("opened tab has no href"))?;
        let base_url = self.tabs[index].url.clone();
        let target = crate::scrape_worker::resolve_location(&base_url, href);
        let (final_url, html) = self.session.get(&target).map_err(runtime_error)?;
        let page = self
            .session
            .open_page(&final_url, &html, true)
            .map_err(runtime_error)?;
        self.next_tab += 1;
        let id = format!("light-tab-{:04}", self.next_tab);
        self.tabs.push(Tab {
            id: id.clone(),
            url: final_url,
            page,
        });
        self.active = self.tabs.len() - 1;
        self.pump();
        Ok(Value::Str(Rc::from(id.as_str())))
    }

    fn spawn_download_waiter(&mut self) -> u64 {
        self.next_waiter += 1;
        let id = self.next_waiter;
        self.waiters.push(DownloadWaiter { id, result: None });
        id
    }

    fn join_download(&mut self, id: u64) -> Result<Value, PyException> {
        let waiter = self
            .waiters
            .iter_mut()
            .find(|item| item.id == id)
            .ok_or_else(|| runtime_error(format!("unknown download waiter: {id}")))?;
        match waiter.result.take() {
            Some(outcome) => Ok(interp::serde_to_py(&outcome)),
            None => Err(exception(
                "TimeoutError",
                "wait_for_download observed no download before the task ended",
            )),
        }
    }

    fn export_storage_state(&mut self, path: &str) -> Result<Value, PyException> {
        let cookies: Vec<JsonValue> = self
            .session
            .cookies()
            .into_iter()
            .map(|(name, value)| {
                json!({
                    "name": name,
                    "value": value,
                    "domain": "127.0.0.1",
                    "path": "/",
                    "httpOnly": true,
                    "secure": false,
                    "sameSite": "Lax"
                })
            })
            .collect();
        let state = json!({"cookies": cookies, "origins": []});
        let text =
            serde_json::to_string(&state).map_err(|error| runtime_error(error.to_string()))?;
        std::fs::write(path, text)
            .map_err(|error| runtime_error(format!("write storage state {path}: {error}")))?;
        Ok(Value::None)
    }
}

impl HelperRuntime for LightweightRuntime {
    fn call(&mut self, call: HelperCall) -> Result<Value, PyException> {
        match call.name.as_str() {
            "navigate" => {
                let url = kwarg_str(&call.kwargs, "url")
                    .or_else(|| arg_str(&call.args, 0).ok())
                    .ok_or_else(|| exception("TypeError", "navigate requires a url string"))?;
                self.navigate(&url)
            }
            "fill_selector" => {
                let selector = arg_str(&call.args, 0)?;
                let text = arg_str(&call.args, 1)?;
                self.fill(&selector, &text)
            }
            "click_selector" => {
                let selector = arg_str(&call.args, 0)?;
                self.click(&selector)
            }
            "wait_for_selector" => {
                let selector = arg_str(&call.args, 0)?;
                let timeout_ms = kwarg_seconds_ms(&call.kwargs, "timeout", 10_000);
                self.wait_for_selector(&selector, timeout_ms)
            }
            "evaluate" => {
                let expr = arg_str(&call.args, 0)?;
                self.evaluate(&expr)
            }
            "send_keys" => {
                let keys = kwarg_str(&call.kwargs, "keys")
                    .or_else(|| arg_str(&call.args, 0).ok())
                    .unwrap_or_default();
                self.send_keys(&keys)
            }
            "get_tabs" => self.get_tabs(),
            "switch" => {
                let tab_id = kwarg_str(&call.kwargs, "tab_id")
                    .or_else(|| arg_str(&call.args, 0).ok())
                    .ok_or_else(|| exception("TypeError", "switch requires a tab_id string"))?;
                self.switch(&tab_id)
            }
            "close" => {
                let tab_id = kwarg_str(&call.kwargs, "tab_id")
                    .or_else(|| arg_str(&call.args, 0).ok())
                    .ok_or_else(|| exception("TypeError", "close requires a tab_id string"))?;
                self.close(&tab_id)
            }
            "click_selector_and_wait_for_new_tab" => {
                let selector = kwarg_str(&call.kwargs, "selector")
                    .or_else(|| arg_str(&call.args, 0).ok())
                    .ok_or_else(|| {
                        exception(
                            "TypeError",
                            "click_selector_and_wait_for_new_tab requires a selector",
                        )
                    })?;
                let timeout_ms = kwarg_seconds_ms(&call.kwargs, "timeout", 5_000);
                self.click_new_tab(&selector, timeout_ms)
            }
            "wait_for_download" => {
                let id = self.spawn_download_waiter();
                self.join_download(id)
            }
            "export_storage_state" => {
                let path = arg_str(&call.args, 0)?;
                self.export_storage_state(&path)
            }
            "page_title" => self.evaluate("document.title"),
            "page_text" => self.evaluate("document.body ? document.body.innerText : ''"),
            "wait" => {
                let seconds = arg_float(&call.args, 0).unwrap_or(3.0);
                std::thread::sleep(Duration::from_secs_f64(seconds.max(0.0)));
                Ok(Value::None)
            }
            "asyncio.sleep" => {
                let seconds = arg_float(&call.args, 0).unwrap_or(0.0);
                if seconds > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(seconds));
                }
                self.pump();
                Ok(Value::None)
            }
            other => Err(runtime_error(format!(
                "helper not implemented in the lightweight engine: {other}"
            ))),
        }
    }

    fn spawn(&mut self, call: HelperCall) -> Result<u64, PyException> {
        if call.name == "wait_for_download" {
            return Ok(self.spawn_download_waiter());
        }
        // Anything else spawned in the background runs synchronously here and
        // its result is cached for join().
        let result = self.call(call);
        self.next_waiter += 1;
        let id = self.next_waiter;
        match result {
            Ok(value) => {
                let json_value = interp::value_to_json(&value).unwrap_or(JsonValue::Null);
                self.waiters.push(DownloadWaiter {
                    id,
                    result: Some(json_value),
                });
                Ok(id)
            }
            Err(error) => Err(error),
        }
    }

    fn join(&mut self, id: u64) -> Result<Value, PyException> {
        if let Some(waiter) = self.waiters.iter_mut().find(|item| item.id == id) {
            if let Some(outcome) = waiter.result.take() {
                return Ok(interp::serde_to_py(&outcome));
            }
            return Err(exception(
                "TimeoutError",
                "background helper produced no result",
            ));
        }
        Err(runtime_error(format!("unknown helper task: {id}")))
    }
}

pub const RECEIPT_SCHEMA_V4: &str = "openbrowser-native-runtime-receipt-v4";

pub fn receipt_value(
    program_sha256: &str,
    program_template_sha256: &str,
    spec_sha256: Option<&str>,
    context_id: Option<&str>,
) -> JsonValue {
    let mut receipt = json!({
        "schema": RECEIPT_SCHEMA_V4,
        "engine": ENGINE_NAME,
        "recognizer_version": crate::ir::RECOGNIZER_VERSION,
        "program_sha256": program_sha256,
        "program_template_sha256": program_template_sha256,
        "binary_sha256": crate::actions::binary_sha256(),
        "spec_sha256": spec_sha256,
        "native_executed": true,
        "fallback_reason": null,
        "surface": if context_id.is_some() { "mcp" } else { "cli" },
    });
    if let Some(context_id) = context_id {
        receipt["context_id"] = json!(context_id);
    }
    receipt
}

pub fn attach_receipt(
    value: JsonValue,
    program_sha256: &str,
    program_template_sha256: &str,
    spec_sha256: Option<&str>,
    context_id: Option<&str>,
) -> JsonValue {
    let receipt = receipt_value(
        program_sha256,
        program_template_sha256,
        spec_sha256,
        context_id,
    );
    let mut value = value;
    if let Some(map) = value.as_object_mut() {
        map.insert("_native_runtime".to_string(), receipt);
    }
    value
}

pub fn run_planned(
    source: &str,
    program: &NativeProgram,
) -> Option<Result<LightweightOutcome, String>> {
    plan(&program.ir)?;
    let runtime = match LightweightRuntime::new() {
        Ok(runtime) => runtime,
        Err(error) => return Some(Err(error)),
    };
    let mut interp = Interp::new()
        .with_reachable(program.reachable.clone())
        .with_helpers(Box::new(runtime));
    match interp.run_module(source, "<program>") {
        Ok(_) => Some(Ok(LightweightOutcome {
            output: interp.output().to_vec(),
        })),
        Err(ExecError::Py(error)) => Some(Err(format!("{}: {}", error.class, error.message))),
        Err(ExecError::Unsupported(reason)) => Some(Err(format!("unsupported: {reason}"))),
    }
}
