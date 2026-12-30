//! Native scrape worker used by the external resource lane.
//!
//! The worker owns the same launch specification and browser that the native
//! CLI uses. Static HTTP requests stay in this process. JavaScript requests
//! launch one warm Chromium headless shell and drive it over the existing CDP
//! pipe engine. The protocol is one JSON object per line on stdin/stdout.

use std::collections::HashMap;
use std::io::{self, BufRead, Read, Write as IoWrite};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::actions::{Browser, LaunchSpec};
use crate::canonical::canonical_sha256;

#[derive(Debug, Deserialize)]
struct InitRequest {
    #[serde(default)]
    mode: String,
    #[serde(default)]
    engine: String,
    chrome_path: Option<String>,
    #[serde(default)]
    argv: Vec<String>,
    profile_dir: String,
    downloads_dir: String,
    config_dir: String,
    cwd: String,
    #[serde(default)]
    engine_pin: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct ScrapeParams {
    url: Option<String>,
    #[serde(default = "default_format")]
    format: String,
    selector: Option<String>,
    wait_for: Option<String>,
    #[serde(default)]
    wait_until: Option<String>,
    timeout_ms: Option<u64>,
    #[serde(default)]
    extract_links: bool,
    #[serde(default)]
    only_main_content: bool,
    #[serde(default)]
    include_tags: Option<Vec<String>>,
    #[serde(default)]
    exclude_tags: Option<Vec<String>>,
    max_chars: Option<usize>,
    engine: Option<String>,
}

fn default_format() -> String {
    "markdown".to_string()
}

struct WorkerState {
    #[allow(dead_code)]
    mode: String,
    engine: String,
    chrome_path: Option<String>,
    argv: Vec<String>,
    profile_dir: String,
    downloads_dir: String,
    config_dir: String,
    cwd: String,
    engine_pin: HashMap<String, String>,
    browser: Option<Browser>,
}

impl WorkerState {
    async fn close_browser(&mut self) {
        if let Some(mut browser) = self.browser.take() {
            browser.close().await;
        }
    }

    async fn ensure_browser(&mut self) -> Result<(), String> {
        if self.browser.is_some() {
            return Ok(());
        }
        let executable = self
            .chrome_path
            .clone()
            .ok_or_else(|| "no chrome_path supplied for browser scrape".to_string())?;
        if !PathBuf::from(&executable).is_file() {
            return Err(format!("chrome executable does not exist: {executable}"));
        }
        let mut pin = self.engine_pin.clone();
        pin.entry("CHROME_BIN".to_string())
            .or_insert(executable.clone());
        let marker_id = unique_marker_id();
        let mut spec_value = json!({
            "schema": "openbrowser-native-spec-v1",
            "chrome_executable": executable,
            "argv": self.argv,
            "profile_dir": self.profile_dir,
            "downloads_dir": self.downloads_dir,
            "config_dir": self.config_dir,
            "cwd": self.cwd,
            "engine_pin": pin,
            "ownership_marker": format!("--openbrowser-instance-id={marker_id}"),
            "blank_page": true,
        });
        let digest = canonical_sha256(&spec_value);
        spec_value["spec_sha256"] = Value::String(digest);
        let spec: LaunchSpec = serde_json::from_value(spec_value)
            .map_err(|error| format!("parse scrape spec: {error}"))?;
        spec.validate()?;
        let browser = Browser::launch(&spec)
            .await
            .map_err(|error| format!("launch browser: {error}"))?;
        self.browser = Some(browser);
        Ok(())
    }
}

fn unique_marker_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    format!("{}-{}", std::process::id(), nanos)
}

fn write_response(value: Value) {
    let mut line = match serde_json::to_string(&value) {
        Ok(line) => line,
        Err(_) => "{\"ok\":false,\"error\":\"response serialization failed\"}".to_string(),
    };
    line.push('\n');
    let stdout = io::stdout();
    let mut lock = stdout.lock();
    let _ = lock.write_all(line.as_bytes());
    let _ = lock.flush();
}

fn error_response(error: impl Into<String>) {
    write_response(json!({"ok": false, "error": error.into()}));
}

pub fn run() -> i32 {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            error_response(format!("runtime: {error}"));
            return 2;
        }
    };
    runtime.block_on(run_async())
}

async fn run_async() -> i32 {
    let stdin = io::stdin();
    let mut state: Option<WorkerState> = None;
    let mut stopping = false;
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(error) => {
                error_response(format!("invalid request json: {error}"));
                continue;
            }
        };
        let op = request.get("op").and_then(Value::as_str).unwrap_or("");
        match op {
            "init" => match serde_json::from_value::<InitRequest>(request) {
                Ok(init) => {
                    state = Some(WorkerState {
                        mode: init.mode,
                        engine: init.engine,
                        chrome_path: init.chrome_path,
                        argv: init.argv,
                        profile_dir: init.profile_dir,
                        downloads_dir: init.downloads_dir,
                        config_dir: init.config_dir,
                        cwd: init.cwd,
                        engine_pin: init.engine_pin,
                        browser: None,
                    });
                    write_response(
                        json!({"ok": true, "backend": "native", "protocol": "ob-scrape-worker-v1"}),
                    );
                }
                Err(error) => error_response(format!("init: {error}")),
            },
            "prepare" => {
                let Some(current) = state.as_mut() else {
                    error_response("worker is not initialized");
                    continue;
                };
                let needs_browser = request
                    .get("needs_browser")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if needs_browser {
                    match current.ensure_browser().await {
                        Ok(()) => write_response(json!({"ok": true})),
                        Err(error) => error_response(error),
                    }
                } else {
                    current.close_browser().await;
                    write_response(json!({"ok": true}));
                }
            }
            "scrape" => {
                let Some(current) = state.as_mut() else {
                    error_response("worker is not initialized");
                    continue;
                };
                let params: ScrapeParams = match serde_json::from_value(
                    request.get("params").cloned().unwrap_or(Value::Null),
                ) {
                    Ok(params) => params,
                    Err(error) => {
                        error_response(format!("params: {error}"));
                        continue;
                    }
                };
                match scrape(current, params).await {
                    Ok(result) => write_response(json!({"ok": true, "result": result})),
                    Err(error) => error_response(error),
                }
            }
            "stop" => {
                if let Some(current) = state.as_mut() {
                    current.close_browser().await;
                }
                write_response(json!({"ok": true}));
                stopping = true;
            }
            other => error_response(format!("unknown op: {other:?}")),
        }
        if stopping {
            break;
        }
    }
    if let Some(current) = state.as_mut() {
        current.close_browser().await;
    }
    0
}

async fn scrape(state: &mut WorkerState, params: ScrapeParams) -> Result<Value, String> {
    let engine = params
        .engine
        .clone()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| state.engine.clone());
    if engine.is_empty() {
        // The benchmark arms rely on the product default.
    }
    let engine = if engine.is_empty() {
        "auto".to_string()
    } else {
        engine
    };
    let url = params
        .url
        .clone()
        .ok_or_else(|| "url is required for scrape".to_string())?;

    if engine == "auto" || engine == "http" {
        if params.wait_for.is_none() {
            match http_scrape(&url, &params).await {
                Ok(result) => return Ok(result),
                Err(error) if engine == "http" => return Err(error),
                Err(_) => {}
            }
        }
        if engine == "http" {
            return Err(format!("HTTP scrape failed for {url}"));
        }
    }

    if engine == "auto"
        && params.wait_until.is_none()
        && !params.extract_links
        && !params.only_main_content
        && params.include_tags.is_none()
        && params.exclude_tags.is_none()
        && params.max_chars.is_none()
        && matches!(params.format.as_str(), "text" | "json" | "html")
    {
        if let Some(wait_for) = params
            .wait_for
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            match crate::lightweight_js::scrape(
                &url,
                &params.format,
                params.selector.as_deref(),
                wait_for,
                params.timeout_ms.unwrap_or(30_000),
            ) {
                Ok(result) => return Ok(result),
                Err(error) => {
                    if std::env::var_os("OPENBROWSER_LIGHT_DOM_DEBUG").is_some() {
                        eprintln!("lightweight DOM fallback: {error}");
                    }
                }
            }
        }
    }

    state.ensure_browser().await?;
    let browser = state
        .browser
        .as_ref()
        .ok_or_else(|| "browser is not running".to_string())?;
    browser_scrape(browser, &url, &params).await
}

// ---------------------------------------------------------------------------
// HTTP scraping
// ---------------------------------------------------------------------------

async fn http_scrape(url: &str, params: &ScrapeParams) -> Result<Value, String> {
    if params.only_main_content || params.include_tags.is_some() || params.exclude_tags.is_some() {
        return Err("native HTTP fast path does not support content filters".to_string());
    }
    let fetched = fetch_url(url, params.timeout_ms.unwrap_or(30_000))?;
    let body = fetched.body;
    let document = parse_html(&body);
    let text_probe = document.text_content(document.body);
    if params.wait_for.is_none() && text_probe.trim().chars().count() < 40 && document.has_script {
        return Err("page looks like a JavaScript shell".to_string());
    }
    let content = if let Some(selector) = params.selector.as_deref() {
        let nodes = document.query_selector(selector);
        match params.format.as_str() {
            "json" => {
                let mut rows = Vec::with_capacity(nodes.len());
                for node_id in nodes {
                    let node = &document.nodes[node_id];
                    let attributes: Map<String, Value> = node
                        .attrs
                        .iter()
                        .map(|(key, value)| (key.clone(), Value::String(value.clone())))
                        .collect();
                    rows.push(json!({
                        "text": document.text_content(node_id).trim(),
                        "html": document.outer_html(node_id),
                        "attributes": Value::Object(attributes),
                    }));
                }
                Value::Array(rows)
            }
            "html" => {
                Value::String(document.outer_html(nodes.first().copied().unwrap_or(document.body)))
            }
            "text" => Value::String(
                document.text_content(nodes.first().copied().unwrap_or(document.body)),
            ),
            _ => Value::String(
                document.text_content(nodes.first().copied().unwrap_or(document.body)),
            ),
        }
    } else {
        match params.format.as_str() {
            "json" => Value::String(text_probe),
            "html" => Value::String(document.outer_html(document.body)),
            "links" => {
                let links = document
                    .query_tag("a")
                    .into_iter()
                    .map(|node_id| {
                        let node = &document.nodes[node_id];
                        json!({
                            "text": document.text_content(node_id).trim(),
                            "href": node.attrs.get("href").cloned().unwrap_or_default(),
                            "title": node.attrs.get("title").cloned(),
                        })
                    })
                    .collect::<Vec<_>>();
                Value::Array(links)
            }
            _ => Value::String(text_probe),
        }
    };
    let title = document.title();
    Ok(http_result(
        fetched.final_url,
        title,
        &params.format,
        content,
        fetched.status,
        fetched.request_url,
        fetched.body_len,
    ))
}

fn http_result(
    final_url: String,
    title: String,
    format: &str,
    content: Value,
    status: u16,
    requested_url: String,
    body_len: usize,
) -> Value {
    let mut result = json!({
        "url": final_url,
        "title": title,
        "format": format,
        "content_type": if matches!(format, "links" | "json") { "application/json" } else { "text" },
        "content": content,
        "stats": {
            "engine_used": "http",
            "status_code": status,
            "html_chars": body_len,
            "requested_url": requested_url,
        },
        "engine_used": "http",
        "status_code": status,
    });
    truncate_result(&mut result, None);
    result
}

pub(crate) struct Fetched {
    pub(crate) final_url: String,
    pub(crate) request_url: String,
    pub(crate) status: u16,
    pub(crate) body: String,
    pub(crate) body_len: usize,
}

fn decode_body_bytes(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => String::from_utf8_lossy(error.as_bytes()).to_string(),
    }
}

pub(crate) fn fetch_url(url: &str, timeout_ms: u64) -> Result<Fetched, String> {
    let mut current = url.to_string();
    for _ in 0..6 {
        let requested = current.clone();
        let parsed = parse_http_url(&current)?;
        let body = fetch_once(&parsed, timeout_ms)?;
        let status = body.status;
        if (300..400).contains(&status) {
            if let Some(location) = body.headers.get("location") {
                current = resolve_location(&current, location);
                continue;
            }
        }
        if status >= 400 {
            return Err(format!("HTTP {status} for {current}"));
        }
        let decoded = decode_body_bytes(body.body);
        let final_url = current;
        return Ok(Fetched {
            final_url,
            request_url: requested,
            status,
            body_len: decoded.len(),
            body: decoded,
        });
    }
    Err("too many redirects".to_string())
}

struct ParsedUrl {
    host: String,
    port: u16,
    target: String,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| "native HTTP fast path supports http:// URLs".to_string())?;
    let end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..end];
    let suffix = &rest[end..];
    let target = if suffix.is_empty() {
        "/".to_string()
    } else if suffix.starts_with('?') {
        format!("/{suffix}")
    } else {
        suffix.to_string()
    };
    let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
        let close = inner
            .find(']')
            .ok_or_else(|| "invalid IPv6 URL".to_string())?;
        let host = inner[..close].to_string();
        let port = inner[close + 1..]
            .strip_prefix(':')
            .and_then(|value| value.parse::<u16>().ok())
            .unwrap_or(80);
        (host, port)
    } else if let Some((host, port)) = authority.rsplit_once(':') {
        if port.chars().all(|ch| ch.is_ascii_digit()) {
            (
                host.to_string(),
                port.parse::<u16>().map_err(|_| "invalid port")?,
            )
        } else {
            (authority.to_string(), 80)
        }
    } else {
        (authority.to_string(), 80)
    };
    for forbidden in ['\r', '\n', ' '] {
        if host.contains(forbidden) || target.contains(forbidden) {
            return Err("invalid HTTP URL".to_string());
        }
    }
    Ok(ParsedUrl { host, port, target })
}

struct HttpResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn fetch_once(url: &ParsedUrl, timeout_ms: u64) -> Result<HttpResponse, String> {
    let address = format!("{}:{}", url.host, url.port);
    let mut addresses = address
        .to_socket_addrs()
        .map_err(|error| format!("resolve {address}: {error}"))?;
    let socket_addr = addresses
        .next()
        .ok_or_else(|| format!("no address for {address}"))?;
    let timeout = Duration::from_millis(timeout_ms.clamp(50, 120_000));
    let mut stream = TcpStream::connect_timeout(&socket_addr, timeout)
        .map_err(|error| format!("connect {address}: {error}"))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|error| format!("read timeout: {error}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|error| format!("write timeout: {error}"))?;
    let request = format!(
        "GET {} HTTP/1.1\r\nHost: {}{}\r\nUser-Agent: openbrowser-native-scrape/1\r\nAccept: */*\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
        url.target,
        url.host,
        if url.port == 80 { String::new() } else { format!(":{}", url.port) }
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|error| format!("write request: {error}"))?;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    let mut header_end: Option<(usize, Option<usize>, bool)> = None;
    loop {
        let count = stream
            .read(&mut chunk)
            .map_err(|error| format!("read response: {error}"))?;
        if count == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..count]);
        if raw.len() > 8 * 1024 * 1024 {
            return Err("HTTP response exceeds 8 MiB".to_string());
        }
        if header_end.is_none() {
            if let Some(split) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
                let header_text = String::from_utf8_lossy(&raw[..split]);
                let mut content_length = None;
                let mut chunked = false;
                for line in header_text.lines().skip(1) {
                    if let Some((name, value)) = line.split_once(':') {
                        let name = name.trim().to_ascii_lowercase();
                        let value = value.trim().to_ascii_lowercase();
                        if name == "content-length" {
                            content_length = value.parse::<usize>().ok();
                        } else if name == "transfer-encoding" && value.contains("chunked") {
                            chunked = true;
                        }
                    }
                }
                header_end = Some((split + 4, content_length, chunked));
            }
        }
        if let Some((body_start, content_length, chunked)) = header_end {
            if let Some(length) = content_length {
                if raw.len() >= body_start + length {
                    break;
                }
            } else if chunked {
                if let Ok(decoded) = decode_chunked(&raw[body_start..]) {
                    if !decoded.is_empty() {
                        break;
                    }
                }
            }
        }
    }
    parse_http_response(&raw)
}

fn parse_http_response(raw: &[u8]) -> Result<HttpResponse, String> {
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| "response has no header terminator".to_string())?;
    let header_text = String::from_utf8_lossy(&raw[..split]);
    let mut lines = header_text.lines();
    let status_line = lines.next().ok_or_else(|| "empty response".to_string())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|value| value.parse::<u16>().ok())
        .ok_or_else(|| format!("invalid status line: {status_line}"))?;
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let body_start = split + 4;
    let body = if headers
        .get("transfer-encoding")
        .map(|value| value.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        decode_chunked(&raw[body_start..])?
    } else if let Some(length) = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
    {
        if raw.len() < body_start + length {
            return Err("response body shorter than Content-Length".to_string());
        }
        raw[body_start..body_start + length].to_vec()
    } else {
        raw[body_start..].to_vec()
    };
    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

fn decode_chunked(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut position = 0;
    let mut out = Vec::new();
    loop {
        let line_end = raw[position..]
            .windows(2)
            .position(|window| window == b"\r\n")
            .map(|index| position + index)
            .ok_or_else(|| "invalid chunk header".to_string())?;
        let size_text = String::from_utf8_lossy(&raw[position..line_end]);
        let size = usize::from_str_radix(size_text.split(';').next().unwrap_or("").trim(), 16)
            .map_err(|_| "invalid chunk size".to_string())?;
        position = line_end + 2;
        if size == 0 {
            break;
        }
        if position + size + 2 > raw.len() {
            return Err("truncated chunk".to_string());
        }
        out.extend_from_slice(&raw[position..position + size]);
        position += size + 2;
    }
    Ok(out)
}

pub(crate) fn resolve_location(base: &str, location: &str) -> String {
    if location.starts_with("http://") || location.starts_with("https://") {
        return location.to_string();
    }
    if location.starts_with('/') {
        if let Some(scheme_end) = base.find("://") {
            let after_scheme = scheme_end + 3;
            if let Some(host_end) = base[after_scheme..].find('/') {
                return format!("{}{}", &base[..after_scheme + host_end], location);
            }
        }
        return format!("{base}{location}");
    }
    base.rsplit_once('/')
        .map(|(prefix, _)| format!("{prefix}/{location}"))
        .unwrap_or_else(|| location.to_string())
}

// ---------------------------------------------------------------------------
// Small HTML DOM used by the native HTTP fast path
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) enum Part {
    Text(String),
    Child(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) tag: String,
    pub(crate) attrs: HashMap<String, String>,
    pub(crate) parts: Vec<Part>,
}

pub(crate) struct Document {
    pub(crate) nodes: Vec<Node>,
    pub(crate) body: usize,
    pub(crate) has_script: bool,
}

impl Document {
    fn text_content(&self, node_id: usize) -> String {
        let mut out = String::new();
        self.collect_text(node_id, &mut out);
        out
    }

    fn collect_text(&self, node_id: usize, out: &mut String) {
        let node = &self.nodes[node_id];
        if matches!(node.tag.as_str(), "script" | "style") {
            return;
        }
        let block = matches!(
            node.tag.as_str(),
            "p" | "div"
                | "article"
                | "section"
                | "li"
                | "tr"
                | "h1"
                | "h2"
                | "h3"
                | "h4"
                | "h5"
                | "h6"
        );
        if block && !out.ends_with('\n') && !out.is_empty() {
            out.push('\n');
        }
        for part in &node.parts {
            match part {
                Part::Text(text) => out.push_str(text),
                Part::Child(child) => self.collect_text(*child, out),
            }
        }
        if block && !out.ends_with('\n') {
            out.push('\n');
        }
    }

    pub(crate) fn title(&self) -> String {
        let titles = self.query_tag("title");
        titles
            .first()
            .map(|node_id| self.text_content(*node_id).trim().to_string())
            .unwrap_or_default()
    }

    fn outer_html(&self, node_id: usize) -> String {
        let node = &self.nodes[node_id];
        if node.tag == "#document" {
            let mut out = String::new();
            for part in &node.parts {
                if let Part::Child(child) = part {
                    out.push_str(&self.outer_html(*child));
                }
            }
            return out;
        }
        let mut out = format!("<{}", node.tag);
        let mut attrs: Vec<(&String, &String)> = node.attrs.iter().collect();
        attrs.sort_by(|left, right| left.0.cmp(right.0));
        for (key, value) in attrs {
            out.push(' ');
            out.push_str(key);
            out.push_str("=\"");
            out.push_str(&escape_html(value));
            out.push('"');
        }
        out.push('>');
        if !is_void(&node.tag) {
            for part in &node.parts {
                match part {
                    Part::Text(text) => out.push_str(&escape_html(text)),
                    Part::Child(child) => out.push_str(&self.outer_html(*child)),
                }
            }
            out.push_str("</");
            out.push_str(&node.tag);
            out.push('>');
        }
        out
    }

    fn query_tag(&self, tag: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for (index, node) in self.nodes.iter().enumerate() {
            if node.tag == tag {
                out.push(index);
            }
        }
        out
    }

    fn query_selector(&self, selector: &str) -> Vec<usize> {
        let parts: Vec<&str> = selector.split_whitespace().collect();
        if parts.is_empty() {
            return Vec::new();
        }
        let mut current = vec![0usize];
        for part in parts {
            let mut next = Vec::new();
            for root in current {
                for (index, node) in self.nodes.iter().enumerate() {
                    if node.tag == "#document" {
                        continue;
                    }
                    if !matches_compound(node, part) {
                        continue;
                    }
                    if is_descendant(self, index, root) {
                        next.push(index);
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            current = next;
        }
        current
    }

    pub(crate) fn tree_json_string(&self, node_id: usize) -> String {
        let mut out = String::new();
        self.write_tree_json(node_id, &mut out);
        out
    }

    pub(crate) fn children_json_string(&self, node_id: usize) -> String {
        let mut out = String::from("[");
        self.write_children_json(node_id, &mut out);
        out.push(']');
        out
    }

    fn write_children_json(&self, node_id: usize, out: &mut String) {
        let node = &self.nodes[node_id];
        for (index, part) in node.parts.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            match part {
                Part::Text(text) => push_json_string(text, out),
                Part::Child(child) => self.write_tree_json(*child, out),
            }
        }
    }

    fn write_tree_json(&self, node_id: usize, out: &mut String) {
        let node = &self.nodes[node_id];
        out.push('[');
        push_json_string(&node.tag, out);
        out.push_str(",{");
        match node.attrs.len() {
            0 => {}
            1 => {
                let (key, value) = node.attrs.iter().next().expect("one attribute");
                push_json_string(key, out);
                out.push(':');
                push_json_string(value, out);
            }
            count => {
                let mut attrs: Vec<(&String, &String)> = Vec::with_capacity(count);
                attrs.extend(node.attrs.iter());
                attrs.sort_by(|left, right| left.0.cmp(right.0));
                for (index, (key, value)) in attrs.into_iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    push_json_string(key, out);
                    out.push(':');
                    push_json_string(value, out);
                }
            }
        }
        out.push_str("},[");
        self.write_children_json(node_id, out);
        out.push_str("]]");
    }
}

fn push_json_string(value: &str, out: &mut String) {
    use std::fmt::Write as _;

    out.push('"');
    let mut start = 0usize;
    for (index, byte) in value.bytes().enumerate() {
        let escape = match byte {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x08 => Some("\\b"),
            0x0c => Some("\\f"),
            0x00..=0x1f => None,
            _ => continue,
        };
        out.push_str(&value[start..index]);
        if let Some(escape) = escape {
            out.push_str(escape);
        } else {
            let _ = write!(out, "\\u{:04x}", byte);
        }
        start = index + 1;
    }
    out.push_str(&value[start..]);
    out.push('"');
}

fn is_descendant(document: &Document, mut index: usize, root: usize) -> bool {
    loop {
        if let Some(parent) = parent_of(document, index) {
            if parent == root {
                return true;
            }
            index = parent;
        } else {
            return false;
        }
    }
}

fn parent_of(document: &Document, node_id: usize) -> Option<usize> {
    for (index, node) in document.nodes.iter().enumerate() {
        if node
            .parts
            .iter()
            .any(|part| matches!(part, Part::Child(child) if *child == node_id))
        {
            return Some(index);
        }
    }
    None
}

fn matches_compound(node: &Node, part: &str) -> bool {
    let mut rest = part;
    if !rest.starts_with(['#', '.', '[']) {
        let tag_end = rest.find(['#', '.', '[']).unwrap_or(rest.len());
        let tag = &rest[..tag_end];
        if !tag.is_empty() && !node.tag.eq_ignore_ascii_case(tag) {
            return false;
        }
        rest = &rest[tag_end..];
    }
    let bytes = rest.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'#' => {
                let start = index + 1;
                index = start;
                while index < bytes.len() && !matches!(bytes[index], b'.' | b'[' | b'#') {
                    index += 1;
                }
                if node.attrs.get("id").map(String::as_str) != Some(&rest[start..index]) {
                    return false;
                }
            }
            b'.' => {
                let start = index + 1;
                index = start;
                while index < bytes.len() && !matches!(bytes[index], b'.' | b'[' | b'#') {
                    index += 1;
                }
                let wanted = &rest[start..index];
                let classes = node.attrs.get("class").cloned().unwrap_or_default();
                if !classes.split_whitespace().any(|class| class == wanted) {
                    return false;
                }
            }
            b'[' => {
                let close = rest[index..].find(']').map(|offset| index + offset);
                let Some(close) = close else { return false };
                let inner = &rest[index + 1..close];
                let (name, value) = inner.split_once('=').unwrap_or((inner, ""));
                let name = name.trim();
                if !node.attrs.contains_key(name) {
                    return false;
                }
                if !value.is_empty() {
                    let expected = value.trim().trim_matches(['"', '\'']);
                    if node.attrs.get(name).map(String::as_str) != Some(expected) {
                        return false;
                    }
                }
                index = close + 1;
            }
            _ => {
                index += 1;
            }
        }
    }
    true
}

fn is_void(tag: &str) -> bool {
    matches!(
        tag,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

fn escape_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        if ch != '&' {
            out.push(ch);
            continue;
        }
        let Some(end) = text[index..].find(';').map(|offset| index + offset) else {
            out.push(ch);
            continue;
        };
        let entity = &text[index + 1..end];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                u32::from_str_radix(&entity[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
            }
            _ if entity.starts_with('#') => {
                entity[1..].parse::<u32>().ok().and_then(char::from_u32)
            }
            _ => None,
        };
        if let Some(decoded) = decoded {
            out.push(decoded);
            for _ in index..end {
                let _ = chars.next();
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub(crate) fn parse_html(input: &str) -> Document {
    let mut nodes = vec![Node {
        tag: "#document".to_string(),
        attrs: HashMap::new(),
        parts: Vec::new(),
    }];
    let mut stack = vec![0usize];
    let mut index = 0;
    let bytes = input.as_bytes();
    let mut has_script = false;
    let mut last_index = usize::MAX;
    let mut stalled = 0usize;
    let mut iterations = 0usize;
    while index < bytes.len() {
        iterations += 1;
        if iterations > 10_000_000 {
            break;
        }
        if index == last_index {
            stalled += 1;
            if stalled > 8 {
                break;
            }
        } else {
            stalled = 0;
            last_index = index;
        }
        if bytes[index] == b'<' {
            if input[index..].starts_with("<!--") {
                if let Some(end) = input[index + 4..].find("-->") {
                    index += 4 + end + 3;
                } else {
                    break;
                }
                continue;
            }
            if input[index..].starts_with("<!") || input[index..].starts_with("<?") {
                if let Some(end) = input[index..].find('>') {
                    index += end + 1;
                } else {
                    break;
                }
                continue;
            }
            if input[index..].starts_with("</") {
                if let Some(end) = input[index..].find('>') {
                    let name = input[index + 2..index + end].trim().to_ascii_lowercase();
                    while stack.len() > 1 {
                        let current = *stack.last().unwrap();
                        if nodes[current].tag.eq_ignore_ascii_case(&name) {
                            stack.pop();
                            break;
                        }
                        stack.pop();
                    }
                    index += end + 1;
                } else {
                    break;
                }
                continue;
            }
            if let Some(end) = find_tag_end(bytes, index + 1) {
                let raw = &input[index + 1..end];
                let (tag, attrs, self_closing) = parse_open_tag(raw);
                let tag = tag.to_ascii_lowercase();
                if tag.is_empty() {
                    let current = *stack.last().unwrap_or(&0);
                    nodes[current].parts.push(Part::Text("<".to_string()));
                    index += 1;
                    continue;
                }
                if tag == "script" {
                    has_script = true;
                }
                let parent = *stack.last().unwrap_or(&0);
                let node_id = nodes.len();
                nodes.push(Node {
                    tag: tag.clone(),
                    attrs,
                    parts: Vec::new(),
                });
                nodes[parent].parts.push(Part::Child(node_id));
                if !self_closing && !is_void(&tag) {
                    stack.push(node_id);
                }
                index = end + 1;
                if (tag == "script" || tag == "style") && !self_closing {
                    let close = format!("</{tag}");
                    if let Some(offset) = find_ascii_case_insensitive(&input[index..], &close) {
                        let content = input[index..index + offset].to_string();
                        if !content.is_empty() {
                            nodes[node_id].parts.push(Part::Text(content));
                        }
                        if let Some(close_end) = input[index + offset..].find('>') {
                            index += offset + close_end + 1;
                            if stack.last() == Some(&node_id) {
                                stack.pop();
                            }
                        } else {
                            index = bytes.len();
                        }
                    } else {
                        index = bytes.len();
                    }
                }
                continue;
            }
            let current = *stack.last().unwrap_or(&0);
            nodes[current].parts.push(Part::Text("<".to_string()));
            index += 1;
            continue;
        }
        let next = input[index..]
            .find('<')
            .map(|offset| index + offset)
            .unwrap_or(bytes.len());
        if next > index {
            let text = decode_entities(&input[index..next]);
            let current = *stack.last().unwrap_or(&0);
            if !text.is_empty() {
                if let Some(Part::Text(existing)) = nodes[current].parts.last_mut() {
                    existing.push_str(&text);
                } else {
                    nodes[current].parts.push(Part::Text(text));
                }
            }
            index = next;
        } else {
            index += 1;
        }
    }
    let body = nodes
        .iter()
        .position(|node| node.tag == "body")
        .unwrap_or(0);
    Document {
        nodes,
        body,
        has_script,
    }
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let haystack = haystack.as_bytes();
    let needle = needle.as_bytes();
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window.eq_ignore_ascii_case(needle))
}

fn find_tag_end(bytes: &[u8], mut index: usize) -> Option<usize> {
    let mut quote = None;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(current) = quote {
            if byte == current {
                quote = None;
            }
        } else if byte == b'"' || byte == b'\'' {
            quote = Some(byte);
        } else if byte == b'>' {
            return Some(index);
        }
        index += 1;
    }
    None
}

fn parse_open_tag(raw: &str) -> (String, HashMap<String, String>, bool) {
    let mut chars = raw.char_indices().peekable();
    let mut name_end = raw.len();
    while let Some((index, ch)) = chars.peek().copied() {
        if ch.is_whitespace() || ch == '/' {
            name_end = index;
            break;
        }
        chars.next();
    }
    let tag = raw[..name_end].trim().to_string();
    let mut attrs = HashMap::new();
    let mut rest = &raw[name_end..];
    let self_closing = rest.trim_end().ends_with('/');
    rest = rest.trim();
    let mut position = 0;
    let bytes = rest.as_bytes();
    let mut guard = 0usize;
    while position < bytes.len() {
        guard += 1;
        if guard > 1000 {
            break;
        }
        let before = position;
        while position < bytes.len()
            && (bytes[position].is_ascii_whitespace() || bytes[position] == b'/')
        {
            position += 1;
        }
        if position >= bytes.len() {
            break;
        }
        let start = position;
        while position < bytes.len()
            && !bytes[position].is_ascii_whitespace()
            && bytes[position] != b'='
            && bytes[position] != b'/'
        {
            position += 1;
        }
        let name = rest[start..position].to_ascii_lowercase();
        if name.is_empty() {
            break;
        }
        while position < bytes.len() && bytes[position].is_ascii_whitespace() {
            position += 1;
        }
        let mut value = String::new();
        if position < bytes.len() && bytes[position] == b'=' {
            position += 1;
            while position < bytes.len() && bytes[position].is_ascii_whitespace() {
                position += 1;
            }
            if position < bytes.len() && (bytes[position] == b'"' || bytes[position] == b'\'') {
                let quote = bytes[position];
                position += 1;
                let value_start = position;
                while position < bytes.len() && bytes[position] != quote {
                    position += 1;
                }
                value = decode_entities(&rest[value_start..position]);
                if position < bytes.len() {
                    position += 1;
                }
            } else {
                let value_start = position;
                while position < bytes.len() && !bytes[position].is_ascii_whitespace() {
                    position += 1;
                }
                value = decode_entities(&rest[value_start..position]);
            }
        }
        attrs.insert(name, value);
        if position == before {
            position += 1;
        }
    }
    (tag, attrs, self_closing)
}

// ---------------------------------------------------------------------------
// Browser scraping through the existing CDP pipe engine
// ---------------------------------------------------------------------------

async fn browser_scrape(
    browser: &Browser,
    url: &str,
    params: &ScrapeParams,
) -> Result<Value, String> {
    let timeout_ms = params.timeout_ms.unwrap_or(30_000);
    let wait_until = params.wait_until.as_deref().unwrap_or("domcontentloaded");
    browser
        .helper_navigate_wait_until(url, wait_until)
        .await
        .map_err(|error| format!("navigate: {}", error.message))?;
    if let Some(wait_for) = params.wait_for.as_deref() {
        browser
            .helper_wait_selector(wait_for, timeout_ms)
            .await
            .map_err(|error| format!("wait_for: {}", error.message))?;
    }
    let title = eval_string(browser, "document.title || \"\"").await?;
    let final_url = eval_string(browser, "location.href").await?;
    let content = match params.format.as_str() {
        "json" => {
            let selector = params.selector.clone().unwrap_or_default();
            let selector_json =
                serde_json::to_string(&selector).map_err(|error| format!("selector: {error}"))?;
            let expression = format!(
                "JSON.stringify(Array.from(document.querySelectorAll({selector_json})).map(el => ({{text: (el.innerText || '').trim(), html: el.outerHTML, attributes: Object.fromEntries(Array.from(el.attributes).map(a => [a.name, a.value]))}})))"
            );
            let raw = eval_string(browser, &expression).await?;
            serde_json::from_str(&raw).map_err(|error| format!("browser json: {error}"))?
        }
        "html" => {
            let expression = if let Some(selector) = params.selector.as_deref() {
                let selector_json = serde_json::to_string(selector)
                    .map_err(|error| format!("selector: {error}"))?;
                format!("(document.querySelector({selector_json}) || document.documentElement).outerHTML")
            } else {
                "document.documentElement ? document.documentElement.outerHTML : \"\"".to_string()
            };
            Value::String(eval_string(browser, &expression).await?)
        }
        "links" => {
            let raw = eval_string(
                browser,
                "JSON.stringify(Array.from(document.links).map(a => ({text: (a.innerText || '').trim(), href: a.href, title: a.title || null})))",
            )
            .await?;
            serde_json::from_str(&raw).map_err(|error| format!("browser links: {error}"))?
        }
        "text" => {
            let expression = if let Some(selector) = params.selector.as_deref() {
                let selector_json = serde_json::to_string(selector)
                    .map_err(|error| format!("selector: {error}"))?;
                format!(
                    "(document.querySelector({selector_json}) || document.body)?.innerText || \"\""
                )
            } else {
                "document.body ? document.body.innerText : \"\"".to_string()
            };
            Value::String(eval_string(browser, &expression).await?)
        }
        _ => {
            let expression = if let Some(selector) = params.selector.as_deref() {
                let selector_json = serde_json::to_string(selector)
                    .map_err(|error| format!("selector: {error}"))?;
                format!(
                    "(document.querySelector({selector_json}) || document.body)?.innerText || \"\""
                )
            } else {
                "document.body ? document.body.innerText : \"\"".to_string()
            };
            Value::String(eval_string(browser, &expression).await?)
        }
    };
    let mut result = json!({
        "url": final_url,
        "title": title,
        "format": params.format,
        "content_type": if matches!(params.format.as_str(), "links" | "json") { "application/json" } else { "text" },
        "content": content,
        "stats": {"engine_used": "browser"},
        "engine_used": "browser",
    });
    if let Some(selector) = params.selector.as_deref() {
        result["selector"] = Value::String(selector.to_string());
    }
    truncate_result(&mut result, params.max_chars);
    Ok(result)
}

async fn eval_string(browser: &Browser, expression: &str) -> Result<String, String> {
    match browser.helper_evaluate(expression).await {
        Ok(crate::interp::Value::Str(value)) => Ok(value.to_string()),
        Ok(value) => Ok(format!("{value:?}")),
        Err(error) => Err(format!("{}: {}", error.class, error.message)),
    }
}

fn truncate_result(result: &mut Value, max_chars: Option<usize>) {
    let Some(max_chars) = max_chars else { return };
    let replacement = result
        .get("content")
        .and_then(Value::as_str)
        .and_then(|text| {
            let total = text.chars().count();
            (total > max_chars).then(|| (text.chars().take(max_chars).collect::<String>(), total))
        });
    if let Some((truncated, total)) = replacement {
        result["content"] = Value::String(truncated);
        result["truncated"] = Value::Bool(true);
        result["total_chars"] = Value::Number(serde_json::Number::from(total));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_html_text_skips_script_and_keeps_order() {
        let html = r#"<!doctype html><html><head><title>T</title></head><body>
        <article><h2>Item 0</h2><p>Value 0</p></article>
        <article><h2>Item 1</h2><p>Value 7</p></article>
        <script>const x = "DO NOT INCLUDE";</script></body></html>"#;
        let document = parse_html(html);
        let text = document.text_content(document.body);
        assert!(text.contains("Item 0"));
        assert!(text.contains("Value 0"));
        assert!(text.contains("Item 1"));
        assert!(text.contains("Value 7"));
        assert!(!text.contains("DO NOT INCLUDE"));
        assert_eq!(document.title(), "T");
    }

    #[test]
    fn selector_matches_descendant_rows_and_attributes() {
        let html = r#"<html><body><table><tbody>
        <tr data-id="page-1-row-0"><td>0</td></tr>
        <tr data-id="page-1-row-1"><td>1</td></tr>
        </tbody></table></body></html>"#;
        let document = parse_html(html);
        let rows = document.query_selector("tbody tr");
        assert_eq!(rows.len(), 2);
        assert_eq!(
            document.nodes[rows[0]]
                .attrs
                .get("data-id")
                .map(String::as_str),
            Some("page-1-row-0")
        );
        assert_eq!(
            document.nodes[rows[1]]
                .attrs
                .get("data-id")
                .map(String::as_str),
            Some("page-1-row-1")
        );
        assert!(document.outer_html(rows[0]).contains("<td>0</td>"));
    }

    #[test]
    fn selector_supports_id_descendant_attribute() {
        let html = r#"<div id="items"><div data-sku="A">a</div><div data-sku="B">b</div></div>"#;
        let document = parse_html(html);
        assert_eq!(document.query_selector("#items [data-sku]").len(), 2);
    }

    #[test]
    fn chunked_decoder_joins_chunks() {
        assert_eq!(
            decode_chunked(b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n").unwrap(),
            b"abcde"
        );
    }

    #[test]
    fn malformed_lt_does_not_loop() {
        let document = parse_html("<p>before < not a tag after</p>");
        let text = document.text_content(document.body);
        assert!(text.contains("before"));
        assert!(text.contains("after"));
    }

    #[test]
    fn compact_tree_json_preserves_structure_and_attribute_order() {
        let html = r#"<div data-b="2" id="root" data-a="1">plain<span class="x" title="T">nested</span><br></div>"#;
        let document = parse_html(html);
        let tree = document.tree_json_string(0);
        let value: Value = serde_json::from_str(&tree).expect("valid tree JSON");
        assert_eq!(value[0], json!("#document"));
        let div = &value[2][0];
        assert_eq!(div[0], json!("div"));
        assert_eq!(div[1]["id"], json!("root"));
        assert_eq!(div[1]["data-a"], json!("1"));
        assert_eq!(div[1]["data-b"], json!("2"));
        assert_eq!(div[2][0], json!("plain"));
        assert_eq!(div[2][1][0], json!("span"));
        assert_eq!(div[2][1][1]["class"], json!("x"));
        assert_eq!(div[2][1][2][0], json!("nested"));
        assert_eq!(div[2][2][0], json!("br"));
        let pos_a = tree.find("\"data-a\"").expect("data-a");
        let pos_b = tree.find("\"data-b\"").expect("data-b");
        let pos_id = tree.find("\"id\"").expect("id");
        assert!(pos_a < pos_b && pos_b < pos_id, "{tree}");
        let simple = parse_html(r#"<p title="only">x</p><i>y</i>"#);
        let simple_json = simple.tree_json_string(0);
        let _: Value = serde_json::from_str(&simple_json).expect("valid simple tree JSON");
        assert!(
            simple_json.contains(r#"["p",{"title":"only"},["x"]]"#),
            "{simple_json}"
        );
        assert!(simple_json.contains(r#"["i",{},["y"]]"#), "{simple_json}");
    }

    #[test]
    fn push_json_string_matches_serde_json_for_edge_cases() {
        let values = [
            "",
            "plain",
            "quote \" and slash \\ and newline\n",
            "\u{0000}\u{0001}\u{0008}\u{000c}\u{001f}",
            "é 😀 中",
            "\u{2028}\u{2029}\u{007f}",
            "<tag>&\"'",
        ];
        for value in values {
            let mut out = String::new();
            push_json_string(value, &mut out);
            assert_eq!(
                out,
                serde_json::to_string(value).expect("serde json"),
                "{value:?}"
            );
        }
    }

    #[test]
    fn decode_body_bytes_is_exact_for_valid_utf8_and_lossy_for_invalid() {
        let valid = "hello é 😀".as_bytes().to_vec();
        assert_eq!(decode_body_bytes(valid), "hello é 😀");
        assert_eq!(decode_body_bytes(vec![b'a', 0xff, b'b']), "a\u{fffd}b");
    }

    #[test]
    fn decode_body_bytes_reuses_the_valid_utf8_allocation() {
        let bytes = "allocated utf8 buffer".as_bytes().to_vec();
        let pointer = bytes.as_ptr();
        let decoded = decode_body_bytes(bytes);
        assert_eq!(decoded.as_ptr(), pointer);
    }

    #[test]
    fn decode_entities_keeps_characters_after_the_entity() {
        let html = r#"<title>A &amp; B &lt; C</title><body><p>x &quot;y&quot; z</p><a href="/?a=1&amp;b=2">L</a></body>"#;
        let document = parse_html(html);
        assert_eq!(document.title(), "A & B < C");
        let text = document.text_content(document.body);
        assert!(text.contains("x \"y\" z"), "{text}");
        let body = document.body;
        let link = document.nodes[body]
            .parts
            .iter()
            .find_map(|part| match part {
                Part::Child(child) if document.nodes[*child].tag == "a" => Some(*child),
                _ => None,
            })
            .expect("link node");
        assert_eq!(
            document.nodes[link].attrs.get("href").map(String::as_str),
            Some("/?a=1&b=2")
        );
    }

    #[test]
    fn find_ascii_case_insensitive_matches_original_case_folding() {
        let haystack = "abc</SCRIPT>tail";
        assert_eq!(find_ascii_case_insensitive(haystack, "</script"), Some(3));
        assert_eq!(find_ascii_case_insensitive(haystack, "</style"), None);
        assert_eq!(find_ascii_case_insensitive("", "</x"), None);
        assert_eq!(find_ascii_case_insensitive("abc", ""), None);
        let document = parse_html("<SCRIPT>var x = 1;</SCRIPT><p>ok</p>");
        assert!(document.has_script);
        assert_eq!(document.text_content(document.body).trim(), "ok");
    }
}
