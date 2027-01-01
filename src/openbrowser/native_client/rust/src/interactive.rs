//! Prototype in-process interactive driver over the lightweight QuickJS DOM.
//!
//! Each page is fetched over plain HTTP, parsed with the compact HTML parser,
//! and driven with synchronous DOM events in QuickJS. It never starts Chrome
//! and never talks CDP.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::lightweight_js::InteractiveSession;
use crate::scrape_worker::resolve_location;

pub(crate) struct HttpResponse {
    pub(crate) status: u16,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: String,
    pub(crate) final_url: String,
}

pub(crate) fn urlencode(pairs: &[(String, String)]) -> String {
    fn encode(text: &str) -> String {
        let mut out = String::new();
        for byte in text.bytes() {
            match byte {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                    out.push(byte as char)
                }
                b' ' => out.push('+'),
                other => out.push_str(&format!("%{other:02X}")),
            }
        }
        out
    }
    pairs
        .iter()
        .map(|(name, value)| format!("{}={}", encode(name), encode(value)))
        .collect::<Vec<_>>()
        .join("&")
}

struct ParsedTarget {
    host: String,
    port: u16,
    target: String,
}

fn parse_http(url: &str) -> Result<ParsedTarget, String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| "interactive prototype supports http:// URLs only".to_string())?;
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
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if port.chars().all(|ch| ch.is_ascii_digit()) => (
            host.to_string(),
            port.parse::<u16>().map_err(|_| "invalid port")?,
        ),
        _ => (authority.to_string(), 80),
    };
    Ok(ParsedTarget { host, port, target })
}

type RawResponse = (u16, Vec<(String, String)>, String);

fn read_response(mut stream: TcpStream, timeout: Duration) -> Result<RawResponse, String> {
    let _ = stream.set_read_timeout(Some(timeout));
    let mut raw = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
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
        if let Some(split) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
            let header = String::from_utf8_lossy(&raw[..split]).to_ascii_lowercase();
            if let Some(length) = header
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|value| value.trim().parse::<usize>().ok())
            {
                if raw.len() >= split + 4 + length {
                    break;
                }
            }
        }
    }
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| "response has no header terminator".to_string())?;
    let header_text = String::from_utf8_lossy(&raw[..split]).to_string();
    let status_line = header_text.lines().next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|value| value.parse::<u16>().ok())
        .ok_or_else(|| format!("invalid status line: {status_line}"))?;
    let mut headers = Vec::new();
    for line in header_text.lines().skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_string(), value.trim().to_string()));
        }
    }
    let body_bytes = raw[split + 4..].to_vec();
    let chunked = headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("transfer-encoding")
            && value.to_ascii_lowercase().contains("chunked")
    });
    let text = if chunked {
        decode_chunked_text(&body_bytes)
    } else {
        String::from_utf8_lossy(&body_bytes).to_string()
    };
    Ok((status, headers, text))
}

fn http_once(
    method: &str,
    url: &str,
    body: Option<&str>,
    headers: &[(String, String)],
    cookie: &str,
    timeout_ms: u64,
) -> Result<HttpResponse, String> {
    let parsed = parse_http(url)?;
    let address = format!("{}:{}", parsed.host, parsed.port);
    let timeout = Duration::from_millis(timeout_ms.clamp(50, 120_000));
    let socket_addr = address
        .to_socket_addrs()
        .map_err(|error| format!("resolve {address}: {error}"))?
        .next()
        .ok_or_else(|| format!("no address for {address}"))?;
    let mut stream = TcpStream::connect_timeout(&socket_addr, timeout)
        .map_err(|error| format!("connect {address}: {error}"))?;
    let _ = stream.set_write_timeout(Some(timeout));
    let mut request = format!(
        "{method} {} HTTP/1.1\r\nHost: {}{}\r\nUser-Agent: openbrowser-native-interactive/1\r\nAccept: */*\r\nAccept-Encoding: identity\r\nConnection: close\r\n",
        parsed.target,
        parsed.host,
        if parsed.port == 80 { String::new() } else { format!(":{}", parsed.port) }
    );
    if let Some(payload) = body {
        let has_content_type = headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("content-type"));
        if !has_content_type {
            request.push_str("Content-Type: application/x-www-form-urlencoded\r\n");
        }
        request.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("cookie")
            || name.eq_ignore_ascii_case("host")
            || name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("connection")
        {
            continue;
        }
        let clean_name = name.replace(['\r', '\n'], " ");
        let clean_value = value.replace(['\r', '\n'], " ");
        request.push_str(&format!("{clean_name}: {clean_value}\r\n"));
    }
    if !cookie.is_empty() {
        request.push_str(&format!(
            "Cookie: {}\r\n",
            cookie.replace(['\r', '\n'], " ")
        ));
    }
    request.push_str("\r\n");
    if let Some(payload) = body {
        request.push_str(payload);
    }
    stream
        .write_all(request.as_bytes())
        .map_err(|error| format!("write request: {error}"))?;
    let (status, response_headers, response_body) = read_response(stream, timeout)?;
    Ok(HttpResponse {
        status,
        headers: response_headers,
        body: response_body,
        final_url: url.to_string(),
    })
}

/// Perform one HTTP request, following up to five redirects and folding every
/// Set-Cookie header of the chain into the returned header list.
fn merge_cookie(cookie: &mut String, headers: &[(String, String)]) {
    for (name, value) in parse_set_cookies(headers) {
        let mut parts: Vec<String> = cookie
            .split(';')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect();
        let mut found = false;
        for part in parts.iter_mut() {
            if let Some((key, _)) = part.split_once('=') {
                if key == name {
                    *part = format!("{name}={value}");
                    found = true;
                }
            }
        }
        if !found {
            parts.push(format!("{name}={value}"));
        }
        *cookie = parts.join("; ");
    }
}

pub(crate) fn http_request(
    method: &str,
    url: &str,
    body: Option<&str>,
    extra_headers: &[(String, String)],
    cookie: &str,
    timeout_ms: u64,
) -> Result<HttpResponse, String> {
    let mut method = method.to_ascii_uppercase();
    let mut current = url.to_string();
    let mut body = body.map(str::to_string);
    let mut headers = extra_headers.to_vec();
    let mut cookie = cookie.to_string();
    let mut accumulated: Vec<(String, String)> = Vec::new();
    for _ in 0..6 {
        let response = http_once(
            &method,
            &current,
            body.as_deref(),
            &headers,
            &cookie,
            timeout_ms,
        )?;
        accumulated.extend(response.headers.iter().cloned());
        merge_cookie(&mut cookie, &response.headers);
        if (300..400).contains(&response.status) {
            let location = response
                .headers
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case("location"))
                .map(|(_, value)| value.clone());
            if let Some(location) = location {
                if method == "POST" {
                    method = "GET".to_string();
                    body = None;
                    headers.retain(|(name, _)| !name.eq_ignore_ascii_case("content-type"));
                }
                current = resolve_location(&current, &location);
                continue;
            }
            return Err(format!(
                "redirect {} without location for {current}",
                response.status
            ));
        }
        if response.status >= 400 {
            let excerpt: String = response.body.chars().take(200).collect();
            return Err(format!("HTTP {} for {current}: {excerpt}", response.status));
        }
        return Ok(HttpResponse {
            status: response.status,
            headers: accumulated,
            body: response.body,
            final_url: current,
        });
    }
    Err("too many redirects".to_string())
}

fn decode_chunked_text(raw: &[u8]) -> String {
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < raw.len() {
        let Some(end) = raw[index..].windows(2).position(|window| window == b"\r\n") else {
            break;
        };
        let size_text = String::from_utf8_lossy(&raw[index..index + end]);
        let size = usize::from_str_radix(size_text.trim().split(';').next().unwrap_or(""), 16)
            .unwrap_or(0);
        if size == 0 {
            break;
        }
        let start = index + end + 2;
        let stop = (start + size).min(raw.len());
        out.extend_from_slice(&raw[start..stop]);
        index = stop + 2;
    }
    String::from_utf8_lossy(&out).to_string()
}

pub(crate) fn parse_set_cookies(headers: &[(String, String)]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (name, value) in headers {
        if !name.eq_ignore_ascii_case("set-cookie") {
            continue;
        }
        let pair = value.split(';').next().unwrap_or("").trim();
        if let Some((cookie_name, cookie_value)) = pair.split_once('=') {
            out.push((
                cookie_name.trim().to_string(),
                cookie_value.trim().to_string(),
            ));
        }
    }
    out
}

pub(crate) fn pairs_from(value: &Value) -> Vec<(String, String)> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let pair = item.as_array()?;
                    Some((
                        pair.first()?.as_str()?.to_string(),
                        pair.get(1)?.as_str()?.to_string(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn elapsed_ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

fn storage_state_path(profile_dir: &str) -> PathBuf {
    Path::new(profile_dir).join("storage_state.json")
}

fn load_storage_state(session: &InteractiveSession, profile_dir: &str) -> Result<(), String> {
    let path = storage_state_path(profile_dir);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(_) => return Ok(()),
    };
    let value: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let mut cookies = Vec::new();
    if let Some(items) = value.get("cookies").and_then(Value::as_array) {
        for item in items {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let cookie_value = item
                .get("value")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if !name.is_empty() {
                cookies.push((name, cookie_value));
            }
        }
    }
    session.set_cookies(cookies);
    Ok(())
}

fn save_storage_state(session: &InteractiveSession, profile_dir: &str) -> Result<(), String> {
    let path = storage_state_path(profile_dir);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| format!("create {parent:?}: {error}"))?;
    }
    let cookies: Vec<Value> = session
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
    std::fs::write(
        &path,
        serde_json::to_string(&state).map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("write {path:?}: {error}"))
}

/// Drive the wizard task end to end through the lightweight QuickJS lane.
pub fn run_wizard(base: &str) -> Result<Value, String> {
    let timeout_ms = 15_000;
    let started = Instant::now();
    let session = InteractiveSession::new(timeout_ms)?;
    let mut pages = 0u32;

    let (url1, html1) = session.get(&format!("{base}/wizard"))?;
    pages += 1;
    let page1 = session.open_page(&url1, &html1, false)?;
    let out1 = page1.steps(&[
        json!({"op": "fill", "selector": "#name", "text": "Alice Bench"}),
        json!({"op": "fill", "selector": "#email", "text": "alice@example.com"}),
        json!({"op": "click", "selector": "#country-ca"}),
        json!({"op": "click", "selector": "#province-on"}),
        json!({"op": "click", "selector": "#step1-next"}),
    ])?;
    drop(page1);
    let submit1 = out1.last().cloned().unwrap_or(Value::Null);
    if submit1["action"] != "submit" {
        return Err(format!("step1 did not submit: {submit1}"));
    }
    let next1 = resolve_location(&url1, submit1["url"].as_str().unwrap_or("/"));
    let body1 = urlencode(&pairs_from(&submit1["pairs"]));
    let (url2, html2) = session.post(&next1, &body1)?;
    pages += 1;

    let page2 = session.open_page(&url2, &html2, false)?;
    let out2 = page2.steps(&[
        json!({"op": "click", "selector": "#plan-pro"}),
        json!({"op": "fill", "selector": "#seats", "text": "5"}),
        json!({"op": "click", "selector": "#step2-next"}),
    ])?;
    drop(page2);
    let submit2 = out2.last().cloned().unwrap_or(Value::Null);
    if submit2["action"] != "submit" {
        return Err(format!("step2 did not submit: {submit2}"));
    }
    let next2 = resolve_location(&url2, submit2["url"].as_str().unwrap_or("/"));
    let body2 = urlencode(&pairs_from(&submit2["pairs"]));
    let (url3, html3) = session.post(&next2, &body2)?;
    pages += 1;

    let page3 = session.open_page(&url3, &html3, false)?;
    let out3 = page3.steps(&[
        json!({"op": "click", "selector": "#terms"}),
        json!({"op": "click", "selector": "#submit"}),
    ])?;
    drop(page3);
    let submit3 = out3.last().cloned().unwrap_or(Value::Null);
    if submit3["action"] != "submit" {
        return Err(format!("step3 did not submit: {submit3}"));
    }
    let next3 = resolve_location(&url3, submit3["url"].as_str().unwrap_or("/"));
    let body3 = urlencode(&pairs_from(&submit3["pairs"]));
    let (url4, html4) = session.post(&next3, &body3)?;
    pages += 1;

    let page4 = session.open_page(&url4, &html4, false)?;
    let out4 = page4
        .steps(&[json!({"op": "eval", "expr": "document.getElementById('quote').textContent"})])?;
    let quote = out4
        .last()
        .and_then(|value| value.get("value"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok(json!({
        "quote": quote,
        "pages": pages,
        "elapsed_ms": elapsed_ms(started),
    }))
}

/// Drive the modal plus custom dropdown task.
pub fn run_modal(base: &str) -> Result<Value, String> {
    let timeout_ms = 15_000;
    let started = Instant::now();
    let session = InteractiveSession::new(timeout_ms)?;
    let (url, html) = session.get(&format!("{base}/modal"))?;
    let page = session.open_page(&url, &html, false)?;
    let out = page.steps(&[
        json!({"op": "click", "selector": "#open-modal"}),
        json!({"op": "key", "key": "Escape"}),
        json!({"op": "click", "selector": "#open-modal"}),
        json!({"op": "fill", "selector": "#project-search", "text": "Atlas"}),
        json!({"op": "wait_timers"}),
        json!({"op": "eval", "expr": "(function(){var nodes=document.querySelectorAll('#project-list [role=option]');var visible=[];for(var i=0;i<nodes.length;i++){if(nodes[i].hidden!==true)visible.push(nodes[i]);}return visible.length;})()"}),
        json!({"op": "eval", "expr": "(function(){var nodes=document.querySelectorAll('#project-list [role=option]');for(var i=0;i<nodes.length;i++){var n=nodes[i];if(n.hidden!==true&&n.textContent.trim()==='Project Atlas')return n.id;}return null;})()"}),
    ])?;
    let visible = out[5]["value"].as_i64().unwrap_or(-1);
    if visible != 1 {
        return Err(format!("modal filter left {visible} visible options"));
    }
    let option_id = out[6]["value"].as_str().unwrap_or("").to_string();
    if option_id.is_empty() {
        return Err(format!("Project Atlas option not found: {:?}", out[6]));
    }
    let selected = page.steps(&[
        json!({"op": "click", "selector": format!("#{option_id}")}),
        json!({"op": "eval", "expr": "document.getElementById('selected-value').textContent"}),
    ])?;
    let selected_text = selected
        .last()
        .and_then(|value| value.get("value"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok(json!({
        "selected": selected_text,
        "visible": visible,
        "option_id": option_id,
        "pages": 1,
        "elapsed_ms": elapsed_ms(started),
    }))
}

/// Drive the click-triggered download task.
pub fn run_download(base: &str, downloads_dir: &str) -> Result<Value, String> {
    let timeout_ms = 30_000;
    let started = Instant::now();
    let session = InteractiveSession::new(timeout_ms)?;
    let (url, html) = session.get(&format!("{base}/download"))?;
    let page = session.open_page(&url, &html, false)?;
    let out = page.steps(&[json!({"op": "click", "selector": "#download-report"})])?;
    let downloads = out
        .first()
        .and_then(|value| value.get("downloads"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if downloads.is_empty() {
        return Err(format!("no download captured: {:?}", out));
    }
    let mut saved = Vec::new();
    for item in &downloads {
        let href = item["href"].as_str().unwrap_or("");
        let target = resolve_location(&url, href);
        let cookie = session.cookie_header();
        let response = http_request("GET", &target, None, &[], &cookie, timeout_ms)?;
        let filename = item["download"]
            .as_str()
            .filter(|name| !name.is_empty())
            .map(str::to_string)
            .or_else(|| target.rsplit('/').next().map(str::to_string))
            .unwrap_or_else(|| "download.bin".to_string());
        let path = Path::new(downloads_dir).join(&filename);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("create {parent:?}: {error}"))?;
        }
        std::fs::write(&path, response.body.as_bytes())
            .map_err(|error| format!("write {path:?}: {error}"))?;
        saved.push(json!({"path": path.to_string_lossy(), "bytes": response.body.len()}));
    }
    Ok(json!({
        "downloads": saved,
        "pages": 1,
        "elapsed_ms": elapsed_ms(started),
    }))
}

/// Drive the multi-tab flow with two QuickJS contexts on one runtime.
pub fn run_tabs(base: &str) -> Result<Value, String> {
    let timeout_ms = 15_000;
    let started = Instant::now();
    let session = InteractiveSession::new(timeout_ms)?;
    let (url1, html1) = session.get(&format!("{base}/tabs"))?;
    let page1 = session.open_page(&url1, &html1, false)?;
    let out1 = page1.steps(&[json!({"op": "click", "selector": "#compare"})])?;
    let href = out1
        .first()
        .and_then(|value| value.get("opened"))
        .and_then(Value::as_array)
        .and_then(|items| items.first())
        .and_then(|item| item.get("href"))
        .and_then(Value::as_str)
        .ok_or_else(|| format!("compare link did not open a tab: {:?}", out1))?;
    let detail_url = resolve_location(&url1, href);
    let (url2, html2) = session.get(&detail_url)?;
    let page2 = session.open_page(&url2, &html2, true)?;
    page2.steps(&[json!({"op": "click", "selector": "#approve"})])?;
    let delivered = page1.deliver()?;
    let status = page1
        .steps(&[json!({"op": "eval", "expr": "document.getElementById('status').textContent"})])?;
    let title = page1.steps(&[json!({"op": "eval", "expr": "document.title"})])?;
    page2.pagehide()?;
    Ok(json!({
        "status": status.last().and_then(|value| value.get("value")).cloned().unwrap_or(Value::Null),
        "original_title": title.last().and_then(|value| value.get("value")).cloned().unwrap_or(Value::Null),
        "delivered": delivered,
        "pages": 2,
        "elapsed_ms": elapsed_ms(started),
    }))
}

/// Sign in through the fixture login form and export the cookie state.
pub fn run_auth(base: &str, profile_dir: &str) -> Result<Value, String> {
    let timeout_ms = 15_000;
    let started = Instant::now();
    let session = InteractiveSession::new(timeout_ms)?;
    load_storage_state(&session, profile_dir)?;
    let (url, html) = session.get(&format!("{base}/login"))?;
    let page = session.open_page(&url, &html, false)?;
    let out = page.steps(&[
        json!({"op": "fill", "selector": "#username", "text": "bench"}),
        json!({"op": "fill", "selector": "#password", "text": "bench-pass-42"}),
        json!({"op": "click", "selector": "#login-submit"}),
    ])?;
    let submit = out.last().cloned().unwrap_or(Value::Null);
    if submit["action"] != "submit" {
        return Err(format!("login did not submit: {:?}", submit.get("action")));
    }
    let next = resolve_location(&url, submit["url"].as_str().unwrap_or("/login"));
    let body = urlencode(&pairs_from(&submit["pairs"]));
    let (final_url, html2) = session.post(&next, &body)?;
    let page2 = session.open_page(&final_url, &html2, false)?;
    let secret = page2.steps(&[json!({
        "op": "eval",
        "expr": "(function(){var n=document.getElementById('secret');return n?n.textContent:'';})()"
    })])?;
    save_storage_state(&session, profile_dir)?;
    Ok(json!({
        "secret": secret.last().and_then(|value| value.get("value")).cloned().unwrap_or(Value::Null),
        "pages": 2,
        "elapsed_ms": elapsed_ms(started),
    }))
}

/// Read the account page with the stored cookie state, like a restarted browser.
pub fn run_auth_read(base: &str, profile_dir: &str) -> Result<Value, String> {
    let timeout_ms = 15_000;
    let started = Instant::now();
    let session = InteractiveSession::new(timeout_ms)?;
    load_storage_state(&session, profile_dir)?;
    let (url, html) = session.get(&format!("{base}/account"))?;
    let page = session.open_page(&url, &html, false)?;
    let secret = page.steps(&[json!({
        "op": "eval",
        "expr": "(function(){var n=document.getElementById('secret');return n?n.textContent:'';})()"
    })])?;
    Ok(json!({
        "secret": secret.last().and_then(|value| value.get("value")).cloned().unwrap_or(Value::Null),
        "pages": 1,
        "elapsed_ms": elapsed_ms(started),
    }))
}
