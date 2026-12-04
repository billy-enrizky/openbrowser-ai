//! Small deterministic JavaScript and DOM lane for the native scrape worker.
//!
//! The lane executes same-page scripts against a compact HTML DOM backed by
//! QuickJS. It is intentionally separate from Chromium: a page that needs a
//! real rendering engine, module scripts, unsupported selectors, HTTPS, or a
//! browser-only API falls back to the existing CDP browser path.

use std::time::{Duration, Instant};

use rquickjs::{Context, Function, Runtime};
use serde_json::{json, Value};

use crate::scrape_worker::{fetch_url, parse_html, resolve_location};

const BOOTSTRAP: &str = include_str!("lightweight_dom.js");
const ENGINE_NAME: &str = "quickjs";
const MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const MAX_FRAGMENT_BYTES: usize = 4 * 1024 * 1024;

fn json_error(error: impl Into<String>) -> String {
    json!({"__error": error.into()}).to_string()
}

fn tree_for_document(html: &str) -> String {
    let document = parse_html(html);
    match serde_json::to_string(&document.tree_json(0)) {
        Ok(value) => value,
        Err(error) => json_error(format!("serialize document: {error}")),
    }
}

fn tree_for_fragment(fragment: &str) -> String {
    if fragment.len() > MAX_FRAGMENT_BYTES {
        return json_error("HTML fragment exceeds 4 MiB");
    }
    let wrapped = format!("<!doctype html><html><body>{fragment}</body></html>");
    let document = parse_html(&wrapped);
    let body = document.tree_json(document.body);
    let children = body.get("children").cloned().unwrap_or_else(|| json!([]));
    match serde_json::to_string(&children) {
        Ok(value) => value,
        Err(error) => json_error(format!("serialize fragment: {error}")),
    }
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
    let document_json = tree_for_document(&fetched.body);
    if document_json.contains("\"__error\"") {
        return Err(document_json);
    }
    let title = parse_html(&fetched.body).title();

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
        let _: rquickjs::Value = ctx
            .eval(BOOTSTRAP)
            .map_err(|error| format!("quickjs bootstrap: {error}"))?;
        let run: Function = ctx
            .eval("__ob_lightweight")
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
    let parsed: Value = serde_json::from_str(&output)
        .map_err(|error| format!("quickjs output is not JSON: {error}"))?;
    if let Some(error) = parsed.get("__error").and_then(Value::as_str) {
        return Err(error.to_string());
    }
    let content = parsed.get("content").cloned().unwrap_or(Value::Null);
    if content.is_null() {
        return Err("quickjs returned no content".to_string());
    }
    let scripts_executed = parsed
        .get("scripts_executed")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let dom_nodes = parsed.get("dom_nodes").and_then(Value::as_u64).unwrap_or(0);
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
        let base = fixture(vec![(
            "/page",
            "<!doctype html><html><body><h1>Asset</h1><div id=\"headlines\"></div><script>const root = document.getElementById('headlines'); root.innerHTML = Array.from({length: 3}, (_, i) => `<h2>Headline ${i + 1}</h2>`).join(''); root.dataset.count = '3';</script></body></html>",
        )]);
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
