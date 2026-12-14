//! Executes one recognized program through the interpreter and live helpers.
//!
//! The interpreter runs on a blocking thread; the async request server below
//! performs helper calls on the Browser it owns. Background helper requests
//! (asyncio.create_task) run on the runtime with owned data, so the download
//! waiter can arm before the next foreground click.

use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value as JsonValue;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

use std::collections::HashSet;

use crate::actions::Browser;
use crate::helper_bridge::{ChannelHelpers, HelperReply, HelperRequest, SendValue};
use crate::interp::{exception, Interp, PyException, Value as PyValue};

pub struct ProgramOutcome {
    pub output: Vec<String>,
}

pub async fn run_program(
    browser: &mut Browser,
    source: &str,
    reachable: HashSet<String>,
) -> Result<ProgramOutcome, String> {
    let (request_tx, request_rx) = unbounded_channel::<HelperRequest>();
    let (reply_tx, reply_rx) = channel::<HelperReply>();
    let helpers = ChannelHelpers::with_tokio(request_tx, reply_rx);
    let program = source.to_string();
    let interpreter = tokio::task::spawn_blocking(move || {
        let mut interp = Interp::new()
            .with_reachable(reachable)
            .with_helpers(Box::new(helpers));
        match interp.run_module(&program, "<program>") {
            Ok(_) => Ok(interp.output().to_vec()),
            Err(crate::interp::ExecError::Py(error)) => {
                Err(format!("{}: {}", error.class, error.message))
            }
            Err(crate::interp::ExecError::Unsupported(reason)) => {
                Err(format!("unsupported: {reason}"))
            }
        }
    });
    let server = serve_helpers(browser, request_rx, reply_tx);
    let (interpreted, served) = tokio::join!(interpreter, server);
    let outcome = interpreted.map_err(|error| format!("interpreter task: {error}"))?;
    served.map_err(|error| format!("helper server: {error}"))?;
    let output = outcome?;
    Ok(ProgramOutcome { output })
}

async fn serve_helpers(
    browser: &mut Browser,
    mut requests: UnboundedReceiver<HelperRequest>,
    replies: Sender<HelperReply>,
) -> Result<(), String> {
    while let Some(request) = requests.recv().await {
        if request.background {
            spawn_background(browser, request, replies.clone()).await?;
        } else {
            let reply = run_helper(browser, request).await;
            replies
                .send(reply)
                .map_err(|_| "reply channel closed".to_string())?;
        }
    }
    Ok(())
}

async fn spawn_background(
    browser: &Browser,
    request: HelperRequest,
    replies: Sender<HelperReply>,
) -> Result<(), String> {
    let id = request.id;
    match request.method.as_str() {
        "wait_for_download" => {
            let downloads = browser.downloads_dir();
            let events = browser.download_events();
            let timeout_ms = int_arg(&request.args, 0).unwrap_or(30_000);
            let arm = crate::actions::arm_download(browser, timeout_ms).await;
            tokio::spawn(async move {
                let result =
                    crate::actions::wait_download_redacted_armed(&downloads, events, arm).await;
                let result = match result {
                    Ok(value) => SendValue::from_value(&value),
                    Err(error) => Err(error),
                };
                let _ = replies.send(HelperReply { id, result });
            });
        }
        "asyncio.sleep" => {
            let seconds = float_arg(&request.args, 0).unwrap_or(0.0);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs_f64(seconds.max(0.0))).await;
                let _ = replies.send(HelperReply {
                    id,
                    result: Ok(SendValue::None),
                });
            });
        }
        other => {
            let _ = replies.send(HelperReply {
                id,
                result: Err(exception(
                    "RuntimeError",
                    format!("background helper not supported: {other}"),
                )),
            });
        }
    }
    Ok(())
}

async fn run_helper(browser: &mut Browser, request: HelperRequest) -> HelperReply {
    let id = request.id;
    let result = dispatch(browser, &request).await;
    HelperReply {
        id,
        result: result
            .map(|value| SendValue::from_value(&value))
            .and_then(|value| value),
    }
}

async fn dispatch(browser: &mut Browser, request: &HelperRequest) -> Result<PyValue, PyException> {
    match request.method.as_str() {
        "navigate" => browser.helper_navigate(&str_arg(&request.args, 0)?).await,
        "click_selector" => {
            let selector = str_arg(&request.args, 0)?;
            let timeout_ms = int_kwarg(&request.kwargs, "timeout")
                .or_else(|| int_arg(&request.args, 1))
                .unwrap_or(0);
            let visible_only = bool_kwarg(&request.kwargs, "visible_only").unwrap_or(true);
            browser
                .helper_click(&selector, timeout_ms, visible_only, timeout_ms)
                .await
        }
        "click_text" => {
            let text = str_arg(&request.args, 0)?;
            let exact = strict_bool_kwarg(&request.kwargs, "exact", true)?;
            let timeout_ms = strict_timeout_kwarg(&request.kwargs, "timeout", 0)?;
            let role = strict_optional_str_kwarg(&request.kwargs, "role", "click_text")?;
            browser
                .helper_click_text(&text, exact, timeout_ms, role.as_deref())
                .await
        }
        "human_click_selector" => {
            let selector = str_arg(&request.args, 0)?;
            let timeout_ms = float_kwarg(&request.kwargs, "timeout")
                .or_else(|| int_kwarg(&request.kwargs, "timeout").map(|value| value as f64))
                .map(|seconds| (seconds.max(0.0) * 1000.0) as u64)
                .unwrap_or(5_000);
            browser.helper_human_click(&selector, timeout_ms).await
        }
        "human_type" => {
            let text = str_arg(&request.args, 0)?;
            let typo_rate = match request.kwargs.iter().find(|(name, _)| name == "typo_rate") {
                None => 0.0,
                Some((_, SendValue::Float(bits))) => f64::from_bits(*bits),
                Some((_, SendValue::Int(value))) => *value as f64,
                Some(_) => {
                    return Err(exception(
                        "TypeError",
                        "typo_rate must be a number between 0 and 0.1",
                    ))
                }
            };
            browser.helper_human_type(&text, typo_rate).await
        }
        "fill_selector" => {
            let selector = str_arg(&request.args, 0)?;
            let text = str_arg(&request.args, 1)?;
            let timeout_ms = int_kwarg(&request.kwargs, "timeout")
                .or_else(|| int_arg(&request.args, 2))
                .unwrap_or(0);
            browser.helper_fill(&selector, &text, timeout_ms).await
        }
        "fill_by_label" => {
            let label = str_arg(&request.args, 0)?;
            let text = str_arg(&request.args, 1)?;
            let exact = strict_bool_kwarg(&request.kwargs, "exact", true)?;
            let timeout_ms = strict_timeout_kwarg(&request.kwargs, "timeout", 0)?;
            browser
                .helper_fill_by_label(&label, &text, exact, timeout_ms)
                .await
        }
        "wait_for_selector" => {
            let selector = str_arg(&request.args, 0)?;
            let timeout_ms = int_kwarg(&request.kwargs, "timeout")
                .or_else(|| int_arg(&request.args, 1))
                .unwrap_or(10_000);
            browser.helper_wait_selector(&selector, timeout_ms).await
        }
        "evaluate" => browser.helper_evaluate(&str_arg(&request.args, 0)?).await,
        "send_keys" => {
            let keys = str_kwarg(&request.kwargs, "keys")
                .or_else(|| str_arg(&request.args, 0).ok())
                .unwrap_or_default();
            browser.helper_send_keys(&keys).await
        }
        "take_screenshot" => {
            let path = str_kwarg(&request.kwargs, "path").ok_or_else(|| {
                exception(
                    "TypeError",
                    "browser.take_screenshot requires a path string",
                )
            })?;
            let full_page = bool_kwarg(&request.kwargs, "full_page").unwrap_or(false);
            browser.helper_take_screenshot(&path, full_page).await
        }
        "_cdp_set_viewport" => {
            let width = int_arg(&request.args, 0).ok_or_else(|| {
                exception(
                    "TypeError",
                    "browser._cdp_set_viewport requires an integer width",
                )
            })?;
            let height = int_arg(&request.args, 1).ok_or_else(|| {
                exception(
                    "TypeError",
                    "browser._cdp_set_viewport requires an integer height",
                )
            })?;
            let mobile = bool_kwarg(&request.kwargs, "mobile").unwrap_or(false);
            browser.helper_set_viewport(width, height, mobile).await
        }
        "export_storage_state" => {
            browser
                .helper_export_storage_state(&str_arg(&request.args, 0)?)
                .await
        }
        "wait_for_download" => {
            let timeout_ms = int_kwarg(&request.kwargs, "timeout").unwrap_or(30_000);
            browser.helper_wait_download(timeout_ms).await
        }
        "get_tabs" => browser.helper_get_tabs().await,
        "switch" => {
            let tab_id = str_kwarg(&request.kwargs, "tab_id")
                .or_else(|| str_arg(&request.args, 0).ok())
                .ok_or_else(|| exception("TypeError", "switch requires a tab_id string"))?;
            browser.helper_switch(&tab_id).await
        }
        "close" => {
            let tab_id = str_kwarg(&request.kwargs, "tab_id")
                .or_else(|| str_arg(&request.args, 0).ok())
                .ok_or_else(|| exception("TypeError", "close requires a tab_id string"))?;
            browser.helper_close(&tab_id).await
        }
        "click_selector_and_wait_for_new_tab" => {
            let selector = str_kwarg(&request.kwargs, "selector")
                .or_else(|| str_arg(&request.args, 0).ok())
                .ok_or_else(|| {
                    exception(
                        "TypeError",
                        "click_selector_and_wait_for_new_tab requires a selector string",
                    )
                })?;
            let timeout_ms = float_kwarg(&request.kwargs, "timeout")
                .or_else(|| float_arg(&request.args, 1))
                .map(|seconds| (seconds.max(0.0) * 1000.0) as u64)
                .unwrap_or(5_000);
            browser.helper_click_new_tab(&selector, timeout_ms).await
        }
        "asyncio.sleep" => {
            let seconds = float_arg(&request.args, 0).unwrap_or(0.0);
            tokio::time::sleep(Duration::from_secs_f64(seconds.max(0.0))).await;
            Ok(PyValue::None)
        }
        "wait" => {
            let seconds = float_arg(&request.args, 0).unwrap_or(3.0);
            tokio::time::sleep(Duration::from_secs_f64(seconds.max(0.0))).await;
            Ok(PyValue::None)
        }
        "page_title" => browser.helper_evaluate("document.title").await,
        "page_text" => {
            browser
                .helper_evaluate("document.body ? document.body.innerText : ''")
                .await
        }
        other => Err(exception(
            "RuntimeError",
            format!("helper not implemented in this engine build: {other}"),
        )),
    }
}

fn str_arg(args: &[SendValue], index: usize) -> Result<String, PyException> {
    match args.get(index) {
        Some(SendValue::Str(text)) => Ok(text.clone()),
        _ => Err(exception(
            "TypeError",
            format!("argument {index} must be a string"),
        )),
    }
}

fn strict_bool_kwarg(
    kwargs: &[(String, SendValue)],
    name: &str,
    default: bool,
) -> Result<bool, PyException> {
    match kwargs.iter().find(|(key, _)| key == name) {
        None => Ok(default),
        Some((_, SendValue::Bool(value))) => Ok(*value),
        Some(_) => Err(exception("TypeError", format!("{name} must be a boolean"))),
    }
}

fn strict_optional_str_kwarg(
    kwargs: &[(String, SendValue)],
    name: &str,
    helper: &str,
) -> Result<Option<String>, PyException> {
    match kwargs.iter().find(|(key, _)| key == name) {
        None | Some((_, SendValue::None)) => Ok(None),
        Some((_, SendValue::Str(text))) => Ok(Some(text.clone())),
        Some(_) => Err(exception(
            "TypeError",
            format!("{helper}() {name} must be a string or None"),
        )),
    }
}

fn strict_timeout_kwarg(
    kwargs: &[(String, SendValue)],
    name: &str,
    default_ms: u64,
) -> Result<u64, PyException> {
    match kwargs.iter().find(|(key, _)| key == name) {
        None => Ok(default_ms),
        Some((_, SendValue::Int(value))) => {
            if *value >= 0 {
                Ok((*value as f64 * 1000.0) as u64)
            } else {
                Err(exception(
                    "ValueError",
                    "timeout must be a non-negative number",
                ))
            }
        }
        Some((_, SendValue::Float(bits))) => {
            let seconds = f64::from_bits(*bits);
            if seconds.is_finite() && seconds >= 0.0 {
                Ok((seconds * 1000.0) as u64)
            } else {
                Err(exception(
                    "ValueError",
                    "timeout must be a non-negative number",
                ))
            }
        }
        Some(_) => Err(exception(
            "TypeError",
            "timeout must be a non-negative number",
        )),
    }
}

fn str_kwarg(kwargs: &[(String, SendValue)], name: &str) -> Option<String> {
    kwargs
        .iter()
        .find(|(key, _)| key == name)
        .and_then(|(_, value)| match value {
            SendValue::Str(text) => Some(text.clone()),
            _ => None,
        })
}

fn int_arg(args: &[SendValue], index: usize) -> Option<u64> {
    match args.get(index) {
        Some(SendValue::Int(value)) if *value >= 0 => Some(*value as u64),
        _ => None,
    }
}

fn int_kwarg(kwargs: &[(String, SendValue)], name: &str) -> Option<u64> {
    kwargs
        .iter()
        .find(|(key, _)| key == name)
        .and_then(|(_, value)| match value {
            SendValue::Int(item) if *item >= 0 => Some(*item as u64),
            _ => None,
        })
}

fn float_kwarg(kwargs: &[(String, SendValue)], name: &str) -> Option<f64> {
    kwargs
        .iter()
        .find(|(key, _)| key == name)
        .and_then(|(_, value)| match value {
            SendValue::Float(bits) => Some(f64::from_bits(*bits)),
            SendValue::Int(item) => Some(*item as f64),
            _ => None,
        })
}

fn float_arg(args: &[SendValue], index: usize) -> Option<f64> {
    match args.get(index) {
        Some(SendValue::Float(bits)) => Some(f64::from_bits(*bits)),
        Some(SendValue::Int(value)) => Some(*value as f64),
        _ => None,
    }
}

fn bool_kwarg(kwargs: &[(String, SendValue)], name: &str) -> Option<bool> {
    kwargs
        .iter()
        .find(|(key, _)| key == name)
        .and_then(|(_, value)| match value {
            SendValue::Bool(item) => Some(*item),
            _ => None,
        })
}

pub fn last_json_line(outcome: &ProgramOutcome) -> Option<JsonValue> {
    outcome
        .output
        .iter()
        .rev()
        .find_map(|line| serde_json::from_str::<JsonValue>(line.trim()).ok())
}

pub fn output_value(value: &PyValue) -> JsonValue {
    serde_json::to_value(crate::interp::value_to_json(value).unwrap_or(JsonValue::Null))
        .unwrap_or(JsonValue::Null)
}

pub fn py_to_json(value: &PyValue) -> Result<JsonValue, String> {
    crate::interp::value_to_json(value).map_err(|error| format!("{error:?}"))
}

#[allow(dead_code)]
fn _pin(_: Arc<()>) {}
