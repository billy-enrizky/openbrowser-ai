//! Runs saved automations when they are due. A run starts an agent in a new thread. A saved
//! command creates an approval request instead, and no command starts before the user approves it.

use crate::schedule::{self, Due, Schedule};
use crate::server::{start_automation_run, AutomationRun, BrokerState};
use crate::state_stores::run_record_active;
use crate::store::{new_id, now_ms};
use crate::terminal::{check_program, TerminalManager};
use crate::zone;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

const CHECK_EVERY: Duration = Duration::from_secs(1);
const COMMAND_TIMEOUT_SECONDS: f64 = 300.0;
/// Runs that each automation remembers, newest first.
const HISTORY_LIMIT: usize = 20;
/// An unattended agent stops after one hour, the longest limit a run accepts.
pub const AGENT_RUN_TIMEOUT_SECONDS: f64 = 3600.0;
/// Saved automations that only know an interval run again this many seconds after the last run.
const DEFAULT_INTERVAL_SECONDS: i64 = 3600;
const MIN_INTERVAL_SECONDS: i64 = 5;
const MAX_INTERVAL_SECONDS: i64 = 31_536_000;

/// Reads saved automations. A run that was interrupted by the end of the broker may or may not
/// have finished, so it is marked and not repeated.
pub fn load(saved: Option<Value>) -> BTreeMap<String, Value> {
    let mut automations: BTreeMap<String, Value> = saved
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default();
    for automation in automations.values_mut() {
        if automation["run_state"] == "running" {
            automation["run_state"] = json!("in_doubt");
        }
    }
    automations
}

/// Checks what a person typed and returns the fields to save. `saved` is the automation that is
/// being changed, and nothing when a new one is made.
pub fn read_fields(
    input: &Map<String, Value>,
    saved: Option<&Value>,
) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    let creating = saved.is_none();
    if creating || input.contains_key("name") {
        let name: String = input
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .chars()
            .take(120)
            .collect();
        if name.is_empty() {
            return Err("Write a name for this automation.".into());
        }
        out.insert("name".into(), json!(name));
    }
    if let Some(prompt) = input.get("prompt") {
        let prompt: String = prompt.as_str().unwrap_or("").chars().take(10_000).collect();
        out.insert("prompt".into(), json!(prompt));
    }
    if let Some(argv) = input.get("argv") {
        if !argv.is_null() {
            let valid = argv.as_array().is_some_and(|items| {
                items
                    .iter()
                    .all(|item| item.as_str().is_some_and(|text| !text.is_empty()))
            });
            if !valid {
                return Err("argv must be a string array".into());
            }
        }
        out.insert("argv".into(), argv.clone());
    }
    if let Some(folder) = input.get("cwd") {
        let folder = folder.as_str().unwrap_or("").trim().to_string();
        if !folder.is_empty() && !Path::new(&folder).is_dir() {
            return Err(format!("That folder does not exist: {folder}"));
        }
        out.insert("cwd".into(), json!(folder));
    }
    for key in ["harness_id", "model_id", "effort_id"] {
        if let Some(value) = input.get(key) {
            let text = value.as_str().unwrap_or("").trim();
            if text.chars().count() > 120 {
                return Err(format!("{key} is too long."));
            }
            out.insert(
                key.into(),
                json!(Some(text).filter(|text| !text.is_empty())),
            );
        }
    }
    if let Some(flag) = input.get("can_change_files") {
        let flag = flag
            .as_bool()
            .ok_or("can_change_files must be true or false.")?;
        out.insert("can_change_files".into(), json!(flag));
    }
    if let Some(enabled) = input.get("enabled") {
        let enabled = enabled.as_bool().ok_or("enabled must be true or false.")?;
        out.insert("enabled".into(), json!(enabled));
    }
    if let Some(schedule) = input.get("schedule").filter(|value| !value.is_null()) {
        let schedule = Schedule::from_value(schedule)?;
        if let Schedule::Once { at_ms } = schedule {
            if at_ms <= now_ms() {
                return Err(
                    "That time has already passed. Choose a time that is still to come.".into(),
                );
            }
        }
        out.insert("schedule".into(), schedule.to_value());
        out.insert("interval_seconds".into(), Value::Null);
    } else if let Some(interval) = input
        .get("interval_seconds")
        .filter(|value| !value.is_null())
    {
        let seconds = interval
            .as_i64()
            .filter(|seconds| (MIN_INTERVAL_SECONDS..=MAX_INTERVAL_SECONDS).contains(seconds))
            .ok_or("interval_seconds must be between 5 and 31536000")?;
        out.insert("interval_seconds".into(), json!(seconds));
        out.insert("schedule".into(), Value::Null);
    } else if creating {
        out.insert("interval_seconds".into(), json!(DEFAULT_INTERVAL_SECONDS));
    }
    let has = |key: &str| {
        out.get(key)
            .or_else(|| saved.and_then(|saved| saved.get(key)))
            .is_some_and(|value| match value {
                Value::Null => false,
                Value::String(text) => !text.trim().is_empty(),
                Value::Array(items) => !items.is_empty(),
                _ => true,
            })
    };
    if !has("prompt") && !has("argv") {
        return Err("Write what the agent should do.".into());
    }
    Ok(out)
}

/// The next time after `now` that an automation runs. `None` when a one time run is over.
pub fn next_after(automation: &Value, now: i64) -> Option<i64> {
    match automation.get("schedule").filter(|value| !value.is_null()) {
        Some(saved) => {
            let schedule = Schedule::from_value(saved).ok()?;
            schedule::next_run(&schedule, now, &zone::offset_seconds)
        }
        None => {
            let seconds = automation["interval_seconds"]
                .as_i64()
                .unwrap_or(DEFAULT_INTERVAL_SECONDS);
            Some(now + seconds * 1000)
        }
    }
}

/// Sets the next run. A one time run that is over turns the automation off.
pub fn reschedule(automation: &mut Value, now: i64) {
    match next_after(automation, now) {
        Some(at) => automation["next_run_at_ms"] = json!(at),
        None => {
            automation["next_run_at_ms"] = Value::Null;
            automation["enabled"] = json!(false);
        }
    }
}

/// The automation with what happened to its recent runs, read from the run records.
pub fn with_results(automation: &Value, runs: &BTreeMap<String, Value>) -> Value {
    let mut out = automation.clone();
    let recent: Vec<Value> = automation["history"]
        .as_array()
        .map(|items| items.as_slice())
        .unwrap_or(&[])
        .iter()
        .map(|entry| {
            let run = entry["run_id"].as_str().and_then(|id| runs.get(id));
            let result = match run {
                None if entry["start_failed"] == true => "failed",
                None if entry["run_id"].is_null() => "waiting for approval",
                None => "gone",
                Some(run) if run_record_active(run) => "working",
                Some(run) => match run["status"].as_str().unwrap_or("") {
                    "completed" => "done",
                    "stopped" => "stopped",
                    _ => "failed",
                },
            };
            json!({
                "thread_id": entry["thread_id"],
                "run_id": entry["run_id"],
                "at_ms": entry["at_ms"],
                "result": result,
            })
        })
        .collect();
    out["last_result"] = recent
        .first()
        .map(|entry| entry["result"].clone())
        .unwrap_or(Value::Null);
    out["recent"] = json!(recent);
    out
}

pub async fn run_when_due(state: Arc<Mutex<BrokerState>>, terminals: Arc<Mutex<TerminalManager>>) {
    loop {
        tokio::time::sleep(CHECK_EVERY).await;
        let now = now_ms();
        let due: Vec<(String, bool)> = {
            let s = state.lock().await;
            s.domain
                .automations
                .iter()
                .filter(|(_, automation)| automation["enabled"] == true)
                .filter_map(|(id, automation)| {
                    let at = automation["next_run_at_ms"].as_i64()?;
                    let calendar = !automation["schedule"].is_null();
                    match schedule::due(at, now) {
                        Due::NotYet => None,
                        Due::Run => Some((id.clone(), false)),
                        // Only a calendar schedule drops a run that is too old. An interval runs.
                        Due::Skip if calendar => Some((id.clone(), true)),
                        Due::Skip => Some((id.clone(), false)),
                    }
                })
                .collect()
        };
        for (id, too_old) in due {
            if too_old {
                skip(&state, &id).await;
            } else {
                let _ = run(&state, &terminals, &id, false).await;
            }
        }
    }
}

/// The computer slept through this run for more than the limit: it waits for the next one.
async fn skip(state: &Arc<Mutex<BrokerState>>, automation_id: &str) {
    update(
        state,
        automation_id,
        json!({"last_skipped_at_ms": now_ms()}),
    )
    .await;
}

/// Starts one run. `manual` is true when a person pressed "Run now".
pub async fn run(
    state: &Arc<Mutex<BrokerState>>,
    terminals: &Arc<Mutex<TerminalManager>>,
    automation_id: &str,
    manual: bool,
) -> Result<(), String> {
    // An unanswered prompt must not pile up run after run and fill every approval slot.
    let waiting = {
        let tm = terminals.lock().await;
        tm.approvals.values().any(|request| {
            request.status == "pending"
                && request
                    .provenance
                    .get("automation_id")
                    .and_then(Value::as_str)
                    == Some(automation_id)
        })
    };
    // An agent that is still working on the last run is not started a second time.
    let working = {
        let s = state.lock().await;
        s.domain
            .automations
            .get(automation_id)
            .and_then(|automation| automation["history"][0]["run_id"].as_str())
            .and_then(|run_id| s.domain.runs.get(run_id))
            .is_some_and(run_record_active)
    };
    if waiting || working {
        update(state, automation_id, json!({})).await;
        return if manual {
            Err(if working {
                "The agent is still working on the last run.".into()
            } else {
                "Answer the question about the last run first.".into()
            })
        } else {
            Ok(())
        };
    }
    let started = now_ms();
    // The next time is saved before anything happens, so a crash cannot repeat this run.
    let changes = json!({
        "last_run_at_ms": started,
        "run_id": new_id(),
        "run_slot_ms": started,
        "run_state": "running",
        "last_error": Value::Null,
    });
    let Some(automation) = update(state, automation_id, changes).await else {
        return Err("This automation is gone.".into());
    };
    let result = create_work(state, terminals, automation_id, &automation).await;
    let (run_state, error) = match &result {
        Ok(()) => ("completed", Value::Null),
        Err(message) => ("failed", json!(message)),
    };
    update(
        state,
        automation_id,
        json!({"run_state": run_state, "last_error": error}),
    )
    .await;
    result
}

/// Saves `changes` and moves the next run to its next time. Returns nothing when the automation
/// was deleted or could not be saved.
async fn update(
    state: &Arc<Mutex<BrokerState>>,
    automation_id: &str,
    changes: Value,
) -> Option<Value> {
    let mut s = state.lock().await;
    let automation = s.domain.automations.get_mut(automation_id)?;
    for (key, value) in changes.as_object()? {
        automation[key] = value.clone();
    }
    reschedule(automation, now_ms());
    let automation = automation.clone();
    s.domain.save_automations().ok()?;
    Some(automation)
}

/// Remembers a run at the front of the list of the automation.
async fn remember(
    state: &Arc<Mutex<BrokerState>>,
    automation_id: &str,
    thread_id: &str,
    run_id: Option<&str>,
    start_failed: bool,
) {
    let mut s = state.lock().await;
    let Some(automation) = s.domain.automations.get_mut(automation_id) else {
        return;
    };
    let mut history: Vec<Value> = automation["history"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    history.insert(
        0,
        json!({
            "thread_id": thread_id,
            "run_id": run_id,
            "at_ms": now_ms(),
            "start_failed": start_failed,
        }),
    );
    history.truncate(HISTORY_LIMIT);
    automation["history"] = json!(history);
    let _ = s.domain.save_automations();
}

async fn create_work(
    state: &Arc<Mutex<BrokerState>>,
    terminals: &Arc<Mutex<TerminalManager>>,
    automation_id: &str,
    automation: &Value,
) -> Result<(), String> {
    let argv: Vec<String> = serde_json::from_value(automation["argv"].clone()).unwrap_or_default();
    if argv.is_empty() {
        start_agent(state, terminals, automation_id, automation).await
    } else {
        ask_for_command(state, terminals, automation_id, automation, argv).await
    }
}

/// Makes the thread of a run and starts the agent in it, with no page connected.
async fn start_agent(
    state: &Arc<Mutex<BrokerState>>,
    terminals: &Arc<Mutex<TerminalManager>>,
    automation_id: &str,
    automation: &Value,
) -> Result<(), String> {
    let text = |key: &str| automation[key].as_str().unwrap_or("").to_string();
    let optional = |key: &str| Some(text(key)).filter(|value| !value.is_empty());
    let folder = optional("cwd");
    let permission_mode = if automation["can_change_files"] == true {
        "auto-accept-edits"
    } else {
        "supervised"
    };
    let thread_id = {
        let mut s = state.lock().await;
        let thread = s.threads.create(&json!({
            "title": text("name"),
            "project": &folder,
            "permission_mode": permission_mode,
        }))?;
        s.emit_event("thread.created", json!(thread))?;
        thread.thread_id
    };
    let started = start_automation_run(
        state.clone(),
        terminals.clone(),
        AutomationRun {
            thread_id: thread_id.clone(),
            prompt: text("prompt"),
            harness_id: optional("harness_id"),
            model_id: optional("model_id"),
            effort_id: optional("effort_id"),
            permission_mode: permission_mode.to_string(),
            cwd: folder,
            automation_id: automation_id.to_string(),
        },
    )
    .await;
    match started {
        Ok(run) => {
            let run_id = run["run_id"].as_str().map(str::to_string);
            remember(state, automation_id, &thread_id, run_id.as_deref(), false).await;
            let fired = json!({
                "automation_id": automation_id,
                "thread_id": thread_id,
                "run_id": run_id,
                "request_id": Value::Null,
                "requires_approval": false,
            });
            state.lock().await.emit_event("automation.fired", fired)?;
            Ok(())
        }
        Err((_, message)) => {
            // The thread stays, and it says why nothing ran.
            remember(state, automation_id, &thread_id, None, true).await;
            let mut s = state.lock().await;
            let redactor = s.redactor.clone();
            let note = format!("This automation could not start. {message}");
            if let Ok(message) = s.threads.append_message(
                &thread_id,
                "assistant",
                "chat",
                &note,
                json!({}),
                &redactor,
            ) {
                let event = json!({"thread_id": thread_id, "message": message});
                let _ = s.emit_event("thread.message", event);
            }
            Err(message)
        }
    }
}

/// A saved command: a thread with the prompt, and an approval request for the command.
async fn ask_for_command(
    state: &Arc<Mutex<BrokerState>>,
    terminals: &Arc<Mutex<TerminalManager>>,
    automation_id: &str,
    automation: &Value,
    argv: Vec<String>,
) -> Result<(), String> {
    let text = |key: &str| automation[key].as_str().unwrap_or("").to_string();
    let (cwd, prompt) = (text("cwd"), text("prompt"));
    let thread_id = {
        let mut s = state.lock().await;
        let thread = s.threads.create(&json!({
            "title": format!("Automation: {}", text("name")),
            "project": Some(&cwd).filter(|path| !path.is_empty()),
            "permission_mode": "supervised",
        }))?;
        s.emit_event("thread.created", json!(thread))?;
        let id = thread.thread_id;
        if !prompt.is_empty() {
            let redactor = s.redactor.clone();
            let message = s.threads.append_message(
                &id,
                "user",
                "automation",
                &prompt,
                json!({}),
                &redactor,
            )?;
            let event = json!({"thread_id": id, "message": message});
            s.emit_event("thread.message", event)?;
        }
        id
    };
    let folder = if cwd.is_empty() {
        let current = std::env::current_dir().map_err(|e| e.to_string())?;
        current.to_string_lossy().into_owned()
    } else {
        cwd
    };
    let path = state.lock().await.shell_env.resolved_path();
    check_program(&argv[0], &path)?;
    let request = terminals.lock().await.request_command(
        argv,
        folder,
        Vec::new(),
        "supervised".into(),
        json!({"kind": "automation", "automation_id": automation_id}),
        COMMAND_TIMEOUT_SECONDS,
        Some(thread_id.clone()),
    )?;
    remember(state, automation_id, &thread_id, None, false).await;
    let mut s = state.lock().await;
    s.emit_event("approval.requested", json!(request))?;
    let fired = json!({
        "automation_id": automation_id,
        "thread_id": thread_id,
        "request_id": request.request_id,
        "requires_approval": true,
    });
    s.emit_event("automation.fired", fired)?;
    Ok(())
}
