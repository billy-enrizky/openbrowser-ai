//! Runs saved automations when they are due. A run creates a thread and, for a command, an
//! approval request. No command starts before the user approves it.

use crate::server::BrokerState;
use crate::store::{new_id, now_ms};
use crate::terminal::{check_program, TerminalManager};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

const CHECK_EVERY: Duration = Duration::from_secs(1);
const COMMAND_TIMEOUT_SECONDS: f64 = 300.0;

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

pub async fn run_when_due(state: Arc<Mutex<BrokerState>>, terminals: Arc<Mutex<TerminalManager>>) {
    loop {
        tokio::time::sleep(CHECK_EVERY).await;
        let now = now_ms();
        let due: Vec<String> = {
            let s = state.lock().await;
            let automations = s.domain.automations.iter();
            automations
                .filter(|(_, automation)| {
                    automation["enabled"] == true
                        && automation["next_run_at_ms"].as_i64().unwrap_or(0) <= now
                })
                .map(|(id, _)| id.clone())
                .collect()
        };
        for id in due {
            run(&state, &terminals, &id).await;
        }
    }
}

async fn run(
    state: &Arc<Mutex<BrokerState>>,
    terminals: &Arc<Mutex<TerminalManager>>,
    automation_id: &str,
) {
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
    if waiting {
        update(state, automation_id, json!({})).await;
        return;
    }
    let started = now_ms();
    // The next time is saved before anything happens, so a crash cannot repeat this run.
    let changes = json!({
        "last_run_at_ms": started,
        "run_id": new_id(),
        "run_slot_ms": started,
        "run_state": "running",
    });
    let Some(automation) = update(state, automation_id, changes).await else {
        return;
    };
    let result = create_work(state, terminals, automation_id, &automation).await;
    let run_state = if result.is_ok() {
        "completed"
    } else {
        "failed"
    };
    update(state, automation_id, json!({"run_state": run_state})).await;
}

/// Saves `changes` and moves the next run one interval into the future. Returns nothing when the
/// automation was deleted or could not be saved.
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
    let interval = automation["interval_seconds"].as_i64().unwrap_or(3600);
    automation["next_run_at_ms"] = json!(now_ms() + interval * 1000);
    let automation = automation.clone();
    s.domain.save_automations().ok()?;
    Some(automation)
}

async fn create_work(
    state: &Arc<Mutex<BrokerState>>,
    terminals: &Arc<Mutex<TerminalManager>>,
    automation_id: &str,
    automation: &Value,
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
    let argv: Vec<String> = serde_json::from_value(automation["argv"].clone()).unwrap_or_default();
    let request = if argv.is_empty() {
        None
    } else {
        let folder = if cwd.is_empty() {
            let current = std::env::current_dir().map_err(|e| e.to_string())?;
            current.to_string_lossy().into_owned()
        } else {
            cwd
        };
        let path = state.lock().await.shell_env.resolved_path();
        check_program(&argv[0], &path)?;
        Some(terminals.lock().await.request_command(
            argv,
            folder,
            Vec::new(),
            "supervised".into(),
            json!({"kind": "automation", "automation_id": automation_id}),
            COMMAND_TIMEOUT_SECONDS,
            Some(thread_id.clone()),
        )?)
    };
    let mut s = state.lock().await;
    if let Some(request) = &request {
        s.emit_event("approval.requested", json!(request))?;
    }
    let fired = json!({
        "automation_id": automation_id,
        "thread_id": thread_id,
        "request_id": request.as_ref().map(|request| &request.request_id),
        "requires_approval": request.is_some(),
    });
    s.emit_event("automation.fired", fired)?;
    Ok(())
}
