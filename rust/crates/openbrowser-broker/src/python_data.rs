//! Converts a data folder made by the older Python broker. Each file is recognized by its own
//! format, so an interrupted conversion continues at the next start. The original files stay in
//! `before-upgrade`.

use crate::projects::ProjectRecord;
use crate::state_stores::{ThreadMessage, ThreadRecord};
use crate::store::{
    ensure_private_dir, new_id, now_ms, read_versioned, write_versioned, EventStore,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const KEPT: &str = "before-upgrade";
const RUN_INDEX: &str = "openbrowser-agent-runs-v2";

pub fn upgrade(data_dir: &Path, events: &EventStore) -> Result<(), String> {
    if !data_dir.join("threads.json").exists() {
        let threads = threads_in(events);
        if !threads.is_empty() {
            replace(data_dir, "threads.json", json!(threads))?;
        }
    }
    let saved = |name: &str| read_versioned(&data_dir.join(name)).map(|(_, data)| data);
    if let Some(Value::Array(paths)) = saved("projects.json")? {
        let paths = paths.iter().filter_map(Value::as_str);
        let projects: BTreeMap<String, ProjectRecord> =
            paths.map(project).map(|p| (p.id.clone(), p)).collect();
        replace(data_dir, "projects.json", json!(projects))?;
    }
    if let Some(Value::Array(automations)) = saved("automations.json")? {
        let automations = by_id(automations, "automation_id");
        replace(data_dir, "automations.json", automations)?;
    }
    if let Some(index) = saved("runs.json")?.filter(|data| data["schema"] == RUN_INDEX) {
        let runs = index["runs"].as_array().cloned().unwrap_or_default();
        let runs = runs
            .iter()
            .filter_map(|run| saved_run(data_dir, run["run_id"].as_str()?));
        replace(data_dir, "runs.json", by_id(runs.collect(), "run_id"))?;
    }
    // A saved process number can belong to another program by now, so old terminals are only
    // kept as a file.
    let is_python = |record: &Value| record.get("known_processes").is_some();
    if let Some(Value::Object(terminals)) = saved("terminals.json")? {
        if terminals.values().any(is_python) {
            replace(data_dir, "terminals.json", json!({}))?;
        }
    }
    Ok(())
}

fn replace(data_dir: &Path, name: &str, data: Value) -> Result<(), String> {
    let (path, kept) = (data_dir.join(name), data_dir.join(KEPT));
    if path.exists() && !kept.join(name).exists() {
        ensure_private_dir(&kept)?;
        let copied = fs::copy(&path, kept.join(name));
        copied.map_err(|e| format!("keep {}: {e}", path.display()))?;
    }
    write_versioned(&path, &data)
}

fn by_id(records: Vec<Value>, key: &str) -> Value {
    let with_id = records
        .into_iter()
        .filter_map(|record| Some((record[key].as_str()?.to_string(), record)));
    Value::Object(with_id.collect())
}

fn project(path: &str) -> ProjectRecord {
    let name = Path::new(path).file_name();
    ProjectRecord {
        id: new_id(),
        name: name.map_or("project".into(), |n| n.to_string_lossy().into_owned()),
        path: path.into(),
        branch: "main".into(),
        source_kind: "local_folder".into(),
        worktrees: Vec::new(),
        created_at_ms: now_ms(),
    }
}

fn saved_run(data_dir: &Path, run_id: &str) -> Option<Value> {
    let file = Path::new(run_id)
        .file_name()?
        .to_string_lossy()
        .into_owned();
    let path = data_dir.join("runs.d").join(format!("{file}.json"));
    let mut run = read_versioned(&path).ok()?.1?.get("run")?.clone();
    if !matches!(
        run["status"].as_str(),
        Some("completed" | "failed" | "stopped")
    ) {
        run["status"] = json!("failed");
        run["error"] = json!("OpenBrowser restarted before this run finished");
    }
    Some(run)
}

/// The Python broker saved threads only as events.
fn threads_in(events: &EventStore) -> BTreeMap<String, ThreadRecord> {
    let mut threads: BTreeMap<String, (Map<String, Value>, Vec<ThreadMessage>)> = BTreeMap::new();
    for event in events.iter_events(None) {
        let payload = &event["payload"];
        let id = payload["thread_id"].as_str().unwrap_or("");
        match event["event"].as_str().unwrap_or("") {
            "thread.created" => {
                let Some(thread) = payload["thread"].as_object() else {
                    continue;
                };
                if let Some(id) = thread.get("thread_id").and_then(Value::as_str) {
                    threads.insert(id.into(), (thread.clone(), Vec::new()));
                }
            }
            "thread.updated" => {
                if let (Some((thread, _)), Some(patch)) =
                    (threads.get_mut(id), payload["patch"].as_object())
                {
                    thread.extend(patch.clone());
                }
            }
            "thread.message" => {
                if let Some((thread, messages)) = threads.get_mut(id) {
                    let message = message(&payload["message"]);
                    thread.insert("updated_at_ms".into(), json!(message.created_at_ms));
                    messages.push(message);
                }
            }
            "thread.deleted" => {
                threads.remove(id);
            }
            _ => {}
        }
    }
    let records = threads.into_iter();
    records
        .map(|(id, (thread, messages))| (id.clone(), thread_record(id, &thread, messages)))
        .collect()
}

fn message(saved: &Value) -> ThreadMessage {
    let text = |key: &str| saved[key].as_str().unwrap_or("").to_string();
    ThreadMessage {
        message_id: text("message_id"),
        role: text("role"),
        kind: text("kind"),
        content: text("content"),
        created_at_ms: saved["ts"].as_i64().unwrap_or(0),
        metadata: saved["metadata"].clone(),
    }
}

fn thread_record(
    thread_id: String,
    saved: &Map<String, Value>,
    messages: Vec<ThreadMessage>,
) -> ThreadRecord {
    let text = |key: &str| {
        let value = saved.get(key).and_then(Value::as_str);
        value.filter(|text| !text.is_empty()).map(str::to_string)
    };
    let time = |key: &str| saved.get(key).and_then(Value::as_i64).unwrap_or(0);
    let is_true = |key: &str| saved.get(key) == Some(&Value::Bool(true));
    let status = if is_true("archived") {
        "archived".into()
    } else {
        text("status").unwrap_or_else(|| "active".into())
    };
    ThreadRecord {
        thread_id,
        title: text("title").unwrap_or_else(|| "New thread".into()),
        status,
        pinned: is_true("pinned"),
        draft: false,
        project: text("project"),
        branch: text("branch"),
        worktree: text("worktree"),
        harness_id: text("harness_id"),
        profile_id: text("profile_id"),
        model_id: text("model_id"),
        effort_id: text("effort_id"),
        permission_mode: text("permission_mode"),
        several_agents: is_true("several_agents"),
        pr_url: text("pr_url"),
        continues: None,
        messages,
        created_at_ms: time("created_at_ms"),
        updated_at_ms: time("updated_at_ms"),
    }
}
