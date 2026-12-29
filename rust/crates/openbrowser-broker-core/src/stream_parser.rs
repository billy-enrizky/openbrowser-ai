use serde_json::{json, Map, Value};
use std::collections::HashMap;

pub const MAX_RUN_ASSISTANT_CHARS: usize = 131_072;
pub const MAX_RUN_ASSISTANT_BYTES: usize = 262_144;
pub const MAX_RUN_ASSISTANT_JSON_BYTES: usize = 262_144;
pub const MAX_RUN_TOOLS: usize = 200;
pub const MAX_RUN_SUBAGENTS: usize = 64;
pub const MAX_RUN_TOOLS_JSON_BYTES: usize = 128 * 1024;
pub const MAX_RUN_SUBAGENTS_JSON_BYTES: usize = 32 * 1024;
const MAX_ERROR_TEXT_BYTES: usize = 16 * 1024;
pub const MAX_PARSER_BUFFER_CHARS: usize = 65_536;
pub const MAX_PARSER_JSON_LINE_CHARS: usize = MAX_RUN_ASSISTANT_JSON_BYTES * 2;
pub const MAX_PARSER_TRACKED_TOOLS: usize = 512;
pub const MAX_PARSER_TRACKED_PARTS: usize = 512;
pub const MAX_PARSER_TOOL_INPUT_CHARS: usize = 8_192;
pub const MAX_TOOL_SUMMARY_CHARS: usize = 500;
pub const MAX_TOOL_SUMMARY_JSON_BYTES: usize = 1_024;
pub const MAX_SUBAGENT_NAME_CHARS: usize = 80;
pub const MAX_SUBAGENT_TASK_CHARS: usize = 500;
pub const MAX_SUBAGENT_SUMMARY_CHARS: usize = 500;
pub const MAX_SUBAGENT_MODEL_CHARS: usize = 120;
pub const MAX_SUBAGENT_HARNESS_CHARS: usize = 80;
pub const MAX_SUBAGENT_STEPS: usize = 24;
pub const MAX_SUBAGENT_STEP_TEXT_CHARS: usize = 2_000;
pub const MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS: usize = 500;
pub const MAX_SUBAGENT_STEP_TOOL_CALLS: usize = 8;
pub const MAX_RUN_SUBAGENT_STEPS_JSON_BYTES: usize = 12 * 1024;

#[derive(Debug, Clone)]
struct ToolState {
    name: String,
    summary: String,
}

pub fn json_char_bytes(ch: char) -> usize {
    match ch {
        '"' | '\\' => 2,
        c if (c as u32) < 0x20 => match c {
            '\u{8}' | '\t' | '\n' | '\u{c}' | '\r' => 2,
            _ => 6,
        },
        c => c.len_utf8(),
    }
}

pub fn json_string_bytes(text: &str) -> usize {
    text.chars().map(json_char_bytes).sum()
}

pub fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    text.chars().take(limit).collect()
}

pub fn tail_chars(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    if count <= limit {
        return text.to_string();
    }
    text.chars().skip(count - limit).collect()
}

pub fn bounded_json_text(value: &str, max_chars: usize, max_json_bytes: usize) -> String {
    let text = truncate_chars(value, max_chars);
    if json_string_bytes(&text) <= max_json_bytes {
        return text;
    }
    let mut out = String::new();
    let mut used = 0usize;
    for ch in text.chars() {
        let size = json_char_bytes(ch);
        if used + size > max_json_bytes {
            break;
        }
        out.push(ch);
        used += size;
    }
    out
}

fn trim_map<K: Eq + std::hash::Hash + Clone, V>(map: &mut HashMap<K, V>, limit: usize) {
    while map.len() > limit {
        let Some(key) = map.keys().next().cloned() else {
            break;
        };
        map.remove(&key);
    }
}

fn value_to_opt_string(value: Option<&Value>) -> Option<String> {
    match value {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => Some(other.to_string()),
    }
}

fn plain_value_string(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

fn json_summary(value: &Value, limit: usize) -> String {
    match value {
        Value::String(s) => truncate_chars(s, limit),
        other => {
            let serialized = serde_json::to_string(other).unwrap_or_else(|_| other.to_string());
            truncate_chars(&serialized, limit)
        }
    }
}

fn tool_summary(tool: &Value) -> String {
    let Some(obj) = tool.as_object() else {
        return json_summary(tool, MAX_TOOL_SUMMARY_CHARS);
    };
    if let Some(command) = obj.get("command").and_then(Value::as_str) {
        return truncate_chars(command, MAX_TOOL_SUMMARY_CHARS);
    }
    if let Some(input) = obj.get("input").and_then(Value::as_object) {
        for key in [
            "command",
            "description",
            "path",
            "file_path",
            "query",
            "pattern",
        ] {
            if let Some(value) = input.get(key).and_then(Value::as_str) {
                if !value.is_empty() {
                    return truncate_chars(value, MAX_TOOL_SUMMARY_CHARS);
                }
            }
        }
    }
    for key in ["description", "summary", "title"] {
        if let Some(value) = obj.get(key).and_then(Value::as_str) {
            if !value.is_empty() {
                return truncate_chars(value, MAX_TOOL_SUMMARY_CHARS);
            }
        }
    }
    let input = match obj.get("input") {
        Some(Value::Null) | None => tool,
        Some(value) => value,
    };
    json_summary(input, MAX_TOOL_SUMMARY_CHARS)
}

fn tool_result_summary(content: &Value) -> String {
    if let Some(items) = content.as_array() {
        let mut parts: Vec<String> = Vec::new();
        for item in items {
            match item {
                Value::String(s) => parts.push(s.clone()),
                Value::Object(obj) if obj.get("type").and_then(Value::as_str) == Some("text") => {
                    if let Some(text) = obj.get("text").and_then(Value::as_str) {
                        parts.push(text.to_string());
                    }
                }
                _ => {}
            }
        }
        return truncate_chars(&parts.join("\n"), MAX_TOOL_SUMMARY_CHARS);
    }
    match content {
        Value::Null => String::new(),
        Value::String(s) => truncate_chars(s, MAX_TOOL_SUMMARY_CHARS),
        other => truncate_chars(&other.to_string(), MAX_TOOL_SUMMARY_CHARS),
    }
}

pub fn normalise_subagent_status(value: Option<&Value>) -> Option<&'static str> {
    let raw = plain_value_string(value);
    let key = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match key.as_str() {
        "" => None,
        "pending" | "pending_init" | "init" | "starting" => Some("starting"),
        "in_progress" | "started" | "running" | "working" => Some("working"),
        "completed" | "complete" | "done" => Some("completed"),
        "failed" | "errored" | "error" => Some("failed"),
        "interrupted" | "cancelled" | "canceled" => Some("interrupted"),
        "stopped" | "shutdown" | "not_found" => Some("stopped"),
        _ => None,
    }
}

fn normalise_collab_tool(value: &str) -> String {
    let text = value.trim();
    let mapped = match text {
        "spawnAgent" => "spawn_agent",
        "sendInput" => "send_input",
        "sendMessage" => "send_message",
        "followupTask" => "followup_task",
        "interruptAgent" => "interrupt_agent",
        "listAgents" => "list_agents",
        "resumeAgent" => "resume_agent",
        "closeAgent" => "close_agent",
        other => other,
    };
    let result = if mapped != text {
        mapped.to_string()
    } else {
        text.replace('-', "_").to_ascii_lowercase()
    };
    let result = if result.is_empty() {
        "collab".to_string()
    } else {
        result
    };
    truncate_chars(&result, 60)
}

fn is_timestamp_tracing_log(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 24 {
        return false;
    }
    let is_iso_prefix = bytes[0..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'-'
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(u8::is_ascii_digit)
        && bytes[10] == b'T'
        && bytes[11..13].iter().all(u8::is_ascii_digit)
        && bytes[13] == b':'
        && bytes[14..16].iter().all(u8::is_ascii_digit)
        && bytes[16] == b':'
        && bytes[17..19].iter().all(u8::is_ascii_digit);
    if !is_iso_prefix {
        return false;
    }
    let Some(ws_idx) = trimmed.find(char::is_whitespace) else {
        return false;
    };
    let rest = trimmed[ws_idx..].trim_start();
    let Some(level) = rest.split_whitespace().next() else {
        return false;
    };
    matches!(level, "TRACE" | "DEBUG" | "INFO" | "WARN" | "ERROR")
}

pub fn is_harness_stderr_noise(harness_id: &str, line: &str) -> bool {
    if !matches!(harness_id, "codex" | "claude-code" | "opencode") {
        return false;
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.starts_with("Reading additional input from stdin.") {
        return true;
    }
    is_timestamp_tracing_log(trimmed)
}

/// True for a line that is meant to be a JSON event, so it must never become assistant text.
fn looks_like_json_line(line: &str) -> bool {
    matches!(line.trim_start().chars().next(), Some('{') | Some('['))
}

/// Collects what an agent writes to its error stream, without its log lines. It explains a failure.
#[derive(Default)]
pub struct ErrorText {
    line: String,
    kept: String,
}

impl ErrorText {
    pub fn push(&mut self, harness_id: &str, text: &str) {
        for piece in text.split_inclusive('\n') {
            self.line += piece;
            if piece.ends_with('\n') || self.line.len() > MAX_ERROR_TEXT_BYTES {
                self.end_line(harness_id);
            }
        }
    }

    pub fn finish(&mut self, harness_id: &str) -> String {
        self.end_line(harness_id);
        std::mem::take(&mut self.kept)
    }

    fn end_line(&mut self, harness_id: &str) {
        let line = std::mem::take(&mut self.line);
        if self.kept.len() < MAX_ERROR_TEXT_BYTES && !is_harness_stderr_noise(harness_id, &line) {
            self.kept += &line;
        }
    }
}

pub struct HarnessStreamParser {
    harness_id: String,
    buffer: String,
    parts: HashMap<String, String>,
    anonymous_parts: usize,
    tool_states: HashMap<String, ToolState>,
    tool_input_json: HashMap<String, String>,
    stream_tool_indices: HashMap<i64, String>,
    subagent_names: HashMap<String, String>,
    subagent_calls: HashMap<String, String>,
    subagent_last_message: HashMap<String, String>,
    subagent_counter: usize,
    saw_text: bool,
    /// True after an error that a completed turn has not answered yet.
    saw_error: bool,
    saw_stream_delta: bool,
    /// True while the rest of an oversized JSON line is being skipped up to its newline.
    discarding_json_line: bool,
}

impl HarnessStreamParser {
    pub fn new(harness_id: &str) -> Self {
        Self {
            harness_id: harness_id.to_string(),
            buffer: String::new(),
            parts: HashMap::new(),
            anonymous_parts: 0,
            tool_states: HashMap::new(),
            tool_input_json: HashMap::new(),
            stream_tool_indices: HashMap::new(),
            subagent_names: HashMap::new(),
            subagent_calls: HashMap::new(),
            subagent_last_message: HashMap::new(),
            subagent_counter: 0,
            saw_text: false,
            saw_error: false,
            saw_stream_delta: false,
            discarding_json_line: false,
        }
    }

    fn buffer_limit(&self) -> usize {
        let candidate = self.buffer.trim_start();
        if candidate.is_empty() || looks_like_json_line(candidate) {
            return MAX_PARSER_JSON_LINE_CHARS;
        }
        MAX_PARSER_BUFFER_CHARS
    }

    pub fn feed(&mut self, text: &str) -> Vec<Value> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut events = Vec::new();
        let mut incoming = text;
        if self.discarding_json_line {
            // The rest of an oversized JSON event is control data, never assistant text.
            let Some(pos) = incoming.find('\n') else {
                return events;
            };
            self.discarding_json_line = false;
            incoming = &incoming[pos + 1..];
            if incoming.is_empty() {
                return events;
            }
        }
        self.buffer.push_str(incoming);
        while let Some(pos) = self.buffer.find('\n') {
            let line: String = self.buffer.drain(..=pos).collect();
            let line = line.trim_end_matches('\n').trim_end_matches('\r');
            if looks_like_json_line(line) && line.chars().count() > MAX_PARSER_JSON_LINE_CHARS {
                // A JSON event over the assembly limit is dropped, never spilled as text.
                continue;
            }
            events.extend(self.parse_line(line));
        }
        if self.buffer.chars().count() > self.buffer_limit() {
            let buffered = std::mem::take(&mut self.buffer);
            if looks_like_json_line(&buffered) {
                self.discarding_json_line = true;
            } else {
                events.extend(self.delta_str(&buffered));
            }
        }
        events
    }

    pub fn flush(&mut self) -> Vec<Value> {
        if self.discarding_json_line {
            self.discarding_json_line = false;
            self.buffer.clear();
            return Vec::new();
        }
        if self.buffer.is_empty() {
            return Vec::new();
        }
        let buffered = std::mem::take(&mut self.buffer);
        let line = buffered.trim_end_matches('\r');
        if looks_like_json_line(line) && line.chars().count() > MAX_PARSER_JSON_LINE_CHARS {
            return Vec::new();
        }
        self.parse_line(line)
    }

    fn parse_line(&mut self, line: &str) -> Vec<Value> {
        if line.trim().is_empty() {
            return Vec::new();
        }
        let event: Value = match serde_json::from_str::<Value>(line) {
            Ok(value) if value.is_object() => value,
            _ => {
                if is_harness_stderr_noise(&self.harness_id, line) {
                    return Vec::new();
                }
                if looks_like_json_line(line) {
                    // A line that looks like JSON is harness control data. An unreadable
                    // one is dropped instead of leaking raw JSON into the answer.
                    return Vec::new();
                }
                self.saw_text = true;
                return vec![json!({"type": "delta", "text": format!("{line}\n")})];
            }
        };
        match self.harness_id.as_str() {
            "codex" => self.parse_codex(&event),
            "claude-code" => self.parse_claude(&event),
            "opencode" => self.parse_opencode(&event),
            _ => self.parse_generic(&event),
        }
    }

    fn delta_str(&mut self, text: &str) -> Vec<Value> {
        if text.is_empty() {
            return Vec::new();
        }
        self.saw_text = true;
        vec![json!({"type": "delta", "text": text})]
    }

    fn delta_value(&mut self, value: Option<&Value>) -> Vec<Value> {
        match value {
            Some(Value::String(text)) => self.delta_str(text),
            _ => Vec::new(),
        }
    }

    fn tool(
        &mut self,
        name: &str,
        status: &str,
        call_id: Option<&str>,
        summary: &str,
    ) -> Vec<Value> {
        let mut normalized_name = truncate_chars(if name.is_empty() { "tool" } else { name }, 100);
        let normalized_status = match status {
            "started" | "completed" | "failed" => status,
            _ => "completed",
        }
        .to_string();
        let mut normalized_summary = truncate_chars(summary, MAX_TOOL_SUMMARY_CHARS);
        let normalized_call_id = call_id
            .filter(|value| !value.is_empty())
            .map(|value| truncate_chars(value, 120));
        if let Some(cid) = normalized_call_id.as_ref() {
            if let Some(existing) = self.tool_states.get(cid) {
                if normalized_name == "tool" && !existing.name.is_empty() {
                    normalized_name = existing.name.clone();
                }
                if normalized_summary.is_empty() && !existing.summary.is_empty() {
                    normalized_summary = existing.summary.clone();
                }
                if normalized_status == "started"
                    && existing.name == normalized_name
                    && existing.summary == normalized_summary
                {
                    return Vec::new();
                }
            }
            self.tool_states.insert(
                cid.clone(),
                ToolState {
                    name: normalized_name.clone(),
                    summary: normalized_summary.clone(),
                },
            );
            trim_map(&mut self.tool_states, MAX_PARSER_TRACKED_TOOLS);
        }
        vec![json!({
            "type": "tool",
            "name": normalized_name,
            "status": normalized_status,
            "call_id": normalized_call_id,
            "summary": normalized_summary
        })]
    }

    fn remember_tool_input(&mut self, call_id: &str, partial_json: &str) {
        if partial_json.is_empty() {
            return;
        }
        let previous = self
            .tool_input_json
            .get(call_id)
            .map(String::as_str)
            .unwrap_or("");
        let combined = format!("{previous}{partial_json}");
        let bounded = tail_chars(&combined, MAX_PARSER_TOOL_INPUT_CHARS);
        self.tool_input_json.insert(call_id.to_string(), bounded);
        trim_map(&mut self.tool_input_json, MAX_PARSER_TRACKED_TOOLS);
    }

    fn next_subagent_name(&mut self, agent_id: &str) -> String {
        if let Some(existing) = self.subagent_names.get(agent_id) {
            return existing.clone();
        }
        self.subagent_counter += 1;
        let name = format!("worker-{}", self.subagent_counter);
        self.subagent_names
            .insert(agent_id.to_string(), name.clone());
        trim_map(&mut self.subagent_names, MAX_PARSER_TRACKED_TOOLS);
        name
    }

    #[allow(clippy::too_many_arguments)]
    fn subagent(
        &mut self,
        agent_id: Option<String>,
        name: Option<String>,
        action: Option<String>,
        call_id: Option<String>,
        status: Option<&str>,
        task: Option<String>,
        summary: Option<String>,
        model_id: Option<String>,
        harness_id: Option<String>,
    ) -> Vec<Value> {
        let normalized_agent_id = agent_id.unwrap_or_default().trim().to_string();
        if normalized_agent_id.is_empty() {
            return Vec::new();
        }
        let normalized_agent_id = truncate_chars(&normalized_agent_id, 160);
        let candidate_name = truncate_chars(
            name.as_deref().unwrap_or("").trim(),
            MAX_SUBAGENT_NAME_CHARS,
        );
        let normalized_name = if candidate_name.is_empty() {
            self.next_subagent_name(&normalized_agent_id)
        } else {
            candidate_name
        };
        self.subagent_names
            .insert(normalized_agent_id.clone(), normalized_name.clone());
        trim_map(&mut self.subagent_names, MAX_PARSER_TRACKED_TOOLS);
        let normalized_status = status
            .and_then(|value| normalise_subagent_status(Some(&Value::String(value.to_string()))));
        let action_norm = normalise_collab_tool(action.as_deref().unwrap_or("collab"));
        let call_id = call_id.map(|value| truncate_chars(&value, 200));
        let task = task.map(|value| truncate_chars(&value, 1_000));
        let summary = summary.map(|value| truncate_chars(&value, 1_000));
        let model_id = model_id
            .filter(|value| !value.is_empty())
            .map(|value| truncate_chars(&value, MAX_SUBAGENT_MODEL_CHARS));
        let harness_id = harness_id
            .filter(|value| !value.is_empty())
            .map(|value| truncate_chars(&value, MAX_SUBAGENT_HARNESS_CHARS));
        vec![json!({
            "type": "subagent",
            "agent_id": normalized_agent_id,
            "name": normalized_name,
            "action": action_norm,
            "call_id": call_id,
            "status": normalized_status,
            "task": task,
            "summary": summary,
            "model_id": model_id,
            "harness_id": harness_id,
        })]
    }

    fn subagent_step(
        &mut self,
        agent_id: &str,
        step_type: &str,
        status: Option<&str>,
        text: Option<String>,
        tool_calls: Vec<Value>,
    ) -> Vec<Value> {
        let normalized_agent_id = truncate_chars(agent_id.trim(), 160);
        if normalized_agent_id.is_empty() {
            return Vec::new();
        }
        let text = text
            .filter(|value| !value.trim().is_empty())
            .map(|value| truncate_chars(&value, MAX_SUBAGENT_STEP_TEXT_CHARS));
        let tool_calls: Vec<Value> = tool_calls
            .into_iter()
            .filter_map(|call| call.as_object().cloned())
            .take(MAX_SUBAGENT_STEP_TOOL_CALLS)
            .map(|call| {
                let name = call.get("name").and_then(Value::as_str).unwrap_or("tool");
                let input = call.get("input").and_then(Value::as_str).unwrap_or("");
                json!({
                    "name": truncate_chars(name, 100),
                    "input": truncate_chars(input, MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS),
                })
            })
            .collect();
        if text.is_none() && tool_calls.is_empty() {
            return Vec::new();
        }
        vec![json!({
            "type": "subagent_step",
            "agent_id": normalized_agent_id,
            "step_type": step_type,
            "status": status,
            "text": text,
            "tool_calls": tool_calls,
        })]
    }

    fn parse_collab_item(
        &mut self,
        event: &Map<String, Value>,
        item: &Map<String, Value>,
        item_kind: &str,
    ) -> Vec<Value> {
        let call_id = value_to_opt_string(item.get("id").or_else(|| event.get("id")));
        let tool_source = item
            .get("tool")
            .and_then(Value::as_str)
            .or_else(|| item.get("name").and_then(Value::as_str))
            .unwrap_or("collab");
        let tool = normalise_collab_tool(tool_source);
        let raw_tool_status = item
            .get("status")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                if item_kind == "item.started" {
                    "in_progress".to_string()
                } else {
                    "completed".to_string()
                }
            });
        let tool_status = normalise_subagent_status(Some(&Value::String(raw_tool_status.clone())))
            .unwrap_or("working")
            .to_string();

        let mut receiver_ids: Vec<String> = Vec::new();
        if let Some(values) = item.get("receiver_thread_ids").and_then(Value::as_array) {
            for value in values {
                if let Some(id) = value.as_str() {
                    if !id.is_empty()
                        && !receiver_ids.iter().any(|existing| existing == id)
                        && receiver_ids.len() < 32
                    {
                        receiver_ids.push(id.to_string());
                    }
                }
            }
        }
        let mut receiver_names: HashMap<String, String> = HashMap::new();
        if let Some(values) = item.get("receiver_agents").and_then(Value::as_array) {
            for receiver in values {
                let Some(obj) = receiver.as_object() else {
                    continue;
                };
                let thread_id = obj.get("thread_id").and_then(Value::as_str);
                let nickname = obj
                    .get("agent_nickname")
                    .and_then(Value::as_str)
                    .or_else(|| obj.get("name").and_then(Value::as_str));
                if let Some(tid) = thread_id {
                    if tid.is_empty() {
                        continue;
                    }
                    if !receiver_ids.iter().any(|existing| existing == tid)
                        && receiver_ids.len() < 32
                    {
                        receiver_ids.push(tid.to_string());
                    }
                    if let Some(nick) = nickname {
                        if !nick.trim().is_empty() {
                            receiver_names.insert(
                                tid.to_string(),
                                truncate_chars(nick.trim(), MAX_SUBAGENT_NAME_CHARS),
                            );
                        }
                    }
                }
            }
        }
        if receiver_ids.is_empty() {
            return Vec::new();
        }
        let agents_states = item.get("agents_states").and_then(Value::as_object);
        let prompt = value_to_opt_string(item.get("prompt"));
        let model_id = value_to_opt_string(item.get("model"));
        let harness_id =
            value_to_opt_string(item.get("harness_id").or_else(|| item.get("harness")));
        let mut events = Vec::new();
        for agent_id in receiver_ids {
            let raw_state = agents_states.and_then(|states| states.get(&agent_id));
            let mut state_status: Option<String> = None;
            let mut state_message: Option<String> = None;
            if let Some(state) = raw_state {
                if let Some(obj) = state.as_object() {
                    state_status = normalise_subagent_status(obj.get("status")).map(str::to_string);
                    if let Some(message) = obj.get("message").and_then(Value::as_str) {
                        state_message = Some(message.to_string());
                    }
                } else if let Some(text) = state.as_str() {
                    state_status =
                        normalise_subagent_status(Some(&Value::String(text.to_string())))
                            .map(str::to_string);
                }
            }
            let status: Option<String> = if let Some(value) = state_status {
                Some(value)
            } else if tool_status == "failed" {
                Some("failed".into())
            } else if tool_status == "interrupted" {
                Some("interrupted".into())
            } else if tool == "close_agent" && tool_status == "completed" {
                Some("completed".into())
            } else if tool == "spawn_agent" {
                Some(
                    if ["in_progress", "started", "pending_init"]
                        .contains(&raw_tool_status.as_str())
                    {
                        "starting".into()
                    } else {
                        "working".into()
                    },
                )
            } else if tool == "resume_agent" {
                Some(
                    if ["in_progress", "started"].contains(&raw_tool_status.as_str()) {
                        "starting".into()
                    } else {
                        "working".into()
                    },
                )
            } else if ["send_input", "send_message", "followup_task"].contains(&tool.as_str())
                && tool_status == "working"
            {
                Some("working".into())
            } else {
                None
            };
            let task = if ["spawn_agent", "resume_agent", "followup_task"].contains(&tool.as_str())
            {
                prompt.clone()
            } else {
                None
            };
            let state_text = state_message.clone();
            let mut summary = state_message;
            if summary.is_none() && ["send_input", "send_message"].contains(&tool.as_str()) {
                summary = prompt.clone();
            }
            events.extend(self.subagent(
                Some(agent_id.clone()),
                receiver_names.get(&agent_id).cloned(),
                Some(tool.clone()),
                call_id.clone(),
                status.as_deref(),
                task,
                summary,
                model_id.clone(),
                harness_id.clone(),
            ));
            if let Some(message) = state_text {
                let trimmed = message.trim();
                let unchanged = self
                    .subagent_last_message
                    .get(&agent_id)
                    .map(String::as_str)
                    == Some(trimmed);
                if !trimmed.is_empty() && !unchanged {
                    self.subagent_last_message
                        .insert(agent_id.clone(), trimmed.to_string());
                    trim_map(&mut self.subagent_last_message, MAX_PARSER_TRACKED_TOOLS);
                    events.extend(self.subagent_step(
                        &agent_id,
                        "status",
                        status.as_deref(),
                        Some(trimmed.to_string()),
                        Vec::new(),
                    ));
                }
            }
        }
        events
    }

    fn parse_codex(&mut self, event: &Value) -> Vec<Value> {
        let Some(obj) = event.as_object() else {
            return Vec::new();
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "thread.started" {
            return match obj.get("thread_id").and_then(Value::as_str) {
                Some(session_id) => vec![json!({"type": "session", "session_id": session_id})],
                None => Vec::new(),
            };
        }
        if kind == "item.started" || kind == "item.completed" {
            let Some(item) = obj.get("item").and_then(Value::as_object) else {
                return Vec::new();
            };
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            if [
                "collab_tool_call",
                "collab_agent_tool_call",
                "CollabAgentToolCall",
            ]
            .contains(&item_type)
            {
                return self.parse_collab_item(obj, item, kind);
            }
            if item_type == "agent_message" && kind == "item.completed" {
                return self.delta_value(item.get("text"));
            }
            if item_type == "reasoning" || item_type == "todo_list" {
                return Vec::new();
            }
            if item_type == "error"
                && item.get("severity").and_then(Value::as_str) == Some("warning")
            {
                return Vec::new();
            }
            if !item_type.is_empty() {
                let mut status = if kind == "item.completed" {
                    "completed"
                } else {
                    "started"
                };
                if status == "completed" {
                    if let Some(code) = item.get("exit_code").and_then(Value::as_i64) {
                        if code != 0 {
                            status = "failed";
                        }
                    }
                }
                let name = if item_type == "command_execution" {
                    "shell"
                } else {
                    item_type
                };
                let call_id = value_to_opt_string(item.get("id"));
                let summary = tool_summary(&Value::Object(item.clone()));
                return self.tool(name, status, call_id.as_deref(), &summary);
            }
            return Vec::new();
        }
        if kind == "turn.completed" {
            // Codex reports a lost connection as an error and then goes on with its answer.
            let recovered = std::mem::take(&mut self.saw_error);
            let mut events: Vec<Value> = recovered
                .then(|| json!({"type": "recovered"}))
                .into_iter()
                .collect();
            if let Some(usage) = obj.get("usage").filter(|usage| usage.is_object()) {
                events.push(json!({"type": "usage", "usage": usage}));
            }
            return events;
        }
        if kind == "turn.failed" || kind == "error" {
            self.saw_error = true;
            let message = obj
                .get("error")
                .and_then(Value::as_object)
                .and_then(|error| error.get("message"))
                .and_then(Value::as_str)
                .or_else(|| obj.get("message").and_then(Value::as_str))
                .unwrap_or(kind);
            return vec![json!({"type": "error", "message": message})];
        }
        Vec::new()
    }

    fn parse_content_blocks(
        &mut self,
        blocks: Option<&Value>,
        record_tools: bool,
        text_only_when_no_stream: bool,
    ) -> Vec<Value> {
        let mut events = Vec::new();
        let Some(blocks) = blocks.and_then(Value::as_array) else {
            return events;
        };
        for block in blocks {
            let Some(obj) = block.as_object() else {
                continue;
            };
            let block_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
            if block_type == "text" {
                if !text_only_when_no_stream || !self.saw_stream_delta {
                    let text = obj.get("text").cloned();
                    events.extend(self.delta_value(text.as_ref()));
                }
            } else if block_type == "tool_use" && record_tools {
                let call_id = value_to_opt_string(obj.get("id"));
                let input_value = obj.get("input").cloned().unwrap_or(Value::Null);
                let tool_name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("tool")
                    .to_string();
                if let Some(cid) = call_id.as_ref() {
                    let lower = tool_name.to_lowercase();
                    if ["task", "agent", "subagent", "delegate"].contains(&lower.as_str()) {
                        let input_map = input_value.as_object();
                        let worker_name = input_map.and_then(|map| {
                            map.get("description")
                                .and_then(Value::as_str)
                                .or_else(|| map.get("subagent_type").and_then(Value::as_str))
                                .or_else(|| map.get("name").and_then(Value::as_str))
                        });
                        let worker_task = input_map.and_then(|map| {
                            map.get("prompt")
                                .and_then(Value::as_str)
                                .or_else(|| map.get("description").and_then(Value::as_str))
                        });
                        self.subagent_calls.insert(cid.clone(), cid.clone());
                        trim_map(&mut self.subagent_calls, MAX_PARSER_TRACKED_TOOLS);
                        events.extend(self.subagent(
                            Some(cid.clone()),
                            worker_name.map(str::to_string),
                            Some("spawn_agent".into()),
                            Some(cid.clone()),
                            Some("starting"),
                            worker_task.map(str::to_string),
                            None,
                            None,
                            None,
                        ));
                        continue;
                    }
                }
                let summary = if let Some(cid) = call_id.as_ref() {
                    let empty_input = input_value.as_object().map(Map::is_empty).unwrap_or(false);
                    if empty_input {
                        self.tool_input_json
                            .get(cid)
                            .map(|stored| {
                                json_summary(&Value::String(stored.clone()), MAX_TOOL_SUMMARY_CHARS)
                            })
                            .unwrap_or_default()
                    } else {
                        tool_summary(block)
                    }
                } else {
                    tool_summary(block)
                };
                events.extend(self.tool(&tool_name, "started", call_id.as_deref(), &summary));
            } else if block_type == "tool_result" {
                let call_id = value_to_opt_string(obj.get("tool_use_id"));
                let is_error = obj.get("is_error").and_then(Value::as_bool) == Some(true);
                if let Some(cid) = call_id.as_ref() {
                    if self.subagent_calls.contains_key(cid) {
                        let name = self.subagent_names.get(cid).cloned();
                        events.extend(self.subagent(
                            Some(cid.clone()),
                            name,
                            Some("worker_result".into()),
                            Some(cid.clone()),
                            Some(if is_error { "failed" } else { "completed" }),
                            None,
                            Some(tool_result_summary(
                                obj.get("content").unwrap_or(&Value::Null),
                            )),
                            None,
                            None,
                        ));
                        continue;
                    }
                }
                let known_name = call_id
                    .as_ref()
                    .and_then(|cid| self.tool_states.get(cid))
                    .map(|state| state.name.clone())
                    .unwrap_or_else(|| "tool".into());
                events.extend(self.tool(
                    &known_name,
                    if is_error { "failed" } else { "completed" },
                    call_id.as_deref(),
                    &tool_result_summary(obj.get("content").unwrap_or(&Value::Null)),
                ));
            }
        }
        events
    }

    fn claude_child_id(obj: &Map<String, Value>) -> Option<String> {
        obj.get("parent_tool_use_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    }

    fn parse_claude_child(
        &mut self,
        parent_id: &str,
        kind: &str,
        obj: &Map<String, Value>,
    ) -> Vec<Value> {
        let blocks = obj
            .get("message")
            .and_then(Value::as_object)
            .and_then(|message| message.get("content"))
            .and_then(Value::as_array);
        let Some(blocks) = blocks else {
            return Vec::new();
        };
        if kind == "assistant" {
            let mut text_parts: Vec<String> = Vec::new();
            let mut tool_calls: Vec<Value> = Vec::new();
            for block in blocks {
                let Some(block) = block.as_object() else {
                    continue;
                };
                match block.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => {
                        if let Some(text) = block.get("text").and_then(Value::as_str) {
                            if !text.trim().is_empty() {
                                text_parts.push(text.to_string());
                            }
                        }
                    }
                    "tool_use" => {
                        let name = block.get("name").and_then(Value::as_str).unwrap_or("tool");
                        let input = json_summary(
                            block.get("input").unwrap_or(&Value::Null),
                            MAX_SUBAGENT_STEP_TOOL_INPUT_CHARS,
                        );
                        tool_calls.push(json!({"name": name, "input": input}));
                    }
                    _ => {}
                }
            }
            let text = if text_parts.is_empty() {
                None
            } else {
                Some(text_parts.join("\n"))
            };
            return self.subagent_step(parent_id, "assistant", None, text, tool_calls);
        }
        if kind == "user" {
            let mut events = Vec::new();
            for block in blocks {
                let Some(block) = block.as_object() else {
                    continue;
                };
                if block.get("type").and_then(Value::as_str) != Some("tool_result") {
                    continue;
                }
                let is_error = block.get("is_error").and_then(Value::as_bool) == Some(true);
                let text = tool_result_summary(block.get("content").unwrap_or(&Value::Null));
                events.extend(self.subagent_step(
                    parent_id,
                    "tool_result",
                    Some(if is_error { "failed" } else { "completed" }),
                    Some(text),
                    Vec::new(),
                ));
            }
            return events;
        }
        Vec::new()
    }

    fn parse_claude(&mut self, event: &Value) -> Vec<Value> {
        let Some(obj) = event.as_object() else {
            return Vec::new();
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if let Some(parent_id) = Self::claude_child_id(obj) {
            if kind == "stream_event" {
                return Vec::new();
            }
            if kind == "assistant" || kind == "user" {
                return self.parse_claude_child(&parent_id, kind, obj);
            }
        }
        if kind == "system" {
            return match obj.get("session_id").and_then(Value::as_str) {
                Some(session_id) => vec![json!({"type": "session", "session_id": session_id})],
                None => Vec::new(),
            };
        }
        if kind == "stream_event" {
            let Some(inner) = obj.get("event").and_then(Value::as_object) else {
                return Vec::new();
            };
            let inner_type = inner.get("type").and_then(Value::as_str).unwrap_or("");
            if inner_type == "content_block_delta" {
                let Some(delta) = inner.get("delta").and_then(Value::as_object) else {
                    return Vec::new();
                };
                let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
                if delta_type == "text_delta" {
                    self.saw_stream_delta = true;
                    return self.delta_value(delta.get("text"));
                }
                if delta_type == "input_json_delta" {
                    let index = inner.get("index").and_then(Value::as_i64);
                    let call_id = index
                        .and_then(|i| self.stream_tool_indices.get(&i))
                        .cloned();
                    if let (Some(cid), Some(partial)) =
                        (call_id, delta.get("partial_json").and_then(Value::as_str))
                    {
                        self.remember_tool_input(&cid, partial);
                    }
                }
                return Vec::new();
            }
            if inner_type == "content_block_start" {
                let Some(block) = inner.get("content_block").and_then(Value::as_object) else {
                    return Vec::new();
                };
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    let call_id = value_to_opt_string(block.get("id"));
                    if let (Some(index), Some(cid)) =
                        (inner.get("index").and_then(Value::as_i64), call_id.as_ref())
                    {
                        self.stream_tool_indices.insert(index, cid.clone());
                        trim_map(&mut self.stream_tool_indices, MAX_PARSER_TRACKED_TOOLS);
                    }
                    let tool_name = block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("tool")
                        .to_string();
                    if let Some(cid) = call_id.as_ref() {
                        let lower = tool_name.to_lowercase();
                        if ["task", "agent", "subagent", "delegate"].contains(&lower.as_str()) {
                            let input_map = block.get("input").and_then(Value::as_object);
                            let worker_name = input_map.and_then(|map| {
                                map.get("description")
                                    .and_then(Value::as_str)
                                    .or_else(|| map.get("subagent_type").and_then(Value::as_str))
                                    .or_else(|| map.get("name").and_then(Value::as_str))
                            });
                            let worker_task = input_map.and_then(|map| {
                                map.get("prompt")
                                    .and_then(Value::as_str)
                                    .or_else(|| map.get("description").and_then(Value::as_str))
                            });
                            self.subagent_calls.insert(cid.clone(), cid.clone());
                            trim_map(&mut self.subagent_calls, MAX_PARSER_TRACKED_TOOLS);
                            return self.subagent(
                                Some(cid.clone()),
                                worker_name.map(str::to_string),
                                Some("spawn_agent".into()),
                                Some(cid.clone()),
                                Some("starting"),
                                worker_task.map(str::to_string),
                                None,
                                None,
                                None,
                            );
                        }
                    }
                    return self.tool(
                        &tool_name,
                        "started",
                        call_id.as_deref(),
                        &tool_summary(&Value::Object(block.clone())),
                    );
                }
            }
            return Vec::new();
        }
        if kind == "assistant" {
            let blocks = obj
                .get("message")
                .and_then(Value::as_object)
                .and_then(|message| message.get("content"));
            return self.parse_content_blocks(blocks, true, true);
        }
        if kind == "user" {
            let blocks = obj
                .get("message")
                .and_then(Value::as_object)
                .and_then(|message| message.get("content"));
            return self.parse_content_blocks(blocks, false, false);
        }
        if kind == "result" {
            let mut events = Vec::new();
            let subtype = obj
                .get("subtype")
                .and_then(Value::as_str)
                .unwrap_or("success");
            if subtype != "success" {
                let message = obj.get("result").and_then(Value::as_str).unwrap_or(subtype);
                events.push(json!({"type": "error", "message": truncate_chars(message, 1_000)}));
            } else if !self.saw_text {
                if let Some(result) = obj.get("result").and_then(Value::as_str) {
                    events.extend(self.delta_str(result));
                }
            }
            if let Some(usage) = obj.get("usage") {
                if usage.is_object() {
                    let mut payload = json!({"type": "usage", "usage": usage});
                    if let Some(cost) = obj.get("total_cost_usd") {
                        if !cost.is_null() {
                            payload["cost_usd"] = cost.clone();
                        }
                    }
                    events.push(payload);
                }
            }
            if let Some(session_id) = obj.get("session_id").and_then(Value::as_str) {
                events.push(json!({"type": "session", "session_id": session_id}));
            }
            return events;
        }
        Vec::new()
    }

    fn parse_opencode(&mut self, event: &Value) -> Vec<Value> {
        let Some(obj) = event.as_object() else {
            return Vec::new();
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "step_start" {
            return Vec::new();
        }
        if kind == "text" {
            let Some(part) = obj.get("part").and_then(Value::as_object) else {
                return Vec::new();
            };
            let Some(text) = part.get("text").and_then(Value::as_str) else {
                return Vec::new();
            };
            let part_id = match part.get("id") {
                Some(Value::Null) | None => {
                    let id = format!("anonymous-{}", self.anonymous_parts);
                    self.anonymous_parts += 1;
                    id
                }
                Some(Value::String(id)) => id.clone(),
                Some(other) => other.to_string(),
            };
            let previous = self.parts.get(&part_id).cloned().unwrap_or_default();
            let delta = if !previous.is_empty() && text.starts_with(&previous) {
                &text[previous.len()..]
            } else {
                text
            };
            self.parts.insert(part_id, text.to_string());
            trim_map(&mut self.parts, MAX_PARSER_TRACKED_PARTS);
            return self.delta_str(delta);
        }
        if kind == "tool_use" || kind == "tool" || kind == "tool_call" {
            let part = obj.get("part").and_then(Value::as_object);
            let tool_obj = match obj.get("tool") {
                Some(Value::Object(map)) => map.clone(),
                _ => part.cloned().unwrap_or_default(),
            };
            let state = match obj.get("state") {
                Some(Value::Object(map)) => map.clone(),
                _ => part
                    .and_then(|p| p.get("state"))
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default(),
            };
            let raw_status = state
                .get("status")
                .and_then(Value::as_str)
                .or_else(|| obj.get("status").and_then(Value::as_str))
                .unwrap_or("completed");
            let status = match raw_status {
                "pending" | "running" | "in_progress" => "started",
                "error" | "errored" => "failed",
                _ => "completed",
            };
            let call_id = obj
                .get("id")
                .filter(|value| !value.is_null())
                .or_else(|| part.and_then(|p| p.get("id")))
                .or_else(|| obj.get("call_id"))
                .map(|value| plain_value_string(Some(value)));
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| part.and_then(|p| p.get("tool")).and_then(Value::as_str))
                .or_else(|| tool_obj.get("name").and_then(Value::as_str))
                .unwrap_or("tool")
                .to_string();
            let summary_obj = json!({
                "command": obj.get("command").cloned().unwrap_or(Value::Null),
                "input": state.get("input").cloned().unwrap_or_else(|| Value::Object(tool_obj.clone())),
            });
            return self.tool(
                &name,
                status,
                call_id.as_deref(),
                &tool_summary(&summary_obj),
            );
        }
        if kind == "step_finish" || kind == "usage" {
            let usage = obj
                .get("usage")
                .filter(|value| value.is_object())
                .or_else(|| {
                    obj.get("part").and_then(Value::as_object).and_then(|part| {
                        part.get("tokens")
                            .filter(|value| value.is_object())
                            .or_else(|| part.get("usage"))
                    })
                });
            return match usage {
                Some(usage) => vec![json!({"type": "usage", "usage": usage})],
                None => Vec::new(),
            };
        }
        if kind == "error" {
            let error = obj.get("error").and_then(Value::as_object);
            let data = error
                .and_then(|error| error.get("data"))
                .and_then(Value::as_object);
            let message = data
                .and_then(|data| data.get("message"))
                .and_then(Value::as_str)
                .or_else(|| {
                    error
                        .and_then(|error| error.get("message"))
                        .and_then(Value::as_str)
                })
                .or_else(|| {
                    error
                        .and_then(|error| error.get("name"))
                        .and_then(Value::as_str)
                })
                .unwrap_or("OpenCode reported an error");
            return vec![json!({"type": "error", "message": truncate_chars(message, 1_000)})];
        }
        Vec::new()
    }

    fn parse_generic(&mut self, event: &Value) -> Vec<Value> {
        let Some(obj) = event.as_object() else {
            return Vec::new();
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if [
            "subagent",
            "worker",
            "subagent.updated",
            "worker.updated",
            "subagent.started",
            "worker.started",
        ]
        .contains(&kind)
        {
            let default_status = if kind.ends_with(".started") {
                Some("starting")
            } else {
                None
            };
            let agent_id = obj
                .get("agent_id")
                .or_else(|| obj.get("thread_id"))
                .or_else(|| obj.get("id"))
                .or_else(|| obj.get("call_id"))
                .and_then(|value| value_to_opt_string(Some(value)));
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| obj.get("agent_nickname").and_then(Value::as_str))
                .map(str::to_string);
            let action = obj
                .get("action")
                .and_then(Value::as_str)
                .or_else(|| obj.get("tool").and_then(Value::as_str))
                .map(str::to_string);
            let call_id = obj
                .get("call_id")
                .or_else(|| obj.get("id"))
                .and_then(|value| value_to_opt_string(Some(value)));
            let status = obj.get("status").and_then(Value::as_str).or(default_status);
            let task = obj
                .get("task")
                .or_else(|| obj.get("prompt"))
                .and_then(|value| value_to_opt_string(Some(value)));
            let summary = obj
                .get("summary")
                .or_else(|| obj.get("message"))
                .and_then(|value| value_to_opt_string(Some(value)));
            let model_id = obj
                .get("model_id")
                .or_else(|| obj.get("model"))
                .and_then(|value| value_to_opt_string(Some(value)));
            let harness_id = obj
                .get("harness_id")
                .or_else(|| obj.get("harness"))
                .and_then(|value| value_to_opt_string(Some(value)));
            return self.subagent(
                agent_id, name, action, call_id, status, task, summary, model_id, harness_id,
            );
        }
        if kind == "system" || kind == "init" {
            let session_id = obj
                .get("session_id")
                .or_else(|| obj.get("thread_id"))
                .and_then(Value::as_str);
            return match session_id {
                Some(session_id) => vec![json!({"type": "session", "session_id": session_id})],
                None => Vec::new(),
            };
        }
        if kind == "stream_event" {
            return self.parse_claude(event);
        }
        if kind == "content_block_delta" || kind == "text_delta" {
            let text = obj
                .get("delta")
                .and_then(Value::as_object)
                .and_then(|delta| delta.get("text"))
                .or_else(|| obj.get("text"));
            return self.delta_value(text);
        }
        if kind == "text" || kind == "delta" || kind == "message" {
            let mut text = obj.get("text").or_else(|| obj.get("delta"));
            if let Some(Value::Object(map)) = text {
                text = map.get("text");
            }
            if let Some(Value::String(value)) = text {
                return self.delta_str(value);
            }
            let part_text = obj
                .get("part")
                .and_then(Value::as_object)
                .and_then(|part| part.get("text"));
            return self.delta_value(part_text);
        }
        if kind == "assistant" || kind == "message_delta" {
            let message = obj.get("message").and_then(Value::as_object);
            if let Some(blocks) = message.and_then(|message| message.get("content")) {
                return self.parse_content_blocks(Some(blocks), true, true);
            }
            let text = obj
                .get("text")
                .or_else(|| message.and_then(|message| message.get("text")));
            return self.delta_value(text);
        }
        if ["tool_use", "tool_call", "tool_result", "tool"].contains(&kind) {
            let call_id = obj
                .get("id")
                .or_else(|| obj.get("tool_use_id"))
                .or_else(|| obj.get("call_id"))
                .and_then(|value| value_to_opt_string(Some(value)));
            let raw_status = obj
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or_else(|| {
                    if obj.get("is_error").and_then(Value::as_bool) == Some(true) {
                        "failed"
                    } else {
                        "completed"
                    }
                });
            let status = match raw_status {
                "pending" | "running" | "in_progress" => "started",
                "started" | "completed" | "failed" => raw_status,
                _ => "completed",
            };
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| obj.get("tool").and_then(Value::as_str))
                .unwrap_or("tool");
            return self.tool(name, status, call_id.as_deref(), &tool_summary(event));
        }
        if kind == "result" || kind == "finished" {
            let mut events = Vec::new();
            if !self.saw_text {
                if let Some(result) = obj.get("result").and_then(Value::as_str) {
                    events.extend(self.delta_str(result));
                }
            }
            if let Some(usage) = obj.get("usage") {
                if usage.is_object() {
                    let mut payload = json!({"type": "usage", "usage": usage});
                    if let Some(cost) = obj.get("total_cost_usd") {
                        if !cost.is_null() {
                            payload["cost_usd"] = cost.clone();
                        }
                    }
                    events.push(payload);
                }
            }
            if let Some(session_id) = obj.get("session_id").and_then(Value::as_str) {
                events.push(json!({"type": "session", "session_id": session_id}));
            }
            return events;
        }
        if kind == "error" || kind == "failed" {
            let error = obj.get("error").and_then(Value::as_object);
            let message = error
                .and_then(|error| error.get("message"))
                .and_then(Value::as_str)
                .or_else(|| obj.get("message").and_then(Value::as_str))
                .unwrap_or("Harness reported an error");
            return vec![json!({"type": "error", "message": truncate_chars(message, 1_000)})];
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_claude_task_becomes_a_worker() {
        let mut parser = HarnessStreamParser::new("claude-code");
        let started = json!({"type": "assistant", "message": {"content": [{
            "type": "tool_use", "id": "task-1", "name": "Task",
            "input": {"description": "promo-tests", "prompt": "Add tests for EU promo codes"},
        }]}});
        let completed = json!({"type": "user", "message": {"content": [{
            "type": "tool_result", "tool_use_id": "task-1",
            "content": [{"type": "text", "text": "Tests passed"}],
        }]}});
        let events = parser.feed(&format!("{started}\n{completed}\n"));
        let workers: Vec<&Value> = events.iter().filter(|e| e["type"] == "subagent").collect();
        assert_eq!(workers.len(), 2, "{events:?}");
        assert_eq!(workers[0]["agent_id"], "task-1");
        assert_eq!(workers[0]["name"], "promo-tests");
        assert_eq!(workers[0]["status"], "starting");
        assert_eq!(workers[0]["task"], "Add tests for EU promo codes");
        assert_eq!(workers[1]["status"], "completed");
        assert_eq!(workers[1]["summary"], "Tests passed");
    }

    #[test]
    fn text_that_is_no_json_is_shown_as_it_is() {
        let mut parser = HarnessStreamParser::new("codex");
        let events = parser.feed("malformed output\n");
        assert_eq!(
            events,
            [json!({"type": "delta", "text": "malformed output\n"})]
        );
        let long = "x".repeat(70_000);
        assert_eq!(parser.feed(&long), [json!({"type": "delta", "text": long})]);
    }

    #[test]
    fn error_text_keeps_messages_and_drops_log_lines_at_every_split() {
        let text = "Reading additional input from stdin...\n2026-01-01T00:00:00.1Z  WARN log line\nError: no credit\nlast";
        for cut in 0..=text.len() {
            let mut error = ErrorText::default();
            error.push("codex", &text[..cut]);
            error.push("codex", &text[cut..]);
            assert_eq!(error.finish("codex"), "Error: no credit\nlast", "{cut}");
        }
    }

    #[test]
    fn codex_stream_emits_text_tools_usage_and_session() {
        let mut parser = HarnessStreamParser::new("codex");
        let events = parser.feed(concat!(
            "{\"type\":\"thread.started\",\"thread_id\":\"sess-1\"}\n",
            "{\"type\":\"item.started\",\"item\":{\"id\":\"call-1\",\"type\":\"command_execution\",\"command\":\"echo hi\"}}\n",
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"call-1\",\"type\":\"command_execution\",\"command\":\"echo hi\",\"exit_code\":0}}\n",
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"msg-1\",\"type\":\"agent_message\",\"text\":\"hello\"}}\n",
            "{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":12,\"output_tokens\":8}}\n"
        ));
        let kinds: Vec<&str> = events
            .iter()
            .map(|event| event["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, vec!["session", "tool", "tool", "delta", "usage"]);
        assert_eq!(events[3]["text"], "hello");
        assert_eq!(events[4]["usage"]["input_tokens"], 12);
    }

    #[test]
    fn non_json_lines_pass_through_and_buffer_overflow_flushes() {
        let mut parser = HarnessStreamParser::new("codex");
        let events = parser.feed("plain text\n");
        assert_eq!(events[0]["type"], "delta");
        assert_eq!(events[0]["text"], "plain text\n");

        let huge = "x".repeat(MAX_PARSER_BUFFER_CHARS + 1);
        let events = parser.feed(&huge);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["type"], "delta");
        assert_eq!(
            events[0]["text"].as_str().unwrap().len(),
            MAX_PARSER_BUFFER_CHARS + 1
        );
    }

    #[test]
    fn chunked_long_json_line_reassembles_and_raw_spill_stays_bounded() {
        let text = "x".repeat(140_000);
        let line = json!({
            "type": "item.completed",
            "item": {"id": "msg-large", "type": "agent_message", "text": text}
        })
        .to_string();
        let mut parser = HarnessStreamParser::new("codex");
        let mut events = Vec::new();
        for chunk in line.as_bytes().chunks(60_000) {
            events.extend(parser.feed(std::str::from_utf8(chunk).unwrap()));
        }
        events.extend(parser.feed("\n"));
        let deltas: Vec<&str> = events
            .iter()
            .filter(|event| event["type"] == "delta")
            .map(|event| event["text"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, vec![text.as_str()]);
        assert!(parser.buffer.is_empty());

        let mut plain = HarnessStreamParser::new("codex");
        assert!(plain.feed(&"x".repeat(MAX_PARSER_BUFFER_CHARS)).is_empty());
        let spill = plain.feed("x");
        assert_eq!(spill.len(), 1);
        assert_eq!(
            spill[0]["text"].as_str().unwrap().len(),
            MAX_PARSER_BUFFER_CHARS + 1
        );

        let oversized = json!({
            "type": "item.completed",
            "item": {
                "id": "msg-huge",
                "type": "agent_message",
                "text": "y".repeat(MAX_PARSER_JSON_LINE_CHARS + 5_000)
            }
        })
        .to_string();
        let mut bounded = HarnessStreamParser::new("codex");
        let mut emitted = 0usize;
        for chunk in oversized.as_bytes().chunks(65_536) {
            let events = bounded.feed(std::str::from_utf8(chunk).unwrap());
            assert!(bounded.buffer.chars().count() <= MAX_PARSER_JSON_LINE_CHARS);
            emitted += events
                .iter()
                .map(|event| event["text"].as_str().map(str::len).unwrap_or(0))
                .sum::<usize>();
        }
        for event in bounded.feed("\n") {
            emitted += event["text"].as_str().map(str::len).unwrap_or(0);
        }
        assert_eq!(
            emitted, 0,
            "an oversized JSON event must never become assistant text"
        );
        assert!(bounded.buffer.is_empty());
        assert!(!bounded.discarding_json_line);
        let after = bounded.feed(
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"m2\",\"type\":\"agent_message\",\"text\":\"safe answer\"}}\n",
        );
        assert_eq!(said(&after), "safe answer");
    }

    #[test]
    fn oversized_codex_command_execution_never_leaks_raw_json_into_the_answer() {
        let huge_output = "z".repeat(MAX_PARSER_JSON_LINE_CHARS + 10_000);
        let oversized = json!({
            "type": "item.completed",
            "item": {
                "id": "item_18",
                "type": "command_execution",
                "command": "grep -R tab: ~/.codex",
                "aggregated_output": huge_output,
                "exit_code": 0
            }
        })
        .to_string();
        let mut parser = HarnessStreamParser::new("codex");
        let mut events = parser.feed(concat!(
            "{\"type\":\"thread.started\",\"thread_id\":\"sess-raw\"}\n",
            "{\"type\":\"item.started\",\"item\":{\"id\":\"item_18\",\"type\":\"command_execution\",\"command\":\"grep -R tab: ~/.codex\"}}\n"
        ));
        for chunk in oversized.as_bytes().chunks(60_000) {
            events.extend(parser.feed(std::str::from_utf8(chunk).unwrap()));
        }
        events.extend(parser.feed("\n"));
        events.extend(parser.feed(concat!(
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"msg-1\",\"type\":\"agent_message\",\"text\":\"Here is the tab.\"}}\n",
            "{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":5,\"output_tokens\":2}}\n"
        )));
        let deltas: String = events
            .iter()
            .filter(|event| event["type"] == "delta")
            .map(|event| event["text"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(deltas, "Here is the tab.");
        assert!(!deltas.contains("command_execution"));
        assert!(!deltas.contains("aggregated_output"));
        assert!(events
            .iter()
            .any(|event| event["type"] == "tool" && event["call_id"] == "item_18"));
        assert!(events.iter().any(|event| event["type"] == "usage"));
        assert!(parser.buffer.is_empty());
    }

    #[test]
    fn malformed_json_like_lines_are_dropped_not_shown_as_text() {
        for line in [
            "{\"type\":\"item.completed\",\"broken\n",
            "[1,2,3]\n",
            "   {not json}\n",
        ] {
            let mut parser = HarnessStreamParser::new("codex");
            let events = parser.feed(line);
            assert!(
                events.iter().all(|event| event["type"] != "delta"),
                "raw JSON leaked for {line:?}: {events:?}"
            );
            let next = parser.feed(
                "{\"type\":\"item.completed\",\"item\":{\"id\":\"m\",\"type\":\"agent_message\",\"text\":\"ok\"}}\n",
            );
            assert_eq!(said(&next), "ok");
        }
    }

    #[test]
    fn claude_stream_events_assistant_and_result_parse() {
        let mut parser = HarnessStreamParser::new("claude-code");
        let events = parser.feed(concat!(
            "{\"type\":\"system\",\"session_id\":\"claude-1\"}\n",
            "{\"type\":\"stream_event\",\"event\":{\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hel\"}}}\n",
            "{\"type\":\"stream_event\",\"event\":{\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}}\n",
            "{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"hello\"}]}}\n",
            "{\"type\":\"result\",\"subtype\":\"success\",\"usage\":{\"input_tokens\":3,\"output_tokens\":4}}\n"
        ));
        let deltas: Vec<&str> = events
            .iter()
            .filter(|event| event["type"] == "delta")
            .map(|event| event["text"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, vec!["hel", "lo"]);
        assert!(events.iter().any(|event| event["type"] == "usage"));
        assert!(events.iter().any(|event| event["type"] == "session"));
    }

    fn read(agent: &str, lines: &[Value]) -> Vec<Value> {
        let mut parser = HarnessStreamParser::new(agent);
        let mut events = Vec::new();
        for line in lines {
            events.extend(parser.feed(&format!("{line}\n")));
        }
        events
    }

    fn of_type<'a>(events: &'a [Value], kind: &str) -> Vec<&'a Value> {
        events
            .iter()
            .filter(|event| event["type"] == kind)
            .collect()
    }

    fn said(events: &[Value]) -> String {
        let texts = of_type(events, "delta");
        texts
            .iter()
            .map(|event| event["text"].as_str().unwrap())
            .collect()
    }

    #[test]
    fn a_claude_tool_keeps_its_name_and_input_until_it_ends() {
        let delta = |delta: Value| json!({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0, "delta": delta}});
        let tool = json!({"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {}});
        let start = json!({"type": "content_block_start", "index": 0, "content_block": tool});
        let events = read(
            "claude-code",
            &[
                json!({"type": "system", "subtype": "init", "session_id": "s-tool"}),
                json!({"type": "stream_event", "event": start}),
                delta(json!({"type": "input_json_delta", "partial_json": "{\"command\": \"echo"})),
                delta(json!({"type": "input_json_delta", "partial_json": " hi\"}"})),
                json!({"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {"command": "echo hi"}},
                ]}}),
                json!({"type": "user", "message": {"content": [
                    {"type": "tool_result", "tool_use_id": "tool-1", "content": [{"type": "text", "text": "hi"}]},
                ]}}),
            ],
        );
        let tools = of_type(&events, "tool");
        assert!(tools.iter().all(|tool| tool["name"] == "Bash"), "{tools:?}");
        let started = |tool: &&Value| {
            tool["status"] == "started" && tool["summary"].as_str().unwrap().contains("echo hi")
        };
        assert!(tools.iter().any(started), "{tools:?}");
        let last = tools.last().unwrap();
        assert_eq!(
            (&last["status"], &last["summary"]),
            (&json!("completed"), &json!("hi"))
        );
    }

    #[test]
    fn claude_reports_the_cost_of_a_run() {
        let result = json!({
            "type": "result", "subtype": "success", "result": "Hi", "session_id": "s-1",
            "usage": {"input_tokens": 3}, "total_cost_usd": 0.01,
        });
        let events = read("claude-code", &[result]);
        let usage = of_type(&events, "usage")[0];
        assert_eq!(
            (&usage["usage"], &usage["cost_usd"]),
            (&json!({"input_tokens": 3}), &json!(0.01))
        );
    }

    #[test]
    fn opencode_shows_its_text_tools_and_usage() {
        let state = json!({"status": "running", "input": {"command": "pwd"}});
        let events = read(
            "opencode",
            &[
                json!({"type": "step_start"}),
                json!({"type": "text", "part": {"id": "p1", "text": "Hel"}}),
                json!({"type": "text", "part": {"id": "p1", "text": "Hello"}}),
                json!({"type": "tool_use", "id": "call-1", "name": "bash", "state": state}),
                json!({"type": "text", "part": {"id": "p2", "text": " world"}}),
                json!({"type": "step_finish", "part": {"tokens": {"input": 4, "output": 2}}}),
            ],
        );
        assert_eq!(said(&events), "Hello world");
        let tool = of_type(&events, "tool")[0];
        assert_eq!(
            (&tool["name"], &tool["status"]),
            (&json!("bash"), &json!("started"))
        );
        assert_eq!(tool["summary"], "pwd");
        assert_eq!(of_type(&events, "usage").len(), 1);
    }

    #[test]
    fn cursor_shows_its_text_once_with_its_tools() {
        let text = |text: &str| json!({"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}});
        let events = read(
            "cursor",
            &[
                json!({"type": "system", "session_id": "c-1"}),
                text("First "),
                text("second"),
                json!({"type": "tool_call", "id": "x1", "name": "read_file", "status": "completed", "input": {"path": "README.md"}}),
                json!({"type": "result", "result": "First second", "usage": {"total_tokens": 9}}),
            ],
        );
        assert_eq!(said(&events), "First second");
        assert_eq!(of_type(&events, "tool")[0]["name"], "read_file");
        assert_eq!(of_type(&events, "session")[0]["session_id"], "c-1");
        assert_eq!(of_type(&events, "usage")[0]["usage"]["total_tokens"], 9);
    }

    #[test]
    fn opencode_text_dedupes_cumulative_parts() {
        let mut parser = HarnessStreamParser::new("opencode");
        let events = parser.feed(concat!(
            "{\"type\":\"text\",\"part\":{\"id\":\"p1\",\"text\":\"hel\"}}\n",
            "{\"type\":\"text\",\"part\":{\"id\":\"p1\",\"text\":\"hello\"}}\n"
        ));
        let deltas: Vec<&str> = events
            .iter()
            .filter(|event| event["type"] == "delta")
            .map(|event| event["text"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, vec!["hel", "lo"]);
    }

    #[test]
    fn codex_subagent_collab_items_map_to_subagent_events() {
        let mut parser = HarnessStreamParser::new("codex");
        let events = parser.feed("{\"type\":\"item.started\",\"item\":{\"id\":\"c1\",\"type\":\"collab_tool_call\",\"tool\":\"spawnAgent\",\"receiver_thread_ids\":[\"agent-1\"],\"prompt\":\"do work\",\"status\":\"in_progress\"}}\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["type"], "subagent");
        assert_eq!(events[0]["agent_id"], "agent-1");
        assert_eq!(events[0]["action"], "spawn_agent");
        assert_eq!(events[0]["status"], "starting");
    }

    #[test]
    fn codex_filters_stdin_notice_tracing_logs_and_warning_items() {
        let mut parser = HarnessStreamParser::new("codex");
        let events = parser.feed(concat!(
            "Reading additional input from stdin. Close stdin to start the turn.\n",
            "2026-12-26T05:41:05.379716Z ERROR codex_core::tools::router: error=exec_command failed: CreateProcess { message: \"Rejected(\\\"...\\\")\" }\n",
            "2026-12-26T05:38:55.632699Z  WARN codex_mcp_startup: MCP server unavailable\n",
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"item_0\",\"type\":\"error\",\"message\":\"deprecated\",\"severity\":\"warning\"}}\n",
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"item_1\",\"type\":\"agent_message\",\"text\":\"Clean answer\"}}\n"
        ));
        let deltas: Vec<&str> = events
            .iter()
            .filter(|event| event["type"] == "delta")
            .map(|event| event["text"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, vec!["Clean answer"]);
        assert!(!events.iter().any(|event| event["type"] == "tool"));
    }

    #[test]
    fn codex_collab_state_messages_become_deduped_subagent_steps() {
        let mut parser = HarnessStreamParser::new("codex");
        let spawn = concat!(
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"c1\",\"type\":\"collab_tool_call\",\"tool\":\"spawn_agent\",\"status\":\"completed\",",
            "\"receiver_thread_ids\":[\"agent-1\"],\"receiver_agents\":[{\"thread_id\":\"agent-1\",\"agent_nickname\":\"tax-rules\"}],",
            "\"prompt\":\"Fix EU tax\",\"agents_states\":{\"agent-1\":{\"status\":\"running\",\"message\":\"Inspecting tax rules\"}}}}\n"
        );
        let first = parser.feed(spawn);
        assert!(first.iter().any(|event| event["type"] == "subagent"));
        let steps: Vec<&Value> = first
            .iter()
            .filter(|event| event["type"] == "subagent_step")
            .collect();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0]["agent_id"], "agent-1");
        assert_eq!(steps[0]["step_type"], "status");
        assert_eq!(steps[0]["status"], "working");
        assert_eq!(steps[0]["text"], "Inspecting tax rules");
        let repeat = parser.feed(spawn);
        assert!(!repeat.iter().any(|event| event["type"] == "subagent_step"));
        let finished = parser.feed(concat!(
            "{\"type\":\"item.completed\",\"item\":{\"id\":\"c2\",\"type\":\"collab_tool_call\",\"tool\":\"wait\",\"status\":\"completed\",",
            "\"receiver_thread_ids\":[\"agent-1\"],\"agents_states\":{\"agent-1\":{\"status\":\"completed\",\"message\":\"Done.\"}}}}\n"
        ));
        let steps: Vec<&Value> = finished
            .iter()
            .filter(|event| event["type"] == "subagent_step")
            .collect();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0]["status"], "completed");
        assert_eq!(steps[0]["text"], "Done.");
    }

    #[test]
    fn claude_child_assistant_and_tool_result_become_subagent_steps() {
        let mut parser = HarnessStreamParser::new("claude-code");
        let events = parser.feed(concat!(
            "{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_task\",\"name\":\"Task\",\"input\":{\"description\":\"tax-rules\",\"prompt\":\"Fix EU tax\"}}]}}\n",
            "{\"type\":\"stream_event\",\"parent_tool_use_id\":\"toolu_task\",\"event\":{\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"child leak\"}}}\n",
            "{\"type\":\"assistant\",\"parent_tool_use_id\":\"toolu_task\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"Inspecting the tax table\"},{\"type\":\"tool_use\",\"id\":\"tu_2\",\"name\":\"Read\",\"input\":{\"file_path\":\"tax.ts\"}}]}}\n",
            "{\"type\":\"user\",\"parent_tool_use_id\":\"toolu_task\",\"message\":{\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"tu_2\",\"content\":\"ok\",\"is_error\":false}]}}\n",
            "{\"type\":\"assistant\",\"parent_tool_use_id\":\"toolu_task\",\"message\":{\"content\":[{\"type\":\"tool_use\",\"id\":\"tu_3\",\"name\":\"Bash\",\"input\":{\"command\":\"echo boom\"}}]}}\n",
            "{\"type\":\"user\",\"parent_tool_use_id\":\"toolu_task\",\"message\":{\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"tu_3\",\"content\":\"boom\",\"is_error\":true}]}}\n",
            "{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"Parent reply\"}]}}\n"
        ));
        let deltas: Vec<&str> = events
            .iter()
            .filter(|event| event["type"] == "delta")
            .map(|event| event["text"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, vec!["Parent reply"]);
        assert!(!events.iter().any(|event| event["type"] == "tool"));
        let subagents: Vec<&Value> = events
            .iter()
            .filter(|event| event["type"] == "subagent")
            .collect();
        assert_eq!(subagents.len(), 1);
        assert_eq!(subagents[0]["agent_id"], "toolu_task");
        let steps: Vec<&Value> = events
            .iter()
            .filter(|event| event["type"] == "subagent_step")
            .collect();
        assert_eq!(steps.len(), 4);
        assert_eq!(steps[0]["step_type"], "assistant");
        assert_eq!(steps[0]["text"], "Inspecting the tax table");
        assert_eq!(steps[0]["tool_calls"][0]["name"], "Read");
        assert!(steps[0]["tool_calls"][0]["input"]
            .as_str()
            .unwrap()
            .contains("tax.ts"));
        assert_eq!(steps[1]["step_type"], "tool_result");
        assert_eq!(steps[1]["status"], "completed");
        assert_eq!(steps[1]["text"], "ok");
        assert_eq!(steps[2]["step_type"], "assistant");
        assert_eq!(steps[2]["tool_calls"][0]["name"], "Bash");
        assert_eq!(steps[3]["step_type"], "tool_result");
        assert_eq!(steps[3]["status"], "failed");
        assert_eq!(steps[3]["text"], "boom");
    }
}
