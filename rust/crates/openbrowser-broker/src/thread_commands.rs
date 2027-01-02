//! A command typed after "!" in a thread.
//!
//! The command runs at once. The thread keeps two messages: the command, then its result. The
//! next message to an agent carries both, so the agent knows what the person ran and what came
//! out of it.
//!
//! One thread runs one typed command at a time. The state of that command is `Phase`, and
//! `step` is the only place where it changes.

use crate::state_stores::ThreadMessage;
use crate::terminal::TerminalRecord;
use serde_json::{json, Value};
use std::collections::HashMap;

/// The message that holds what the person typed.
pub const KIND_COMMAND: &str = "command";
/// The message that holds what the command printed, and how it ended.
pub const KIND_RESULT: &str = "command_output";
/// The provenance of a command that was typed in a thread.
pub const SURFACE: &str = "thread-command";
/// Why a command has no result of its own after the broker stopped.
pub const RESTARTED: &str = "OpenBrowser was restarted while this command was running.";
/// How long a typed command may run.
pub const TIMEOUT_SECONDS: f64 = 300.0;

const MAX_COMMAND_BYTES: usize = 16 * 1024;
/// The end of an output that a thread keeps. A control character takes six bytes in a message,
/// so the worst case of this size still fits the limit of a message.
const MAX_SAVED_OUTPUT_BYTES: usize = 32 * 1024;
/// The end of an output that an agent reads.
const MAX_MODEL_OUTPUT_CHARS: usize = 4096;

/// The program and arguments that run a typed command. On Mac and Linux a computer with `bash` on
/// its `PATH` runs it in bash, so `[[ ]]`, arrays and `source` work. Without bash the shell that the
/// system always has runs it: `/bin/sh`. On Windows the shell is always PowerShell: a bash that is on
/// the `PATH` there (Git Bash, or the WSL launcher that fails when no Linux is installed) would
/// break every command that a person types in PowerShell words, such as `Get-ChildItem` or
/// `Start-Sleep`. PowerShell still runs every program on the `PATH`, `bash -c "..."` included. The
/// lookup is the one that `check_program` uses, so a shell that is chosen here is a shell that starts.
pub fn shell_argv(command: &str, path: &str) -> Vec<String> {
    let bash_found = if cfg!(windows) {
        None
    } else {
        crate::platform::find_program("bash", &crate::platform::path_dirs(path))
    };
    let parts: &[&str] = if bash_found.is_some() {
        &["bash", "-c"]
    } else if cfg!(windows) {
        &["powershell.exe", "-NoProfile", "-Command"]
    } else {
        &["/bin/sh", "-c"]
    };
    parts
        .iter()
        .map(|part| (*part).to_string())
        .chain(std::iter::once(command.to_string()))
        .collect()
}

/// The command after the "!" without the space around it, or the reason it cannot run.
pub fn checked_command(text: &str) -> Result<String, String> {
    let command = text.trim();
    if command.is_empty() {
        return Err("Type a command after the !.".into());
    }
    if command.contains('\0') {
        return Err("A command cannot hold a NUL character.".into());
    }
    if command.len() > MAX_COMMAND_BYTES {
        return Err("The command is too long: the limit is 16 KiB.".into());
    }
    Ok(command.to_string())
}

/// What a thread does with a typed command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// No typed command is running in this thread.
    Idle,
    /// The command message is saved and the program has not started yet.
    Starting { command_id: String },
    Running {
        command_id: String,
        terminal_id: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The person typed a command.
    Begin { command_id: String },
    /// The program is running.
    Started {
        command_id: String,
        terminal_id: String,
    },
    /// The program ended, or could not start.
    Ended { command_id: String },
}

/// One command at a time in a thread. An event for another command than the current one is late
/// and changes nothing.
pub fn step(phase: &Phase, event: &Event) -> Result<Phase, String> {
    use Event::*;
    use Phase::*;
    Ok(match (phase, event) {
        (Idle, Begin { command_id }) => Starting {
            command_id: command_id.clone(),
        },
        (Starting { .. } | Running { .. }, Begin { .. }) => {
            return Err("A command is already running in this thread. Stop it first.".into())
        }
        (
            Starting {
                command_id: current,
            },
            Started {
                command_id,
                terminal_id,
            },
        ) if current == command_id => Running {
            command_id: command_id.clone(),
            terminal_id: terminal_id.clone(),
        },
        (
            Starting {
                command_id: current,
            }
            | Running {
                command_id: current,
                ..
            },
            Ended { command_id },
        ) if current == command_id => Idle,
        // A late or repeated event: the state stays as it is.
        (phase, Started { .. } | Ended { .. }) => phase.clone(),
    })
}

/// The typed command of each thread. A thread that is not listed is idle.
#[derive(Default)]
pub struct ThreadCommands {
    phases: HashMap<String, Phase>,
}

impl ThreadCommands {
    pub fn phase(&self, thread_id: &str) -> Phase {
        self.phases.get(thread_id).cloned().unwrap_or(Phase::Idle)
    }

    pub fn apply(&mut self, thread_id: &str, event: &Event) -> Result<Phase, String> {
        let next = step(&self.phase(thread_id), event)?;
        if next == Phase::Idle {
            self.phases.remove(thread_id);
        } else {
            self.phases.insert(thread_id.to_string(), next.clone());
        }
        Ok(next)
    }

    /// The program to end for the command of this thread.
    pub fn terminal_to_stop(&self, thread_id: &str) -> Result<String, String> {
        match self.phase(thread_id) {
            Phase::Running { terminal_id, .. } => Ok(terminal_id),
            Phase::Starting { .. } => Err("The command is still starting. Try again.".into()),
            Phase::Idle => Err("No command is running in this thread.".into()),
        }
    }
}

/// Tells the end of a command which thread and which command it belongs to.
pub fn provenance(thread_id: &str, command_id: &str) -> Value {
    json!({
        "kind": "user",
        "surface": SURFACE,
        "thread_id": thread_id,
        "command_id": command_id,
    })
}

/// The thread and the command of a program that was started from a thread.
pub fn owner(provenance: &Value) -> Option<(String, String)> {
    if provenance["surface"] != SURFACE {
        return None;
    }
    let text = |key: &str| provenance[key].as_str().map(str::to_string);
    Some((text("thread_id")?, text("command_id")?))
}

/// The chat that an approved command reports to, or None when the request names no chat.
/// A command that the person typed after "!" has its own start and is never looked up here.
pub fn approved_in(request: &crate::terminal::ApprovalRequest) -> Option<&str> {
    match request.thread_id.as_deref() {
        Some(thread_id) if !thread_id.is_empty() && owner(&request.provenance).is_none() => {
            Some(thread_id)
        }
        _ => None,
    }
}

/// The text that the chat shows as the command: the words the person would read.
pub fn command_line(request: &crate::terminal::ApprovalRequest) -> String {
    let argv = &request.display_argv;
    // A command typed in a shell is `bash -c <text>`, `/bin/sh -c <text>` or
    // `powershell.exe -NoProfile -Command <text>`: the chat shows the text, not the shell in front of it.
    let shell_text = match argv.as_slice() {
        [program, flag, text]
            if (program == "bash" || program.ends_with("/sh")) && flag == "-c" =>
        {
            Some(text)
        }
        [program, _, flag, text]
            if program.eq_ignore_ascii_case("powershell.exe") && flag == "-Command" =>
        {
            Some(text)
        }
        _ => None,
    };
    match shell_text {
        Some(text) => text.clone(),
        None => argv.join(" "),
    }
}

pub fn command_metadata(command_id: &str, cwd: &str) -> Value {
    json!({"command_id": command_id, "cwd": cwd})
}

/// The end of `text`, at most `max_bytes` bytes, cut at the start of a character.
fn end_of(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut start = text.len() - max_bytes;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

/// The text of the result message and whether the output was cut.
pub fn result_text(record: &TerminalRecord) -> (String, bool) {
    let kept = end_of(&record.output, MAX_SAVED_OUTPUT_BYTES);
    (
        kept.to_string(),
        record.output_truncated || kept.len() < record.output.len(),
    )
}

pub fn result_metadata(command_id: &str, record: &TerminalRecord, cut: bool) -> Value {
    let duration_ms = record
        .finished_at_ms
        .map(|end| (end - record.started_at_ms).max(0));
    json!({
        "command_id": command_id,
        "terminal_id": record.terminal_id,
        "exit_code": record.exit_code,
        "stopped": record.stopped,
        "timed_out": record.timed_out,
        "error": record.error,
        "output_cut": cut,
        "duration_ms": duration_ms,
    })
}

/// The metadata of a result for a command that never ran to its end.
pub fn failure_metadata(command_id: &str, reason: &str) -> Value {
    json!({
        "command_id": command_id,
        "exit_code": Value::Null,
        "stopped": false,
        "timed_out": false,
        "error": reason,
        "output_cut": false,
        "duration_ms": Value::Null,
    })
}

/// How a command ended, in words an agent can read.
fn outcome_words(metadata: &Value) -> String {
    if let Some(reason) = metadata["error"]
        .as_str()
        .filter(|reason| !reason.is_empty())
    {
        return format!("it failed: {reason}");
    }
    if metadata["stopped"] == true {
        return "the person stopped it".into();
    }
    if metadata["timed_out"] == true {
        return format!("it ran too long and was ended after {TIMEOUT_SECONDS} seconds");
    }
    match metadata["exit_code"].as_i64() {
        Some(0) => "exit code 0".into(),
        Some(code) => format!("exit code {code}"),
        None => "no exit code".into(),
    }
}

/// The last `max_chars` characters of `text`, with a note when the start was left out.
fn tail_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let kept: String = text.chars().skip(count - max_chars).collect();
    format!("[the start of the output is left out]\n{kept}")
}

/// What an agent reads for a message of a typed command: the start of the line, then the text.
/// A message of another kind gives nothing.
pub fn memory_parts(message: &ThreadMessage) -> Option<(String, String)> {
    match message.kind.as_str() {
        KIND_COMMAND => Some((
            "The person ran a command on their computer: ".into(),
            message.content.trim().to_string(),
        )),
        KIND_RESULT => {
            let output = message.content.trim_end();
            let text = if output.is_empty() {
                "(no output)".to_string()
            } else {
                tail_chars(output, MAX_MODEL_OUTPUT_CHARS)
            };
            Some((
                format!(
                    "Result of that command ({}):\n",
                    outcome_words(&message.metadata)
                ),
                text,
            ))
        }
        _ => None,
    }
}

/// The commands that an agent with its own earlier session has not seen: the ones typed after
/// the last message that started a run. The message about to be sent is not in `messages` yet.
pub fn unseen_commands(messages: &[ThreadMessage]) -> &[ThreadMessage] {
    let last_prompt = messages.iter().rposition(|message| {
        message.kind == "chat"
            && message.role == "user"
            && message.metadata.get("run_id").is_some_and(Value::is_string)
    });
    &messages[last_prompt.map_or(0, |index| index + 1)..]
}

/// The new message with the commands that the session of the agent has not seen in front of it.
/// The lines are the newest ones that fit in `room_bytes`.
pub fn prompt_with_unseen_commands(
    messages: &[ThreadMessage],
    prompt: &str,
    room_bytes: usize,
    max_chars: usize,
) -> String {
    let wrapper = "The person ran these commands since your last reply:\n\n\n\nNew message from the person:\n";
    let room = room_bytes.saturating_sub(prompt.len() + wrapper.len());
    let mut lines: Vec<String> = Vec::new();
    let (mut bytes, mut chars) = (0usize, 0usize);
    for message in unseen_commands(messages).iter().rev() {
        let Some((head, text)) = memory_parts(message) else {
            continue;
        };
        let line = format!("{head}{text}");
        let (line_bytes, line_chars) = (line.len() + 2, line.chars().count());
        if bytes + line_bytes > room || chars + line_chars > max_chars {
            break;
        }
        bytes += line_bytes;
        chars += line_chars;
        lines.push(line);
    }
    if lines.is_empty() {
        return prompt.to_string();
    }
    lines.reverse();
    format!(
        "The person ran these commands since your last reply:\n\n{}\n\nNew message from the person:\n{prompt}",
        lines.join("\n\n")
    )
}

/// The ids of the commands in a thread that have a command message and no result message. After
/// a restart nothing will ever write their result.
pub fn unfinished(messages: &[ThreadMessage]) -> Vec<String> {
    let id_of =
        |message: &ThreadMessage| message.metadata["command_id"].as_str().map(str::to_string);
    let finished: Vec<String> = messages
        .iter()
        .filter(|message| message.kind == KIND_RESULT)
        .filter_map(id_of)
        .collect();
    messages
        .iter()
        .filter(|message| message.kind == KIND_COMMAND)
        .filter_map(id_of)
        .filter(|id| !finished.contains(id))
        .collect()
}

#[cfg(test)]
#[path = "thread_commands_tests.rs"]
mod tests;
