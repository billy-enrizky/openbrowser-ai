use super::*;
use serde_json::json;

fn message(kind: &str, role: &str, content: &str, metadata: Value) -> ThreadMessage {
    ThreadMessage {
        message_id: format!("m-{kind}-{}", content.len()),
        role: role.into(),
        kind: kind.into(),
        content: content.into(),
        created_at_ms: 0,
        metadata,
    }
}

fn chat(content: &str) -> ThreadMessage {
    message("chat", "user", content, json!({"run_id": "r"}))
}

fn command(content: &str, id: &str) -> ThreadMessage {
    message(KIND_COMMAND, "user", content, json!({"command_id": id}))
}

fn result(content: &str, id: &str, extra: Value) -> ThreadMessage {
    let mut metadata = json!({"command_id": id, "exit_code": 0});
    for (key, value) in extra.as_object().unwrap() {
        metadata[key] = value.clone();
    }
    message(KIND_RESULT, "user", content, metadata)
}

// ---- the state machine ----

fn every_phase() -> Vec<Phase> {
    vec![
        Phase::Idle,
        Phase::Starting {
            command_id: "a".into(),
        },
        Phase::Running {
            command_id: "a".into(),
            terminal_id: "t".into(),
        },
    ]
}

fn every_event() -> Vec<Event> {
    let id = |id: &str| id.to_string();
    vec![
        Event::Begin {
            command_id: id("b"),
        },
        Event::Started {
            command_id: id("a"),
            terminal_id: id("t"),
        },
        Event::Started {
            command_id: id("b"),
            terminal_id: id("u"),
        },
        Event::Ended {
            command_id: id("a"),
        },
        Event::Ended {
            command_id: id("b"),
        },
    ]
}

/// The chart, written out: every pair of a phase and an event has one answer.
fn chart(phase: &Phase, event: &Event) -> Result<Phase, ()> {
    use Event::*;
    use Phase::*;
    let starting = |id: &str| Starting {
        command_id: id.into(),
    };
    match (phase, event) {
        (Idle, Begin { command_id }) => Ok(starting(command_id)),
        (Idle, Started { .. } | Ended { .. }) => Ok(Idle),
        (Starting { .. } | Running { .. }, Begin { .. }) => Err(()),
        (
            Starting { command_id: now },
            Started {
                command_id,
                terminal_id,
            },
        ) if now == command_id => Ok(Running {
            command_id: command_id.clone(),
            terminal_id: terminal_id.clone(),
        }),
        (Starting { command_id: now }, Ended { command_id }) if now == command_id => Ok(Idle),
        (
            Running {
                command_id: now, ..
            },
            Ended { command_id },
        ) if now == command_id => Ok(Idle),
        (phase, Started { .. } | Ended { .. }) => Ok(phase.clone()),
    }
}

#[test]
fn every_phase_and_event_pair_matches_the_chart() {
    let mut pairs = 0;
    for phase in every_phase() {
        for event in every_event() {
            pairs += 1;
            assert_eq!(
                step(&phase, &event).map_err(|_| ()),
                chart(&phase, &event),
                "{phase:?} + {event:?}"
            );
        }
    }
    assert_eq!(pairs, 15);
}

#[test]
fn a_second_command_is_refused_until_the_first_has_ended() {
    let mut commands = ThreadCommands::default();
    let begin = |id: &str| Event::Begin {
        command_id: id.into(),
    };
    commands.apply("th", &begin("a")).unwrap();
    assert!(commands.apply("th", &begin("b")).is_err());
    commands
        .apply(
            "th",
            &Event::Started {
                command_id: "a".into(),
                terminal_id: "t".into(),
            },
        )
        .unwrap();
    let refused = commands.apply("th", &begin("b")).unwrap_err();
    assert!(refused.contains("already running"), "{refused}");
    // Another thread is not held back.
    commands.apply("other", &begin("c")).unwrap();
    commands
        .apply(
            "th",
            &Event::Ended {
                command_id: "a".into(),
            },
        )
        .unwrap();
    assert_eq!(commands.phase("th"), Phase::Idle);
    commands.apply("th", &begin("b")).unwrap();
}

#[test]
fn every_running_state_has_a_way_back_to_idle() {
    // Reachability and no dead end: from each phase one ending event leads to Idle.
    for phase in every_phase() {
        let id = match &phase {
            Phase::Idle => continue,
            Phase::Starting { command_id } | Phase::Running { command_id, .. } => {
                command_id.clone()
            }
        };
        let next = step(&phase, &Event::Ended { command_id: id }).unwrap();
        assert_eq!(next, Phase::Idle, "{phase:?}");
    }
}

#[test]
fn only_a_running_command_can_be_stopped() {
    let mut commands = ThreadCommands::default();
    assert!(commands
        .terminal_to_stop("th")
        .unwrap_err()
        .contains("No command"));
    commands
        .apply(
            "th",
            &Event::Begin {
                command_id: "a".into(),
            },
        )
        .unwrap();
    assert!(commands
        .terminal_to_stop("th")
        .unwrap_err()
        .contains("starting"));
    commands
        .apply(
            "th",
            &Event::Started {
                command_id: "a".into(),
                terminal_id: "t1".into(),
            },
        )
        .unwrap();
    assert_eq!(commands.terminal_to_stop("th").unwrap(), "t1");
}

// ---- the command text ----

#[test]
fn the_command_is_trimmed_and_checked() {
    assert_eq!(checked_command("  ls -la \n").unwrap(), "ls -la");
    assert!(checked_command("   ").is_err());
    assert!(checked_command("echo a\0b").unwrap_err().contains("NUL"));
    assert!(checked_command(&"x".repeat(MAX_COMMAND_BYTES)).is_ok());
    assert!(checked_command(&"x".repeat(MAX_COMMAND_BYTES + 1)).is_err());
}

/// A folder with a program of this name in it, as a PATH value.
fn path_with(program: &str) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join(if cfg!(windows) {
        format!("{program}.exe")
    } else {
        program.to_string()
    });
    std::fs::write(&file, b"#!/bin/sh\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let path = dir.path().to_string_lossy().into_owned();
    (dir, path)
}

#[test]
fn the_shell_runs_the_whole_command_as_one_argument() {
    let empty = tempfile::tempdir().unwrap();
    let argv = shell_argv("echo a; echo b", &empty.path().to_string_lossy());
    assert_eq!(argv.last().unwrap(), "echo a; echo b");
    if cfg!(windows) {
        assert_eq!(
            argv,
            ["powershell.exe", "-NoProfile", "-Command", "echo a; echo b"]
        );
    } else {
        assert_eq!(argv, ["/bin/sh", "-c", "echo a; echo b"]);
    }
}

#[test]
fn a_mac_or_linux_computer_with_bash_on_its_path_runs_the_command_in_bash() {
    if cfg!(windows) {
        return;
    }
    let (_dir, path) = path_with("bash");
    let argv = shell_argv("[[ -n a ]] && echo ok", &path);
    assert_eq!(argv, ["bash", "-c", "[[ -n a ]] && echo ok"]);
}

#[test]
fn bash_found_later_on_the_path_is_still_found() {
    if cfg!(windows) {
        return;
    }
    let empty = tempfile::tempdir().unwrap();
    let (_dir, with_bash) = path_with("bash");
    let joined = std::env::join_paths([empty.path(), std::path::Path::new(&with_bash)])
        .unwrap()
        .to_string_lossy()
        .into_owned();
    assert_eq!(shell_argv("ls", &joined)[0], "bash");
}

#[test]
fn a_windows_computer_keeps_powershell_even_when_bash_is_on_its_path() {
    if !cfg!(windows) {
        return;
    }
    let (_dir, path) = path_with("bash");
    let argv = shell_argv("Get-ChildItem", &path);
    assert_eq!(
        argv,
        ["powershell.exe", "-NoProfile", "-Command", "Get-ChildItem"]
    );
}

#[test]
fn a_path_with_no_bash_keeps_the_shell_of_the_system() {
    let (_dir, path) = path_with("zsh");
    let argv = shell_argv("ls", &path);
    assert_eq!(
        argv[0],
        if cfg!(windows) {
            "powershell.exe"
        } else {
            "/bin/sh"
        }
    );
}

#[test]
fn an_empty_path_keeps_the_shell_of_the_system() {
    assert_eq!(
        shell_argv("ls", "")[0],
        if cfg!(windows) {
            "powershell.exe"
        } else {
            "/bin/sh"
        }
    );
}

#[test]
fn the_chat_shows_only_the_typed_text_for_every_shell() {
    let with_bash = approval(&["bash", "-c", "ls -la"], Some("t1"), json!({}));
    assert_eq!(command_line(&with_bash), "ls -la");
}

#[test]
fn a_program_that_was_started_from_a_thread_knows_its_owner() {
    let provenance = provenance("th", "cmd");
    assert_eq!(owner(&provenance), Some(("th".into(), "cmd".into())));
    assert_eq!(
        owner(&json!({"kind": "user", "surface": "thread-composer"})),
        None
    );
    assert_eq!(owner(&json!({"kind": "page"})), None);
}

// ---- what the agent reads ----

#[test]
fn a_command_and_its_result_read_as_two_lines() {
    let (head, text) = memory_parts(&command("ls", "a")).unwrap();
    assert_eq!(
        (head.as_str(), text.as_str()),
        ("The person ran a command on their computer: ", "ls")
    );
    let (head, text) = memory_parts(&result("one\ntwo\n", "a", json!({}))).unwrap();
    assert_eq!(head, "Result of that command (exit code 0):\n");
    assert_eq!(text, "one\ntwo");
    assert!(memory_parts(&chat("hello")).is_none());
    assert!(memory_parts(&message("side", "user", "x", json!({}))).is_none());
}

#[test]
fn the_result_names_how_the_command_ended() {
    let head = |extra: Value| memory_parts(&result("", "a", extra)).unwrap().0;
    assert!(head(json!({"exit_code": 2})).contains("exit code 2"));
    assert!(head(json!({"exit_code": null, "stopped": true})).contains("the person stopped it"));
    assert!(head(json!({"exit_code": null, "timed_out": true})).contains("ended after 300"));
    assert!(head(json!({"exit_code": null, "error": "no such program"}))
        .contains("it failed: no such program"));
    assert_eq!(
        memory_parts(&result("", "a", json!({}))).unwrap().1,
        "(no output)"
    );
}

#[test]
fn a_long_output_keeps_its_end_for_the_agent() {
    let long: String = (0..MAX_MODEL_OUTPUT_CHARS + 500)
        .map(|n| char::from(b'a' + (n % 26) as u8))
        .collect();
    let (_, text) = memory_parts(&result(&long, "a", json!({}))).unwrap();
    assert!(text.starts_with("[the start of the output is left out]\n"));
    assert!(text.ends_with(&long[long.len() - 100..]));
    assert_eq!(
        text.chars().count(),
        MAX_MODEL_OUTPUT_CHARS + "[the start of the output is left out]\n".chars().count()
    );
}

#[test]
fn the_saved_output_keeps_its_end_and_never_cuts_a_character() {
    let mut record = record_with_output(&"é".repeat(MAX_SAVED_OUTPUT_BYTES));
    let (kept, cut) = result_text(&record);
    assert!(cut);
    assert!(kept.len() <= MAX_SAVED_OUTPUT_BYTES);
    assert!(kept.chars().all(|c| c == 'é'));
    record.output = "short".into();
    record.output_truncated = false;
    assert_eq!(result_text(&record), ("short".to_string(), false));
    // The broker cut the output already: the note stays.
    record.output_truncated = true;
    assert!(result_text(&record).1);
}

fn record_with_output(output: &str) -> TerminalRecord {
    serde_json::from_value(json!({
        "terminal_id": "t", "request_id": null, "argv": [], "display_argv": [], "cwd": "/",
        "permission_mode": "full-access", "provenance": {}, "pid": null, "pgid": null,
        "status": "exited", "exit_code": 0, "output": output, "output_bytes": output.len(),
        "started_at_ms": 1000, "finished_at_ms": 1250, "process_tree_gone": true
    }))
    .unwrap()
}

#[test]
fn the_result_metadata_holds_the_exit_code_and_the_time() {
    let record = record_with_output("ok");
    let metadata = result_metadata("cmd", &record, false);
    assert_eq!(metadata["exit_code"], 0);
    assert_eq!(metadata["duration_ms"], 250);
    assert_eq!(metadata["command_id"], "cmd");
    let failed = failure_metadata("cmd", "boom");
    assert_eq!(failed["error"], "boom");
    assert!(failed["exit_code"].is_null());
}

// ---- which commands the agent has not seen ----

#[test]
fn a_session_sees_only_the_commands_after_the_last_run() {
    let messages = vec![
        command("old", "1"),
        result("old out", "1", json!({})),
        chat("question"),
        command("new", "2"),
        result("new out", "2", json!({})),
    ];
    let unseen: Vec<&str> = unseen_commands(&messages)
        .iter()
        .map(|m| m.content.as_str())
        .collect();
    assert_eq!(unseen, ["new", "new out"]);
    // With no earlier run, every command is new.
    assert_eq!(unseen_commands(&messages[..2]).len(), 2);
    // A chat message that never started a run does not count.
    let unsent = vec![message("chat", "user", "x", json!({})), command("a", "3")];
    assert_eq!(unseen_commands(&unsent).len(), 2);
}

#[test]
fn the_new_message_carries_the_unseen_commands_in_order() {
    let messages = vec![
        chat("question"),
        command("ls", "1"),
        result("a.txt", "1", json!({})),
        command("false", "2"),
        result("", "2", json!({"exit_code": 1})),
    ];
    let prompt = prompt_with_unseen_commands(&messages, "what now?", 100_000, 16_384);
    let expected = "The person ran these commands since your last reply:\n\n\
        The person ran a command on their computer: ls\n\n\
        Result of that command (exit code 0):\na.txt\n\n\
        The person ran a command on their computer: false\n\n\
        Result of that command (exit code 1):\n(no output)\n\n\
        New message from the person:\nwhat now?";
    assert_eq!(prompt, expected);
}

#[test]
fn without_unseen_commands_the_message_stays_as_typed() {
    let messages = vec![command("ls", "1"), chat("question")];
    assert_eq!(
        prompt_with_unseen_commands(&messages, "next", 100_000, 16_384),
        "next"
    );
    assert_eq!(
        prompt_with_unseen_commands(&[], "next", 100_000, 16_384),
        "next"
    );
}

#[test]
fn the_newest_commands_win_when_room_runs_out() {
    let mut messages = Vec::new();
    for n in 0..20 {
        messages.push(command(&format!("cmd{n}"), &n.to_string()));
        messages.push(result(&"x".repeat(200), &n.to_string(), json!({})));
    }
    let prompt = prompt_with_unseen_commands(&messages, "go", 100_000, 1000);
    assert!(prompt.contains("cmd19"), "{prompt}");
    assert!(!prompt.contains("cmd0\n"), "{prompt}");
    assert!(prompt.ends_with("New message from the person:\ngo"));
    // A byte room that is too small for anything leaves the message as it was.
    assert_eq!(prompt_with_unseen_commands(&messages, "go", 10, 1000), "go");
}

// ---- restart ----

#[test]
fn a_command_without_a_result_is_unfinished() {
    let messages = vec![
        command("a", "1"),
        result("out", "1", json!({})),
        command("b", "2"),
        chat("x"),
        command("c", "3"),
    ];
    assert_eq!(unfinished(&messages), ["2", "3"]);
    assert!(unfinished(&[]).is_empty());
}

fn approval(
    argv: &[&str],
    thread_id: Option<&str>,
    provenance: Value,
) -> crate::terminal::ApprovalRequest {
    crate::terminal::ApprovalRequest {
        request_id: "req-1".into(),
        argv: argv.iter().map(|part| part.to_string()).collect(),
        display_argv: argv.iter().map(|part| part.to_string()).collect(),
        cwd: "/tmp".into(),
        env_keys: Vec::new(),
        permission_mode: "supervised".into(),
        provenance,
        timeout_seconds: 60.0,
        thread_id: thread_id.map(str::to_string),
        command_hash: "hash".into(),
        requires_approval: true,
        status: "approved".into(),
        created_at_ms: 0,
    }
}

#[test]
fn an_approved_command_reports_to_the_chat_it_names() {
    let named = approval(
        &["/bin/echo", "x"],
        Some("t1"),
        json!({"kind": "automation"}),
    );
    assert_eq!(approved_in(&named), Some("t1"));
    let none = approval(&["/bin/echo", "x"], None, json!({"kind": "automation"}));
    assert_eq!(approved_in(&none), None);
    let empty = approval(&["/bin/echo", "x"], Some(""), json!({"kind": "user"}));
    assert_eq!(approved_in(&empty), None);
}

#[test]
fn a_command_typed_after_the_mark_is_never_looked_up_as_an_approval() {
    let typed = approval(
        &["/bin/sh", "-c", "echo x"],
        Some("t1"),
        provenance("t1", "c1"),
    );
    assert_eq!(approved_in(&typed), None);
}

#[test]
fn the_chat_shows_the_words_of_the_command_and_not_the_shell_in_front() {
    let unix = approval(&["/bin/sh", "-c", "ls -la"], Some("t1"), json!({}));
    assert_eq!(command_line(&unix), "ls -la");
    let windows = approval(
        &["powershell.exe", "-NoProfile", "-Command", "Get-Date"],
        Some("t1"),
        json!({}),
    );
    assert_eq!(command_line(&windows), "Get-Date");
    let plain = approval(&["/bin/echo", "a", "b"], Some("t1"), json!({}));
    assert_eq!(command_line(&plain), "/bin/echo a b");
    // A shell with other flags is not a typed line: it shows whole.
    let other = approval(&["/bin/sh", "-x", "run.sh"], Some("t1"), json!({}));
    assert_eq!(command_line(&other), "/bin/sh -x run.sh");
}
