use super::*;
use crate::state_stores::MAX_RUNS;
use openbrowser_broker_core::protocol::MAX_MESSAGE_BYTES;

fn run(id: &str, status: &str) -> Value {
    json!({
        "run_id": id, "thread_id": "t1", "harness_id": "codex", "permission_mode": "supervised",
        "status": status, "created_at_ms": 1, "assistant_text": "", "assistant_chars": 0,
        "raw_output": "", "tools": [], "subagents": [], "usage": {}, "error": null,
        "provenance": {"kind": "user"},
    })
}

fn apply(run: &mut Value, events: &[Value]) -> Vec<(String, Value)> {
    let mut runs = BTreeMap::from([("r1".to_string(), run.clone())]);
    let outgoing = apply_parser_events(&mut runs, "r1", events);
    *run = runs.remove("r1").unwrap();
    outgoing
}

fn delta(text: &str) -> Value {
    json!({"type": "delta", "text": text})
}

#[test]
fn text_positions_count_characters() {
    let mut run = run("r1", "streaming");
    let events = [
        delta("\u{1f600}"),
        delta("a"),
        json!({"type": "session", "session_id": "s1"}),
    ];
    let outgoing = apply(&mut run, &events);
    let places: Vec<(&Value, &Value)> = outgoing
        .iter()
        .filter(|(kind, _)| kind == "run.delta")
        .map(|(_, event)| (&event["offset"], &event["text"]))
        .collect();
    assert_eq!(
        places,
        [(&json!(0), &json!("\u{1f600}")), (&json!(1), &json!("a"))]
    );
    assert_eq!(run["assistant_chars"], 2);
    assert!(outgoing.iter().any(|(kind, _)| kind == "run.session"));
}

#[test]
fn a_long_answer_is_cut_at_its_limit() {
    let mut long = run("r1", "streaming");
    let outgoing = apply(
        &mut long,
        &[delta(&"b".repeat(MAX_RUN_ASSISTANT_CHARS + 5))],
    );
    let kept = "b".repeat(MAX_RUN_ASSISTANT_CHARS);
    assert_eq!(long["assistant_text"], kept);
    assert_eq!(long["output_truncated"], true);
    assert_eq!(outgoing[0].1["text"], kept);
    let mut wide = run("r1", "streaming");
    apply(&mut wide, &[delta(&"\u{1f600}".repeat(200_000))]);
    assert_eq!(wide["output_truncated"], true);
    assert!(wide["assistant_text"].as_str().unwrap().len() <= MAX_RUN_ASSISTANT_BYTES);
}

#[test]
fn a_whole_run_fits_in_one_message_whatever_the_agent_prints() {
    // A control character takes six bytes in JSON, a smiley takes four.
    for letter in ["\u{1}", "\u{1f600}"] {
        let mut run = run("r1", "streaming");
        apply(&mut run, &[delta(&letter.repeat(MAX_RUN_ASSISTANT_CHARS))]);
        let tools: Vec<Value> = (0..205)
            .map(|at| {
                json!({
                    "type": "tool", "name": "shell", "status": "completed",
                    "call_id": format!("c{at}"), "summary": letter.repeat(500),
                })
            })
            .collect();
        apply(&mut run, &tools);
        let workers: Vec<Value> = (0..90)
            .map(|at| {
                json!({
                    "type": "subagent", "agent_id": format!("a{at}"), "name": format!("w{at}"),
                    "action": "spawn_agent", "status": "working",
                    "task": letter.repeat(900), "summary": letter.repeat(900),
                })
            })
            .collect();
        apply(&mut run, &workers);
        let terminal = serde_json::from_value(json!({
            "terminal_id": "t1", "request_id": null, "argv": ["codex"], "display_argv": ["codex"],
            "cwd": "/", "permission_mode": "supervised", "provenance": {"kind": "agent-run"},
            "pid": null, "pgid": null, "status": "exited", "exit_code": 0,
            "output": letter.repeat(262_144) + "last words", "started_at_ms": 1,
            "finished_at_ms": 2, "process_tree_gone": true,
        }))
        .unwrap();
        let run = finalize_run_record(&run, Some(&terminal), "completed");
        let size = canonical_json(&json!({"run": run})).len();
        assert!(size < MAX_MESSAGE_BYTES, "{letter:?}: {size}");
        assert_eq!(run["subagents_truncated"], true);
        assert!(run["raw_output"].as_str().unwrap().ends_with("last words"));
        assert!(!run["tools"].as_array().unwrap().is_empty());
    }
}

#[test]
fn run_revision_advances_within_one_millisecond() {
    let mut run = run("r1", "streaming");
    run["updated_at_ms"] = json!(9_000_000_000_000i64);
    apply(&mut run, &[delta("a")]);
    assert_eq!(run["updated_at_ms"], json!(9_000_000_000_001i64));
    apply(&mut run, &[delta("b")]);
    assert_eq!(run["updated_at_ms"], json!(9_000_000_000_002i64));
}

#[test]
fn usage_is_read_from_every_known_form() {
    for (usage, cost, expected) in [
        (
            json!({"input_tokens": 1, "output_tokens": 2}),
            None,
            json!({"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}),
        ),
        (
            json!({"input_tokens": 0, "output_tokens": 0}),
            None,
            json!({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}),
        ),
        (
            json!({"input": 4, "output": 5}),
            Some(json!(0.25)),
            json!({"input_tokens": 4, "output_tokens": 5, "total_tokens": 9, "cost_usd": 0.25}),
        ),
        (json!({"input_tokens": 5}), None, json!({"input_tokens": 5})),
        (
            json!({"output_tokens": 7}),
            None,
            json!({"output_tokens": 7}),
        ),
        (json!({"total_tokens": 9}), None, json!({"total_tokens": 9})),
        (
            json!({"input_tokens": -1, "output_tokens": true}),
            Some(json!(0.25)),
            json!({"cost_usd": 0.25}),
        ),
        (
            json!({"input": 4}),
            Some(json!("free")),
            json!({"input_tokens": 4}),
        ),
    ] {
        assert_eq!(normalise_usage(&usage, cost.as_ref()), expected, "{usage}");
    }
}

fn worker(action: &str, status: &str, call: &str) -> Value {
    json!({
        "type": "subagent", "agent_id": "a1", "name": "tax-rules", "action": action,
        "call_id": call, "status": status, "task": "Fix EU tax", "summary": status,
        "permission_mode": "full-access",
    })
}

#[test]
fn a_worker_is_listed_once_and_never_gets_more_rights_than_its_run() {
    let mut run = run("r1", "running");
    let outgoing = apply(&mut run, &[worker("spawn_agent", "working", "c1")]);
    assert_eq!(outgoing.len(), 1);
    assert_eq!(outgoing[0].0, "run.subagent");
    assert_eq!(run["subagents"][0]["permission_mode"], "supervised");
    assert_eq!(run["subagents"][0]["harness_id"], "codex");

    apply(&mut run, &[worker("wait", "completed", "c2")]);
    apply(&mut run, &[worker("wait", "working", "c3")]);
    assert_eq!(run["subagents"].as_array().unwrap().len(), 1);
    assert_eq!(
        run["subagents"][0]["status"], "completed",
        "a late report is ignored"
    );
    apply(&mut run, &[worker("resume_agent", "starting", "c4")]);
    assert_eq!(run["subagents"][0]["status"], "starting");
    assert_eq!(run["subagents"][0]["finished_at_ms"], Value::Null);
    finalize_subagents(&mut run, "completed");
    assert_eq!(run["subagents"][0]["status"], "interrupted");
}

#[test]
fn old_runs_are_forgotten_and_active_ones_are_not() {
    let mut runs = BTreeMap::new();
    for at in 0..=MAX_RUNS as i64 + 5 {
        let mut run = run(
            &format!("r{at}"),
            if at == 0 { "running" } else { "completed" },
        );
        run["created_at_ms"] = json!(at);
        runs.insert(format!("r{at}"), run);
    }
    forget_old_runs(&mut runs);
    assert_eq!(runs.len(), MAX_RUNS);
    assert!(runs.contains_key("r0"), "it is still active");
    assert!(!runs.contains_key("r1"));
    assert!(runs.contains_key(&format!("r{}", MAX_RUNS + 5)));
}

#[test]
fn the_list_of_runs_is_short_and_has_pages() {
    let mut runs = BTreeMap::new();
    for at in 0..MAX_RUNS as i64 {
        let mut run = run(&format!("r{at}"), "completed");
        run["created_at_ms"] = json!(at);
        run["assistant_text"] = json!("x".repeat(100_000));
        run["raw_output"] = json!("x".repeat(60_000));
        run["tools"] = json!([{"name": "shell", "summary": "x".repeat(20_000)}]);
        runs.insert(format!("r{at}"), run);
    }
    runs.get_mut("r3").unwrap()["thread_id"] = json!("other");
    let all = list_runs(&runs, None, 0, 500);
    assert!(canonical_json(&all).len() < MAX_MESSAGE_BYTES);
    let page = all["runs"].as_array().unwrap();
    assert_eq!((page.len(), &all["has_more"]), (MAX_RUNS, &json!(false)));
    assert_eq!(page[0]["run_id"], format!("r{}", MAX_RUNS - 1));
    for long in ["assistant_text", "raw_output", "subagents", "provenance"] {
        assert!(page.iter().all(|run| run.get(long).is_none()), "{long}");
    }
    assert!(
        page[0]["tools"].is_array(),
        "the newest runs show what the agent did"
    );
    assert!(page.last().unwrap().get("tools").is_none());

    let second = list_runs(&runs, Some("t1"), 150, 40);
    assert_eq!(second["runs"].as_array().unwrap().len(), 40);
    assert_eq!(
        (&second["next_offset"], &second["has_more"]),
        (&json!(190), &json!(true))
    );
    let beyond = list_runs(&runs, Some("other"), 5, 40);
    assert_eq!(
        beyond,
        json!({"runs": [], "next_offset": 1, "has_more": false})
    );
}
