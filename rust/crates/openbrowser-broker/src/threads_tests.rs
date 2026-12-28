use super::*;
use openbrowser_broker_core::protocol::MAX_MESSAGE_BYTES;
use tempfile::TempDir;

fn store(dir: &TempDir) -> ThreadAndQueueStore {
    ThreadAndQueueStore::open(dir.path()).unwrap()
}

fn say(
    store: &mut ThreadAndQueueStore,
    id: &str,
    kind: &str,
    content: &str,
) -> Result<ThreadMessage, String> {
    store.append_message(id, "user", kind, content, json!({}), &Redactor::default())
}

fn new_thread(store: &mut ThreadAndQueueStore) -> String {
    store.create(&json!({"title": "test"})).unwrap().thread_id
}

#[test]
fn a_message_that_is_too_large_is_refused_and_nothing_is_saved() {
    let dir = TempDir::new().unwrap();
    let mut threads = store(&dir);
    let id = new_thread(&mut threads);
    let largest = "x".repeat(MAX_MESSAGE_CONTENT_BYTES);
    say(&mut threads, &id, "chat", &largest).unwrap();
    // Control characters take six bytes each in the message that Chrome receives.
    for large in [
        format!("{largest}x"),
        "é".repeat(140_000),
        "\u{1}".repeat(131_072),
    ] {
        let refused = say(&mut threads, &id, "chat", &large).unwrap_err();
        assert!(refused.contains("too large"), "{refused}");
    }
    let saved = &store(&dir).threads[&id].messages;
    assert_eq!((saved.len(), &saved[0].content), (1, &largest));
}

#[test]
fn long_fields_are_shortened_and_an_unknown_status_is_refused() {
    let dir = TempDir::new().unwrap();
    let mut threads = store(&dir);
    let long = "ü".repeat(5000);
    let made = threads
        .create(&json!({"title": long, "project": long}))
        .unwrap();
    assert_eq!(made.title.chars().count(), 200);
    assert_eq!(
        made.project.unwrap().chars().count(),
        MAX_THREAD_FIELD_CHARS
    );
    let changed = threads
        .update(
            &made.thread_id,
            &json!({"branch": long, "title": " ", "status": "settled"}),
        )
        .unwrap();
    assert_eq!(
        changed.branch.unwrap().chars().count(),
        MAX_THREAD_FIELD_CHARS
    );
    assert_eq!(
        changed.title.chars().count(),
        200,
        "an empty title changes nothing"
    );
    let refused = threads.update(
        &made.thread_id,
        &json!({"status": "unknown", "pinned": true}),
    );
    assert!(refused.unwrap_err().contains("status"));
    assert!(
        !threads.threads[&made.thread_id].pinned,
        "nothing is half changed"
    );
}

#[test]
fn a_long_conversation_is_read_page_by_page() {
    let dir = TempDir::new().unwrap();
    let mut threads = store(&dir);
    let id = new_thread(&mut threads);
    for index in 0..12 {
        let text = format!("{index}-{}", "x".repeat(100_000));
        say(&mut threads, &id, "chat", &text).unwrap();
    }
    let mut seen = Vec::new();
    let mut before = None;
    loop {
        let page = threads.page(&id, 500, before, None).unwrap();
        assert!(json_size(&page) < MAX_MESSAGE_BYTES);
        let messages = page["messages"].as_array().unwrap();
        assert!(!messages.is_empty());
        let text = |message: &Value| {
            message["content"]
                .as_str()
                .unwrap()
                .split('-')
                .next()
                .unwrap()
                .to_string()
        };
        seen.splice(0..0, messages.iter().map(text));
        before = page["next_before_index"]
            .as_u64()
            .map(|index| index as usize);
        assert_eq!(page["has_more"], before.is_some());
        if before.is_none() {
            break;
        }
    }
    let all: Vec<String> = (0..12).map(|index| index.to_string()).collect();
    assert_eq!(seen, all);
    assert_eq!(
        threads.page(&id, 2, None, None).unwrap()["messages"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(threads.page("other", 2, None, None).is_err());

    // Earlier versions had no limit for one message. It must not hide the ones before it.
    let old = &mut threads.threads.get_mut(&id).unwrap().messages;
    old[5].content = "x".repeat(600_000);
    let page = threads.page(&id, 500, Some(6), None).unwrap();
    assert_eq!(page["next_before_index"], 5);
}

#[test]
fn side_chat_and_conversation_have_their_own_pages() {
    let dir = TempDir::new().unwrap();
    let mut threads = store(&dir);
    let id = new_thread(&mut threads);
    say(&mut threads, &id, "chat", "first").unwrap();
    for _ in 0..3 {
        say(&mut threads, &id, "side", "aside").unwrap();
    }
    let page = threads.page(&id, 1, None, Some(false)).unwrap();
    assert_eq!(page["messages"][0]["content"], "first");
    assert_eq!(
        (&page["has_more"], &page["next_before_index"]),
        (&json!(false), &Value::Null)
    );
    let side = threads.page(&id, 2, None, Some(true)).unwrap();
    assert_eq!(side["next_before_index"], 2);
    let rest = threads.page(&id, 2, Some(2), Some(true)).unwrap();
    assert_eq!(
        (
            rest["messages"].as_array().unwrap().len(),
            &rest["has_more"]
        ),
        (1, &json!(false))
    );
}

#[test]
fn lists_are_read_page_by_page_with_pinned_threads_first() {
    let dir = TempDir::new().unwrap();
    let mut threads = store(&dir);
    let ids: Vec<String> = (0..5).map(|_| new_thread(&mut threads)).collect();
    threads.update(&ids[0], &json!({"pinned": true})).unwrap();
    for (index, id) in ids.iter().enumerate() {
        threads.threads.get_mut(id).unwrap().updated_at_ms = index as i64;
    }
    let first = threads.list("", 2, 0);
    let names = |page: &Value| -> Vec<String> {
        let rows = page["threads"].as_array().unwrap().iter();
        rows.map(|row| row["thread_id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(names(&first), [ids[0].clone(), ids[4].clone()]);
    assert_eq!(
        (&first["next_offset"], &first["has_more"]),
        (&json!(2), &json!(true))
    );
    let rest = threads.list("", 100, 2);
    assert_eq!(
        names(&rest),
        [ids[3].clone(), ids[2].clone(), ids[1].clone()]
    );
    assert_eq!(rest["has_more"], false);
}

#[test]
fn a_file_of_another_shape_is_kept() {
    let dir = TempDir::new().unwrap();
    let text = r#"{"schema_version":1,"data":["not a list of threads"]}"#;
    for name in ["threads.json", "queues.json"] {
        fs::write(dir.path().join(name), text).unwrap();
    }
    let mut threads = store(&dir);
    new_thread(&mut threads);
    for name in ["threads.json.damaged", "queues.json.damaged"] {
        assert_eq!(fs::read_to_string(dir.path().join(name)).unwrap(), text);
    }
}
