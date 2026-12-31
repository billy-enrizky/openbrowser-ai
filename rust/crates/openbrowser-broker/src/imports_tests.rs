use super::*;
use crate::history::{Limits, OPEN_BYTES};
use rusqlite::{params, Connection};
use serde_json::Map;
use std::fs;
use tempfile::TempDir;

const SECRET: &str = "sk-abcdefghijklmnop1234";

/// A home folder with agent files, and a data folder for the broker.
struct Sample {
    folder: TempDir,
}

impl Sample {
    fn new() -> Self {
        Self {
            folder: TempDir::new().unwrap(),
        }
    }
    fn home(&self) -> PathBuf {
        self.folder.path().join("home")
    }
    fn state_file(&self) -> PathBuf {
        self.folder.path().join("data/imports-state.json")
    }
    fn write(&self, relative: &str, text: &str) -> PathBuf {
        let path = self.home().join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        path
    }
    fn jsonl(&self, relative: &str, records: &[Value]) -> PathBuf {
        self.write(relative, &lines(records))
    }
    fn manager(&self) -> HarnessImportManager {
        fs::create_dir_all(self.home()).unwrap();
        HarnessImportManager::open(self.folder.path().join("data"), self.home(), None).unwrap()
    }
}

fn lines(records: &[Value]) -> String {
    records.iter().map(|record| format!("{record}\n")).collect()
}

fn refresh(manager: &mut HarnessImportManager) -> Value {
    manager.run_import(None, false, &Redactor::new()).unwrap()
}

fn sessions(manager: &HarnessImportManager) -> Vec<Value> {
    let listed = manager.list_sessions("", None, 500, 0);
    listed["sessions"].as_array().unwrap().clone()
}

fn find(manager: &HarnessImportManager, source: &str, id: &str) -> Value {
    let mut listed = sessions(manager).into_iter();
    let is_wanted = |s: &Value| s["source"] == source && s["session_id"] == id;
    listed.find(is_wanted).unwrap()
}

fn only_session(manager: &HarnessImportManager) -> Value {
    let mut listed = sessions(manager);
    assert_eq!(listed.len(), 1, "{listed:?}");
    listed.remove(0)
}

/// The role and text of every message that opening the session shows.
fn opened(manager: &HarnessImportManager, session: &Value) -> Vec<(String, String)> {
    let source = session["source"].as_str().unwrap();
    let id = session["session_id"].as_str().unwrap();
    let detail = manager
        .session_detail(source, id, &Redactor::new())
        .unwrap();
    let messages = detail["messages"].as_array().unwrap().iter();
    let text = |value: &Value| value.as_str().unwrap().to_string();
    messages
        .map(|m| (text(&m["role"]), text(&m["content"])))
        .collect()
}

fn names(value: &Value) -> Vec<&str> {
    let items = value.as_array().unwrap().iter();
    items.map(|item| item["name"].as_str().unwrap()).collect()
}

fn agent<'a>(discovered: &'a Value, id: &str) -> &'a Value {
    let agents = discovered["harnesses"].as_array().unwrap();
    agents.iter().find(|agent| agent["id"] == id).unwrap()
}

fn codex_meta(id: &str) -> Value {
    json!({
        "timestamp": "2026-01-01T00:00:00Z",
        "type": "session_meta",
        "payload": {"id": id, "cwd": "/tmp/project", "git": {"branch": "agent/import"}},
    })
}

fn codex_message(role: &str, text: &str) -> Value {
    let kind = if role == "user" {
        "input_text"
    } else {
        "output_text"
    };
    json!({
        "timestamp": "2026-01-01T00:00:01Z",
        "type": "response_item",
        "payload": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]},
    })
}

fn claude_message(session: &str, role: &str, content: Value) -> Value {
    json!({
        "type": role,
        "sessionId": session,
        "cwd": "/tmp/project",
        "gitBranch": "main",
        "timestamp": "2026-01-02T00:00:00Z",
        "message": {"role": role, "content": content, "model": "claude-sonnet"},
    })
}

const CODEX_FILE: &str = ".codex/sessions/2026/01/01/rollout-one.jsonl";

fn codex_sample() -> Sample {
    let sample = Sample::new();
    sample.jsonl(
        CODEX_FILE,
        &[
            codex_meta("codex-session"),
            codex_message("user", "Codex question"),
            codex_message("assistant", "Codex answer"),
        ],
    );
    sample
}

fn set_modified(path: &Path, seconds: u64) {
    let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(seconds);
    let file = fs::File::options().write(true).open(path).unwrap();
    file.set_modified(time).unwrap();
}

#[test]
fn discovery_reads_local_harnesses_and_redacts_secrets() {
    let sample = codex_sample();
    sample.write(
        ".codex/config.toml",
        &format!(
            "model = \"gpt-5\"\n[mcp_servers.local]\ncommand = \"npx\"\nargs = [\"--api-key\", \"{SECRET}\"]\n\
             [mcp_servers.local.env]\nAPI_KEY = \"{SECRET}\"\n"
        ),
    );
    let skill = |name: &str| format!("---\nname: {name}\ndescription: A skill\n---\nBody\n");
    sample.write(".codex/skills/folder/SKILL.md", &skill("codex-skill"));
    sample.write(".claude/skills/claude-skill/SKILL.md", "no header\n");
    sample.write(
        ".claude.json",
        &json!({
            "mcpServers": {"claude-mcp": {"command": "run", "env": {"TOKEN": SECRET}}},
            "projects": {"/tmp/project": {"mcpServers": {"project-mcp": {"url": "https://example.com/mcp"}}}},
            "userID": "private-user-id",
        })
        .to_string(),
    );
    sample.write(
        ".gemini/config/mcp_config.json",
        &json!({"mcpServers": {"remote": {"serverUrl": "https://example.com/?api_key=secret"}}})
            .to_string(),
    );
    let mut manager = sample.manager();
    refresh(&mut manager);
    let found = manager.discover(&Redactor::new());
    let codex = agent(&found, "codex");
    assert_eq!(codex["installed"], true);
    assert_eq!(codex["session_files"], 1);
    assert_eq!(names(&codex["mcp_servers"]), ["local"]);
    assert_eq!(names(&codex["skills"]), ["codex-skill"]);
    let claude = agent(&found, "claude-code");
    assert_eq!(names(&claude["mcp_servers"]), ["claude-mcp", "project-mcp"]);
    assert_eq!(names(&claude["skills"]), ["claude-skill"]);
    assert_eq!(
        names(&agent(&found, "antigravity")["mcp_servers"]),
        ["remote"]
    );
    assert_eq!(agent(&found, "opencode")["installed"], false);
    for private in [SECRET, "api_key", "private-user-id", "/tmp/project"] {
        assert!(!found.to_string().contains(private), "{private} in {found}");
    }
}

#[test]
fn sessions_are_listed_once_and_updated_when_their_file_changes() {
    let sample = codex_sample();
    sample.jsonl(
        ".claude/projects/-tmp-project/claude-session.jsonl",
        &[claude_message(
            "claude-session",
            "user",
            json!("Claude question"),
        )],
    );
    let mut manager = sample.manager();
    assert_eq!(refresh(&mut manager)["newly_imported"], 2);
    assert_eq!(refresh(&mut manager)["newly_imported"], 0);
    let codex = find(&manager, "codex", "codex-session");
    assert_eq!(codex["title"], "Codex question");
    assert_eq!(codex["project"], "project");
    assert_eq!(codex["branch"], "agent/import");
    assert_eq!(codex["messages"], 2);
    assert_eq!(
        opened(&manager, &codex),
        [
            ("user".to_string(), "Codex question".to_string()),
            ("assistant".to_string(), "Codex answer".to_string()),
        ]
    );

    let path = sample.home().join(CODEX_FILE);
    let more = fs::read_to_string(&path).unwrap() + &lines(&[codex_message("user", "More")]);
    fs::write(&path, more).unwrap();
    let mut manager = sample.manager();
    assert_eq!(sessions(&manager).len(), 2, "the list survives a restart");
    assert_eq!(refresh(&mut manager)["newly_imported"], 0);
    assert_eq!(find(&manager, "codex", "codex-session")["messages"], 3);
    fs::remove_file(path).unwrap();
    refresh(&mut manager);
    assert_eq!(only_session(&manager)["source"], "claude-code");
}

#[test]
fn import_skips_harness_context_messages() {
    let sample = Sample::new();
    sample.jsonl(
        CODEX_FILE,
        &[
            codex_meta("one"),
            codex_message("user", "# AGENTS.md instructions for /tmp/project"),
            codex_message("user", "<environment_context>shell</environment_context>"),
            json!({"type": "turn_context", "payload": {"model": "gpt-5.5", "cwd": "/tmp/other"}}),
            codex_message("user", "Real question"),
        ],
    );
    let mut manager = sample.manager();
    refresh(&mut manager);
    let session = only_session(&manager);
    assert_eq!(session["title"], "Real question");
    assert_eq!(session["model"], "gpt-5.5");
    assert_eq!(session["project"], "other");
    assert_eq!(opened(&manager, &session).len(), 1);
}

#[test]
fn claude_mixed_text_and_tool_keeps_text_and_metadata() {
    let sample = Sample::new();
    let tool = json!({"type": "tool_use", "name": "Bash", "input": {}});
    let mut meta = claude_message("one", "user", json!("Hidden note"));
    meta["isMeta"] = json!(true);
    sample.jsonl(
        ".claude/projects/-tmp-project/one.jsonl",
        &[
            meta,
            claude_message("one", "user", json!([{"type": "text", "text": "Question"}])),
            claude_message(
                "one",
                "assistant",
                json!([{"type": "text", "text": "Answer"}, tool]),
            ),
            claude_message("one", "assistant", json!([tool])),
            json!({"type": "ai-title", "aiTitle": "A short title"}),
        ],
    );
    let mut manager = sample.manager();
    refresh(&mut manager);
    let session = only_session(&manager);
    assert_eq!(session["title"], "A short title");
    assert_eq!(session["model"], "claude-sonnet");
    let texts: Vec<String> = opened(&manager, &session)
        .into_iter()
        .map(|m| m.1)
        .collect();
    assert_eq!(texts, ["Question", "Answer", "Tool call: Bash"]);
}

#[test]
fn malformed_and_oversized_lines_are_counted_and_skipped() {
    let sample = Sample::new();
    let nested = "[".repeat(5000) + &"]".repeat(5000);
    let broken =
        r#"{"type":"response_item","payload":{"type":"message","role":"user","content":"\ud800"}}"#;
    let text = lines(&[codex_meta("one")])
        + "not json\n"
        + &nested
        + "\n"
        + broken
        + "\n[1]\n"
        + &lines(&[codex_message("user", "Still here")]);
    sample.write(CODEX_FILE, &text);
    let mut manager = sample.manager();
    refresh(&mut manager);
    let session = only_session(&manager);
    assert_eq!(session["title"], "Still here");
    assert_eq!(session["skipped"], 4);
    assert_eq!(opened(&manager, &session).len(), 1);
}

#[test]
fn a_very_large_session_is_listed_and_opens_at_its_end() {
    let sample = Sample::new();
    let output = json!({"type": "event_msg", "payload": {"text": "x".repeat(100_000)}});
    let filler = format!("{output}\n");
    let mut text = lines(&[codex_meta("large"), codex_message("user", "Start")]);
    while text.len() < OPEN_BYTES as usize + 9_000_000 {
        text.push_str(&filler);
    }
    text += &lines(&[codex_message("user", "The end")]);
    sample.write(CODEX_FILE, &text);
    let mut manager = sample.manager();
    refresh(&mut manager);
    let session = only_session(&manager);
    assert_eq!(session["title"], "Start");
    assert_eq!(session["complete"], false);
    assert_eq!(session["messages"], Value::Null, "not counted: {session}");
    let source = session["source"].as_str().unwrap();
    let detail = manager
        .session_detail(source, "large", &Redactor::new())
        .unwrap();
    assert_eq!(detail["has_earlier"], true);
    let messages = detail["messages"].as_array().unwrap();
    assert_eq!(messages.last().unwrap()["content"], "The end");
    assert_eq!(messages.len(), 1);
}

#[test]
fn an_opened_session_fits_in_one_reply() {
    let sample = Sample::new();
    let mut records = vec![codex_meta("long"), codex_message("user", "Start")];
    records.extend((0..60).map(|_| codex_message("assistant", &"y".repeat(30_000))));
    sample.jsonl(CODEX_FILE, &records);
    let mut manager = sample.manager();
    refresh(&mut manager);
    let detail = manager
        .session_detail("codex", "long", &Redactor::new())
        .unwrap();
    assert!(detail.to_string().len() < 700_000);
    assert_eq!(detail["has_earlier"], true);
    let last = detail["messages"].as_array().unwrap().last().unwrap();
    assert_eq!(last["content"].as_str().unwrap().len(), 20_000);
}

#[test]
fn session_file_cap_keeps_newest() {
    let sample = Sample::new();
    for number in 1..=4 {
        let name = format!(".codex/sessions/2026/rollout-{number}.jsonl");
        let id = format!("session-{number}");
        let path = sample.jsonl(&name, &[codex_meta(&id), codex_message("user", &id)]);
        set_modified(&path, 1_700_000_000 + number);
    }
    let mut manager = sample.manager();
    manager.limits = Limits {
        files: 2,
        ..Limits::default()
    };
    refresh(&mut manager);
    let ids: Vec<Value> = sessions(&manager)
        .iter()
        .map(|s| s["session_id"].clone())
        .collect();
    assert_eq!(ids, ["session-4", "session-3"]);
    let truncated = &manager.status()["last_run"]["sessions"]["session_files_truncated"];
    assert_eq!(*truncated, true);
}

#[test]
fn session_scan_cap_counts_directories_and_stops_cleanly() {
    let sample = codex_sample();
    for number in 0..20 {
        fs::create_dir_all(
            sample
                .home()
                .join(format!(".codex/sessions/empty-{number}")),
        )
        .unwrap();
    }
    let mut manager = sample.manager();
    manager.limits = Limits {
        entries: 5,
        ..Limits::default()
    };
    refresh(&mut manager);
    let truncated = &manager.status()["last_run"]["sessions"]["session_scan_truncated"];
    assert_eq!(*truncated, true);
}

#[test]
fn a_limited_scan_does_not_drop_sessions_it_did_not_reach() {
    let sample = codex_sample();
    let mut manager = sample.manager();
    refresh(&mut manager);
    manager.limits = Limits {
        entries: 0,
        ..Limits::default()
    };
    refresh(&mut manager);
    assert_eq!(sessions(&manager).len(), 1);
}

#[test]
fn per_harness_disable_scopes_sessions_and_config() {
    let sample = codex_sample();
    sample.write(
        ".codex/config.toml",
        "[mcp_servers.local]\ncommand = \"npx\"\n",
    );
    let mut manager = sample.manager();
    manager.set_harness_enabled("codex", false).unwrap();
    assert!(manager.set_harness_enabled("unknown", false).is_err());
    refresh(&mut manager);
    assert!(sessions(&manager).is_empty());
    let found = manager.discover(&Redactor::new());
    assert_eq!(agent(&found, "codex")["enabled"], false);
    assert!(names(&agent(&found, "codex")["mcp_servers"]).is_empty());
}

#[test]
fn purge_is_durable_and_suppresses_auto_reimport() {
    let sample = codex_sample();
    sample.jsonl(
        ".codex/sessions/2026/rollout-two.jsonl",
        &[codex_meta("two"), codex_message("user", "Second")],
    );
    let mut manager = sample.manager();
    refresh(&mut manager);
    manager.delete_session("codex", "two", true).unwrap();
    let purged = manager.purge(None).unwrap();
    assert_eq!(purged["deleted"], 1);

    let mut manager = sample.manager();
    refresh(&mut manager);
    assert!(
        sessions(&manager).is_empty(),
        "stays removed after a restart"
    );
    let found = manager.discover(&Redactor::new());
    assert_eq!(agent(&found, "codex")["suppressed"], true);

    let only = ["codex".to_string()];
    manager
        .run_import(Some(&only), true, &Redactor::new())
        .unwrap();
    assert_eq!(only_session(&manager)["session_id"], "codex-session");
    assert_eq!(
        agent(&manager.discover(&Redactor::new()), "codex")["suppressed"],
        false
    );
    assert!(sample.home().join(CODEX_FILE).exists());
}

#[test]
fn purge_of_one_agent_leaves_the_others() {
    let sample = codex_sample();
    let message = claude_message("one", "user", json!("Question"));
    sample.jsonl(".claude/projects/-tmp/one.jsonl", &[message]);
    let mut manager = sample.manager();
    refresh(&mut manager);
    let only = ["codex".to_string()];
    assert_eq!(manager.purge(Some(&only)).unwrap()["deleted"], 1);
    assert_eq!(only_session(&manager)["source"], "claude-code");
}

#[test]
fn archived_copy_of_a_session_is_listed_once() {
    for first in ["sessions", "archived_sessions"] {
        let sample = Sample::new();
        let records = [codex_meta("one"), codex_message("user", "Question")];
        let mut manager = sample.manager();
        sample.jsonl(&format!(".codex/{first}/2026/rollout-one.jsonl"), &records);
        refresh(&mut manager);
        for folder in ["sessions", "archived_sessions"] {
            sample.jsonl(&format!(".codex/{folder}/2026/rollout-one.jsonl"), &records);
        }
        refresh(&mut manager);
        assert_eq!(only_session(&manager)["session_id"], "one");
    }
}

#[test]
fn codex_duplicate_payload_ids_stay_separate() {
    let sample = Sample::new();
    for name in ["rollout-one", "rollout-two"] {
        let records = [codex_meta("same"), codex_message("user", name)];
        sample.jsonl(&format!(".codex/sessions/2026/{name}.jsonl"), &records);
    }
    let mut manager = sample.manager();
    refresh(&mut manager);
    let listed = sessions(&manager);
    assert_eq!(listed.len(), 2);
    assert_ne!(listed[0]["session_id"], listed[1]["session_id"]);
    for session in &listed {
        assert_eq!(
            opened(&manager, session)[0].1,
            session["title"].as_str().unwrap()
        );
    }
}

#[test]
fn claude_subagent_and_workflow_files_stay_separate() {
    let sample = Sample::new();
    let folder = ".claude/projects/-tmp-project";
    for (file, text) in [
        ("main-session.jsonl", "Main"),
        ("main-session/subagents/agent-a.jsonl", "Helper"),
        ("main-session/workflows/w1/journal.jsonl", "First"),
        ("main-session/workflows/w2/journal.jsonl", "Second"),
    ] {
        let message = claude_message("main-session", "user", json!(text));
        sample.jsonl(&format!("{folder}/{file}"), &[message]);
    }
    let mut manager = sample.manager();
    refresh(&mut manager);
    let listed = sessions(&manager);
    let ids: BTreeSet<_> = listed.iter().map(|s| s["session_id"].to_string()).collect();
    assert_eq!(ids.len(), 4, "{ids:?}");
    assert!(ids.contains("\"main-session\"") && ids.contains("\"agent-a\""));
    assert!(listed.iter().all(|s| s["group_id"] == "main-session"));
}

#[test]
fn title_and_ids_are_redacted_in_state_and_sessions() {
    let sample = Sample::new();
    let question = format!("Use {SECRET} here");
    let records = [codex_meta(SECRET), codex_message("user", &question)];
    sample.jsonl(
        &format!(".codex/sessions/{SECRET}/rollout-one.jsonl"),
        &records,
    );
    let mut manager = sample.manager();
    refresh(&mut manager);
    let session = only_session(&manager);
    assert!(session["title"].as_str().unwrap().starts_with("Use "));
    assert_eq!(opened(&manager, &session).len(), 1);
    assert!(!format!("{:?}", opened(&manager, &session)).contains(SECRET));
    assert!(!session.to_string().contains(SECRET));
    assert!(!fs::read_to_string(sample.state_file())
        .unwrap()
        .contains(SECRET));
}

#[test]
fn sensitive_session_names_are_skipped() {
    let sample = Sample::new();
    for name in [
        "auth",
        "oauth-tokens",
        "my_credentials",
        "id_rsa",
        "api-key",
        ".env",
    ] {
        let records = [codex_meta(name), codex_message("user", "Question")];
        sample.jsonl(&format!(".codex/sessions/{name}.jsonl"), &records);
    }
    sample.jsonl(
        ".codex/sessions/monkey-author.jsonl",
        &[codex_meta("fine"), codex_message("user", "Question")],
    );
    let mut manager = sample.manager();
    let summary = refresh(&mut manager);
    assert_eq!(only_session(&manager)["session_id"], "fine");
    assert_eq!(summary["skipped_count"], 6, "{summary}");
}

#[cfg(unix)]
#[test]
fn links_are_never_followed() {
    use std::os::unix::fs::symlink;
    let outside = Sample::new();
    let secret = outside.jsonl(
        ".codex/sessions/2026/outside.jsonl",
        &[codex_meta("outside"), codex_message("user", "Outside")],
    );
    outside.write("config.toml", "[mcp_servers.outside]\ncommand = \"x\"\n");
    outside.write("skill/SKILL.md", "---\nname: outside\n---\n");
    let database = opencode_database(&outside, false);
    add_opencode_session(&database, "outside", "outside", 5);
    let sample = codex_sample();
    let sessions_folder = sample.home().join(".codex/sessions");
    symlink(&secret, sessions_folder.join("link.jsonl")).unwrap();
    symlink(secret.parent().unwrap(), sessions_folder.join("folder")).unwrap();
    symlink(
        outside.home().join("config.toml"),
        sample.home().join(".codex/config.toml"),
    )
    .unwrap();
    symlink(outside.home(), sample.home().join(".codex/skills")).unwrap();
    // The whole folder of an agent can be a link to somewhere else.
    symlink(outside.home().join(".codex"), sample.home().join(".claude")).unwrap();
    symlink(outside.home(), sample.home().join(".cursor")).unwrap();
    let database = sample.home().join(OPENCODE_DB);
    fs::create_dir_all(database.parent().unwrap()).unwrap();
    symlink(outside.home().join(OPENCODE_DB), database).unwrap();
    let mut manager = sample.manager();
    refresh(&mut manager);
    assert_eq!(only_session(&manager)["session_id"], "codex-session");
    let found = manager.discover(&Redactor::new());
    assert!(!found.to_string().contains("outside"), "{found}");
}

#[cfg(target_os = "linux")]
#[test]
fn non_utf8_filenames_do_not_collide() {
    use std::os::unix::ffi::OsStrExt;
    let sample = codex_sample();
    let folder = sample.home().join(".codex/sessions");
    for (byte, id) in [(0xf0u8, "first"), (0xf1, "second")] {
        let name = [b"rollout-".as_slice(), &[byte], b".jsonl"].concat();
        let text = lines(&[codex_meta(id), codex_message("user", id)]);
        fs::write(folder.join(std::ffi::OsStr::from_bytes(&name)), text).unwrap();
    }
    let mut manager = sample.manager();
    refresh(&mut manager);
    assert_eq!(sessions(&manager).len(), 3);
}

#[test]
fn unusual_settings_do_not_stop_discovery() {
    let sample = Sample::new();
    let mut servers = Map::new();
    for number in 0..60 {
        servers.insert(format!("a-broken-{number:03}"), json!("text"));
    }
    for number in 0..150 {
        servers.insert(
            format!("b-{number:03}-{}", "n".repeat(500)),
            json!({"command": "x"}),
        );
    }
    sample.write(
        ".claude.json",
        &json!({"mcpServers": servers, "projects": []}).to_string(),
    );
    sample.write(".cursor/mcp.json", "{\"mcpServers\": [1, 2]}");
    sample.write(".codex/config.toml", "not = = toml");
    for number in 0..130 {
        sample.write(&format!(".codex/skills/skill-{number:03}/SKILL.md"), "text");
    }
    let found = sample.manager().discover(&Redactor::new());
    let claude = agent(&found, "claude-code");
    assert_eq!(names(&claude["mcp_servers"]).len(), 100);
    assert!(names(&claude["mcp_servers"])[0].starts_with("b-000"));
    assert_eq!(names(&agent(&found, "codex")["skills"]).len(), 100);
    assert!(names(&agent(&found, "cursor")["mcp_servers"]).is_empty());
    assert!(found.to_string().len() < 60_000);
}

#[test]
fn automatic_import_setting_is_kept() {
    let sample = codex_sample();
    let mut manager = sample.manager();
    assert!(manager.auto_import(), "on by default");
    manager.set_auto(false).unwrap();
    assert!(
        !sample.manager().auto_import(),
        "the choice survives a restart"
    );
    let data = sample.folder.path().join("data");
    let forced = HarnessImportManager::open(data, sample.home(), Some(true)).unwrap();
    assert!(forced.auto_import(), "the start option wins");
}

#[test]
fn damaged_state_is_kept_and_newer_state_is_refused() {
    let sample = codex_sample();
    fs::create_dir_all(sample.state_file().parent().unwrap()).unwrap();
    fs::write(sample.state_file(), "{\"data\": [").unwrap();
    let manager = sample.manager();
    assert!(
        !manager.auto_import(),
        "removed sessions must not come back by themselves"
    );
    let kept = sample
        .state_file()
        .with_file_name("imports-state.json.damaged");
    assert_eq!(fs::read_to_string(kept).unwrap(), "{\"data\": [");

    let newer = json!({"schema_version": 99, "data": {}}).to_string();
    fs::write(sample.state_file(), &newer).unwrap();
    let data = sample.folder.path().join("data");
    assert!(HarnessImportManager::open(data, sample.home(), None).is_err());
    assert_eq!(fs::read_to_string(sample.state_file()).unwrap(), newer);
}

fn antigravity_step(step: u64, source: &str, kind: &str, content: &str) -> Value {
    json!({
        "step_index": step,
        "source": source,
        "type": kind,
        "content": content,
        "created_at": "2026-12-01T10:00:00Z",
    })
}

#[test]
fn antigravity_history_imports_transcript_full_and_skips_subagent_dispatch() {
    let sample = Sample::new();
    let base = ".gemini/antigravity-cli";
    let logs = format!("{base}/brain/conv-1/.system_generated/logs");
    let records = [
        antigravity_step(
            0,
            "USER_EXPLICIT",
            "USER_INPUT",
            "<USER_REQUEST>Investigate timeout</USER_REQUEST>",
        ),
        antigravity_step(
            1,
            "MODEL",
            "PLANNER_RESPONSE",
            "Checking.\nuser\n<USER_REQUEST>echo</USER_REQUEST>",
        ),
        antigravity_step(
            2,
            "USER_EXPLICIT",
            "USER_INPUT",
            "<USER_REQUEST>[Orca: workspace updated]</USER_REQUEST>",
        ),
        antigravity_step(3, "MODEL", "PLANNER_RESPONSE", "Retry backoff is safe."),
    ];
    for file in [
        "transcript_full.jsonl",
        "transcript.jsonl",
        "chunks/transcript_full/chunk_1.jsonl",
    ] {
        sample.jsonl(&format!("{logs}/{file}"), &records);
    }
    sample.jsonl(
        &format!("{base}/brain/conv-2/.system_generated/logs/transcript_full.jsonl"),
        &[
            antigravity_step(0, "SYSTEM", "SYSTEM_MESSAGE", "subagent dispatch"),
            antigravity_step(1, "MODEL", "PLANNER_RESPONSE", "No user turn."),
        ],
    );
    sample.jsonl(
        ".gemini/antigravity-ide/brain/conv-3/.system_generated/logs/transcript.jsonl",
        &[antigravity_step(0, "USER", "REQUEST", "From the editor")],
    );
    sample.write(
        &format!("{base}/projects.json"),
        &json!({"/tmp/project": "proj-1"}).to_string(),
    );
    let summary = json!({"Title": "Timeout investigation", "ProjectID": "proj-1"});
    sample.write(
        &format!("{base}/cache/conversation_metadata.json"),
        &json!({"conversations": {"conv-1": {"summary": summary}}}).to_string(),
    );
    let mut manager = sample.manager();
    refresh(&mut manager);
    assert_eq!(sessions(&manager).len(), 2, "{:?}", sessions(&manager));
    let session = find(&manager, "antigravity", "conv-1");
    assert_eq!(session["title"], "Timeout investigation");
    assert_eq!(session["project"], "project");
    let expected = [
        ("user", "Investigate timeout"),
        ("assistant", "Checking."),
        ("assistant", "Retry backoff is safe."),
    ];
    let expected: Vec<_> = expected.map(|(a, b)| (a.to_string(), b.to_string())).into();
    assert_eq!(opened(&manager, &session), expected);
    let editor = find(&manager, "antigravity", "conv-3");
    assert_eq!(editor["title"], "From the editor");
}

#[test]
fn cursor_agent_transcript_imports_and_uses_chat_metadata() {
    let sample = Sample::new();
    let folder = ".cursor/projects/-tmp-project/agent-transcripts/parent-1";
    let text = "<timestamp>2026-12-02T10:00:00Z</timestamp>Fix login";
    sample.jsonl(
        &format!("{folder}/parent-1.jsonl"),
        &[
            json!({"role": "user", "message": {"content": [{"type": "text", "text": text}]}}),
            json!({"role": "assistant", "message": {"content": [{"type": "text", "text": "Fixed."}]}}),
        ],
    );
    sample.jsonl(
        &format!("{folder}/subagents/child-1.jsonl"),
        &[
            json!({"role": "user", "content": "<user_query>Check the tests</user_query>"}),
            json!({"role": "user", "synthetic_reason": "retry", "content": "Hidden"}),
            json!({"role": "assistant", "content": "Tests passed."}),
        ],
    );
    sample.jsonl(
        ".cursor/projects/-tmp-project/other/ignored.jsonl",
        &[json!({"role": "user", "content": "x"})],
    );
    sample.write(
        ".cursor/chats/workspace/parent-1/meta.json",
        &json!({"title": "Login fix", "cwd": "/tmp/project"}).to_string(),
    );
    let mut manager = sample.manager();
    refresh(&mut manager);
    assert_eq!(sessions(&manager).len(), 2);
    let parent = find(&manager, "cursor", "parent-1");
    assert_eq!(parent["title"], "Login fix");
    assert_eq!(parent["project"], "project");
    assert_eq!(opened(&manager, &parent)[0].1, "Fix login");
    let child = find(&manager, "cursor", "child-1");
    assert_eq!(child["group_id"], "parent-1");
    let texts: Vec<String> = opened(&manager, &child).into_iter().map(|m| m.1).collect();
    assert_eq!(texts, ["Check the tests", "Tests passed."]);
}

const OPENCODE_DB: &str = ".local/share/opencode/opencode.db";

/// An OpenCode database. `projection` adds the table that newer versions write.
fn opencode_database(sample: &Sample, projection: bool) -> Connection {
    let path = sample.write(OPENCODE_DB, "");
    let connection = Connection::open(path).unwrap();
    connection
        .execute_batch(
            "CREATE TABLE session (id text PRIMARY KEY, parent_id text, title text, directory text, model text,
                time_created integer, time_updated integer);
             CREATE TABLE message (id text PRIMARY KEY, session_id text, time_created integer, time_updated integer, data text);
             CREATE TABLE part (id text PRIMARY KEY, message_id text, session_id text, time_created integer,
                time_updated integer, data text);
             CREATE TABLE credential (id text PRIMARY KEY, value text);",
        )
        .unwrap();
    let hidden = "INSERT INTO credential VALUES ('one', 'hidden-database-secret')";
    connection.execute(hidden, []).unwrap();
    if projection {
        let table = "CREATE TABLE session_message (id text PRIMARY KEY, session_id text, type text, seq integer,
            time_created integer, time_updated integer, data text)";
        connection.execute(table, []).unwrap();
    }
    connection
}

fn add_opencode_session(database: &Connection, id: &str, title: &str, updated: i64) {
    let model = json!({"id": "claude-sonnet-4-5"}).to_string();
    let values = params![id, title, "/tmp/opencode-project", model, updated, updated];
    let insert = "INSERT INTO session VALUES (?1, NULL, ?2, ?3, ?4, ?5, ?6)";
    database.execute(insert, values).unwrap();
}

fn add_opencode_message(
    database: &Connection,
    session: &str,
    id: &str,
    role: &str,
    parts: &[&str],
) {
    let data = json!({"role": role}).to_string();
    let insert = "INSERT INTO message VALUES (?1, ?2, 1, 1, ?3)";
    database
        .execute(insert, params![id, session, data])
        .unwrap();
    for (number, part) in parts.iter().enumerate() {
        let insert = "INSERT INTO part VALUES (?1, ?2, ?3, ?4, 1, ?5)";
        let values = params![format!("{id}-{number}"), id, session, number as i64, part];
        database.execute(insert, values).unwrap();
    }
}

#[test]
fn opencode_discovery_and_import_are_automatic_and_private() {
    let sample = Sample::new();
    let database = opencode_database(&sample, false);
    add_opencode_session(&database, "oc-1", "OpenCode task", 1_797_760_001_000);
    let nested = "[".repeat(5000) + &"]".repeat(5000);
    let text = json!({"type": "text", "text": "Question"}).to_string();
    let tool = json!({"type": "tool", "tool": "bash"}).to_string();
    add_opencode_message(
        &database,
        "oc-1",
        "m1",
        "user",
        &[&text, "not json", &nested],
    );
    add_opencode_message(&database, "oc-1", "m2", "assistant", &[&tool]);
    add_opencode_message(&database, "oc-1", "m3", "assistant", &[]);
    add_opencode_message(&database, "oc-1", "m4", "system", &[&text]);
    sample.write(
        ".config/opencode/opencode.jsonc",
        "{ // comment\n \"mcp\": {\"docs\": {\"url\": \"https://example.com//x\",},},\n}",
    );
    let mut manager = sample.manager();
    refresh(&mut manager);
    let session = only_session(&manager);
    assert_eq!(session["session_id"], "oc-1");
    assert_eq!(session["title"], "OpenCode task");
    assert_eq!(session["project"], "opencode-project");
    assert_eq!(session["model"], "claude-sonnet-4-5");
    assert_eq!(session["updated_at_ms"], 1_797_760_001_000i64);
    let expected = [("user", "Question"), ("assistant", "Tool call: bash")];
    let expected: Vec<_> = expected.map(|(a, b)| (a.to_string(), b.to_string())).into();
    assert_eq!(opened(&manager, &session), expected);
    let found = manager.discover(&Redactor::new());
    assert_eq!(names(&agent(&found, "opencode")["mcp_servers"]), ["docs"]);
    let saved = fs::read_to_string(sample.state_file()).unwrap();
    assert!(!saved.contains("hidden-database-secret"));
}

#[test]
fn opencode_projection_messages_are_read_when_there_are_no_older_rows() {
    let sample = Sample::new();
    let database = opencode_database(&sample, true);
    add_opencode_session(&database, "oc-1", "Task", 5);
    for (seq, kind, data) in [
        (1, "user", json!({"text": "Question"})),
        (2, "assistant", json!({"content": []})),
        (
            3,
            "assistant",
            json!({"content": [{"type": "text", "text": "Answer"}]}),
        ),
    ] {
        let insert = "INSERT INTO session_message VALUES (?1, 'oc-1', ?2, ?3, 1, 1, ?4)";
        let values = params![format!("sm-{seq}"), kind, seq, data.to_string()];
        database.execute(insert, values).unwrap();
    }
    let mut manager = sample.manager();
    refresh(&mut manager);
    let texts: Vec<String> = opened(&manager, &only_session(&manager))
        .into_iter()
        .map(|m| m.1)
        .collect();
    assert_eq!(texts, ["Question", "Answer"]);
}

#[test]
fn an_opencode_session_without_a_name_shows_its_first_question() {
    let sample = Sample::new();
    let database = opencode_database(&sample, true);
    let unnamed = "New session - 2026-12-20T00:00:00.000Z";
    for (id, title) in [
        ("older", unnamed),
        ("newer", ""),
        ("quiet", unnamed),
        ("named", "New sessions page"),
    ] {
        add_opencode_session(&database, id, title, 5);
    }
    let text = |text: &str| json!({"type": "text", "text": text}).to_string();
    let file = json!({"type": "file", "url": "notes.txt"}).to_string();
    add_opencode_message(&database, "older", "m1", "assistant", &[&text("Hello")]);
    add_opencode_message(
        &database,
        "older",
        "m2",
        "user",
        &["not json", &file, &text("Fix the login page")],
    );
    add_opencode_message(&database, "named", "m3", "user", &[&text("Something")]);
    let broken = "INSERT INTO message VALUES ('m0', 'older', 0, 0, 'not json')";
    database.execute(broken, []).unwrap();
    let insert = "INSERT INTO session_message VALUES ('sm-1', 'newer', 'user', 1, 1, 1, ?1)";
    let question = json!({"text": "Plan the launch"}).to_string();
    database.execute(insert, [question]).unwrap();
    let mut manager = sample.manager();
    refresh(&mut manager);
    let mut titles: Vec<(String, String)> = sessions(&manager)
        .iter()
        .map(|session| {
            let text = |name: &str| session[name].as_str().unwrap().to_string();
            (text("session_id"), text("title"))
        })
        .collect();
    titles.sort();
    let expected = [
        ("named", "New sessions page"),
        ("newer", "Plan the launch"),
        ("older", "Fix the login page"),
        ("quiet", unnamed),
    ];
    assert_eq!(titles, expected.map(|(a, b)| (a.into(), b.into())));
}

#[test]
fn opencode_ids_times_and_limits_are_safe() {
    let sample = Sample::new();
    let database = opencode_database(&sample, false);
    add_opencode_session(&database, SECRET, "Token as id", 10);
    add_opencode_session(&database, "old", "Negative time", -5);
    add_opencode_session(&database, "newest", "Newest", 20);
    let text = json!({"type": "text", "text": "Hello"}).to_string();
    add_opencode_message(&database, SECRET, "m1", "user", &[&text]);
    let mut manager = sample.manager();
    refresh(&mut manager);
    assert_eq!(sessions(&manager).len(), 3);
    let token = sessions(&manager)
        .into_iter()
        .find(|s| s["title"] == "Token as id")
        .unwrap();
    assert_eq!(opened(&manager, &token)[0].1, "Hello");
    assert!(!fs::read_to_string(sample.state_file())
        .unwrap()
        .contains(SECRET));
    let old = find(&manager, "opencode", "old");
    assert_eq!(old["updated_at_ms"], 0);

    let mut manager = sample.manager();
    manager.limits = Limits {
        files: 1,
        ..Limits::default()
    };
    manager.purge(None).unwrap();
    manager.run_import(None, true, &Redactor::new()).unwrap();
    assert_eq!(only_session(&manager)["session_id"], "newest");
}

#[test]
fn a_damaged_opencode_database_keeps_the_list_and_reports_the_error() {
    let sample = codex_sample();
    let database = opencode_database(&sample, false);
    add_opencode_session(&database, "oc-1", "Task", 5);
    drop(database);
    let mut manager = sample.manager();
    refresh(&mut manager);
    assert_eq!(sessions(&manager).len(), 2);
    fs::write(sample.home().join(OPENCODE_DB), "not a database").unwrap();
    refresh(&mut manager);
    assert_eq!(sessions(&manager).len(), 2);
    let error = manager.status()["last_error"].as_str().unwrap().to_string();
    assert!(
        error.starts_with("OpenCode history could not be read"),
        "{error}"
    );
}

#[test]
fn list_of_an_older_version_is_read_again_and_its_copies_are_deleted() {
    let sample = codex_sample();
    let old = json!({
        "auto_import": true,
        "state": "linked",
        "enabled_harnesses": {"cursor": false, "gemini": true},
        "receipts": {"codex:session:sessions/2026/01/01/rollout-one.jsonl": {}},
        "sessions": [{
            "import_key": "codex:session:sessions/2026/01/01/rollout-one.jsonl",
            "source": "codex", "session_id": "codex-session", "title": "Old title", "messages": 1,
        }],
        "session_tombstones": {"codex:session:sessions/removed.jsonl": 5},
        "vault_retention": {"max_age_days": 30, "max_count": 5},
    });
    fs::create_dir_all(sample.state_file().parent().unwrap()).unwrap();
    write_versioned(&sample.state_file(), &old).unwrap();
    let copy = sample
        .state_file()
        .with_file_name("item-0123456789abcdef.json");
    fs::write(&copy, "{}").unwrap();
    let records = [codex_meta("removed"), codex_message("user", "Removed")];
    sample.jsonl(".codex/sessions/removed.jsonl", &records);

    let mut manager = sample.manager();
    assert!(!copy.exists());
    assert_eq!(refresh(&mut manager)["newly_imported"], 0);
    let session = only_session(&manager);
    assert_eq!(session["title"], "Codex question");
    assert_eq!(session["messages"], 2);
    let found = manager.discover(&Redactor::new());
    assert_eq!(agent(&found, "cursor")["enabled"], false);
}
