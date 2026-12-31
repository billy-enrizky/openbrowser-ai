//! Reads the history that agents keep on this computer. The broker copies no messages: it lists
//! each session with a short description and reads the messages when a session is opened.

use openbrowser_broker_core::protocol::sha256_hex;
use openbrowser_broker_core::redaction::Redactor;
use regex::Regex;
use rusqlite::{params, Connection, OpenFlags};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, UNIX_EPOCH};

/// How much of the end of a session file is read when the session is opened.
pub const OPEN_BYTES: u64 = 8 * 1024 * 1024;
/// How much of the start of a session file is read to describe it.
const HEAD_BYTES: u64 = 1024 * 1024;
const REPLY_BYTES: usize = 512 * 1024;
const MESSAGE_CHARS: usize = 20_000;
const CONFIG_BYTES: u64 = 4 * 1024 * 1024;
const MAX_NAMES: usize = 100;
const NAME_CHARS: usize = 200;
const MAX_PARTS: usize = 200;

pub struct Agent {
    pub id: &'static str,
    pub name: &'static str,
    /// The agent is installed when one of these exists. All paths are relative to the home folder.
    roots: &'static [&'static str],
    sessions: &'static [&'static str],
    configs: &'static [&'static str],
    skills: &'static [&'static str],
}

pub const AGENTS: &[Agent] = &[
    Agent {
        id: "codex",
        name: "Codex",
        roots: &[".codex"],
        sessions: &[".codex/sessions", ".codex/archived_sessions"],
        configs: &[".codex/config.toml"],
        skills: &[".codex/skills"],
    },
    Agent {
        id: "claude-code",
        name: "Claude Code",
        roots: &[".claude", ".claude.json"],
        sessions: &[".claude/projects"],
        configs: &[".claude.json", ".claude/settings.json"],
        skills: &[".claude/skills"],
    },
    Agent {
        id: "antigravity",
        name: "Antigravity",
        roots: &[
            ".gemini/config",
            ".gemini/antigravity-cli",
            ".gemini/antigravity",
            ".gemini/antigravity-ide",
        ],
        sessions: &[
            ".gemini/antigravity-cli/brain",
            ".gemini/antigravity-ide/brain",
            ".gemini/antigravity/brain",
        ],
        configs: &[".gemini/config/mcp_config.json", ".gemini/settings.json"],
        skills: &[".gemini/config/skills"],
    },
    Agent {
        id: "cursor",
        name: "Cursor",
        roots: &[".cursor"],
        sessions: &[".cursor/projects"],
        configs: &[".cursor/mcp.json"],
        skills: &[".cursor/skills"],
    },
    Agent {
        id: OPENCODE,
        name: "OpenCode",
        roots: &[".config/opencode", ".local/share/opencode"],
        sessions: &[],
        configs: &[
            ".config/opencode/opencode.json",
            ".config/opencode/opencode.jsonc",
        ],
        skills: &[".config/opencode/skills", ".config/opencode/skill"],
    },
];

const OPENCODE: &str = "opencode";
const OPENCODE_DB: &str = ".local/share/opencode/opencode.db";

pub fn agent(id: &str) -> Option<&'static Agent> {
    AGENTS.iter().find(|agent| agent.id == id)
}

pub fn installed(home: &Path, agent: &Agent) -> bool {
    agent.roots.iter().any(|root| home.join(root).exists())
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub files: usize,
    pub entries: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            files: 5_000,
            entries: 100_000,
        }
    }
}

/// A session where the agent keeps it. `revision` changes when the session or its title changes.
pub struct Place {
    pub key: String,
    pub revision: String,
    pub modified_ms: i64,
    pub size: u64,
    source: Source,
}

enum Source {
    File { path: PathBuf, known: Known },
    Row(Box<Description>),
}

#[derive(Default)]
pub struct Listing {
    pub places: Vec<Place>,
    /// More sessions exist than the limit allows; the newest are kept.
    pub files_limited: bool,
    /// The search stopped early, so a missing session may still exist.
    pub scan_limited: bool,
    pub skipped: Vec<(String, &'static str)>,
}

#[derive(Default, Clone)]
pub struct Description {
    pub id: String,
    pub group: String,
    pub title: String,
    pub cwd: String,
    pub branch: String,
    pub model: String,
    pub prompt: String,
    /// Nothing when the file is too large to count.
    pub messages: Option<u64>,
    pub unreadable: u64,
}

/// Title and folder that an agent keeps in another file than the session.
#[derive(Default, Clone)]
struct Known {
    title: String,
    cwd: String,
    model: String,
}

/// An id that is safe to save: text that looks like a key is replaced by its digest.
pub fn stable_id(raw: &OsStr, redactor: &Redactor) -> String {
    match raw.to_str() {
        Some(text) if text.len() <= 500 && redactor.redact_text(text) == text => text.to_string(),
        _ => format!("sha256-{}", sha256_hex(raw.as_encoded_bytes())),
    }
}

pub fn list(
    home: &Path,
    agent: &Agent,
    limits: Limits,
    redactor: &Redactor,
) -> Result<Listing, String> {
    if agent.id == OPENCODE {
        return database_sessions(home, limits, redactor)
            .map_err(|e| format!("OpenCode history could not be read: {e}"));
    }
    let mut listing = Listing::default();
    let mut files = Vec::new();
    let mut entries_left = limits.entries;
    for base in agent.sessions {
        let mut folders = vec![home.join(base)];
        if is_linked(home, Path::new(base)) {
            listing.skipped.push((base.to_string(), "symlink_refused"));
            continue;
        }
        while let Some(folder) = folders.pop() {
            let entries = match fs::read_dir(&folder) {
                Ok(entries) => entries,
                Err(error) => {
                    listing.scan_limited |= error.kind() != io::ErrorKind::NotFound;
                    continue;
                }
            };
            for entry in entries.flatten() {
                if entries_left == 0 {
                    listing.scan_limited = true;
                    folders.clear();
                    break;
                }
                entries_left -= 1;
                let (path, Ok(kind)) = (entry.path(), entry.file_type()) else {
                    continue;
                };
                if kind.is_dir() {
                    folders.push(path);
                } else if is_session_file(agent, &path) {
                    let relative = path.strip_prefix(home).unwrap_or(&path);
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let shown = redactor.redact_text(&relative.to_string_lossy());
                    if kind.is_symlink() {
                        listing.skipped.push((shown, "symlink_refused"));
                    } else if SENSITIVE_NAME.is_match(&name) {
                        listing.skipped.push((shown, "credential_file_excluded"));
                    } else if let Ok(details) = entry.metadata() {
                        files.push((path, details));
                    }
                }
            }
        }
    }
    drop_archived_copies(home, &mut files);
    files.sort_by_key(|(_, details)| std::cmp::Reverse(details.modified().ok()));
    listing.files_limited = files.len() > limits.files;
    files.truncate(limits.files);
    let known = known_sessions(home, agent, limits);
    for (path, details) in files {
        let known = known.get(&known_id(&path)).cloned().unwrap_or_default();
        let since = details
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        let time = since.unwrap_or_default();
        let titles = sha256_hex(format!("{}\n{}", known.title, known.cwd).as_bytes());
        listing.places.push(Place {
            key: file_key(home, agent, &path, redactor),
            revision: format!("2:{}:{}:{}", time.as_nanos(), details.len(), &titles[..8]),
            modified_ms: i64::try_from(time.as_millis()).unwrap_or(0),
            size: details.len(),
            source: Source::File { path, known },
        });
    }
    Ok(listing)
}

/// Reads the start of a session. Returns nothing when it holds no conversation.
pub fn describe(agent: &Agent, place: &Place, redactor: &Redactor) -> Option<Description> {
    let (path, known) = match &place.source {
        Source::Row(description) => return Some((**description).clone()),
        Source::File { path, known } => (path, known),
    };
    let mut found = Description {
        id: file_id(path),
        ..Description::default()
    };
    let (mut messages, mut dispatched) = (0, false);
    let whole_file = place.size <= HEAD_BYTES;
    let unreadable = read_head(path, |record| {
        dispatched |= record["step_index"] == 0 && record["source"] == "SYSTEM";
        observe(agent, record, &mut found);
        if let Some(message) = message(agent.id, record) {
            messages += 1;
            if message.role == "user" && found.prompt.is_empty() {
                found.prompt = message.text;
            }
        }
        let missing = [&found.prompt, &found.cwd, &found.model];
        whole_file || missing.iter().any(|text| text.is_empty())
    });
    found.unreadable = unreadable.ok()?;
    if messages == 0 && whole_file || dispatched && found.prompt.is_empty() {
        return None;
    }
    found.messages = whole_file.then_some(messages);
    for (own, other) in [
        (&mut found.title, &known.title),
        (&mut found.cwd, &known.cwd),
        (&mut found.model, &known.model),
    ] {
        if !other.is_empty() {
            own.clone_from(other);
        }
    }
    if found.group.is_empty() {
        found.group = subagent_parent(path).unwrap_or_else(|| found.id.clone());
    }
    for id in [&mut found.id, &mut found.group] {
        *id = stable_id(OsStr::new(&*id), redactor);
    }
    Some(found)
}

pub struct Opened {
    pub messages: Vec<Value>,
    pub has_earlier: bool,
}

/// Agents that can go on with one of their own sessions, and that save its folder.
const CONTINUES: [&str; 3] = ["codex", "claude-code", OPENCODE];

/// An id that was replaced by its digest means nothing to the agent.
pub fn can_continue(agent_id: &str, session_id: &str) -> bool {
    CONTINUES.contains(&agent_id) && !session_id.is_empty() && !session_id.starts_with("sha256-")
}

/// The folder where the session with this key took place.
pub fn folder(
    home: &Path,
    agent: &Agent,
    key: &str,
    redactor: &Redactor,
) -> Result<String, String> {
    let places = list(home, agent, Limits::default(), redactor)?.places;
    places
        .iter()
        .find(|place| place.key == key)
        .and_then(|place| describe(agent, place, redactor))
        .map(|found| found.cwd)
        .ok_or_else(|| "this session is no longer on the computer".into())
}

/// Reads the newest messages of the session with this key.
pub fn open(
    home: &Path,
    agent: &Agent,
    key: &str,
    limit: usize,
    redactor: &Redactor,
) -> Result<Opened, String> {
    let mut newest = Newest::new(limit, redactor);
    if agent.id == OPENCODE {
        let id = key.rsplit_once(":session:").map_or("", |(_, id)| id);
        read_database_messages(home, id, &mut newest).map_err(|e| e.to_string())?;
    } else {
        let places = list(home, agent, Limits::default(), redactor)?.places;
        let place = places.into_iter().find(|place| place.key == key);
        let Some(Source::File { path, .. }) = place.map(|place| place.source) else {
            return Err("this session is no longer on the computer".into());
        };
        read_file_messages(&path, agent, &mut newest).map_err(|e| e.to_string())?;
    }
    newest.messages.reverse();
    Ok(Opened {
        messages: newest.messages,
        has_earlier: newest.has_earlier,
    })
}

/// Collects messages from the newest to the oldest until the reply is full.
struct Newest<'a> {
    messages: Vec<Value>,
    has_earlier: bool,
    bytes: usize,
    limit: usize,
    redactor: &'a Redactor,
}

impl<'a> Newest<'a> {
    fn new(limit: usize, redactor: &'a Redactor) -> Self {
        Self {
            messages: Vec::new(),
            has_earlier: false,
            bytes: 0,
            limit,
            redactor,
        }
    }

    /// Returns false when no more messages fit.
    fn add(&mut self, message: Message) -> bool {
        let short: String = message.text.chars().take(MESSAGE_CHARS).collect();
        let content = self.redactor.redact_text(&short);
        if self.messages.len() == self.limit || self.bytes + content.len() > REPLY_BYTES {
            self.has_earlier = true;
            return false;
        }
        self.bytes += content.len();
        self.messages
            .push(json!({"role": message.role, "kind": message.kind, "content": content}));
        true
    }
}

fn read_file_messages(path: &Path, agent: &Agent, newest: &mut Newest) -> io::Result<()> {
    let mut file = File::open(path)?;
    let start = file.metadata()?.len().saturating_sub(OPEN_BYTES);
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = Vec::new();
    file.take(OPEN_BYTES).read_to_end(&mut bytes)?;
    let mut lines: Vec<&[u8]> = bytes.split(|byte| *byte == b'\n').collect();
    if start > 0 {
        // The first line starts in the middle.
        lines.remove(0);
        newest.has_earlier = true;
    }
    for line in lines.into_iter().rev() {
        let Ok(record) = serde_json::from_slice::<Value>(line) else {
            continue;
        };
        if let Some(message) = message(agent.id, &record) {
            if !newest.add(message) {
                break;
            }
        }
    }
    Ok(())
}

/// Calls `visit` for each JSON object at the start of the file until it returns false.
/// Returns how many lines could not be read.
fn read_head(path: &Path, mut visit: impl FnMut(&Value) -> bool) -> io::Result<u64> {
    let mut reader = BufReader::new(File::open(path)?.take(HEAD_BYTES));
    let (mut line, mut unreadable) = (Vec::new(), 0);
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            return Ok(unreadable);
        }
        if line.trim_ascii().is_empty() {
            continue;
        }
        match serde_json::from_slice::<Value>(&line) {
            Ok(record) if record.is_object() => {
                if !visit(&record) {
                    return Ok(unreadable);
                }
            }
            // The last line is cut when the file is larger than the part that is read.
            _ if reader.get_ref().limit() == 0 && !line.ends_with(b"\n") => return Ok(unreadable),
            _ => unreadable += 1,
        }
    }
}

struct Message {
    role: &'static str,
    kind: &'static str,
    text: String,
}

fn role(value: &Value) -> Option<&'static str> {
    match value.as_str()? {
        "user" => Some("user"),
        "assistant" => Some("assistant"),
        _ => None,
    }
}

/// Text that agents add in front of the first question.
const CODEX_CONTEXT: &[&str] = &[
    "# AGENTS.md instructions",
    "<skills_instructions>",
    "<environment_context>",
    "<permissions instructions>",
    "<INSTRUCTIONS>",
    "<user_instructions>",
];

fn message(agent_id: &str, record: &Value) -> Option<Message> {
    let mut kind = "chat";
    let (role, text) = match agent_id {
        "codex" => {
            let payload = &record["payload"];
            let is_message = matches!(payload["type"].as_str(), None | Some("message"));
            if record["type"] != "response_item" || !is_message {
                return None;
            }
            let (role, (text, _)) = (role(&payload["role"])?, text_of(&payload["content"]));
            let start = text.trim_start();
            if role == "user" && CODEX_CONTEXT.iter().any(|known| start.starts_with(known)) {
                return None;
            }
            (role, text)
        }
        "antigravity" => {
            let content = record["content"].as_str()?;
            match (record["source"].as_str()?, record["type"].as_str()?) {
                ("USER_EXPLICIT" | "USER", "USER_INPUT" | "REQUEST") => {
                    ("user", antigravity_question(content))
                }
                ("MODEL", "PLANNER_RESPONSE") => ("assistant", antigravity_answer(content)),
                _ => return None,
            }
        }
        // Claude Code and Cursor
        _ => {
            let own = &record["message"];
            let is_note = record["isMeta"] == true || record["synthetic_reason"].is_string();
            let role = role(&own["role"]).or_else(|| role(&record["role"]))?;
            if is_note && role == "user" {
                return None;
            }
            let content = if own["content"].is_null() {
                &record["content"]
            } else {
                &own["content"]
            };
            let (mut text, tools) = text_of(content);
            if agent_id == "cursor" && role == "user" {
                text = cursor_question(&text);
            }
            if text.trim().is_empty() && !tools.is_empty() {
                kind = "tool";
                text = tool_text(&tools);
            }
            (role, text)
        }
    };
    let text = text.trim().to_string();
    (!text.is_empty()).then_some(Message { role, kind, text })
}

fn tool_text(tools: &[String]) -> String {
    format!("Tool call: {}", tools[..tools.len().min(10)].join(", "))
}

/// The text blocks of a message, and the names of the tools it calls.
fn text_of(content: &Value) -> (String, Vec<String>) {
    if let Some(text) = content.as_str() {
        return (text.to_string(), Vec::new());
    }
    let (mut texts, mut tools) = (Vec::new(), Vec::new());
    for block in content.as_array().into_iter().flatten() {
        match block["type"].as_str() {
            Some("text" | "input_text" | "output_text") => texts.extend(block["text"].as_str()),
            Some("tool" | "tool_use" | "tool-call") => {
                let name = block["name"].as_str().or_else(|| block["tool"].as_str());
                tools.extend(name.map(|name| name.chars().take(NAME_CHARS).collect::<String>()));
            }
            _ => {}
        }
    }
    (texts.join("\n"), tools)
}

fn pattern(text: &str) -> Regex {
    Regex::new(text).expect("fixed pattern")
}

static SENSITIVE_NAME: LazyLock<Regex> = LazyLock::new(|| {
    pattern(
        r"(?i)(?:^|[^a-z])(?:auth|tokens?|credentials?|secrets?|passwords?|passwds?|passphrases?|private|apikey|keychain|oauth|authorization)(?:[^a-z]|$)|(?:^|[_-])keys?(?:[_-]|\.|$)|id[_-]?(?:rsa|ed25519|dsa|ecdsa)(?:[^a-z]|$)|\.env",
    )
});
static LEADING_NOTES: LazyLock<Regex> = LazyLock::new(|| {
    pattern(r"(?is)^\s*(?:<timestamp>.*?</timestamp>\s*|<orca_context>.*?</orca_context>\s*)+")
});
static ANTIGRAVITY_ECHO: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"(?ims)(?:^|\n)user\s*<USER_REQUEST>.*"));
static ANTIGRAVITY_NOTES: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"(?is)\s*<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>\s*$"));

/// The text between two tags, or the whole text without them.
fn between<'a>(text: &'a str, open: &str, close: &str) -> &'a str {
    let Some((_, after)) = text.split_once(open) else {
        return text;
    };
    after.rsplit_once(close).map_or(after, |(inside, _)| inside)
}

fn antigravity_question(content: &str) -> String {
    let text = between(content, "<USER_REQUEST>", "</USER_REQUEST>");
    let text = LEADING_NOTES.replace(text, "").trim().to_string();
    if text.starts_with("[Orca:") && text.ends_with(']') {
        return String::new();
    }
    text
}

fn antigravity_answer(content: &str) -> String {
    let text = ANTIGRAVITY_ECHO.replace(content.trim(), "");
    ANTIGRAVITY_NOTES.replace(&text, "").into_owned()
}

fn cursor_question(text: &str) -> String {
    let text = LEADING_NOTES.replace(text, "");
    if text.starts_with("<user_info>") && !text.contains("<user_query>") {
        return String::new();
    }
    between(&text, "<user_query>", "</user_query>").to_string()
}

/// Fills in what a record says about its session.
fn observe(agent: &Agent, record: &Value, found: &mut Description) {
    let set = |target: &mut String, value: &Value| {
        if let Some(text) = value
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            *target = text.chars().take(1000).collect();
        }
    };
    let payload = &record["payload"];
    match agent.id {
        "codex" if record["type"] == "session_meta" => {
            set(&mut found.id, &payload["session_id"]);
            set(&mut found.id, &payload["id"]);
            set(&mut found.cwd, &payload["cwd"]);
            set(&mut found.model, &payload["model"]);
            set(&mut found.branch, &payload["git_branch"]);
            set(&mut found.branch, &payload["git"]["branch"]);
        }
        "codex" if record["type"] == "turn_context" => {
            set(&mut found.cwd, &payload["cwd"]);
            set(&mut found.model, &payload["model"]);
        }
        "claude-code" => {
            set(&mut found.group, &record["sessionId"]);
            set(&mut found.cwd, &record["cwd"]);
            set(&mut found.branch, &record["gitBranch"]);
            set(&mut found.model, &record["message"]["model"]);
            if record["type"] == "ai-title" {
                set(&mut found.title, &record["aiTitle"]);
            }
        }
        _ => set(&mut found.model, &record["model"]),
    }
}

fn is_session_file(agent: &Agent, path: &Path) -> bool {
    if path.extension() != Some(OsStr::new("jsonl")) {
        return false;
    }
    let folder = |level: usize| path.ancestors().nth(level).and_then(Path::file_name);
    match agent.id {
        "antigravity" => {
            let in_logs = folder(1) == Some(OsStr::new("logs"))
                && folder(2) == Some(OsStr::new(".system_generated"));
            let full = path.with_file_name("transcript_full.jsonl");
            let name = path.file_name();
            in_logs
                && (name == full.file_name()
                    || name == Some(OsStr::new("transcript.jsonl")) && !full.exists())
        }
        "cursor" => path
            .components()
            .any(|c| c.as_os_str() == "agent-transcripts"),
        _ => true,
    }
}

/// The folder below `brain` names an Antigravity conversation. Other agents use the file name.
fn known_id(path: &Path) -> String {
    let mut parts = path.components().map(Component::as_os_str);
    let conversation = parts.find(|part| *part == "brain").and(parts.next());
    let name = conversation.or(path.file_stem()).unwrap_or_default();
    name.to_string_lossy().into_owned()
}

fn file_id(path: &Path) -> String {
    known_id(path)
}

fn subagent_parent(path: &Path) -> Option<String> {
    let folder = path.parent()?;
    let parent = folder.parent()?.file_name()?.to_string_lossy();
    (folder.file_name()? == "subagents").then(|| parent.into_owned())
}

/// `codex:session:sessions/2026/...`, the same form in which removed sessions are remembered.
fn file_key(home: &Path, agent: &Agent, path: &Path, redactor: &Redactor) -> String {
    let relative = path.strip_prefix(home).unwrap_or(path);
    let inside: PathBuf = relative.components().skip(1).collect();
    let mut id = stable_id(inside.as_os_str(), redactor);
    if cfg!(windows) {
        id = id.replace('\\', "/");
    }
    format!("{}:session:{id}", agent.id)
}

/// Codex moves old sessions to a second folder and can leave the first file in place.
fn drop_archived_copies(home: &Path, files: &mut Vec<(PathBuf, fs::Metadata)>) {
    let (active, archived) = (
        home.join(".codex/sessions"),
        home.join(".codex/archived_sessions"),
    );
    let tails = files
        .iter()
        .filter_map(|(path, _)| path.strip_prefix(&active).ok());
    let tails: BTreeSet<PathBuf> = tails.map(Path::to_path_buf).collect();
    files.retain(|(path, _)| {
        !path
            .strip_prefix(&archived)
            .is_ok_and(|tail| tails.contains(tail))
    });
}

/// True when a part of the path below the home folder is a link.
fn is_linked(home: &Path, relative: &Path) -> bool {
    let mut path = home.to_path_buf();
    relative.components().any(|part| {
        path.push(part);
        path.is_symlink()
    })
}

fn read_config(home: &Path, relative: &Path) -> Option<Value> {
    let path = home.join(relative);
    let details = fs::symlink_metadata(&path).ok()?;
    if is_linked(home, relative) || !details.is_file() || details.len() > CONFIG_BYTES {
        return None;
    }
    let text = fs::read_to_string(path).ok()?;
    if relative.extension() == Some(OsStr::new("toml")) {
        return serde_json::to_value(toml::from_str::<toml::Value>(&text).ok()?).ok();
    }
    serde_json::from_str(&text)
        .or_else(|_| serde_json::from_str(&without_comments(&text)))
        .ok()
}

/// JSON without comments and without commas in front of a closing bracket.
pub fn without_comments(text: &str) -> String {
    let mut clean = String::with_capacity(text.len());
    let (mut rest, mut in_string) = (text.chars().peekable(), false);
    while let Some(c) = rest.next() {
        match (in_string, c, rest.peek()) {
            (true, '\\', _) => {
                clean.push(c);
                clean.extend(rest.next());
            }
            (false, '/', Some('/')) => while rest.next_if(|c| *c != '\n').is_some() {},
            (false, '/', Some('*')) => {
                rest.next();
                while let Some(c) = rest.next() {
                    if c == '*' && rest.next_if_eq(&'/').is_some() {
                        break;
                    }
                }
            }
            (false, '}' | ']', _) => {
                if clean.trim_end().ends_with(',') {
                    clean.truncate(clean.trim_end().len() - 1);
                }
                clean.push(c);
            }
            _ => {
                in_string ^= c == '"';
                clean.push(c);
            }
        }
    }
    clean
}

fn shown_name(name: &str, redactor: &Redactor) -> Value {
    let name: String = name.chars().take(NAME_CHARS).collect();
    json!({"name": redactor.redact_text(&name)})
}

/// Names of the tool servers in the agent's settings. Their addresses and keys are never read out.
pub fn tool_servers(home: &Path, agent: &Agent, redactor: &Redactor) -> Vec<Value> {
    let mut names = Vec::new();
    for relative in agent.configs {
        let Some(config) = read_config(home, Path::new(relative)) else {
            continue;
        };
        let projects = config["projects"].as_object().map(Map::values);
        for scope in std::iter::once(&config).chain(projects.into_iter().flatten()) {
            let servers = ["mcpServers", "mcp_servers", "mcp"]
                .iter()
                .find_map(|key| scope[key].as_object());
            let servers = servers.into_iter().flatten();
            names.extend(
                servers
                    .filter(|(_, server)| server.is_object())
                    .map(|(name, _)| name.clone()),
            );
        }
    }
    names.truncate(MAX_NAMES);
    names
        .iter()
        .map(|name| shown_name(name, redactor))
        .collect()
}

pub fn skills(home: &Path, agent: &Agent, redactor: &Redactor) -> Vec<Value> {
    let mut found = BTreeSet::new();
    for relative in agent.skills {
        if is_linked(home, Path::new(relative)) {
            continue;
        }
        for entry in fs::read_dir(home.join(relative))
            .into_iter()
            .flatten()
            .flatten()
        {
            let file = entry.path().join("SKILL.md");
            let is_folder = entry.file_type().is_ok_and(|kind| kind.is_dir());
            if !is_folder || !fs::symlink_metadata(&file).is_ok_and(|details| details.is_file()) {
                continue;
            }
            found.insert(
                skill_name(&file)
                    .unwrap_or_else(|| entry.file_name().to_string_lossy().into_owned()),
            );
            if found.len() == MAX_NAMES {
                break;
            }
        }
    }
    found
        .iter()
        .take(MAX_NAMES)
        .map(|name| shown_name(name, redactor))
        .collect()
}

/// The name in the header of a skill file.
fn skill_name(path: &Path) -> Option<String> {
    let mut start = String::new();
    File::open(path)
        .ok()?
        .take(16 * 1024)
        .read_to_string(&mut start)
        .ok()?;
    crate::skills::header_value(&start, "name")
}

/// Titles and folders that Antigravity and Cursor keep outside the session files, by session id.
fn known_sessions(home: &Path, agent: &Agent, limits: Limits) -> BTreeMap<String, Known> {
    let text = |value: &Value| value.as_str().unwrap_or("").trim().to_string();
    let mut found = BTreeMap::new();
    if agent.id == "antigravity" {
        for base in agent.sessions {
            let root = Path::new(base).parent().unwrap_or(Path::new(""));
            let projects = read_config(home, &root.join("projects.json")).unwrap_or_default();
            let folder_of = |id: &str| {
                let pairs = projects.as_object().into_iter().flatten();
                pairs
                    .filter(|(_, value)| *value == id)
                    .map(|(path, _)| path.clone())
                    .next()
            };
            let details = root.join("cache/conversation_metadata.json");
            let details = read_config(home, &details).unwrap_or_default();
            for (id, value) in details["conversations"].as_object().into_iter().flatten() {
                let summary = &value["summary"];
                let folder = summary["ProjectID"].as_str().and_then(folder_of);
                let address = summary["WorkspaceURIs"][0].as_str();
                let folder = folder.or_else(|| {
                    let path = url::Url::parse(address?).ok()?.to_file_path().ok()?;
                    Some(path.to_string_lossy().into_owned())
                });
                let known = Known {
                    title: text(&summary["Title"]),
                    cwd: folder.unwrap_or_default(),
                    model: String::new(),
                };
                found.insert(id.clone(), known);
            }
        }
    }
    let chats = Path::new(".cursor/chats");
    if agent.id == "cursor" && !is_linked(home, chats) {
        let folders = |path: PathBuf| {
            let entries = fs::read_dir(path).into_iter().flatten().flatten();
            entries.filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        };
        let all = folders(home.join(chats)).flat_map(|workspace| folders(workspace.path()));
        for chat in all.take(limits.files) {
            let path = chat.path().join("meta.json");
            let relative = path.strip_prefix(home).unwrap_or(&path);
            if let Some(details) = read_config(home, relative) {
                let known = Known {
                    title: text(&details["title"]),
                    cwd: text(&details["cwd"]),
                    model: text(&details["model"]),
                };
                found.insert(chat.file_name().to_string_lossy().into_owned(), known);
            }
        }
    }
    found
}

/// Opens the OpenCode database for reading only. Queries name every column they use, so tables
/// with accounts and keys are never touched.
fn database(home: &Path) -> rusqlite::Result<Option<Connection>> {
    let path = home.join(OPENCODE_DB);
    let is_file = fs::symlink_metadata(&path).is_ok_and(|details| details.is_file());
    if !is_file || is_linked(home, Path::new(OPENCODE_DB)) {
        return Ok(None);
    }
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let connection = Connection::open_with_flags(path, flags)?;
    connection.busy_timeout(Duration::from_millis(500))?;
    connection.execute_batch("PRAGMA query_only = ON;")?;
    Ok(Some(connection))
}

fn has_table(connection: &Connection, name: &str) -> rusqlite::Result<bool> {
    let query = "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1";
    connection
        .query_row(query, [name], |row| row.get::<_, i64>(0))
        .map(|count| count > 0)
}

/// The first question of a session that OpenCode has not named yet.
fn first_question(connection: &Connection, session: &str) -> rusqlite::Result<String> {
    let role = "CASE WHEN json_valid(m.data) THEN json_extract(m.data, '$.role') END = 'user'";
    let older = format!(
        "SELECT p.data FROM message m JOIN part p ON p.message_id = m.id
         WHERE m.session_id = ?1 AND length(p.data) < 1000000 AND {role}
         ORDER BY m.time_created, m.rowid, p.time_created, p.rowid LIMIT 20"
    );
    let newer = "SELECT data FROM session_message
         WHERE session_id = ?1 AND length(data) < 1000000 AND type = 'user' ORDER BY seq LIMIT 1";
    for (tables, query) in [
        (vec!["message", "part"], older.as_str()),
        (vec!["session_message"], newer),
    ] {
        let mut present = true;
        for table in tables {
            present &= has_table(connection, table)?;
        }
        if !present {
            continue;
        }
        let mut statement = connection.prepare_cached(query)?;
        let rows = statement.query_map([session], |row| row.get::<_, String>(0))?;
        let question = rows.flatten().find_map(|data| {
            let data: Value = serde_json::from_str(&data).ok()?;
            let text = data["text"].as_str()?.trim();
            (!text.is_empty()).then(|| text.to_string())
        });
        if let Some(question) = question {
            return Ok(question);
        }
    }
    Ok(String::new())
}

fn database_sessions(
    home: &Path,
    limits: Limits,
    redactor: &Redactor,
) -> rusqlite::Result<Listing> {
    let mut listing = Listing::default();
    let Some(connection) = database(home)? else {
        return Ok(listing);
    };
    let (mut updated, mut messages) = ("COALESCE(s.time_updated, 0)".to_string(), "0".to_string());
    for table in ["message", "session_message"] {
        if has_table(&connection, table)? {
            let of_session = format!("FROM {table} WHERE session_id = s.id");
            updated += &format!(", COALESCE((SELECT MAX(time_updated) {of_session}), 0)");
            messages += &format!(", (SELECT COUNT(*) {of_session})");
        }
    }
    let query = format!(
        "SELECT s.id, s.parent_id, s.title, s.directory, s.model, MAX({updated}, 0) AS updated,
         MAX({messages}, 0) FROM session s ORDER BY updated DESC, s.id LIMIT ?1"
    );
    let mut statement = connection.prepare(&query)?;
    let rows = statement.query_map([limits.files as i64 + 1], |row| {
        let text = |index| {
            row.get::<_, Option<String>>(index)
                .map(Option::unwrap_or_default)
        };
        let (updated, messages): (i64, i64) = (row.get(5)?, row.get(6)?);
        Ok((
            text(0)?,
            text(1)?,
            text(2)?,
            text(3)?,
            text(4)?,
            updated,
            messages,
        ))
    })?;
    for row in rows {
        let (id, parent, mut title, cwd, model, updated, messages) = row?;
        let title_digest = sha256_hex(title.as_bytes());
        let mut prompt = String::new();
        if title.is_empty() || title.starts_with("New session - ") {
            prompt = first_question(&connection, &id)?;
            if !prompt.is_empty() {
                title.clear();
            }
        }
        let id = stable_id(OsStr::new(&id), redactor);
        let model = serde_json::from_str::<Value>(&model)
            .ok()
            .and_then(|m| {
                m["id"]
                    .as_str()
                    .or(m["modelID"].as_str())
                    .map(str::to_string)
            })
            .unwrap_or(model);
        listing.places.push(Place {
            key: format!("{OPENCODE}:session:{id}"),
            revision: format!("2:{updated}:{messages}:{}", &title_digest[..8]),
            modified_ms: updated,
            size: 0,
            source: Source::Row(Box::new(Description {
                group: if parent.is_empty() {
                    id.clone()
                } else {
                    stable_id(OsStr::new(&parent), redactor)
                },
                id,
                title,
                cwd,
                model,
                prompt,
                messages: Some(messages.unsigned_abs()),
                ..Description::default()
            })),
        });
    }
    listing.files_limited = listing.places.len() > limits.files;
    listing.places.truncate(limits.files);
    Ok(listing)
}

fn read_database_messages(home: &Path, id: &str, newest: &mut Newest) -> rusqlite::Result<()> {
    let Some(connection) = database(home)? else {
        return Ok(());
    };
    let mut statement = connection.prepare("SELECT id FROM session")?;
    let ids = statement.query_map([], |row| row.get::<_, String>(0))?;
    let same = |raw: &String| stable_id(OsStr::new(raw), newest.redactor) == id;
    let Some(session) = ids.flatten().find(same) else {
        return Ok(());
    };
    let parsed = |text: Option<String>| -> Value {
        text.and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    };
    if has_table(&connection, "message")? && has_table(&connection, "part")? {
        let mut messages = connection.prepare(
            "SELECT id, data FROM message WHERE session_id = ?1 ORDER BY time_created DESC, rowid DESC",
        )?;
        let mut parts = connection.prepare(
            "SELECT data FROM part WHERE message_id = ?1 AND length(data) < 1000000
             ORDER BY time_created, rowid LIMIT ?2",
        )?;
        let rows = messages.query_map([&session], |row| {
            Ok((row.get::<_, String>(0)?, row.get(1)?))
        })?;
        for (message_id, data) in rows.flatten() {
            let Some(role) = role(&parsed(data)["role"]) else {
                continue;
            };
            let blocks =
                parts.query_map(params![message_id, MAX_PARTS as i64], |row| row.get(0))?;
            let blocks: Vec<Value> = blocks.flatten().map(parsed).collect();
            if !add_blocks(newest, role, &Value::Array(blocks)) {
                return Ok(());
            }
        }
    }
    if newest.messages.is_empty() && has_table(&connection, "session_message")? {
        let mut messages = connection.prepare(
            "SELECT type, data FROM session_message WHERE session_id = ?1 ORDER BY seq DESC, rowid DESC",
        )?;
        let rows = messages.query_map([&session], |row| {
            Ok((row.get::<_, String>(0)?, row.get(1)?))
        })?;
        for (kind, data) in rows.flatten() {
            let data = parsed(data);
            let content = if kind == "user" {
                &data["text"]
            } else {
                &data["content"]
            };
            if let Some(role) = role(&json!(kind)) {
                if !add_blocks(newest, role, content) {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

/// Adds one message made of text and tool blocks. Returns false when no more messages fit.
fn add_blocks(newest: &mut Newest, role: &'static str, content: &Value) -> bool {
    let (text, tools) = text_of(content);
    let (kind, text) = match (text.trim().is_empty(), tools.is_empty()) {
        (false, _) => ("chat", text),
        (true, false) => ("tool", tool_text(&tools)),
        (true, true) => return true,
    };
    newest.add(Message { role, kind, text })
}
