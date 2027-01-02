use crate::platform::{self, KnownProcess, ProcessTree, RealPath, RecordedTree, SpawnedTree};
use crate::store::{new_id, now_ms, read_versioned, set_aside, write_versioned};
use openbrowser_broker_core::output::{Format, OutputRedactor};
use openbrowser_broker_core::protocol::digest_value;
use openbrowser_broker_core::redaction::Redactor;
use openbrowser_broker_core::shell_env::ShellEnvSnapshot;
use openbrowser_broker_core::stream_parser::json_char_bytes;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::{watch, Mutex};

pub const SAFE_RUN_ENV_KEYS: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "CODEX_HOME",
    "CLAUDE_CONFIG_DIR",
    "CURSOR_CONFIG_DIR",
    "OPENCODE_CONFIG_DIR",
    "HOMEBREW_PREFIX",
    "NVM_DIR",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GOPATH",
    "PYENV_ROOT",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "SYSTEMDRIVE",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "USERNAME",
];

/// Basic account, locale and temp variables every command needs. Windows programs fail to
/// start without most of these. The last two lead PowerShell to its saved list of commands;
/// without it, PowerShell reads every module before each command.
#[cfg(windows)]
const ALWAYS_PASSED: &[&str] = &[
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "LOCALAPPDATA",
    "PSMODULEANALYSISCACHEPATH",
    "USERPROFILE",
    "APPDATA",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROGRAMDATA",
    "PROGRAMFILES",
];
#[cfg(not(windows))]
const ALWAYS_PASSED: &[&str] = &[
    "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR",
];

/// How long output may stay open after the program itself has ended.
const OUTPUT_GRACE: Duration = Duration::from_millis(500);
/// How long to wait for output once everything the program started has been ended.
const OUTPUT_LIMIT: Duration = Duration::from_secs(5);
/// How long a stop waits for the last output and the exit code.
const STOP_LIMIT: Duration = Duration::from_secs(8);
/// How often a running program is checked for children that leave its group.
const OBSERVE_EVERY: Duration = Duration::from_millis(250);

/// The end of the output is kept, because it holds the error of a failed command.
const MAX_OUTPUT_BYTES: usize = 256 * 1024;
const MAX_RECORDS: usize = 200;
const MAX_RECORDS_WITH_OUTPUT: usize = 20;
const MAX_LISTED_OUTPUT_BYTES: usize = 512 * 1024;
const MAX_REQUESTS: usize = 200;

pub const MIN_POSITIVE_TIMEOUT_SECONDS: f64 = 0.1;
pub const MAX_TIMEOUT_SECONDS: f64 = 3600.0;

pub fn normalize_timeout_seconds(raw: f64) -> Result<f64, String> {
    if !raw.is_finite() {
        return Err("timeout_seconds must be a finite number".into());
    }
    if raw < 0.0 {
        return Err("timeout_seconds must be zero or a positive finite number".into());
    }
    if raw == 0.0 {
        return Ok(0.0);
    }
    Ok(raw.clamp(MIN_POSITIVE_TIMEOUT_SECONDS, MAX_TIMEOUT_SECONDS))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub request_id: String,
    pub argv: Vec<String>,
    pub display_argv: Vec<String>,
    pub cwd: String,
    pub env_keys: Vec<String>,
    pub permission_mode: String,
    pub provenance: Value,
    pub timeout_seconds: f64,
    pub thread_id: Option<String>,
    pub command_hash: String,
    pub requires_approval: bool,
    pub status: String, // pending | approved | declined | cancelled | consumed
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerminalRecord {
    pub terminal_id: String,
    pub request_id: Option<String>,
    pub argv: Vec<String>,
    pub display_argv: Vec<String>,
    pub cwd: String,
    pub permission_mode: String,
    pub provenance: Value,
    pub pid: Option<u32>,
    pub pgid: Option<i32>,
    pub status: String, // running | stopping | exited | failed | orphaned
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub timed_out: bool,
    /// True when the user ended the command.
    #[serde(default)]
    pub stopped: bool,
    pub output: String,
    #[serde(default)]
    pub output_bytes: u64,
    #[serde(default)]
    pub output_truncated: bool,
    pub started_at_ms: i64,
    pub finished_at_ms: Option<i64>,
    pub process_tree_gone: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub leader_started_at_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub escaped: Vec<KnownProcess>,
}

impl TerminalRecord {
    fn is_running(&self) -> bool {
        matches!(self.status.as_str(), "starting" | "running" | "stopping")
    }

    fn tree(&self) -> RecordedTree {
        RecordedTree {
            pgid: self.pgid,
            started_at_ms: self.started_at_ms,
            leader_started_at_ms: self.leader_started_at_ms,
            escaped: self.escaped.clone(),
        }
    }
}

/// What a callback does with a piece of output or an ended command. An error means that it could
/// not be recorded.
pub type Recorded = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
/// Receives clean output, and whether it came from the error stream.
pub type OnOutput = Arc<dyn Fn(String, bool) -> Recorded + Send + Sync>;
pub type OnExit = Arc<dyn Fn(TerminalRecord) -> Recorded + Send + Sync>;

pub struct Launch {
    pub terminal_id: String,
    pub request: ApprovalRequest,
    pub redactor: Redactor,
    pub shell_env: Option<ShellEnvSnapshot>,
    pub extra_env: BTreeMap<String, String>,
    pub stdin: Option<String>,
    /// How the program writes its normal output. Its error stream is always plain text.
    pub format: Format,
}

#[derive(Clone)]
struct Running {
    tree: Arc<ProcessTree>,
    /// The command is over and its end is being recorded.
    over: bool,
    ended: watch::Receiver<bool>,
}

pub struct TerminalManager {
    state_path: PathBuf,
    pub approvals: BTreeMap<String, ApprovalRequest>,
    pub records: BTreeMap<String, TerminalRecord>,
    running: HashMap<String, Running>,
}

impl TerminalManager {
    pub fn open(state_path: PathBuf) -> Result<Self, String> {
        let (_, data) = read_versioned(&state_path)?;
        let records = match data.map(serde_json::from_value).transpose() {
            Ok(records) => records.unwrap_or_default(),
            Err(_) => {
                set_aside(&state_path)?;
                BTreeMap::new()
            }
        };
        Ok(Self {
            state_path,
            approvals: BTreeMap::new(),
            records,
            running: HashMap::new(),
        })
    }

    pub fn persist(&mut self) -> Result<(), String> {
        self.forget_old_records();
        let val = serde_json::to_value(&self.records).map_err(|e| e.to_string())?;
        write_versioned(&self.state_path, &val)
    }

    fn forget_old_records(&mut self) {
        let mut ended: Vec<(i64, String)> = self
            .records
            .values()
            .filter(|record| !record.is_running())
            .map(|record| (record.started_at_ms, record.terminal_id.clone()))
            .collect();
        ended.sort();
        let excess = self.records.len().saturating_sub(MAX_RECORDS);
        for (_, id) in ended.drain(..excess.min(ended.len())) {
            self.records.remove(&id);
        }
        let old = ended.len().saturating_sub(MAX_RECORDS_WITH_OUTPUT);
        for (_, id) in ended.drain(..old) {
            if let Some(record) = self.records.get_mut(&id) {
                drop_output(record);
            }
        }
    }

    /// Ends the commands that an earlier broker left running.
    pub fn reconcile(&mut self) -> Result<Vec<TerminalRecord>, String> {
        let mut reconciled = Vec::new();
        for rec in self.records.values_mut().filter(|rec| rec.is_running()) {
            rec.process_tree_gone = platform::stop_recorded(&rec.tree());
            rec.status = ended_status(rec.process_tree_gone, "failed");
            rec.error = Some("OpenBrowser was restarted while this command was running.".into());
            rec.finished_at_ms = Some(now_ms());
            reconciled.push(rec.clone());
        }
        if !reconciled.is_empty() {
            self.persist()?;
        }
        Ok(reconciled)
    }

    /// EX09 / EX10: Creates a canonical hash-bound approval request.
    /// Page-derived commands require explicit approval in EVERY permission mode, including full-access.
    #[allow(clippy::too_many_arguments)]
    pub fn request_command(
        &mut self,
        argv: Vec<String>,
        cwd: String,
        env_keys: Vec<String>,
        permission_mode: String,
        provenance: Value,
        timeout_seconds: f64,
        thread_id: Option<String>,
    ) -> Result<ApprovalRequest, String> {
        if argv.is_empty() || argv.iter().any(|a| a.contains('\0')) {
            return Err("argv must be a non-empty array without NUL bytes".into());
        }
        let cwd_path = Path::new(&cwd);
        if !cwd_path.is_dir() {
            return Err(format!("cwd is not an existing directory: {cwd}"));
        }
        let refused = env_keys
            .iter()
            .find(|key| !SAFE_RUN_ENV_KEYS.contains(&key.as_str()));
        if let Some(key) = refused {
            return Err(format!("the variable {key} cannot be passed to a command"));
        }
        let prov_kind = provenance
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("user");
        let requires_approval = prov_kind == "page" || permission_mode != "full-access";
        let timeout_seconds = normalize_timeout_seconds(timeout_seconds)?;
        self.make_room_for_a_request()?;
        let canonical_target = json!({
            "argv": argv,
            "cwd": cwd,
            "env_keys": env_keys,
            "permission_mode": permission_mode,
            "provenance": provenance,
            "timeout_seconds": timeout_seconds,
        });
        let command_hash = digest_value(&canonical_target);
        let request_id = new_id();
        let req = ApprovalRequest {
            request_id: request_id.clone(),
            display_argv: argv.clone(),
            argv,
            cwd,
            env_keys,
            permission_mode,
            provenance,
            timeout_seconds,
            thread_id,
            command_hash,
            requires_approval,
            status: "pending".into(),
            created_at_ms: now_ms(),
        };
        self.approvals.insert(request_id, req.clone());
        Ok(req)
    }

    fn make_room_for_a_request(&mut self) -> Result<(), String> {
        while self.approvals.len() >= MAX_REQUESTS {
            let answered = self
                .approvals
                .values()
                .filter(|request| matches!(request.status.as_str(), "consumed" | "declined"))
                .min_by_key(|request| request.created_at_ms)
                .map(|request| request.request_id.clone())
                .ok_or("too many commands are waiting for an answer")?;
            self.approvals.remove(&answered);
        }
        Ok(())
    }

    pub fn decide_approval(
        &mut self,
        request_id: &str,
        decision: &str,
        command_hash: Option<&str>,
    ) -> Result<ApprovalRequest, String> {
        let req = self
            .approvals
            .get_mut(request_id)
            .ok_or_else(|| "unknown approval request".to_string())?;
        if req.status != "pending" {
            return Err(format!(
                "approval already decided with status '{}'",
                req.status
            ));
        }
        if let Some(h) = command_hash {
            if h != req.command_hash {
                return Err(
                    "approve_then_change_argv: command_hash mismatch invalidates approval".into(),
                );
            }
        }
        match decision {
            "approve" | "approved" => req.status = "approved".into(),
            "decline" | "declined" | "deny" => req.status = "declined".into(),
            _ => return Err("decision must be approve or decline".into()),
        }
        Ok(req.clone())
    }

    /// The request as it stands, without using it up.
    pub fn peek_approval(&self, request_id: &str) -> Result<&ApprovalRequest, String> {
        self.approvals
            .get(request_id)
            .ok_or_else(|| "unknown approval request".to_string())
    }

    /// The start was refused before the approval was used: the command waits for the person again,
    /// so its card comes back and they can run it later or decline it.
    pub fn reopen_approval(&mut self, request_id: &str) {
        if let Some(req) = self.approvals.get_mut(request_id) {
            if req.status == "approved" {
                req.status = "pending".into();
            }
        }
    }

    pub fn consume_approved(
        &mut self,
        request_id: &str,
        expected_hash: Option<&str>,
    ) -> Result<ApprovalRequest, String> {
        let req = self
            .approvals
            .get_mut(request_id)
            .ok_or_else(|| "unknown approval request".to_string())?;
        let unasked = !req.requires_approval && req.status == "pending";
        if req.status != "approved" && !unasked {
            return Err(format!(
                "permission_denied: approval status is '{}', expected 'approved'",
                req.status
            ));
        }
        if let Some(h) = expected_hash {
            if h != req.command_hash {
                return Err("approval command_hash mismatch".into());
            }
        }
        req.status = "consumed".into();
        Ok(req.clone())
    }

    pub fn has_active_in_path(&self, root: &Path) -> bool {
        let canon = root.real_path().unwrap_or_else(|_| root.to_path_buf());
        self.records.values().any(|rec| {
            let cwd = Path::new(&rec.cwd)
                .real_path()
                .unwrap_or_else(|_| PathBuf::from(&rec.cwd));
            rec.is_running() && cwd.starts_with(&canon)
        })
    }

    /// Lists the commands, oldest first. Together their outputs fit in one message.
    pub fn list_records(&self) -> Vec<TerminalRecord> {
        let mut items: Vec<TerminalRecord> = self.records.values().cloned().collect();
        items.sort_by_key(|r| r.started_at_ms);
        let mut room = MAX_LISTED_OUTPUT_BYTES;
        for record in items.iter_mut().rev() {
            let size = record.output.chars().map(json_char_bytes).sum();
            match room.checked_sub(size) {
                Some(left) => room = left,
                None => drop_output(record),
            }
        }
        items
    }

    pub fn list_approvals(&self) -> Vec<ApprovalRequest> {
        let mut items: Vec<ApprovalRequest> = self.approvals.values().cloned().collect();
        items.sort_by_key(|r| r.created_at_ms);
        items
    }

    /// Starts an approved command and returns at once. Output goes to `on_output` piece by piece,
    /// already without secrets, and `on_exit` runs once, after the final record is saved.
    pub async fn start(
        manager: Arc<Mutex<Self>>,
        launch: Launch,
        on_output: OnOutput,
        on_exit: OnExit,
    ) -> Result<TerminalRecord, String> {
        let mut child = platform::spawn_tree(command(&launch))
            .map_err(|e| format!("failed to spawn command: {e}"))?;
        let tree = child.tree.clone();
        if let (Some(mut stdin), Some(text)) = (child.stdin.take(), launch.stdin) {
            // An agent that ends early closes this pipe. Its exit code tells the story.
            tokio::spawn(async move {
                let _ = stdin.write_all(text.as_bytes()).await;
            });
        }
        let id = launch.terminal_id;
        let req = launch.request;
        let initial = TerminalRecord {
            terminal_id: id.clone(),
            request_id: Some(req.request_id),
            // The full arguments of an agent hold the prompt. Only the shown ones are saved.
            argv: req.display_argv.clone(),
            display_argv: req.display_argv,
            cwd: req.cwd,
            permission_mode: req.permission_mode,
            provenance: req.provenance,
            pid: child.pid,
            pgid: tree.pgid(),
            status: "running".into(),
            exit_code: None,
            timed_out: false,
            stopped: false,
            output: String::new(),
            output_bytes: 0,
            output_truncated: false,
            started_at_ms: now_ms(),
            finished_at_ms: None,
            process_tree_gone: false,
            error: None,
            leader_started_at_ms: tree.leader_started_at_ms(),
            escaped: Vec::new(),
        };
        let (ended, wait_for_end) = watch::channel(false);
        let saved = {
            let mut guard = manager.lock().await;
            guard.records.insert(id.clone(), initial.clone());
            let saved = guard.persist();
            if saved.is_ok() {
                let running = Running {
                    tree: tree.clone(),
                    over: false,
                    ended: wait_for_end,
                };
                guard.running.insert(id.clone(), running);
            } else {
                guard.records.remove(&id);
            }
            saved
        };
        if let Err(error) = saved {
            // After a crash nobody would know this program, so it does not run at all.
            stop_tree(tree).await;
            let _ = child.wait().await;
            return Err(error);
        }
        let output = Arc::new(std::sync::Mutex::new(Output::default()));
        let mut readers = Vec::new();
        if let Some(stream) = child.stdout.take() {
            let clean = OutputRedactor::new(launch.redactor.clone(), launch.format);
            let reader = Reader::new(&output, &on_output, &tree, clean, false);
            readers.push(tokio::spawn(reader.read(stream)));
        }
        if let Some(stream) = child.stderr.take() {
            let clean = OutputRedactor::new(launch.redactor, Format::Text);
            let reader = Reader::new(&output, &on_output, &tree, clean, true);
            readers.push(tokio::spawn(reader.read(stream)));
        }
        let limit =
            (req.timeout_seconds > 0.0).then(|| Duration::from_secs_f64(req.timeout_seconds));
        tokio::spawn(async move {
            let result = wait(&manager, &id, &mut child, limit).await;
            let gone = finish_output(readers, tree).await;
            let output = std::mem::take(&mut *lock(&output));
            let record = {
                let mut guard = manager.lock().await;
                if let Some(running) = guard.running.get_mut(&id) {
                    running.over = true;
                }
                let Some(record) = guard.records.get_mut(&id) else {
                    guard.running.remove(&id);
                    return;
                };
                let failed = output.error.is_some() || result.is_err();
                record.timed_out = matches!(result, Ok((_, true)));
                record.exit_code = result.as_ref().ok().and_then(|(code, _)| *code);
                record.status = ended_status(gone, if failed { "failed" } else { "exited" });
                record.error = output.error.or(result.err());
                record.output_truncated = output.truncated;
                record.output_bytes = output.bytes;
                record.output = output.text;
                record.process_tree_gone = gone;
                record.finished_at_ms = Some(now_ms());
                record.escaped.clear();
                let record = record.clone();
                let _ = guard.persist();
                record
            };
            if let Err(error) = on_exit(record).await {
                let mut guard = manager.lock().await;
                if let Some(record) = guard.records.get_mut(&id) {
                    record.status = ended_status(gone, "failed");
                    record.error.get_or_insert(error);
                }
                let _ = guard.persist();
            }
            manager.lock().await.running.remove(&id);
            let _ = ended.send(true);
        });
        Ok(initial)
    }

    /// EX18 control lane: ends a command and everything it started. It needs no journal, so a
    /// full disk never prevents a stop. Stopping an ended command returns its record unchanged.
    pub async fn stop(
        manager: &Arc<Mutex<Self>>,
        terminal_id: &str,
    ) -> Result<TerminalRecord, String> {
        let (record, running) = {
            let mut guard = manager.lock().await;
            let running = guard.running.get(terminal_id).cloned();
            let record = guard
                .records
                .get_mut(terminal_id)
                .ok_or("unknown terminal_id")?;
            if running.as_ref().is_some_and(|running| !running.over) {
                record.status = "stopping".into();
                record.stopped = true;
            }
            (record.clone(), running)
        };
        let gone = match running {
            Some(Running {
                tree,
                over,
                mut ended,
            }) => {
                let gone = over || stop_tree(tree).await;
                let end = ended.wait_for(|ended| *ended);
                if tokio::time::timeout(STOP_LIMIT, end).await.is_ok() || over {
                    let guard = manager.lock().await;
                    return guard
                        .records
                        .get(terminal_id)
                        .cloned()
                        .ok_or_else(|| "unknown terminal_id".into());
                }
                gone
            }
            // An ended command is only touched again when a program of it was still running.
            None if record.status != "orphaned" => return Ok(record),
            None => {
                let tree = record.tree();
                let stop = tokio::task::spawn_blocking(move || platform::stop_recorded(&tree));
                stop.await.unwrap_or(false)
            }
        };
        let mut guard = manager.lock().await;
        let record = guard
            .records
            .get_mut(terminal_id)
            .ok_or("unknown terminal_id")?;
        record.process_tree_gone = gone;
        record.status = ended_status(gone, "exited");
        record.finished_at_ms = Some(now_ms());
        let record = record.clone();
        let _ = guard.persist();
        Ok(record)
    }
}

/// Checks the program of a command before anyone is asked to approve it.
pub fn check_program(program: &str, path: &str) -> Result<(), String> {
    let is_separator = |letter: char| letter == '/' || (cfg!(windows) && letter == '\\');
    if !program.contains(is_separator) {
        let found = platform::find_program(program, &platform::path_dirs(path));
        return match found.filter(|_| !program.is_empty()) {
            Some(_) => Ok(()),
            None => Err(format!("the program {program} was not found")),
        };
    }
    if !Path::new(program).is_absolute() {
        return Err("a program must be a name or a full path".into());
    }
    if program
        .split(is_separator)
        .any(|part| part == "." || part == "..")
    {
        return Err("the path of a program must not contain . or .. folders".into());
    }
    if !platform::is_executable(Path::new(program)) {
        return Err(format!("{program} does not exist or cannot be run"));
    }
    Ok(())
}

fn command(launch: &Launch) -> Command {
    let request = &launch.request;
    let shell_env = launch.shell_env.as_ref();
    let path = shell_env
        .map(ShellEnvSnapshot::resolved_path)
        .or_else(|| std::env::var("PATH").ok())
        .unwrap_or_else(|| "/usr/bin:/bin".into());
    let mut command = command_for(&request.argv, &path);
    command.current_dir(&request.cwd);
    command.env_clear();
    let requested = request.env_keys.iter().map(String::as_str);
    for key in requested.chain(ALWAYS_PASSED.iter().copied()) {
        let value = shell_env
            .and_then(|env| env.get(key).map(str::to_string))
            .or_else(|| std::env::var(key).ok());
        if let Some(value) = value {
            command.env(key, value);
        }
    }
    command.envs(&launch.extra_env);
    command.env("PATH", path);
    command.env("TERM", "xterm-256color");
    command.env("NO_COLOR", "1");
    command.stdin(match launch.stdin {
        Some(_) => Stdio::piped(),
        None => Stdio::null(),
    });
    command.stdout(Stdio::piped());
    command.stderr(Stdio::piped());
    command
}

#[cfg(not(windows))]
fn command_for(argv: &[String], _path: &str) -> Command {
    let mut command = Command::new(&argv[0]);
    command.args(&argv[1..]);
    command
}

#[cfg(windows)]
fn command_for(argv: &[String], path: &str) -> Command {
    let program = resolve_windows_program(&argv[0], path);
    if is_batch_program(&program) {
        let mut command = Command::new(windows_command_shell());
        command.args(["/D", "/S", "/C"]);
        command.raw_arg(batch_command_line(&program, &argv[1..]));
        command
    } else {
        let mut command = Command::new(program);
        command.args(&argv[1..]);
        command
    }
}

#[cfg(windows)]
fn resolve_windows_program(program: &str, path: &str) -> PathBuf {
    if program.contains('/') || program.contains('\\') {
        return PathBuf::from(program);
    }
    platform::find_program(program, &platform::path_dirs(path))
        .unwrap_or_else(|| PathBuf::from(program))
}

#[cfg(windows)]
fn is_batch_program(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("cmd") || extension.eq_ignore_ascii_case("bat")
        })
}

#[cfg(windows)]
fn windows_command_shell() -> PathBuf {
    std::env::var_os("COMSPEC")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("SystemRoot")
                .filter(|value| !value.is_empty())
                .map(|root| PathBuf::from(root).join("System32").join("cmd.exe"))
        })
        .unwrap_or_else(|| PathBuf::from("cmd.exe"))
}

#[cfg(windows)]
fn batch_command_line(program: &Path, args: &[String]) -> String {
    let quote = |value: &str| format!("\"{}\"", value.replace('"', "\\\""));
    let mut line = quote(&program.to_string_lossy());
    for arg in args {
        line.push(' ');
        line.push_str(&quote(arg));
    }
    format!("\"{line}\"")
}

fn ended_status(gone: bool, when_gone: &str) -> String {
    if gone { when_gone } else { "orphaned" }.into()
}

fn drop_output(record: &mut TerminalRecord) {
    if !record.output.is_empty() {
        record.output.clear();
        record.output_truncated = true;
    }
}

/// Ending programs waits for them, so it runs outside the threads that serve requests.
async fn stop_tree(tree: Arc<ProcessTree>) -> bool {
    tokio::task::spawn_blocking(move || tree.stop())
        .await
        .unwrap_or(false)
}

/// Waits for the program to end and returns its exit code and whether the time limit ended it.
async fn wait(
    manager: &Arc<Mutex<TerminalManager>>,
    id: &str,
    child: &mut SpawnedTree,
    limit: Option<Duration>,
) -> Result<(Option<i32>, bool), String> {
    let tree = child.tree.clone();
    let mut observe = tokio::time::interval(OBSERVE_EVERY);
    let mut timed_out = false;
    let end = tokio::time::Instant::now() + limit.unwrap_or_default();
    loop {
        tokio::select! {
            status = child.wait() => {
                let status = status.map_err(|e| format!("the command cannot be followed: {e}"))?;
                return Ok((platform::exit_code(status), timed_out));
            }
            _ = tokio::time::sleep_until(end), if limit.is_some() && !timed_out => {
                timed_out = true;
                stop_tree(tree.clone()).await;
            }
            _ = observe.tick() => {
                if tree.observe() {
                    let mut guard = manager.lock().await;
                    if let Some(record) = guard.records.get_mut(id) {
                        record.escaped = tree.escaped();
                    }
                    let _ = guard.persist();
                }
            }
        }
    }
}

/// Reads what is left and ends every helper the program left behind. A helper can hold the output
/// open, so it is read, then the helper is ended, then the output is read to its end.
async fn finish_output(readers: Vec<tokio::task::JoinHandle<()>>, tree: Arc<ProcessTree>) -> bool {
    let aborts: Vec<_> = readers.iter().map(|task| task.abort_handle()).collect();
    let mut readers = std::pin::pin!(futures_util::future::join_all(readers));
    let drained = tokio::time::timeout(OUTPUT_GRACE, &mut readers).await;
    let gone = stop_tree(tree).await;
    if drained.is_err() && tokio::time::timeout(OUTPUT_LIMIT, readers).await.is_err() {
        aborts.iter().for_each(|task| task.abort());
    }
    gone
}

#[derive(Default)]
struct Output {
    text: String,
    bytes: u64,
    truncated: bool,
    /// Why the output could not be recorded.
    error: Option<String>,
}

impl Output {
    fn add(&mut self, text: &str, bytes: usize) {
        self.bytes += bytes as u64;
        self.text += text;
        // Cutting at every piece would copy the text each time, so it may grow to twice its size.
        if self.text.len() > 2 * MAX_OUTPUT_BYTES {
            self.keep_end();
        }
    }

    /// Keeps as much of the end as fits in `MAX_OUTPUT_BYTES` once it is written as JSON.
    fn keep_end(&mut self) {
        let mut size = 0;
        let mut start = self.text.len();
        for (at, letter) in self.text.char_indices().rev() {
            size += json_char_bytes(letter);
            if size > MAX_OUTPUT_BYTES {
                self.truncated = true;
                break;
            }
            start = at;
        }
        self.text.drain(..start);
    }
}

fn lock<T>(value: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    value.lock().unwrap_or_else(|error| error.into_inner())
}

struct Reader {
    output: Arc<std::sync::Mutex<Output>>,
    on_output: OnOutput,
    tree: Arc<ProcessTree>,
    clean: OutputRedactor,
    is_stderr: bool,
}

impl Reader {
    fn new(
        output: &Arc<std::sync::Mutex<Output>>,
        on_output: &OnOutput,
        tree: &Arc<ProcessTree>,
        clean: OutputRedactor,
        is_stderr: bool,
    ) -> Self {
        Self {
            output: output.clone(),
            on_output: on_output.clone(),
            tree: tree.clone(),
            clean,
            is_stderr,
        }
    }

    async fn read(mut self, mut stream: impl AsyncRead + Unpin) {
        let mut buffer = vec![0; 32 * 1024];
        loop {
            let count = stream.read(&mut buffer).await.unwrap_or(0);
            let text = match count {
                0 => self.clean.finish(),
                _ => self.clean.push(&buffer[..count]),
            };
            let recorded = {
                let mut output = lock(&self.output);
                output.add(&text, count);
                if count == 0 {
                    output.keep_end();
                }
                output.error.is_none()
            };
            if recorded && !text.is_empty() {
                if let Err(error) = (self.on_output)(text, self.is_stderr).await {
                    lock(&self.output).error.get_or_insert(error);
                    stop_tree(self.tree.clone()).await;
                }
            }
            if count == 0 {
                return;
            }
        }
    }
}

#[cfg(test)]
#[path = "terminal_tests.rs"]
mod tests;
