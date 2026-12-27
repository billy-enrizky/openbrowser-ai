use crate::store::{new_id, now_ms, read_versioned, write_versioned};
use openbrowser_broker_core::protocol::digest_value;
use openbrowser_broker_core::redaction::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::Mutex;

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
];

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

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub status: String, // starting | running | stopping | exited | failed | orphaned
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub timed_out: bool,
    pub output: String,
    pub started_at_ms: i64,
    pub finished_at_ms: Option<i64>,
    pub process_tree_gone: bool,
}

fn exit_status_code(status: std::process::ExitStatus) -> Option<i32> {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status
            .code()
            .or_else(|| status.signal().map(|signal| -signal))
    }
    #[cfg(not(unix))]
    {
        status.code()
    }
}

fn process_state_is_dead(state: char) -> bool {
    matches!(state, 'Z' | 'X' | 'x')
}

#[cfg(target_os = "linux")]
fn process_state(pid: u32) -> Option<char> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let close = stat.rfind(')')?;
    stat[close + 1..].split_whitespace().next()?.chars().next()
}

#[cfg(target_os = "macos")]
fn process_state(pid: u32) -> Option<char> {
    let output = std::process::Command::new("/bin/ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .chars()
        .next()
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn process_state(_pid: u32) -> Option<char> {
    None
}

#[cfg(target_os = "linux")]
fn process_group_has_live_member(pgid: i32) -> Option<bool> {
    let entries = std::fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some(close) = stat.rfind(')') else {
            continue;
        };
        let mut fields = stat[close + 1..].split_whitespace();
        let state = fields.next().and_then(|value| value.chars().next());
        let _ppid = fields.next();
        let Some(group) = fields.next().and_then(|value| value.parse::<i32>().ok()) else {
            continue;
        };
        if group != pgid {
            continue;
        }
        if let Some(state) = state {
            if !process_state_is_dead(state) {
                return Some(true);
            }
        }
    }
    Some(false)
}

#[cfg(target_os = "macos")]
fn process_group_has_live_member(pgid: i32) -> Option<bool> {
    let output = std::process::Command::new("/bin/ps")
        .args(["-eo", "pgid=,stat="])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(group) = fields.next().and_then(|value| value.parse::<i32>().ok()) else {
            continue;
        };
        if group != pgid {
            continue;
        }
        let stat = fields.next().unwrap_or("");
        if !stat.starts_with('Z') {
            return Some(true);
        }
    }
    Some(false)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn process_group_has_live_member(_pgid: i32) -> Option<bool> {
    None
}

/// A zombie that has not been reaped yet still answers `kill( ..., 0)`, and
/// macOS answers `EPERM` for a zombie-only group. A group whose members are all
/// zombies is dead: the owned process tree is gone even before `wait` reaps it.
pub fn process_group_alive(pgid: i32) -> bool {
    if pgid <= 1 {
        return false;
    }
    let rc = unsafe { libc::kill(-pgid, 0) };
    let errno = if rc == 0 {
        0
    } else {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
    };
    if rc != 0 && errno != libc::EPERM {
        return false;
    }
    match process_group_has_live_member(pgid) {
        Some(alive) => alive,
        None => rc == 0 || errno == libc::EPERM,
    }
}

pub fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let rc = unsafe { libc::kill(pid as i32, 0) };
    let errno = if rc == 0 {
        0
    } else {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
    };
    if rc != 0 && errno != libc::EPERM {
        return false;
    }
    match process_state(pid) {
        Some(state) if process_state_is_dead(state) => false,
        Some(_) => true,
        None => rc == 0 || errno == libc::EPERM,
    }
}

pub fn kill_process_group_bounded(pgid: i32) -> bool {
    if pgid <= 1 {
        return true;
    }
    if !process_group_alive(pgid) {
        return true;
    }
    unsafe {
        libc::kill(-pgid, libc::SIGTERM);
    }
    for _ in 0..10 {
        if !process_group_alive(pgid) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    unsafe {
        libc::kill(-pgid, libc::SIGKILL);
    }
    for _ in 0..10 {
        if !process_group_alive(pgid) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    !process_group_alive(pgid)
}

pub struct TerminalManager {
    state_path: PathBuf,
    pub approvals: BTreeMap<String, ApprovalRequest>,
    pub records: BTreeMap<String, TerminalRecord>,
    active_pgids: HashMap<String, i32>,
}

impl TerminalManager {
    pub fn open(state_path: PathBuf) -> Result<Self, String> {
        let (_, data) = read_versioned(&state_path)?;
        let records: BTreeMap<String, TerminalRecord> = data
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        Ok(Self {
            state_path,
            approvals: BTreeMap::new(),
            records,
            active_pgids: HashMap::new(),
        })
    }

    pub fn persist(&self) -> Result<(), String> {
        let val = serde_json::to_value(&self.records).map_err(|e| e.to_string())?;
        write_versioned(&self.state_path, &val)
    }

    /// Reconciles active processes left over from a prior crashed broker instance.
    pub fn reconcile(&mut self) -> Result<Vec<TerminalRecord>, String> {
        let mut reconciled = Vec::new();
        for rec in self.records.values_mut() {
            if matches!(rec.status.as_str(), "starting" | "running" | "stopping") {
                let gone = rec.pgid.map(kill_process_group_bounded).unwrap_or(true);
                rec.process_tree_gone = gone;
                rec.status = if gone { "failed" } else { "orphaned" }.into();
                rec.finished_at_ms = Some(now_ms());
                reconciled.push(rec.clone());
            }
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
        let clean_env: Vec<String> = env_keys
            .into_iter()
            .filter(|k| SAFE_RUN_ENV_KEYS.contains(&k.as_str()))
            .collect();
        let prov_kind = provenance
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("user");
        let requires_approval = prov_kind == "page" || permission_mode != "full-access";
        let timeout_seconds = normalize_timeout_seconds(timeout_seconds)?;
        let canonical_target = json!({
            "argv": argv,
            "cwd": cwd,
            "env_keys": clean_env,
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
            env_keys: clean_env,
            permission_mode,
            provenance,
            timeout_seconds,
            thread_id,
            command_hash,
            requires_approval,
            status: if requires_approval {
                "pending".into()
            } else {
                "approved".into()
            },
            created_at_ms: now_ms(),
        };
        self.approvals.insert(request_id, req.clone());
        Ok(req)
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

    pub fn consume_approved(
        &mut self,
        request_id: &str,
        expected_hash: Option<&str>,
    ) -> Result<ApprovalRequest, String> {
        let req = self
            .approvals
            .get_mut(request_id)
            .ok_or_else(|| "unknown approval request".to_string())?;
        if req.status != "approved" {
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
        let canon = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        self.records.values().any(|rec| {
            if !matches!(rec.status.as_str(), "starting" | "running" | "stopping") {
                return false;
            }
            let cwd = Path::new(&rec.cwd)
                .canonicalize()
                .unwrap_or_else(|_| PathBuf::from(&rec.cwd));
            cwd == canon || cwd.starts_with(&canon)
        })
    }

    pub fn list_records(&self) -> Vec<TerminalRecord> {
        let mut items: Vec<TerminalRecord> = self.records.values().cloned().collect();
        items.sort_by_key(|r| r.started_at_ms);
        items
    }

    pub fn list_approvals(&self) -> Vec<ApprovalRequest> {
        let mut items: Vec<ApprovalRequest> = self.approvals.values().cloned().collect();
        items.sort_by_key(|r| r.created_at_ms);
        items
    }

    /// Spawns a real OS process-group leader (`setsid`), streams redacted output via callback,
    /// and updates the durable terminal record.
    #[allow(clippy::too_many_arguments)]
    pub async fn spawn_terminal(
        manager: Arc<Mutex<Self>>,
        terminal_id: String,
        req: ApprovalRequest,
        redactor: Redactor,
        shell_env: Option<openbrowser_broker_core::shell_env::ShellEnvSnapshot>,
        extra_env: Option<BTreeMap<String, String>>,
        on_chunk: Arc<dyn Fn(String, String) + Send + Sync>,
        on_exit: Arc<dyn Fn(TerminalRecord) + Send + Sync>,
    ) -> Result<TerminalRecord, String> {
        let wrapped = Arc::new(move |tid: String, chunk: String, _is_stderr: bool| {
            on_chunk(tid, chunk);
        });
        Self::spawn_terminal_with_streams(
            manager,
            terminal_id,
            req,
            redactor,
            shell_env,
            extra_env,
            wrapped,
            on_exit,
        )
        .await
    }

    /// Spawns a real OS process-group leader (`setsid`) and tags each streamed chunk with
    /// `is_stderr` so structured JSONL harnesses can parse stdout cleanly without stderr tracing
    /// diagnostics leaking into assistant messages.
    #[allow(clippy::too_many_arguments)]
    pub async fn spawn_terminal_with_streams(
        manager: Arc<Mutex<Self>>,
        terminal_id: String,
        req: ApprovalRequest,
        redactor: Redactor,
        shell_env: Option<openbrowser_broker_core::shell_env::ShellEnvSnapshot>,
        extra_env: Option<BTreeMap<String, String>>,
        on_chunk: Arc<dyn Fn(String, String, bool) + Send + Sync>,
        on_exit: Arc<dyn Fn(TerminalRecord) + Send + Sync>,
    ) -> Result<TerminalRecord, String> {
        let mut cmd = Command::new(&req.argv[0]);
        if req.argv.len() > 1 {
            cmd.args(&req.argv[1..]);
        }
        cmd.current_dir(&req.cwd);
        cmd.env_clear();
        for key in &req.env_keys {
            if let Some(val) = shell_env
                .as_ref()
                .and_then(|s| s.get(key).map(str::to_string))
                .or_else(|| std::env::var(key).ok())
            {
                cmd.env(key, val);
            }
        }
        if let Some(extra) = extra_env {
            for (k, v) in extra {
                cmd.env(k, v);
            }
        }
        let resolved_path = shell_env
            .as_ref()
            .map(|s| s.resolved_path())
            .or_else(|| std::env::var("PATH").ok())
            .unwrap_or_else(|| "/usr/bin:/bin".into());
        cmd.env("PATH", resolved_path);
        cmd.env("TERM", "xterm-256color");
        cmd.env("NO_COLOR", "1");
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn command: {e}"))?;
        let pid = child.id();
        let pgid = pid.map(|p| p as i32);

        let initial = TerminalRecord {
            terminal_id: terminal_id.clone(),
            request_id: Some(req.request_id.clone()),
            argv: req.argv.clone(),
            display_argv: req.display_argv.clone(),
            cwd: req.cwd.clone(),
            permission_mode: req.permission_mode.clone(),
            provenance: req.provenance.clone(),
            pid,
            pgid,
            status: "running".into(),
            exit_code: None,
            timed_out: false,
            output: String::new(),
            started_at_ms: now_ms(),
            finished_at_ms: None,
            process_tree_gone: false,
        };
        {
            let mut guard = manager.lock().await;
            guard.records.insert(terminal_id.clone(), initial.clone());
            if let Some(g) = pgid {
                guard.active_pgids.insert(terminal_id.clone(), g);
            }
            let _ = guard.persist();
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let tid = terminal_id.clone();
        let mgr_bg = manager.clone();
        let timeout_dur = (req.timeout_seconds > 0.0)
            .then(|| std::time::Duration::from_secs_f64(req.timeout_seconds));

        tokio::spawn(async move {
            let output_acc = Arc::new(Mutex::new(String::new()));
            let mut tasks = Vec::new();
            for (is_stderr, stream_opt) in [
                (
                    false,
                    stdout.map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
                ),
                (
                    true,
                    stderr.map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
                ),
            ] {
                if let Some(stream) = stream_opt {
                    let acc = output_acc.clone();
                    let r = redactor.clone();
                    let cb = on_chunk.clone();
                    let tid_c = tid.clone();
                    tasks.push(tokio::spawn(async move {
                        let mut reader = BufReader::new(stream);
                        let mut line = String::new();
                        while let Ok(n) = reader.read_line(&mut line).await {
                            if n == 0 {
                                break;
                            }
                            let clean = r.redact_text(&line);
                            {
                                let mut buf = acc.lock().await;
                                if buf.len() < 256 * 1024 {
                                    buf.push_str(&clean);
                                }
                            }
                            cb(tid_c.clone(), clean, is_stderr);
                            line.clear();
                        }
                    }));
                }
            }

            let (exit_code, timed_out, wait_failed) = match timeout_dur {
                Some(duration) => match tokio::time::timeout(duration, child.wait()).await {
                    Ok(Ok(status)) => (exit_status_code(status), false, false),
                    Ok(Err(_)) => (None, false, true),
                    Err(_) => {
                        if let Some(g) = pgid {
                            let _ = kill_process_group_bounded(g);
                        }
                        let status = child.wait().await.ok();
                        (status.and_then(exit_status_code), true, false)
                    }
                },
                None => match child.wait().await {
                    Ok(status) => (exit_status_code(status), false, false),
                    Err(_) => (None, false, true),
                },
            };
            for t in tasks {
                let _ = t.await;
            }
            let gone = pgid.map(kill_process_group_bounded).unwrap_or(true);
            let collected = output_acc.lock().await.clone();

            let final_rec = {
                let mut guard = mgr_bg.lock().await;
                guard.active_pgids.remove(&tid);
                if let Some(rec) = guard.records.get_mut(&tid) {
                    rec.output = collected;
                    rec.exit_code = exit_code;
                    rec.timed_out = rec.timed_out || timed_out;
                    rec.process_tree_gone = gone;
                    rec.finished_at_ms = Some(now_ms());
                    if rec.status != "stopping" {
                        rec.status = if !gone {
                            "orphaned".into()
                        } else if wait_failed {
                            "failed".into()
                        } else {
                            "exited".into()
                        };
                    } else {
                        rec.status = if gone {
                            "exited".into()
                        } else {
                            "orphaned".into()
                        };
                    }
                    let cloned = rec.clone();
                    let _ = guard.persist();
                    Some(cloned)
                } else {
                    None
                }
            };
            if let Some(rec) = final_rec {
                on_exit(rec);
            }
        });

        Ok(initial)
    }

    /// EX18 control lane: kills the owned process group immediately without waiting on journal lock.
    pub fn stop_terminal(&mut self, terminal_id: &str) -> Result<TerminalRecord, String> {
        let pgid = self
            .active_pgids
            .remove(terminal_id)
            .or_else(|| self.records.get(terminal_id).and_then(|r| r.pgid));
        let rec = self
            .records
            .get_mut(terminal_id)
            .ok_or_else(|| "unknown terminal_id".to_string())?;
        rec.status = "stopping".into();
        let gone = pgid.map(kill_process_group_bounded).unwrap_or(true);
        rec.process_tree_gone = gone;
        rec.finished_at_ms = Some(now_ms());
        rec.status = if gone {
            "exited".into()
        } else {
            "orphaned".into()
        };
        let snapshot = rec.clone();
        let _ = self.persist();
        Ok(snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;

    fn spawn_setsid(program: &str, args: &[&str]) -> std::process::Child {
        let mut cmd = std::process::Command::new(program);
        cmd.args(args);
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        cmd.spawn().expect("spawn setsid child")
    }

    #[test]
    fn zombie_process_group_counts_as_gone_before_reap() {
        let mut child = spawn_setsid("/bin/sh", &["-c", "exit 0"]);
        let pgid = child.id() as i32;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match process_state(child.id()) {
                Some(state) if process_state_is_dead(state) => break,
                _ => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "child did not become a zombie in time"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
        }
        assert!(
            !process_alive(child.id()),
            "zombie leader must not count as alive"
        );
        assert!(
            !process_group_alive(pgid),
            "zombie-only process group must not count as alive"
        );
        let _ = child.wait();
    }

    #[test]
    fn bounded_kill_proves_gone_without_waiting_for_reap() {
        let mut child = spawn_setsid("/bin/sleep", &["30"]);
        let pgid = child.id() as i32;
        assert!(process_alive(child.id()));
        assert!(process_group_alive(pgid));
        assert!(kill_process_group_bounded(pgid));
        let _ = child.wait();
        assert!(!process_group_alive(pgid));
    }

    #[test]
    fn timeout_normalization_treats_zero_as_unbounded_and_clamps_positive() {
        assert_eq!(normalize_timeout_seconds(0.0), Ok(0.0));
        assert_eq!(normalize_timeout_seconds(0.01), Ok(0.1));
        assert_eq!(normalize_timeout_seconds(90.0), Ok(90.0));
        assert_eq!(normalize_timeout_seconds(9999.0), Ok(3600.0));
        assert!(normalize_timeout_seconds(-1.0).is_err());
        assert!(normalize_timeout_seconds(f64::NAN).is_err());
        assert!(normalize_timeout_seconds(f64::INFINITY).is_err());
    }
}
