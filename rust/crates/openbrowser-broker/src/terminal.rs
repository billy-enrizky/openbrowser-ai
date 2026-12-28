use crate::platform::{self, ProcessTree, RealPath};
use crate::store::{new_id, now_ms, read_versioned, write_versioned};
use openbrowser_broker_core::protocol::digest_value;
use openbrowser_broker_core::redaction::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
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
    "TEMP",
    "TMP",
    "SYSTEMDRIVE",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "USERNAME",
];

/// Windows programs fail to start without most of these. The last two lead PowerShell to its
/// saved list of commands; without it, PowerShell reads every module before each command.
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
];
#[cfg(not(windows))]
const ALWAYS_PASSED: &[&str] = &[];

/// How long output may stay open after the program itself has ended.
const OUTPUT_GRACE: Duration = Duration::from_millis(500);
/// How long to wait for output once everything the program started has been ended.
const OUTPUT_LIMIT: Duration = Duration::from_secs(5);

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

pub struct TerminalManager {
    state_path: PathBuf,
    pub approvals: BTreeMap<String, ApprovalRequest>,
    pub records: BTreeMap<String, TerminalRecord>,
    active_trees: HashMap<String, Arc<ProcessTree>>,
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
            active_trees: HashMap::new(),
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
                let gone = platform::stop_recorded(rec.pgid);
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
        let canon = root.real_path().unwrap_or_else(|_| root.to_path_buf());
        self.records.values().any(|rec| {
            if !matches!(rec.status.as_str(), "starting" | "running" | "stopping") {
                return false;
            }
            let cwd = Path::new(&rec.cwd)
                .real_path()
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
            None,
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
        stdin_text: Option<String>,
        on_chunk: Arc<dyn Fn(String, String, bool) + Send + Sync>,
        on_exit: Arc<dyn Fn(TerminalRecord) + Send + Sync>,
    ) -> Result<TerminalRecord, String> {
        let mut cmd = Command::new(&req.argv[0]);
        if req.argv.len() > 1 {
            cmd.args(&req.argv[1..]);
        }
        cmd.current_dir(&req.cwd);
        cmd.env_clear();
        let requested = req.env_keys.iter().map(String::as_str);
        for key in requested.chain(ALWAYS_PASSED.iter().copied()) {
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
        cmd.stdin(if stdin_text.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        });
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        let mut child =
            platform::spawn_tree(cmd).map_err(|e| format!("failed to spawn command: {e}"))?;
        let tree = child.tree.clone();
        if let (Some(mut stdin), Some(text)) = (child.stdin.take(), stdin_text) {
            // An agent that ends early closes this pipe. Its exit code tells the story.
            tokio::spawn(async move {
                let _ = stdin.write_all(text.as_bytes()).await;
            });
        }

        let initial = TerminalRecord {
            terminal_id: terminal_id.clone(),
            request_id: Some(req.request_id.clone()),
            argv: req.argv.clone(),
            display_argv: req.display_argv.clone(),
            cwd: req.cwd.clone(),
            permission_mode: req.permission_mode.clone(),
            provenance: req.provenance.clone(),
            pid: child.pid,
            pgid: tree.pgid(),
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
            guard.active_trees.insert(terminal_id.clone(), tree.clone());
            let _ = guard.persist();
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let tid = terminal_id.clone();
        let mgr_bg = manager.clone();
        let timeout_dur =
            (req.timeout_seconds > 0.0).then(|| Duration::from_secs_f64(req.timeout_seconds));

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
                    Ok(Ok(status)) => (platform::exit_code(status), false, false),
                    Ok(Err(_)) => (None, false, true),
                    Err(_) => {
                        let _ = tree.stop();
                        let status = child.wait().await.ok();
                        (status.and_then(platform::exit_code), true, false)
                    }
                },
                None => match child.wait().await {
                    Ok(status) => (platform::exit_code(status), false, false),
                    Err(_) => (None, false, true),
                },
            };
            // A helper the program left behind can hold its output open. Read what is already
            // there, end the helper, then read to the end.
            let aborts: Vec<_> = tasks.iter().map(|task| task.abort_handle()).collect();
            let mut readers = std::pin::pin!(async {
                for task in tasks {
                    let _ = task.await;
                }
            });
            let drained = tokio::time::timeout(OUTPUT_GRACE, &mut readers).await;
            let gone = tree.stop();
            if drained.is_err() && tokio::time::timeout(OUTPUT_LIMIT, readers).await.is_err() {
                aborts.iter().for_each(|task| task.abort());
            }
            let collected = output_acc.lock().await.clone();

            let final_rec = {
                let mut guard = mgr_bg.lock().await;
                guard.active_trees.remove(&tid);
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
        let tree = self.active_trees.remove(terminal_id);
        let rec = self
            .records
            .get_mut(terminal_id)
            .ok_or_else(|| "unknown terminal_id".to_string())?;
        let gone = match tree {
            Some(tree) => tree.stop(),
            None if rec.pgid.is_some() => platform::stop_recorded(rec.pgid),
            // Nothing identifies the processes, so only an earlier proof counts.
            None => rec.process_tree_gone,
        };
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

    #[test]
    fn a_running_terminal_without_a_tree_is_not_reported_gone() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut manager = TerminalManager::open(dir.path().join("terminals.json")).unwrap();
        let record = |status: &str, gone: bool| {
            serde_json::from_value::<TerminalRecord>(json!({
                "terminal_id": "t1", "request_id": null, "argv": ["x"], "display_argv": ["x"],
                "cwd": "/", "permission_mode": "supervised", "provenance": {"kind": "user"},
                "pid": null, "pgid": null, "status": status, "exit_code": null, "output": "",
                "started_at_ms": 1, "finished_at_ms": null, "process_tree_gone": gone,
            }))
            .unwrap()
        };
        manager
            .records
            .insert("t1".into(), record("running", false));
        let stopped = manager.stop_terminal("t1").unwrap();
        assert!(!stopped.process_tree_gone);
        assert_eq!(stopped.status, "orphaned");

        manager.records.insert("t1".into(), record("exited", true));
        let stopped = manager.stop_terminal("t1").unwrap();
        assert!(stopped.process_tree_gone);
        assert_eq!(stopped.status, "exited");
    }

    #[test]
    fn safe_environment_includes_windows_temp() {
        for key in ["TEMP", "TMP", "SYSTEMDRIVE", "PROGRAMDATA", "USERNAME"] {
            assert!(SAFE_RUN_ENV_KEYS.contains(&key), "{key}");
        }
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
