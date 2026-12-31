use crate::platform::{self, RealPath};
use crate::store::{
    ensure_private_dir, new_id, now_ms, read_state, read_versioned, write_versioned,
};
use openbrowser_broker_core::git_policy::{
    is_protected_branch, is_secret_filename, secret_exclude_pathspecs, secret_include_pathspecs,
    validate_git_write_action, BoundedLinksCache, GitWriteGuardInput, MAX_LINKS_ITEMS,
};
use openbrowser_broker_core::protocol::sha256_hex;
use openbrowser_broker_core::workspace_stores::{
    validate_contained_relative_path, verify_editor_save,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::fs::OpenOptions;
use std::io::{ErrorKind, Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;

pub const SKIP_DIRS: [&str; 8] = [
    ".git",
    "node_modules",
    ".venv",
    "dist",
    "build",
    "__pycache__",
    ".next",
    ".worktrees",
];

pub const MAX_SNAPSHOTS_PER_PROJECT: usize = 20;
pub const MAX_NOTE_TITLE_CHARS: usize = 200;
pub const MAX_NOTE_BODY_CHARS: usize = 200_000;
pub const MAX_SNAPSHOT_LABEL_CHARS: usize = 200;

const GIT_SAFE_GLOBAL_ARGS: [&str; 11] = [
    "--no-pager",
    "-c",
    "core.quotePath=false",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "diff.external=",
    "-c",
    "submodule.recurse=false",
];

const STAGED_NAMES: [&str; 5] = ["diff", "--cached", "--name-only", "-z", "--no-renames"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectRecord {
    pub id: String,
    pub name: String,
    pub path: String,
    pub branch: String,
    pub source_kind: String, // local | git_url | github | discovered
    pub worktrees: Vec<WorktreeRecord>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorktreeRecord {
    pub id: String,
    pub slug: String,
    pub path: String,
    pub branch: String,
    pub owned: bool,
    pub pushed: bool,
    pub pr_url: Option<String>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotRecord {
    pub snapshot_id: String,
    pub project_id: String,
    pub label: String,
    pub files: BTreeMap<String, String>, // relpath -> content
    pub digest_sha256: String,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteRecord {
    pub note_id: String,
    pub project_id: Option<String>,
    pub title: String,
    pub body: String,
    pub sha256: String,
    pub updated_at_ms: i64,
}

/// EX31: Separate bounded caches so links, issues, workflow runs, and checks never overwrite each other.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LinksCaches {
    pub links: BoundedLinksCache,
    pub issues: BoundedLinksCache,
    pub workflow_runs: BoundedLinksCache,
    pub checks: BoundedLinksCache,
}

/// What a guarded Git write needs to run outside the project manager lock.
#[derive(Debug, Clone)]
pub struct GitWritePlan {
    pub pid: String,
    pub idx: usize,
    pub worktree_id: String,
    pub wt_path: PathBuf,
    pub branch: String,
    pub action: String,
    pub paths: Vec<String>,
    pub commit_message: Option<String>,
    pub pr_title: Option<String>,
    pub pr_body: Option<String>,
}

/// Runs a guarded Git write without the project manager. Safe inside spawn_blocking.
pub fn run_git_write(plan: &GitWritePlan) -> Result<Value, String> {
    let wt_path = plan.wt_path.as_path();
    let worktree_id = plan.worktree_id.as_str();
    match plan.action.as_str() {
        "stage" => {
            if plan.paths.is_empty() {
                return Err("paths are required for git.stage".into());
            }
            let mut args: Vec<String> = vec!["add".into(), "--".into()];
            args.extend(plan.paths.iter().cloned());
            args.extend(secret_exclude_pathspecs());
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            git_write_cmd(wt_path, &refs)?;
            let staged_paths = git_names(wt_path, &STAGED_NAMES)?;
            let secret_staged: Vec<String> = staged_paths
                .iter()
                .filter(|p| is_secret_filename(p))
                .cloned()
                .collect();
            if !secret_staged.is_empty() {
                let mut reset_args: Vec<String> = vec!["reset".into(), "-q".into(), "--".into()];
                reset_args.extend(secret_staged.iter().cloned());
                let refs: Vec<&str> = reset_args.iter().map(String::as_str).collect();
                let _ = git_write_cmd(wt_path, &refs);
                return Err(format!(
                    "stage_secret_file: refusing to stage secret file '{}'",
                    secret_staged[0]
                ));
            }
            Ok(json!({
                "action": "stage",
                "worktree_id": worktree_id,
                "staged": plan.paths,
                "staged_files": staged_paths,
                "state": "staging",
            }))
        }
        "commit" => {
            let msg = plan
                .commit_message
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "commit_message is required".to_string())?;
            let staged = git_names(wt_path, &STAGED_NAMES)?;
            if let Some(secret) = staged.iter().find(|name| is_secret_filename(name)) {
                return Err(format!(
                    "stage_secret_file: refusing to commit secret file '{secret}'"
                ));
            }
            let out = git_write_cmd(wt_path, &["commit", "-m", msg])?;
            let head = git_cmd(wt_path, &["rev-parse", "HEAD"])
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            Ok(json!({
                "action": "commit",
                "worktree_id": worktree_id,
                "commit": head,
                "output": out.trim().chars().take(4000).collect::<String>(),
                "state": "committed",
            }))
        }
        "push" => {
            let out = git_write_cmd_bounded(
                wt_path,
                &["push", "-u", "origin", &plan.branch],
                GIT_PUSH_TIMEOUT,
            )?;
            Ok(json!({
                "action": "push",
                "worktree_id": worktree_id,
                "branch": plan.branch,
                "pushed": true,
                "output": out.trim().chars().take(4000).collect::<String>(),
                "state": "pushed",
            }))
        }
        "pr_create" => {
            let title = plan
                .pr_title
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "pr title is required".to_string())?;
            let body = plan.pr_body.as_deref().map(str::trim).unwrap_or("");
            let out = run_gh(wt_path, &["pr", "create", "--title", title, "--body", body])
                .map_err(|err| format!("pr_create_failed: {}", gh_reason(err)))?;
            let url = out
                .lines()
                .rev()
                .map(str::trim)
                .find(|line| line.starts_with("http"))
                .map(str::to_string)
                .or_else(|| {
                    run_gh(wt_path, &["pr", "view", "--json", "url"])
                        .ok()
                        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                        .and_then(|value| {
                            value.get("url").and_then(Value::as_str).map(str::to_string)
                        })
                })
                .ok_or_else(|| {
                    "pr_create_failed: GitHub CLI did not return a pull request URL".to_string()
                })?;
            Ok(json!({
                "action": "pr_create",
                "worktree_id": worktree_id,
                "branch": plan.branch,
                "title": title,
                "url": url,
                "pr_url": url,
                "pushed_verified": true,
                "state": "pr_created",
            }))
        }
        _ => Err(format!("unsupported git action: {}", plan.action)),
    }
}

pub struct ProjectManager {
    pub default_root: PathBuf,
    projects_path: PathBuf,
    notes_path: PathBuf,
    snapshots_path: PathBuf,
    links_path: PathBuf,
    pub archives_dir: PathBuf,
    pub projects: BTreeMap<String, ProjectRecord>,
    pub notes: BTreeMap<String, NoteRecord>,
    pub snapshots: BTreeMap<String, SnapshotRecord>,
    pub links_caches: LinksCaches,
}

fn git_failure(args: &[&str], out: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if stderr.is_empty() {
        format!("git {:?} exited {}", args, out.status)
    } else {
        stderr
    }
}

fn wait_output_bounded(
    mut child: std::process::Child,
    timeout: std::time::Duration,
) -> Result<std::process::Output, String> {
    // Read while the program runs. A full pipe would stop it before it could end.
    let read = |stream: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut stream) = stream {
                let _ = stream.read_to_end(&mut bytes);
            }
            bytes
        })
    };
    let stdout = read(child.stdout.take().map(|stream| Box::new(stream) as _));
    let stderr = read(child.stderr.take().map(|stream| Box::new(stream) as _));
    let start = std::time::Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if start.elapsed() < timeout => {
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            stopped => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(match stopped {
                    Err(e) => format!("git wait failed: {e}"),
                    Ok(_) => "git command timed out".into(),
                });
            }
        }
    };
    Ok(std::process::Output {
        status,
        stdout: stdout.join().unwrap_or_default(),
        stderr: stderr.join().unwrap_or_default(),
    })
}

/// Cross-platform path to a program that immediately exits non-zero so git never prompts.
fn askpass_false_path() -> &'static str {
    if Path::new("/usr/bin/false").exists() {
        "/usr/bin/false"
    } else if Path::new("/bin/false").exists() {
        "/bin/false"
    } else {
        "false"
    }
}

/// The answer when the folder of a project or worktree is gone.
pub const FOLDER_MISSING: &str = "folder_missing: It was moved, renamed or deleted.";

fn existing_folder(path: &str) -> Result<PathBuf, String> {
    let folder = Path::new(path).real_path().ok();
    folder
        .filter(|folder| folder.is_dir())
        .ok_or_else(|| FOLDER_MISSING.into())
}

/// Reads from git with a time limit and settings under which git never asks a question.
fn git_cmd(cwd: &Path, args: &[&str]) -> Result<String, String> {
    git_read(cwd, args, outside_autocrlf()).map(git_text)
}

fn git_text(bytes: Vec<u8>) -> String {
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Splits a list that git wrote with `-z`. Without it git puts quotes around some names.
fn git_names(cwd: &Path, args: &[&str]) -> Result<Vec<String>, String> {
    let listed = git_cmd(cwd, args)?;
    let names = listed.split('\0').filter(|name| !name.is_empty());
    Ok(names.map(str::to_string).collect())
}

/// Each changed file with its two-letter status. A renamed file is listed by its new name.
fn git_changes(cwd: &Path) -> Result<Vec<(String, String)>, String> {
    let mut fields = git_names(cwd, &["status", "--porcelain=v1", "-z"])?.into_iter();
    let mut changes = Vec::new();
    while let Some(field) = fields.next() {
        let (Some(code), Some(path)) = (field.get(..2), field.get(3..)) else {
            continue;
        };
        if code.contains(['R', 'C']) {
            fields.next();
        }
        changes.push((code.to_string(), path.to_string()));
    }
    Ok(changes)
}

/// The line-ending setting of this computer, which Git for Windows turns on by default.
fn outside_autocrlf() -> Option<&'static str> {
    static SETTING: OnceLock<Option<String>> = OnceLock::new();
    SETTING
        .get_or_init(|| {
            ["--global", "--system"].iter().find_map(|scope| {
                let args = ["config", scope, "--get", "core.autocrlf"];
                let value = git_write_cmd(&std::env::temp_dir(), &args).ok()?;
                Some(value.trim().to_string()).filter(|value| !value.is_empty())
            })
        })
        .as_deref()
}

/// Reads with this computer's git settings switched off, except for line endings. Checkouts
/// use them, so without them every converted file would look modified.
fn git_read(cwd: &Path, args: &[&str], autocrlf: Option<&str>) -> Result<Vec<u8>, String> {
    if !git_usable() {
        return Err("git is not installed".into());
    }
    let mut line_endings = Vec::new();
    if let Some(value) = autocrlf {
        // `-c` would win over a setting of the repository itself.
        let own = ["config", "--local", "--get", "core.autocrlf"];
        if git_read(cwd, &own, None).is_err() {
            line_endings = vec!["-c".to_string(), format!("core.autocrlf={value}")];
        }
    }
    let child = Command::new("git")
        .args(GIT_SAFE_GLOBAL_ARGS)
        .args(line_endings)
        .args(args)
        .current_dir(cwd)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ASKPASS", askpass_false_path())
        .env("GIT_EXTERNAL_DIFF", "")
        .env("GIT_PAGER", "cat")
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("git failed: {e}"))?;
    let out = wait_output_bounded(child, std::time::Duration::from_secs(5))?;
    if !out.status.success() {
        return Err(git_failure(args, &out));
    }
    Ok(out.stdout)
}

/// Limit for local git writes (stage, commit, init) and short network commands.
const GIT_WRITE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
/// Limit for a push, which can carry large data to a slow origin.
const GIT_PUSH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);
/// Limit for a clone before the project is registered.
const GIT_CLONE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);
/// Limit for a GitHub CLI call.
const GH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Write git invocation. Disables repository hooks while keeping the user's local identity and
/// credential helper configuration available for commit, push, and worktree operations.
fn git_write_cmd(cwd: &Path, args: &[&str]) -> Result<String, String> {
    git_write_cmd_bounded(cwd, args, GIT_WRITE_TIMEOUT)
}

fn git_write_cmd_bounded(
    cwd: &Path,
    args: &[&str],
    timeout: std::time::Duration,
) -> Result<String, String> {
    if !git_usable() {
        return Err("git is not installed".into());
    }
    let child = Command::new("git")
        .args(GIT_SAFE_GLOBAL_ARGS)
        .args(args)
        .current_dir(cwd)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ASKPASS", askpass_false_path())
        .env("GIT_PAGER", "cat")
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("git failed: {e}"))?;
    let out = wait_output_bounded(child, timeout)?;
    if !out.status.success() {
        return Err(git_failure(args, &out));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

pub(crate) fn gh_reason(err: String) -> String {
    let trimmed = err.trim();
    if trimmed.starts_with("gh_unavailable:") {
        "GitHub CLI is not installed".to_string()
    } else if trimmed.is_empty() {
        "No pull request for this branch".to_string()
    } else {
        trimmed.chars().take(1000).collect()
    }
}

/// Runs the GitHub CLI with prompts disabled. Never passes or logs provider tokens.
pub(crate) fn run_gh(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let child = Command::new("gh")
        .args(args)
        .current_dir(cwd)
        .env("GH_PROMPT_DISABLED", "1")
        .env("NO_COLOR", "1")
        .env("LC_ALL", "C")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "gh_unavailable: GitHub CLI is not installed".to_string()
            } else {
                format!("gh_unavailable: {e}")
            }
        })?;
    let out = wait_output_bounded(child, GH_TIMEOUT).map_err(|err| {
        if err.contains("timed out") {
            "gh_unavailable: GitHub CLI timed out".to_string()
        } else {
            format!("gh_unavailable: {err}")
        }
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("gh {:?} exited {}", args, out.status)
        } else {
            stderr
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        ensure_private_dir(parent)?;
    }
    let mut file = platform::private_options()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.write_all(bytes).map_err(|e| e.to_string())?;
    let _ = platform::protect_file(path);
    Ok(())
}

/// Copies one file or link of a worktree into its archive.
fn archive_file(source: &Path, destination: &Path, name: &str) -> Result<(), String> {
    let copy = || -> Result<(), String> {
        let kind = fs::symlink_metadata(source).map_err(|e| e.to_string())?;
        if kind.is_symlink() {
            ensure_private_dir(destination.parent().unwrap_or(destination))?;
            let link = fs::read_link(source).map_err(|e| e.to_string())?;
            platform::copy_link(&link, destination).map_err(|e| e.to_string())
        } else if kind.is_file() {
            let bytes = fs::read(source).map_err(|e| e.to_string())?;
            write_private_file(destination, &bytes)
        } else {
            Err("it is a repository of its own; move it away first".into())
        }
    };
    copy().map_err(|e| format!("{name} cannot be archived, so nothing was removed: {e}"))
}

fn validate_branch_name(branch: &str) -> Result<(), String> {
    if branch.is_empty()
        || branch.len() > 120
        || branch.contains("..")
        || branch.starts_with('/')
        || branch.ends_with('/')
        || branch.starts_with('-')
        || branch.ends_with(".lock")
    {
        return Err(format!("branch name is invalid: {branch}"));
    }
    if !branch
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '/' | '-'))
    {
        return Err(format!("branch name is invalid: {branch}"));
    }
    Ok(())
}

/// Tells whether git has a worktree of this branch at this place.
fn has_worktree(root: &Path, target: &Path, branch: &str) -> bool {
    let listed = git_cmd(root, &["worktree", "list", "--porcelain"]).unwrap_or_default();
    let branch = format!("branch refs/heads/{branch}");
    listed.split("\n\n").any(|entry| {
        let path = entry
            .lines()
            .find_map(|line| line.strip_prefix("worktree "));
        path.is_some_and(|path| Path::new(path).real_path().ok() == target.real_path().ok())
            && entry.lines().any(|line| line == branch)
    })
}

/// Git keeps the entry of a worktree whose folder was deleted, and refuses to make it again.
fn forget_missing_worktree(root: &Path, target: &str) {
    let _ = git_write_cmd(root, &["worktree", "remove", "--force", target]);
}

/// Ensures `.worktrees/` is ignored before creating a managed worktree, using the repository's
/// shared `info/exclude` file so the working copy stays clean for every worktree.
fn ensure_worktrees_ignored(root: &Path) -> Result<(), String> {
    let ignored = || git_cmd(root, &["check-ignore", "-q", ".worktrees/"]).is_ok();
    if ignored() {
        return Ok(());
    }
    let add = || -> Result<(), String> {
        let common = git_cmd(root, &["rev-parse", "--git-common-dir"])?;
        let info = root.join(common.trim()).join("info");
        fs::create_dir_all(&info).map_err(|e| e.to_string())?;
        let exclude = info.join("exclude");
        let mut content = match fs::read(&exclude) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e.to_string()),
            read => read.unwrap_or_default(),
        };
        if !content.is_empty() && !content.ends_with(b"\n") {
            content.push(b'\n');
        }
        content.extend(b".worktrees/\n");
        fs::write(&exclude, content).map_err(|e| e.to_string())
    };
    add().map_err(|e| format!(".worktrees/ cannot be ignored: {e}"))?;
    match ignored() {
        true => Ok(()),
        false => Err(".worktrees/ cannot be ignored: another ignore rule includes it".into()),
    }
}

fn checks_from_rollup(pull_request: &Value) -> Vec<Value> {
    let mut checks = Vec::new();
    let Some(items) = pull_request
        .get("statusCheckRollup")
        .and_then(Value::as_array)
    else {
        return checks;
    };
    for item in items.iter().take(MAX_LINKS_ITEMS) {
        let obj = item.as_object();
        let name = obj
            .and_then(|o| o.get("name").or_else(|| o.get("context")))
            .and_then(Value::as_str)
            .unwrap_or("check");
        let status = obj
            .and_then(|o| o.get("status").or_else(|| o.get("state")))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let conclusion = obj
            .and_then(|o| o.get("conclusion"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let url = obj
            .and_then(|o| o.get("detailsUrl").or_else(|| o.get("targetUrl")))
            .and_then(Value::as_str)
            .unwrap_or("");
        let workflow = obj
            .and_then(|o| o.get("workflowName"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let kind = obj
            .and_then(|o| o.get("__typename"))
            .and_then(Value::as_str)
            .unwrap_or("CheckRun");
        checks.push(json!({
            "id": format!("{kind}:{name}"),
            "kind": kind,
            "name": name,
            "status": status,
            "conclusion": conclusion,
            "url": url,
            "workflow": workflow,
        }));
    }
    checks
}

/// Real PR inspection through the GitHub CLI at a resolved folder. Safe inside
/// spawn_blocking because it does not touch the project manager.
pub fn fetch_pull_request(cwd: &Path) -> Value {
    match run_gh(
        cwd,
        &[
            "pr",
            "view",
            "--json",
            "number,title,state,url,headRefName,baseRefName,reviewDecision,statusCheckRollup",
        ],
    ) {
        Ok(out) => match serde_json::from_str::<Value>(&out) {
            Ok(parsed) => json!({"available": true, "pull_request": parsed}),
            Err(_) => json!({
                "available": false,
                "reason": "GitHub CLI returned invalid JSON",
            }),
        },
        Err(err) => json!({"available": false, "reason": gh_reason(err)}),
    }
}

/// Structured PR checks from the GitHub CLI at a resolved folder.
pub fn fetch_checks(cwd: &Path) -> Result<Vec<Value>, String> {
    match run_gh(cwd, &["pr", "view", "--json", "statusCheckRollup"]) {
        Ok(out) => match serde_json::from_str::<Value>(&out) {
            Ok(pull_request) => Ok(checks_from_rollup(&pull_request)),
            Err(_) => Err("GitHub CLI returned invalid JSON".to_string()),
        },
        Err(err) => Err(gh_reason(err)),
    }
}

/// Linked issues from the GitHub CLI at a resolved folder.
pub fn fetch_issues(cwd: &Path) -> Result<Vec<Value>, String> {
    let out = run_gh(
        cwd,
        &[
            "issue",
            "list",
            "--json",
            "number,title,state,url,labels",
            "--limit",
            "50",
        ],
    )
    .map_err(gh_reason)?;
    let parsed: Value =
        serde_json::from_str(&out).map_err(|_| "GitHub CLI returned invalid JSON".to_string())?;
    Ok(parsed
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .take(MAX_LINKS_ITEMS)
        .map(|issue| {
            json!({
                "id": format!("issue-{}", issue.get("number").and_then(Value::as_u64).unwrap_or(0)),
                "kind": "issue",
                "number": issue.get("number"),
                "title": issue.get("title").and_then(Value::as_str).unwrap_or(""),
                "state": issue.get("state").and_then(Value::as_str).unwrap_or(""),
                "url": issue.get("url").and_then(Value::as_str).unwrap_or(""),
                "labels": issue.get("labels").cloned().unwrap_or(json!([])),
            })
        })
        .collect())
}

/// Workflow runs from the GitHub CLI at a resolved folder.
pub fn fetch_workflow_runs(cwd: &Path) -> Result<Vec<Value>, String> {
    let out = run_gh(
        cwd,
        &[
            "run",
            "list",
            "--json",
            "databaseId,name,status,conclusion,headBranch,url,createdAt",
            "--limit",
            "20",
        ],
    )
    .map_err(gh_reason)?;
    let parsed: Value =
        serde_json::from_str(&out).map_err(|_| "GitHub CLI returned invalid JSON".to_string())?;
    Ok(parsed
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .take(MAX_LINKS_ITEMS)
        .map(|run| {
            json!({
                "id": run.get("databaseId").and_then(Value::as_u64).unwrap_or(0).to_string(),
                "name": run.get("name").and_then(Value::as_str).unwrap_or(""),
                "status": run.get("status").and_then(Value::as_str).unwrap_or(""),
                "conclusion": run.get("conclusion").and_then(Value::as_str).unwrap_or(""),
                "branch": run.get("headBranch").and_then(Value::as_str).unwrap_or(""),
                "url": run.get("url").and_then(Value::as_str).unwrap_or(""),
                "created_at": run.get("createdAt").and_then(Value::as_str).unwrap_or(""),
            })
        })
        .collect())
}

fn cache_items_key(kind: &str) -> &'static str {
    match kind {
        "workflow_runs" => "runs",
        "checks" => "checks",
        _ => "items",
    }
}

fn cache_envelope(cache: &BoundedLinksCache, kind: &str) -> Value {
    let mut map = serde_json::Map::new();
    map.insert(
        cache_items_key(kind).to_string(),
        Value::Array(cache.items.clone()),
    );
    map.insert("state".into(), json!(cache.state));
    map.insert("stale".into(), json!(cache.stale));
    map.insert("fetched_at_ms".into(), json!(cache.fetched_at_ms));
    map.insert(
        "error".into(),
        cache
            .last_error
            .clone()
            .map(Value::String)
            .unwrap_or(Value::Null),
    );
    Value::Object(map)
}

fn safe_slug(raw: &str) -> Result<String, String> {
    let clean: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('-').to_string();
    if trimmed.is_empty() || trimmed.len() > 64 || trimmed.contains("..") {
        return Err("invalid worktree slug".into());
    }
    Ok(trimmed)
}

const ALLOWED_EDITORS: [&str; 4] = ["code", "cursor", "zed", "nvim"];

fn editor_candidate_paths(editor: &str, dir: &Path) -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        // Only native binaries are resolved so launching an editor never needs a shell.
        ["exe", "com"]
            .into_iter()
            .map(|ext| dir.join(format!("{editor}.{ext}")))
            .collect()
    }
    #[cfg(not(windows))]
    {
        vec![dir.join(editor)]
    }
}

/// Resolves an allowlisted editor from the loaded shell environment PATH.
/// This lets GUI Chrome find editors configured only in `~/.zshrc`, Linux shell
/// profiles, or Windows user environment variables without consulting a shell.
pub fn resolve_allowlisted_editor(editor: &str, search_path: &str) -> Option<PathBuf> {
    if !ALLOWED_EDITORS.contains(&editor) {
        return None;
    }
    for raw in std::env::split_paths(search_path) {
        let text = raw.to_string_lossy();
        let trimmed = text.trim().trim_matches('"');
        if trimmed.is_empty() {
            continue;
        }
        let dir = PathBuf::from(trimmed);
        for candidate in editor_candidate_paths(editor, &dir) {
            if platform::is_executable(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Attempts for spawning an allowlisted editor before giving up on a busy binary.
const EDITOR_SPAWN_ATTEMPTS: u32 = 200;
/// Delay between attempts while the editor executable is briefly open for writing.
const EDITOR_SPAWN_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(10);

/// Launches an allowlisted editor without a shell.
///
/// Linux `execve` returns `ExecutableFileBusy` (ETXTBSY) while any process that
/// forked during an editor update still holds the inherited write handle. That
/// child closes it on its own `execve`, so retry briefly instead of failing.
fn spawn_editor(executable: &Path, target_path: &Path) -> Result<Child, std::io::Error> {
    let mut attempts = 0;
    loop {
        attempts += 1;
        let mut command = Command::new(executable);
        command
            .arg(target_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        match command.spawn() {
            Ok(child) => return Ok(child),
            Err(error)
                if error.kind() == ErrorKind::ExecutableFileBusy
                    && attempts < EDITOR_SPAWN_ATTEMPTS =>
            {
                std::thread::sleep(EDITOR_SPAWN_RETRY_DELAY);
            }
            Err(error) => return Err(error),
        }
    }
}

fn normalize_optional_project_ref(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim).filter(|value| !value.is_empty())
}

fn safe_restore_target(root: &Path, relative: &str) -> Result<PathBuf, String> {
    let clean = validate_contained_relative_path(relative)?;
    if clean.split('/').any(|segment| segment == ".git") {
        return Err("path_traversal_save: snapshot restore cannot write inside .git".into());
    }
    let target = root.join(&clean);
    let mut cursor = root.to_path_buf();
    for component in Path::new(&clean).components() {
        cursor.push(component.as_os_str());
        match fs::symlink_metadata(&cursor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(
                        "symlink_escape_save: snapshot restore target traverses a symlink".into(),
                    );
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(err) => return Err(err.to_string()),
        }
    }
    if let Ok(meta) = fs::symlink_metadata(&target) {
        if meta.file_type().is_symlink() {
            return Err("symlink_escape_save: snapshot restore target is a symlink".into());
        }
        let canon = target.real_path().map_err(|e| e.to_string())?;
        if !canon.starts_with(root) {
            return Err("symlink_escape_save: snapshot restore target escapes project root".into());
        }
    } else if let Some(parent) = target.parent() {
        if let Some(existing) = parent.ancestors().find(|candidate| candidate.exists()) {
            let canon = existing.real_path().map_err(|e| e.to_string())?;
            if !canon.starts_with(root) {
                return Err(
                    "symlink_escape_save: snapshot restore parent escapes project root".into(),
                );
            }
        }
    }
    Ok(target)
}

pub fn prune_snapshots_for_project(
    snapshots: &mut BTreeMap<String, SnapshotRecord>,
    project_id: &str,
    keep_id: &str,
    limit: usize,
) -> Vec<String> {
    let keep = limit.max(1);
    let mut ids: Vec<(i64, String)> = snapshots
        .values()
        .filter(|snapshot| snapshot.project_id == project_id && snapshot.snapshot_id != keep_id)
        .map(|snapshot| (snapshot.created_at_ms, snapshot.snapshot_id.clone()))
        .collect();
    let allowed_old = keep.saturating_sub(1);
    if ids.len() <= allowed_old {
        return Vec::new();
    }
    ids.sort();
    let excess = ids.len() - allowed_old;
    let mut pruned = Vec::with_capacity(excess);
    for (_, id) in ids.into_iter().take(excess) {
        snapshots.remove(&id);
        pruned.push(id);
    }
    pruned
}

#[cfg(test)]
thread_local! {
    static GIT_AVAILABLE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

fn probe_git_available() -> bool {
    if cfg!(target_os = "macos") {
        let have_tools = Command::new("xcode-select")
            .arg("-p")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
        if !have_tools {
            return false;
        }
    }
    Command::new("git")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Whether a real Git is present. On a Mac without the developer tools `/usr/bin/git` is a
/// stub that opens an install window when started, so ask `xcode-select` first and never
/// start git when it says the tools are missing.
pub fn git_available() -> bool {
    #[cfg(test)]
    if let Some(value) = GIT_AVAILABLE_OVERRIDE.with(std::cell::Cell::get) {
        return value;
    }
    probe_git_available()
}

/// Git is checked once per broker: a computer does not gain or lose Git in a moment, and the
/// guard runs before every git call.
fn git_usable() -> bool {
    #[cfg(test)]
    if let Some(value) = GIT_AVAILABLE_OVERRIDE.with(std::cell::Cell::get) {
        return value;
    }
    static KNOWN: OnceLock<bool> = OnceLock::new();
    *KNOWN.get_or_init(probe_git_available)
}

#[cfg(test)]
fn with_git_unavailable<T>(run: impl FnOnce() -> T) -> T {
    GIT_AVAILABLE_OVERRIDE.with(|cell| cell.set(Some(false)));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
    GIT_AVAILABLE_OVERRIDE.with(|cell| cell.set(None));
    match outcome {
        Ok(value) => value,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

impl ProjectManager {
    pub fn open(default_root: PathBuf, data_dir: &Path) -> Result<Self, String> {
        ensure_private_dir(data_dir)?;
        let projects_path = data_dir.join("projects.json");
        let notes_path = data_dir.join("notes.json");
        let snapshots_path = data_dir.join("snapshots.json");
        let links_path = data_dir.join("links.json");
        let archives_dir = data_dir.join("archives");

        // An empty broker has no project: the person chooses or creates one in the setup.
        let projects: BTreeMap<String, ProjectRecord> = read_state(&projects_path)?;

        let notes = read_state(&notes_path)?;
        let snapshots = read_state(&snapshots_path)?;
        let links_caches = read_versioned(&links_path)
            .ok()
            .and_then(|(_, v)| v)
            .and_then(|v| {
                serde_json::from_value::<LinksCaches>(v.clone())
                    .ok()
                    .or_else(|| {
                        serde_json::from_value::<BoundedLinksCache>(v)
                            .ok()
                            .map(|cache| LinksCaches {
                                links: cache,
                                ..Default::default()
                            })
                    })
            })
            .unwrap_or_default();

        Ok(Self {
            default_root,
            projects_path,
            notes_path,
            snapshots_path,
            links_path,
            archives_dir,
            projects,
            notes,
            snapshots,
            links_caches,
        })
    }

    fn save_projects(&self) -> Result<(), String> {
        write_versioned(
            &self.projects_path,
            &serde_json::to_value(&self.projects).map_err(|e| e.to_string())?,
        )
    }
    fn save_notes(&self) -> Result<(), String> {
        write_versioned(
            &self.notes_path,
            &serde_json::to_value(&self.notes).map_err(|e| e.to_string())?,
        )
    }
    fn save_snapshots(&self) -> Result<(), String> {
        write_versioned(
            &self.snapshots_path,
            &serde_json::to_value(&self.snapshots).map_err(|e| e.to_string())?,
        )
    }
    fn save_links_caches(&self) -> Result<(), String> {
        write_versioned(
            &self.links_path,
            &serde_json::to_value(&self.links_caches).map_err(|e| e.to_string())?,
        )
    }
    /// Accepts a registered project id (preferred) or a registered canonical project path.
    pub fn resolve_project(&self, project_id: Option<&str>) -> Result<&ProjectRecord, String> {
        match project_id {
            Some(id_or_path) => {
                if let Some(found) = self.projects.get(id_or_path) {
                    return Ok(found);
                }
                let raw = id_or_path.trim();
                if raw.is_empty() {
                    return Err("unknown project: empty project identifier".into());
                }
                let requested_canon = Path::new(raw).real_path().ok();
                self.projects
                    .values()
                    .find(|p| {
                        p.path == raw
                            || requested_canon
                                .as_ref()
                                .map(|canon| {
                                    Path::new(&p.path).real_path().ok().as_deref()
                                        == Some(canon.as_path())
                                })
                                .unwrap_or(false)
                    })
                    .ok_or_else(|| format!("unknown project: {id_or_path}"))
            }
            None => self
                .projects
                .values()
                .next()
                .ok_or_else(|| "no projects registered".to_string()),
        }
    }

    /// Snapshot helper so `project.list` can run git status probes without holding the broker state mutex.
    pub fn list_projects_from(default_root: &Path, projects: &[ProjectRecord]) -> Vec<Value> {
        let default_canon = default_root.real_path().ok();
        projects
            .iter()
            .map(|p| {
                let root = Path::new(&p.path);
                let branch = git_cmd(root, &["rev-parse", "--abbrev-ref", "HEAD"])
                    .map(|s| s.trim().to_string())
                    .unwrap_or_else(|_| p.branch.clone());
                let head = git_cmd(root, &["rev-parse", "HEAD"])
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let status = git_cmd(root, &["status", "--porcelain=v1"]).ok();
                let dirty = status.as_ref().map(|s| !s.trim().is_empty());
                let changed_files = status
                    .as_ref()
                    .map(|s| s.lines().filter(|line| !line.trim().is_empty()).count());
                let is_default = p.id == "default"
                    || default_canon
                        .as_ref()
                        .map(|canon| root.real_path().ok().as_deref() == Some(canon.as_path()))
                        .unwrap_or(false);
                json!({
                    "id": p.id,
                    "name": p.name,
                    "path": p.path,
                    "branch": branch,
                    "head": head,
                    "dirty": dirty,
                    "changed_files": changed_files,
                    "is_default": is_default,
                    "source_kind": p.source_kind,
                    "worktrees": p.worktrees.iter().map(worktree_status_view).collect::<Vec<_>>(),
                    "created_at_ms": p.created_at_ms,
                })
            })
            .collect()
    }

    /// Canonical project listing used by the workspace and parity UI.
    pub fn list_projects(&self) -> Vec<Value> {
        let items: Vec<ProjectRecord> = self.projects.values().cloned().collect();
        Self::list_projects_from(&self.default_root, &items)
    }

    /// True when a project exists that the person chose or created. The folder the broker was
    /// started in is registered on first start and is not a project the person chose.
    pub fn has_user_project(&self) -> bool {
        self.projects.values().any(|p| p.id != "default")
    }

    pub fn find_worktree(&self, worktree_id: &str) -> Option<(String, WorktreeRecord)> {
        for (pid, project) in &self.projects {
            if let Some(wt) = project.worktrees.iter().find(|w| w.id == worktree_id) {
                return Some((pid.clone(), wt.clone()));
            }
        }
        None
    }

    pub(crate) fn resolve_target_cwd(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
    ) -> Result<PathBuf, String> {
        let project = self.resolve_project(project_id)?;
        let path = match worktree_id.filter(|value| !value.trim().is_empty()) {
            Some(wid) => project
                .worktrees
                .iter()
                .find(|w| w.id == wid)
                .map(|w| &w.path)
                .ok_or_else(|| format!("unknown worktree: {wid}"))?,
            None => &project.path,
        };
        existing_folder(path)
    }

    /// T3-GAP-03: Environment popover metadata (project, host, branch, worktree, editors).
    pub fn project_environment(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
        host_name: &str,
        search_path: &str,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let (target_path, target_branch, selected_worktree) =
            match worktree_id.filter(|value| !value.trim().is_empty()) {
                Some(wid) => {
                    let wt = project
                        .worktrees
                        .iter()
                        .find(|w| w.id == wid)
                        .ok_or_else(|| format!("unknown worktree: {wid}"))?;
                    let live = worktree_live_status(Path::new(&wt.path), &wt.branch);
                    let branch = live
                        .get("branch")
                        .and_then(Value::as_str)
                        .unwrap_or(&wt.branch)
                        .to_string();
                    (wt.path.clone(), branch, Some(wt.clone()))
                }
                None => (project.path.clone(), project.branch.clone(), None),
            };
        let editors: Vec<&str> = ALLOWED_EDITORS
            .into_iter()
            .filter(|cmd| resolve_allowlisted_editor(cmd, search_path).is_some())
            .collect();
        Ok(json!({
            "project_id": project.id,
            "name": project.name,
            "path": target_path,
            "branch": target_branch,
            "worktree_id": selected_worktree.as_ref().map(|wt| wt.id.clone()),
            "worktree_slug": selected_worktree.as_ref().map(|wt| wt.slug.clone()),
            "host": host_name,
            "worktree_count": project.worktrees.len(),
            "editors_available": editors,
            "can_add_project_script": true,
        }))
    }

    /// T3-GAP-03: Open the project root in an allowlisted local editor without a shell.
    pub fn open_editor(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
        editor: &str,
        search_path: &str,
    ) -> Result<Value, String> {
        if !ALLOWED_EDITORS.contains(&editor) {
            return Err(format!(
                "editor_not_allowed: {editor} is not an allowlisted editor"
            ));
        }
        let executable = resolve_allowlisted_editor(editor, search_path).ok_or_else(|| {
            format!("editor_unavailable: {editor} was not found on the resolved shell PATH")
        })?;
        let project = self.resolve_project(project_id)?;
        let (target_path, selected_worktree) =
            match worktree_id.filter(|value| !value.trim().is_empty()) {
                Some(wid) => {
                    let wt = project
                        .worktrees
                        .iter()
                        .find(|w| w.id == wid)
                        .ok_or_else(|| format!("unknown worktree: {wid}"))?;
                    (PathBuf::from(&wt.path), Some(wt.clone()))
                }
                None => (PathBuf::from(&project.path), None),
            };
        let target_path = target_path.real_path().map_err(|_| {
            "editor_target_missing: selected workspace path does not exist".to_string()
        })?;
        if !target_path.is_dir() {
            return Err("editor_target_missing: selected workspace path is not a directory".into());
        }
        let mut child = spawn_editor(&executable, &target_path)
            .map_err(|err| format!("editor_spawn_failed: {err}"))?;
        let pid = child.id();
        // Reap the launcher so a CLI editor that hands off to a GUI process never leaves a zombie.
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        Ok(json!({
            "project_id": project.id,
            "worktree_id": selected_worktree.as_ref().map(|wt| wt.id.clone()),
            "path": target_path.to_string_lossy(),
            "editor": editor,
            "spawned": true,
            "pid": pid,
        }))
    }
}

fn worktree_available_error(path: &Path) -> Option<String> {
    if !path.is_dir() {
        return Some("worktree_path_missing".to_string());
    }
    let inside = git_cmd(path, &["rev-parse", "--is-inside-work-tree"]).ok();
    if inside.as_deref().map(str::trim) != Some("true") {
        return Some("not_a_git_worktree".to_string());
    }
    None
}

fn worktree_live_status(path: &Path, fallback_branch: &str) -> Value {
    if let Some(reason) = worktree_available_error(path) {
        return json!({
            "available": false,
            "branch": fallback_branch,
            "detached": false,
            "head": "",
            "dirty": null,
            "changed_files": null,
            "has_upstream": false,
            "ahead": 0,
            "behind": 0,
            "status_error": reason,
        });
    }
    let mut status_error: Option<String> = None;
    let branch_raw = match git_cmd(path, &["rev-parse", "--abbrev-ref", "HEAD"]) {
        Ok(value) => value.trim().to_string(),
        Err(err) => {
            status_error = Some(err.chars().take(240).collect());
            String::new()
        }
    };
    let detached = branch_raw == "HEAD";
    let branch = if branch_raw.is_empty() || detached {
        fallback_branch.to_string()
    } else {
        branch_raw
    };
    let head = git_cmd(path, &["rev-parse", "HEAD"])
        .map(|value| value.trim().to_string())
        .unwrap_or_default();
    let porcelain = match git_cmd(path, &["status", "--porcelain=v1"]) {
        Ok(value) => Some(value),
        Err(err) => {
            if status_error.is_none() {
                status_error = Some(err.chars().take(240).collect());
            }
            None
        }
    };
    let dirty = porcelain.as_ref().map(|value| !value.trim().is_empty());
    let changed_files = porcelain
        .as_ref()
        .map(|value| value.lines().filter(|line| !line.trim().is_empty()).count() as i64);
    let has_upstream = git_cmd(
        path,
        &[
            "rev-parse",
            "--abbrev-ref",
            "--symbolic-full-name",
            "@{upstream}",
        ],
    )
    .map(|value| !value.trim().is_empty())
    .unwrap_or(false);
    let (ahead, behind) = if has_upstream {
        match git_cmd(
            path,
            &["rev-list", "--left-right", "--count", "@{upstream}...HEAD"],
        ) {
            Ok(output) => {
                let mut parts = output.split_whitespace();
                let left = parts.next().and_then(|value| value.parse::<i64>().ok());
                let right = parts.next().and_then(|value| value.parse::<i64>().ok());
                match (left, right) {
                    (Some(behind_count), Some(ahead_count)) => (ahead_count, behind_count),
                    _ => (0, 0),
                }
            }
            Err(err) => {
                if status_error.is_none() {
                    status_error = Some(err.chars().take(240).collect());
                }
                (0, 0)
            }
        }
    } else {
        (0, 0)
    };
    json!({
        "available": true,
        "branch": branch,
        "detached": detached,
        "head": head,
        "dirty": dirty,
        "changed_files": changed_files,
        "has_upstream": has_upstream,
        "ahead": ahead,
        "behind": behind,
        "status_error": status_error,
    })
}

fn worktree_status_view(worktree: &WorktreeRecord) -> Value {
    let mut view = serde_json::to_value(worktree).unwrap_or_else(|_| json!({}));
    let live = worktree_live_status(Path::new(&worktree.path), &worktree.branch);
    if let (Some(target), Some(live_obj)) = (view.as_object_mut(), live.as_object()) {
        for (key, value) in live_obj {
            target.insert(key.clone(), value.clone());
        }
    }
    view
}

fn expand_home_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" || trimmed.starts_with("~/") || trimmed.starts_with("~\\") {
        let home = home_dir().unwrap_or_else(|| PathBuf::from("."));
        if trimmed == "~" {
            return home;
        }
        return home.join(&trimmed[2..]);
    }
    PathBuf::from(trimmed)
}

/// `HOME` first, so tests can use their own home folder.
fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(dirs::home_dir)
}

/// A new project gets its first version, so agents can compare and undo. Nothing is run when
/// this computer has no real Git: on a Mac without developer tools git opens an install window.
fn ensure_first_version(repo: &Path) {
    if !git_usable() || repo.join(".git").exists() {
        return;
    }
    let _ =
        git_write_cmd(repo, &["init", "-b", "main"]).or_else(|_| git_write_cmd(repo, &["init"]));
    if git_read(repo, &["rev-parse", "--verify", "HEAD"], None).is_ok() {
        return;
    }
    let name = git_config_or(repo, "user.name", "OpenBrowser");
    let email = git_config_or(repo, "user.email", "openbrowser@localhost");
    let name_arg = format!("user.name={name}");
    let email_arg = format!("user.email={email}");
    let _ = git_write_cmd(
        repo,
        &[
            "-c",
            "commit.gpgsign=false",
            "-c",
            &name_arg,
            "-c",
            &email_arg,
            "commit",
            "--allow-empty",
            "-m",
            "First version",
        ],
    );
}

/// The person's own git identity when set, so a first version is theirs; OpenBrowser's
/// identity otherwise.
fn git_config_or(repo: &Path, key: &str, fallback: &str) -> String {
    git_write_cmd(repo, &["config", key])
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

fn default_projects_base(default_root: &Path) -> PathBuf {
    if let Some(home_path) = home_dir() {
        // Never default into macOS TCC-protected Documents or Desktop: the broker is a
        // separate process and would trigger a system permission prompt on first project.
        return home_path.join("Projects");
    }
    default_root
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_root.to_path_buf())
}

/// The clone URL a git source uses. Keeps the owner/repo shorthand for GitHub.
fn clone_url_for(kind: &str, effective_target: &str) -> Result<String, String> {
    if kind == "github_repo"
        && !effective_target.starts_with("https://")
        && !effective_target.starts_with("git@")
    {
        if !effective_target.contains('/')
            || effective_target.contains(' ')
            || effective_target.contains("..")
        {
            return Err("github_repo must be in owner/repo format".into());
        }
        Ok(format!("https://github.com/{effective_target}.git"))
    } else {
        if !effective_target.starts_with("https://") && !effective_target.starts_with("git@") {
            return Err("git_url must start with https:// or git@".into());
        }
        Ok(effective_target.to_string())
    }
}

/// The URL and folder a git source clones into. Returns None for local sources.
/// Runs without the project manager so the clone can happen off the broker lock.
pub(crate) fn clone_plan_for_source(
    payload: &Value,
    default_root: &Path,
) -> Result<Option<(String, PathBuf)>, String> {
    let raw_kind = payload
        .get("source_kind")
        .and_then(Value::as_str)
        .unwrap_or("local_folder");
    let target = payload
        .get("target")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let name_hint = payload
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let effective_target = if target.is_empty() { name_hint } else { target };
    if effective_target.is_empty() {
        return Ok(None);
    }
    let kind = normalize_source_kind(raw_kind, effective_target);
    if kind != "git_url" && kind != "github_repo" {
        return Ok(None);
    }
    let url = clone_url_for(kind, effective_target)?;
    let repo_name =
        repo_folder_name_from_url(&url).ok_or_else(|| "invalid repository URL".to_string())?;
    let dest = default_projects_base(default_root).join(repo_name);
    Ok(Some((url, dest)))
}

/// Clones a repository when its folder is missing. Runs without the project manager
/// so the broker can call it in spawn_blocking.
pub(crate) fn clone_source_repo(url: &str, dest: &Path) -> Result<(), String> {
    if dest.exists() {
        return Ok(());
    }
    if !git_usable() {
        return Err("git clone failed: git is not installed".into());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("could not create parent directory: {e}"))?;
    }
    let child = Command::new("git")
        .args(GIT_SAFE_GLOBAL_ARGS)
        .args(["clone", "--", url, &dest.to_string_lossy()])
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ASKPASS", askpass_false_path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("git clone failed: {e}"))?;
    let out = wait_output_bounded(child, GIT_CLONE_TIMEOUT)
        .map_err(|e| format!("git clone failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git clone failed: {}",
            git_failure(&["clone"], &out)
        ));
    }
    Ok(())
}

fn validate_no_traversal(path: &Path) -> Result<(), String> {
    if path.to_string_lossy().contains('\0') {
        return Err("path must not contain NUL bytes".into());
    }
    for comp in path.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            return Err("path must not contain '..' traversal segments".into());
        }
    }
    Ok(())
}

fn repo_folder_name_from_url(target: &str) -> Option<String> {
    let trimmed = target.trim().trim_end_matches('/');
    let last = trimmed.rsplit(['/', ':']).next()?.trim();
    let clean = last.strip_suffix(".git").unwrap_or(last).trim();
    if clean.is_empty()
        || clean == "."
        || clean == ".."
        || clean.contains('\0')
        || clean.contains('/')
        || clean.contains('\\')
    {
        return None;
    }
    Some(clean.to_string())
}

fn normalize_source_kind<'a>(kind: &'a str, target: &str) -> &'a str {
    if kind != "auto" {
        return kind;
    }
    let trimmed = target.trim();
    if trimmed.starts_with("https://") || trimmed.starts_with("git@") {
        return "git_url";
    }
    let expanded = expand_home_path(trimmed);
    if expanded.is_dir() {
        "local_folder"
    } else {
        "new_project"
    }
}

fn resolve_new_project_path(
    target: &str,
    name: &str,
    default_root: &Path,
) -> Result<PathBuf, String> {
    let raw = if !target.trim().is_empty() {
        target.trim()
    } else {
        name.trim()
    };
    if raw.is_empty() {
        return Err("enter a project name or folder path".into());
    }
    let candidate = expand_home_path(raw);
    validate_no_traversal(&candidate)?;
    if candidate.parent().is_none() {
        return Err("the filesystem root cannot be used as a project folder".into());
    }
    if candidate.is_absolute() {
        Ok(candidate)
    } else {
        Ok(default_projects_base(default_root).join(candidate))
    }
}

/// Opens the native OS file manager folder picker dialog and returns the selected local directory.
#[cfg(target_os = "windows")]
const WINDOWS_PICKER_PREFIX: &str =
    "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)";

#[cfg(target_os = "windows")]
const WINDOWS_PICKER_BODY: &str = r#"
Add-Type -AssemblyName System.Windows.Forms
$dlg = New-Object System.Windows.Forms.FolderBrowserDialog
$dlg.Description = $env:OB_PICK_TITLE
$dlg.ShowNewFolderButton = $true
if ($env:OB_PICK_DIR -and (Test-Path -LiteralPath $env:OB_PICK_DIR)) {
  $dlg.SelectedPath = $env:OB_PICK_DIR
}
$res = $dlg.ShowDialog()
if ($res -eq [System.Windows.Forms.DialogResult]::OK -and $dlg.SelectedPath) {
  [Console]::Out.WriteLine($dlg.SelectedPath)
}
"#;

#[cfg(target_os = "windows")]
fn windows_folder_picker_script() -> String {
    format!("{WINDOWS_PICKER_PREFIX}\n{WINDOWS_PICKER_BODY}")
}

pub fn pick_local_folder_dialog(
    initial_dir: Option<&Path>,
    prompt: Option<&str>,
) -> Result<Value, String> {
    let title = prompt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Choose a project folder");
    let start_dir = initial_dir
        .filter(|p| p.is_dir())
        .map(Path::to_path_buf)
        .or_else(|| home_dir().filter(|p| p.is_dir()));

    #[cfg(target_os = "macos")]
    let picked: Option<String> = {
        let script = r#"
on run argv
  set promptText to item 1 of argv
  set defaultDir to item 2 of argv
  try
    if defaultDir is not "" then
      set chosenFolder to choose folder with prompt promptText default location (POSIX file defaultDir)
    else
      set chosenFolder to choose folder with prompt promptText
    end if
    return POSIX path of chosenFolder
  on error number -128
    return "__OPENBROWSER_CANCELLED__"
  end try
end run
"#;
        let dir_arg = start_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let out = Command::new("/usr/bin/osascript")
            .args(["-e", script, "--", title, &dir_arg])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("could not launch macOS folder picker: {e}"))?;
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if stdout == "__OPENBROWSER_CANCELLED__" {
            None
        } else if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if stderr.contains("-128") || stderr.to_lowercase().contains("cancel") {
                None
            } else {
                return Err(if stderr.is_empty() {
                    "macOS folder picker failed".into()
                } else {
                    format!("macOS folder picker failed: {stderr}")
                });
            }
        } else if stdout.is_empty() {
            None
        } else {
            Some(stdout)
        }
    };

    #[cfg(target_os = "linux")]
    let picked: Option<String> = {
        let dir_arg = start_dir
            .as_ref()
            .map(|p| format!("{}/", p.to_string_lossy().trim_end_matches('/')))
            .unwrap_or_default();
        let mut selected: Option<String> = None;
        let mut launched = false;
        let candidates: [(&str, Vec<String>); 3] = [
            (
                "zenity",
                vec![
                    "--file-selection".into(),
                    "--directory".into(),
                    format!("--title={title}"),
                    format!("--filename={dir_arg}"),
                ],
            ),
            (
                "kdialog",
                vec![
                    "--getexistingdirectory".into(),
                    if dir_arg.is_empty() {
                        ".".into()
                    } else {
                        dir_arg.clone()
                    },
                    "--title".into(),
                    title.into(),
                ],
            ),
            (
                "yad",
                vec![
                    "--file".into(),
                    "--directory".into(),
                    format!("--title={title}"),
                    format!("--filename={dir_arg}"),
                ],
            ),
        ];
        for (bin, args) in candidates {
            match Command::new(bin).args(&args).stdin(Stdio::null()).output() {
                Ok(out) => {
                    launched = true;
                    if out.status.success() {
                        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                        if !s.is_empty() {
                            selected = Some(s);
                        }
                    }
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => continue,
            }
        }
        if !launched {
            let py_code = "import os, tkinter as tk, tkinter.filedialog as fd; r=tk.Tk(); r.withdraw(); p=fd.askdirectory(title=os.environ.get('OB_PICK_TITLE','Choose a project folder'), initialdir=os.environ.get('OB_PICK_DIR') or None); print(p or '')";
            let out = Command::new("python3")
                .args(["-c", py_code])
                .env("OB_PICK_TITLE", title)
                .env(
                    "OB_PICK_DIR",
                    start_dir
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                )
                .stdin(Stdio::null())
                .output()
                .map_err(|e| {
                    format!("no Linux file dialog (zenity/kdialog/yad/tkinter) available: {e}")
                })?;
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    selected = Some(s);
                }
            }
        }
        selected
    };

    #[cfg(target_os = "windows")]
    let picked: Option<String> = {
        let ps_script = windows_folder_picker_script();
        let out = Command::new("powershell")
            .args(["-NoProfile", "-STA", "-Command", ps_script.as_str()])
            .env("OB_PICK_TITLE", title)
            .env(
                "OB_PICK_DIR",
                start_dir
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            )
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("could not launch Windows folder picker: {e}"))?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    };

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let picked: Option<String> = {
        return Err("native folder picker is not supported on this platform".into());
    };

    let Some(raw_path) = picked else {
        return Ok(json!({
            "cancelled": true,
            "path": Value::Null,
        }));
    };
    let trimmed = if raw_path.len() > 1 {
        raw_path.trim_end_matches(['/', '\\'])
    } else {
        raw_path.as_str()
    };
    let canon = PathBuf::from(trimmed)
        .real_path()
        .map_err(|_| "selected folder does not exist".to_string())?;
    if !canon.is_dir() {
        return Err("selected path is not a directory".into());
    }
    let name = canon
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "project".into());
    let is_git_repo = canon.join(".git").exists();
    let branch = if is_git_repo {
        git_cmd(&canon, &["rev-parse", "--abbrev-ref", "HEAD"])
            .map(|s| s.trim().to_string())
            .ok()
    } else {
        None
    };
    Ok(json!({
        "cancelled": false,
        "path": canon.to_string_lossy(),
        "name": name,
        "is_git_repo": is_git_repo,
        "branch": branch,
    }))
}

impl ProjectManager {
    /// T3-GAP-04: Auto-validate project source (`auto`, `new_project`, `local_folder`, `git_url`, `github_repo`).
    pub fn add_source_preview(&self, payload: &Value) -> Result<Value, String> {
        let raw_kind = payload
            .get("source_kind")
            .and_then(Value::as_str)
            .unwrap_or("auto");
        let target = payload
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let name_hint = payload
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let effective_target = if target.is_empty() { name_hint } else { target };
        let kind = normalize_source_kind(raw_kind, effective_target);
        match kind {
            "local_folder" => {
                if effective_target.is_empty() {
                    return Ok(json!({
                        "source_kind": kind,
                        "target": effective_target,
                        "valid": false,
                        "reason": "Select a local folder or enter a directory path.",
                        "prerequisites": [],
                        "requires_confirmation": false,
                    }));
                }
                let p = expand_home_path(effective_target);
                if let Err(reason) = validate_no_traversal(&p) {
                    return Ok(json!({
                        "source_kind": kind,
                        "target": effective_target,
                        "valid": false,
                        "reason": reason,
                        "prerequisites": [],
                        "requires_confirmation": false,
                    }));
                }
                let canon = match p.real_path() {
                    Ok(c) if c.is_dir() => c,
                    Ok(_) => {
                        return Ok(json!({
                            "source_kind": kind,
                            "target": effective_target,
                            "valid": false,
                            "reason": "Selected path is a file, not a folder.",
                            "prerequisites": [],
                            "requires_confirmation": false,
                        }));
                    }
                    Err(_) => {
                        return Ok(json!({
                            "source_kind": kind,
                            "target": effective_target,
                            "valid": false,
                            "reason": "Local folder does not exist.",
                            "prerequisites": [],
                            "requires_confirmation": false,
                        }));
                    }
                };
                if canon.parent().is_none() {
                    return Ok(json!({
                        "source_kind": kind,
                        "target": effective_target,
                        "valid": false,
                        "reason": "The filesystem root cannot be opened as a project folder.",
                        "prerequisites": [],
                        "requires_confirmation": false,
                    }));
                }
                let derived_name = canon
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "project".into());
                let is_git_repo = canon.join(".git").exists();
                let branch = if is_git_repo {
                    git_cmd(&canon, &["rev-parse", "--abbrev-ref", "HEAD"])
                        .map(|s| s.trim().to_string())
                        .ok()
                } else {
                    None
                };
                Ok(json!({
                    "source_kind": kind,
                    "target": effective_target,
                    "resolved_path": canon.to_string_lossy(),
                    "name": if name_hint.is_empty() { derived_name } else { name_hint.to_string() },
                    "exists": true,
                    "will_create": false,
                    "is_git_repo": is_git_repo,
                    "branch": branch,
                    "valid": true,
                    "prerequisites": [],
                    "requires_confirmation": false,
                }))
            }
            "git_url" => {
                if !effective_target.starts_with("https://")
                    && !effective_target.starts_with("git@")
                {
                    return Ok(json!({
                        "source_kind": kind,
                        "target": effective_target,
                        "valid": false,
                        "reason": "Git URL must start with https:// or git@.",
                        "prerequisites": ["git CLI available"],
                        "requires_confirmation": false,
                    }));
                }
                let repo_name = match repo_folder_name_from_url(effective_target) {
                    Some(n) => n,
                    None => {
                        return Ok(json!({
                            "source_kind": kind,
                            "target": effective_target,
                            "valid": false,
                            "reason": "Could not determine repository folder name from Git URL.",
                            "prerequisites": ["git CLI available"],
                            "requires_confirmation": false,
                        }));
                    }
                };
                let dest = default_projects_base(&self.default_root).join(&repo_name);
                Ok(json!({
                    "source_kind": kind,
                    "target": effective_target,
                    "clone_url": effective_target,
                    "resolved_path": dest.to_string_lossy(),
                    "name": if name_hint.is_empty() { repo_name } else { name_hint.to_string() },
                    "will_create": !dest.exists(),
                    "valid": true,
                    "prerequisites": ["git CLI available"],
                    "requires_confirmation": false,
                }))
            }
            "github_repo" => {
                let valid = !effective_target.is_empty()
                    && effective_target.contains('/')
                    && !effective_target.contains(' ')
                    && !effective_target.contains("..");
                let repo_name = repo_folder_name_from_url(effective_target).unwrap_or_default();
                let dest = if valid && !repo_name.is_empty() {
                    Some(
                        default_projects_base(&self.default_root)
                            .join(&repo_name)
                            .to_string_lossy()
                            .into_owned(),
                    )
                } else {
                    None
                };
                Ok(json!({
                    "source_kind": kind,
                    "target": effective_target,
                    "resolved_path": dest,
                    "name": if name_hint.is_empty() { repo_name } else { name_hint.to_string() },
                    "valid": valid,
                    "reason": if valid { Value::Null } else { json!("Enter owner/repository (for example, org/repo).") },
                    "setup_required": true,
                    "prerequisites": ["GitHub OAuth or CLI auth disclosed before clone; no token in URL"],
                    "requires_confirmation": false,
                }))
            }
            "new_project" => {
                let resolved = match resolve_new_project_path(target, name_hint, &self.default_root)
                {
                    Ok(p) => p,
                    Err(reason) => {
                        return Ok(json!({
                            "source_kind": kind,
                            "target": effective_target,
                            "valid": false,
                            "reason": reason,
                            "prerequisites": [],
                            "requires_confirmation": false,
                        }));
                    }
                };
                if resolved.exists() && !resolved.is_dir() {
                    return Ok(json!({
                        "source_kind": kind,
                        "target": effective_target,
                        "resolved_path": resolved.to_string_lossy(),
                        "valid": false,
                        "reason": "A file already exists at that path.",
                        "prerequisites": [],
                        "requires_confirmation": false,
                    }));
                }
                let derived_name = resolved
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "project".into());
                Ok(json!({
                    "source_kind": kind,
                    "target": effective_target,
                    "resolved_path": resolved.to_string_lossy(),
                    "name": if name_hint.is_empty() { derived_name } else { name_hint.to_string() },
                    "exists": resolved.exists(),
                    "will_create": !resolved.exists(),
                    "is_git_repo": resolved.join(".git").exists(),
                    "valid": true,
                    "prerequisites": [],
                    "requires_confirmation": false,
                }))
            }
            _ => Err("unsupported source_kind".into()),
        }
    }

    pub fn add_source_commit(&mut self, payload: &Value) -> Result<ProjectRecord, String> {
        if !payload
            .get("confirmed")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err("explicit confirmation is required to register a project source".into());
        }
        let raw_kind = payload
            .get("source_kind")
            .and_then(Value::as_str)
            .unwrap_or("local_folder");
        let target = payload
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let name_hint = payload
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let effective_target = if target.is_empty() { name_hint } else { target };
        if effective_target.is_empty() {
            return Err("target is required".into());
        }
        let kind = normalize_source_kind(raw_kind, effective_target);

        let canon = match kind {
            "new_project" => {
                let resolved = resolve_new_project_path(target, name_hint, &self.default_root)?;
                if resolved.exists() && !resolved.is_dir() {
                    return Err("target path exists and is a file, not a directory".into());
                }
                if !resolved.exists() {
                    fs::create_dir_all(&resolved)
                        .map_err(|e| format!("could not create project directory: {e}"))?;
                }
                if !resolved.join(".git").exists() {
                    ensure_first_version(&resolved);
                }
                resolved
                    .real_path()
                    .map_err(|e| format!("could not resolve created project directory: {e}"))?
            }
            "local_folder" => {
                let expanded = expand_home_path(effective_target);
                validate_no_traversal(&expanded)?;
                let c = expanded
                    .real_path()
                    .map_err(|_| "target directory must exist before registering".to_string())?;
                if !c.is_dir() {
                    return Err("target must be a directory".into());
                }
                if c.parent().is_none() {
                    return Err("the filesystem root cannot be opened as a project folder".into());
                }
                c
            }
            "git_url" | "github_repo" => {
                let clone_url = clone_url_for(kind, effective_target)?;
                let repo_name = repo_folder_name_from_url(&clone_url)
                    .ok_or_else(|| "invalid repository URL".to_string())?;
                let dest = default_projects_base(&self.default_root).join(&repo_name);
                if !dest.exists() {
                    return Err(
                        "git clone did not create the repository folder before registration".into(),
                    );
                }
                dest.real_path()
                    .map_err(|e| format!("could not resolve cloned directory: {e}"))?
            }
            _ => return Err("unsupported source_kind".into()),
        };

        if let Some(existing) = self
            .projects
            .values()
            .find(|p| Path::new(&p.path).real_path().ok().as_deref() == Some(canon.as_path()))
        {
            return Ok(existing.clone());
        }
        let name = if !name_hint.is_empty() {
            name_hint.to_string()
        } else {
            canon
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "project".into())
        };
        let branch = git_cmd(&canon, &["rev-parse", "--abbrev-ref", "HEAD"])
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "main".into());
        let id = new_id();
        let rec = ProjectRecord {
            id: id.clone(),
            name,
            path: canon.to_string_lossy().into_owned(),
            branch,
            source_kind: kind.into(),
            worktrees: Vec::new(),
            created_at_ms: now_ms(),
        };
        self.projects.insert(id, rec.clone());
        self.save_projects()?;
        Ok(rec)
    }

    /// Flat `git ls-files` listing used by snapshots; secret-named files are always excluded.
    pub fn list_files(
        &self,
        project_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>, String> {
        let project = self.resolve_project(project_id)?;
        let root = Path::new(&project.path);
        let mut files = git_names(root, &["ls-files", "-z"]).unwrap_or_default();
        files.retain(|name| !is_secret_filename(name));
        files.truncate(limit.clamp(1, 2000));
        Ok(files)
    }

    /// The answer to `project.files`: `{root, path, entries: [{name, path, type, bytes}], truncated}`.
    pub fn list_files_entries(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
        relative: &str,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let root = self.resolve_target_cwd(project_id, worktree_id)?;
        let clean = if relative.trim().is_empty() {
            String::new()
        } else {
            validate_contained_relative_path(relative)?
        };
        let target = if clean.is_empty() {
            root.clone()
        } else {
            root.join(&clean)
                .real_path()
                .map_err(|_| "directory not found".to_string())?
        };
        if !target.starts_with(&root) {
            return Err("permission_denied: directory is outside the project root".into());
        }
        if !target.is_dir() {
            return Err("permission_denied: target is not a directory".into());
        }
        let mut candidates: Vec<(bool, String, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&target).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if SKIP_DIRS.contains(&name.as_str()) {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            let is_dir = meta.file_type().is_dir();
            candidates.push((!is_dir, name.to_lowercase(), path));
        }
        candidates.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
        let mut entries: Vec<Value> = Vec::new();
        let mut truncated = false;
        for (_, _, path) in candidates {
            if entries.len() >= 500 {
                truncated = true;
                break;
            }
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            let entry_type = if meta.file_type().is_symlink() {
                "symlink"
            } else if meta.is_dir() {
                "directory"
            } else {
                "file"
            };
            let rel = path
                .strip_prefix(&root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| name.clone());
            entries.push(json!({
                "name": name,
                "path": rel,
                "type": entry_type,
                "bytes": meta.len(),
            }));
        }
        Ok(json!({
            "project_id": project.id,
            "worktree_id": worktree_id.filter(|value| !value.trim().is_empty()),
            "root": root.to_string_lossy(),
            "path": clean,
            "entries": entries,
            "truncated": truncated,
        }))
    }

    pub fn read_file(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
        relative: &str,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let clean_rel = validate_contained_relative_path(relative)?;
        if is_secret_filename(&clean_rel) {
            return Err(
                "permission_denied: secret-named files are excluded from editor read".into(),
            );
        }
        let root = self.resolve_target_cwd(project_id, worktree_id)?;
        let target = root
            .join(&clean_rel)
            .real_path()
            .map_err(|_| "file not found".to_string())?;
        if !target.starts_with(&root) {
            return Err("permission_denied: path escapes project root".into());
        }
        let bytes = fs::read(&target).map_err(|e| e.to_string())?;
        if bytes.len() > 512 * 1024 {
            return Err("file exceeds 512 KiB editor read limit".into());
        }
        let sha = sha256_hex(&bytes);
        let binary = std::str::from_utf8(&bytes).is_err();
        let content = if binary {
            String::new()
        } else {
            String::from_utf8_lossy(&bytes).into_owned()
        };
        Ok(json!({
            "project_id": project.id,
            "worktree_id": worktree_id.filter(|value| !value.trim().is_empty()),
            "root": root.to_string_lossy(),
            "path": clean_rel,
            "content": content,
            "binary": binary,
            "sha256": sha,
            "bytes": bytes.len(),
        }))
    }

    /// EX33: Approved, root-contained, conflict-checked editor file write.
    pub fn write_file(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
        relative: &str,
        content: &str,
        expected_base_sha256: &str,
        explicit_approval: bool,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let clean_rel = validate_contained_relative_path(relative)?;
        if is_secret_filename(&clean_rel) {
            return Err("permission_denied: refusing to write secret-named file via editor".into());
        }
        let root = self.resolve_target_cwd(project_id, worktree_id)?;
        let target = root.join(&clean_rel);
        let escapes = target
            .parent()
            .and_then(|p| p.real_path().ok())
            .map(|p| !p.starts_with(&root))
            .unwrap_or(true)
            || target.is_symlink();
        let disk_bytes = fs::read(&target).unwrap_or_default();
        verify_editor_save(
            &clean_rel,
            explicit_approval,
            expected_base_sha256,
            &disk_bytes,
            escapes,
        )?;
        fs::write(&target, content.as_bytes()).map_err(|e| e.to_string())?;
        let next_sha = sha256_hex(content.as_bytes());
        Ok(json!({
            "project_id": project.id,
            "worktree_id": worktree_id.filter(|value| !value.trim().is_empty()),
            "path": clean_rel,
            "sha256": next_sha,
            "bytes": content.len(),
            "state": "saved",
        }))
    }

    /// Approved, root-contained, non-overwriting editor file creation.
    pub fn create_file(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
        relative: &str,
        content: &str,
        explicit_approval: bool,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let clean_rel = validate_contained_relative_path(relative)?;
        if is_secret_filename(&clean_rel) {
            return Err(
                "permission_denied: refusing to create secret-named file via editor".into(),
            );
        }
        if !explicit_approval {
            return Err(
                "save_without_approval: creating project files requires write approval".into(),
            );
        }
        let root = self.resolve_target_cwd(project_id, worktree_id)?;
        let target = root.join(&clean_rel);
        let parent = target
            .parent()
            .ok_or_else(|| "permission_denied: path has no parent folder".to_string())?;
        let parent_real = parent
            .real_path()
            .map_err(|_| "folder_not_found: parent folder does not exist".to_string())?;
        let root_real = root
            .real_path()
            .map_err(|_| "folder_missing: project folder does not exist".to_string())?;
        if !parent_real.starts_with(&root_real) {
            return Err("permission_denied: path escapes project root".into());
        }
        if fs::symlink_metadata(&target).is_ok() {
            return Err("file_exists: a file or folder with this path already exists".into());
        }
        let mut handle = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .map_err(|e| format!("could not create file: {e}"))?;
        if let Err(error) = handle.write_all(content.as_bytes()) {
            drop(handle);
            let _ = fs::remove_file(&target);
            return Err(format!("could not write file: {error}"));
        }
        let next_sha = sha256_hex(content.as_bytes());
        Ok(json!({
            "project_id": project.id,
            "worktree_id": worktree_id.filter(|value| !value.trim().is_empty()),
            "path": clean_rel,
            "sha256": next_sha,
            "bytes": content.len(),
            "state": "created",
        }))
    }

    /// Approved, root-contained, conflict-checked editor file deletion.
    pub fn delete_file(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
        relative: &str,
        expected_base_sha256: &str,
        explicit_approval: bool,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let clean_rel = validate_contained_relative_path(relative)?;
        if is_secret_filename(&clean_rel) {
            return Err(
                "permission_denied: refusing to delete secret-named file via editor".into(),
            );
        }
        let root = self.resolve_target_cwd(project_id, worktree_id)?;
        let target = root.join(&clean_rel);
        let meta = fs::symlink_metadata(&target).map_err(|_| "file not found".to_string())?;
        if meta.file_type().is_symlink() {
            return Err("permission_denied: refusing to delete a symlink via editor".into());
        }
        if !meta.is_file() {
            return Err("permission_denied: only regular files can be deleted via editor".into());
        }
        let root_real = root
            .real_path()
            .map_err(|_| "folder_missing: project folder does not exist".to_string())?;
        let parent_real = target
            .parent()
            .and_then(|parent| parent.real_path().ok())
            .ok_or_else(|| "permission_denied: path has no parent folder".to_string())?;
        if !parent_real.starts_with(&root_real) {
            return Err("permission_denied: path escapes project root".into());
        }
        let disk_bytes = fs::read(&target).map_err(|e| e.to_string())?;
        verify_editor_save(
            &clean_rel,
            explicit_approval,
            expected_base_sha256,
            &disk_bytes,
            false,
        )?;
        fs::remove_file(&target).map_err(|e| format!("could not delete file: {e}"))?;
        Ok(json!({
            "project_id": project.id,
            "worktree_id": worktree_id.filter(|value| !value.trim().is_empty()),
            "path": clean_rel,
            "deleted": true,
            "state": "deleted",
        }))
    }

    pub fn diff(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let (cwd, branch, wt_id) = match worktree_id.filter(|value| !value.trim().is_empty()) {
            Some(wid) => {
                let wt = project
                    .worktrees
                    .iter()
                    .find(|w| w.id == wid)
                    .ok_or_else(|| format!("unknown worktree: {wid}"))?;
                (
                    PathBuf::from(&wt.path),
                    wt.branch.clone(),
                    Some(wt.id.clone()),
                )
            }
            None => (PathBuf::from(&project.path), project.branch.clone(), None),
        };
        if !cwd.is_dir() {
            return Err(FOLDER_MISSING.into());
        }
        let mut args: Vec<String> = vec![
            "diff".into(),
            "HEAD".into(),
            "--no-ext-diff".into(),
            "--no-textconv".into(),
            "--unified=3".into(),
            "--".into(),
            ".".into(),
        ];
        args.extend(secret_exclude_pathspecs());
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        // Status comes first: outside a repository, diff only explains its own options.
        let read = git_cmd(&cwd, &["status", "--porcelain=v1"])
            .and_then(|status| Ok((status, git_cmd(&cwd, &refs)?)));
        let ((status, raw), error) = match read {
            Ok(texts) => (texts, None),
            Err(error) => (Default::default(), Some(error)),
        };
        let truncated: String = raw.chars().take(128 * 1024).collect();
        Ok(json!({
            "project_id": project.id,
            "worktree_id": wt_id,
            "branch": branch,
            "status": status,
            "diff": truncated,
            "truncated": raw.len() > truncated.len(),
            "error": error,
        }))
    }

    pub fn git_status(
        &self,
        project_id: Option<&str>,
        worktree_id: Option<&str>,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let (cwd, fallback_branch) = match worktree_id.filter(|value| !value.trim().is_empty()) {
            Some(wid) => {
                let wt = project
                    .worktrees
                    .iter()
                    .find(|w| w.id == wid)
                    .ok_or_else(|| format!("unknown worktree: {wid}"))?;
                (PathBuf::from(&wt.path), wt.branch.clone())
            }
            None => (PathBuf::from(&project.path), project.branch.clone()),
        };
        let branch = git_cmd(&cwd, &["rev-parse", "--abbrev-ref", "HEAD"])
            .map(|s| s.trim().to_string())
            .unwrap_or(fallback_branch);
        let entries: Vec<Value> = git_changes(&cwd)
            .unwrap_or_default()
            .iter()
            .map(|(code, path)| {
                json!({
                    "code": code,
                    "path": path,
                    "secret_excluded": is_secret_filename(path),
                })
            })
            .collect();
        Ok(json!({
            "project_id": project.id,
            "worktree_id": worktree_id.filter(|value| !value.trim().is_empty()),
            "branch": branch,
            "protected_branch": is_protected_branch(&branch),
            "entries": entries,
        }))
    }

    /// EX11: Create an owned worktree under `<project>/.worktrees/<slug>`.
    pub fn create_worktree(
        &mut self,
        project_id: Option<&str>,
        name: &str,
        branch: Option<&str>,
        base: Option<&str>,
    ) -> Result<WorktreeRecord, String> {
        let project = self.resolve_project(project_id)?.clone();
        let slug = safe_slug(name)?;
        let root = existing_folder(&project.path)?;
        let wt_dir = root.join(".worktrees");
        if wt_dir.is_symlink() {
            return Err("symlink_parent_escape: .worktrees cannot be a symlink".into());
        }
        let wt_branch = branch
            .map(str::trim)
            .filter(|b| !b.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("task/{slug}"));
        validate_branch_name(&wt_branch)?;
        if is_protected_branch(&wt_branch) {
            return Err("refusing to create task worktree on a protected branch".into());
        }
        let base_ref = base
            .map(str::trim)
            .filter(|b| !b.is_empty())
            .unwrap_or("HEAD");
        if git_cmd(&root, &["rev-parse", "--verify", base_ref]).is_err() {
            return Err(format!("base ref is invalid: {base_ref}"));
        }
        ensure_worktrees_ignored(&root)?;
        fs::create_dir_all(&wt_dir).map_err(|e| e.to_string())?;
        let target = wt_dir.join(&slug);
        let target_text = target.to_string_lossy().to_string();
        if let Some(existing) = project
            .worktrees
            .iter()
            .find(|w| w.path == target_text && w.branch == wt_branch)
        {
            if target.is_dir() {
                return Ok(existing.clone());
            }
        }
        // A request that was cut off after git made the worktree is simply finished here.
        let made_before = target.is_dir() && has_worktree(&root, &target, &wt_branch);
        if !made_before && (target.exists() || target.is_symlink()) {
            return Err("worktree path already exists and is not the requested worktree".into());
        }
        if !made_before {
            forget_missing_worktree(&root, &target_text);
            let head = format!("refs/heads/{wt_branch}");
            let exists = git_cmd(&root, &["show-ref", "--verify", "--quiet", &head]).is_ok();
            let add = match exists {
                true => vec!["worktree", "add", &target_text, &wt_branch],
                false => vec!["worktree", "add", "-b", &wt_branch, &target_text, base_ref],
            };
            git_write_cmd(&root, &add)?;
        }
        if !target.is_dir()
            || target
                .real_path()
                .map(|p| !p.starts_with(&root))
                .unwrap_or(true)
        {
            return Err(
                "symlink_parent_escape: created worktree escapes the managed directory".into(),
            );
        }
        let rec = WorktreeRecord {
            id: new_id(),
            slug,
            path: target_text,
            branch: wt_branch,
            owned: true,
            pushed: false,
            pr_url: None,
            created_at_ms: now_ms(),
        };
        if let Some(p) = self.projects.get_mut(&project.id) {
            p.worktrees.retain(|other| other.path != rec.path);
            p.worktrees.push(rec.clone());
        }
        self.save_projects()?;
        Ok(rec)
    }

    /// Worktree cleanup: archive dirty work, quarantine secrets, remove the worktree, keep the branch.
    pub fn cleanup_worktree(
        &mut self,
        project_id: Option<&str>,
        target_raw: &str,
        active_terminal: bool,
    ) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?.clone();
        let root = existing_folder(&project.path)?;
        let worktrees_root = root.join(".worktrees");
        if worktrees_root.is_symlink() {
            return Err("symlink_parent_escape: .worktrees cannot be a symlink".into());
        }
        if !worktrees_root.is_dir() {
            return Err(
                "permission_denied: cleanup target is outside the managed worktrees directory"
                    .into(),
            );
        }
        let worktrees_canon = worktrees_root.real_path().map_err(|e| e.to_string())?;
        let raw = PathBuf::from(target_raw.trim());
        if raw.as_os_str().is_empty() {
            return Err("cleanup target path is required".into());
        }
        let candidate = if raw.is_absolute() {
            raw
        } else {
            root.join(raw)
        };
        let link_meta = fs::symlink_metadata(&candidate).ok();
        if let Some(meta) = &link_meta {
            if meta.file_type().is_symlink() {
                return Err("permission_denied: cleanup target must not be a symlink".into());
            }
        }
        let target = if candidate.exists() {
            candidate.real_path().map_err(|e| e.to_string())?
        } else {
            let parent = candidate
                .parent()
                .and_then(|p| p.real_path().ok())
                .ok_or_else(|| {
                    "permission_denied: cleanup target is outside the managed worktrees directory"
                        .to_string()
                })?;
            parent.join(candidate.file_name().unwrap_or_default())
        };
        if target == worktrees_canon || !target.starts_with(&worktrees_canon) {
            return Err(
                "permission_denied: cleanup target is outside the managed worktrees directory"
                    .into(),
            );
        }
        if active_terminal {
            return Err("permission_denied: worktree has an active terminal".into());
        }
        let record_idx = project
            .worktrees
            .iter()
            .position(|w| {
                Path::new(&w.path).real_path().ok().as_deref() == Some(target.as_path())
                    || Path::new(&w.path) == target
            })
            .ok_or_else(|| {
                "permission_denied: cleanup target is not a registered owned worktree".to_string()
            })?;
        if !target.exists() {
            forget_missing_worktree(&root, &target.to_string_lossy());
            if let Some(p) = self.projects.get_mut(&project.id) {
                if record_idx < p.worktrees.len() {
                    p.worktrees.remove(record_idx);
                }
            }
            self.save_projects()?;
            return Ok(json!({
                "removed": true,
                "already_absent": true,
                "path": target.to_string_lossy(),
                "branch_preserved": true,
            }));
        }

        let status = git_cmd(&target, &["status", "--porcelain=v1"])
            .map_err(|e| format!("worktree status failed: {e}"))?;
        let listing = |e: String| format!("git ls-files failed while archiving worktree: {e}");
        let untracked_paths = git_names(
            &target,
            &["ls-files", "-z", "--others", "--exclude-standard"],
        )
        .map_err(listing)?;
        let secret_specs = secret_include_pathspecs();
        let mut include_args = vec![
            "ls-files",
            "-z",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--",
        ];
        include_args.extend(secret_specs.iter().map(String::as_str));
        let mut ignored_secret_paths = git_names(&target, &include_args).map_err(listing)?;
        ignored_secret_paths.retain(|path| is_secret_filename(path));
        let dirty = !status.trim().is_empty() || !ignored_secret_paths.is_empty();

        let mut archive_out: Option<String> = None;
        let mut quarantined_secrets: Vec<String> = Vec::new();
        if dirty {
            if self.archives_dir.is_symlink() {
                return Err(
                    "permission_denied: archive directory must not be a symbolic link".into(),
                );
            }
            ensure_private_dir(&self.archives_dir)?;
            let stamp = now_ms();
            let slug = target
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "worktree".into());
            let archive_path = self.archives_dir.join(format!("{slug}-{stamp}"));
            if archive_path.exists() || archive_path.is_symlink() {
                return Err("archive path already exists".into());
            }
            ensure_private_dir(&archive_path)?;

            let mut patch_args: Vec<String> = vec![
                "diff".into(),
                "HEAD".into(),
                "--binary".into(),
                "--no-ext-diff".into(),
                "--no-textconv".into(),
                "--".into(),
                ".".into(),
            ];
            patch_args.extend(secret_exclude_pathspecs());
            let patch_refs: Vec<&str> = patch_args.iter().map(String::as_str).collect();
            let outside = outside_autocrlf();
            // A repository without a first commit has no HEAD to compare with.
            let has_commit = git_cmd(&target, &["rev-parse", "--verify", "-q", "HEAD"]).is_ok();
            let patch_refs: Vec<&str> = patch_refs
                .into_iter()
                .filter(|arg| has_commit || *arg != "HEAD")
                .collect();
            let patch = git_read(&target, &patch_refs, outside)
                .map_err(|e| format!("git diff failed while archiving worktree: {e}"))?;
            write_private_file(&archive_path.join("changes.patch"), &patch)?;
            write_private_file(&archive_path.join("status.txt"), status.as_bytes())?;
            let mut archived_files: Vec<String> =
                vec!["changes.patch".to_string(), "status.txt".to_string()];

            let mut changed_args = vec!["diff", "--name-only", "-z", "--no-renames"];
            changed_args.extend(has_commit.then_some("HEAD"));
            let changed_paths = git_names(&target, &changed_args)
                .map_err(|e| format!("git diff failed while archiving worktree: {e}"))?;
            let mut excluded: Vec<String> = Vec::new();
            for path in changed_paths
                .iter()
                .chain(untracked_paths.iter())
                .chain(ignored_secret_paths.iter())
            {
                if is_secret_filename(path) && !excluded.contains(path) {
                    excluded.push(path.clone());
                }
            }
            excluded.sort();

            for rel in &changed_paths {
                if target.join(rel).is_dir() {
                    return Err(format!(
                        "{rel} is a repository of its own; move it away first"
                    ));
                }
            }
            // One file that cannot be saved stops the cleanup, so nothing is lost.
            for rel in &excluded {
                let clean = validate_contained_relative_path(rel)?;
                let deleted = fs::symlink_metadata(target.join(&clean)).is_err();
                if deleted && changed_paths.contains(rel) {
                    continue;
                }
                let place = format!("secrets/{clean}");
                archive_file(&target.join(&clean), &archive_path.join(&place), rel)?;
                quarantined_secrets.push(place);
            }
            quarantined_secrets.sort();
            for rel in untracked_paths
                .iter()
                .filter(|rel| !is_secret_filename(rel))
            {
                let clean = validate_contained_relative_path(rel)?;
                let place = format!("untracked/{clean}");
                archive_file(&target.join(&clean), &archive_path.join(&place), rel)?;
                archived_files.push(place);
            }
            archived_files.sort();

            let manifest = json!({
                "source": target.to_string_lossy(),
                "archived_at_ms": stamp,
                "dirty": true,
                "excluded": excluded,
                "excluded_secrets": excluded,
                "excluded_secret_paths": excluded,
                "quarantined_secrets": quarantined_secrets,
                "archived_files": archived_files,
                "directory_mode": "0700",
                "file_mode": "0600",
                "branch_preserved": true,
            });
            let manifest_text = format!(
                "{}\n",
                serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?
            );
            write_private_file(
                &archive_path.join("manifest.json"),
                manifest_text.as_bytes(),
            )?;
            archive_out = Some(archive_path.to_string_lossy().into_owned());
        }

        git_write_cmd(
            &root,
            &["worktree", "remove", "--force", &target.to_string_lossy()],
        )
        .map_err(|e| format!("worktree remove failed: {e}"))?;
        if target.exists() {
            return Err("worktree remove reported success but the directory still exists".into());
        }
        if let Some(p) = self.projects.get_mut(&project.id) {
            if record_idx < p.worktrees.len() {
                p.worktrees.remove(record_idx);
            }
        }
        self.save_projects()?;
        Ok(json!({
            "removed": true,
            "path": target.to_string_lossy(),
            "dirty": dirty,
            "archive": archive_out,
            "quarantined_secrets": quarantined_secrets,
            "branch_preserved": true,
        }))
    }

    /// EX30: Guarded Git write action (stage / commit / push / pr_create) on an owned worktree.
    /// Test helper that runs plan, write and finish in one call.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_git_write(
        &mut self,
        worktree_id: &str,
        action: &str,
        explicit_approval: bool,
        force: bool,
        active_terminal: bool,
        paths: Vec<String>,
        commit_message: Option<&str>,
        pr_title: Option<&str>,
        pr_body: Option<&str>,
    ) -> Result<Value, String> {
        let plan = self.plan_git_write(
            worktree_id,
            action,
            explicit_approval,
            force,
            active_terminal,
            paths,
            commit_message,
            pr_title,
            pr_body,
        )?;
        let result = run_git_write(&plan);
        self.finish_git_write(&plan, &result)?;
        result
    }

    /// Checks the Git write guard against the stored worktrees and returns what the
    /// blocking part needs. Runs under the broker lock; the write itself does not.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_git_write(
        &self,
        worktree_id: &str,
        action: &str,
        explicit_approval: bool,
        force: bool,
        active_terminal: bool,
        paths: Vec<String>,
        commit_message: Option<&str>,
        pr_title: Option<&str>,
        pr_body: Option<&str>,
    ) -> Result<GitWritePlan, String> {
        let mut located: Option<(String, usize, WorktreeRecord)> = None;
        for (pid, proj) in &self.projects {
            if let Some((idx, wt)) = proj
                .worktrees
                .iter()
                .enumerate()
                .find(|(_, w)| w.id == worktree_id)
            {
                located = Some((pid.clone(), idx, wt.clone()));
                break;
            }
        }
        let (pid, idx, wt) =
            located.ok_or_else(|| "only an owned worktree is writable".to_string())?;
        validate_git_write_action(&GitWriteGuardInput {
            action: action.into(),
            branch: wt.branch.clone(),
            owned_worktree: wt.owned,
            explicit_approval,
            force,
            active_run_or_terminal: active_terminal,
            paths: paths.clone(),
            push_succeeded: wt.pushed,
        })?;
        Ok(GitWritePlan {
            pid,
            idx,
            worktree_id: worktree_id.to_string(),
            wt_path: PathBuf::from(&wt.path),
            branch: wt.branch,
            action: action.to_string(),
            paths,
            commit_message: commit_message.map(str::to_string),
            pr_title: pr_title.map(str::to_string),
            pr_body: pr_body.map(str::to_string),
        })
    }

    /// Stores the pushed flag and pull request URL a finished write changes. Runs under
    /// the broker lock after the blocking part returned.
    pub fn finish_git_write(
        &mut self,
        plan: &GitWritePlan,
        result: &Result<Value, String>,
    ) -> Result<(), String> {
        let Ok(value) = result else {
            return Ok(());
        };
        match plan.action.as_str() {
            "commit" => {
                if let Some(proj) = self.projects.get_mut(&plan.pid) {
                    if let Some(w) = proj.worktrees.get_mut(plan.idx) {
                        w.pushed = false;
                    }
                }
                self.save_projects()?;
            }
            "push" => {
                if let Some(proj) = self.projects.get_mut(&plan.pid) {
                    if let Some(w) = proj.worktrees.get_mut(plan.idx) {
                        w.pushed = true;
                    }
                }
                self.save_projects()?;
            }
            "pr_create" => {
                if let Some(url) = value.get("url").and_then(Value::as_str) {
                    if let Some(proj) = self.projects.get_mut(&plan.pid) {
                        if let Some(w) = proj.worktrees.get_mut(plan.idx) {
                            w.pr_url = Some(url.to_string());
                        }
                    }
                    self.save_projects()?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub fn cache_success(&mut self, kind: &str, items: Vec<Value>) -> Result<Value, String> {
        let envelope = {
            let cache = match kind {
                "links" => &mut self.links_caches.links,
                "issues" => &mut self.links_caches.issues,
                "workflow_runs" => &mut self.links_caches.workflow_runs,
                "checks" => &mut self.links_caches.checks,
                other => return Err(format!("unknown cache kind: {other}")),
            };
            cache.apply_success(items, now_ms())?;
            cache_envelope(cache, kind)
        };
        self.save_links_caches()?;
        Ok(envelope)
    }

    pub fn cache_failure(&mut self, kind: &str, error: String) -> Value {
        let envelope = {
            let cache = match kind {
                "links" => &mut self.links_caches.links,
                "issues" => &mut self.links_caches.issues,
                "workflow_runs" => &mut self.links_caches.workflow_runs,
                "checks" => &mut self.links_caches.checks,
                _ => {
                    return json!({
                        "state": "failed",
                        "stale": false,
                        "fetched_at_ms": 0,
                        "error": error,
                        "items": [],
                    })
                }
            };
            cache.apply_failure(error);
            cache_envelope(cache, kind)
        };
        let _ = self.save_links_caches();
        envelope
    }

    // --- EX33 Notes & Snapshots ---

    pub fn list_notes(&self, project_id: Option<&str>) -> Result<Vec<NoteRecord>, String> {
        let filter = match normalize_optional_project_ref(project_id) {
            Some(raw) => Some(self.resolve_project(Some(raw))?.id.clone()),
            None => None,
        };
        let mut notes: Vec<NoteRecord> = self
            .notes
            .values()
            .filter(|note| {
                filter
                    .as_deref()
                    .map(|pid| note.project_id.as_deref() == Some(pid))
                    .unwrap_or(true)
            })
            .cloned()
            .collect();
        notes.sort_by(|a, b| {
            b.updated_at_ms
                .cmp(&a.updated_at_ms)
                .then_with(|| a.note_id.cmp(&b.note_id))
        });
        Ok(notes)
    }

    pub fn save_note(
        &mut self,
        note_id: Option<String>,
        project_id: Option<String>,
        title: String,
        body: String,
    ) -> Result<NoteRecord, String> {
        let title = title.trim().to_string();
        if title.chars().count() > MAX_NOTE_TITLE_CHARS {
            return Err(format!(
                "note title exceeds {MAX_NOTE_TITLE_CHARS} characters"
            ));
        }
        if body.chars().count() > MAX_NOTE_BODY_CHARS {
            return Err(format!(
                "note body exceeds {MAX_NOTE_BODY_CHARS} characters"
            ));
        }
        if title.is_empty() && body.trim().is_empty() {
            return Err("note title or body is required".into());
        }
        let requested_project = match normalize_optional_project_ref(project_id.as_deref()) {
            Some(raw) => Some(self.resolve_project(Some(raw))?.id.clone()),
            None => None,
        };
        let resolved_title = if title.is_empty() {
            "Untitled note".to_string()
        } else {
            title
        };
        if let Some(id) = note_id {
            let existing = self
                .notes
                .get(&id)
                .ok_or_else(|| "note_not_found: unknown note_id".to_string())?;
            if let Some(existing_project) = existing.project_id.as_deref() {
                if requested_project.as_deref() != Some(existing_project) {
                    return Err(
                        "workspace_mismatch: note update requires the matching workspace id".into(),
                    );
                }
            }
            let effective_project = existing.project_id.clone().or(requested_project);
            let rec = NoteRecord {
                note_id: id.clone(),
                project_id: effective_project,
                title: resolved_title,
                sha256: sha256_hex(body.as_bytes()),
                body,
                updated_at_ms: now_ms(),
            };
            self.notes.insert(id, rec.clone());
            self.save_notes()?;
            return Ok(rec);
        }
        let id = new_id();
        let rec = NoteRecord {
            note_id: id.clone(),
            project_id: requested_project,
            title: resolved_title,
            sha256: sha256_hex(body.as_bytes()),
            body,
            updated_at_ms: now_ms(),
        };
        self.notes.insert(id, rec.clone());
        self.save_notes()?;
        Ok(rec)
    }

    pub fn delete_note(
        &mut self,
        note_id: &str,
        project_id: Option<&str>,
        explicit_approval: bool,
    ) -> Result<Value, String> {
        if !explicit_approval {
            return Err(
                "save_without_approval: deleting a note requires explicit confirmation".into(),
            );
        }
        let note = self
            .notes
            .get(note_id)
            .cloned()
            .ok_or_else(|| "note_not_found: unknown note_id".to_string())?;
        let requested_project = match normalize_optional_project_ref(project_id) {
            Some(raw) => Some(self.resolve_project(Some(raw))?.id.clone()),
            None => None,
        };
        if requested_project != note.project_id {
            return Err(
                "workspace_mismatch: note delete requires the matching workspace id".into(),
            );
        }
        self.notes.remove(note_id);
        self.save_notes()?;
        Ok(json!({
            "deleted": true,
            "note_id": note.note_id,
            "project_id": note.project_id,
            "sha256": note.sha256,
            "deleted_at_ms": now_ms(),
        }))
    }

    pub fn create_snapshot(
        &mut self,
        project_id: Option<&str>,
        label: &str,
        snapshots_enabled: bool,
    ) -> Result<(SnapshotRecord, Vec<String>), String> {
        if !snapshots_enabled {
            return Err(
                "snapshots_disabled: enable snapshots in Settings before creating one".into(),
            );
        }
        let (project_id, project_path) = {
            let project = self.resolve_project(project_id)?;
            let root = existing_folder(&project.path)?;
            (project.id.clone(), root)
        };
        let label = label.trim();
        if label.chars().count() > MAX_SNAPSHOT_LABEL_CHARS {
            return Err(format!(
                "snapshot label exceeds {MAX_SNAPSHOT_LABEL_CHARS} characters"
            ));
        }
        let label = if label.is_empty() {
            "Snapshot".to_string()
        } else {
            label.to_string()
        };
        let files_list = self.list_files(Some(&project_id), 100)?;
        let root = Path::new(&project_path);
        let mut captured = BTreeMap::new();
        for rel in files_list.into_iter().take(25) {
            let Ok(clean) = validate_contained_relative_path(&rel) else {
                continue;
            };
            if is_secret_filename(&clean) {
                continue;
            }
            let Ok(target) = safe_restore_target(root, &clean) else {
                continue;
            };
            let Ok(meta) = fs::symlink_metadata(&target) else {
                continue;
            };
            if !meta.file_type().is_file() || meta.len() > 64 * 1024 {
                continue;
            }
            if let Ok(bytes) = fs::read(&target) {
                if bytes.len() <= 64 * 1024 {
                    if let Ok(text) = String::from_utf8(bytes) {
                        captured.insert(clean, text);
                    }
                }
            }
        }
        let digest = sha256_hex(
            serde_json::to_string(&captured)
                .unwrap_or_default()
                .as_bytes(),
        );
        let snap = SnapshotRecord {
            snapshot_id: new_id(),
            project_id: project_id.clone(),
            label,
            files: captured,
            digest_sha256: digest,
            created_at_ms: now_ms(),
        };
        self.snapshots
            .insert(snap.snapshot_id.clone(), snap.clone());
        let pruned = prune_snapshots_for_project(
            &mut self.snapshots,
            &project_id,
            &snap.snapshot_id,
            MAX_SNAPSHOTS_PER_PROJECT,
        );
        self.save_snapshots()?;
        Ok((snap, pruned))
    }

    pub fn list_snapshots(&self, project_id: Option<&str>) -> Result<Vec<Value>, String> {
        let filter = match normalize_optional_project_ref(project_id) {
            Some(raw) => Some(self.resolve_project(Some(raw))?.id.clone()),
            None => None,
        };
        let mut snapshots: Vec<&SnapshotRecord> = self
            .snapshots
            .values()
            .filter(|snapshot| {
                filter
                    .as_deref()
                    .map(|pid| snapshot.project_id == pid)
                    .unwrap_or(true)
            })
            .collect();
        snapshots.sort_by(|a, b| {
            b.created_at_ms
                .cmp(&a.created_at_ms)
                .then_with(|| a.snapshot_id.cmp(&b.snapshot_id))
        });
        Ok(snapshots
            .into_iter()
            .map(|s| {
                json!({
                    "snapshot_id": s.snapshot_id,
                    "project_id": s.project_id,
                    "label": s.label,
                    "file_count": s.files.len(),
                    "digest_sha256": s.digest_sha256,
                    "created_at_ms": s.created_at_ms,
                })
            })
            .collect())
    }

    pub fn delete_snapshot(
        &mut self,
        snapshot_id: &str,
        project_id: Option<&str>,
        explicit_approval: bool,
    ) -> Result<Value, String> {
        if !explicit_approval {
            return Err(
                "save_without_approval: deleting a snapshot requires explicit confirmation".into(),
            );
        }
        let snapshot = self
            .snapshots
            .get(snapshot_id)
            .cloned()
            .ok_or_else(|| "snapshot_not_found: unknown snapshot_id".to_string())?;
        let requested_project = match normalize_optional_project_ref(project_id) {
            Some(raw) => Some(self.resolve_project(Some(raw))?.id.clone()),
            None => None,
        };
        if requested_project.as_deref() != Some(snapshot.project_id.as_str()) {
            return Err(
                "workspace_mismatch: snapshot delete requires the matching workspace id".into(),
            );
        }
        self.snapshots.remove(snapshot_id);
        self.save_snapshots()?;
        Ok(json!({
            "deleted": true,
            "snapshot_id": snapshot.snapshot_id,
            "project_id": snapshot.project_id,
            "label": snapshot.label,
            "digest_sha256": snapshot.digest_sha256,
            "deleted_at_ms": now_ms(),
        }))
    }

    pub fn restore_snapshot(
        &self,
        snapshot_id: &str,
        project_id: Option<&str>,
        explicit_approval: bool,
        snapshots_enabled: bool,
    ) -> Result<Value, String> {
        if !snapshots_enabled {
            return Err(
                "snapshots_disabled: enable snapshots in Settings before restoring one".into(),
            );
        }
        if !explicit_approval {
            return Err(
                "save_without_approval: restoring a snapshot requires write approval".into(),
            );
        }
        let snap = self
            .snapshots
            .get(snapshot_id)
            .ok_or_else(|| "snapshot_not_found: unknown snapshot_id".to_string())?;
        let requested_project = match normalize_optional_project_ref(project_id) {
            Some(raw) => Some(self.resolve_project(Some(raw))?.id.clone()),
            None => None,
        };
        if requested_project.as_deref() != Some(snap.project_id.as_str()) {
            return Err(
                "workspace_mismatch: snapshot restore requires the matching workspace id".into(),
            );
        }
        let project = self.resolve_project(Some(&snap.project_id))?;
        let root = existing_folder(&project.path)?;
        let mut planned: Vec<(PathBuf, &str)> = Vec::new();
        for (rel, content) in &snap.files {
            let clean = validate_contained_relative_path(rel)?;
            if is_secret_filename(&clean) {
                continue;
            }
            let target = safe_restore_target(&root, &clean)?;
            if let Ok(meta) = fs::symlink_metadata(&target) {
                if meta.file_type().is_symlink() {
                    return Err("symlink_escape_save: snapshot restore target is a symlink".into());
                }
                if meta.is_dir() {
                    return Err("invalid_request: snapshot restore target is a directory".into());
                }
                if let Ok(bytes) = fs::read(&target) {
                    if String::from_utf8(bytes).is_err() {
                        continue;
                    }
                }
            }
            planned.push((target, content.as_str()));
        }
        let mut restored = 0usize;
        for (target, content) in planned {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::write(&target, content.as_bytes()).map_err(|e| e.to_string())?;
            restored += 1;
        }
        Ok(json!({
            "snapshot_id": snap.snapshot_id,
            "project_id": snap.project_id,
            "restored_files": restored,
            "digest_sha256": snap.digest_sha256,
        }))
    }

    /// EX31: Bounded local listening ports discovery + links/checks cache.
    pub fn list_local_ports(&self) -> Value {
        let out = Command::new("lsof")
            .args(["-nP", "-iTCP", "-sTCP:LISTEN"])
            .output();
        let mut ports = Vec::new();
        if let Ok(o) = out {
            for line in String::from_utf8_lossy(&o.stdout).lines().skip(1).take(64) {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 9 {
                    ports.push(json!({
                        "command": parts[0],
                        "pid": parts[1],
                        "address": parts[parts.len() - 2],
                    }));
                }
            }
        }
        json!({
            "ports": ports,
            "fetched_at_ms": now_ms(),
            "stale": false,
        })
    }
}

#[cfg(test)]
#[path = "worktree_tests.rs"]
mod worktree_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_with_file(content: &str) -> tempfile::TempDir {
        let dir = tempfile::TempDir::new().unwrap();
        for args in [
            vec!["init", "-q", "-b", "main"],
            vec!["config", "user.name", "Test"],
            vec!["config", "user.email", "test@openbrowser.invalid"],
        ] {
            git_write_cmd(dir.path(), &args).unwrap();
        }
        fs::write(dir.path().join("file.txt"), content).unwrap();
        let no_conversion = ["-c", "core.autocrlf=false"];
        for args in [vec!["add", "file.txt"], vec!["commit", "-q", "-m", "seed"]] {
            git_write_cmd(dir.path(), &[&no_conversion[..], &args].concat()).unwrap();
        }
        dir
    }

    /// Adds the folder the way a person does, under the id the older tests use.
    fn add_project(manager: &mut ProjectManager, path: &Path) {
        let mut rec = manager
            .add_source_commit(&json!({
                "source_kind": "local_folder",
                "target": path.to_string_lossy(),
                "confirmed": true,
            }))
            .unwrap();
        let generated = rec.id.clone();
        manager.projects.remove(&generated);
        rec.id = "default".to_string();
        manager.projects.insert("default".to_string(), rec);
        manager.save_projects().unwrap();
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_folder_picker_keeps_accents() {
        let script = windows_folder_picker_script();
        assert_eq!(script.lines().next(), Some(WINDOWS_PICKER_PREFIX));
        let probe = format!("{WINDOWS_PICKER_PREFIX}\n[Console]::Out.WriteLine('José Núñez')");
        let out = Command::new("powershell")
            .args(["-NoProfile", "-STA", "-Command", probe.as_str()])
            .stdin(Stdio::null())
            .output()
            .expect("start PowerShell");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8(out.stdout).expect("UTF-8 output").trim(),
            "José Núñez"
        );
    }

    #[test]
    fn converted_line_endings_do_not_count_as_changes() {
        let repo = repo_with_file("one\ntwo\n");
        // A checkout by Git for Windows, which converts line endings by default.
        let file = repo.path().join("file.txt");
        fs::remove_file(&file).unwrap();
        let checkout = ["-c", "core.autocrlf=true", "checkout", "--", "file.txt"];
        git_write_cmd(repo.path(), &checkout).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "one\r\ntwo\r\n");
        let mut age = 0;
        let mut status = |outside| {
            // A new file time makes git compare the content and ignore its cache.
            age += 100;
            let time = std::time::SystemTime::now() - std::time::Duration::from_secs(age);
            let handle = fs::OpenOptions::new().write(true).open(&file).unwrap();
            handle.set_modified(time).unwrap();
            git_read(repo.path(), &["status", "--porcelain"], outside)
                .map(git_text)
                .unwrap()
                .trim()
                .to_string()
        };
        assert_eq!(status(Some("true")), "");
        assert_eq!(status(None), "M file.txt");
        git_write_cmd(repo.path(), &["config", "core.autocrlf", "false"]).unwrap();
        assert_eq!(status(Some("true")), "M file.txt");
    }

    #[test]
    fn large_git_output_is_read_completely() {
        let repo = repo_with_file("");
        let content = "a line of text\n".repeat(200_000);
        fs::write(repo.path().join("file.txt"), &content).unwrap();
        let diff = git_cmd(repo.path(), &["diff", "--no-ext-diff", "--", "file.txt"]).unwrap();
        assert!(diff.len() > content.len(), "{}", diff.len());
    }

    #[cfg(unix)]
    #[test]
    fn resolve_editor_uses_supplied_shell_path_and_allowlist() {
        let root = std::env::temp_dir().join(format!("ob-editor-resolve-{}", new_id()));
        let bin = root.join("bin");
        fs::create_dir_all(&bin).unwrap();
        let code = bin.join("code");
        fs::write(&code, "#!/bin/sh\nexit 0\n").unwrap();
        platform::make_executable(&code);
        fs::create_dir_all(bin.join("cursor")).unwrap();

        let path = bin.to_string_lossy().to_string();
        assert_eq!(resolve_allowlisted_editor("code", &path), Some(code));
        assert_eq!(resolve_allowlisted_editor("cursor", &path), None);
        assert_eq!(resolve_allowlisted_editor("bash", &path), None);
        assert_eq!(resolve_allowlisted_editor("code", ""), None);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolves_projects_by_id_and_path_and_lists_canonical_fields() {
        let root = std::env::temp_dir().join(format!("ob-project-resolve-{}", new_id()));
        let project = root.join("repo");
        fs::create_dir_all(&project).unwrap();
        let mut manager = ProjectManager::open(project.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &project);
        let by_id = manager.resolve_project(Some("default")).unwrap();
        assert_eq!(by_id.id, "default");
        let by_path = manager
            .resolve_project(Some(project.to_string_lossy().as_ref()))
            .unwrap();
        assert_eq!(by_path.id, "default");
        let canon = project.real_path().unwrap();
        let by_canon = manager
            .resolve_project(Some(canon.to_string_lossy().as_ref()))
            .unwrap();
        assert_eq!(by_canon.id, "default");
        assert!(manager.resolve_project(Some("/no/such/project")).is_err());

        let listed = manager.list_projects();
        assert_eq!(listed.len(), 1);
        let row = &listed[0];
        assert_eq!(row["id"], "default");
        assert!(row.get("head").is_some());
        assert!(row.get("dirty").is_some());
        assert_eq!(row["is_default"], true);
        assert!(row["worktrees"].is_array());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn caches_are_separate_and_failures_preserve_last_good_data() {
        let root = std::env::temp_dir().join(format!("ob-project-caches-{}", new_id()));
        let project = root.join("repo");
        fs::create_dir_all(&project).unwrap();
        let mut manager = ProjectManager::open(project, &root.join("data")).unwrap();
        manager
            .cache_success("links", vec![json!({"id": "thread-1"})])
            .unwrap();
        manager
            .cache_success("checks", vec![json!({"id": "check-1"})])
            .unwrap();
        let links = manager.cache_failure("links", "offline".into());
        assert_eq!(links["items"].as_array().unwrap().len(), 1);
        assert_eq!(links["stale"], true);
        assert_eq!(links["state"], "stale");
        let checks = manager
            .cache_success("checks", vec![json!({"id": "check-2"})])
            .unwrap();
        assert_eq!(checks["checks"][0]["id"], "check-2");
        let runs = manager.cache_failure("workflow_runs", "gh missing".into());
        assert!(runs["runs"].as_array().unwrap().is_empty());
        assert_eq!(runs["state"], "failed");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cleanup_rejects_targets_outside_managed_worktrees() {
        let root = std::env::temp_dir().join(format!("ob-project-cleanup-{}", new_id()));
        let project = root.join("repo");
        fs::create_dir_all(&project).unwrap();
        let mut manager = ProjectManager::open(project.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &project);
        let err = manager
            .cleanup_worktree(
                Some("default"),
                project.join("not-a-worktree").to_string_lossy().as_ref(),
                false,
            )
            .unwrap_err();
        assert!(err.contains("outside the managed worktrees directory"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn notes_enforce_workspace_binding_and_confirmation() {
        let root = std::env::temp_dir().join(format!("ob-notes-scope-{}", new_id()));
        let repo_a = root.join("repo-a");
        let repo_b = root.join("repo-b");
        fs::create_dir_all(&repo_a).unwrap();
        fs::create_dir_all(&repo_b).unwrap();
        let mut manager = ProjectManager::open(repo_a.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo_a);
        let added_b = manager
            .add_source_commit(&json!({
                "source_kind": "local_folder",
                "target": repo_b.to_string_lossy(),
                "confirmed": true,
            }))
            .unwrap();
        let rec = manager
            .save_note(
                None,
                Some("default".into()),
                "Scoped note".into(),
                "first body".into(),
            )
            .unwrap();
        assert_eq!(rec.project_id.as_deref(), Some("default"));
        let mismatch = manager
            .save_note(
                Some(rec.note_id.clone()),
                Some(added_b.id.clone()),
                "Wrong".into(),
                "body".into(),
            )
            .unwrap_err();
        assert!(mismatch.contains("workspace_mismatch"), "{mismatch}");
        let unapproved = manager
            .delete_note(&rec.note_id, Some("default"), false)
            .unwrap_err();
        assert!(unapproved.contains("save_without_approval"), "{unapproved}");
        let wrong_workspace = manager
            .delete_note(&rec.note_id, Some(&added_b.id), true)
            .unwrap_err();
        assert!(
            wrong_workspace.contains("workspace_mismatch"),
            "{wrong_workspace}"
        );
        assert_eq!(manager.list_notes(Some("default")).unwrap().len(), 1);
        assert!(manager.list_notes(Some(&added_b.id)).unwrap().is_empty());
        let deleted = manager
            .delete_note(&rec.note_id, Some("default"), true)
            .unwrap();
        assert_eq!(deleted["deleted"], true);
        let reloaded = ProjectManager::open(repo_a, &root.join("data")).unwrap();
        assert!(reloaded.notes.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn snapshot_retention_keeps_newest_twenty_per_project() {
        let root = std::env::temp_dir().join(format!("ob-snapshot-retention-{}", new_id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        let mut manager = ProjectManager::open(repo.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo);
        for index in 1..=20 {
            let id = format!("snap-{index:02}");
            manager.snapshots.insert(
                id.clone(),
                SnapshotRecord {
                    snapshot_id: id,
                    project_id: "default".into(),
                    label: format!("old {index}"),
                    files: BTreeMap::new(),
                    digest_sha256: "digest".into(),
                    created_at_ms: index,
                },
            );
        }
        manager.snapshots.insert(
            "other-project".into(),
            SnapshotRecord {
                snapshot_id: "other-project".into(),
                project_id: "other".into(),
                label: "other".into(),
                files: BTreeMap::new(),
                digest_sha256: "digest".into(),
                created_at_ms: 0,
            },
        );
        let (created, pruned) = manager
            .create_snapshot(Some("default"), "newest", true)
            .unwrap();
        assert_eq!(pruned, vec!["snap-01".to_string()]);
        assert_eq!(
            manager
                .snapshots
                .values()
                .filter(|item| item.project_id == "default")
                .count(),
            20
        );
        assert!(manager.snapshots.contains_key(&created.snapshot_id));
        assert!(manager.snapshots.contains_key("other-project"));
        let listed = manager.list_snapshots(Some("default")).unwrap();
        assert_eq!(listed.len(), 20);
        assert_eq!(listed[0]["snapshot_id"], created.snapshot_id);
        assert_eq!(listed.last().unwrap()["snapshot_id"], "snap-02");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn snapshot_delete_restore_and_enablement_contracts() {
        let root = std::env::temp_dir().join(format!("ob-snapshot-contract-{}", new_id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("README.md"), "v2\n").unwrap();
        let mut manager = ProjectManager::open(repo.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo);
        let disabled = manager
            .create_snapshot(Some("default"), "blocked", false)
            .unwrap_err();
        assert!(disabled.contains("snapshots_disabled"), "{disabled}");
        let mut files = BTreeMap::new();
        files.insert("README.md".to_string(), "v1\n".to_string());
        manager.snapshots.insert(
            "snap-1".into(),
            SnapshotRecord {
                snapshot_id: "snap-1".into(),
                project_id: "default".into(),
                label: "before edit".into(),
                files,
                digest_sha256: "digest".into(),
                created_at_ms: 1,
            },
        );
        let off = manager
            .restore_snapshot("snap-1", Some("default"), true, false)
            .unwrap_err();
        assert!(off.contains("snapshots_disabled"), "{off}");
        let unapproved = manager
            .restore_snapshot("snap-1", Some("default"), false, true)
            .unwrap_err();
        assert!(unapproved.contains("save_without_approval"), "{unapproved}");
        let wrong_workspace = manager
            .restore_snapshot("snap-1", None, true, true)
            .unwrap_err();
        assert!(
            wrong_workspace.contains("workspace_mismatch"),
            "{wrong_workspace}"
        );
        let restored = manager
            .restore_snapshot("snap-1", Some("default"), true, true)
            .unwrap();
        assert_eq!(restored["restored_files"], 1);
        assert_eq!(fs::read_to_string(repo.join("README.md")).unwrap(), "v1\n");
        let delete_unapproved = manager
            .delete_snapshot("snap-1", Some("default"), false)
            .unwrap_err();
        assert!(
            delete_unapproved.contains("save_without_approval"),
            "{delete_unapproved}"
        );
        let delete_wrong = manager.delete_snapshot("snap-1", None, true).unwrap_err();
        assert!(
            delete_wrong.contains("workspace_mismatch"),
            "{delete_wrong}"
        );
        let deleted = manager
            .delete_snapshot("snap-1", Some("default"), true)
            .unwrap();
        assert_eq!(deleted["deleted"], true);
        assert!(manager
            .delete_snapshot("snap-1", Some("default"), true)
            .unwrap_err()
            .contains("snapshot_not_found"));

        let outside = root.join("outside");
        fs::create_dir_all(&outside).unwrap();
        platform::link_dir(&outside, &repo.join("link")).unwrap();
        {
            let mut escape_files = BTreeMap::new();
            escape_files.insert("link/escape.txt".to_string(), "bad\n".to_string());
            manager.snapshots.insert(
                "snap-escape".into(),
                SnapshotRecord {
                    snapshot_id: "snap-escape".into(),
                    project_id: "default".into(),
                    label: "escape".into(),
                    files: escape_files,
                    digest_sha256: "digest".into(),
                    created_at_ms: 2,
                },
            );
            let escaped = manager
                .restore_snapshot("snap-escape", Some("default"), true, true)
                .unwrap_err();
            assert!(escaped.contains("symlink_escape_save"), "{escaped}");
            assert!(!outside.join("escape.txt").exists());
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn editor_write_requires_approval_conflict_and_containment() {
        let root = std::env::temp_dir().join(format!("ob-editor-write-{}", new_id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("README.md"), "base\n").unwrap();
        let mut manager = ProjectManager::open(repo.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo);
        let file = manager
            .read_file(Some("default"), None, "README.md")
            .unwrap();
        let base_sha = file["sha256"].as_str().unwrap().to_string();
        let no_approval = manager
            .write_file(
                Some("default"),
                None,
                "README.md",
                "next\n",
                &base_sha,
                false,
            )
            .unwrap_err();
        assert!(
            no_approval.contains("save_without_approval"),
            "{no_approval}"
        );
        let conflict = manager
            .write_file(Some("default"), None, "README.md", "next\n", "stale", true)
            .unwrap_err();
        assert!(conflict.contains("overwrite_external_edit"), "{conflict}");
        let traversal = manager
            .write_file(
                Some("default"),
                None,
                "../escape.txt",
                "next\n",
                &base_sha,
                true,
            )
            .unwrap_err();
        assert!(traversal.contains("path_traversal_save"), "{traversal}");
        let secret = manager
            .write_file(Some("default"), None, ".env", "next\n", &base_sha, true)
            .unwrap_err();
        assert!(secret.contains("permission_denied"), "{secret}");
        let saved = manager
            .write_file(
                Some("default"),
                None,
                "README.md",
                "next\n",
                &base_sha,
                true,
            )
            .unwrap();
        assert_eq!(saved["state"], "saved");
        assert_eq!(
            fs::read_to_string(repo.join("README.md")).unwrap(),
            "next\n"
        );
        #[cfg(unix)]
        {
            let outside = root.join("outside.txt");
            fs::write(&outside, "outside\n").unwrap();
            platform::copy_link(&outside, &repo.join("link.txt")).unwrap();
            let outside_sha = sha256_hex(b"outside\n");
            let escaped = manager
                .write_file(
                    Some("default"),
                    None,
                    "link.txt",
                    "bad\n",
                    &outside_sha,
                    true,
                )
                .unwrap_err();
            assert!(escaped.contains("symlink_escape_save"), "{escaped}");
            assert_eq!(fs::read_to_string(&outside).unwrap(), "outside\n");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn editor_create_and_delete_require_approval_exclusivity_and_containment() {
        let root = std::env::temp_dir().join(format!("ob-editor-create-delete-{}", new_id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("existing.md"), "exists\n").unwrap();
        let mut manager = ProjectManager::open(repo.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo);

        let no_approval = manager
            .create_file(Some("default"), None, "new.md", "hello\n", false)
            .unwrap_err();
        assert!(
            no_approval.contains("save_without_approval"),
            "{no_approval}"
        );
        let created = manager
            .create_file(Some("default"), None, "new.md", "hello\n", true)
            .unwrap();
        assert_eq!(created["state"], "created");
        assert_eq!(fs::read_to_string(repo.join("new.md")).unwrap(), "hello\n");
        let exists = manager
            .create_file(Some("default"), None, "new.md", "again\n", true)
            .unwrap_err();
        assert!(exists.contains("file_exists"), "{exists}");
        let traversal = manager
            .create_file(Some("default"), None, "../escape.txt", "bad\n", true)
            .unwrap_err();
        assert!(traversal.contains("path_traversal_save"), "{traversal}");
        let secret = manager
            .create_file(Some("default"), None, ".env", "SECRET=1\n", true)
            .unwrap_err();
        assert!(secret.contains("permission_denied"), "{secret}");
        let missing_parent = manager
            .create_file(Some("default"), None, "missing/new.md", "bad\n", true)
            .unwrap_err();
        assert!(
            missing_parent.contains("folder_not_found"),
            "{missing_parent}"
        );

        let sha = sha256_hex(b"hello\n");
        let unapproved_delete = manager
            .delete_file(Some("default"), None, "new.md", &sha, false)
            .unwrap_err();
        assert!(
            unapproved_delete.contains("save_without_approval"),
            "{unapproved_delete}"
        );
        let stale_delete = manager
            .delete_file(Some("default"), None, "new.md", "stale", true)
            .unwrap_err();
        assert!(
            stale_delete.contains("overwrite_external_edit"),
            "{stale_delete}"
        );
        let deleted = manager
            .delete_file(Some("default"), None, "new.md", &sha, true)
            .unwrap();
        assert_eq!(deleted["state"], "deleted");
        assert!(!repo.join("new.md").exists());
        let dir_delete = manager
            .delete_file(Some("default"), None, "existing.md", "bad", true)
            .unwrap_err();
        assert!(
            dir_delete.contains("overwrite_external_edit") || dir_delete.contains("file not"),
            "{dir_delete}"
        );

        #[cfg(unix)]
        {
            let outside = root.join("outside.txt");
            fs::write(&outside, "outside\n").unwrap();
            platform::copy_link(&outside, &repo.join("link.txt")).unwrap();
            let link_delete = manager
                .delete_file(
                    Some("default"),
                    None,
                    "link.txt",
                    &sha256_hex(b"outside\n"),
                    true,
                )
                .unwrap_err();
            assert!(link_delete.contains("permission_denied"), "{link_delete}");
            assert!(outside.exists());
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn snapshot_retention_protects_new_snapshot_on_timestamp_tie() {
        let mut snapshots = BTreeMap::new();
        for index in 0..20 {
            let id = format!("a-{index:02}");
            snapshots.insert(
                id.clone(),
                SnapshotRecord {
                    snapshot_id: id,
                    project_id: "default".into(),
                    label: "old".into(),
                    files: BTreeMap::new(),
                    digest_sha256: "digest".into(),
                    created_at_ms: 100,
                },
            );
        }
        snapshots.insert(
            "z-protected".into(),
            SnapshotRecord {
                snapshot_id: "z-protected".into(),
                project_id: "default".into(),
                label: "new".into(),
                files: BTreeMap::new(),
                digest_sha256: "digest".into(),
                created_at_ms: 100,
            },
        );
        let pruned = prune_snapshots_for_project(&mut snapshots, "default", "z-protected", 20);
        assert_eq!(pruned, vec!["a-00".to_string()]);
        assert!(snapshots.contains_key("z-protected"));
        assert_eq!(snapshots.len(), 20);
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_capture_skips_symlinks_and_restore_preflights_all_targets() {
        let root = std::env::temp_dir().join(format!("ob-snapshot-containment-{}", new_id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(repo.join("README.md"), "inside\n").unwrap();
        let outside = root.join("outside.txt");
        fs::write(&outside, "outside-sensitive\n").unwrap();
        platform::copy_link(&outside, &repo.join("escape.txt")).unwrap();
        git_write_cmd(&repo, &["init", "-q", "-b", "main"]).unwrap();
        git_write_cmd(&repo, &["add", "README.md", "escape.txt"]).unwrap();
        git_write_cmd(
            &repo,
            &[
                "-c",
                "user.name=OpenBrowser Test",
                "-c",
                "user.email=test@openbrowser.invalid",
                "commit",
                "-q",
                "-m",
                "seed",
            ],
        )
        .unwrap();
        let mut manager = ProjectManager::open(repo.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo);
        let (snap, _) = manager
            .create_snapshot(Some("default"), "capture", true)
            .unwrap();
        assert!(snap.files.contains_key("README.md"));
        assert!(!snap.files.contains_key("escape.txt"));

        let outside_dir = root.join("outside-dir");
        fs::create_dir_all(&outside_dir).unwrap();
        platform::copy_link(&outside_dir, &repo.join("link")).unwrap();
        let mut files = BTreeMap::new();
        files.insert(
            "a-good.txt".to_string(),
            "should not be written\n".to_string(),
        );
        files.insert("link/escape.txt".to_string(), "bad\n".to_string());
        manager.snapshots.insert(
            "snap-atomic".into(),
            SnapshotRecord {
                snapshot_id: "snap-atomic".into(),
                project_id: "default".into(),
                label: "atomic".into(),
                files,
                digest_sha256: "digest".into(),
                created_at_ms: 1,
            },
        );
        let escaped = manager
            .restore_snapshot("snap-atomic", Some("default"), true, true)
            .unwrap_err();
        assert!(escaped.contains("symlink_escape_save"), "{escaped}");
        assert!(!repo.join("a-good.txt").exists());
        assert!(!outside_dir.join("escape.txt").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn new_project_creates_directory_and_auto_preview_validates() {
        let root = std::env::temp_dir().join(format!("ob-new-proj-{}", new_id()));
        let base_repo = root.join("base");
        fs::create_dir_all(&base_repo).unwrap();
        let mut manager = ProjectManager::open(base_repo.clone(), &root.join("data")).unwrap();

        let new_dir = root.join("brand-new-app");
        let preview = manager
            .add_source_preview(&json!({
                "source_kind": "new_project",
                "target": new_dir.to_string_lossy(),
            }))
            .unwrap();
        assert_eq!(preview["valid"], true);
        assert_eq!(preview["will_create"], true);

        let created = manager
            .add_source_commit(&json!({
                "source_kind": "new_project",
                "target": new_dir.to_string_lossy(),
                "confirmed": true,
            }))
            .unwrap();
        assert_eq!(created.name, "brand-new-app");
        assert!(new_dir.is_dir());
        assert!(new_dir.join(".git").exists());

        let auto_existing = manager
            .add_source_preview(&json!({
                "source_kind": "auto",
                "target": new_dir.to_string_lossy(),
            }))
            .unwrap();
        assert_eq!(auto_existing["source_kind"], "local_folder");
        assert_eq!(auto_existing["valid"], true);

        let missing_local = manager
            .add_source_preview(&json!({
                "source_kind": "local_folder",
                "target": root.join("does-not-exist").to_string_lossy(),
            }))
            .unwrap();
        assert_eq!(missing_local["valid"], false);
        assert!(missing_local["reason"]
            .as_str()
            .unwrap_or("")
            .contains("does not exist"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn typed_relative_new_project_name_resolves_under_home_projects_without_creating() {
        let root = std::env::temp_dir().join(format!("ob-typed-proj-{}", new_id()));
        let base_repo = root.join("base");
        fs::create_dir_all(&base_repo).unwrap();
        let manager = ProjectManager::open(base_repo.clone(), &root.join("data")).unwrap();

        let name = format!("ob-typed-{}", new_id());
        let preview = manager
            .add_source_preview(&json!({
                "source_kind": "auto",
                "target": name,
            }))
            .unwrap();
        assert_eq!(preview["valid"], true, "{preview}");
        assert_eq!(preview["source_kind"], "new_project");
        assert_eq!(preview["will_create"], true);
        let resolved = PathBuf::from(preview["resolved_path"].as_str().unwrap());
        assert_eq!(resolved.file_name().unwrap().to_string_lossy(), name);
        assert_eq!(resolved.parent().unwrap().file_name().unwrap(), "Projects");
        assert!(!resolved.exists(), "preview must not create the directory");
        assert_eq!(preview["name"].as_str().unwrap_or(""), name);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn project_preview_rejects_traversal_and_filesystem_root() {
        let root = std::env::temp_dir().join(format!("ob-guard-proj-{}", new_id()));
        let base_repo = root.join("base");
        fs::create_dir_all(&base_repo).unwrap();
        let mut manager = ProjectManager::open(base_repo.clone(), &root.join("data")).unwrap();

        let traversal = manager
            .add_source_preview(&json!({
                "source_kind": "auto",
                "target": "../escape-project",
            }))
            .unwrap();
        assert_eq!(traversal["valid"], false, "{traversal}");
        assert!(traversal["reason"]
            .as_str()
            .unwrap_or("")
            .contains("traversal"));

        let root_folder = manager
            .add_source_preview(&json!({
                "source_kind": "auto",
                "target": "/",
            }))
            .unwrap();
        assert_eq!(root_folder["valid"], false, "{root_folder}");
        assert!(root_folder["reason"]
            .as_str()
            .unwrap_or("")
            .contains("filesystem root"));

        let root_new = manager
            .add_source_preview(&json!({
                "source_kind": "new_project",
                "target": "/",
            }))
            .unwrap();
        assert_eq!(root_new["valid"], false, "{root_new}");

        let commit = manager.add_source_commit(&json!({
            "source_kind": "local_folder",
            "target": "/",
            "confirmed": true,
        }));
        assert!(commit.is_err(), "root must never register as a project");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn worktree_status_view_reports_live_branch_dirty_upstream_and_detached_state() {
        let root = std::env::temp_dir().join(format!("ob-worktree-status-{}", new_id()));
        let repo = root.join("repo");
        let remote = root.join("remote.git");
        fs::create_dir_all(&repo).unwrap();
        git_write_cmd(&root, &["init", "--bare", "-q", remote.to_str().unwrap()]).unwrap();
        git_write_cmd(&repo, &["init", "-q", "-b", "main"]).unwrap();
        fs::write(repo.join("README.md"), "base\n").unwrap();
        git_write_cmd(&repo, &["add", "README.md"]).unwrap();
        let commit = |cwd: &Path, message: &str| {
            git_write_cmd(
                cwd,
                &[
                    "-c",
                    "user.name=OpenBrowser Test",
                    "-c",
                    "user.email=test@openbrowser.invalid",
                    "commit",
                    "-q",
                    "-m",
                    message,
                ],
            )
            .unwrap();
        };
        commit(&repo, "seed");
        git_write_cmd(
            &repo,
            &["remote", "add", "origin", remote.to_str().unwrap()],
        )
        .unwrap();
        git_write_cmd(&repo, &["push", "-q", "-u", "origin", "main"]).unwrap();

        let mut manager = ProjectManager::open(repo.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo);
        let wt = manager
            .create_worktree(
                Some("default"),
                "status-wt",
                Some("agent/status-wt"),
                Some("HEAD"),
            )
            .unwrap();
        let wt_path = PathBuf::from(&wt.path);
        let initial = worktree_status_view(&wt);
        assert_eq!(initial["available"], true, "{initial}");
        assert_eq!(initial["branch"], "agent/status-wt");
        assert_eq!(initial["detached"], false);
        assert_eq!(initial["dirty"], false);
        assert_eq!(initial["changed_files"], 0);
        assert_eq!(initial["has_upstream"], false);
        assert_eq!(initial["ahead"], 0);
        assert_eq!(initial["behind"], 0);

        git_write_cmd(&wt_path, &["push", "-q", "-u", "origin", "agent/status-wt"]).unwrap();
        fs::write(wt_path.join("README.md"), "ahead\n").unwrap();
        git_write_cmd(&wt_path, &["add", "README.md"]).unwrap();
        commit(&wt_path, "ahead commit");
        let ahead = worktree_status_view(&wt);
        assert_eq!(ahead["has_upstream"], true, "{ahead}");
        assert_eq!(ahead["ahead"], 1);
        assert_eq!(ahead["behind"], 0);
        assert_eq!(ahead["dirty"], false);

        fs::write(wt_path.join("notes.txt"), "dirty\n").unwrap();
        fs::write(repo.join("main.txt"), "main move\n").unwrap();
        git_write_cmd(&repo, &["add", "main.txt"]).unwrap();
        commit(&repo, "main move");
        git_write_cmd(&repo, &["push", "-q", "origin", "main"]).unwrap();
        git_write_cmd(
            &wt_path,
            &[
                "update-ref",
                "refs/remotes/origin/agent/status-wt",
                "refs/heads/main",
            ],
        )
        .unwrap();
        let diverged = worktree_status_view(&wt);
        assert_eq!(diverged["dirty"], true, "{diverged}");
        assert_eq!(diverged["changed_files"], 1);
        assert_eq!(diverged["ahead"], 1);
        assert_eq!(diverged["behind"], 1);

        git_write_cmd(&wt_path, &["checkout", "-q", "--detach"]).unwrap();
        let detached = worktree_status_view(&wt);
        assert_eq!(detached["detached"], true, "{detached}");
        assert_eq!(detached["branch"], "agent/status-wt");

        let mut missing = wt.clone();
        missing.path = root.join("missing-worktree").to_string_lossy().to_string();
        let unavailable = worktree_status_view(&missing);
        assert_eq!(unavailable["available"], false);
        assert_eq!(unavailable["dirty"], Value::Null);
        assert_eq!(unavailable["changed_files"], Value::Null);
        assert_eq!(unavailable["status_error"], "worktree_path_missing");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn worktree_scoped_files_editor_and_unknown_ids_are_enforced() {
        let root = std::env::temp_dir().join(format!("ob-worktree-scope-{}", new_id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        git_write_cmd(&repo, &["init", "-q", "-b", "main"]).unwrap();
        fs::write(repo.join("README.md"), "main\n").unwrap();
        git_write_cmd(&repo, &["add", "README.md"]).unwrap();
        git_write_cmd(
            &repo,
            &[
                "-c",
                "user.name=OpenBrowser Test",
                "-c",
                "user.email=test@openbrowser.invalid",
                "commit",
                "-q",
                "-m",
                "seed",
            ],
        )
        .unwrap();
        let mut manager = ProjectManager::open(repo.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo);
        let wt = manager
            .create_worktree(
                Some("default"),
                "scope-wt",
                Some("agent/scope-wt"),
                Some("HEAD"),
            )
            .unwrap();
        let wt_path = PathBuf::from(&wt.path).real_path().unwrap();
        fs::write(repo.join("README.md"), "main checkout\n").unwrap();
        fs::write(wt_path.join("README.md"), "worktree checkout\n").unwrap();

        let env = manager
            .project_environment(Some("default"), Some(&wt.id), "localhost", "")
            .unwrap();
        assert_eq!(env["worktree_id"], wt.id);
        assert_eq!(env["worktree_slug"], "scope-wt");
        let wt_path_text = wt_path.to_string_lossy().to_string();
        assert_eq!(env["path"], wt_path_text);
        assert_eq!(env["branch"], "agent/scope-wt");

        let listed = manager
            .list_files_entries(Some("default"), Some(&wt.id), "")
            .unwrap();
        assert_eq!(listed["worktree_id"], wt.id);
        assert_eq!(listed["root"], wt_path_text);
        assert!(listed["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["name"] == "README.md"));
        let read = manager
            .read_file(Some("default"), Some(&wt.id), "README.md")
            .unwrap();
        assert_eq!(read["worktree_id"], wt.id);
        assert_eq!(read["content"], "worktree checkout\n");
        let base_sha = read["sha256"].as_str().unwrap().to_string();
        let saved = manager
            .write_file(
                Some("default"),
                Some(&wt.id),
                "README.md",
                "worktree saved\n",
                &base_sha,
                true,
            )
            .unwrap();
        assert_eq!(saved["worktree_id"], wt.id);
        assert_eq!(
            fs::read_to_string(wt_path.join("README.md")).unwrap(),
            "worktree saved\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("README.md")).unwrap(),
            "main checkout\n"
        );
        let unknown_read = manager
            .read_file(Some("default"), Some("missing-worktree"), "README.md")
            .unwrap_err();
        assert!(unknown_read.contains("unknown worktree"), "{unknown_read}");
        let unknown_write = manager
            .write_file(
                Some("default"),
                Some("missing-worktree"),
                "README.md",
                "bad\n",
                "sha",
                true,
            )
            .unwrap_err();
        assert!(
            unknown_write.contains("unknown worktree"),
            "{unknown_write}"
        );
        let unknown_environment = manager
            .project_environment(Some("default"), Some("missing-worktree"), "localhost", "")
            .unwrap_err();
        assert!(
            unknown_environment.contains("unknown worktree"),
            "{unknown_environment}"
        );

        let bin = root.join("bin");
        fs::create_dir_all(&bin).unwrap();
        let editor = bin.join(format!("code{}", std::env::consts::EXE_SUFFIX));
        let marker = root.join("editor-target.txt");
        let marker_s = marker.to_string_lossy().replace('\'', "'\"'\"'");
        fs::write(
            &editor,
            format!("#!/bin/sh\nprintf '%s' \"$1\" > '{}'\n", marker_s),
        )
        .unwrap();
        platform::make_executable(&editor);
        let unknown_editor = manager
            .open_editor(
                Some("default"),
                Some("missing-worktree"),
                "code",
                &bin.to_string_lossy(),
            )
            .unwrap_err();
        assert!(
            unknown_editor.contains("unknown worktree"),
            "{unknown_editor}"
        );
        // The stand-in editor is a shell script.
        #[cfg(unix)]
        {
            let opened = manager
                .open_editor(
                    Some("default"),
                    Some(&wt.id),
                    "code",
                    &bin.to_string_lossy(),
                )
                .unwrap();
            assert_eq!(opened["worktree_id"], wt.id);
            assert_eq!(opened["spawned"], true);
            let mut target = String::new();
            for _ in 0..80 {
                if let Ok(content) = fs::read_to_string(&marker) {
                    if !content.is_empty() {
                        target = content;
                        break;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            assert_eq!(target, wt_path_text);
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn open_editor_waits_out_a_busy_editor_binary() {
        use std::io::BufRead;
        let root = std::env::temp_dir().join(format!("ob-editor-busy-{}", new_id()));
        let repo = root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        git_write_cmd(&repo, &["init", "-q", "-b", "main"]).unwrap();
        fs::write(repo.join("README.md"), "main\n").unwrap();
        git_write_cmd(&repo, &["add", "README.md"]).unwrap();
        git_write_cmd(
            &repo,
            &[
                "-c",
                "user.name=OpenBrowser Test",
                "-c",
                "user.email=test@openbrowser.invalid",
                "commit",
                "-q",
                "-m",
                "seed",
            ],
        )
        .unwrap();
        let mut manager = ProjectManager::open(repo.clone(), &root.join("data")).unwrap();
        add_project(&mut manager, &repo);
        let bin = root.join("bin");
        fs::create_dir_all(&bin).unwrap();
        let editor = bin.join("code");
        let marker = root.join("editor-target.txt");
        let marker_s = marker.to_string_lossy().replace('\'', "'\"'\"'");
        fs::write(
            &editor,
            format!("#!/bin/sh\nprintf '%s' \"$1\" > '{}'\n", marker_s),
        )
        .unwrap();
        platform::make_executable(&editor);
        // Hold the fresh script open for writing: Linux execve answers ETXTBSY
        // until every write handle on the file closes.
        let mut holder = Command::new("sh")
            .args(["-c", "exec 3>>\"$1\"; echo ready; sleep 0.2", "sh"])
            .arg(&editor)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut ready = String::new();
        std::io::BufReader::new(holder.stdout.take().unwrap())
            .read_line(&mut ready)
            .unwrap();
        assert_eq!(ready.trim(), "ready");
        let opened = manager
            .open_editor(Some("default"), None, "code", &bin.to_string_lossy())
            .unwrap();
        assert_eq!(opened["spawned"], true);
        let mut target = String::new();
        for _ in 0..80 {
            if let Ok(content) = fs::read_to_string(&marker) {
                if !content.is_empty() {
                    target = content;
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(target, repo.real_path().unwrap().to_string_lossy());
        holder.wait().unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_new_project_has_a_first_version() {
        let root = std::env::temp_dir().join(format!("ob-first-version-{}", new_id()));
        let base = root.join("base");
        fs::create_dir_all(&base).unwrap();
        let mut manager = ProjectManager::open(base, &root.join("data")).unwrap();
        let new_dir = root.join("fresh-app");
        let created = manager
            .add_source_commit(&json!({
                "source_kind": "new_project",
                "target": new_dir.to_string_lossy(),
                "confirmed": true,
            }))
            .unwrap();
        assert_eq!(created.name, "fresh-app");
        assert_eq!(created.branch, "main");
        let head = git_cmd(&new_dir, &["rev-parse", "HEAD"]).unwrap();
        assert!(
            !head.trim().is_empty(),
            "the new project must have a first version"
        );
        let message = git_cmd(&new_dir, &["log", "-1", "--format=%s"]).unwrap();
        assert_eq!(message.trim(), "First version");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_new_project_works_without_git() {
        let root = std::env::temp_dir().join(format!("ob-no-git-{}", new_id()));
        let base = root.join("base");
        fs::create_dir_all(&base).unwrap();
        let mut manager = ProjectManager::open(base, &root.join("data")).unwrap();
        let new_dir = root.join("no-git-app");
        with_git_unavailable(|| {
            let created = manager
                .add_source_commit(&json!({
                    "source_kind": "new_project",
                    "target": new_dir.to_string_lossy(),
                    "confirmed": true,
                }))
                .unwrap();
            assert_eq!(created.name, "no-git-app");
            assert!(new_dir.is_dir(), "the folder is created without git");
            assert!(
                !new_dir.join(".git").exists(),
                "no git repo is made without git"
            );
            let listed = manager.list_projects();
            assert_eq!(listed.len(), 1);
            assert_eq!(listed[0]["head"], "");
            assert_eq!(listed[0]["dirty"], Value::Null);
        });
        assert!(new_dir.is_dir());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_empty_broker_has_no_project() {
        let root = std::env::temp_dir().join(format!("ob-empty-projects-{}", new_id()));
        let folder = root.join("repo");
        fs::create_dir_all(&folder).unwrap();
        let manager = ProjectManager::open(folder, &root.join("data")).unwrap();
        assert!(
            manager.projects.is_empty(),
            "the startup folder is not a project"
        );
        assert!(manager.list_projects().is_empty());
        assert!(!manager.has_user_project());
        assert!(manager.resolve_project(None).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_chosen_folder_is_not_changed() {
        let root = std::env::temp_dir().join(format!("ob-chosen-folder-{}", new_id()));
        let folder = root.join("notes");
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("hello.txt"), "hello\n").unwrap();
        let names = |dir: &Path| -> Vec<String> {
            let mut found: Vec<String> = fs::read_dir(dir)
                .unwrap()
                .flatten()
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect();
            found.sort();
            found
        };
        let before = names(&folder);
        let mut manager = ProjectManager::open(root.join("base"), &root.join("data")).unwrap();
        let added = manager
            .add_source_commit(&json!({
                "source_kind": "local_folder",
                "target": folder.to_string_lossy(),
                "confirmed": true,
            }))
            .unwrap();
        assert_eq!(added.name, "notes");
        assert_eq!(
            names(&folder),
            before,
            "choosing a folder must not change it"
        );
        assert!(
            !folder.join(".git").exists(),
            "a chosen folder must not be made a repo"
        );
        assert_eq!(
            fs::read_to_string(folder.join("hello.txt")).unwrap(),
            "hello\n"
        );
        let _ = fs::remove_dir_all(&root);
    }
}
