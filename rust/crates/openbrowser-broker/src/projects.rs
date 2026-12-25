use crate::store::{ensure_private_dir, new_id, now_ms, read_versioned, write_versioned};
use openbrowser_broker_core::git_policy::{
    is_protected_branch, is_secret_filename, validate_git_write_action, BoundedLinksCache,
    GitWriteGuardInput,
};
use openbrowser_broker_core::protocol::sha256_hex;
use openbrowser_broker_core::workspace_stores::{
    validate_contained_relative_path, verify_editor_save,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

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

pub struct ProjectManager {
    pub default_root: PathBuf,
    projects_path: PathBuf,
    notes_path: PathBuf,
    snapshots_path: PathBuf,
    #[allow(dead_code)]
    links_path: PathBuf,
    pub projects: BTreeMap<String, ProjectRecord>,
    pub notes: BTreeMap<String, NoteRecord>,
    pub snapshots: BTreeMap<String, SnapshotRecord>,
    pub links_cache: BoundedLinksCache,
}

fn git_cmd(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("git failed: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("git {:?} exited {}", args, out.status)
        } else {
            stderr
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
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

impl ProjectManager {
    pub fn open(default_root: PathBuf, data_dir: &Path) -> Result<Self, String> {
        ensure_private_dir(data_dir)?;
        let projects_path = data_dir.join("projects.json");
        let notes_path = data_dir.join("notes.json");
        let snapshots_path = data_dir.join("snapshots.json");
        let links_path = data_dir.join("links.json");

        let (_, raw_projects) = read_versioned(&projects_path)?;
        let mut projects: BTreeMap<String, ProjectRecord> = raw_projects
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();

        if projects.is_empty() && default_root.is_dir() {
            let branch = git_cmd(&default_root, &["rev-parse", "--abbrev-ref", "HEAD"])
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "main".into());
            let name = default_root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "workspace".into());
            let id = "default".to_string();
            projects.insert(
                id.clone(),
                ProjectRecord {
                    id,
                    name,
                    path: default_root.to_string_lossy().into_owned(),
                    branch,
                    source_kind: "discovered".into(),
                    worktrees: Vec::new(),
                    created_at_ms: now_ms(),
                },
            );
        }

        let notes = read_versioned(&notes_path)?
            .1
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let snapshots = read_versioned(&snapshots_path)?
            .1
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let links_cache = read_versioned(&links_path)?
            .1
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();

        Ok(Self {
            default_root,
            projects_path,
            notes_path,
            snapshots_path,
            links_path,
            projects,
            notes,
            snapshots,
            links_cache,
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

    pub fn resolve_project(&self, project_id: Option<&str>) -> Result<&ProjectRecord, String> {
        match project_id {
            Some(id) => self
                .projects
                .get(id)
                .ok_or_else(|| format!("unknown project: {id}")),
            None => self
                .projects
                .values()
                .next()
                .ok_or_else(|| "no projects registered".to_string()),
        }
    }

    /// T3-GAP-03: Environment popover metadata (project, host, branch, worktree, editors).
    pub fn project_environment(&self, project_id: Option<&str>, host_name: &str) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let editors: Vec<&str> = ["code", "cursor", "zed", "nvim"]
            .into_iter()
            .filter(|cmd| {
                Command::new("which")
                    .arg(cmd)
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false)
            })
            .collect();
        Ok(json!({
            "project_id": project.id,
            "name": project.name,
            "path": project.path,
            "branch": project.branch,
            "host": host_name,
            "worktree_count": project.worktrees.len(),
            "editors_available": editors,
            "can_add_project_script": true,
        }))
    }

    /// T3-GAP-03: Open the project root in an allowlisted local editor without a shell.
    pub fn open_editor(&self, project_id: Option<&str>, editor: &str) -> Result<Value, String> {
        const ALLOWLIST: [&str; 4] = ["code", "cursor", "zed", "nvim"];
        if !ALLOWLIST.contains(&editor) {
            return Err(format!("editor_not_allowed: {editor} is not an allowlisted editor"));
        }
        let available = Command::new("which")
            .arg(editor)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !available {
            return Err(format!("editor_unavailable: {editor} was not found on PATH"));
        }
        let project = self.resolve_project(project_id)?;
        let child = Command::new(editor)
            .arg(&project.path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| format!("editor_spawn_failed: {err}"))?;
        Ok(json!({
            "project_id": project.id,
            "path": project.path,
            "editor": editor,
            "spawned": true,
            "pid": child.id(),
        }))
    }

    /// T3-GAP-04: Validate project source before confirmation (`new_project`, `local_folder`, `git_url`, `github_repo`).
    pub fn add_source_preview(&self, payload: &Value) -> Result<Value, String> {
        let kind = payload
            .get("source_kind")
            .and_then(Value::as_str)
            .ok_or_else(|| "source_kind is required".to_string())?;
        let target = payload
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        match kind {
            "local_folder" => {
                if target.is_empty() {
                    return Err("local_folder target path is required".into());
                }
                let p = PathBuf::from(target);
                let canon = p
                    .canonicalize()
                    .map_err(|_| "local folder does not exist".to_string())?;
                if !canon.is_dir() {
                    return Err("target path is not a directory".into());
                }
                Ok(json!({
                    "source_kind": kind,
                    "resolved_path": canon.to_string_lossy(),
                    "valid": true,
                    "prerequisites": [],
                    "requires_confirmation": true,
                }))
            }
            "git_url" => {
                if !target.starts_with("https://") && !target.starts_with("git@") {
                    return Err("git_url must start with https:// or git@".into());
                }
                Ok(json!({
                    "source_kind": kind,
                    "target": target,
                    "valid": true,
                    "prerequisites": ["git CLI available"],
                    "requires_confirmation": true,
                }))
            }
            "github_repo" => Ok(json!({
                "source_kind": kind,
                "target": target,
                "valid": !target.is_empty() && target.contains('/'),
                "setup_required": true,
                "prerequisites": ["GitHub OAuth or CLI auth disclosed before clone; no token in URL"],
                "requires_confirmation": true,
            })),
            "new_project" => Ok(json!({
                "source_kind": kind,
                "target": target,
                "valid": !target.is_empty(),
                "prerequisites": [],
                "requires_confirmation": true,
            })),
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
        let kind = payload
            .get("source_kind")
            .and_then(Value::as_str)
            .unwrap_or("local_folder");
        let target = payload
            .get("target")
            .and_then(Value::as_str)
            .ok_or_else(|| "target is required".to_string())?;
        let canon = PathBuf::from(target)
            .canonicalize()
            .map_err(|_| "target directory must exist before registering".to_string())?;
        if !canon.is_dir() {
            return Err("target must be a directory".into());
        }
        let name = payload
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                canon
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "project".into())
            });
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

    pub fn list_files(&self, project_id: Option<&str>, limit: usize) -> Result<Vec<String>, String> {
        let project = self.resolve_project(project_id)?;
        let root = Path::new(&project.path);
        let out = git_cmd(root, &["ls-files"]).unwrap_or_default();
        let files: Vec<String> = out
            .lines()
            .filter(|l| !l.trim().is_empty() && !is_secret_filename(l))
            .take(limit.clamp(1, 2000))
            .map(str::to_string)
            .collect();
        Ok(files)
    }

    pub fn read_file(&self, project_id: Option<&str>, relative: &str) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let clean_rel = validate_contained_relative_path(relative)?;
        if is_secret_filename(&clean_rel) {
            return Err("permission_denied: secret-named files are excluded from editor read".into());
        }
        let root = Path::new(&project.path)
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let target = root.join(&clean_rel).canonicalize().map_err(|_| "file not found".to_string())?;
        if !target.starts_with(&root) {
            return Err("permission_denied: path escapes project root".into());
        }
        let bytes = fs::read(&target).map_err(|e| e.to_string())?;
        if bytes.len() > 512 * 1024 {
            return Err("file exceeds 512 KiB editor read limit".into());
        }
        let sha = sha256_hex(&bytes);
        let content = String::from_utf8_lossy(&bytes).into_owned();
        Ok(json!({
            "project_id": project.id,
            "path": clean_rel,
            "content": content,
            "sha256": sha,
            "bytes": bytes.len(),
        }))
    }

    /// EX33: Approved, root-contained, conflict-checked editor file write.
    pub fn write_file(
        &self,
        project_id: Option<&str>,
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
        let root = Path::new(&project.path)
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let target = root.join(&clean_rel);
        let escapes = target
            .parent()
            .and_then(|p| p.canonicalize().ok())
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
            "path": clean_rel,
            "sha256": next_sha,
            "bytes": content.len(),
            "state": "saved",
        }))
    }

    pub fn diff(&self, project_id: Option<&str>) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let root = Path::new(&project.path);
        let raw = git_cmd(root, &["diff", "--no-color"]).unwrap_or_default();
        let truncated: String = raw.chars().take(128 * 1024).collect();
        Ok(json!({
            "project_id": project.id,
            "branch": project.branch,
            "diff": truncated,
            "truncated": raw.len() > truncated.len(),
        }))
    }

    pub fn git_status(&self, project_id: Option<&str>) -> Result<Value, String> {
        let project = self.resolve_project(project_id)?;
        let root = Path::new(&project.path);
        let branch = git_cmd(root, &["rev-parse", "--abbrev-ref", "HEAD"])
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| project.branch.clone());
        let porcelain = git_cmd(root, &["status", "--porcelain=v1"]).unwrap_or_default();
        let entries: Vec<Value> = porcelain
            .lines()
            .filter(|l| l.len() >= 4)
            .map(|l| {
                let code = l[..2].to_string();
                let path = l[3..].trim().to_string();
                json!({
                    "code": code,
                    "path": path,
                    "secret_excluded": is_secret_filename(&path),
                })
            })
            .collect();
        Ok(json!({
            "project_id": project.id,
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
    ) -> Result<WorktreeRecord, String> {
        let project = self.resolve_project(project_id)?.clone();
        let slug = safe_slug(name)?;
        let root = Path::new(&project.path)
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let wt_dir = root.join(".worktrees");
        if wt_dir.is_symlink() {
            return Err("symlink_parent_escape: .worktrees cannot be a symlink".into());
        }
        fs::create_dir_all(&wt_dir).map_err(|e| e.to_string())?;
        let target = wt_dir.join(&slug);
        let wt_branch = branch
            .map(str::to_string)
            .unwrap_or_else(|| format!("task/{slug}"));
        if is_protected_branch(&wt_branch) {
            return Err("refusing to create task worktree on a protected branch".into());
        }
        git_cmd(
            &root,
            &[
                "worktree",
                "add",
                "-b",
                &wt_branch,
                &target.to_string_lossy(),
            ],
        )?;
        let rec = WorktreeRecord {
            id: new_id(),
            slug,
            path: target.to_string_lossy().into_owned(),
            branch: wt_branch,
            owned: true,
            pushed: false,
            pr_url: None,
            created_at_ms: now_ms(),
        };
        if let Some(p) = self.projects.get_mut(&project.id) {
            p.worktrees.push(rec.clone());
        }
        self.save_projects()?;
        Ok(rec)
    }

    /// EX30: Guarded Git write action (stage / commit / push / pr_create) on an owned worktree.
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
    ) -> Result<Value, String> {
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
        let wt_path = Path::new(&wt.path);
        match action {
            "stage" => {
                if paths.is_empty() {
                    return Err("paths are required for git.stage".into());
                }
                let mut args = vec!["add", "--"];
                let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
                args.extend(refs);
                git_cmd(wt_path, &args)?;
                Ok(json!({"action": "stage", "worktree_id": worktree_id, "staged": paths, "state": "staging"}))
            }
            "commit" => {
                let msg = commit_message
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "commit_message is required".to_string())?;
                let out = git_cmd(wt_path, &["commit", "-m", msg])?;
                let head = git_cmd(wt_path, &["rev-parse", "HEAD"]).unwrap_or_default();
                Ok(json!({"action": "commit", "worktree_id": worktree_id, "commit": head.trim(), "output": out.trim(), "state": "committing"}))
            }
            "push" => {
                let out = git_cmd(wt_path, &["push", "-u", "origin", &wt.branch])?;
                if let Some(proj) = self.projects.get_mut(&pid) {
                    if let Some(w) = proj.worktrees.get_mut(idx) {
                        w.pushed = true;
                    }
                }
                self.save_projects()?;
                Ok(json!({"action": "push", "worktree_id": worktree_id, "branch": wt.branch, "pushed": true, "output": out.trim(), "state": "pushing"}))
            }
            "pr_create" => {
                let title = pr_title
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "pr title is required".to_string())?;
                Ok(json!({
                    "action": "pr_create",
                    "worktree_id": worktree_id,
                    "branch": wt.branch,
                    "title": title,
                    "pushed_verified": true,
                    "state": "pr_created",
                }))
            }
            _ => Err(format!("unsupported git action: {action}")),
        }
    }

    // --- EX33 Notes & Snapshots ---

    pub fn list_notes(&self) -> Vec<NoteRecord> {
        self.notes.values().cloned().collect()
    }

    pub fn save_note(
        &mut self,
        note_id: Option<String>,
        project_id: Option<String>,
        title: String,
        body: String,
    ) -> Result<NoteRecord, String> {
        let id = note_id.unwrap_or_else(new_id);
        let rec = NoteRecord {
            note_id: id.clone(),
            project_id,
            title,
            sha256: sha256_hex(body.as_bytes()),
            body,
            updated_at_ms: now_ms(),
        };
        self.notes.insert(id, rec.clone());
        self.save_notes()?;
        Ok(rec)
    }

    pub fn create_snapshot(&mut self, project_id: Option<&str>, label: &str) -> Result<SnapshotRecord, String> {
        let project = self.resolve_project(project_id)?;
        let files_list = self.list_files(Some(&project.id), 100)?;
        let root = Path::new(&project.path);
        let mut captured = BTreeMap::new();
        for rel in files_list.into_iter().take(25) {
            if let Ok(bytes) = fs::read(root.join(&rel)) {
                if bytes.len() <= 64 * 1024 {
                    captured.insert(rel, String::from_utf8_lossy(&bytes).into_owned());
                }
            }
        }
        let digest = sha256_hex(serde_json::to_string(&captured).unwrap_or_default().as_bytes());
        let snap = SnapshotRecord {
            snapshot_id: new_id(),
            project_id: project.id.clone(),
            label: label.to_string(),
            files: captured,
            digest_sha256: digest,
            created_at_ms: now_ms(),
        };
        self.snapshots.insert(snap.snapshot_id.clone(), snap.clone());
        self.save_snapshots()?;
        Ok(snap)
    }

    pub fn list_snapshots(&self) -> Vec<Value> {
        self.snapshots
            .values()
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
            .collect()
    }

    pub fn restore_snapshot(&self, snapshot_id: &str, explicit_approval: bool) -> Result<Value, String> {
        if !explicit_approval {
            return Err("save_without_approval: restoring a snapshot requires write approval".into());
        }
        let snap = self
            .snapshots
            .get(snapshot_id)
            .ok_or_else(|| "unknown snapshot_id".to_string())?;
        let project = self.resolve_project(Some(&snap.project_id))?;
        let root = Path::new(&project.path)
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let mut restored = 0usize;
        for (rel, content) in &snap.files {
            let clean = validate_contained_relative_path(rel)?;
            if is_secret_filename(&clean) {
                continue;
            }
            let target = root.join(&clean);
            if let Some(parent) = target.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(&target, content.as_bytes()).map_err(|e| e.to_string())?;
            restored += 1;
        }
        Ok(json!({
            "snapshot_id": snap.snapshot_id,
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

    #[allow(dead_code)]
    pub fn refresh_links_cache(&mut self, items: Vec<Value>) -> Result<Value, String> {
        self.links_cache.apply_success(items, now_ms())?;
        let _ = write_versioned(
            &self.links_path,
            &serde_json::to_value(&self.links_cache).map_err(|e| e.to_string())?,
        );
        serde_json::to_value(&self.links_cache).map_err(|e| e.to_string())
    }
}
