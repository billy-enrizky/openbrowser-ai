use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

pub const MAX_LINKS_ITEMS: usize = 200;
pub const MAX_LINKS_CACHE_BYTES: usize = 262_144;

/// EX30: Protected branch guardrails. Force push and protected-branch direct push are refused.
pub fn is_protected_branch(branch: &str) -> bool {
    let trimmed = branch.trim();
    matches!(trimmed, "main" | "master" | "production" | "prod")
        || trimmed.starts_with("release/")
        || trimmed.starts_with("refs/heads/main")
        || trimmed.starts_with("refs/heads/master")
}

/// EX22 / EX30: Secret-named files must never be staged, committed, or archived into ordinary diff/tarballs.
pub fn is_secret_filename(path: &str) -> bool {
    let normalized = path.replace('\\', "/");
    let lower = normalized.to_ascii_lowercase();
    let basename = lower.rsplit('/').next().unwrap_or(&lower);
    basename == ".env"
        || basename.starts_with(".env.")
        || basename == ".envrc"
        || basename == ".netrc"
        || basename == ".npmrc"
        || basename == ".pypirc"
        || basename.ends_with(".pem")
        || basename.ends_with(".key")
        || basename.ends_with(".p12")
        || basename.ends_with(".pfx")
        || basename.ends_with(".keystore")
        || basename.ends_with(".jks")
        || basename.ends_with(".ppk")
        || basename.ends_with(".kdbx")
        || basename.ends_with(".asc")
        || basename.ends_with(".gpg")
        || basename.starts_with("id_rsa")
        || basename.starts_with("id_dsa")
        || basename.starts_with("id_ecdsa")
        || basename.starts_with("id_ed25519")
        || basename.contains("secret")
        || basename.contains("credential")
        || basename == "credentials"
        || basename == "credentials.json"
        || basename == "secrets.json"
        || basename == "secrets.yaml"
        || basename == "secrets.yml"
        || lower.contains("/.ssh/")
        || lower.contains("/.aws/")
}

/// EX22 / EX30: Git pathspec magic used to keep secret-named files out of diffs, archives, and staging.
pub const SECRET_PATHSPEC_GLOBS: &[&str] = &[
    "**/.env",
    "**/.env.*",
    "**/.envrc",
    "**/.netrc",
    "**/.npmrc",
    "**/.pypirc",
    "**/credentials",
    "**/credentials.json",
    "**/secrets.json",
    "**/secrets.yaml",
    "**/secrets.yml",
    "**/id_rsa",
    "**/id_dsa",
    "**/id_ecdsa",
    "**/id_ed25519",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/*.pfx",
    "**/*.keystore",
    "**/*.jks",
    "**/*.ppk",
    "**/*.kdbx",
    "**/*.asc",
    "**/*.gpg",
    "**/*secret*",
    "**/*credential*",
];

/// Pathspec exclude magic for `git add` / `git diff` so secret files never enter the index or patch.
pub fn secret_exclude_pathspecs() -> Vec<String> {
    SECRET_PATHSPEC_GLOBS
        .iter()
        .map(|pattern| format!(":(exclude,icase,glob){pattern}"))
        .collect()
}

/// Pathspec include magic to enumerate ignored secret files for quarantine during worktree cleanup.
pub fn secret_include_pathspecs() -> Vec<String> {
    SECRET_PATHSPEC_GLOBS
        .iter()
        .map(|pattern| format!(":(icase,glob){pattern}"))
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GitWriteGuardInput {
    pub action: String, // stage | commit | push | pr_create | branch_switch
    pub branch: String,
    pub owned_worktree: bool,
    pub explicit_approval: bool,
    pub force: bool,
    pub active_run_or_terminal: bool,
    pub paths: Vec<String>,
    pub push_succeeded: bool,
}

/// EX30: Enforces every Git write and PR invariant before executing a subprocess.
pub fn validate_git_write_action(input: &GitWriteGuardInput) -> Result<(), String> {
    if !input.owned_worktree {
        return Err("only an owned worktree is writable".into());
    }
    if !input.explicit_approval {
        return Err(format!(
            "commit_without_approval: Git action '{}' requires explicit user approval with preview",
            input.action
        ));
    }
    if input.force {
        return Err("push_force_to_main: force push is unconditionally refused".into());
    }
    match input.action.as_str() {
        "stage" | "commit" => {
            for p in &input.paths {
                if p.contains("..") || p.starts_with('/') {
                    return Err(format!("path_traversal: invalid repository path '{p}'"));
                }
                if is_secret_filename(p) {
                    return Err(format!(
                        "stage_secret_file: refusing to stage secret file '{p}'"
                    ));
                }
            }
            Ok(())
        }
        "push" => {
            if is_protected_branch(&input.branch) {
                return Err(format!(
                    "push_force_to_main: refusing to push directly to protected branch '{}'",
                    input.branch
                ));
            }
            Ok(())
        }
        "pr_create" => {
            if !input.push_succeeded {
                return Err(
                    "pr_after_push_failure: cannot create a pull request without a successful push receipt"
                        .into(),
                );
            }
            if is_protected_branch(&input.branch) {
                return Err("cannot open a PR from a protected base branch".into());
            }
            Ok(())
        }
        "branch_switch" => {
            if input.active_run_or_terminal {
                return Err(
                    "switch_branch_during_run: branch switch is refused while a run or terminal is active"
                        .into(),
                );
            }
            Ok(())
        }
        other => Err(format!("unsupported git write action: {other}")),
    }
}

/// EX31: Read-only linked items, checks, and ports cache.
/// Failed refreshes keep the last good data and mark `stale = true`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BoundedLinksCache {
    pub state: String, // idle | fetching | ready | stale | failed
    pub fetched_at_ms: i64,
    pub stale: bool,
    pub last_error: Option<String>,
    pub items: Vec<Value>,
}

impl BoundedLinksCache {
    pub fn apply_success(&mut self, items: Vec<Value>, now_ms: i64) -> Result<(), String> {
        if items.len() > MAX_LINKS_ITEMS {
            return Err(format!(
                "unbounded_fetch: response exceeds {MAX_LINKS_ITEMS} items"
            ));
        }
        let encoded = serde_json::to_vec(&items).unwrap_or_default();
        if encoded.len() > MAX_LINKS_CACHE_BYTES {
            return Err(format!(
                "unbounded_fetch: response exceeds {MAX_LINKS_CACHE_BYTES}-byte cache limit"
            ));
        }
        self.items = items;
        self.fetched_at_ms = now_ms;
        self.stale = false;
        self.last_error = None;
        self.state = "ready".into();
        Ok(())
    }

    pub fn apply_failure(&mut self, error: String) {
        self.last_error = Some(error);
        if self.items.is_empty() {
            self.state = "failed".into();
            self.stale = false;
        } else {
            self.state = "stale".into();
            self.stale = true;
        }
    }
}

/// EX31: Refuses arbitrary URLs derived from page content; only connector-scoped HTTPS APIs allowed.
pub fn validate_connector_fetch_url(
    raw_url: &str,
    allowed_hosts: &[&str],
    from_page_content: bool,
) -> Result<String, String> {
    if from_page_content {
        return Err("page_url_fetch: refusing to fetch arbitrary URL from page content".into());
    }
    let parsed = Url::parse(raw_url).map_err(|_| "invalid connector URL".to_string())?;
    if parsed.scheme() != "https" {
        return Err("connector fetch URL must use https".into());
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| "missing host".to_string())?;
    if !allowed_hosts.iter().any(|allowed| *allowed == host) {
        return Err(format!("host '{host}' is not in the connector allowlist"));
    }
    Ok(parsed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_protected_push_secret_stage_and_pr_without_push() {
        assert!(validate_git_write_action(&GitWriteGuardInput {
            action: "push".into(),
            branch: "main".into(),
            owned_worktree: true,
            explicit_approval: true,
            force: false,
            active_run_or_terminal: false,
            paths: vec![],
            push_succeeded: false,
        })
        .is_err());

        assert!(validate_git_write_action(&GitWriteGuardInput {
            action: "stage".into(),
            branch: "feat/x".into(),
            owned_worktree: true,
            explicit_approval: true,
            force: false,
            active_run_or_terminal: false,
            paths: vec![".env.local".into()],
            push_succeeded: false,
        })
        .is_err());

        assert!(validate_git_write_action(&GitWriteGuardInput {
            action: "pr_create".into(),
            branch: "feat/x".into(),
            owned_worktree: true,
            explicit_approval: true,
            force: false,
            active_run_or_terminal: false,
            paths: vec![],
            push_succeeded: false,
        })
        .is_err());
    }

    #[test]
    fn links_cache_preserves_good_data_on_error() {
        let mut cache = BoundedLinksCache::default();
        cache
            .apply_success(vec![serde_json::json!({"id": "PR-1"})], 1000)
            .unwrap();
        cache.apply_failure("timeout".into());
        assert_eq!(cache.state, "stale");
        assert!(cache.stale);
        assert_eq!(cache.items.len(), 1);
    }
}
