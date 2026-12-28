//! The four agents of the setup: where each one is, its version, whether it can work, and
//! which step of the setup comes next.

use crate::harnesses::{opencode_providers, HarnessRegistry};
use openbrowser_broker_core::shell_env::ShellEnvSnapshot;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::process::Stdio;
use std::time::Duration;

/// How long one `--version` or status command may take.
pub const PROBE_LIMIT: Duration = Duration::from_secs(8);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountKind {
    ApiKey,
    Bedrock,
    Vertex,
    Azure,
    Litellm,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentState {
    pub id: String,
    pub name: String,
    pub installed: bool,
    pub version: Option<String>,
    pub ready: bool,
    pub method: Option<String>,
    pub accounts: Vec<AccountKind>,
    pub install: String,
    pub sign_in: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    Agents,
    SignIn,
    Project,
}

/// The first unfinished step. A person who already finished a run never sees the setup.
///
/// One installed agent is enough to leave the agent list: the page is free to install only the
/// agents the person picked, and the broker does not know which ones were picked.
pub fn next_step(agents: &[AgentState], has_project: bool, has_finished_run: bool) -> Option<Step> {
    if has_finished_run {
        return None;
    }
    if !agents.iter().any(|agent| agent.installed) {
        return Some(Step::Agents);
    }
    if !agents.iter().any(|agent| agent.ready) {
        return Some(Step::SignIn);
    }
    if !has_project {
        return Some(Step::Project);
    }
    None
}

pub struct AgentDef {
    pub id: &'static str,
    pub name: &'static str,
    pub command: &'static str,
    pub status_args: &'static [&'static str],
    pub sign_in_args: &'static [&'static str],
}

pub const AGENTS: [AgentDef; 4] = [
    AgentDef {
        id: "codex",
        name: "Codex",
        command: "codex",
        status_args: &["login", "status"],
        sign_in_args: &["login"],
    },
    AgentDef {
        id: "claude-code",
        name: "Claude Code",
        command: "claude",
        status_args: &["auth", "status"],
        sign_in_args: &["auth", "login"],
    },
    AgentDef {
        id: "cursor",
        name: "Cursor",
        command: "cursor-agent",
        status_args: &["status"],
        sign_in_args: &["login"],
    },
    AgentDef {
        id: "opencode",
        name: "OpenCode",
        command: "opencode",
        status_args: &["auth", "list"],
        sign_in_args: &[],
    },
];

/// The maker's installer for this computer. A page names an agent, never an address.
pub fn install_url(agent_id: &str) -> &'static str {
    let windows = cfg!(windows);
    match agent_id {
        "codex" if windows => "https://chatgpt.com/codex/install.ps1",
        "codex" => "https://chatgpt.com/codex/install.sh",
        "claude-code" if windows => "https://claude.ai/install.ps1",
        "claude-code" => "https://claude.ai/install.sh",
        "cursor" if windows => "https://cursor.com/install?win32=true",
        "cursor" => "https://cursor.com/install",
        "opencode" if windows => {
            "https://opencode.ai/update/api/latest/cli/opencode/opencode-windows-x64.zip"
        }
        "opencode" => "https://opencode.ai/v2/install",
        _ => "",
    }
}

/// Which accounts each agent accepts. Codex gets Vertex only with the Google Cloud program.
pub fn accounts_for(agent_id: &str, gcloud: bool) -> Vec<AccountKind> {
    match agent_id {
        "cursor" => vec![AccountKind::ApiKey],
        "codex" => {
            let mut kinds = vec![AccountKind::ApiKey, AccountKind::Bedrock];
            if gcloud {
                kinds.push(AccountKind::Vertex);
            }
            kinds.extend([AccountKind::Azure, AccountKind::Litellm]);
            kinds
        }
        _ => vec![
            AccountKind::ApiKey,
            AccountKind::Bedrock,
            AccountKind::Vertex,
            AccountKind::Azure,
            AccountKind::Litellm,
        ],
    }
}

pub struct ProbeInput {
    pub registry: HarnessRegistry,
    pub shell_env: ShellEnvSnapshot,
    pub saved_accounts: BTreeSet<String>,
    pub has_project: bool,
    pub has_finished_run: bool,
    pub git: bool,
}

/// Reads every agent from the computer, outside any lock, and answers `setup.status`.
pub async fn status(input: ProbeInput) -> Value {
    let ProbeInput {
        registry,
        shell_env,
        saved_accounts,
        has_project,
        has_finished_run,
        git,
    } = input;
    let gcloud = registry.find_executable("gcloud", "gcloud").is_some();
    let env = command_env(&shell_env, &registry);
    let agents = futures_util::future::join_all(AGENTS.iter().map(|def| {
        let env = env.clone();
        let registry = registry.clone();
        let saved = saved_accounts.contains(def.id);
        async move { probe_agent(def, &registry, &env, saved, gcloud).await }
    }))
    .await;
    let next = next_step(&agents, has_project, has_finished_run);
    json!({
        "agents": agents,
        "git": git,
        "project": has_project,
        "next": next,
    })
}

async fn probe_agent(
    def: &AgentDef,
    registry: &HarnessRegistry,
    env: &BTreeMap<String, String>,
    saved_account: bool,
    gcloud: bool,
) -> AgentState {
    let accounts = accounts_for(def.id, gcloud);
    let install = install_url(def.id).to_string();
    let sign_in = def.sign_in_args.join(" ");
    let mut state = AgentState {
        id: def.id.to_string(),
        name: def.name.to_string(),
        installed: false,
        version: None,
        ready: false,
        method: None,
        accounts,
        install,
        sign_in,
    };
    let Some(exe) = registry.find_executable(def.id, def.command) else {
        return state;
    };
    state.installed = true;

    let version_fut = run_output(&exe, &["--version"], env, PROBE_LIMIT);
    let status_fut = run_output(&exe, def.status_args, env, PROBE_LIMIT);
    let (version_out, status_out) = tokio::join!(version_fut, status_fut);

    state.version = version_out
        .as_ref()
        .filter(|(ok, _)| *ok)
        .and_then(|(_, text)| first_line(text));

    let signed_in = status_out
        .as_ref()
        .is_some_and(|(ok, text)| status_says_signed_in(def.id, *ok, text));

    let (ready, method) = if signed_in {
        (true, Some("sign_in".to_string()))
    } else if saved_account {
        (true, Some("account".to_string()))
    } else if settings_ready(registry, def.id) {
        (true, Some("settings".to_string()))
    } else {
        (false, None)
    };
    state.ready = ready;
    state.method = method;
    state
}

fn command_env(
    shell_env: &ShellEnvSnapshot,
    registry: &HarnessRegistry,
) -> BTreeMap<String, String> {
    let mut env = shell_env.env.clone();
    env.insert("PATH".into(), shell_env.resolved_path());
    env.insert("HOME".into(), registry.home.to_string_lossy().into_owned());
    if cfg!(windows) {
        env.insert(
            "USERPROFILE".into(),
            registry.home.to_string_lossy().into_owned(),
        );
    }
    env.insert("NO_COLOR".into(), "1".into());
    env
}

async fn run_output(
    exe: &str,
    args: &[&str],
    env: &BTreeMap<String, String>,
    limit: Duration,
) -> Option<(bool, String)> {
    let mut command = tokio::process::Command::new(exe);
    command
        .args(args)
        .env_clear()
        .envs(env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    match tokio::time::timeout(limit, command.output()).await {
        Ok(Ok(output)) => {
            let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            Some((output.status.success(), text))
        }
        _ => None,
    }
}

fn first_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(|line| line.chars().take(120).collect())
}

/// Cursor and OpenCode exit 0 when signed out, so the text decides, not the exit code.
fn status_says_signed_in(agent_id: &str, success: bool, text: &str) -> bool {
    let compact: String = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    match agent_id {
        "codex" => success,
        "claude-code" => compact.contains("\"loggedin\":true"),
        "cursor" => success && !compact.contains("notloggedin"),
        "opencode" => {
            success && !compact.is_empty() && !compact.contains("noauthenticatedintegrations")
        }
        _ => success,
    }
}

/// The agent's own settings already name another provider and the key it needs is present.
fn settings_ready(registry: &HarnessRegistry, agent_id: &str) -> bool {
    match agent_id {
        "codex" => codex_settings_ready(registry),
        "claude-code" => claude_settings_ready(registry),
        "opencode" => opencode_settings_ready(registry),
        _ => false,
    }
}

fn codex_settings_ready(registry: &HarnessRegistry) -> bool {
    let Some(cfg) = registry.read_config_file(".codex/config.toml") else {
        return false;
    };
    let Some(provider) = cfg
        .get("model_provider")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != "openai")
    else {
        return false;
    };
    let from_config = cfg
        .get("model_providers")
        .and_then(|providers| providers.get(provider))
        .and_then(|provider| provider.get("env_key"))
        .and_then(Value::as_str);
    let builtin = match provider {
        "amazon-bedrock-runtime" => Some("AWS_BEARER_TOKEN_BEDROCK"),
        "gcp" => Some("GOOGLE_APPLICATION_CREDENTIALS"),
        _ => None,
    };
    registry.has_env_key(from_config.or(builtin))
}

fn claude_settings_ready(registry: &HarnessRegistry) -> bool {
    let Some(cfg) = registry.read_config_file(".claude/settings.json") else {
        return false;
    };
    let Some(env) = cfg.get("env").and_then(Value::as_object) else {
        return false;
    };
    let set = |name: &str| {
        env.get(name)
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty())
    };
    if set("ANTHROPIC_API_KEY") || set("ANTHROPIC_AUTH_TOKEN") {
        return true;
    }
    if set("CLAUDE_CODE_USE_BEDROCK") && registry.has_env_key(Some("AWS_BEARER_TOKEN_BEDROCK")) {
        return true;
    }
    set("CLAUDE_CODE_USE_VERTEX") && registry.has_env_key(Some("GOOGLE_APPLICATION_CREDENTIALS"))
}

fn opencode_settings_ready(registry: &HarnessRegistry) -> bool {
    let Some(cfg) = registry.opencode_config() else {
        return false;
    };
    opencode_providers(&cfg).iter().any(|(_, provider)| {
        provider
            .get("options")
            .and_then(|options| options.get("apiKey"))
            .and_then(Value::as_str)
            .is_some_and(|key| !key.trim().is_empty())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent(id: &str, installed: bool, ready: bool) -> AgentState {
        AgentState {
            id: id.into(),
            name: id.into(),
            installed,
            version: installed.then(|| "1.0".into()),
            ready,
            method: ready.then(|| "sign_in".into()),
            accounts: vec![AccountKind::ApiKey],
            install: String::new(),
            sign_in: String::new(),
        }
    }

    #[test]
    fn the_next_step_is_the_first_unfinished_one() {
        let missing = agent("codex", false, false);
        let signed_out = agent("codex", true, false);
        let ready = agent("codex", true, true);
        assert_eq!(next_step(&[missing], false, false), Some(Step::Agents));
        assert_eq!(
            next_step(std::slice::from_ref(&signed_out), false, false),
            Some(Step::SignIn)
        );
        assert_eq!(
            next_step(&[ready.clone(), signed_out], false, false),
            Some(Step::Project)
        );
        assert_eq!(next_step(&[ready], true, false), None);
    }

    #[test]
    fn a_person_with_a_finished_run_never_sees_the_setup() {
        assert_eq!(next_step(&[agent("codex", true, false)], false, true), None);
    }

    #[test]
    fn one_installed_agent_is_enough_to_leave_the_agents_step() {
        let installed = agent("codex", true, false);
        let missing = agent("claude-code", false, false);
        assert_eq!(
            next_step(&[installed, missing], false, false),
            Some(Step::SignIn)
        );
    }

    #[test]
    fn account_kinds_use_snake_case_in_json() {
        assert_eq!(
            serde_json::to_value(AccountKind::ApiKey).unwrap(),
            json!("api_key")
        );
        assert_eq!(
            serde_json::to_value(AccountKind::Bedrock).unwrap(),
            json!("bedrock")
        );
        assert_eq!(
            serde_json::to_value(AccountKind::Vertex).unwrap(),
            json!("vertex")
        );
        assert_eq!(
            serde_json::to_value(AccountKind::Azure).unwrap(),
            json!("azure")
        );
        assert_eq!(
            serde_json::to_value(AccountKind::Litellm).unwrap(),
            json!("litellm")
        );
    }

    #[test]
    fn steps_use_snake_case_in_json() {
        assert_eq!(serde_json::to_value(Step::Agents).unwrap(), json!("agents"));
        assert_eq!(
            serde_json::to_value(Step::SignIn).unwrap(),
            json!("sign_in")
        );
        assert_eq!(
            serde_json::to_value(Step::Project).unwrap(),
            json!("project")
        );
    }
}
