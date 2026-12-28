//! The four agents of the setup: where each one is, its version, whether it can work, and
//! which step of the setup comes next.

use crate::harnesses::{opencode_providers, HarnessRegistry};
use crate::platform::{self, RecordedTree};
use crate::store::{ensure_private_dir, now_ms, write_atomic_0600};
use openbrowser_broker_core::redaction::Redactor;
use openbrowser_broker_core::shell_env::ShellEnvSnapshot;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;
use tokio::sync::{mpsc, Notify};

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

pub fn command_env(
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

/// One install may take this long.
pub const INSTALL_LIMIT: Duration = Duration::from_secs(600);
/// The most an installer script may weigh.
pub const SCRIPT_LIMIT_BYTES: u64 = 2 * 1024 * 1024;
/// The most the OpenCode Windows zip may weigh.
pub const ZIP_LIMIT_BYTES: u64 = 300 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
const MAX_INSTALLER_LOG_BYTES: usize = 64 * 1024;

/// A test places made-up installers in this folder inside a made-up home. A broker started
/// with the person's own home folder never looks at it.
pub fn test_installers_dir(home: &Path) -> PathBuf {
    home.join(".openbrowser").join("test-installers")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallerKind {
    Script,
    Zip,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallerSource {
    TestFile(PathBuf),
    Address(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallerPlan {
    pub kind: InstallerKind,
    pub source: InstallerSource,
}

/// The installer for an agent: the maker's fixed address, or a test file that only a broker
/// with a made-up home folder accepts.
pub fn installer_plan(agent_id: &str, home: &Path, is_real_home: bool) -> InstallerPlan {
    let kind = if agent_id == "opencode" && cfg!(windows) {
        InstallerKind::Zip
    } else {
        InstallerKind::Script
    };
    if !is_real_home {
        let dir = test_installers_dir(home);
        let file = match kind {
            InstallerKind::Script => {
                let name = if cfg!(windows) {
                    format!("{agent_id}.ps1")
                } else {
                    format!("{agent_id}.sh")
                };
                dir.join(name)
            }
            InstallerKind::Zip => dir.join("opencode.zip"),
        };
        if file.is_file() {
            return InstallerPlan {
                kind,
                source: InstallerSource::TestFile(file),
            };
        }
    }
    InstallerPlan {
        kind,
        source: InstallerSource::Address(install_url(agent_id).to_string()),
    }
}

/// The only hosts an agent's installer may come from, also after a redirect.
pub fn allowed_hosts(agent_id: &str) -> &'static [&'static str] {
    match agent_id {
        "codex" => &["chatgpt.com", "releases.openai.com"],
        "claude-code" => &["claude.ai", "downloads.claude.ai"],
        "cursor" => &["cursor.com"],
        "opencode" => &["opencode.ai"],
        _ => &[],
    }
}

pub fn agent_name(agent_id: &str) -> Option<&'static str> {
    AGENTS
        .iter()
        .find(|agent| agent.id == agent_id)
        .map(|agent| agent.name)
}

pub struct InstallContext {
    pub home: PathBuf,
    pub data_dir: PathBuf,
    pub is_real_home: bool,
    pub env: BTreeMap<String, String>,
    pub redactor: Redactor,
}

pub struct InstallProgress {
    pub state: &'static str,
    pub error: Option<String>,
}

pub type ProgressSink =
    Arc<dyn Fn(InstallProgress) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

fn could_not_download(name: &str) -> String {
    format!("OpenBrowser could not download {name}. Check your internet connection and try again.")
}

fn could_not_install(name: &str) -> String {
    format!("{name} could not be installed. Try again.")
}

/// Downloads and runs an agent's installer. Progress says downloading, installing and done or
/// failed. The installer's own output is redacted and goes to the broker log.
pub async fn install(
    agent_id: &str,
    ctx: InstallContext,
    progress: ProgressSink,
) -> Result<(), String> {
    let Some(name) = agent_name(agent_id) else {
        return Err("unknown agent".into());
    };
    let plan = installer_plan(agent_id, &ctx.home, ctx.is_real_home);
    let dir = ctx
        .data_dir
        .join("installs")
        .join(format!("{agent_id}-{}", uuid::Uuid::new_v4()));
    ensure_private_dir(&dir)?;
    progress(InstallProgress {
        state: "downloading",
        error: None,
    })
    .await;
    let obtained = tokio::time::timeout(INSTALL_LIMIT, acquire(&plan, agent_id, &dir)).await;
    let file = match obtained {
        Ok(Ok(path)) => path,
        _ => {
            let _ = fs::remove_dir_all(&dir);
            let message = could_not_download(name);
            progress(InstallProgress {
                state: "failed",
                error: Some(message.clone()),
            })
            .await;
            return Err(message);
        }
    };
    progress(InstallProgress {
        state: "installing",
        error: None,
    })
    .await;
    let result = match plan.kind {
        InstallerKind::Script => run_script(agent_id, &file, &ctx).await,
        InstallerKind::Zip => run_zip(&file, &ctx).await,
    };
    let _ = fs::remove_file(
        ctx.data_dir
            .join("installs")
            .join(format!("{agent_id}.json")),
    );
    let _ = fs::remove_dir_all(&dir);
    match result {
        Ok(()) => {
            progress(InstallProgress {
                state: "done",
                error: None,
            })
            .await;
            Ok(())
        }
        Err(_) => {
            let message = could_not_install(name);
            progress(InstallProgress {
                state: "failed",
                error: Some(message.clone()),
            })
            .await;
            Err(message)
        }
    }
}

async fn acquire(plan: &InstallerPlan, agent_id: &str, dir: &Path) -> Result<PathBuf, String> {
    match &plan.source {
        InstallerSource::TestFile(path) => {
            let size = fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
            let limit = match plan.kind {
                InstallerKind::Script => SCRIPT_LIMIT_BYTES,
                InstallerKind::Zip => ZIP_LIMIT_BYTES,
            };
            if size > limit {
                return Err("installer is too large".into());
            }
            Ok(path.clone())
        }
        InstallerSource::Address(url) => {
            let name = match plan.kind {
                InstallerKind::Script => {
                    if cfg!(windows) {
                        "installer.ps1"
                    } else {
                        "installer.sh"
                    }
                }
                InstallerKind::Zip => "installer.zip",
            };
            let dest = dir.join(name);
            let limit = match plan.kind {
                InstallerKind::Script => SCRIPT_LIMIT_BYTES,
                InstallerKind::Zip => ZIP_LIMIT_BYTES,
            };
            download(url, allowed_hosts(agent_id), limit, &dest).await?;
            Ok(dest)
        }
    }
}

async fn download(url: &str, hosts: &[&str], limit: u64, dest: &Path) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64)")
        .build()
        .map_err(|error| error.to_string())?;
    let mut current = reqwest::Url::parse(url).map_err(|error| error.to_string())?;
    for _ in 0..=MAX_REDIRECTS {
        if current.scheme() != "https" {
            return Err("installer address is not https".into());
        }
        let host = current.host_str().unwrap_or("").to_ascii_lowercase();
        if !hosts.contains(&host.as_str()) {
            return Err("installer address is not on the maker's host".into());
        }
        let response = client
            .get(current.clone())
            .send()
            .await
            .map_err(|error| error.to_string())?;
        if response.status().is_redirection() {
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or("redirect without a location")?;
            current = current.join(location).map_err(|error| error.to_string())?;
            continue;
        }
        if !response.status().is_success() {
            return Err(format!("the maker's server answered {}", response.status()));
        }
        if let Some(length) = response.content_length() {
            if length > limit {
                return Err("installer is too large".into());
            }
        }
        let mut file = tokio::fs::File::create(dest)
            .await
            .map_err(|error| error.to_string())?;
        let mut written: u64 = 0;
        let mut response = response;
        while let Some(chunk) = response.chunk().await.map_err(|error| error.to_string())? {
            written += chunk.len() as u64;
            if written > limit {
                return Err("installer is too large".into());
            }
            tokio::io::AsyncWriteExt::write_all(&mut file, &chunk)
                .await
                .map_err(|error| error.to_string())?;
        }
        tokio::io::AsyncWriteExt::flush(&mut file)
            .await
            .map_err(|error| error.to_string())?;
        return Ok(());
    }
    Err("too many redirects".into())
}

fn resolve_program(name: &str, env: &BTreeMap<String, String>) -> String {
    let path = env.get("PATH").cloned().unwrap_or_default();
    platform::find_program(name, &platform::path_dirs(&path))
        .map(|found| found.to_string_lossy().into_owned())
        .unwrap_or_else(|| name.to_string())
}

#[cfg(windows)]
fn powershell_program() -> String {
    if let Some(root) = std::env::var_os("SystemRoot") {
        let candidate = PathBuf::from(root)
            .join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe");
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    resolve_program("powershell.exe", &BTreeMap::new())
}

fn installer_command(script: &Path, env: &BTreeMap<String, String>) -> Command {
    #[cfg(windows)]
    {
        let _ = env;
        let mut command = Command::new(powershell_program());
        command.args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ]);
        command.arg(script);
        command
    }
    #[cfg(not(windows))]
    {
        let mut command = Command::new(resolve_program("bash", env));
        command.arg(script);
        command
    }
}

async fn run_script(agent_id: &str, script: &Path, ctx: &InstallContext) -> Result<(), String> {
    let command = installer_command(script, &ctx.env);
    run_recorded(agent_id, command, ctx, &[]).await
}

#[cfg(windows)]
async fn run_zip(zip: &Path, ctx: &InstallContext) -> Result<(), String> {
    let dest = ctx.home.join(".opencode").join("bin");
    fs::create_dir_all(&dest).map_err(|error| error.to_string())?;
    let script = "Expand-Archive -LiteralPath $env:OPENBROWSER_INSTALL_ZIP -DestinationPath $env:OPENBROWSER_INSTALL_DEST -Force";
    let mut command = Command::new(powershell_program());
    command.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        script,
    ]);
    let extra = [
        (
            "OPENBROWSER_INSTALL_ZIP",
            zip.to_string_lossy().into_owned(),
        ),
        (
            "OPENBROWSER_INSTALL_DEST",
            dest.to_string_lossy().into_owned(),
        ),
    ];
    run_recorded("opencode", command, ctx, &extra).await?;
    if dest.join("opencode.exe").is_file() {
        Ok(())
    } else {
        Err("the archive did not contain opencode".into())
    }
}

#[cfg(not(windows))]
async fn run_zip(_zip: &Path, _ctx: &InstallContext) -> Result<(), String> {
    Err("the OpenCode zip is only used on Windows".into())
}

/// Runs an installer under the broker's process tree, records the tree before waiting so a
/// restarted broker can end it, and keeps only a capped, redacted tail of its output for the log.
async fn run_recorded(
    agent_id: &str,
    mut command: Command,
    ctx: &InstallContext,
    extra_env: &[(&str, String)],
) -> Result<(), String> {
    command
        .env_clear()
        .envs(&ctx.env)
        .envs(extra_env.iter().cloned())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut spawned = platform::spawn_tree(command).map_err(|error| error.to_string())?;
    let tree = spawned.tree.clone();
    let installs_dir = ctx.data_dir.join("installs");
    ensure_private_dir(&installs_dir)?;
    let record = installs_dir.join(format!("{agent_id}.json"));
    let recorded = RecordedTree {
        pgid: tree.pgid(),
        started_at_ms: now_ms(),
        leader_started_at_ms: tree.leader_started_at_ms(),
        escaped: tree.escaped(),
    };
    write_atomic_0600(
        &record,
        serde_json::to_string(&recorded).unwrap_or_default(),
    )?;
    let stdout = spawned.stdout.take();
    let stderr = spawned.stderr.take();
    let out_task = tokio::spawn(read_capped(stdout));
    let err_task = tokio::spawn(read_capped(stderr));
    let waited = tokio::time::timeout(INSTALL_LIMIT, spawned.wait()).await;
    if waited.is_err() {
        tree.stop();
    }
    let ok = matches!(waited, Ok(Ok(status)) if status.success());
    let out = tokio::time::timeout(Duration::from_secs(5), out_task)
        .await
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    let err = tokio::time::timeout(Duration::from_secs(5), err_task)
        .await
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    log_installer_output(agent_id, &ctx.redactor, &out, &err);
    if ok {
        Ok(())
    } else {
        Err("the installer did not finish".into())
    }
}

async fn read_capped<R>(stream: Option<R>) -> String
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    use tokio::io::AsyncReadExt;
    let Some(mut stream) = stream else {
        return String::new();
    };
    let mut kept: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => {
                if kept.len() < MAX_INSTALLER_LOG_BYTES {
                    let room = MAX_INSTALLER_LOG_BYTES - kept.len();
                    kept.extend_from_slice(&chunk[..read.min(room)]);
                }
            }
        }
    }
    String::from_utf8_lossy(&kept).into_owned()
}

fn log_installer_output(agent_id: &str, redactor: &Redactor, out: &str, err: &str) {
    for text in [out, err] {
        let cleaned = redactor.redact_text(text);
        if !cleaned.trim().is_empty() {
            eprintln!("agent install {agent_id}: {}", cleaned.trim());
        }
    }
}

/// Ends installers that an earlier broker left running and removes stale temporary folders.
pub fn reconcile_installs(data_dir: &Path) -> Vec<String> {
    let dir = data_dir.join("installs");
    let mut stopped = Vec::new();
    let Ok(entries) = fs::read_dir(&dir) else {
        return stopped;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let _ = fs::remove_dir_all(&path);
            continue;
        }
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(tree) = serde_json::from_str::<RecordedTree>(&text) {
                let _ = platform::stop_recorded(&tree);
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    stopped.push(stem.to_string());
                }
            }
        }
        let _ = fs::remove_file(&path);
    }
    stopped
}

/// The hosts of the sign-in page of each agent. Any other address the sign-in program prints
/// is dropped before it reaches the page.
pub fn sign_in_hosts(agent_id: &str) -> &'static [&'static str] {
    match agent_id {
        "codex" => &["auth.openai.com", "chatgpt.com"],
        "claude-code" => &["claude.ai"],
        "cursor" => &["cursor.com"],
        _ => &[],
    }
}

/// How long a sign-in waits for the person before it ends.
pub fn sign_in_limit() -> Duration {
    std::env::var("OPENBROWSER_BROKER_SIGN_IN_LIMIT_MS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or_else(|| Duration::from_secs(600))
}

/// How often the agent's own status command is asked while it signs in.
pub const SIGN_IN_POLL: Duration = Duration::from_secs(2);

pub struct SignInContext {
    pub exe: String,
    pub env: BTreeMap<String, String>,
    pub cancel: Arc<Notify>,
}

pub struct SignInProgress {
    pub state: &'static str,
    pub url: Option<String>,
    pub error: Option<String>,
}

pub type SignInSink =
    Arc<dyn Fn(SignInProgress) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

fn did_not_finish_signing_in(name: &str) -> String {
    format!("{name} did not finish signing in. Try again.")
}

enum SignInEnd {
    Done,
    Cancelled,
    Timeout,
    Exited(i32),
}

/// Runs the agent's own sign-in command, keeps only an https address on the maker's own hosts,
/// and asks the agent's own status command every two seconds until it says signed in, the
/// person cancels, or the limit passes. The program's output is never kept.
pub async fn sign_in(
    agent_id: &str,
    ctx: SignInContext,
    progress: SignInSink,
) -> Result<(), String> {
    let Some(def) = AGENTS.iter().find(|agent| agent.id == agent_id) else {
        return Err("unknown agent".into());
    };
    let name = def.name;
    if def.sign_in_args.is_empty() {
        return Err(format!("{name} signs in with a key."));
    }
    progress(SignInProgress {
        state: "waiting",
        url: None,
        error: None,
    })
    .await;

    let mut command = Command::new(&ctx.exe);
    command
        .args(def.sign_in_args)
        .env_clear()
        .envs(&ctx.env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut spawned = match platform::spawn_tree(command) {
        Ok(spawned) => spawned,
        Err(_) => {
            let message = did_not_finish_signing_in(name);
            progress(SignInProgress {
                state: "failed",
                url: None,
                error: Some(message.clone()),
            })
            .await;
            return Err(message);
        }
    };
    let tree = spawned.tree.clone();
    let hosts = sign_in_hosts(agent_id);
    let (url_tx, mut url_rx) = mpsc::unbounded_channel::<String>();
    let out_task = spawned
        .stdout
        .take()
        .map(|stream| tokio::spawn(read_sign_in_urls(stream, hosts, url_tx.clone())));
    let err_task = spawned
        .stderr
        .take()
        .map(|stream| tokio::spawn(read_sign_in_urls(stream, hosts, url_tx)));

    let deadline = tokio::time::Instant::now() + sign_in_limit();
    let mut poll = tokio::time::interval(SIGN_IN_POLL);
    poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    poll.tick().await;
    let mut sent_url = false;
    let ended = loop {
        tokio::select! {
            _ = ctx.cancel.notified() => break SignInEnd::Cancelled,
            _ = tokio::time::sleep_until(deadline) => break SignInEnd::Timeout,
            maybe_url = url_rx.recv() => {
                if let Some(url) = maybe_url {
                    if !sent_url {
                        sent_url = true;
                        progress(SignInProgress {
                            state: "waiting",
                            url: Some(url),
                            error: None,
                        }).await;
                    }
                }
            }
            _ = poll.tick() => {
                if status_now(&ctx.exe, def, &ctx.env).await {
                    break SignInEnd::Done;
                }
            }
            status = spawned.wait() => {
                break SignInEnd::Exited(status.ok().and_then(|status| status.code()).unwrap_or(-1));
            }
        }
    };
    if let Some(task) = out_task {
        task.abort();
    }
    if let Some(task) = err_task {
        task.abort();
    }

    match ended {
        SignInEnd::Done => {
            tree.stop();
            let _ = tokio::time::timeout(Duration::from_secs(10), spawned.wait()).await;
            progress(SignInProgress {
                state: "done",
                url: None,
                error: None,
            })
            .await;
            Ok(())
        }
        SignInEnd::Cancelled => {
            tree.stop();
            let _ = tokio::time::timeout(Duration::from_secs(10), spawned.wait()).await;
            progress(SignInProgress {
                state: "cancelled",
                url: None,
                error: None,
            })
            .await;
            Err("cancelled".into())
        }
        SignInEnd::Timeout => {
            tree.stop();
            let _ = tokio::time::timeout(Duration::from_secs(10), spawned.wait()).await;
            let message = did_not_finish_signing_in(name);
            progress(SignInProgress {
                state: "failed",
                url: None,
                error: Some(message.clone()),
            })
            .await;
            Err(message)
        }
        SignInEnd::Exited(code) => {
            let signed = if code == 0 {
                signed_in_after_exit(&ctx.exe, def, &ctx.env).await
            } else {
                status_now(&ctx.exe, def, &ctx.env).await
            };
            if signed {
                progress(SignInProgress {
                    state: "done",
                    url: None,
                    error: None,
                })
                .await;
                Ok(())
            } else {
                let message = did_not_finish_signing_in(name);
                progress(SignInProgress {
                    state: "failed",
                    url: None,
                    error: Some(message.clone()),
                })
                .await;
                Err(message)
            }
        }
    }
}

async fn status_now(exe: &str, def: &AgentDef, env: &BTreeMap<String, String>) -> bool {
    match run_output(exe, def.status_args, env, PROBE_LIMIT).await {
        Some((ok, text)) => status_says_signed_in(def.id, ok, &text),
        None => false,
    }
}

/// Some agents write their sign-in result a moment before the program ends.
async fn signed_in_after_exit(exe: &str, def: &AgentDef, env: &BTreeMap<String, String>) -> bool {
    for attempt in 0..5 {
        if status_now(exe, def, env).await {
            return true;
        }
        if attempt < 4 {
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    }
    false
}

const MAX_SIGN_IN_LINE_BYTES: usize = 8192;

async fn read_sign_in_urls<R>(
    stream: R,
    hosts: &'static [&'static str],
    tx: mpsc::UnboundedSender<String>,
) where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    use tokio::io::AsyncReadExt;
    let mut reader = stream;
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => {
                for &byte in &chunk[..read] {
                    if byte == b'\n' || byte == b'\r' {
                        if let Some(url) =
                            sign_in_url_from_line(&String::from_utf8_lossy(&buffer), hosts)
                        {
                            let _ = tx.send(url);
                        }
                        buffer.clear();
                    } else if buffer.len() < MAX_SIGN_IN_LINE_BYTES {
                        buffer.push(byte);
                    }
                }
            }
        }
    }
    if !buffer.is_empty() {
        if let Some(url) = sign_in_url_from_line(&String::from_utf8_lossy(&buffer), hosts) {
            let _ = tx.send(url);
        }
    }
}

/// The first https address on a line whose host is one of the maker's own hosts.
pub fn sign_in_url_from_line(line: &str, hosts: &[&str]) -> Option<String> {
    for word in line.split_whitespace() {
        let candidate = word.trim_matches(|c: char| "()[]{}<>,;\"'`".contains(c));
        if !candidate.starts_with("https://") {
            continue;
        }
        let Ok(url) = url::Url::parse(candidate) else {
            continue;
        };
        if url.scheme() != "https" {
            continue;
        }
        let Some(host) = url.host_str() else {
            continue;
        };
        let host = host.to_ascii_lowercase();
        if hosts
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(&host))
        {
            return Some(url.to_string());
        }
    }
    None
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
    fn the_test_folder_is_ignored_for_the_real_home() {
        let home = tempfile::TempDir::new().unwrap();
        let dir = test_installers_dir(home.path());
        fs::create_dir_all(&dir).unwrap();
        let name = if cfg!(windows) {
            "codex.ps1"
        } else {
            "codex.sh"
        };
        fs::write(dir.join(name), "echo made-up installer").unwrap();
        let real = installer_plan("codex", home.path(), true);
        assert!(matches!(real.source, InstallerSource::Address(_)));
        let test = installer_plan("codex", home.path(), false);
        assert!(matches!(test.source, InstallerSource::TestFile(_)));
    }

    #[tokio::test]
    async fn an_http_installer_address_is_refused() {
        let dir = tempfile::TempDir::new().unwrap();
        let dest = dir.path().join("installer.sh");
        let error = download(
            "http://127.0.0.1:9/installer.sh",
            allowed_hosts("codex"),
            SCRIPT_LIMIT_BYTES,
            &dest,
        )
        .await
        .unwrap_err();
        assert!(error.contains("not https"), "{error}");
        assert!(!dest.exists());
    }

    #[tokio::test]
    async fn an_installer_address_of_another_maker_is_refused() {
        let dir = tempfile::TempDir::new().unwrap();
        let dest = dir.path().join("installer.sh");
        let error = download(
            "https://example.com/installer.sh",
            allowed_hosts("codex"),
            SCRIPT_LIMIT_BYTES,
            &dest,
        )
        .await
        .unwrap_err();
        assert!(error.contains("maker's host"), "{error}");
        assert!(!dest.exists());
    }

    #[test]
    fn every_agent_has_its_own_hosts_and_installer() {
        for agent in &AGENTS {
            assert!(!install_url(agent.id).is_empty(), "{}", agent.id);
            assert!(!allowed_hosts(agent.id).is_empty(), "{}", agent.id);
        }
    }

    #[test]
    fn a_sign_in_address_is_only_passed_on_from_the_makers_hosts() {
        let hosts = sign_in_hosts("codex");
        assert_eq!(
            sign_in_url_from_line(
                "Open https://auth.openai.com/oauth/authorize?x=1 to finish.",
                hosts
            ),
            Some("https://auth.openai.com/oauth/authorize?x=1".into())
        );
        assert_eq!(
            sign_in_url_from_line("https://evil.example/oauth/authorize", hosts),
            None
        );
        assert_eq!(
            sign_in_url_from_line("http://auth.openai.com/oauth/authorize", hosts),
            None
        );
        assert_eq!(
            sign_in_url_from_line("https://claude.ai/oauth/authorize", hosts),
            None
        );
        assert_eq!(
            sign_in_url_from_line(
                "https://claude.ai/oauth/authorize",
                sign_in_hosts("claude-code")
            ),
            Some("https://claude.ai/oauth/authorize".into())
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
