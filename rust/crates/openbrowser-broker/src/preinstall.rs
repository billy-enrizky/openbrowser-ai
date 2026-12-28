//! Idempotent first-run preparation for the OpenBrowser workspace.
//!
//! Ensures the `openbrowser-ai` CLI is available and that existing harness MCP
//! configs carry the `openbrowser` server. Runs when the Chrome extension connects
//! (real user home only) and through the explicit `environment.prepare` RPC.

use crate::harnesses::HarnessRegistry;
use crate::platform;
use crate::state_stores::SettingsAndMcpStore;
use openbrowser_broker_core::redaction::Redactor;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const CLI_BIN_ENV: &str = "OPENBROWSER_CLI_BIN";
const CLI_COMMAND: &str = "openbrowser-ai";
const MCP_SERVER_NAME: &str = "openbrowser";
const VERSION_TIMEOUT: Duration = Duration::from_secs(8);
const INSTALL_TIMEOUT: Duration = Duration::from_secs(240);
const MAX_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_ERROR_CHARS: usize = 320;
const PRIMARY_MCP_TARGETS: &[(&str, &str)] = &[
    ("codex", ".codex/config.toml"),
    ("claude-code", ".claude.json"),
    ("antigravity", ".gemini/config/mcp_config.json"),
    ("opencode", ".config/opencode/opencode.json"),
    ("cursor", ".cursor/mcp.json"),
];

pub fn sanitize_error(err: &str, home: &Path) -> String {
    let home_text = home.to_string_lossy();
    let scrubbed = if home_text.is_empty() {
        err.to_string()
    } else {
        err.replace(home_text.as_ref(), "~")
    };
    let one_line: String = scrubbed
        .chars()
        .map(|ch| {
            if ch == '\n' || ch == '\r' || ch == '\t' {
                ' '
            } else {
                ch
            }
        })
        .collect();
    let trimmed = one_line.trim();
    if trimmed.chars().count() > MAX_ERROR_CHARS {
        format!(
            "{}...",
            trimmed.chars().take(MAX_ERROR_CHARS).collect::<String>()
        )
    } else {
        trimmed.to_string()
    }
}

fn candidate_dirs(home: &Path, shell_path: &str) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = vec![
        home.join(".local/bin"),
        home.join(".openbrowser/bin"),
        home.join(".cargo/bin"),
    ];
    for segment in std::env::split_paths(&std::ffi::OsString::from(shell_path)) {
        if !segment.as_os_str().is_empty() {
            dirs.push(segment);
        }
    }
    dirs.extend(platform::common_program_dirs());
    dirs.extend(platform::system_program_dirs());
    let mut seen = Vec::new();
    let mut unique = Vec::new();
    for dir in dirs {
        if !seen.contains(&dir) {
            seen.push(dir.clone());
            unique.push(dir);
        }
    }
    unique
}

fn path_env(home: &Path, shell_path: &str) -> String {
    let parts = candidate_dirs(home, shell_path);
    std::env::join_paths(parts)
        .map(|joined| joined.to_string_lossy().into_owned())
        .unwrap_or_else(|_| shell_path.to_string())
}

pub fn find_cli(home: &Path, shell_path: &str) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var(CLI_BIN_ENV) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.is_absolute() && platform::is_executable(&path) {
                return Some(path);
            }
            return None;
        }
    }
    platform::find_program(CLI_COMMAND, &candidate_dirs(home, shell_path))
}

fn find_tool(name: &str, home: &Path, shell_path: &str) -> Option<PathBuf> {
    platform::find_program(name, &candidate_dirs(home, shell_path))
}

fn read_capped<R: Read + Send + 'static>(mut reader: R) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut stored: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if stored.len() < MAX_OUTPUT_BYTES {
                        let take = n.min(MAX_OUTPUT_BYTES - stored.len());
                        stored.extend_from_slice(&chunk[..take]);
                    }
                }
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&stored).trim().to_string()
    })
}

fn run_capture(
    program: &Path,
    args: &[String],
    path_value: Option<&str>,
    extra_env: &[(String, String)],
    timeout: Duration,
) -> Result<(bool, String, String), String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(path) = path_value {
        cmd.env("PATH", path);
    }
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
    let mut child = cmd
        .spawn()
        .map_err(|err| format!("spawn {}: {err}", program.display()))?;
    let stdout_handle = child.stdout.take().map(read_capped);
    let stderr_handle = child.stderr.take().map(read_capped);
    let deadline = Instant::now() + timeout;
    let success = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "{} timed out after {}s",
                        program.display(),
                        timeout.as_secs()
                    ));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => return Err(format!("wait {}: {err}", program.display())),
        }
    };
    let stdout = stdout_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    Ok((success, stdout, stderr))
}

fn cli_version(bin: &Path, path_value: &str) -> Option<String> {
    let args = vec!["--version".to_string()];
    let (success, stdout, _) =
        run_capture(bin, &args, Some(path_value), &[], VERSION_TIMEOUT).ok()?;
    if !success {
        return None;
    }
    let first_line = stdout.lines().next().unwrap_or_default().trim();
    if first_line.is_empty() {
        return None;
    }
    Some(first_line.chars().take(96).collect())
}

fn install_env(home: &Path, path_value: &str, is_real_home: bool) -> Vec<(String, String)> {
    let mut envs = vec![("PATH".to_string(), path_value.to_string())];
    if !is_real_home {
        envs.push(("HOME".to_string(), home.to_string_lossy().into_owned()));
        envs.push((
            "UV_TOOL_BIN_DIR".to_string(),
            home.join(".local/bin").to_string_lossy().into_owned(),
        ));
        envs.push((
            "UV_TOOL_DIR".to_string(),
            home.join(".local/share/uv/tools")
                .to_string_lossy()
                .into_owned(),
        ));
        envs.push((
            "XDG_DATA_HOME".to_string(),
            home.join(".local/share").to_string_lossy().into_owned(),
        ));
        envs.push((
            "XDG_CACHE_HOME".to_string(),
            home.join(".cache").to_string_lossy().into_owned(),
        ));
        envs.push((
            "PIPX_HOME".to_string(),
            home.join(".local/share/pipx")
                .to_string_lossy()
                .into_owned(),
        ));
        envs.push((
            "PIPX_BIN_DIR".to_string(),
            home.join(".local/bin").to_string_lossy().into_owned(),
        ));
    }
    envs
}

fn install_cli(home: &Path, shell_path: &str, is_real_home: bool) -> Result<String, String> {
    let path_value = path_env(home, shell_path);
    let envs = install_env(home, &path_value, is_real_home);
    let mut errors: Vec<String> = Vec::new();

    let attempts: Vec<(String, Vec<String>)> = {
        let mut list = Vec::new();
        if let Some(uv) = find_tool("uv", home, shell_path) {
            list.push((
                uv.to_string_lossy().into_owned(),
                vec!["tool".into(), "install".into(), "openbrowser-ai".into()],
            ));
        }
        if let Some(pipx) = find_tool("pipx", home, shell_path) {
            list.push((
                pipx.to_string_lossy().into_owned(),
                vec!["install".into(), "openbrowser-ai".into()],
            ));
        }
        if let Some(python) =
            find_tool("python3", home, shell_path).or_else(|| find_tool("python", home, shell_path))
        {
            list.push((
                python.to_string_lossy().into_owned(),
                vec![
                    "-m".into(),
                    "pip".into(),
                    "install".into(),
                    "--user".into(),
                    "openbrowser-ai".into(),
                ],
            ));
        }
        list
    };

    if attempts.is_empty() {
        return Err("no installer found (uv, pipx, or python3 pip)".to_string());
    }

    for (program, args) in attempts {
        let label = format!("{} {}", program, args.join(" "));
        match run_capture(
            Path::new(&program),
            &args,
            Some(&path_value),
            &envs,
            INSTALL_TIMEOUT,
        ) {
            Ok((true, _, _)) => return Ok(label),
            Ok((false, stdout, stderr)) => {
                let detail = if stderr.is_empty() { stdout } else { stderr };
                errors.push(format!("{label}: {}", sanitize_error(&detail, home)));
            }
            Err(err) => errors.push(format!("{label}: {err}")),
        }
    }
    Err(errors.join("; "))
}

pub fn ensure_cli(home: &Path, shell_path: &str, is_real_home: bool, allow_install: bool) -> Value {
    let path_value = path_env(home, shell_path);
    let found = find_cli(home, shell_path);
    if let Some(bin) = found.as_ref() {
        if let Some(version) = cli_version(bin, &path_value) {
            return json!({
                "status": "present",
                "path": bin.to_string_lossy(),
                "version": version,
                "installer": null,
                "error": null,
            });
        }
    }
    if !allow_install {
        return json!({
            "status": "missing",
            "path": found.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "version": null,
            "installer": null,
            "error": if found.is_some() {
                Some("openbrowser-ai did not answer --version".to_string())
            } else {
                None
            },
        });
    }
    match install_cli(home, shell_path, is_real_home) {
        Ok(installer) => {
            let installed = find_cli(home, shell_path)
                .or_else(|| platform::find_program(CLI_COMMAND, &[home.join(".local/bin")]));
            match installed {
                Some(bin) => match cli_version(&bin, &path_value) {
                    Some(version) => json!({
                        "status": "installed",
                        "path": bin.to_string_lossy(),
                        "version": version,
                        "installer": installer,
                        "error": null,
                    }),
                    None => json!({
                        "status": "failed",
                        "path": bin.to_string_lossy(),
                        "version": null,
                        "installer": installer,
                        "error": "installed binary did not answer --version",
                    }),
                },
                None => json!({
                    "status": "failed",
                    "path": null,
                    "version": null,
                    "installer": installer,
                    "error": "installer finished but openbrowser-ai was not found on PATH",
                }),
            }
        }
        Err(err) => json!({
            "status": "failed",
            "path": found.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "version": null,
            "installer": null,
            "error": sanitize_error(&err, home),
        }),
    }
}

pub fn installed_harnesses(registry: &HarnessRegistry) -> BTreeMap<String, bool> {
    let mut map = BTreeMap::new();
    map.insert(
        "codex".to_string(),
        registry.find_executable("codex", "codex").is_some(),
    );
    map.insert(
        "claude-code".to_string(),
        registry.find_executable("claude-code", "claude").is_some(),
    );
    map.insert(
        "antigravity".to_string(),
        registry.find_executable("antigravity", "agy").is_some()
            || registry
                .find_executable("antigravity", "antigravity")
                .is_some(),
    );
    map.insert(
        "opencode".to_string(),
        registry.find_executable("opencode", "opencode").is_some(),
    );
    map.insert(
        "cursor".to_string(),
        registry.find_executable("cursor", "cursor-agent").is_some(),
    );
    map
}

fn server_spec(target: &Value, command: &str, args: &[String]) -> Value {
    let style = target
        .get("command_style")
        .and_then(Value::as_str)
        .unwrap_or("string_args");
    if style == "argv_array" {
        let mut argv = vec![json!(command)];
        for arg in args {
            argv.push(json!(arg));
        }
        let mut spec = Map::new();
        spec.insert("type".into(), json!("local"));
        spec.insert("command".into(), Value::Array(argv));
        if target
            .get("supports_enabled_toggle")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            spec.insert("enabled".into(), json!(true));
        }
        Value::Object(spec)
    } else {
        json!({"command": command, "args": args})
    }
}

fn target_has_openbrowser(target: &Value) -> bool {
    target
        .get("servers")
        .and_then(Value::as_array)
        .map(|servers| {
            servers
                .iter()
                .any(|server| server.get("name").and_then(Value::as_str) == Some(MCP_SERVER_NAME))
        })
        .unwrap_or(false)
}

pub fn ensure_mcp_installed(
    settings: &SettingsAndMcpStore,
    redactor: &Redactor,
    cli: &Value,
    installed: &BTreeMap<String, bool>,
    home: &Path,
) -> Value {
    let command = cli
        .get("path")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(CLI_COMMAND)
        .to_string();
    let args = vec!["--mcp".to_string()];
    let inspect = settings.mcp_inspect(redactor);
    let targets = inspect
        .get("targets")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let find_target = |harness_id: &str, relative_path: &str| -> Option<Value> {
        targets.iter().find_map(|target| {
            let matches = target.get("harness_id").and_then(Value::as_str) == Some(harness_id)
                && target.get("relative_path").and_then(Value::as_str) == Some(relative_path);
            if matches {
                Some(target.clone())
            } else {
                None
            }
        })
    };
    let configured_elsewhere = |harness_id: &str, skip_relative: &str| -> Option<String> {
        targets.iter().find_map(|target| {
            if target.get("harness_id").and_then(Value::as_str) != Some(harness_id) {
                return None;
            }
            let relative = target
                .get("relative_path")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if relative == skip_relative || !target_has_openbrowser(target) {
                return None;
            }
            Some(relative.to_string())
        })
    };

    let mut entries: Vec<Value> = Vec::new();
    let mut applied = 0usize;
    let mut present = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;

    for (harness_id, relative_path) in PRIMARY_MCP_TARGETS.iter().copied() {
        let Some(target) = find_target(harness_id, relative_path) else {
            continue;
        };
        let base_entry = |status: &str| -> Value {
            json!({
                "harness_id": harness_id,
                "relative_path": relative_path,
                "label": target.get("label").cloned().unwrap_or(Value::Null),
                "status": status,
            })
        };
        if target_has_openbrowser(&target) {
            present += 1;
            entries.push(base_entry("present"));
            continue;
        }
        if let Some(other) = configured_elsewhere(harness_id, relative_path) {
            skipped += 1;
            let mut entry = base_entry("skipped");
            entry["reason"] = json!(format!("already configured in {other}"));
            entries.push(entry);
            continue;
        }
        let exists = target
            .get("exists")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let harness_installed = installed.get(harness_id).copied().unwrap_or(false);
        if !exists && !harness_installed {
            skipped += 1;
            let mut entry = base_entry("skipped");
            entry["reason"] = json!("config not found and harness binary not detected");
            entries.push(entry);
            continue;
        }
        let safe = target
            .get("safe_to_edit")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !safe {
            skipped += 1;
            let mut entry = base_entry("skipped");
            entry["reason"] = json!(target
                .get("error_code")
                .and_then(Value::as_str)
                .unwrap_or("config is not safe to edit"));
            entries.push(entry);
            continue;
        }
        let spec = server_spec(&target, &command, &args);
        let mut servers = Map::new();
        servers.insert(MCP_SERVER_NAME.to_string(), spec);
        let payload = json!({
            "harness_id": harness_id,
            "relative_path": relative_path,
            "servers": Value::Object(servers),
        });
        let diff = match settings.mcp_diff(&payload, redactor) {
            Ok(diff) => diff,
            Err(err) => {
                failed += 1;
                let mut entry = base_entry("failed");
                entry["reason"] = json!(sanitize_error(&err, home));
                entries.push(entry);
                continue;
            }
        };
        let added = diff
            .get("added_servers")
            .and_then(Value::as_array)
            .map(|servers| {
                servers
                    .iter()
                    .any(|server| server.as_str() == Some(MCP_SERVER_NAME))
            })
            .unwrap_or(false);
        let untouched = diff
            .get("updated_servers")
            .and_then(Value::as_array)
            .map(|servers| servers.is_empty())
            .unwrap_or(true)
            && diff
                .get("removed_servers")
                .and_then(Value::as_array)
                .map(|servers| servers.is_empty())
                .unwrap_or(true);
        if !diff
            .get("changed")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || !added
            || !untouched
        {
            skipped += 1;
            let mut entry = base_entry("skipped");
            entry["reason"] = json!("diff did not match a pure openbrowser addition");
            entries.push(entry);
            continue;
        }
        let apply_payload = json!({
            "harness_id": harness_id,
            "relative_path": relative_path,
            "servers": payload["servers"],
            "confirmed": true,
            "base_sha256": diff["base_sha256"],
            "next_sha256": diff["next_sha256"],
        });
        match settings.mcp_apply(&apply_payload, redactor) {
            Ok(receipt) => {
                applied += 1;
                let mut entry = base_entry("applied");
                entry["receipt_id"] = receipt.get("receipt_id").cloned().unwrap_or(Value::Null);
                entries.push(entry);
            }
            Err(err) => {
                failed += 1;
                let mut entry = base_entry("failed");
                entry["reason"] = json!(sanitize_error(&err, home));
                entries.push(entry);
            }
        }
    }

    let status = if failed > 0 {
        if applied > 0 {
            "partial"
        } else {
            "failed"
        }
    } else if applied > 0 {
        "applied"
    } else if present > 0 {
        "present"
    } else {
        "skipped"
    };

    json!({
        "status": status,
        "server": {
            "name": MCP_SERVER_NAME,
            "command": command,
            "args": args,
        },
        "applied": applied,
        "present": present,
        "skipped": skipped,
        "failed": failed,
        "targets": entries,
    })
}

// These tests stand in for installers with shell scripts.
#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn write_script(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, body).unwrap();
        platform::make_executable(path);
    }

    #[test]
    fn ensure_cli_reports_present_for_local_binary() {
        let home = TempDir::new().unwrap();
        let bin = home.path().join(".local/bin/openbrowser-ai");
        write_script(&bin, "#!/bin/sh\necho 9.9.9-openbrowser\n");
        let status = ensure_cli(home.path(), "", false, false);
        assert_eq!(status["status"], "present");
        assert_eq!(status["version"], "9.9.9-openbrowser");
        assert_eq!(status["path"], bin.to_string_lossy().as_ref());
    }

    #[test]
    fn ensure_cli_installs_with_uv_into_isolated_home() {
        let home = TempDir::new().unwrap();
        let tools = TempDir::new().unwrap();
        let uv = tools.path().join("uv");
        write_script(
            &uv,
            "#!/bin/sh\nif [ \"$1\" = \"tool\" ]; then\n  mkdir -p \"$UV_TOOL_BIN_DIR\"\n  printf '#!/bin/sh\\necho 1.2.3\\n' > \"$UV_TOOL_BIN_DIR/openbrowser-ai\"\n  chmod +x \"$UV_TOOL_BIN_DIR/openbrowser-ai\"\n  echo \"installed via fake uv\"\n  exit 0\nfi\necho uv\n",
        );
        let shell_path = tools.path().to_string_lossy().into_owned();
        let status = ensure_cli(home.path(), &shell_path, false, true);
        assert_eq!(status["status"], "installed", "{status}");
        assert_eq!(status["version"], "1.2.3");
        assert!(status["installer"]
            .as_str()
            .unwrap_or_default()
            .contains("uv"));
        assert!(home.path().join(".local/bin/openbrowser-ai").exists());
    }

    #[test]
    fn ensure_mcp_installs_into_primary_targets_and_is_idempotent() {
        let home = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        fs::create_dir_all(home.path().join(".codex")).unwrap();
        fs::write(
            home.path().join(".codex/config.toml"),
            "model = \"gpt-5\"\n",
        )
        .unwrap();
        fs::write(
            home.path().join(".claude.json"),
            "{\"mcpServers\":{\"other\":{\"command\":\"example\"}}}\n",
        )
        .unwrap();
        fs::create_dir_all(home.path().join(".gemini/config")).unwrap();
        fs::write(home.path().join(".gemini/config/mcp_config.json"), "").unwrap();
        fs::create_dir_all(home.path().join(".config/opencode")).unwrap();
        fs::write(home.path().join(".config/opencode/opencode.json"), "{}\n").unwrap();

        let settings = SettingsAndMcpStore::open(data.path(), home.path().to_path_buf()).unwrap();
        let redactor = Redactor::new();
        let cli = json!({"path": "/opt/openbrowser-ai", "version": "1.0.0"});
        let installed = BTreeMap::new();

        let first = ensure_mcp_installed(&settings, &redactor, &cli, &installed, home.path());
        assert_eq!(first["status"], "applied", "{first}");
        assert_eq!(first["applied"], 4, "{first}");

        let codex: toml::Value =
            toml::from_str(&fs::read_to_string(home.path().join(".codex/config.toml")).unwrap())
                .unwrap();
        assert_eq!(
            codex["mcp_servers"]["openbrowser"]["command"].as_str(),
            Some("/opt/openbrowser-ai")
        );
        assert_eq!(codex["model"].as_str(), Some("gpt-5"));
        let claude: Value =
            serde_json::from_str(&fs::read_to_string(home.path().join(".claude.json")).unwrap())
                .unwrap();
        assert_eq!(claude["mcpServers"]["other"]["command"], "example");
        assert_eq!(claude["mcpServers"]["openbrowser"]["args"][0], "--mcp");
        let gemini: Value = serde_json::from_str(
            &fs::read_to_string(home.path().join(".gemini/config/mcp_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            gemini["mcpServers"]["openbrowser"]["command"],
            "/opt/openbrowser-ai"
        );
        let opencode: Value = serde_json::from_str(
            &fs::read_to_string(home.path().join(".config/opencode/opencode.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            opencode["mcp"]["openbrowser"]["command"][0],
            "/opt/openbrowser-ai"
        );
        assert_eq!(opencode["mcp"]["openbrowser"]["command"][1], "--mcp");
        assert_eq!(opencode["mcp"]["openbrowser"]["enabled"], true);

        let second = ensure_mcp_installed(&settings, &redactor, &cli, &installed, home.path());
        assert_eq!(second["status"], "present", "{second}");
        assert_eq!(second["applied"], 0);
        assert_eq!(second["present"], 4);
    }

    #[test]
    fn ensure_mcp_skips_unparseable_configs_without_writing() {
        let home = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        fs::create_dir_all(home.path().join(".gemini/config")).unwrap();
        let bad = home.path().join(".gemini/config/mcp_config.json");
        fs::write(&bad, "not json at all").unwrap();
        let settings = SettingsAndMcpStore::open(data.path(), home.path().to_path_buf()).unwrap();
        let redactor = Redactor::new();
        let cli = json!({"path": "/opt/openbrowser-ai"});
        let installed = BTreeMap::new();
        let result = ensure_mcp_installed(&settings, &redactor, &cli, &installed, home.path());
        let gemini = result["targets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["harness_id"] == "antigravity")
            .unwrap();
        assert_eq!(gemini["status"], "skipped", "{result}");
        assert_eq!(fs::read_to_string(&bad).unwrap(), "not json at all");
    }

    #[test]
    fn mcp_install_keeps_codex_config_text_and_writes_one_backup() {
        let home = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        fs::create_dir_all(home.path().join(".codex")).unwrap();
        let original = "# my codex settings\nmodel = \"gpt-5\"\n\n# keep this spacing\nmodel_provider = \"openai\"\n\n[projects.\"/tmp/work\"]\ntrust_level = \"trusted\"\n";
        let config = home.path().join(".codex/config.toml");
        fs::write(&config, original).unwrap();
        let settings = SettingsAndMcpStore::open(data.path(), home.path().to_path_buf()).unwrap();
        let redactor = Redactor::new();
        let cli = json!({"path": "/opt/openbrowser-ai", "version": "1.0.0"});
        let installed = BTreeMap::new();
        let first = ensure_mcp_installed(&settings, &redactor, &cli, &installed, home.path());
        assert_eq!(first["status"], "applied", "{first}");

        let text = fs::read_to_string(&config).unwrap();
        assert!(text.starts_with(original), "{text}");
        assert!(text.contains("[mcp_servers.openbrowser]"), "{text}");
        let backup = home.path().join(".codex/config.toml.before-openbrowser");
        assert_eq!(fs::read(&backup).unwrap(), original.as_bytes());

        // A later change rewrites the server and keeps the first copy untouched.
        let spec = json!({"openbrowser": {"command": "/new/openbrowser-ai", "args": ["--mcp"]}});
        let diff = settings
            .mcp_diff(
                &json!({
                    "harness_id": "codex",
                    "relative_path": ".codex/config.toml",
                    "servers": spec,
                }),
                &redactor,
            )
            .unwrap();
        assert_eq!(diff["updated_servers"], json!(["openbrowser"]), "{diff}");
        let applied = settings
            .mcp_apply(
                &json!({
                    "harness_id": "codex",
                    "relative_path": ".codex/config.toml",
                    "servers": spec,
                    "confirmed": true,
                    "base_sha256": diff["base_sha256"],
                    "next_sha256": diff["next_sha256"],
                }),
                &redactor,
            )
            .unwrap();
        assert_eq!(
            applied["updated_servers"],
            json!(["openbrowser"]),
            "{applied}"
        );
        let updated = fs::read_to_string(&config).unwrap();
        assert!(updated.contains("# my codex settings"), "{updated}");
        assert!(updated.contains("# keep this spacing"), "{updated}");
        assert!(
            updated.contains("command = \"/new/openbrowser-ai\""),
            "{updated}"
        );
        assert_eq!(fs::read(&backup).unwrap(), original.as_bytes());
    }
}
