mod accounts;
mod agent_tools;
mod automations;
mod harnesses;
mod history;
mod imports;
mod platform;
mod preinstall;
mod projects;
mod python_data;
mod remote_transport;
mod schedule;
mod secrets;
mod server;
mod setup;
mod skills;
mod state_stores;
mod store;
mod terminal;
mod thread_commands;
mod tls;
mod zone;

use clap::Parser;
use openbrowser_broker_core::protocol::{is_loopback_host, valid_extension_id};
use serde_json::json;
use server::{run_server, write_pairing_renewal, BrokerConfig, BrokerState};
use std::fs;
use std::path::{Path, PathBuf};
use store::{token_urlsafe, write_atomic_0600};
use tls::{load_server_material, pin_from_cert_file};

#[derive(Parser, Debug)]
#[command(
    name = "openbrowser-broker",
    about = "Authenticated Rust local control plane broker for the OpenBrowser Chrome extension"
)]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8765)]
    port: u16,

    #[arg(long)]
    data_dir: Option<PathBuf>,

    #[arg(long)]
    extension_id: Option<String>,

    #[arg(long)]
    pairing_secret_file: Option<PathBuf>,

    #[arg(long)]
    harness_home: Option<PathBuf>,

    #[arg(long)]
    no_local_harness_discovery: bool,

    #[arg(long)]
    no_auto_import: bool,

    #[arg(long)]
    skill_source_root: Option<PathBuf>,

    #[arg(long)]
    skill_target_root: Vec<PathBuf>,

    #[arg(long)]
    ready_file: Option<PathBuf>,

    #[arg(long)]
    tls_cert: Option<PathBuf>,

    #[arg(long)]
    tls_key: Option<PathBuf>,

    #[arg(long)]
    print_tls_pin: bool,

    #[arg(long)]
    print_pairing_code: bool,

    #[arg(long)]
    renew_pairing_code: bool,

    #[arg(long, default_value_t = 900)]
    pairing_ttl_seconds: i64,
}

fn load_or_create_secret(path: &Path) -> Result<String, String> {
    if path.exists() {
        let content = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let trimmed = content.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    let val = token_urlsafe(18);
    write_atomic_0600(path, format!("{val}\n"))?;
    Ok(val)
}

/// The start option wins over the variable. Without both, the saved choice of the user counts.
fn auto_import_choice(turned_off: bool, variable: Option<&str>) -> Option<bool> {
    if turned_off {
        return Some(false);
    }
    let value = variable?.trim().to_ascii_lowercase();
    Some(!matches!(value.as_str(), "0" | "false" | "no" | "off"))
}

/// The start option wins over a variable. A check that uses a made-up home folder sets the
/// variable so the broker looks only inside that folder, never at the computer's own agents.
fn no_local_discovery(flag: bool, variable: Option<&str>) -> bool {
    if flag {
        return true;
    }
    variable.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

#[tokio::main]
async fn main() {
    // An agent starts `openbrowser-broker agent-tools` as its MCP server for the tab tools.
    if std::env::args().nth(1).as_deref() == Some("agent-tools") {
        std::process::exit(agent_tools::serve_stdio().await);
    }
    let args = Args::parse();
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let data_dir = args
        .data_dir
        .unwrap_or_else(|| home.join(".openbrowser").join("broker"));

    if args.print_tls_pin {
        let Some(cert_path) = args.tls_cert.as_deref() else {
            eprintln!("--print-tls-pin requires --tls-cert");
            std::process::exit(2);
        };
        match pin_from_cert_file(cert_path) {
            Ok(pin) => {
                println!("{}", json!({"tls_pin_sha256": pin}));
                return;
            }
            Err(err) => {
                eprintln!("{err}");
                std::process::exit(1);
            }
        }
    }

    let tls_scheme = match (args.tls_cert.as_ref(), args.tls_key.as_ref()) {
        (Some(_), Some(_)) => "wss",
        (None, None) => "ws",
        _ => {
            eprintln!("--tls-cert and --tls-key must be provided together");
            std::process::exit(2);
        }
    };

    if args.renew_pairing_code {
        match write_pairing_renewal(&data_dir, args.pairing_ttl_seconds) {
            Ok(grant) => {
                println!(
                    "{}",
                    json!({
                        "url": format!("{tls_scheme}://{}:{}", args.host, args.port),
                        "data_dir": data_dir.to_string_lossy(),
                        "request_id": grant["request_id"],
                        "pairing_code": grant["pairing_code"],
                        "expires_at_ms": grant["expires_at_ms"],
                    })
                );
                return;
            }
            Err(err) => {
                eprintln!("{err}");
                std::process::exit(1);
            }
        }
    }

    let tls = match (args.tls_cert.as_deref(), args.tls_key.as_deref()) {
        (Some(cert_path), Some(key_path)) => Some(
            load_server_material(cert_path, key_path).unwrap_or_else(|err| {
                eprintln!("broker TLS startup failed: {err}");
                std::process::exit(1);
            }),
        ),
        (None, None) => None,
        _ => unreachable!("TLS flag pairing was validated above"),
    };
    if !is_loopback_host(&args.host) && tls.is_none() {
        eprintln!(
            "--host requires a loopback address unless --tls-cert and --tls-key are provided"
        );
        std::process::exit(2);
    }
    let ext_id = match args.extension_id {
        Some(id) if valid_extension_id(&id) => id,
        _ => {
            eprintln!("--extension-id must be 32 characters in the range a-p");
            std::process::exit(2);
        }
    };

    let secret_path = args
        .pairing_secret_file
        .unwrap_or_else(|| data_dir.join("pairing-secret"));
    let secret = load_or_create_secret(&secret_path).unwrap_or_else(|e| {
        eprintln!("failed to load pairing secret: {e}");
        std::process::exit(1);
    });

    let harness_home = args.harness_home.unwrap_or_else(|| home.clone());
    let skill_source_root = args.skill_source_root.unwrap_or_else(|| {
        let mut roots = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            roots.push(cwd);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                roots.push(dir.to_path_buf());
            }
        }
        for start in roots {
            for anc in start.ancestors() {
                let candidate = anc.join("plugin").join("skills");
                if candidate.is_dir() {
                    return candidate;
                }
            }
        }
        let staged = harness_home.join(".openbrowser").join("skills-source");
        if staged.is_dir() {
            return staged;
        }
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join("plugin")
            .join("skills")
    });
    let skill_target_roots = if args.skill_target_root.is_empty() {
        [".codex", ".agents", ".claude"]
            .map(|agent| harness_home.join(agent).join("skills"))
            .to_vec()
    } else {
        args.skill_target_root
    };

    let config = BrokerConfig {
        data_dir,
        host: args.host.clone(),
        port: args.port,
        extension_id: ext_id,
        pairing_secret: secret,
        harness_home,
        discover_local_harnesses: !no_local_discovery(
            args.no_local_harness_discovery,
            std::env::var("OPENBROWSER_BROKER_NO_LOCAL_HARNESS_DISCOVERY")
                .ok()
                .as_deref(),
        ),
        skill_source_root,
        skill_target_roots,
        pairing_ttl_seconds: args.pairing_ttl_seconds,
        auto_import: auto_import_choice(
            args.no_auto_import,
            std::env::var("OPENBROWSER_BROKER_AUTO_IMPORT")
                .ok()
                .as_deref(),
        ),
        tls,
    };

    let (state, terminals) = BrokerState::open(config).unwrap_or_else(|e| {
        eprintln!("broker startup failed: {e}");
        std::process::exit(1);
    });

    if args.print_pairing_code {
        let mut s = state.lock().await;
        s.refresh_pairing_renewal();
        println!(
            "{}",
            json!({
                "url": format!("{tls_scheme}://{}:{}", args.host, args.port),
                "pairing_code": s.pairing_secret,
                "host_id": s.host_id,
                "expires_at_ms": s.pairing_expires_at_ms,
                "generation": s.pairing_generation,
                "engine": "openbrowser-broker-rust",
            })
        );
    }

    if let Err(err) = run_server(state, terminals, args.ready_file).await {
        eprintln!("broker error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{auto_import_choice, no_local_discovery};

    #[test]
    fn start_option_wins_over_the_variable() {
        assert_eq!(auto_import_choice(false, None), None);
        assert_eq!(auto_import_choice(false, Some("0")), Some(false));
        assert_eq!(auto_import_choice(false, Some(" Off ")), Some(false));
        assert_eq!(auto_import_choice(false, Some("1")), Some(true));
        assert_eq!(auto_import_choice(true, Some("1")), Some(false));
    }

    #[test]
    fn the_discovery_variable_is_off_unless_it_names_a_true_value() {
        assert!(!no_local_discovery(false, None));
        assert!(!no_local_discovery(false, Some("0")));
        assert!(!no_local_discovery(false, Some("no")));
        assert!(no_local_discovery(false, Some("1")));
        assert!(no_local_discovery(false, Some(" True ")));
        assert!(no_local_discovery(true, None));
        assert!(no_local_discovery(true, Some("0")));
    }
}
