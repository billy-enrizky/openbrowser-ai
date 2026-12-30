//! Installs the OpenBrowser local program: the broker, the native messaging host and the
//! native messaging manifest that lets the extension start them.

mod extension_ids;
mod install;

use clap::Parser;
use install::{default_install_dir, install, Binaries};
use openbrowser_broker_core::protocol::valid_extension_id;
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};

pub const EMBEDDED_BROKER: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/openbrowser-broker.bin"));
pub const EMBEDDED_NATIVE_HOST: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/openbrowser-native-host.bin"));

#[derive(Parser, Debug)]
#[command(
    name = "openbrowser-installer",
    about = "Install the OpenBrowser local program for the browser extension"
)]
struct Args {
    /// Folder to install into. Defaults to ~/.openbrowser/bin, or the OpenBrowser folder under local app data on Windows.
    #[arg(long)]
    dir: Option<PathBuf>,

    /// Chrome extension id to allow. May be repeated. Found in the browser profiles when left out.
    #[arg(long = "extension-id")]
    extension_id: Vec<String>,

    /// Read openbrowser-broker and openbrowser-native-host from this folder instead of the embedded copies.
    #[arg(long)]
    from_dir: Option<PathBuf>,

    /// Home folder to inspect and install into. Defaults to the user's home folder.
    #[arg(long)]
    home: Option<PathBuf>,

    /// Print the version and exit.
    #[arg(long)]
    version: bool,
}

fn main() {
    let args = Args::parse();
    if args.version {
        println!("openbrowser-installer {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let home = args
        .home
        .clone()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    let platform = std::env::consts::OS;
    let binaries = match load_binaries(args.from_dir.as_deref()) {
        Ok(binaries) => binaries,
        Err(error) => fail(&error, 1),
    };
    let mut ids: Vec<String> = Vec::new();
    for id in &args.extension_id {
        push_valid(&mut ids, id);
    }
    if let Ok(env_id) = std::env::var("OPENBROWSER_EXTENSION_ID") {
        for part in env_id.split(',') {
            push_valid(&mut ids, part.trim());
        }
    }
    let discovery = extension_ids::discover_extension_ids_report(&home, platform);
    for id in discovery.ids {
        push_valid(&mut ids, &id);
    }
    if ids.is_empty() {
        eprintln!("Open the OpenBrowser extension in your browser, then run this again.");
        if !discovery.blocked_browser_dirs.is_empty() {
            eprintln!("This Terminal cannot read the browser profile folder. Pass the extension id directly:");
            eprintln!(
                "  curl -fsSL https://openbrowser.me/install.sh | bash -s -- --extension-id <id>"
            );
            eprintln!("Copy the install line from the OpenBrowser setup page, or find the id on the card at chrome://extensions.");
        }
        std::process::exit(2);
    }
    let dir = args
        .dir
        .clone()
        .unwrap_or_else(|| default_install_dir(&home, platform));
    match install(&dir, &binaries, &ids, &home, platform) {
        Ok(report) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&report.to_json())
                    .unwrap_or_else(|_| json!({"ok": true}).to_string())
            );
        }
        Err(error) => fail(&error, 1),
    }
}

fn push_valid(ids: &mut Vec<String>, id: &str) {
    if valid_extension_id(id) && !ids.iter().any(|existing| existing == id) {
        ids.push(id.to_string());
    }
}

fn load_binaries(from_dir: Option<&Path>) -> Result<Binaries, String> {
    if let Some(dir) = from_dir {
        let broker = fs::read(dir.join(install::exe_name(install::BROKER_BINARY)))
            .map_err(|e| format!("failed to read the broker from {}: {e}", dir.display()))?;
        let native_host = fs::read(dir.join(install::exe_name(install::NATIVE_HOST_BINARY)))
            .map_err(|e| format!("failed to read the native host from {}: {e}", dir.display()))?;
        return Ok(Binaries {
            broker,
            native_host,
        });
    }
    if EMBEDDED_BROKER.is_empty() || EMBEDDED_NATIVE_HOST.is_empty() {
        return Err(
            "this build has no embedded OpenBrowser runtime; build with OPENBROWSER_EMBED_BROKER and OPENBROWSER_EMBED_NATIVE_HOST or pass --from-dir"
                .to_string(),
        );
    }
    Ok(Binaries {
        broker: EMBEDDED_BROKER.to_vec(),
        native_host: EMBEDDED_NATIVE_HOST.to_vec(),
    })
}

fn fail(message: &str, code: i32) -> ! {
    eprintln!("{message}");
    std::process::exit(code);
}
