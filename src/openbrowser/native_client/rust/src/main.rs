#![cfg_attr(not(unix), allow(dead_code))]

use openbrowser_native_client::actions::{binary_sha256, marker_path, LaunchSpec};
use serde_json::{json, Value};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const DEFAULT_CONNECT_TIMEOUT: f64 = 1.0;
const DEFAULT_READ_TIMEOUT: f64 = 140.0;
const IDENTITY_TIMEOUT: f64 = 5.0;
const MIN_TIMEOUT: f64 = 0.05;
const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
const BACKEND_NAME: &str = "openbrowser-ai-py";
const BOOTSTRAP_CONNECT_BUDGET: Duration = Duration::from_secs(1);
const BOOTSTRAP_POLL_INTERVAL: Duration = Duration::from_millis(20);
const UNSUPPORTED_BOOTSTRAP_ENV: &[&str] = &[
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONEXECUTABLE",
    "PYTHONSAFEPATH",
    "PYTHONUSERBASE",
];

#[derive(Debug)]
struct Failure {
    code: String,
    output: String,
    detail: String,
    hint: String,
}

impl Failure {
    fn invalid(detail: impl Into<String>) -> Self {
        Self {
            code: "daemon_invalid_response".to_string(),
            output: String::new(),
            detail: detail.into(),
            hint: String::new(),
        }
    }

    fn timeout(read_timeout: f64) -> Self {
        Self {
            code: "daemon_timeout".to_string(),
            output: String::new(),
            detail: format!(
                "Daemon did not respond within {}s",
                format_timeout(read_timeout)
            ),
            hint:
                "The code may still be running. Run `openbrowser-ai daemon status` before retrying."
                    .to_string(),
        }
    }

    fn connection_lost(detail: impl Into<String>) -> Self {
        Self {
            code: "daemon_connection_lost".to_string(),
            output: String::new(),
            detail: detail.into(),
            hint: "The code may have partially run. Verify the page before retrying.".to_string(),
        }
    }

    fn eof() -> Self {
        Self::connection_lost("Daemon closed the connection without responding")
    }

    fn too_large() -> Self {
        Self {
            code: "daemon_response_too_large".to_string(),
            output: String::new(),
            detail: "Daemon response exceeds the client bound".to_string(),
            hint: String::new(),
        }
    }
}

fn version_output(arguments: &[OsString], version: Option<&str>) -> Option<String> {
    if arguments.len() != 2 || arguments[1] != "--version" {
        return None;
    }
    version.filter(|value| !value.is_empty()).map(str::to_owned)
}

fn version_fast_path_output(
    arguments: &[OsString],
    version: Option<&str>,
    pythonpath: Option<&OsStr>,
) -> Option<String> {
    if pythonpath.is_some() {
        return None;
    }
    version_output(arguments, version)
}

fn main() {
    let arguments: Vec<OsString> = env::args_os().collect();
    if let Some(version) = version_fast_path_output(
        &arguments,
        option_env!("OPENBROWSER_BUILD_VERSION"),
        env::var_os("PYTHONPATH").as_deref(),
    ) {
        println!("{version}");
        return;
    }
    if arguments.len() == 2 && arguments[1] == "__scrape-worker" {
        std::process::exit(openbrowser_native_client::scrape_worker::run());
    }
    if arguments.len() == 2 && arguments[1] == "__native-serve" {
        run_native_service();
        return;
    }
    if arguments.len() == 3 && arguments[1] == "__recognize-program" {
        run_recognize_program(&arguments[2]);
        return;
    }
    if arguments.len() == 3 && arguments[1] == "__run-lightweight" {
        run_lightweight_command(&arguments[2]);
        return;
    }
    if arguments.len() == 2 && arguments[1] == "__mcp-catalog" {
        println!(
            "{}",
            serde_json::json!({
                "hash": openbrowser_native_client::mcp_server::catalog_hash(),
                "tools": openbrowser_native_client::mcp_server::catalog(),
            })
        );
        return;
    }
    if arguments.len() == 2 && arguments[1] == "--mcp" {
        run_mcp_mode(&arguments);
        return;
    }
    if arguments.len() >= 3 && arguments[1] == "__interactive-probe" {
        let (task, base, extra) = if arguments.len() == 3 {
            (
                "wizard".to_string(),
                arguments[2].to_string_lossy().to_string(),
                None,
            )
        } else {
            (
                arguments[2].to_string_lossy().to_string(),
                arguments[3].to_string_lossy().to_string(),
                arguments
                    .get(4)
                    .map(|value| value.to_string_lossy().to_string()),
            )
        };
        let outcome = match task.as_str() {
            "wizard" => openbrowser_native_client::interactive::run_wizard(&base),
            "modal" => openbrowser_native_client::interactive::run_modal(&base),
            "download" => openbrowser_native_client::interactive::run_download(
                &base,
                extra.as_deref().unwrap_or("."),
            ),
            "tabs" => openbrowser_native_client::interactive::run_tabs(&base),
            "auth" => openbrowser_native_client::interactive::run_auth(
                &base,
                extra.as_deref().unwrap_or("."),
            ),
            "auth-read" => openbrowser_native_client::interactive::run_auth_read(
                &base,
                extra.as_deref().unwrap_or("."),
            ),
            other => Err(format!("unknown interactive probe task: {other}")),
        };
        match outcome {
            Ok(value) => println!("{value}"),
            Err(error) => {
                eprintln!("interactive probe failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if arguments.len() == 3 && arguments[1] == "__spec-check" {
        run_spec_check(&arguments[2]);
        return;
    }
    if arguments.len() == 4 && arguments[1] == "__run-program" && arguments[2] == "--program" {
        run_program_command(&arguments[3]);
        return;
    }
    if arguments.len() == 6
        && arguments[1] == "__run-program"
        && arguments[2] == "--spec"
        && arguments[4] == "--program"
    {
        run_program_command_full(&arguments[3], &arguments[5]);
        return;
    }
    match classify(&arguments) {
        Mode::Delegate => delegate_or_exit(&arguments),
        Mode::Warm => {
            run_warm_mode(&arguments);
        }
        Mode::Fast(code) => {
            if try_lightweight(&code) {
                return;
            }
            match try_native(&code, false) {
                Dispatch::NotAttempted => {}
                Dispatch::Handled | Dispatch::Failed => return,
            }
            match run_fast_request(&encode_request(&code, false), &arguments, true) {
                Ok(output) => {
                    if !output.is_empty() {
                        println!("{output}");
                    }
                }
                Err(failure) => print_failure(&failure),
            }
        }
        Mode::FastResetThenExecute(code) => {
            if try_lightweight(&code) {
                return;
            }
            match try_native(&code, true) {
                Dispatch::NotAttempted => {}
                Dispatch::Handled | Dispatch::Failed => return,
            }
            match run_fast_request(&encode_request(&code, true), &arguments, true) {
                Ok(output) => {
                    if !output.is_empty() {
                        println!("{output}");
                    }
                }
                Err(failure) => print_failure(&failure),
            }
        }
        Mode::FastReset => {
            match run_fast_request(&encode_reset_request(false), &arguments, false) {
                Ok(output) => {
                    if output.is_empty() {
                        println!("Session reset");
                    } else {
                        println!("{output}");
                    }
                }
                Err(failure) => print_failure(&failure),
            }
        }
        Mode::FastResetPrewarm => {
            match run_fast_request(&encode_reset_request(true), &arguments, false) {
                Ok(output) => {
                    if output.is_empty() {
                        println!("Session reset");
                    } else {
                        println!("{output}");
                    }
                }
                Err(failure) => print_failure(&failure),
            }
        }
        Mode::FastStop => match run_fast_request(&encode_stop_request(), &arguments, false) {
            Ok(output) => {
                if output.is_empty() {
                    println!("Daemon stopped");
                } else {
                    println!("{output}");
                }
            }
            Err(failure) => print_failure(&failure),
        },
        Mode::FastForceStop => match run_fast_force_stop(&arguments) {
            Ok(output) => println!("{output}"),
            Err(failure) => print_failure(&failure),
        },
    }
}

fn run_program_command(program: &OsStr) {
    // Convenience form: OPENBROWSER_NATIVE_SPEC supplies the spec.
    let spec = match env::var_os("OPENBROWSER_NATIVE_SPEC") {
        Some(value) => PathBuf::from(value),
        None => {
            eprintln!("__run-program requires OPENBROWSER_NATIVE_SPEC or --spec");
            std::process::exit(2);
        }
    };
    run_program_command_full(spec.as_os_str(), program);
}

fn run_program_command_full(spec_path: &OsStr, program_path: &OsStr) {
    let spec = match openbrowser_native_client::actions::LaunchSpec::load(Path::new(spec_path)) {
        Ok(spec) => spec,
        Err(error) => {
            eprintln!("spec: {error}");
            std::process::exit(2);
        }
    };
    let source = match fs::read_to_string(Path::new(program_path)) {
        Ok(source) => source,
        Err(error) => {
            eprintln!("program: {error}");
            std::process::exit(2);
        }
    };
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("runtime: {error}");
            std::process::exit(2);
        }
    };
    let recognized = match openbrowser_native_client::ir::recognize_program(&source) {
        Ok(program) => program,
        Err(reason) => {
            eprintln!("recognize: {reason}");
            std::process::exit(2);
        }
    };
    match runtime.block_on(async {
        let mut browser = openbrowser_native_client::actions::Browser::launch(&spec).await?;
        let outcome = openbrowser_native_client::program::run_program(
            &mut browser,
            &source,
            recognized.reachable.clone(),
        )
        .await;
        browser.close().await;
        outcome
    }) {
        Ok(outcome) => {
            for line in outcome.output {
                println!("{line}");
            }
        }
        Err(error) => {
            eprintln!("run-program: {error}");
            std::process::exit(1);
        }
    }
}

fn run_spec_check(path: &OsStr) {
    match openbrowser_native_client::actions::LaunchSpec::load(Path::new(path)) {
        Ok(spec) => {
            println!(
                "{}",
                serde_json::json!({"ok": true, "spec_sha256": spec.spec_sha256})
            );
        }
        Err(reason) => {
            println!("{}", serde_json::json!({"ok": false, "reason": reason}));
            std::process::exit(1);
        }
    }
}

/// Opt-in lightweight interpreter tier for recognized interaction programs.
///
/// Returns true when the program was eligible and handled here. Once the
/// lightweight engine accepts a program it either completes or exits with a
/// lightweight failure; it never replays the program on Chrome, because a
/// replay after side effects is not the same task.
fn try_lightweight(code: &str) -> bool {
    if !env_truthy("OPENBROWSER_LIGHTWEIGHT_INTERACTIVE") {
        return false;
    }
    let program = match openbrowser_native_client::ir::recognize_program(code) {
        Ok(program) => program,
        Err(_) => return false,
    };
    let Some(result) = openbrowser_native_client::lightweight_runtime::run_planned(code, &program)
    else {
        return false;
    };
    let outcome = match result {
        Ok(outcome) => outcome,
        Err(error) => {
            eprintln!("lightweight runtime failed: {error}");
            std::process::exit(1);
        }
    };
    let template_sha256 = openbrowser_native_client::ir::program_template_sha256(&program.ir);
    let spec_sha256 = env::var_os("OPENBROWSER_NATIVE_SPEC")
        .and_then(|path| LaunchSpec::load(&PathBuf::from(path)).ok())
        .map(|spec| spec.spec_sha256);
    let mut lines = outcome.output;
    if program.structured_output {
        if let Some(last) = lines.iter().rposition(|line| {
            serde_json::from_str::<Value>(line.trim())
                .map(|value| value.is_object())
                .unwrap_or(false)
        }) {
            if let Ok(value) = serde_json::from_str::<Value>(lines[last].trim()) {
                let enriched = openbrowser_native_client::lightweight_runtime::attach_receipt(
                    value,
                    &program.sha256,
                    &template_sha256,
                    spec_sha256.as_deref(),
                    None,
                );
                lines[last] =
                    serde_json::to_string(&enriched).unwrap_or_else(|_| lines[last].clone());
            }
        }
    }
    if !lines.is_empty() {
        println!("{}", lines.join("\n"));
    }
    true
}

fn run_lightweight_command(path: &OsStr) {
    let code = match fs::read_to_string(Path::new(path)) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("read program: {error}");
            std::process::exit(2);
        }
    };
    let program = match openbrowser_native_client::ir::recognize_program(&code) {
        Ok(program) => program,
        Err(reason) => {
            eprintln!("recognize program: {reason}");
            std::process::exit(2);
        }
    };
    match openbrowser_native_client::lightweight_runtime::run_planned(&code, &program) {
        Some(Ok(outcome)) => {
            for line in outcome.output {
                println!("{line}");
            }
        }
        Some(Err(error)) => {
            eprintln!("lightweight run failed: {error}");
            std::process::exit(1);
        }
        None => {
            eprintln!("program is not eligible for the lightweight runtime");
            std::process::exit(3);
        }
    }
}

fn run_recognize_program(path: &OsStr) {
    let code = match fs::read_to_string(Path::new(path)) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("read program: {error}");
            std::process::exit(2);
        }
    };
    match openbrowser_native_client::ir::recognize_program(&code) {
        Ok(program) => {
            let template_sha256 =
                openbrowser_native_client::ir::program_template_sha256(&program.ir);
            let value = serde_json::json!({
                "schema": "openbrowser-native-recognition-v1",
                "ok": true,
                "native": true,
                "reason": Value::Null,
                "recognizer_version": openbrowser_native_client::ir::RECOGNIZER_VERSION,
                "program_sha256": program.sha256,
                "program_template_sha256": template_sha256,
                "binary_sha256": binary_sha256(),
                "reachable": program.reachable,
                "structured_output": program.structured_output,
                "ir": program.ir,
            });
            println!("{value}");
        }
        Err(reason) => {
            let value = serde_json::json!({
                "schema": "openbrowser-native-recognition-v1",
                "ok": false,
                "native": false,
                "reason": reason,
                "recognizer_version": openbrowser_native_client::ir::RECOGNIZER_VERSION,
                "program_sha256": Value::Null,
                "program_template_sha256": Value::Null,
                "structured_output": false,
                "binary_sha256": binary_sha256(),
            });
            println!("{value}");
        }
    }
}

fn run_warm_mode(arguments: &[OsString]) {
    let Some(spec_path) = env::var_os("OPENBROWSER_NATIVE_SPEC").map(PathBuf::from) else {
        delegate_or_exit(arguments);
    };
    let spec = match LaunchSpec::load(&spec_path) {
        Ok(spec) => spec,
        Err(error) => {
            if let Ok(socket) = socket_path() {
                if native_owner_alive(&marker_path(&socket), None) {
                    native_failure(
                        "native_identity_mismatch",
                        &format!("native warm activation is invalid while a native service is live: {error}"),
                        "Run `openbrowser-ai daemon force-stop` and retry.",
                    );
                }
            }
            delegate_or_exit(arguments);
        }
    };
    if env_truthy("OPENBROWSER_NATIVE_DISABLE") {
        if let Ok(socket) = socket_path() {
            if native_owner_alive(&marker_path(&socket), None) {
                native_failure(
                    "native_deactivated",
                    "OPENBROWSER_NATIVE_DISABLE is set while a native service is live",
                    "Run `openbrowser-ai daemon force-stop` and retry.",
                );
            }
        }
        delegate_or_exit(arguments);
    }
    if spec.surface.as_deref() == Some("mcp") {
        delegate_or_exit(arguments);
    }
    let socket = match socket_path() {
        Ok(socket) => socket,
        Err(()) => delegate_or_exit(arguments),
    };
    let marker = marker_path(&socket);
    if !native_identity(&socket, &marker, &spec) {
        if native_owner_alive(&marker, None) {
            native_failure(
                "native_identity_mismatch",
                "a live native service does not match this binary, nonce, or launch spec",
                "Run `openbrowser-ai daemon force-stop` and retry.",
            );
        }
        if connect(&socket, 0.2).is_ok() {
            delegate_or_exit(arguments);
        }
        if let Err(error) = spawn_native_service(&spec_path, &spec.config_dir) {
            native_failure(
                "native_service_failed",
                &error,
                "Check the launch spec and socket path length.",
            );
        }
        if let Err(error) = wait_for_service(&socket, &marker, &spec) {
            native_failure(
                "native_service_failed",
                &error,
                "Check the launch spec and socket path length.",
            );
        }
    }
    let started = Instant::now();
    let request = "{\"id\":1,\"action\":\"warm\"}\n";
    match send_request_direct(&socket, request.as_bytes()) {
        Ok(output) => {
            let value: Value = serde_json::from_str(&output).unwrap_or(Value::Null);
            let url = value
                .get("url")
                .and_then(|item| item.as_str())
                .unwrap_or("about:blank");
            println!(
                "{}",
                serde_json::json!({
                    "ok": true,
                    "elapsed_ms": (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
                    "url": url,
                })
            );
        }
        Err(failure) => print_failure(&failure),
    }
}

fn run_mcp_mode(arguments: &[OsString]) {
    match mcp_native_requested() {
        Ok(true) => {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    eprintln!("mcp runtime: {error}");
                    std::process::exit(2);
                }
            };
            match runtime.block_on(openbrowser_native_client::mcp_server::run()) {
                Ok(()) => std::process::exit(0),
                Err(error) => {
                    eprintln!("native mcp: {error}");
                    std::process::exit(1);
                }
            }
        }
        Ok(false) => delegate_or_exit(arguments),
        Err(error) => {
            if let Ok(socket) = socket_path() {
                if native_owner_alive(&marker_path(&socket), None) {
                    native_failure(
                        "native_identity_mismatch",
                        &format!("native MCP activation is invalid while a native service is live: {error}"),
                        "Run `openbrowser-ai daemon force-stop` and retry.",
                    );
                }
            }
            delegate_or_exit(arguments)
        }
    }
}

fn mcp_native_requested() -> Result<bool, String> {
    if env_truthy("OPENBROWSER_NATIVE_DISABLE") {
        return Ok(false);
    }
    let Some(path) = env::var_os("OPENBROWSER_NATIVE_SPEC") else {
        return Ok(false);
    };
    let spec = LaunchSpec::load(Path::new(&path))?;
    if spec.surface.as_deref() != Some("mcp") {
        return Ok(false);
    }
    let transport = env::var("OPENBROWSER_MCP_TRANSPORT").unwrap_or_default();
    if !transport.is_empty() && transport != "lean" {
        return Ok(false);
    }
    if env_truthy("OPENBROWSER_COMPACT_DESCRIPTION") {
        return Ok(false);
    }
    Ok(true)
}

fn run_native_service() {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("native service runtime: {error}");
            std::process::exit(1);
        }
    };
    if let Err(error) = runtime.block_on(openbrowser_native_client::service::run()) {
        eprintln!("native service: {error}");
        std::process::exit(1);
    }
}

enum Mode {
    Warm,
    Fast(String),
    FastResetThenExecute(String),
    FastReset,
    FastResetPrewarm,
    FastStop,
    FastForceStop,
    Delegate,
}

fn is_execute_code_help(code: &str) -> bool {
    matches!(code, "--help" | "-h")
}

fn classify(arguments: &[OsString]) -> Mode {
    if arguments.len() == 2 && arguments[1] == "warm" {
        return Mode::Warm;
    }
    if arguments.len() == 4
        && arguments[1] == "daemon"
        && arguments[2] == "reset"
        && arguments[3] == "--prewarm"
    {
        return Mode::FastResetPrewarm;
    }
    if arguments.len() == 4 && arguments[1] == "-c" && arguments[3] == "--reset-before" {
        let code = match arguments[2].to_str() {
            Some(code) if code != "-" && code != "--mcp" && !is_execute_code_help(code) => code,
            _ => return Mode::Delegate,
        };
        return Mode::FastResetThenExecute(code.to_string());
    }
    if arguments.len() != 3 {
        return Mode::Delegate;
    }
    if arguments[1] == "daemon" && arguments[2] == "reset" {
        return Mode::FastReset;
    }
    if arguments[1] == "daemon" && arguments[2] == "stop" {
        return Mode::FastStop;
    }
    if arguments[1] == "daemon" && arguments[2] == "force-stop" {
        return Mode::FastForceStop;
    }
    if arguments[1] != "-c" {
        return Mode::Delegate;
    }
    let code = match arguments[2].to_str() {
        Some(code) if code != "-" && code != "--mcp" && !is_execute_code_help(code) => code,
        _ => return Mode::Delegate,
    };
    Mode::Fast(code.to_string())
}

#[cfg(unix)]
fn env_truthy(name: &str) -> bool {
    match env::var(name) {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Dispatch {
    NotAttempted,
    Handled,
    #[allow(dead_code)]
    Failed,
}

fn native_failure(code: &str, detail: &str, hint: &str) -> ! {
    print_failure(&Failure {
        code: code.to_string(),
        output: String::new(),
        detail: detail.to_string(),
        hint: hint.to_string(),
    })
}

/// Three-state dispatch. NotAttempted continues on the existing Python path;
/// Handled printed the response; Failed exited. Once a native service is
/// selected, every later error is a native failure, never a Python replay.
#[cfg(unix)]
fn try_native(code: &str, reset_before: bool) -> Dispatch {
    let socket = match socket_path() {
        Ok(socket) => socket,
        Err(()) => return Dispatch::NotAttempted,
    };
    let marker = marker_path(&socket);
    let activated = !env_truthy("OPENBROWSER_NATIVE_DISABLE")
        && env::var_os("OPENBROWSER_NATIVE_SPEC").is_some();
    let spec = if activated {
        let spec_path = PathBuf::from(env::var_os("OPENBROWSER_NATIVE_SPEC").unwrap());
        let spec_path = spec_path.canonicalize().unwrap_or(spec_path);
        match LaunchSpec::load(&spec_path) {
            Ok(spec) => Some((spec_path, spec)),
            Err(error) => {
                if native_owner_alive(&marker, None) {
                    native_failure(
                        "native_deactivated",
                        &format!(
                            "activation is unavailable while a native service is live: {error}"
                        ),
                        "Run `openbrowser-ai daemon stop` to leave the native session, then retry.",
                    );
                }
                return Dispatch::NotAttempted;
            }
        }
    } else {
        if native_owner_alive(&marker, None) {
            native_failure(
                "native_deactivated",
                "OPENBROWSER_NATIVE_SPEC is unset or disabled while a native service is live",
                "Run `openbrowser-ai daemon stop` to leave the native session, then retry.",
            );
        }
        return Dispatch::NotAttempted;
    };
    let (spec_path, spec) = spec.unwrap();

    let program = match openbrowser_native_client::ir::recognize_program(code) {
        Ok(program) => program,
        Err(reason) => {
            if native_owner_alive(&marker, Some(&spec)) || native_identity(&socket, &marker, &spec)
            {
                native_failure(
                    "native_unsupported",
                    &reason,
                    "Run `openbrowser-ai daemon stop` and retry to use the Python runtime.",
                );
            }
            return Dispatch::NotAttempted;
        }
    };
    let _ = program;

    let live = native_identity(&socket, &marker, &spec);
    if !live {
        if native_owner_alive(&marker, None) {
            native_failure(
                "native_identity_mismatch",
                "a live native service does not match this binary, nonce, or launch spec",
                "Run `openbrowser-ai daemon force-stop` and retry.",
            );
        }
        if connect(&socket, connect_timeout_seconds()).is_ok() {
            // A Python daemon owns this session; keep the session Python.
            return Dispatch::NotAttempted;
        }
        if native_owner_alive(&marker, Some(&spec)) {
            native_failure(
                "native_service_unreachable",
                "a native service owns this session but its socket is not reachable",
                "Run `openbrowser-ai daemon force-stop` and retry.",
            );
        }
        if let Err(error) = spawn_native_service(&spec_path, &spec.config_dir) {
            native_failure(
                "native_service_failed",
                &error,
                "Check the launch spec and socket path length.",
            );
        }
        if let Err(error) = wait_for_service(&socket, &marker, &spec) {
            native_failure(
                "native_service_failed",
                &error,
                "Check the launch spec and socket path length.",
            );
        }
    }
    let request = encode_request(code, reset_before);
    match send_request_direct(&socket, &request) {
        Ok(output) => {
            if !output.is_empty() {
                println!("{output}");
            }
            Dispatch::Handled
        }
        Err(failure) => {
            print_failure(&failure);
        }
    }
}

#[cfg(not(unix))]
fn try_native(_code: &str, _reset_before: bool) -> Dispatch {
    Dispatch::NotAttempted
}

#[cfg(unix)]
fn read_marker(marker: &Path) -> Option<Value> {
    let text = fs::read_to_string(marker).ok()?;
    serde_json::from_str(&text).ok()
}

/// True when the marker's pid is alive with the recorded start time.
#[cfg(unix)]
fn native_owner_alive(marker: &Path, spec: Option<&LaunchSpec>) -> bool {
    let Some(value) = read_marker(marker) else {
        return false;
    };
    if value.get("schema").and_then(|item| item.as_str())
        != Some(openbrowser_native_client::actions::MARKER_SCHEMA)
    {
        return false;
    }
    if let Some(spec) = spec {
        if value.get("spec_sha256").and_then(|item| item.as_str())
            != Some(spec.spec_sha256.as_str())
        {
            return false;
        }
    }
    let pid = value.get("pid").and_then(|item| item.as_i64()).unwrap_or(0);
    if pid <= 0 || pid > i32::MAX as i64 {
        return false;
    }
    let recorded = value.get("owner_start_time").and_then(|item| item.as_f64());
    match recorded.zip(openbrowser_native_client::actions::process_start_time(
        pid as i32,
    )) {
        Some((left, right)) => (left - right).abs() < 1e-6,
        None => false,
    }
}

/// Prove the socket belongs to the live native service: pid, nonce, binary and
/// spec must all match. A different responder means a Python session.
#[cfg(unix)]
fn native_identity(socket: &Path, marker: &Path, spec: &LaunchSpec) -> bool {
    let Some(value) = read_marker(marker) else {
        return false;
    };
    let pid = value.get("pid").and_then(|item| item.as_i64()).unwrap_or(0);
    let nonce = value
        .get("nonce")
        .and_then(|item| item.as_str())
        .unwrap_or("");
    if pid <= 0 || nonce.is_empty() {
        return false;
    }
    let request = "{\"id\":0,\"action\":\"identity\"}\n".to_string();
    let Ok(mut stream) = connect(socket, IDENTITY_TIMEOUT) else {
        return false;
    };
    let duration = Duration::from_secs_f64(IDENTITY_TIMEOUT);
    if stream.set_write_timeout(Some(duration)).is_err() {
        return false;
    }
    if write_request(&mut stream, request.as_bytes(), duration, IDENTITY_TIMEOUT).is_err() {
        return false;
    }
    let Ok(raw) = read_frame(&mut stream, IDENTITY_TIMEOUT, MAX_RESPONSE_BYTES) else {
        return false;
    };
    let Ok(response) = serde_json::from_slice::<Value>(&raw) else {
        return false;
    };
    if response.get("success").and_then(|item| item.as_bool()) != Some(true) {
        return false;
    }
    let output = response
        .get("output")
        .and_then(|item| item.as_str())
        .unwrap_or("");
    let Ok(identity) = serde_json::from_str::<Value>(output) else {
        return false;
    };
    identity.get("pid").and_then(|item| item.as_i64()) == Some(pid)
        && identity.get("nonce").and_then(|item| item.as_str()) == Some(nonce)
        && identity.get("binary_sha256").and_then(|item| item.as_str())
            == Some(binary_sha256().as_str())
        && identity.get("spec_sha256").and_then(|item| item.as_str())
            == Some(spec.spec_sha256.as_str())
}

#[cfg(unix)]
fn spawn_native_service(spec_path: &Path, config_dir: &str) -> Result<(), String> {
    use std::os::unix::process::CommandExt;

    let executable = env::current_exe().map_err(|error| format!("native service path: {error}"))?;
    let log_path = Path::new(config_dir).join("native-service.log");
    let log = fs::File::create(&log_path).map_err(|error| format!("service log: {error}"))?;
    let log_err = log
        .try_clone()
        .map_err(|error| format!("service log clone: {error}"))?;
    let mut command = Command::new(executable);
    command
        .arg("__native-serve")
        .env("OPENBROWSER_NATIVE_SPEC", spec_path)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err));
    unsafe {
        command.pre_exec(|| {
            if setsid() < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("spawn native service: {error}"))
}

#[cfg(unix)]
const SERVICE_WAIT_FAST: Duration = Duration::from_millis(2);
const SERVICE_WAIT_FAST_WINDOW: Duration = Duration::from_millis(200);

fn service_wait_interval(elapsed: Duration) -> Duration {
    if elapsed < SERVICE_WAIT_FAST_WINDOW {
        SERVICE_WAIT_FAST
    } else {
        Duration::from_millis(20)
    }
}

fn wait_for_service(socket: &Path, marker: &Path, spec: &LaunchSpec) -> Result<(), String> {
    let started = Instant::now();
    let deadline = started + Duration::from_secs(10);
    while Instant::now() < deadline {
        if native_identity(socket, marker, spec) {
            return Ok(());
        }
        let interval = service_wait_interval(started.elapsed());
        std::thread::sleep(interval.min(deadline.saturating_duration_since(Instant::now())));
    }
    let log = fs::read_to_string(Path::new(&spec.config_dir).join("native-service.log"))
        .unwrap_or_default();
    Err(format!(
        "native service did not start: {}",
        log.trim().chars().take(600).collect::<String>()
    ))
}

#[cfg(unix)]
fn send_request_direct(socket: &Path, request: &[u8]) -> Result<String, Failure> {
    let connect_timeout =
        match parse_timeout("OPENBROWSER_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT) {
            TimeoutSpec::Value(value) => value,
            TimeoutSpec::Delegate => DEFAULT_CONNECT_TIMEOUT,
        };
    let read_timeout = match parse_timeout("OPENBROWSER_READ_TIMEOUT", DEFAULT_READ_TIMEOUT) {
        TimeoutSpec::Value(value) => value,
        TimeoutSpec::Delegate => DEFAULT_READ_TIMEOUT,
    };
    let connect_duration = duration_from_seconds(connect_timeout)
        .ok_or_else(|| Failure::invalid("invalid connect timeout"))?;
    let mut stream = connect(socket, connect_timeout).map_err(|_| Failure {
        code: "native_service_unavailable".to_string(),
        output: String::new(),
        detail: "the native service socket is not reachable".to_string(),
        hint: "Retry, or run `openbrowser-ai daemon stop`.".to_string(),
    })?;
    stream
        .set_write_timeout(Some(connect_duration))
        .map_err(|error| {
            Failure::connection_lost(format!(
                "Daemon connection lost (set write deadline): {error}"
            ))
        })?;
    write_request(&mut stream, request, connect_duration, read_timeout)?;
    let raw = read_frame(&mut stream, read_timeout, MAX_RESPONSE_BYTES)?;
    parse_response(&raw)
}

fn print_failure(failure: &Failure) -> ! {
    let first = if !failure.output.is_empty() {
        failure.output.clone()
    } else if !failure.detail.is_empty() {
        failure.detail.clone()
    } else {
        "None".to_string()
    };
    eprintln!("{first}");
    if !failure.code.is_empty() {
        eprintln!("Error code: {}", failure.code);
    }
    if !failure.hint.is_empty() {
        eprintln!("Hint: {}", failure.hint);
    }
    std::process::exit(1);
}

#[cfg(unix)]
fn run_fast_request(
    request: &[u8],
    arguments: &[OsString],
    allow_bootstrap: bool,
) -> Result<String, Failure> {
    let connect_timeout =
        match parse_timeout("OPENBROWSER_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT) {
            TimeoutSpec::Delegate => delegate_or_exit(arguments),
            TimeoutSpec::Value(value) => value,
        };
    let read_timeout = match parse_timeout("OPENBROWSER_READ_TIMEOUT", DEFAULT_READ_TIMEOUT) {
        TimeoutSpec::Delegate => delegate_or_exit(arguments),
        TimeoutSpec::Value(value) => value,
    };
    let path = match socket_path() {
        Ok(path) => path,
        Err(()) => delegate_or_exit(arguments),
    };
    let mut stream = match connect(&path, connect_timeout) {
        Ok(stream) => stream,
        Err(()) if allow_bootstrap => match try_bootstrap(&path) {
            Some(stream) => stream,
            None => delegate_or_exit(arguments),
        },
        Err(()) => delegate_or_exit(arguments),
    };
    let connect_duration = match duration_from_seconds(connect_timeout) {
        Some(duration) => duration,
        None => delegate_or_exit(arguments),
    };
    if stream.set_write_timeout(Some(connect_duration)).is_err() {
        delegate_or_exit(arguments);
    }
    write_request(&mut stream, request, connect_duration, read_timeout)?;
    let raw = read_frame(&mut stream, read_timeout, MAX_RESPONSE_BYTES)?;
    parse_response(&raw)
}

#[cfg(not(unix))]
fn run_fast_request(
    _request: &[u8],
    arguments: &[OsString],
    _allow_bootstrap: bool,
) -> Result<String, Failure> {
    delegate_or_exit(arguments)
}

#[cfg(unix)]
fn delegate_or_exit(arguments: &[OsString]) -> ! {
    use std::os::unix::process::CommandExt;

    let backend = match backend_path() {
        Ok(backend) => backend,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(1);
        }
    };
    let mut command = Command::new(&backend);
    if let Some(name) = arguments.first() {
        command.arg0(name);
    }
    command.args(&arguments[1..]);
    let error = command.exec();
    eprintln!("Failed to execute {}: {error}", backend.display());
    std::process::exit(1);
}

#[cfg(not(unix))]
fn delegate_or_exit(arguments: &[OsString]) -> ! {
    let backend = match backend_path() {
        Ok(backend) => backend,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(1);
        }
    };
    let status = Command::new(&backend).args(&arguments[1..]).status();
    match status {
        Ok(status) => std::process::exit(status.code().unwrap_or(1)),
        Err(error) => {
            eprintln!("Failed to execute {}: {error}", backend.display());
            std::process::exit(1);
        }
    }
}

fn backend_path() -> Result<PathBuf, String> {
    let executable = env::current_exe()
        .map_err(|error| format!("Unable to locate the native client: {error}"))?;
    let executable = executable.canonicalize().unwrap_or(executable);
    let parent = executable
        .parent()
        .ok_or_else(|| "Unable to locate the native client directory".to_string())?;
    let candidate = parent.join(BACKEND_NAME);
    let metadata = fs::symlink_metadata(&candidate).map_err(|_| {
        format!(
            "Missing Python fallback {BACKEND_NAME} next to the native client; reinstall openbrowser-ai"
        )
    })?;
    let target = if metadata.file_type().is_symlink() {
        candidate
            .canonicalize()
            .map_err(|error| format!("Unable to resolve the Python fallback: {error}"))?
    } else {
        candidate
    };
    let target_metadata = fs::metadata(&target)
        .map_err(|error| format!("Unable to read the Python fallback: {error}"))?;
    if !target_metadata.is_file() {
        return Err(format!(
            "Python fallback {BACKEND_NAME} is not a regular file"
        ));
    }
    if target == executable {
        return Err(format!(
            "Refusing native fallback: {BACKEND_NAME} resolves to the native client"
        ));
    }
    if target.parent() != Some(parent) {
        return Err(format!(
            "Refusing native fallback: {BACKEND_NAME} is outside the native client directory"
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let executable_metadata = fs::metadata(&executable)
            .map_err(|error| format!("Unable to read the native client: {error}"))?;
        if target_metadata.dev() == executable_metadata.dev()
            && target_metadata.ino() == executable_metadata.ino()
        {
            return Err(format!(
                "Refusing native fallback: {BACKEND_NAME} is the same file as the native client"
            ));
        }
        if target_metadata.permissions().mode() & 0o111 == 0 {
            return Err(format!("Python fallback {BACKEND_NAME} is not executable"));
        }
        let mut prefix = [0_u8; 4];
        let mut file = fs::File::open(&target)
            .map_err(|error| format!("Unable to read the Python fallback: {error}"))?;
        let count = file
            .read(&mut prefix)
            .map_err(|error| format!("Unable to read the Python fallback: {error}"))?;
        let prefix = &prefix[..count];
        if is_native_magic(prefix) {
            return Err(format!(
                "Python fallback {BACKEND_NAME} is a native binary, not a launcher script"
            ));
        }
        if !prefix.starts_with(b"#!") {
            return Err(format!(
                "Python fallback {BACKEND_NAME} is not a launcher script"
            ));
        }
    }
    Ok(target)
}

#[cfg(unix)]
extern "C" {
    fn setsid() -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
}

#[cfg(unix)]
fn pid_path_for_socket(socket: &Path) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;

    let file_name = socket.file_name().unwrap_or_else(|| OsStr::new("daemon"));
    let bytes = file_name.as_bytes();
    let mut stem_end = bytes.len();
    if let Some(last_dot) = bytes.iter().rposition(|byte| *byte == b'.') {
        if last_dot > 0 && last_dot + 1 < bytes.len() {
            stem_end = last_dot;
        }
    }
    let mut name = OsStr::from_bytes(&bytes[..stem_end]).to_os_string();
    name.push(".pid");
    socket.parent().unwrap_or_else(|| Path::new(".")).join(name)
}

#[cfg(unix)]
fn read_pid_file(path: &Path) -> Option<i32> {
    let raw = fs::read_to_string(path).ok()?;
    let pid: i32 = raw.trim().parse().ok()?;
    if pid > 0 {
        Some(pid)
    } else {
        None
    }
}

#[cfg(unix)]
fn process_alive(pid: i32) -> bool {
    let rc = unsafe { kill(pid, 0) };
    if rc == 0 {
        return true;
    }
    matches!(io::Error::last_os_error().raw_os_error(), Some(1)) // EPERM -> alive
}

#[cfg(unix)]
fn run_fast_force_stop(arguments: &[OsString]) -> Result<String, Failure> {
    let connect_timeout =
        match parse_timeout("OPENBROWSER_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT) {
            TimeoutSpec::Delegate => delegate_or_exit(arguments),
            TimeoutSpec::Value(value) => value,
        };
    let path = match socket_path() {
        Ok(path) => path,
        Err(()) => delegate_or_exit(arguments),
    };
    let pid_path = pid_path_for_socket(&path);
    let recorded_pid = read_pid_file(&pid_path);
    let mut stream = match connect(&path, connect_timeout) {
        Ok(stream) => stream,
        Err(()) => delegate_or_exit(arguments),
    };
    let connect_duration = match duration_from_seconds(connect_timeout) {
        Some(duration) => duration,
        None => delegate_or_exit(arguments),
    };
    if stream.set_write_timeout(Some(connect_duration)).is_err() {
        delegate_or_exit(arguments);
    }
    let request = encode_stop_request();
    if write_request(&mut stream, &request, connect_duration, 5.0).is_err() {
        delegate_or_exit(arguments);
    }
    let raw = match read_frame(&mut stream, 5.0, MAX_RESPONSE_BYTES) {
        Ok(raw) => raw,
        Err(_) => delegate_or_exit(arguments),
    };
    if parse_response(&raw).is_err() {
        delegate_or_exit(arguments);
    }
    drop(stream);

    // Wait up to 5s for the daemon to finish shutting down Chrome and unlink its socket.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let socket_gone = !path.exists();
        let proc_gone = match recorded_pid {
            Some(pid) => !process_alive(pid),
            None => socket_gone && !pid_path.exists(),
        };
        if socket_gone && proc_gone {
            return Ok("Daemon stopped".to_string());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    delegate_or_exit(arguments)
}

#[cfg(not(unix))]
fn run_fast_force_stop(arguments: &[OsString]) -> Result<String, Failure> {
    delegate_or_exit(arguments)
}

#[cfg(unix)]
fn unsupported_bootstrap_env() -> bool {
    if env::var_os("OPENBROWSER_DAEMON_START_TIMEOUT").is_some() {
        return true;
    }
    UNSUPPORTED_BOOTSTRAP_ENV
        .iter()
        .any(|name| env::var_os(name).is_some())
}

#[cfg(unix)]
fn bootstrap_interpreter(backend: &Path) -> Option<PathBuf> {
    let contents = fs::read(backend).ok()?;
    let first_line = contents.split(|byte| *byte == b'\n').next()?;
    let line = std::str::from_utf8(first_line).ok()?.trim_end_matches('\r');
    let shebang = line.strip_prefix("#!")?.trim();
    let mut tokens = shebang.split_whitespace();
    let interpreter = tokens.next()?;
    if tokens.next().is_some() || interpreter.starts_with('-') {
        return None;
    }
    let path = Path::new(interpreter);
    if !path.is_absolute() {
        return None;
    }
    let name = path.file_name()?.to_str()?;
    if name == "env" || !name.starts_with("python") {
        return None;
    }
    Some(path.to_path_buf())
}

#[cfg(unix)]
fn bootstrap_log_path(socket: &Path) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;

    let file_name = socket.file_name().unwrap_or_else(|| OsStr::new("daemon"));
    let bytes = file_name.as_bytes();
    let mut stem_end = bytes.len();
    if let Some(last_dot) = bytes.iter().rposition(|byte| *byte == b'.') {
        if last_dot > 0 && last_dot + 1 < bytes.len() {
            stem_end = last_dot;
        }
    }
    let mut name = OsStr::from_bytes(&bytes[..stem_end]).to_os_string();
    name.push(".log");
    socket.parent().unwrap_or_else(|| Path::new(".")).join(name)
}

#[cfg(unix)]
fn cwd_shadows_openbrowser() -> bool {
    match env::current_dir() {
        Ok(cwd) => cwd.join("openbrowser").exists() || cwd.join("openbrowser.py").exists(),
        Err(_) => true,
    }
}

#[cfg(unix)]
fn try_bootstrap(socket: &Path) -> Option<std::os::unix::net::UnixStream> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::process::CommandExt;

    if unsupported_bootstrap_env() || cwd_shadows_openbrowser() {
        return None;
    }
    let backend = backend_path().ok()?;
    let interpreter = bootstrap_interpreter(&backend)?;
    let log_path = bootstrap_log_path(socket);
    if let Some(parent) = log_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(&log_path)
        .ok()?;
    let mut command = Command::new(&interpreter);
    // Console scripts use their installed directory; -P keeps -m from adding cwd.
    command.arg("-P").arg("-m").arg("openbrowser.daemon.server");
    // Match both Python spawn paths: a failed cold -c connect starts the daemon
    // with the early-Chrome prelaunch and deferred config load enabled.
    command.env("OPENBROWSER_DAEMON_PREWARM", "1");
    command.stdin(Stdio::null());
    command.stdout(Stdio::null());
    command.stderr(Stdio::from(log));
    unsafe {
        command.pre_exec(|| {
            if setsid() < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        });
    }
    let mut child = command.spawn().ok()?;
    let deadline = Instant::now() + BOOTSTRAP_CONNECT_BUDGET;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return None;
        }
        let connect_duration = remaining.min(Duration::from_millis(50));
        if let Ok(stream) = connect(socket, connect_duration.as_secs_f64()) {
            return Some(stream);
        }
        if let Ok(Some(_)) = child.try_wait() {
            return None;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return None;
        }
        std::thread::sleep(remaining.min(BOOTSTRAP_POLL_INTERVAL));
    }
}

fn encode_request(code: &str, reset_before: bool) -> Vec<u8> {
    let mut payload = json!({"id": 1, "action": "execute", "code": code});
    if reset_before {
        payload["reset_before"] = json!(true);
    }
    let mut bytes = payload.to_string().into_bytes();
    bytes.push(b'\n');
    bytes
}

fn encode_reset_request(prewarm: bool) -> Vec<u8> {
    let mut payload = json!({"id": 1, "action": "reset"});
    if prewarm {
        payload["prewarm"] = json!(true);
    }
    let mut bytes = payload.to_string().into_bytes();
    bytes.push(b'\n');
    bytes
}

fn encode_stop_request() -> Vec<u8> {
    let mut bytes = json!({"id": 1, "action": "stop"}).to_string().into_bytes();
    bytes.push(b'\n');
    bytes
}

#[cfg(unix)]
fn connect(path: &Path, timeout: f64) -> Result<std::os::unix::net::UnixStream, ()> {
    use socket2::{Domain, SockAddr, Socket, Type};
    use std::os::unix::net::UnixStream;

    let duration = duration_from_seconds(timeout).ok_or(())?;
    let deadline = Instant::now() + duration;
    loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or(())?;
        let socket = Socket::new(Domain::UNIX, Type::STREAM, None).map_err(|_| ())?;
        let address = SockAddr::unix(path).map_err(|_| ())?;
        match socket.connect_timeout(&address, remaining) {
            Ok(()) => {}
            Err(error)
                if error.kind() == io::ErrorKind::TimedOut
                    || error.kind() == io::ErrorKind::WouldBlock =>
            {
                if Instant::now() >= deadline {
                    return Err(());
                }
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            Err(_) => return Err(()),
        }
        if socket.set_nonblocking(false).is_err() {
            return Err(());
        }
        // poll_connect can report writable before macOS has fully connected
        // the Unix socket. A peer check keeps callers from setting timeouts or
        // writing on an unconnected descriptor.
        if socket.peer_addr().is_err() {
            if Instant::now() >= deadline {
                return Err(());
            }
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        let owned: std::os::fd::OwnedFd = socket.into();
        return Ok(UnixStream::from(owned));
    }
}

fn duration_from_seconds(seconds: f64) -> Option<Duration> {
    Duration::try_from_secs_f64(seconds).ok()
}

#[cfg(unix)]
trait WriteBudget {
    fn budget_write(&mut self, buffer: &[u8]) -> io::Result<usize>;

    fn budget_timeout(&mut self, timeout: Duration) -> io::Result<()>;
}

#[cfg(unix)]
struct SocketWriter<'a>(&'a mut std::os::unix::net::UnixStream);

#[cfg(unix)]
impl WriteBudget for SocketWriter<'_> {
    fn budget_write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.0.write(buffer)
    }

    fn budget_timeout(&mut self, timeout: Duration) -> io::Result<()> {
        self.0.set_write_timeout(Some(so_timeout(timeout)))
    }
}

#[cfg(unix)]
/// macOS returns EINVAL for SO_SNDTIMEO/SO_RCVTIMEO values that round down to
/// zero microseconds, which happens when a deadline is nearly exhausted. The
/// loops still enforce the real deadline, so a 1 ms floor is safe and removes
/// the spurious connection-lost class.
fn so_timeout(duration: Duration) -> Duration {
    if duration < Duration::from_millis(1) {
        Duration::from_millis(1)
    } else {
        duration
    }
}

#[cfg(unix)]
fn write_request(
    stream: &mut std::os::unix::net::UnixStream,
    request: &[u8],
    budget: Duration,
    read_timeout: f64,
) -> Result<(), Failure> {
    let mut writer = SocketWriter(stream);
    write_request_loop(&mut writer, request, budget, read_timeout)
}

#[cfg(unix)]
fn write_request_loop<W: WriteBudget>(
    writer: &mut W,
    request: &[u8],
    budget: Duration,
    read_timeout: f64,
) -> Result<(), Failure> {
    let deadline = Instant::now() + budget;
    let mut offset = 0;
    while offset < request.len() {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| Failure::timeout(read_timeout))?;
        writer.budget_timeout(remaining).map_err(|error| {
            Failure::connection_lost(format!(
                "Daemon connection lost (set write timeout): {error}"
            ))
        })?;
        match writer.budget_write(&request[offset..]) {
            Ok(0) => {
                return Err(Failure::connection_lost(
                    "Daemon connection lost (write): write returned zero",
                ));
            }
            Ok(written) => offset += written,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(write_failure(error, read_timeout)),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn is_native_magic(prefix: &[u8]) -> bool {
    prefix.starts_with(b"\x7fELF")
        || prefix.starts_with(&[0xfe, 0xed, 0xfa, 0xce])
        || prefix.starts_with(&[0xce, 0xfa, 0xed, 0xfe])
        || prefix.starts_with(&[0xfe, 0xed, 0xfa, 0xcf])
        || prefix.starts_with(&[0xcf, 0xfa, 0xed, 0xfe])
        || prefix.starts_with(&[0xca, 0xfe, 0xba, 0xbe])
        || prefix.starts_with(&[0xbe, 0xba, 0xfe, 0xca])
        || prefix.starts_with(&[0xca, 0xfe, 0xba, 0xbf])
        || prefix.starts_with(&[0xbf, 0xba, 0xfe, 0xca])
}

#[cfg(unix)]
fn read_frame(
    stream: &mut std::os::unix::net::UnixStream,
    read_timeout: f64,
    limit: usize,
) -> Result<Vec<u8>, Failure> {
    let duration = match duration_from_seconds(read_timeout) {
        Some(duration) => duration,
        None => return Err(Failure::timeout(read_timeout)),
    };
    stream
        .set_read_timeout(Some(so_timeout(duration)))
        .map_err(|error| {
            Failure::connection_lost(format!(
                "Daemon connection lost (set read timeout): {error}"
            ))
        })?;
    let deadline = Instant::now() + duration;
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| Failure::timeout(read_timeout))?;
        match stream.set_read_timeout(Some(so_timeout(remaining))) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::InvalidInput => {}
            Err(error) => {
                return Err(Failure::connection_lost(format!(
                    "Daemon connection lost (reset read timeout): {error}"
                )));
            }
        }
        let count = match stream.read(&mut chunk) {
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error)
                if error.kind() == io::ErrorKind::TimedOut
                    || error.kind() == io::ErrorKind::WouldBlock =>
            {
                return Err(Failure::timeout(read_timeout));
            }
            Err(error) => {
                return Err(Failure::connection_lost(format!(
                    "Daemon connection lost (read): {error}"
                )));
            }
        };
        if count == 0 {
            if bytes.is_empty() {
                return Err(Failure::eof());
            }
            return Ok(bytes);
        }
        let part = &chunk[..count];
        let newline = part.iter().position(|byte| *byte == b'\n');
        let taken = newline.unwrap_or(count);
        if bytes.len() + taken > limit {
            return Err(Failure::too_large());
        }
        bytes.extend_from_slice(&part[..taken]);
        if let Some(position) = newline {
            if part[position + 1..]
                .iter()
                .any(|byte| !byte.is_ascii_whitespace())
            {
                return Err(Failure::invalid("Multiple daemon frames"));
            }
            return Ok(bytes);
        }
    }
}

fn parse_response(raw: &[u8]) -> Result<String, Failure> {
    let value: Value = serde_json::from_slice(raw)
        .map_err(|error| Failure::invalid(format!("Invalid daemon response: {error}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| Failure::invalid("Daemon returned a non-object response"))?;
    let response_id = match object.get("id") {
        Some(Value::Number(number)) => number.as_u64(),
        None => None,
        Some(_) => return Err(Failure::invalid("Invalid daemon response id")),
    };
    let success = match object.get("success") {
        Some(Value::Bool(success)) => *success,
        None => false,
        Some(_) => return Err(Failure::invalid("Invalid daemon success field")),
    };
    let output = text_field(object, "output")?;
    if success {
        if response_id != Some(1) {
            return Err(Failure::invalid("Unexpected daemon response id"));
        }
        return Ok(output);
    }
    if response_id != Some(0) && response_id != Some(1) {
        return Err(Failure::invalid("Unexpected daemon response id"));
    }
    let error = text_field(object, "error")?;
    let code = text_field(object, "error_code")?;
    let hint = text_field(object, "hint")?;
    Err(Failure {
        code,
        output,
        detail: error,
        hint,
    })
}

fn text_field(object: &serde_json::Map<String, Value>, name: &str) -> Result<String, Failure> {
    match object.get(name) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(value)) => Ok(value.clone()),
        Some(_) => Err(Failure::invalid(format!(
            "Invalid daemon response field: {name}"
        ))),
    }
}

#[cfg(unix)]
fn write_failure(error: io::Error, read_timeout: f64) -> Failure {
    if error.kind() == io::ErrorKind::TimedOut || error.kind() == io::ErrorKind::WouldBlock {
        Failure::timeout(read_timeout)
    } else {
        Failure::connection_lost(format!("Daemon connection lost (write): {error}"))
    }
}

enum TimeoutSpec {
    Delegate,
    Value(f64),
}

fn parse_timeout(name: &str, default: f64) -> TimeoutSpec {
    let raw = match env::var_os(name) {
        Some(value) => match value.into_string() {
            Ok(value) => value,
            Err(_) => return TimeoutSpec::Delegate,
        },
        None => return TimeoutSpec::Value(default),
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return TimeoutSpec::Value(default);
    }
    if trimmed.contains('_') {
        return TimeoutSpec::Delegate;
    }
    let value = match trimmed.parse::<f64>() {
        Ok(value) => value,
        Err(_) => return TimeoutSpec::Value(default),
    };
    if value.is_nan() {
        return TimeoutSpec::Value(MIN_TIMEOUT);
    }
    if value <= 0.0 {
        return TimeoutSpec::Value(default);
    }
    if !value.is_finite() || value > 1_000_000_000.0 {
        return TimeoutSpec::Delegate;
    }
    if value < MIN_TIMEOUT {
        return TimeoutSpec::Value(MIN_TIMEOUT);
    }
    TimeoutSpec::Value(value)
}

fn connect_timeout_seconds() -> f64 {
    match parse_timeout("OPENBROWSER_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT) {
        TimeoutSpec::Delegate => DEFAULT_CONNECT_TIMEOUT,
        TimeoutSpec::Value(value) => value,
    }
}

fn socket_path() -> Result<PathBuf, ()> {
    let raw = match env::var_os("OPENBROWSER_SOCKET") {
        Some(value) => value,
        None => return Ok(home_dir()?.join(".openbrowser").join("daemon.sock")),
    };
    let text = raw.to_str().ok_or(())?;
    if text == "~" {
        return home_dir();
    }
    if let Some(rest) = text.strip_prefix("~/") {
        return Ok(home_dir()?.join(rest));
    }
    if text.starts_with('~') {
        return Err(());
    }
    Ok(PathBuf::from(text))
}

fn home_dir() -> Result<PathBuf, ()> {
    env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())
        .ok_or(())
}

fn format_timeout(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        format!("{value}")
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::{write_request_loop, WriteBudget};
    use std::io;
    use std::thread;
    use std::time::{Duration, Instant};

    struct FakeWriter {
        max_chunk: usize,
        pause: Duration,
        writes: usize,
    }

    impl WriteBudget for FakeWriter {
        fn budget_write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            thread::sleep(self.pause);
            self.writes += 1;
            Ok(self.max_chunk.min(buffer.len()))
        }

        fn budget_timeout(&mut self, _timeout: Duration) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn whole_request_budget_times_out() {
        let mut writer = FakeWriter {
            max_chunk: 1,
            pause: Duration::from_millis(20),
            writes: 0,
        };
        let request = vec![b'x'; 10_000];
        let started = Instant::now();
        let failure =
            write_request_loop(&mut writer, &request, Duration::from_millis(40), 0.04).unwrap_err();
        assert_eq!(failure.code, "daemon_timeout");
        assert!(started.elapsed() < Duration::from_millis(500));
        assert!(writer.writes >= 1);
    }

    #[test]
    fn zero_write_is_terminal() {
        let mut writer = FakeWriter {
            max_chunk: 0,
            pause: Duration::ZERO,
            writes: 0,
        };
        let failure =
            write_request_loop(&mut writer, b"request", Duration::from_secs(1), 1.0).unwrap_err();
        assert_eq!(failure.code, "daemon_connection_lost");
        assert_eq!(writer.writes, 1);
    }

    #[test]
    fn bootstrap_interpreter_accepts_simple_absolute_python_shebang() {
        let path = std::env::temp_dir().join(format!("ob-bootstrap-{}.py", std::process::id()));
        std::fs::write(&path, "#!/opt/venv/bin/python3.12\nprint('x')\n").unwrap();
        let interpreter = super::bootstrap_interpreter(&path).unwrap();
        assert_eq!(
            interpreter,
            std::path::Path::new("/opt/venv/bin/python3.12")
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn bootstrap_interpreter_rejects_unsupported_shebangs() {
        let cases = [
            "#!/usr/bin/env python3\n",
            "#!/bin/sh\n",
            "#!/opt/venv/bin/python3 -S\n",
            "#!python3\n",
            "#!/opt/venv/bin/not-python\n",
        ];
        for (index, contents) in cases.iter().enumerate() {
            let path = std::env::temp_dir().join(format!(
                "ob-bootstrap-bad-{}-{index}.py",
                std::process::id()
            ));
            std::fs::write(&path, contents).unwrap();
            assert!(super::bootstrap_interpreter(&path).is_none(), "{contents}");
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn bootstrap_log_path_uses_socket_stem() {
        assert_eq!(
            super::bootstrap_log_path(std::path::Path::new("/tmp/ob/daemon.sock")),
            std::path::Path::new("/tmp/ob/daemon.log")
        );
    }

    #[test]
    fn bootstrap_log_path_preserves_trailing_dot_and_non_utf8_stem() {
        assert_eq!(
            super::bootstrap_log_path(std::path::Path::new("/tmp/ob/daemon.")),
            std::path::Path::new("/tmp/ob/daemon..log")
        );
        use std::ffi::OsString;
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let name = OsString::from_vec(b"daemon-\xff.sock".to_vec());
        let socket = std::path::Path::new("/tmp/ob").join(name);
        let log = super::bootstrap_log_path(&socket);
        assert_eq!(log.file_name().unwrap().as_bytes(), b"daemon-\xff.log");
    }

    #[test]
    fn connect_returns_a_connected_stream() {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixListener;

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("ob-connect-{}-{stamp}.sock", std::process::id()));
        let listener = UnixListener::bind(&path).unwrap();
        let handle = thread::spawn(move || {
            for _ in 0..32 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut byte = [0u8; 1];
                stream.read_exact(&mut byte).unwrap();
                stream.write_all(&byte).unwrap();
            }
        });
        for _ in 0..32 {
            let mut stream = super::connect(&path, 1.0).unwrap();
            stream.peer_addr().unwrap();
            stream.write_all(b"x").unwrap();
            let mut byte = [0u8; 1];
            stream.read_exact(&mut byte).unwrap();
            assert_eq!(byte, [b'x']);
        }
        handle.join().unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn complete_write_returns_ok() {
        let mut writer = FakeWriter {
            max_chunk: 1_000,
            pause: Duration::ZERO,
            writes: 0,
        };
        write_request_loop(&mut writer, b"request", Duration::from_secs(1), 1.0).unwrap();
        assert_eq!(writer.writes, 1);
    }
}

#[cfg(test)]
mod prewarm_tests {
    use super::*;
    use std::ffi::OsString;

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn version_fast_path_defers_when_pythonpath_is_set() {
        let bare = args(&["openbrowser-ai", "--version"]);
        assert_eq!(
            version_fast_path_output(&bare, Some("1.2.3"), Some(OsStr::new("/tmp/other"))),
            None
        );
        assert_eq!(
            version_fast_path_output(&bare, Some("1.2.3"), None),
            Some("1.2.3".to_string())
        );
    }

    #[test]
    fn version_output_only_handles_bare_version() {
        let bare = args(&["openbrowser-ai", "--version"]);
        assert_eq!(
            version_output(&bare, Some("1.2.3")),
            Some("1.2.3".to_string())
        );
        assert_eq!(version_output(&bare, None), None);
        assert_eq!(version_output(&bare, Some("")), None);
        assert_eq!(
            version_output(
                &args(&["openbrowser-ai", "--version", "extra"]),
                Some("1.2.3")
            ),
            None
        );
        assert_eq!(
            version_output(&args(&["openbrowser-ai", "--help"]), Some("1.2.3")),
            None
        );
    }

    #[test]
    fn classify_warm_is_its_own_mode() {
        assert!(matches!(
            classify(&args(&["openbrowser-ai", "warm"])),
            Mode::Warm
        ));
    }

    #[test]
    fn classify_prewarm_reset_is_fast() {
        assert!(matches!(
            classify(&args(&["openbrowser-ai", "daemon", "reset", "--prewarm"])),
            Mode::FastResetPrewarm
        ));
    }

    #[test]
    fn encode_reset_request_marks_prewarm() {
        let encoded = String::from_utf8(encode_reset_request(true)).unwrap();
        assert!(encoded.contains("\"prewarm\":true"));
    }

    #[test]
    fn classify_execute_code_help_delegates() {
        assert!(matches!(
            classify(&args(&["openbrowser-ai", "-c", "--help"])),
            Mode::Delegate
        ));
        assert!(matches!(
            classify(&args(&["openbrowser-ai", "-c", "-h"])),
            Mode::Delegate
        ));
        assert!(matches!(
            classify(&args(&["openbrowser-ai", "-c", "--help", "--reset-before"])),
            Mode::Delegate
        ));
        assert!(matches!(
            classify(&args(&["openbrowser-ai", "-c", "-h", "--reset-before"])),
            Mode::Delegate
        ));
    }

    #[test]
    fn classify_help_like_execute_code_inputs_always_delegate() {
        for code in ["--help", "-h", "-", "--mcp"] {
            assert!(matches!(
                classify(&args(&["openbrowser-ai", "-c", code])),
                Mode::Delegate
            ));
            assert!(matches!(
                classify(&args(&["openbrowser-ai", "-c", code, "--reset-before"])),
                Mode::Delegate
            ));
        }
        for code in ["print(1)", "x = 1"] {
            assert!(matches!(
                classify(&args(&["openbrowser-ai", "-c", code])),
                Mode::Fast(_)
            ));
            assert!(matches!(
                classify(&args(&["openbrowser-ai", "-c", code, "--reset-before"])),
                Mode::FastResetThenExecute(_)
            ));
        }
    }

    fn mode_key(mode: &Mode) -> String {
        match mode {
            Mode::Warm => "Warm".to_string(),
            Mode::Fast(code) => format!("Fast:{code}"),
            Mode::FastResetThenExecute(code) => format!("FastResetThenExecute:{code}"),
            Mode::FastReset => "FastReset".to_string(),
            Mode::FastResetPrewarm => "FastResetPrewarm".to_string(),
            Mode::FastStop => "FastStop".to_string(),
            Mode::FastForceStop => "FastForceStop".to_string(),
            Mode::Delegate => "Delegate".to_string(),
        }
    }

    fn contract_key(arguments: &[OsString]) -> String {
        let at = |index: usize| arguments[index].to_str().expect("generated argv is UTF-8");
        if arguments.len() == 2 && at(1) == "warm" {
            return "Warm".to_string();
        }
        if arguments.len() == 4 && at(1) == "daemon" && at(2) == "reset" && at(3) == "--prewarm" {
            return "FastResetPrewarm".to_string();
        }
        if arguments.len() == 4 && at(1) == "-c" && at(3) == "--reset-before" {
            let code = at(2);
            return if matches!(code, "-" | "--mcp" | "--help" | "-h") {
                "Delegate".to_string()
            } else {
                format!("FastResetThenExecute:{code}")
            };
        }
        if arguments.len() != 3 {
            return "Delegate".to_string();
        }
        if at(1) == "daemon" && at(2) == "reset" {
            return "FastReset".to_string();
        }
        if at(1) == "daemon" && at(2) == "stop" {
            return "FastStop".to_string();
        }
        if at(1) == "daemon" && at(2) == "force-stop" {
            return "FastForceStop".to_string();
        }
        if at(1) != "-c" {
            return "Delegate".to_string();
        }
        let code = at(2);
        if matches!(code, "-" | "--mcp" | "--help" | "-h") {
            "Delegate".to_string()
        } else {
            format!("Fast:{code}")
        }
    }

    #[test]
    fn classify_bounded_argv_matrix_matches_contract() {
        use std::collections::BTreeSet;

        const FIRST: [&str; 6] = ["-c", "--code", "daemon", "warm", "--version", "foo"];
        const SECOND: [&str; 10] = [
            "-c",
            "daemon",
            "reset",
            "stop",
            "force-stop",
            "--help",
            "-h",
            "-",
            "--mcp",
            "print(1)",
        ];
        const THIRD: [&str; 6] = ["--reset-before", "--prewarm", "extra", "--help", "-h", "-"];
        const FOURTH: [&str; 3] = ["--reset-before", "--prewarm", "extra"];

        let mut space: BTreeSet<Vec<String>> = BTreeSet::new();
        space.insert(vec!["openbrowser-ai".to_string()]);
        for first in FIRST {
            space.insert(vec!["openbrowser-ai".to_string(), first.to_string()]);
        }
        for first in FIRST {
            for second in SECOND {
                space.insert(vec![
                    "openbrowser-ai".to_string(),
                    first.to_string(),
                    second.to_string(),
                ]);
            }
        }
        for first in FIRST {
            for second in SECOND {
                for third in THIRD {
                    space.insert(vec![
                        "openbrowser-ai".to_string(),
                        first.to_string(),
                        second.to_string(),
                        third.to_string(),
                    ]);
                }
            }
        }
        for first in ["-c", "daemon", "foo"] {
            for second in SECOND {
                for third in THIRD {
                    for fourth in FOURTH {
                        space.insert(vec![
                            "openbrowser-ai".to_string(),
                            first.to_string(),
                            second.to_string(),
                            third.to_string(),
                            fourth.to_string(),
                        ]);
                    }
                }
            }
        }

        for values in &space {
            let arguments = args(&values.iter().map(String::as_str).collect::<Vec<_>>());
            let mode = classify(&arguments);
            assert_eq!(mode_key(&mode), contract_key(&arguments), "argv={values:?}");
            if let Mode::Fast(code) | Mode::FastResetThenExecute(code) = &mode {
                assert!(
                    !matches!(code.as_str(), "-" | "--mcp" | "--help" | "-h"),
                    "sentinel reached the Fast path: argv={values:?} code={code:?}"
                );
            }
        }
        assert_eq!(space.len(), 967);
    }

    #[test]
    fn classify_reset_before_execute_is_fast() {
        assert!(matches!(
            classify(&args(&["openbrowser-ai", "-c", "print(1)", "--reset-before"])),
            Mode::FastResetThenExecute(code) if code == "print(1)"
        ));
    }

    #[test]
    fn encode_request_marks_reset_before_only_when_requested() {
        let plain = String::from_utf8(encode_request("print(1)", false)).unwrap();
        let reset = String::from_utf8(encode_request("print(1)", true)).unwrap();
        assert!(!plain.contains("reset_before"));
        assert!(reset.contains("\"reset_before\":true"));
    }
}

#[cfg(test)]
mod connection_diagnostic_tests {
    use super::*;
    use std::io;

    #[test]
    fn write_failure_tags_a_non_timeout_error_as_write() {
        let failure = write_failure(
            io::Error::new(io::ErrorKind::InvalidInput, "Invalid argument"),
            1.0,
        );
        assert_eq!(failure.code, "daemon_connection_lost");
        assert!(failure.detail.contains("(write)"), "{}", failure.detail);
        assert!(failure.detail.contains("Invalid argument"));
    }

    #[test]
    fn write_failure_keeps_a_timeout_as_retryable() {
        let failure = write_failure(io::Error::new(io::ErrorKind::TimedOut, "timed out"), 2.5);
        assert_eq!(failure.code, "daemon_timeout");
    }
}

#[cfg(all(test, unix))]
mod service_wait_tests {
    use super::service_wait_interval;
    use std::time::Duration;

    #[test]
    fn service_wait_interval_polls_fast_then_slow() {
        assert_eq!(
            service_wait_interval(Duration::from_millis(0)),
            Duration::from_millis(2)
        );
        assert_eq!(
            service_wait_interval(Duration::from_millis(199)),
            Duration::from_millis(2)
        );
        assert_eq!(
            service_wait_interval(Duration::from_millis(200)),
            Duration::from_millis(20)
        );
        assert_eq!(
            service_wait_interval(Duration::from_secs(5)),
            Duration::from_millis(20)
        );
    }
}
