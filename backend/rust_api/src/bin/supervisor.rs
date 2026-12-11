//! Browser-worker supervisor for the OpenBrowser Python worker.
//!
//! The supervisor runs as PID 1 in the supervised worker image. It starts the
//! Python worker, restarts it with capped exponential backoff after a crash,
//! and forwards termination signals so the worker can clean up Chromium and
//! VNC children. It does not contain or replace the browser data plane.

use std::env;
use std::process::Stdio;
use std::time::Duration;

use tokio::process::Command;

const DEFAULT_COMMAND: &str = "/opt/venv/bin/uvicorn";
const DEFAULT_ARGS: &str = "app.main:app --host 0.0.0.0 --port 8000";
const MAX_BACKOFF: Duration = Duration::from_secs(30);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(10);

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let command = env::var("OPENBROWSER_WORKER_COMMAND").unwrap_or_else(|_| DEFAULT_COMMAND.into());
    let args = env::var("OPENBROWSER_WORKER_ARGS").unwrap_or_else(|_| DEFAULT_ARGS.into());
    let args = split_args(&args);
    let max_restarts = env::var("OPENBROWSER_SUPERVISOR_MAX_RESTARTS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5);
    let backoff = env::var("OPENBROWSER_SUPERVISOR_BACKOFF_MS")
        .ok()
        .and_then(|value| value.parse().ok())
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_secs(1));

    run(&command, &args, max_restarts, backoff).await
}

async fn run(
    command: &str,
    args: &[String],
    max_restarts: u32,
    base_backoff: Duration,
) -> anyhow::Result<()> {
    let mut restarts = 0_u32;
    let mut backoff = base_backoff;

    loop {
        tracing::info!(%command, ?args, "starting worker");
        let mut child = Command::new(command)
            .args(args)
            .stdin(Stdio::null())
            .spawn()?;

        tokio::select! {
            status = child.wait() => {
                let status = status?;
                if status.success() {
                    tracing::info!("worker exited cleanly");
                    return Ok(());
                }
                restarts += 1;
                if max_restarts != 0 && restarts > max_restarts {
                    anyhow::bail!("worker exceeded {max_restarts} restarts");
                }
                tracing::warn!(?status, restarts, backoff_ms = backoff.as_millis(), "worker exited; restarting");
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_BACKOFF);
            }
            _ = shutdown_signal() => {
                tracing::info!("supervisor received shutdown; terminating worker");
                terminate_child(&mut child).await;
                return Ok(());
            }
        }
    }
}

async fn terminate_child(child: &mut tokio::process::Child) {
    #[cfg(unix)]
    {
        if let Some(pid) = child.id() {
            // SAFETY: kill(2) only reads the process id and signal number.
            unsafe {
                libc::kill(pid as i32, libc::SIGTERM);
            }
        }
        if tokio::time::timeout(SHUTDOWN_GRACE, child.wait())
            .await
            .is_ok()
        {
            return;
        }
    }
    let _ = child.kill().await;
}

fn split_args(value: &str) -> Vec<String> {
    value.split_whitespace().map(str::to_string).collect()
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        else {
            return;
        };
        signal.recv().await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn splits_worker_args() {
        assert_eq!(
            split_args("app.main:app --host 0.0.0.0 --port 8000"),
            vec!["app.main:app", "--host", "0.0.0.0", "--port", "8000"]
        );
        assert!(split_args("   ").is_empty());
    }

    #[tokio::test]
    async fn restarts_a_crashing_worker_and_stops_at_the_limit() {
        let marker: PathBuf =
            std::env::temp_dir().join(format!("openbrowser-supervisor-{}", std::process::id()));
        let script = format!("echo x >> {}; exit 1", marker.display());
        let args = vec!["-c".to_string(), script];
        let result = tokio::time::timeout(
            Duration::from_secs(10),
            run("/bin/sh", &args, 1, Duration::from_millis(1)),
        )
        .await
        .expect("supervisor timed out");
        assert!(
            result.is_err(),
            "supervisor should stop after the restart limit"
        );
        let attempts = std::fs::read_to_string(&marker)
            .unwrap_or_default()
            .lines()
            .count();
        assert_eq!(attempts, 2, "one start and one restart");
        let _ = std::fs::remove_file(marker);
    }

    #[tokio::test]
    async fn exits_cleanly_when_the_worker_exits_zero() {
        let result = tokio::time::timeout(
            Duration::from_secs(10),
            run(
                "/bin/sh",
                &["-c".to_string(), "exit 0".to_string()],
                3,
                Duration::from_millis(1),
            ),
        )
        .await
        .expect("supervisor timed out");
        assert!(result.is_ok());
    }
}
