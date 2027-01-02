//! Finds and stops the OpenBrowser program (the broker) that runs on this computer. The native host
//! stops one that was started for another extension id, and the installer stops one that it has just
//! replaced on disk, because a program keeps running from the file it started from.

use std::net::{SocketAddr, TcpStream};
use std::process::Command;
use std::time::{Duration, Instant};

/// True when something accepts a connection on this loopback address.
pub fn tcp_loopback_listening(host: &str, port: u16) -> bool {
    let addr_host = if host == "localhost" {
        "127.0.0.1"
    } else {
        host
    };
    let Ok(addr) = format!("{addr_host}:{port}").parse::<SocketAddr>() else {
        return false;
    };
    TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

/// True when this file name is the broker program: `openbrowser-broker`, with `.exe` on Windows.
fn file_name_is_broker(name: &str) -> bool {
    let name = name.to_lowercase();
    name == "openbrowser-broker" || name == "openbrowser-broker.exe"
}

/// True when a command line starts the broker program, directly or through a shell that runs the
/// file (`sh /path/openbrowser-broker`). The file name must be the broker, so a folder or a test
/// binary whose path only contains the words `openbrowser-broker-core` does not count.
#[cfg_attr(not(unix), allow(dead_code))]
fn command_runs_the_broker(command: &str) -> bool {
    command.split_whitespace().any(|part| {
        let name = part.rsplit(['/', '\\']).next().unwrap_or(part);
        file_name_is_broker(name)
    })
}

/// True when the pid is still our broker binary, so a recycled pid is never signalled.
pub fn pid_is_openbrowser_broker(pid: u32) -> bool {
    #[cfg(unix)]
    {
        let Ok(output) = Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "command="])
            .output()
        else {
            return false;
        };
        command_runs_the_broker(&String::from_utf8_lossy(&output.stdout))
    }
    #[cfg(windows)]
    {
        let Ok(output) = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .output()
        else {
            return false;
        };
        // tasklist prints the image name, for example "openbrowser-broker.exe","1234",...
        String::from_utf8_lossy(&output.stdout).lines().any(|line| {
            let name = line.trim_start_matches('"').split('"').next().unwrap_or("");
            file_name_is_broker(name)
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

fn signal_stop(pid: u32) {
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as i32, libc::SIGTERM);
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status();
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
    }
}

fn signal_kill(pid: u32) {
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as i32, libc::SIGKILL);
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status();
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
    }
}

fn wait_until_free(host: &str, port: u16, limit: Duration) -> bool {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if !tcp_loopback_listening(host, port) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

/// Stops the broker with this pid and waits until its address is free. Asks first, forces after two
/// seconds. Returns false when the pid is not our broker, or the address is still in use after the
/// wait. Never signals a pid that is another program.
pub fn stop_broker(pid: u32, host: &str, port: u16) -> bool {
    if !pid_is_openbrowser_broker(pid) {
        return false;
    }
    signal_stop(pid);
    if wait_until_free(host, port, Duration::from_secs(2)) {
        return true;
    }
    signal_kill(pid);
    wait_until_free(host, port, Duration::from_secs(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_broker_file_name_counts() {
        assert!(command_runs_the_broker(
            "/Users/a/.openbrowser/bin/openbrowser-broker --host 127.0.0.1"
        ));
        assert!(command_runs_the_broker("/bin/sh /tmp/x/openbrowser-broker"));
        assert!(command_runs_the_broker(
            "C:\\Users\\a\\OpenBrowser\\bin\\openbrowser-broker.exe --port 8765"
        ));
        assert!(!command_runs_the_broker(
            "/repo/target/debug/build/openbrowser-broker-core/x/openbrowser_broker_core-1a2b"
        ));
        assert!(!command_runs_the_broker(
            "/repo/openbrowser-broker/src/server.rs"
        ));
        assert!(!command_runs_the_broker("vim openbrowser-broker.log"));
        assert!(!command_runs_the_broker(""));
    }

    #[test]
    fn a_foreign_process_is_never_stopped() {
        assert!(!pid_is_openbrowser_broker(std::process::id()));
        assert!(!stop_broker(std::process::id(), "127.0.0.1", 1));
    }

    #[cfg(unix)]
    #[test]
    fn a_broker_command_line_is_found_and_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("openbrowser-broker");
        // Run the fake pathname through sh so no file is executed right after a write (ETXTBSY
        // under a multithreaded test runner) and the command line keeps the broker pathname.
        std::fs::write(&fake, "while true; do sleep 1; done\n").unwrap();
        let mut child = Command::new("/bin/sh").arg(&fake).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        assert!(pid_is_openbrowser_broker(child.id()));
        // Nothing listens on the port, so the wait ends at once and the program has been signalled.
        assert!(stop_broker(child.id(), "127.0.0.1", 1));
        let status = child.wait().unwrap();
        assert!(!status.success());
    }

    #[test]
    fn an_address_nobody_listens_on_is_free() {
        assert!(!tcp_loopback_listening("127.0.0.1", 1));
    }
}
