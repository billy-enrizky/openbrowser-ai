//! macOS and Linux: sessions and process groups, file modes, symbolic links.

use std::fs::{self, OpenOptions, Permissions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use tokio::process::{Child, Command};

/// A session whose leader is the started program. Its group id is the leader's pid.
#[derive(Debug)]
pub struct ProcessTree {
    pgid: i32,
}

impl ProcessTree {
    pub(super) fn prepare(cmd: &mut Command) {
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    pub(super) fn adopt(child: &Child) -> io::Result<Self> {
        let pid = child
            .id()
            .ok_or_else(|| io::Error::other("the program ended before it could be tracked"))?;
        Ok(Self { pgid: pid as i32 })
    }

    /// Asks the group to end, then ends it. True only when no member is left.
    pub fn stop(&self) -> bool {
        kill_process_group_bounded(self.pgid)
    }

    pub fn pgid(&self) -> Option<i32> {
        Some(self.pgid)
    }
}

/// Stops a program that an earlier broker process started and recorded.
pub fn stop_recorded(pgid: Option<i32>) -> bool {
    pgid.map(kill_process_group_bounded).unwrap_or(true)
}

pub fn recorded_group_alive(pgid: Option<i32>) -> bool {
    pgid.map(process_group_alive).unwrap_or(false)
}

/// The exit code, or the negative signal number for a program ended by a signal.
pub fn exit_code(status: ExitStatus) -> Option<i32> {
    status
        .code()
        .or_else(|| status.signal().map(|signal| -signal))
}

fn process_state_is_dead(state: char) -> bool {
    matches!(state, 'Z' | 'X' | 'x')
}

#[cfg(target_os = "linux")]
fn process_state(pid: u32) -> Option<char> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let close = stat.rfind(')')?;
    stat[close + 1..].split_whitespace().next()?.chars().next()
}

#[cfg(target_os = "macos")]
fn process_state(pid: u32) -> Option<char> {
    let output = std::process::Command::new("/bin/ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .chars()
        .next()
}

#[cfg(target_os = "linux")]
fn process_group_has_live_member(pgid: i32) -> Option<bool> {
    let entries = std::fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some(close) = stat.rfind(')') else {
            continue;
        };
        let mut fields = stat[close + 1..].split_whitespace();
        let state = fields.next().and_then(|value| value.chars().next());
        let _ppid = fields.next();
        let Some(group) = fields.next().and_then(|value| value.parse::<i32>().ok()) else {
            continue;
        };
        if group != pgid {
            continue;
        }
        if let Some(state) = state {
            if !process_state_is_dead(state) {
                return Some(true);
            }
        }
    }
    Some(false)
}

#[cfg(target_os = "macos")]
fn process_group_has_live_member(pgid: i32) -> Option<bool> {
    let output = std::process::Command::new("/bin/ps")
        .args(["-eo", "pgid=,stat="])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(group) = fields.next().and_then(|value| value.parse::<i32>().ok()) else {
            continue;
        };
        if group != pgid {
            continue;
        }
        let stat = fields.next().unwrap_or("");
        if !stat.starts_with('Z') {
            return Some(true);
        }
    }
    Some(false)
}

/// A zombie that has not been reaped yet still answers `kill( ..., 0)`, and
/// macOS answers `EPERM` for a zombie-only group. A group whose members are all
/// zombies is dead: the owned process tree is gone even before `wait` reaps it.
fn process_group_alive(pgid: i32) -> bool {
    if pgid <= 1 {
        return false;
    }
    let rc = unsafe { libc::kill(-pgid, 0) };
    let errno = if rc == 0 {
        0
    } else {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
    };
    if rc != 0 && errno != libc::EPERM {
        return false;
    }
    match process_group_has_live_member(pgid) {
        Some(alive) => alive,
        None => rc == 0 || errno == libc::EPERM,
    }
}

pub fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let rc = unsafe { libc::kill(pid as i32, 0) };
    let errno = if rc == 0 {
        0
    } else {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
    };
    if rc != 0 && errno != libc::EPERM {
        return false;
    }
    match process_state(pid) {
        Some(state) if process_state_is_dead(state) => false,
        Some(_) => true,
        None => rc == 0 || errno == libc::EPERM,
    }
}

fn kill_process_group_bounded(pgid: i32) -> bool {
    if pgid <= 1 {
        return true;
    }
    if !process_group_alive(pgid) {
        return true;
    }
    unsafe {
        libc::kill(-pgid, libc::SIGTERM);
    }
    for _ in 0..10 {
        if !process_group_alive(pgid) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    unsafe {
        libc::kill(-pgid, libc::SIGKILL);
    }
    for _ in 0..10 {
        if !process_group_alive(pgid) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    !process_group_alive(pgid)
}

/// Creates the folder if needed and lets only its owner open it.
pub fn make_private_dir(path: &Path) -> io::Result<()> {
    if !path.exists() {
        fs::create_dir_all(path)?;
    }
    if fs::metadata(path)?.permissions().mode() & 0o077 != 0 {
        fs::set_permissions(path, Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Options that create files only their owner can read.
pub fn private_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.mode(0o600);
    options
}

/// Removes access for everyone except the owner from an existing file.
pub fn protect_file(path: &Path) -> io::Result<()> {
    if fs::metadata(path)?.permissions().mode() & 0o777 != 0o600 {
        fs::set_permissions(path, Permissions::from_mode(0o600))?;
    }
    Ok(())
}

pub fn replace_file(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}

pub fn is_executable(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

pub(super) fn program_file_names(name: &str) -> Vec<String> {
    vec![name.to_string()]
}

/// Folders where agents are commonly installed even when `PATH` does not list them.
pub fn common_program_dirs() -> Vec<PathBuf> {
    ["/opt/homebrew/bin", "/usr/local/bin"]
        .map(PathBuf::from)
        .to_vec()
}

pub fn system_program_dirs() -> Vec<PathBuf> {
    ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
        .map(PathBuf::from)
        .to_vec()
}

pub fn link_dir(target: &Path, link: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

/// Puts a new folder link in place of an older one.
pub fn replace_link(new: &Path, target: &Path) -> io::Result<()> {
    fs::rename(new, target)
}

/// Recreates a symbolic link inside an archive.
pub fn copy_link(target: &Path, link: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

pub fn resident_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } == 0 {
            return usage.ru_maxrss as u64;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = fs::read_to_string("/proc/self/statm") {
            if let Some(pages) = statm
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u64>().ok())
            {
                return pages * 4096;
            }
        }
    }
    0
}

#[cfg(test)]
pub fn make_executable(path: &Path) {
    fs::set_permissions(path, Permissions::from_mode(0o755)).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;

    fn spawn_setsid(program: &str, args: &[&str]) -> std::process::Child {
        let mut cmd = std::process::Command::new(program);
        cmd.args(args);
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        cmd.spawn().expect("spawn setsid child")
    }

    #[test]
    fn zombie_process_group_counts_as_gone_before_reap() {
        let mut child = spawn_setsid("/bin/sh", &["-c", "exit 0"]);
        let pgid = child.id() as i32;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match process_state(child.id()) {
                Some(state) if process_state_is_dead(state) => break,
                _ => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "child did not become a zombie in time"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
        }
        assert!(
            !process_alive(child.id()),
            "zombie leader must not count as alive"
        );
        assert!(
            !process_group_alive(pgid),
            "zombie-only process group must not count as alive"
        );
        let _ = child.wait();
    }

    #[test]
    fn bounded_kill_proves_gone_without_waiting_for_reap() {
        let mut child = spawn_setsid("/bin/sleep", &["30"]);
        let pgid = child.id() as i32;
        assert!(process_alive(child.id()));
        assert!(process_group_alive(pgid));
        assert!(kill_process_group_bounded(pgid));
        let _ = child.wait();
        assert!(!process_group_alive(pgid));
    }
}
