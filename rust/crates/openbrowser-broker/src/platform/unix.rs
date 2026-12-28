//! macOS and Linux: sessions and process groups, file modes, symbolic links.

use super::{processes, KnownProcess, RecordedTree};
use std::fs::{self, OpenOptions, Permissions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};

/// How long a program may take to end by itself after it was asked to.
const END_LIMIT: Duration = Duration::from_millis(500);

/// A session whose leader is the started program. Its group id is the leader's pid.
#[derive(Debug)]
pub struct ProcessTree {
    pgid: i32,
    leader_started_at_ms: Option<i64>,
    /// Programs it started that left its group.
    escaped: Mutex<Vec<KnownProcess>>,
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
        Ok(Self {
            pgid: pid as i32,
            leader_started_at_ms: processes::started_at_ms(pid),
            escaped: Mutex::default(),
        })
    }

    /// Looks for programs that left the group. Call it while the program runs: once a parent
    /// has ended, the system no longer tells who started its children. True when the list
    /// changed.
    pub fn observe(&self) -> bool {
        let all = processes::all();
        let mut known = self.escaped.lock().unwrap_or_else(|e| e.into_inner());
        let mut escaped = known.clone();
        escaped.retain(KnownProcess::is_running);
        let mut family: Vec<u32> = all
            .iter()
            .filter(|process| process.group == self.pgid)
            .map(|process| process.pid)
            .chain(escaped.iter().map(|process| process.pid))
            .collect();
        let mut at = 0;
        while at < family.len() {
            let parent = family[at];
            at += 1;
            for child in all.iter().filter(|process| process.parent == parent) {
                if family.contains(&child.pid) {
                    continue;
                }
                family.push(child.pid);
                if child.group != self.pgid {
                    escaped.push(KnownProcess {
                        pid: child.pid,
                        started_at_ms: child.started_at_ms,
                    });
                }
            }
        }
        let changed = escaped != *known;
        *known = escaped;
        changed
    }

    pub fn escaped(&self) -> Vec<KnownProcess> {
        let known = self.escaped.lock().unwrap_or_else(|e| e.into_inner());
        known.clone()
    }

    pub fn leader_started_at_ms(&self) -> Option<i64> {
        self.leader_started_at_ms
    }

    /// Asks every program to end, then ends it. True only when none is left.
    pub fn stop(&self) -> bool {
        self.observe();
        let group_gone = kill_process_group_bounded(self.pgid);
        end_known(&self.escaped()) && group_gone
    }

    pub fn pgid(&self) -> Option<i32> {
        Some(self.pgid)
    }
}

/// Ends the programs that an earlier broker process started and recorded. A program that only
/// has the same number is left alone.
pub fn stop_recorded(tree: &RecordedTree) -> bool {
    if tree.started_at_ms < processes::computer_started_at_ms() {
        return true;
    }
    let is_ours = tree.pgid.is_some_and(|pgid| {
        let expected = tree.leader_started_at_ms.unwrap_or(tree.started_at_ms);
        match processes::started_at_ms(pgid as u32) {
            Some(_) => KnownProcess {
                pid: pgid as u32,
                started_at_ms: expected,
            }
            .is_running(),
            // The first program ended. Its number stays taken while its group has members.
            None => true,
        }
    });
    let group_gone = !is_ours || tree.pgid.is_none_or(kill_process_group_bounded);
    end_known(&tree.escaped) && group_gone
}

fn end_known(known: &[KnownProcess]) -> bool {
    for signal in [libc::SIGTERM, libc::SIGKILL] {
        let running = || known.iter().filter(|process| process.is_running());
        for process in running() {
            unsafe { libc::kill(process.pid as i32, signal) };
        }
        let deadline = Instant::now() + END_LIMIT;
        while running().next().is_some() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    !known.iter().any(KnownProcess::is_running)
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

/// Removes access for everyone except the owner from an existing file. Access the owner
/// already lacks stays as it is, so a read-only file stays read-only.
pub fn protect_file(path: &Path) -> io::Result<()> {
    let mode = fs::metadata(path)?.permissions().mode();
    if mode & 0o077 != 0 {
        fs::set_permissions(path, Permissions::from_mode(mode & !0o077))?;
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

    fn started_now(child: &std::process::Child) -> RecordedTree {
        RecordedTree {
            pgid: Some(child.id() as i32),
            started_at_ms: crate::store::now_ms(),
            leader_started_at_ms: processes::started_at_ms(child.id()),
            escaped: Vec::new(),
        }
    }

    #[test]
    fn start_times_come_from_the_clock_of_the_computer() {
        let mut child = spawn_setsid("/bin/sleep", &["30"]);
        let started = processes::started_at_ms(child.id()).unwrap();
        assert!(
            (crate::store::now_ms() - started).abs() < 5_000,
            "{started}"
        );
        assert!(processes::computer_started_at_ms() < started);
        assert!(processes::computer_started_at_ms() > 1_600_000_000_000);
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(processes::started_at_ms(child.id()), None);
    }

    #[test]
    fn a_recorded_program_is_ended_and_another_one_with_its_number_is_not() {
        let mut ours = spawn_setsid("/bin/sleep", &["30"]);
        assert!(stop_recorded(&started_now(&ours)));
        ours.wait().unwrap();

        let mut other = spawn_setsid("/bin/sleep", &["30"]);
        let now = started_now(&other);
        let earlier = crate::store::now_ms() - 60_000;
        for tree in [
            RecordedTree {
                leader_started_at_ms: Some(earlier),
                ..now.clone()
            },
            RecordedTree {
                leader_started_at_ms: None,
                started_at_ms: earlier,
                ..now.clone()
            },
            RecordedTree {
                started_at_ms: 1,
                ..now.clone()
            },
            RecordedTree {
                pgid: None,
                escaped: vec![KnownProcess {
                    pid: other.id(),
                    started_at_ms: earlier,
                }],
                ..now.clone()
            },
        ] {
            assert!(stop_recorded(&tree), "{tree:?}");
            assert!(process_alive(other.id()), "{tree:?}");
        }
        other.kill().unwrap();
        other.wait().unwrap();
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
