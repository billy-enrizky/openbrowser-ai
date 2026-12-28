//! Finds running programs on macOS and Linux and tells apart two that had the same number.

use super::KnownProcess;

pub(super) struct Process {
    pub pid: u32,
    pub parent: u32,
    pub group: i32,
    pub started_at_ms: i64,
}

/// Two times this close belong to the same program. Linux reports start times from a clock that
/// can move by one second.
const SAME_START_MS: i64 = 2_000;

impl KnownProcess {
    pub(super) fn is_running(&self) -> bool {
        started_at_ms(self.pid)
            .is_some_and(|started| (started - self.started_at_ms).abs() <= SAME_START_MS)
    }
}

/// The start time of a running program. `None` when it has ended.
pub(super) fn started_at_ms(pid: u32) -> Option<i64> {
    read(pid).map(|process| process.started_at_ms)
}

/// Every running program of this user.
pub(super) fn all() -> Vec<Process> {
    pids().into_iter().filter_map(read).collect()
}

#[cfg(target_os = "macos")]
fn pids() -> Vec<u32> {
    let count = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) }.max(0) as usize;
    let mut pids = vec![0i32; count + 64];
    let size = std::mem::size_of_val(pids.as_slice()) as i32;
    let found = unsafe { libc::proc_listallpids(pids.as_mut_ptr().cast(), size) };
    pids.truncate(found.max(0) as usize);
    pids.into_iter().map(|pid| pid as u32).collect()
}

#[cfg(target_os = "macos")]
fn read(pid: u32) -> Option<Process> {
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as i32;
    let read = unsafe {
        libc::proc_pidinfo(
            pid as i32,
            libc::PROC_PIDTBSDINFO,
            0,
            (&raw mut info).cast(),
            size,
        )
    };
    // An ended program that nobody waited for is not listed, so this reads running ones only.
    (read == size).then(|| Process {
        pid,
        parent: info.pbi_ppid,
        group: info.pbi_pgid as i32,
        started_at_ms: (info.pbi_start_tvsec * 1000 + info.pbi_start_tvusec / 1000) as i64,
    })
}

#[cfg(target_os = "macos")]
pub(super) fn computer_started_at_ms() -> i64 {
    let mut time: libc::timeval = unsafe { std::mem::zeroed() };
    let mut size = std::mem::size_of::<libc::timeval>();
    let result = unsafe {
        libc::sysctlbyname(
            c"kern.boottime".as_ptr(),
            (&raw mut time).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    match result {
        0 => time.tv_sec * 1000 + i64::from(time.tv_usec) / 1000,
        _ => 0,
    }
}

#[cfg(target_os = "linux")]
fn pids() -> Vec<u32> {
    let entries = std::fs::read_dir("/proc").into_iter().flatten().flatten();
    entries
        .filter_map(|entry| entry.file_name().to_str()?.parse().ok())
        .collect()
}

#[cfg(target_os = "linux")]
fn read(pid: u32) -> Option<Process> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The program name can hold spaces and brackets, so the fields are read after the last one.
    let fields: Vec<&str> = stat[stat.rfind(')')? + 1..].split_whitespace().collect();
    if matches!(*fields.first()?, "Z" | "X" | "x") {
        return None;
    }
    let ticks: i64 = fields.get(19)?.parse().ok()?;
    let per_second = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1);
    Some(Process {
        pid,
        parent: fields.get(1)?.parse().ok()?,
        group: fields.get(2)?.parse().ok()?,
        started_at_ms: computer_started_at_ms() + ticks * 1000 / per_second,
    })
}

#[cfg(target_os = "linux")]
pub(super) fn computer_started_at_ms() -> i64 {
    let stat = std::fs::read_to_string("/proc/stat").unwrap_or_default();
    stat.lines()
        .find_map(|line| line.strip_prefix("btime ")?.trim().parse::<i64>().ok())
        .map_or(0, |seconds| seconds * 1000)
}
