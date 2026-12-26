use openbrowser_native_client::actions::process_start_time;

#[cfg(target_os = "linux")]
fn proc_stat_oracle(pid: u32) -> Option<f64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (_, after_comm) = stat.rsplit_once(')')?;
    let start_ticks: f64 = after_comm.split_whitespace().nth(19)?.parse().ok()?;
    let proc_stat = std::fs::read_to_string("/proc/stat").ok()?;
    let btime: f64 = proc_stat
        .lines()
        .find_map(|line| line.strip_prefix("btime "))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|value| value.parse().ok())?;
    let ticks_per_second = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if ticks_per_second <= 0 {
        return None;
    }
    Some(btime + start_ticks / ticks_per_second as f64)
}

#[test]
fn process_start_time_is_finite_positive_and_stable() {
    let pid = std::process::id();
    let first = process_start_time(pid as i32).expect("process start time");
    let second = process_start_time(pid as i32).expect("process start time");
    println!("process_start_time pid={pid} first={first:.6} second={second:.6}");
    assert!(
        first.is_finite() && first > 0.0,
        "start time {first} is not finite positive"
    );
    assert!(
        (first - second).abs() < 1e-9,
        "start time changed between calls"
    );
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_secs_f64();
    assert!(first <= now + 1.0, "start time {first} is in the future");
}

#[cfg(target_os = "linux")]
#[test]
fn process_start_time_matches_proc_stat_oracle_on_linux() {
    let pid = std::process::id();
    let observed = process_start_time(pid as i32).expect("linux process start time");
    let expected = proc_stat_oracle(pid).expect("proc stat oracle");
    println!("proc_stat_oracle pid={pid} observed={observed:.6} expected={expected:.6}");
    assert!(
        (observed - expected).abs() < 1e-6,
        "observed {observed} does not match proc stat oracle {expected}"
    );
}
