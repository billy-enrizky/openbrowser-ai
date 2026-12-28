//! Native action engine: launch Chrome over a CDP pipe and execute the
//! recognized action IR with Python-helper-compatible semantics.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::unix::pipe;
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, oneshot, Mutex};

use crate::canonical::canonical_sha256;
use crate::interp::{serde_to_py, PyException, Value as PyValue};
use crate::send_keys::{char_code, char_info, key_info, plan, KeyPlan};

extern "C" {
    fn dup2(oldfd: i32, newfd: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn setsid() -> i32;
}

pub const RECEIPT_SCHEMA: &str = "openbrowser-native-runtime-receipt-v2";
pub const RECEIPT_SCHEMA_V3: &str = "openbrowser-native-runtime-receipt-v3";
pub const SPEC_SCHEMA: &str = "openbrowser-native-spec-v1";
pub const SPEC_SCHEMA_V2: &str = "openbrowser-native-spec-v2";
pub const MARKER_SCHEMA: &str = "openbrowser-native-service-v1";
const DEFAULT_WAIT: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(25);
const DOWNLOAD_POLL: Duration = Duration::from_millis(5);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StealthSpec {
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub window_width: u32,
    pub window_height: u32,
    pub screen_width: u32,
    pub screen_height: u32,
    #[serde(default = "default_scale_factor")]
    pub device_scale_factor: f64,
    #[serde(default = "default_true")]
    pub set_viewport: bool,
    #[serde(default)]
    pub user_agent: Option<String>,
    #[serde(default)]
    pub user_agent_metadata: Option<Value>,
    #[serde(default)]
    pub normalize_notifications: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmulationSpec {
    #[serde(default)]
    pub locale: Option<String>,
    #[serde(default)]
    pub timezone_id: Option<String>,
}

fn default_scale_factor() -> f64 {
    1.0
}

fn default_true() -> bool {
    true
}

fn host_from_url(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next()?;
    let authority = authority.rsplit('@').next()?;
    if let Some(inner) = authority.strip_prefix('[') {
        let end = inner.find(']')?;
        return Some(inner[..end].to_string());
    }
    let host = authority.split(':').next()?;
    if host.is_empty() {
        None
    } else {
        Some(host.to_string())
    }
}

fn ipv4_is_public(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    let [a, b, c, _d] = octets;
    if a == 0 || a == 10 || a == 127 {
        return false;
    }
    if a == 169 && b == 254 {
        return false;
    }
    if a == 172 && (16..=31).contains(&b) {
        return false;
    }
    if a == 192 && b == 168 {
        return false;
    }
    if a == 100 && (64..=127).contains(&b) {
        return false;
    }
    if a >= 224 {
        return false;
    }
    if a == 192 && b == 0 && (c == 0 || c == 2) {
        return false;
    }
    if a == 198 && (b == 18 || b == 19) {
        return false;
    }
    if a == 198 && b == 51 && c == 100 {
        return false;
    }
    if a == 203 && b == 0 && c == 113 {
        return false;
    }
    true
}

fn ipv6_is_public(ip: Ipv6Addr) -> bool {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return ipv4_is_public(mapped);
    }
    if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() {
        return false;
    }
    let segments = ip.segments();
    if (segments[0] & 0xfe00) == 0xfc00 {
        return false;
    }
    if (segments[0] & 0xffc0) == 0xfe80 {
        return false;
    }
    if segments[0] == 0x2001 && segments[1] == 0x0db8 {
        return false;
    }
    true
}

fn ip_is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(value) => ipv4_is_public(value),
        IpAddr::V6(value) => ipv6_is_public(value),
    }
}

fn private_network_policy_error(url: &str) -> String {
    format!("Navigation to {url} blocked by private network policy")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchSpec {
    pub schema: String,
    pub chrome_executable: String,
    pub argv: Vec<String>,
    pub profile_dir: String,
    pub downloads_dir: String,
    pub config_dir: String,
    pub cwd: String,
    pub engine_pin: BTreeMap<String, String>,
    pub ownership_marker: String,
    #[serde(default)]
    pub blank_page: Option<bool>,
    #[serde(default)]
    pub blank_page_policy: Option<String>,
    #[serde(default)]
    pub surface: Option<String>,
    #[serde(default)]
    pub owner_id: Option<String>,
    #[serde(default)]
    pub server_version: Option<String>,
    #[serde(default)]
    pub storage_state: Option<String>,
    #[serde(default)]
    pub stealth: Option<StealthSpec>,
    #[serde(default)]
    pub emulation: Option<EmulationSpec>,
    #[serde(default)]
    pub block_private_networks: bool,
    pub spec_sha256: String,
}

impl LaunchSpec {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|error| format!("read spec: {error}"))?;
        let value: Value =
            serde_json::from_str(&text).map_err(|error| format!("parse spec: {error}"))?;
        let object = value
            .as_object()
            .ok_or_else(|| "spec must be an object".to_string())?;
        let expected = object
            .get("spec_sha256")
            .and_then(|item| item.as_str().map(str::to_string))
            .ok_or_else(|| "spec_sha256 is required".to_string())?;
        let mut unsigned = object.clone();
        unsigned.remove("spec_sha256");
        let computed = canonical_sha256(&Value::Object(unsigned));
        if expected != computed {
            return Err(format!(
                "spec_sha256 mismatch: expected {expected}, computed {computed}"
            ));
        }
        let spec: LaunchSpec =
            serde_json::from_value(value).map_err(|error| format!("parse spec fields: {error}"))?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SPEC_SCHEMA && self.schema != SPEC_SCHEMA_V2 {
            return Err(format!("unexpected spec schema: {}", self.schema));
        }
        let surface = self.surface.as_deref().unwrap_or("cli");
        if !matches!(surface, "cli" | "mcp") {
            return Err(format!("unsupported spec surface: {surface}"));
        }
        if self.schema == SPEC_SCHEMA_V2 {
            if surface == "mcp" {
                if self.owner_id.as_deref().unwrap_or("").len() < 8 {
                    return Err("spec v2 mcp surface requires owner_id".to_string());
                }
                if self.server_version.as_deref().unwrap_or("").is_empty() {
                    return Err("spec v2 mcp surface requires server_version".to_string());
                }
                let owner = self.owner_id.as_deref().unwrap_or("");
                let expected_suffix = format!("/profiles/mcp-{owner}");
                if !self.profile_dir.ends_with(&expected_suffix) {
                    return Err(format!(
                        "spec v2 mcp profile_dir must end with {expected_suffix}"
                    ));
                }
                let expected_marker = format!("--openbrowser-instance-id={owner}");
                if self.ownership_marker != expected_marker {
                    return Err(
                        "spec v2 mcp ownership_marker must equal --openbrowser-instance-id=<owner_id>"
                            .to_string(),
                    );
                }
            }
        } else if self.surface.is_some() || self.owner_id.is_some() || self.server_version.is_some()
        {
            return Err("surface/owner_id/server_version require spec v2".to_string());
        }
        for (name, value) in [
            ("chrome_executable", &self.chrome_executable),
            ("profile_dir", &self.profile_dir),
            ("downloads_dir", &self.downloads_dir),
            ("config_dir", &self.config_dir),
            ("cwd", &self.cwd),
        ] {
            if value.trim().is_empty() {
                return Err(format!("{name} is required"));
            }
        }
        if !Path::new(&self.chrome_executable).is_file() {
            return Err("chrome_executable does not exist".to_string());
        }
        if self.argv.is_empty() {
            return Err("argv is required".to_string());
        }
        if self.engine_pin.is_empty() {
            return Err("engine_pin is required".to_string());
        }
        if let Some(emulation) = &self.emulation {
            if emulation
                .locale
                .as_deref()
                .is_some_and(|value| value.trim().is_empty())
            {
                return Err("emulation locale must be non-empty".to_string());
            }
            if emulation
                .timezone_id
                .as_deref()
                .is_some_and(|value| value.trim().is_empty())
            {
                return Err("emulation timezone_id must be non-empty".to_string());
            }
        }
        if let Some(stealth) = &self.stealth {
            if stealth.viewport_width == 0
                || stealth.viewport_height == 0
                || stealth.window_width == 0
                || stealth.window_height == 0
                || stealth.screen_width == 0
                || stealth.screen_height == 0
            {
                return Err("stealth geometry dimensions must be positive".to_string());
            }
            if !stealth.device_scale_factor.is_finite() || stealth.device_scale_factor <= 0.0 {
                return Err("stealth device_scale_factor must be positive and finite".to_string());
            }
            if stealth.window_height <= stealth.viewport_height
                || stealth.screen_height <= stealth.window_height
            {
                return Err(
                    "stealth geometry must nest viewport inside window inside screen".to_string(),
                );
            }
        }
        let marker_value = self
            .ownership_marker
            .strip_prefix("--openbrowser-instance-id=")
            .unwrap_or("");
        if marker_value.len() < 8 {
            return Err("ownership_marker must be --openbrowser-instance-id=<id>".to_string());
        }
        if let Some(pinned) = self.engine_pin.get("CHROME_BIN") {
            if pinned != &self.chrome_executable {
                return Err(
                    "chrome_executable does not match the CHROME_BIN engine pin".to_string()
                );
            }
        }
        for (name, expected) in &self.engine_pin {
            match std::env::var(name) {
                Ok(actual) if &actual == expected => {}
                Ok(actual) => {
                    return Err(format!(
                        "engine pin mismatch for {name}: expected {expected}, found {actual}"
                    ))
                }
                Err(_) => return Err(format!("engine pin {name} is not set")),
            }
        }
        let mut user_data_dir = None;
        let mut positional = 0;
        let mut mock_keychain = false;
        for argument in &self.argv {
            if argument.starts_with("--remote-debugging-port")
                || argument.starts_with("--remote-debugging-pipe")
            {
                return Err("spec argv must not carry a debugging flag".to_string());
            }
            if argument.starts_with("--openbrowser-instance-id=") {
                return Err("spec argv must not carry an ownership marker".to_string());
            }
            if let Some(value) = argument.strip_prefix("--user-data-dir=") {
                user_data_dir = Some(value.to_string());
            }
            if argument == "--use-mock-keychain" {
                mock_keychain = true;
            }
            if !argument.starts_with('-') {
                positional += 1;
            }
        }
        if !mock_keychain {
            return Err("argv must request --use-mock-keychain".to_string());
        }
        let expected_profile = canonical_path(&self.profile_dir)?;
        match user_data_dir {
            Some(value) => {
                let actual = canonical_path(&value)?;
                if actual != expected_profile {
                    return Err("profile_dir does not match argv --user-data-dir".to_string());
                }
            }
            None => return Err("argv must include --user-data-dir".to_string()),
        }
        if self.blank_page.is_some() && self.blank_page_policy.is_some() {
            return Err("blank_page and blank_page_policy are mutually exclusive".to_string());
        }
        let policy = self.policy();
        if !matches!(policy.as_str(), "pristine" | "always" | "never") {
            return Err(format!("unsupported blank_page_policy: {policy}"));
        }
        if policy != "never" && positional > 0 {
            return Err(format!(
                "argv must not carry a positional URL when blank_page_policy is {policy}"
            ));
        }
        Ok(())
    }

    pub fn policy(&self) -> String {
        match &self.blank_page_policy {
            Some(policy) => policy.clone(),
            None => match self.blank_page {
                Some(true) => "pristine".to_string(),
                _ => "never".to_string(),
            },
        }
    }

    pub fn marker_file(&self, socket: &Path) -> PathBuf {
        marker_path(socket)
    }

    pub fn service_marker(&self, socket: &Path) -> Value {
        json!({
            "schema": MARKER_SCHEMA,
            "pid": std::process::id(),
            "created_at": created_at_secs(),
            "owner_start_time": process_start_time(std::process::id() as i32)
                .unwrap_or_else(created_at_secs),
            "binary_sha256": binary_sha256(),
            "spec_sha256": self.spec_sha256,
            "socket": socket.to_string_lossy(),
        })
    }
}

pub fn canonical_path(value: &str) -> Result<String, String> {
    let path = Path::new(value);
    if !path.is_absolute() {
        return Err(format!("path must be absolute: {value}"));
    }
    if let Ok(resolved) = path.canonicalize() {
        return Ok(resolved.to_string_lossy().to_string());
    }
    // Resolve through the nearest existing ancestor so a not-yet-created
    // leaf compares equal to its canonical spelling.
    let mut tail: Vec<String> = Vec::new();
    let mut current = path.to_path_buf();
    loop {
        if let Ok(resolved) = current.canonicalize() {
            let mut result = resolved;
            for part in tail.iter().rev() {
                result.push(part);
            }
            return Ok(result.to_string_lossy().to_string());
        }
        match (current.file_name(), current.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name.to_string_lossy().to_string());
                current = parent.to_path_buf();
            }
            _ => return Ok(value.to_string()),
        }
    }
}

#[cfg(target_os = "macos")]
pub fn process_start_time(pid: i32) -> Option<f64> {
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>();
    let rc = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTBSDINFO,
            0,
            &mut info as *mut _ as *mut libc::c_void,
            size as libc::c_int,
        )
    };
    if rc == size as libc::c_int {
        Some(info.pbi_start_tvsec as f64 + info.pbi_start_tvusec as f64 / 1_000_000.0)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub fn process_start_time(pid: i32) -> Option<f64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let boot_time = std::fs::read_to_string("/proc/stat")
        .ok()
        .and_then(|text| parse_proc_stat_btime(&text))?;
    let clock_ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if clock_ticks <= 0 {
        return None;
    }
    linux_process_start_time(&stat, boot_time, clock_ticks as f64)
}

/// Parse field 22 (`starttime`, in clock ticks since boot) from a `/proc/<pid>/stat` line.
pub fn parse_proc_stat_start_ticks(stat: &str) -> Option<f64> {
    // `comm` (field 2) may contain spaces and parentheses, so split after its last ')'.
    // Field 3 (state) follows, which puts field 22 at token index 19.
    let (_, after_comm) = stat.rsplit_once(')')?;
    after_comm
        .split_whitespace()
        .nth(19)
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
}

/// Parse the `btime` line (boot time in seconds since the Unix epoch) from `/proc/stat`.
pub fn parse_proc_stat_btime(proc_stat: &str) -> Option<f64> {
    proc_stat
        .lines()
        .find_map(|line| line.strip_prefix("btime "))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
}

/// Combine a `/proc/<pid>/stat` starttime with the boot time and clock tick rate.
pub fn linux_process_start_time(
    stat: &str,
    boot_time_secs: f64,
    clock_ticks_per_second: f64,
) -> Option<f64> {
    if !boot_time_secs.is_finite()
        || boot_time_secs <= 0.0
        || !clock_ticks_per_second.is_finite()
        || clock_ticks_per_second <= 0.0
    {
        return None;
    }
    let start_ticks = parse_proc_stat_start_ticks(stat)?;
    let start = boot_time_secs + start_ticks / clock_ticks_per_second;
    (start.is_finite() && start > 0.0).then_some(start)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn process_start_time(pid: i32) -> Option<f64> {
    let _ = pid;
    None
}

pub fn marker_path(socket: &Path) -> PathBuf {
    let name = socket
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "daemon.sock".to_string());
    let stem = name.rsplit_once('.').map(|(stem, _)| stem).unwrap_or(&name);
    socket
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{stem}.native.json"))
}

pub fn created_at_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

pub struct ProfileLease {
    profile_dir: PathBuf,
    instance_id: String,
    metadata_path: PathBuf,
    handle: Option<std::fs::File>,
    pristine: bool,
}

impl ProfileLease {
    pub fn acquire(profile_dir: &str, ownership_marker: &str) -> Result<ProfileLease, String> {
        let instance_id = ownership_marker
            .trim_start_matches("--openbrowser-instance-id=")
            .to_string();
        let directory = PathBuf::from(profile_dir);
        std::fs::create_dir_all(&directory).map_err(|error| format!("profile dir: {error}"))?;
        let lock_path = directory.join(".openbrowser-profile.lock");
        let metadata_path = directory.join(".openbrowser-profile.json");
        let handle = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|error| format!("profile lock: {error}"))?;
        let rc = unsafe { libc::flock(handle.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(format!(
                "Browser profile already in use: {}",
                canonical_path(profile_dir).unwrap_or_else(|_| profile_dir.to_string())
            ));
        }
        if let Ok(text) = std::fs::read_to_string(&metadata_path) {
            if let Ok(metadata) = serde_json::from_str::<Value>(&text) {
                let pid = metadata
                    .get("owner_pid")
                    .and_then(|item| item.as_i64())
                    .unwrap_or(0) as i32;
                let recorded = metadata
                    .get("owner_start_time")
                    .and_then(|item| item.as_f64());
                let alive = pid > 0 && unsafe { libc::kill(pid, 0) } == 0;
                let same_start = recorded
                    .zip(process_start_time(pid))
                    .map(|(left, right)| (left - right).abs() < 1e-6)
                    .unwrap_or(false);
                let same_instance = metadata.get("instance_id").and_then(|item| item.as_str())
                    == Some(instance_id.as_str());
                if alive && same_start && !same_instance {
                    unsafe { libc::flock(handle.as_raw_fd(), libc::LOCK_UN) };
                    return Err(format!(
                        "Browser profile already in use: {}",
                        canonical_path(profile_dir).unwrap_or_else(|_| profile_dir.to_string())
                    ));
                }
            }
        }
        let mut pristine = true;
        if let Ok(entries) = std::fs::read_dir(&directory) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name == ".openbrowser-profile.lock" || name == ".openbrowser-profile.json" {
                    continue;
                }
                if name == "storage_state.json" {
                    if let Ok(data) = std::fs::read(entry.path()) {
                        if data.len() <= 4096 {
                            if let Ok(value) = serde_json::from_slice::<Value>(&data) {
                                let empty = |key: &str| {
                                    value
                                        .get(key)
                                        .and_then(|item| item.as_array())
                                        .map(|items| items.is_empty())
                                        .unwrap_or(false)
                                };
                                if empty("cookies") && empty("origins") {
                                    continue;
                                }
                            }
                        }
                    }
                }
                pristine = false;
                break;
            }
        }
        let lease = ProfileLease {
            profile_dir: directory,
            instance_id,
            metadata_path,
            handle: Some(handle),
            pristine,
        };
        lease.write_metadata(None, pristine)?;
        Ok(lease)
    }

    pub fn is_pristine(&self) -> bool {
        self.pristine
    }

    fn write_metadata(&self, browser: Option<Value>, pristine: bool) -> Result<(), String> {
        let directory = canonical_path(&self.profile_dir.to_string_lossy())
            .unwrap_or_else(|_| self.profile_dir.to_string_lossy().to_string());
        let metadata = json!({
            "schema_version": 1,
            "profile_dir": directory,
            "instance_id": self.instance_id,
            "owner_pid": std::process::id(),
            "owner_start_time": process_start_time(std::process::id() as i32).unwrap_or_else(created_at_secs),
            "pristine": pristine,
            "browser": browser,
        });
        let text = serde_json::to_string(&metadata).map_err(|error| error.to_string())?;
        let temporary = self
            .metadata_path
            .with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&temporary, text).map_err(|error| format!("profile metadata: {error}"))?;
        std::fs::rename(&temporary, &self.metadata_path)
            .map_err(|error| format!("profile metadata rename: {error}"))?;
        Ok(())
    }

    pub fn record_browser(
        &self,
        pid: u32,
        executable: &str,
        ownership_marker: &str,
    ) -> Result<(), String> {
        let created = process_start_time(pid as i32).unwrap_or_else(created_at_secs);
        self.write_metadata(
            Some(json!({
                "pid": pid,
                "create_time": created,
                "ownership_marker": ownership_marker,
                "executable": executable,
                "cdp_port": Value::Null,
                "transport": "pipe",
            })),
            false,
        )
    }

    pub fn release(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        if let Ok(text) = std::fs::read_to_string(&self.metadata_path) {
            if let Ok(metadata) = serde_json::from_str::<Value>(&text) {
                let ours = metadata.get("owner_pid").and_then(|item| item.as_i64())
                    == Some(std::process::id() as i64)
                    && metadata.get("instance_id").and_then(|item| item.as_str())
                        == Some(self.instance_id.as_str());
                if ours {
                    let _ = std::fs::remove_file(&self.metadata_path);
                }
            }
        }
        unsafe {
            libc::flock(handle.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>;

struct Cdp {
    writer: Mutex<pipe::Sender>,
    pending: Pending,
    next_id: AtomicU64,
    events: broadcast::Sender<Value>,
}

impl Cdp {
    fn subscribe(&self) -> broadcast::Receiver<Value> {
        self.events.subscribe()
    }

    async fn send(
        &self,
        method: &str,
        params: Value,
        session_id: Option<&str>,
    ) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let mut message = json!({"id": id, "method": method, "params": params});
        if let Some(session) = session_id {
            message["sessionId"] = json!(session);
        }
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);
        {
            let mut writer = self.writer.lock().await;
            writer
                .write_all(message.to_string().as_bytes())
                .await
                .map_err(|error| error.to_string())?;
            writer
                .write_all(b"\0")
                .await
                .map_err(|error| error.to_string())?;
            if std::env::var_os("OPENBROWSER_NATIVE_DEBUG").is_some() {
                eprintln!("cdp -> {method} id={id}");
            }
        }
        match tokio::time::timeout(Duration::from_secs(60), rx).await {
            Ok(Ok(Ok(result))) => Ok(result),
            Ok(Ok(Err(error))) => Err(error),
            Ok(Err(_)) => Err("CDP response channel closed".to_string()),
            Err(_) => Err(format!("CDP command timed out: {method}")),
        }
    }

    async fn evaluate(&self, session: &str, expression: &str) -> Result<Value, String> {
        let result = self
            .send(
                "Runtime.evaluate",
                json!({"expression": expression, "returnByValue": true, "awaitPromise": true}),
                Some(session),
            )
            .await?;
        if let Some(details) = result.get("exceptionDetails") {
            return Err(format!("JS exception: {details}"));
        }
        Ok(result
            .get("result")
            .and_then(|item| item.get("value"))
            .cloned()
            .unwrap_or(Value::Null))
    }
}

#[derive(Debug, Default)]
struct StealthState {
    applied: bool,
    error: Option<String>,
    targets: HashSet<String>,
    emulation_applied: bool,
    emulation_error: Option<String>,
}

impl StealthState {
    fn record(&mut self, target_id: &str, result: Result<(), String>) {
        match result {
            Ok(()) => {
                self.targets.insert(target_id.to_string());
            }
            Err(error) => {
                self.error = Some(format!("target {target_id}: {error}"));
            }
        }
    }

    fn receipt_applied(&self) -> bool {
        self.applied && self.error.is_none()
    }

    fn emulation_receipt_applied(&self) -> bool {
        self.emulation_applied && self.emulation_error.is_none()
    }
}

pub struct Browser {
    spec: LaunchSpec,
    cdp: Cdp,
    child: Option<Child>,
    session: String,
    target_id: String,
    lease: Option<ProfileLease>,
    download_events: Arc<Mutex<Vec<Value>>>,
    argv_sha256: String,
    argv_template_sha256: String,
    blank_page_policy: String,
    blank_page_appended: bool,
    profile_pristine: bool,
    pid: Option<u32>,
    start_time: Option<f64>,
    executable_sha256: String,
    sessions: std::sync::Mutex<HashMap<String, String>>,
    stealth: std::sync::Mutex<StealthState>,
    pointer: std::sync::Mutex<(f64, f64)>,
}

impl Browser {
    fn pointer_position(&self) -> (f64, f64) {
        *self
            .pointer
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    fn set_pointer_position(&self, position: (f64, f64)) {
        *self
            .pointer
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = position;
    }

    pub async fn launch(spec: &LaunchSpec) -> Result<Browser, String> {
        spec.validate()?;
        std::fs::create_dir_all(&spec.profile_dir)
            .map_err(|error| format!("profile dir: {error}"))?;
        std::fs::create_dir_all(&spec.downloads_dir)
            .map_err(|error| format!("downloads dir: {error}"))?;
        let mut lease = ProfileLease::acquire(&spec.profile_dir, &spec.ownership_marker)?;

        let (cmd_tx, cmd_rx) = pipe::pipe().map_err(|error| format!("command pipe: {error}"))?;
        let (resp_tx, resp_rx) = pipe::pipe().map_err(|error| format!("response pipe: {error}"))?;
        let cmd_fd = cmd_rx.as_raw_fd();
        let resp_fd = resp_tx.as_raw_fd();

        let profile_pristine = lease.is_pristine();
        let blank_page_policy = spec.policy();
        let blank_page_appended = match blank_page_policy.as_str() {
            "always" => true,
            "never" => false,
            _ => profile_pristine,
        };
        let mut args = spec.argv.clone();
        args.push(spec.ownership_marker.clone());
        if blank_page_appended {
            args.push("about:blank".to_string());
        }
        args.push("--remote-debugging-pipe".to_string());
        let (argv_sha256, argv_template_sha256) = argv_hashes(&args);
        // The executable digest is only needed for the launch receipt. Start
        // hashing on the blocking pool now so it overlaps Chrome startup.
        let hash_task = spawn_executable_hash(&spec.chrome_executable, &spec.config_dir);
        let log_path = Path::new(&spec.config_dir).join("native-chrome.log");
        let _ = std::fs::create_dir_all(&spec.config_dir);
        let log =
            std::fs::File::create(&log_path).map_err(|error| format!("chrome log: {error}"))?;
        let log_err = log
            .try_clone()
            .map_err(|error| format!("chrome log clone: {error}"))?;

        let mut command = Command::new(&spec.chrome_executable);
        command
            .args(&args)
            .current_dir(&spec.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log_err));
        unsafe {
            command.pre_exec(move || {
                if setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // Move the pipe ends above the descriptors Chrome expects, so
                // dup2 always allocates a new descriptor and clears CLOEXEC.
                let cmd_high = fcntl(cmd_fd, libc::F_DUPFD, 10);
                if cmd_high < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                let resp_high = fcntl(resp_fd, libc::F_DUPFD, 10);
                if resp_high < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if dup2(cmd_high, 3) < 0 || dup2(resp_high, 4) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // Chrome reads fd 3 with blocking semantics; dup2 preserves the
                // O_NONBLOCK flag of tokio's pipe ends, and the resulting EAGAIN
                // makes Chrome close the pipe. The two pipe ends have separate
                // open file descriptions, so this does not affect the parent.
                if fcntl(3, libc::F_SETFL, 0) < 0 || fcntl(4, libc::F_SETFL, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if std::env::var_os("OPENBROWSER_NATIVE_DEBUG").is_some() {
                    let flags3 = fcntl(3, libc::F_GETFD);
                    let flags4 = fcntl(4, libc::F_GETFD);
                    let message = format!(
                        "native child fds: cmd_fd={cmd_fd} resp_fd={resp_fd} high3={cmd_high} high4={resp_high} flags3={flags3} flags4={flags4} cloexec={}\n",
                        libc::FD_CLOEXEC
                    );
                    libc::write(2, message.as_ptr() as *const libc::c_void, message.len());
                }
                for fd in 5..256 {
                    close(fd);
                }
                Ok(())
            });
        }
        let child = command
            .spawn()
            .map_err(|error| format!("spawn chrome: {error}"))?;
        if let Some(pid) = child.id() {
            if let Err(error) =
                lease.record_browser(pid, &spec.chrome_executable, &spec.ownership_marker)
            {
                let mut child = child;
                let _ = child.kill().await;
                lease.release();
                return Err(error);
            }
        }
        drop(cmd_rx);
        drop(resp_tx);

        let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
        let pending_reader = pending.clone();
        let (events, _) = broadcast::channel::<Value>(256);
        let events_reader = events.clone();
        let download_events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let download_reader = download_events.clone();
        tokio::spawn(async move {
            let mut reader = resp_rx;
            let mut buffer: Vec<u8> = Vec::with_capacity(64 * 1024);
            let mut chunk = [0u8; 64 * 1024];
            loop {
                match reader.read(&mut chunk).await {
                    Ok(0) => {
                        if std::env::var_os("OPENBROWSER_NATIVE_DEBUG").is_some() {
                            eprintln!("cdp reader EOF");
                        }
                        break;
                    }
                    Ok(count) => {
                        if std::env::var_os("OPENBROWSER_NATIVE_DEBUG").is_some() {
                            eprintln!(
                                "cdp <- {count} bytes: {}",
                                String::from_utf8_lossy(&chunk[..count.min(200)])
                            );
                        }
                        buffer.extend_from_slice(&chunk[..count]);
                        while let Some(index) = buffer.iter().position(|byte| *byte == 0) {
                            let raw: Vec<u8> = buffer.drain(..=index).collect();
                            let text = String::from_utf8_lossy(&raw[..raw.len() - 1]);
                            let Ok(value) = serde_json::from_str::<Value>(&text) else {
                                continue;
                            };
                            if let Some(id) = value.get("id").and_then(|item| item.as_u64()) {
                                if let Some(tx) = pending_reader.lock().await.remove(&id) {
                                    if let Some(error) = value.get("error") {
                                        let _ = tx.send(Err(error.to_string()));
                                    } else {
                                        let _ = tx.send(Ok(value
                                            .get("result")
                                            .cloned()
                                            .unwrap_or(Value::Null)));
                                    }
                                }
                            } else if let Some(method) =
                                value.get("method").and_then(|item| item.as_str())
                            {
                                if method.starts_with("Browser.download") {
                                    download_reader.lock().await.push(value.clone());
                                }
                                let _ = events_reader.send(value);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let mut guard = pending_reader.lock().await;
            for (_, tx) in guard.drain() {
                let _ = tx.send(Err("Chrome pipe closed".to_string()));
            }
        });

        let cdp = Cdp {
            writer: Mutex::new(cmd_tx),
            pending,
            next_id: AtomicU64::new(1),
            events,
        };
        let (target_id, session) = attach_page(&cdp).await?;
        let (emulation_applied, emulation_error) = match &spec.emulation {
            Some(emulation) => match apply_emulation(&cdp, &session, emulation).await {
                Ok(()) => (true, None),
                Err(error) => (false, Some(error)),
            },
            None => (false, None),
        };
        let locale = spec
            .emulation
            .as_ref()
            .and_then(|emulation| emulation.locale.as_deref());
        let (stealth_applied, stealth_error) = match &spec.stealth {
            Some(stealth) => match apply_stealth(&cdp, &target_id, &session, stealth, locale).await
            {
                Ok(()) => (true, None),
                Err(error) => (false, Some(error)),
            },
            None => (false, None),
        };
        let mut sessions = HashMap::new();
        sessions.insert(target_id.clone(), session.clone());
        let mut stealth_targets = HashSet::new();
        if stealth_applied {
            stealth_targets.insert(target_id.clone());
        }
        let pid = child.id();
        let start_time = pid.and_then(|pid| process_start_time(pid as i32));
        let executable_sha256 = match hash_task.await {
            Ok(digest) => digest,
            Err(_) => executable_sha256(&spec.chrome_executable, &spec.config_dir),
        };
        let browser = Browser {
            spec: spec.clone(),
            cdp,
            child: Some(child),
            session,
            target_id,
            lease: Some(lease),
            download_events,
            argv_sha256,
            argv_template_sha256,
            blank_page_policy,
            blank_page_appended,
            profile_pristine,
            pid,
            start_time,
            executable_sha256,
            sessions: std::sync::Mutex::new(sessions),
            stealth: std::sync::Mutex::new(StealthState {
                applied: stealth_applied,
                error: stealth_error,
                targets: stealth_targets,
                emulation_applied,
                emulation_error,
            }),
            pointer: std::sync::Mutex::new((10.0, 10.0)),
        };
        if let Some(storage_state) = &spec.storage_state {
            apply_storage_state(&browser.cdp, storage_state).await;
        }
        browser
            .cdp
            .send(
                "Browser.setDownloadBehavior",
                json!({
                    "behavior": "allow",
                    "downloadPath": spec.downloads_dir,
                    "eventsEnabled": true
                }),
                None,
            )
            .await?;
        Ok(browser)
    }

    pub async fn current_url(&self) -> Option<String> {
        self.cdp
            .evaluate(&self.session, "location.href")
            .await
            .ok()
            .and_then(|value| value.as_str().map(str::to_string))
    }

    pub fn chrome_pid(&self) -> Option<u32> {
        self.child.as_ref().and_then(|child| child.id())
    }

    async fn ensure_navigation_allowed(&self, url: &str) -> Result<(), String> {
        if !self.spec.block_private_networks {
            return Ok(());
        }
        let Some(host) = host_from_url(url) else {
            return Ok(());
        };
        if let Ok(ip) = host.parse::<IpAddr>() {
            return if ip_is_public(ip) {
                Ok(())
            } else {
                Err(private_network_policy_error(url))
            };
        }
        let lookup_host = host.clone();
        let lookup = tokio::time::timeout(
            Duration::from_secs(3),
            tokio::task::spawn_blocking(move || {
                (lookup_host.as_str(), 0u16)
                    .to_socket_addrs()
                    .map(|items| items.map(|address| address.ip()).collect::<Vec<_>>())
            }),
        )
        .await;
        match lookup {
            Ok(Ok(Ok(addresses)))
                if !addresses.is_empty() && addresses.iter().all(|ip| ip_is_public(*ip)) =>
            {
                Ok(())
            }
            _ => Err(private_network_policy_error(url)),
        }
    }

    async fn navigate(&self, url: &str) -> Result<(), String> {
        self.ensure_navigation_allowed(url).await?;
        let mut events = self.cdp.subscribe();
        let result = self
            .cdp
            .send("Page.navigate", json!({"url": url}), Some(&self.session))
            .await?;
        if let Some(error) = result.get("errorText").and_then(|item| item.as_str()) {
            return Err(format!("navigation error: {error}"));
        }
        let deadline = Instant::now() + DEFAULT_WAIT;
        loop {
            if Instant::now() >= deadline {
                return Err(format!("navigation timeout: {url}"));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            tokio::select! {
                event = events.recv() => {
                    match event {
                        Ok(value) => {
                            let method = value.get("method").and_then(|item| item.as_str()).unwrap_or("");
                            if method == "Page.loadEventFired" {
                                let session = value.get("sessionId").and_then(|item| item.as_str());
                                if session.is_none() || session == Some(self.session.as_str()) {
                                    return Ok(());
                                }
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {}
                        Err(_) => return Err("CDP event stream closed".to_string()),
                    }
                }
                _ = tokio::time::sleep(remaining.min(POLL)) => {
                    let ready = self.cdp.evaluate(&self.session, "document.readyState == 'complete' && location.href.length > 0").await.unwrap_or(Value::Bool(false));
                    if ready.as_bool() == Some(true) {
                        return Ok(());
                    }
                }
            }
        }
    }

    async fn export_storage_state(&self, path: &str) -> Result<(), String> {
        let result = self.cdp.send("Storage.getCookies", json!({}), None).await?;
        let cookies = result
            .get("cookies")
            .and_then(|item| item.as_array())
            .cloned()
            .unwrap_or_default();
        let converted: Vec<Value> = cookies
            .into_iter()
            .map(|cookie| {
                json!({
                    "name": cookie.get("name").cloned().unwrap_or(Value::String(String::new())),
                    "value": cookie.get("value").cloned().unwrap_or(Value::String(String::new())),
                    "domain": cookie.get("domain").cloned().unwrap_or(Value::String(String::new())),
                    "path": cookie.get("path").cloned().unwrap_or(Value::String("/".to_string())),
                    "expires": cookie.get("expires").cloned().unwrap_or(json!(-1)),
                    "httpOnly": cookie.get("httpOnly").cloned().unwrap_or(json!(false)),
                    "secure": cookie.get("secure").cloned().unwrap_or(json!(false)),
                    "sameSite": cookie.get("sameSite").cloned().unwrap_or(json!("Lax")),
                })
            })
            .collect();
        let state = json!({"cookies": converted, "origins": []});
        let path = PathBuf::from(path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("storage state dir: {error}"))?;
        }
        let text = serde_json::to_string_pretty(&state).map_err(|error| error.to_string())?;
        std::fs::write(&path, text).map_err(|error| format!("storage state write: {error}"))?;
        Ok(())
    }

    pub async fn close(&mut self) {
        let _ = self.cdp.send("Browser.close", json!({}), None).await;
        if let Some(mut child) = self.child.take() {
            let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
            if child.try_wait().ok().flatten().is_none() {
                let pid = child.id().unwrap_or(0) as i32;
                if pid > 0 {
                    // The browser owns its own session; signal the group first.
                    unsafe {
                        libc::kill(-pid, libc::SIGTERM);
                    }
                }
                let _ = child.kill().await;
            }
        }
        if let Some(mut lease) = self.lease.take() {
            lease.release();
        }
    }
}

struct DownloadWaiter {
    baseline: HashMap<String, (u64, f64)>,
    timeout: Duration,
    armed: Instant,
    requested_at: f64,
    event_index: usize,
    receiver: tokio::sync::broadcast::Receiver<Value>,
}

fn download_baseline(directory: &str) -> HashMap<String, (u64, f64)> {
    let mut baseline = HashMap::new();
    if let Ok(entries) = std::fs::read_dir(directory) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Ok(metadata) = entry.metadata() {
                let modified = metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|duration| duration.as_secs_f64())
                    .unwrap_or(0.0);
                baseline.insert(name, (metadata.len(), modified));
            }
        }
    }
    baseline
}

async fn wait_download(directory: &str, waiter: &mut DownloadWaiter) -> Result<Value, String> {
    let deadline = waiter.armed + waiter.timeout;
    let mut last_size: HashMap<String, u64> = HashMap::new();
    let mut completed = false;
    loop {
        if Instant::now() >= deadline {
            return Err("download timeout".to_string());
        }
        if let Ok(entries) = std::fs::read_dir(directory) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.ends_with(".crdownload") {
                    continue;
                }
                let Ok(metadata) = entry.metadata() else {
                    continue;
                };
                if !metadata.is_file() || metadata.len() == 0 {
                    continue;
                }
                let modified = metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|duration| duration.as_secs_f64())
                    .unwrap_or(0.0);
                let previous = waiter.baseline.get(&name);
                let is_new = previous
                    .map(|(size, mtime)| {
                        *size != metadata.len() || (*mtime - modified).abs() > 1e-6
                    })
                    .unwrap_or(true);
                if !is_new {
                    continue;
                }
                if completed || last_size.get(&name) == Some(&metadata.len()) {
                    return Ok(json!({
                        "path": entry.path().to_string_lossy(),
                        "file_name": name,
                        "file_size": metadata.len(),
                        "phase": "completed",
                    }));
                }
                last_size.insert(name, metadata.len());
            }
        }
        tokio::select! {
            event = waiter.receiver.recv() => {
                if let Ok(value) = event {
                    if value
                        .get("method")
                        .and_then(|item| item.as_str())
                        == Some("Browser.downloadProgress")
                        && value
                            .get("params")
                            .and_then(|item| item.get("state"))
                            .and_then(|item| item.as_str())
                            == Some("completed")
                    {
                        completed = true;
                    }
                }
            }
            _ = tokio::time::sleep(DOWNLOAD_POLL) => {}
        }
    }
}

async fn apply_storage_state(cdp: &Cdp, path: &str) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let Ok(value) = serde_json::from_str::<Value>(&text) else {
        return;
    };
    if let Some(cookies) = value.get("cookies").and_then(|item| item.as_array()) {
        if !cookies.is_empty() {
            let _ = cdp
                .send("Storage.setCookies", json!({"cookies": cookies}), None)
                .await;
        }
    }
    if let Some(origins) = value.get("origins").and_then(|item| item.as_array()) {
        let _ = cdp.send("DOMStorage.enable", json!({}), None).await;
        for origin in origins {
            let Some(name) = origin.get("origin").and_then(|item| item.as_str()) else {
                continue;
            };
            let Some(items) = origin.get("localStorage").and_then(|item| item.as_array()) else {
                continue;
            };
            for item in items {
                let key = item
                    .get("name")
                    .and_then(|value| value.as_str())
                    .unwrap_or("");
                let value = item
                    .get("value")
                    .and_then(|value| value.as_str())
                    .unwrap_or("");
                let _ = cdp
                    .send(
                        "DOMStorage.setDOMStorageItem",
                        json!({
                            "storageId": {"securityOrigin": name, "isLocalStorage": true},
                            "key": key,
                            "value": value,
                        }),
                        None,
                    )
                    .await;
            }
        }
    }
}

async fn apply_stealth(
    cdp: &Cdp,
    target_id: &str,
    session: &str,
    stealth: &StealthSpec,
    locale: Option<&str>,
) -> Result<(), String> {
    let mut errors: Vec<String> = Vec::new();
    match cdp
        .send(
            "Browser.getWindowForTarget",
            json!({"targetId": target_id}),
            None,
        )
        .await
    {
        Ok(window) => match window.get("windowId").and_then(|item| item.as_u64()) {
            Some(window_id) => {
                if let Err(error) = cdp
                    .send(
                        "Browser.setWindowBounds",
                        json!({
                            "windowId": window_id,
                            "bounds": {
                                "width": stealth.window_width,
                                "height": stealth.window_height,
                                "windowState": "normal"
                            }
                        }),
                        None,
                    )
                    .await
                {
                    errors.push(format!("window bounds: {error}"));
                }
            }
            None => errors.push("window bounds: no windowId".to_string()),
        },
        Err(error) => errors.push(format!("window lookup: {error}")),
    }

    if let Some(user_agent) = &stealth.user_agent {
        let mut params = json!({"userAgent": user_agent});
        if let Some(metadata) = &stealth.user_agent_metadata {
            params["userAgentMetadata"] = metadata.clone();
        }
        if let Some(locale) = locale {
            params["acceptLanguage"] = json!(locale);
        }
        if let Err(error) = cdp
            .send("Emulation.setUserAgentOverride", params, Some(session))
            .await
        {
            errors.push(format!("user agent: {error}"));
        }
    }

    if stealth.set_viewport {
        if let Err(error) = cdp
            .send(
                "Emulation.setDeviceMetricsOverride",
                json!({
                    "width": stealth.viewport_width,
                    "height": stealth.viewport_height,
                    "deviceScaleFactor": stealth.device_scale_factor,
                    "mobile": false,
                    "screenWidth": stealth.screen_width,
                    "screenHeight": stealth.screen_height
                }),
                Some(session),
            )
            .await
        {
            errors.push(format!("viewport: {error}"));
        }
    }

    if stealth.normalize_notifications {
        if let Err(error) = cdp
            .send(
                "Browser.setPermission",
                json!({
                    "permission": {"name": "notifications"},
                    "setting": "prompt"
                }),
                None,
            )
            .await
        {
            errors.push(format!("notifications: {error}"));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

async fn apply_emulation(
    cdp: &Cdp,
    session: &str,
    emulation: &EmulationSpec,
) -> Result<(), String> {
    let mut errors: Vec<String> = Vec::new();
    if let Some(locale) = &emulation.locale {
        if let Err(error) = cdp
            .send(
                "Emulation.setUserAgentOverride",
                json!({"userAgent": "", "acceptLanguage": locale}),
                Some(session),
            )
            .await
        {
            errors.push(format!("accept-language: {error}"));
        }
        if let Err(error) = cdp
            .send(
                "Emulation.setLocaleOverride",
                json!({"locale": locale}),
                Some(session),
            )
            .await
        {
            if !error.contains("Another locale override is already in effect") {
                errors.push(format!("locale: {error}"));
            }
        }
    }
    if let Some(timezone_id) = &emulation.timezone_id {
        if let Err(error) = cdp
            .send(
                "Emulation.setTimezoneOverride",
                json!({"timezoneId": timezone_id}),
                Some(session),
            )
            .await
        {
            if !error.contains("Timezone override is already in effect") {
                errors.push(format!("timezone: {error}"));
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

async fn attach_page(cdp: &Cdp) -> Result<(String, String), String> {
    let targets = cdp.send("Target.getTargets", json!({}), None).await?;
    let mut target_id = None;
    if let Some(infos) = targets.get("targetInfos").and_then(|item| item.as_array()) {
        for info in infos {
            if info.get("type").and_then(|item| item.as_str()) == Some("page") {
                target_id = info
                    .get("targetId")
                    .and_then(|item| item.as_str())
                    .map(str::to_string);
                break;
            }
        }
    }
    let target_id = match target_id {
        Some(id) => id,
        None => {
            let created = cdp
                .send("Target.createTarget", json!({"url": "about:blank"}), None)
                .await?;
            created
                .get("targetId")
                .and_then(|item| item.as_str())
                .ok_or("no targetId")?
                .to_string()
        }
    };
    let attached = cdp
        .send(
            "Target.attachToTarget",
            json!({"targetId": target_id, "flatten": true}),
            None,
        )
        .await?;
    let session = attached
        .get("sessionId")
        .and_then(|item| item.as_str())
        .ok_or("no sessionId")?
        .to_string();
    cdp.send("Page.enable", json!({}), Some(&session)).await?;
    // Runtime.evaluate works without Runtime.enable. Enabling Runtime serializes
    // console arguments and is a Rebrowser runtimeEnableLeak signal.
    Ok((target_id, session))
}

const CLICK_SCRIPT: &str = r#"(function(selector){
let candidates;
try { candidates = Array.from(document.querySelectorAll(selector)); } catch (error) { return {status:'invalid', message: error.message}; }
if (!candidates.length) return {status:'missing'};
let element = candidates.find(candidate => {
  if (candidate.hidden || candidate.disabled) return false;
  if (candidate.closest('[hidden], [aria-hidden="true"]')) return false;
  const style = getComputedStyle(candidate);
  if (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse') return false;
  const rect = candidate.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
});
if (!element) return {status:'missing'};
const rect = element.getBoundingClientRect();
const x = rect.left + rect.width / 2;
const y = rect.top + rect.height / 2;
if (x < 0 || y < 0 || x >= window.innerWidth || y >= window.innerHeight) return {status:'hidden'};
const top = document.elementFromPoint(x, y);
if (!top || (top !== element && !element.contains(top))) return {status:'covered'};
return {status:'ok', x, y};
})"#;

async fn click_selector(
    cdp: &Cdp,
    session: &str,
    selector: &str,
    timeout: Duration,
) -> Result<(), String> {
    let selector_json = serde_json::to_string(selector).map_err(|error| error.to_string())?;
    let script = format!("{CLICK_SCRIPT}({selector_json})");
    let deadline = Instant::now() + timeout;
    let mut first = true;
    let (x, y) = loop {
        let value = cdp.evaluate(session, &script).await?;
        match value.get("status").and_then(|item| item.as_str()) {
            Some("ok") => {
                break (
                    value
                        .get("x")
                        .and_then(|item| item.as_f64())
                        .ok_or("click x")?,
                    value
                        .get("y")
                        .and_then(|item| item.as_f64())
                        .ok_or("click y")?,
                )
            }
            Some("invalid") => {
                let message = value
                    .get("message")
                    .and_then(|item| item.as_str())
                    .unwrap_or("invalid selector");
                return Err(format!("invalid selector {selector:?}: {message}"));
            }
            _ => {}
        }
        if first {
            first = false;
            if timeout.is_zero() {
                return Err(format!("click target unavailable: {selector}"));
            }
        }
        if Instant::now() >= deadline {
            return Err(format!("click target unavailable: {selector}"));
        }
        tokio::time::sleep(POLL.min(deadline.saturating_duration_since(Instant::now()))).await;
    };
    cdp.send(
        "Input.dispatchMouseEvent",
        json!({"type":"mouseMoved","x":x,"y":y}),
        Some(session),
    )
    .await?;
    cdp.send(
        "Input.dispatchMouseEvent",
        json!({"type":"mousePressed","x":x,"y":y,"button":"left","clickCount":1}),
        Some(session),
    )
    .await?;
    cdp.send(
        "Input.dispatchMouseEvent",
        json!({"type":"mouseReleased","x":x,"y":y,"button":"left","clickCount":1}),
        Some(session),
    )
    .await?;
    Ok(())
}

/// Escape key payloads for the page session.
///
/// `nativeVirtualKeyCode` must stay out of the payload: on macOS Chrome maps it through the native
/// keycode table, and the value 27 matches a menu key equivalent that opens chrome://settings/help
/// in a new tab. That WebUI load is a first-touch cost of roughly 60-180 ms of renderer CPU that
/// lands on whatever task runs after the key press. The Python product helper dispatches only
/// `key`, `code`, and `windowsVirtualKeyCode`, which keeps the key inside the renderer.
fn key_event(
    event_type: &str,
    key: &str,
    code: &str,
    virtual_key: Option<i64>,
    modifiers: u32,
) -> Value {
    let mut event = json!({"type": event_type, "key": key, "code": code});
    if modifiers != 0 {
        event["modifiers"] = json!(modifiers);
    }
    if let Some(virtual_key) = virtual_key {
        event["windowsVirtualKeyCode"] = json!(virtual_key);
    }
    event
}

async fn dispatch_key_event(
    cdp: &Cdp,
    session: &str,
    event_type: &str,
    key: &str,
    modifiers: u32,
) -> Result<(), String> {
    let (code, virtual_key) = key_info(key);
    cdp.send(
        "Input.dispatchKeyEvent",
        key_event(event_type, key, &code, virtual_key, modifiers),
        Some(session),
    )
    .await?;
    Ok(())
}

async fn dispatch_enter_char(cdp: &Cdp, session: &str) -> Result<(), String> {
    cdp.send(
        "Input.dispatchKeyEvent",
        json!({"type": "char", "text": "\r", "key": "Enter"}),
        Some(session),
    )
    .await?;
    Ok(())
}

async fn dispatch_special_key(cdp: &Cdp, session: &str, key: &str) -> Result<(), String> {
    dispatch_key_event(cdp, session, "keyDown", key, 0).await?;
    if key == "Enter" {
        dispatch_enter_char(cdp, session).await?;
    }
    dispatch_key_event(cdp, session, "keyUp", key, 0).await
}

fn modifier_mask(modifiers: &[String]) -> u32 {
    modifiers.iter().fold(0, |mask, modifier| {
        mask | match modifier.as_str() {
            "Alt" => 1,
            "Control" => 2,
            "Meta" => 4,
            "Shift" => 8,
            _ => 0,
        }
    })
}

fn select_all_combination(modifiers: &[String], main: &str) -> bool {
    matches!(main, "a" | "A")
        && modifiers
            .iter()
            .any(|modifier| modifier == "Control" || modifier == "Meta")
}

async fn dispatch_combination(
    cdp: &Cdp,
    session: &str,
    modifiers: &[String],
    main: &str,
) -> Result<(), String> {
    let mask = modifier_mask(modifiers);
    for modifier in modifiers {
        dispatch_key_event(cdp, session, "keyDown", modifier, 0).await?;
    }
    let (code, virtual_key) = key_info(main);
    let mut down = key_event("keyDown", main, &code, virtual_key, mask);
    if select_all_combination(modifiers, main) {
        down["commands"] = json!(["selectAll"]);
    }
    cdp.send("Input.dispatchKeyEvent", down, Some(session))
        .await?;
    dispatch_key_event(cdp, session, "keyUp", main, mask).await?;
    for modifier in modifiers.iter().rev() {
        dispatch_key_event(cdp, session, "keyUp", modifier, 0).await?;
    }
    Ok(())
}

async fn dispatch_text(cdp: &Cdp, session: &str, text: &str) -> Result<(), String> {
    for character in text.chars() {
        if character == '\n' || character == '\r' {
            dispatch_key_event(cdp, session, "keyDown", "Enter", 0).await?;
            dispatch_enter_char(cdp, session).await?;
            dispatch_key_event(cdp, session, "keyUp", "Enter", 0).await?;
            continue;
        }
        let (modifiers, virtual_key, base) = char_info(character);
        let code = char_code(&base);
        cdp.send(
            "Input.dispatchKeyEvent",
            key_event("keyDown", &base, &code, Some(virtual_key), modifiers),
            Some(session),
        )
        .await?;
        cdp.send(
            "Input.dispatchKeyEvent",
            json!({"type": "char", "text": character.to_string(), "key": character.to_string()}),
            Some(session),
        )
        .await?;
        cdp.send(
            "Input.dispatchKeyEvent",
            key_event("keyUp", &base, &code, Some(virtual_key), modifiers),
            Some(session),
        )
        .await?;
    }
    Ok(())
}

async fn dispatch_send_keys(cdp: &Cdp, session: &str, plan: KeyPlan) -> Result<(), String> {
    match plan {
        KeyPlan::Empty => Ok(()),
        KeyPlan::Special(key) => dispatch_special_key(cdp, session, &key).await,
        KeyPlan::Combination { modifiers, main } => {
            dispatch_combination(cdp, session, &modifiers, &main).await
        }
        KeyPlan::Text(text) => dispatch_text(cdp, session, &text).await,
    }
}

impl Browser {
    pub async fn helper_navigate(&self, url: &str) -> Result<PyValue, PyException> {
        self.navigate(url).await.map_err(|error| PyException {
            class: "RuntimeError",
            message: error,
        })?;
        Ok(PyValue::Str(Rc::from("navigated")))
    }

    /// Navigate and wait for the requested document readiness phase.
    ///
    /// The Python scrape helper defaults to `domcontentloaded`; waiting for the
    /// full load event makes a scrape pay for unrelated image and font work.
    /// `wait_for` remains the authoritative readiness gate for client-rendered
    /// content, so the native scrape worker can use this method without
    /// changing the task contract.
    pub async fn helper_navigate_wait_until(
        &self,
        url: &str,
        wait_until: &str,
    ) -> Result<PyValue, PyException> {
        match wait_until {
            "load" => self.helper_navigate(url).await,
            "commit" => {
                self.ensure_navigation_allowed(url)
                    .await
                    .map_err(|error| PyException {
                        class: "RuntimeError",
                        message: error,
                    })?;
                let result = self
                    .cdp
                    .send("Page.navigate", json!({"url": url}), Some(&self.session))
                    .await
                    .map_err(|error| PyException {
                        class: "RuntimeError",
                        message: error,
                    })?;
                if let Some(error) = result.get("errorText").and_then(|item| item.as_str()) {
                    return Err(PyException {
                        class: "RuntimeError",
                        message: format!("navigation error: {error}"),
                    });
                }
                Ok(PyValue::Str(Rc::from("navigated")))
            }
            "networkidle" => {
                self.helper_navigate(url).await?;
                tokio::time::sleep(Duration::from_millis(50)).await;
                Ok(PyValue::Str(Rc::from("navigated")))
            }
            _ => {
                self.ensure_navigation_allowed(url)
                    .await
                    .map_err(|error| PyException {
                        class: "RuntimeError",
                        message: error,
                    })?;
                let result = self
                    .cdp
                    .send("Page.navigate", json!({"url": url}), Some(&self.session))
                    .await
                    .map_err(|error| PyException {
                        class: "RuntimeError",
                        message: error,
                    })?;
                if let Some(error) = result.get("errorText").and_then(|item| item.as_str()) {
                    return Err(PyException {
                        class: "RuntimeError",
                        message: format!("navigation error: {error}"),
                    });
                }
                let deadline = Instant::now() + DEFAULT_WAIT;
                loop {
                    if Instant::now() >= deadline {
                        return Err(PyException {
                            class: "TimeoutError",
                            message: format!("navigation timeout: {url}"),
                        });
                    }
                    let ready = self
                        .cdp
                        .evaluate(
                            &self.session,
                            "document.readyState !== 'loading' && location.href.length > 0",
                        )
                        .await
                        .unwrap_or(Value::Bool(false));
                    if ready.as_bool() == Some(true) {
                        return Ok(PyValue::Str(Rc::from("navigated")));
                    }
                    tokio::time::sleep(
                        POLL.min(deadline.saturating_duration_since(Instant::now())),
                    )
                    .await;
                }
            }
        }
    }

    pub async fn helper_evaluate(&self, expression: &str) -> Result<PyValue, PyException> {
        self.cdp
            .evaluate(&self.session, expression)
            .await
            .map(|value| serde_to_py(&value))
            .map_err(|error| PyException {
                class: "EvaluateError",
                message: error,
            })
    }

    pub async fn helper_click_text(
        &self,
        text: &str,
        exact: bool,
        timeout_ms: u64,
        role: Option<&str>,
    ) -> Result<PyValue, PyException> {
        if text.trim().is_empty() {
            return Err(PyException {
                class: "ValueError",
                message: "click_text() text must be a non-empty string".to_string(),
            });
        }
        if let Some(role) = role {
            if role.trim().is_empty() {
                return Err(PyException {
                    class: "ValueError",
                    message: "click_text() role must be a non-empty string or None".to_string(),
                });
            }
        }
        let params = json!({"text": text, "exact": exact, "role": role});
        let script = CLICK_TEXT_SCRIPT.replace("__PARAMS__", &params.to_string());
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut first = true;
        loop {
            let value = self
                .cdp
                .evaluate(&self.session, &script)
                .await
                .map_err(|error| PyException {
                    class: "EvaluateError",
                    message: error,
                })?;
            match value.get("status").and_then(|item| item.as_str()) {
                Some("matched") => {
                    if value.get("mayNavigate").and_then(|item| item.as_bool()) == Some(true) {
                        let token = value.get("navToken").cloned().unwrap_or(Value::Null);
                        self.wait_click_navigation(&token, timeout_ms).await?;
                    }
                    return Ok(PyValue::Bool(true));
                }
                Some("special") => {
                    let element_id = value
                        .get("element_id")
                        .and_then(|item| item.as_str())
                        .unwrap_or("");
                    if element_id.is_empty() {
                        return Err(PyException {
                            class: "RuntimeError",
                            message: "click_text() cannot safely handle an anchor that opens a new tab or download without an id. Use click_element() or click() so the browser can manage the action.".to_string(),
                        });
                    }
                    let real_selector = format!("#{}", element_id.trim_start_matches('#'));
                    click_selector(
                        &self.cdp,
                        &self.session,
                        &real_selector,
                        Duration::from_millis(timeout_ms),
                    )
                    .await
                    .map_err(|error| PyException {
                        class: "LookupError",
                        message: error,
                    })?;
                    return Ok(PyValue::Bool(true));
                }
                _ => {}
            }
            if first {
                first = false;
                if timeout_ms == 0 {
                    break;
                }
            }
            if Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(POLL.min(deadline.saturating_duration_since(Instant::now()))).await;
        }
        Err(PyException {
            class: "LookupError",
            message: format!(
                "No visible element with text {text:?} within {} seconds. {CLICK_TEXT_RETRY_HINT}",
                timeout_ms as f64 / 1000.0
            ),
        })
    }

    pub async fn helper_fill_by_label(
        &self,
        label: &str,
        text: &str,
        exact: bool,
        timeout_ms: u64,
    ) -> Result<PyValue, PyException> {
        if label.trim().is_empty() {
            return Err(PyException {
                class: "ValueError",
                message: "fill_by_label() label must be a non-empty string".to_string(),
            });
        }
        let params = json!({"label": label, "text": text, "exact": exact});
        let script = FILL_BY_LABEL_SCRIPT.replace("__PARAMS__", &params.to_string());
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut first = true;
        loop {
            let value = self
                .cdp
                .evaluate(&self.session, &script)
                .await
                .map_err(|error| PyException {
                    class: "EvaluateError",
                    message: error,
                })?;
            match value.get("status").and_then(|item| item.as_str()) {
                Some("matched") => return Ok(PyValue::Bool(true)),
                Some("unsupported") => {
                    let message = value
                        .get("message")
                        .and_then(|item| item.as_str())
                        .unwrap_or("unsupported control");
                    return Err(PyException {
                        class: "TypeError",
                        message: format!("fill_by_label() cannot use {label:?}: {message}"),
                    });
                }
                _ => {}
            }
            if first {
                first = false;
                if timeout_ms == 0 {
                    break;
                }
            }
            if Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(POLL.min(deadline.saturating_duration_since(Instant::now()))).await;
        }
        Err(PyException {
            class: "LookupError",
            message: format!(
                "No visible labeled input {label:?} within {} seconds",
                timeout_ms as f64 / 1000.0
            ),
        })
    }

    pub async fn helper_fill(
        &self,
        selector: &str,
        text: &str,
        timeout_ms: u64,
    ) -> Result<PyValue, PyException> {
        let script = format!(
            "(function(){{let el;try{{el=document.querySelector({});}}catch(error){{return {{status:'invalid',message:error.message}};}}if(!el)return {{status:'missing'}};if(!(el instanceof HTMLInputElement||el instanceof HTMLTextAreaElement))return {{status:'unsupported'}};const proto=el instanceof HTMLTextAreaElement?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;const setter=Object.getOwnPropertyDescriptor(proto,'value')?.set;if(!setter)return {{status:'unsupported'}};setter.call(el,{});el.dispatchEvent(new Event('input',{{bubbles:true}}));el.dispatchEvent(new Event('change',{{bubbles:true}}));return {{status:'ok'}};}})()",
            serde_json::to_string(selector).map_err(|error| PyException { class: "ValueError", message: error.to_string() })?,
            serde_json::to_string(text).map_err(|error| PyException { class: "ValueError", message: error.to_string() })?
        );
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            let value = self
                .cdp
                .evaluate(&self.session, &script)
                .await
                .map_err(|error| PyException {
                    class: "EvaluateError",
                    message: error,
                })?;
            match value.get("status").and_then(|item| item.as_str()) {
                Some("ok") => return Ok(PyValue::Bool(true)),
                Some("invalid") => {
                    let message = value
                        .get("message")
                        .and_then(|item| item.as_str())
                        .unwrap_or("invalid selector");
                    return Err(PyException {
                        class: "ValueError",
                        message: format!("Invalid CSS selector {selector:?}: {message}"),
                    });
                }
                Some("unsupported") => {
                    return Err(PyException { class: "TypeError", message: format!("fill_selector() cannot use {selector:?}: use a standard input or textarea") });
                }
                _ => {}
            }
            if Instant::now() >= deadline {
                return Err(PyException {
                    class: "LookupError",
                    message: format!(
                        "No element matches CSS selector {selector:?} within {} seconds",
                        timeout_ms as f64 / 1000.0
                    ),
                });
            }
            tokio::time::sleep(POLL.min(deadline.saturating_duration_since(Instant::now()))).await;
        }
    }

    pub async fn helper_wait_selector(
        &self,
        selector: &str,
        timeout_ms: u64,
    ) -> Result<PyValue, PyException> {
        let script = format!(
            "(function(){{try{{return document.querySelectorAll({}).length;}}catch(error){{return -1;}}}})()",
            serde_json::to_string(selector).map_err(|error| PyException { class: "ValueError", message: error.to_string() })?
        );
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            let value = self
                .cdp
                .evaluate(&self.session, &script)
                .await
                .map_err(|error| PyException {
                    class: "EvaluateError",
                    message: error,
                })?;
            match value.as_i64() {
                Some(count) if count > 0 => return Ok(PyValue::Int(count)),
                Some(count) if count < 0 => {
                    return Err(PyException {
                        class: "ValueError",
                        message: format!("Invalid CSS selector {selector:?}"),
                    })
                }
                _ => {}
            }
            if Instant::now() >= deadline {
                return Err(PyException {
                    class: "TimeoutError",
                    message: format!(
                        "No element matches CSS selector {selector:?} within {} seconds",
                        timeout_ms as f64 / 1000.0
                    ),
                });
            }
            tokio::time::sleep(POLL.min(deadline.saturating_duration_since(Instant::now()))).await;
        }
    }

    pub async fn helper_send_keys(&mut self, keys: &str) -> Result<PyValue, PyException> {
        let plan = plan(keys).map_err(|error| PyException {
            class: "RuntimeError",
            message: error,
        })?;
        // The Python helper resolves the session with focus=True, so a key press always lands on the
        // active page. Activating first keeps that parity and avoids input acknowledged by a
        // background target.
        let target_id = self.target_id.clone();
        self.focus_target(&target_id).await?;
        dispatch_send_keys(&self.cdp, &self.session, plan)
            .await
            .map_err(|error| PyException {
                class: "RuntimeError",
                message: format!("send_keys: {error}"),
            })?;
        if keys.to_ascii_lowercase().contains("enter")
            || keys.to_ascii_lowercase().contains("return")
        {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok(PyValue::None)
    }

    pub async fn helper_export_storage_state(&self, path: &str) -> Result<PyValue, PyException> {
        self.export_storage_state(path)
            .await
            .map_err(|error| PyException {
                class: "RuntimeError",
                message: error,
            })?;
        Ok(PyValue::Dict(Rc::new(RefCell::new(Vec::new()))))
    }

    pub async fn helper_set_viewport(
        &self,
        width: u64,
        height: u64,
        mobile: bool,
    ) -> Result<PyValue, PyException> {
        if !(1..=10_000).contains(&width) || !(1..=10_000).contains(&height) {
            return Err(PyException {
                class: "ValueError",
                message: "viewport width and height must be between 1 and 10000".to_string(),
            });
        }
        self.cdp
            .send(
                "Emulation.setDeviceMetricsOverride",
                json!({
                    "width": width,
                    "height": height,
                    "deviceScaleFactor": 1.0,
                    "mobile": mobile
                }),
                Some(&self.session),
            )
            .await
            .map_err(|error| PyException {
                class: "RuntimeError",
                message: format!("viewport: {error}"),
            })?;
        Ok(PyValue::None)
    }

    pub async fn helper_take_screenshot(
        &self,
        path: &str,
        full_page: bool,
    ) -> Result<PyValue, PyException> {
        let result = self
            .cdp
            .send(
                "Page.captureScreenshot",
                json!({"format": "png", "captureBeyondViewport": full_page}),
                Some(&self.session),
            )
            .await
            .map_err(|error| PyException {
                class: "RuntimeError",
                message: format!("screenshot: {error}"),
            })?;
        let data = result
            .get("data")
            .and_then(|item| item.as_str())
            .ok_or_else(|| PyException {
                class: "RuntimeError",
                message: "screenshot returned no data".to_string(),
            })?;
        let bytes = BASE64.decode(data).map_err(|error| PyException {
            class: "RuntimeError",
            message: format!("screenshot decode: {error}"),
        })?;
        let path = PathBuf::from(path);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|error| PyException {
                    class: "OSError",
                    message: format!("screenshot directory: {error}"),
                })?;
            }
        }
        std::fs::write(&path, &bytes).map_err(|error| PyException {
            class: "OSError",
            message: format!("screenshot write: {error}"),
        })?;
        Ok(PyValue::None)
    }

    pub async fn helper_wait_download(&self, timeout_ms: u64) -> Result<PyValue, PyException> {
        let arm = arm_download(self, timeout_ms).await;
        let baseline = arm.baseline;
        let event_index = arm.event_index;
        let requested_at = arm.requested_at;
        let mut waiter = DownloadWaiter {
            baseline,
            timeout: Duration::from_millis(timeout_ms),
            armed: Instant::now(),
            requested_at,
            event_index,
            receiver: self.cdp.subscribe(),
        };
        let outcome = wait_download(&self.spec.downloads_dir, &mut waiter)
            .await
            .map_err(|error| PyException {
                class: "TimeoutError",
                message: error,
            })?;
        let events = self.download_events.lock().await;
        let begun = events[waiter.event_index.min(events.len())..]
            .iter()
            .find(|event| {
                event.get("method").and_then(|item| item.as_str())
                    == Some("Browser.downloadWillBegin")
            })
            .cloned();
        drop(events);
        let params = begun
            .as_ref()
            .and_then(|event| event.get("params"))
            .cloned()
            .unwrap_or(Value::Null);
        let guid = params
            .get("guid")
            .and_then(|item| item.as_str())
            .unwrap_or("");
        let redacted_ref = if guid.is_empty() {
            String::new()
        } else {
            let mut hasher = Sha256::new();
            hasher.update(guid.as_bytes());
            hex::encode(&hasher.finalize()[..6])
        };
        let url = redact_url(
            params
                .get("url")
                .and_then(|item| item.as_str())
                .unwrap_or(""),
        );
        let file_name = params
            .get("suggestedFilename")
            .and_then(|item| item.as_str())
            .map(str::to_string)
            .or_else(|| {
                outcome
                    .get("file_name")
                    .and_then(|item| item.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_default();
        let path = outcome.get("path").cloned().unwrap_or(Value::Null);
        let file_size = outcome.get("file_size").cloned().unwrap_or(Value::Null);
        let file_type = Path::new(&file_name)
            .extension()
            .map(|ext| ext.to_string_lossy().to_lowercase());
        let finished_at = created_at_secs();
        Ok(serde_to_py(&json!({
            "auto_download": false,
            "detail": Value::Null,
            "download_ref": redacted_ref,
            "duration_ms": (finished_at - waiter.requested_at).max(0.0) * 1000.0,
            "error": Value::Null,
            "file_name": truncate(&file_name, 300),
            "file_size": file_size,
            "file_type": file_type,
            "finished_at": finished_at,
            "from_cache": false,
            "mime_type": Value::Null,
            "path": truncate(path.as_str().unwrap_or(""), 300),
            "phase": "completed",
            "rejected": false,
            "requested_at": waiter.requested_at,
            "source": "cdp",
            "stage": Value::Null,
            "terminal": true,
            "url": url,
        })))
    }

    pub async fn helper_human_click(
        &mut self,
        selector: &str,
        timeout_ms: u64,
    ) -> Result<PyValue, PyException> {
        let params = json!({"selector": selector, "visibleOnly": true});
        let script = format!("{HUMAN_CLICK_SCRIPT}({params})");
        let timeout = Duration::from_millis(timeout_ms.max(1));
        let deadline = Instant::now() + timeout;
        let value = loop {
            let value = self
                .cdp
                .evaluate(&self.session, &script)
                .await
                .map_err(|error| PyException {
                    class: "EvaluateError",
                    message: error,
                })?;
            match value.get("status").and_then(|item| item.as_str()) {
                Some("ok") => break value,
                Some("invalid") => {
                    let message = value
                        .get("message")
                        .and_then(|item| item.as_str())
                        .unwrap_or("invalid selector");
                    return Err(PyException {
                        class: "ValueError",
                        message: format!(
                            "Invalid CSS selector {selector:?} for human_click_selector(): {message}"
                        ),
                    });
                }
                Some("special") => {
                    let message = value
                        .get("message")
                        .and_then(|item| item.as_str())
                        .unwrap_or("the selected element needs a dedicated helper");
                    return Err(PyException {
                        class: "TypeError",
                        message: format!(
                            "human_click_selector() cannot use {selector:?}: {message}"
                        ),
                    });
                }
                _ => {}
            }
            if Instant::now() >= deadline {
                return Err(PyException {
                    class: "LookupError",
                    message: format!(
                        "No visible element matches CSS selector {selector:?} within {} seconds",
                        timeout_ms as f64 / 1000.0
                    ),
                });
            }
            tokio::time::sleep(POLL.min(deadline.saturating_duration_since(Instant::now()))).await;
        };
        let x = value
            .get("x")
            .and_then(|item| item.as_f64())
            .ok_or_else(|| runtime_error("human_click_selector x".to_string()))?;
        let y = value
            .get("y")
            .and_then(|item| item.as_f64())
            .ok_or_else(|| runtime_error("human_click_selector y".to_string()))?;
        let width = value
            .get("width")
            .and_then(|item| item.as_f64())
            .unwrap_or(0.0);
        let height = value
            .get("height")
            .and_then(|item| item.as_f64())
            .unwrap_or(0.0);
        let may_navigate = value
            .get("mayNavigate")
            .and_then(|item| item.as_bool())
            .unwrap_or(false);
        let token = value.get("navToken").cloned().unwrap_or(Value::Null);
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos() as u64)
            .unwrap_or(0)
            ^ ((x as u64) << 32)
            ^ (y as u64);
        let (offset_x, offset_y) = human_click_target_offset(seed, width, height);
        let target_x = x + offset_x;
        let target_y = y + offset_y;
        let plan = human_click_plan(seed, self.pointer_position(), target_x, target_y);
        for (point, delay) in plan.points.iter().zip(plan.delays_ms.iter()) {
            // The delay is the gap that precedes this sample, so the planned
            // speed bound applies to the step it introduces.
            tokio::time::sleep(Duration::from_millis(*delay)).await;
            self.cdp
                .send(
                    "Input.dispatchMouseEvent",
                    json!({"type":"mouseMoved","x":point.0,"y":point.1,"buttons":0}),
                    Some(&self.session),
                )
                .await
                .map_err(runtime_error)?;
        }
        let recheck_params = json!({"selector": selector, "visibleOnly": true, "arm": false});
        let recheck_script = format!("{HUMAN_CLICK_SCRIPT}({recheck_params})");
        let recheck = self
            .cdp
            .evaluate(&self.session, &recheck_script)
            .await
            .map_err(|error| PyException {
                class: "EvaluateError",
                message: error,
            })?;
        let (press_x, press_y) = match recheck.get("status").and_then(|item| item.as_str()) {
            Some("ok") => {
                let center_x = recheck
                    .get("x")
                    .and_then(|item| item.as_f64())
                    .ok_or_else(|| runtime_error("human_click_selector recheck x".to_string()))?;
                let center_y = recheck
                    .get("y")
                    .and_then(|item| item.as_f64())
                    .ok_or_else(|| runtime_error("human_click_selector recheck y".to_string()))?;
                (center_x + offset_x, center_y + offset_y)
            }
            Some("invalid") => {
                let message = recheck
                    .get("message")
                    .and_then(|item| item.as_str())
                    .unwrap_or("invalid selector");
                return Err(PyException {
                    class: "ValueError",
                    message: format!(
                        "Invalid CSS selector {selector:?} for human_click_selector(): {message}"
                    ),
                });
            }
            Some("special") => {
                let message = recheck
                    .get("message")
                    .and_then(|item| item.as_str())
                    .unwrap_or("the target needs a dedicated helper");
                return Err(PyException {
                    class: "TypeError",
                    message: format!("human_click_selector() cannot use {selector:?}: {message}"),
                });
            }
            _ => {
                return Err(PyException {
                    class: "LookupError",
                    message: format!(
                        "human_click_selector() target {selector:?} changed before the press"
                    ),
                });
            }
        };
        if (press_x - target_x).abs() > 0.5 || (press_y - target_y).abs() > 0.5 {
            self.cdp
                .send(
                    "Input.dispatchMouseEvent",
                    json!({"type":"mouseMoved","x":press_x,"y":press_y,"buttons":0}),
                    Some(&self.session),
                )
                .await
                .map_err(runtime_error)?;
        }
        self.cdp
            .send(
                "Input.dispatchMouseEvent",
                json!({"type":"mousePressed","x":press_x,"y":press_y,"button":"left","clickCount":1,"buttons":1}),
                Some(&self.session),
            )
            .await
            .map_err(runtime_error)?;
        tokio::time::sleep(Duration::from_millis(plan.hold_ms)).await;
        self.cdp
            .send(
                "Input.dispatchMouseEvent",
                json!({"type":"mouseReleased","x":press_x,"y":press_y,"button":"left","clickCount":1,"buttons":0}),
                Some(&self.session),
            )
            .await
            .map_err(runtime_error)?;
        self.set_pointer_position((press_x, press_y));
        if may_navigate {
            self.wait_click_navigation(&token, timeout_ms).await?;
        }
        Ok(PyValue::Str(Rc::from(format!(
            "Clicked {selector:?} with a humanized pointer path"
        ))))
    }

    pub async fn helper_human_type(
        &mut self,
        text: &str,
        typo_rate: f64,
    ) -> Result<PyValue, PyException> {
        let character_count = text.chars().count();
        if character_count == 0 {
            return Err(PyException {
                class: "ValueError",
                message: "human_type() text must be a non-empty string".to_string(),
            });
        }
        if character_count > 300 {
            return Err(PyException {
                class: "ValueError",
                message:
                    "human_type() accepts at most 300 characters; use fill_selector() for bulk text"
                        .to_string(),
            });
        }
        if !typo_rate.is_finite() || !(0.0..=0.1).contains(&typo_rate) {
            return Err(PyException {
                class: "ValueError",
                message: "human_type() typo_rate must be between 0 and 0.1".to_string(),
            });
        }
        if typo_rate > 0.0 && !text.is_ascii() {
            return Err(PyException {
                class: "ValueError",
                message: "human_type() typo_rate requires ASCII text".to_string(),
            });
        }
        let target_id = self.target_id.clone();
        self.focus_target(&target_id).await?;
        let initial = self.human_typing_state().await?;
        let value_only = initial.selection_start.is_none() || initial.selection_end.is_none();
        human_type_require_editable(&initial, typo_rate, value_only)?;
        if typo_rate > 0.0 && !initial.value.is_ascii() {
            return Err(PyException {
                class: "ValueError",
                message: "human_type() typo_rate requires an ASCII field value".to_string(),
            });
        }
        let expected_final = if typo_rate > 0.0 {
            if value_only {
                if !initial.value.is_empty() {
                    dispatch_key_event(&self.cdp, &self.session, "keyDown", "End", 0)
                        .await
                        .map_err(runtime_error)?;
                    dispatch_key_event(&self.cdp, &self.session, "keyUp", "End", 0)
                        .await
                        .map_err(runtime_error)?;
                }
                Some(format!("{}{}", initial.value, text))
            } else {
                Some(replace_typed_selection(
                    &initial.value,
                    initial.selection_start.unwrap_or(0),
                    initial.selection_end.unwrap_or(0),
                    text,
                ))
            }
        } else {
            None
        };
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos() as u64)
            .unwrap_or(0)
            ^ (character_count as u64);
        let plan = human_type_plan(seed, text, typo_rate);
        let mut typo_count = 0usize;
        for step in plan {
            if let Some(wrong) = step.typo {
                let before = self.human_typing_state().await?;
                human_type_require_editable(&before, typo_rate, value_only)?;
                if value_only {
                    let expected_inserted = format!("{}{}", before.value, wrong);
                    self.send_human_type_character(wrong, step.hold_ms).await?;
                    tokio::time::sleep(Duration::from_millis(step.typo_notice_ms)).await;
                    let inserted = self.human_typing_state().await?;
                    human_type_require_editable(&inserted, typo_rate, true)?;
                    if inserted.value != expected_inserted {
                        return Err(PyException {
                            class: "RuntimeError",
                            message: "human_type() could not verify the wrong character; stopped to preserve the field value".to_string(),
                        });
                    }
                    self.send_human_backspace(step.hold_ms).await?;
                    tokio::time::sleep(Duration::from_millis(step.typo_correction_ms)).await;
                    let restored = self.human_typing_state().await?;
                    human_type_require_editable(&restored, typo_rate, true)?;
                    if restored.value != before.value {
                        return Err(PyException {
                            class: "RuntimeError",
                            message: "human_type() could not restore the field value after a typo; stopped to preserve the field value".to_string(),
                        });
                    }
                    typo_count += 1;
                } else {
                    let start = before.selection_start.unwrap_or(0);
                    let end = before.selection_end.unwrap_or(start);
                    // Backspace cannot restore a replaced non-empty selection.
                    // Skip the typo until a correct character collapses it.
                    if start == end {
                        let expected_inserted =
                            replace_typed_selection(&before.value, start, end, &wrong.to_string());
                        self.send_human_type_character(wrong, step.hold_ms).await?;
                        tokio::time::sleep(Duration::from_millis(step.typo_notice_ms)).await;
                        let inserted = self.human_typing_state().await?;
                        human_type_require_editable(&inserted, typo_rate, false)?;
                        let expected_caret = Some(start + 1);
                        if inserted.value != expected_inserted
                            || inserted.selection_start != expected_caret
                            || inserted.selection_end != expected_caret
                        {
                            return Err(PyException {
                                class: "RuntimeError",
                                message: "human_type() could not verify the wrong character or caret; stopped to preserve the field value".to_string(),
                            });
                        }
                        self.send_human_backspace(step.hold_ms).await?;
                        tokio::time::sleep(Duration::from_millis(step.typo_correction_ms)).await;
                        let restored = self.human_typing_state().await?;
                        human_type_require_editable(&restored, typo_rate, false)?;
                        if restored.value != before.value
                            || restored.selection_start != before.selection_start
                            || restored.selection_end != before.selection_end
                        {
                            return Err(PyException {
                                class: "RuntimeError",
                                message: "human_type() could not restore the field or caret after a typo; stopped to preserve the field value".to_string(),
                            });
                        }
                        typo_count += 1;
                    }
                }
            }
            self.send_human_type_character(step.character, step.hold_ms)
                .await?;
            tokio::time::sleep(Duration::from_millis(step.gap_ms)).await;
        }
        let final_state = self.human_typing_state().await?;
        human_type_require_editable(&final_state, typo_rate, value_only)?;
        if let Some(expected) = expected_final {
            if final_state.value != expected {
                return Err(PyException {
                    class: "RuntimeError",
                    message: "human_type() did not produce the expected final value; stopped without retrying".to_string(),
                });
            }
        }
        let suffix = if typo_count > 0 {
            format!(" and corrected {typo_count} typo(s)")
        } else {
            String::new()
        };
        Ok(PyValue::Str(Rc::from(format!(
            "Typed {character_count} characters with humanized timing{suffix}"
        ))))
    }

    async fn human_typing_state(&self) -> Result<HumanTypingState, PyException> {
        let value = self
            .cdp
            .evaluate(&self.session, HUMAN_TYPING_STATE_SCRIPT)
            .await
            .map_err(|error| PyException {
                class: "EvaluateError",
                message: error,
            })?;
        Ok(HumanTypingState {
            tag: value
                .get("tag")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            value: value
                .get("value")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            selection_start: value
                .get("selection_start")
                .and_then(Value::as_u64)
                .map(|number| number as usize),
            selection_end: value
                .get("selection_end")
                .and_then(Value::as_u64)
                .map(|number| number as usize),
            editable: value
                .get("editable")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            focused: value
                .get("focused")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            read_only: value
                .get("read_only")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            disabled: value
                .get("disabled")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })
    }

    async fn send_human_type_character(
        &self,
        character: char,
        hold_ms: u64,
    ) -> Result<(), PyException> {
        let code = human_type_code(character);
        let modifiers = if human_type_shift(character) { 8 } else { 0 };
        let key = character.to_string();
        let mut down = json!({
            "type": "keyDown",
            "text": key,
            "key": key,
            "code": code,
            "modifiers": modifiers
        });
        if character.is_ascii_uppercase() {
            down["unmodifiedText"] = json!(character.to_ascii_lowercase().to_string());
        }
        self.cdp
            .send("Input.dispatchKeyEvent", down, Some(&self.session))
            .await
            .map_err(runtime_error)?;
        tokio::time::sleep(Duration::from_millis(hold_ms)).await;
        self.cdp
            .send(
                "Input.dispatchKeyEvent",
                json!({"type": "keyUp", "key": key, "code": code, "modifiers": modifiers}),
                Some(&self.session),
            )
            .await
            .map_err(runtime_error)?;
        Ok(())
    }

    async fn send_human_backspace(&self, hold_ms: u64) -> Result<(), PyException> {
        self.cdp
            .send(
                "Input.dispatchKeyEvent",
                json!({
                    "type": "keyDown",
                    "key": "Backspace",
                    "code": "Backspace",
                    "windowsVirtualKeyCode": 8,
                    "nativeVirtualKeyCode": 8
                }),
                Some(&self.session),
            )
            .await
            .map_err(runtime_error)?;
        tokio::time::sleep(Duration::from_millis(hold_ms)).await;
        self.cdp
            .send(
                "Input.dispatchKeyEvent",
                json!({
                    "type": "keyUp",
                    "key": "Backspace",
                    "code": "Backspace",
                    "windowsVirtualKeyCode": 8,
                    "nativeVirtualKeyCode": 8
                }),
                Some(&self.session),
            )
            .await
            .map_err(runtime_error)?;
        Ok(())
    }

    pub async fn helper_click(
        &self,
        selector: &str,
        timeout_ms: u64,
        visible_only: bool,
        navigation_timeout_ms: u64,
    ) -> Result<PyValue, PyException> {
        let params = json!({"selector": selector, "visibleOnly": visible_only});
        let script = format!("{CLICK_SYNTHETIC_SCRIPT}({params})");
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut first = true;
        loop {
            let value = self
                .cdp
                .evaluate(&self.session, &script)
                .await
                .map_err(|error| PyException {
                    class: "EvaluateError",
                    message: error,
                })?;
            match value.get("status").and_then(|item| item.as_str()) {
                Some("editable") => {
                    let x = value
                        .get("x")
                        .and_then(|item| item.as_f64())
                        .ok_or_else(|| PyException {
                            class: "RuntimeError",
                            message:
                                "click_selector() received invalid contenteditable coordinates"
                                    .to_string(),
                        })?;
                    let y = value
                        .get("y")
                        .and_then(|item| item.as_f64())
                        .ok_or_else(|| PyException {
                            class: "RuntimeError",
                            message:
                                "click_selector() received invalid contenteditable coordinates"
                                    .to_string(),
                        })?;
                    for event in ["mouseMoved", "mousePressed", "mouseReleased"] {
                        let mut params = json!({"type": event, "x": x, "y": y});
                        if event != "mouseMoved" {
                            params["button"] = json!("left");
                            params["clickCount"] = json!(1);
                        }
                        self.cdp
                            .send("Input.dispatchMouseEvent", params, Some(&self.session))
                            .await
                            .map_err(|error| PyException {
                                class: "RuntimeError",
                                message: error,
                            })?;
                    }
                    return Ok(PyValue::Bool(true));
                }
                Some("matched") => {
                    if value.get("mayNavigate").and_then(|item| item.as_bool()) == Some(true) {
                        let token = value.get("navToken").cloned().unwrap_or(Value::Null);
                        self.wait_click_navigation(&token, navigation_timeout_ms)
                            .await?;
                    }
                    return Ok(PyValue::Bool(true));
                }
                Some("special") => {
                    let element_id = value
                        .get("element_id")
                        .and_then(|item| item.as_str())
                        .unwrap_or("");
                    if element_id.is_empty() {
                        return Err(PyException {
                            class: "RuntimeError",
                            message: "click_selector() cannot safely handle an anchor that opens a new tab or download without an id".to_string(),
                        });
                    }
                    let real_selector = format!("#{}", element_id.trim_start_matches('#'));
                    click_selector(
                        &self.cdp,
                        &self.session,
                        &real_selector,
                        Duration::from_millis(timeout_ms),
                    )
                    .await
                    .map_err(|error| PyException {
                        class: "LookupError",
                        message: error,
                    })?;
                    return Ok(PyValue::Str(Rc::from(format!(
                        "Clicked element #{element_id}"
                    ))));
                }
                Some("invalid") => {
                    let message = value
                        .get("message")
                        .and_then(|item| item.as_str())
                        .unwrap_or("invalid selector");
                    return Err(PyException {
                        class: "ValueError",
                        message: format!(
                            "Invalid CSS selector {selector:?} for click_selector(): {message}"
                        ),
                    });
                }
                _ => {}
            }
            if first {
                first = false;
                if timeout_ms == 0 {
                    return Err(PyException {
                        class: "LookupError",
                        message: format!(
                            "No element matches CSS selector {selector:?} within 0 seconds"
                        ),
                    });
                }
            }
            if Instant::now() >= deadline {
                return Err(PyException {
                    class: "LookupError",
                    message: format!(
                        "No element matches CSS selector {selector:?} within {} seconds",
                        timeout_ms as f64 / 1000.0
                    ),
                });
            }
            tokio::time::sleep(POLL.min(deadline.saturating_duration_since(Instant::now()))).await;
        }
    }

    async fn raw_page_targets(&self) -> Result<Vec<Value>, String> {
        let targets = self.cdp.send("Target.getTargets", json!({}), None).await?;
        Ok(targets
            .get("targetInfos")
            .and_then(|item| item.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter(|info| {
                        matches!(
                            info.get("type").and_then(|item| item.as_str()),
                            Some("page") | Some("tab")
                        )
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn page_targets(&self) -> Result<Vec<Value>, String> {
        let targets = self.cdp.send("Target.getTargets", json!({}), None).await?;
        if std::env::var_os("OPENBROWSER_NATIVE_DEBUG").is_some() {
            let summary: Vec<String> = targets
                .get("targetInfos")
                .and_then(|item| item.as_array())
                .map(|items| {
                    items
                        .iter()
                        .map(|info| {
                            format!(
                                "{}:{}:{}",
                                info.get("targetId").and_then(|v| v.as_str()).unwrap_or(""),
                                info.get("type").and_then(|v| v.as_str()).unwrap_or(""),
                                info.get("url").and_then(|v| v.as_str()).unwrap_or("")
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            eprintln!(
                "[native-debug] targets current={} list={summary:?}",
                self.target_id
            );
        }
        Ok(targets
            .get("targetInfos")
            .and_then(|item| item.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter(|info| valid_page_target(info))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn resolve_tab_id(&self, tab_id: &str) -> Result<String, PyException> {
        let pages = self.raw_page_targets().await.map_err(runtime_error)?;
        let ids: Vec<String> = pages
            .iter()
            .filter_map(|info| {
                info.get("targetId")
                    .and_then(|item| item.as_str())
                    .map(str::to_string)
            })
            .collect();
        if ids.iter().any(|id| id == tab_id) {
            return Ok(tab_id.to_string());
        }
        let matches: Vec<&String> = ids.iter().filter(|id| id.ends_with(tab_id)).collect();
        match matches.len() {
            1 => Ok(matches[0].clone()),
            0 => {
                native_debug(format!("resolve_tab_id miss id={tab_id} ids={ids:?}"));
                Err(PyException {
                    class: "RuntimeError",
                    message: format!(
                        "Tab {tab_id} is closed or was not found in the browser target list"
                    ),
                })
            }
            count => Err(PyException {
                class: "RuntimeError",
                message: format!(
                    "Tab ID {tab_id} is ambiguous; it matches {count} browser page targets"
                ),
            }),
        }
    }

    fn target_overrides_covered(&self, target_id: &str) -> bool {
        self.stealth
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .targets
            .contains(target_id)
    }

    fn record_stealth_result(&self, target_id: &str, result: Result<(), String>) {
        self.stealth
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .record(target_id, result);
    }

    async fn apply_stealth_to_target(&self, target_id: &str, session: &str) {
        if self.spec.stealth.is_none() && self.spec.emulation.is_none() {
            return;
        }
        let mut result = Ok(());
        if let Some(emulation) = &self.spec.emulation {
            result = apply_emulation(&self.cdp, session, emulation).await;
        }
        if result.is_ok() {
            if let Some(stealth) = &self.spec.stealth {
                let locale = self
                    .spec
                    .emulation
                    .as_ref()
                    .and_then(|emulation| emulation.locale.as_deref());
                result = apply_stealth(&self.cdp, target_id, session, stealth, locale).await;
            }
        }
        self.record_stealth_result(target_id, result);
    }

    async fn focus_target(&mut self, target_id: &str) -> Result<(), PyException> {
        self.cdp
            .send(
                "Target.activateTarget",
                json!({"targetId": target_id}),
                None,
            )
            .await
            .map_err(runtime_error)?;
        let cached = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(target_id)
            .cloned();
        let session = match cached {
            Some(session) => {
                let probe = self.cdp.evaluate(&session, "1 + 1").await;
                match probe {
                    Ok(value) if value.as_i64() == Some(2) => session,
                    _ => {
                        self.sessions
                            .lock()
                            .unwrap_or_else(|error| error.into_inner())
                            .remove(target_id);
                        self.attach_target_session(target_id).await?
                    }
                }
            }
            None => self.attach_target_session(target_id).await?,
        };
        self.sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(target_id.to_string(), session.clone());
        if (self.spec.stealth.is_some() || self.spec.emulation.is_some())
            && !self.target_overrides_covered(target_id)
        {
            self.apply_stealth_to_target(target_id, &session).await;
        }
        self.session = session;
        self.target_id = target_id.to_string();
        Ok(())
    }

    async fn attach_target_session(&self, target_id: &str) -> Result<String, PyException> {
        let attached = self
            .cdp
            .send(
                "Target.attachToTarget",
                json!({"targetId": target_id, "flatten": true}),
                None,
            )
            .await
            .map_err(runtime_error)?;
        let session = attached
            .get("sessionId")
            .and_then(|item| item.as_str())
            .ok_or_else(|| runtime_error("attachToTarget returned no sessionId".to_string()))?
            .to_string();
        if self.spec.stealth.is_some() {
            self.apply_stealth_to_target(target_id, &session).await;
        }
        Ok(session)
    }

    pub async fn helper_get_tabs(&self) -> Result<PyValue, PyException> {
        let pages = self.page_targets().await.map_err(runtime_error)?;
        let mut tabs = Vec::with_capacity(pages.len());
        for info in pages {
            let target_id = info
                .get("targetId")
                .and_then(|item| item.as_str())
                .unwrap_or("")
                .to_string();
            let url = info
                .get("url")
                .and_then(|item| item.as_str())
                .unwrap_or("")
                .to_string();
            let title = match self
                .cdp
                .send("Target.getTargetInfo", json!({"targetId": target_id}), None)
                .await
            {
                Ok(result) => result
                    .get("targetInfo")
                    .and_then(|item| item.get("title"))
                    .and_then(|item| item.as_str())
                    .unwrap_or("")
                    .to_string(),
                Err(_) => String::new(),
            };
            tabs.push(json!({
                "target_id": target_id,
                "url": url,
                "title": title,
                "parent_target_id": Value::Null,
                "active": target_id == self.target_id,
            }));
        }
        Ok(serde_to_py(&Value::Array(tabs)))
    }

    pub async fn helper_switch(&mut self, tab_id: &str) -> Result<PyValue, PyException> {
        let target_id = self.resolve_tab_id(tab_id).await?;
        self.focus_target(&target_id).await?;
        Ok(PyValue::Str(Rc::from(format!(
            "Switched to tab #{}",
            last_four(&target_id)
        ))))
    }

    pub async fn helper_close(&mut self, tab_id: &str) -> Result<PyValue, PyException> {
        let target_id = self.resolve_tab_id(tab_id).await?;
        let closed = self
            .cdp
            .send("Target.closeTarget", json!({"targetId": target_id}), None)
            .await
            .map_err(runtime_error)?;
        if closed.get("success").and_then(|item| item.as_bool()) == Some(false) {
            return Err(runtime_error(
                "Target.closeTarget returned success=false".to_string(),
            ));
        }
        let was_focused = self.target_id == target_id;
        let cached_session = self
            .sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(&target_id);
        if let Some(session) = cached_session {
            let _ = self
                .cdp
                .send(
                    "Target.detachFromTarget",
                    json!({"sessionId": session}),
                    None,
                )
                .await;
            native_debug(format!("close detached session for {target_id}"));
        }
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            let pages = self.page_targets().await.map_err(runtime_error)?;
            let still_open = pages.iter().any(|info| {
                info.get("targetId").and_then(|item| item.as_str()) == Some(target_id.as_str())
            });
            if !still_open || Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        if was_focused {
            let pages = self.page_targets().await.map_err(runtime_error)?;
            if let Some(next) = pages
                .last()
                .and_then(|info| info.get("targetId"))
                .and_then(|item| item.as_str())
                .map(str::to_string)
            {
                if let Err(error) = self.focus_target(&next).await {
                    return Err(PyException {
                        class: "RuntimeError",
                        message: format!(
                            "Tab {tag} is closed, but focus repair failed: {message}",
                            tag = last_four(&target_id),
                            message = error.message
                        ),
                    });
                }
            }
        }
        Ok(PyValue::Str(Rc::from(format!(
            "Closed tab #{}",
            last_four(&target_id)
        ))))
    }

    pub async fn helper_click_new_tab(
        &self,
        selector: &str,
        timeout_ms: u64,
    ) -> Result<PyValue, PyException> {
        let timeout = Duration::from_millis(timeout_ms.max(1));
        let deadline = Instant::now() + timeout;
        native_debug(format!("popup step begin timeout_ms={timeout_ms}"));
        let params = json!({"selector": selector});
        let script = format!("{POPUP_SCRIPT}({params})");
        let value = self
            .cdp
            .evaluate(&self.session, &script)
            .await
            .map_err(|error| PyException {
                class: "EvaluateError",
                message: error,
            })?;
        native_debug(format!(
            "popup script done remaining_ms={}",
            deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
        ));
        let (x, y) = match value.get("status").and_then(|item| item.as_str()) {
            Some("special") => (
                value
                    .get("x")
                    .and_then(|item| item.as_f64())
                    .ok_or_else(|| runtime_error("popup click x".to_string()))?,
                value
                    .get("y")
                    .and_then(|item| item.as_f64())
                    .ok_or_else(|| runtime_error("popup click y".to_string()))?,
            ),
            Some("invalid") => {
                let message = value
                    .get("message")
                    .and_then(|item| item.as_str())
                    .unwrap_or("the selector is not valid CSS");
                return Err(PyException {
                    class: "ValueError",
                    message: format!(
                        "Invalid CSS selector {selector:?} for click_selector_and_wait_for_new_tab(): {message}"
                    ),
                });
            }
            Some("unsupported") => {
                let message = value
                    .get("message")
                    .and_then(|item| item.as_str())
                    .unwrap_or("the selected element is not supported");
                return Err(PyException {
                    class: "TypeError",
                    message: format!(
                        "click_selector_and_wait_for_new_tab() cannot use {selector:?}: {message}"
                    ),
                });
            }
            Some("missing") | None => {
                return Err(PyException {
                    class: "LookupError",
                    message: format!(
                        "No element matches CSS selector {selector:?} within {} seconds",
                        timeout_ms as f64 / 1000.0
                    ),
                });
            }
            Some(other) => {
                return Err(runtime_error(format!(
                    "click_selector_and_wait_for_new_tab() received an unexpected selector status: {other}"
                )));
            }
        };
        let href = value
            .get("href")
            .and_then(|item| item.as_str())
            .unwrap_or("")
            .trim()
            .to_lowercase();
        let expects_navigation = !href.is_empty()
            && !href.starts_with("about:blank")
            && !href.starts_with("javascript:")
            && !href.starts_with('#');
        let pages = self.page_targets().await.map_err(|error| {
            runtime_error(format!(
                "Could not read browser page targets before the popup click: {error}"
            ))
        })?;
        let previous: HashSet<String> = pages
            .iter()
            .filter_map(|info| {
                info.get("targetId")
                    .and_then(|item| item.as_str())
                    .map(str::to_string)
            })
            .collect();
        if !previous.contains(&self.target_id) {
            return Err(runtime_error(
                "The focused page is not present in the browser target list".to_string(),
            ));
        }
        native_debug(format!(
            "popup previous done remaining_ms={}",
            deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
        ));
        // Pointer input acks can be throttled to the next BeginFrame when the
        // tab is backgrounded; make the agent's page the active target first.
        let _ = self
            .cdp
            .send(
                "Target.activateTarget",
                json!({"targetId": self.target_id}),
                None,
            )
            .await;
        let moved_started = Instant::now();
        self.cdp
            .send(
                "Input.dispatchMouseEvent",
                json!({"type":"mouseMoved","x":x,"y":y}),
                Some(&self.session),
            )
            .await
            .map_err(runtime_error)?;
        native_debug(format!(
            "popup mouseMoved took {:?}",
            moved_started.elapsed()
        ));
        let pressed_started = Instant::now();
        self.cdp
            .send(
                "Input.dispatchMouseEvent",
                json!({"type":"mousePressed","x":x,"y":y,"button":"left","clickCount":1}),
                Some(&self.session),
            )
            .await
            .map_err(runtime_error)?;
        native_debug(format!(
            "popup mousePressed took {:?}",
            pressed_started.elapsed()
        ));
        let released_started = Instant::now();
        self.cdp
            .send(
                "Input.dispatchMouseEvent",
                json!({"type":"mouseReleased","x":x,"y":y,"button":"left","clickCount":1}),
                Some(&self.session),
            )
            .await
            .map_err(runtime_error)?;
        native_debug(format!(
            "popup mouseReleased took {:?}",
            released_started.elapsed()
        ));
        self.set_pointer_position((x, y));
        native_debug(format!(
            "popup mouse done remaining_ms={}",
            deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
        ));
        let new_target = loop {
            let pages = self.page_targets().await.map_err(|error| {
                runtime_error(format!(
                    "Could not read browser page targets after the popup click: {error}"
                ))
            })?;
            let new_pages: Vec<&Value> = pages
                .iter()
                .filter(|info| {
                    info.get("targetId")
                        .and_then(|item| item.as_str())
                        .map(|id| !previous.contains(id))
                        .unwrap_or(false)
                })
                .collect();
            let opener_pages: Vec<&Value> = new_pages
                .iter()
                .copied()
                .filter(|info| {
                    info.get("openerId").and_then(|item| item.as_str())
                        == Some(self.target_id.as_str())
                })
                .collect();
            native_debug(format!(
                "popup poll new={:?} opener={:?}",
                new_pages
                    .iter()
                    .filter_map(|info| info.get("targetId").and_then(|v| v.as_str()))
                    .collect::<Vec<_>>(),
                opener_pages
                    .iter()
                    .filter_map(|info| info.get("targetId").and_then(|v| v.as_str()))
                    .collect::<Vec<_>>()
            ));
            let candidates = if opener_pages.is_empty() {
                new_pages
            } else {
                opener_pages
            };
            match candidates.len() {
                1 => {
                    break candidates[0]
                        .get("targetId")
                        .and_then(|item| item.as_str())
                        .map(str::to_string)
                        .ok_or_else(|| runtime_error("popup target has no id".to_string()))?
                }
                count if count > 1 => {
                    return Err(runtime_error(
                        "The click opened more than one new page target".to_string(),
                    ))
                }
                _ => {}
            }
            if Instant::now() >= deadline {
                return Err(PyException {
                    class: "TimeoutError",
                    message: format!(
                        "No new page target appeared within {} seconds",
                        timeout_ms as f64 / 1000.0
                    ),
                });
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        };
        if expects_navigation {
            let attach_started = Instant::now();
            let attached = self
                .cdp
                .send(
                    "Target.attachToTarget",
                    json!({"targetId": new_target, "flatten": true}),
                    None,
                )
                .await;
            native_debug(format!(
                "popup attach took {:?} ok={}",
                attach_started.elapsed(),
                attached.is_ok()
            ));
            if let Ok(attached) = attached {
                if let Some(session) = attached.get("sessionId").and_then(|item| item.as_str()) {
                    self.sessions
                        .lock()
                        .unwrap_or_else(|error| error.into_inner())
                        .insert(new_target.clone(), session.to_string());
                    // The popup renderer can wait for a debugger when it has an
                    // opener; Runtime must be enabled before the resume command
                    // or the page stays on about:blank until the deadline.
                    let enable_started = Instant::now();
                    let enable = self
                        .cdp
                        .send("Runtime.enable", json!({}), Some(session))
                        .await;
                    if (self.spec.stealth.is_some() || self.spec.emulation.is_some())
                        && !self.target_overrides_covered(&new_target)
                    {
                        self.apply_stealth_to_target(&new_target, session).await;
                    }
                    native_debug(format!(
                        "popup enable took {:?} ok={}",
                        enable_started.elapsed(),
                        enable.is_ok()
                    ));
                    let resume_started = Instant::now();
                    let resumed = self
                        .cdp
                        .send("Runtime.runIfWaitingForDebugger", json!({}), Some(session))
                        .await;
                    native_debug(format!(
                        "popup resume took {:?} ok={}",
                        resume_started.elapsed(),
                        resumed.is_ok()
                    ));
                    let mut last_probe_log = Instant::now();
                    while Instant::now() < deadline {
                        let probe = self
                            .cdp
                            .evaluate(
                                session,
                                "({url: location.href || \"\", state: document.readyState || \"\"})",
                            )
                            .await;
                        if std::env::var_os("OPENBROWSER_NATIVE_DEBUG").is_some()
                            && last_probe_log.elapsed() > std::time::Duration::from_millis(300)
                        {
                            last_probe_log = Instant::now();
                            native_debug(format!("popup probe={probe:?}"));
                        }
                        if let Ok(value) = probe {
                            let url = value
                                .get("url")
                                .and_then(|item| item.as_str())
                                .unwrap_or("")
                                .trim();
                            let state = value
                                .get("state")
                                .and_then(|item| item.as_str())
                                .unwrap_or("");
                            if !url.is_empty()
                                && url != "about:blank"
                                && (state == "interactive" || state == "complete")
                            {
                                break;
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    }
                }
            }
        }
        Ok(PyValue::Str(Rc::from(new_target)))
    }

    async fn wait_click_navigation(
        &self,
        token: &Value,
        timeout_ms: u64,
    ) -> Result<(), PyException> {
        let token_repr = token.to_string();
        let check_js = format!(
            "(function(){{ if (window.__obClickNavToken === {token_repr}) return 'same'; return document.readyState || 'loading'; }})()"
        );
        let timeout_seconds = (timeout_ms as f64 / 1000.0).clamp(2.0, 5.0);
        let start = Instant::now();
        let start_window = start + Duration::from_millis(150);
        let deadline = start + Duration::from_secs_f64(timeout_seconds);
        let mut nav_started = false;
        while Instant::now() < deadline {
            match self.cdp.evaluate(&self.session, &check_js).await {
                Ok(state) => match state.as_str() {
                    Some("same") => {
                        if !nav_started && Instant::now() >= start_window {
                            return Ok(());
                        }
                    }
                    Some("interactive") | Some("complete") => return Ok(()),
                    _ => nav_started = true,
                },
                Err(_) => {
                    nav_started = true;
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        Ok(())
    }
}

const POPUP_SCRIPT: &str = r#"(function(params){
let element;
try { element = document.querySelector(params.selector); } catch (error) { return {status:'invalid', message: error.message}; }
if (!element) return {status:'missing'};
if (!(element instanceof HTMLAnchorElement) ||
  element.target.trim().toLowerCase() !== '_blank' ||
  element.hasAttribute('download')) {
  return {status:'unsupported', message:'use a visible target="_blank" anchor'};
}
const rect = element.getBoundingClientRect();
const x = rect.left + rect.width / 2;
const y = rect.top + rect.height / 2;
if (rect.width <= 0 || rect.height <= 0 || x < 0 || y < 0 ||
  x >= window.innerWidth || y >= window.innerHeight) {
  return {status:'unsupported', message:'the anchor is outside the viewport'};
}
const top = document.elementFromPoint(x, y);
if (!top || (top !== element && !element.contains(top))) {
  return {status:'unsupported', message:'the anchor is covered by another element'};
}
return {status:'special', x, y, href: element.getAttribute('href') || ''};
})"#;

fn valid_page_target(info: &Value) -> bool {
    let kind = info
        .get("type")
        .and_then(|item| item.as_str())
        .unwrap_or("");
    if kind != "page" && kind != "tab" {
        return false;
    }
    let url = info.get("url").and_then(|item| item.as_str()).unwrap_or("");
    url.starts_with("http://")
        || url.starts_with("https://")
        || url == "about:blank"
        || url.starts_with("chrome://newtab")
        || url.starts_with("chrome://new-tab-page")
}

fn last_four(value: &str) -> &str {
    let start = value.len().saturating_sub(4);
    &value[start..]
}

fn native_debug(message: String) {
    if std::env::var_os("OPENBROWSER_NATIVE_DEBUG").is_some() {
        eprintln!("[native-debug] {message}");
    }
}

fn runtime_error(message: String) -> PyException {
    PyException {
        class: "RuntimeError",
        message,
    }
}

fn truncate(value: &str, limit: usize) -> String {
    if value.chars().count() <= limit {
        value.to_string()
    } else {
        let mut text: String = value.chars().take(limit).collect();
        text.push_str("...");
        text
    }
}

fn redact_url(value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    match reqwest_like_split(value) {
        Some((scheme, rest)) => {
            let without_user = rest.rsplit_once('@').map(|(_, host)| host).unwrap_or(rest);
            let (path, _query) = without_user.split_once('?').unwrap_or((without_user, ""));
            let had_query = without_user.contains('?');
            if had_query {
                format!("{scheme}://{path}?redacted")
            } else {
                format!("{scheme}://{path}")
            }
        }
        None => value.to_string(),
    }
}

fn reqwest_like_split(value: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = value.split_once("://")?;
    if scheme.is_empty() || rest.is_empty() {
        return None;
    }
    Some((scheme, rest))
}

/// Pointer event interval bounds in milliseconds. Sub-frame intervals of 8 to
/// 16 ms collapse to a near-constant 16 to 17 ms once the browser delivers them
/// to the DOM, which interval-bucketing detectors flag as robotic.
const HUMAN_CLICK_DELAY_MS: (f64, f64) = (8.0, 45.0);
const HUMAN_CLICK_STEPS: (u64, u64) = (6, 16);
/// Slow gap inserted for every [`HUMAN_CLICK_TAIL_EVERY`] pointer samples. The
/// share of uncommon 10 ms interval buckets is what keeps a long session below
/// the detector threshold; see `humanize.py` for the measurement.
const HUMAN_CLICK_TAIL_MS: (f64, f64) = (90.0, 500.0);
const HUMAN_CLICK_TAIL_EVERY: u64 = 6;
/// Upper bound on the delivered pointer speed. The Python helper applies the
/// same bound to the planned step distance.
const HUMAN_CLICK_MAX_SPEED_PX_S: f64 = 3000.0;
/// Resting hand tremor measured from mouse cursor signals: mean 6.81 Hz,
/// median 6 Hz over 19 million searchers (npj Digital Medicine 2019,
/// https://www.nature.com/articles/s41746-019-0171-4).
const HUMAN_CLICK_TREMOR_HZ: (f64, f64) = (8.0, 12.0);

struct HumanClickPlan {
    points: Vec<(f64, f64)>,
    delays_ms: Vec<u64>,
    hold_ms: u64,
}

fn human_click_unit(seed: &mut u64, minimum: f64, maximum: f64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let unit = ((*seed >> 11) as f64) / ((1_u64 << 53) as f64);
    minimum + (maximum - minimum) * unit
}

struct HumanClickShape {
    start: (f64, f64),
    target: (f64, f64),
    steps: u64,
    curve: f64,
    tremor: f64,
    tremor_hz: f64,
    phase: f64,
}

/// Points and effective gaps; tremor phase advances with real time, and each
/// gap is floored so no step exceeds the speed bound.
fn human_click_points(shape: &HumanClickShape, gaps: &[f64]) -> (Vec<(f64, f64)>, Vec<f64>) {
    let (start_x, start_y) = shape.start;
    let dx = shape.target.0 - start_x;
    let dy = shape.target.1 - start_y;
    let steps = shape.steps;
    let distance = (dx * dx + dy * dy).sqrt();
    let (perpendicular_x, perpendicular_y) = if distance > 0.0 {
        (-dy / distance, dx / distance)
    } else {
        (0.0, 0.0)
    };
    let mut points = Vec::with_capacity(steps as usize);
    let mut effective = Vec::with_capacity(steps as usize);
    let mut elapsed_ms = 0.0;
    let mut previous = shape.start;
    for index in 1..=steps {
        let t = index as f64 / steps as f64;
        let progress = 10.0 * t.powi(3) - 15.0 * t.powi(4) + 6.0 * t.powi(5);
        let curve_offset = (std::f64::consts::PI * t).sin() * shape.curve;
        let angle =
            2.0 * std::f64::consts::PI * shape.tremor_hz * elapsed_ms / 1000.0 + shape.phase;
        let fade = 1.0 - 0.5 * t;
        let point = (
            start_x
                + dx * progress
                + perpendicular_x * curve_offset
                + angle.sin() * shape.tremor * fade,
            start_y
                + dy * progress
                + perpendicular_y * curve_offset
                + angle.cos() * shape.tremor * fade,
        );
        let step_distance =
            ((point.0 - previous.0).powi(2) + (point.1 - previous.1).powi(2)).sqrt();
        let gap =
            gaps[(index - 1) as usize].max(step_distance / HUMAN_CLICK_MAX_SPEED_PX_S * 1000.0);
        points.push(point);
        effective.push(gap);
        elapsed_ms += gap;
        previous = point;
    }
    (points, effective)
}

fn human_click_target_offset(seed: u64, width: f64, height: f64) -> (f64, f64) {
    let bias_x = if seed & 1 == 0 { -1.0 } else { 1.0 };
    let bias_y = if seed & 2 == 0 { -1.0 } else { 1.0 };
    let offset_x = if width >= 24.0 {
        (width * 0.12).clamp(4.0, 12.0) * bias_x
    } else {
        0.0
    };
    let offset_y = if height >= 18.0 {
        (height * 0.12).clamp(4.0, 8.0) * bias_y
    } else {
        0.0
    };
    (offset_x, offset_y)
}

fn human_click_plan(mut seed: u64, start: (f64, f64), x: f64, y: f64) -> HumanClickPlan {
    let (start_x, start_y) = start;
    let dx = x - start_x;
    let dy = y - start_y;
    let distance = (dx * dx + dy * dy).sqrt();
    let travel_ms =
        (150.0 + 0.7 * distance).clamp(150.0, 600.0) * human_click_unit(&mut seed, 0.9, 1.1);
    let initial_sample_ms =
        human_click_unit(&mut seed, HUMAN_CLICK_DELAY_MS.0, HUMAN_CLICK_DELAY_MS.1);
    let steps = ((travel_ms / initial_sample_ms).round() as u64)
        .clamp(HUMAN_CLICK_STEPS.0, HUMAN_CLICK_STEPS.1);
    let tail_count = steps / HUMAN_CLICK_TAIL_EVERY;
    let mut order: Vec<u64> = (1..=steps).collect();
    for index in (1..order.len()).rev() {
        let pick = human_click_unit(&mut seed, 0.0, (index + 1) as f64) as usize;
        order.swap(index, pick.min(index));
    }
    let tails: HashSet<u64> = order.into_iter().take(tail_count as usize).collect();
    let planned_ms: Vec<f64> = (1..=steps)
        .map(|index| {
            let (low, high) = if tails.contains(&index) {
                HUMAN_CLICK_TAIL_MS
            } else {
                HUMAN_CLICK_DELAY_MS
            };
            human_click_unit(&mut seed, low, high)
        })
        .collect();
    let curve = human_click_unit(&mut seed, 2.0, 8.0) * if seed & 1 == 0 { 1.0 } else { -1.0 };
    let tremor = human_click_unit(&mut seed, 1.2, 2.4);
    let tremor_hz = human_click_unit(&mut seed, HUMAN_CLICK_TREMOR_HZ.0, HUMAN_CLICK_TREMOR_HZ.1);
    let phase = human_click_unit(&mut seed, 0.0, 2.0 * std::f64::consts::PI);
    // The speed floor lengthens some gaps after the geometry is known, so a
    // second pass advances tremor phase by the effective times, not the plan.
    let shape = HumanClickShape {
        start: (start_x, start_y),
        target: (x, y),
        steps,
        curve,
        tremor,
        tremor_hz,
        phase,
    };
    let (_, first_pass) = human_click_points(&shape, &planned_ms);
    let (points, effective) = human_click_points(&shape, &first_pass);
    let delays_ms: Vec<u64> = effective.iter().map(|gap| gap.ceil() as u64).collect();
    HumanClickPlan {
        points,
        delays_ms,
        hold_ms: human_click_unit(&mut seed, 50.0, 200.0).round() as u64,
    }
}

struct HumanTypeStep {
    character: char,
    hold_ms: u64,
    gap_ms: u64,
    typo: Option<char>,
    typo_notice_ms: u64,
    typo_correction_ms: u64,
}

struct HumanTypingState {
    tag: String,
    value: String,
    selection_start: Option<usize>,
    selection_end: Option<usize>,
    editable: bool,
    focused: bool,
    read_only: bool,
    disabled: bool,
}

const HUMAN_TYPING_STATE_SCRIPT: &str = r#"(() => {
  let element = document.activeElement;
  while (element && element.shadowRoot && element.shadowRoot.activeElement) {
    element = element.shadowRoot.activeElement;
  }
  if (!element) return {status: 'missing'};
  const tag = element.tagName ? element.tagName.toLowerCase() : '';
  const editable = tag === 'input' || tag === 'textarea' || element.isContentEditable === true;
  if (!editable) return {status: 'not_editable', tag};
  const root = typeof element.getRootNode === 'function' ? element.getRootNode() : document;
  return {
    status: 'ok', tag, editable,
    focused: Boolean(root && root.activeElement === element),
    read_only: Boolean(element.readOnly),
    disabled: Boolean(element.disabled),
    value: typeof element.value === 'string' ? element.value : null,
    selection_start: typeof element.selectionStart === 'number' ? element.selectionStart : null,
    selection_end: typeof element.selectionEnd === 'number' ? element.selectionEnd : null
  };
})()"#;

fn human_type_require_editable(
    state: &HumanTypingState,
    typo_rate: f64,
    value_only: bool,
) -> Result<(), PyException> {
    if !state.editable {
        return Err(PyException {
            class: "LookupError",
            message: "human_type() needs a focused input, textarea, or contenteditable element; click the field first".to_string(),
        });
    }
    if !state.focused {
        return Err(PyException {
            class: "LookupError",
            message: "human_type() lost focus during typing".to_string(),
        });
    }
    if state.read_only || state.disabled {
        return Err(PyException {
            class: "LookupError",
            message: "human_type() cannot type into a read-only or disabled field".to_string(),
        });
    }
    if typo_rate > 0.0 {
        if state.tag != "input" && state.tag != "textarea" {
            return Err(PyException {
                class: "ValueError",
                message: "human_type() typo_rate requires a focused input or textarea".to_string(),
            });
        }
        if !value_only && (state.selection_start.is_none() || state.selection_end.is_none()) {
            return Err(PyException {
                class: "ValueError",
                message: "human_type() typo_rate requires a field that exposes a text selection"
                    .to_string(),
            });
        }
    }
    Ok(())
}

fn replace_typed_selection(value: &str, start: usize, end: usize, text: &str) -> String {
    let char_count = value.chars().count();
    let start_byte = value
        .char_indices()
        .nth(start.min(char_count))
        .map(|(index, _)| index)
        .unwrap_or(value.len());
    let end_byte = value
        .char_indices()
        .nth(end.min(char_count).max(start.min(char_count)))
        .map(|(index, _)| index)
        .unwrap_or(value.len());
    format!("{}{}{}", &value[..start_byte], text, &value[end_byte..])
}

fn human_type_wrong(character: char, seed: &mut u64) -> Option<char> {
    let lower = character.to_ascii_lowercase();
    let choices = match lower {
        'a' => "sqwz",
        'b' => "vghn",
        'c' => "xdfv",
        'd' => "serfc",
        'e' => "wsdr",
        'f' => "drtgv",
        'g' => "ftyhb",
        'h' => "gyujn",
        'i' => "ujko",
        'j' => "huikn",
        'k' => "jiolm",
        'l' => "kop",
        'm' => "njk",
        'n' => "bhjm",
        'o' => "iklp",
        'p' => "ol",
        'q' => "wa",
        'r' => "edft",
        's' => "awedxz",
        't' => "rfgy",
        'u' => "yhji",
        'v' => "cfgb",
        'w' => "qase",
        'x' => "zsdc",
        'y' => "tghu",
        'z' => "asx",
        ' ' => "v",
        '.' => ",",
        ',' => ".",
        '-' => "=",
        '=' => "-",
        '/' => ";",
        ';' => "'",
        ':' => "'",
        '\'' => ";",
        '"' => "'",
        '[' => "]",
        ']' => "[",
        '\\' => "/",
        '!' => "@",
        '@' => "!",
        '?' => "/",
        '+' => "=",
        '_' => "-",
        _ => return None,
    };
    let index =
        (human_click_unit(seed, 0.0, 1.0) * choices.chars().count() as f64).floor() as usize;
    choices.chars().nth(index.min(choices.chars().count() - 1))
}

fn human_type_code(character: char) -> String {
    if character.is_ascii_alphabetic() {
        return format!("Key{}", character.to_ascii_uppercase());
    }
    if character.is_ascii_digit() {
        return format!("Digit{character}");
    }
    match character {
        ' ' => "Space",
        '.' => "Period",
        ',' => "Comma",
        '-' | '_' => "Minus",
        '/' | '?' => "Slash",
        ';' | ':' => "Semicolon",
        '=' | '+' => "Equal",
        '\'' | '"' => "Quote",
        '[' => "BracketLeft",
        ']' => "BracketRight",
        '\\' => "Backslash",
        '@' => "Digit2",
        '!' => "Digit1",
        _ => "",
    }
    .to_string()
}

fn human_type_shift(character: char) -> bool {
    character.is_ascii_uppercase() || "!@#$%^&*()_+{}|:\"<>?~".contains(character)
}

fn human_type_gap(seed: &mut u64) -> u64 {
    let mu = (95.0_f64).ln() - 0.5 * 0.50_f64.powi(2);
    let first = human_click_unit(seed, 1e-6, 1.0);
    let second = human_click_unit(seed, 0.0, 1.0);
    let normal = (-2.0 * first.ln()).sqrt() * (2.0 * std::f64::consts::PI * second).cos();
    ((mu + 0.50 * normal).exp()).clamp(35.0, 300.0).round() as u64
}

fn human_type_plan(mut seed: u64, text: &str, typo_rate: f64) -> Vec<HumanTypeStep> {
    let hesitation_every = 12 + (seed % 9) as usize;
    let mut steps = Vec::new();
    for (index, character) in text.chars().enumerate() {
        let hold_ms = 70 + seed % 71;
        let mut gap_ms = human_type_gap(&mut seed);
        if " .,;:!?".contains(character) {
            gap_ms += human_click_unit(&mut seed, 40.0, 120.0).round() as u64;
        }
        if index > 0 && index % hesitation_every == 0 {
            gap_ms += human_click_unit(&mut seed, 120.0, 350.0).round() as u64;
        }
        let typo = if typo_rate > 0.0 && human_click_unit(&mut seed, 0.0, 1.0) < typo_rate {
            human_type_wrong(character, &mut seed)
        } else {
            None
        };
        steps.push(HumanTypeStep {
            character,
            hold_ms,
            gap_ms,
            typo,
            typo_notice_ms: if typo.is_some() {
                human_click_unit(&mut seed, 180.0, 400.0).round() as u64
            } else {
                0
            },
            typo_correction_ms: if typo.is_some() {
                human_click_unit(&mut seed, 50.0, 130.0).round() as u64
            } else {
                0
            },
        });
    }
    steps
}

const HUMAN_CLICK_SCRIPT: &str = r#"(function(params){
let candidates;
try { candidates = Array.from(document.querySelectorAll(params.selector)); } catch (error) { return {status:'invalid', message: error.message}; }
if (!candidates.length) return {status:'missing'};
const element = params.visibleOnly ? candidates.find(candidate => {
  if (candidate.hidden || candidate.disabled) return false;
  if (candidate.closest('[hidden], [aria-hidden="true"]')) return false;
  const style = getComputedStyle(candidate);
  if (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse') return false;
  const rect = candidate.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
}) : candidates[0];
if (!element) return {status:'missing'};
const anchor = element.closest('a');
if (anchor && (anchor.target.trim().toLowerCase() === '_blank' || anchor.hasAttribute('download'))) {
  return {status:'special', message:'use click_selector_and_wait_for_new_tab() or wait_for_download() for this target'};
}
const rect = element.getBoundingClientRect();
const x = rect.left + rect.width / 2;
const y = rect.top + rect.height / 2;
if (x < 0 || y < 0 || x >= window.innerWidth || y >= window.innerHeight) return {status:'hidden'};
const top = document.elementFromPoint(x, y);
if (!top || (top !== element && !element.contains(top))) return {status:'covered'};
const form = element.form || element.closest('form');
const bypassValidation = element instanceof HTMLButtonElement && element.formNoValidate;
const isSubmit = ((element instanceof HTMLButtonElement && (element.type || 'submit').toLowerCase() === 'submit' && !!form) ||
  (element instanceof HTMLInputElement && (element.type || '').toLowerCase() === 'submit' && !!form)) &&
  (bypassValidation || typeof form.checkValidity !== 'function' || form.checkValidity());
const href = anchor ? (anchor.getAttribute('href') || '').trim() : '';
const isNavLink = !!href && !href.startsWith('#') && !href.toLowerCase().startsWith('javascript:');
const mayNavigate = isSubmit || isNavLink;
const navToken = params.arm === false || !mayNavigate
  ? null
  : (window.__obClickNavToken = (window.__obClickNavToken || 0) + 1);
return {status:'ok', x, y, width: rect.width, height: rect.height, mayNavigate, navToken};
})"#;

const CLICK_TEXT_RETRY_HINT: &str = "Retry with exact=False when the visible label is part of a longer row, timeout=5.0 for late content, or get_browser_state_summary(include_screenshot=False) to inspect the page.";

const CLICK_TEXT_SCRIPT: &str = r#"(function(params){
const norm = value => String(value || '').replace(/\s+/g, ' ').trim();
const visible = element => {
  if (!element || element.hidden || element.disabled) return false;
  if (element.closest('[hidden], [aria-hidden="true"]')) return false;
  const style = getComputedStyle(element);
  if (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse') return false;
  const rect = element.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
};
const target = norm(params.text);
const wanted = params.exact ? target : target.toLowerCase();
let candidates;
try {
  candidates = Array.from(document.querySelectorAll('button,a,label,input[type="submit"],input[type="button"],[role="button"],[role="option"],[role="radio"],[role="checkbox"],[role="tab"],[role="link"],[role="menuitem"],li'));
} catch (error) {
  return {status:'invalid', message: error.message};
}
const labelParts = value => String(value || '')
  .split(/[\n|;]|\.\s+/).map(norm).filter(Boolean);
const names = element => {
  const values = [];
  const seen = new Set();
  const add = value => {
    const normalized = norm(value);
    if (!normalized || seen.has(normalized)) return;
    seen.add(normalized);
    values.push(normalized);
  };
  for (const value of [
    element.innerText, element.textContent, element.value,
    element.getAttribute('aria-label'), element.getAttribute('title'),
    element.getAttribute('alt')
  ]) add(value);
  const countLike = value => /^\s*\d[\d,]*(?:\s|$)/.test(String(value || ''));
  const actionSegment = value => {
    const parts = labelParts(value);
    if (parts.length < 2) return '';
    const first = parts[0];
    const last = parts[parts.length - 1];
    if (countLike(first) && !countLike(last)) return last;
    if (countLike(last) && !countLike(first)) return first;
    return '';
  };
  for (const value of [element.getAttribute('aria-label'), element.getAttribute('title')]) {
    add(actionSegment(value));
  }
  return values;
};
const matches = candidates.filter(element => {
  if (!visible(element)) return false;
  if (params.role) {
    const actual = element.getAttribute('role') || element.tagName.toLowerCase();
    if (actual !== params.role) return false;
  }
  const values = names(element);
  return params.exact
    ? values.includes(target)
    : values.some(value => value.toLowerCase().includes(wanted));
});
if (!matches.length) return {status:'missing'};
const element = matches[0];
if (element instanceof HTMLAnchorElement &&
  (element.target.trim().toLowerCase() === '_blank' || element.hasAttribute('download'))) {
  return {status:'special', element_id: element.id || null};
}
const form = element.form || element.closest('form');
const isSubmit = (
  (element instanceof HTMLButtonElement &&
    (element.type || 'submit').toLowerCase() === 'submit' && !!form) ||
  (element instanceof HTMLInputElement &&
    (element.type || '').toLowerCase() === 'submit' && !!form)
) && (typeof form.checkValidity !== 'function' || form.checkValidity());
const href = element instanceof HTMLAnchorElement
  ? (element.getAttribute('href') || '').trim()
  : '';
const isNavLink = (
  !!href && !href.startsWith('#') && !href.toLowerCase().startsWith('javascript:')
);
let mayNavigate = isSubmit || isNavLink;
const navToken = mayNavigate
  ? (window.__obClickNavToken = (window.__obClickNavToken || 0) + 1)
  : null;
let clickEvent = null;
let submitEvent = null;
const captureClick = event => { clickEvent = event; };
const captureSubmit = event => { submitEvent = event; };
if (mayNavigate) {
  window.addEventListener('click', captureClick, true);
  document.addEventListener('submit', captureSubmit, true);
}
element.click();
if (mayNavigate) {
  window.removeEventListener('click', captureClick, true);
  document.removeEventListener('submit', captureSubmit, true);
  const preventedByParent = Boolean(
    (clickEvent && clickEvent.defaultPrevented) ||
    (submitEvent && submitEvent.defaultPrevented)
  );
  if (preventedByParent) mayNavigate = false;
}
return mayNavigate ? {status:'matched', mayNavigate:true, navToken} : {status:'matched'};
})(__PARAMS__)"#;

const FILL_BY_LABEL_SCRIPT: &str = r#"(function(params){
const norm = value => String(value || '').replace(/\s+/g, ' ').trim();
const matches = value => {
  const actual = norm(value);
  return params.exact
    ? actual === norm(params.label)
    : actual.toLowerCase().includes(norm(params.label).toLowerCase());
};
const visible = element => {
  if (!element || element.hidden || element.disabled) return false;
  if (element.closest('[hidden], [aria-hidden="true"]')) return false;
  const style = getComputedStyle(element);
  if (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse') return false;
  const rect = element.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
};
const inputs = Array.from(
  document.querySelectorAll('input:not([type="hidden"]),textarea')
).filter(visible);
let element = null;
for (const input of inputs) {
  for (const value of [input.getAttribute('aria-label'), input.getAttribute('placeholder')]) {
    if (value && matches(value)) { element = input; break; }
  }
  if (element) break;
  let labels = input.labels ? Array.from(input.labels) : [];
  if (!labels.length && input.id) {
    labels = Array.from(document.querySelectorAll('label[for="' + CSS.escape(input.id) + '"]'));
  }
  if (!labels.length) {
    const parent = input.closest('label');
    if (parent) labels = [parent];
  }
  if (labels.some(item => matches(item.innerText || item.textContent))) {
    element = input;
    break;
  }
  if (!element && (matches(input.getAttribute('name')) || matches(input.id))) element = input;
}
if (!element) return {status:'missing'};
if (!(element instanceof HTMLInputElement || element instanceof HTMLTextAreaElement)) {
  return {status:'unsupported', message:'use a standard input or textarea'};
}
const nonTextInputTypes = [
  'button', 'checkbox', 'file', 'hidden', 'image', 'radio', 'reset', 'submit'
];
if (element instanceof HTMLInputElement && nonTextInputTypes.includes(element.type)) {
  return {
    status: 'unsupported',
    message: 'use click_text() or an indexed helper for this input type'
  };
}
const prototype = element instanceof HTMLTextAreaElement
  ? HTMLTextAreaElement.prototype
  : HTMLInputElement.prototype;
const setter = Object.getOwnPropertyDescriptor(prototype, 'value')?.set;
if (!setter) return {status: 'unsupported', message: 'the native value setter is unavailable'};
setter.call(element, params.text);
element.dispatchEvent(new Event('input', {bubbles: true}));
element.dispatchEvent(new Event('change', {bubbles: true}));
return {status: 'matched'};
})(__PARAMS__)"#;

const CLICK_SYNTHETIC_SCRIPT: &str = r#"(function(params){
let candidates;
try { candidates = Array.from(document.querySelectorAll(params.selector)); } catch (error) { return {status:'invalid', message: error.message}; }
if (!candidates.length) return {status:'missing'};
let element = params.visibleOnly ? candidates.find(candidate => {
  if (candidate.hidden || candidate.disabled) return false;
  if (candidate.closest('[hidden], [aria-hidden="true"]')) return false;
  const style = getComputedStyle(candidate);
  if (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse') return false;
  const rect = candidate.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
}) : candidates[0];
if (!element) return {status:'missing'};
if (element.isContentEditable) {
  const rect = element.getBoundingClientRect();
  const x = rect.left + rect.width / 2;
  const y = rect.top + rect.height / 2;
  if (rect.width > 0 && rect.height > 0 && x >= 0 && y >= 0 && x < window.innerWidth && y < window.innerHeight) {
    return {status:'editable', x, y};
  }
  element.focus();
  return {status:'matched'};
}
const anchor = element.closest('a');
if (anchor && (anchor.target.trim().toLowerCase() === '_blank' || anchor.hasAttribute('download'))) {
  return {status:'special', element_id: element.id || anchor.id || null};
}
const form = element.form || element.closest('form');
const bypassValidation = element instanceof HTMLButtonElement && element.formNoValidate;
const isSubmit = ((element instanceof HTMLButtonElement && (element.type || 'submit').toLowerCase() === 'submit' && !!form) ||
  (element instanceof HTMLInputElement && (element.type || '').toLowerCase() === 'submit' && !!form)) &&
  (bypassValidation || typeof form.checkValidity !== 'function' || form.checkValidity());
const href = anchor ? (anchor.getAttribute('href') || '').trim() : '';
const isNavLink = !!href && !href.startsWith('#') && !href.toLowerCase().startsWith('javascript:');
let mayNavigate = isSubmit || isNavLink;
const navToken = mayNavigate ? (window.__obClickNavToken = (window.__obClickNavToken || 0) + 1) : null;
let clickEvent = null;
let submitEvent = null;
const captureClick = event => { clickEvent = event; };
const captureSubmit = event => { submitEvent = event; };
if (mayNavigate) {
  window.addEventListener('click', captureClick, true);
  document.addEventListener('submit', captureSubmit, true);
}
element.click();
if (mayNavigate) {
  window.removeEventListener('click', captureClick, true);
  document.removeEventListener('submit', captureSubmit, true);
  const prevented = Boolean((clickEvent && clickEvent.defaultPrevented) || (submitEvent && submitEvent.defaultPrevented));
  if (prevented) mayNavigate = false;
}
return mayNavigate ? {status:'matched', mayNavigate: true, navToken} : {status:'matched'};
})"#;

impl Browser {
    pub fn downloads_dir(&self) -> String {
        self.spec.downloads_dir.clone()
    }

    pub fn download_events(&self) -> Arc<Mutex<Vec<Value>>> {
        self.download_events.clone()
    }
}

pub struct DownloadArm {
    baseline: HashMap<String, (u64, f64)>,
    event_index: usize,
    requested_at: f64,
    timeout_ms: u64,
    receiver: tokio::sync::broadcast::Receiver<Value>,
}

pub async fn arm_download(browser: &Browser, timeout_ms: u64) -> DownloadArm {
    DownloadArm {
        baseline: download_baseline(&browser.spec.downloads_dir),
        event_index: browser.download_events.lock().await.len(),
        requested_at: created_at_secs(),
        timeout_ms,
        receiver: browser.cdp.subscribe(),
    }
}

pub async fn wait_download_redacted_armed(
    downloads_dir: &str,
    download_events: Arc<Mutex<Vec<serde_json::Value>>>,
    arm: DownloadArm,
) -> Result<PyValue, PyException> {
    let timeout_ms = arm.timeout_ms;
    let mut waiter = DownloadWaiter {
        baseline: arm.baseline,
        timeout: Duration::from_millis(timeout_ms),
        armed: Instant::now(),
        requested_at: arm.requested_at,
        event_index: arm.event_index,
        receiver: arm.receiver,
    };
    let outcome = wait_download(downloads_dir, &mut waiter)
        .await
        .map_err(|error| PyException {
            class: "TimeoutError",
            message: error,
        })?;
    let events = download_events.lock().await;
    let begun = events[waiter.event_index.min(events.len())..]
        .iter()
        .find(|event| {
            event.get("method").and_then(|item| item.as_str()) == Some("Browser.downloadWillBegin")
        })
        .cloned();
    drop(events);
    let params = begun
        .as_ref()
        .and_then(|event| event.get("params"))
        .cloned()
        .unwrap_or(Value::Null);
    let guid = params
        .get("guid")
        .and_then(|item| item.as_str())
        .unwrap_or("");
    let redacted_ref = if guid.is_empty() {
        String::new()
    } else {
        let mut hasher = Sha256::new();
        hasher.update(guid.as_bytes());
        hex::encode(&hasher.finalize()[..6])
    };
    let url = redact_url(
        params
            .get("url")
            .and_then(|item| item.as_str())
            .unwrap_or(""),
    );
    let file_name = params
        .get("suggestedFilename")
        .and_then(|item| item.as_str())
        .map(str::to_string)
        .or_else(|| {
            outcome
                .get("file_name")
                .and_then(|item| item.as_str())
                .map(str::to_string)
        })
        .unwrap_or_default();
    let path = outcome.get("path").cloned().unwrap_or(Value::Null);
    let file_size = outcome.get("file_size").cloned().unwrap_or(Value::Null);
    let file_type = Path::new(&file_name)
        .extension()
        .map(|ext| ext.to_string_lossy().to_lowercase());
    let finished_at = created_at_secs();
    Ok(serde_to_py(&json!({
        "auto_download": false,
        "detail": Value::Null,
        "download_ref": redacted_ref,
        "duration_ms": (finished_at - waiter.requested_at).max(0.0) * 1000.0,
        "error": Value::Null,
        "file_name": truncate(&file_name, 300),
        "file_size": file_size,
        "file_type": file_type,
        "finished_at": finished_at,
        "from_cache": false,
        "mime_type": Value::Null,
        "path": truncate(path.as_str().unwrap_or(""), 300),
        "phase": "completed",
        "rejected": false,
        "requested_at": waiter.requested_at,
        "source": "cdp",
        "stage": Value::Null,
        "terminal": true,
        "url": url,
    })))
}

pub fn binary_sha256() -> String {
    static CACHED: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    memoized_digest(&CACHED, compute_binary_sha256)
}

fn memoized_digest(
    cache: &std::sync::OnceLock<String>,
    compute: impl FnOnce() -> String,
) -> String {
    if let Some(sha) = cache.get() {
        return sha.clone();
    }
    let sha = compute();
    if sha.is_empty() {
        return sha;
    }
    let _ = cache.set(sha.clone());
    sha
}

fn compute_binary_sha256() -> String {
    use std::time::SystemTime;
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("openbrowser-ai"));
    let metadata = std::fs::metadata(&exe);
    let size = metadata.as_ref().map(|item| item.len()).unwrap_or(0);
    let mtime = metadata
        .and_then(|item| item.modified())
        .ok()
        .and_then(|time| time.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let cache_path = std::env::var_os("OPENBROWSER_CONFIG_DIR")
        .map(PathBuf::from)
        .map(|dir| dir.join("native-binary-sha256.json"));
    if let Some(cache_path) = &cache_path {
        if let Ok(text) = std::fs::read_to_string(cache_path) {
            if let Ok(cache) = serde_json::from_str::<Value>(&text) {
                let same_path = cache.get("path").and_then(|item| item.as_str())
                    == Some(exe.to_string_lossy().as_ref());
                let same_size = cache.get("size").and_then(|item| item.as_u64()) == Some(size);
                let same_mtime = cache.get("mtime").and_then(|item| item.as_u64()) == Some(mtime);
                if same_path && same_size && same_mtime {
                    if let Some(sha) = cache.get("sha256").and_then(|item| item.as_str()) {
                        return sha.to_string();
                    }
                }
            }
        }
    }
    let sha = match std::fs::read(&exe) {
        Ok(bytes) => hex::encode(Sha256::digest(&bytes)),
        Err(_) => String::new(),
    };
    if let (Some(cache_path), false) = (&cache_path, sha.is_empty()) {
        let cache = json!({
            "path": exe.to_string_lossy(),
            "size": size,
            "mtime": mtime,
            "sha256": sha,
        });
        let _ = std::fs::write(cache_path, cache.to_string());
    }
    sha
}

pub fn native_receipt(
    program_sha256: &str,
    program_template_sha256: &str,
    recognizer_version: &str,
    browser: &Browser,
    context_id: Option<&str>,
) -> Value {
    let stealth_state = browser
        .stealth
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let mut receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "recognizer_version": recognizer_version,
        "program_sha256": program_sha256,
        "program_template_sha256": program_template_sha256,
        "binary_sha256": binary_sha256(),
        "spec_sha256": browser.spec.spec_sha256,
        "native_executed": true,
        "fallback_reason": null,
        "effective_launch": {
            "argv_sha256": browser.argv_sha256,
            "argv_template_sha256": browser.argv_template_sha256,
            "blank_page_policy": browser.blank_page_policy,
            "blank_page_appended": browser.blank_page_appended,
            "profile_pristine": browser.profile_pristine,
        },
        "browser": {
            "pid": browser.pid,
            "start_time": browser.start_time,
            "executable_sha256": browser.executable_sha256,
            "transport": "pipe",
        },
        "stealth": {
            "requested": browser.spec.stealth.is_some(),
            "applied": stealth_state.receipt_applied(),
            "error": stealth_state.error.clone(),
            "targets": stealth_state.targets.len(),
        },
        "emulation": {
            "requested": browser.spec.emulation.is_some(),
            "applied": stealth_state.emulation_receipt_applied(),
            "error": stealth_state.emulation_error.clone(),
        },
    });
    if let Some(context_id) = context_id {
        receipt["schema"] = json!(RECEIPT_SCHEMA_V3);
        receipt["surface"] = json!("mcp");
        receipt["context_id"] = json!(context_id);
    }
    receipt
}

pub fn attach_native_receipt(
    mut result: Value,
    program_sha256: &str,
    program_template_sha256: &str,
    recognizer_version: &str,
    browser: &Browser,
    context_id: Option<&str>,
) -> Value {
    if let Some(map) = result.as_object_mut() {
        map.insert(
            "_native_runtime".to_string(),
            native_receipt(
                program_sha256,
                program_template_sha256,
                recognizer_version,
                browser,
                context_id,
            ),
        );
    }
    result
}

pub fn argv_hashes(args: &[String]) -> (String, String) {
    let raw = canonical_sha256(&Value::Array(
        args.iter().cloned().map(Value::String).collect(),
    ));
    let template_args: Vec<Value> = args
        .iter()
        .map(|argument| {
            let value = if argument.starts_with("--user-data-dir=") {
                "--user-data-dir=<profile>".to_string()
            } else if argument.starts_with("--openbrowser-instance-id=") {
                "--openbrowser-instance-id=<instance>".to_string()
            } else {
                argument.clone()
            };
            Value::String(value)
        })
        .collect();
    let template = canonical_sha256(&Value::Array(template_args));
    (raw, template)
}

fn spawn_executable_hash(path: &str, config_dir: &str) -> tokio::task::JoinHandle<String> {
    let path = path.to_string();
    let config_dir = config_dir.to_string();
    tokio::task::spawn_blocking(move || executable_sha256(&path, &config_dir))
}

fn executable_sha256(path: &str, config_dir: &str) -> String {
    use std::time::SystemTime;
    let metadata = std::fs::metadata(path);
    let size = metadata.as_ref().map(|item| item.len()).unwrap_or(0);
    let mtime = metadata
        .and_then(|item| item.modified())
        .ok()
        .and_then(|time| time.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let cache_path = Path::new(config_dir).join("native-executable-sha256.json");
    if let Ok(text) = std::fs::read_to_string(&cache_path) {
        if let Ok(cache) = serde_json::from_str::<Value>(&text) {
            let cached_path = cache.get("path").and_then(|item| item.as_str());
            let cached_size = cache.get("size").and_then(|item| item.as_u64());
            let cached_mtime = cache.get("mtime").and_then(|item| item.as_u64());
            let cached_sha = cache.get("sha256").and_then(|item| item.as_str());
            if cached_path == Some(path) && cached_size == Some(size) && cached_mtime == Some(mtime)
            {
                if let Some(sha) = cached_sha {
                    return sha.to_string();
                }
            }
        }
    }
    let sha = match std::fs::File::open(path) {
        Ok(mut file) => {
            let mut hasher = Sha256::new();
            let mut buffer = [0u8; 1024 * 1024];
            loop {
                match file.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(count) => hasher.update(&buffer[..count]),
                    Err(_) => {
                        hasher = Sha256::new();
                        break;
                    }
                }
            }
            hex::encode(hasher.finalize())
        }
        Err(_) => String::new(),
    };
    let _ = std::fs::create_dir_all(config_dir);
    let cache = json!({"path": path, "size": size, "mtime": mtime, "sha256": sha});
    let _ = std::fs::write(&cache_path, cache.to_string());
    sha
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proc_stat_line(pid: u32, comm: &str, start_ticks: u64) -> String {
        let mut tokens = vec!["S".to_string()];
        for field in 4..22 {
            tokens.push(field.to_string());
        }
        tokens.push(start_ticks.to_string());
        tokens.push("0".to_string());
        tokens.push("0".to_string());
        format!("{pid} ({comm}) {}", tokens.join(" "))
    }

    #[test]
    fn memoized_digest_computes_once_and_reuses() {
        let cache = std::sync::OnceLock::new();
        let calls = std::cell::Cell::new(0);
        let first = memoized_digest(&cache, || {
            calls.set(calls.get() + 1);
            "a".repeat(64)
        });
        let second = memoized_digest(&cache, || {
            calls.set(calls.get() + 1);
            "b".repeat(64)
        });
        assert_eq!(calls.get(), 1);
        assert_eq!(first, second);
        assert_eq!(first, "a".repeat(64));
    }

    #[test]
    fn memoized_digest_does_not_cache_empty() {
        let cache = std::sync::OnceLock::new();
        let first = memoized_digest(&cache, String::new);
        assert!(first.is_empty());
        let second = memoized_digest(&cache, || "c".repeat(64));
        assert_eq!(second, "c".repeat(64));
        assert_eq!(memoized_digest(&cache, String::new), "c".repeat(64));
    }

    #[test]
    fn binary_sha256_is_stable_hex() {
        let first = binary_sha256();
        let second = binary_sha256();
        assert_eq!(first, second);
        assert_eq!(first.len(), 64);
        assert!(first.chars().all(|ch| ch.is_ascii_hexdigit()));
    }

    #[test]
    fn proc_stat_start_ticks_handles_spaces_and_parentheses_in_comm() {
        let stat = proc_stat_line(4321, "chrome (renderer) 1", 987_654);
        assert_eq!(parse_proc_stat_start_ticks(&stat), Some(987_654.0));
        assert_eq!(parse_proc_stat_start_ticks("4321 (chrome) S 1 2"), None);
    }

    #[test]
    fn proc_stat_btime_reads_the_boot_time_line() {
        let proc_stat = "cpu  1 2 3\nbtime 1700000000\nprocesses 10\n";
        assert_eq!(parse_proc_stat_btime(proc_stat), Some(1_700_000_000.0));
        assert_eq!(parse_proc_stat_btime("cpu 1 2 3\n"), None);
    }

    #[test]
    fn linux_process_start_time_combines_boot_time_and_ticks() {
        let stat = proc_stat_line(4321, "chrome", 987_654);
        let start = linux_process_start_time(&stat, 1_700_000_000.0, 100.0).unwrap();
        assert!((start - 1_700_009_876.54).abs() < 1e-6);
        assert_eq!(linux_process_start_time(&stat, 0.0, 100.0), None);
        assert_eq!(linux_process_start_time(&stat, 1_700_000_000.0, 0.0), None);
        assert_eq!(
            linux_process_start_time("garbage", 1_700_000_000.0, 100.0),
            None
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn process_start_time_is_finite_positive_and_stable_on_linux() {
        let pid = std::process::id() as i32;
        let first = process_start_time(pid).expect("linux process start time");
        let second = process_start_time(pid).expect("linux process start time");
        assert!(first.is_finite() && first > 0.0);
        assert!((first - second).abs() < 1e-9);
    }

    #[test]
    fn escape_key_events_omit_the_native_virtual_key_code() {
        for event_type in ["keyDown", "keyUp"] {
            let event = key_event(event_type, "Escape", "Escape", Some(27), 0);
            assert_eq!(event["type"], event_type);
            assert_eq!(event["key"], "Escape");
            assert_eq!(event["code"], "Escape");
            assert_eq!(event["windowsVirtualKeyCode"], 27);
            assert!(
                event.get("nativeVirtualKeyCode").is_none(),
                "nativeVirtualKeyCode 27 opens chrome://settings/help on macOS"
            );
        }
    }

    #[test]
    fn argv_template_is_stable_and_raw_is_not() {
        let first = vec![
            "--headless".to_string(),
            "--user-data-dir=/tmp/run-a/profile".to_string(),
            "--openbrowser-instance-id=aaaa1111".to_string(),
            "--remote-debugging-pipe".to_string(),
        ];
        let second = vec![
            "--headless".to_string(),
            "--user-data-dir=/tmp/run-b/profile".to_string(),
            "--openbrowser-instance-id=bbbb2222".to_string(),
            "--remote-debugging-pipe".to_string(),
        ];
        let (raw_a, template_a) = argv_hashes(&first);
        let (raw_b, template_b) = argv_hashes(&second);
        assert_ne!(raw_a, raw_b);
        assert_eq!(template_a, template_b);
        assert_eq!(template_a.len(), 64);
    }

    #[test]
    fn legacy_blank_page_maps_true_to_pristine() {
        ensure_test_engine_pin();
        let mut spec = minimal_spec();
        spec.blank_page = Some(true);
        assert_eq!(spec.policy(), "pristine");
        spec.blank_page = Some(false);
        assert_eq!(spec.policy(), "never");
        spec.blank_page = None;
        spec.blank_page_policy = Some("always".to_string());
        assert_eq!(spec.policy(), "always");
        spec.blank_page = Some(true);
        assert!(
            spec.validate().is_err(),
            "legacy and policy conflict must reject"
        );
    }

    #[test]
    fn spec_v2_mcp_surface_requires_owner_and_version() {
        std::env::set_var("CHROME_BIN", "/usr/bin/true");
        let mut spec = minimal_spec();
        spec.schema = SPEC_SCHEMA_V2.to_string();
        spec.surface = Some("mcp".to_string());
        assert!(spec.validate().unwrap_err().contains("requires owner_id"));
        spec.owner_id = Some("owner1234".to_string());
        assert!(spec
            .validate()
            .unwrap_err()
            .contains("requires server_version"));
        spec.server_version = Some("0.1.64".to_string());
        let profile = format!("/tmp/profiles/mcp-{}", spec.owner_id.as_deref().unwrap());
        spec.profile_dir = profile.clone();
        spec.argv = vec![
            format!("--user-data-dir={profile}"),
            "--use-mock-keychain".to_string(),
        ];
        spec.ownership_marker = format!(
            "--openbrowser-instance-id={}",
            spec.owner_id.as_deref().unwrap()
        );
        assert!(spec.validate().is_ok(), "{:?}", spec.validate());
        spec.surface = Some("cli".to_string());
        assert!(spec.validate().is_ok());
        spec.surface = Some("other".to_string());
        assert!(spec
            .validate()
            .unwrap_err()
            .contains("unsupported spec surface"));
    }

    #[test]
    fn spec_v2_mcp_binds_owner_profile_and_marker() {
        std::env::set_var("CHROME_BIN", "/usr/bin/true");
        let mut spec = minimal_spec();
        spec.schema = SPEC_SCHEMA_V2.to_string();
        spec.surface = Some("mcp".to_string());
        spec.owner_id = Some("owner1234".to_string());
        spec.server_version = Some("0.1.64".to_string());
        assert!(spec
            .validate()
            .unwrap_err()
            .contains("profile_dir must end with"));
        spec.profile_dir = "/tmp/profiles/mcp-owner1234".to_string();
        spec.argv = vec![
            "--user-data-dir=/tmp/profiles/mcp-owner1234".to_string(),
            "--use-mock-keychain".to_string(),
        ];
        spec.ownership_marker = "--openbrowser-instance-id=wrong".to_string();
        assert!(spec.validate().unwrap_err().contains("ownership_marker"));
        spec.ownership_marker = "--openbrowser-instance-id=owner1234".to_string();
        assert!(spec.validate().is_ok(), "{:?}", spec.validate());
    }

    #[test]
    fn emulation_spec_round_trips_and_rejects_empty_values() {
        std::env::set_var("CHROME_BIN", "/usr/bin/true");
        let mut spec = minimal_spec();
        spec.emulation = Some(EmulationSpec {
            locale: Some("ja-JP".to_string()),
            timezone_id: Some("Asia/Tokyo".to_string()),
        });
        assert!(spec.validate().is_ok(), "{:?}", spec.validate());
        let value = serde_json::to_value(&spec).unwrap();
        let parsed: LaunchSpec = serde_json::from_value(value).unwrap();
        let emulation = parsed.emulation.unwrap();
        assert_eq!(emulation.locale.as_deref(), Some("ja-JP"));
        assert_eq!(emulation.timezone_id.as_deref(), Some("Asia/Tokyo"));
        spec.emulation = Some(EmulationSpec {
            locale: Some("  ".to_string()),
            timezone_id: None,
        });
        assert!(spec.validate().unwrap_err().contains("locale"));
        spec.emulation = Some(EmulationSpec {
            locale: None,
            timezone_id: Some(String::new()),
        });
        assert!(spec.validate().unwrap_err().contains("timezone_id"));
    }

    #[test]
    fn v1_spec_rejects_v2_fields() {
        std::env::set_var("CHROME_BIN", "/usr/bin/true");
        let mut spec = minimal_spec();
        spec.surface = Some("cli".to_string());
        assert!(spec.validate().unwrap_err().contains("require spec v2"));
    }

    fn ensure_test_engine_pin() {
        if std::env::var("CHROME_BIN").is_err() {
            std::env::set_var("CHROME_BIN", "/usr/bin/true");
        }
    }

    fn test_engine_path() -> String {
        std::env::var("CHROME_BIN").unwrap_or_else(|_| "/usr/bin/true".to_string())
    }

    fn minimal_spec() -> LaunchSpec {
        let chrome_executable = test_engine_path();
        LaunchSpec {
            schema: SPEC_SCHEMA.to_string(),
            chrome_executable: chrome_executable.clone(),
            argv: vec![
                "--user-data-dir=/tmp".to_string(),
                "--use-mock-keychain".to_string(),
            ],
            profile_dir: "/tmp".to_string(),
            downloads_dir: "/tmp/downloads".to_string(),
            config_dir: "/tmp/config".to_string(),
            cwd: "/tmp".to_string(),
            engine_pin: [("CHROME_BIN".to_string(), chrome_executable)]
                .into_iter()
                .collect(),
            ownership_marker: "--openbrowser-instance-id=12345678".to_string(),
            blank_page: None,
            blank_page_policy: None,
            surface: None,
            owner_id: None,
            server_version: None,
            storage_state: None,
            stealth: None,
            emulation: None,
            block_private_networks: false,
            spec_sha256: "0".repeat(64),
        }
    }

    fn stealth_spec() -> StealthSpec {
        StealthSpec {
            viewport_width: 1280,
            viewport_height: 800,
            window_width: 1280,
            window_height: 860,
            screen_width: 1920,
            screen_height: 1200,
            device_scale_factor: 1.0,
            set_viewport: true,
            user_agent: Some("Chrome/159.0.0.0".to_string()),
            user_agent_metadata: None,
            normalize_notifications: true,
        }
    }

    #[test]
    fn private_policy_extracts_hosts() {
        assert_eq!(
            host_from_url("http://127.0.0.1:8000/x").as_deref(),
            Some("127.0.0.1")
        );
        assert_eq!(
            host_from_url("https://user:pass@example.com/x").as_deref(),
            Some("example.com")
        );
        assert_eq!(host_from_url("http://[::1]:8000/").as_deref(), Some("::1"));
        assert_eq!(host_from_url("about:blank"), None);
        assert_eq!(host_from_url("file:///tmp/x"), None);
    }

    #[test]
    fn private_policy_classifies_addresses() {
        for value in [
            "127.0.0.1",
            "10.0.0.1",
            "169.254.169.254",
            "172.16.0.1",
            "192.168.1.1",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
        ] {
            assert!(!ip_is_public(value.parse().unwrap()), "{value}");
        }
        for value in ["8.8.8.8", "93.184.216.34", "2001:4860:4860::8888"] {
            assert!(ip_is_public(value.parse().unwrap()), "{value}");
        }
        for value in ["::1", "fc00::1", "fe80::1", "::", "::ffff:127.0.0.1"] {
            assert!(!ip_is_public(value.parse().unwrap()), "{value}");
        }
    }

    #[test]
    fn human_click_plan_starts_at_the_given_pointer() {
        let plan = human_click_plan(42, (400.0, 300.0), 900.0, 500.0);
        let first = plan.points.first().copied().unwrap();
        assert!((first.0 - 400.0).abs() < 30.0, "first x {}", first.0);
        assert!((first.1 - 300.0).abs() < 30.0, "first y {}", first.1);
    }

    #[test]
    fn human_click_plan_stays_under_the_speed_bound() {
        for seed in 0..200_u64 {
            for (x, y) in [(1200.0, 700.0), (50.0, 50.0), (900.0, 120.0)] {
                let plan = human_click_plan(seed, (10.0, 10.0), x, y);
                let mut previous = (10.0_f64, 10.0_f64);
                for (point, delay) in plan.points.iter().zip(plan.delays_ms.iter()) {
                    let distance =
                        ((point.0 - previous.0).powi(2) + (point.1 - previous.1).powi(2)).sqrt();
                    let speed = distance / (*delay as f64 / 1000.0);
                    assert!(
                        speed <= HUMAN_CLICK_MAX_SPEED_PX_S + 1.0,
                        "seed {seed} target {x},{y}: {speed} px/s dist {distance} delay {delay}"
                    );
                    previous = *point;
                }
            }
        }
    }

    #[test]
    fn human_click_target_offset_avoids_exact_center() {
        for seed in 0..20_u64 {
            let (x, y) = human_click_target_offset(seed, 500.0, 40.0);
            assert!(x.abs() >= 4.0 && x.abs() <= 12.0);
            assert!(y.abs() >= 4.0 && y.abs() <= 8.0);
        }
        assert_eq!(human_click_target_offset(0, 10.0, 10.0), (0.0, 0.0));
    }

    #[test]
    fn human_click_plan_stays_in_bounds_and_ends_near_target() {
        for seed in 0..1000_u64 {
            let plan = human_click_plan(seed, (10.0, 10.0), 300.0, 200.0);
            assert!(
                (HUMAN_CLICK_STEPS.0..=HUMAN_CLICK_STEPS.1).contains(&(plan.points.len() as u64))
            );
            assert_eq!(plan.points.len(), plan.delays_ms.len());
            let mut tails = 0;
            for delay in &plan.delays_ms {
                let value = *delay as f64;
                if value >= HUMAN_CLICK_TAIL_MS.0 && value <= HUMAN_CLICK_TAIL_MS.1.ceil() {
                    tails += 1;
                } else {
                    assert!(
                        value >= HUMAN_CLICK_DELAY_MS.0 && value <= HUMAN_CLICK_DELAY_MS.1.ceil(),
                        "delay {value} outside both bounds"
                    );
                }
            }
            assert_eq!(
                tails as u64,
                plan.delays_ms.len() as u64 / HUMAN_CLICK_TAIL_EVERY
            );
            assert!((50..=200).contains(&plan.hold_ms));
            for point in &plan.points {
                assert!((-12.0..=312.0).contains(&point.0));
                assert!((-12.0..=212.0).contains(&point.1));
            }
            let first = plan.points.first().copied().unwrap();
            let last = plan.points.last().copied().unwrap();
            assert!(first.0 >= -12.0 && first.0 <= 22.0);
            assert!(first.1 >= -12.0 && first.1 <= 22.0);
            assert!((last.0 - 300.0).abs() <= 2.0);
            assert!((last.1 - 200.0).abs() <= 2.0);
        }
    }

    fn human_type_state(
        tag: &str,
        selection_start: Option<usize>,
        selection_end: Option<usize>,
    ) -> HumanTypingState {
        HumanTypingState {
            tag: tag.to_string(),
            value: String::new(),
            selection_start,
            selection_end,
            editable: true,
            focused: true,
            read_only: false,
            disabled: false,
        }
    }

    #[test]
    fn human_type_value_only_typo_mode_accepts_missing_selection() {
        let state = human_type_state("input", None, None);
        assert!(human_type_require_editable(&state, 0.02, true).is_ok());
        assert!(human_type_require_editable(&state, 0.02, false).is_err());
        assert!(human_type_require_editable(&state, 0.0, false).is_ok());
    }

    #[test]
    fn human_type_selection_typo_mode_still_requires_selection() {
        let state = human_type_state("input", Some(0), Some(0));
        assert!(human_type_require_editable(&state, 0.02, false).is_ok());
        assert!(human_type_require_editable(&state, 0.02, true).is_ok());
        let contenteditable = human_type_state("div", None, None);
        assert!(human_type_require_editable(&contenteditable, 0.02, true).is_err());
    }

    #[test]
    fn human_type_plan_preserves_text_and_bounds() {
        let text = "Hello world.";
        for seed in 0..1000_u64 {
            let plan = human_type_plan(seed, text, 0.0);
            assert_eq!(plan.len(), text.chars().count());
            let typed: String = plan.iter().map(|step| step.character).collect();
            assert_eq!(typed, text);
            assert!(plan.iter().all(|step| (70..=140).contains(&step.hold_ms)));
            assert!(plan.iter().all(|step| (35..=770).contains(&step.gap_ms)));
            assert!(plan.iter().any(|step| step.gap_ms > 35));
        }
    }

    #[test]
    fn human_type_plan_adds_bounded_typos_when_enabled() {
        let text = "Hello world.";
        for seed in 0..1000_u64 {
            let plan = human_type_plan(seed, text, 1.0);
            assert_eq!(plan.len(), text.chars().count());
            assert!(plan.iter().all(|step| step.typo.is_some()));
            assert!(plan.iter().all(|step| step.typo != Some(step.character)));
            assert!(plan
                .iter()
                .all(|step| (180..=400).contains(&step.typo_notice_ms)));
            assert!(plan
                .iter()
                .all(|step| (50..=130).contains(&step.typo_correction_ms)));
        }
    }

    #[test]
    fn replace_typed_selection_is_exact_for_ascii_and_unicode() {
        assert_eq!(replace_typed_selection("abc", 1, 2, "X"), "aXc");
        assert_eq!(replace_typed_selection("abc", 3, 3, "X"), "abcX");
        assert_eq!(
            replace_typed_selection("caf\u{e9}", 3, 3, "!"),
            "caf!\u{e9}"
        );
        assert_eq!(
            replace_typed_selection("caf\u{e9}", 4, 4, "!"),
            "caf\u{e9}!"
        );
        assert_eq!(replace_typed_selection("caf\u{e9}", 0, 4, "x"), "x");
        assert_eq!(replace_typed_selection("abc", 9, 9, "X"), "abcX");
    }

    #[test]
    fn stealth_state_tracks_targets_and_errors() {
        let mut state = StealthState {
            applied: true,
            error: None,
            targets: HashSet::new(),
            emulation_applied: true,
            emulation_error: None,
        };
        assert!(state.emulation_receipt_applied());
        state.emulation_error = Some("timezone failed".to_string());
        assert!(!state.emulation_receipt_applied());
        state.record("initial", Ok(()));
        assert!(state.receipt_applied());
        assert_eq!(state.targets.len(), 1);
        state.record("popup", Ok(()));
        assert!(state.receipt_applied());
        assert_eq!(state.targets.len(), 2);
        state.record("popup-2", Err("viewport failed".to_string()));
        assert!(!state.receipt_applied());
        assert!(state
            .error
            .as_deref()
            .unwrap_or("")
            .contains("popup-2: viewport failed"));
    }

    #[test]
    fn stealth_spec_accepts_nested_geometry() {
        ensure_test_engine_pin();
        let mut spec = minimal_spec();
        spec.stealth = Some(stealth_spec());
        assert!(spec.validate().is_ok());
    }

    #[test]
    fn stealth_spec_rejects_flat_geometry() {
        ensure_test_engine_pin();
        let mut spec = minimal_spec();
        let mut stealth = stealth_spec();
        stealth.window_height = stealth.viewport_height;
        spec.stealth = Some(stealth);
        assert!(spec.validate().unwrap_err().contains("must nest"));
    }

    #[test]
    fn stealth_spec_rejects_bad_scale_factor() {
        ensure_test_engine_pin();
        let mut spec = minimal_spec();
        let mut stealth = stealth_spec();
        stealth.device_scale_factor = 0.0;
        spec.stealth = Some(stealth);
        assert!(spec.validate().unwrap_err().contains("device_scale_factor"));
    }

    #[test]
    fn click_selector_script_focuses_contenteditable() {
        assert!(CLICK_SYNTHETIC_SCRIPT.contains("isContentEditable"));
        assert!(CLICK_SYNTHETIC_SCRIPT.contains("status:'editable'"));
    }

    #[test]
    fn click_text_script_matches_accessible_action_segments() {
        assert!(CLICK_TEXT_RETRY_HINT.contains("exact=False"));
        assert!(CLICK_TEXT_RETRY_HINT.contains("timeout=5.0"));
        assert!(CLICK_TEXT_SCRIPT.contains("element.getAttribute('aria-label')"));
        assert!(CLICK_TEXT_SCRIPT.contains("element.getAttribute('title')"));
        assert!(CLICK_TEXT_SCRIPT.contains("element.getAttribute('alt')"));
        assert!(CLICK_TEXT_SCRIPT.contains("labelParts"));
        assert!(CLICK_TEXT_SCRIPT.contains("countLike"));
        assert!(CLICK_TEXT_SCRIPT.contains("values.includes(target)"));
    }

    #[test]
    fn marker_path_is_sibling() {
        let path = marker_path(Path::new("/tmp/ctx/.openbrowser/daemon.sock"));
        assert_eq!(
            path,
            PathBuf::from("/tmp/ctx/.openbrowser/daemon.native.json")
        );
    }
}

#[cfg(test)]
mod download_tests {
    use super::*;

    #[tokio::test]
    async fn accepts_a_new_file_quickly() {
        let dir = std::env::temp_dir().join(format!("ob-dl-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let baseline = download_baseline(dir.to_str().unwrap());
        let (_events, receiver) = tokio::sync::broadcast::channel(4);
        let mut waiter = DownloadWaiter {
            baseline,
            timeout: Duration::from_secs(5),
            armed: Instant::now(),
            requested_at: created_at_secs(),
            event_index: 0,
            receiver,
        };
        std::fs::write(dir.join("report.csv"), vec![7u8; 100]).unwrap();
        let started = Instant::now();
        let outcome = tokio::time::timeout(
            Duration::from_secs(2),
            wait_download(dir.to_str().unwrap(), &mut waiter),
        )
        .await;
        let elapsed = started.elapsed();
        let _ = std::fs::remove_dir_all(&dir);
        let value = outcome
            .expect("must not time out")
            .expect("must accept new file");
        assert_eq!(value["file_size"], 100);
        assert!(elapsed < Duration::from_secs(1), "elapsed {elapsed:?}");
    }

    #[tokio::test]
    async fn spawn_executable_hash_matches_the_sync_digest() {
        let dir = std::env::temp_dir().join(format!("ob-hash-task-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let executable = dir.join("chrome");
        std::fs::write(&executable, b"openbrowser-executable-hash-fixture").unwrap();
        let config = dir.join("config");
        let synchronous = executable_sha256(executable.to_str().unwrap(), config.to_str().unwrap());
        let _ = std::fs::remove_file(config.join("native-executable-sha256.json"));
        let task = spawn_executable_hash(executable.to_str().unwrap(), config.to_str().unwrap());
        let awaited = task.await.expect("hash task must not panic");
        assert_eq!(awaited, synchronous);
        assert_eq!(awaited.len(), 64);
        let cached = std::fs::read_to_string(config.join("native-executable-sha256.json")).unwrap();
        assert!(cached.contains(&awaited));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
