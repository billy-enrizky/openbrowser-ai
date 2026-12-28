//! Windows: job objects, access lists, `PATHEXT` and directory links.

use super::{KnownProcess, RecordedTree};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::ptr::{null, null_mut};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};
use windows_sys::Win32::Foundation::{
    LocalFree, ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, HANDLE, INVALID_HANDLE_VALUE,
    WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
    SetNamedSecurityInfoW, SDDL_REVISION_1, SE_FILE_OBJECT,
};
use windows_sys::Win32::Security::Cryptography::{
    CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
};
use windows_sys::Win32::Security::{
    GetSecurityDescriptorDacl, GetTokenInformation, TokenUser, ACL, DACL_SECURITY_INFORMATION,
    PROTECTED_DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, TOKEN_QUERY, TOKEN_USER,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32,
};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectBasicAccountingInformation,
    JobObjectExtendedLimitInformation, QueryInformationJobObject, SetInformationJobObject,
    TerminateJobObject, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, OpenProcessToken, OpenThread, ResumeThread,
    WaitForSingleObject, CREATE_NO_WINDOW, CREATE_SUSPENDED, PROCESS_SYNCHRONIZE,
    THREAD_SUSPEND_RESUME,
};

const STOP_LIMIT: Duration = Duration::from_secs(5);
const DEFAULT_PATHEXT: &str = ".COM;.EXE;.BAT;.CMD";

fn check(result: i32) -> io::Result<()> {
    if result == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Takes ownership of a handle that a call returns as null on failure.
fn owned(handle: HANDLE) -> io::Result<OwnedHandle> {
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// A job that holds the started program and everything it starts.
///
/// Closing the last handle ends every process in the job, so agents never outlive the broker.
#[derive(Debug)]
pub struct ProcessTree {
    job: OwnedHandle,
}

impl ProcessTree {
    /// The program starts paused. It cannot start a helper before it is in the job.
    pub(super) fn prepare(cmd: &mut Command) {
        cmd.creation_flags(CREATE_SUSPENDED | CREATE_NO_WINDOW);
    }

    pub(super) fn adopt(child: &Child) -> io::Result<Self> {
        let ended = || io::Error::other("the program ended before it could be tracked");
        let process = child.raw_handle().ok_or_else(ended)?;
        let pid = child.id().ok_or_else(ended)?;
        let job = owned(unsafe { CreateJobObjectW(null(), null()) })?;
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        check(unsafe {
            SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size_of_val(&limits) as u32,
            )
        })?;
        check(unsafe { AssignProcessToJobObject(job.as_raw_handle(), process) })?;
        resume(pid)?;
        Ok(Self { job })
    }

    fn active(&self) -> io::Result<u32> {
        let mut info = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION::default();
        check(unsafe {
            QueryInformationJobObject(
                self.job.as_raw_handle(),
                JobObjectBasicAccountingInformation,
                (&raw mut info).cast(),
                size_of_val(&info) as u32,
                null_mut(),
            )
        })?;
        Ok(info.ActiveProcesses)
    }

    /// Ends every process in the job at once. True only when none is left.
    pub fn stop(&self) -> bool {
        unsafe { TerminateJobObject(self.job.as_raw_handle(), 1) };
        let deadline = Instant::now() + STOP_LIMIT;
        loop {
            if matches!(self.active(), Ok(0)) {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// No program can leave the job, so there is nothing to look for.
    pub fn observe(&self) -> bool {
        false
    }

    pub fn escaped(&self) -> Vec<KnownProcess> {
        Vec::new()
    }

    pub fn leader_started_at_ms(&self) -> Option<i64> {
        None
    }

    /// Windows has no process groups. The job identifies the processes.
    pub fn pgid(&self) -> Option<i32> {
        None
    }
}

fn resume(pid: u32) -> io::Result<()> {
    let snapshot = owned(unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) })?;
    let mut entry = THREADENTRY32 {
        dwSize: size_of::<THREADENTRY32>() as u32,
        ..Default::default()
    };
    let mut resumed = false;
    let mut more = unsafe { Thread32First(snapshot.as_raw_handle(), &mut entry) };
    while more != 0 {
        if entry.th32OwnerProcessID == pid {
            let thread =
                owned(unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID) })?;
            if unsafe { ResumeThread(thread.as_raw_handle()) } == u32::MAX {
                return Err(io::Error::last_os_error());
            }
            resumed = true;
        }
        more = unsafe { Thread32Next(snapshot.as_raw_handle(), &mut entry) };
    }
    if resumed {
        Ok(())
    } else {
        Err(io::Error::other("the program has no thread to start"))
    }
}

/// An earlier broker's job closed when that broker ended, which ended its programs.
pub fn stop_recorded(_tree: &RecordedTree) -> bool {
    true
}

pub fn recorded_group_alive(_pgid: Option<i32>) -> bool {
    false
}

pub fn process_alive(pid: u32) -> bool {
    match owned(unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) }) {
        Ok(process) => unsafe { WaitForSingleObject(process.as_raw_handle(), 0) == WAIT_TIMEOUT },
        Err(_) => false,
    }
}

pub fn exit_code(status: ExitStatus) -> Option<i32> {
    status.code()
}

/// Memory that Windows allocated for us and that must be returned with `LocalFree`.
struct Local<T>(*mut T);

impl<T> Drop for Local<T> {
    fn drop(&mut self) {
        unsafe { LocalFree(self.0.cast()) };
    }
}

fn current_user_sid() -> io::Result<String> {
    let mut token: HANDLE = null_mut();
    check(unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) })?;
    let token = owned(token)?;
    let mut needed = 0u32;
    unsafe { GetTokenInformation(token.as_raw_handle(), TokenUser, null_mut(), 0, &mut needed) };
    // u64 items keep the buffer aligned for TOKEN_USER.
    let mut buffer = vec![0u64; (needed as usize).div_ceil(8)];
    check(unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            buffer.as_mut_ptr().cast(),
            needed,
            &mut needed,
        )
    })?;
    let user = unsafe { &*buffer.as_ptr().cast::<TOKEN_USER>() };
    let mut text = null_mut();
    check(unsafe { ConvertSidToStringSidW(user.User.Sid, &mut text) })?;
    let text = Local(text);
    let length = (0..)
        .take_while(|at| unsafe { *text.0.add(*at) } != 0)
        .count();
    Ok(String::from_utf16_lossy(unsafe {
        std::slice::from_raw_parts(text.0, length)
    }))
}

/// Gives full access to the current user, SYSTEM and Administrators, and to nobody else.
fn restrict(path: &Path) -> io::Result<()> {
    let rules = format!(
        "D:P(A;OICI;FA;;;{})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)",
        current_user_sid()?
    );
    let rules: Vec<u16> = rules.encode_utf16().chain([0]).collect();
    let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
    check(unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            rules.as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            null_mut(),
        )
    })?;
    let descriptor = Local(descriptor);
    let (mut present, mut defaulted) = (0, 0);
    let mut list: *mut ACL = null_mut();
    check(unsafe {
        GetSecurityDescriptorDacl(descriptor.0, &mut present, &mut list, &mut defaulted)
    })?;
    let code = unsafe {
        SetNamedSecurityInfoW(
            wide(path).as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            null_mut(),
            null_mut(),
            list,
            null(),
        )
    };
    if code != 0 {
        return Err(io::Error::from_raw_os_error(code as i32));
    }
    Ok(())
}

/// Creates the folder if needed and lets only its owner open it. Files inside inherit this.
pub fn make_private_dir(path: &Path) -> io::Result<()> {
    static DONE: Mutex<Option<HashSet<PathBuf>>> = Mutex::new(None);
    let existed = path.exists();
    if !existed {
        fs::create_dir_all(path)?;
    }
    let mut done = DONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let done = done.get_or_insert_default();
    if !existed || !done.contains(path) {
        restrict(path)?;
        done.insert(path.to_path_buf());
    }
    Ok(())
}

/// New files inherit access from their private folder.
pub fn private_options() -> OpenOptions {
    OpenOptions::new()
}

pub fn protect_file(_path: &Path) -> io::Result<()> {
    Ok(())
}

fn blob(bytes: &[u8]) -> CRYPT_INTEGER_BLOB {
    CRYPT_INTEGER_BLOB {
        cbData: bytes.len() as u32,
        pbData: bytes.as_ptr().cast_mut(),
    }
}

fn take_blob(result: i32, blob: CRYPT_INTEGER_BLOB) -> io::Result<Vec<u8>> {
    check(result)?;
    let data = Local(blob.pbData);
    Ok(unsafe { std::slice::from_raw_parts(data.0, blob.cbData as usize) }.to_vec())
}

/// Encrypts with the key Windows keeps for the current user, without showing a window.
pub fn encrypt_for_user(plain: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = CRYPT_INTEGER_BLOB::default();
    let result = unsafe {
        CryptProtectData(
            &blob(plain),
            null(),
            null(),
            null(),
            null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out,
        )
    };
    take_blob(result, out)
}

pub fn decrypt_for_user(sealed: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = CRYPT_INTEGER_BLOB::default();
    let result = unsafe {
        CryptUnprotectData(
            &blob(sealed),
            null_mut(),
            null(),
            null(),
            null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out,
        )
    };
    take_blob(result, out)
}

/// Replaces a file. Antivirus and backup programs open files for a moment, so try again.
pub fn replace_file(from: &Path, to: &Path) -> io::Result<()> {
    let busy = |error: &io::Error| {
        matches!(
            error.raw_os_error().map(|code| code as u32),
            Some(ERROR_SHARING_VIOLATION | ERROR_ACCESS_DENIED)
        )
    };
    for _ in 0..5 {
        match fs::rename(from, to) {
            Err(error) if busy(&error) => std::thread::sleep(Duration::from_millis(50)),
            other => return other,
        }
    }
    fs::rename(from, to)
}

fn program_endings() -> Vec<String> {
    std::env::var("PATHEXT")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_PATHEXT.into())
        .split(';')
        .map(|ending| ending.trim().to_ascii_lowercase())
        .filter(|ending| ending.len() > 1)
        .collect()
}

pub fn is_executable(path: &Path) -> bool {
    let name = path.to_string_lossy().to_ascii_lowercase();
    path.is_file() && program_endings().iter().any(|end| name.ends_with(end))
}

pub(super) fn program_file_names(name: &str) -> Vec<String> {
    let endings = program_endings();
    let lower = name.to_ascii_lowercase();
    if endings.iter().any(|ending| lower.ends_with(ending)) {
        return vec![name.to_string()];
    }
    endings
        .iter()
        .map(|ending| format!("{name}{ending}"))
        .collect()
}

/// Folders where agents are commonly installed even when `PATH` does not list them.
pub fn common_program_dirs() -> Vec<PathBuf> {
    [
        dirs::config_dir().map(|dir| dir.join("npm")),
        dirs::data_local_dir().map(|dir| dir.join("Microsoft/WinGet/Links")),
        // The Cursor installer puts cursor-agent.cmd here and adds no PATH entry this
        // process sees before its first probe.
        dirs::data_local_dir().map(|dir| dir.join("cursor-agent")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

pub fn system_program_dirs() -> Vec<PathBuf> {
    std::env::var_os("SystemRoot")
        .map(|root| vec![PathBuf::from(root).join("System32")])
        .unwrap_or_default()
}

/// Links a folder. Symbolic links need a Windows setting, and junctions do not.
pub fn link_dir(target: &Path, link: &Path) -> io::Result<()> {
    std::os::windows::fs::symlink_dir(target, link).or_else(|_| junction::create(target, link))
}

/// Puts a new folder link in place of an older one. Windows cannot rename over a folder.
pub fn replace_link(new: &Path, target: &Path) -> io::Result<()> {
    if fs::symlink_metadata(target).is_ok_and(|meta| meta.file_type().is_symlink()) {
        fs::remove_dir(target)?;
    }
    fs::rename(new, target)
}

/// Recreates a link inside an archive, or records where it pointed.
pub fn copy_link(target: &Path, link: &Path) -> io::Result<()> {
    let points_to = link.parent().unwrap_or(Path::new("")).join(target);
    let linked = if points_to.is_dir() {
        std::os::windows::fs::symlink_dir(target, link)
    } else {
        std::os::windows::fs::symlink_file(target, link)
    };
    linked.or_else(|_| fs::write(link, target.to_string_lossy().as_bytes()))
}

pub fn resident_memory_bytes() -> u64 {
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    let size = size_of_val(&counters) as u32;
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } == 0 {
        return 0;
    }
    counters.WorkingSetSize as u64
}

#[cfg(test)]
pub fn make_executable(_path: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::fs::OpenOptionsExt;
    use tempfile::TempDir;

    fn hold_open(path: &Path, time: Duration) -> std::thread::JoinHandle<()> {
        let file = OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(path)
            .unwrap();
        std::thread::spawn(move || {
            std::thread::sleep(time);
            drop(file);
        })
    }

    #[test]
    fn common_dirs_include_the_cursor_installer_folder() {
        let dirs = common_program_dirs();
        assert!(
            dirs.iter().any(|dir| dir.ends_with("cursor-agent")),
            "{dirs:?}"
        );
    }

    #[test]
    fn replace_file_retries_while_target_is_open() {
        let dir = TempDir::new().unwrap();
        let (new, target) = (dir.path().join("new"), dir.path().join("target"));
        fs::write(&target, "old").unwrap();
        fs::write(&new, "new").unwrap();
        let holder = hold_open(&target, Duration::from_millis(100));
        replace_file(&new, &target).unwrap();
        holder.join().unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "new");
    }

    #[test]
    fn replace_file_keeps_the_old_content_when_it_gives_up() {
        let dir = TempDir::new().unwrap();
        let (new, target) = (dir.path().join("new"), dir.path().join("target"));
        fs::write(&target, "old").unwrap();
        fs::write(&new, "new").unwrap();
        let holder = hold_open(&target, Duration::from_secs(2));
        assert!(replace_file(&new, &target).is_err());
        holder.join().unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "old");
    }

    #[test]
    fn private_folder_blocks_other_users() {
        let dir = TempDir::new().unwrap();
        let private = dir.path().join("private");
        make_private_dir(&private).unwrap();
        fs::write(private.join("file"), "x").unwrap();
        let output = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command"])
            .arg(format!(
                "$a = Get-Acl -LiteralPath '{}'; $a.AreAccessRulesProtected; \
                 $a.Access | ForEach-Object {{ $_.IdentityReference.Translate(\
                 [System.Security.Principal.SecurityIdentifier]).Value }}",
                private.display()
            ))
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout).to_string();
        let mut lines: Vec<&str> = text.split_whitespace().collect();
        assert_eq!(lines.remove(0), "True", "{text}");
        lines.sort_unstable();
        let user = current_user_sid().unwrap();
        let mut expected = vec!["S-1-5-18", "S-1-5-32-544", user.as_str()];
        expected.sort_unstable();
        assert_eq!(lines, expected);
        assert_eq!(fs::read_to_string(private.join("file")).unwrap(), "x");
    }

    #[test]
    fn folder_link_is_replaced() {
        let dir = TempDir::new().unwrap();
        let (one, two, link) = (
            dir.path().join("one"),
            dir.path().join("two"),
            dir.path().join("link"),
        );
        for folder in [&one, &two] {
            fs::create_dir(folder).unwrap();
            fs::write(
                folder.join("name"),
                folder.file_name().unwrap().as_encoded_bytes(),
            )
            .unwrap();
        }
        link_dir(&one, &link).unwrap();
        let next = dir.path().join("next");
        link_dir(&two, &next).unwrap();
        replace_link(&next, &link).unwrap();
        assert_eq!(fs::read_to_string(link.join("name")).unwrap(), "two");
        assert!(one.join("name").exists());
        junction::create(&one, dir.path().join("junction")).unwrap();
        assert!(fs::symlink_metadata(dir.path().join("junction"))
            .unwrap()
            .file_type()
            .is_symlink());
    }

    #[test]
    fn programs_are_found_by_their_windows_endings() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("codex.cmd"), "@exit /b 0").unwrap();
        fs::write(dir.path().join("notes.txt"), "").unwrap();
        let dirs = [dir.path().to_path_buf()];
        assert_eq!(
            super::super::find_program("codex", &dirs),
            Some(dir.path().join("codex.cmd"))
        );
        assert_eq!(super::super::find_program("notes", &dirs), None);
        assert!(!is_executable(&dir.path().join("notes.txt")));
    }
}
