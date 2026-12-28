//! Every operating-system call the broker makes.
//!
//! Other modules never import `std::os`, `libc` or `windows_sys`. Each platform file
//! provides the same functions, so a missing one fails to compile.

#[cfg(unix)]
mod processes;
#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::*;

use serde::{Deserialize, Serialize};
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::sync::Arc;
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};

/// A program and its start time. A later program can have the same number, never the same time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnownProcess {
    pub pid: u32,
    pub started_at_ms: i64,
}

/// What a restarted broker needs to end the programs of an earlier one, and only those.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[cfg_attr(windows, allow(dead_code))]
pub struct RecordedTree {
    pub pgid: Option<i32>,
    /// When the command was started.
    pub started_at_ms: i64,
    /// When the operating system says the first program started. Older records do not have it.
    pub leader_started_at_ms: Option<i64>,
    pub escaped: Vec<KnownProcess>,
}

/// A started program together with everything it starts later.
pub struct SpawnedTree {
    pub pid: Option<u32>,
    pub stdin: Option<ChildStdin>,
    pub stdout: Option<ChildStdout>,
    pub stderr: Option<ChildStderr>,
    /// Shared, so one task can stop the program while another waits for it.
    pub tree: Arc<ProcessTree>,
    child: Child,
}

impl SpawnedTree {
    pub async fn wait(&mut self) -> io::Result<ExitStatus> {
        self.child.wait().await
    }
}

pub fn spawn_tree(mut cmd: Command) -> io::Result<SpawnedTree> {
    ProcessTree::prepare(&mut cmd);
    let mut child = cmd.spawn()?;
    let tree = match ProcessTree::adopt(&child) {
        Ok(tree) => Arc::new(tree),
        Err(error) => {
            let _ = child.start_kill();
            return Err(error);
        }
    };
    Ok(SpawnedTree {
        pid: child.id(),
        stdin: child.stdin.take(),
        stdout: child.stdout.take(),
        stderr: child.stderr.take(),
        tree,
        child,
    })
}

/// Finds a program the way the operating system does, without starting a shell.
pub fn find_program(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    dirs.iter()
        .flat_map(|dir| {
            program_file_names(name)
                .into_iter()
                .map(|file| dir.join(file))
        })
        .find(|path| is_executable(path))
}

/// Folders of a `PATH` value, using the separator of the current system.
pub fn path_dirs(path: &str) -> Vec<PathBuf> {
    std::env::split_paths(path)
        .filter(|dir| !dir.as_os_str().is_empty())
        .collect()
}

pub trait RealPath {
    /// The real path of an existing file, in the form other programs accept.
    ///
    /// Windows reports `\\?\C:\folder` for `C:\folder`, and git cannot use that form.
    fn real_path(&self) -> io::Result<PathBuf>;
}

impl<P: AsRef<Path> + ?Sized> RealPath for P {
    fn real_path(&self) -> io::Result<PathBuf> {
        dunce::canonicalize(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_paths_have_no_windows_prefix() {
        let dir = tempfile::TempDir::new().unwrap();
        let real = dir.path().join(".").real_path().unwrap();
        assert!(real.is_dir());
        assert!(!real.to_string_lossy().starts_with(r"\\?\"));
    }
}
