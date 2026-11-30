use std::os::fd::FromRawFd;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::json;
use sha2::{Digest, Sha256};

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_openbrowser-ai"))
}

#[test]
fn service_exits_when_the_parent_pipe_closes() {
    use std::os::unix::process::CommandExt;
    let base = std::env::temp_dir().join(format!(
        "mcp-pdeath-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let profile = base.join("profiles").join("daemon");
    let config = base.join("config");
    let downloads = base.join("downloads");
    for path in [&profile, &config, &downloads] {
        std::fs::create_dir_all(path).expect("dirs");
    }
    let spec = json!({
        "schema": "openbrowser-native-spec-v1",
        "chrome_executable": "/usr/bin/true",
        "argv": [format!("--user-data-dir={}", profile.display()), "--use-mock-keychain"],
        "profile_dir": profile.to_string_lossy(),
        "downloads_dir": downloads.to_string_lossy(),
        "config_dir": config.to_string_lossy(),
        "cwd": base.to_string_lossy(),
        "engine_pin": {"CHROME_BIN": "/usr/bin/true"},
        "ownership_marker": "--openbrowser-instance-id=ferry1234",
        "blank_page": false,
    });
    let canonical: std::collections::BTreeMap<String, serde_json::Value> =
        serde_json::from_value(spec.clone()).unwrap();
    fn render(value: &serde_json::Value) -> String {
        match value {
            serde_json::Value::Null => "null".to_string(),
            serde_json::Value::Bool(value) => value.to_string(),
            serde_json::Value::Number(value) => value.to_string(),
            serde_json::Value::String(value) => serde_json::to_string(value).unwrap(),
            serde_json::Value::Array(items) => format!(
                "[{}]",
                items.iter().map(render).collect::<Vec<_>>().join(",")
            ),
            serde_json::Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                format!(
                    "{{{}}}",
                    keys.iter()
                        .map(|key| format!(
                            "{}:{}",
                            serde_json::to_string(key).unwrap(),
                            render(&map[*key])
                        ))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }
        }
    }
    let mut spec = spec;
    spec["spec_sha256"] = json!(hex::encode(Sha256::digest(
        render(&serde_json::to_value(canonical).unwrap()).as_bytes()
    )));
    let spec_path = base.join("spec.json");
    std::fs::write(&spec_path, serde_json::to_string_pretty(&spec).unwrap()).unwrap();

    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
    let (read_fd, write_fd) = (fds[0], fds[1]);
    let mut command = Command::new(binary());
    command
        .arg("__native-serve")
        .env("CHROME_BIN", "/usr/bin/true")
        .env("OPENBROWSER_NATIVE_SPEC", &spec_path)
        .env("OPENBROWSER_PARENT_FD", "9")
        .env("OPENBROWSER_SOCKET", base.join("daemon.sock"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    unsafe {
        command.pre_exec(move || {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::dup2(read_fd, 9) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if read_fd != 9 {
                libc::close(read_fd);
            }
            libc::close(write_fd);
            Ok(())
        });
    }
    let mut child = command.spawn().expect("spawn service");
    unsafe {
        libc::close(read_fd);
    }
    std::thread::sleep(Duration::from_millis(800));
    assert!(
        child.try_wait().expect("probe").is_none(),
        "service exited before the pipe closed"
    );
    let guard = unsafe { std::fs::File::from_raw_fd(write_fd) };
    drop(guard);
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut exited = false;
    while Instant::now() < deadline {
        if child.try_wait().expect("try_wait").is_some() {
            exited = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    if !exited {
        let _ = child.kill();
    }
    let _ = child.wait();
    assert!(exited, "service did not exit after the parent pipe closed");
}
