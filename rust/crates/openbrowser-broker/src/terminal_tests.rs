use super::*;
use std::fs;
use tempfile::TempDir;

fn manager(dir: &TempDir) -> TerminalManager {
    TerminalManager::open(dir.path().join("terminals.json")).unwrap()
}

fn request(
    manager: &mut TerminalManager,
    argv: &[&str],
    env_keys: &[&str],
) -> Result<ApprovalRequest, String> {
    manager.request_command(
        argv.iter().map(|part| part.to_string()).collect(),
        std::env::temp_dir().to_string_lossy().into_owned(),
        env_keys.iter().map(|key| key.to_string()).collect(),
        "full-access".into(),
        json!({"kind": "user"}),
        60.0,
        None,
    )
}

fn record(id: &str, status: &str) -> TerminalRecord {
    serde_json::from_value(json!({
        "terminal_id": id, "request_id": null, "argv": ["x"], "display_argv": ["x"],
        "cwd": "/", "permission_mode": "supervised", "provenance": {"kind": "user"},
        "pid": null, "pgid": null, "status": status, "exit_code": null, "output": "",
        "started_at_ms": 1, "finished_at_ms": null, "process_tree_gone": false,
    }))
    .unwrap()
}

#[test]
fn safe_environment_includes_windows_temp() {
    for key in ["TEMP", "TMP", "SYSTEMDRIVE", "PROGRAMDATA", "USERNAME"] {
        assert!(SAFE_RUN_ENV_KEYS.contains(&key), "{key}");
    }
}

#[test]
fn timeout_normalization_treats_zero_as_unbounded_and_clamps_positive() {
    assert_eq!(normalize_timeout_seconds(0.0), Ok(0.0));
    assert_eq!(normalize_timeout_seconds(0.01), Ok(0.1));
    assert_eq!(normalize_timeout_seconds(90.0), Ok(90.0));
    assert_eq!(normalize_timeout_seconds(9999.0), Ok(3600.0));
    assert!(normalize_timeout_seconds(-1.0).is_err());
    assert!(normalize_timeout_seconds(f64::NAN).is_err());
    assert!(normalize_timeout_seconds(f64::INFINITY).is_err());
}

#[test]
fn only_listed_variables_can_be_requested() {
    let dir = TempDir::new().unwrap();
    let mut manager = manager(&dir);
    let error = request(&mut manager, &["x"], &["PATH", "OPENBROWSER_TEST_SECRET"]).unwrap_err();
    assert!(error.contains("OPENBROWSER_TEST_SECRET"), "{error}");
    assert!(manager.approvals.is_empty());
    assert!(request(&mut manager, &["x"], &["PATH"]).is_ok());
}

#[test]
fn old_requests_make_room_and_waiting_ones_do_not() {
    let dir = TempDir::new().unwrap();
    let mut manager = manager(&dir);
    let first = request(&mut manager, &["x"], &[]).unwrap();
    for _ in 1..MAX_REQUESTS {
        request(&mut manager, &["x"], &[]).unwrap();
    }
    let error = request(&mut manager, &["x"], &[]).unwrap_err();
    assert!(error.contains("waiting"), "{error}");

    manager.consume_approved(&first.request_id, None).unwrap();
    let last = request(&mut manager, &["x"], &[]).unwrap();
    assert_eq!(manager.approvals.len(), MAX_REQUESTS);
    assert!(!manager.approvals.contains_key(&first.request_id));
    assert!(manager.approvals.contains_key(&last.request_id));
}

#[test]
fn a_decision_is_made_once() {
    let dir = TempDir::new().unwrap();
    let mut manager = manager(&dir);
    let request = manager
        .request_command(
            vec!["x".into()],
            std::env::temp_dir().to_string_lossy().into_owned(),
            Vec::new(),
            "supervised".into(),
            json!({"kind": "user"}),
            60.0,
            None,
        )
        .unwrap();
    let id = &request.request_id;
    assert!(manager
        .decide_approval(id, "approved", Some("wrong"))
        .is_err());
    assert!(manager.decide_approval(id, "maybe", None).is_err());
    assert!(manager.consume_approved(id, None).is_err());
    assert!(manager.decide_approval(id, "approved", None).is_ok());
    assert!(manager.decide_approval(id, "declined", None).is_err());
    assert_eq!(manager.approvals[id].status, "approved");
}

#[test]
fn with_full_access_a_command_can_be_answered_or_started_at_once() {
    let dir = TempDir::new().unwrap();
    let mut manager = manager(&dir);
    let mut ask = || request(&mut manager, &["x"], &[]).unwrap().request_id;
    let (approved, declined, unanswered) = (ask(), ask(), ask());
    assert_eq!(manager.approvals[&approved].status, "pending");
    manager
        .decide_approval(&approved, "approved", None)
        .unwrap();
    manager
        .decide_approval(&declined, "declined", None)
        .unwrap();
    assert!(manager.consume_approved(&approved, None).is_ok());
    assert!(manager.consume_approved(&declined, None).is_err());
    assert!(manager.consume_approved(&unanswered, None).is_ok());
    assert!(manager.consume_approved(&unanswered, None).is_err());
}

#[test]
fn only_the_newest_commands_are_kept_and_running_ones_always() {
    let dir = TempDir::new().unwrap();
    let mut manager = manager(&dir);
    manager
        .records
        .insert("running".into(), record("running", "running"));
    for at in 0..MAX_RECORDS as i64 + 10 {
        let mut ended = record(&format!("t{at}"), "exited");
        ended.started_at_ms = 1_000 + at;
        ended.output = "text".into();
        manager.records.insert(ended.terminal_id.clone(), ended);
    }
    manager.persist().unwrap();
    assert_eq!(manager.records.len(), MAX_RECORDS);
    assert!(manager.records.contains_key("running"));
    assert!(!manager.records.contains_key("t0"));
    let newest = &manager.records[&format!("t{}", MAX_RECORDS + 9)];
    assert_eq!(newest.output, "text");
    let with_output = manager.records.values().filter(|r| !r.output.is_empty());
    assert_eq!(with_output.count(), MAX_RECORDS_WITH_OUTPUT);
}

#[test]
fn the_list_of_commands_fits_in_one_message() {
    let dir = TempDir::new().unwrap();
    let mut manager = manager(&dir);
    for at in 0..MAX_RECORDS_WITH_OUTPUT as i64 {
        let mut ended = record(&format!("t{at}"), "exited");
        ended.started_at_ms = at;
        ended.output = "x".repeat(MAX_OUTPUT_BYTES);
        manager.records.insert(ended.terminal_id.clone(), ended);
    }
    let listed = manager.list_records();
    assert_eq!(listed.len(), MAX_RECORDS_WITH_OUTPUT);
    let size = serde_json::to_string(&listed).unwrap().len();
    assert!(
        size < openbrowser_broker_core::protocol::MAX_MESSAGE_BYTES,
        "{size}"
    );
    assert_eq!(listed.last().unwrap().output.len(), MAX_OUTPUT_BYTES);
    assert!(listed[0].output_truncated);
}

#[test]
fn a_list_from_a_newer_version_is_refused_and_a_damaged_one_is_set_aside() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("terminals.json");
    fs::write(&path, json!({"schema_version": 99, "data": {}}).to_string()).unwrap();
    let error = TerminalManager::open(path.clone()).err().unwrap();
    assert!(error.contains("schema"), "{error}");
    for damaged in [
        "{not json",
        r#"{"schema_version": 1, "data": {"t1": "wrong"}}"#,
    ] {
        fs::write(&path, damaged).unwrap();
        assert!(TerminalManager::open(path.clone())
            .unwrap()
            .records
            .is_empty());
        let kept = fs::read_to_string(dir.path().join("terminals.json.damaged")).unwrap();
        assert_eq!(kept, damaged);
    }
}

#[test]
fn a_program_is_a_name_or_a_full_path() {
    let dir = TempDir::new().unwrap();
    let ending = if cfg!(windows) { ".exe" } else { "" };
    let tool = dir.path().join(format!("tool{ending}"));
    fs::write(&tool, "#!/bin/sh\nexit 0\n").unwrap();
    let text = |path: &Path| path.to_string_lossy().into_owned();
    let path = text(dir.path());
    if cfg!(unix) {
        assert!(
            check_program(&text(&tool), &path).is_err(),
            "no permission to run"
        );
    }
    platform::make_executable(&tool);
    assert_eq!(check_program(&text(&tool), &path), Ok(()));
    assert_eq!(check_program("tool", &path), Ok(()));
    let around = dir.path().join("..").join(dir.path().file_name().unwrap());
    for wrong in [
        "relative/tool".to_string(),
        "../tool".into(),
        "./tool".into(),
        text(&dir.path().join(".").join("x")).replace("/x", "/./x"),
        text(&around.join(format!("tool{ending}"))),
        text(&dir.path().join("missing")),
        "definitely-not-a-real-command".into(),
        String::new(),
    ] {
        assert!(check_program(&wrong, &path).is_err(), "{wrong}");
    }
}

#[test]
fn a_command_knows_the_home_folder() {
    let dir = TempDir::new().unwrap();
    let mut manager = manager(&dir);
    let req = request(&mut manager, &["x"], &[]).unwrap();
    let keys: Vec<&str> = if cfg!(windows) {
        vec![
            "USERPROFILE",
            "APPDATA",
            "HOMEDRIVE",
            "HOMEPATH",
            "PROGRAMDATA",
            "PROGRAMFILES",
        ]
    } else {
        vec![
            "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR",
        ]
    };
    let env = keys
        .iter()
        .map(|key| (key.to_string(), format!("value-{key}")))
        .collect();
    let launch = Launch {
        terminal_id: "t1".into(),
        request: req,
        redactor: Redactor::new(),
        shell_env: Some(ShellEnvSnapshot {
            platform: if cfg!(windows) { "windows" } else { "unix" }.into(),
            shell: "sh".into(),
            home: dir.path().to_path_buf(),
            env,
            user_vars: BTreeMap::new(),
            sources: BTreeMap::new(),
            sources_loaded: Vec::new(),
            probed_shell: false,
        }),
        extra_env: BTreeMap::new(),
        stdin: None,
        format: Format::Text,
    };
    let built = command(&launch);
    let passed: BTreeMap<String, String> = built
        .as_std()
        .get_envs()
        .filter_map(|(key, value)| {
            value.map(|value| {
                (
                    key.to_string_lossy().into_owned(),
                    value.to_string_lossy().into_owned(),
                )
            })
        })
        .collect();
    for key in keys {
        assert_eq!(
            passed.get(key).map(String::as_str),
            Some(format!("value-{key}").as_str()),
            "{key} was not passed: {passed:?}"
        );
    }
}

#[cfg(windows)]
#[tokio::test]
async fn a_windows_script_program_runs_with_a_whole_argument() {
    let dir = TempDir::new().unwrap();
    let bin = dir.path().join("folder with space");
    fs::create_dir_all(&bin).unwrap();
    fs::write(bin.join("hello.cmd"), "@echo off\r\necho %~1\r\n").unwrap();
    let path = bin.to_string_lossy().into_owned();
    assert_eq!(check_program("hello", &path), Ok(()));

    let mut manager = manager(&dir);
    let req = manager
        .request_command(
            vec!["hello".into(), "a b".into()],
            path.clone(),
            Vec::new(),
            "full-access".into(),
            json!({"kind": "user"}),
            30.0,
            None,
        )
        .unwrap();
    let mut env = BTreeMap::new();
    env.insert("PATH".into(), path);
    let launch = Launch {
        terminal_id: "t1".into(),
        request: req,
        redactor: Redactor::new(),
        shell_env: Some(ShellEnvSnapshot {
            platform: "windows".into(),
            shell: "cmd".into(),
            home: dir.path().to_path_buf(),
            env,
            user_vars: BTreeMap::new(),
            sources: BTreeMap::new(),
            sources_loaded: Vec::new(),
            probed_shell: false,
        }),
        extra_env: BTreeMap::new(),
        stdin: None,
        format: Format::Text,
    };
    let out = command(&launch).output().await.expect("start hello.cmd");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "a b");
}

/// These start real programs through a shell. `contract_e2e.rs` covers the same on Windows.
#[cfg(unix)]
mod programs {
    use super::*;
    use std::os::unix::process::CommandExt;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;

    const OWN_SESSION: &str = "use POSIX; POSIX::setsid();";

    struct Run {
        dir: TempDir,
        manager: Arc<Mutex<TerminalManager>>,
        shown: Arc<std::sync::Mutex<String>>,
        started: Result<TerminalRecord, String>,
    }

    impl Run {
        fn id(&self) -> &str {
            &self.started.as_ref().unwrap().terminal_id
        }

        async fn record(&self) -> TerminalRecord {
            self.manager.lock().await.records[self.id()].clone()
        }

        async fn stop(&self) -> TerminalRecord {
            TerminalManager::stop(&self.manager, self.id())
                .await
                .unwrap()
        }

        async fn until(
            &self,
            what: &str,
            check: impl Fn(&TerminalRecord) -> bool,
        ) -> TerminalRecord {
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let record = self.record().await;
                if check(&record) {
                    return record;
                }
                assert!(Instant::now() < deadline, "{what}: {record:?}");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }

        async fn end(&self) -> TerminalRecord {
            self.until("the command ends", |r| r.finished_at_ms.is_some())
                .await
        }

        async fn until_shown(&self, text: &str) {
            let what = format!("{text} is shown");
            self.until(&what, |_| self.shown.lock().unwrap().contains(text))
                .await;
        }
    }

    #[derive(Default)]
    struct Options {
        timeout_seconds: Option<f64>,
        secrets: &'static [&'static str],
        fails_on_output: bool,
        fails_on_exit: bool,
        cannot_save: bool,
    }

    async fn run(script: &str, options: Options) -> Run {
        let dir = TempDir::new().unwrap();
        let mut manager = manager(&dir);
        let mut request = request(&mut manager, &["/bin/sh", "-c", script], &[]).unwrap();
        request.timeout_seconds = options.timeout_seconds.unwrap_or(60.0);
        if options.cannot_save {
            fs::write(dir.path().join("file"), "").unwrap();
            manager.state_path = dir.path().join("file").join("terminals.json");
        }
        let manager = Arc::new(Mutex::new(manager));
        let shown = Arc::new(std::sync::Mutex::new(String::new()));
        let mut redactor = Redactor::new();
        options
            .secrets
            .iter()
            .for_each(|secret| redactor.add_secret(secret));
        let on_output: OnOutput = {
            let shown = shown.clone();
            Arc::new(move |text, _| {
                let shown = shown.clone();
                Box::pin(async move {
                    if options.fails_on_output {
                        return Err("journal quota exceeded".into());
                    }
                    shown.lock().unwrap().push_str(&text);
                    Ok(())
                })
            })
        };
        let on_exit: OnExit = Arc::new(move |_| {
            Box::pin(async move {
                if !options.fails_on_exit {
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(300)).await;
                Err("journal append failed".into())
            })
        });
        let launch = Launch {
            terminal_id: "t1".into(),
            request,
            redactor,
            shell_env: None,
            extra_env: BTreeMap::new(),
            stdin: None,
            format: Format::Text,
        };
        let started = TerminalManager::start(manager.clone(), launch, on_output, on_exit).await;
        Run {
            dir,
            manager,
            shown,
            started,
        }
    }

    /// Starts a program outside the broker, as a program of an earlier broker or of the user.
    fn other_program() -> std::process::Child {
        let mut command = std::process::Command::new("/bin/sleep");
        command.arg("30").process_group(0);
        command.spawn().unwrap()
    }

    async fn child_pid(run: &Run, file: &str) -> u32 {
        let path = run.dir.path().join(file);
        run.until("the child starts", |_| {
            fs::read_to_string(&path).is_ok_and(|text| text.ends_with('\n'))
        })
        .await;
        fs::read_to_string(&path).unwrap().trim().parse().unwrap()
    }

    /// A child that leaves the group of the command and writes its number to a file.
    fn escaping_child(run_dir_file: &str, more: &str) -> String {
        format!("perl -e '{OWN_SESSION} {more} open(F, \">\", \"{run_dir_file}\"); print F \"$$\\n\"; close F; sleep 30' >/dev/null 2>&1")
    }

    #[tokio::test]
    async fn a_printed_private_key_is_never_shown_or_saved() {
        let script = "printf '%s\\n' '-----BEGIN PRIVATE KEY-----' SECRETBODY '-----END PRIVATE KEY-----' after";
        let run = run(script, Options::default()).await;
        let ended = run.end().await;
        assert_eq!(ended.output, "[REDACTED_PRIVATE_KEY]\nafter\n");
        assert_eq!(*run.shown.lock().unwrap(), ended.output);
    }

    #[tokio::test]
    async fn output_is_shown_while_the_command_runs() {
        let options = Options {
            secrets: &["topsecret"],
            ..Options::default()
        };
        let run = run(
            "printf 'Password: '; sleep 0.3; printf top; sleep 0.3; printf 'secret ok'; sleep 30",
            options,
        )
        .await;
        run.until_shown("Password: ").await;
        run.until_shown("[REDACTED] ok").await;
        assert!(run.record().await.finished_at_ms.is_none());
        let stopped = run.stop().await;
        assert_eq!(stopped.output, "Password: [REDACTED] ok");
    }

    #[tokio::test]
    async fn output_that_is_no_text_is_read_to_the_end() {
        let run = run(
            "printf 'caf\\351\\n'; printf 'last line'",
            Options::default(),
        )
        .await;
        let ended = run.end().await;
        assert_eq!(ended.output, "caf\u{fffd}\nlast line");
        assert_eq!(ended.exit_code, Some(0));
    }

    #[tokio::test]
    async fn long_output_keeps_its_end() {
        let run = run(
            "head -c 300000 /dev/zero; printf 'the error'",
            Options::default(),
        )
        .await;
        let ended = run.end().await;
        assert!(ended.output_truncated);
        assert_eq!(ended.output_bytes, 300_009);
        assert!(ended.output.ends_with("the error"));
        assert!(serde_json::to_string(&ended.output).unwrap().len() <= MAX_OUTPUT_BYTES + 2);
        assert_eq!(run.stop().await, ended);
    }

    #[tokio::test]
    async fn a_command_that_floods_its_output_can_be_stopped() {
        let run = run("while :; do echo a line of noise; done", Options::default()).await;
        run.until_shown(&"a line of noise\n".repeat(20_000)).await;
        let begin = Instant::now();
        let ended = run.stop().await;
        assert!(begin.elapsed() < Duration::from_secs(10));
        assert_eq!((ended.stopped, ended.process_tree_gone), (true, true));
        assert!(ended.output_truncated && ended.output.len() <= 256 * 1024);
        assert_gone(ended.pid.unwrap()).await;
    }

    #[tokio::test]
    async fn a_command_without_a_time_limit_runs_until_it_is_stopped() {
        let options = Options {
            timeout_seconds: Some(0.0),
            ..Options::default()
        };
        let run = run("sleep 30", options).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(run.record().await.status, "running");
        let stopped = run.stop().await;
        assert_eq!(stopped.status, "exited");
        assert!(stopped.process_tree_gone && stopped.stopped && !stopped.timed_out);
        assert!(!platform::process_alive(stopped.pid.unwrap()));
        assert_eq!(run.stop().await, stopped, "a second stop changes nothing");
    }

    #[tokio::test]
    async fn a_time_limit_ends_the_command() {
        let options = Options {
            timeout_seconds: Some(0.3),
            ..Options::default()
        };
        let run = run("sleep 30", options).await;
        let ended = run.end().await;
        assert!(ended.timed_out && ended.process_tree_gone && !ended.stopped);
    }

    #[tokio::test]
    async fn a_stopped_command_is_still_known_after_a_restart() {
        let options = Options {
            secrets: &["topsecret"],
            ..Options::default()
        };
        let run = run("printf topsecret; sleep 30", options).await;
        run.until_shown("[REDACTED]").await;
        let stopped = run.stop().await;
        assert_eq!(stopped.output, "[REDACTED]");
        let path = run.dir.path().join("terminals.json");
        let restarted = Arc::new(Mutex::new(TerminalManager::open(path).unwrap()));
        assert_eq!(TerminalManager::stop(&restarted, "t1").await, Ok(stopped));
        let error = TerminalManager::stop(&restarted, "missing")
            .await
            .unwrap_err();
        assert!(error.contains("unknown terminal"), "{error}");
    }

    #[tokio::test]
    async fn stopping_an_ended_command_does_not_end_another_program() {
        let run = run("exit 0", Options::default()).await;
        run.end().await;
        let mut other = other_program();
        run.manager.lock().await.records.get_mut("t1").unwrap().pgid = Some(other.id() as i32);
        assert_eq!(run.stop().await.status, "exited");
        assert!(platform::process_alive(other.id()));
        other.kill().unwrap();
        other.wait().unwrap();
    }

    /// A program that was ended keeps its number for a moment, longer on a busy machine.
    async fn assert_gone(pid: u32) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while platform::process_alive(pid) {
            assert!(Instant::now() < deadline, "{pid} still runs");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn a_child_in_its_own_session_ends_with_the_command() {
        let dir = TempDir::new().unwrap();
        let file = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
        // Stopped by the user, ignoring the request to end, and left behind by the command.
        let stubborn = "$SIG{TERM} = \"IGNORE\";";
        for (name, script) in [
            (
                "stop",
                format!("{} & wait", escaping_child(&file("stop"), "")),
            ),
            (
                "ignore",
                format!(
                    "trap '' TERM; {} & wait",
                    escaping_child(&file("ignore"), stubborn)
                ),
            ),
            (
                "exit",
                format!("{} & sleep 1.5", escaping_child(&file("exit"), "")),
            ),
        ] {
            let run = run(&script, Options::default()).await;
            let path = file(name);
            let child = child_pid(&run, &path).await;
            run.until("the child is known", |r| {
                r.escaped.iter().any(|p| p.pid == child)
            })
            .await;
            let begin = Instant::now();
            let ended = match name {
                "exit" => run.end().await,
                _ => run.stop().await,
            };
            assert!(begin.elapsed() < Duration::from_secs(5), "{name}");
            assert!(ended.process_tree_gone, "{name}");
            assert_eq!(ended.status, "exited", "{name}");
            assert_gone(child).await;
        }
    }

    #[tokio::test]
    async fn a_restarted_broker_ends_what_an_earlier_one_left_running() {
        let dir = TempDir::new().unwrap();
        let mut leader = other_program();
        let mut escaped = other_program();
        let mut unrelated = other_program();
        let now = now_ms();
        let known = |child: &std::process::Child| platform::KnownProcess {
            pid: child.id(),
            started_at_ms: now,
        };
        let mut manager = manager(&dir);
        let mut left = record("left", "running");
        left.pgid = Some(leader.id() as i32);
        left.leader_started_at_ms = Some(now);
        left.started_at_ms = now;
        left.escaped = vec![known(&escaped)];
        let mut reused = left.clone();
        reused.terminal_id = "reused".into();
        reused.pgid = Some(unrelated.id() as i32);
        reused.leader_started_at_ms = Some(now - 60_000);
        reused.escaped = Vec::new();
        for record in [left, reused, record("ended", "exited")] {
            manager.records.insert(record.terminal_id.clone(), record);
        }
        manager.persist().unwrap();

        let mut restarted = TerminalManager::open(dir.path().join("terminals.json")).unwrap();
        let changed = restarted.reconcile().unwrap();
        let names: Vec<_> = changed.iter().map(|r| r.terminal_id.as_str()).collect();
        assert_eq!(names, ["left", "reused"]);
        for record in &changed {
            assert_eq!(record.status, "failed");
            assert!(record.process_tree_gone);
            assert!(record.error.as_deref().unwrap().contains("restarted"));
        }
        assert!(!platform::process_alive(leader.id()));
        assert!(!platform::process_alive(escaped.id()));
        assert!(platform::process_alive(unrelated.id()));
        unrelated.kill().unwrap();
        for child in [&mut leader, &mut escaped, &mut unrelated] {
            child.wait().unwrap();
        }
    }

    #[tokio::test]
    async fn a_command_ends_when_its_output_cannot_be_recorded() {
        let options = Options {
            fails_on_output: true,
            ..Options::default()
        };
        let run = run("printf hello; sleep 30", options).await;
        let ended = run.end().await;
        assert_eq!(ended.status, "failed");
        assert_eq!(ended.output, "hello");
        assert_eq!(ended.error.as_deref(), Some("journal quota exceeded"));
        assert!(ended.process_tree_gone);
        assert!(!platform::process_alive(ended.pid.unwrap()));
        assert_eq!(run.stop().await, ended);
    }

    #[tokio::test]
    async fn a_command_whose_end_cannot_be_recorded_is_marked() {
        let options = Options {
            fails_on_exit: true,
            ..Options::default()
        };
        let run = run("printf done", options).await;
        // A stop that arrives while the end is being recorded waits for the result.
        run.until("the command is over", |r| r.finished_at_ms.is_some())
            .await;
        let ended = run.stop().await;
        assert_eq!(ended.status, "failed");
        assert_eq!(ended.exit_code, Some(0));
        assert_eq!(ended.error.as_deref(), Some("journal append failed"));
        assert_eq!(run.stop().await, ended);
    }

    #[tokio::test]
    async fn a_command_that_cannot_be_saved_does_not_keep_running() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("pid");
        let script = format!("echo $$ > '{}'; exec sleep 30", file.display());
        let options = Options {
            cannot_save: true,
            ..Options::default()
        };
        let begin = Instant::now();
        let run = run(&script, options).await;
        assert!(run.started.is_err());
        assert!(begin.elapsed() < Duration::from_secs(5));
        assert!(run.manager.lock().await.records.is_empty());
        // A program that still runs has written its number by now.
        tokio::time::sleep(Duration::from_millis(500)).await;
        if let Ok(pid) = fs::read_to_string(&file).unwrap_or_default().trim().parse() {
            assert!(!platform::process_alive(pid));
        }
    }

    #[tokio::test]
    async fn an_ended_command_calls_back_once() {
        let calls = Arc::new(AtomicUsize::new(0));
        let was_saved = Arc::new(AtomicBool::new(false));
        let dir = TempDir::new().unwrap();
        let mut manager = manager(&dir);
        let request = request(&mut manager, &["/bin/sh", "-c", "exit 3"], &[]).unwrap();
        let path = dir.path().join("terminals.json");
        let on_exit: OnExit = {
            let (calls, was_saved) = (calls.clone(), was_saved.clone());
            Arc::new(move |ended| {
                calls.fetch_add(1, Ordering::SeqCst);
                let saved = TerminalManager::open(path.clone()).unwrap();
                was_saved.store(saved.records["t1"] == ended, Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            })
        };
        let launch = Launch {
            terminal_id: "t1".into(),
            request,
            redactor: Redactor::new(),
            shell_env: None,
            extra_env: BTreeMap::new(),
            stdin: None,
            format: Format::Text,
        };
        let manager = Arc::new(Mutex::new(manager));
        let on_output: OnOutput = Arc::new(|_, _| Box::pin(async { Ok(()) }));
        TerminalManager::start(manager.clone(), launch, on_output, on_exit)
            .await
            .unwrap();
        let ended = TerminalManager::stop(&manager, "t1").await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            was_saved.load(Ordering::SeqCst),
            "saved before it is reported"
        );
        assert!(ended.process_tree_gone);
    }
}
