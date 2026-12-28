use super::*;
use tempfile::TempDir;

struct Repo {
    dir: TempDir,
    manager: ProjectManager,
}

impl Repo {
    fn new() -> Self {
        Self::with(&[("README.md", "hello\n")])
    }

    fn with(files: &[(&str, &str)]) -> Self {
        let dir = TempDir::new().unwrap();
        let root = dir.path().join("repo");
        fs::create_dir(&root).unwrap();
        for args in [
            vec!["init", "-q", "-b", "main"],
            vec!["config", "user.name", "Test"],
            vec!["config", "user.email", "test@openbrowser.invalid"],
            vec!["config", "core.autocrlf", "false"],
        ] {
            git_write_cmd(&root, &args).unwrap();
        }
        for (name, text) in files {
            write(&root.join(name), text);
        }
        git_write_cmd(&root, &["add", "-A", "-f"]).unwrap();
        git_write_cmd(&root, &["commit", "-q", "-m", "seed"]).unwrap();
        let mut manager = ProjectManager::open(root.clone(), &dir.path().join("data")).unwrap();
        manager
            .add_source_commit(&json!({
                "source_kind": "local_folder",
                "target": root.to_string_lossy(),
                "confirmed": true,
            }))
            .unwrap();
        Self { dir, manager }
    }

    fn root(&self) -> PathBuf {
        self.dir.path().join("repo")
    }

    fn worktree(&mut self, name: &str) -> PathBuf {
        let made = self.manager.create_worktree(None, name, None, None);
        PathBuf::from(made.unwrap().path)
    }

    fn clean(&mut self, target: &Path) -> Result<Value, String> {
        self.manager
            .cleanup_worktree(None, &target.to_string_lossy(), false)
    }
}

fn write(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn files(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).unwrap().flatten() {
            match entry.path().is_dir() {
                true => folders.push(entry.path()),
                false => found.push(entry.path()),
            }
        }
    }
    found
}

#[test]
fn unsaved_work_is_archived_and_secrets_are_kept_apart() {
    let mut repo = Repo::with(&[
        ("README.md", "hello\n"),
        (".env", "BASE_ENV=1\n"),
        (
            ".gitignore",
            ".env.local\nprivate.pem\nnested/credentials.json\n",
        ),
    ]);
    let target = repo.worktree("dirty-task");
    for (name, text) in [
        ("README.md", "hello\nunique tracked work\n"),
        (".env", "ARCHIVE_SECRET=do-not-copy\n"),
        (".env.local", "LOCAL_SECRET=do-not-copy\n"),
        ("dirty.txt", "unique work\n"),
        ("Notizen für später é.txt", "keep this too\n"),
        ("private.pem", "-----BEGIN PRIVATE KEY-----\nsecret\n"),
        ("nested/notes.txt", "keep me\n"),
        ("nested/credentials.json", "{\"token\": \"do-not-copy\"}\n"),
    ] {
        write(&target.join(name), text);
    }
    let result = repo.clean(&target).unwrap();
    assert_eq!(
        (&result["removed"], &result["dirty"]),
        (&json!(true), &json!(true))
    );
    assert!(!target.exists());
    let archive = PathBuf::from(result["archive"].as_str().unwrap());
    let text = |name: &str| fs::read_to_string(archive.join(name)).unwrap();
    assert_eq!(text("untracked/dirty.txt"), "unique work\n");
    assert_eq!(
        text("untracked/Notizen für später é.txt"),
        "keep this too\n"
    );
    assert_eq!(text("untracked/nested/notes.txt"), "keep me\n");
    assert!(text("changes.patch").contains("unique tracked work"));
    assert_eq!(text("secrets/.env"), "ARCHIVE_SECRET=do-not-copy\n");
    assert_eq!(
        text("secrets/nested/credentials.json"),
        "{\"token\": \"do-not-copy\"}\n"
    );
    let secrets = [
        "secrets/.env",
        "secrets/.env.local",
        "secrets/nested/credentials.json",
        "secrets/private.pem",
    ];
    assert_eq!(result["quarantined_secrets"], json!(secrets));
    let manifest: Value = serde_json::from_str(&text("manifest.json")).unwrap();
    assert_eq!(manifest["quarantined_secrets"], json!(secrets));
    let excluded = [
        ".env",
        ".env.local",
        "nested/credentials.json",
        "private.pem",
    ];
    assert_eq!(manifest["excluded_secrets"], json!(excluded));
    for file in files(&archive) {
        if !file.starts_with(archive.join("secrets")) {
            let bytes = fs::read(&file).unwrap();
            let text = String::from_utf8_lossy(&bytes);
            assert!(
                !text.contains("do-not-copy") && !text.contains("PRIVATE KEY"),
                "{file:?}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&file), 0o600, "{file:?}");
            assert_eq!(mode(file.parent().unwrap()), 0o700, "{file:?}");
        }
    }
    let branches = git_cmd(&repo.root(), &["branch", "--list", "task/dirty-task"]).unwrap();
    assert!(branches.contains("task/dirty-task"), "the branch is kept");
}

#[test]
fn an_ignored_secret_alone_is_reason_enough_for_an_archive() {
    let mut repo = Repo::with(&[("README.md", "hello\n"), (".gitignore", ".env\n")]);
    let target = repo.worktree("ignored-secret");
    write(&target.join(".env"), "IGNORED_SECRET=1\n");
    let result = repo.clean(&target).unwrap();
    assert_eq!(result["dirty"], true);
    let archive = PathBuf::from(result["archive"].as_str().unwrap());
    let kept = fs::read_to_string(archive.join("secrets/.env")).unwrap();
    assert_eq!(kept, "IGNORED_SECRET=1\n");
    assert!(!archive.join("untracked/.env").exists());
}

#[test]
fn the_patch_restores_text_in_every_encoding() {
    let mut repo = Repo::new();
    write(&repo.root().join("latin.txt"), "one\n");
    git_write_cmd(&repo.root(), &["add", "latin.txt"]).unwrap();
    git_write_cmd(&repo.root(), &["commit", "-q", "-m", "latin"]).unwrap();
    let target = repo.worktree("encoding");
    let changed = b"one\ncaf\xe9\n";
    fs::write(target.join("latin.txt"), changed).unwrap();
    let result = repo.clean(&target).unwrap();
    let patch = Path::new(result["archive"].as_str().unwrap()).join("changes.patch");
    git_write_cmd(&repo.root(), &["apply", &patch.to_string_lossy()]).unwrap();
    assert_eq!(fs::read(repo.root().join("latin.txt")).unwrap(), changed);
}

#[test]
fn nothing_is_removed_when_the_work_cannot_be_archived() {
    let mut repo = Repo::new();
    let target = repo.worktree("full-disk");
    write(&target.join("dirty.txt"), "unique work\n");
    let archives = repo.manager.archives_dir.clone();
    let _ = fs::remove_dir_all(&archives);
    write(&archives, "a file where the folder should be");
    assert!(repo.clean(&target).is_err());
    assert_eq!(
        fs::read_to_string(target.join("dirty.txt")).unwrap(),
        "unique work\n"
    );
    fs::remove_file(&archives).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let locked = target.join("dirty.txt");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let error = repo.clean(&target).unwrap_err();
        assert!(error.contains("dirty.txt"), "{error}");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(target.is_dir());
    }
    assert_eq!(repo.clean(&target).unwrap()["removed"], true);
}

#[test]
fn a_diff_shows_changes_without_secrets_and_says_why_it_is_empty() {
    let repo = Repo::with(&[
        ("README.md", "hello\n"),
        ("menü.txt", "soup\n"),
        (".env", "TOKEN=old\n"),
        ("credentials.json", "{\"token\": \"old\"}\n"),
    ]);
    write(&repo.root().join("README.md"), "hello\nvisible change\n");
    write(&repo.root().join("menü.txt"), "salad\n");
    write(&repo.root().join(".env"), "TOKEN=DIFF_SECRET\n");
    write(
        &repo.root().join("credentials.json"),
        "{\"token\": \"CREDENTIAL_SECRET\"}\n",
    );
    let shown = repo.manager.diff(None, None).unwrap();
    let text = shown["diff"].as_str().unwrap();
    assert!(text.contains("visible change") && text.contains("b/menü.txt"));
    assert!(!text.contains("DIFF_SECRET") && !text.contains("CREDENTIAL_SECRET"));
    assert_eq!(shown["error"], Value::Null);

    let plain = TempDir::new().unwrap();
    let folder = plain.path().join("plain");
    fs::create_dir(&folder).unwrap();
    let mut manager = ProjectManager::open(folder.clone(), &plain.path().join("data")).unwrap();
    manager
        .add_source_commit(&json!({
            "source_kind": "local_folder",
            "target": folder.to_string_lossy(),
            "confirmed": true,
        }))
        .unwrap();
    let failed = manager.diff(None, None).unwrap();
    let error = failed["error"].as_str().unwrap_or_default();
    assert!(
        error.to_lowercase().contains("not a git repository"),
        "{failed}"
    );
}

#[cfg(unix)]
#[test]
fn programs_of_a_repository_are_never_run() {
    let mut repo = Repo::new();
    let marker = repo.dir.path().join("ran");
    let script = format!("#!/bin/sh\ntouch '{}'\n", marker.display());
    let external = repo.dir.path().join("external.sh");
    for path in [&repo.root().join(".git/hooks/post-checkout"), &external] {
        write(path, &script);
        platform::make_executable(path);
    }
    let external = external.to_string_lossy().into_owned();
    for key in ["diff.external", "core.fsmonitor"] {
        git_write_cmd(&repo.root(), &["config", key, &external]).unwrap();
    }
    write(&repo.root().join("README.md"), "hello\nmore\n");
    repo.manager.diff(None, None).unwrap();
    let target = repo.worktree("safe-task");
    write(&target.join("README.md"), "hello\nchange\n");
    repo.clean(&target).unwrap();
    assert!(!marker.exists());
}

#[test]
fn a_worktree_left_by_an_interrupted_request_is_taken_over() {
    let mut repo = Repo::new();
    let root = repo.root().real_path().unwrap();
    let target = root.join(".worktrees").join("retry-task");
    let text = target.to_string_lossy().into_owned();
    git_write_cmd(
        &root,
        &["worktree", "add", "-b", "agent/retry-task", &text, "HEAD"],
    )
    .unwrap();
    let create = |repo: &mut Repo, name: &str| {
        let branch = format!("agent/{name}");
        repo.manager
            .create_worktree(None, name, Some(&branch), None)
    };
    let adopted = create(&mut repo, "retry-task").unwrap();
    assert_eq!(
        (&adopted.path, adopted.branch.as_str()),
        (&text, "agent/retry-task")
    );
    assert_eq!(create(&mut repo, "retry-task").unwrap().id, adopted.id);
    let listed = &repo.manager.projects.values().next().unwrap().worktrees;
    assert_eq!(listed.len(), 1);

    fs::create_dir_all(root.join(".worktrees/unrelated")).unwrap();
    let error = create(&mut repo, "unrelated").unwrap_err();
    assert!(error.contains("not the requested worktree"), "{error}");
}

#[test]
fn worktrees_never_show_up_as_changes() {
    let mut repo = Repo::new();
    let info = repo.root().join(".git/info");
    fs::remove_dir_all(&info).unwrap();
    let target = repo.worktree("ignore-task");
    assert!(target.is_dir());
    let exclude = fs::read_to_string(info.join("exclude")).unwrap();
    assert!(exclude.lines().any(|line| line == ".worktrees/"));
    assert_eq!(
        git_cmd(&repo.root(), &["status", "--porcelain"]).unwrap(),
        ""
    );

    let mut blocked = Repo::new();
    let exclude = blocked.root().join(".git/info/exclude");
    fs::remove_file(&exclude).unwrap();
    fs::create_dir(&exclude).unwrap();
    let made = blocked
        .manager
        .create_worktree(None, "blocked-task", None, None);
    assert!(made.unwrap_err().contains("cannot be ignored"));
    assert!(!blocked.root().join(".worktrees").exists());
}

#[cfg(unix)]
#[test]
fn a_linked_worktree_folder_is_refused() {
    let mut repo = Repo::new();
    let outside = repo.dir.path().join("outside");
    fs::create_dir(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, repo.root().join(".worktrees")).unwrap();
    let made = repo.manager.create_worktree(None, "escape", None, None);
    assert!(made.unwrap_err().contains("symlink"));
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
}

#[test]
fn a_secret_in_a_folder_with_an_accent_cannot_be_committed() {
    let mut repo = Repo::new();
    let target = repo.worktree("accent");
    write(&target.join("café/.env"), "TOKEN=1\n");
    write(&target.join("café/menu.txt"), "ok\n");
    let id = repo.manager.projects.values().next().unwrap().worktrees[0]
        .id
        .clone();
    let act = |repo: &mut Repo, action: &str, paths: &[&str]| {
        let paths = paths.iter().map(|path| path.to_string()).collect();
        repo.manager.execute_git_write(
            &id,
            action,
            true,
            false,
            false,
            paths,
            Some("message"),
            None,
            None,
        )
    };
    assert!(act(&mut repo, "stage", &["café/.env"]).is_err());
    git_write_cmd(&target, &["add", "-f", "café/.env", "café/menu.txt"]).unwrap();
    let error = act(&mut repo, "commit", &[]).unwrap_err();
    assert!(error.contains(".env"), "{error}");
}

#[test]
fn a_repository_inside_a_worktree_is_never_thrown_away() {
    let mut repo = Repo::new();
    let target = repo.worktree("nested-repo");
    let nested = target.join("library");
    write(&nested.join("work.txt"), "only copy\n");
    for args in [
        vec!["init", "-q"],
        vec!["add", "."],
        vec![
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@openbrowser.invalid",
            "commit",
            "-q",
            "-m",
            "work",
        ],
    ] {
        git_write_cmd(&nested, &args).unwrap();
    }
    let error = repo.clean(&target).unwrap_err();
    assert!(error.contains("library"), "{error}");
    git_write_cmd(&target, &["add", "library"]).unwrap();
    let error = repo.clean(&target).unwrap_err();
    assert!(error.contains("library"), "{error}");
    assert!(nested.join("work.txt").is_file());
}

#[cfg(unix)]
#[test]
fn links_are_archived_as_links() {
    let mut repo = Repo::new();
    let target = repo.worktree("links");
    std::os::unix::fs::symlink("/nowhere/notes.txt", target.join("notes")).unwrap();
    let result = repo.clean(&target).unwrap();
    let archive = PathBuf::from(result["archive"].as_str().unwrap());
    let link = fs::read_link(archive.join("untracked/notes")).unwrap();
    assert_eq!(link, Path::new("/nowhere/notes.txt"));
}

#[test]
fn a_worktree_deleted_by_hand_can_be_made_again() {
    let mut repo = Repo::new();
    let target = repo.worktree("again");
    fs::remove_dir_all(&target).unwrap();
    assert_eq!(repo.worktree("again"), target);
    fs::remove_dir_all(&target).unwrap();
    assert_eq!(repo.clean(&target).unwrap()["already_absent"], true);
    assert_eq!(repo.worktree("again"), target);
    let listed = &repo.manager.projects.values().next().unwrap().worktrees;
    assert_eq!(listed.len(), 1);
}

#[test]
fn changed_files_are_listed_by_their_real_names() {
    let repo = Repo::with(&[("old name.txt", "a longer line of text\n")]);
    git_write_cmd(&repo.root(), &["mv", "old name.txt", "new name.txt"]).unwrap();
    write(&repo.root().join("my café/.env"), "TOKEN=1\n");
    write(&repo.root().join("my café/menu.txt"), "ok\n");
    git_write_cmd(&repo.root(), &["add", "-N", "."]).unwrap();
    let status = repo.manager.git_status(None, None).unwrap();
    let listed: Vec<(&str, bool)> = status["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let secret = entry["secret_excluded"].as_bool().unwrap();
            (entry["path"].as_str().unwrap(), secret)
        })
        .collect();
    assert_eq!(
        listed,
        [
            ("my café/.env", true),
            ("my café/menu.txt", false),
            ("new name.txt", false)
        ]
    );
    let names = repo.manager.list_files(None, 100).unwrap();
    assert_eq!(names, ["my café/menu.txt", "new name.txt"]);
}

#[test]
fn a_project_folder_that_was_moved_is_named_as_the_problem() {
    let mut repo = Repo::new();
    fs::rename(repo.root(), repo.dir.path().join("elsewhere")).unwrap();
    let manager = &mut repo.manager;
    let answers = [
        ("files", manager.list_files_entries(None, None, "").err()),
        ("read", manager.read_file(None, None, "README.md").err()),
        ("diff", manager.diff(None, None).err()),
        (
            "worktree",
            manager.create_worktree(None, "next", None, None).err(),
        ),
        (
            "write",
            manager
                .write_file(None, None, "README.md", "new\n", "", true)
                .err(),
        ),
    ];
    for (request, answer) in answers {
        assert_eq!(answer.as_deref(), Some(FOLDER_MISSING), "{request}");
    }
}
