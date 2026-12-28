use super::*;
use tempfile::TempDir;

struct Setup {
    dir: TempDir,
    pin: Option<String>,
}

impl Setup {
    fn new() -> Self {
        let dir = TempDir::new().unwrap();
        let setup = Self { dir, pin: None };
        setup.skill("setup", "name: setup\ndescription: Test skill\n");
        let plugin = setup.path("plugin/.claude-plugin");
        fs::create_dir_all(&plugin).unwrap();
        fs::write(plugin.join("plugin.json"), r#"{"version": "1.2.3"}"#).unwrap();
        fs::create_dir(setup.path(".codex")).unwrap();
        setup
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().real_path().unwrap().join(name)
    }

    fn skill(&self, name: &str, header: &str) {
        let folder = self.path("plugin/skills").join(name);
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("SKILL.md"), format!("---\n{header}---\nBody\n")).unwrap();
    }

    fn installer(&self) -> SkillInstaller {
        let roots = vec![self.path(".codex/skills"), self.path(".claude/skills")];
        SkillInstaller::new(
            self.path("plugin/skills"),
            self.path("receipts"),
            roots,
            self.pin.clone(),
        )
    }

    fn link(&self) -> PathBuf {
        self.path(".codex/skills/openbrowser")
    }

    /// Puts a link of someone at the place of ours and returns where it leads.
    fn link_to(&self, folder: &str) -> PathBuf {
        let folder = self.path(folder);
        fs::create_dir_all(&folder).unwrap();
        fs::create_dir_all(self.path(".codex/skills")).unwrap();
        platform::link_dir(&folder, &self.link()).unwrap();
        folder
    }
}

#[test]
fn skills_are_linked_once_and_the_receipt_says_what_was_installed() {
    let setup = Setup::new();
    let found = setup.installer().inventory();
    assert_eq!(
        (&found["valid"], &found["pinned"]),
        (&json!(true), &json!(false))
    );
    assert_eq!(
        (&found["expected_sha256"], &found["digest_matches"]),
        (&Value::Null, &Value::Null)
    );
    let first = setup.installer().install().unwrap();
    assert_eq!(first["targets"][0]["status"], "linked");
    assert_eq!(
        first["targets"][1]["status"], "skipped",
        "Claude Code is not installed"
    );
    assert!(!setup.path(".claude").exists());
    assert!(setup.link().join("setup/SKILL.md").is_file());
    let second = setup.installer().install().unwrap();
    assert_eq!(second["targets"][0]["status"], "current");
    let path = PathBuf::from(first["receipt_path"].as_str().unwrap());
    let (_, saved) = read_versioned(&path).unwrap();
    let saved = saved.unwrap();
    assert_eq!(
        (&saved["version"], &saved["sha256"]),
        (&json!("1.2.3"), &found["sha256"])
    );
    assert!(setup.installer().ensure_installed().is_none());
}

#[test]
fn a_link_of_someone_else_stays() {
    let setup = Setup::new();
    let own = setup.link_to("my-own-skills");
    let found = setup.installer().inventory();
    assert_eq!(found["targets"][0]["conflict"], FOREIGN_LINK);
    assert!(setup.installer().ensure_installed().is_none());
    let result = setup.installer().install().unwrap()["targets"][0].clone();
    assert_eq!(
        (&result["status"], &result["reason"]),
        (&json!("conflict"), &json!(FOREIGN_LINK))
    );
    assert_eq!(setup.link().real_path().unwrap(), own);
    // A receipt that only reports the conflict does not make the link ours.
    let again = setup.installer().install().unwrap();
    assert_eq!(again["targets"][0]["status"], "conflict");
}

#[test]
fn a_link_from_an_earlier_version_is_replaced_even_when_its_folder_is_gone() {
    for (gone, wrapped) in [(false, false), (true, true)] {
        let setup = Setup::new();
        let old = setup.link_to("old-openbrowser");
        fs::create_dir(setup.path("receipts")).unwrap();
        let mut receipt = json!({"source": old, "targets": [
            {"target": setup.link(), "status": "linked", "link": old},
        ]});
        if wrapped {
            receipt = json!({"schema_version": 1, "data": receipt});
        }
        let file = setup.path("receipts/skills-install-1.json");
        fs::write(file, receipt.to_string()).unwrap();
        if gone {
            fs::remove_dir(&old).unwrap();
        }
        let made = setup.installer().ensure_installed().unwrap();
        assert_eq!(made["targets"][0]["status"], "linked");
        let source = setup.path("plugin/skills");
        assert_eq!(setup.link().real_path().unwrap(), source);
    }
}

#[test]
fn a_folder_at_the_place_of_the_link_stays() {
    let setup = Setup::new();
    fs::create_dir_all(setup.link().join("mine")).unwrap();
    let result = setup.installer().install().unwrap()["targets"][0].clone();
    assert_eq!(
        (&result["status"], &result["reason"]),
        (&json!("conflict"), &json!(FOREIGN_FILE))
    );
    assert!(setup.link().join("mine").is_dir());
}

#[test]
fn changed_or_added_files_do_not_pass_a_pinned_digest() {
    let mut setup = Setup::new();
    let digest = setup.installer().inventory()["sha256"].clone();
    setup.pin = digest.as_str().map(str::to_string);
    let installed = setup.installer().install().unwrap();
    assert_eq!(
        (&installed["pinned"], &installed["digest_matches"]),
        (&json!(true), &json!(true))
    );
    assert_eq!(installed["expected_sha256"], digest);

    let helper = setup.path("plugin/skills/setup/run.sh");
    fs::write(&helper, "echo added\n").unwrap();
    let found = setup.installer().inventory();
    assert_eq!(
        (&found["valid"], &found["digest_matches"]),
        (&json!(false), &json!(false))
    );
    assert_eq!(found["skills"][0]["valid"], true);
    assert!(setup.installer().install().unwrap_err().contains("pinned"));
    fs::remove_file(&helper).unwrap();
    setup.skill("setup", "name: setup\ndescription: Another text\n");
    assert!(setup.installer().install().is_err());
}

#[test]
fn a_skill_without_a_name_or_a_description_is_not_installed() {
    for header in [
        "name: setup\n",
        "description: Test\n",
        "name: setup\ndescription:\n",
    ] {
        let setup = Setup::new();
        setup.skill("setup", header);
        assert_eq!(setup.installer().inventory()["valid"], false, "{header}");
        assert!(setup.installer().install().is_err());
        assert!(!setup.link().exists());
    }
}

#[test]
fn the_pin_comes_from_the_environment() {
    let setting = |name: &'static str| move |asked: &str| (asked == name).then(|| " ABC1\n".into());
    for name in PIN_SETTINGS {
        assert_eq!(pinned_digest(setting(name)).as_deref(), Some("abc1"));
    }
    assert_eq!(pinned_digest(|_| None), None);
}
