use super::*;
use openbrowser_broker_core::capabilities::MAX_RUN_PROMPT_BYTES;
use tempfile::TempDir;

const PROMPT: &str = "hello; touch nope && $(printf bad)";

struct Home(TempDir);

impl Home {
    /// A home folder in which every agent is installed.
    fn new() -> Self {
        let home = Self(TempDir::new().unwrap());
        for name in ["codex", "claude", "opencode", "cursor-agent"] {
            home.program(&format!(".local/bin/{name}"));
        }
        home
    }

    fn write(&self, name: &str, text: &str) {
        let path = self.0.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn program(&self, name: &str) -> String {
        let name = format!("{name}{}", std::env::consts::EXE_SUFFIX);
        self.write(&name, "#!/bin/sh\nexit 0\n");
        let path = self.0.path().join(name);
        platform::make_executable(&path);
        path.to_string_lossy().into_owned()
    }

    fn registry(&self) -> HarnessRegistry {
        HarnessRegistry::new(None, self.0.path().to_path_buf(), true)
    }
}

fn argv(registry: &HarnessRegistry, choice: [&str; 4]) -> Vec<String> {
    argv_continuing(registry, choice, None)
}

fn argv_continuing(
    registry: &HarnessRegistry,
    choice: [&str; 4],
    continue_session: Option<&str>,
) -> Vec<String> {
    argv_with(registry, choice, continue_session, false)
}

fn argv_with(
    registry: &HarnessRegistry,
    choice: [&str; 4],
    continue_session: Option<&str>,
    several_agents: bool,
) -> Vec<String> {
    let [agent, model, effort, permission] = choice;
    let built = registry.build_run_argv_with_profile(
        agent,
        None,
        model,
        effort,
        permission,
        PROMPT,
        continue_session,
        several_agents,
    );
    let built = built.unwrap_or_else(|error| panic!("{choice:?}: {error}"));
    assert!(!built.display_argv.concat().contains(PROMPT));
    built.argv
}

fn options_of(argv: &[String]) -> String {
    let end = argv.iter().position(|part| part == "--" || part == "-");
    argv[1..end.unwrap_or(argv.len())].join(" ")
}

/// The arguments between the program and the prompt.
fn options(registry: &HarnessRegistry, choice: [&str; 4]) -> String {
    options_of(&argv(registry, choice))
}

#[test]
fn agents_and_models_are_found_without_showing_keys() {
    let home = Home::new();
    home.write(
        ".codex/config.toml",
        "model = \"gpt-6.1-sol\"\napi_key = \"codex-should-not-leak\"\n",
    );
    let claude = json!({"model": "opus", "env": {"ANTHROPIC_API_KEY": "claude-should-not-leak"}});
    home.write(".claude/settings.json", &claude.to_string());
    home.write(
        ".config/opencode/opencode.jsonc",
        r#"{
            // The provider of the team.
            "model": "openrouter/anthropic/claude-sonnet-4",
            "provider": {
                "openrouter": {
                    "apiKey": "opencode-should-not-leak",
                    "models": {"meta/llama": {}, "openrouter/own": {}},
                },
                "litellm": {"model": "team/large"},
            },
        }"#,
    );
    home.write(".cursor/cli-config.json", r#"{"model": "gpt-5.3-codex"}"#);
    let (agents, providers) = home.registry().capabilities_parts();
    let ids: Vec<&str> = agents.iter().map(|agent| agent.id.as_str()).collect();
    let wanted = [
        "codex",
        "claude-code",
        "opencode",
        "cursor",
        "openbrowser-code",
        "local-terminal",
    ];
    assert_eq!(ids, wanted);
    for (index, wanted) in [
        vec!["gpt-6.1-sol", "gpt-5.6-sol"],
        vec!["opus", "sonnet"],
        vec![
            "default",
            "openrouter/anthropic/claude-sonnet-4",
            "openrouter/meta/llama",
            "openrouter/own",
            "litellm/team/large",
        ],
        vec!["auto", "gpt-5.3-codex", "claude-opus-4-8"],
    ]
    .iter()
    .enumerate()
    {
        for id in wanted {
            let models = &agents[index].models;
            assert!(
                models.iter().any(|model| model.id == *id),
                "{id} in {models:?}"
            );
        }
        let verified = agents[index].id == "codex";
        assert_eq!(agents[index].experimental, !verified);
        let auth = &serde_json::to_value(&providers[&agents[index].id]).unwrap()["auth"];
        assert_eq!(auth["native"]["supported"], true, "{auth}");
        assert_eq!(auth["oauth"]["supported"], false, "{auth}");
        assert_eq!(auth["api_key"]["supported"], false, "{auth}");
    }
    let shown = json!([agents, providers]).to_string();
    assert!(!shown.contains("should-not-leak"));
}

#[test]
fn a_choice_that_an_agent_does_not_offer_is_refused() {
    let home = Home::new();
    let registry = home.registry();
    for (choice, reason) in [
        (["codex", "opus", "high", "supervised"], "model"),
        (
            ["codex", "gpt-5.6-luna", "persistent", "supervised"],
            "effort",
        ),
        (
            ["opencode", "default", "default", "auto-accept-edits"],
            "permission mode",
        ),
        (
            ["local-terminal", "none", "fixed", "supervised"],
            "agent runs",
        ),
    ] {
        let [agent, model, effort, permission] = choice;
        let built = registry.build_run_argv_with_profile(
            agent, None, model, effort, permission, PROMPT, None, false,
        );
        let error = built.err().unwrap();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn each_agent_gets_its_own_options_and_the_prompt_as_one_argument() {
    let home = Home::new();
    let registry = home.registry();
    let claude = "-p --output-format stream-json --verbose --include-partial-messages --model opus --effort xhigh";
    let codex = "exec --json --color never --skip-git-repo-check";
    let cursor = "-p --output-format stream-json --stream-partial-output --model";
    for (choice, wanted) in [
        (
            ["codex", "gpt-5.6-luna", "max", "full-access"],
            format!("{codex} --no-subagents -m gpt-5.6-luna -c model_reasoning_effort=max --dangerously-bypass-approvals-and-sandbox"),
        ),
        (
            ["codex", "gpt-5.6-luna", "max", "supervised"],
            format!("{codex} --no-subagents -m gpt-5.6-luna -c model_reasoning_effort=max -s read-only"),
        ),
        (
            ["claude-code", "opus", "xhigh", "auto-accept-edits"],
            format!("{claude} --permission-mode acceptEdits --permission-prompts none"),
        ),
        (
            ["claude-code", "opus", "xhigh", "supervised"],
            format!("{claude} --permission-mode manual --permission-prompts none"),
        ),
        (["opencode", "default", "default", "full-access"], "run --format json --auto".into()),
        (["opencode", "default", "high", "supervised"], "run --format json --variant high".into()),
        (
            ["cursor", "claude-opus-4-8", "high", "auto"],
            format!("{cursor} claude-opus-4-8-thinking-high --auto-review"),
        ),
        (
            ["cursor", "gpt-5.3-codex", "low", "supervised"],
            format!("{cursor} gpt-5.3-codex-low --sandbox enabled"),
        ),
        (
            ["cursor", "auto", "provider-default", "full-access"],
            format!("{cursor} auto --yolo"),
        ),
    ] {
        assert_eq!(options(&registry, choice), wanted, "{choice:?}");
        if !cfg!(windows) {
            let last = argv(&registry, choice).pop().unwrap();
            assert!(last.starts_with(PROMPT), "{choice:?}");
        }
    }
}

#[test]
fn the_second_message_continues_the_session() {
    let home = Home::new();
    let registry = home.registry();
    for (choice, wanted) in [
        (
            ["codex", "gpt-5.6-luna", "max", "supervised"],
            "exec --json --color never -s read-only resume session-1 --skip-git-repo-check -m gpt-5.6-luna -c model_reasoning_effort=max",
        ),
        (
            ["codex", "gpt-5.6-luna", "max", "auto"],
            "exec --json --color never --approve-for-me resume session-1 --skip-git-repo-check -m gpt-5.6-luna -c model_reasoning_effort=max",
        ),
        (
            ["codex", "gpt-5.6-luna", "max", "full-access"],
            "exec --json --color never --dangerously-bypass-approvals-and-sandbox resume session-1 --skip-git-repo-check -m gpt-5.6-luna -c model_reasoning_effort=max",
        ),
        (
            ["claude-code", "opus", "xhigh", "auto-accept-edits"],
            "-p --output-format stream-json --verbose --include-partial-messages --resume session-1 --model opus --effort xhigh --permission-mode acceptEdits --permission-prompts none",
        ),
        (
            ["opencode", "default", "default", "full-access"],
            "run --format json --session session-1 --auto",
        ),
        (
            ["cursor", "claude-opus-4-8", "high", "auto"],
            "-p --output-format stream-json --stream-partial-output --resume session-1 --model claude-opus-4-8-thinking-high --auto-review",
        ),
    ] {
        let argv = argv_continuing(&registry, choice, Some("session-1"));
        assert_eq!(options_of(&argv), wanted, "{choice:?}");
        assert!(!argv.iter().any(|part| part == "--ephemeral"), "{choice:?}");
        assert!(
            !argv
                .iter()
                .any(|part| part == "--no-session-persistence"),
            "{choice:?}"
        );
        if !cfg!(windows) {
            let last = argv.last().unwrap();
            assert!(last.starts_with(PROMPT), "{choice:?}");
        }
    }
    // A fresh thread message keeps its session too: the next message needs it.
    for choice in [
        ["codex", "gpt-5.6-luna", "max", "supervised"],
        ["claude-code", "opus", "xhigh", "supervised"],
    ] {
        let argv = argv_continuing(&registry, choice, None);
        assert!(!argv.iter().any(|part| part == "--ephemeral"), "{choice:?}");
        assert!(
            !argv.iter().any(|part| part == "--no-session-persistence"),
            "{choice:?}"
        );
    }
}

#[test]
fn codex_gets_subagents_when_the_switch_is_on_and_no_subagents_when_it_is_off_in_every_permission_mode(
) {
    let home = Home::new();
    let registry = home.registry();
    for (permission, permission_option) in [
        ("supervised", "-s read-only"),
        ("auto-accept-edits", "-s workspace-write"),
        ("auto", "--approve-for-me"),
        ("full-access", "--dangerously-bypass-approvals-and-sandbox"),
    ] {
        let choice = ["codex", "gpt-5.6-luna", "max", permission];
        for (several_agents, wanted, unwanted) in [
            (true, "--subagents", "--no-subagents"),
            (false, "--no-subagents", "--subagents"),
        ] {
            let args = argv_with(&registry, choice, None, several_agents);
            assert!(
                args.iter().any(|part| part == wanted),
                "{permission} several={several_agents}: {args:?}"
            );
            assert!(
                !args.iter().any(|part| part == unwanted),
                "{permission} several={several_agents}: {args:?}"
            );
            assert!(
                options_of(&args).contains(permission_option),
                "{permission}: {}",
                options_of(&args)
            );
        }
    }
    for choice in [
        ["claude-code", "opus", "xhigh", "supervised"],
        ["claude-code", "opus", "xhigh", "auto"],
    ] {
        assert_eq!(
            options_of(&argv_with(&registry, choice, None, true)),
            options_of(&argv_with(&registry, choice, None, false)),
            "Claude Code has no switch of its own: {choice:?}"
        );
    }
}

#[test]
fn a_resumed_codex_session_never_passes_the_subagent_switch_that_resume_rejects() {
    let home = Home::new();
    let registry = home.registry();
    for permission in ["supervised", "auto-accept-edits", "auto", "full-access"] {
        for several_agents in [true, false] {
            let args = argv_with(
                &registry,
                ["codex", "gpt-5.6-luna", "max", permission],
                Some("session-1"),
                several_agents,
            );
            for flag in ["--subagents", "--no-subagents"] {
                assert!(
                    !args.iter().any(|part| part == flag),
                    "{permission} several={several_agents}: {args:?}"
                );
            }
        }
    }
}

#[test]
fn a_resumed_codex_session_keeps_the_color_option_before_resume() {
    let home = Home::new();
    let registry = home.registry();
    for permission in ["supervised", "auto-accept-edits", "auto", "full-access"] {
        for effort in ["max", "low"] {
            let args = argv_continuing(
                &registry,
                ["codex", "gpt-5.6-luna", effort, permission],
                Some("session-1"),
            );
            let resume = args
                .iter()
                .position(|part| part == "resume")
                .expect("the resume subcommand is present");
            let color = args
                .iter()
                .position(|part| part == "--color")
                .expect("the color option is present");
            assert!(color + 1 < resume, "{args:?}");
            assert_eq!(args[color + 1], "never", "{args:?}");
            assert!(
                !args[resume + 1..].iter().any(|part| part == "--color"),
                "codex exec resume rejects --color: {args:?}"
            );
        }
    }
}

#[test]
fn cursor_gets_the_effort_once_in_the_model_name() {
    for (model, effort, wanted) in [
        ("gpt-5.3-codex", "high", "gpt-5.3-codex-high"),
        ("gpt-5.3-codex-high", "high", "gpt-5.3-codex-high"),
        ("claude-opus-4-8", "low", "claude-opus-4-8-thinking-low"),
        ("claude-opus-4-8", "default", "claude-opus-4-8"),
        ("auto", "high", "auto"),
    ] {
        assert_eq!(cursor_model(model, effort), wanted);
    }
}

#[test]
fn a_profile_brings_its_provider_key_and_models() {
    let home = Home::new();
    let catalog = json!({"models": [
        {"slug": "team/large", "display_name": "Large", "supported_reasoning_levels": [{"effort": "high"}, {"effort": "max"}]},
        {"slug": "team/small", "display_name": "Small", "supported_reasoning_levels": [{"effort": "medium"}]},
    ]});
    home.write(".codex/catalog.json", &catalog.to_string());
    let catalog = home.0.path().join(".codex/catalog.json");
    home.write(
        ".codex/config.toml",
        "model = \"gpt-6.1-sol\"\n[model_providers.litellm]\nenv_key = \"LITELLM_API_KEY\"\n",
    );
    let profile = format!(
        "model = \"team/large\"\nmodel_provider = \"litellm\"\nmodel_reasoning_effort = \"max\"\nmodel_catalog_json = {}\n",
        json!(catalog)
    );
    home.write(".codex/team.config.toml", &profile);
    let mut registry = home.registry();
    registry.set_env_keys(["LITELLM_API_KEY".to_string()].into());
    let (agents, _) = registry.capabilities_parts();
    let team = agents[0]
        .profiles
        .iter()
        .find(|profile| profile.id == "team")
        .unwrap();
    assert_eq!(team.model_provider.as_deref(), Some("litellm"));
    assert_eq!(
        (team.env_key.as_deref(), team.env_key_detected),
        (Some("LITELLM_API_KEY"), true)
    );
    assert_eq!(
        (
            team.default_model.as_deref(),
            team.default_effort.as_deref()
        ),
        (Some("team/large"), Some("max"))
    );
    let models: Vec<&str> = team.models.iter().map(|model| model.id.as_str()).collect();
    assert_eq!(models, ["team/large", "team/small"]);
    let built = registry
        .build_run_argv_with_profile(
            "codex",
            Some("team"),
            "team/large",
            "max",
            "supervised",
            "say ok",
            None,
            false,
        )
        .unwrap();
    assert_eq!(built.argv[1..4], ["exec", "-p", "team"]);
    assert!(built
        .argv
        .join(" ")
        .contains("-m team/large -c model_reasoning_effort=max"));
}

#[test]
fn the_own_folder_of_the_user_is_searched_first() {
    let home = Home(TempDir::new().unwrap());
    let command = "openbrowser-agent-probe";
    let mut registry = home.registry();
    // Compared as paths, since Windows accepts both separators.
    let found = |registry: &HarnessRegistry| {
        let program = registry.find_executable("codex", command);
        program.map(PathBuf::from)
    };
    assert_eq!(found(&registry), None);
    let shell = home.program(&format!("shell-bin/{command}"));
    let folder = home.0.path().join("shell-bin");
    registry.set_shell_path(Some(folder.to_string_lossy().into_owned()));
    assert_eq!(found(&registry), Some(PathBuf::from(shell)));
    let own = home.program(&format!(".local/bin/{command}"));
    assert_eq!(found(&registry), Some(PathBuf::from(&own)));

    assert_eq!(chosen_program(&own), Some(own.clone()));
    assert_eq!(chosen_program(&format!(" {own} ")), Some(own));
    for wrong in ["", "  ", "./codex", "codex", "/nowhere/codex"] {
        assert_eq!(chosen_program(wrong), None, "{wrong}");
    }
}

#[test]
fn a_prompt_has_a_size_limit_and_must_have_text() {
    let home = Home::new();
    let registry = home.registry();
    let build = |prompt: &str| {
        registry.build_run_argv_with_profile(
            "codex",
            None,
            "gpt-5.6-luna",
            "high",
            "supervised",
            prompt,
            None,
            false,
        )
    };
    let largest = "a".repeat(MAX_RUN_PROMPT_BYTES);
    let built = build(&largest).unwrap();
    let sent = built.stdin.as_ref().or(built.argv.last()).unwrap();
    assert!(sent.starts_with(&largest));
    for (prompt, reason) in [
        (format!("{largest}b"), "exceeds"),
        ("   ".into(), "required"),
        ("bad\0prompt".into(), "NUL"),
    ] {
        let error = build(&prompt).err().unwrap();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn opencode_reads_the_providers_table_of_version_two() {
    let home = Home::new();
    home.write(
        ".config/opencode/opencode.json",
        r#"{"providers": {"acme": {"models": {"big": {}}}}, "model": "acme/big"}"#,
    );
    let registry = home.registry();
    let models = registry.configured_models("opencode");
    assert!(models.iter().any(|m| m == "acme/big"), "{models:?}");
    let profiles = registry.discover_profiles("opencode", &registry.local_catalog("opencode"));
    assert!(
        profiles.iter().any(|p| p.id == "acme"),
        "{:?}",
        profiles.iter().map(|p| p.id.clone()).collect::<Vec<_>>()
    );
}

#[test]
fn a_broker_without_local_discovery_still_finds_an_agent_in_its_own_home() {
    let home = Home::new();
    let registry = HarnessRegistry::new(None, home.0.path().to_path_buf(), false);
    let (harnesses, binaries) = registry.discover();
    assert!(
        harnesses.iter().any(|item| item.id == "codex"),
        "an agent installed in the broker's own home is found"
    );
    let codex = home
        .0
        .path()
        .join(".local/bin")
        .join(format!("codex{}", std::env::consts::EXE_SUFFIX));
    assert_eq!(
        binaries.get("codex").map(String::as_str),
        Some(codex.to_string_lossy().as_ref())
    );
}

#[test]
fn a_broker_without_local_discovery_looks_only_in_its_own_home() {
    let home = Home::new();
    let shell = TempDir::new().unwrap();
    let program = shell.path().join(if cfg!(windows) {
        "only-outside.exe"
    } else {
        "only-outside"
    });
    fs::write(&program, "exit 0").unwrap();
    platform::make_executable(&program);
    let mut registry = HarnessRegistry::new(None, home.0.path().to_path_buf(), false);
    registry.set_shell_path(Some(shell.path().to_string_lossy().into_owned()));
    assert_eq!(
        registry.find_executable("codex", "only-outside"),
        None,
        "a broker told not to discover the computer's agents must ignore the shell path"
    );
}
