"""`openbrowser-ai -p --help` must not start prompt mode."""

from __future__ import annotations

from click.testing import CliRunner

from openbrowser.cli import main
from openbrowser.cli_arguments import wants_prompt_reference


def test_prompt_help_flags_are_classified():
    assert wants_prompt_reference("--help") is True
    assert wants_prompt_reference("-h") is True
    assert wants_prompt_reference("search for news") is False
    assert wants_prompt_reference(None) is False


def test_prompt_long_help_does_not_load_agent_dependencies(monkeypatch):
    import openbrowser.cli as cli

    called: list[bool] = []
    monkeypatch.setattr(cli, "_load_agent_dependencies", lambda: called.append(True))

    result = CliRunner().invoke(main, ["-p", "--help"])

    assert result.exit_code == 0
    assert 'Usage: openbrowser-ai -p "PROMPT" [OPTIONS]' in result.output
    assert "Prompt mode needs the agent extra" in result.output
    assert called == []


def test_prompt_short_help_does_not_load_agent_dependencies(monkeypatch):
    import openbrowser.cli as cli

    called: list[bool] = []
    monkeypatch.setattr(cli, "_load_agent_dependencies", lambda: called.append(True))

    result = CliRunner().invoke(main, ["-p", "-h"])

    assert result.exit_code == 0
    assert 'Usage: openbrowser-ai -p "PROMPT" [OPTIONS]' in result.output
    assert called == []


def test_real_prompt_still_requires_agent_dependencies(monkeypatch):
    import openbrowser.cli as cli

    def missing() -> None:
        raise ImportError("agent stack missing")

    monkeypatch.setattr(cli, "_load_agent_dependencies", missing)
    result = CliRunner().invoke(main, ["-p", "search for news"])

    assert result.exit_code == 1
    assert "agent stack missing" in result.output
