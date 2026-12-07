"""Lean install metadata and lazy-import regression tests."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).parents[1]
AGENT_LLM_DEPENDENCIES = {
    "boto3",
    "google-genai",
    "langchain-core",
    "langchain-openai",
    "langgraph",
    "litellm",
    "modal",
    "openai",
}
LEAN_BASE_DEPENDENCIES = {
    "aiofiles",
    "bubus",
    "cdp-use",
    "click",
    "ddgs",
    "filelock",
    "httpx",
    "jsonschema",
    "markdownify",
    "numpy",
    "pandas",
    "pillow",
    "playwright",
    "psutil",
    "pydantic",
    "pydantic-settings",
    "pyotp",
    "python-dotenv",
    "rich",
    "selectolax",
    "websockets",
}
BLOCKED_AGENT_MODULES = (
    "boto3",
    "google",
    "langchain_core",
    "langchain_openai",
    "langgraph",
    "litellm",
    "modal",
    "openai",
    "posthog",
)


def _requirements(requirements: list[str]) -> set[str]:
    return {Requirement(requirement).name for requirement in requirements}


def _project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _run_python(source: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    env.pop("OPENBROWSER_SETUP_LOGGING", None)
    return subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _blocked_import_prelude() -> str:
    return textwrap.dedent(
        f"""
        import importlib.abc
        import sys

        BLOCKED = {BLOCKED_AGENT_MODULES!r}

        class BlockAgentStack(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.', 1)[0] in BLOCKED:
                    raise ModuleNotFoundError(f"No module named {{fullname!r}}", name=fullname)
                return None

        sys.meta_path.insert(0, BlockAgentStack())
        """
    )


def test_agent_and_llm_dependencies_are_optional() -> None:
    project = _project()
    base = _requirements(project["dependencies"])
    extras = {name: _requirements(values) for name, values in project["optional-dependencies"].items()}

    assert base == LEAN_BASE_DEPENDENCIES
    assert AGENT_LLM_DEPENDENCIES.isdisjoint(base)
    assert extras["agent"] == AGENT_LLM_DEPENDENCIES
    assert "posthog" not in base
    assert "posthog" in extras["telemetry"]


def test_mcp_extra_and_all_extra_keep_the_sdk_transport() -> None:
    project = _project()
    extras = {name: _requirements(values) for name, values in project["optional-dependencies"].items()}

    assert extras["mcp"] == {"mcp"}
    assert extras["all"] >= AGENT_LLM_DEPENDENCIES
    assert {"mcp", "posthog"} <= extras["all"]


def test_mcp_server_and_cli_import_without_the_agent_stack() -> None:
    source = _blocked_import_prelude() + textwrap.dedent(
        """
            import sys

            import openbrowser.cli
            import openbrowser.mcp.server

            loaded = sorted(
                name
                for name in BLOCKED
                if any(module == name or module.startswith(name + '.') for module in sys.modules)
            )
            print('loaded', loaded)
            """
    )
    result = _run_python(source)
    assert result.returncode == 0, result.stderr
    assert "loaded []" in result.stdout, result.stdout


def test_code_agent_without_agent_extra_names_the_install_command() -> None:
    source = _blocked_import_prelude() + textwrap.dedent(
        """
            try:
                from openbrowser import CodeAgent
            except ImportError as error:
                print(type(error).__name__)
                print(error)
            else:
                raise SystemExit('CodeAgent imported without the agent extra')
            """
    )
    result = _run_python(source)
    assert result.returncode == 0, result.stderr
    assert "ImportError" in result.stdout
    assert "openbrowser-ai[agent]" in result.stdout


def test_llm_class_without_agent_extra_names_the_install_command() -> None:
    source = _blocked_import_prelude() + textwrap.dedent(
        """
            try:
                from openbrowser import ChatOpenAI
            except ImportError as error:
                print(type(error).__name__)
                print(error)
            else:
                raise SystemExit('ChatOpenAI imported without the agent extra')
            """
    )
    result = _run_python(source)
    assert result.returncode == 0, result.stderr
    assert "ImportError" in result.stdout
    assert "openbrowser-ai[agent]" in result.stdout


def test_full_environment_still_exposes_the_agent_surface() -> None:
    from openbrowser import Agent, ChatOpenAI, CodeAgent
    from openbrowser.agent import Agent as PackageAgent
    from openbrowser.agent import CodeAgent as PackageCodeAgent

    assert PackageAgent is Agent
    assert PackageCodeAgent is CodeAgent
    assert ChatOpenAI.__name__ == "ChatOpenAI"
