#!/usr/bin/env python3
"""Build a temporary lean venv and verify the browser/MCP boundary.

Run from the repository root:

    uv run --no-project python tests/lean_install_check.py

The check installs the local package without extras, confirms the agent and LLM
packages are absent, imports the lean CLI and MCP server, runs the CLI help
path, starts the lean MCP stdio transport, and completes initialize and
tools/list. It prints the exact base dependency names, installed package count,
and virtual-environment size.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
AGENT_EXTRA_DEPENDENCIES = {
    "boto3",
    "google-genai",
    "langchain-core",
    "langchain-openai",
    "langgraph",
    "litellm",
    "modal",
    "openai",
}
LEAN_EXCLUDED_PACKAGES = AGENT_EXTRA_DEPENDENCIES | {"posthog"}
EXPECTED_MCP_EXTRA = {"mcp"}
REQUIRED_CORE_PACKAGES = {
    "bubus",
    "cdp-use",
    "click",
    "ddgs",
    "playwright",
    "pydantic",
    "python-dotenv",
    "selectolax",
    "websockets",
}
TOOL_NAMES = ["execute_code", "get_status", "reset_browser", "web_search"]
MCP_INPUT = (
    "\n".join(
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "lean-install-check", "version": "1"},
                    },
                }
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        ]
    )
    + "\n"
)


class CheckFailure(RuntimeError):
    """A lean-install check failed."""


def _run(command: list[str], *, check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    result = subprocess.run(command, text=True, capture_output=True, check=False, **kwargs)
    if check and result.returncode != 0:
        raise CheckFailure(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def _requirement_name(requirement: str) -> str:
    match = re.match(r"^[A-Za-z0-9_.-]+", requirement.strip())
    if match is None:
        raise CheckFailure(f"cannot parse dependency: {requirement!r}")
    return match.group(0).lower().replace("_", "-")


def _dependency_names(requirements: list[str]) -> list[str]:
    return sorted({_requirement_name(requirement) for requirement in requirements})


def _installed_packages(uv: str, python: Path) -> set[str]:
    result = _run([uv, "pip", "list", "--python", str(python), "--format", "freeze"])
    return {line.split("==", 1)[0].lower().replace("_", "-") for line in result.stdout.splitlines() if line.strip()}


def _venv_size_mib(root: Path) -> float:
    total = 0
    for directory, _subdirs, files in os.walk(root):
        for name in files:
            path = Path(directory) / name
            with contextlib.suppress(OSError):
                total += path.lstat().st_size
    return total / (1024 * 1024)


def _parse_mcp_responses(stdout: str) -> dict[int, dict]:
    responses: dict[int, dict] = {}
    for line in stdout.splitlines():
        if not line.strip():
            continue
        message = json.loads(line)
        if "result" in message and isinstance(message.get("id"), int):
            responses[message["id"]] = message["result"]
    return responses


def check(repo: Path, *, python_version: str, keep: bool) -> None:
    uv = shutil.which("uv")
    if uv is None:
        raise CheckFailure("uv is required on PATH")

    project = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    base_dependencies = _dependency_names(project["dependencies"])
    agent_dependencies = _dependency_names(project["optional-dependencies"]["agent"])
    mcp_dependencies = _dependency_names(project["optional-dependencies"]["mcp"])
    if set(agent_dependencies) != AGENT_EXTRA_DEPENDENCIES:
        raise CheckFailure(
            "agent extra differs from the expected set: "
            f"expected={sorted(AGENT_EXTRA_DEPENDENCIES)} actual={agent_dependencies}"
        )
    if set(mcp_dependencies) != EXPECTED_MCP_EXTRA:
        raise CheckFailure(
            f"mcp extra differs from the expected set: expected={sorted(EXPECTED_MCP_EXTRA)} actual={mcp_dependencies}"
        )
    base_excluded = set(base_dependencies) & LEAN_EXCLUDED_PACKAGES
    if base_excluded:
        raise CheckFailure(f"base dependencies contain excluded packages: {sorted(base_excluded)}")

    temporary = None if keep else tempfile.TemporaryDirectory(prefix="openbrowser-lean-check-")
    venv = Path(tempfile.mkdtemp(prefix="openbrowser-lean-check-")) if keep else Path(temporary.name)
    try:
        _run([uv, "venv", "--python", python_version, str(venv)])
        bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        _run([uv, "pip", "install", "--python", str(python), str(repo)])

        installed = _installed_packages(uv, python)
        offenders = sorted(installed & LEAN_EXCLUDED_PACKAGES)
        if offenders:
            raise CheckFailure(f"lean install pulled agent packages: {offenders}")
        missing = sorted(REQUIRED_CORE_PACKAGES - installed)
        if missing:
            raise CheckFailure(f"lean install is missing core packages: {missing}")

        _run(
            [
                str(python),
                "-c",
                'import openbrowser.cli; import openbrowser.mcp.server; print("lean imports ok")',
            ]
        )
        _run([str(python), "-m", "openbrowser.cli_entry", "--help"])

        env = {
            **os.environ,
            "OPENBROWSER_ANONYMIZED_TELEMETRY": "false",
            "ANONYMIZED_TELEMETRY": "false",
            "OPENBROWSER_SETUP_LOGGING": "false",
        }
        session = _run([str(python), "-m", "openbrowser.mcp"], input=MCP_INPUT, env=env, timeout=60)
        responses = _parse_mcp_responses(session.stdout)
        if responses.get(1, {}).get("protocolVersion") != "2024-11-05":
            raise CheckFailure(f"initialize response is invalid: {responses.get(1)!r}\nstderr:\n{session.stderr}")
        tools = responses.get(2, {}).get("tools")
        names = [tool.get("name") for tool in tools] if isinstance(tools, list) else []
        if names != TOOL_NAMES:
            raise CheckFailure(f"tools/list response is invalid: {names!r}\nstderr:\n{session.stderr}")

        missing_agent = _run(
            [str(python), "-c", "from openbrowser import CodeAgent"],
            check=False,
            env=env,
        )
        if missing_agent.returncode == 0 or "openbrowser-ai[agent]" not in missing_agent.stderr:
            raise CheckFailure(
                "CodeAgent did not produce the expected agent-extra error\n"
                f"stdout:\n{missing_agent.stdout}\nstderr:\n{missing_agent.stderr}"
            )

        print("lean install check: PASS")
        print(f"python: {python_version}")
        print(f"venv: {venv}")
        print(f"base dependencies ({len(base_dependencies)}): {', '.join(base_dependencies)}")
        print(f"agent extra ({len(agent_dependencies)}): {', '.join(agent_dependencies)}")
        print(f"mcp extra ({len(mcp_dependencies)}): {', '.join(mcp_dependencies)}")
        print(f"installed packages: {len(installed)}")
        print(f"agent packages absent: {', '.join(sorted(LEAN_EXCLUDED_PACKAGES))}")
        print(f"venv size: {_venv_size_mib(venv):.1f} MiB")
        print("imports: openbrowser.mcp.server, openbrowser.cli")
        print("mcp: initialize and tools/list passed")
        print("CodeAgent without agent extra: actionable error passed")
    finally:
        if temporary is not None:
            temporary.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--python", default="3.12")
    parser.add_argument("--keep", action="store_true", help="Keep the temporary virtual environment.")
    args = parser.parse_args()
    try:
        check(args.repo.resolve(), python_version=args.python, keep=args.keep)
    except (CheckFailure, OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        print(f"lean install check: FAIL\n{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
