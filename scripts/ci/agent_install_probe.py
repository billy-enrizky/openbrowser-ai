#!/usr/bin/env python3
"""Probe the makers' agent installers on a clean home folder.

For each agent on this system: creates an empty home folder, runs the maker's
installer with a search path that holds only the system folders, finds the
installed program, runs its version command, its status command, and its
sign-in command for 10 seconds without a terminal. It writes one JSON line per
agent and exits 1 when an agent does not answer its version command.

No real user folder is read or written: HOME and USERPROFILE point into a
temporary folder, and environment variables that look like keys are removed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

AGENTS: list[dict[str, Any]] = [
    {
        "id": "codex",
        "name": "Codex",
        "exe": "codex",
        "posix_install": "curl -fsSL https://chatgpt.com/codex/install.sh | sh",
        "windows_install": "irm https://chatgpt.com/codex/install.ps1 | iex",
        "install_url": "https://chatgpt.com/codex/install.sh",
        "version_args": ["--version"],
        "status_args": ["login", "status"],
        "sign_in_args": ["login"],
    },
    {
        "id": "claude-code",
        "name": "Claude Code",
        "exe": "claude",
        "posix_install": "curl -fsSL https://claude.ai/install.sh | bash",
        "windows_install": "irm https://claude.ai/install.ps1 | iex",
        "install_url": "https://claude.ai/install.sh",
        "version_args": ["--version"],
        "status_args": ["auth", "status"],
        "sign_in_args": ["auth", "login"],
    },
    {
        "id": "cursor",
        "name": "Cursor",
        "exe": "cursor-agent",
        "posix_install": "curl -fsSL https://cursor.com/install | bash",
        "windows_install": "irm 'https://cursor.com/install?win32=true' | iex",
        "install_url": "https://cursor.com/install",
        "version_args": ["--version"],
        "status_args": ["status"],
        "sign_in_args": ["login"],
    },
    {
        "id": "opencode",
        "name": "OpenCode",
        "exe": "opencode",
        "posix_install": "curl -fsSL https://opencode.ai/v2/install | bash",
        "windows_zip": "https://opencode.ai/update/api/latest/cli/opencode/opencode-windows-x64.zip",
        "install_url": "https://opencode.ai/v2/install",
        "version_args": ["--version"],
        "status_args": ["auth", "list"],
        "sign_in_args": ["auth", "login"],
    },
]

URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
SECRET_ENV_RE = re.compile(r"(?i)(api[_-]?key|token|secret|password|credential|bearer)")


def system_path() -> str:
    if sys.platform == "darwin":
        return "/usr/bin:/bin:/usr/sbin:/sbin"
    if os.name == "nt":
        root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        return ";".join(
            [
                os.path.join(root, "System32"),
                root,
                os.path.join(root, "System32", "WindowsPowerShell", "v1.0"),
            ]
        )
    return "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def clean_env(home: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV_RE.search(k)}
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["PATH"] = system_path()
    env["NO_COLOR"] = "1"
    env["CI"] = "true"
    env["TERM"] = "dumb"
    if os.name == "nt":
        env["LOCALAPPDATA"] = str(home / "AppData" / "Local")
        env["APPDATA"] = str(home / "AppData" / "Roaming")
        env["TEMP"] = str(home / "Temp")
        env["TMP"] = str(home / "Temp")
        env["PSModulePath"] = os.pathsep.join(
            [
                str(home / "Documents" / "WindowsPowerShell" / "Modules"),
                r"C:\Program Files\WindowsPowerShell\Modules",
                r"C:\Windows\System32\WindowsPowerShell\v1.0\Modules",
            ]
        )
        (home / "Temp").mkdir(parents=True, exist_ok=True)
        (home / "AppData" / "Local").mkdir(parents=True, exist_ok=True)
        (home / "AppData" / "Roaming").mkdir(parents=True, exist_ok=True)
    else:
        env["XDG_CONFIG_HOME"] = str(home / ".config")
        env["XDG_DATA_HOME"] = str(home / ".local" / "share")
        env["XDG_CACHE_HOME"] = str(home / ".cache")
        env["XDG_STATE_HOME"] = str(home / ".local" / "state")
        env["TMPDIR"] = str(home / "tmp")
        (home / "tmp").mkdir(parents=True, exist_ok=True)
    return env


def run_capture(cmd: list[str] | str, env: dict[str, str], timeout: float, shell: bool = False) -> dict[str, Any]:
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            shell=shell,
            text=True,
            errors="replace",
        )
        out = proc.stdout or ""
        return {
            "exit": proc.returncode,
            "timed_out": False,
            "seconds": round(time.monotonic() - start, 2),
            "output": out[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return {
            "exit": None,
            "timed_out": True,
            "seconds": round(time.monotonic() - start, 2),
            "output": out[-4000:],
        }
    except OSError as exc:
        return {"exit": None, "timed_out": False, "seconds": 0.0, "output": f"{type(exc).__name__}: {exc}"}


def kill_tree(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=20)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        with contextlib.suppress(OSError):
            proc.kill()


def run_without_terminal(argv: list[str], env: dict[str, str], seconds: float) -> dict[str, Any]:
    """Run a sign-in command with no terminal for a bounded time, then end its tree."""
    start = time.monotonic()
    try:
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=(os.name != "nt"),
        )
    except OSError as exc:
        return {"exit": None, "timed_out": False, "seconds": 0.0, "output": f"{type(exc).__name__}: {exc}"}
    try:
        out, _ = proc.communicate(timeout=seconds)
        return {
            "exit": proc.returncode,
            "timed_out": False,
            "seconds": round(time.monotonic() - start, 2),
            "output": out or "",
        }
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out = ""
        return {
            "exit": None,
            "timed_out": True,
            "seconds": round(time.monotonic() - start, 2),
            "output": out or "",
        }


def find_executable(home: Path, name: str) -> Path | None:
    names = {name}
    if os.name == "nt":
        names.update({f"{name}.exe", f"{name}.cmd", f"{name}.bat"})
    matches = [p for p in home.rglob("*") if p.is_file() and p.name in names]
    if not matches:
        return None
    matches.sort(key=lambda p: (len(p.parts), str(p)))
    if os.name != "nt":
        matches.sort(key=lambda p: (not os.access(p, os.X_OK), len(p.parts), str(p)))
    return matches[0]


def tail(text: str, limit: int = 400) -> str:
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def probe(agent: dict[str, Any], sign_in_seconds: float, keep_home: bool) -> dict[str, Any]:
    home = Path(tempfile.mkdtemp(prefix=f"openbrowser-agent-{agent['id']}-"))
    env = clean_env(home)
    facts: dict[str, Any] = {
        "agent": agent["id"],
        "name": agent["name"],
        "os": sys.platform,
        "machine": platform.machine(),
        "system_has_node": shutil.which("node", path=system_path()) is not None,
        "installed": False,
        "path": None,
        "version": None,
        "version_ok": False,
    }
    try:
        if agent.get("windows_zip") and os.name == "nt":
            facts["installer"] = f"zip {agent['windows_zip']}"
            zip_path = home / "opencode-windows-x64.zip"
            try:
                request = urllib.request.Request(
                    agent["windows_zip"], headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
                )
                with urllib.request.urlopen(request, timeout=600) as response, zip_path.open("wb") as out:
                    shutil.copyfileobj(response, out)
                target = home / "opencode"
                target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path) as archive:
                    archive.extractall(target)
                facts["install_ok"] = True
                facts["install_exit"] = 0
                facts["install_seconds"] = 0.0
            except (OSError, zipfile.BadZipFile) as exc:
                facts["install_ok"] = False
                facts["install_exit"] = None
                facts["install_seconds"] = 0.0
                facts["install_output"] = tail(f"{type(exc).__name__}: {exc}")
        else:
            if os.name == "nt":
                argv = [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "ByPass",
                    "-Command",
                    agent["windows_install"],
                ]
                facts["installer"] = f"powershell: {agent['windows_install']}"
                shell = False
            else:
                argv = ["bash", "-c", agent["posix_install"]]
                facts["installer"] = agent["posix_install"]
                shell = False
            result = run_capture(argv, env, timeout=900, shell=shell)
            facts["install_exit"] = result["exit"]
            facts["install_ok"] = result["exit"] == 0 and not result["timed_out"]
            facts["install_seconds"] = result["seconds"]
            facts["install_output"] = tail(result["output"])
            if not facts["install_ok"]:
                facts["install_timed_out"] = result["timed_out"]

        exe = find_executable(home, agent["exe"])
        if exe is not None:
            facts["installed"] = True
            facts["path"] = str(exe)
            facts["install_dir"] = str(exe.parent)
            env = {**env, "PATH": f"{exe.parent}{os.pathsep}{env['PATH']}"}
            version = run_capture([str(exe), *agent["version_args"]], env, timeout=120)
            version_text = (version["output"] or "").strip()
            facts["version_exit"] = version["exit"]
            facts["version"] = version_text.splitlines()[0] if version_text else ""
            facts["version_ok"] = version["exit"] == 0 and bool(facts["version"])
            status = run_capture([str(exe), *agent["status_args"]], env, timeout=60)
            facts["status_command"] = f"{agent['exe']} {' '.join(agent['status_args'])}"
            facts["status_exit"] = status["exit"]
            facts["status_timed_out"] = status["timed_out"]
            facts["status_output"] = tail(status["output"])
            sign_in = run_without_terminal([str(exe), *agent["sign_in_args"]], env, sign_in_seconds)
            sign_in_out = sign_in["output"]
            urls = URL_RE.findall(sign_in_out)
            facts["sign_in_command"] = f"{agent['exe']} {' '.join(agent['sign_in_args'])}"
            facts["sign_in_exit"] = sign_in["exit"]
            facts["sign_in_timed_out"] = sign_in["timed_out"]
            facts["sign_in_seconds"] = sign_in["seconds"]
            facts["sign_in_output"] = tail(sign_in_out, 500)
            facts["sign_in_url"] = urls[0] if urls else None
    finally:
        if keep_home:
            facts["home"] = str(home)
        else:
            shutil.rmtree(home, ignore_errors=True)
    return facts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="agent-install-facts.jsonl", help="where to write one JSON line per agent")
    parser.add_argument("--agent", action="append", choices=[a["id"] for a in AGENTS], help="only these agents")
    parser.add_argument("--sign-in-seconds", type=float, default=10.0)
    parser.add_argument("--keep-home", action="store_true", help="keep each temporary home folder")
    args = parser.parse_args()

    selected = [a for a in AGENTS if not args.agent or a["id"] in args.agent]
    rows = []
    for agent in selected:
        row = probe(agent, args.sign_in_seconds, args.keep_home)
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n")
    bad = [row["agent"] for row in rows if not row["version_ok"]]
    if bad:
        print(f"no version answer: {', '.join(bad)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
