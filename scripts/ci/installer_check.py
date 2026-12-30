#!/usr/bin/env python3
"""Check the OpenBrowser local program installer end to end.

1. `installer/install.sh` downloads a fixture installer from a release folder, checks its
   SHA-256 against SHA256SUMS, passes its arguments and stops on a wrong checksum.
2. The built installer places both binaries in a temporary home and writes the native
   messaging manifest that names exactly the extension present in the browser profile.
3. The installer refuses a home with no extension and accepts `--extension-id`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EXTENSION_ID = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
OTHER_ID = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
EXTENSION_NAME = "OpenBrowser Agent Workspace"
EXE = ".exe" if sys.platform == "win32" else ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def host_asset_name() -> str:
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin":
        os_name = "macos"
    elif system == "Linux":
        os_name = "linux"
    else:
        raise RuntimeError(f"install.sh runs on macOS and Linux only, not {system}")
    if machine in ("arm64", "aarch64"):
        arch = "arm64"
    elif machine in ("x86_64", "amd64"):
        arch = "x86_64"
    else:
        raise RuntimeError(f"unknown processor {machine}")
    return f"openbrowser-installer-{os_name}-{arch}"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def profile_dir(home: Path) -> Path:
    system = platform.system()
    if system == "Darwin":
        return home / "Library/Application Support/Google/Chrome/Default"
    if system == "Windows":
        return home / "AppData/Local/Google/Chrome/User Data/Default"
    return home / ".config/google-chrome/Default"


def seed_extension(home: Path, extension_id: str) -> Path:
    unpacked = home / "unpacked-extension"
    write(unpacked / "manifest.json", json.dumps({"name": EXTENSION_NAME, "version": "0.2.0"}))
    prefs = {
        "extensions": {
            "settings": {
                extension_id: {"path": str(unpacked), "location": 4},
            }
        }
    }
    write(profile_dir(home) / "Secure Preferences", json.dumps(prefs))
    return unpacked


def check_script(repo: Path, work: Path) -> list[dict]:
    script = repo / "installer" / "install.sh"
    results: list[dict] = []
    asset = host_asset_name()
    release = work / "release"
    release.mkdir(parents=True, exist_ok=True)
    args_file = work / "fixture-args.txt"
    fixture = release / asset
    fixture.write_text(
        '#!/bin/sh\nprintf "%s\n" "$@" > "$OPENBROWSER_CHECK_ARGS_FILE"\nprintf "fixture installer ran\n"\n'
    )
    fixture.chmod(0o755)
    checksum = sha256_file(fixture)
    write(release / "SHA256SUMS", f"{checksum}  {asset}\n")
    env = os.environ | {
        "OPENBROWSER_RELEASE_BASE": release.as_uri(),
        "OPENBROWSER_CHECK_ARGS_FILE": str(args_file),
    }
    completed = subprocess.run(
        ["bash", str(script), "--extension-id", EXTENSION_ID],
        env=env,
        cwd=repo,
        text=True,
        capture_output=True,
    )
    ran = (
        completed.returncode == 0
        and args_file.exists()
        and args_file.read_text().split()
        == [
            "--extension-id",
            EXTENSION_ID,
        ]
    )
    results.append(
        {
            "name": "install_script_verifies_checksum_and_runs_the_installer",
            "ok": ran,
            "exit": completed.returncode,
            "stdout": completed.stdout[-400:],
            "stderr": completed.stderr[-400:],
        }
    )

    # A wrong checksum stops before the installer runs.
    args_file.unlink(missing_ok=True)
    write(release / "SHA256SUMS", f"{'0' * 64}  {asset}\n")
    completed = subprocess.run(
        ["bash", str(script), "--extension-id", EXTENSION_ID],
        env=env,
        cwd=repo,
        text=True,
        capture_output=True,
    )
    results.append(
        {
            "name": "install_script_stops_on_a_wrong_checksum",
            "ok": completed.returncode != 0 and not args_file.exists(),
            "exit": completed.returncode,
            "stderr": completed.stderr[-400:],
        }
    )
    return results


def run_installer(installer: Path, args: list[str]) -> tuple[int, str, str]:
    completed = subprocess.run(
        [str(installer), *args],
        text=True,
        capture_output=True,
    )
    return completed.returncode, completed.stdout, completed.stderr


def check_installer(installer: Path, work: Path) -> list[dict]:
    results: list[dict] = []

    home = work / "home-with-extension"
    home.mkdir(parents=True, exist_ok=True)
    seed_extension(home, EXTENSION_ID)
    code, out, err = run_installer(installer, ["--home", str(home)])
    report = None
    try:
        report = json.loads(out)
    except json.JSONDecodeError:
        report = None
    ok = code == 0 and isinstance(report, dict) and report.get("ok") is True
    if ok:
        ok = report.get("extension_ids") == [EXTENSION_ID] and len(report.get("manifests", [])) >= 1
    if ok:
        broker = Path(report["broker"])
        host = Path(report["native_host"])
        ok = broker.exists() and host.exists() and os.access(host, os.X_OK)
    if ok:
        manifest_path = Path(report["manifests"][0])
        manifest = json.loads(manifest_path.read_text())
        ok = (
            manifest.get("allowed_origins") == [f"chrome-extension://{EXTENSION_ID}/"]
            and manifest.get("path") == report["native_host"]
            and manifest.get("name") == "com.openbrowser.broker"
        )
    results.append(
        {
            "name": "installer_writes_the_binaries_and_the_manifest_for_the_extension",
            "ok": bool(ok),
            "exit": code,
            "report": report,
            "stderr": err[-400:],
        }
    )

    empty = work / "home-without-extension"
    empty.mkdir(parents=True, exist_ok=True)
    code, out, err = run_installer(installer, ["--home", str(empty)])
    results.append(
        {
            "name": "installer_refuses_a_home_without_an_extension",
            "ok": code == 2 and "Open the OpenBrowser extension" in err,
            "exit": code,
            "stderr": err[-400:],
        }
    )

    named = work / "home-named-extension"
    named.mkdir(parents=True, exist_ok=True)
    code, out, err = run_installer(installer, ["--home", str(named), "--extension-id", OTHER_ID])
    try:
        report = json.loads(out)
    except json.JSONDecodeError:
        report = None
    ok = (
        code == 0
        and isinstance(report, dict)
        and report.get("extension_ids") == [OTHER_ID]
        and len(report.get("manifests", [])) >= 1
    )
    if ok:
        manifest = json.loads(Path(report["manifests"][0]).read_text())
        ok = manifest.get("allowed_origins") == [f"chrome-extension://{OTHER_ID}/"]
    results.append(
        {
            "name": "installer_accepts_an_extension_id_flag",
            "ok": bool(ok),
            "exit": code,
            "stderr": err[-400:],
        }
    )

    # A profile extension plus an explicit --extension-id must both stay allowed in the one
    # manifest file. Regressing to one file per id drops the first origin and Chrome then
    # answers "forbidden" to the loaded extension.
    both = work / "home-both-extensions"
    both.mkdir(parents=True, exist_ok=True)
    seed_extension(both, EXTENSION_ID)
    code, out, err = run_installer(installer, ["--home", str(both), "--extension-id", OTHER_ID])
    try:
        report = json.loads(out)
    except json.JSONDecodeError:
        report = None
    ok = (
        code == 0
        and isinstance(report, dict)
        and report.get("extension_ids") == [OTHER_ID, EXTENSION_ID]
        and len(report.get("manifests", [])) >= 1
    )
    if ok:
        manifest = json.loads(Path(report["manifests"][0]).read_text())
        ok = manifest.get("allowed_origins") == [
            f"chrome-extension://{OTHER_ID}/",
            f"chrome-extension://{EXTENSION_ID}/",
        ]
    results.append(
        {
            "name": "installer_keeps_profile_and_flag_extension_ids_in_one_manifest",
            "ok": bool(ok),
            "exit": code,
            "stderr": err[-400:],
        }
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--installer", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    work = Path(tempfile.mkdtemp(prefix="openbrowser-installer-check-"))
    try:
        results: list[dict] = []
        if sys.platform != "win32":
            results += check_script(repo, work)
        else:
            results.append(
                {
                    "name": "install_script_runs_on_macos_and_linux",
                    "ok": True,
                    "skipped": "install.sh is not used on Windows",
                }
            )
        installer = Path(args.installer) if args.installer else None
        if installer is not None:
            if not installer.exists():
                raise SystemExit(f"installer not found: {installer}")
            results += check_installer(installer, work)
        failed = [item for item in results if not item.get("ok")]
        receipt = {
            "schema": "openbrowser-installer-check-v1",
            "system": platform.system(),
            "machine": platform.machine(),
            "ok": not failed,
            "checks": results,
        }
        text = json.dumps(receipt, indent=1)
        if args.output:
            Path(args.output).write_text(text + "\n")
        print(text)
        return 0 if not failed else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
