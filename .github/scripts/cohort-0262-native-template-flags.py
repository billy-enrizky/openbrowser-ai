#!/usr/bin/env python3
"""Emit gate-2 native template pin flags from the gate-1 goldens artifact.

Reads the frozen gate-1 goldens JSON and prints one flag and one value per line:
cell template pins for wizard, modal, download, and tabs on both OpenBrowser arms,
and per-role invocation template pins for the two auth roles on both arms.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ARMS = ("openbrowser-fast", "openbrowser-mcp-fast")
CELL_PROGRAMS = ("wizard", "modal", "download", "tabs")
AUTH_ROLES = (("auth", "login", "auth-login"), ("auth", "read", "auth-read"))
REQUIRED = CELL_PROGRAMS + tuple(program for _, _, program in AUTH_ROLES)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: cohort-0262-native-template-flags.py <goldens.json>", file=sys.stderr)
        return 2
    goldens = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    if goldens.get("all_match") is not True:
        print("gate-1 goldens are not all_match", file=sys.stderr)
        return 1
    templates: dict[str, str] = {}
    for entry in goldens.get("entries", []):
        program = entry["program"]
        digest = entry["template_sha256"]
        previous = templates.get(program)
        if previous is not None and previous != digest:
            print(f"goldens disagree on template for {program}: {previous} vs {digest}", file=sys.stderr)
            return 1
        templates[program] = digest
    missing = [program for program in REQUIRED if program not in templates]
    if missing:
        print(f"goldens missing programs: {', '.join(missing)}", file=sys.stderr)
        return 1
    flags: list[str] = []
    for arm in ARMS:
        for program in CELL_PROGRAMS:
            flags.append("--native-cell-program-template")
            flags.append(f"{arm}:{program}:{templates[program]}")
        for task, role, program in AUTH_ROLES:
            flags.append("--native-invocation-program-template")
            flags.append(f"{arm}:{task}:{role}:{templates[program]}")
    print("\n".join(flags))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
