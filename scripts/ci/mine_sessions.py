#!/usr/bin/env python3
"""Cluster error signatures from Codex session JSONL.

Reads Codex rollout files, correlates function calls with their outputs, and
reports error signatures grouped by the surface that produced them. Paths,
identifiers, ports, tokens, and personal data are normalized out.

Surface attribution strips absolute paths and matches the full CLI name, so a
repository path that contains the product name does not make every command look
like a product invocation. Without both safeguards a sweep counted 1,673
"product" errors when only 46 were product calls.

Usage:
    python scripts/ci/mine_sessions.py SESSION.jsonl [SESSION.jsonl ...]
    python scripts/ci/mine_sessions.py --sessions-dir ~/.codex/sessions/2026/12/16

Exit codes:
    0  report written
    2  invalid input
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

LOG = logging.getLogger("mine_sessions")

UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
HEX = re.compile(r"\b[0-9a-f]{16,}\b", re.I)
ABS_PATH = re.compile(r"(?:/Users|/home|/tmp|/var|/private)/[^\s:'\"\)]+")
PORT = re.compile(r":\d{2,5}\b")
LONG_NUMBER = re.compile(r"\b\d{6,}\b")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
BEARER = re.compile(r"(?i)\b(bearer|token|api[_-]?key|secret)\s*[:=]?\s*[A-Za-z0-9._\-]{12,}")
EXCEPTION = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure|Timeout|Blocked|Unavailable|Denied))\b[:\s]*(.*)$"
)
MCP_TOOL = re.compile(r"\b(scrape_web|execute_code|create_context|send_keys|browser_[a-z_]+|mcp__[a-z_]+)\b")
CLI_PATTERN = re.compile(r"\bopenbrowser-ai(?:\s|$)")
ERROR_MARKER = re.compile(r"Traceback|Error|ERROR|error:|failed")


@dataclass(frozen=True)
class Signature:
    surface: str
    tool: str
    signature: str
    count: int
    examples: tuple[str, ...]


def normalize(text: str) -> str:
    """Remove identifiers and personal data while keeping the failure shape."""
    text = BEARER.sub("<secret>", text)
    text = EMAIL.sub("<email>", text)
    text = UUID.sub("<uuid>", text)
    text = HEX.sub("<hex>", text)
    text = ABS_PATH.sub("<path>", text)
    text = PORT.sub(":<port>", text)
    text = LONG_NUMBER.sub("<n>", text)
    return re.sub(r"\s+", " ", text).strip()[:200]


def attribute_surface(arguments: str) -> str:
    """Classify the call by what ran, not by the directory it ran in."""
    command = ABS_PATH.sub(" ", arguments)
    if CLI_PATTERN.search(command):
        return "cli"
    if MCP_TOOL.search(command):
        return "mcp"
    if "pytest" in command:
        return "tests"
    if "npm" in command or re.search(r"\bnode\s", command):
        return "js"
    if re.search(r"\bgit\s", command):
        return "git"
    if re.search(r"\bpython", command) or "uv run" in command:
        return "python"
    return "other"


def extract_signature(output: str) -> str:
    """Return the first exception line, or the last non-empty line."""
    for line in output.splitlines():
        match = EXCEPTION.match(line.strip())
        if match:
            return f"{match.group(1)}: {match.group(2)}"
    tail = [line for line in output.splitlines() if line.strip()]
    return f"unclassified: {tail[-1] if tail else ''}"


def iter_records(path: Path) -> Iterator[dict]:
    with path.open(errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                yield record


def iter_findings(path: Path) -> Iterator[tuple[str, str, str, str]]:
    """Yield (timestamp, surface, tool, signature) for each error output."""
    calls: dict[str, tuple[str, str]] = {}
    for record in iter_records(path):
        if record.get("type") != "response_item":
            continue
        payload = record.get("payload") or {}
        kind = payload.get("type")
        if kind == "function_call":
            calls[str(payload.get("call_id"))] = (
                str(payload.get("name") or "?"),
                str(payload.get("arguments") or ""),
            )
        elif kind == "function_call_output":
            output = str(payload.get("output") or "")
            if not ERROR_MARKER.search(output):
                continue
            tool, arguments = calls.get(str(payload.get("call_id")), ("?", ""))
            yield (
                str(record.get("timestamp") or ""),
                attribute_surface(arguments),
                tool,
                normalize(extract_signature(output)),
            )


def cluster(paths: Sequence[Path], product_only: bool = False) -> dict:
    counts: Counter[tuple[str, str, str]] = Counter()
    examples: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    by_surface: Counter[str] = Counter()
    files = 0

    for path in paths:
        files += 1
        for timestamp, surface_name, tool, signature in iter_findings(path):
            by_surface[surface_name] += 1
            key = (surface_name, tool, signature)
            counts[key] += 1
            if len(examples[key]) < 2:
                examples[key].append(f"{path.name}@{timestamp[:19]}")

    rows = [
        Signature(
            surface=surface_name,
            tool=tool,
            signature=signature,
            count=count,
            examples=tuple(examples[(surface_name, tool, signature)]),
        )
        for (surface_name, tool, signature), count in counts.most_common()
        if not product_only or surface_name in {"cli", "mcp"}
    ]

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "files": files,
        "error_outputs": sum(by_surface.values()),
        "by_surface": dict(sorted(by_surface.items())),
        "signatures": [asdict(row) for row in rows],
    }


def collect(args: argparse.Namespace) -> list[Path]:
    if args.sessions_dir:
        root = Path(args.sessions_dir).expanduser()
        if not root.is_dir():
            raise ValueError(f"not a directory: {root}")
        return sorted(root.glob("*.jsonl"), key=lambda item: item.stat().st_mtime, reverse=True)[: args.limit]
    return [Path(item).expanduser() for item in args.files]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="session JSONL files")
    parser.add_argument("--sessions-dir", help="directory of rollout JSONL files, newest first")
    parser.add_argument("--limit", type=int, default=40, help="files to read from --sessions-dir")
    parser.add_argument("--product-only", action="store_true", help="keep only cli and mcp surfaces")
    parser.add_argument("--output", default="-", help="report path, - for stdout")
    parser.add_argument("--top", type=int, default=25, help="rows to print")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        paths = collect(args)
    except ValueError as error:
        LOG.error("%s", error)
        return 2
    if not paths:
        LOG.error("no session files")
        return 2
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        LOG.error("missing files: %s", ", ".join(missing))
        return 2

    report = cluster(paths, product_only=args.product_only)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output == "-":
        sys.stdout.write(payload)
    else:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(payload, encoding="utf-8")
        LOG.info("report written to %s", destination)

    LOG.info(
        "files=%d outputs=%d surfaces=%s",
        report["files"],
        report["error_outputs"],
        report["by_surface"],
    )
    for row in report["signatures"][: args.top]:
        print(f"{row['count']:4d} {row['surface']:6s} {row['tool']:14s} {row['signature'][:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
