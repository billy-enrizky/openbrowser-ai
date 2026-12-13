"""Mine Codex sessions for OpenBrowser CLI failures and cluster signatures.

Only lines from commands that actually invoke ``openbrowser-ai`` are kept. A
failure needs a nonzero process exit or an explicit Error/Traceback line.
Absolute paths, PIDs, UUIDs, ports, and long hashes are normalized before
clustering. Output is redacted; no session text is committed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

HOME = Path.home()
SESSIONS = HOME / ".codex" / "sessions"
ARCHIVED = HOME / ".codex" / "archived_sessions"
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "local_docs" / "program" / "mining" / "reports"

CLI_PATTERN = re.compile(r"openbrowser-ai[\s\"'\\/]|python -m openbrowser(?:\.| )")
EXIT_PATTERN = re.compile(r"Process exited with code (\d+)")
ERROR_LINE = re.compile(r"^(?:Error(?: code)?[: ]|Traceback|[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):)")
NOISE = re.compile(
    r"^Error: (?:--json and --urls-only|--max-results|--safe-search|Unknown option|No such option|"
    r"Missing argument|Invalid value|Got unexpected extra)",
)
REDACTIONS = [
    (re.compile(r"/Users/[^/\s\"']+"), "/Users/<user>"),
    (re.compile(r"/private/var/folders/[^\s\"']+"), "/private/var/folders/<tmp>"),
    (re.compile(r"/var/folders/[^\s\"']+"), "/var/folders/<tmp>"),
    (re.compile(r"/tmp/[^\s\"']+"), "/tmp/<tmp>"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<uuid>"),
    (re.compile(r"\b[0-9a-f]{16,}\b", re.IGNORECASE), "<hash>"),
    (re.compile(r"\bpid[ =:]?\d{3,}\b", re.IGNORECASE), "pid=<pid>"),
    (re.compile(r":\d{2,5}\b"), ":<port>"),
    (re.compile(r"\b\d{4,}\b"), "<n>"),
]


def redact(text: str) -> str:
    for pattern, replacement in REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def signature(line: str) -> str:
    line = redact(line).strip()
    return line[:160]


def session_files(since_days: int) -> list[Path]:
    cutoff = datetime.now(UTC) - timedelta(days=since_days)
    cutoff_ts = cutoff.timestamp()
    files: list[Path] = []
    for base in (SESSIONS, ARCHIVED):
        if not base.is_dir():
            continue
        for path in base.rglob("*.jsonl"):
            try:
                if path.stat().st_mtime >= cutoff_ts:
                    files.append(path)
            except OSError:
                continue
    return sorted(files)


def scan(path: Path, cutoff_ts: float) -> list[dict]:
    pending: dict[str, str] = {}
    findings: list[dict] = []
    try:
        handle = path.open(errors="ignore")
    except OSError:
        return findings
    with handle:
        for number, line in enumerate(handle, start=1):
            if "function_call" not in line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            payload = record.get("payload") or {}
            kind = payload.get("type")
            if kind == "function_call":
                arguments = str(payload.get("arguments") or "")
                if CLI_PATTERN.search(arguments):
                    pending[str(payload.get("call_id"))] = arguments
                continue
            if kind != "function_call_output":
                continue
            call_id = str(payload.get("call_id"))
            if call_id not in pending:
                continue
            arguments = pending.pop(call_id)
            timestamp = str(record.get("timestamp") or "")
            try:
                record_ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
            except ValueError:
                record_ts = path.stat().st_mtime
            if record_ts < cutoff_ts:
                continue
            output = str(payload.get("output") or "")
            exit_codes = [int(value) for value in EXIT_PATTERN.findall(output)]
            failed = any(code != 0 for code in exit_codes)
            error_lines = [line.strip() for line in output.splitlines() if ERROR_LINE.match(line.strip())]
            error_lines = [line for line in error_lines if not NOISE.match(line)]
            if not failed and not error_lines:
                continue
            key = signature(error_lines[0] if error_lines else "nonzero exit")
            findings.append(
                {
                    "file": str(path),
                    "line": number,
                    "timestamp": timestamp,
                    "signature": key,
                    "exit_codes": exit_codes,
                    "command": redact(arguments)[:220],
                    "excerpt": redact("\n".join((error_lines or output.splitlines())[:3]))[:400],
                }
            )
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--since-days", type=int, default=10)
    parser.add_argument("--limit-files", type=int, default=0)
    args = parser.parse_args()

    cutoff_ts = (datetime.now(UTC) - timedelta(days=args.since_days)).timestamp()
    files = session_files(args.since_days)
    if args.limit_files:
        files = files[-args.limit_files :]
    clusters: dict[str, list[dict]] = defaultdict(list)
    scanned = 0
    for path in files:
        scanned += 1
        for finding in scan(path, cutoff_ts):
            clusters[finding["signature"]].append(finding)

    report = {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "since_days": args.since_days,
        "files_scanned": scanned,
        "findings": sum(len(items) for items in clusters.values()),
        "clusters": [
            {
                "signature": signature,
                "count": len(items),
                "example": items[0],
            }
            for signature, items in sorted(clusters.items(), key=lambda item: -len(item[1]))
        ],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = REPORT_DIR / f"{stamp}-openbrowser-session-failures.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    lines = [f"# Session failures since {args.since_days} days", ""]
    for cluster in report["clusters"][:20]:
        lines.append(f"## {cluster['count']}x {cluster['signature']}")
        lines.append(f"- command: `{cluster['example']['command'][:160]}`")
        lines.append(f"- excerpt: {cluster['example']['excerpt'].splitlines()[0][:200]}")
        lines.append("")
    md_path = REPORT_DIR / f"{stamp}-openbrowser-session-failures.md"
    md_path.write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "files": scanned,
                "findings": report["findings"],
                "clusters": len(clusters),
                "json": str(json_path),
                "md": str(md_path),
            }
        )
    )
    for cluster in report["clusters"][:12]:
        print(f"{cluster['count']:5d}  {cluster['signature'][:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
