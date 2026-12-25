"""Redaction before any log, event, prompt, or receipt sink."""

from __future__ import annotations

import re
from typing import Any

PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"AIza[A-Za-z0-9_\-]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9_\-\.=]{16,}"), "Bearer [REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), "[REDACTED_JWT]"),
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
        "[REDACTED_PRIVATE_KEY]",
    ),
]

REDACTION_MARKERS = (
    "[REDACTED]",
    "[REDACTED_API_KEY]",
    "[REDACTED_GH_TOKEN]",
    "[REDACTED_SLACK_TOKEN]",
    "[REDACTED_GOOGLE_KEY]",
    "[REDACTED_AWS_KEY]",
    "Bearer [REDACTED]",
    "[REDACTED_JWT]",
    "[REDACTED_PRIVATE_KEY]",
)
EXTENDABLE_REDACTION_MARKERS = (
    "[REDACTED_API_KEY]",
    "[REDACTED_GH_TOKEN]",
    "[REDACTED_SLACK_TOKEN]",
    "[REDACTED_GOOGLE_KEY]",
    "[REDACTED_JWT]",
    "Bearer [REDACTED]",
)
PRIVATE_KEY_PATTERN = PATTERNS[-1][0]
INCOMPLETE_PRIVATE_KEY_PATTERN = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*\Z", re.S)
PRIVATE_KEY_HEADER = re.compile(r"[A-Z ]*PRIVATE KEY-----")
JWT_PATTERN = PATTERNS[8][0]
JWT_SUFFIX = re.compile(r"eyJ[A-Za-z0-9_\-.]*\Z")


def _private_key_carry_pending(value: str) -> bool:
    if not value.startswith("-----"):
        return False
    rest = value[5:]
    if "BEGIN".startswith(rest):
        return True
    if rest.startswith("BEGIN"):
        return _private_key_header_prefix(value, 0)
    return False


def _private_key_header_prefix(value: str, start: int) -> bool:
    marker = "-----BEGIN"
    rest = value[start + len(marker) :]
    if not rest:
        return True
    if not rest.startswith(" "):
        return False
    body = rest[1:]
    if PRIVATE_KEY_HEADER.match(body):
        return True
    literal = "PRIVATE KEY-----"
    valid_prefix = 0
    for char in body:
        if char == " " or "A" <= char <= "Z":
            valid_prefix += 1
        else:
            break
    if valid_prefix == len(body):
        return True
    return any(literal.startswith(body[index:]) for index in range(max(0, len(body) - len(literal)), valid_prefix + 1))


def _marker_partial(marker: str, tail: str) -> re.Pattern[str]:
    alternatives = [re.escape(marker[:index]) for index in range(1, len(marker) + 1)]
    alternatives.append(re.escape(marker) + tail)
    return re.compile("(?:" + "|".join(alternatives) + ")")


PARTIAL_PATTERNS = [
    _marker_partial("sk-", r"[A-Za-z0-9_\-]{0,15}"),
    _marker_partial("ghp_", r"[A-Za-z0-9]{0,19}"),
    _marker_partial("github_pat_", r"[A-Za-z0-9_]{0,19}"),
    re.compile(r"(?:x|xo|xox|xox[baprs]|xox[baprs]-[A-Za-z0-9\-]{0,9})"),
    _marker_partial("AIza", r"[A-Za-z0-9_\-]{0,19}"),
    _marker_partial("AKIA", r"[0-9A-Z]{0,15}"),
    re.compile(
        "(?:"
        + "|".join(re.escape("Bearer"[:index]) for index in range(1, len("Bearer") + 1))
        + r"|Bearer\s+[A-Za-z0-9_\-.=]{0,15})"
    ),
    re.compile(r"(?:e|ey|eyJ)"),
]

EXTENDABLE_PATTERNS = [PATTERNS[index][0] for index in (0, 1, 2, 3, 4, 5, 7, 8)]
EXTENDABLE_PATTERN_SET = set(EXTENDABLE_PATTERNS)


class Redactor:
    def __init__(self) -> None:
        self._secrets: set[str] = set()

    def add_secret(self, value: str | None) -> None:
        if isinstance(value, str) and len(value) >= 4:
            self._secrets.add(value)

    def text(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        result = value
        for secret in sorted(self._secrets, key=lambda item: (-len(item), item)):
            result = result.replace(secret, "[REDACTED]")
        for pattern, replacement in PATTERNS:
            result = pattern.sub(replacement, result)
        return INCOMPLETE_PRIVATE_KEY_PATTERN.sub("[REDACTED_PRIVATE_KEY]", result)

    def has_private_key_marker(self, value: str) -> bool:
        return any(_private_key_header_prefix(value, marker.start()) for marker in re.finditer(r"-----BEGIN", value))

    def private_key_carry_pending(self, value: str) -> bool:
        return _private_key_carry_pending(value)

    def secret_prefix_state(self, value: str) -> tuple[str, int, str]:
        for secret in sorted(self._secrets, key=lambda item: (-len(item), item)):
            if value.startswith(secret):
                return "complete", len(secret), "[REDACTED]"
            if secret.startswith(value):
                return "partial", 0, ""
        for pattern, replacement in PATTERNS:
            match = pattern.match(value)
            if match is None or match.start() != 0:
                continue
            if match.end() < len(value):
                return "complete", match.end(), replacement
            if pattern in EXTENDABLE_PATTERN_SET:
                return "extendable", match.end(), replacement
            return "complete", match.end(), replacement
        for pattern in PARTIAL_PATTERNS:
            if pattern.fullmatch(value):
                return "partial", 0, ""
        return "none", 0, ""

    def safe_prefix_length(self, value: str) -> int:
        """Return the prefix length that cannot become a secret with more input.

        The retained suffix is either a proper prefix of a configured literal
        secret, a partial token shape, or a complete variable-length token that
        can still grow. Complete secrets are never split across the cut.
        """
        if not value:
            return 0
        cut = len(value)
        for secret in self._secrets:
            if value.endswith(secret):
                continue
            limit = min(len(secret) - 1, len(value))
            for size in range(limit, 0, -1):
                if value.endswith(secret[:size]):
                    cut = min(cut, len(value) - size)
                    break
        start_limit = max(0, len(value) - 512)
        for pattern in PARTIAL_PATTERNS:
            for start in range(start_limit, len(value)):
                if pattern.fullmatch(value[start:]):
                    cut = min(cut, start)
                    break
        jwt = JWT_SUFFIX.search(value)
        if jwt is not None:
            suffix = jwt.group(0)
            match = JWT_PATTERN.search(suffix)
            if match is None or match.end() != len(suffix):
                cut = min(cut, jwt.start())
        private_spans = [match.span() for match in PRIVATE_KEY_PATTERN.finditer(value)]
        for marker in re.finditer(r"-----BEGIN", value):
            if any(start <= marker.start() < end for start, end in private_spans):
                continue
            if _private_key_header_prefix(value, marker.start()):
                cut = min(cut, marker.start())
                break
        if re.search(r"-----BEGIN [A-Z ]*-----\Z", value) is None:
            for size in range(len("-----BEGIN") - 1, 0, -1):
                if value.endswith("-----BEGIN"[:size]):
                    cut = min(cut, len(value) - size)
                    break
        for pattern in EXTENDABLE_PATTERNS:
            for match in pattern.finditer(value):
                if match.end() == len(value):
                    cut = min(cut, match.start())
        spans: list[tuple[int, int]] = []
        for secret in self._secrets:
            start = 0
            while True:
                found = value.find(secret, start)
                if found < 0:
                    break
                spans.append((found, found + len(secret)))
                start = found + 1
        for pattern, _replacement in PATTERNS:
            spans.extend(match.span() for match in pattern.finditer(value))
        for start, end in sorted(spans, key=lambda item: (item[0], item[1]), reverse=True):
            if start < cut < end:
                cut = start
        for _ in range(8):
            prefix = value[:cut]
            suffix = value[cut:]
            redacted_prefix = self.text(prefix)
            if redacted_prefix.endswith(EXTENDABLE_REDACTION_MARKERS):
                cut = 0
                break
            if self.text(redacted_prefix + suffix) == redacted_prefix + self.text(suffix):
                break
            starts: list[int] = []
            for pattern, _replacement in PATTERNS:
                starts.extend(match.start() for match in pattern.finditer(prefix))
            for secret in self._secrets:
                start = 0
                while True:
                    found = prefix.find(secret, start)
                    if found < 0:
                        break
                    starts.append(found)
                    start = found + 1
            starts = [start for start in starts if start < cut]
            if not starts:
                cut = 0
                break
            cut = max(starts)
        else:
            cut = 0
        return max(0, cut)

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            return {key: self.value(item) for key, item in value.items()}
        return value
