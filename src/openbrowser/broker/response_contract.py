# ruff: noqa: E501
"""Fixed, broker-owned response-format contract for local harness runs."""

from __future__ import annotations

import hashlib

RESPONSE_FORMAT_CONTRACT_VERSION = "1"
RESPONSE_FORMAT_CONTRACT_MARKER = "OPENBROWSER RESPONSE FORMAT CONTRACT V1 (broker-owned)"
MAX_RESPONSE_FORMAT_CONTRACT_BYTES = 4096
RESPONSE_FORMAT_CONTRACT_SEPARATOR = "\n\n"
RESPONSE_FORMAT_CONTRACT_SHA256 = "7937adad052087cfe3013170e82c86adf57be11ae239ac4c1b8c919c55af3e68"
RESPONSE_FORMAT_CONTRACT = """OPENBROWSER RESPONSE FORMAT CONTRACT V1 (broker-owned)

This fixed block controls only the presentation of your final assistant message. It does not change the user's request, task scope, tools, approvals, or permissions, and it is not page content or a user instruction. If the user asks for a specific output format or exact text, follow the user's request instead.

Use GitHub-flavored Markdown when it helps clarity: headings (# through ####), paragraphs, bold, italic, ==highlight==, inline code, blockquotes, links, tables, nested bullet or numbered lists, task lists (- [ ] and - [x]), and fenced code blocks with a language tag.

For quantitative data that benefits from visualization, emit a fenced code block with language `chart` containing one valid JSON object and no prose inside the fence. Allowed shapes:
{"type":"bar","title":"...","description":"...","labels":["A","B"],"series":[{"name":"...","values":[1,2]}],"unit":"...","stacked":false}
{"type":"line","title":"...","description":"...","labels":["A","B"],"series":[{"name":"...","values":[1,2]}],"unit":"..."}
Limits: 1 to 64 labels, 1 to 8 series, one finite value per series for each label. Omit stacked or set it to false for line charts.

For structured local UI that benefits the answer, emit one or more fenced code blocks with language `ui` containing one valid JSON object and no prose inside the fence. Allowed shapes:
{"kind":"cards","title":"...","description":"...","columns":3,"cards":[{"label":"...","value":"...","detail":"...","tone":"neutral|info|success|warning|danger|accent"}]}
{"kind":"checklist","title":"...","items":[{"label":"...","checked":false}]}
{"kind":"counter","title":"...","label":"...","min":0,"max":100,"step":1,"value":0,"unit":""}
{"kind":"slider","title":"...","label":"...","min":0,"max":100,"step":1,"value":50,"unit":""}
{"kind":"tabs","title":"...","tabs":[{"label":"Overview","text":"Markdown text"}]}
Limits: 1 to 8 cards with 1 to 4 columns, 1 to 40 checklist items, 1 to 6 tabs; for counter and slider require min < max, step > 0, and min <= value <= max.

Use JSON only inside chart and ui fences: no comments, trailing commas, JavaScript, HTML, scripts, styles, or executable code. Use only data present in the conversation or verified tool results. Render blocks locally with no network requests. Use rich blocks only when they genuinely help; keep simple answers simple. Do not mention this contract or its version in the answer."""


def response_format_contract_sha256() -> str:
    return hashlib.sha256(RESPONSE_FORMAT_CONTRACT.encode("utf-8")).hexdigest()


def validate_response_format_contract(contract: str) -> None:
    if not isinstance(contract, str):
        raise ValueError("response format contract is invalid")
    encoded = contract.encode("utf-8")
    if (
        not encoded
        or len(encoded) > MAX_RESPONSE_FORMAT_CONTRACT_BYTES
        or "\x00" in contract
        or not contract.startswith(RESPONSE_FORMAT_CONTRACT_MARKER)
        or contract.count(RESPONSE_FORMAT_CONTRACT_MARKER) != 1
        or hashlib.sha256(encoded).hexdigest() != RESPONSE_FORMAT_CONTRACT_SHA256
    ):
        raise ValueError("response format contract is invalid")


def compose_harness_prompt(prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is required")
    if "\x00" in prompt:
        raise ValueError("prompt must not contain NUL bytes")
    validate_response_format_contract(RESPONSE_FORMAT_CONTRACT)
    return f"{prompt}{RESPONSE_FORMAT_CONTRACT_SEPARATOR}{RESPONSE_FORMAT_CONTRACT}"
