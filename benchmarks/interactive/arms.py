"""Native interface identities and framework families for benchmark cohorts."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

WARM_METHOD_ID = "native-session-readiness-v4"
WARM_METHOD_LABEL = "Warm-session readiness"


@dataclass(frozen=True)
class ArmSpec:
    name: str
    label: str
    family: str
    color: str
    canonical: bool = True


_SPECS = (
    ArmSpec("agent-browser", "agent-browser CLI", "agent-browser", "#4f7f5b"),
    ArmSpec("browser-use", "browser-use CLI", "browser-use", "#8871b4"),
    ArmSpec("chrome-devtools-mcp", "Chrome DevTools MCP", "chrome-devtools", "#c2852a"),
    ArmSpec("openbrowser-fast", "OpenBrowser CLI", "openbrowser", "#58a69f"),
    ArmSpec("openbrowser-mcp-fast", "OpenBrowser MCP", "openbrowser", "#0f6270"),
    ArmSpec("playwright-cli", "Playwright CLI", "playwright", "#6c7787"),
    ArmSpec("playwright-mcp", "Playwright MCP", "playwright", "#b25f48"),
    ArmSpec("ego-lite", "ego lite", "ego-lite", "#d97706"),
    ArmSpec("openbrowser", "OpenBrowser CLI (indexed)", "openbrowser", "#58a69f", canonical=False),
    ArmSpec("openbrowser-mcp", "OpenBrowser MCP (indexed)", "openbrowser", "#0f6270", canonical=False),
)
ARM_SPECS = MappingProxyType({spec.name: spec for spec in _SPECS})
CANONICAL_ARMS = tuple(spec.name for spec in _SPECS if spec.canonical)
# ego lite is supported but opt-in for benchmark execution. Its measured
# numbers and version remain in historical manifests, plots, the docs
# comparison, and the video reference bars.
DEFAULT_ARMS = tuple(name for name in CANONICAL_ARMS if name != "ego-lite")
SUPPORTED_ARMS = tuple(ARM_SPECS)

# The visible ego lite app has no mock-keychain flag. Its keychain check is
# explicitly not applicable; every headless Chrome arm still requires the
# positive mock-keychain proof.
KEYCHAIN_NOT_APPLICABLE = "ego-lite:visible-app"


def keychain_gate_passes(arm: str, verified: object, status: object) -> bool:
    """Return true only for a verified mock keychain or the declared ego lite exception."""
    if verified is True:
        return True
    return arm == "ego-lite" and status == KEYCHAIN_NOT_APPLICABLE
