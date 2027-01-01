"""Native interface identities and framework families for benchmark cohorts."""

from __future__ import annotations

import os
from collections.abc import Sequence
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
    ArmSpec("blood-browser", "Blood Browser", "blood-browser", "#9f1d2c"),
    ArmSpec("bareweb", "bareweb", "bareweb", "#3b6ea5"),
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
# Blood Browser and bareweb ship their own engines. They never start Chrome and
# never touch the OS keychain, so their check is explicitly not applicable.
KEYCHAIN_NOT_APPLICABLE_NON_CHROMIUM = MappingProxyType(
    {
        "blood-browser": "blood-browser:no-chromium-engine",
        "bareweb": "bareweb:no-chromium-engine",
    }
)
# The fast OpenBrowser arms may run a recognized program on the in-process lightweight engine. The adapter records
# this status only when every invocation in the row carried a validated v4 lightweight receipt.
KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT = MappingProxyType(
    {
        "openbrowser-fast": "openbrowser-lightweight:no-chromium-engine",
        "openbrowser-mcp-fast": "openbrowser-lightweight:no-chromium-engine",
    }
)
_KEYCHAIN_NOT_APPLICABLE: dict[str, str] = {
    "ego-lite": KEYCHAIN_NOT_APPLICABLE,
    **KEYCHAIN_NOT_APPLICABLE_NON_CHROMIUM,
    **KEYCHAIN_NOT_APPLICABLE_LIGHTWEIGHT,
}


def keychain_gate_passes(arm: str, verified: object, status: object) -> bool:
    """Return true only for a verified mock keychain or a declared non-Chromium exception."""
    if verified is True:
        return True
    expected = _KEYCHAIN_NOT_APPLICABLE.get(arm)
    return expected is not None and status == expected


@dataclass(frozen=True)
class EngineProcessSpec:
    """Recognize an arm's own browser engine process inside a sampled worker tree.

    Only arms that ship their own engine declare a spec. Chrome-family arms keep
    the process-name recognizer, which never needs an arm-specific rule.
    ``comm_aliases`` names extra process com names the engine uses when it
    re-executes itself (Linux ``/proc/self/exe`` reports ``exe``), and
    ``argv_any_tokens`` matches one of several internal mode arguments.
    """

    executable: str
    argv_tokens: tuple[str, ...]
    comm_aliases: tuple[str, ...] = ()
    argv_any_tokens: tuple[str, ...] = ()

    def matches(self, name: object, cmdline: object) -> bool:
        if not isinstance(name, str):
            return False
        basename = os.path.basename(name).lower()
        via_alias = basename != self.executable
        if via_alias and basename not in self.comm_aliases:
            return False
        if not isinstance(cmdline, Sequence) or isinstance(cmdline, (str, bytes)) or len(cmdline) < 2:
            return False
        if not all(isinstance(argument, str) for argument in cmdline):
            return False
        if via_alias and os.path.basename(cmdline[0]).lower() != self.executable:
            return False
        arguments = list(cmdline[1:])
        if not all(token in arguments for token in self.argv_tokens):
            return False
        if self.argv_any_tokens and not any(token in arguments for token in self.argv_any_tokens):
            return False
        return True


# blood-browser runs one driver (``run`` or ``mcp``) that forks an engine child.
# On Linux the child is re-executed through /proc/self/exe, so its process comm is
# ``exe`` even though argv[0] is ``blood-browser``; the engine mode is argv[1].
# bareweb runs the engine in its single ``--agent`` session process.
ENGINE_PROCESS_SPECS = MappingProxyType(
    {
        "blood-browser": EngineProcessSpec(
            "blood-browser",
            (),
            comm_aliases=("exe",),
            argv_any_tokens=("__cdp-page", "__cdp-pool-page", "__cdp-launcher", "__worker"),
        ),
        "bareweb": EngineProcessSpec("bareweb", ("--agent",)),
    }
)


def engine_process_spec(arm: str) -> EngineProcessSpec | None:
    """Return the declared engine-process spec for an arm, if it has one."""
    return ENGINE_PROCESS_SPECS.get(arm)


def engine_process_rule(arm: str):
    """Return the callable sampler rule for an arm, or None for Chrome-family arms."""
    spec = ENGINE_PROCESS_SPECS.get(arm)
    return spec.matches if spec is not None else None
