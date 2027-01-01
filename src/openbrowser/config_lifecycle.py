"""Explicit lifecycle types for the OpenBrowser configuration file."""

from __future__ import annotations

TYPE_CHECKING = False
if TYPE_CHECKING:
    from openbrowser.config import DBStyleConfigJSON


class ConfigFilePhase(str):
    """State of the config file at one point in time.

    A tiny ``str`` subclass with pre-built singletons instead of
    ``enum.StrEnum``: the CLI config fast path imports this module on every
    call, so it avoids the ``enum`` and ``re`` import graph. Members keep the
    enum surface used in the codebase: ``name``, ``value``, ``str()``, string
    equality, hashing, and identity comparisons.
    """

    __slots__ = ()

    READY: ConfigFilePhase
    CREATED: ConfigFilePhase
    LEGACY_FORMAT: ConfigFilePhase
    INVALID: ConfigFilePhase
    READ_FAILED: ConfigFilePhase
    WRITE_FAILED: ConfigFilePhase

    @property
    def value(self) -> str:
        return str(self)

    @property
    def name(self) -> str:
        return self.upper()

    def __repr__(self) -> str:
        return f"<ConfigFilePhase.{self.upper()}: {str(self)!r}>"


ConfigFilePhase.READY = ConfigFilePhase("ready")
ConfigFilePhase.CREATED = ConfigFilePhase("created")
ConfigFilePhase.LEGACY_FORMAT = ConfigFilePhase("legacy_format")
ConfigFilePhase.INVALID = ConfigFilePhase("invalid")
ConfigFilePhase.READ_FAILED = ConfigFilePhase("read_failed")
ConfigFilePhase.WRITE_FAILED = ConfigFilePhase("write_failed")

_ALLOWED_START_PHASES = frozenset({ConfigFilePhase.READY, ConfigFilePhase.CREATED})


class ConfigFileSnapshot:
    """One JSON-safe view of the config file lifecycle.

    A plain frozen class instead of ``@dataclass(frozen=True)`` so importing
    this module does not load ``dataclasses`` (which pulls ``inspect``,
    ``dis``, and ``typing``). Equality, hashing, repr, and keyword
    construction match the dataclass surface.
    """

    __slots__ = (
        "browser_start_allowed",
        "error_code",
        "file_version",
        "hint",
        "path",
        "phase",
        "resolved_path",
    )

    def __init__(
        self,
        path: str,
        resolved_path: str,
        phase: ConfigFilePhase,
        error_code: str | None,
        hint: str | None,
        browser_start_allowed: bool,
        file_version: str | None,
    ) -> None:
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "resolved_path", resolved_path)
        object.__setattr__(self, "phase", phase)
        object.__setattr__(self, "error_code", error_code)
        object.__setattr__(self, "hint", hint)
        object.__setattr__(self, "browser_start_allowed", browser_start_allowed)
        object.__setattr__(self, "file_version", file_version)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"cannot delete field {name!r}")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ConfigFileSnapshot):
            return (
                self.path,
                self.resolved_path,
                self.phase,
                self.error_code,
                self.hint,
                self.browser_start_allowed,
                self.file_version,
            ) == (
                other.path,
                other.resolved_path,
                other.phase,
                other.error_code,
                other.hint,
                other.browser_start_allowed,
                other.file_version,
            )
        return NotImplemented

    def __hash__(self) -> int:
        return hash(
            (
                self.path,
                self.resolved_path,
                self.phase,
                self.error_code,
                self.hint,
                self.browser_start_allowed,
                self.file_version,
            )
        )

    def __repr__(self) -> str:
        return (
            f"ConfigFileSnapshot(path={self.path!r}, resolved_path={self.resolved_path!r}, "
            f"phase={self.phase!r}, error_code={self.error_code!r}, hint={self.hint!r}, "
            f"browser_start_allowed={self.browser_start_allowed!r}, file_version={self.file_version!r})"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "resolved_path": self.resolved_path,
            "phase": self.phase.value,
            "error_code": self.error_code,
            "hint": self.hint,
            "browser_start_allowed": self.browser_start_allowed,
            "file_version": self.file_version,
        }


class ConfigLoadResult:
    """The parsed config plus the snapshot that describes its source.

    A plain frozen class instead of ``@dataclass(frozen=True)`` for the same
    import reason as ``ConfigFileSnapshot``.
    """

    __slots__ = ("config", "snapshot")

    def __init__(self, config: DBStyleConfigJSON, snapshot: ConfigFileSnapshot) -> None:
        object.__setattr__(self, "config", config)
        object.__setattr__(self, "snapshot", snapshot)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"cannot delete field {name!r}")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ConfigLoadResult):
            return (self.config, self.snapshot) == (other.config, other.snapshot)
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.config, self.snapshot))

    def __repr__(self) -> str:
        return f"ConfigLoadResult(config={self.config!r}, snapshot={self.snapshot!r})"


class ConfigStartupError(RuntimeError):
    """Raised when a browser may not start from the current config state."""

    def __init__(
        self,
        snapshot: ConfigFileSnapshot,
        *,
        code: str | None = None,
        hint: str | None = None,
        detail: str | None = None,
    ):
        self.snapshot = snapshot
        self.code = code or snapshot.error_code or "config_unavailable"
        self.path = snapshot.path
        self.hint = hint or snapshot.hint or "Inspect the config file, then restart OpenBrowser."
        self.detail = detail
        message = f"{self.code}: {self.path}. {self.hint}"
        super().__init__(f"{detail}\n{message}" if detail else message)


def start_allowed(snapshot: ConfigFileSnapshot) -> bool:
    """Return whether a browser may start from this snapshot."""
    return snapshot.phase in _ALLOWED_START_PHASES


def restart_required(startup: ConfigFileSnapshot, current: ConfigFileSnapshot) -> bool:
    """Return whether a long-lived process must restart before another start."""
    if not start_allowed(startup) or not start_allowed(current):
        return True
    return startup.file_version != current.file_version
