"""Actionable errors for the optional agent dependency stack."""

from __future__ import annotations

from importlib.util import find_spec

AGENT_EXTRA = "openbrowser-ai[agent]"
_INSTALL_HINT = f'Install the optional agent dependencies with: pip install "{AGENT_EXTRA}"'
_AGENT_CORE_MODULES = ("langgraph", "openai")


def _module_available(module_name: str) -> bool:
    try:
        return find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def ensure_agent_support(subject: str) -> None:
    """Raise an actionable error when the agent extra is not installed."""
    missing = [module_name for module_name in _AGENT_CORE_MODULES if not _module_available(module_name)]
    if missing:
        missing_text = ", ".join(missing)
        raise ImportError(
            f"{subject} requires the optional agent dependencies. {_INSTALL_HINT}. Missing: {missing_text}"
        )


def agent_import_error(subject: str, error: BaseException) -> ImportError:
    """Build an ImportError that names the agent extra and preserves the cause."""
    return ImportError(
        f"{subject} could not be imported because the optional agent dependencies are missing or incomplete. "
        f'{_INSTALL_HINT}. Add a provider extra such as "openbrowser-ai[anthropic]" when that provider is needed. '
        f"Original error: {error}"
    )


def raise_agent_import_error(subject: str, error: BaseException) -> None:
    """Raise the guarded agent import error from the original import failure."""
    raise agent_import_error(subject, error) from error
