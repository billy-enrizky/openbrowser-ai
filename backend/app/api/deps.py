"""Shared API dependency helpers."""

from app.core.auth import AuthPrincipal


def principal_to_identity(principal: AuthPrincipal | None) -> tuple[str, str | None, str | None]:
    """Extract (subject, email, username) from an auth principal."""
    if principal is None:
        return "anonymous-local-user", None, "local"
    return principal.subject, principal.email, principal.username
