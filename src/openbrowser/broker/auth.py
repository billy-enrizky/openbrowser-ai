"""OAuth PKCE and API-key custody for provider adapters."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx
import jwt
from jwt import InvalidTokenError, PyJWKClient

from .secrets import SecretStore


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _pkce_pair() -> tuple[str, str]:
    verifier = _b64url(secrets.token_bytes(48))
    challenge = _b64url(hashlib.sha256(verifier.encode()).digest())
    return verifier, challenge


@dataclass
class OAuthTransaction:
    state: str
    provider: str
    verifier: str
    nonce: str
    redirect_uri: str
    created_at: float


class OAuthManager:
    def __init__(self, secret_store: SecretStore, redactor) -> None:
        self.secret_store = secret_store
        self.redactor = redactor
        self.transactions: dict[str, OAuthTransaction] = {}
        self.refresh_locks: dict[str, asyncio.Lock] = {}
        self.jwks_clients: dict[str, PyJWKClient] = {}

    def _validate_id_token(self, id_token: str, oauth: dict[str, Any], nonce: str) -> None:
        jwks_uri = oauth.get("jwks_uri")
        issuer = oauth.get("issuer")
        if not isinstance(jwks_uri, str) or not jwks_uri or not isinstance(issuer, str) or not issuer:
            raise ValueError("OIDC issuer and JWKS URI are required for ID token validation")
        client = self.jwks_clients.setdefault(jwks_uri, PyJWKClient(jwks_uri, cache_keys=True))
        try:
            signing_key = client.get_signing_key_from_jwt(id_token)
            claims = jwt.decode(
                id_token,
                key=signing_key.key,
                algorithms=["RS256", "RS384", "RS512", "ES256", "ES384", "ES512"],
                audience=oauth["client_id"],
                issuer=issuer,
                options={"require": ["exp", "iat", "iss", "aud"]},
            )
        except InvalidTokenError as error:
            raise ValueError(f"OIDC ID token validation failed: {error}") from error
        if claims.get("nonce") != nonce:
            raise ValueError("OAuth nonce mismatch")

    @staticmethod
    def _account(provider: str) -> str:
        return f"oauth:{provider}:tokens"

    def start(self, provider: str, descriptor: dict[str, Any]) -> dict[str, Any]:
        oauth = descriptor.get("auth", {}).get("oauth", {})
        if not oauth.get("supported"):
            raise ValueError("provider does not support OAuth")
        if not oauth.get("configured"):
            raise PermissionError("OAuth client metadata is not configured")
        redirect_uri = oauth["redirect_uri"]
        parsed_redirect = urlparse(redirect_uri)
        if parsed_redirect.scheme not in ("https", "http"):
            raise ValueError("unsupported redirect URI")
        if parsed_redirect.scheme == "http" and parsed_redirect.hostname not in ("127.0.0.1", "localhost"):
            raise ValueError("HTTP redirect is allowed only for loopback")
        verifier, challenge = _pkce_pair()
        state = _b64url(secrets.token_bytes(24))
        nonce = _b64url(secrets.token_bytes(24))
        transaction = OAuthTransaction(
            state=state,
            provider=provider,
            verifier=verifier,
            nonce=nonce,
            redirect_uri=redirect_uri,
            created_at=time.time(),
        )
        self.transactions[state] = transaction
        params = {
            "response_type": "code",
            "client_id": oauth["client_id"],
            "redirect_uri": redirect_uri,
            "scope": " ".join(oauth.get("scopes", [])),
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        separator = "&" if "?" in oauth["authorization_endpoint"] else "?"
        return {
            "authorization_url": oauth["authorization_endpoint"] + separator + urlencode(params),
            "state": state,
            "redirect_uri": redirect_uri,
            "expires_in": 600,
        }

    def _transaction(self, state: str) -> OAuthTransaction:
        transaction = self.transactions.get(state)
        if transaction is None:
            raise ValueError("unknown or reused OAuth state")
        if time.time() - transaction.created_at > 600:
            self.transactions.pop(state, None)
            raise ValueError("OAuth transaction expired")
        return transaction

    @staticmethod
    def _validate_callback_url(callback_url: str, expected_redirect: str) -> dict[str, str]:
        from collections import Counter
        from urllib.parse import parse_qsl

        parsed = urlparse(callback_url)
        expected = urlparse(expected_redirect)
        if (parsed.scheme, parsed.netloc, parsed.path) != (expected.scheme, expected.netloc, expected.path):
            raise ValueError("redirect URI mismatch")
        callback_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        expected_pairs = parse_qsl(expected.query, keep_blank_values=True)
        counts = Counter(key for key, _ in callback_pairs)
        pair_counts = Counter(callback_pairs)
        expected_counts = Counter(expected_pairs)
        if any(counts[key] > 1 for key in ("state", "code")):
            raise ValueError("duplicate OAuth callback parameter")
        if any(counts[key] < value for key, value in Counter(key for key, _ in expected_pairs).items()):
            raise ValueError("redirect URI mismatch")
        extras = pair_counts - expected_counts
        if any(key not in {"code", "state", "error", "error_description"} for key, _ in extras):
            raise ValueError("redirect URI mismatch")
        return {key: value for key, value in callback_pairs if value}

    async def complete(self, provider: str, callback_url: str, descriptor: dict[str, Any]) -> dict[str, Any]:
        oauth = descriptor.get("auth", {}).get("oauth", {})
        if not oauth.get("configured"):
            raise PermissionError("OAuth client metadata is not configured")
        params = self._validate_callback_url(callback_url, oauth["redirect_uri"])
        if params.get("error"):
            raise PermissionError("OAuth authorization was denied")
        state = params.get("state")
        code = params.get("code")
        if not state or not code:
            raise ValueError("OAuth callback is missing state or code")
        transaction = self._transaction(state)
        if transaction.provider != provider:
            raise ValueError("OAuth provider mismatch")
        self.transactions.pop(state, None)
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "client_id": oauth["client_id"],
            "redirect_uri": transaction.redirect_uri,
            "code_verifier": transaction.verifier,
        }
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(oauth["token_endpoint"], data=data, headers={"Accept": "application/json"})
        if response.status_code >= 400:
            raise PermissionError("OAuth token exchange failed")
        token = response.json()
        if not isinstance(token, dict) or not isinstance(token.get("access_token"), str):
            raise ValueError("OAuth token response is invalid")
        id_token = token.get("id_token")
        if isinstance(id_token, str):
            self._validate_id_token(id_token, oauth, transaction.nonce)
        token["obtained_at"] = int(time.time())
        token["provider"] = provider
        self.secret_store.set(self._account(provider), json.dumps(token))
        self.redactor.add_secret(token.get("access_token"))
        self.redactor.add_secret(token.get("refresh_token"))
        return self.status(provider)

    def status(self, provider: str) -> dict[str, Any]:
        raw = self.secret_store.get(self._account(provider))
        if not raw:
            return {"provider": provider, "authenticated": False, "method": "oauth"}
        try:
            token = json.loads(raw)
        except ValueError:
            return {"provider": provider, "authenticated": False, "method": "oauth", "error": "stored token is invalid"}
        expires_in = token.get("expires_in")
        obtained_at = token.get("obtained_at")
        expired = False
        expires_at = None
        if isinstance(expires_in, (int, float)) and isinstance(obtained_at, (int, float)):
            expires_at = int(obtained_at + expires_in)
            expired = time.time() >= expires_at - 30
        return {
            "provider": provider,
            "authenticated": not expired,
            "method": "oauth",
            "expired": expired,
            "expires_at": expires_at,
            "has_refresh_token": isinstance(token.get("refresh_token"), str),
            "scope": token.get("scope"),
        }

    async def refresh(self, provider: str, descriptor: dict[str, Any]) -> dict[str, Any]:
        oauth = descriptor.get("auth", {}).get("oauth", {})
        if not oauth.get("configured"):
            raise PermissionError("OAuth client metadata is not configured")
        lock = self.refresh_locks.setdefault(provider, asyncio.Lock())
        async with lock:
            raw = self.secret_store.get(self._account(provider))
            if not raw:
                raise PermissionError("OAuth is not connected")
            token = json.loads(raw)
            refresh_token = token.get("refresh_token")
            if not isinstance(refresh_token, str):
                raise PermissionError("OAuth refresh token is unavailable")
            data = {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": oauth["client_id"],
            }
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.post(oauth["token_endpoint"], data=data, headers={"Accept": "application/json"})
            if response.status_code >= 400:
                raise PermissionError("OAuth token refresh failed")
            refreshed = response.json()
            if not isinstance(refreshed, dict) or not isinstance(refreshed.get("access_token"), str):
                raise ValueError("OAuth refresh response is invalid")
            token.update(refreshed)
            token["obtained_at"] = int(time.time())
            token["provider"] = provider
            self.secret_store.set(self._account(provider), json.dumps(token))
            self.redactor.add_secret(token.get("access_token"))
            self.redactor.add_secret(token.get("refresh_token"))
            return self.status(provider)

    async def revoke(self, provider: str, descriptor: dict[str, Any]) -> dict[str, Any]:
        oauth = descriptor.get("auth", {}).get("oauth", {})
        raw = self.secret_store.get(self._account(provider))
        if raw:
            try:
                token = json.loads(raw)
            except ValueError:
                token = {}
            endpoint = oauth.get("revocation_endpoint")
            access_token = token.get("access_token")
            if endpoint and isinstance(access_token, str):
                try:
                    async with httpx.AsyncClient(timeout=10) as client:
                        await client.post(
                            endpoint, data={"token": access_token, "client_id": oauth.get("client_id", "")}
                        )
                except Exception:
                    pass
        self.secret_store.delete(self._account(provider))
        return {"provider": provider, "authenticated": False, "method": "oauth", "revoked": True}


class ApiKeyManager:
    def __init__(self, secret_store: SecretStore, redactor, *, shell_env: Any | None = None) -> None:
        self.secret_store = secret_store
        self.redactor = redactor
        self.shell_env = shell_env

    def set_shell_env(self, shell_env: Any | None) -> None:
        self.shell_env = shell_env

    @staticmethod
    def _account(provider: str) -> str:
        return f"api-key:{provider}"

    async def validate_and_store(self, provider: str, api_key: str, descriptor: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("API key is required")
        api = descriptor.get("auth", {}).get("api_key", {})
        if not api.get("supported") or not api.get("validation_url"):
            raise ValueError("API key validation is not configured")
        clean = api_key.strip()
        self.redactor.add_secret(clean)
        headers = {"Accept": "application/json"}
        if provider == "openai":
            headers["Authorization"] = f"Bearer {clean}"
        elif provider == "anthropic":
            headers["x-api-key"] = clean
            headers["anthropic-version"] = "2023-06-01"
        elif provider == "google":
            headers["x-goog-api-key"] = clean
        else:
            headers["Authorization"] = f"Bearer {clean}"
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                response = await client.get(api["validation_url"], headers=headers)
        except httpx.HTTPError:
            return {"provider": provider, "valid": False, "retryable": True, "error": "provider validation unavailable"}
        if response.status_code == 200:
            self.secret_store.set(self._account(provider), clean)
            return {"provider": provider, "valid": True, "method": "api_key", "stored": True}
        if response.status_code in (401, 403):
            return {"provider": provider, "valid": False, "method": "api_key", "error": "provider rejected the key"}
        if response.status_code == 429:
            return {
                "provider": provider,
                "valid": False,
                "retryable": True,
                "error": "provider rate limited validation",
            }
        return {
            "provider": provider,
            "valid": False,
            "retryable": True,
            "error": f"provider returned {response.status_code}",
        }

    def status(self, provider: str) -> dict[str, Any]:
        stored = self.secret_store.has(self._account(provider))
        detected = (
            self.shell_env.provider_api_key(provider)
            if self.shell_env is not None and callable(getattr(self.shell_env, "provider_api_key", None))
            else None
        )
        if stored:
            result: dict[str, Any] = {
                "provider": provider,
                "authenticated": True,
                "stored": True,
                "method": "api_key",
                "source": "os-keychain",
                "env_detected": detected is not None,
            }
            if detected is not None:
                result["env_var"] = detected[0]
                result["env_source"] = detected[2]
            return result
        if detected is not None:
            env_var, _, source = detected
            return {
                "provider": provider,
                "authenticated": True,
                "stored": False,
                "method": "env",
                "env_detected": True,
                "env_var": env_var,
                "source": source,
                "env_source": source,
            }
        return {
            "provider": provider,
            "authenticated": False,
            "stored": False,
            "method": "api_key",
            "env_detected": False,
        }

    def clear(self, provider: str) -> dict[str, Any]:
        self.secret_store.delete(self._account(provider))
        return {"provider": provider, "authenticated": False, "method": "api_key", "cleared": True}
