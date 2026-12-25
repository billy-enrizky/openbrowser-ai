import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from broker_test_utils import MemorySecretStore
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from openbrowser.broker.auth import ApiKeyManager, OAuthManager
from openbrowser.broker.redaction import Redactor


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/models":
            body = b'{"data": []}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/jwks":
            body = json.dumps(getattr(self.server, "jwks", {"keys": []})).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/authorize"):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.path == "/token":
            payload = {"access_token": "access-test", "refresh_token": "refresh-test", "expires_in": 3600}
            id_token = getattr(self.server, "id_token", None)
            if id_token:
                payload["id_token"] = id_token
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def make_oidc(server, nonce="nonce-test", issuer="https://issuer.test", key=None):
    key = key or rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update({"kid": "test-key", "use": "sig", "alg": "RS256"})
    server.jwks = {"keys": [jwk]}
    now = int(time.time())
    token = jwt.encode(
        {"iss": issuer, "aud": "public-client", "iat": now, "exp": now + 600, "nonce": nonce},
        key,
        algorithm="RS256",
        headers={"kid": "test-key"},
    )
    return key, token


@pytest.mark.asyncio
async def test_api_key_validation_stores_in_secret_store(server):
    store = MemorySecretStore()
    redactor = Redactor()
    manager = ApiKeyManager(store, redactor)
    descriptor = {
        "auth": {
            "api_key": {"supported": True, "validation_url": f"http://127.0.0.1:{server.server_address[1]}/models"}
        }
    }
    result = await manager.validate_and_store("openai", "sk-test-secret-value", descriptor)
    assert result["valid"] is True
    assert store.get("api-key:openai") == "sk-test-secret-value"
    assert manager.status("openai")["authenticated"] is True
    assert "sk-test-secret-value" not in redactor.text("sk-test-secret-value")


@pytest.mark.asyncio
async def test_oauth_pkce_state_and_token_exchange(server):
    store = MemorySecretStore()
    redactor = Redactor()
    manager = OAuthManager(store, redactor)
    port = server.server_address[1]
    descriptor = {
        "auth": {
            "oauth": {
                "supported": True,
                "configured": True,
                "client_id": "public-client",
                "authorization_endpoint": f"http://127.0.0.1:{port}/authorize",
                "token_endpoint": f"http://127.0.0.1:{port}/token",
                "redirect_uri": "https://testextension.chromiumapp.org/oauth/callback",
                "scopes": ["openid"],
            }
        }
    }
    started = manager.start("openai", descriptor)
    assert "code_challenge_method=S256" in started["authorization_url"]
    assert "client_secret" not in started["authorization_url"]
    callback = f"{descriptor['auth']['oauth']['redirect_uri']}?code=test-code&state={started['state']}"
    status = await manager.complete("openai", callback, descriptor)
    assert status["authenticated"] is True
    assert store.get("oauth:openai:tokens")
    with pytest.raises(ValueError):
        await manager.complete("openai", callback, descriptor)


@pytest.mark.asyncio
async def test_oauth_oidc_signature_nonce_and_redirect_validation(server):
    from urllib.parse import parse_qs, urlparse

    store = MemorySecretStore()
    manager = OAuthManager(store, Redactor())
    port = server.server_address[1]
    issuer = "https://issuer.test"
    descriptor = {
        "auth": {
            "oauth": {
                "supported": True,
                "configured": True,
                "client_id": "public-client",
                "authorization_endpoint": f"http://127.0.0.1:{port}/authorize",
                "token_endpoint": f"http://127.0.0.1:{port}/token",
                "redirect_uri": "https://testextension.chromiumapp.org/oauth/callback",
                "scopes": ["openid"],
                "issuer": issuer,
                "jwks_uri": f"http://127.0.0.1:{port}/jwks",
            }
        }
    }
    signing_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    started = manager.start("openai", descriptor)
    nonce = parse_qs(urlparse(started["authorization_url"]).query)["nonce"][0]
    _, server.id_token = make_oidc(server, nonce=nonce, issuer=issuer, key=signing_key)
    callback = f"{descriptor['auth']['oauth']['redirect_uri']}?code=test-code&state={started['state']}"
    status = await manager.complete("openai", callback, descriptor)
    assert status["authenticated"] is True

    started2 = manager.start("openai", descriptor)
    _, server.id_token = make_oidc(server, nonce="wrong-nonce", issuer=issuer, key=signing_key)
    callback2 = f"{descriptor['auth']['oauth']['redirect_uri']}?code=test-code&state={started2['state']}"
    with pytest.raises(ValueError, match="nonce"):
        await manager.complete("openai", callback2, descriptor)

    started3 = manager.start("openai", descriptor)
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _, server.id_token = make_oidc(
        server, nonce=parse_qs(urlparse(started3["authorization_url"]).query)["nonce"][0], issuer=issuer, key=other_key
    )
    callback3 = f"{descriptor['auth']['oauth']['redirect_uri']}?code=test-code&state={started3['state']}"
    with pytest.raises(ValueError, match="ID token validation failed"):
        await manager.complete("openai", callback3, descriptor)

    started4 = manager.start("openai", descriptor)
    server.id_token = None
    bad_callback = f"https://testextension.chromiumapp.org/evil?code=test-code&state={started4['state']}"
    with pytest.raises(ValueError, match="redirect"):
        await manager.complete("openai", bad_callback, descriptor)

    started5 = manager.start("openai", descriptor)
    _, server.id_token = make_oidc(
        server,
        nonce=parse_qs(urlparse(started5["authorization_url"]).query)["nonce"][0],
        issuer=issuer,
        key=signing_key,
    )
    no_jwks = json.loads(json.dumps(descriptor))
    del no_jwks["auth"]["oauth"]["jwks_uri"]
    callback5 = f"{no_jwks['auth']['oauth']['redirect_uri']}?code=test-code&state={started5['state']}"
    with pytest.raises(ValueError, match="JWKS"):
        await manager.complete("openai", callback5, no_jwks)


def test_secret_stores_reject_control_characters(tmp_path, monkeypatch):
    from openbrowser.broker.secrets import FileSecretStore, MacOSKeychainStore

    calls = []

    class Result:
        returncode = 0
        stdout = ""

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return Result()

    monkeypatch.setattr("openbrowser.broker.secrets.subprocess.run", fake_run)
    keychain = MacOSKeychainStore()
    with pytest.raises(ValueError, match="control characters"):
        keychain.set("account", "bad\nvalue")
    with pytest.raises(ValueError, match="control characters"):
        keychain.set("bad\raccount", "value")
    keychain.set("account", "safe-value")
    assert calls[-1][0] == ["security", "-i"]
    assert "add-generic-password" in calls[-1][1]["input"]
    assert "safe-value" in calls[-1][1]["input"]

    files = FileSecretStore(tmp_path / "secrets")
    with pytest.raises(ValueError, match="control characters"):
        files.set("account", "bad\nvalue")
    files.set("account", "safe-value")
    assert files.get("account") == "safe-value"


def test_oauth_callback_requires_exact_redirect_query_and_unique_parameters():
    from openbrowser.broker.auth import OAuthManager

    validate = OAuthManager._validate_callback_url
    redirect = "https://extension.chromiumapp.org/callback?tenant=alpha"
    assert validate(f"{redirect}&code=c&state=s", redirect) == {"tenant": "alpha", "code": "c", "state": "s"}
    with pytest.raises(ValueError, match="duplicate"):
        validate(f"{redirect}&code=c&state=s&state=again", redirect)
    with pytest.raises(ValueError, match="redirect URI mismatch"):
        validate(f"{redirect}&code=c&state=s&extra=1", redirect)
    with pytest.raises(ValueError, match="redirect URI mismatch"):
        validate("https://extension.chromiumapp.org/callback?tenant=beta&code=c&state=s", redirect)
