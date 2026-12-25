import json
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from broker_test_utils import MemorySecretStore

from openbrowser.broker.connectors import ConnectorStore
from openbrowser.broker.redaction import Redactor
from openbrowser.broker.store import SCHEMA_VERSION


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/unreachable")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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


@pytest.mark.asyncio
async def test_webhook_secret_is_not_written_to_config_and_is_redacted(tmp_path):
    secrets = MemorySecretStore()
    redactor = Redactor()
    store = ConnectorStore(tmp_path / "connectors.json", secrets, redactor)
    secret = "webhook-secret-value"
    result = await store.configure(
        {"connector_id": "webhooks", "webhook_url": "http://127.0.0.1:8765/hook", "secret": secret}
    )
    assert result["configured"] is True
    assert secrets.get("connector:webhooks:credential") == secret
    assert secret not in (tmp_path / "connectors.json").read_text()
    assert secret not in redactor.text(secret)


@pytest.mark.asyncio
async def test_webhook_does_not_follow_redirects(tmp_path, server):
    secrets = MemorySecretStore()
    store = ConnectorStore(tmp_path / "connectors.json", secrets, Redactor())
    port = server.server_address[1]
    await store.configure({"connector_id": "webhooks", "webhook_url": f"http://127.0.0.1:{port}/redirect"})
    result = await store.test_webhook()
    assert result == {"delivered": False, "status": 302}


@pytest.mark.asyncio
async def test_webhook_rejects_private_dns_for_non_loopback(tmp_path, monkeypatch):
    secrets = MemorySecretStore()
    store = ConnectorStore(tmp_path / "connectors.json", secrets, Redactor(), allow_remote_webhooks=True)
    await store.configure({"connector_id": "webhooks", "webhook_url": "https://example.test/hook"})

    def fake_getaddrinfo(host, port, type=0):
        return [(2, 1, 6, "", ("10.0.0.8", port))]

    monkeypatch.setattr("openbrowser.broker.connectors.socket.getaddrinfo", fake_getaddrinfo)
    with pytest.raises(PermissionError, match="non-public"):
        await store.test_webhook()


@pytest.mark.asyncio
async def test_remote_webhooks_are_disabled_by_default(tmp_path):
    store = ConnectorStore(tmp_path / "connectors.json", MemorySecretStore(), Redactor())
    with pytest.raises(PermissionError, match="remote webhooks are disabled"):
        await store.configure({"connector_id": "webhooks", "webhook_url": "https://example.test/hook"})


def test_seeded_remote_https_webhook_is_refused_at_config_load(tmp_path):
    path = tmp_path / "connectors.json"
    path.write_text(json.dumps({"webhooks": {"url": "https://example.test/hook", "verified": True}}))
    with pytest.raises(PermissionError, match="remote webhooks are disabled"):
        ConnectorStore(path, MemorySecretStore(), Redactor())


def test_seeded_non_loopback_http_webhook_is_refused_at_config_load(tmp_path):
    path = tmp_path / "connectors.json"
    path.write_text(json.dumps({"webhooks": {"url": "http://10.0.0.8/hook", "verified": True}}))
    with pytest.raises(ValueError, match="plain HTTP"):
        ConnectorStore(path, MemorySecretStore(), Redactor())


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8765/hook",
        "http://localhost:8765/hook",
        "http://[::1]:8765/hook",
    ],
)
def test_seeded_loopback_http_webhook_is_preserved_at_config_load(tmp_path, url):
    path = tmp_path / "connectors.json"
    path.write_text(json.dumps({"webhooks": {"url": url, "verified": False}}))
    store = ConnectorStore(path, MemorySecretStore(), Redactor())
    assert store.config["webhooks"]["url"] == url


@pytest.mark.asyncio
async def test_delivery_rechecks_remote_webhook_policy(tmp_path):
    path = tmp_path / "connectors.json"
    store = ConnectorStore(path, MemorySecretStore(), Redactor(), allow_remote_webhooks=True)
    await store.configure({"connector_id": "webhooks", "webhook_url": "https://example.test/hook"})
    store.allow_remote_webhooks = False
    with pytest.raises(PermissionError, match="remote webhooks are disabled"):
        await store.test_webhook()


def test_connector_state_is_versioned_0600_and_migrates_legacy_dict(tmp_path):
    path = tmp_path / "connectors.json"
    path.write_text(json.dumps({"webhooks": {"url": "http://127.0.0.1:9/hook", "verified": False}}))
    store = ConnectorStore(path, MemorySecretStore(), Redactor())
    store._save()

    raw = json.loads(path.read_text())
    assert raw["schema_version"] == SCHEMA_VERSION
    assert isinstance(raw["data"], dict)
    assert raw["data"]["webhooks"]["url"] == "http://127.0.0.1:9/hook"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not (tmp_path / "connectors.json.tmp").exists()


def test_connector_future_state_schema_is_rejected(tmp_path):
    path = tmp_path / "connectors.json"
    path.write_text(json.dumps({"schema_version": SCHEMA_VERSION + 1, "data": {}}))
    with pytest.raises(RuntimeError, match="unsupported state schema"):
        ConnectorStore(path, MemorySecretStore(), Redactor())


def test_legacy_inline_connector_secrets_are_not_repersisted(tmp_path):
    path = tmp_path / "connectors.json"
    secret = "legacy-inline-secret"
    path.write_text(json.dumps({"webhooks": {"url": "http://127.0.0.1:9/hook", "secret": secret, "token": secret}}))
    store = ConnectorStore(path, MemorySecretStore(), Redactor())
    assert "secret" not in store.config["webhooks"]
    assert "token" not in store.config["webhooks"]

    store._save()
    assert secret not in path.read_text()
