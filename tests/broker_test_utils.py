import asyncio
import json
import socket

import websockets

from openbrowser.broker.server import BrokerServer


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class MemorySecretStore:
    def __init__(self):
        self.data = {}

    def set(self, account, value):
        self.data[account] = value

    def get(self, account):
        return self.data.get(account)

    def delete(self, account):
        return self.data.pop(account, None) is not None

    def has(self, account):
        return account in self.data


async def start_broker(tmp_path, **overrides):
    port = free_port()
    secret = "test-pairing-secret"
    server = BrokerServer(
        data_dir=tmp_path / "broker-data",
        host="127.0.0.1",
        port=port,
        extension_id="testextension",
        pairing_secret=secret,
        secret_store=MemorySecretStore(),
        skill_target_roots=overrides.pop("skill_target_roots", None),
        provider_config=overrides.pop("provider_config", None),
        auto_import=overrides.pop("auto_import", False),
        import_home=overrides.pop("import_home", tmp_path / "home"),
        discover_local_harnesses=overrides.pop("discover_local_harnesses", False),
        harness_home=overrides.pop("harness_home", tmp_path / "home"),
        harness_executables=overrides.pop("harness_executables", None),
        **overrides,
    )
    task = asyncio.create_task(server.run())
    for _ in range(200):
        try:
            ws = await websockets.connect(
                f"ws://127.0.0.1:{port}",
                additional_headers={"Origin": "chrome-extension://testextension"},
                open_timeout=0.2,
            )
            await ws.close()
            break
        except Exception:
            await asyncio.sleep(0.02)
    else:
        raise RuntimeError("broker did not start")
    return server, task, port, secret


async def stop_broker(server, task):
    server.shutdown_event.set()
    await asyncio.wait_for(task, timeout=10)


async def connect(port):
    return await websockets.connect(
        f"ws://127.0.0.1:{port}",
        additional_headers={"Origin": "chrome-extension://testextension"},
        max_size=8 * 1024 * 1024,
    )


async def rpc(ws, message_type, payload=None, request_id=None):
    request_id = request_id or message_type
    await ws.send(json.dumps({"v": 1, "type": message_type, "id": request_id, "payload": payload or {}}))
    while True:
        message = json.loads(await ws.recv())
        if message.get("id") == request_id:
            return message


async def pair(ws, secret="test-pairing-secret"):
    response = await rpc(ws, "pair", {"secret": secret}, "pair")
    assert response["type"] == "pair.ok", response
    return response["payload"]
