"""In-memory fixture oracles and explicit lifecycle, without browser or network."""

from __future__ import annotations

import socket
import threading

import pytest

from benchmarks.interactive.webmcp_fixture import TOOLS, WebMCPFixture


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("fixture unit test attempted host network I/O")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


class FakeServer:
    server_address = ("127.0.0.1", 8123)

    def __init__(self, address, handler):
        assert address == ("127.0.0.1", 0)
        self.handler = handler
        self.stopped = threading.Event()
        self.closed = False

    def serve_forever(self):
        self.stopped.wait(2)

    def shutdown(self):
        self.stopped.set()

    def server_close(self):
        self.closed = True


def started():
    return WebMCPFixture(nonce="owned-nonce").start(server_factory=FakeServer)


def ready(fixture):
    status, result = fixture.dispatch("POST", "/ready", {"nonce": fixture.nonce, "tools": [t["name"] for t in TOOLS]})
    assert status == 200 and result == {"ready": True}


def invoke(fixture, tool="webmcp_echo", arguments=None):
    if arguments is None:
        arguments = {"nonce": fixture.nonce, "text": "owned text"}
    return fixture.dispatch("POST", "/invoke", {"tool": tool, "arguments": arguments})


def test_import_and_construction_are_inert_and_nonces_unique():
    first, second = WebMCPFixture(), WebMCPFixture()
    assert first.nonce != second.nonce
    assert first.snapshot() == {"ready": False, "readiness": [], "invocations": [], "failures": []}
    assert not first.catalog_valid([])
    first.close()
    second.close()


def test_explicit_lifecycle_is_idempotent_and_no_restart():
    fixture = started()
    assert fixture.origin == "http://127.0.0.1:8123"
    assert fixture.url == fixture.origin + "/"
    server = fixture._server
    assert server is not None
    fixture.close()
    fixture.close()
    assert server.closed
    with pytest.raises(RuntimeError, match="already_started"):
        fixture.start(server_factory=FakeServer)


def test_context_manager_always_closes(monkeypatch):
    monkeypatch.setattr("benchmarks.interactive.webmcp_fixture.ThreadingHTTPServer", FakeServer)
    fixture = WebMCPFixture("context")
    with pytest.raises(ValueError), fixture:
        server = fixture._server
        raise ValueError("test")
    assert server is not None and server.closed


def test_html_uses_native_registration_ready_barrier_and_post_execution():
    fixture = WebMCPFixture('quote"</script>\n')
    status, html = fixture.dispatch("GET", "/")
    assert status == 200
    assert "await mc.registerTool" in html
    assert "webmcpFixtureReady" in html
    assert "fetch('/invoke'" in html
    assert "fetch('/ready'" in html
    assert "return await response.json()" in html
    assert "document.modelContext" in html
    assert "navigator.modelContext" not in html
    assert "window.open" not in html
    assert html.count("</script>") == 1
    assert "\\u003c/script>" in html


def test_catalog_has_exact_native_seven_fields_and_origin():
    fixture = started()
    try:
        catalog = fixture.expected_catalog()
        assert len(catalog) == 2
        for row, tool in zip(catalog, TOOLS, strict=True):
            assert set(row) == {"name", "description", "inputSchema", "title", "origin", "outputSchema", "annotations"}
            assert row == dict(tool, title="", origin=fixture.origin, outputSchema=None, annotations=None)
        assert not fixture.catalog_valid(catalog)
        ready(fixture)
        assert fixture.catalog_valid(catalog)
        assert fixture.catalog_valid(list(reversed(catalog)))
    finally:
        fixture.close()


@pytest.mark.parametrize(
    "mutation", ["duplicate", "wrong_name", "wrong_schema", "wrong_origin", "extra", "missing", "wrong_null"]
)
def test_changed_catalog_is_rejected(mutation):
    fixture = started()
    try:
        ready(fixture)
        catalog = fixture.expected_catalog()
        if mutation == "duplicate":
            catalog[1] = dict(catalog[0])
        elif mutation == "wrong_name":
            catalog[0]["name"] = "foreign"
        elif mutation == "wrong_schema":
            catalog[0]["inputSchema"] = {}
        elif mutation == "wrong_origin":
            catalog[0]["origin"] = "https://foreign.test"
        elif mutation == "extra":
            catalog.append(dict(catalog[0]))
        elif mutation == "missing":
            catalog.pop()
        else:
            catalog[0]["annotations"] = {}
        assert not fixture.catalog_valid(catalog)
    finally:
        fixture.close()


@pytest.mark.parametrize(
    "tool,arguments,extra",
    [
        ("webmcp_echo", {"nonce": "owned-nonce", "text": "exact"}, {"text": "exact"}),
        ("webmcp_sum", {"nonce": "owned-nonce", "left": 17, "right": 25}, {"sum": 42}),
    ],
)
def test_controller_computes_exact_nonce_count_and_result(tool, arguments, extra):
    fixture = started()
    try:
        ready(fixture)
        catalog = fixture.expected_catalog()
        status, result = invoke(fixture, tool, arguments)
        assert status == 200 and result == dict(extra, nonce=fixture.nonce, count=1)
        assert fixture.invocation_valid(catalog, result, tool=tool, arguments=arguments)
        assert not fixture.catalog_valid(catalog), "discovery alone must not invoke a tool"
        assert not fixture.invocation_valid(catalog, dict(result, count=True), tool=tool, arguments=arguments)
        invoke(fixture, tool, arguments)
        assert not fixture.invocation_valid(catalog, result, tool=tool, arguments=arguments)
    finally:
        fixture.close()


@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("foreign", {"nonce": "owned-nonce", "text": "exact"}),
        ("webmcp_echo", {"nonce": "wrong", "text": "exact"}),
        ("webmcp_echo", {"nonce": "owned-nonce", "text": "exact", "extra": 1}),
        ("webmcp_sum", {"nonce": "owned-nonce", "left": True, "right": 1}),
        ("webmcp_sum", {"nonce": "owned-nonce", "left": 1.0, "right": 1}),
    ],
)
def test_rejected_invocations_are_retained_and_poison_oracle(tool, arguments):
    fixture = started()
    try:
        ready(fixture)
        status, _ = invoke(fixture, tool, arguments)
        assert status == 400
        assert len(fixture.snapshot()["invocations"]) == 1
        _, result = invoke(fixture)
        assert not fixture.invocation_valid(
            fixture.expected_catalog(),
            result,
            tool="webmcp_echo",
            arguments={"nonce": fixture.nonce, "text": "owned text"},
        )
    finally:
        fixture.close()


def test_readiness_duplicate_wrong_nonce_and_pre_ready_invocation_fail():
    for payload in (
        {"nonce": "foreign", "tools": [t["name"] for t in TOOLS]},
        {"nonce": "owned-nonce", "tools": [TOOLS[0]["name"]] * 2},
    ):
        fixture = started()
        try:
            assert fixture.dispatch("POST", "/ready", payload)[0] == 400
            assert not fixture.snapshot()["ready"]
        finally:
            fixture.close()
    fixture = started()
    try:
        assert invoke(fixture)[0] == 400
        ready(fixture)
        assert not fixture.catalog_valid(fixture.expected_catalog())
        assert (
            fixture.dispatch("POST", "/ready", {"nonce": fixture.nonce, "tools": [t["name"] for t in TOOLS]})[0] == 400
        )
    finally:
        fixture.close()


def test_instance_state_and_returned_snapshots_are_isolated():
    first, second = started(), started()
    try:
        ready(first)
        snapshot = first.snapshot()
        snapshot["readiness"].clear()
        assert len(first.snapshot()["readiness"]) == 1
        assert second.snapshot()["readiness"] == []
        catalog = first.expected_catalog()
        catalog[0]["inputSchema"].clear()
        assert first.expected_catalog()[0]["inputSchema"]
        assert TOOLS[0]["inputSchema"]
    finally:
        first.close()
        second.close()


def test_incomplete_http_invocation_is_retained_as_failure():
    import io
    from email.message import Message
    from typing import Any

    fixture = started()
    try:
        ready(fixture)
        handler: Any = object.__new__(fixture._handler())
        handler.path = "/invoke"
        handler.headers = Message()
        handler.rfile = io.BytesIO(b"")
        replies = []
        handler._respond = lambda status, value: replies.append((status, value))
        handler.do_POST()
        assert replies[0][0] == 400
        assert fixture.snapshot()["failures"], "a rejected HTTP invocation must not disappear"
        _, result = invoke(fixture)
        assert not fixture.invocation_valid(
            fixture.expected_catalog(),
            result,
            tool="webmcp_echo",
            arguments={"nonce": fixture.nonce, "text": "owned text"},
        )
    finally:
        fixture.close()


def test_wrong_return_nonce_or_tool_cannot_satisfy_oracle():
    fixture = started()
    try:
        ready(fixture)
        _, result = invoke(fixture)
        arguments = {"nonce": fixture.nonce, "text": "owned text"}
        assert not fixture.invocation_valid(
            fixture.expected_catalog(), dict(result, nonce="foreign"), tool="webmcp_echo", arguments=arguments
        )
        assert not fixture.invocation_valid(fixture.expected_catalog(), result, tool="webmcp_sum", arguments=arguments)
    finally:
        fixture.close()
