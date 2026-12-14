"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { parseToken, readToken, withAuthToken } = require("./auth.js");

const NOW = 1_800_000_000_000;

test("parseToken returns a non-expired id token", () => {
  const raw = JSON.stringify({ idToken: "jwt-value", expiresAt: NOW + 120_000 });
  assert.equal(parseToken(raw, NOW), "jwt-value");
});

test("parseToken rejects missing, malformed, and expired tokens", () => {
  assert.equal(parseToken(null, NOW), null);
  assert.equal(parseToken("not-json", NOW), null);
  assert.equal(parseToken(JSON.stringify({ idToken: "", expiresAt: NOW + 120_000 }), NOW), null);
  assert.equal(parseToken(JSON.stringify({ idToken: "jwt", expiresAt: NOW + 30_000 }), NOW), null);
});

test("readToken reads the frontend storage key", () => {
  const storage = { getItem: () => JSON.stringify({ idToken: "stored", expiresAt: NOW + 120_000 }) };
  assert.equal(readToken(storage), "stored");
  assert.equal(readToken({ getItem: () => null }), null);
});

test("withAuthToken adds or preserves the token query parameter", () => {
  const base = "ws://localhost:8000/ws/extension";
  const withToken = withAuthToken(base, "jwt-value");
  assert.equal(new URL(withToken).searchParams.get("token"), "jwt-value");
  const serialized = JSON.stringify(withToken);
  assert.match(serialized, /token=jwt-value/);

  const existing = withAuthToken("ws://localhost:8000/ws/extension?debug=1", "jwt-value");
  assert.equal(new URL(existing).searchParams.get("debug"), "1");
  assert.equal(new URL(existing).searchParams.get("token"), "jwt-value");

  assert.equal(withAuthToken(base, null), base);
});
