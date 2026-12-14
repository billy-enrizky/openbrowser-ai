(function (root) {
  "use strict";

  const STORAGE_KEY = "openbrowser.auth.tokens";
  const EXPIRY_SKEW_MS = 60000;

  function parseToken(raw, now) {
    if (!raw) return null;
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (_error) {
      return null;
    }
    if (!parsed || typeof parsed.idToken !== "string" || !parsed.idToken) return null;
    if (typeof parsed.expiresAt !== "number") return null;
    const current = typeof now === "number" ? now : Date.now();
    if (parsed.expiresAt <= current + EXPIRY_SKEW_MS) return null;
    return parsed.idToken;
  }

  function readToken(storage) {
    const target = storage || root.localStorage;
    if (!target) return null;
    try {
      return parseToken(target.getItem(STORAGE_KEY));
    } catch (_error) {
      return null;
    }
  }

  function withAuthToken(url, token) {
    if (!token) return url;
    try {
      const parsed = new URL(url);
      parsed.searchParams.set("token", token);
      return parsed.toString();
    } catch (_error) {
      return url;
    }
  }

  const api = { STORAGE_KEY, EXPIRY_SKEW_MS, parseToken, readToken, withAuthToken };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.OpenBrowserExtensionAuth = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
