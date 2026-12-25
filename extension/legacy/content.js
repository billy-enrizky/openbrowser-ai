/**
 * OpenBrowser Content Script
 *
 * Runs on OpenBrowser frontend pages. Discovers the backend WebSocket URL
 * from a <meta> tag or derives it from the current page URL, reads the
 * frontend Cognito id token when auth is enabled, and relays both to the
 * background service worker.
 */

(function () {
  "use strict";

  let lastSentUrl = null;
  let lastSentToken = null;

  /**
   * Read the WebSocket URL from the page meta tag.
   *
   * Returns null if the meta tag is not found -- this means the page is
   * not an OpenBrowser frontend and we should NOT send a URL to the
   * background worker (avoids overriding a correct URL with a wrong guess).
   */
  function resolveBackendUrl() {
    const meta = document.querySelector('meta[name="openbrowser-ws-url"]');
    if (meta && meta.content) {
      return meta.content.trim();
    }
    return null;
  }

  function resolveAuthToken() {
    const auth = globalThis.OpenBrowserExtensionAuth;
    if (!auth) return null;
    try {
      return auth.readToken() || null;
    } catch (_error) {
      return null;
    }
  }

  /**
   * Send the backend URL and current id token to the background worker when
   * either changes. The background worker appends the token to the WebSocket
   * URL; it never stores the token in extension storage.
   */
  function sendBackendConfig() {
    const url = resolveBackendUrl();
    if (!url) {
      return;
    }
    const token = resolveAuthToken();
    if (url === lastSentUrl && token === lastSentToken) {
      return;
    }
    lastSentUrl = url;
    lastSentToken = token;

    chrome.runtime.sendMessage(
      { type: "set_backend_config", url: url, token: token },
      function (_response) {
        // Suppress errors when the background script is not ready
        if (chrome.runtime.lastError) {
          // Will retry on the next interval tick
          lastSentUrl = null;
          lastSentToken = null;
        }
      }
    );
  }

  // Send on initial load
  sendBackendConfig();

  // Poll every 5 seconds to detect SPA navigation, token refresh, or meta changes
  setInterval(sendBackendConfig, 5000);
})();
