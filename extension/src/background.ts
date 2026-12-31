import { nativeHostFailure } from "./lib/native-host";
import { clampWindow, pageTextExpression, windowOfText } from "./lib/page-text";
import {
  createTabScopeGrant,
  PAGE_SNAPSHOT_TEXT_LIMIT,
  PAGE_SNAPSHOT_TITLE_LIMIT,
  tabMatchesScopeGrant,
  type BrowserScopeGrant,
} from "./lib/chrome";

interface DebuggerGrant extends BrowserScopeGrant {
  attachedAt: number;
}

const DEBUGGER_CAPTURE_TTL_MS = 30_000;
const NATIVE_HOST_NAME = "com.openbrowser.broker";
const NATIVE_BOOTSTRAP_TIMEOUT_MS = 10_000;
const grants = new Map<number, DebuggerGrant>();
const captureTimers = new Map<number, ReturnType<typeof setTimeout>>();
const attaching = new Set<number>();
const attachCancelled = new Set<number>();
let debuggerQueue: Promise<void> = Promise.resolve();
let inFlightNativeBootstrap: Promise<Record<string, unknown>> | null = null;

const PAGE_SNAPSHOT_EXPRESSION = `(() => {
  const limit = ${PAGE_SNAPSHOT_TEXT_LIMIT};
  const titleLimit = ${PAGE_SNAPSHOT_TITLE_LIMIT};
  const body = document.body;
  const raw = String(body ? (body.innerText || body.textContent || "") : "").replace(/\\u0000/g, "");
  const windowText = raw.slice(0, limit * 2);
  const chars = Array.from(windowText);
  const truncated = raw.length > windowText.length || chars.length > limit;
  const title = String(document.title || "").replace(/\\u0000/g, "");
  const titleChars = Array.from(title.slice(0, titleLimit * 2));
  return {
    title: titleChars.slice(0, titleLimit).join(""),
    text: chars.slice(0, limit).join(""),
    truncated,
  };
})()`;

function clipPageData(value: unknown, limit: number): { text: string; truncated: boolean } {
  if (typeof value !== "string") return { text: "", truncated: false };
  const clean = value.split("\u0000").join("");
  const chars = Array.from(clean);
  if (chars.length <= limit) return { text: clean, truncated: false };
  return { text: chars.slice(0, limit).join(""), truncated: true };
}

function ensureRuntimeViaNativeHost(preferredUrl?: string): Promise<Record<string, unknown>> {
  if (inFlightNativeBootstrap) return inFlightNativeBootstrap;
  const run = new Promise<Record<string, unknown>>((resolve) => {
    if (typeof chrome === "undefined" || typeof chrome.runtime?.sendNativeMessage !== "function") {
      resolve({ ok: false, error: "Chrome native messaging API is unavailable." });
      return;
    }
    let settled = false;
    const finish = (result: Record<string, unknown>) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(result);
    };
    const timer = setTimeout(() => {
      finish({ ok: false, error: "OpenBrowser did not start in time." });
    }, NATIVE_BOOTSTRAP_TIMEOUT_MS);

    const requestPayload: Record<string, unknown> = {
      extension_id: chrome.runtime.id,
    };
    if (typeof preferredUrl === "string" && preferredUrl.trim()) {
      requestPayload.url = preferredUrl.trim();
    }
    try {
      chrome.runtime.sendNativeMessage(
        NATIVE_HOST_NAME,
        {
          v: 1,
          type: "native.ensure_runtime",
          id: crypto.randomUUID(),
          payload: requestPayload,
        },
        (reply: any) => {
          const lastError = chrome.runtime.lastError;
          if (lastError) {
            finish(nativeHostFailure(lastError.message));
            return;
          }
          if (!reply || typeof reply !== "object") {
            finish({ ok: false, error: "Native host returned an empty response." });
            return;
          }
          if (reply.type === "native.ensure_runtime.ok" && reply.payload && typeof reply.payload === "object") {
            finish({ ok: true, ...reply.payload });
            return;
          }
          if (reply.ok === true && typeof reply.url === "string" && typeof reply.pairing_code === "string") {
            finish(reply as Record<string, unknown>);
            return;
          }
          finish({ ok: false, code: reply.code, error: String(reply.error || "OpenBrowser could not start.") });
        },
      );
    } catch (error) {
      finish({ ok: false, error: error instanceof Error ? error.message : "Native messaging call failed." });
    }
  }).finally(() => {
    if (inFlightNativeBootstrap === run) inFlightNativeBootstrap = null;
  });
  inFlightNativeBootstrap = run;
  return run;
}

function serializeDebugger<T>(operation: () => Promise<T>): Promise<T> {
  const result = debuggerQueue.then(operation, operation);
  debuggerQueue = result.then(() => undefined, () => undefined);
  return result;
}

function clearCaptureTimer(tabId: number): void {
  const timer = captureTimers.get(tabId);
  if (timer !== undefined) clearTimeout(timer);
  captureTimers.delete(tabId);
}

function scheduleCaptureExpiry(tabId: number): void {
  clearCaptureTimer(tabId);
  const timer = setTimeout(() => {
    captureTimers.delete(tabId);
    void serializeDebugger(async () => {
      if (!grants.has(tabId)) return;
      await detachUnlocked(tabId);
    });
  }, DEBUGGER_CAPTURE_TTL_MS);
  captureTimers.set(tabId, timer);
}

function workspaceUrl() {
  return chrome.runtime.getURL("workspace.html");
}

async function openWorkspace() {
  const url = workspaceUrl();
  const existing = await chrome.tabs.query({ url: `${url}*` });
  const tab = existing[0];
  if (tab?.id !== undefined) {
    await chrome.tabs.update(tab.id, { active: true });
    if (tab.windowId !== undefined) await chrome.windows.update(tab.windowId, { focused: true });
    void chrome.runtime.sendMessage({ type: "workspace.autoconnect" }).catch(() => undefined);
    return;
  }
  await chrome.tabs.create({ url, active: true });
}

function trustedExtensionPage(sender: chrome.runtime.MessageSender): boolean {
  return sender.id === chrome.runtime.id && typeof sender.url === "string" && sender.url.startsWith(chrome.runtime.getURL(""));
}

function validatedTabGrant(tab: chrome.tabs.Tab, message: Record<string, unknown>): BrowserScopeGrant | null {
  if (tab.id === undefined || tab.windowId === undefined) return null;
  const current = createTabScopeGrant(tab);
  if (!current) return null;
  if (Number(message.windowId) !== current.window_id) return null;
  if (message.origin !== current.origin) return null;
  const messageDocumentId = typeof message.documentId === "string" && message.documentId ? message.documentId : null;
  if (current.document_id !== null) {
    if (messageDocumentId !== current.document_id) return null;
  } else if (messageDocumentId !== null) {
    return null;
  } else if (typeof message.url !== "string" || message.url !== current.url) {
    return null;
  }
  return current;
}

async function detachUnlocked(tabId: number): Promise<boolean> {
  clearCaptureTimer(tabId);
  grants.delete(tabId);
  try {
    if (!chrome.debugger?.detach) return false;
    await chrome.debugger.detach({ tabId });
    return true;
  } catch {
    return false;
  }
}

function detachTracked(tabId: number): Promise<boolean> {
  return serializeDebugger(() => detachUnlocked(tabId));
}

async function reconcileDebuggerTargets(): Promise<void> {
  if (!chrome.debugger?.getTargets) return;
  const targets = await chrome.debugger.getTargets();
  await Promise.all(
    targets
      .filter((target) => target.attached && Number.isInteger(target.tabId) && !grants.has(target.tabId!))
      .map((target) => detachTracked(target.tabId!)),
  );
}

chrome.runtime.onInstalled.addListener((details) => {
  void chrome.storage.local.set({
    "openbrowser.broker.url": "ws://127.0.0.1:8765",
    "openbrowser.starPromptDismissed": false,
  });
  if (details?.reason === "install") void openWorkspace();
});

chrome.action.onClicked.addListener(() => {
  void openWorkspace();
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!trustedExtensionPage(sender)) return false;
  if (message?.type === "open-workspace") {
    void openWorkspace().then(() => sendResponse({ ok: true }));
    return true;
  }
  if (message?.type === "native.ensure_runtime") {
    const preferredUrl = typeof message.url === "string" ? message.url : undefined;
    void ensureRuntimeViaNativeHost(preferredUrl).then((result) => sendResponse(result));
    return true;
  }
  if (message?.type === "debugger.attach") {
    void serializeDebugger(async () => {
      const tabId = Number(message.tabId);
      let tracking = false;
      try {
        if (message.consent !== true) throw new Error("Explicit tab consent is required.");
        if (!Number.isInteger(tabId)) throw new Error("Tab not found.");
        attaching.add(tabId);
        attachCancelled.delete(tabId);
        tracking = true;
        const tab = await chrome.tabs.get(tabId);
        const expected = validatedTabGrant(tab, message);
        if (!expected) throw new Error("Tab changed before debugger attachment. Refresh tabs and include it again.");
        const existing = grants.get(tabId);
        if (existing && tabMatchesScopeGrant(tab, existing)) {
          scheduleCaptureExpiry(tabId);
          sendResponse({ ok: true, alreadyAttached: true });
          return;
        }
        if (existing) await detachUnlocked(tabId);
        for (const otherTabId of Array.from(grants.keys())) {
          if (otherTabId !== tabId) await detachUnlocked(otherTabId);
        }
        if (!chrome.debugger?.attach) throw new Error("Debugger permission is not granted.");
        const granted = chrome.permissions?.contains
          ? await chrome.permissions.contains({ permissions: ["debugger"] })
          : false;
        if (!granted) throw new Error("Debugger permission is not granted. Include the tab again and retry Capture from the workspace.");
        const current = await chrome.tabs.get(tabId);
        if (!tabMatchesScopeGrant(current, expected)) {
          throw new Error("Tab changed before debugger attachment. Refresh tabs and include it again.");
        }
        await chrome.debugger.attach({ tabId }, "1.3");
        let afterAttach: chrome.tabs.Tab;
        try {
          afterAttach = await chrome.tabs.get(tabId);
        } catch (error) {
          await detachUnlocked(tabId);
          throw error;
        }
        if (attachCancelled.has(tabId) || !tabMatchesScopeGrant(afterAttach, expected)) {
          await detachUnlocked(tabId);
          throw new Error("Tab changed while the debugger was attaching. Include the tab again and retry Capture from the workspace.");
        }
        grants.set(tabId, { ...expected, attachedAt: Date.now() });
        scheduleCaptureExpiry(tabId);
        sendResponse({ ok: true });
      } catch (error) {
        sendResponse({ ok: false, error: error instanceof Error ? error.message : "Debugger attach failed." });
      } finally {
        if (tracking) {
          attaching.delete(tabId);
          attachCancelled.delete(tabId);
        }
      }
    }).catch(() => undefined);
    return true;
  }
  if (message?.type === "debugger.detach") {
    void serializeDebugger(async () => {
      const tabId = Number(message.tabId);
      try {
        if (!chrome.debugger?.detach) throw new Error("Debugger permission is not granted.");
        await detachUnlocked(tabId);
        sendResponse({ ok: true });
      } catch (error) {
        sendResponse({ ok: false, error: error instanceof Error ? error.message : "Debugger detach failed." });
      }
    }).catch(() => undefined);
    return true;
  }
  if (message?.type === "debugger.send") {
    void serializeDebugger(async () => {
      const tabId = Number(message.tabId);
      const grant = grants.get(tabId);
      if (!grant) {
        sendResponse({ ok: false, error: "Tab has no active debugger grant." });
        return;
      }
      let current: chrome.tabs.Tab;
      try {
        current = await chrome.tabs.get(tabId);
      } catch {
        await detachUnlocked(tabId);
        sendResponse({ ok: false, error: "Tab is no longer available." });
        return;
      }
      if (!tabMatchesScopeGrant(current, grant)) {
        await detachUnlocked(tabId);
        sendResponse({ ok: false, error: "Tab changed after debugger attachment. The debugger was detached." });
        return;
      }
      try {
        if (!chrome.debugger?.sendCommand) throw new Error("Debugger permission is not granted.");
        const method = String(message.method ?? "");
        if (method !== "Page.captureScreenshot") {
          throw new Error("Only Page.captureScreenshot is allowed through the debugger grant.");
        }
        const rawParams = message.params;
        if (rawParams !== undefined && (rawParams === null || typeof rawParams !== "object" || Array.isArray(rawParams))) {
          throw new Error("Screenshot parameters must be an object.");
        }
        const params = (rawParams ?? {}) as Record<string, unknown>;
        if (Object.keys(params).some((key) => key !== "format" && key !== "fromSurface")) {
          throw new Error("Unsupported screenshot parameters.");
        }
        if (params.format !== undefined && params.format !== "png") {
          throw new Error("Only PNG screenshots are allowed.");
        }
        if (params.fromSurface !== undefined && typeof params.fromSurface !== "boolean") {
          throw new Error("fromSurface must be a boolean.");
        }
        const result = await chrome.debugger.sendCommand({ tabId }, method, {
          format: "png",
          fromSurface: params.fromSurface ?? true,
        });
        sendResponse({ ok: true, result: result ?? {} });
      } catch (error) {
        sendResponse({ ok: false, error: error instanceof Error ? error.message : "CDP command failed." });
      }
    }).catch(() => undefined);
    return true;
  }
  if (message?.type === "debugger.page_snapshot") {
    void serializeDebugger(async () => {
      const tabId = Number(message.tabId);
      const grant = grants.get(tabId);
      if (!grant) {
        sendResponse({ ok: false, error: "Tab has no active debugger grant." });
        return;
      }
      try {
        let current: chrome.tabs.Tab;
        try {
          current = await chrome.tabs.get(tabId);
        } catch {
          throw new Error("Tab is no longer available.");
        }
        if (!tabMatchesScopeGrant(current, grant)) {
          throw new Error("Tab changed after debugger attachment. The debugger was detached.");
        }
        if (!chrome.debugger?.sendCommand) throw new Error("Debugger permission is not granted.");
        const result = await chrome.debugger.sendCommand({ tabId }, "Runtime.evaluate", {
          expression: PAGE_SNAPSHOT_EXPRESSION,
          returnByValue: true,
          awaitPromise: false,
          userGesture: false,
        });
        const after = await chrome.tabs.get(tabId);
        if (!tabMatchesScopeGrant(after, grant)) {
          throw new Error("Tab changed while reading page data. The debugger was detached.");
        }
        const raw = (result as { result?: { value?: unknown } } | undefined)?.result?.value;
        if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
          throw new Error("Page snapshot returned no data.");
        }
        const rawRecord = raw as Record<string, unknown>;
        const title = clipPageData(rawRecord.title, PAGE_SNAPSHOT_TITLE_LIMIT);
        const text = clipPageData(rawRecord.text, PAGE_SNAPSHOT_TEXT_LIMIT);
        sendResponse({
          ok: true,
          result: {
            title: title.text,
            url: grant.origin,
            text: text.text,
            truncated: rawRecord.truncated === true || text.truncated,
          },
        });
      } catch (error) {
        sendResponse({ ok: false, error: error instanceof Error ? error.message : "CDP page snapshot failed." });
      } finally {
        await detachUnlocked(tabId);
      }
    }).catch(() => undefined);
    return true;
  }
  if (message?.type === "debugger.page_text") {
    void serializeDebugger(async () => {
      const tabId = Number(message.tabId);
      const grant = grants.get(tabId);
      if (!grant) {
        sendResponse({ ok: false, error: "Tab has no active debugger grant." });
        return;
      }
      try {
        let current: chrome.tabs.Tab;
        try {
          current = await chrome.tabs.get(tabId);
        } catch {
          throw new Error("Tab is no longer available.");
        }
        if (!tabMatchesScopeGrant(current, grant)) {
          throw new Error("Tab changed after debugger attachment. The debugger was detached.");
        }
        if (!chrome.debugger?.sendCommand) throw new Error("Debugger permission is not granted.");
        const window = clampWindow(message.offset, message.limit);
        const result = await chrome.debugger.sendCommand({ tabId }, "Runtime.evaluate", {
          expression: pageTextExpression(window.offset, window.limit),
          returnByValue: true,
          awaitPromise: false,
          userGesture: false,
        });
        const after = await chrome.tabs.get(tabId);
        if (!tabMatchesScopeGrant(after, grant)) {
          throw new Error("Tab changed while reading page data. The debugger was detached.");
        }
        const raw = (result as { result?: { value?: unknown } } | undefined)?.result?.value;
        if (!raw || typeof raw !== "object" || Array.isArray(raw) || typeof (raw as Record<string, unknown>).text !== "string") {
          throw new Error("Page text returned no data.");
        }
        sendResponse({ ok: true, result: windowOfText((raw as { text: string }).text, window.offset, window.limit) });
      } catch (error) {
        sendResponse({ ok: false, error: error instanceof Error ? error.message : "Reading the page failed." });
      } finally {
        await detachUnlocked(tabId);
      }
    }).catch(() => undefined);
    return true;
  }
  if (message?.type === "debugger.grants") {
    sendResponse({ ok: true, grants: Array.from(grants.values()) });
    return false;
  }
  return false;
});

chrome.debugger?.onEvent?.addListener((source, method, params) => {
  if (source.tabId === undefined || !grants.has(source.tabId)) return;
  void chrome.runtime.sendMessage({ type: "debugger.event", tabId: source.tabId, method, params: params ?? {} }).catch(() => undefined);
});

chrome.debugger?.onDetach?.addListener((source, reason) => {
  if (source.tabId === undefined) return;
  clearCaptureTimer(source.tabId);
  grants.delete(source.tabId);
  void chrome.runtime.sendMessage({ type: "debugger.detached", tabId: source.tabId, reason }).catch(() => undefined);
});

chrome.tabs.onRemoved.addListener((tabId) => {
  void detachTracked(tabId);
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (attaching.has(tabId) && (changeInfo.url !== undefined || changeInfo.status === "loading")) {
    attachCancelled.add(tabId);
    return;
  }
  if (!grants.has(tabId)) return;
  if (changeInfo.url !== undefined || changeInfo.status === "loading") {
    void detachTracked(tabId);
    return;
  }
  if (tab && !tabMatchesScopeGrant(tab, grants.get(tabId)!)) {
    void detachTracked(tabId);
    return;
  }
  if (changeInfo.status === "complete") {
    void chrome.tabs.get(tabId).then((current) => {
      const grant = grants.get(tabId);
      if (grant && !tabMatchesScopeGrant(current, grant)) return detachTracked(tabId);
      return undefined;
    }).catch(() => detachTracked(tabId));
  }
});

chrome.runtime.onSuspend?.addListener(() => {
  for (const tabId of Array.from(grants.keys())) {
    void detachTracked(tabId);
  }
});

void reconcileDebuggerTargets();
