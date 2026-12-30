import { afterEach, describe, expect, it, vi } from "vitest";
import {
  captureTab,
  captureMentionPageSnapshot,
  capturePageSnapshot,
  closeTab,
  closeUserTab,
  closeUserTabs,
  createTabScopeGrant,
  discardTab,
  discardUserTab,
  duplicateTab,
  duplicateUserTab,
  focusTab,
  focusUserTab,
  groupTabs,
  isWorkspaceTabUrl,
  listTabsAndWindows,
  moveTab,
  moveUserTab,
  muteTab,
  muteUserTab,
  navigateUserTab,
  pinTab,
  pinUserTab,
  readTab,
  readUserTab,
  reloadTab,
  reloadUserTab,
  PAGE_SNAPSHOT_TEXT_LIMIT,
  tabMatchesScopeGrant,
  type BrowserScopeGrant,
  type BrowserTab,
} from "./chrome";

function chromeTab(overrides: Record<string, unknown> = {}): chrome.tabs.Tab {
  return {
    id: 1,
    windowId: 2,
    url: "https://example.com/path",
    title: "Example",
    active: true,
    index: 0,
    pinned: false,
    highlighted: true,
    incognito: false,
    selected: true,
    discarded: false,
    autoDiscardable: true,
    groupId: -1,
    ...overrides,
  } as chrome.tabs.Tab;
}

function approvedTab(grant: BrowserScopeGrant): BrowserTab {
  return {
    tab_id: grant.tab_id,
    window_id: grant.window_id,
    title: "Example",
    url: grant.url,
    active: true,
    in_scope: true,
    index: 0,
    pinned: false,
    muted: false,
    audible: false,
    discarded: false,
    group_id: -1,
    status: "complete",
    document_id: grant.document_id,
    scope_grant: grant,
  };
}

function installTabApi(current: chrome.tabs.Tab) {
  const get = vi.fn().mockResolvedValue(current);
  const update = vi.fn().mockResolvedValue(current);
  const remove = vi.fn().mockResolvedValue(undefined);
  const move = vi.fn().mockResolvedValue(undefined);
  const reload = vi.fn().mockResolvedValue(undefined);
  const discard = vi.fn().mockResolvedValue(undefined);
  const duplicate = vi.fn().mockResolvedValue({ ...current, id: 99 });
  const windowsUpdate = vi.fn().mockResolvedValue(undefined);
  const sendMessage = vi.fn();
  vi.stubGlobal("chrome", {
    tabs: { get, update, remove, move, reload, discard, duplicate, query: vi.fn().mockResolvedValue([current]) },
    windows: { getAll: vi.fn().mockResolvedValue([{ id: current.windowId, focused: true, type: "normal" }]), update: windowsUpdate },
    runtime: { sendMessage },
    permissions: {
      getAll: vi.fn().mockResolvedValue({ permissions: ["debugger"], origins: [] }),
      contains: vi.fn().mockResolvedValue(true),
      request: vi.fn().mockResolvedValue(true),
    },
  });
  return { get, update, remove, move, reload, discard, duplicate, windowsUpdate, sendMessage };
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("tab grouping", () => {
  it("groups only the current in-scope tabs in the approved window", async () => {
    const current = chromeTab({ documentId: "document-a" } as any);
    const grant = createTabScopeGrant(current)!;
    const tab = approvedTab(grant);
    const group = vi.fn().mockResolvedValue(7);
    const update = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("chrome", {
      tabs: { get: vi.fn().mockResolvedValue(current), group },
      tabGroups: { update },
      permissions: { request: vi.fn().mockResolvedValue(true) },
    });
    await expect(groupTabs([tab], "Scope")).resolves.toEqual([7]);
    expect(group).toHaveBeenCalledWith({ tabIds: [1], createProperties: { windowId: 2 } });
    expect(update).toHaveBeenCalledWith(7, { title: "Scope", color: "green" });
  });

  it("groups included tabs in each window separately", async () => {
    const first = chromeTab({ id: 1, windowId: 2, documentId: "doc-a" } as any);
    const second = chromeTab({ id: 2, windowId: 3, documentId: "doc-b" } as any);
    const firstGrant = createTabScopeGrant(first)!;
    const secondGrant = createTabScopeGrant(second)!;
    const group = vi.fn().mockResolvedValueOnce(7).mockResolvedValueOnce(8);
    vi.stubGlobal("chrome", {
      tabs: {
        get: vi.fn().mockImplementation(async (id: number) => (id === 1 ? first : second)),
        group,
      },
      tabGroups: { update: vi.fn().mockResolvedValue(undefined) },
      permissions: { request: vi.fn().mockResolvedValue(true) },
    });
    await expect(groupTabs([approvedTab(firstGrant), approvedTab(secondGrant)], "Scope")).resolves.toEqual([7, 8]);
    expect(group).toHaveBeenNthCalledWith(1, { tabIds: [1], createProperties: { windowId: 2 } });
    expect(group).toHaveBeenNthCalledWith(2, { tabIds: [2], createProperties: { windowId: 3 } });
  });

  it("refuses to group a tab that left scope", async () => {
    const current = chromeTab({ documentId: "document-a" } as any);
    const grant = createTabScopeGrant(current)!;
    const tab = { ...approvedTab(grant), in_scope: false };
    await expect(groupTabs([tab])).rejects.toThrow(/Include/);
  });
});

describe("browser scope grants", () => {
  it("binds tab, window, origin, and document identity", () => {
    const grant = createTabScopeGrant(chromeTab({ documentId: "document-a" } as any));
    expect(grant).toEqual({
      tab_id: 1,
      window_id: 2,
      origin: "https://example.com",
      document_id: "document-a",
      url: "https://example.com/path",
    });
  });

  it("rejects non-web schemes for scope grants", () => {
    for (const url of ["about:blank", "chrome://settings", "file:///tmp/page.html", "chrome-extension://abc/workspace.html", "data:text/plain,hello"]) {
      expect(createTabScopeGrant(chromeTab({ url }))).toBeNull();
    }
  });

  it("computes in_scope only when all four bindings match", async () => {
    const original = chromeTab({ documentId: "document-a" } as any);
    const grant = createTabScopeGrant(original)!;
    const variants = [
      chromeTab({ documentId: "document-a" } as any),
      chromeTab({ windowId: 9, documentId: "document-a" } as any),
      chromeTab({ url: "https://other.example/path", documentId: "document-a" } as any),
      chromeTab({ documentId: "document-b" } as any),
    ];
    for (const [index, current] of variants.entries()) {
      vi.stubGlobal("chrome", {
        tabs: { query: vi.fn().mockResolvedValue([current]) },
        windows: { getAll: vi.fn().mockResolvedValue([]) },
      });
      const result = await listTabsAndWindows(new Map([[1, grant]]));
      expect(result.tabs[0].in_scope).toBe(index === 0);
      expect(result.tabs[0].scope_grant).toBe(index === 0 ? grant : null);
    }
  });

  it("falls back to the current URL when either documentId is unavailable", () => {
    const grant = createTabScopeGrant(chromeTab({ url: "https://example.com/a" }))!;
    expect(tabMatchesScopeGrant(chromeTab({ url: "https://example.com/a" }), grant)).toBe(true);
    expect(tabMatchesScopeGrant(chromeTab({ url: "https://example.com/b" }), grant)).toBe(false);
    const identified = createTabScopeGrant(chromeTab({ url: "https://example.com/a", documentId: "doc-a" } as any))!;
    expect(tabMatchesScopeGrant(chromeTab({ url: "https://example.com/a" }), identified)).toBe(true);
    expect(tabMatchesScopeGrant(chromeTab({ url: "https://example.com/b" }), identified)).toBe(false);
    expect(tabMatchesScopeGrant(chromeTab({ url: "https://example.com/a", documentId: "doc-b" } as any), identified)).toBe(false);
  });

  it("re-fetches and rejects cross-origin navigation before read, focus, capture, and close", async () => {
    const grant = createTabScopeGrant(chromeTab({ documentId: "document-a" } as any))!;
    const approved = approvedTab(grant);
    const current = chromeTab({ url: "https://other.example/path", documentId: "document-a" } as any);
    const api = installTabApi(current);
    await expect(readTab(approved)).rejects.toThrow(/outside|changed/i);
    await expect(focusTab(approved)).rejects.toThrow(/outside|changed/i);
    await expect(captureTab(approved)).rejects.toThrow(/outside|changed/i);
    await expect(capturePageSnapshot(approved)).rejects.toThrow(/outside|changed/i);
    await expect(closeTab(approved)).rejects.toThrow(/outside|changed/i);
    expect(api.windowsUpdate).not.toHaveBeenCalled();
    expect(api.update).not.toHaveBeenCalled();
    expect(api.remove).not.toHaveBeenCalled();
    expect(api.sendMessage).not.toHaveBeenCalled();
  });

  it("re-fetches and rejects same-origin document replacement", async () => {
    const grant = createTabScopeGrant(chromeTab({ documentId: "document-a" } as any))!;
    const approved = approvedTab(grant);
    const current = chromeTab({ documentId: "document-b" } as any);
    installTabApi(current);
    await expect(readTab(approved)).rejects.toThrow(/outside|changed/i);
    await expect(closeTab(approved)).rejects.toThrow(/outside|changed/i);
  });

  it("uses the freshly fetched tab for successful actions", async () => {
    const grant = createTabScopeGrant(chromeTab({ documentId: "document-a" } as any))!;
    const approved = approvedTab(grant);
    const current = chromeTab({ title: "Fresh", url: "https://example.com/fresh", documentId: "document-a" } as any);
    const api = installTabApi(current);
    await expect(readTab(approved)).resolves.toEqual({
      tab_id: 1,
      window_id: 2,
      title: "Fresh",
      url: "https://example.com/fresh",
    });
    await focusTab(approved);
    expect(api.windowsUpdate).toHaveBeenCalledWith(2, { focused: true });
    expect(api.update).toHaveBeenCalledWith(1, { active: true });
    await closeTab(approved);
    expect(api.remove).toHaveBeenCalledWith(1);
  });

  it("captures a bounded page snapshot through attach, the fixed snapshot message, and detach", async () => {
    const grant = createTabScopeGrant(chromeTab({ documentId: "document-a" } as any))!;
    const approved = approvedTab(grant);
    const current = chromeTab({ url: "https://example.com/private?token=secret", documentId: "document-a" } as any);
    const api = installTabApi(current);
    api.sendMessage.mockImplementation(async (message: any) => {
      if (message.type === "debugger.attach") return { ok: true };
      if (message.type === "debugger.page_snapshot") {
        return {
          ok: true,
          result: { title: "Title", url: "https://example.com", text: "body", truncated: false },
        };
      }
      if (message.type === "debugger.detach") return { ok: true };
      return { ok: true };
    });
    await expect(capturePageSnapshot(approved)).resolves.toEqual({
      title: "Title",
      url: "https://example.com",
      text: "body",
      truncated: false,
    });
    expect(api.sendMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: "debugger.attach",
      tabId: 1,
      origin: "https://example.com",
      consent: true,
    }));
    expect(api.sendMessage).toHaveBeenCalledWith({ type: "debugger.page_snapshot", tabId: 1 });
    expect(api.sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 1 });
  });

  it("captures a mention snapshot for an unshared web tab with a fresh grant, consent, and detach", async () => {
    const current = chromeTab({ url: "https://docs.example.com/guide?token=secret#frag", documentId: "document-a" } as any);
    const api = installTabApi(current);
    api.sendMessage.mockImplementation(async (message: any) => {
      if (message.type === "debugger.attach") return { ok: true };
      if (message.type === "debugger.page_snapshot") {
        return {
          ok: true,
          result: { title: "Guide", url: "https://docs.example.com", text: "Visible page text", truncated: true },
        };
      }
      if (message.type === "debugger.detach") return { ok: true };
      return { ok: true };
    });
    const unshared: BrowserTab = {
      tab_id: 1,
      window_id: 2,
      title: "Guide",
      url: "https://docs.example.com/guide?token=secret#frag",
      active: true,
      in_scope: false,
      index: 0,
      pinned: false,
      muted: false,
      audible: false,
      discarded: false,
      group_id: -1,
      status: "complete",
      document_id: "document-a",
      scope_grant: null,
    };
    await expect(captureMentionPageSnapshot(unshared)).resolves.toEqual({
      title: "Guide",
      url: "https://docs.example.com",
      text: "Visible page text",
      truncated: true,
    });
    expect(api.get).toHaveBeenCalledWith(1);
    expect(api.sendMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: "debugger.attach",
      tabId: 1,
      windowId: 2,
      origin: "https://docs.example.com",
      documentId: "document-a",
      consent: true,
    }));
    expect(api.sendMessage).toHaveBeenCalledWith({ type: "debugger.page_snapshot", tabId: 1 });
    expect(api.sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 1 });
  });

  it("refuses a mention snapshot for a non-web tab without touching the debugger", async () => {
    const current = chromeTab({ url: "chrome://settings/privacy" } as any);
    const api = installTabApi(current);
    await expect(captureMentionPageSnapshot({
      tab_id: 1,
      window_id: 2,
      title: "Settings",
      url: "chrome://settings/privacy",
      active: true,
      in_scope: false,
      index: 0,
      pinned: false,
      muted: false,
      audible: false,
      discarded: false,
      group_id: -1,
      status: "complete",
    })).rejects.toThrow(/Only HTTP and HTTPS tabs/i);
    expect(api.sendMessage).not.toHaveBeenCalled();
  });
});

type MockTab = chrome.tabs.Tab & { documentId?: string };

async function setupBackground(initialTabs: MockTab[] = [], targets: any[] = []) {
  vi.resetModules();
  const tabs = new Map<number, MockTab>(initialTabs.map((tab) => [tab.id!, { ...tab }]));
  let messageListener: any;
  let updatedListener: any;
  const debuggerApi = {
    attach: vi.fn().mockResolvedValue(undefined),
    detach: vi.fn().mockResolvedValue(undefined),
    sendCommand: vi.fn().mockResolvedValue({ data: "png" }),
    getTargets: vi.fn().mockResolvedValue(targets),
    onEvent: { addListener: vi.fn() },
    onDetach: { addListener: vi.fn() },
  };
  const permissionsApi = {
    contains: vi.fn().mockResolvedValue(true),
    request: vi.fn().mockResolvedValue(true),
    getAll: vi.fn().mockResolvedValue({ permissions: ["debugger"], origins: [] }),
  };
  const chromeMock = {
    permissions: permissionsApi,
    runtime: {
      id: "ext",
      getURL: (path: string) => `chrome-extension://ext/${path}`,
      onInstalled: { addListener: vi.fn() },
      onMessage: { addListener: vi.fn((listener) => { messageListener = listener; }) },
      sendMessage: vi.fn().mockResolvedValue(undefined),
    },
    action: { onClicked: { addListener: vi.fn() } },
    storage: { local: { set: vi.fn().mockResolvedValue(undefined) } },
    tabs: {
      query: vi.fn().mockResolvedValue([]),
      get: vi.fn(async (tabId: number) => {
        const tab = tabs.get(tabId);
        if (!tab) throw new Error("Tab not found");
        return { ...tab };
      }),
      create: vi.fn(),
      update: vi.fn(),
      onRemoved: { addListener: vi.fn() },
      onUpdated: { addListener: vi.fn((listener) => { updatedListener = listener; }) },
    },
    windows: { update: vi.fn() },
    debugger: debuggerApi,
  };
  vi.stubGlobal("chrome", chromeMock);
  await import("../background");
  const sender = { id: "ext", url: "chrome-extension://ext/workspace.html" };
  const dispatch = async (message: Record<string, unknown>) => {
    let response: any;
    const keepAlive = messageListener(message, sender, (value: any) => { response = value; });
    expect(keepAlive).toBe(true);
    await vi.waitFor(() => expect(response).toBeDefined());
    return response;
  };
  return {
    tabs,
    debuggerApi,
    permissionsApi,
    dispatch,
    updated: (tabId: number, changeInfo: Record<string, unknown>) => {
      const tab = tabs.get(tabId);
      updatedListener(tabId, changeInfo, tab ? { ...tab } : undefined);
    },
  };
}

function backgroundTab(overrides: Record<string, unknown> = {}): MockTab {
  return {
    ...chromeTab({ id: 7, windowId: 3, url: "https://example.com/path", title: "Example" }),
    documentId: "document-a",
    ...overrides,
  } as MockTab;
}

function attachMessage(overrides: Record<string, unknown> = {}) {
  return {
    type: "debugger.attach",
    tabId: 7,
    windowId: 3,
    origin: "https://example.com",
    documentId: "document-a",
    url: "https://example.com/path",
    consent: true,
    ...overrides,
  };
}

describe("background debugger hardening", () => {
  it("refuses attach when the debugger permission is unavailable", async () => {
    const { debuggerApi, permissionsApi, dispatch } = await setupBackground([backgroundTab()]);
    permissionsApi.contains.mockResolvedValue(false);
    const response = await dispatch(attachMessage());
    expect(response.ok).toBe(false);
    expect(response.error).toMatch(/permission/i);
    expect(debuggerApi.attach).not.toHaveBeenCalled();
  });

  it("detaches untracked attachments during worker startup reconciliation", async () => {
    const { debuggerApi } = await setupBackground([], [
      { id: "target-a", type: "page", tabId: 5, attached: true },
      { id: "target-b", type: "page", tabId: 6, attached: false },
      { id: "target-c", type: "page", attached: true },
    ]);
    await vi.waitFor(() => expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 5 }));
    expect(debuggerApi.detach).toHaveBeenCalledTimes(1);
  });

  it("attaches only when the current tab window, origin, and document match", async () => {
    const { debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    const response = await dispatch(attachMessage());
    expect(response).toMatchObject({ ok: true });
    expect(debuggerApi.attach).toHaveBeenCalledWith({ tabId: 7 }, "1.3");
  });

  it.each([
    ["window", { windowId: 4 }],
    ["origin", { origin: "https://other.example" }],
    ["document", { documentId: "document-b" }],
    ["missing document identity", { documentId: null }],
  ])("rejects attachment when the %s binding changed", async (_label, override) => {
    const { debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    const response = await dispatch(attachMessage(override));
    expect(response.ok).toBe(false);
    expect(debuggerApi.attach).not.toHaveBeenCalled();
  });

  it("always attempts debugger.detach even without a tracked grant", async () => {
    const { debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    const response = await dispatch({ type: "debugger.detach", tabId: 7 });
    expect(response).toMatchObject({ ok: true });
    expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 });
  });

  it("revalidates debugger.send and detaches on a document mismatch", async () => {
    const { tabs, debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    await dispatch(attachMessage());
    tabs.set(7, backgroundTab({ documentId: "document-b" }));
    const response = await dispatch({ type: "debugger.send", tabId: 7, method: "Page.captureScreenshot", params: {} });
    expect(response.ok).toBe(false);
    expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 });
    expect(debuggerApi.sendCommand).not.toHaveBeenCalled();
  });

  it("serializes concurrent attach requests and leaves one tab attached", async () => {
    const first = backgroundTab({ id: 7 });
    const second = backgroundTab({ id: 8, url: "https://two.example/path", documentId: "document-b" });
    const { debuggerApi, dispatch } = await setupBackground([first, second]);
    const [one, two] = await Promise.all([
      dispatch(attachMessage()),
      dispatch(
        attachMessage({
          tabId: 8,
          origin: "https://two.example",
          documentId: "document-b",
          url: "https://two.example/path",
        }),
      ),
    ]);
    expect(one.ok).toBe(true);
    expect(two.ok).toBe(true);
    expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 });
    expect((await dispatch({ type: "debugger.send", tabId: 7, method: "Page.captureScreenshot", params: {} })).ok).toBe(false);
    expect((await dispatch({ type: "debugger.send", tabId: 8, method: "Page.captureScreenshot", params: {} })).ok).toBe(true);
  });

  it("expires an abandoned capture grant", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    expect((await dispatch(attachMessage())).ok).toBe(true);
    await vi.advanceTimersByTimeAsync(30_001);
    await vi.waitFor(() => expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 }));
  });

  it("keeps only one tab attached at a time", async () => {
    const first = backgroundTab({ id: 7 });
    const second = backgroundTab({ id: 8, url: "https://two.example/path", documentId: "document-b" });
    const { debuggerApi, dispatch } = await setupBackground([first, second]);
    expect((await dispatch(attachMessage())).ok).toBe(true);
    const attached = await dispatch(
      attachMessage({
        tabId: 8,
        origin: "https://two.example",
        documentId: "document-b",
        url: "https://two.example/path",
      }),
    );
    expect(attached.ok).toBe(true);
    expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 });
    const stale = await dispatch({ type: "debugger.send", tabId: 7, method: "Page.captureScreenshot", params: {} });
    expect(stale.ok).toBe(false);
    const current = await dispatch({ type: "debugger.send", tabId: 8, method: "Page.captureScreenshot", params: {} });
    expect(current.ok).toBe(true);
  });

  it("detaches when the tab changes while chrome.debugger.attach is resolving", async () => {
    const { tabs, debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    debuggerApi.attach.mockImplementationOnce(async () => {
      tabs.set(7, backgroundTab({ documentId: "document-b" }));
    });
    const response = await dispatch(attachMessage());
    expect(response.ok).toBe(false);
    expect(response.error).toMatch(/changed while the debugger was attaching/i);
    expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 });
  });

  it("cancels an in-flight attach when navigation starts", async () => {
    const { tabs, debuggerApi, dispatch, updated } = await setupBackground([backgroundTab()]);
    let release: (() => void) | undefined;
    debuggerApi.attach.mockImplementationOnce(
      () => new Promise<void>((resolve) => { release = resolve; }),
    );
    const pending = dispatch(attachMessage());
    await vi.waitFor(() => expect(debuggerApi.attach).toHaveBeenCalled());
    tabs.set(7, backgroundTab({ url: "https://other.example/path", documentId: "document-b" }));
    updated(7, { url: "https://other.example/path", status: "loading" });
    release?.();
    const response = await pending;
    expect(response.ok).toBe(false);
    expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 });
  });

  it("allows only Page.captureScreenshot with bounded parameters", async () => {
    const { debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    await dispatch(attachMessage());
    const blocked = [
      { method: "Runtime.evaluate", params: { expression: "document.cookie" } },
      { method: "Network.getAllCookies", params: {} },
      { method: "Page.navigate", params: { url: "https://other.example" } },
      { method: "Page.captureScreenshot", params: { format: "jpeg" } },
      { method: "Page.captureScreenshot", params: { format: "png", clip: { x: 0, y: 0, width: 1, height: 1, scale: 1 } } },
    ];
    for (const message of blocked) {
      const response = await dispatch({ type: "debugger.send", tabId: 7, ...message });
      expect(response.ok).toBe(false);
    }
    expect(debuggerApi.sendCommand).not.toHaveBeenCalled();
    const allowed = await dispatch({
      type: "debugger.send",
      tabId: 7,
      method: "Page.captureScreenshot",
      params: { format: "png", fromSurface: true },
    });
    expect(allowed.ok).toBe(true);
    expect(debuggerApi.sendCommand).toHaveBeenCalledWith(
      { tabId: 7 },
      "Page.captureScreenshot",
      { format: "png", fromSurface: true },
    );
  });

  it("returns a bounded page snapshot through a fixed expression and always detaches", async () => {
    const { debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    debuggerApi.sendCommand.mockResolvedValueOnce({
      result: {
        type: "object",
        value: {
          title: "Example\u0000",
          text: `${"a".repeat(PAGE_SNAPSHOT_TEXT_LIMIT + 10)}\u0000`,
          truncated: false,
        },
      },
    });
    await dispatch(attachMessage());
    const response = await dispatch({ type: "debugger.page_snapshot", tabId: 7 });
    expect(response.ok).toBe(true);
    expect(response.result).toEqual({
      title: "Example",
      url: "https://example.com",
      text: "a".repeat(PAGE_SNAPSHOT_TEXT_LIMIT),
      truncated: true,
    });
    const call = debuggerApi.sendCommand.mock.calls.at(-1);
    expect(call?.[0]).toEqual({ tabId: 7 });
    expect(call?.[1]).toBe("Runtime.evaluate");
    expect(call?.[2]).toMatchObject({
      returnByValue: true,
      awaitPromise: false,
      userGesture: false,
    });
    expect(String(call?.[2]?.expression)).toContain("document.body");
    expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 });
  });

  it("refuses page snapshots without a debugger grant", async () => {
    const { debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    const response = await dispatch({ type: "debugger.page_snapshot", tabId: 7 });
    expect(response.ok).toBe(false);
    expect(response.error).toMatch(/no active debugger grant/i);
    expect(debuggerApi.sendCommand).not.toHaveBeenCalled();
  });

  it("detaches before a page snapshot when the tab document changed", async () => {
    const { tabs, debuggerApi, dispatch } = await setupBackground([backgroundTab()]);
    await dispatch(attachMessage());
    tabs.set(7, backgroundTab({ documentId: "document-b" }));
    const response = await dispatch({ type: "debugger.page_snapshot", tabId: 7 });
    expect(response.ok).toBe(false);
    expect(debuggerApi.sendCommand).not.toHaveBeenCalled();
    expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 });
  });

  it("detaches on navigation and same-origin document replacement", async () => {
    const { tabs, debuggerApi, dispatch, updated } = await setupBackground([backgroundTab()]);
    await dispatch(attachMessage());
    tabs.set(7, backgroundTab({ documentId: "document-b" }));
    updated(7, { status: "loading" });
    await vi.waitFor(() => expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 }));

    debuggerApi.detach.mockClear();
    await dispatch(attachMessage({ documentId: "document-b" }));
    tabs.set(7, backgroundTab({ url: "https://other.example/path", documentId: "document-c" }));
    updated(7, { url: "https://other.example/path" });
    await vi.waitFor(() => expect(debuggerApi.detach).toHaveBeenCalledWith({ tabId: 7 }));
  });
});

describe("local tab mutation primitives", () => {
  it("revalidates scope before move, pin, mute, reload, discard, and duplicate", async () => {
    const grant = createTabScopeGrant(chromeTab({ documentId: "document-a" } as any))!;
    const approved = approvedTab(grant);
    const current = chromeTab({ url: "https://other.example/path", documentId: "document-a" } as any);
    const move = vi.fn();
    const update = vi.fn();
    const reload = vi.fn();
    const discard = vi.fn();
    const duplicate = vi.fn();
    vi.stubGlobal("chrome", {
      tabs: { get: vi.fn().mockResolvedValue(current), move, update, reload, discard, duplicate },
    });
    await expect(moveTab(approved, 2)).rejects.toThrow(/outside|changed/i);
    await expect(pinTab(approved, true)).rejects.toThrow(/outside|changed/i);
    await expect(muteTab(approved, true)).rejects.toThrow(/outside|changed/i);
    await expect(reloadTab(approved, true)).rejects.toThrow(/outside|changed/i);
    await expect(discardTab(approved)).rejects.toThrow(/outside|changed/i);
    await expect(duplicateTab(approved)).rejects.toThrow(/outside|changed/i);
    expect(move).not.toHaveBeenCalled();
    expect(update).not.toHaveBeenCalled();
    expect(reload).not.toHaveBeenCalled();
    expect(discard).not.toHaveBeenCalled();
    expect(duplicate).not.toHaveBeenCalled();
  });

  it("uses the freshly fetched tab for each bounded mutation", async () => {
    const current = chromeTab({ documentId: "document-a" } as any);
    const grant = createTabScopeGrant(current)!;
    const approved = approvedTab(grant);
    const duplicateResult = chromeTab({ id: 9, windowId: 2, url: "https://example.com/path", documentId: "document-c" } as any);
    const move = vi.fn().mockResolvedValue(undefined);
    const update = vi.fn().mockResolvedValue(current);
    const reload = vi.fn().mockResolvedValue(undefined);
    const discard = vi.fn().mockResolvedValue(undefined);
    const duplicate = vi.fn().mockResolvedValue(duplicateResult);
    vi.stubGlobal("chrome", {
      tabs: { get: vi.fn().mockResolvedValue(current), move, update, reload, discard, duplicate },
    });
    await moveTab(approved, 3);
    await pinTab(approved, true);
    await muteTab(approved, false);
    await reloadTab(approved, true);
    await discardTab(approved);
    await expect(duplicateTab(approved)).resolves.toBe(duplicateResult);
    expect(move).toHaveBeenCalledWith(1, { index: 3 });
    expect(update).toHaveBeenNthCalledWith(1, 1, { pinned: true });
    expect(update).toHaveBeenNthCalledWith(2, 1, { muted: false });
    expect(reload).toHaveBeenCalledWith(1, { bypassCache: true });
    expect(discard).toHaveBeenCalledWith(1);
    expect(duplicate).toHaveBeenCalledWith(1);
  });

  it("rejects an invalid move index before touching Chrome", async () => {
    const current = chromeTab({ documentId: "document-a" } as any);
    const grant = createTabScopeGrant(current)!;
    const move = vi.fn();
    vi.stubGlobal("chrome", { tabs: { get: vi.fn().mockResolvedValue(current), move } });
    await expect(moveTab(approvedTab(grant), -1)).rejects.toThrow(/index/i);
    expect(move).not.toHaveBeenCalled();
  });
});

describe("all-tab listing and user tab control", () => {
  function fullTab(overrides: Record<string, unknown> = {}): chrome.tabs.Tab {
    return chromeTab({
      id: 10,
      windowId: 2,
      index: 3,
      title: "Out of scope",
      url: "https://other.example/private",
      active: false,
      pinned: true,
      mutedInfo: { muted: true },
      audible: true,
      discarded: true,
      status: "unloaded",
      groupId: 4,
      ...overrides,
    });
  }

  it("lists every tab with metadata sorted by window and index without requiring a scope grant", async () => {
    vi.stubGlobal("chrome", {
      tabs: {
        query: vi.fn().mockResolvedValue([
          fullTab({ id: 12, windowId: 3, index: 1 }),
          fullTab({ id: 11, windowId: 2, index: 5 }),
          fullTab({ id: 10, windowId: 2, index: 2, pinned: false, mutedInfo: { muted: false }, audible: false, discarded: false, groupId: -1, status: "complete" }),
        ]),
      },
      windows: {
        getAll: vi.fn().mockResolvedValue([
          { id: 2, focused: false, type: "normal" },
          { id: 3, focused: true, type: "popup" },
        ]),
      },
    });
    const result = await listTabsAndWindows(new Map());
    expect(result.tabs.map((item) => item.tab_id)).toEqual([10, 11, 12]);
    expect(result.tabs[0]).toMatchObject({
      tab_id: 10,
      window_id: 2,
      index: 2,
      pinned: false,
      muted: false,
      audible: false,
      discarded: false,
      group_id: -1,
      status: "complete",
      in_scope: false,
      alias: null,
    });
    expect(result.tabs[1]).toMatchObject({
      tab_id: 11,
      pinned: true,
      muted: true,
      audible: true,
      discarded: true,
      group_id: 4,
      status: "unloaded",
      in_scope: false,
    });
    expect(result.windows).toEqual([
      { window_id: 2, focused: false, type: "normal" },
      { window_id: 3, focused: true, type: "popup" },
    ]);
  });

  it("recognizes only the extension's own workspace page", () => {
    vi.stubGlobal("chrome", { runtime: { getURL: (path: string) => `chrome-extension://cbanpfbkhhnjaphpknfloohodngpplip/${path}` } });
    expect(isWorkspaceTabUrl("chrome-extension://cbanpfbkhhnjaphpknfloohodngpplip/workspace.html")).toBe(true);
    expect(isWorkspaceTabUrl("chrome-extension://cbanpfbkhhnjaphpknfloohodngpplip/workspace.html?thread=1")).toBe(true);
    expect(isWorkspaceTabUrl("chrome-extension://other/workspace.html")).toBe(false);
    expect(isWorkspaceTabUrl("https://example.com/workspace.html")).toBe(false);
    expect(isWorkspaceTabUrl("not a url")).toBe(false);
  });

  it("lets the user control tabs outside the agent scope", async () => {
    const current = fullTab();
    const updated = { ...current, url: "https://docs.example.com/next" };
    const api = installTabApi(current);
    const update = api.update.mockResolvedValue(updated);
    const userTab = approvedTab(createTabScopeGrant(chromeTab({ documentId: "document-a" }) as any)!);
    userTab.in_scope = false;
    userTab.scope_grant = null;
    userTab.tab_id = 10;
    userTab.window_id = 2;
    userTab.pinned = true;
    userTab.muted = true;
    userTab.discarded = true;
    userTab.group_id = 4;
    userTab.index = 3;

    await expect(readUserTab(userTab)).resolves.toEqual({
      tab_id: 10,
      window_id: 2,
      title: "Out of scope",
      url: "https://other.example/private",
    });
    await focusUserTab(userTab);
    expect(api.windowsUpdate).toHaveBeenCalledWith(2, { focused: true });
    expect(update).toHaveBeenCalledWith(10, { active: true });
    await navigateUserTab(userTab, "https://docs.example.com/next");
    expect(update).toHaveBeenCalledWith(10, { url: "https://docs.example.com/next" });
    await pinUserTab(userTab, false);
    expect(update).toHaveBeenCalledWith(10, { pinned: false });
    await muteUserTab(userTab, false);
    expect(update).toHaveBeenCalledWith(10, { muted: false });
    await reloadUserTab(userTab, true);
    await discardUserTab(userTab);
    await duplicateUserTab(userTab);
    await closeUserTabs([10, 10, 11, 0]);
    expect(api.remove).toHaveBeenCalledWith([10, 11]);
    await closeUserTab(userTab);
    expect(api.remove).toHaveBeenLastCalledWith([10]);
  });

  it("rejects non-web navigation and missing tabs for user actions", async () => {
    const current = fullTab();
    installTabApi(current);
    const userTab = { ...approvedTab(createTabScopeGrant(chromeTab({ documentId: "document-a" }) as any)!), tab_id: 10, window_id: 2, in_scope: false, scope_grant: null };
    await expect(navigateUserTab(userTab, "about:blank")).rejects.toThrow(/HTTP and HTTPS/);
    await expect(navigateUserTab(userTab, "javascript:alert(1)")).rejects.toThrow(/HTTP and HTTPS/);
    await expect(moveUserTab(userTab, -1)).rejects.toThrow(/non-negative/);
    (globalThis.chrome.tabs.get as any).mockRejectedValueOnce(new Error("Tab 10 not found"));
    await expect(readUserTab(userTab)).rejects.toThrow(/not found/);
  });
});
