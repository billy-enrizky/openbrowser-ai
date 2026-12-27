import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrowserTab } from "../lib/chrome";
import { clampInspectorWidth, clampThreadSidebarWidth, INSPECTOR_DEFAULT, INSPECTOR_MAX, INSPECTOR_MIN, THREAD_SIDEBAR_DEFAULT, THREAD_SIDEBAR_MAX, THREAD_SIDEBAR_MIN, useWorkspaceStore } from "./store";

function browserTab(overrides: Partial<BrowserTab> = {}): BrowserTab {
  return {
    tab_id: 1,
    window_id: 2,
    title: "one",
    url: "https://one.test/path",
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
    ...overrides,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("workspace store", () => {
  it("clamps the thread sidebar width to the supported range", () => {
    expect(clampThreadSidebarWidth(Number.NaN)).toBe(THREAD_SIDEBAR_DEFAULT);
    expect(clampThreadSidebarWidth(100)).toBe(THREAD_SIDEBAR_MIN);
    expect(clampThreadSidebarWidth(900)).toBe(THREAD_SIDEBAR_MAX);
    expect(clampThreadSidebarWidth(333.6)).toBe(334);
  });

  it("clamps the inspector width to the supported range", () => {
    expect(clampInspectorWidth(Number.NaN)).toBe(INSPECTOR_DEFAULT);
    expect(clampInspectorWidth(100)).toBe(INSPECTOR_MIN);
    expect(clampInspectorWidth(900)).toBe(INSPECTOR_MAX);
    expect(clampInspectorWidth(444.6)).toBe(445);
  });

  it("binds scope grants to tab, window, origin, and document", async () => {
    const tab = browserTab();
    vi.stubGlobal("chrome", {
      tabs: {
        get: vi.fn().mockResolvedValue({
          id: 1,
          windowId: 2,
          url: "https://one.test/path",
          documentId: "document-a",
        }),
      },
    });
    useWorkspaceStore.getState().setTabs(
      [tab, browserTab({ tab_id: 2, title: "two", url: "https://two.test", document_id: "document-b" })],
      [],
    );
    await useWorkspaceStore.getState().toggleScope(tab);
    expect(useWorkspaceStore.getState().scope.get(1)).toEqual({
      tab_id: 1,
      window_id: 2,
      origin: "https://one.test",
      document_id: "document-a",
      url: "https://one.test/path",
    });
    expect(useWorkspaceStore.getState().tabs.find((item) => item.tab_id === 1)?.in_scope).toBe(true);
    expect(useWorkspaceStore.getState().tabs.find((item) => item.tab_id === 2)?.in_scope).toBe(false);
  });

  it("removes a grant when an in-scope tab is toggled off and detaches the debugger", async () => {
    const sendMessage = vi.fn().mockResolvedValue({ ok: true });
    vi.stubGlobal("chrome", { runtime: { sendMessage } });
    const tab = browserTab({ in_scope: true });
    useWorkspaceStore.setState({
      tabs: [tab],
      scope: new Map([[1, {
        tab_id: 1,
        window_id: 2,
        origin: "https://one.test",
        document_id: "document-a",
        url: "https://one.test/path",
      }]]),
    });
    await useWorkspaceStore.getState().toggleScope(tab);
    expect(sendMessage).toHaveBeenCalledWith({ type: "debugger.detach", tabId: 1 });
    expect(useWorkspaceStore.getState().scope.has(1)).toBe(false);
    expect(useWorkspaceStore.getState().tabs[0].in_scope).toBe(false);
  });

  it("drops stale grants when a refreshed tab no longer matches", async () => {
    const grant = {
      tab_id: 1,
      window_id: 2,
      origin: "https://one.test",
      document_id: "document-a",
      url: "https://one.test/path",
    };
    useWorkspaceStore.setState({ tabs: [browserTab({ in_scope: true, scope_grant: grant })], scope: new Map([[1, grant]]) });
    useWorkspaceStore.getState().setTabs(
      [browserTab({ url: "https://two.test/path", in_scope: false, document_id: "document-b", scope_grant: null })],
      [],
    );
    expect(useWorkspaceStore.getState().scope.has(1)).toBe(false);
  });
});
