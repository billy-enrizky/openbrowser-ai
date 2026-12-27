import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "./protocol";
import type { BrowserTab } from "./chrome";
import {
  TAB_AUDIT_CLOSE_BATCH_SIZE,
  closeOtherAuditedTabs,
  duplicateAuditedTab,
  moveAuditedTab,
  navigateAuditedTab,
  pinAuditedTab,
  renameAuditedTab,
} from "./tab-actions";
import { TAB_ALIAS_STORAGE_KEY, loadTabAliases } from "./tab-aliases";

function tab(overrides: Partial<BrowserTab> = {}): BrowserTab {
  return {
    tab_id: 1,
    window_id: 1,
    title: "Example",
    url: "https://example.com/private/path?token=secret#frag",
    active: false,
    in_scope: false,
    index: 0,
    pinned: false,
    muted: false,
    audible: false,
    discarded: false,
    group_id: -1,
    status: "complete",
    ...overrides,
  };
}

function installChrome() {
  const values: Record<string, unknown> = {};
  const local = {
    get: vi.fn(async (key: string) => ({ [key]: values[key] })),
    set: vi.fn(async (update: Record<string, unknown>) => {
      Object.assign(values, update);
    }),
    remove: vi.fn(async (key: string) => {
      delete values[key];
    }),
  };
  const tabs = {
    get: vi.fn(async (id: number) => {
      const found = liveTabs.get(id);
      if (!found) throw new Error(`Tab ${id} not found`);
      return found;
    }),
    update: vi.fn(async (id: number, props: Record<string, unknown>) => ({ id, windowId: 1, ...props })),
    remove: vi.fn(async (_ids?: number[]) => undefined),
    move: vi.fn(async () => undefined),
    reload: vi.fn(async () => undefined),
    discard: vi.fn(async () => undefined),
    duplicate: vi.fn(async (id: number) => ({ id: id + 1000, windowId: 1, url: "https://example.com/private/path?token=secret#frag", title: "Copy" })),
  };
  const liveTabs = new Map<number, chrome.tabs.Tab>();
  vi.stubGlobal("chrome", {
    storage: { local },
    tabs,
    windows: { update: vi.fn(async () => undefined) },
    runtime: { getURL: (path: string) => `chrome-extension://testextension/${path}` },
    permissions: { contains: vi.fn(async () => true) },
  });
  return { values, local, tabs, liveTabs };
}

function fakeBroker() {
  const request = vi.fn(async (_type: string, payload: Record<string, unknown>) => ({ row: payload, duplicate: false }));
  return { broker: { status: "connected", request } as unknown as BrokerClient, request };
}

function recordedRows(request: ReturnType<typeof fakeBroker>["request"]) {
  return request.mock.calls.filter(([method]) => method === "browser.tab.record").map(([, payload]) => payload as any);
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("bulk tab close", () => {
  it("keeps the workspace tab, closes other tabs in audited batches, and records no URL path", async () => {
    const { tabs, liveTabs } = installChrome();
    const { broker, request } = fakeBroker();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const workspace = tab({ tab_id: 1, url: "chrome-extension://testextension/workspace.html", title: "OpenBrowser" });
    const candidates = Array.from({ length: TAB_AUDIT_CLOSE_BATCH_SIZE * 2 + 6 }, (_, index) =>
      tab({ tab_id: index + 2, title: `Tab ${index + 2}` }),
    );
    for (const item of [workspace, ...candidates]) liveTabs.set(item.tab_id, { id: item.tab_id, windowId: 1 } as chrome.tabs.Tab);

    const result = await closeOtherAuditedTabs(broker, [workspace, ...candidates], [workspace.tab_id]);
    expect(result).toEqual({ closed: candidates.length, declined: false });
    expect(tabs.remove).toHaveBeenCalledTimes(3);
    const removedIds = tabs.remove.mock.calls.flatMap(([ids]) => ids ?? []);
    expect(removedIds).not.toContain(workspace.tab_id);
    expect(new Set(removedIds).size).toBe(candidates.length);
    const rows = recordedRows(request);
    expect(rows).toHaveLength(3);
    for (const row of rows) {
      expect(row.intent).toBe("close_tabs_matching");
      expect(row.approval).toBe("user_confirmed");
      expect(row.targets.length).toBeLessThanOrEqual(TAB_AUDIT_CLOSE_BATCH_SIZE);
      expect(row.targets.every((target: any) => target.origin === "https://example.com")).toBe(true);
    }
    expect(JSON.stringify(rows)).not.toContain("private");
    expect(JSON.stringify(rows)).not.toContain("token");
  });

  it("does nothing when only the workspace tab remains", async () => {
    installChrome();
    const { broker, request } = fakeBroker();
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    const workspace = tab({ tab_id: 1, url: "chrome-extension://testextension/workspace.html" });
    await expect(closeOtherAuditedTabs(broker, [workspace], [1])).resolves.toEqual({ closed: 0, declined: false });
    expect(confirm).not.toHaveBeenCalled();
    expect(recordedRows(request)).toEqual([]);
  });

  it("records a declined row and closes nothing when the user cancels", async () => {
    const { tabs } = installChrome();
    const { broker, request } = fakeBroker();
    vi.spyOn(window, "confirm").mockReturnValue(false);
    const result = await closeOtherAuditedTabs(broker, [tab({ tab_id: 1 }), tab({ tab_id: 2 })], []);
    expect(result).toEqual({ closed: 0, declined: true });
    expect(tabs.remove).not.toHaveBeenCalled();
    const rows = recordedRows(request);
    expect(rows).toHaveLength(1);
    expect(rows[0].approval).toBe("declined");
    expect(rows[0].outcome).toBe("declined");
    expect(rows[0].error_code).toBe("user_declined");
  });
});

describe("single tab audited actions", () => {
  it("navigates an out-of-scope tab by id and records origin-only provenance", async () => {
    const { tabs, liveTabs } = installChrome();
    liveTabs.set(5, { id: 5, windowId: 1, url: "https://example.com/private/path?token=secret#frag" } as chrome.tabs.Tab);
    const { broker, request } = fakeBroker();
    await navigateAuditedTab(broker, tab({ tab_id: 5 }), "https://docs.example.com/new?q=1");
    expect(tabs.update).toHaveBeenCalledWith(5, { url: "https://docs.example.com/new?q=1" });
    const rows = recordedRows(request);
    expect(rows[0].intent).toBe("navigate_tab");
    expect(rows[0].targets[0]).toEqual({ tab_id: 5, window_id: 1, origin: "https://docs.example.com" });
    expect(JSON.stringify(rows)).not.toContain("new?q=1");
  });

  it("renames a tab through the persisted alias store and audits the intent", async () => {
    const { values, liveTabs } = installChrome();
    liveTabs.set(5, { id: 5, windowId: 1, url: "https://example.com/private/path?token=secret#frag" } as chrome.tabs.Tab);
    const { broker, request } = fakeBroker();
    const record = await renameAuditedTab(broker, tab({ tab_id: 5 }), "Runbook");
    expect(record?.alias).toBe("Runbook");
    expect((await loadTabAliases()).map((item) => item.alias)).toEqual(["Runbook"]);
    expect((values[TAB_ALIAS_STORAGE_KEY] as any[])[0].alias).toBe("Runbook");
    const rows = recordedRows(request);
    expect(rows[0].intent).toBe("rename_tab");
    expect(JSON.stringify(rows)).not.toContain("private");
    expect(JSON.stringify(rows)).not.toContain("Runbook");
  });

  it("pins, moves, and duplicates an out-of-scope tab", async () => {
    const { tabs, liveTabs } = installChrome();
    liveTabs.set(5, { id: 5, windowId: 1 } as chrome.tabs.Tab);
    const { broker, request } = fakeBroker();
    await pinAuditedTab(broker, tab({ tab_id: 5 }), true);
    expect(tabs.update).toHaveBeenCalledWith(5, { pinned: true });
    await moveAuditedTab(broker, tab({ tab_id: 5 }), 3);
    expect(tabs.move).toHaveBeenCalledWith(5, { index: 3 });
    const created = await duplicateAuditedTab(broker, tab({ tab_id: 5 }));
    expect(created.id).toBe(1005);
    const intents = recordedRows(request).map((row) => row.intent);
    expect(intents).toEqual(["pin_tab", "move_tab", "duplicate_tab"]);
    const duplicateRow = recordedRows(request)[2];
    expect(duplicateRow.targets[0]).toEqual({ tab_id: 1005, window_id: 1, origin: "https://example.com" });
  });
});
