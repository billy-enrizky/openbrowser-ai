import { afterEach, describe, expect, it, vi } from "vitest";
import { TAB_ALIAS_STORAGE_KEY } from "./tab-aliases";
import {
  AGENT_CLOSED_GROUP_LIMIT,
  chromeAgentTabsPort,
  closedGroupLabel,
  pendingClosedGroups,
  rememberClosedTabs,
  reopenClosedTabs,
  sharedNames,
  type ClosedGroup,
} from "./agent-tabs-chrome";

function installChrome() {
  const values: Record<string, unknown> = {};
  const created: Array<{ url: string; windowId?: number; index?: number; pinned?: boolean; active?: boolean }> = [];
  const grouped: number[][] = [];
  const stored = {
    get: vi.fn(async (key: string) => ({ [key]: values[key] })),
    set: vi.fn(async (update: Record<string, unknown>) => {
      Object.assign(values, update);
    }),
  };
  vi.stubGlobal("chrome", {
    storage: { local: stored },
    runtime: { getURL: (path: string) => `chrome-extension://abc/${path}` },
    tabs: {
      create: vi.fn(async (props: { url: string; windowId?: number; index?: number; pinned?: boolean; active?: boolean }) => {
        created.push(props);
        return { id: 500 + created.length, windowId: props.windowId ?? 1, index: props.index ?? 0, url: props.url };
      }),
      group: vi.fn(async (props: { tabIds: number[] }) => {
        grouped.push(props.tabIds);
        return 9;
      }),
    },
    windows: { get: vi.fn(async (id: number) => { if (id === 99) throw new Error("No window"); return { id }; }) },
  });
  return { values, created, grouped };
}

afterEach(() => vi.unstubAllGlobals());

describe("the port", () => {
  it("knows the address of the workspace tab", () => {
    installChrome();
    expect(chromeAgentTabsPort().workspaceUrl).toBe("chrome-extension://abc/workspace.html");
  });
});

describe("closed tabs and Undo", () => {
  const closed = (url: string, extra = {}) => ({ url, title: url, window_id: 1, index: 2, pinned: false, group_id: -1, ...extra });

  it("remembers a close with who did it and shows a plain label", () => {
    installChrome();
    const group = rememberClosedTabs("Codex", [closed("https://a.example/"), closed("https://b.example/")], 1000);
    expect(closedGroupLabel(group)).toBe("Codex closed 2 tabs");
    expect(closedGroupLabel(rememberClosedTabs("Claude Code", [closed("https://c.example/")], 2000))).toBe("Claude Code closed 1 tab");
  });

  it("keeps the latest 10 closes and drops older ones", () => {
    installChrome();
    for (let i = 0; i < AGENT_CLOSED_GROUP_LIMIT + 3; i += 1) rememberClosedTabs("Codex", [closed(`https://x${i}.example/`)], i);
    const groups = pendingClosedGroups();
    expect(groups.length).toBe(AGENT_CLOSED_GROUP_LIMIT);
    expect(groups[0].tabs[0].url).toBe("https://x12.example/");
  });

  it("opens the tabs again in the same place and removes the group from the list", async () => {
    const { created } = installChrome();
    const group = rememberClosedTabs("Codex", [closed("https://a.example/", { index: 3, pinned: true }), closed("https://b.example/", { index: 4 })], 1);
    const result = await reopenClosedTabs(group.id);
    expect(created).toEqual([
      { url: "https://a.example/", windowId: 1, index: 3, pinned: true, active: false },
      { url: "https://b.example/", windowId: 1, index: 4, pinned: false, active: false },
    ]);
    expect(result).toEqual({ opened: 2, skipped: 0 });
    expect(pendingClosedGroups().find((item: ClosedGroup) => item.id === group.id)).toBeUndefined();
  });

  it("opens in the current window when the old window is gone", async () => {
    const { created } = installChrome();
    const group = rememberClosedTabs("Codex", [closed("https://a.example/", { window_id: 99 })], 1);
    await reopenClosedTabs(group.id);
    expect(created[0].windowId).toBeUndefined();
    expect(created[0].index).toBeUndefined();
  });

  it("opens only web addresses, and says how many it skipped", async () => {
    const { created } = installChrome();
    const group = rememberClosedTabs("Codex", [closed("https://ok.example/"), closed("javascript:alert(1)"), closed("chrome://settings/")], 1);
    expect(await reopenClosedTabs(group.id)).toEqual({ opened: 1, skipped: 2 });
    expect(created.map((item) => item.url)).toEqual(["https://ok.example/"]);
  });

  it("opens each tab once when Undo is pressed twice before the first press ends", async () => {
    // Bug path from the ClosedTabUndo model: press, press again while the first press still opens tabs.
    const { created } = installChrome();
    const group = rememberClosedTabs("Codex", [closed("https://a.example/"), closed("https://b.example/")], 1);
    let release: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const original = chrome.tabs.create as unknown as (props: unknown) => Promise<unknown>;
    (chrome.tabs as unknown as { create: (props: unknown) => Promise<unknown> }).create = async (props) => {
      await gate;
      return original(props);
    };
    const first = reopenClosedTabs(group.id);
    const second = reopenClosedTabs(group.id);
    release();
    const results = await Promise.all([first, second]);
    expect(created.map((item) => item.url)).toEqual(["https://a.example/", "https://b.example/"]);
    expect(results.map((item) => item.opened).sort()).toEqual([0, 2]);
  });

  it("puts the tabs that did not open back in the list when one fails, so Undo can try again", async () => {
    // Bug path from the ClosedTabUndo model: a press fails partway; the tabs that came back must not open a second time.
    const { created } = installChrome();
    const group = rememberClosedTabs("Codex", [closed("https://a.example/"), closed("https://b.example/"), closed("https://c.example/")], 1);
    const original = chrome.tabs.create as unknown as (props: { url: string }) => Promise<unknown>;
    let calls = 0;
    (chrome.tabs as unknown as { create: (props: { url: string }) => Promise<unknown> }).create = async (props) => {
      calls += 1;
      if (calls === 2) throw new Error("Tabs cannot be edited right now.");
      return original(props);
    };
    await expect(reopenClosedTabs(group.id)).rejects.toThrow("Tabs cannot be edited right now.");
    expect(created.map((item) => item.url)).toEqual(["https://a.example/"]);
    const left = pendingClosedGroups().find((item: ClosedGroup) => item.id === group.id);
    expect(left?.tabs.map((item) => item.url)).toEqual(["https://b.example/", "https://c.example/"]);
    await reopenClosedTabs(group.id);
    expect(created.map((item) => item.url)).toEqual(["https://a.example/", "https://b.example/", "https://c.example/"]);
  });

  it("does nothing for a group that is gone", async () => {
    installChrome();
    expect(await reopenClosedTabs("nope")).toEqual({ opened: 0, skipped: 0 });
  });
});

describe("names", () => {
  function tabNamed(id: number, url: string) {
    return { id, windowId: 1, index: 0, url, title: "T", active: false, pinned: false, audible: false, mutedInfo: { muted: false }, groupId: -1 };
  }

  it("keeps a name in the store of the names that a person gives, and reads it back", async () => {
    const { values } = installChrome();
    const live = tabNamed(4, "https://example.com/a");
    (chrome.tabs as unknown as Record<string, unknown>).get = vi.fn(async () => live);
    const names = sharedNames();
    await names.setName(4, "Flights");
    expect(Array.isArray(values[TAB_ALIAS_STORAGE_KEY])).toBe(true);
    expect(await names.nameOf(4)).toBe("Flights");
  });

  it("forgets the name when the tab moves to another address", async () => {
    installChrome();
    const live = tabNamed(4, "https://example.com/a");
    (chrome.tabs as unknown as Record<string, unknown>).get = vi.fn(async () => live);
    const names = sharedNames();
    await names.setName(4, "Flights");
    live.url = "https://example.org/other";
    expect(await names.nameOf(4)).toBeNull();
  });

  it("removes the name with an empty name", async () => {
    installChrome();
    const live = tabNamed(4, "https://example.com/a");
    (chrome.tabs as unknown as Record<string, unknown>).get = vi.fn(async () => live);
    const names = sharedNames();
    await names.setName(4, "Flights");
    await names.setName(4, null);
    expect(await names.nameOf(4)).toBeNull();
  });
});
