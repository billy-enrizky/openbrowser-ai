import { loadTabAliases, removeTabAlias, renameTabAlias, tabUrlFingerprint } from "./tab-aliases";
import type { AgentTabsPolicy, AgentTabsPort, ClosedTab, PortTab } from "./agent-tabs";
import { createTabScopeGrant, isWorkspaceTabUrl } from "./chrome";
import { createTabAuditOperationId } from "./tab-audit";

/**
 * Attaches the debugger to a live tab for one read, with a grant made from the tab as it is now,
 * and detaches in every case. The background worker checks the grant again before and after.
 */
async function withDebugger<T>(tabId: number, work: () => Promise<T>): Promise<T> {
  const tab = await chrome.tabs.get(tabId);
  const grant = createTabScopeGrant(tab);
  if (!grant) throw new Error("Only web pages can be read.");
  try {
    const attached = await chrome.runtime.sendMessage({
      type: "debugger.attach",
      tabId,
      windowId: grant.window_id,
      origin: grant.origin,
      documentId: grant.document_id,
      url: grant.url,
      consent: true,
    });
    if (!attached?.ok) throw new Error(attached?.error || "The page could not be opened for reading.");
    return await work();
  } finally {
    await chrome.runtime.sendMessage({ type: "debugger.detach", tabId });
  }
}

/** The Chrome calls that the tab tools use, behind the port that the tools are tested against. */
export function chromeAgentTabsPort(): AgentTabsPort {
  const groupTitles = new Map<number, string | null>();
  return {
    workspaceUrl: chrome.runtime.getURL("workspace.html"),
    list: async () => (await chrome.tabs.query({})) as PortTab[],
    get: async (id) => (await chrome.tabs.get(id)) as PortTab,
    create: async (url, active) => (await chrome.tabs.create({ url, active })) as PortTab,
    update: async (id, change) => (await chrome.tabs.update(id, change)) as PortTab,
    move: async (id, index) => {
      await chrome.tabs.move(id, { index });
    },
    reload: async (id) => {
      await chrome.tabs.reload(id);
    },
    remove: async (ids) => {
      await chrome.tabs.remove(ids);
    },
    group: async (ids, groupId) => chrome.tabs.group(groupId === undefined ? { tabIds: ids } : { tabIds: ids, groupId }),
    ungroup: async (ids) => {
      await chrome.tabs.ungroup(ids);
    },
    describeGroup: async (groupId, change) => {
      if (!chrome.tabGroups?.update) return false;
      await chrome.tabGroups.update(groupId, change as chrome.tabGroups.UpdateProperties);
      return true;
    },
    groupName: async (groupId) => {
      if (groupTitles.has(groupId)) return groupTitles.get(groupId) ?? null;
      let title: string | null = null;
      try {
        if (chrome.tabGroups?.get) title = (await chrome.tabGroups.get(groupId)).title || null;
      } catch {
        title = null;
      }
      groupTitles.set(groupId, title);
      return title;
    },
    readText: (id, offset, limit) =>
      withDebugger(id, async () => {
        const response = await chrome.runtime.sendMessage({ type: "debugger.page_text", tabId: id, offset, limit });
        if (!response?.ok) throw new Error(response?.error || "The page could not be read.");
        return { text: String(response.result.text ?? ""), total: Number(response.result.total ?? 0) };
      }),
    screenshot: (id) =>
      withDebugger(id, async () => {
        const response = await chrome.runtime.sendMessage({
          type: "debugger.send",
          tabId: id,
          method: "Page.captureScreenshot",
          params: { format: "png", fromSurface: true },
        });
        if (!response?.ok) throw new Error(response?.error || "The picture could not be taken.");
        return `data:image/png;base64,${response.result.data}`;
      }),
  };
}

/** Names given to tabs live in the store that OpenBrowser already uses for names that a person gives. */
export function sharedNames(): Pick<AgentTabsPolicy, "nameOf" | "setName"> {
  return {
    nameOf: async (tabId) => {
      const record = (await loadTabAliases()).find((item) => item.tab_id === tabId);
      if (!record) return null;
      try {
        const tab = await chrome.tabs.get(tabId);
        return record.url_hash === (await tabUrlFingerprint(tab.url ?? "")) ? record.alias : null;
      } catch {
        return null;
      }
    },
    setName: async (tabId, name) => {
      let tab: chrome.tabs.Tab;
      try {
        tab = await chrome.tabs.get(tabId);
      } catch {
        return;
      }
      if (!name) {
        await removeTabAlias(tabId);
        return;
      }
      await renameTabAlias(
        {
          tab_id: tabId,
          window_id: tab.windowId,
          url: tab.url ?? "",
          title: tab.title ?? "",
          active: tab.active === true,
          in_scope: false,
          index: tab.index,
          pinned: tab.pinned === true,
          muted: tab.mutedInfo?.muted === true,
          audible: tab.audible === true,
          discarded: tab.discarded === true,
          group_id: tab.groupId ?? -1,
          status: tab.status ?? "unknown",
        },
        name,
      );
    },
  };
}

export const AGENT_CLOSED_GROUP_LIMIT = 10;

export interface ClosedGroup {
  id: string;
  by: string;
  at_ms: number;
  tabs: ClosedTab[];
}

let closedGroups: ClosedGroup[] = [];
const listeners = new Set<() => void>();

function changed() {
  for (const listener of listeners) listener();
}

export function subscribeClosedGroups(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Keeps what an agent closed so the person can open it again. The newest 10 closes stay. */
export function rememberClosedTabs(by: string, tabs: ClosedTab[], at_ms = Date.now()): ClosedGroup {
  const group: ClosedGroup = { id: createTabAuditOperationId(), by, at_ms, tabs };
  closedGroups = [group, ...closedGroups].slice(0, AGENT_CLOSED_GROUP_LIMIT);
  changed();
  return group;
}

export function pendingClosedGroups(): ClosedGroup[] {
  return closedGroups;
}

export function closedGroupLabel(group: ClosedGroup): string {
  return `${group.by} closed ${group.tabs.length} ${group.tabs.length === 1 ? "tab" : "tabs"}`;
}

export function forgetClosedGroup(id: string): void {
  closedGroups = closedGroups.filter((group) => group.id !== id);
  changed();
}

/**
 * Opens the tabs of one close again in the same window and place.
 * The group leaves the list as the press starts, so a second press on the same message finds nothing and
 * no tab opens twice. When opening a tab fails, the tabs that did not open go back to the list and the
 * press reports the error, so the person can press Undo again.
 */
export async function reopenClosedTabs(id: string): Promise<{ opened: number; skipped: number }> {
  const group = closedGroups.find((item) => item.id === id);
  if (!group) return { opened: 0, skipped: 0 };
  forgetClosedGroup(id);
  let opened = 0;
  let skipped = 0;
  for (const [position, tab] of group.tabs.entries()) {
    if (!/^https?:\/\//i.test(tab.url) || isWorkspaceTabUrl(tab.url)) {
      skipped += 1;
      continue;
    }
    try {
      let windowId: number | undefined = tab.window_id;
      try {
        await chrome.windows.get(tab.window_id);
      } catch {
        windowId = undefined;
      }
      await chrome.tabs.create({ url: tab.url, windowId, index: windowId === undefined ? undefined : tab.index, pinned: tab.pinned, active: false });
      opened += 1;
    } catch (error) {
      closedGroups = [{ ...group, tabs: group.tabs.slice(position) }, ...closedGroups].slice(0, AGENT_CLOSED_GROUP_LIMIT);
      changed();
      throw error;
    }
  }
  return { opened, skipped };
}
