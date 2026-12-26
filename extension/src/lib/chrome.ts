export interface BrowserScopeGrant {
  tab_id: number;
  window_id: number;
  origin: string;
  document_id: string | null;
  url: string;
}

export type BrowserScope = Map<number, BrowserScopeGrant>;

export interface BrowserTab {
  tab_id: number;
  window_id: number;
  title: string;
  url: string;
  active: boolean;
  in_scope: boolean;
  document_id?: string | null;
  scope_grant?: BrowserScopeGrant | null;
}

export interface BrowserWindow {
  window_id: number;
  focused: boolean;
  type: string;
}

type TabWithDocument = chrome.tabs.Tab & { documentId?: string };

type TabLike = chrome.tabs.Tab | BrowserTab;

export function tabOrigin(rawUrl: string): string | null {
  try {
    const url = new URL(rawUrl);
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    return url.origin === "null" ? null : url.origin;
  } catch {
    return null;
  }
}

function tabId(tab: TabLike): number | undefined {
  return "tab_id" in tab ? tab.tab_id : tab.id;
}

function tabWindowId(tab: TabLike): number | undefined {
  return "window_id" in tab ? tab.window_id : tab.windowId;
}

function tabUrl(tab: TabLike): string {
  const direct = ("url" in tab ? tab.url : "") || "";
  if (direct) return direct;
  const pending = (tab as chrome.tabs.Tab & { pendingUrl?: string }).pendingUrl;
  return typeof pending === "string" ? pending : "";
}

function tabDocumentId(tab: TabLike): string | null {
  const value = "tab_id" in tab ? tab.document_id : (tab as TabWithDocument).documentId;
  return typeof value === "string" && value ? value : null;
}

export function createTabScopeGrant(tab: TabLike): BrowserScopeGrant | null {
  const id = tabId(tab);
  const windowId = tabWindowId(tab);
  const url = tabUrl(tab);
  const origin = tabOrigin(url);
  if (!Number.isInteger(id) || !Number.isInteger(windowId) || !origin) return null;
  return {
    tab_id: id!,
    window_id: windowId!,
    origin,
    document_id: tabDocumentId(tab),
    url,
  };
}

export function tabMatchesScopeGrant(tab: TabLike, grant: BrowserScopeGrant): boolean {
  if (tabId(tab) !== grant.tab_id || tabWindowId(tab) !== grant.window_id) return false;
  const url = tabUrl(tab);
  if (tabOrigin(url) !== grant.origin) return false;
  const currentDocumentId = tabDocumentId(tab);
  if (grant.document_id !== null && currentDocumentId !== null) {
    return currentDocumentId === grant.document_id;
  }
  return url === grant.url;
}

export async function createCurrentTabScopeGrant(tab: BrowserTab): Promise<BrowserScopeGrant> {
  const current = await chrome.tabs.get(tab.tab_id);
  const displayed = createTabScopeGrant(tab);
  if (!displayed) {
    throw new Error("Only HTTP and HTTPS tabs can be included in scope. Navigate the tab to a web page first.");
  }
  if (!tabMatchesScopeGrant(current, displayed)) {
    throw new Error("Tab changed before it could be approved. Refresh tabs and review the current page.");
  }
  return createTabScopeGrant(current)!;
}

export async function listTabsAndWindows(scope: BrowserScope): Promise<{ tabs: BrowserTab[]; windows: BrowserWindow[] }> {
  const [tabs, windows] = await Promise.all([chrome.tabs.query({}), chrome.windows.getAll()]);
  return {
    tabs: tabs
      .filter((tab) => Number.isInteger(tab.id) && Number.isInteger(tab.windowId))
      .map((tab) => {
        const grant = scope.get(tab.id!);
        const inScope = grant ? tabMatchesScopeGrant(tab, grant) : false;
        return {
          tab_id: tab.id!,
          window_id: tab.windowId!,
          title: tab.title || "Untitled tab",
          url: tab.url || (tab as chrome.tabs.Tab & { pendingUrl?: string }).pendingUrl || "",
          active: tab.active === true,
          document_id: tabDocumentId(tab),
          in_scope: inScope,
          scope_grant: inScope ? grant! : null,
        };
      }),
    windows: windows
      .filter((item) => Number.isInteger(item.id))
      .map((item) => ({ window_id: item.id!, focused: item.focused === true, type: item.type || "normal" })),
  };
}

export function requireScope(tab: BrowserTab): void {
  if (!tab.in_scope) throw new Error("Tab is outside the approved scope. Include it before using it.");
}

async function requireCurrentScope(tab: BrowserTab): Promise<{ tab: chrome.tabs.Tab; grant: BrowserScopeGrant }> {
  const grant = tab.scope_grant;
  if (!tab.in_scope || !grant) throw new Error("Tab is outside the approved scope. Include it before using it.");
  const current = await chrome.tabs.get(tab.tab_id);
  if (!tabMatchesScopeGrant(current, grant)) {
    throw new Error("Tab changed or is outside the approved scope. Refresh tabs and include it again.");
  }
  return { tab: current, grant };
}

export async function focusTab(tab: BrowserTab): Promise<void> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  await chrome.windows.update(current.windowId, { focused: true });
  await chrome.tabs.update(current.id, { active: true });
}

export async function readTab(tab: BrowserTab): Promise<{ tab_id: number; window_id: number; title: string; url: string }> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  return {
    tab_id: current.id,
    window_id: current.windowId,
    title: current.title || "Untitled tab",
    url: current.url || "",
  };
}

async function captureWithDebugger(tab: BrowserTab): Promise<string> {
  const { tab: current, grant } = await requireCurrentScope(tab);
  if (current.id === undefined) throw new Error("Tab not found.");
  const url = current.url || grant.url;
  const attached = await chrome.runtime.sendMessage({
    type: "debugger.attach",
    tabId: current.id,
    windowId: current.windowId,
    origin: grant.origin,
    documentId: grant.document_id,
    url,
    consent: true,
  });
  if (!attached?.ok) throw new Error(attached?.error || "Debugger attach failed.");
  try {
    const response = await chrome.runtime.sendMessage({
      type: "debugger.send",
      tabId: current.id,
      method: "Page.captureScreenshot",
      params: { format: "png", fromSurface: true },
    });
    if (!response?.ok) throw new Error(response?.error || "CDP screenshot failed.");
    return `data:image/png;base64,${response.result.data}`;
  } finally {
    await chrome.runtime.sendMessage({ type: "debugger.detach", tabId: current.id });
  }
}

function withinMessageBudget(dataUrl: string): string {
  if (dataUrl.length > 900_000) {
    throw new Error("Screenshot exceeds the 1 MiB broker message budget. Resize the tab or capture a smaller region.");
  }
  return dataUrl;
}

export async function captureTab(tab: BrowserTab): Promise<string> {
  await requireCurrentScope(tab);
  await focusTab(tab);
  const data = await captureWithDebugger(tab);
  return withinMessageBudget(data);
}

export async function permissionSummary(): Promise<{ permissions: string[]; origins: string[] }> {
  const all = await chrome.permissions.getAll();
  return { permissions: all.permissions ?? [], origins: all.origins ?? [] };
}

export async function listDebuggerGrants(): Promise<number[]> {
  if (typeof chrome === "undefined" || !chrome.runtime?.sendMessage) return [];
  try {
    const response = await chrome.runtime.sendMessage({ type: "debugger.grants" });
    if (!response?.ok || !Array.isArray(response.grants)) return [];
    return response.grants
      .map((item: { tab_id?: unknown }) => Number(item?.tab_id))
      .filter((id: number) => Number.isInteger(id));
  } catch {
    return [];
  }
}

export async function createTab(
  url = "about:blank",
  options: { active?: boolean } = {},
): Promise<chrome.tabs.Tab> {
  return chrome.tabs.create({ url, active: options.active ?? false });
}

export async function navigateCurrentTab(url: string): Promise<chrome.tabs.Tab> {
  const current = await chrome.tabs.getCurrent();
  if (!current || current.id === undefined) {
    throw new Error("Same-tab links need the workspace open in a Chrome tab. Open the workspace in a tab or choose new tab.");
  }
  const updated = await chrome.tabs.update(current.id, { url });
  if (!updated) throw new Error("Chrome did not return the current tab after navigation.");
  return updated;
}

export async function closeTab(tab: BrowserTab): Promise<void> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  await chrome.tabs.remove(current.id);
}

export async function moveTab(tab: BrowserTab, index: number): Promise<void> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  if (!Number.isInteger(index) || index < 0) throw new Error("Move index must be a non-negative integer.");
  await chrome.tabs.move(current.id, { index });
}

export async function pinTab(tab: BrowserTab, pinned: boolean): Promise<void> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  await chrome.tabs.update(current.id, { pinned });
}

export async function muteTab(tab: BrowserTab, muted: boolean): Promise<void> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  await chrome.tabs.update(current.id, { muted });
}

export async function reloadTab(tab: BrowserTab, bypassCache = false): Promise<void> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  await chrome.tabs.reload(current.id, { bypassCache });
}

export async function discardTab(tab: BrowserTab): Promise<void> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  await chrome.tabs.discard(current.id);
}

export async function duplicateTab(tab: BrowserTab): Promise<chrome.tabs.Tab> {
  const current = (await requireCurrentScope(tab)).tab;
  if (current.id === undefined) throw new Error("Tab not found.");
  const created = await chrome.tabs.duplicate(current.id);
  if (!created) throw new Error("Chrome did not return the duplicated tab.");
  return created;
}

export async function groupTabs(tabs: BrowserTab[], title = "OpenBrowser scope"): Promise<number[]> {
  const included = tabs.filter((tab) => tab.in_scope);
  if (included.length === 0) throw new Error("Include at least one tab before grouping.");
  const byWindow = new Map<number, BrowserTab[]>();
  for (const tab of included) {
    const group = byWindow.get(tab.window_id) ?? [];
    group.push(tab);
    byWindow.set(tab.window_id, group);
  }
  const groupIds: number[] = [];
  for (const [windowId, windowTabs] of byWindow) {
    const current = await Promise.all(windowTabs.map((tab) => chrome.tabs.get(tab.tab_id)));
    for (const tab of current) {
      const grant = windowTabs.find((item) => item.tab_id === tab.id)?.scope_grant;
      if (!grant || !tabMatchesScopeGrant(tab, grant)) {
        throw new Error("A tab changed or left the approved scope. Refresh tabs before grouping.");
      }
    }
    const tabIds = current.map((tab) => tab.id).filter((id): id is number => Number.isInteger(id));
    if (tabIds.length === 0) continue;
    groupIds.push(await chrome.tabs.group({ tabIds, createProperties: { windowId } }));
  }
  if (groupIds.length === 0) throw new Error("No groupable tabs are available.");
  if (chrome.tabGroups?.update) {
    try {
      const granted = await chrome.permissions.request({ permissions: ["tabGroups"] });
      if (granted) {
        for (const groupId of groupIds) {
          await chrome.tabGroups.update(groupId, { title, color: "green" });
        }
      }
    } catch {
      // Grouping is already complete; the optional title needs the tabGroups grant.
    }
  }
  return groupIds;
}
