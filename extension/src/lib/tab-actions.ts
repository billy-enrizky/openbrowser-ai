import type { BrokerClient } from "./protocol";
import {
  closeUserTab,
  closeUserTabs,
  createTab,
  discardUserTab,
  duplicateUserTab,
  groupTabs,
  isWorkspaceTabUrl,
  moveUserTab,
  muteUserTab,
  navigateUserTab,
  pinUserTab,
  reloadUserTab,
  type BrowserTab,
} from "./chrome";
import { renameTabAlias, type TabAliasRecord } from "./tab-aliases";
import {
  performTabAction,
  recordDeclinedTabAction,
  tabAuditTargetFromChromeTab,
  tabAuditTargetFromTab,
  type TabAuditUndo,
} from "./tab-audit";

export const CLOSE_TAB_UNDO: TabAuditUndo = "unavailable_with_reason";
export const TAB_AUDIT_CLOSE_BATCH_SIZE = 32;

export function openAuditedAddress(
  broker: BrokerClient,
  intent: "open_url" | "open_search",
  url: string,
): Promise<chrome.tabs.Tab> {
  return performTabAction(
    broker,
    {
      intent,
      approval: "user_confirmed",
      targets: (created) => [tabAuditTargetFromChromeTab(created)],
      undo: "not_applicable",
    },
    () => createTab(url),
  );
}

export function createAuditedTab(broker: BrokerClient, url = "about:blank"): Promise<chrome.tabs.Tab> {
  return openAuditedAddress(broker, "open_url", url);
}

export function groupAuditedTabs(broker: BrokerClient, tabs: BrowserTab[]): Promise<number[]> {
  return performTabAction(
    broker,
    {
      intent: "group_tabs",
      approval: "user_confirmed",
      targets: tabs.filter((tab) => tab.in_scope).map(tabAuditTargetFromTab),
      undo: "not_applicable",
    },
    () => groupTabs(tabs),
  );
}

export async function closeAuditedTab(
  broker: BrokerClient,
  tab: BrowserTab,
  confirmation: string,
): Promise<{ closed: boolean; declined: boolean }> {
  const target = tabAuditTargetFromTab(tab);
  if (!window.confirm(confirmation)) {
    await recordDeclinedTabAction(broker, {
      intent: "close_tab",
      targets: [target],
      undo: CLOSE_TAB_UNDO,
    });
    return { closed: false, declined: true };
  }
  await performTabAction(
    broker,
    {
      intent: "close_tab",
      approval: "user_confirmed",
      targets: [target],
      undo: CLOSE_TAB_UNDO,
    },
    () => closeUserTab(tab),
  );
  return { closed: true, declined: false };
}

export async function closeOtherAuditedTabs(
  broker: BrokerClient,
  tabs: BrowserTab[],
  protectedTabIds: number[] = [],
): Promise<{ closed: number; declined: boolean }> {
  const protectedIds = new Set(protectedTabIds.filter((id) => Number.isInteger(id)));
  const candidates = tabs.filter((tab) => !protectedIds.has(tab.tab_id) && !isWorkspaceTabUrl(tab.url));
  if (candidates.length === 0) return { closed: 0, declined: false };
  const noun = candidates.length === 1 ? "tab" : "tabs";
  if (!window.confirm(`Close ${candidates.length} ${noun}? The OpenBrowser workspace tab stays open.`)) {
    await recordDeclinedTabAction(broker, {
      intent: "close_tabs_matching",
      targets: candidates.slice(0, TAB_AUDIT_CLOSE_BATCH_SIZE).map(tabAuditTargetFromTab),
      undo: CLOSE_TAB_UNDO,
    });
    return { closed: 0, declined: true };
  }
  let closed = 0;
  for (let offset = 0; offset < candidates.length; offset += TAB_AUDIT_CLOSE_BATCH_SIZE) {
    const batch = candidates.slice(offset, offset + TAB_AUDIT_CLOSE_BATCH_SIZE);
    await performTabAction(
      broker,
      {
        intent: "close_tabs_matching",
        approval: "user_confirmed",
        targets: batch.map(tabAuditTargetFromTab),
        undo: CLOSE_TAB_UNDO,
      },
      () => closeUserTabs(batch.map((tab) => tab.tab_id)),
    );
    closed += batch.length;
  }
  return { closed, declined: false };
}

export function navigateAuditedTab(broker: BrokerClient, tab: BrowserTab, url: string): Promise<chrome.tabs.Tab> {
  return performTabAction(
    broker,
    {
      intent: "navigate_tab",
      approval: "user_confirmed",
      targets: (updated) => [tabAuditTargetFromChromeTab(updated)],
      undo: "not_applicable",
    },
    () => navigateUserTab(tab, url),
  );
}

export function renameAuditedTab(broker: BrokerClient, tab: BrowserTab, alias: string): Promise<TabAliasRecord | null> {
  return performTabAction(
    broker,
    {
      intent: "rename_tab",
      approval: "user_confirmed",
      targets: [tabAuditTargetFromTab(tab)],
      undo: "not_applicable",
    },
    () => renameTabAlias(tab, alias),
  );
}

export function moveAuditedTab(broker: BrokerClient, tab: BrowserTab, index: number): Promise<void> {
  return performTabAction(
    broker,
    { intent: "move_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => moveUserTab(tab, index),
  );
}

export function pinAuditedTab(broker: BrokerClient, tab: BrowserTab, pinned: boolean): Promise<void> {
  return performTabAction(
    broker,
    { intent: "pin_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => pinUserTab(tab, pinned),
  );
}

export function muteAuditedTab(broker: BrokerClient, tab: BrowserTab, muted: boolean): Promise<void> {
  return performTabAction(
    broker,
    { intent: "mute_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => muteUserTab(tab, muted),
  );
}

export function reloadAuditedTab(broker: BrokerClient, tab: BrowserTab, bypassCache = false): Promise<void> {
  return performTabAction(
    broker,
    { intent: "reload_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => reloadUserTab(tab, bypassCache),
  );
}

export function discardAuditedTab(broker: BrokerClient, tab: BrowserTab): Promise<void> {
  return performTabAction(
    broker,
    { intent: "discard_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => discardUserTab(tab),
  );
}

export function duplicateAuditedTab(broker: BrokerClient, tab: BrowserTab): Promise<chrome.tabs.Tab> {
  return performTabAction(
    broker,
    {
      intent: "duplicate_tab",
      approval: "user_confirmed",
      targets: (created) => [tabAuditTargetFromChromeTab(created)],
      undo: "not_applicable",
    },
    () => duplicateUserTab(tab),
  );
}
