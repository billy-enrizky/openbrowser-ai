import type { BrokerClient } from "./protocol";
import { closeTab, createTab, discardTab, duplicateTab, groupTabs, moveTab, muteTab, pinTab, reloadTab, type BrowserTab } from "./chrome";
import {
  performTabAction,
  recordDeclinedTabAction,
  tabAuditTargetFromChromeTab,
  tabAuditTargetFromTab,
  type TabAuditUndo,
} from "./tab-audit";

export const CLOSE_TAB_UNDO: TabAuditUndo = "unavailable_with_reason";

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
    () => closeTab(tab),
  );
  return { closed: true, declined: false };
}

export function moveAuditedTab(broker: BrokerClient, tab: BrowserTab, index: number): Promise<void> {
  return performTabAction(
    broker,
    { intent: "move_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => moveTab(tab, index),
  );
}

export function pinAuditedTab(broker: BrokerClient, tab: BrowserTab, pinned: boolean): Promise<void> {
  return performTabAction(
    broker,
    { intent: "pin_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => pinTab(tab, pinned),
  );
}

export function muteAuditedTab(broker: BrokerClient, tab: BrowserTab, muted: boolean): Promise<void> {
  return performTabAction(
    broker,
    { intent: "mute_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => muteTab(tab, muted),
  );
}

export function reloadAuditedTab(broker: BrokerClient, tab: BrowserTab, bypassCache = false): Promise<void> {
  return performTabAction(
    broker,
    { intent: "reload_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => reloadTab(tab, bypassCache),
  );
}

export function discardAuditedTab(broker: BrokerClient, tab: BrowserTab): Promise<void> {
  return performTabAction(
    broker,
    { intent: "discard_tab", approval: "user_confirmed", targets: [tabAuditTargetFromTab(tab)], undo: "not_applicable" },
    () => discardTab(tab),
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
    () => duplicateTab(tab),
  );
}
