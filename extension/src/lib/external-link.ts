import type { BrokerClient } from "./protocol";
import { createTab, navigateCurrentTab } from "./chrome";
import {
  performTabAction,
  recordDeclinedTabAction,
  tabAuditTargetFromChromeTab,
} from "./tab-audit";

export type OpenLinksBehavior = "new-tab" | "same-tab" | "ask";

export interface OpenExternalLinkOptions {
  forceNewTab?: boolean;
  confirm?: (message: string) => boolean;
}

export type OpenExternalLinkResult = "opened" | "declined";

export function openLinksBehaviorFromPreferences(
  preferences: Record<string, unknown> | null | undefined,
): OpenLinksBehavior {
  const value = preferences?.open_links_behavior;
  if (value === "same-tab" || value === "ask") return value;
  return "new-tab";
}

export function externalLinkUrl(raw: string): string | null {
  try {
    const url = new URL(raw);
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    return url.href;
  } catch {
    return null;
  }
}

export async function openExternalLink(
  broker: BrokerClient,
  rawUrl: string,
  behavior: OpenLinksBehavior,
  options: OpenExternalLinkOptions = {},
): Promise<OpenExternalLinkResult> {
  const url = externalLinkUrl(rawUrl);
  if (!url) throw new Error("Only HTTP and HTTPS links can be opened.");
  const resolved = options.forceNewTab ? "new-tab" : behavior;
  if (resolved === "ask") {
    const confirm = options.confirm ?? ((message: string) => window.confirm(message));
    if (!confirm(`Open this link in a new tab?\n\n${url}`)) {
      await recordDeclinedTabAction(broker, {
        intent: "open_url",
        targets: [],
        undo: "not_applicable",
      });
      return "declined";
    }
  }
  if (resolved === "same-tab") {
    await performTabAction(
      broker,
      {
        intent: "open_url",
        approval: "user_confirmed",
        targets: (tab) => [tabAuditTargetFromChromeTab(tab)],
        undo: "not_applicable",
      },
      () => navigateCurrentTab(url),
    );
    return "opened";
  }
  await performTabAction(
    broker,
    {
      intent: "open_url",
      approval: "user_confirmed",
      targets: (tab) => [tabAuditTargetFromChromeTab(tab)],
      undo: "not_applicable",
    },
    () => createTab(url, { active: true }),
  );
  return "opened";
}
