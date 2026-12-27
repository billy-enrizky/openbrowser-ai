import { describe, expect, it } from "vitest";
import type { BrowserTab } from "./chrome";
import {
  consumeUserBrowserRequestToken,
  normalizeTabActivity,
  releaseUserBrowserRequestToken,
  tabActivityActionLabel,
  tabActivityActorLabel,
  userBrowserRequestParams,
} from "./tab-activity";

function tab(overrides: Partial<BrowserTab> = {}): BrowserTab {
  return {
    tab_id: 11,
    window_id: 2,
    title: "Example Tab",
    alias: null,
    url: "https://example.com/private?token=secret#fragment",
    active: true,
    in_scope: true,
    index: 0,
    pinned: false,
    muted: false,
    audible: false,
    discarded: false,
    group_id: -1,
    status: "complete",
    scope_grant: { tab_id: 11, window_id: 2, origin: "https://example.com", document_id: "doc", url: "https://example.com/private?token=secret" },
    ...overrides,
  };
}

describe("tab activity normalization", () => {
  it("attributes explicit user and agent actions without inferring from timing", () => {
    const summary = normalizeTabActivity([
      { action: "focus", tab_id: 11, requested_by: "user", at: "2026-12-27T10:00:00Z" },
      { action: "tab.read", tab_id: 11, requested_by: "agent", at: "2026-12-27T10:00:01Z" },
      { action: "screenshot", tab_id: 11, source: "broker", at: "2026-12-27T10:00:02Z" },
      { action: "focus", tab_id: 11, at: "2026-12-27T10:00:03Z" },
    ], { threadId: "thread-1", activeRunId: "run-1", tabs: [tab()] });
    expect(summary.items.map((item) => item.actor)).toEqual(["user", "agent", "agent", "user"]);
    expect(summary.items.every((item) => item.run_id === null)).toBe(true);
    expect(summary.currentRun).toHaveLength(0);
    expect(summary.recent.every((item) => item.scope === "recent")).toBe(true);
  });

  it("binds to the current run only when an explicit matching run id is present", () => {
    const summary = normalizeTabActivity([
      { action: "focus", tab_id: 11, requested_by: "agent", run_id: "run-current", thread_id: "thread-1", at: "2026-12-27T10:00:00Z" },
      { action: "read", tab_id: 11, requested_by: "agent", run_id: "run-old", thread_id: "thread-1", at: "2026-12-27T10:00:01Z" },
      { action: "screenshot", tab_id: 11, requested_by: "agent", run_id: "run-current", thread_id: "thread-2", at: "2026-12-27T10:00:02Z" },
    ], { threadId: "thread-1", activeRunId: "run-current", tabs: [tab()] });
    expect(summary.currentRun).toHaveLength(1);
    expect(summary.currentRun[0].action).toBe("focus");
    expect(summary.recent).toHaveLength(1);
    expect(summary.recent[0].run_id).toBe("run-old");
    expect(summary.items.some((item) => item.thread_id === "thread-2")).toBe(false);
  });

  it("never carries full URLs into activity labels or origins", () => {
    const summary = normalizeTabActivity([
      {
        action: "read",
        tab_id: 11,
        requested_by: "agent",
        title: "Example Tab",
        url: "https://example.com/private?token=secret#fragment",
        origin: "https://example.com/private?token=secret",
        at: "2026-12-27T10:00:00Z",
      },
    ], { threadId: "thread-1", activeRunId: null, tabs: [tab()] });
    expect(summary.items[0].origin).toBe("https://example.com");
    expect(JSON.stringify(summary.items)).not.toContain("secret");
    expect(JSON.stringify(summary.items)).not.toContain("/private");
  });

  it("keeps rejected out-of-scope agent actions visible as blocked", () => {
    const summary = normalizeTabActivity([
      { action: "tab.read", tab_id: 99, window_id: 3, tab_title: "Private tab", requested_by: "agent", in_scope: false, outcome: "rejected", error_code: "outside_scope", at: "2026-12-27T10:00:00Z" },
    ], { threadId: "thread-1", activeRunId: null, tabs: [] });
    expect(summary.items).toHaveLength(1);
    expect(summary.items[0]).toMatchObject({ actor: "agent", outcome: "rejected", in_scope: false, error_code: "outside_scope" });
    expect(tabActivityActionLabel(summary.items[0])).toBe("Blocked metadata read");
  });

  it("uses aliases first, sanitizes control characters, and remembers the latest action per tab", () => {
    const summary = normalizeTabActivity([
      { action: "focus", tab_id: 11, requested_by: "agent", at: "2026-12-27T10:00:00Z" },
      { action: "screenshot", tab_id: 11, requested_by: "user", at: "2026-12-27T10:00:05Z" },
      { action: "read", tab_id: 12, tab_title: "Line\u0000Break\u202eTitle", requested_by: "agent", at: "2026-12-27T10:00:02Z" },
    ], { threadId: "thread-1", activeRunId: null, tabs: [tab({ alias: "Docs workspace" })] });
    expect(summary.latestByTab.get(11)?.action).toBe("screenshot");
    const last = summary.items.find((item) => item.tab_id === 12);
    expect(last?.label).toBe("Line BreakTitle");
  });

  it("aggregates totals, per-tab actions, and creation attribution from filtered rows", () => {
    const summary = normalizeTabActivity([
      { action: "create", tab_id: 11, requested_by: "agent", run_id: "run-1", thread_id: "thread-1", at: "2026-12-27T10:00:00Z" },
      { action: "focus", tab_id: 11, requested_by: "agent", run_id: "run-1", thread_id: "thread-1", at: "2026-12-27T10:00:01Z" },
      { action: "create", tab_id: 12, requested_by: "agent", outcome: "rejected", thread_id: "thread-1", at: "2026-12-27T10:00:02Z" },
      { action: "close", tab_id: 13, requested_by: "user", thread_id: "thread-1", at: "2026-12-27T10:00:03Z" },
      { action: "read", tab_id: 14, requested_by: "agent", outcome: "failed", thread_id: "thread-1", at: "2026-12-27T10:00:04Z" },
      { action: "focus", tab_id: 11, requested_by: "user", thread_id: "thread-2", at: "2026-12-27T10:00:05Z" },
    ], { threadId: "thread-1", activeRunId: "run-1", tabs: [tab(), tab({ tab_id: 12, window_id: 2 })] });
    expect(summary.counts).toEqual({ total: 5, tabs: 4, agent: 4, user: 1, created: 1, closed: 1, blocked: 1, failed: 1 });
    expect(summary.createdByTab.get(11)).toBe("agent");
    expect(summary.createdByTab.has(12)).toBe(false);
    expect(summary.tabStats.get(11)).toMatchObject({ total: 2, agent: 2, user: 0 });
    expect(summary.tabStats.get(11)?.latest.action).toBe("focus");
    expect(summary.tabStats.get(11)?.latest.actor).toBe("agent");
    expect(JSON.stringify(summary.counts)).not.toContain("secret");
  });
});

describe("user browser request token", () => {
  it("marks only the matching reverse RPC as a user action and can be released on failure", () => {
    const request = userBrowserRequestParams({ tab_id: 11, window_id: 2 });
    expect(consumeUserBrowserRequestToken(request)).toBe(true);
    expect(consumeUserBrowserRequestToken(request)).toBe(false);
    const failed = userBrowserRequestParams({ tab_id: 11, window_id: 2 });
    releaseUserBrowserRequestToken(failed);
    expect(consumeUserBrowserRequestToken(failed)).toBe(false);
  });

  it("formats exact actor and action labels", () => {
    expect(tabActivityActorLabel("agent")).toBe("Agent");
    expect(tabActivityActorLabel("user")).toBe("You");
    expect(tabActivityActionLabel({ action: "screenshot", outcome: "ok" })).toBe("Captured tab screenshot");
    expect(tabActivityActionLabel({ action: "focus", outcome: "failed" })).toBe("Focus failed");
  });
});
