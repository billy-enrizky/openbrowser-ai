import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrowserTab } from "../lib/chrome";
import { TabActivityPanel } from "./TabActivityPanel";

function tab(id: number, overrides: Partial<BrowserTab> = {}): BrowserTab {
  return {
    tab_id: id,
    window_id: id < 20 ? 1 : 2,
    title: `Tab ${id}`,
    alias: null,
    url: `https://example.com/tab-${id}?token=secret-${id}#private`,
    active: false,
    in_scope: false,
    index: id % 10,
    pinned: false,
    muted: false,
    audible: false,
    discarded: false,
    group_id: -1,
    status: "complete",
    scope_grant: null,
    ...overrides,
  };
}

describe("TabActivityPanel", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  function render(props: React.ComponentProps<typeof TabActivityPanel>) {
    act(() => {
      root.render(<TabActivityPanel {...props} />);
    });
  }

  it("renders thread activity without dumping the open tab inventory", async () => {
    const tabs = [
      tab(11, { title: "Native docs", alias: "Docs", active: true, in_scope: true, scope_grant: { tab_id: 11, window_id: 1, origin: "https://example.com", document_id: "d", url: "https://example.com/tab-11?token=secret-11" } }),
      tab(12, { title: "Public page", in_scope: false }),
    ];
    const actions = [
      { action: "focus", tab_id: 11, tab_title: "Docs", alias: "Docs", requested_by: "agent", in_scope: true, at: "2026-12-27T10:00:00Z" },
      { action: "read", tab_id: 12, tab_title: "Public page", requested_by: "user", in_scope: false, at: "2026-12-27T10:00:01Z" },
    ];
    render({ tabs, actions, threadId: "thread-1", activeRunId: null, onOpenBrowser: vi.fn() });
    await act(async () => undefined);

    expect(container.querySelector("[data-testid=thread-tab-summary]")?.textContent).toBe("2 activities");
    expect(container.querySelector("[data-testid=thread-tab-digest]")?.textContent).toContain("across 2 tabs");
    expect(container.querySelector("[data-testid=thread-tab-stat-agent]")?.textContent).toBe("Agent 1");
    expect(container.querySelector("[data-testid=thread-tab-stat-user]")?.textContent).toBe("You 1");

    const rows = Array.from(container.querySelectorAll("[data-testid=thread-tab-activity-item]"));
    expect(rows.map((row) => row.getAttribute("data-actor"))).toEqual(["user", "agent"]);
    expect(rows[1]?.textContent).toContain("Focused tab");
    expect(rows[1]?.textContent).toContain("Docs");
    expect(rows[1]?.textContent).toContain("In scope");
    expect(rows[0]?.textContent).toContain("Read tab metadata");
    expect(rows[0]?.textContent).toContain("Out of scope");

    expect(container.querySelector("[data-testid=thread-live-tabs]")).toBeNull();
    expect(container.querySelectorAll(".thread-live-tab")).toHaveLength(0);
    expect(container.textContent).not.toContain("live /");
    expect(container.textContent).not.toContain("Show all 2 tabs");
    expect(container.textContent).not.toContain("secret");
    expect(container.textContent).not.toContain("/tab-11");
    expect(container.textContent).not.toContain("#private");
  });

  it("summarizes activity totals and counts agent-created and failed tab actions", async () => {
    const tabs = [
      tab(11, { in_scope: true }),
      tab(12, { title: "Agent research", in_scope: true }),
    ];
    const actions = [
      { action: "create", tab_id: 12, requested_by: "agent", run_id: "run-1", thread_id: "thread-1", at: "2026-12-27T10:00:00Z" },
      { action: "focus", tab_id: 11, requested_by: "user", thread_id: "thread-1", at: "2026-12-27T10:00:01Z" },
      { action: "focus", tab_id: 11, requested_by: "agent", run_id: "run-1", thread_id: "thread-1", at: "2026-12-27T10:00:02Z" },
      { action: "create", tab_id: 13, requested_by: "agent", outcome: "rejected", error_code: "outside_scope", run_id: "run-1", thread_id: "thread-1", at: "2026-12-27T10:00:03Z" },
      { action: "close", tab_id: 13, requested_by: "agent", run_id: "run-1", thread_id: "thread-1", at: "2026-12-27T10:00:04Z" },
      { action: "read", tab_id: 14, requested_by: "agent", outcome: "failed", error_code: "tab_not_found", run_id: "run-1", thread_id: "thread-1", at: "2026-12-27T10:00:05Z" },
      { action: "focus", tab_id: 11, requested_by: "agent", thread_id: "thread-2", at: "2026-12-27T10:00:06Z" },
    ];
    render({ tabs, actions, threadId: "thread-1", activeRunId: "run-1", runActive: true });
    await act(async () => undefined);

    expect(container.querySelector("[data-testid=thread-tab-summary]")?.textContent).toBe("6 activities");
    const digest = container.querySelector("[data-testid=thread-tab-digest]");
    expect(digest?.textContent).toContain("across 4 tabs");
    expect(container.querySelector("[data-testid=thread-tab-stat-agent]")?.textContent).toBe("Agent 5");
    expect(container.querySelector("[data-testid=thread-tab-stat-user]")?.textContent).toBe("You 1");
    expect(container.querySelector("[data-testid=thread-tab-stat-opened]")?.textContent).toBe("1 opened");
    expect(container.querySelector("[data-testid=thread-tab-stat-closed]")?.textContent).toBe("1 closed");
    expect(container.querySelector("[data-testid=thread-tab-stat-blocked]")?.textContent).toBe("1 blocked");
    expect(container.querySelector("[data-testid=thread-tab-stat-failed]")?.textContent).toBe("1 failed");
    expect(container.textContent).not.toContain("secret");
  });

  it("separates explicitly run-bound actions from unbound recent actions", async () => {
    const tabs = [tab(11, { in_scope: true })];
    const actions = [
      { action: "focus", tab_id: 11, requested_by: "agent", run_id: "run-current", thread_id: "thread-1", in_scope: true, at: "2026-12-27T10:00:00Z" },
      { action: "read", tab_id: 11, requested_by: "agent", run_id: "run-old", thread_id: "thread-1", in_scope: true, at: "2026-12-27T10:00:01Z" },
      { action: "screenshot", tab_id: 11, requested_by: "user", in_scope: true, at: "2026-12-27T10:00:02Z" },
    ];
    render({ tabs, actions, threadId: "thread-1", activeRunId: "run-current", runActive: true });
    await act(async () => undefined);
    const current = container.querySelector("[data-testid=thread-tab-activity-current]");
    expect(current?.textContent).toContain("This run");
    expect(current?.textContent).toContain("Focused tab");
    expect(current?.textContent).not.toContain("Read tab metadata");
    expect(current?.textContent).not.toContain("Captured tab screenshot");
    const recent = container.querySelector("[data-testid=thread-tab-activity-recent]");
    expect(recent?.textContent).toContain("Other activity");
    expect(recent?.textContent).toContain("Read tab metadata");
    expect(recent?.textContent).toContain("Earlier run");
    expect(recent?.textContent).toContain("Captured tab screenshot");
    expect(recent?.textContent).toContain("You");
  });

  it("shows blocked out-of-scope agent actions as visible failures without page content", async () => {
    render({
      tabs: [tab(11, { in_scope: false })],
      actions: [{
        action: "tab.read",
        tab_id: 11,
        window_id: 1,
        tab_title: "Private page",
        requested_by: "agent",
        in_scope: false,
        outcome: "rejected",
        error_code: "outside_scope",
        at: "2026-12-27T10:00:00Z",
      }],
      threadId: "thread-1",
      activeRunId: null,
    });
    await act(async () => undefined);
    const row = container.querySelector("[data-testid=thread-tab-activity-item]");
    expect(row?.getAttribute("data-outcome")).toBe("rejected");
    expect(row?.getAttribute("data-in-scope")).toBe("false");
    expect(row?.textContent).toContain("Blocked metadata read");
    expect(row?.textContent).toContain("Blocked");
    expect(row?.textContent).toContain("outside_scope");
    expect(row?.textContent).not.toContain("secret");
  });

  it("renders nothing for open tabs when the thread has no browser activity", async () => {
    const openTabs = Array.from({ length: 19 }, (_, index) => tab(100 + index));
    render({ tabs: openTabs, actions: [], threadId: "thread-1", activeRunId: null, onOpenBrowser: vi.fn() });
    await act(async () => undefined);
    expect(container.querySelector("[data-testid=thread-tab-activity]")).toBeNull();
    expect(container.textContent).toBe("");
  });

  it("expands long activity lists and calls the browser inspector opener", async () => {
    const open = vi.fn();
    const actions = Array.from({ length: 8 }, (_, index) => ({
      action: "read",
      tab_id: 11,
      requested_by: "agent",
      thread_id: "thread-1",
      at: `2026-12-27T10:00:0${index}Z`,
    }));
    render({ tabs: [tab(11, { in_scope: true })], actions, threadId: "thread-1", activeRunId: null, onOpenBrowser: open });
    await act(async () => undefined);
    expect(container.querySelectorAll("[data-testid=thread-tab-activity-item]")).toHaveLength(6);
    const showAll = container.querySelector("[data-testid=thread-tab-activity-show-all]") as HTMLButtonElement;
    expect(showAll.textContent).toContain("Show all 8 activities");
    await act(async () => {
      showAll.click();
    });
    expect(container.querySelectorAll("[data-testid=thread-tab-activity-item]")).toHaveLength(8);
    await act(async () => {
      (container.querySelector("[data-testid=thread-open-browser]") as HTMLButtonElement).click();
    });
    expect(open).toHaveBeenCalledTimes(1);

    render({ tabs: [], actions: [], threadId: "thread-1", activeRunId: null });
    expect(container.querySelector("[data-testid=thread-tab-activity]")).toBeNull();
  });
});
