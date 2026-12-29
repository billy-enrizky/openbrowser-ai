import { describe, expect, it, vi } from "vitest";
import type { BrowserTab } from "./chrome";
import {
  MAX_MENTIONED_TABS,
  buildTabMentionContext,
  buildTabMentionProvenance,
  filterTabMentions,
  findActiveTabMention,
  insertTabMention,
  parseTabMentionIds,
  removeTabMention,
  tabMentionLabel,
  tabMentionOrigin,
  tabMentionToken,
} from "./tab-mentions";

function tab(overrides: Partial<BrowserTab> = {}): BrowserTab {
  return {
    tab_id: 1,
    window_id: 1,
    title: "Example",
    url: "https://example.com/private/path?token=secret-value#fragment",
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

describe("tab mention labels and origin", () => {
  it("prefers the workspace alias over the native title", () => {
    expect(tabMentionLabel(tab({ alias: "Docs" }))).toBe("Docs");
    expect(tabMentionLabel(tab({ alias: "  " }))).toBe("Example");
    expect(tabMentionLabel(tab({ title: "", alias: null }))).toBe("Untitled tab");
  });

  it("formats only the origin and never the URL path, query, or fragment", () => {
    expect(tabMentionOrigin(tab())).toBe("https://example.com");
    expect(tabMentionOrigin(tab({ url: "chrome://settings/privacy" }))).toBe("non-web tab");
    expect(tabMentionOrigin(tab({ url: "not a url" }))).toBe("non-web tab");
    expect(tabMentionToken(12)).toBe("@tab:12");
  });
});

describe("tab mention parsing", () => {
  it("detects an active mention at the caret across common boundaries", () => {
    expect(findActiveTabMention("@", 1)).toEqual({ start: 0, end: 1, query: "" });
    expect(findActiveTabMention("@doc", 4)).toEqual({ start: 0, end: 4, query: "doc" });
    expect(findActiveTabMention("see @exam", 9)).toEqual({ start: 4, end: 9, query: "exam" });
    expect(findActiveTabMention("[@docs]", 6)).toEqual({ start: 1, end: 6, query: "docs" });
    expect(findActiveTabMention("(@a-b)", 5)).toEqual({ start: 1, end: 5, query: "a-b" });
    expect(findActiveTabMention("see @tab:12", 11)).toBeNull();
    expect(findActiveTabMention("see @tab:12 now", 11)).toBeNull();
  });

  it("does not trigger inside an email address or past the caret", () => {
    expect(findActiveTabMention("billy@example.com", 18)).toBeNull();
    expect(findActiveTabMention("billy@example.com", 8)).toBeNull();
    expect(findActiveTabMention("plain text", 5)).toBeNull();
    expect(findActiveTabMention("@doc", -1)).toBeNull();
    expect(findActiveTabMention("@doc", 99)).toBeNull();
  });

  it("inserts a token in place, adds one trailing space, and places the caret", () => {
    const mention = findActiveTabMention("open @do now", 8)!;
    const inserted = insertTabMention("open @do now", mention, 42);
    expect(inserted.text).toBe("open @tab:42 now");
    expect(inserted.caret).toBe("open @tab:42 ".length);
    expect(insertTabMention("@", { start: 0, end: 1, query: "" }, 7)).toEqual({
      text: "@tab:7 ",
      caret: 7,
    });
    const atEnd = findActiveTabMention("look @", 6)!;
    expect(atEnd).toEqual({ start: 5, end: 6, query: "" });
    expect(insertTabMention("look @", atEnd, 7)).toEqual({ text: "look @tab:7 ", caret: 12 });
  });

  it("parses mentions once, in order, and bounded", () => {
    expect(parseTabMentionIds("@tab:3 and @tab:1 and @tab:3")).toEqual([3, 1]);
    expect(parseTabMentionIds("@tab:0 @tab:x @tab:")).toEqual([]);
    const many = Array.from({ length: MAX_MENTIONED_TABS + 5 }, (_, index) => `@tab:${index + 1}`).join(" ");
    expect(parseTabMentionIds(many)).toHaveLength(MAX_MENTIONED_TABS);
  });

  it("removes a mention token and the whitespace in front of it", () => {
    expect(removeTabMention("review @tab:4 please", 4)).toBe("review please");
    expect(removeTabMention("@tab:4 alone", 4)).toBe("alone");
    expect(removeTabMention("nothing here", 4)).toBe("nothing here");
  });
});

describe("tab mention filtering and provenance", () => {
  const tabs = [
    tab({ tab_id: 1, window_id: 7, title: "GitHub pull request", url: "https://github.com/a/b/pull/1" }),
    tab({ tab_id: 2, window_id: 7, title: "Docs", alias: "Runbook", url: "https://docs.example.com/runbook" }),
    tab({ tab_id: 3, window_id: 8, title: "Settings", url: "chrome://settings" }),
  ];

  it("filters by alias, title, origin, window, and tab id with AND semantics", () => {
    expect(filterTabMentions(tabs, "").map((item) => item.tab_id)).toEqual([1, 2, 3]);
    expect(filterTabMentions(tabs, "runbook").map((item) => item.tab_id)).toEqual([2]);
    expect(filterTabMentions(tabs, "github pull").map((item) => item.tab_id)).toEqual([1]);
    expect(filterTabMentions(tabs, "window 8").map((item) => item.tab_id)).toEqual([3]);
    expect(filterTabMentions(tabs, "tab 3").map((item) => item.tab_id)).toEqual([3]);
    expect(filterTabMentions(tabs, "docs runbook").map((item) => item.tab_id)).toEqual([2]);
  });

  it("builds provenance with tab id, origin, and scope only", () => {
    const text = "check @tab:1 and @tab:2";
    const provenance = buildTabMentionProvenance(text, tabs);
    expect(provenance).toEqual({
      mentioned_tab_count: 2,
      mentioned_tabs: "tab:1@https://github.com#not-scoped,tab:2@https://docs.example.com#not-scoped",
    });
    const serialized = JSON.stringify(provenance);
    expect(serialized).not.toContain("/private/path");
    expect(serialized).not.toContain("token=");
    expect(serialized).not.toContain("fragment");
    expect(serialized).not.toContain("Runbook");
    expect(serialized).not.toContain("GitHub pull request");
  });

  it("marks unknown tabs as missing and reflects live scope state", () => {
    const scoped = tabs.map((item) => (item.tab_id === 1 ? { ...item, in_scope: true } : item));
    expect(buildTabMentionProvenance("@tab:1 @tab:99", scoped)).toEqual({
      mentioned_tab_count: 2,
      mentioned_tabs: "tab:1@https://github.com#in-scope,tab:99@missing#unknown",
    });
    expect(buildTabMentionProvenance("@tab:3", tabs).mentioned_tabs).toBe("tab:3@non-web#not-scoped");
    expect(buildTabMentionProvenance("no mentions", tabs)).toEqual({ mentioned_tab_count: 0 });
  });

  it("attaches a bounded snapshot only for in-scope mentions and keeps origins sanitized", async () => {
    const scoped = [
      tab({ tab_id: 1, title: "GitHub pull request", url: "https://github.com/a/b/pull/1?token=secret#frag", in_scope: true }),
      tab({ tab_id: 2, title: "Docs", url: "https://docs.example.com/runbook", in_scope: false }),
    ];
    const snapshot = vi.fn(async () => ({
      title: "Pull request page",
      url: "https://github.com/a/b/pull/1?token=secret",
      text: "Visible body",
      truncated: false,
    }));
    const context = await buildTabMentionContext("@tab:1 @tab:2 @tab:99", scoped, {
      agentBrowserAccess: true,
      snapshot,
    });
    expect(snapshot).toHaveBeenCalledTimes(1);
    expect(context).toEqual([
      {
        tab_id: 1,
        scope: "in-scope",
        title: "Pull request page",
        url: "https://github.com",
        text: "Visible body",
        truncated: false,
      },
      { tab_id: 2, scope: "not-scoped" },
      { tab_id: 99, scope: "missing" },
    ]);
    const serialized = JSON.stringify(context);
    expect(serialized).not.toContain("/a/b/pull/1");
    expect(serialized).not.toContain("token=secret");
    expect(serialized).not.toContain("#frag");
  });

  it("marks mentions disabled when agent browser access is off and never reads them", async () => {
    const snapshot = vi.fn();
    const context = await buildTabMentionContext(
      "@tab:1 @tab:99",
      [tab({ tab_id: 1, in_scope: true })],
      { agentBrowserAccess: false, snapshot },
    );
    expect(snapshot).not.toHaveBeenCalled();
    expect(context).toEqual([
      { tab_id: 1, scope: "disabled" },
      { tab_id: 99, scope: "missing" },
    ]);
  });

  it("falls back to in-scope metadata when a snapshot fails and clips oversized fields", async () => {
    const failed = await buildTabMentionContext(
      "@tab:1",
      [tab({ tab_id: 1, title: "Example", url: "https://example.com/private", in_scope: true })],
      { snapshot: vi.fn(async () => { throw new Error("debugger unavailable"); }) },
    );
    expect(failed).toEqual([
      { tab_id: 1, scope: "in-scope", title: "Example", url: "https://example.com", truncated: false },
    ]);

    const clipped = await buildTabMentionContext(
      "@tab:1",
      [tab({ tab_id: 1, in_scope: true })],
      {
        snapshot: vi.fn(async () => ({
          title: "t".repeat(400),
          url: "https://example.com",
          text: "x".repeat(5000),
          truncated: false,
        })),
      },
    );
    expect(clipped[0].title).toHaveLength(300);
    expect(clipped[0].text).toHaveLength(4000);
    expect(clipped[0].truncated).toBe(true);
  });
});
