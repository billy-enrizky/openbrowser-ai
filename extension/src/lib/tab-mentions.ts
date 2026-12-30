import {
  PAGE_SNAPSHOT_TEXT_LIMIT,
  PAGE_SNAPSHOT_TITLE_LIMIT,
  tabOrigin,
  type BrowserTab,
  type PageSnapshot,
} from "./chrome";

export const MAX_MENTIONED_TABS = 16;
const MENTION_RE = /@tab:(\d+)\b/g;

export interface ActiveTabMention {
  start: number;
  end: number;
  query: string;
}

export interface TabMentionProvenance {
  mentioned_tab_count: number;
  mentioned_tabs?: string;
}

export type TabMentionContextScope = "in-scope" | "not-scoped" | "missing" | "disabled";

export interface TabMentionContextEntry {
  tab_id: number;
  scope: TabMentionContextScope;
  title?: string;
  url?: string;
  text?: string;
  truncated?: boolean;
}

export function tabMentionLabel(tab: BrowserTab): string {
  return tab.alias?.trim() || tab.title || "Untitled tab";
}

export function tabMentionOrigin(tab: BrowserTab): string {
  return tabOrigin(tab.url) ?? "non-web tab";
}

export function tabMentionToken(tabId: number): string {
  return `@tab:${tabId}`;
}

export function parseTabMentionIds(text: string): number[] {
  const ids: number[] = [];
  const seen = new Set<number>();
  MENTION_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = MENTION_RE.exec(text)) !== null) {
    const id = Number(match[1]);
    if (!Number.isInteger(id) || id < 1 || seen.has(id)) continue;
    seen.add(id);
    ids.push(id);
    if (ids.length >= MAX_MENTIONED_TABS) break;
  }
  return ids;
}

export function findActiveTabMention(text: string, caret: number): ActiveTabMention | null {
  if (!Number.isInteger(caret) || caret < 0 || caret > text.length) return null;
  const before = text.slice(0, caret);
  const match = /(?:^|[\s([{"'])@([A-Za-z0-9_.:/-]*)$/.exec(before);
  if (!match) return null;
  const query = match[1];
  if (/^tab:\d+$/.test(query)) return null;
  return { start: caret - query.length - 1, end: caret, query };
}

export function insertTabMention(
  text: string,
  mention: ActiveTabMention,
  tabId: number,
): { text: string; caret: number } {
  const token = tabMentionToken(tabId);
  const before = text.slice(0, mention.start);
  const after = text.slice(mention.end);
  let next = `${before}${token}${after}`;
  let caret = before.length + token.length;
  if (caret < next.length && /\s/.test(next[caret])) {
    caret += 1;
  } else {
    next = `${next.slice(0, caret)} ${next.slice(caret)}`;
    caret += 1;
  }
  return { text: next, caret };
}

export function removeTabMention(text: string, tabId: number): string {
  const escaped = tabMentionToken(tabId).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return text.replace(new RegExp(`\\s?${escaped}\\b`, "g"), "").replace(/^\s+/, "");
}

export function filterTabMentions(tabs: BrowserTab[], query: string): BrowserTab[] {
  const needle = query.trim().toLowerCase();
  if (!needle) return tabs;
  return tabs.filter((tab) => {
    const haystack = [
      tabMentionLabel(tab),
      tab.title,
      tabMentionOrigin(tab),
      `window ${tab.window_id}`,
      `tab ${tab.tab_id}`,
    ].join(" ").toLowerCase();
    return needle.split(/\s+/).every((part) => haystack.includes(part));
  });
}

export function buildTabMentionProvenance(
  text: string,
  tabs: BrowserTab[],
  context: TabMentionContextEntry[] = [],
): TabMentionProvenance {
  const ids = parseTabMentionIds(text);
  if (ids.length === 0) return { mentioned_tab_count: 0 };
  const byId = new Map(tabs.map((tab) => [tab.tab_id, tab]));
  const contextScopeById = new Map(context.map((entry) => [entry.tab_id, entry.scope]));
  const entries: string[] = [];
  for (const id of ids) {
    const tab = byId.get(id);
    const origin = tab ? tabOrigin(tab.url) ?? "non-web" : "missing";
    const scope = tab
      ? contextScopeById.get(id) ?? (tab.in_scope ? "in-scope" : "not-scoped")
      : "unknown";
    const entry = `tab:${id}@${origin}#${scope}`;
    if ([...entries, entry].join(",").length > 480) break;
    entries.push(entry);
  }
  return entries.length > 0
    ? { mentioned_tab_count: ids.length, mentioned_tabs: entries.join(",") }
    : { mentioned_tab_count: ids.length };
}

function clipMentionText(value: string | undefined, limit: number): { text?: string; truncated: boolean } {
  if (typeof value !== "string") return { truncated: false };
  const clean = value.split("\u0000").join("");
  const chars = Array.from(clean);
  const clipped = chars.slice(0, limit).join("");
  return { text: clipped.length > 0 ? clipped : undefined, truncated: chars.length > limit };
}

/**
 * Builds the bounded broker mention context for tabs mentioned with @tab:<id>.
 * A mention is the user's explicit consent to read that tab for this message:
 * every existing mentioned tab gets its title and sanitized origin while agent
 * browser access is on, and HTTP/HTTPS tabs also get a bounded page snapshot
 * through the debugger, which attaches with consent and detaches in finally.
 */
export async function buildTabMentionContext(
  text: string,
  tabs: BrowserTab[],
  options: {
    agentBrowserAccess?: boolean;
    snapshot?: (tab: BrowserTab) => Promise<PageSnapshot>;
  } = {},
): Promise<TabMentionContextEntry[]> {
  const ids = parseTabMentionIds(text);
  if (ids.length === 0) return [];
  const byId = new Map(tabs.map((tab) => [tab.tab_id, tab]));
  const entries: TabMentionContextEntry[] = [];
  for (const id of ids) {
    const tab = byId.get(id);
    if (!tab) {
      entries.push({ tab_id: id, scope: "missing" });
      continue;
    }
    if (options.agentBrowserAccess === false) {
      entries.push({ tab_id: id, scope: "disabled" });
      continue;
    }
    const origin = tabOrigin(tab.url) ?? undefined;
    const fallbackTitle = clipMentionText(tabMentionLabel(tab), PAGE_SNAPSHOT_TITLE_LIMIT).text;
    if (options.snapshot && origin) {
      try {
        const snapshot = await options.snapshot(tab);
        const title = clipMentionText(snapshot.title || fallbackTitle, PAGE_SNAPSHOT_TITLE_LIMIT);
        const snapshotOrigin = tabOrigin(snapshot.url) ?? origin;
        const body = clipMentionText(snapshot.text, PAGE_SNAPSHOT_TEXT_LIMIT);
        entries.push({
          tab_id: id,
          scope: "in-scope",
          ...(title.text ? { title: title.text } : {}),
          ...(snapshotOrigin ? { url: snapshotOrigin } : {}),
          ...(body.text ? { text: body.text } : {}),
          truncated: snapshot.truncated === true || body.truncated,
        });
        continue;
      } catch {
        // Fall back to metadata so the mention still carries a title and origin.
      }
    }
    entries.push({
      tab_id: id,
      scope: "in-scope",
      ...(fallbackTitle ? { title: fallbackTitle } : {}),
      ...(origin ? { url: origin } : {}),
      truncated: false,
    });
  }
  return entries;
}
