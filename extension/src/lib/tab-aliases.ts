import { listTabsAndWindows, type BrowserScope, type BrowserTab, type BrowserWindow } from "./chrome";

export const TAB_ALIAS_STORAGE_KEY = "openbrowser.tabAliases";
export const MAX_TAB_ALIASES = 400;
export const MAX_TAB_ALIAS_CHARS = 80;

export interface TabAliasRecord {
  tab_id: number;
  window_id: number;
  url_hash: string;
  alias: string;
  updated_at_ms: number;
}

function storageArea(): chrome.storage.StorageArea | null {
  if (typeof chrome === "undefined" || !chrome.storage?.local) return null;
  return chrome.storage.local;
}

let aliasQueue: Promise<unknown> = Promise.resolve();

function withAliasLock<T>(operation: () => Promise<T>): Promise<T> {
  const next = aliasQueue.catch(() => undefined).then(operation);
  aliasQueue = next.then(() => undefined, () => undefined);
  return next;
}

export function sanitizeTabAlias(value: string): string {
  const withoutControls = Array.from(value)
    .map((character) => {
      const code = character.charCodeAt(0);
      if (code === 9 || code === 10 || code === 11 || code === 12 || code === 13) return " ";
      return code >= 32 && code !== 127 ? character : "";
    })
    .join("");
  return Array.from(withoutControls.replace(/\s+/g, " ").trim())
    .slice(0, MAX_TAB_ALIAS_CHARS)
    .join("")
    .trim();
}

function fallbackFingerprint(value: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    h1 ^= code;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= code + index;
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}${value.length.toString(16)}`;
}

export async function tabUrlFingerprint(url: string): Promise<string> {
  if (globalThis.crypto?.subtle) {
    const digest = await globalThis.crypto.subtle.digest("SHA-256", new TextEncoder().encode(url));
    return Array.from(new Uint8Array(digest)).map((byte) => byte.toString(16).padStart(2, "0")).join("");
  }
  return fallbackFingerprint(url);
}

function recordFrom(raw: unknown): TabAliasRecord | null {
  if (!raw || typeof raw !== "object") return null;
  const item = raw as Record<string, unknown>;
  if (typeof item.tab_id !== "number" || !Number.isInteger(item.tab_id) || item.tab_id < 1) return null;
  if (typeof item.window_id !== "number" || !Number.isInteger(item.window_id) || item.window_id < 1) return null;
  if (typeof item.url_hash !== "string" || !/^[a-f0-9]{16,64}$/.test(item.url_hash)) return null;
  if (typeof item.alias !== "string") return null;
  const alias = sanitizeTabAlias(item.alias);
  if (!alias) return null;
  const updated = typeof item.updated_at_ms === "number" && Number.isFinite(item.updated_at_ms)
    ? Math.max(0, Math.trunc(item.updated_at_ms))
    : 0;
  return { tab_id: item.tab_id, window_id: item.window_id, url_hash: item.url_hash, alias, updated_at_ms: updated };
}

async function loadTabAliasesUnlocked(): Promise<TabAliasRecord[]> {
  const area = storageArea();
  if (!area) return [];
  try {
    const stored = await area.get(TAB_ALIAS_STORAGE_KEY);
    const raw = stored[TAB_ALIAS_STORAGE_KEY];
    if (!Array.isArray(raw)) return [];
    return raw
      .map(recordFrom)
      .filter((item): item is TabAliasRecord => item !== null)
      .slice(-MAX_TAB_ALIASES);
  } catch {
    return [];
  }
}

export function loadTabAliases(): Promise<TabAliasRecord[]> {
  return withAliasLock(loadTabAliasesUnlocked);
}

async function saveTabAliasesUnlocked(records: TabAliasRecord[]): Promise<void> {
  const area = storageArea();
  if (!area) return;
  const bounded = records
    .sort((left, right) => left.updated_at_ms - right.updated_at_ms)
    .slice(-MAX_TAB_ALIASES);
  await area.set({ [TAB_ALIAS_STORAGE_KEY]: bounded });
}

export async function decorateTabsWithAliases(tabs: BrowserTab[]): Promise<BrowserTab[]> {
  return withAliasLock(async () => {
    const records = await loadTabAliasesUnlocked();
    if (records.length === 0) return tabs.map((tab) => ({ ...tab, alias: tab.alias ?? null }));
    const byId = new Map(records.map((record) => [record.tab_id, record]));
    const hashes = new Map<number, string>();
    await Promise.all(tabs.map(async (tab) => {
      hashes.set(tab.tab_id, await tabUrlFingerprint(tab.url));
    }));
    const matched = new Set<number>();
    const decorated = tabs.map((tab) => {
      const record = byId.get(tab.tab_id);
      const fingerprint = hashes.get(tab.tab_id) ?? "";
      if (!record || record.window_id !== tab.window_id || record.url_hash !== fingerprint) {
        return { ...tab, alias: null };
      }
      matched.add(record.tab_id);
      return { ...tab, alias: record.alias };
    });
    const liveIds = new Set(tabs.map((tab) => tab.tab_id));
    const next = records.filter((record) => liveIds.has(record.tab_id) && matched.has(record.tab_id));
    if (next.length !== records.length) await saveTabAliasesUnlocked(next).catch(() => undefined);
    return decorated;
  });
}

export async function listDecoratedTabs(scope: BrowserScope): Promise<{ tabs: BrowserTab[]; windows: BrowserWindow[] }> {
  const result = await listTabsAndWindows(scope);
  return { tabs: await decorateTabsWithAliases(result.tabs), windows: result.windows };
}

export async function renameTabAlias(tab: BrowserTab, value: string): Promise<TabAliasRecord | null> {
  return withAliasLock(async () => {
    const alias = sanitizeTabAlias(value);
    const records = await loadTabAliasesUnlocked();
    const next = records.filter((record) => record.tab_id !== tab.tab_id);
    if (!alias) {
      await saveTabAliasesUnlocked(next);
      return null;
    }
    const record: TabAliasRecord = {
      tab_id: tab.tab_id,
      window_id: tab.window_id,
      url_hash: await tabUrlFingerprint(tab.url),
      alias,
      updated_at_ms: Date.now(),
    };
    next.push(record);
    await saveTabAliasesUnlocked(next);
    return record;
  });
}

export async function removeTabAlias(tabId: number): Promise<void> {
  return withAliasLock(async () => {
    const records = await loadTabAliasesUnlocked();
    const next = records.filter((record) => record.tab_id !== tabId);
    if (next.length !== records.length) await saveTabAliasesUnlocked(next);
  });
}
