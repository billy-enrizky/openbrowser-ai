import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrowserTab } from "./chrome";
import {
  MAX_TAB_ALIAS_CHARS,
  MAX_TAB_ALIASES,
  TAB_ALIAS_STORAGE_KEY,
  decorateTabsWithAliases,
  loadTabAliases,
  removeTabAlias,
  renameTabAlias,
  sanitizeTabAlias,
  tabUrlFingerprint,
} from "./tab-aliases";

function installStorage(initial: Record<string, unknown> = {}) {
  const values: Record<string, unknown> = { ...initial };
  const local = {
    get: vi.fn(async (key: string) => ({ [key]: values[key] })),
    set: vi.fn(async (update: Record<string, unknown>) => {
      Object.assign(values, update);
    }),
    remove: vi.fn(async (key: string) => {
      delete values[key];
    }),
  };
  vi.stubGlobal("chrome", { storage: { local } });
  return { values, local };
}

function tab(overrides: Partial<BrowserTab> = {}): BrowserTab {
  return {
    tab_id: 11,
    window_id: 2,
    title: "Example",
    url: "https://example.com/path",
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

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("tab alias sanitization", () => {
  it("strips control characters, collapses whitespace, and bounds the length", () => {
    expect(sanitizeTabAlias("  Release\u0000\u0007 checklist  ")).toBe("Release checklist");
    expect(sanitizeTabAlias("a\tb\nc")).toBe("a b c");
    expect(sanitizeTabAlias("\u007f")).toBe("");
    expect(Array.from(sanitizeTabAlias("x".repeat(200)))).toHaveLength(MAX_TAB_ALIAS_CHARS);
  });
});

describe("tab alias binding", () => {
  it("matches a stored alias only while tab id, window id, and URL fingerprint match", async () => {
    const fingerprint = await tabUrlFingerprint("https://example.com/path");
    installStorage({
      [TAB_ALIAS_STORAGE_KEY]: [
        { tab_id: 11, window_id: 2, url_hash: fingerprint, alias: "Docs", updated_at_ms: 5 },
      ],
    });
    const decorated = await decorateTabsWithAliases([
      tab({ url: "https://example.com/path" }),
      tab({ tab_id: 12, window_id: 2 }),
      tab({ tab_id: 13, window_id: 2 }),
    ]);
    expect(decorated[0].alias).toBe("Docs");
    expect(decorated[1].alias).toBeNull();
    expect(decorated[2].alias).toBeNull();
  });

  it("clears an alias after navigation or a window change and prunes the record", async () => {
    const stored = { tab_id: 11, window_id: 2, url_hash: await tabUrlFingerprint("https://example.com/path"), alias: "Docs", updated_at_ms: 5 };
    const { values } = installStorage({ [TAB_ALIAS_STORAGE_KEY]: [stored] });
    const navigated = await decorateTabsWithAliases([tab({ url: "https://example.com/other" })]);
    expect(navigated[0].alias).toBeNull();
    expect(values[TAB_ALIAS_STORAGE_KEY]).toEqual([]);
    installStorage({ [TAB_ALIAS_STORAGE_KEY]: [stored] });
    const moved = await decorateTabsWithAliases([tab({ window_id: 9 })]);
    expect(moved[0].alias).toBeNull();
  });

  it("saves, overwrites, and clears an alias record", async () => {
    const { values } = installStorage();
    const target = tab();
    const saved = await renameTabAlias(target, "  Release  notes ");
    expect(saved?.alias).toBe("Release notes");
    expect(saved?.tab_id).toBe(11);
    expect(saved?.window_id).toBe(2);
    expect(saved?.url_hash).toBe(await tabUrlFingerprint(target.url));
    const replaced = await renameTabAlias(target, "Runbook");
    expect(replaced?.alias).toBe("Runbook");
    expect(await loadTabAliases()).toHaveLength(1);
    await expect(renameTabAlias(target, "   ")).resolves.toBeNull();
    expect(values[TAB_ALIAS_STORAGE_KEY]).toEqual([]);
    expect(await loadTabAliases()).toEqual([]);
  });

  it("serializes concurrent renames so neither record is lost", async () => {
    installStorage();
    const results = await Promise.all([
      renameTabAlias(tab({ tab_id: 21, window_id: 1 }), "First"),
      renameTabAlias(tab({ tab_id: 22, window_id: 1 }), "Second"),
      renameTabAlias(tab({ tab_id: 23, window_id: 1 }), "Third"),
    ]);
    expect(results.map((record) => record?.alias)).toEqual(["First", "Second", "Third"]);
    expect((await loadTabAliases()).map((record) => record.tab_id).sort()).toEqual([21, 22, 23]);
  });

  it("removes one alias without touching others and bounds record count", async () => {
    installStorage();
    await renameTabAlias(tab({ tab_id: 31 }), "Keep");
    await renameTabAlias(tab({ tab_id: 32 }), "Drop");
    await removeTabAlias(32);
    expect((await loadTabAliases()).map((record) => record.tab_id)).toEqual([31]);

    for (let index = 0; index < MAX_TAB_ALIASES + 12; index += 1) {
      await renameTabAlias(tab({ tab_id: 1000 + index, window_id: 1 }), `Alias ${index}`);
    }
    const records = await loadTabAliases();
    expect(records).toHaveLength(MAX_TAB_ALIASES);
    expect(records.map((record) => record.tab_id)).not.toContain(31);
  });

  it("drops malformed or unsafe stored records", async () => {
    installStorage({
      [TAB_ALIAS_STORAGE_KEY]: [
        { tab_id: 0, window_id: 2, url_hash: "abcdef0123456789", alias: "Bad", updated_at_ms: 1 },
        { tab_id: 11, window_id: 2, url_hash: "not-hex", alias: "Bad", updated_at_ms: 1 },
        { tab_id: 11, window_id: 2, url_hash: "abcdef0123456789", alias: "\u0000", updated_at_ms: 1 },
        { tab_id: 12, window_id: 2, url_hash: "abcdef0123456789", alias: "Good", updated_at_ms: 1 },
      ],
    });
    expect((await loadTabAliases()).map((record) => record.tab_id)).toEqual([12]);
  });
});
