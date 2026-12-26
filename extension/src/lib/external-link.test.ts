import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "./protocol";
import {
  externalLinkUrl,
  openExternalLink,
  openLinksBehaviorFromPreferences,
} from "./external-link";

function installChrome() {
  const values: Record<string, unknown> = {};
  let nextTabId = 20;
  const create = vi.fn(async ({ url }: { url: string }) => ({
    id: nextTabId++,
    windowId: 3,
    url,
  }));
  const getCurrent = vi.fn(async () => ({
    id: 77,
    windowId: 3,
    url: "chrome-extension://testextension/workspace.html",
  }));
  const update = vi.fn(async (id: number, patch: { url: string }) => ({
    id,
    windowId: 3,
    url: patch.url,
  }));
  vi.stubGlobal("chrome", {
    storage: {
      local: {
        get: vi.fn(async (key: string) => ({ [key]: values[key] })),
        set: vi.fn(async (entry: Record<string, unknown>) => {
          Object.assign(values, entry);
        }),
      },
    },
    runtime: { getURL: (path: string) => `chrome-extension://testextension/${path}` },
    tabs: { create, getCurrent, update },
  });
  return { values, create, getCurrent, update };
}

function fakeBroker() {
  const request = vi.fn(async (_method: string, payload: Record<string, unknown>) => ({
    row: payload,
    duplicate: false,
  }));
  return { broker: { status: "connected", request } as unknown as BrokerClient, request };
}

function auditRows(request: ReturnType<typeof vi.fn>) {
  return request.mock.calls
    .filter((call) => call[0] === "browser.tab.record")
    .map((call) => call[1] as Record<string, unknown>);
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("open links preference", () => {
  it("normalizes stored values and defaults to a new tab", () => {
    expect(openLinksBehaviorFromPreferences({ open_links_behavior: "same-tab" })).toBe("same-tab");
    expect(openLinksBehaviorFromPreferences({ open_links_behavior: "ask" })).toBe("ask");
    expect(openLinksBehaviorFromPreferences({ open_links_behavior: "popup" })).toBe("new-tab");
    expect(openLinksBehaviorFromPreferences(undefined)).toBe("new-tab");
  });

  it("accepts only HTTP and HTTPS links", () => {
    expect(externalLinkUrl("https://example.com/pull/7?token=secret#diff")).toBe("https://example.com/pull/7?token=secret#diff");
    expect(externalLinkUrl("http://127.0.0.1:4100/path")).toBe("http://127.0.0.1:4100/path");
    expect(externalLinkUrl("javascript:alert(1)")).toBeNull();
    expect(externalLinkUrl("file:///tmp/page.html")).toBeNull();
    expect(externalLinkUrl("not a url")).toBeNull();
  });
});

describe("audited external links", () => {
  it("opens a new tab and records only the destination origin", async () => {
    const chromeApi = installChrome();
    const { broker, request } = fakeBroker();
    const url = "https://example.com/pull/7?token=runtime-secret#diff";

    await expect(openExternalLink(broker, url, "new-tab")).resolves.toBe("opened");

    expect(chromeApi.create).toHaveBeenCalledWith({ url, active: true });
    const rows = auditRows(request);
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({
      intent: "open_url",
      approval: "user_confirmed",
      outcome: "ok",
      targets: [{ tab_id: 20, window_id: 3, origin: "https://example.com" }],
    });
    expect(JSON.stringify(rows[0])).not.toContain("runtime-secret");
    expect(JSON.stringify(rows[0])).not.toContain("/pull/7");
  });

  it("navigates the current workspace tab for same-tab links", async () => {
    const chromeApi = installChrome();
    const { broker, request } = fakeBroker();
    const url = "https://example.com/docs";

    await expect(openExternalLink(broker, url, "same-tab")).resolves.toBe("opened");

    expect(chromeApi.getCurrent).toHaveBeenCalledTimes(1);
    expect(chromeApi.update).toHaveBeenCalledWith(77, { url });
    expect(chromeApi.create).not.toHaveBeenCalled();
    expect(auditRows(request)[0]).toMatchObject({
      outcome: "ok",
      targets: [{ tab_id: 77, window_id: 3, origin: "https://example.com" }],
    });
  });

  it("records a declined open_url row when ask is cancelled", async () => {
    const chromeApi = installChrome();
    const { broker, request } = fakeBroker();
    const confirm = vi.fn(() => false);

    await expect(openExternalLink(broker, "https://example.com", "ask", { confirm })).resolves.toBe("declined");

    expect(confirm).toHaveBeenCalledWith("Open this link in a new tab?\n\nhttps://example.com/");
    expect(chromeApi.create).not.toHaveBeenCalled();
    expect(auditRows(request)[0]).toMatchObject({
      intent: "open_url",
      approval: "declined",
      outcome: "declined",
      error_code: "user_declined",
      targets: [],
    });
  });

  it("opens a new tab when ask is confirmed", async () => {
    const chromeApi = installChrome();
    const { broker } = fakeBroker();

    await expect(
      openExternalLink(broker, "https://example.com/", "ask", { confirm: () => true }),
    ).resolves.toBe("opened");

    expect(chromeApi.create).toHaveBeenCalledWith({ url: "https://example.com/", active: true });
  });

  it("forces a new tab for modified clicks even when same-tab is stored", async () => {
    const chromeApi = installChrome();
    const { broker } = fakeBroker();

    await openExternalLink(broker, "https://example.com/", "same-tab", { forceNewTab: true });

    expect(chromeApi.create).toHaveBeenCalledWith({ url: "https://example.com/", active: true });
    expect(chromeApi.update).not.toHaveBeenCalled();
  });

  it("refuses unsafe schemes before touching Chrome tabs", async () => {
    const chromeApi = installChrome();
    const { broker, request } = fakeBroker();

    for (const url of ["javascript:alert(1)", "file:///tmp/page.html", "not a url"]) {
      await expect(openExternalLink(broker, url, "new-tab")).rejects.toThrow(/HTTP and HTTPS/);
    }

    expect(chromeApi.create).not.toHaveBeenCalled();
    expect(request).not.toHaveBeenCalled();
  });
});
