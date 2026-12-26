import { afterEach, describe, expect, it, vi } from "vitest";
import { surfaceBrokerNamespace } from "./broker-namespace";

describe("surfaceBrokerNamespace", () => {
  const originalChrome = (globalThis as any).chrome;

  afterEach(() => {
    (globalThis as any).chrome = originalChrome;
    vi.restoreAllMocks();
  });

  it("scopes workspace broker sessions to the Chrome tab", async () => {
    (globalThis as any).chrome = {
      tabs: { getCurrent: vi.fn(async () => ({ id: 41 })) },
      windows: { getCurrent: vi.fn() },
    };
    expect(await surfaceBrokerNamespace("workspace")).toBe("workspace:41");
    (globalThis as any).chrome.tabs.getCurrent = vi.fn(async () => ({ id: 42 }));
    expect(await surfaceBrokerNamespace("workspace")).toBe("workspace:42");
  });

  it("scopes side panel broker sessions to the Chrome window", async () => {
    (globalThis as any).chrome = {
      tabs: { getCurrent: vi.fn() },
      windows: { getCurrent: vi.fn(async () => ({ id: 7 })) },
    };
    expect(await surfaceBrokerNamespace("sidepanel")).toBe("sidepanel:7");
  });

  it("falls back to the surface name when browser APIs are unavailable", async () => {
    (globalThis as any).chrome = undefined;
    expect(await surfaceBrokerNamespace("workspace")).toBe("workspace");
    expect(await surfaceBrokerNamespace("sidepanel")).toBe("sidepanel");
    (globalThis as any).chrome = {
      tabs: { getCurrent: vi.fn(async () => { throw new Error("no tab"); }) },
      windows: { getCurrent: vi.fn(async () => { throw new Error("no window"); }) },
    };
    expect(await surfaceBrokerNamespace("workspace")).toBe("workspace");
    expect(await surfaceBrokerNamespace("sidepanel")).toBe("sidepanel");
  });
});
