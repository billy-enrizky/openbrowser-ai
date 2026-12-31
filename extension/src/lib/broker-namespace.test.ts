import { afterEach, describe, expect, it, vi } from "vitest";
import { surfaceBrokerNamespace } from "./broker-namespace";

describe("surfaceBrokerNamespace", () => {
  const originalChrome = (globalThis as any).chrome;

  afterEach(() => {
    (globalThis as any).chrome = originalChrome;
    vi.restoreAllMocks();
  });

  it("scopes workspace broker sessions to the Chrome tab", async () => {
    (globalThis as any).chrome = { tabs: { getCurrent: vi.fn(async () => ({ id: 41 })) } };
    expect(await surfaceBrokerNamespace()).toBe("workspace:41");
    (globalThis as any).chrome.tabs.getCurrent = vi.fn(async () => ({ id: 42 }));
    expect(await surfaceBrokerNamespace()).toBe("workspace:42");
  });

  it("falls back to the workspace name when browser APIs are unavailable", async () => {
    (globalThis as any).chrome = undefined;
    expect(await surfaceBrokerNamespace()).toBe("workspace");
    (globalThis as any).chrome = { tabs: { getCurrent: vi.fn(async () => { throw new Error("no tab"); }) } };
    expect(await surfaceBrokerNamespace()).toBe("workspace");
  });
});
