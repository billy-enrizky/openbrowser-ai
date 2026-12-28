import { afterEach, describe, expect, it, vi } from "vitest";

type InstalledListener = (details: { reason: string }) => void;

async function loadBackground(existing: chrome.tabs.Tab[] = []) {
  vi.resetModules();
  let installed: InstalledListener | undefined;
  const query = vi.fn().mockResolvedValue(existing);
  const create = vi.fn().mockResolvedValue({ id: 99 });
  const update = vi.fn().mockResolvedValue(undefined);
  const windowsUpdate = vi.fn().mockResolvedValue(undefined);
  const store: Record<string, unknown> = {};
  vi.stubGlobal("chrome", {
    action: { onClicked: { addListener: vi.fn() } },
    runtime: {
      id: "ext",
      getURL: (path: string) => `chrome-extension://ext/${path}`,
      onInstalled: {
        addListener: vi.fn((listener: InstalledListener) => {
          installed = listener;
        }),
      },
      onMessage: { addListener: vi.fn() },
      sendMessage: vi.fn().mockResolvedValue(undefined),
    },
    storage: {
      local: {
        set: vi.fn(async (values: Record<string, unknown>) => {
          Object.assign(store, values);
        }),
      },
    },
    tabs: {
      query,
      create,
      update,
      get: vi.fn(),
      onRemoved: { addListener: vi.fn() },
      onUpdated: { addListener: vi.fn() },
    },
    windows: { update: windowsUpdate },
  });
  await import("./background");
  if (!installed) throw new Error("background did not register an onInstalled listener");
  return { installed, query, create, update, windowsUpdate, store };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("background onInstalled", () => {
  it("opens the workspace once when added", async () => {
    const context = await loadBackground([]);
    context.installed({ reason: "install" });
    await vi.waitFor(() =>
      expect(context.create).toHaveBeenCalledWith({
        url: "chrome-extension://ext/workspace.html",
        active: true,
      }),
    );
    expect(context.query).toHaveBeenCalledTimes(1);
    expect(context.create).toHaveBeenCalledTimes(1);
  });

  it("opens nothing on update", async () => {
    const context = await loadBackground([]);
    context.installed({ reason: "update" });
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(context.query).not.toHaveBeenCalled();
    expect(context.create).not.toHaveBeenCalled();
  });
});
