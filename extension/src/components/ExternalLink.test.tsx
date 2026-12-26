import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { useWorkspaceStore } from "../state/store";
import { ExternalLink } from "./ExternalLink";

function installChrome() {
  const values: Record<string, unknown> = {};
  const create = vi.fn(async ({ url }: { url: string }) => ({ id: 30, windowId: 4, url }));
  const getCurrent = vi.fn(async () => ({ id: 77, windowId: 4, url: "chrome-extension://testextension/workspace.html" }));
  const update = vi.fn(async (id: number, patch: { url: string }) => ({ id, windowId: 4, url: patch.url }));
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
  return { create, getCurrent, update };
}

function makeBroker() {
  const request = vi.fn(async (_method: string, payload: Record<string, unknown>) => ({ row: payload, duplicate: false }));
  return { status: "connected", request } as unknown as BrokerClient;
}

async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 15));
  });
}

describe("ExternalLink", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({ preferences: { open_links_behavior: "same-tab" } });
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
    vi.unstubAllGlobals();
  });

  it("stops row clicks and uses same-tab or a modified-click new tab", async () => {
    const chromeApi = installChrome();
    const parentClick = vi.fn();
    const broker = makeBroker();

    act(() => {
      root.render(
        <div onClick={parentClick}>
          <ExternalLink broker={broker} href="https://example.com/pull/7">Pull request</ExternalLink>
        </div>,
      );
    });

    const link = container.querySelector<HTMLAnchorElement>("[data-external-link]")!;
    await act(async () => {
      link.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true, button: 0 }));
    });
    await settle();
    expect(parentClick).not.toHaveBeenCalled();
    expect(chromeApi.update).toHaveBeenCalledWith(77, { url: "https://example.com/pull/7" });

    await act(async () => {
      link.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true, button: 0, metaKey: true }));
    });
    await settle();
    expect(chromeApi.create).toHaveBeenCalledWith({ url: "https://example.com/pull/7", active: true });
  });
});
