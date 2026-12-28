import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { EnvironmentPopover } from "./EnvironmentPopover";

describe("connect screens without OpenBrowser installed", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    vi.stubGlobal("chrome", { runtime: { id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" } });
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  });

  it("shows no terminal command and no extension id", async () => {
    const broker = {
      status: "disconnected",
      lastAutoConnectError: "OpenBrowser needs to be installed.",
      autoConnect: vi.fn(),
      request: vi.fn(),
      onStatus: vi.fn(() => () => undefined),
      onEvent: vi.fn(() => () => undefined),
    } as unknown as BrokerClient;
    await act(async () => {
      root.render(<EnvironmentPopover broker={broker} />);
    });
    const trigger = container.querySelector("button");
    await act(async () => trigger?.click());
    const text = document.body.textContent ?? "";
    expect(text).toContain("OpenBrowser needs to be installed.");
    for (const word of ["python", "--install-user", "--extension-id", "aaaaaaaa"]) expect(text).not.toContain(word);
  });
});
