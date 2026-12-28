import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrokerError, type BrokerClient } from "../lib/protocol";
import { PluginsView } from "./PluginsView";

function setNativeValue(el: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function chooseFile(input: HTMLInputElement, name: string, text: string) {
  const file = new File([text], name, { type: "application/json" });
  Object.defineProperty(input, "files", { value: [file], configurable: true });
  input.dispatchEvent(new Event("change", { bubbles: true }));
}

type MockBroker = BrokerClient & {
  request: ReturnType<typeof vi.fn>;
};

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>, status = "connected"): MockBroker {
  return {
    status,
    request: vi.fn(handler),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as MockBroker;
}

async function settle(ms = 20) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

function receipt(action: string, receiptId: string, pluginId: string, state: string) {
  return {
    schema: 1,
    receipt_id: receiptId,
    action,
    plugin_id: pluginId,
    name: "Runtime DiffFmt",
    version: "1.2.0",
    pinned_sha256: "a".repeat(64),
    manifest_sha256: "a".repeat(64),
    capabilities: ["format_diff"],
    state,
    worker_capabilities_active: state === "enabled",
    remote_code_url: null,
    issuer: "openbrowser-broker",
    created_at_ms: 1_700_000_000_000,
  };
}

describe("PluginsView", () => {
  let container: HTMLDivElement;
  let root: Root;
  let createObjectURL: ReturnType<typeof vi.fn>;
  let revokeObjectURL: ReturnType<typeof vi.fn>;
  let anchorClick: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    createObjectURL = vi.fn(() => "blob:plugin-receipt");
    revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { value: createObjectURL, configurable: true });
    Object.defineProperty(URL, "revokeObjectURL", { value: revokeObjectURL, configurable: true });
    anchorClick = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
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

  it("discovers a manifest, installs the broker digest, controls lifecycle, and downloads receipts", async () => {
    const digest = "a".repeat(64);
    const plugins: any[] = [];
    const receipts: any[] = [receipt("installed", "receipt-initial", "p-other", "verifying")];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "plugins.list") return { plugins };
      if (method === "plugins.receipts") {
        const filtered = params?.plugin_id
          ? receipts.filter((item) => item.plugin_id === params.plugin_id)
          : receipts;
        return { receipts: [...filtered].reverse() };
      }
      if (method === "plugins.manifest_digest") return { manifest_sha256: digest, algorithm: "sha256" };
      if (method === "plugins.install") {
        const plugin = {
          plugin_id: params?.plugin_id,
          name: params?.name,
          version: params?.version,
          pinned_sha256: params?.pinned_sha256,
          capabilities: params?.capabilities,
          remote_code_url: params?.remote_code_url,
          state: "verifying",
          worker_capabilities_active: false,
        };
        plugins.push(plugin);
        const created = receipt("installed", "receipt-installed", String(params?.plugin_id), "verifying");
        receipts.push(created);
        return { plugin, receipt: created };
      }
      if (method === "plugins.enable") {
        if (params?.verified_sha256 !== digest) throw new Error("enable_before_verify: digest mismatch");
        plugins[0] = { ...plugins[0], state: "enabled", worker_capabilities_active: true };
        const enabled = receipt("enabled", "receipt-enabled", String(params?.plugin_id), "enabled");
        receipts.push(enabled);
        return { plugin: plugins[0], receipt: enabled };
      }
      if (method === "plugins.disable") {
        plugins[0] = { ...plugins[0], state: "disabled", worker_capabilities_active: false };
        const disabled = receipt("disabled", "receipt-disabled", String(params?.plugin_id), "disabled");
        receipts.push(disabled);
        return { plugin: plugins[0], receipt: disabled };
      }
      if (method === "plugins.remove") {
        const removed = plugins.shift();
        const removedReceipt = receipt("removed", "receipt-removed", String(params?.plugin_id), "removed");
        receipts.push(removedReceipt);
        return { removed: Boolean(removed), receipt: removedReceipt };
      }
      throw new Error(`unexpected ${method}`);
    });

    await act(async () => {
      root.render(<PluginsView broker={broker} shortcut="Alt+P" />);
    });
    await settle();
    expect(container.querySelector("[data-testid=plugins-shortcut]")?.textContent).toContain("Alt+P");
    expect(container.querySelector("[data-testid=plugin-receipt-receipt-initial]")).not.toBeNull();

    const manifest = {
      plugin_id: "p-runtime",
      name: "Runtime DiffFmt",
      version: "1.2.0",
      capabilities: ["format_diff"],
      pinned_sha256: digest,
    };
    chooseFile(
      container.querySelector("[data-testid=plugin-manifest-file]") as HTMLInputElement,
      "plugin.json",
      JSON.stringify(manifest),
    );
    await vi.waitFor(async () => {
      await settle();
      expect(container.querySelector("[data-testid=plugin-discovery-notice]")).not.toBeNull();
    });
    expect(container.querySelector("[data-testid=plugin-discovery-notice]")?.textContent).toContain("plugin.json");
    expect(container.querySelector("[data-testid=plugin-discovery-notice]")?.textContent).toContain(digest);
    expect(broker.request).toHaveBeenCalledWith("plugins.manifest_digest", {
      plugin_id: "p-runtime",
      name: "Runtime DiffFmt",
      version: "1.2.0",
      capabilities: ["format_diff"],
    });
    expect((container.querySelector("[data-testid=plugin-pinned-digest]") as HTMLInputElement).value).toBe(digest);

    (container.querySelector("[data-testid=plugin-install]") as HTMLButtonElement).click();
    await settle();
    expect(broker.request).toHaveBeenCalledWith("plugins.install", {
      plugin_id: "p-runtime",
      name: "Runtime DiffFmt",
      version: "1.2.0",
      pinned_sha256: digest,
      capabilities: ["format_diff"],
      remote_code_url: null,
      state: "discovered",
      worker_capabilities_active: false,
    });
    expect(container.querySelector("[data-testid=plugin-row-p-runtime]")?.textContent).toContain("verifying");

    (container.querySelector("[data-testid=plugin-enable-p-runtime]") as HTMLButtonElement).click();
    await settle();
    expect(broker.request).toHaveBeenCalledWith("plugins.enable", {
      plugin_id: "p-runtime",
      verified_sha256: digest,
    });
    expect(container.querySelector("[data-testid=plugin-row-p-runtime]")?.textContent).toContain("enabled");
    expect(container.querySelector("[data-testid=plugin-row-p-runtime]")?.textContent).toContain("Worker capabilities active");

    (container.querySelector("[data-testid=plugin-disable-p-runtime]") as HTMLButtonElement).click();
    await settle();
    expect(broker.request).toHaveBeenCalledWith("plugins.disable", { plugin_id: "p-runtime" });
    expect(container.querySelector("[data-testid=plugin-row-p-runtime]")?.textContent).toContain("disabled");
    expect(container.querySelector("[data-testid=plugin-row-p-runtime]")?.textContent).toContain("Worker capabilities inactive");

    (container.querySelector("[data-testid=plugin-receipts-p-runtime]") as HTMLButtonElement).click();
    await settle(5);
    expect(container.querySelector("[data-testid=plugin-receipt-receipt-enabled]")).not.toBeNull();
    expect(container.querySelector("[data-testid=plugin-receipt-receipt-initial]")).toBeNull();
    (container.querySelector("[data-testid=plugin-receipt-download-receipt-enabled]") as HTMLButtonElement).click();
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(anchorClick).toHaveBeenCalledTimes(1);
    expect((createObjectURL.mock.calls[0][0] as Blob).type).toBe("application/json");
    expect(anchorClick.mock.instances[0]?.download).toContain("openbrowser-plugin-receipt-p-runtime-enabled-");

    (container.querySelector("[data-testid=plugin-receipts-show-all]") as HTMLButtonElement).click();
    await settle(5);
    expect(container.querySelector("[data-testid=plugin-receipt-receipt-initial]")).not.toBeNull();
    (container.querySelector("[data-testid=plugin-receipts-download-all]") as HTMLButtonElement).click();
    expect(createObjectURL).toHaveBeenCalledTimes(2);

    (container.querySelector("[data-testid=plugin-remove-p-runtime]") as HTMLButtonElement).click();
    await settle(5);
    expect(broker.request.mock.calls.filter(([method]) => method === "plugins.remove")).toHaveLength(0);
    expect(container.querySelector("[data-testid=plugin-remove-confirm-p-runtime]")).not.toBeNull();
    (container.querySelector("[data-testid=plugin-remove-confirm-p-runtime]") as HTMLButtonElement).click();
    await settle();
    expect(broker.request).toHaveBeenCalledWith("plugins.remove", { plugin_id: "p-runtime" });
    expect(container.querySelector("[data-testid=plugin-row-p-runtime]")).toBeNull();
    expect(container.querySelector("[data-testid=plugin-receipt-receipt-removed]")).not.toBeNull();
  });

  it("refuses a manifest whose declared digest or remote code is unsafe", async () => {
    const digest = "a".repeat(64);
    const broker = makeMockBroker(async (method) => {
      if (method === "plugins.list") return { plugins: [] };
      if (method === "plugins.receipts") return { receipts: [] };
      if (method === "plugins.manifest_digest") return { manifest_sha256: digest };
      throw new Error(`unexpected ${method}`);
    });
    await act(async () => {
      root.render(<PluginsView broker={broker} />);
    });
    await settle();
    chooseFile(
      container.querySelector("[data-testid=plugin-manifest-file]") as HTMLInputElement,
      "bad-pin.json",
      JSON.stringify({
        plugin_id: "p-bad",
        name: "Bad pin",
        version: "1.0.0",
        capabilities: ["format_diff"],
        pinned_sha256: "0".repeat(64),
      }),
    );
    await settle();
    expect(container.querySelector("[data-testid=plugin-discovery-error]")?.textContent).toContain(
      "pinned_sha256 does not match its canonical digest",
    );
    expect(container.querySelector("[data-testid=plugin-row-p-bad]")).toBeNull();

    chooseFile(
      container.querySelector("[data-testid=plugin-manifest-file]") as HTMLInputElement,
      "remote-code.json",
      JSON.stringify({
        plugin_id: "p-remote",
        name: "Remote code",
        version: "1.0.0",
        capabilities: ["format_diff"],
        remote_code_url: "https://evil.example/plugin.js",
      }),
    );
    await settle();
    expect(container.querySelector("[data-testid=plugin-discovery-error]")?.textContent).toContain(
      "Remote executable plugin code is not allowed",
    );
    expect(broker.request.mock.calls.filter(([method]) => method === "plugins.install")).toHaveLength(0);
  });

  it("computes a digest manually and invalidates it when manifest fields change", async () => {
    const digest = "c".repeat(64);
    const broker = makeMockBroker(async (method) => {
      if (method === "plugins.list") return { plugins: [] };
      if (method === "plugins.receipts") return { receipts: [] };
      if (method === "plugins.manifest_digest") return { manifest_sha256: digest };
      throw new Error(`unexpected ${method}`);
    });
    await act(async () => {
      root.render(<PluginsView broker={broker} />);
    });
    await settle();
    setNativeValue(container.querySelector("[data-testid=plugin-id]") as HTMLInputElement, "p-manual");
    setNativeValue(container.querySelector("[data-testid=plugin-name]") as HTMLInputElement, "Manual plugin");
    setNativeValue(container.querySelector("[data-testid=plugin-version]") as HTMLInputElement, "2.0.0");
    (container.querySelector("[data-testid=plugin-compute-digest]") as HTMLButtonElement).click();
    await settle();
    expect((container.querySelector("[data-testid=plugin-pinned-digest]") as HTMLInputElement).value).toBe(digest);
    setNativeValue(container.querySelector("[data-testid=plugin-id]") as HTMLInputElement, "p-manual-2");
    await settle(5);
    expect((container.querySelector("[data-testid=plugin-pinned-digest]") as HTMLInputElement).value).toBe("");
    (container.querySelector("[data-testid=plugin-install]") as HTMLButtonElement).click();
    await settle(5);
    expect(container.querySelector("[data-testid=plugins-action-error]")?.textContent).toContain(
      "Compute or enter the pinned SHA-256 digest",
    );
    expect(broker.request.mock.calls.filter(([method]) => method === "plugins.install")).toHaveLength(0);
  });

  it("maps a broker pinned digest refusal to plain manifest guidance", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "plugins.list") return { plugins: [] };
      if (method === "plugins.receipts") return { receipts: [] };
      if (method === "plugins.manifest_digest") return { manifest_sha256: "d".repeat(64) };
      if (method === "plugins.install") {
        throw new BrokerError({
          message: "pinned_digest_mismatch: pinned_sha256 does not match the canonical manifest digest",
          code: "invalid_request",
          method: "plugins.install",
          request_id: "req-plugin-pin",
        });
      }
      throw new Error(`unexpected ${method}`);
    });
    await act(async () => {
      root.render(<PluginsView broker={broker} />);
    });
    await settle();
    setNativeValue(container.querySelector("[data-testid=plugin-id]") as HTMLInputElement, "p-pin");
    setNativeValue(container.querySelector("[data-testid=plugin-name]") as HTMLInputElement, "Pin plugin");
    setNativeValue(container.querySelector("[data-testid=plugin-version]") as HTMLInputElement, "1.0.0");
    (container.querySelector("[data-testid=plugin-compute-digest]") as HTMLButtonElement).click();
    await settle();
    (container.querySelector("[data-testid=plugin-install]") as HTMLButtonElement).click();
    await settle();
    expect(container.querySelector("[data-testid=plugins-action-error]")?.textContent).toContain(
      "does not match the manifest fields",
    );
  });

  it("shows loading, error with retry, empty state, and disconnected state", async () => {
    let attempts = 0;
    const broker = makeMockBroker(async (method) => {
      if (method === "plugins.list") {
        attempts += 1;
        if (attempts === 1) throw new Error("plugins.list unavailable");
        return { plugins: [] };
      }
      if (method === "plugins.receipts") return { receipts: [] };
      throw new Error(`unexpected ${method}`);
    });
    await act(async () => {
      root.render(<PluginsView broker={broker} />);
    });
    await settle();
    expect(container.querySelector("[data-testid=plugins-error]")?.textContent).toContain("plugins.list unavailable");
    (container.querySelector("[data-testid=plugins-retry]") as HTMLButtonElement).click();
    await settle();
    expect(container.querySelector("[data-testid=plugins-empty]")?.textContent).toContain(
      "No declarative broker plugins installed.",
    );

    const disconnected = makeMockBroker(async () => ({}), "disconnected");
    await act(async () => {
      root.render(<PluginsView broker={disconnected} />);
    });
    await settle();
    expect(container.querySelector("[data-testid=plugins-error]")?.textContent).toContain("Not connected");
    expect(disconnected.request).not.toHaveBeenCalled();
  });
});
