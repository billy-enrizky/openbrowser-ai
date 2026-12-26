import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrokerError, type BrokerClient } from "../lib/protocol";
import { ArtifactsView } from "./ArtifactsView";

function setNativeValue(el: HTMLInputElement | HTMLTextAreaElement, value: string) {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function bytesBase64(text: string): string {
  return btoa(text);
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

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

describe("ArtifactsView", () => {
  let container: HTMLDivElement;
  let root: Root;
  let createObjectURL: ReturnType<typeof vi.fn>;
  let revokeObjectURL: ReturnType<typeof vi.fn>;
  let anchorClick: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    createObjectURL = vi.fn(() => "blob:artifact");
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

  it("lists, previews, edits provenance, and ingests verified artifacts with exact fields", async () => {
    const artifacts: any[] = [
      {
        artifact_id: "art-1",
        name: "report.txt",
        mime_type: "text/plain",
        source_kind: "run",
        source_id: "run-7",
        sha256: "a".repeat(64),
        bytes: 13,
        state: "verified",
        created_at_ms: 1_700_000_000_000,
      },
    ];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "artifacts.list") return { artifacts };
      if (method === "artifacts.read") {
        return {
          artifact: artifacts[0],
          offset: 0,
          next_offset: 13,
          total_bytes: 13,
          eof: true,
          encoding: "base64",
          data_base64: bytesBase64("hello preview"),
        };
      }
      if (method === "artifacts.provenance.update") {
        artifacts[0] = {
          ...artifacts[0],
          name: params?.name,
          mime_type: params?.mime_type,
          source_kind: params?.source_kind,
          source_id: params?.source_id,
        };
        return { artifact: artifacts[0] };
      }
      if (method === "artifacts.ingest") {
        const created = {
          artifact_id: "art-2",
          name: params?.name,
          mime_type: params?.mime_type,
          source_kind: params?.source_kind,
          source_id: params?.source_id,
          sha256: "b".repeat(64),
          bytes: 12,
          state: "verified",
          created_at_ms: 1_700_000_000_100,
        };
        artifacts.unshift(created);
        return { artifact: created };
      }
      throw new Error(`unexpected ${method}`);
    });

    await act(async () => {
      root.render(<ArtifactsView broker={broker} />);
    });
    await settle();
    expect(container.textContent).toContain("report.txt");
    expect(container.textContent).toContain("source run/run-7");

    (container.querySelector("[data-testid=artifact-open-art-1]") as HTMLButtonElement).click();
    await settle();
    expect(container.querySelector("[data-testid=artifact-preview-content]")?.textContent).toContain("hello preview");
    expect(container.querySelector("[data-testid=artifact-preview]")?.textContent).toContain("a".repeat(64));
    expect(broker.request).toHaveBeenCalledWith("artifacts.read", {
      artifact_id: "art-1",
      offset: 0,
      max_bytes: 65536,
    });

    (container.querySelector("[data-testid=artifact-edit-art-1]") as HTMLButtonElement).click();
    await settle(5);
    setNativeValue(container.querySelector("[aria-label='Edit artifact name']") as HTMLInputElement, "renamed.txt");
    setNativeValue(container.querySelector("[aria-label='Edit artifact source id']") as HTMLInputElement, "review-7");
    (container.querySelector("[data-testid=artifact-provenance-save-art-1]") as HTMLButtonElement).click();
    await settle();
    expect(broker.request).toHaveBeenCalledWith("artifacts.provenance.update", {
      artifact_id: "art-1",
      name: "renamed.txt",
      mime_type: "text/plain",
      source_kind: "run",
      source_id: "review-7",
    });
    expect(container.textContent).toContain("renamed.txt");
    expect(container.textContent).toContain("source run/review-7");

    setNativeValue(container.querySelector("[data-testid=artifact-name]") as HTMLInputElement, "notes.txt");
    setNativeValue(container.querySelector("[data-testid=artifact-source-kind]") as HTMLInputElement, "manual");
    setNativeValue(container.querySelector("[data-testid=artifact-source-id]") as HTMLInputElement, "artifacts-test");
    setNativeValue(container.querySelector("[data-testid=artifact-content]") as HTMLTextAreaElement, "new artifact body");
    (container.querySelector("[data-testid=artifact-view-ingest]") as HTMLButtonElement).click();
    await settle();
    expect(broker.request).toHaveBeenCalledWith("artifacts.ingest", {
      name: "notes.txt",
      mime_type: "text/plain",
      source_kind: "manual",
      source_id: "artifacts-test",
      content: "new artifact body",
    });
    expect(container.querySelector("[data-testid=artifact-row-art-2]")).not.toBeNull();
    expect(container.querySelector("[data-testid=artifact-preview-content]")?.textContent).toContain("new artifact body");
  });

  it("downloads chunked artifacts only after size and SHA-256 verification", async () => {
    const body = "hello world";
    const sha256 = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";
    const artifact = {
      artifact_id: "art-sha",
      name: "hello.txt",
      mime_type: "text/plain",
      source_kind: "manual",
      source_id: "test",
      sha256,
      bytes: body.length,
      state: "verified",
      created_at_ms: 1,
    };
    const broker = makeMockBroker(async (method, params) => {
      if (method === "artifacts.list") return { artifacts: [artifact] };
      if (method === "artifacts.read") {
        const offset = Number(params?.offset ?? 0);
        if (offset === 0) {
          return {
            artifact,
            offset: 0,
            next_offset: 5,
            total_bytes: body.length,
            eof: false,
            data_base64: bytesBase64(body.slice(0, 5)),
          };
        }
        return {
          artifact,
          offset: 5,
          next_offset: body.length,
          total_bytes: body.length,
          eof: true,
          data_base64: bytesBase64(body.slice(5)),
        };
      }
      throw new Error(`unexpected ${method}`);
    });
    await act(async () => {
      root.render(<ArtifactsView broker={broker} />);
    });
    await settle();
    (container.querySelector("[data-testid=artifact-download-art-sha]") as HTMLButtonElement).click();
    await settle(25);
    expect(broker.request).toHaveBeenCalledWith("artifacts.read", {
      artifact_id: "art-sha",
      offset: 0,
      max_bytes: 262144,
    });
    expect(broker.request).toHaveBeenCalledWith("artifacts.read", {
      artifact_id: "art-sha",
      offset: 5,
      max_bytes: 262144,
    });
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    const blob = createObjectURL.mock.calls[0][0] as Blob;
    expect(blob.size).toBe(body.length);
    expect(anchorClick).toHaveBeenCalledTimes(1);
    expect(container.querySelector("[data-testid=artifacts-action-error]")).toBeNull();
  });

  it("refuses a download when the verified digest does not match", async () => {
    const artifact = {
      artifact_id: "art-bad",
      name: "bad.txt",
      mime_type: "text/plain",
      source_kind: "manual",
      source_id: "test",
      sha256: "0".repeat(64),
      bytes: 5,
      state: "verified",
      created_at_ms: 1,
    };
    const broker = makeMockBroker(async (method) => {
      if (method === "artifacts.list") return { artifacts: [artifact] };
      if (method === "artifacts.read") {
        return {
          artifact,
          offset: 0,
          next_offset: 5,
          total_bytes: 5,
          eof: true,
          data_base64: bytesBase64("hello"),
        };
      }
      throw new Error(`unexpected ${method}`);
    });
    await act(async () => {
      root.render(<ArtifactsView broker={broker} />);
    });
    await settle();
    (container.querySelector("[data-testid=artifact-download-art-bad]") as HTMLButtonElement).click();
    await settle(25);
    expect(createObjectURL).not.toHaveBeenCalled();
    expect(container.querySelector("[data-testid=artifacts-action-error]")?.textContent).toContain(
      "Artifact digest verification failed",
    );
  });

  it("shows loading, error with retry, and the disconnected state", async () => {
    let attempts = 0;
    const broker = makeMockBroker(async (method) => {
      if (method !== "artifacts.list") throw new Error(`unexpected ${method}`);
      attempts += 1;
      if (attempts === 1) throw new Error("artifacts.list unavailable");
      return { artifacts: [] };
    });
    await act(async () => {
      root.render(<ArtifactsView broker={broker} />);
    });
    await settle();
    expect(container.querySelector("[data-testid=artifacts-error]")?.textContent).toContain("artifacts.list unavailable");
    (container.querySelector("[data-testid=artifacts-retry]") as HTMLButtonElement).click();
    await settle();
    expect(container.querySelector("[data-testid=artifacts-empty]")?.textContent).toContain("No verified artifacts stored yet.");

    const disconnected = makeMockBroker(async () => ({}), "disconnected");
    await act(async () => {
      root.render(<ArtifactsView broker={disconnected} />);
    });
    await settle();
    expect(container.querySelector("[data-testid=artifacts-error]")?.textContent).toContain("Not connected");
    expect(disconnected.request).not.toHaveBeenCalled();
  });

  it("refuses text above the 512 KiB or single-message ingest limit before calling the broker", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "artifacts.list") return { artifacts: [] };
      throw new Error(`unexpected ${method}`);
    });
    await act(async () => {
      root.render(<ArtifactsView broker={broker} />);
    });
    await settle();
    const content = container.querySelector("[data-testid=artifact-content]") as HTMLTextAreaElement;
    setNativeValue(content, "x".repeat(512 * 1024 + 1));
    (container.querySelector("[data-testid=artifact-view-ingest]") as HTMLButtonElement).click();
    await settle(5);
    expect(container.querySelector("[data-testid=artifacts-action-error]")?.textContent).toContain("512 KiB");
    expect(broker.request.mock.calls.filter(([method]) => method === "artifacts.ingest")).toHaveLength(0);

    setNativeValue(content, "\u0001".repeat(200_000));
    (container.querySelector("[data-testid=artifact-view-ingest]") as HTMLButtonElement).click();
    await settle(5);
    expect(container.querySelector("[data-testid=artifacts-action-error]")?.textContent).toContain(
      "1 MiB single-message broker limit",
    );
    expect(broker.request.mock.calls.filter(([method]) => method === "artifacts.ingest")).toHaveLength(0);
  });

  it("maps a broker secret refusal to a plain inline error", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "artifacts.list") return { artifacts: [] };
      if (method === "artifacts.ingest") {
        throw new BrokerError({
          message: "artifact_secret_exposed: artifact contains unredacted secret material",
          code: "invalid_request",
          method: "artifacts.ingest",
          request_id: "req-artifact-secret",
        });
      }
      throw new Error(`unexpected ${method}`);
    });
    await act(async () => {
      root.render(<ArtifactsView broker={broker} />);
    });
    await settle();
    setNativeValue(container.querySelector("[data-testid=artifact-content]") as HTMLTextAreaElement, "sk-live-secret-value-1234567890");
    (container.querySelector("[data-testid=artifact-view-ingest]") as HTMLButtonElement).click();
    await settle();
    expect(container.querySelector("[data-testid=artifacts-action-error]")?.textContent).toContain(
      "secret-like material",
    );
    expect(container.querySelector("[data-testid=artifacts-empty]")).not.toBeNull();
  });
});
