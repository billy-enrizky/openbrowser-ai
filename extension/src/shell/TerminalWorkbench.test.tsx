import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { TERMINAL_OUTPUT_LIMIT, useWorkspaceStore } from "../state/store";
import { terminalOutputText } from "../lib/workspace-types";
import { TerminalPanel } from "./RightInspector";

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>) {
  return {
    status: "connected",
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _key: string, params?: Record<string, unknown>) => handler(method, params)),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

function setNativeValue(el: HTMLInputElement | HTMLTextAreaElement, value: string) {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

describe("TerminalPanel command approval workbench", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    useWorkspaceStore.getState().resetRun();
    useWorkspaceStore.setState({
      terminalOutputs: {},
      selection: { harness_id: "codex", model_id: "gpt-5", effort_id: "high", permission_mode: "supervised", provider_id: "openai" },
      host: { id: "host-1", name: "test host", platform: "darwin", release: "x", pid: 1, default_cwd: "/tmp/project", broker_rss_bytes: 1024 },
      browserActions: [],
    });
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  it("asks for a command when no agent is installed", async () => {
    useWorkspaceStore.setState({ selection: null });
    const broker = makeMockBroker(async (method) =>
      method === "terminal.list"
        ? { terminals: [] }
        : method === "terminal.request"
          ? { request_id: "req-9", command_hash: "hash-9", argv: [], cwd: "/tmp/project", env_keys: [], permission_mode: "supervised", provenance: {}, timeout_seconds: 60, requires_approval: true }
          : {},
    );
    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();
    const button = container.querySelector("[data-testid=request-terminal]") as HTMLButtonElement;
    expect(button.disabled).toBe(false);
    await act(async () => button.click());
    await settle();
    expect(broker.request).toHaveBeenCalledWith("terminal.request", expect.objectContaining({ permission_mode: "supervised", cwd: "/tmp/project" }));
    expect(useWorkspaceStore.getState().terminalRequest?.request_id).toBe("req-9");
  });

  it("uses PowerShell for a typed command on Windows", async () => {
    const host = useWorkspaceStore.getState().host!;
    useWorkspaceStore.setState({ host: { ...host, platform: "windows" } });
    const broker = makeMockBroker(async (method) => (method === "terminal.list" ? { terminals: [] } : {}));
    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=request-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith(
      "terminal.request",
      expect.objectContaining({
        argv: ["powershell.exe", "-NoProfile", "-Command", "echo openbrowser-broker-ok; sleep 30"],
      }),
    );
    expect(container.textContent).not.toContain("/bin/sh");
  });

  it("shows a spinner on both approval buttons while a decision is in flight", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "terminal.list") return { terminals: [] };
      if (method === "terminal.request")
        return {
          request_id: "req-busy",
          command_hash: "hash-busy",
          argv: ["/bin/sh", "-c", "echo openbrowser-broker-ok; sleep 30"],
          cwd: "/tmp/project",
          env_keys: [],
          permission_mode: "supervised",
          provenance: { kind: "user", surface: "terminal-inspector" },
          timeout_seconds: 60,
          requires_approval: true,
        };
      if (method === "approval.decide") {
        await gate;
        return { decided: true };
      }
      return {};
    });
    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=request-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    const decline = container.querySelector("[data-testid=decline-terminal]") as HTMLButtonElement;
    const approve = container.querySelector("[data-testid=approve-terminal]") as HTMLButtonElement;
    await act(async () => {
      decline.click();
    });
    await settle();
    expect(decline.disabled).toBe(true);
    expect(decline.querySelector(".spinner")).not.toBeNull();
    expect(approve.disabled).toBe(true);
    expect(approve.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await settle();
    expect(useWorkspaceStore.getState().terminalRequest).toBeNull();
  });

  it("requests approval, starts on approval, stops with proof, and builds a local receipt", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "terminal.list") return { terminals: [] };
      if (method === "terminal.request")
        return {
          request_id: "req-1",
          command_hash: "hash-1",
          argv: ["/bin/sh", "-c", "echo openbrowser-broker-ok; sleep 30"],
          cwd: "/tmp/project",
          env_keys: [],
          permission_mode: "supervised",
          provenance: { kind: "user", surface: "terminal-inspector" },
          timeout_seconds: 60,
          requires_approval: true,
        };
      if (method === "terminal.start") return { terminal_id: "term-1", pid: 4242, pgid: 4242, started_at_ms: 1 };
      if (method === "terminal.stop")
        return {
          terminal_id: "term-1",
          pid: 4242,
          pgid: 4242,
          exit_code: 0,
          status: "exited",
          process_group_alive: false,
          leader_alive: false,
          output: "openbrowser-broker-ok",
          peak_rss_bytes: 1024,
          ownership: "owned",
          escaped_processes_alive: false,
          audit_error: null,
        };
      if (method === "receipt.get") return { event_count: 3 };
      return {};
    });

    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();

    await act(async () => {
      (container.querySelector("[data-testid=request-terminal]") as HTMLButtonElement).click();
    });
    await settle();

    expect(broker.request).toHaveBeenCalledWith(
      "terminal.request",
      expect.objectContaining({
        argv: ["/bin/sh", "-c", "echo openbrowser-broker-ok; sleep 30"],
        cwd: "/tmp/project",
        provenance: { kind: "user", surface: "terminal-inspector" },
        timeout_seconds: 60,
        permission_mode: "supervised",
      }),
    );
    expect(useWorkspaceStore.getState().terminalRequest?.request_id).toBe("req-1");

    await act(async () => {
      (container.querySelector("[data-testid=approve-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("approval.decide", expect.objectContaining({ request_id: "req-1", command_hash: "hash-1", decision: "approved" }));
    expect(useWorkspaceStore.getState().terminal?.terminal_id).toBe("term-1");

    await act(async () => {
      (container.querySelector("[data-testid=stop-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector(".proof-pass")?.textContent).toContain("process group alive: false");
    expect(container.querySelector(".proof-pass")?.textContent).toContain("leader alive: false");
    expect(container.querySelector(".proof-pass")?.textContent).toContain("escaped processes alive: false");
    expect(container.querySelector(".proof-pass")?.textContent).toContain("owned process group: owned");

    useWorkspaceStore.getState().appendBrowserAction({ action: "read", tab_id: 7, title: "Fixture", url: "https://example.test", sent_to_model: false });

    await act(async () => {
      (container.querySelector("[data-testid=build-receipt]") as HTMLButtonElement).click();
    });
    await settle();
    const receipt = JSON.parse(container.querySelector("[data-testid=receipt-json]")!.textContent!);
    expect(receipt.terminal_request.request_id).toBe("req-1");
    expect(receipt.stop.terminal_id).toBe("term-1");
    expect(receipt.browser_actions).toHaveLength(1);
    expect(receipt.data_flow.sent_to_model).toBe(false);
  });

  it("preserves the terminal list when a refresh fails and clears the error on Retry", async () => {
    let listCalls = 0;
    const broker = makeMockBroker(async (method) => {
      if (method === "terminal.list") {
        listCalls += 1;
        if (listCalls === 2) throw new Error("Broker is not connected.");
        return {
          terminals: [
            {
              terminal_id: "term-1",
              pid: 4242,
              pgid: 4242,
              status: "running",
              cwd: "/tmp/project",
              argv: ["/bin/sh", "-c", "echo openbrowser-broker-ok; sleep 30"],
            },
          ],
        };
      }
      if (method === "terminal.stop") throw new Error("Stop refused by broker");
      return {};
    });

    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();
    expect(container.querySelectorAll("[data-testid=terminal-row]").length).toBe(1);

    await act(async () => {
      (container.querySelector("[data-testid=terminal-refresh]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")?.textContent).toContain("Broker is not connected.");
    expect(container.querySelectorAll("[data-testid=terminal-row]").length).toBe(1);

    await act(async () => {
      (container.querySelector("[data-testid=terminal-error-retry]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")).toBeNull();
    expect(container.querySelectorAll("[data-testid=terminal-row]").length).toBe(1);

    await act(async () => {
      (container.querySelector("[data-testid=terminal-stop]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")?.textContent).toContain("Stop refused by broker");
    expect(container.querySelectorAll("[data-testid=terminal-row]").length).toBe(1);
  });

  it("shows inline validation and request errors that can be dismissed", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "terminal.list") return { terminals: [] };
      if (method === "terminal.request") throw new Error("Request rejected by policy");
      return {};
    });

    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();

    const input = container.querySelector("[data-testid=terminal-command-input]") as HTMLInputElement;
    await act(async () => {
      setNativeValue(input, "   ");
    });
    await act(async () => {
      (container.querySelector("[data-testid=request-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")?.textContent).toContain("Enter a command");

    await act(async () => {
      setNativeValue(input, "printf ok");
    });
    await act(async () => {
      (container.querySelector("[data-testid=terminal-error-dismiss]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")).toBeNull();

    await act(async () => {
      (container.querySelector("[data-testid=request-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")?.textContent).toContain("Request rejected by policy");

    await act(async () => {
      (container.querySelector("[data-testid=terminal-error-dismiss]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")).toBeNull();
  });

  it("shows inline action errors when approval fails without discarding the approval", async () => {
    let decideShouldFail = true;
    const broker = makeMockBroker(async (method) => {
      if (method === "terminal.list") return { terminals: [] };
      if (method === "terminal.request")
        return {
          request_id: "req-1",
          command_hash: "hash-1",
          argv: ["/bin/sh", "-c", "echo openbrowser-broker-ok; sleep 30"],
          cwd: "/tmp/project",
          env_keys: [],
          permission_mode: "supervised",
          provenance: { kind: "user", surface: "terminal-inspector" },
          timeout_seconds: 60,
          requires_approval: true,
        };
      if (method === "approval.decide") {
        if (decideShouldFail) throw new Error("Approval was already decided");
        return { decision: "approved" };
      }
      if (method === "terminal.start") return { terminal_id: "term-1", pid: 4242, pgid: 4242, started_at_ms: 1 };
      if (method === "terminal.stop") throw new Error("Stop refused by broker");
      return {};
    });

    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();

    await act(async () => {
      (container.querySelector("[data-testid=request-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector(".approval-card")).toBeTruthy();

    await act(async () => {
      (container.querySelector("[data-testid=approve-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")?.textContent).toContain("Approval was already decided");
    expect(container.querySelector(".approval-card")).toBeTruthy();

    decideShouldFail = false;
    await act(async () => {
      (container.querySelector("[data-testid=approve-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")).toBeNull();
    expect(useWorkspaceStore.getState().terminal?.terminal_id).toBe("term-1");

    await act(async () => {
      (container.querySelector("[data-testid=stop-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-error]")?.textContent).toContain("Stop refused by broker");
    expect(useWorkspaceStore.getState().stop).toBeNull();
  });

  it("reads terminal output chunks from both broker field names and bounds per-terminal buffers", () => {
    expect(terminalOutputText({ data: "python chunk" })).toBe("python chunk");
    expect(terminalOutputText({ chunk: "rust chunk" })).toBe("rust chunk");
    expect(terminalOutputText({ data: "data wins", chunk: "chunk" })).toBe("data wins");
    expect(terminalOutputText({})).toBe("");
    expect(terminalOutputText(undefined)).toBe("");

    const store = useWorkspaceStore.getState();
    store.appendTerminalOutput("term-a", "one");
    store.appendTerminalOutput("term-b", "two");
    store.appendTerminalOutput("term-a", " three");
    expect(useWorkspaceStore.getState().terminalOutputs).toMatchObject({ "term-a": "one three", "term-b": "two" });

    useWorkspaceStore.getState().appendTerminalOutput("term-c", "x".repeat(TERMINAL_OUTPUT_LIMIT + 64));
    expect(useWorkspaceStore.getState().terminalOutputs["term-c"]).toHaveLength(TERMINAL_OUTPUT_LIMIT);
  });

  it("splits terminal panes, shows per-terminal output, and resizes with the keyboard", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "terminal.list")
        return {
          terminals: [
            { terminal_id: "term-a", pid: 111, status: "running", cwd: "/tmp/project", argv: ["/bin/sh", "-c", "printf a"] },
            { terminal_id: "term-b", pid: 222, status: "exited", cwd: "/tmp/project", argv: ["/bin/sh", "-c", "printf b"] },
          ],
        };
      return {};
    });

    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();

    expect(container.querySelector("[data-testid=terminal-pane-2]")).toBeNull();
    expect((container.querySelector("[data-testid=terminal-pane-select-1]") as HTMLSelectElement).value).toBe("term-b");

    await act(async () => {
      (container.querySelector("[data-testid=terminal-split]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelectorAll("[data-testid=terminal-pane-1]").length).toBe(1);
    expect(container.querySelectorAll("[data-testid=terminal-pane-2]").length).toBe(1);
    expect((container.querySelector("[data-testid=terminal-pane-select-2]") as HTMLSelectElement).value).toBe("term-a");

    await act(async () => {
      useWorkspaceStore.getState().appendTerminalOutput("term-a", "chunk from a");
      useWorkspaceStore.getState().appendTerminalOutput("term-b", "chunk from b");
    });
    expect(container.querySelector("[data-testid=terminal-pane-output-1]")?.textContent).toContain("chunk from b");
    expect(container.querySelector("[data-testid=terminal-pane-output-2]")?.textContent).toContain("chunk from a");

    const select2 = container.querySelector("[data-testid=terminal-pane-select-2]") as HTMLSelectElement;
    await act(async () => {
      select2.value = "term-b";
      select2.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-pane-output-2]")?.textContent).toContain("chunk from b");

    const separator = container.querySelector("[data-testid=terminal-pane-separator]") as HTMLElement;
    expect(separator.getAttribute("aria-valuenow")).toBe("50");
    await act(async () => {
      separator.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
    });
    expect(separator.getAttribute("aria-valuenow")).toBe("55");
    await act(async () => {
      separator.dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true }));
    });
    expect(separator.getAttribute("aria-valuenow")).toBe("20");

    await act(async () => {
      (container.querySelector("[data-testid=terminal-split-direction]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-panes]")?.getAttribute("data-orientation")).toBe("columns");

    await act(async () => {
      (container.querySelector("[data-testid=terminal-split]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=terminal-pane-2]")).toBeNull();
  });

  it("binds a newly started terminal to the active pane without replacing the other pane", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "terminal.list")
        return { terminals: [{ terminal_id: "term-a", pid: 111, status: "running", cwd: "/tmp/project", argv: ["/bin/sh", "-c", "printf a"] }] };
      if (method === "terminal.request")
        return {
          request_id: "req-1",
          command_hash: "hash-1",
          argv: ["/bin/sh", "-c", "echo openbrowser-broker-ok; sleep 30"],
          cwd: "/tmp/project",
          env_keys: [],
          permission_mode: "supervised",
          provenance: { kind: "user", surface: "terminal-inspector" },
          timeout_seconds: 60,
          requires_approval: true,
        };
      if (method === "terminal.start") return { terminal_id: "term-new", pid: 333, pgid: 333, started_at_ms: 1 };
      return {};
    });

    await act(async () => {
      root.render(<TerminalPanel broker={broker} thread={null} />);
    });
    await settle();

    await act(async () => {
      (container.querySelector("[data-testid=terminal-split]") as HTMLButtonElement).click();
    });
    await settle();
    expect((container.querySelector("[data-testid=terminal-pane-select-1]") as HTMLSelectElement).value).toBe("term-a");
    expect((container.querySelector("[data-testid=terminal-pane-select-2]") as HTMLSelectElement).value).toBe("");

    await act(async () => {
      container.querySelector("[data-testid=terminal-pane-2]")?.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    });
    expect(container.querySelector("[data-testid=terminal-pane-2]")?.getAttribute("data-active")).toBe("true");

    await act(async () => {
      (container.querySelector("[data-testid=request-terminal]") as HTMLButtonElement).click();
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=approve-terminal]") as HTMLButtonElement).click();
    });
    await settle();

    expect((container.querySelector("[data-testid=terminal-pane-select-2]") as HTMLSelectElement).value).toBe("term-new");
    expect((container.querySelector("[data-testid=terminal-pane-select-1]") as HTMLSelectElement).value).toBe("term-a");
    await act(async () => {
      useWorkspaceStore.getState().appendTerminalOutput("term-new", "fresh output");
    });
    expect(container.querySelector("[data-testid=terminal-pane-output-2]")?.textContent).toContain("fresh output");
    expect(container.querySelector("[data-testid=terminal-pane-output-1]")?.textContent).not.toContain("fresh output");
  });
});
