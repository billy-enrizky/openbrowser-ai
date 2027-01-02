import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, Capabilities, Selection } from "../lib/protocol";
import type { Thread as WorkspaceThread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import { ThreadsView } from "./Views";

type Call = { method: string; params?: Record<string, unknown> };

function setNativeValue(el: HTMLTextAreaElement, value: string) {
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const host = { id: "host-1", name: "test-host", platform: "darwin", release: "test", pid: 1, default_cwd: "/tmp", broker_rss_bytes: 1 };

const codex = {
  id: "codex",
  name: "Codex",
  kind: "local",
  available: true,
  models: [{ id: "gpt-5-codex", name: "GPT-5 Codex", provider: "openai", efforts: [{ id: "high", name: "High" }], image_support: false }],
  permission_modes: [
    { id: "supervised", name: "Supervised", terminal: "approval-required" },
    { id: "full-access", name: "Full access", terminal: "no-approval" },
  ],
  supports: { agent_run: true, subagents: false },
  rate_limits: {},
};

const withAgent: Capabilities = { protocol: 1, host, harnesses: [codex] };
const withoutAgent: Capabilities = { protocol: 1, host, harnesses: [] };
const selection: Selection = { harness_id: "codex", model_id: "gpt-5-codex", effort_id: "high", permission_mode: "full-access", provider_id: "openai" };

function makeThread(overrides: Partial<WorkspaceThread> = {}): WorkspaceThread {
  return {
    thread_id: "t-1",
    title: "Checkout bug",
    project: "/Users/a/code/shop",
    branch: "main",
    worktree: "",
    pr_url: "",
    harness_id: "codex",
    model_id: "gpt-5-codex",
    effort_id: "high",
    permission_mode: "supervised",
    status: "settled",
    pinned: false,
    snoozed_until_ms: null,
    archived: false,
    created_at_ms: 1,
    updated_at_ms: Date.now() - 60_000,
    pending_queue_count: 0,
    draft: false,
    ...overrides,
  };
}

function installChrome() {
  const values: Record<string, unknown> = {};
  vi.stubGlobal("chrome", {
    storage: {
      local: {
        get: vi.fn(async (key: string) => ({ [key]: values[key] })),
        set: vi.fn(async (update: Record<string, unknown>) => void Object.assign(values, update)),
        remove: vi.fn(async (key: string) => void delete values[key]),
      },
    },
    tabs: { query: vi.fn(async () => []) },
    windows: { getAll: vi.fn(async () => []) },
    runtime: { getURL: (path: string) => `chrome-extension://testextension/${path}`, sendMessage: vi.fn(async () => ({ ok: true, grants: [] })) },
  });
}

const commandMessage = (id: string, text: string) => ({
  message_id: `m-${id}`, thread_id: "t-1", role: "user", kind: "command", content: text, metadata: { command_id: id }, ts: 1,
});
const resultMessage = (id: string, text: string, extra: Record<string, unknown> = {}) => ({
  message_id: `r-${id}`, thread_id: "t-1", role: "user", kind: "command_output", content: text, metadata: { command_id: id, exit_code: 0, ...extra }, ts: 2,
});

describe("a command typed with an exclamation mark", () => {
  let container: HTMLDivElement;
  let root: Root;
  let calls: Call[];
  let saved: Array<Record<string, unknown>>;
  let commandReply: () => Record<string, unknown>;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: withAgent,
      selection,
      host,
      tabs: [],
      windows: [],
      scope: new Map(),
      preferences: {},
      composerRequest: null,
    });
    installChrome();
    calls = [];
    saved = [];
    commandReply = () => ({ command_id: "c-1" });
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  async function mount(thread: WorkspaceThread, options: { running?: boolean; messages?: Array<Record<string, unknown>> } = {}) {
    saved = options.messages ?? [];
    const broker = {
      status: "connected",
      request: vi.fn(async (method: string, params?: Record<string, unknown>) => {
        calls.push({ method, params });
        if (method === "thread.get") return { messages: saved, queue: null, has_more: false };
        if (method === "run.list") {
          return options.running
            ? { runs: [{ run_id: "r-1", thread_id: thread.thread_id, status: "running", created_at_ms: 1, updated_at_ms: 2, started_at_ms: 1 }] }
            : { runs: [] };
        }
        if (method === "audit.list") return { events: [] };
        if (method === "thread.queue.list") return { queue: null };
        if (method === "thread.command") return commandReply();
        return {};
      }),
      requestWithOperation: vi.fn(async () => ({})),
      onEvent: vi.fn(() => () => undefined),
    } as unknown as BrokerClient;
    act(() => {
      root.render(<ThreadsView broker={broker} thread={thread} onRefresh={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    return broker;
  }

  const box = () => container.querySelector("#thread-composer") as HTMLTextAreaElement;
  const sendButton = () => container.querySelector("[data-testid=send-message]") as HTMLButtonElement | null;
  const sent = () => calls.filter((call) => call.method === "thread.command");

  async function type(text: string) {
    await act(async () => setNativeValue(box(), text));
    await settle();
  }

  async function press() {
    await act(async () => sendButton()!.click());
    await settle(40);
  }

  it("runs the command at once, with no approval and no Terminal tab", async () => {
    await mount(makeThread());
    await type("!ls -la");
    await press();
    expect(sent()).toHaveLength(1);
    expect(sent()[0]!.params).toMatchObject({ thread_id: "t-1", command: "ls -la" });
    expect(typeof sent()[0]!.params?.operation_id).toBe("string");
    const methods = calls.map((call) => call.method);
    expect(methods).not.toContain("terminal.request");
    expect(methods).not.toContain("terminal.start");
    expect(box().value).toBe("");
  });

  it("is never a message for the agent", async () => {
    await mount(makeThread());
    await type("!ls -la");
    await press();
    const methods = calls.map((call) => call.method);
    expect(methods).not.toContain("run.start");
    expect(methods).not.toContain("thread.message");
    expect(methods).not.toContain("thread.update");
  });

  it("sends the command as typed, and the broker picks the shell of its own computer", async () => {
    useWorkspaceStore.setState({ host: { ...host, platform: "windows" } });
    await mount(makeThread());
    await type("!dir");
    await press();
    expect(sent()[0]!.params?.command).toBe("dir");
    expect(sent()[0]!.params).not.toHaveProperty("argv");
  });

  it("uses a new operation id for each send", async () => {
    await mount(makeThread());
    await type("!ls");
    await press();
    await type("!ls");
    await press();
    const ids = sent().map((call) => call.params?.operation_id);
    expect(ids).toHaveLength(2);
    expect(ids[0]).not.toBe(ids[1]);
  });

  it("works when no agent is installed", async () => {
    useWorkspaceStore.setState({ capabilities: withoutAgent, selection: null });
    await mount(makeThread({ harness_id: "" }));
    await type("!git status");
    await press();
    expect(sent()).toHaveLength(1);
  });

  it("works while an agent is running and does not become a queued follow-up", async () => {
    await mount(makeThread({ status: "working" }), { running: true });
    await type("!ls");
    await act(async () => {
      box().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    await settle(40);
    expect(sent()).toHaveLength(1);
    expect(calls.map((call) => call.method)).not.toContain("thread.queue.add");
  });

  it("sends the command on Enter", async () => {
    await mount(makeThread());
    await type("!pwd");
    await act(async () => {
      box().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    await settle(40);
    expect(sent()).toHaveLength(1);
  });

  it("does nothing for a bare exclamation mark and leaves it in the box", async () => {
    await mount(makeThread());
    await type("!");
    expect(sendButton()!.disabled).toBe(true);
    await act(async () => {
      box().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    await settle(40);
    expect(sent()).toHaveLength(0);
    expect(box().value).toBe("!");
  });

  it("says what happens while the command is being typed", async () => {
    await mount(makeThread());
    expect(container.querySelector("[data-testid=command-note]")).toBeNull();
    await type("!ls");
    expect(container.querySelector("[data-testid=command-note]")?.textContent).toBe("Runs now on your computer. It cannot ask for input. The agent reads what it prints.");
    expect(sendButton()!.getAttribute("aria-label")).toBe("Run command");
    await type("ls");
    expect(container.querySelector("[data-testid=command-note]")).toBeNull();
    expect(sendButton()!.getAttribute("aria-label")).toBe("Send message");
  });

  it("turns the box into a terminal while the message starts with an exclamation mark", async () => {
    await mount(makeThread());
    const card = () => container.querySelector(".composer-card") as HTMLElement;
    expect(card().getAttribute("data-mode")).toBe("message");
    await type("!");
    expect(card().getAttribute("data-mode")).toBe("terminal");
    await type("!ls -la");
    expect(card().getAttribute("data-mode")).toBe("terminal");
    await type("  !pwd");
    expect(card().getAttribute("data-mode")).toBe("terminal");
    await type("ls");
    expect(card().getAttribute("data-mode")).toBe("message");
    await type("what does ! mean");
    expect(card().getAttribute("data-mode")).toBe("message");
  });

  it("shows a prompt mark and the folder of the thread in terminal mode, and nothing of it in message mode", async () => {
    await mount(makeThread({ project: "/Users/a/code/shop" }));
    expect(container.querySelector("[data-testid=terminal-prompt]")).toBeNull();
    await type("!ls");
    const prompt = container.querySelector("[data-testid=terminal-prompt]");
    expect(prompt).not.toBeNull();
    expect(prompt?.textContent).toContain("shop");
    expect(prompt?.getAttribute("aria-hidden")).toBe("true");
    await type("ls");
    expect(container.querySelector("[data-testid=terminal-prompt]")).toBeNull();
  });

  it("says in one line that a command cannot ask for input", async () => {
    await mount(makeThread());
    await type("!python");
    const note = container.querySelector("[data-testid=command-note]")?.textContent ?? "";
    expect(note).toContain("cannot ask for input");
  });

  it("lets the person leave the terminal with Escape, which clears the command and keeps messages alone", async () => {
    await mount(makeThread());
    await type("!ls");
    await act(async () => {
      box().dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    });
    await settle();
    expect(box().value).toBe("");
    expect((container.querySelector(".composer-card") as HTMLElement).getAttribute("data-mode")).toBe("message");
    await type("plain question");
    await act(async () => {
      box().dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    });
    await settle();
    expect(box().value).toBe("plain question");
  });

  it("has no placeholder about messages in terminal mode and a command placeholder instead", async () => {
    await mount(makeThread());
    expect(box().placeholder).toContain("Ask anything");
    await type("!");
    expect(box().placeholder).toBe("Type a command");
  });

  it("gives the text back and says so when the broker refuses", async () => {
    commandReply = () => {
      throw new Error("That folder is not there anymore");
    };
    await mount(makeThread());
    await type("!ls");
    await press();
    expect(box().value).toBe("!ls");
  });

  it("shows the command and what it printed as two cards", async () => {
    await mount(makeThread(), { messages: [commandMessage("a", "echo hi"), resultMessage("a", "hi\n")] });
    const turn = container.querySelector("[data-testid=command-turn]");
    expect(turn?.textContent).toContain("echo hi");
    const result = container.querySelector("[data-testid=command-result]");
    expect(result?.getAttribute("data-state")).toBe("done");
    expect(result?.textContent).toContain("Done");
    expect(result?.querySelector("pre")?.textContent).toBe("hi");
    // A result never shows twice.
    expect(container.querySelectorAll("[data-testid=command-result]")).toHaveLength(1);
  });

  it("shows a failed command in plain words", async () => {
    await mount(makeThread(), { messages: [commandMessage("a", "false"), resultMessage("a", "", { exit_code: 1 })] });
    const result = container.querySelector("[data-testid=command-result]");
    expect(result?.getAttribute("data-state")).toBe("failed");
    expect(result?.textContent).toContain("Failed with code 1");
    expect(result?.querySelector("pre")?.textContent).toBe("No output");
  });

  it("shows a spinner while the command runs, and a way to stop it", async () => {
    await mount(makeThread(), { messages: [commandMessage("a", "sleep 60")] });
    const result = container.querySelector("[data-testid=command-result]");
    expect(result?.getAttribute("data-state")).toBe("running");
    expect(result?.querySelector(".spin")).not.toBeNull();
    expect(result?.querySelector("pre")).toBeNull();
    const stop = container.querySelector("[data-testid=stop-command]") as HTMLButtonElement;
    expect(stop).not.toBeNull();
    await act(async () => stop.click());
    await settle(40);
    expect(calls.filter((call) => call.method === "thread.command.stop")).toHaveLength(1);
    expect(calls.find((call) => call.method === "thread.command.stop")?.params).toEqual({ thread_id: "t-1" });
  });

  it("does not start a second command while one runs", async () => {
    await mount(makeThread(), { messages: [commandMessage("a", "sleep 60")] });
    await type("!pwd");
    expect(sendButton()!.disabled).toBe(true);
    expect(container.querySelector("[data-testid=command-note]")?.textContent).toBe("A command is running. Stop it first.");
    await press();
    expect(sent()).toHaveLength(0);
    expect(box().value).toBe("!pwd");
  });

  it("can run again once the result has come", async () => {
    await mount(makeThread(), { messages: [commandMessage("a", "ls"), resultMessage("a", "x")] });
    expect(container.querySelector("[data-testid=stop-command]")).toBeNull();
    await type("!pwd");
    expect(sendButton()!.disabled).toBe(false);
    await press();
    expect(sent()).toHaveLength(1);
  });

  it("keeps a question that only contains an exclamation mark as a question", async () => {
    await mount(makeThread());
    await type("why does the build fail!");
    await press();
    expect(sent()).toHaveLength(0);
    expect(calls.map((call) => call.method)).toContain("run.start");
  });
});

describe("a thread whose agent is no longer offered", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: withAgent,
      selection: { ...selection, permission_mode: "supervised" },
      host,
      tabs: [],
      windows: [],
      scope: new Map(),
      preferences: {},
      composerRequest: null,
    });
    installChrome();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("moves to an agent that can answer", async () => {
    const broker = {
      status: "connected",
      request: vi.fn(async (method: string) => {
        if (method === "thread.get") return { messages: [], queue: null, has_more: false };
        if (method === "run.list") return { runs: [] };
        if (method === "audit.list") return { events: [] };
        if (method === "thread.queue.list") return { queue: null };
        return {};
      }),
      requestWithOperation: vi.fn(async () => ({})),
      onEvent: vi.fn(() => () => undefined),
    } as unknown as BrokerClient;
    const thread = makeThread({ harness_id: "local-terminal", model_id: "none", effort_id: "fixed" });
    act(() => {
      root.render(<ThreadsView broker={broker} thread={thread} onRefresh={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    expect(useWorkspaceStore.getState().selection?.harness_id).toBe("codex");
    expect(useWorkspaceStore.getState().selection?.model_id).toBe("gpt-5-codex");
    expect(container.querySelector("[data-testid=send-message]")?.getAttribute("aria-label")).toBe("Send message");
  });
});
