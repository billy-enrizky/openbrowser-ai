import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrokerError, type BrokerClient } from "../lib/protocol";
import type { Thread } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";
import { inspectorTabOf, type InspectorTab } from "./inspector-tabs";
import { RightInspector } from "./RightInspector";

function setNativeValue(el: HTMLInputElement | HTMLTextAreaElement, value: string) {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function makeBroker(
  handler: (method: string, params?: Record<string, unknown>) => Promise<any>,
  status: "connected" | "reconnecting" | "disconnected" = "connected",
): BrokerClient {
  return {
    status,
    request: vi.fn(handler),
    onEvent: vi.fn(() => () => undefined),
    onStatus: vi.fn(() => () => undefined),
  } as unknown as BrokerClient;
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

describe("RightInspector icon tab bar", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({ log: [] });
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
  });

  const show = (tab: InspectorTab, more: Partial<Parameters<typeof RightInspector>[0]> = {}) => act(async () => root.render(
    <RightInspector
      broker={makeBroker(async () => ({}))}
      tab={tab}
      onTabChange={() => {}}
      onClose={() => {}}
      project={null}
      thread={null}
      width={420}
      onWidthChange={() => {}}
      onOpenThread={() => {}}
      {...more}
    />,
  ));
  const tabs = () => [...container.querySelectorAll<HTMLButtonElement>('[role="tab"]')];

  it("has four tabs with names, also for the keyboard", async () => {
    const onTabChange = vi.fn();
    await show("Changes", { onTabChange });
    expect(tabs().map((item) => item.getAttribute("aria-label"))).toEqual(["Files", "Changes", "Workers", "Side chat"]);
    expect(tabs().map((item) => item.tabIndex)).toEqual([-1, 0, -1, -1]);
    expect(tabs()[1].getAttribute("aria-selected")).toBe("true");
    expect(container.querySelector("#inspector-panel")?.getAttribute("aria-labelledby")).toBe("inspector-tab-changes");
    await act(async () => tabs()[3].click());
    expect(onTabChange).toHaveBeenLastCalledWith("Side chat");
    await act(async () => container.querySelector('[role="tablist"]')!.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })));
    expect(onTabChange).toHaveBeenLastCalledWith("Workers");
    expect(document.activeElement).toBe(tabs()[2]);
  });

  it("has no Browser tab and no Terminal tab", async () => {
    await show("Files");
    const names = tabs().map((item) => item.getAttribute("aria-label"));
    expect(names).not.toContain("Browser");
    expect(names).not.toContain("Terminal");
    expect(container.querySelector("[data-testid=terminal-command-input]")).toBeNull();
  });

  it("shows changes and the pull request in one tab", async () => {
    const onChangesPart = vi.fn();
    await show("Changes", { onChangesPart });
    const part = (name: string) => container.querySelector<HTMLButtonElement>(`[data-testid=changes-part-${name}]`)!;
    expect(part("changes").getAttribute("aria-pressed")).toBe("true");
    await act(async () => part("pull-request").click());
    expect(onChangesPart).toHaveBeenCalledWith("pull-request");
    await show("Changes", { changesPart: "pull-request" });
    expect(part("pull-request").getAttribute("aria-pressed")).toBe("true");
  });

  it("opens old links at the new place", () => {
    expect(["browser", "terminal", "side-chat", "diff", "pull-request", "subagents", "approvals", "logs", "x", null].map(inspectorTabOf)).toEqual(
      [null, null, "Side chat", "Changes", "Changes", "Workers", null, null, null, null],
    );
  });
});

describe("RightInspector side chat panel states", () => {
  let container: HTMLDivElement;
  let root: Root;
  const sideThread: Thread = {
    thread_id: "thread-side",
    title: "Side chat thread",
    project: "/tmp/repo",
    branch: "main",
    worktree: "",
    pr_url: "",
    harness_id: "codex",
    model_id: "gpt-5",
    effort_id: "medium",
    permission_mode: "supervised",
    status: "active",
    pinned: false,
    snoozed_until_ms: null,
    archived: false,
    created_at_ms: 1,
    updated_at_ms: 1,
  };

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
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
  });

  function render(broker: BrokerClient, thread: Thread | null = sideThread) {
    act(() => {
      root.render(
        <RightInspector
          broker={broker}
          tab="Side chat"
          onTabChange={() => {}}
          onClose={() => {}}
          project={null}
          thread={thread}
          width={420}
          onWidthChange={() => {}}
          onOpenThread={() => {}}
        />,
      );
    });
  }

  it("shows an empty state when a thread has no side messages", async () => {
    const broker = makeBroker(async () => ({
      messages: [{ message_id: "m-1", thread_id: sideThread.thread_id, role: "user", kind: "chat", content: "Main thread question", metadata: {}, ts: 1 }],
    }));
    render(broker);
    await settle();
    expect(document.querySelector("[data-testid=side-chat-empty]")?.textContent ?? "").toContain("No side messages yet");
    expect(document.querySelector("[data-testid=side-chat-list]")).toBeNull();
    expect(document.body.textContent ?? "").not.toContain("Main thread question");
  });

  it("prompts to connect before the runtime is reachable", async () => {
    const broker = makeBroker(async () => ({ messages: [] }), "reconnecting");
    render(broker);
    await settle();
    expect(document.querySelector("[data-testid=side-chat-disconnected]")?.textContent ?? "").toContain("Connect the runtime to load side chat.");
    expect(document.querySelector("[data-testid=side-chat-error]")).toBeNull();
    expect(broker.request).not.toHaveBeenCalled();
  });

  it("shows an inline load error and restores side messages on Retry", async () => {
    let fail = true;
    const broker = makeBroker(async () => {
      if (fail) throw new Error("Broker is not connected.");
      return {
        messages: [
          { message_id: "m-chat", thread_id: sideThread.thread_id, role: "user", kind: "chat", content: "Main thread question", metadata: {}, ts: 1 },
          { message_id: "m-side", thread_id: sideThread.thread_id, role: "user", kind: "side", content: "Remember the retry budget", metadata: {}, ts: 2 },
        ],
      };
    });
    render(broker);
    await settle();
    const error = document.querySelector("[data-testid=side-chat-error]");
    expect(error?.getAttribute("role")).toBe("alert");
    expect(error?.textContent ?? "").toContain("Broker is not connected.");

    fail = false;
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=side-chat-retry]")?.click();
    });
    await settle();
    expect(document.querySelector("[data-testid=side-chat-error]")).toBeNull();
    expect(document.querySelector("[data-testid=side-chat-list]")?.textContent ?? "").toContain("Remember the retry budget");
    expect(document.querySelector("[data-testid=side-chat-list]")?.textContent ?? "").not.toContain("Main thread question");
    expect(document.querySelector("[data-testid=side-chat-empty]")).toBeNull();
  });

  it("keeps the draft and shows an inline error when sending fails", async () => {
    let failSend = true;
    const messages: any[] = [];
    const broker = makeBroker(async (method, params) => {
      if (method === "thread.get") return { messages };
      if (method === "thread.side.start") {
        throw new BrokerError({
          message: "unsupported message type: thread.side.start",
          code: "invalid_request",
          method: "thread.side.start",
          request_id: "side-start-unsupported",
        });
      }
      if (method === "thread.message") {
        if (failSend) throw new Error("Broker is not connected.");
        const message = {
          message_id: "m-sent",
          thread_id: sideThread.thread_id,
          role: "user",
          kind: "side",
          content: String(params?.content ?? ""),
          metadata: {},
          ts: 3,
        };
        messages.push(message);
        return { message };
      }
      return {};
    });
    render(broker);
    await settle();
    setNativeValue(document.querySelector("#side-chat") as HTMLTextAreaElement, "Draft note");
    await settle(5);
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=side-chat-send]")?.click();
    });
    await settle();
    expect(document.querySelector("[data-testid=side-chat-error]")?.textContent ?? "").toContain("Broker is not connected.");
    expect((document.querySelector("#side-chat") as HTMLTextAreaElement).value).toBe("Draft note");

    failSend = false;
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=side-chat-send]")?.click();
    });
    await settle();
    expect(document.querySelector("[data-testid=side-chat-error]")).toBeNull();
    expect((document.querySelector("#side-chat") as HTMLTextAreaElement).value).toBe("");
    expect(document.querySelector("[data-testid=side-chat-list]")?.textContent ?? "").toContain("Draft note");
    expect(broker.request).toHaveBeenCalledWith("thread.message", {
      thread_id: sideThread.thread_id,
      role: "user",
      kind: "side",
      content: "Draft note",
    });
  });

  it("starts a side chat run, streams the reply, and shows the assistant message", async () => {
    const captured: { listener: ((event: any) => void) | null } = { listener: null };
    const messages: any[] = [];
    const broker = makeBroker(async (method, params) => {
      if (method === "thread.get") return { messages };
      if (method === "thread.side.start") {
        messages.push({
          message_id: "m-side-user",
          thread_id: sideThread.thread_id,
          role: "user",
          kind: "side",
          content: String(params?.prompt ?? ""),
          metadata: { run_id: "side-run-1" },
          ts: 1,
        });
        return { run_id: "side-run-1", status: "running", surface: "side" };
      }
      return {};
    });
    (broker.onEvent as unknown as ReturnType<typeof vi.fn>).mockImplementation((fn: (event: any) => void) => {
      captured.listener = fn;
      return () => {
        captured.listener = null;
      };
    });
    render(broker);
    await settle();
    setNativeValue(document.querySelector("#side-chat") as HTMLTextAreaElement, "What changed in the diff?");
    await settle(5);
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=side-chat-send]")?.click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("thread.side.start", {
      thread_id: sideThread.thread_id,
      prompt: "What changed in the diff?",
    });
    expect(broker.request).not.toHaveBeenCalledWith("thread.message", expect.anything());
    expect((document.querySelector("#side-chat") as HTMLTextAreaElement).value).toBe("");
    expect(document.querySelector("[data-testid=side-chat-streaming]")?.textContent ?? "").toContain("Waiting for the reply");
    await act(async () => {
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "run.delta", seq: 5, ts: 5, payload: { run_id: "main-run", thread_id: sideThread.thread_id, text: "Main reply leak", offset: 0 } });
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "run.delta", seq: 6, ts: 6, payload: { run_id: "side-run-1", thread_id: "other-thread", surface: "side", text: "Other thread leak", offset: 0 } });
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "run.delta", seq: 7, ts: 7, payload: { run_id: "side-run-1", thread_id: sideThread.thread_id, surface: "side", text: "The diff adds ", offset: 0 } });
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "run.delta", seq: 8, ts: 8, payload: { run_id: "side-run-1", thread_id: sideThread.thread_id, surface: "side", text: "one test.", offset: 14 } });
    });
    const streamingText = document.querySelector("[data-testid=side-chat-streaming]")?.textContent ?? "";
    expect(streamingText).toContain("The diff adds one test.");
    expect(streamingText).not.toContain("leak");
    messages.push({
      message_id: "m-side-assistant",
      thread_id: sideThread.thread_id,
      role: "assistant",
      kind: "side",
      content: "The diff adds one test.",
      metadata: { run_id: "side-run-1" },
      ts: 2,
    });
    await act(async () => {
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "run.completed", seq: 9, ts: 9, payload: { run_id: "side-run-1", thread_id: sideThread.thread_id, surface: "side", status: "completed" } });
    });
    await settle();
    expect(document.querySelector("[data-testid=side-chat-streaming]")).toBeNull();
    expect(document.querySelector("[data-testid=side-chat-list]")?.textContent ?? "").toContain("The diff adds one test.");
    expect(document.querySelector('[data-testid=side-chat-list] [data-role="assistant"]')).not.toBeNull();
  });

  it("is ready for the next message when the reply ended before the start was confirmed", async () => {
    const captured: { listener: ((event: any) => void) | null } = { listener: null };
    let runs = 0;
    const broker = makeBroker(async (method) => {
      if (method !== "thread.side.start") return { messages: [] };
      runs += 1;
      const payload = { run_id: `quick-${runs}`, thread_id: sideThread.thread_id, surface: "side" };
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "run.started", seq: runs * 10, ts: 1, payload });
      if (runs === 1) captured.listener?.({ v: 1, schema: 1, type: "event", event: "run.completed", seq: 11, ts: 2, payload });
      else captured.listener?.({ v: 1, schema: 1, type: "event", event: "run.delta", seq: 21, ts: 2, payload: { ...payload, text: "Early words", offset: 0 } });
      return { run_id: payload.run_id, status: "running", surface: "side" };
    });
    (broker.onEvent as unknown as ReturnType<typeof vi.fn>).mockImplementation((fn: (event: any) => void) => {
      captured.listener = fn;
      return () => { captured.listener = null; };
    });
    render(broker);
    await settle();
    const ask = async (text: string) => {
      setNativeValue(document.querySelector("#side-chat") as HTMLTextAreaElement, text);
      await settle(5);
      await act(async () => { document.querySelector<HTMLButtonElement>("[data-testid=side-chat-send]")?.click(); });
      await settle();
    };
    await ask("Quick question");
    expect(document.querySelector("[data-testid=side-chat-streaming]")).toBeNull();
    await ask("Second question");
    expect(runs).toBe(2);
    expect(document.querySelector("[data-testid=side-chat-streaming]")?.textContent).toContain("Early words");
  });

  it("stops a streaming side chat run through run.stop", async () => {
    const messages: any[] = [];
    const broker = makeBroker(async (method) => {
      if (method === "thread.get") return { messages };
      if (method === "thread.side.start") return { run_id: "side-run-2", status: "running", surface: "side" };
      if (method === "run.stop") return { run_id: "side-run-2", status: "stopped" };
      return {};
    });
    render(broker);
    await settle();
    setNativeValue(document.querySelector("#side-chat") as HTMLTextAreaElement, "Stop this side reply");
    await settle(5);
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=side-chat-send]")?.click();
    });
    await settle();
    expect((document.querySelector("[data-testid=side-chat-send]") as HTMLButtonElement | null)?.disabled).toBe(true);
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=side-chat-stop]")?.click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("run.stop", { run_id: "side-run-2" });
    expect(document.querySelector("[data-testid=side-chat-streaming]")).toBeNull();
  });

  it("appends distinct side messages from thread.message events", async () => {
    const captured: { listener: ((event: any) => void) | null } = { listener: null };
    const broker = makeBroker(async () => ({ messages: [] }));
    (broker.onEvent as unknown as ReturnType<typeof vi.fn>).mockImplementation((fn: (event: any) => void) => {
      captured.listener = fn;
      return () => {
        captured.listener = null;
      };
    });
    render(broker);
    await settle();
    await act(async () => {
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "thread.message", seq: 1, ts: 1, payload: { thread_id: "other-thread", message: { message_id: "m-other", kind: "side", content: "Other thread note" } } });
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "thread.message", seq: 2, ts: 2, payload: { thread_id: sideThread.thread_id, message: { message_id: "m-chat", kind: "chat", content: "Main thread message" } } });
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "thread.message", seq: 3, ts: 3, payload: { thread_id: sideThread.thread_id, message: { message_id: "m-side", kind: "side", content: "Live side note" } } });
      captured.listener?.({ v: 1, schema: 1, type: "event", event: "thread.message", seq: 4, ts: 4, payload: { thread_id: sideThread.thread_id, message: { message_id: "m-side", kind: "side", content: "Live side note" } } });
    });
    expect(document.querySelectorAll("[data-testid=side-chat-list] .message").length).toBe(1);
    expect(document.querySelector("[data-testid=side-chat-list]")?.textContent ?? "").toContain("Live side note");
    expect(document.querySelector("[data-testid=side-chat-list]")?.textContent ?? "").not.toContain("Main thread message");
    expect(document.querySelector("[data-testid=side-chat-empty]")).toBeNull();
  });
});

describe("RightInspector subagents panel states", () => {
  let container: HTMLDivElement;
  let root: Root;
  const workerThread: Thread = {
    thread_id: "thread-workers",
    title: "Worker thread",
    project: "/tmp/repo",
    branch: "main",
    worktree: "",
    pr_url: "",
    harness_id: "codex",
    model_id: "gpt-5",
    effort_id: "medium",
    permission_mode: "supervised",
    status: "active",
    pinned: false,
    snoozed_until_ms: null,
    archived: false,
    created_at_ms: 1,
    updated_at_ms: 1,
  };
  const worker = {
    agent_id: "agent-1",
    name: "Worker One",
    harness_id: "codex",
    model_id: "gpt-5",
    task: "Audit the checkout flow",
    status: "working",
    summary: "Reading files",
    action: "spawn_agent",
    call_id: null,
    permission_mode: "supervised",
    started_at_ms: 1,
    updated_at_ms: 1,
    finished_at_ms: null,
  };

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({ runSnapshot: null, capabilities: null, selection: null });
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
  });

  function render(broker: BrokerClient) {
    act(() => {
      root.render(
        <RightInspector
          broker={broker}
          tab="Workers"
          onTabChange={() => {}}
          onClose={() => {}}
          project={null}
          thread={workerThread}
          width={420}
          onWidthChange={() => {}}
          onOpenThread={() => {}}
        />,
      );
    });
  }

  it("shows the disconnected empty state before the runtime is reachable", async () => {
    const broker = makeBroker(async () => ({}), "reconnecting");
    render(broker);
    await settle();
    expect(document.querySelector("[data-testid=subagents-empty]")?.textContent ?? "").toContain("Connect the runtime to load workers.");
    expect(document.querySelector("[data-testid=subagent-error]")).toBeNull();
  });

  it("shows an inline error on a failed load, keeps workers, and clears on Retry", async () => {
    let fail = false;
    const broker = makeBroker(async (method) => {
      if (method === "orchestrator.list") return { orchestrators: [] };
      if (method === "run.list") {
        if (fail) throw new Error("Broker is not connected.");
        return { runs: [{ run_id: "run-1" }] };
      }
      if (method === "run.get")
        return {
          run: {
            run_id: "run-1",
            status: "running",
            harness_id: "codex",
            model_id: "gpt-5",
            permission_mode: "supervised",
            started_at_ms: 1,
            finished_at_ms: null,
            subagents: [worker],
            subagents_truncated: false,
          },
        };
      return {};
    });
    render(broker);
    await settle();
    expect(document.querySelector("[data-testid=subagent-card-agent-1]")).not.toBeNull();

    fail = true;
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=subagents-refresh]")?.click();
    });
    await settle();
    expect(document.querySelector("[data-testid=subagent-error]")?.textContent ?? "").toContain("Broker is not connected.");
    expect(document.querySelector("[data-testid=subagent-card-agent-1]")).not.toBeNull();

    fail = false;
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=subagent-retry]")?.click();
    });
    await settle();
    expect(document.querySelector("[data-testid=subagent-error]")).toBeNull();
    expect(document.querySelector("[data-testid=subagent-card-agent-1]")).not.toBeNull();
  });

  it("opens the read-only subagent work dialog with steps and closes on Escape", async () => {
    const steppedWorker = {
      ...worker,
      task: "Audit the checkout flow",
      steps: [
        { index: 0, type: "status", status: "working", text: "Inspecting checkout tax rules", tool_calls: [] },
        {
          index: 1,
          type: "assistant",
          status: null,
          text: "Ran the tax check",
          tool_calls: [{ name: "Read", input: "{\"file_path\":\"tax.ts\"}" }],
        },
        { index: 2, type: "tool_result", status: "failed", text: "boom", tool_calls: [] },
      ],
      steps_truncated: false,
    };
    const broker = makeBroker(async (method) => {
      if (method === "orchestrator.list") return { orchestrators: [] };
      if (method === "run.list") return { runs: [{ run_id: "run-1" }] };
      if (method === "run.get")
        return {
          run: {
            run_id: "run-1",
            status: "running",
            harness_id: "codex",
            model_id: "gpt-5",
            permission_mode: "supervised",
            started_at_ms: 1,
            finished_at_ms: null,
            subagents: [steppedWorker],
            subagents_truncated: false,
          },
        };
      return {};
    });
    render(broker);
    await settle();
    const trigger = document.querySelector<HTMLButtonElement>("[data-testid=subagent-work-agent-1]");
    expect(trigger).not.toBeNull();
    act(() => {
      trigger?.click();
    });
    await settle();
    const dialog = document.querySelector("[data-testid=subagent-work-dialog]");
    expect(dialog).not.toBeNull();
    const text = dialog?.textContent ?? "";
    expect(text).toContain("Subagent work");
    expect(text).toContain("Read only. These subagents cannot take messages.");
    expect(text).toContain("Audit the checkout flow");
    expect(text).toContain("Inspecting checkout tax rules");
    expect(text).toContain("Ran the tax check");
    expect(text).toContain("Read {\"file_path\":\"tax.ts\"}");
    expect(text).toContain("Tool result");
    expect(text).toContain("Failed");
    expect(document.querySelector("[data-testid=subagent-work-empty]")).toBeNull();
    let leakedToWindowBubble = false;
    const bubbleListener = () => {
      leakedToWindowBubble = true;
    };
    window.addEventListener("keydown", bubbleListener);
    act(() => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    await settle();
    window.removeEventListener("keydown", bubbleListener);
    expect(leakedToWindowBubble).toBe(false);
    expect(document.querySelector("[data-testid=subagent-work-dialog]")).toBeNull();
    await settle(25);
    expect(document.activeElement).toBe(trigger);
  });

  it("shows no-transcript and truncated notes and reports a refresh failure inline", async () => {
    let state: "plain" | "fail" | "missing" = "plain";
    const broker = makeBroker(async (method) => {
      if (method === "orchestrator.list") return { orchestrators: [] };
      if (method === "run.list") return { runs: [{ run_id: "run-1" }] };
      if (method === "run.get") {
        if (state === "fail") throw new Error("Broker is not connected.");
        const subagents = state === "missing" ? [] : [{ ...worker, steps_truncated: true }];
        return {
          run: {
            run_id: "run-1",
            status: "running",
            harness_id: "codex",
            model_id: "gpt-5",
            permission_mode: "supervised",
            started_at_ms: 1,
            finished_at_ms: null,
            subagents,
            subagents_truncated: false,
          },
        };
      }
      return {};
    });
    render(broker);
    await settle();
    act(() => {
      document.querySelector<HTMLButtonElement>("[data-testid=subagent-work-agent-1]")?.click();
    });
    await settle();
    let dialog = document.querySelector("[data-testid=subagent-work-dialog]");
    expect(dialog?.textContent ?? "").toContain("No transcript yet.");
    expect(dialog?.textContent ?? "").toContain("Earlier steps are not shown.");

    state = "fail";
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=subagent-work-refresh]")?.click();
    });
    await settle();
    expect(document.querySelector("[data-testid=subagent-work-error]")?.textContent ?? "").toContain("Broker is not connected.");
    expect(document.querySelector("[data-testid=subagent-work-dialog]")).not.toBeNull();

    state = "missing";
    await act(async () => {
      document.querySelector<HTMLButtonElement>("[data-testid=subagent-work-refresh]")?.click();
    });
    await settle();
    dialog = document.querySelector("[data-testid=subagent-work-dialog]");
    expect(dialog?.textContent ?? "").toContain("The provider has no record of which subagents this call started.");
  });
});
