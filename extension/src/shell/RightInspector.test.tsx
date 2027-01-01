import { act } from "react";
import { markTabsInUse, resetMarks } from "../lib/agent-tab-marks";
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

/** Waits for an element, since a busy machine needs longer than any fixed pause. */
async function shown<T extends Element = HTMLElement>(selector: string): Promise<T> {
  for (let tries = 0; tries < 200 && !document.querySelector(selector); tries += 1) await settle(10);
  const element = document.querySelector<T>(selector);
  expect(element, selector).not.toBeNull();
  return element!;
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

  it("has six tabs with names, also for the keyboard", async () => {
    const onTabChange = vi.fn();
    await show("Changes", { onTabChange });
    expect(tabs().map((item) => item.getAttribute("aria-label"))).toEqual(["Browser", "Files", "Changes", "Terminal", "Workers", "Side chat"]);
    expect(tabs().map((item) => item.tabIndex)).toEqual([-1, -1, 0, -1, -1, -1]);
    expect(tabs()[2].getAttribute("aria-selected")).toBe("true");
    expect(container.querySelector("#inspector-panel")?.getAttribute("aria-labelledby")).toBe("inspector-tab-changes");
    await act(async () => tabs()[5].click());
    expect(onTabChange).toHaveBeenLastCalledWith("Side chat");
    await act(async () => container.querySelector('[role="tablist"]')!.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })));
    expect(onTabChange).toHaveBeenLastCalledWith("Terminal");
    expect(document.activeElement).toBe(tabs()[3]);
  });

  it("marks the terminal when a command waits", async () => {
    await show("Browser");
    expect(container.querySelector(".inspector-tab-mark")).toBeNull();
    await show("Browser", { waitingCommands: 1 });
    expect(tabs()[3].querySelector(".inspector-tab-mark")).not.toBeNull();
    expect(tabs()[3].getAttribute("aria-label")).toBe("Terminal, a command waits for you");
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
    expect(["browser", "side-chat", "diff", "pull-request", "subagents", "approvals", "logs", "x", null].map(inspectorTabOf)).toEqual(
      ["Browser", "Side chat", "Changes", "Changes", "Workers", "Terminal", null, null, null],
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

describe("RightInspector browser address bar", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({ preferences: { search_engine: "Bing" }, tabs: [], windows: [], scope: new Map(), browserActions: [] });
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    useWorkspaceStore.setState({ preferences: {}, tabs: [], windows: [], scope: new Map(), browserActions: [] });
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  function renderBrowser(broker: BrokerClient) {
    act(() => {
      root.render(
        <RightInspector
          broker={broker}
          tab="Browser"
          onTabChange={() => {}}
          onClose={() => {}}
          project={null}
          thread={null}
          width={420}
          onWidthChange={() => {}}
          onOpenThread={() => {}}
        />,
      );
    });
  }

  function installChrome() {
    const store: Record<string, unknown> = {};
    const storage = {
      get: vi.fn(async (key: string) => ({ [key]: store[key] })),
      set: vi.fn(async (update: Record<string, unknown>) => {
        Object.assign(store, update);
      }),
      remove: vi.fn(async (key: string) => {
        delete store[key];
      }),
    };
    const tabs = {
      query: vi.fn(async () => []),
      create: vi.fn(async (props: { url?: string }) => ({ id: 42, windowId: 7, url: props.url ?? "", title: "New tab" })),
      get: vi.fn(async () => ({ id: 42, windowId: 7, url: "", title: "New tab" })),
    };
    vi.stubGlobal("chrome", {
      storage: {
        local: storage,
        session: { get: vi.fn(async () => ({})), set: vi.fn(async () => {}), remove: vi.fn(async () => {}) },
      },
      tabs,
      windows: { getAll: vi.fn(async () => [{ id: 7, focused: true, type: "normal" }]) },
      runtime: {
        getURL: (path: string) => `chrome-extension://testextension/${path}`,
        sendMessage: vi.fn(async () => ({ ok: true, grants: [] })),
      },
    });
    return { storage, tabs };
  }

  it("opens a search query as an audited open_search tab through the stored search engine", async () => {
    const { tabs } = installChrome();
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeBroker(async (method, params) => {
      calls.push({ method, params });
      return { ok: true, duplicate: false };
    });
    renderBrowser(broker);
    await settle();

    const input = document.querySelector<HTMLInputElement>("[data-testid=browser-open-input]");
    expect(input).not.toBeNull();
    await act(async () => {
      setNativeValue(input!, "tauri v2 release notes");
    });
    await act(async () => {
      document
        .querySelector<HTMLFormElement>("[data-testid=browser-address-form]")
        ?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle(30);

    expect(tabs.create).toHaveBeenCalledWith({ url: "https://www.bing.com/search?q=tauri%20v2%20release%20notes", active: false });
    const record = calls.find((call) => call.method === "browser.tab.record");
    expect(record?.params?.intent).toBe("open_search");
    expect(record?.params?.approval).toBe("user_confirmed");
    expect(document.querySelector<HTMLInputElement>("[data-testid=browser-open-input]")?.value).toBe("");
  });

  it("opens a typed URL as an audited open_url tab without searching", async () => {
    const { tabs } = installChrome();
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeBroker(async (method, params) => {
      calls.push({ method, params });
      return { ok: true, duplicate: false };
    });
    renderBrowser(broker);
    await settle();

    await act(async () => {
      setNativeValue(document.querySelector<HTMLInputElement>("[data-testid=browser-open-input]")!, "example.com/docs");
    });
    await act(async () => {
      document
        .querySelector<HTMLFormElement>("[data-testid=browser-address-form]")
        ?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle(30);

    expect(tabs.create).toHaveBeenCalledWith({ url: "https://example.com/docs", active: false });
    const record = calls.find((call) => call.method === "browser.tab.record");
    expect(record?.params?.intent).toBe("open_url");
    const created = useWorkspaceStore.getState().browserActions.find((item) => item.action === "create");
    expect(created?.requested_by).toBe("user");
    expect(created?.in_scope).toBe(false);
    expect(created?.origin).toBe("https://example.com");
    expect(JSON.stringify(created)).not.toContain("/docs");
  });
});

describe("RightInspector all-tab browser controls", () => {
  let container: HTMLDivElement;
  let root: Root;

  function fullChromeTab(overrides: Record<string, unknown> = {}): chrome.tabs.Tab {
    return {
      id: 10,
      windowId: 2,
      title: "Tab ten",
      url: "https://example.com/ten?token=secret",
      active: false,
      index: 0,
      pinned: false,
      highlighted: false,
      incognito: false,
      selected: false,
      discarded: false,
      autoDiscardable: true,
      groupId: -1,
      status: "complete",
      ...overrides,
    } as chrome.tabs.Tab;
  }

  function installChrome() {
    const values: Record<string, unknown> = {};
    const local = {
      get: vi.fn(async (key: string) => ({ [key]: values[key] })),
      set: vi.fn(async (update: Record<string, unknown>) => {
        Object.assign(values, update);
      }),
      remove: vi.fn(async (key: string) => {
        delete values[key];
      }),
    };
    const tabs = Array.from({ length: 12 }, (_, index) =>
      fullChromeTab({
        id: 10 + index,
        windowId: index < 8 ? 2 : 3,
        index: index < 8 ? index : index - 8,
        title: `Tab ${10 + index}`,
        url: `https://example.com/tab-${10 + index}?token=secret`,
      }),
    );
    tabs[0] = fullChromeTab({ id: 10, windowId: 2, index: 0, title: "Workspace", url: "chrome-extension://testextension/workspace.html" });
    const live = new Map(tabs.map((tab) => [tab.id!, tab]));
    const tabsApi = {
      query: vi.fn(async () => tabs),
      get: vi.fn(async (id: number) => live.get(id)),
      getCurrent: vi.fn(async () => live.get(10)),
      update: vi.fn(async (id: number, props: Record<string, unknown>) => ({ ...live.get(id), ...props })),
      remove: vi.fn(async (ids: number[]) => {
        for (const id of ids) live.delete(id);
        for (let index = tabs.length - 1; index >= 0; index -= 1) {
          if (!live.has(tabs[index].id!)) tabs.splice(index, 1);
        }
        return undefined;
      }),
      create: vi.fn(async (props: { url?: string }) => fullChromeTab({ id: 99, url: props.url ?? "" })),
      move: vi.fn(async () => undefined),
      reload: vi.fn(async () => undefined),
      discard: vi.fn(async () => undefined),
      duplicate: vi.fn(async (id: number) => fullChromeTab({ id: id + 100 })),
      group: vi.fn(async () => 5),
    };
    const windowsApi = {
      getAll: vi.fn(async () => [
        { id: 2, focused: true, type: "normal" },
        { id: 3, focused: false, type: "normal" },
      ]),
      update: vi.fn(async () => undefined),
    };
    vi.stubGlobal("chrome", {
      storage: { local },
      tabs: tabsApi,
      windows: windowsApi,
      runtime: {
        getURL: (path: string) => `chrome-extension://testextension/${path}`,
        sendMessage: vi.fn(async () => ({ ok: true, grants: [] })),
      },
      permissions: { contains: vi.fn(async () => true), request: vi.fn(async () => true), getAll: vi.fn(async () => ({ permissions: ["debugger"], origins: [] })) },
      debugger: { getTargets: vi.fn(async () => []), attach: vi.fn(), detach: vi.fn(), sendCommand: vi.fn(), onEvent: { addListener: vi.fn() }, onDetach: { addListener: vi.fn() } },
    });
    return { values, tabsApi, windowsApi, tabs };
  }

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({ tabs: [], windows: [], scope: new Map(), preferences: {}, browserActions: [] });
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    resetMarks();
  });

  function render(broker: BrokerClient) {
    act(() => {
      root.render(
        <RightInspector
          broker={broker}
          tab="Browser"
          onTabChange={() => {}}
          onClose={() => {}}
          project={null}
          thread={null}
          width={420}
          onWidthChange={() => {}}
          onOpenThread={() => {}}
        />,
      );
    });
  }

  it("lists every tab across windows without the old eight-row cap and protects the workspace tab", async () => {
    const { values } = installChrome();
    const broker = makeBroker(async (method, params) => ({ ok: true, duplicate: false, method, params }));
    render(broker);
    await settle(40);

    expect(container.querySelectorAll("[data-testid^=inspector-tab-]").length).toBe(12);
    expect(container.querySelector("[data-testid=browser-tab-summary]")?.textContent).toContain("12 tabs across 2 windows");
    const workspaceRow = container.querySelector("[data-testid=inspector-tab-10]");
    expect(workspaceRow?.getAttribute("data-workspace-tab")).toBe("true");
    const closeButton = workspaceRow?.querySelector<HTMLButtonElement>("[data-testid=inspector-close-10]");
    expect(closeButton?.disabled).toBe(true);
    expect(values).toBeTruthy();
  });

  it("uses plain words on the Browser tab and tells the truth about who can read a tab", async () => {
    installChrome();
    const broker = makeBroker(async (method, params) => ({ ok: true, duplicate: false, method, params }));
    render(broker);
    await settle(40);

    const buttons = (id: string) => container.querySelector(`[data-testid=${id}]`)?.textContent ?? "";
    expect(buttons("inspector-group-tabs")).toBe("Group shared tabs");
    expect(buttons("inspector-scope-11")).toMatch(/^(Share|Stop sharing)$/);
    expect(buttons("inspector-capture-11")).toBe("Take picture");

    const notice = container.querySelector(".data-flow")?.textContent ?? "";
    expect(notice).toContain("@tab");
    expect(notice).toContain("Agents can use my tabs");
    expect(notice).toContain("blocked");
    expect(notice).not.toMatch(/bounded snapshot|loopback|harness|provenance/i);
    expect(notice.length).toBeLessThan(420);
    const text = container.textContent ?? "";
    expect(text).not.toMatch(/\bIn scope\b|\bGroup scope\b|\bCapture\b/);
  });

  it("marks a tab that an agent is using and takes the mark away by itself", async () => {
    installChrome();
    const broker = makeBroker(async (method, params) => ({ ok: true, duplicate: false, method, params }));
    render(broker);
    await settle(40);
    expect(container.querySelector("[data-testid=tab-in-use-11]")).toBeNull();

    vi.useFakeTimers();
    await act(async () => {
      markTabsInUse([11]);
    });
    const badge = container.querySelector("[data-testid=tab-in-use-11]");
    expect(badge?.textContent).toBe("Agent is using this tab");
    expect(container.querySelector("[data-testid=tab-in-use-12]")).toBeNull();
    await act(async () => {
      vi.advanceTimersByTime(8100);
    });
    expect(container.querySelector("[data-testid=tab-in-use-11]")).toBeNull();
    vi.useRealTimers();
  });

  it("keeps the tab summary mounted while a refresh is in flight", async () => {
    const { tabsApi, tabs } = installChrome();
    const broker = makeBroker(async (method, params) => ({ ok: true, duplicate: false, method, params }));
    render(broker);
    await settle(40);
    expect(container.querySelector("[data-testid=browser-tab-summary]")).not.toBeNull();

    let releaseQuery: ((value: chrome.tabs.Tab[]) => void) | undefined;
    tabsApi.query.mockImplementation(
      () =>
        new Promise<chrome.tabs.Tab[]>((resolve) => {
          releaseQuery = resolve;
        }),
    );
    const refreshButton = Array.from(container.querySelectorAll("button")).find((button) =>
      button.textContent?.includes("Refresh"),
    );
    expect(refreshButton).toBeTruthy();
    await act(async () => {
      refreshButton?.click();
    });
    await settle(20);
    expect(container.querySelector("[data-testid=browser-tab-summary]")).not.toBeNull();
    expect(container.querySelectorAll("[data-testid^=inspector-tab-]").length).toBe(12);
    await act(async () => {
      releaseQuery?.(tabs);
    });
    await settle(20);
  });

  it("focuses and reads metadata for a tab outside the agent scope without sending page text", async () => {
    const { tabsApi, windowsApi } = installChrome();
    const broker = makeBroker(async (method, params) => ({ ok: true, duplicate: false, method, params }));
    render(broker);
    await settle(40);

    await act(async () => {
      (container.querySelector("[data-testid=inspector-focus-11]") as HTMLButtonElement).click();
    });
    await settle(30);
    expect(windowsApi.update).toHaveBeenCalledWith(2, { focused: true });
    expect(tabsApi.update).toHaveBeenCalledWith(11, { active: true });

    await act(async () => {
      (container.querySelector("[data-testid=inspector-read-11]") as HTMLButtonElement).click();
    });
    await settle(30);
    expect(container.querySelector("[data-testid=inspector-read-result]")?.textContent).toContain("https://example.com/tab-11?token=secret");
    expect((broker.request as ReturnType<typeof vi.fn>).mock.calls.some(([method]) => method === "browser.tab.read")).toBe(false);
  });

  it("records explicit user attribution for direct tab actions without full URLs", async () => {
    installChrome();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const broker = makeBroker(async (method, params) => ({ ok: true, duplicate: false, method, params }));
    render(broker);
    await settle(40);

    await act(async () => {
      (container.querySelector("[data-testid=inspector-focus-11]") as HTMLButtonElement).click();
    });
    await settle(30);
    await act(async () => {
      (container.querySelector("[data-testid=inspector-read-11]") as HTMLButtonElement).click();
    });
    await settle(30);
    await act(async () => {
      (container.querySelector("[data-testid=inspector-close-11]") as HTMLButtonElement).click();
    });
    await settle(40);
    await act(async () => {
      (container.querySelector("[data-testid=inspector-create-tab]") as HTMLButtonElement).click();
    });
    await settle(40);
    await act(async () => {
      (container.querySelector("[data-testid=inspector-scope-12]") as HTMLButtonElement).click();
    });
    await settle(40);
    await act(async () => {
      (container.querySelector("[data-testid=inspector-group-tabs]") as HTMLButtonElement).click();
    });
    await settle(40);

    const actions = useWorkspaceStore.getState().browserActions;
    const actionsFor = (action: string) => actions.filter((item) => item.action === action);
    expect(actionsFor("focus").some((item) => item.tab_id === 11 && item.requested_by === "user")).toBe(true);
    expect(actionsFor("read").some((item) => item.tab_id === 11 && item.requested_by === "user")).toBe(true);
    expect(actionsFor("close").some((item) => item.tab_id === 11 && item.requested_by === "user")).toBe(true);
    expect(actionsFor("create").some((item) => item.requested_by === "user" && item.tab_id === 99)).toBe(true);
    expect(actionsFor("group").some((item) => item.requested_by === "user" && item.in_scope === true)).toBe(true);
    expect(JSON.stringify(actions)).not.toContain("?token=secret");
    expect(actions.every((item) => item.requested_by === "user")).toBe(true);
  });

  it("records explicit user attribution for rename and navigate from the tab menu", async () => {
    installChrome();
    const broker = makeBroker(async (method, params) => ({ ok: true, duplicate: false, method, params }));
    render(broker);
    await settle(40);

    const menu = await shown("[data-testid=inspector-menu-11]");
    await act(async () => menu.click());
    const rename = await shown("[data-testid=inspector-rename-11]");
    await act(async () => rename.click());
    const renameInput = await shown<HTMLInputElement>("[data-testid=inspector-rename-input-11]");
    await act(async () => setNativeValue(renameInput, "Runbook"));
    await act(async () => {
      container.querySelector<HTMLFormElement>("[data-testid=inspector-rename-form-11]")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settle(40);

    const menuAgain = await shown("[data-testid=inspector-menu-11]:not(:disabled)");
    await act(async () => menuAgain.click());
    const navigate = await shown("[data-testid=inspector-navigate-11]");
    await act(async () => navigate.click());
    const navigateInput = await shown<HTMLInputElement>("[data-testid=inspector-navigate-input-11]");
    await act(async () => setNativeValue(navigateInput, "https://docs.example.com/runbook"));
    await act(async () => {
      container.querySelector<HTMLFormElement>("[data-testid=inspector-navigate-form-11]")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await shown("[data-testid=inspector-menu-11]:not(:disabled)");

    const actions = useWorkspaceStore.getState().browserActions;
    expect(actions.some((item) => item.action === "rename" && item.requested_by === "user" && item.tab_id === 11 && item.alias === "Runbook")).toBe(true);
    expect(actions.some((item) => item.action === "navigate" && item.requested_by === "user" && item.tab_id === 11 && item.origin === "https://docs.example.com")).toBe(true);
    expect(JSON.stringify(actions)).not.toContain("/runbook");
  });

  it("closes every other tab through audited batches while the workspace tab stays open", async () => {
    const { tabsApi } = installChrome();
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const broker = makeBroker(async (method, params) => ({ ok: true, duplicate: false, method, params }));
    render(broker);
    await settle(40);

    await act(async () => {
      (container.querySelector("[data-testid=inspector-close-other-tabs]") as HTMLButtonElement).click();
    });
    await settle(60);

    expect(tabsApi.remove).toHaveBeenCalled();
    const removed = tabsApi.remove.mock.calls.flatMap(([ids]) => ids as number[]);
    expect(removed).not.toContain(10);
    expect(removed).toHaveLength(11);
    const records = (broker.request as ReturnType<typeof vi.fn>).mock.calls.filter(([method]) => method === "browser.tab.record");
    expect(records.length).toBeGreaterThan(0);
    expect(records.every(([, payload]) => payload.intent === "close_tabs_matching")).toBe(true);
    expect(workspaceStillPresent(container)).toBe(true);
  });
});

function workspaceStillPresent(container: HTMLElement): boolean {
  return container.querySelector("[data-testid=inspector-tab-10]") !== null;
}
