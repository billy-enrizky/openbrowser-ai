import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import type { Thread, ThreadMessage } from "../lib/workspace-types";
import { RightInspector } from "./RightInspector";
import { ThreadsView } from "./Views";

const PAGE = 3;

function threadOf(id: string): Thread {
  return {
    thread_id: id, title: "Long talk", project: "", branch: "", worktree: "", harness_id: "", model_id: "", effort_id: "",
    permission_mode: "supervised", status: "active", pinned: false, archived: false, snoozed_until_ms: null, pr_url: "",
    created_at_ms: 1, updated_at_ms: 2,
  };
}

function messagesOf(id: string, count: number, kind = "chat"): ThreadMessage[] {
  return Array.from({ length: count }, (_, index) => ({
    message_id: `${id}-${index}`, thread_id: id, role: "user", kind, content: `${kind} number ${index}`, metadata: {}, ts: index,
  }));
}

describe("long conversations", () => {
  let container: HTMLDivElement;
  let root: Root;
  let emit: (event: { event: string; payload: unknown }) => void;
  let history: Record<string, ThreadMessage[]>;

  const broker = () => ({
    status: "connected",
    request: vi.fn(async (method: string, params: Record<string, any> = {}) => {
      if (method !== "thread.get") return {};
      const all = history[params.thread_id];
      const end = params.before_index ?? all.length;
      const start = params.side ? 0 : Math.max(0, end - PAGE);
      return { messages: all.slice(start, end), has_more: start > 0, next_before_index: start > 0 ? start : null };
    }),
    onStatus: () => () => undefined,
    onEvent: (listener: typeof emit) => {
      emit = listener;
      return () => undefined;
    },
  }) as unknown as BrokerClient;

  const shown = () => Array.from(container.querySelectorAll(".chat-user, .message")).map((item) => item.textContent?.match(/number (\d+)/)?.[1]);
  const button = () => Array.from(container.querySelectorAll("button")).find((item) => item.textContent === "Show earlier messages");
  const click = () => act(async () => button()?.click());
  const open = (client: BrokerClient, id: string) => act(async () => {
    root.render(<ThreadsView broker={client} thread={threadOf(id)} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
  });

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    history = { long: messagesOf("long", 7), short: messagesOf("short", 2) };
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
  });

  it("shows the newest messages first and earlier ones on request", async () => {
    const client = broker();
    await open(client, "long");
    expect(shown()).toEqual(["4", "5", "6"]);
    await click();
    expect(shown()).toEqual(["1", "2", "3", "4", "5", "6"]);
    await click();
    expect(shown()).toEqual(["0", "1", "2", "3", "4", "5", "6"]);
    expect(button()).toBeUndefined();
    await open(client, "short");
    expect(shown()).toEqual(["0", "1"]);
    expect(button()).toBeUndefined();
  });

  it("keeps earlier messages on the page when a new one arrives", async () => {
    await open(broker(), "long");
    await click();
    history.long = messagesOf("long", 8);
    await act(async () => emit({ event: "thread.message", payload: { thread_id: "long" } }));
    expect(shown()).toEqual(["1", "2", "3", "4", "5", "6", "7"]);
    await click();
    expect(shown()).toEqual(["0", "1", "2", "3", "4", "5", "6", "7"]);
  });

  it("shows the newest side chat messages", async () => {
    history.side = messagesOf("side", 25, "side");
    await act(async () => {
      root.render(
        <RightInspector
          broker={broker()} thread={threadOf("side")} project={null} tab="Side chat" width={420}
          onTabChange={vi.fn()} onClose={vi.fn()} onWidthChange={vi.fn()} onOpenThread={vi.fn()}
        />,
      );
    });
    expect(shown()).toHaveLength(20);
    expect(shown().at(-1)).toBe("24");
    await click();
    expect(shown()).toHaveLength(25);
    expect(button()).toBeUndefined();
  });
});
