import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { toast } from "sonner";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { HistoryView } from "./HistoryView";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));

const session = (number: number, more: Record<string, unknown> = {}) => ({
  source: "codex", harness_id: "codex", session_id: `session-${number}`, group_id: `session-${number}`,
  title: `Question ${number}`, project: "sample", messages: number === 1 ? 2 : null, can_continue: true,
  updated_at_ms: Date.now() - number * 86_400_000, ...more,
});
const agent = (id: string, name: string, more: Record<string, unknown> = {}) => ({
  id, name, installed: true, enabled: true, suppressed: false, session_files: 1, mcp_servers: [], skills: [], ...more,
});

type Answers = Record<string, (params: Record<string, unknown>) => unknown>;

/// Answers with the shapes of the Rust broker, which imports_tests.rs and agent_runs_e2e.rs pin.
function makeBroker(answers: Answers = {}, status = "connected") {
  const defaults: Answers = {
    "imports.discover": () => ({ harnesses: [agent("codex", "Codex"), agent("claude-code", "Claude Code"), agent("cursor", "Cursor", { installed: false })] }),
    "imports.status": () => ({ auto_import: true, last_error: null }),
    "imports.sessions": () => ({ sessions: [session(1), session(2, { source: "antigravity", can_continue: false })], total: 2, next_offset: 2, has_more: false }),
    "agent_sessions.open": () => ({ messages: [{ role: "user", content: "Hello there" }, { role: "assistant", content: "Hi" }], has_earlier: false }),
    "history.continue": () => ({ thread_id: "thread-9", thread: {} }),
  };
  const request = vi.fn(async (method: string, params: Record<string, unknown> = {}) => (answers[method] ?? defaults[method] ?? (() => ({})))(params));
  return { status, request, onEvent: () => () => undefined, onStatus: () => () => undefined } as unknown as BrokerClient & { request: typeof request };
}

describe("History", () => {
  let container: HTMLDivElement;
  let root: Root;
  const onOpenThread = vi.fn();

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    vi.clearAllMocks();
    container = document.body.appendChild(document.createElement("div"));
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
  });

  const show = (broker: BrokerClient) => act(async () => root.render(<HistoryView broker={broker} onOpenThread={onOpenThread} />));
  const until = (check: () => void) => vi.waitFor(async () => {
    await act(async () => undefined);
    check();
  });
  const button = (name: string) => {
    const found = [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === name || item.getAttribute("aria-label") === name);
    if (!found) throw new Error(`no button ${name}`);
    return found;
  };
  const press = (name: string) => act(async () => button(name).click());
  const open = (title: string) => act(async () => [...container.querySelectorAll<HTMLButtonElement>("button[aria-expanded]")].find((item) => item.textContent?.includes(title))!.click());
  const asked = (broker: BrokerClient, method: string) => (broker.request as ReturnType<typeof vi.fn>).mock.calls.filter(([name]) => name === method).map(([, params]) => params);

  it("lists earlier conversations with agent, project and age", async () => {
    await show(makeBroker());
    const rows = [...container.querySelectorAll("[data-testid^=history-item-]")];
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain("Question 1");
    expect(rows[0].textContent).toContain("Codex");
    expect(rows[0].textContent).toContain("sample");
    expect(rows[0].textContent).toContain("yesterday");
  });

  it("searches in the local program after a pause in typing, and by agent", async () => {
    const broker = makeBroker();
    await show(broker);
    const search = container.querySelector<HTMLInputElement>("[data-testid=history-search]")!;
    for (const text of ["t", "tri", "trip"]) {
      await act(async () => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(search, text);
        search.dispatchEvent(new Event("input", { bubbles: true }));
      });
    }
    await until(() => expect(asked(broker, "imports.sessions").at(-1)).toMatchObject({ query: "trip", offset: 0 }));
    expect(asked(broker, "imports.sessions")).toHaveLength(2);
    const agents = container.querySelector<HTMLSelectElement>("[data-testid=history-agent]")!;
    expect([...agents.options].map((option) => option.textContent)).toEqual(["All agents", "Codex", "Claude Code"]);
    await act(async () => {
      agents.value = "claude-code";
      agents.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await until(() => expect(asked(broker, "imports.sessions").at(-1)).toMatchObject({ query: "trip", source: "claude-code" }));
  });

  it("shows the newest answer when an older search ends later", async () => {
    const waiting: Array<() => void> = [];
    let slow = false;
    const broker = makeBroker({
      "imports.sessions": (params) => slow && !params.source
        ? new Promise((resolve) => waiting.push(() => resolve({ sessions: [session(7)], has_more: false })))
        : { sessions: [session(params.source ? 8 : 1)], has_more: false },
    });
    await show(broker);
    slow = true;
    const agents = container.querySelector<HTMLSelectElement>("[data-testid=history-agent]")!;
    const pick = (value: string) => act(async () => { agents.value = value; agents.dispatchEvent(new Event("change", { bubbles: true })); });
    await pick("codex");
    await pick("");
    await pick("claude-code");
    await until(() => expect(container.textContent).toContain("Question 8"));
    await act(async () => waiting.forEach((finish) => finish()));
    expect(container.textContent).toContain("Question 8");
    expect(container.textContent).not.toContain("Question 7");
  });

  it("opens a conversation and goes on with it in a thread", async () => {
    const broker = makeBroker();
    await show(broker);
    await open("Question 1");
    await until(() => expect(container.textContent).toContain("Hello there"));
    await press("Continue");
    expect(asked(broker, "history.continue")).toEqual([{ source: "codex", session_id: "session-1" }]);
    expect(onOpenThread).toHaveBeenCalledExactlyOnceWith("thread-9");
  });

  it("offers no Continue for an agent that cannot go on", async () => {
    await show(makeBroker());
    await open("Question 2");
    await until(() => expect(container.textContent).toContain("Hello there"));
    expect(() => button("Continue")).toThrow();
  });

  it("shows why a conversation cannot go on", async () => {
    await show(makeBroker({ "history.continue": () => { throw new Error("The folder of this conversation is no longer on this computer."); } }));
    await open("Question 1");
    await until(() => button("Continue"));
    await press("Continue");
    expect(container.querySelector("[role=alert]")?.textContent).toContain("no longer on this computer");
    expect(onOpenThread).not.toHaveBeenCalled();
  });

  it("removes one conversation only after a second click", async () => {
    const broker = makeBroker();
    await show(broker);
    await open("Question 1");
    await until(() => button("Remove"));
    await press("Remove");
    expect(asked(broker, "agent_sessions.delete")).toEqual([]);
    expect(container.textContent).toContain("Codex keeps its own copy.");
    await press("Remove from History");
    expect(asked(broker, "agent_sessions.delete")).toEqual([{ kind: "session", source: "codex", session_id: "session-1", approved: true }]);
    expect(container.textContent).not.toContain("Question 1");
  });

  it("does not add the next page of an old search to a new search", async () => {
    // Model path: page one of a search offers Show more, the person changes the search, and presses Show more before the new list arrives.
    const waiting: Array<() => void> = [];
    let hold = false;
    const broker = makeBroker({
      "imports.sessions": (params) => {
        if (params.source === "claude-code") {
          return hold
            ? new Promise((resolve) => waiting.push(() => resolve({ sessions: [session(20, { source: "claude-code" })], next_offset: 1, has_more: false })))
            : { sessions: [session(20, { source: "claude-code" })], has_more: false };
        }
        return params.offset ? { sessions: [session(3)], has_more: false } : { sessions: [session(1), session(2)], next_offset: 2, has_more: true };
      },
    });
    await show(broker);
    hold = true;
    const agents = container.querySelector<HTMLSelectElement>("[data-testid=history-agent]")!;
    await act(async () => { agents.value = "claude-code"; agents.dispatchEvent(new Event("change", { bubbles: true })); });
    expect(container.textContent).toContain("Question 1");
    // The old list is still on screen and still offers Show more.
    const more = [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === "Show more");
    if (more) await act(async () => more.click());
    await act(async () => waiting.forEach((finish) => finish()));
    await until(() => expect(container.textContent).toContain("Question 20"));
    const titles = [...container.querySelectorAll(".history-title")].map((item) => item.textContent);
    expect(titles).toEqual(["Question 20"]);
    for (const params of asked(broker, "imports.sessions")) {
      if (params.source === "claude-code") expect(params.offset).toBe(0);
    }
  });

  it("loads the next page without repeating a conversation", async () => {
    const broker = makeBroker({
      "imports.sessions": (params) => (params.offset ? { sessions: [session(2), session(3)], has_more: false } : { sessions: [session(1), session(2)], next_offset: 2, has_more: true }),
    });
    await show(broker);
    await press("Show more");
    await until(() => expect(container.querySelectorAll("[data-testid^=history-item-]")).toHaveLength(3));
    expect(() => button("Show more")).toThrow();
  });

  it("looks for new conversations and says what it found", async () => {
    const broker = makeBroker({ "imports.run": () => ({ newly_imported: 3 }) });
    await show(broker);
    await press("Look for new conversations");
    expect(asked(broker, "imports.run")).toEqual([{ reimport: true }]);
    expect(toast.success).toHaveBeenCalledWith("Found 3 new conversations");
  });

  it("turns the automatic list and single agents on and off", async () => {
    const broker = makeBroker();
    await show(broker);
    const box = (name: string) => [...container.querySelectorAll("label")].find((label) => label.textContent?.trim() === name)!.querySelector("input")!;
    await act(async () => box("Add new conversations by itself").click());
    expect(asked(broker, "imports.auto.set")).toEqual([{ enabled: false }]);
    await act(async () => box("Claude Code").click());
    expect(asked(broker, "imports.harness.set")).toEqual([{ harness_id: "claude-code", enabled: false }]);
  });

  it("explains an empty list, no connection and an error in plain words", async () => {
    await show(makeBroker({ "imports.sessions": () => ({ sessions: [], has_more: false }) }));
    expect(container.textContent).toContain("No earlier conversations");
    await act(async () => root.render(<HistoryView key="off" broker={makeBroker({}, "disconnected")} onOpenThread={onOpenThread} />));
    expect(container.textContent).toContain("OpenBrowser is not connected");
    await act(async () => root.render(<HistoryView key="bad" broker={makeBroker({ "imports.sessions": () => { throw new Error("disk is full"); } })} onOpenThread={onOpenThread} />));
    expect(container.querySelector("[role=alert]")?.textContent).toContain("disk is full");
    button("Try again");
  });
});
