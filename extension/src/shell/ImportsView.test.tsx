import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { toast } from "sonner";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { ImportsView } from "./Views";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));

const session = (number: number) => ({
  source: "codex",
  harness_id: "codex",
  session_id: `session-${number}`,
  group_id: `session-${number}`,
  title: `Question ${number}`,
  project: "sample",
  messages: number === 1 ? 2 : null,
  skipped: 0,
  complete: true,
});

/// Answers with the shapes of the Rust broker, which imports_tests.rs and contract_e2e.rs pin.
function makeBroker(answers: Record<string, (params: any) => unknown> = {}) {
  const defaults: Record<string, (params: any) => unknown> = {
    "imports.discover": () => ({
      auto_import: true,
      harnesses: [
        { id: "codex", name: "Codex", installed: true, enabled: true, suppressed: false, sessions_supported: true, session_files: 2, mcp_servers: [{ name: "docs" }], skills: [] },
        { id: "cursor", name: "Cursor", installed: false, enabled: true, suppressed: false, sessions_supported: true, session_files: 0, mcp_servers: [], skills: [] },
      ],
    }),
    "imports.status": () => ({
      auto_import: true,
      sessions_count: 2,
      last_error: null,
      last_run: { sessions: { session_files_truncated: false, session_scan_truncated: false } },
    }),
    "imports.sessions": () => ({ sessions: [session(1), session(2)], total: 2, next_offset: 2, has_more: false }),
  };
  const request = vi.fn(async (method: string, params?: unknown) => (answers[method] ?? defaults[method] ?? (() => ({})))(params));
  return { status: "connected", request, onEvent: () => () => undefined, onStatus: () => () => undefined } as unknown as BrokerClient;
}

describe("ImportsView", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    vi.clearAllMocks();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  });

  const show = async (broker: BrokerClient) => {
    await act(async () => root.render(<ImportsView broker={broker} />));
    await vi.waitFor(() => expect(container.textContent).toContain("Codex"));
  };
  const click = async (label: string) => {
    const button = [...container.querySelectorAll("button")].find((item) => item.textContent?.includes(label));
    expect(button, label).toBeTruthy();
    await act(async () => button!.click());
  };

  it("lists sessions and shows a message count only when it is known", async () => {
    await show(makeBroker());
    expect(container.textContent).toContain("2 sessions");
    expect(container.textContent).toContain("1 MCP server");
    expect(container.textContent).not.toContain("Cursor");
    const [first, second] = [...container.querySelectorAll("[data-testid^=imported-session-]")];
    expect(first.textContent).toContain("2 messages");
    expect(second.textContent).not.toContain("messages");
  });

  it("opens the messages of a session and closes them again", async () => {
    const broker = makeBroker({
      "agent_sessions.open": () => ({
        session: session(1),
        messages: [
          { role: "user", kind: "chat", content: "Where is the login page?" },
          { role: "assistant", kind: "chat", content: "In the app folder." },
        ],
        has_earlier: true,
      }),
    });
    await show(broker);
    await click("Question 1");
    await vi.waitFor(() => expect(container.textContent).toContain("In the app folder."));
    expect(broker.request).toHaveBeenCalledWith("agent_sessions.open", { source: "codex", session_id: "session-1" });
    expect(container.textContent).toContain("Only the newest messages are shown.");
    await click("Question 1");
    expect(container.textContent).not.toContain("In the app folder.");
  });

  it("says why a session cannot be opened", async () => {
    const broker = makeBroker({
      "agent_sessions.open": () => {
        throw new Error("this session is no longer on the computer");
      },
    });
    await show(broker);
    await click("Question 1");
    await vi.waitFor(() => expect(container.querySelector("[role=alert]")?.textContent).toContain("no longer on the computer"));
  });

  it("reports how many sessions an import found", async () => {
    let result: Record<string, unknown> = { newly_imported: 3, changed: 0, error: null };
    await show(makeBroker({ "imports.run": () => result }));
    await click("Import now");
    await vi.waitFor(() => expect(toast.success).toHaveBeenLastCalledWith("Found 3 new sessions"));
    result = { newly_imported: 0, changed: 1, error: null };
    await click("Import now");
    await vi.waitFor(() => expect(toast.success).toHaveBeenLastCalledWith("Your sessions are up to date"));
    result = { newly_imported: 0, changed: 0, error: "OpenCode history could not be read: locked" };
    await click("Import now");
    await vi.waitFor(() => expect(toast.error).toHaveBeenLastCalledWith("OpenCode history could not be read: locked"));
  });

  it("removes the list after a clear question", async () => {
    const ask = vi.fn(() => true);
    vi.stubGlobal("confirm", ask);
    await show(makeBroker({ "imports.purge": () => ({ deleted: 2, harnesses: ["codex"], remaining: 0 }) }));
    await click("Remove imported sessions");
    expect(ask).toHaveBeenCalledWith("Remove all sessions from this list? The files of your agents stay as they are.");
    await vi.waitFor(() => expect(toast.success).toHaveBeenCalledWith("Removed 2 sessions"));
  });

  it("loads the next page without losing sessions", async () => {
    const all = Array.from({ length: 14 }, (_, index) => session(index + 1));
    const broker = makeBroker({
      "imports.sessions": ({ offset = 0 }) => ({ sessions: all.slice(offset, offset + 10), next_offset: Math.min(offset + 10, 14), has_more: offset === 0 }),
    });
    await show(broker);
    await click("Show more");
    await vi.waitFor(() => expect(container.querySelectorAll("[data-testid^=imported-session-]").length).toBe(14));
  });

  it("shows a spinner while a session opens, then its messages", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeBroker({
      "agent_sessions.open": async () => {
        await gate;
        return {
          session: session(1),
          messages: [{ role: "user", kind: "chat", content: "Where is the login page?" }],
          has_earlier: false,
        };
      },
    });
    await show(broker);
    await click("Question 1");
    const loading = container.querySelector(".import-session-loading");
    expect(loading?.textContent).toContain("Loading messages");
    expect(loading?.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await vi.waitFor(() => expect(container.textContent).toContain("Where is the login page?"));
    expect(container.querySelector(".import-session-loading")).toBeNull();
  });

  it("shows a spinner while the automatic import setting saves", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeBroker({
      "imports.auto.set": async () => {
        await gate;
        return {};
      },
    });
    await show(broker);
    const checkbox = container.querySelector("input[type=checkbox]") as HTMLInputElement;
    await act(async () => {
      checkbox.click();
    });
    expect(checkbox.disabled).toBe(true);
    expect(container.querySelector(".toggle-row .spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await vi.waitFor(() => expect((container.querySelector("input[type=checkbox]") as HTMLInputElement).disabled).toBe(false));
    expect(container.querySelector(".toggle-row .spinner")).toBeNull();
  });

  it("shows a spinner on a harness button while the harness setting saves", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeBroker({
      "imports.harness.set": async () => {
        await gate;
        return {};
      },
    });
    await show(broker);
    const disable = [...container.querySelectorAll("button")].find((button) => button.textContent?.includes("Disable")) as HTMLButtonElement;
    expect(disable).toBeTruthy();
    await act(async () => {
      disable.click();
    });
    expect(disable.disabled).toBe(true);
    expect(disable.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await vi.waitFor(() => expect(disable.disabled).toBe(false));
  });

  it("shows a spinner on Remove imported sessions while the purge runs", async () => {
    vi.stubGlobal("confirm", () => true);
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeBroker({
      "imports.purge": async () => {
        await gate;
        return { deleted: 2, harnesses: ["codex"], remaining: 0 };
      },
    });
    await show(broker);
    const purge = [...container.querySelectorAll("button")].find((button) => button.textContent?.includes("Remove imported sessions")) as HTMLButtonElement;
    await act(async () => {
      purge.click();
    });
    expect(purge.disabled).toBe(true);
    expect(purge.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await vi.waitFor(() => expect(toast.success).toHaveBeenCalledWith("Removed 2 sessions"));
  });

  it("shows a spinner on Show more while the next page loads", async () => {
    const all = Array.from({ length: 14 }, (_, index) => session(index + 1));
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeBroker({
      "imports.sessions": async ({ offset = 0 }) => {
        if (offset > 0) await gate;
        return { sessions: all.slice(offset, offset + 10), next_offset: Math.min(offset + 10, 14), has_more: offset === 0 };
      },
    });
    await show(broker);
    const more = [...container.querySelectorAll("button")].find((button) => button.textContent?.includes("Show more")) as HTMLButtonElement;
    await act(async () => {
      more.click();
    });
    expect(more.disabled).toBe(true);
    expect(more.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await vi.waitFor(() => expect(container.querySelectorAll("[data-testid^=imported-session-]").length).toBe(14));
  });

  it("explains a list that is not complete", async () => {
    const broker = makeBroker({
      "imports.status": () => ({ auto_import: true, last_error: "OpenCode history could not be read: locked", last_run: { sessions: { session_files_truncated: true } } }),
    });
    await show(broker);
    expect(container.textContent).toContain("Only the newest sessions of each agent are listed.");
    expect(container.textContent).toContain("OpenCode history could not be read: locked");
  });
});
