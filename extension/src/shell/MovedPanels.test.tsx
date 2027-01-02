import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, BrokerEvent } from "../lib/protocol";
import { useWorkspaceStore } from "../state/store";
import { ActivityLog } from "./ActivityLog";
import { OpenSessions } from "./OpenSessions";
import { PendingApprovals, belongsToChat, whyItAsks } from "./PendingApprovals";
import { SkillsRow } from "./SkillsRow";

let container: HTMLDivElement;
let root: Root;
let send: (event: string) => void = () => undefined;

beforeEach(() => {
  (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  Element.prototype.scrollIntoView = vi.fn();
  useWorkspaceStore.setState({ log: [] });
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.restoreAllMocks();
});

type Answer = (method: string, params?: Record<string, unknown>) => unknown;

function broker(answer: Answer, status = "connected") {
  return {
    status,
    ownClientId: "me",
    request: vi.fn(async (method: string, params?: Record<string, unknown>) => answer(method, params)),
    onEvent: (listener: (event: BrokerEvent) => void) => {
      send = (event) => listener({ event, payload: {} } as unknown as BrokerEvent);
      return () => undefined;
    },
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

const show = (node: ReactNode) => act(async () => root.render(node));
const query = <T extends Element = HTMLElement>(id: string) => container.querySelector<T>(`[data-testid=${id}]`);
const click = (id: string) => act(async () => query<HTMLButtonElement>(id)!.click());
const press = (name: string) => act(async () => [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === name)!.click());
const callsOf = (client: { request: ReturnType<typeof vi.fn> }, method: string) => client.request.mock.calls.filter(([name]) => name === method).map(([, params]) => params);

describe("commands that wait for the person", () => {
  const request = (id: string, more: Record<string, unknown> = {}) => ({
    request_id: id, argv: ["/bin/sleep", "30"], cwd: "/tmp", env_keys: [], permission_mode: "supervised", provenance: { kind: "automation" },
    timeout_seconds: 60, command_hash: `hash-${id}`, requires_approval: true, status: "pending", ...more,
  });

  it("shows only the ones that wait", async () => {
    await show(<PendingApprovals threadId="t1" broker={broker(() => ({ approvals: [request("a"), request("b", { status: "declined" })] }))} />);
    expect([...container.querySelectorAll("[data-approval-request]")].map((item) => item.getAttribute("data-approval-request"))).toEqual(["a"]);
    expect(container.textContent).toContain("/bin/sleep 30");
    expect(container.textContent).toContain("It runs in /tmp");
  });

  it("takes no room when nothing waits", async () => {
    await show(<PendingApprovals threadId="t1" broker={broker(() => ({ approvals: [] }))} />);
    expect(container.innerHTML).toBe("");
  });

  it("runs a command after the person agrees, and only then", async () => {
    let waiting = [request("a")];
    const client = broker((method) => (method === "approval.list" ? { approvals: waiting } : ((waiting = []), {})));
    await show(<PendingApprovals threadId="t1" broker={client} />);
    await click("approval-approve-a");
    expect(callsOf(client, "approval.decide")).toEqual([{ request_id: "a", command_hash: "hash-a", decision: "approved" }]);
    expect(callsOf(client, "terminal.start")).toEqual([{ request_id: "a", command_hash: "hash-a" }]);
    expect(container.innerHTML).toBe("");
  });

  it("starts nothing when the person says no", async () => {
    const client = broker((method) => (method === "approval.list" ? { approvals: [request("a")] } : {}));
    await show(<PendingApprovals threadId="t1" broker={client} />);
    await click("approval-decline-a");
    expect(callsOf(client, "approval.decide")).toEqual([{ request_id: "a", command_hash: "hash-a", decision: "declined" }]);
    expect(callsOf(client, "terminal.start")).toEqual([]);
  });

  it("keeps a card with the command and the reason when an approved command cannot start", async () => {
    let waiting = [request("a")];
    const client = broker((method) => {
      if (method === "terminal.start") throw new Error("failed to spawn command: No such file or directory (os error 2)");
      if (method === "approval.decide") waiting = [];
      return { approvals: waiting };
    });
    await show(<PendingApprovals threadId="t1" broker={client} />);
    await click("approval-approve-a");
    expect(callsOf(client, "approval.decide")).toEqual([{ request_id: "a", command_hash: "hash-a", decision: "approved" }]);
    expect(query("approval-pending-a")).toBeNull();
    expect(query("approval-failed-a")?.textContent).toContain("It did not start");
    expect(query("approval-failed-a")?.textContent).toContain("/bin/sleep 30");
    expect(query("approval-failed-a")?.textContent).toContain("No such file or directory");
    expect(query("approval-approve-a")).toBeNull();
    expect(query("approval-retry-a")).toBeNull();
    await click("approval-close-a");
    expect(container.innerHTML).toBe("");
  });

  it("shows the command again, with both buttons, when a busy chat sent it back to waiting", async () => {
    let waiting = [request("a", { thread_id: "t1" })];
    const client = broker((method) => {
      if (method === "approval.decide") waiting = [];
      if (method === "terminal.start") {
        waiting = [request("a", { thread_id: "t1" })];
        throw new Error("A command is already running in this thread. Stop it first.");
      }
      return { approvals: waiting };
    });
    await show(<PendingApprovals threadId="t1" broker={client} />);
    await click("approval-approve-a");
    expect(query("approval-failed-a")).toBeNull();
    expect(query("approval-pending-a")).not.toBeNull();
    expect(query("approval-approve-a")).not.toBeNull();
    expect(query("approval-decline-a")).not.toBeNull();
    expect(container.querySelectorAll("[data-approval-request=a]")).toHaveLength(1);
  });

  it("shows the did-not-start card only in its own chat", async () => {
    let waiting = [request("a", { thread_id: "t1" })];
    const client = broker((method) => {
      if (method === "terminal.start") throw new Error("failed to spawn command");
      if (method === "approval.decide") waiting = [];
      return { approvals: waiting };
    });
    await show(<PendingApprovals threadId="t1" broker={client} />);
    await click("approval-approve-a");
    expect(query("approval-failed-a")).not.toBeNull();
    await show(<PendingApprovals threadId="t2" broker={client} />);
    expect(query("approval-failed-a")).toBeNull();
  });

  it("keeps the command and says why when it could not run", async () => {
    await show(<PendingApprovals threadId="t1" broker={broker((method) => {
      if (method === "approval.decide") throw new Error("the journal is full");
      return { approvals: [request("a")] };
    })} />);
    await click("approval-approve-a");
    expect(query("approval-error")?.textContent).toContain("the journal is full");
    expect(query("approval-pending-a")).not.toBeNull();
  });

  it("goes to the command that was asked for, and follows new ones", async () => {
    let waiting = [request("a")];
    await show(<PendingApprovals threadId="t1" broker={broker(() => ({ approvals: waiting }))} focusRequestId="b" />);
    waiting = [request("a"), request("b")];
    await act(async () => send("approval.requested"));
    expect(document.activeElement).toBe(query("approval-pending-b"));
  });

  it("goes to the asked-for command once, so later commands never take focus from the text box", async () => {
    let waiting = [request("a")];
    await show(<PendingApprovals threadId="t1" broker={broker(() => ({ approvals: waiting }))} focusRequestId="a" />);
    expect(document.activeElement).toBe(query("approval-pending-a"));
    const box = document.body.appendChild(document.createElement("textarea"));
    box.focus();
    waiting = [request("a"), request("b")];
    await act(async () => send("approval.requested"));
    expect(document.activeElement).toBe(box);
    box.remove();
  });

  it("shows a chat its own commands and the ones with no chat, and hides those of other chats", async () => {
    const answer = () => ({ approvals: [request("mine", { thread_id: "t1" }), request("loose", { thread_id: null }), request("theirs", { thread_id: "t2" })] });
    await show(<PendingApprovals threadId="t1" broker={broker(answer)} />);
    expect([...container.querySelectorAll("[data-approval-request]")].map((item) => item.getAttribute("data-approval-request"))).toEqual(["mine", "loose"]);
  });

  it("decides the same way for every way a command asks", () => {
    expect([belongsToChat(request("a", { thread_id: "t1" }), "t1"), belongsToChat(request("a", { thread_id: "t1" }), "t2"), belongsToChat(request("a"), "t2"), belongsToChat(request("a", { thread_id: null }), null), belongsToChat(request("a", { thread_id: "t1" }), null)])
      .toEqual([true, false, true, true, false]);
    expect(whyItAsks({ kind: "automation" })).toBe("An automation wants to run this.");
    expect(whyItAsks({ kind: "page" })).toBe("The text came from a web page, so it always asks first.");
    expect(whyItAsks({ kind: "user", surface: "terminal-inspector" })).toBeNull();
    expect(whyItAsks(undefined)).toBeNull();
  });

  it("is never approved by a key press: only the Run it button approves", async () => {
    const client = broker((method) => (method === "approval.list" ? { approvals: [request("a")] } : {}));
    await show(<PendingApprovals threadId="t1" broker={client} />);
    const card = query("approval-pending-a")!;
    for (const key of ["Enter", " ", "y"]) {
      await act(async () => {
        card.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
        card.dispatchEvent(new KeyboardEvent("keyup", { key, bubbles: true }));
      });
    }
    expect(callsOf(client, "approval.decide")).toEqual([]);
    expect(callsOf(client, "terminal.start")).toEqual([]);
    expect(query("approval-pending-a")).not.toBeNull();
  });
});

describe("the log in Settings", () => {
  it("shows the newest line first", async () => {
    await show(<ActivityLog broker={broker(() => ({ events: [{ seq: 1, event: "thread.created" }, { seq: 2, event: "approval.requested" }] }))} />);
    expect([...container.querySelectorAll("[data-testid=logs-list] p")].map((line) => line.textContent)).toEqual(["An agent asked for permission", "Thread created"]);
  });

  it("says when there is nothing, and keeps the lines when a refresh fails", async () => {
    let fail = false;
    let events: unknown[] = [];
    await show(<ActivityLog broker={broker(() => {
      if (fail) throw new Error("no answer");
      return { events };
    })} />);
    expect(query("logs-empty")?.textContent).toBe("Nothing yet");
    events = [{ seq: 1, event: "thread.created" }];
    await click("logs-refresh");
    fail = true;
    await click("logs-refresh");
    expect(query("logs-error")?.textContent).toContain("no answer");
    expect(container.querySelectorAll("[data-testid=logs-list] p")).toHaveLength(1);
    fail = false;
    await click("logs-retry");
    expect(query("logs-error")).toBeNull();
  });
});

describe("browsers that can use the local program", () => {
  const sessions = [
    { client_id: "me", owner: "", created_at_ms: 1, last_seen_at_ms: Date.now(), connected: true },
    { client_id: "old", owner: "", created_at_ms: 1, last_seen_at_ms: Date.now() - 86_400_000 * 1.5, connected: false },
  ];

  it("names this browser and signs another one out", async () => {
    let left = sessions;
    const client = broker((method) => {
      if (method === "sessions.revoke") left = left.slice(0, 1);
      return { sessions: left };
    });
    await show(<OpenSessions broker={client} />);
    expect(query("session-me")?.textContent).toContain("This browserConnected");
    expect(query("session-old")?.textContent).toContain("Another browserLast used yesterday");
    expect(container.textContent).not.toContain("old");
    await act(async () => query("session-old")!.querySelector("button")!.click());
    expect(callsOf(client, "sessions.revoke")).toEqual([{ client_id: "old" }]);
    expect(query("session-old")).toBeNull();
  });

  it("says why signing out failed and keeps the list", async () => {
    await show(<OpenSessions broker={broker((method) => {
      if (method === "sessions.revoke") throw new Error("denied");
      return { sessions };
    })} />);
    await act(async () => query("session-old")!.querySelector("button")!.click());
    expect(query("sessions-error")?.textContent).toContain("denied");
    expect(query("session-old")).not.toBeNull();
  });

  it("asks nothing without a connection", async () => {
    const client = broker(() => ({}), "disconnected");
    await show(<OpenSessions broker={client} />);
    expect(container.textContent).toContain("OpenBrowser is not connected");
    expect(client.request).not.toHaveBeenCalled();
  });
});

describe("the skills line in Settings", () => {
  const target = (more: Record<string, unknown>) => ({ root: "/a", target: "/a/openbrowser", root_exists: true, exists: true, current: true, ...more });

  it("is one quiet line when everything is current", async () => {
    await show(<SkillsRow broker={broker(() => ({ targets: [target({}), target({ root_exists: false, current: false })] }))} />);
    expect(container.textContent).toBe("OpenBrowser skillsUp to date");
  });

  it("repairs an old version with one button", async () => {
    let current = false;
    const client = broker((method) => {
      if (method === "skills.install") current = true;
      return { targets: [target({ current })] };
    });
    await show(<SkillsRow broker={client} />);
    expect(container.textContent).toContain("Some agents have an old version");
    await press("Repair");
    expect(callsOf(client, "skills.install")).toHaveLength(1);
    expect(container.textContent).toBe("OpenBrowser skillsUp to date");
  });

  it("says what went wrong", async () => {
    await show(<SkillsRow broker={broker(() => { throw new Error("no disk space"); })} />);
    expect(container.textContent).toContain("no disk space");
    expect(container.textContent).toContain("Repair");
  });
});
