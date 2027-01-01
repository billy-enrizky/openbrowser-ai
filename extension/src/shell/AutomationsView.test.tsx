import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrokerError, type BrokerClient, type Capabilities } from "../lib/protocol";
import { useWorkspaceStore } from "../state/store";
import { AutomationsView } from "./AutomationsView";

type Handler = (method: string, params?: Record<string, unknown>) => Promise<any>;
type Listener = (event: { event: string; payload: Record<string, unknown> }) => void;

function makeBroker(handler: Handler, status = "connected") {
  const listeners: Listener[] = [];
  const broker = {
    status,
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _op: string, params?: Record<string, unknown>) => handler(method, params)),
    onStatus: vi.fn(() => () => undefined),
    onEvent: vi.fn((listener: Listener) => {
      listeners.push(listener);
      return () => undefined;
    }),
  } as unknown as BrokerClient;
  return { broker, emit: (event: string) => listeners.forEach((listener) => listener({ event, payload: {} })) };
}

function setNativeValue(el: HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement, value: string) {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : el instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(proto, "value")?.set?.call(el, value);
  el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? "change" : "input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

function record(overrides: Record<string, unknown> = {}) {
  return {
    automation_id: "auto-1",
    name: "Morning summary",
    prompt: "Summarize what changed yesterday.",
    argv: null,
    cwd: "/work/site",
    harness_id: "codex",
    model_id: null,
    effort_id: null,
    can_change_files: false,
    schedule: { kind: "weekdays", time: "09:00" },
    interval_seconds: null,
    enabled: true,
    created_at_ms: 1,
    last_run_at_ms: null,
    next_run_at_ms: new Date(2026, 4, 5, 9, 0).getTime(),
    last_result: null,
    recent: [],
    ...overrides,
  };
}

const CAPABILITIES = {
  protocol: 1,
  host: {},
  harnesses: [
    { id: "codex", name: "Codex", kind: "agent", available: true, models: [{ id: "gpt-x", name: "GPT X", provider: "openai", efforts: [], image_support: false }], permission_modes: [], supports: { agent_run: true }, rate_limits: {} },
    { id: "claude-code", name: "Claude Code", kind: "agent", available: true, models: [], permission_modes: [], supports: { agent_run: true }, rate_limits: {} },
    { id: "shell", name: "Shell", kind: "terminal", available: true, models: [], permission_modes: [], supports: { agent_run: false }, rate_limits: {} },
  ],
} as unknown as Capabilities;

const PROJECTS = [{ id: "p1", name: "site", path: "/work/site", branch: "main", head: "abc", dirty: false, changed_files: 0, is_default: true }];

async function openForm(container: HTMLElement) {
  await act(async () => {
    (container.querySelector("[data-testid=automation-new]") as HTMLButtonElement).click();
  });
}

function button(container: HTMLElement, label: string): HTMLButtonElement {
  return [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === label) as HTMLButtonElement;
}

describe("AutomationsView", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    useWorkspaceStore.setState({ capabilities: CAPABILITIES });
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    useWorkspaceStore.setState({ capabilities: null });
  });

  async function show(handler: Handler, status = "connected", onOpenThread?: (id: string) => void) {
    const made = makeBroker(handler, status);
    await act(async () => {
      root.render(<AutomationsView broker={made.broker} onOpenThread={onOpenThread} />);
    });
    await settle();
    return made;
  }

  it("says in plain words that the computer must be on and Chrome can be closed", async () => {
    await show(async () => ({ automations: [], projects: [] }));
    expect(container.querySelector("[data-testid=automations-note]")?.textContent).toBe("Your computer must be on. Chrome can be closed. After a restart, open Chrome once.");
  });

  it("lists each automation with its time, next run, agent, project and read only note", async () => {
    await show(async (method) => (method === "project.list" ? { projects: PROJECTS } : { automations: [record()] }));
    const card = container.querySelector("[data-testid=automation-card]") as HTMLElement;
    expect(card.querySelector("[data-testid=automation-when]")?.textContent).toBe("Every weekday at 9:00");
    expect(card.querySelector("[data-testid=automation-next]")?.textContent).toMatch(/^Next run /);
    expect(card.textContent).toContain("Morning summary");
    expect(card.textContent).toContain("Summarize what changed yesterday.");
    expect(card.textContent).toContain("Codex, site, read only");
  });

  it("shows the last result and the recent runs, and opens the thread of a run", async () => {
    const open = vi.fn();
    const at = new Date(2026, 4, 4, 9, 0).getTime();
    await show(
      async (method) =>
        method === "project.list"
          ? { projects: PROJECTS }
          : { automations: [record({ last_result: "done", recent: [{ thread_id: "t-9", run_id: "r-9", at_ms: at, result: "done" }] })] },
      "connected",
      open,
    );
    expect(container.querySelector("[data-testid=automation-last-result]")?.textContent).toBe("Last run: Done");
    const recent = container.querySelector("[data-testid=automation-recent]") as HTMLElement;
    const link = recent.querySelector("button") as HTMLButtonElement;
    expect(link.textContent).toMatch(/9:00, Done$/);
    await act(async () => {
      link.click();
    });
    expect(open).toHaveBeenCalledWith("t-9");
  });

  it("says a run that could not start did not finish", async () => {
    await show(async (method) =>
      method === "project.list"
        ? { projects: [] }
        : { automations: [record({ last_result: "failed", last_error: "No agent is installed.", recent: [{ thread_id: "t-1", run_id: null, at_ms: 5, result: "failed" }] })] },
    );
    expect(container.querySelector("[data-testid=automation-last-result]")?.textContent).toBe("Last run: Did not finish");
    expect(container.querySelector("[data-testid=automation-last-error]")?.textContent).toBe("No agent is installed.");
  });

  it("sends the whole form to the broker when you add an automation, then clears it", async () => {
    const calls: Array<[string, Record<string, unknown> | undefined]> = [];
    await show(async (method, params) => {
      calls.push([method, params]);
      if (method === "project.list") return { projects: PROJECTS };
      if (method === "automation.list") return { automations: [] };
      return {};
    });
    await openForm(container);
    await act(async () => {
      setNativeValue(container.querySelector("#automation-name") as HTMLInputElement, "Morning summary");
      setNativeValue(container.querySelector("#automation-prompt") as HTMLTextAreaElement, "Summarize what changed.");
      setNativeValue(container.querySelector("#automation-agent") as HTMLSelectElement, "codex");
      setNativeValue(container.querySelector("#automation-project") as HTMLSelectElement, "/work/site");
    });
    await act(async () => {
      setNativeValue(container.querySelector("#automation-model") as HTMLSelectElement, "gpt-x");
      (container.querySelector("#automation-edit-files") as HTMLInputElement).click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=automation-save]") as HTMLButtonElement).click();
    });
    await settle();
    const created = calls.find(([method]) => method === "automation.create");
    expect(created?.[1]).toEqual({
      name: "Morning summary",
      prompt: "Summarize what changed.",
      harness_id: "codex",
      model_id: "gpt-x",
      cwd: "/work/site",
      can_change_files: true,
      schedule: { kind: "weekdays", time: "09:00" },
      enabled: true,
    });
    expect(container.querySelector("[data-testid=automation-form]")).toBeNull();
    expect(container.querySelector("[data-testid=automation-new]")).not.toBeNull();
  });

  it("keeps the form hidden until New automation is pressed, and Cancel closes it", async () => {
    await show(async () => ({ automations: [], projects: [] }));
    expect(container.querySelector("[data-testid=automation-form]")).toBeNull();
    await openForm(container);
    expect(container.querySelector("[data-testid=automation-form]")).not.toBeNull();
    expect(container.querySelector("[data-testid=automation-new]")).toBeNull();
    await act(async () => {
      setNativeValue(container.querySelector("#automation-name") as HTMLInputElement, "Half written");
    });
    await act(async () => {
      (container.querySelector("[data-testid=automation-cancel]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=automation-form]")).toBeNull();
    await openForm(container);
    expect((container.querySelector("#automation-name") as HTMLInputElement).value).toBe("");
  });

  it("puts the list first and the form below it when both show", async () => {
    await show(async (method) => (method === "project.list" ? { projects: [] } : { automations: [record()] }));
    await openForm(container);
    const card = container.querySelector("[data-testid=automation-card]") as HTMLElement;
    const form = container.querySelector("[data-testid=automation-form]") as HTMLElement;
    expect(card.compareDocumentPosition(form) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("offers only agents that can work, not the plain shell", async () => {
    await show(async () => ({ automations: [], projects: [] }));
    await openForm(container);
    const names = [...container.querySelectorAll("#automation-agent option")].map((option) => option.textContent);
    expect(names).toEqual(["First agent that is ready", "Codex", "Claude Code"]);
  });

  it("keeps Add automation off until there is a name and words for the agent", async () => {
    await show(async () => ({ automations: [], projects: [] }));
    await openForm(container);
    const save = container.querySelector("[data-testid=automation-save]") as HTMLButtonElement;
    expect(save.disabled).toBe(true);
    await act(async () => {
      setNativeValue(container.querySelector("#automation-name") as HTMLInputElement, "Nightly");
    });
    expect(save.disabled).toBe(true);
    await act(async () => {
      setNativeValue(container.querySelector("#automation-prompt") as HTMLTextAreaElement, "Check the build.");
    });
    expect(save.disabled).toBe(false);
  });

  it("asks for days, hours or a date only when that choice is made", async () => {
    await show(async () => ({ automations: [], projects: [] }));
    await openForm(container);
    expect(container.querySelector("#automation-time")).not.toBeNull();
    await act(async () => {
      setNativeValue(container.querySelector("#automation-when") as HTMLSelectElement, "days");
    });
    expect(container.querySelector("[data-testid=automation-days]")?.querySelectorAll("button").length).toBe(7);
    await act(async () => {
      setNativeValue(container.querySelector("#automation-when") as HTMLSelectElement, "every_hours");
    });
    expect(container.querySelector("#automation-hours")).not.toBeNull();
    expect(container.querySelector("#automation-time")).toBeNull();
    await act(async () => {
      setNativeValue(container.querySelector("#automation-when") as HTMLSelectElement, "once");
    });
    expect(container.querySelector("#automation-once")).not.toBeNull();
  });

  it("says what is missing and sends nothing when no day is chosen", async () => {
    const { broker } = await show(async () => ({ automations: [], projects: [] }));
    await openForm(container);
    await act(async () => {
      setNativeValue(container.querySelector("#automation-name") as HTMLInputElement, "Nightly");
      setNativeValue(container.querySelector("#automation-prompt") as HTMLTextAreaElement, "Check.");
      setNativeValue(container.querySelector("#automation-when") as HTMLSelectElement, "days");
    });
    // The days start as Monday to Friday. Turn each off.
    const dayButtons = container.querySelector("[data-testid=automation-days]")?.querySelectorAll("button");
    for (const dayButton of dayButtons ?? []) {
      if (dayButton.getAttribute("aria-pressed") === "true") {
        await act(async () => {
          (dayButton as HTMLButtonElement).click();
        });
      }
    }
    await act(async () => {
      (container.querySelector("[data-testid=automation-save]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=automations-error]")?.textContent).toContain("Choose at least one day.");
    expect((broker.request as ReturnType<typeof vi.fn>).mock.calls.some(([method]) => method === "automation.create")).toBe(false);
  });

  it("shows the broker's own sentence when it refuses, and keeps what you typed", async () => {
    await show(async (method) => {
      if (method === "automation.create") throw new BrokerError({ code: "invalid_request", message: "invalid_request: That folder does not exist: /gone", method, request_id: "r" });
      return { automations: [], projects: [] };
    });
    await openForm(container);
    await act(async () => {
      setNativeValue(container.querySelector("#automation-name") as HTMLInputElement, "Nightly");
      setNativeValue(container.querySelector("#automation-prompt") as HTMLTextAreaElement, "Check.");
    });
    await act(async () => {
      (container.querySelector("[data-testid=automation-save]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")?.textContent).toContain("That folder does not exist: /gone");
    expect(container.querySelector("[data-testid=automations-error]")?.textContent).not.toContain("OpenBrowser could not read this request");
    expect((container.querySelector("#automation-name") as HTMLInputElement).value).toBe("Nightly");
  });

  it("starts a run when you press Run now and reads the list again", async () => {
    const calls: string[] = [];
    await show(async (method) => {
      calls.push(method);
      if (method === "automation.run_now") return { automation: record({ last_result: "working" }) };
      if (method === "project.list") return { projects: PROJECTS };
      return { automations: [record()] };
    });
    await act(async () => {
      (container.querySelector("[data-testid=automation-run-now]") as HTMLButtonElement).click();
    });
    await settle();
    expect(calls).toContain("automation.run_now");
    expect(calls.filter((method) => method === "automation.list").length).toBe(2);
  });

  it("turns Run now off while the agent still works, and shows a spinner while it starts", async () => {
    let release!: () => void;
    await show(async (method) => {
      if (method === "automation.run_now") await new Promise<void>((resolve) => { release = resolve; });
      if (method === "project.list") return { projects: [] };
      return { automations: [record({ last_result: "working" })] };
    });
    expect((container.querySelector("[data-testid=automation-run-now]") as HTMLButtonElement).disabled).toBe(true);

    await act(async () => {
      root.unmount();
    });
    root = createRoot(container);
    await show(async (method) => {
      if (method === "automation.run_now") await new Promise<void>((resolve) => { release = resolve; });
      if (method === "project.list") return { projects: [] };
      return { automations: [record()] };
    });
    const run = container.querySelector("[data-testid=automation-run-now]") as HTMLButtonElement;
    await act(async () => {
      run.click();
    });
    expect(run.querySelector(".spinner")).not.toBeNull();
    expect(run.disabled).toBe(true);
    await act(async () => {
      release();
    });
    await settle();
    expect(run.querySelector(".spinner")).toBeNull();
  });

  it("shows the broker's sentence when a run cannot start because the last one still works", async () => {
    await show(async (method) => {
      if (method === "automation.run_now") throw new BrokerError({ code: "invalid_request", message: "invalid_request: The agent is still working on the last run.", method, request_id: "r" });
      if (method === "project.list") return { projects: [] };
      return { automations: [record()] };
    });
    await act(async () => {
      (container.querySelector("[data-testid=automation-run-now]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")?.textContent).toBe("The agent is still working on the last run.Dismiss");
  });

  it("fills the form from a saved automation to change it, and saves with update", async () => {
    const calls: Array<[string, Record<string, unknown> | undefined]> = [];
    await show(async (method, params) => {
      calls.push([method, params]);
      if (method === "project.list") return { projects: PROJECTS };
      return { automations: [record({ schedule: { kind: "days", days: [0, 4], time: "18:30" }, can_change_files: true })] };
    });
    await act(async () => {
      button(container, "Change").click();
    });
    expect((container.querySelector("#automation-name") as HTMLInputElement).value).toBe("Morning summary");
    expect((container.querySelector("#automation-when") as HTMLSelectElement).value).toBe("days");
    expect((container.querySelector("#automation-time") as HTMLInputElement).value).toBe("18:30");
    expect((container.querySelector("#automation-edit-files") as HTMLInputElement).checked).toBe(true);
    expect(container.textContent).toContain("Change this automation");
    await act(async () => {
      (container.querySelector("[data-testid=automation-save]") as HTMLButtonElement).click();
    });
    await settle();
    const updated = calls.find(([method]) => method === "automation.update");
    expect(updated?.[1]?.automation_id).toBe("auto-1");
    const patch = updated?.[1]?.patch as Record<string, unknown>;
    expect(patch.schedule).toEqual({ kind: "days", days: [0, 4], time: "18:30" });
    expect(patch.enabled).toBe(true);
  });

  it("turns off Change, Pause, Delete and Cancel while a save runs", async () => {
    // Model path: save one automation, press Change on another while the save runs, the save ends and clears the new form.
    let finishSave: () => void = () => undefined;
    const items = [record(), record({ automation_id: "auto-2", name: "Evening notes" })];
    await show(async (method) => {
      if (method === "project.list") return { projects: PROJECTS };
      if (method === "automation.update") return new Promise((resolve) => { finishSave = () => resolve({}); });
      return { automations: items };
    });
    await act(async () => {
      button(container, "Change").click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=automation-save]") as HTMLButtonElement).click();
    });
    const others = [...container.querySelectorAll("button")].filter((item) => ["Change", "Pause", "Delete", "Cancel"].includes(item.textContent?.trim() ?? ""));
    expect(others.length).toBeGreaterThan(0);
    // While the save runs nothing else may open, close or change the form or the list.
    expect(others.every((item) => item.disabled)).toBe(true);
    await act(async () => finishSave());
    await settle();
    expect(container.querySelector("#automation-name")).toBeNull();
    expect(button(container, "Change").disabled).toBe(false);
  });

  it("does not save while a pause or delete runs on a row", async () => {
    // Model path: open a form, start a row action, press Save while it runs.
    let finishPause: () => void = () => undefined;
    const calls: string[] = [];
    await show(async (method) => {
      calls.push(method);
      if (method === "project.list") return { projects: PROJECTS };
      if (method === "automation.update") return new Promise((resolve) => { finishPause = () => resolve({}); });
      return { automations: [record()] };
    });
    await openForm(container);
    await act(async () => {
      (container.querySelector("#automation-name") as HTMLInputElement).focus();
    });
    await act(async () => {
      setNativeValue(container.querySelector("#automation-name") as HTMLInputElement, "Weekly notes");
      setNativeValue(container.querySelector("#automation-prompt") as HTMLTextAreaElement, "Write the notes.");
    });
    await act(async () => {
      button(container, "Pause").click();
    });
    const save = container.querySelector("[data-testid=automation-save]") as HTMLButtonElement;
    expect(save.disabled).toBe(true);
    await act(async () => save.click());
    expect(calls.filter((method) => method === "automation.create")).toHaveLength(0);
    await act(async () => finishPause());
    await settle();
    expect((container.querySelector("[data-testid=automation-save]") as HTMLButtonElement).disabled).toBe(false);
  });

  it("pauses, turns on and deletes", async () => {
    const calls: Array<[string, Record<string, unknown> | undefined]> = [];
    let enabled = true;
    await show(async (method, params) => {
      calls.push([method, params]);
      if (method === "project.list") return { projects: [] };
      return { automations: [record({ enabled })] };
    });
    await act(async () => {
      button(container, "Pause").click();
    });
    await settle();
    expect(calls.find(([method]) => method === "automation.update")?.[1]).toEqual({ automation_id: "auto-1", patch: { enabled: false } });
    enabled = false;
    await act(async () => {
      (container.querySelector("[data-testid=automations-refresh]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automation-next]")?.textContent).toBe("Paused");
    expect(button(container, "Turn on")).toBeTruthy();
    await act(async () => {
      button(container, "Delete").click();
    });
    await settle();
    expect(calls.find(([method]) => method === "automation.delete")?.[1]).toEqual({ automation_id: "auto-1" });
  });

  it("reads the list again when an automation event arrives", async () => {
    let lists = 0;
    const { emit } = await show(async (method) => {
      if (method === "project.list") return { projects: [] };
      lists += 1;
      return { automations: [record()] };
    });
    expect(lists).toBe(1);
    await act(async () => {
      emit("automation.fired");
    });
    await settle();
    expect(lists).toBe(2);
    await act(async () => {
      emit("thread.message");
    });
    await settle();
    expect(lists).toBe(2);
  });

  it("keeps the loaded automations and offers Retry when the list fails", async () => {
    let attempts = 0;
    await show(async (method) => {
      if (method === "project.list") return { projects: [] };
      attempts += 1;
      if (attempts === 1) return { automations: [record()] };
      if (attempts === 2) throw new Error("The list did not load.");
      return { automations: [] };
    });
    expect(container.textContent).toContain("Morning summary");
    await act(async () => {
      (container.querySelector("[data-testid=automations-refresh]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")?.textContent).toContain("The list did not load.");
    expect(container.textContent).toContain("Morning summary");
    await act(async () => {
      (container.querySelector("[data-testid=automations-retry]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")).toBeNull();
    expect(container.textContent).toContain("No automations yet");
  });

  it("says OpenBrowser is not connected and asks for nothing when it is not", async () => {
    const { broker } = await show(async () => ({ automations: [] }), "disconnected");
    expect(container.textContent).toContain("OpenBrowser is not connected");
    expect(broker.request).not.toHaveBeenCalled();
  });

  it("shows a spinner on Refresh while the list loads", async () => {
    let release!: () => void;
    let calls = 0;
    await show(async (method) => {
      if (method === "project.list") return { projects: [] };
      calls += 1;
      if (calls === 1) return { automations: [record()] };
      await new Promise<void>((resolve) => { release = resolve; });
      return { automations: [record()] };
    });
    const refresh = container.querySelector("[data-testid=automations-refresh]") as HTMLButtonElement;
    await act(async () => {
      refresh.click();
    });
    expect(refresh.disabled).toBe(true);
    expect(refresh.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await settle();
    expect(refresh.querySelector(".spinner")).toBeNull();
  });
});
