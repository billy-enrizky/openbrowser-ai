// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerEvent, BrokerStatus, Capabilities, HarnessCapability } from "../lib/protocol";
import type { SetupAgent, SetupNext } from "../lib/workspace-types";
import { WorkspaceShell } from "../shell/WorkspaceShell";
import { useWorkspaceStore } from "../state/store";

type Handler = (params?: Record<string, unknown>) => unknown;

const AGENTS: SetupAgent[] = [
  {
    id: "codex",
    name: "Codex",
    installed: true,
    version: "1.0.0",
    ready: false,
    method: null,
    accounts: ["api_key", "bedrock", "vertex", "azure", "litellm"],
    install: "",
    sign_in: "login",
  },
  {
    id: "claude-code",
    name: "Claude Code",
    installed: false,
    version: null,
    ready: false,
    method: null,
    accounts: ["api_key", "bedrock", "vertex", "azure", "litellm"],
    install: "",
    sign_in: "auth login",
  },
];

function setupStatus(next: SetupNext, project = false) {
  return { agents: AGENTS, git: true, project, next };
}

function makeBroker(status: BrokerStatus) {
  const statusListeners = new Set<(next: BrokerStatus, detail?: string) => void>();
  const eventListeners = new Set<(event: BrokerEvent) => void | Promise<void>>();
  const handlers = new Map<string, Handler>();
  const broker = {
    status,
    connectedUrl: undefined as string | undefined,
    request: vi.fn(async (method: string, params?: Record<string, unknown>) => {
      const handler = handlers.get(method);
      return handler ? handler(params) : {};
    }),
    requestWithOperation: vi.fn(async (method: string, _key: string, params?: Record<string, unknown>) => {
      const handler = handlers.get(method);
      return handler ? handler(params) : {};
    }),
    onStatus: vi.fn((listener: (next: BrokerStatus, detail?: string) => void) => {
      statusListeners.add(listener);
      return () => statusListeners.delete(listener);
    }),
    onEvent: vi.fn((listener: (event: BrokerEvent) => void | Promise<void>) => {
      eventListeners.add(listener);
      return () => eventListeners.delete(listener);
    }),
    setBrowserRequestHandler: vi.fn(),
    autoConnect: vi.fn(async () => ({ connected: status === "connected", method: "session" })),
    resume: vi.fn(async () => undefined),
    disconnect: vi.fn(async () => undefined),
  };
  const setStatus = (next: BrokerStatus) => {
    broker.status = next;
    for (const listener of statusListeners) listener(next);
  };
  return Object.assign(broker, { handlers, setStatus });
}

function installChrome(store: Record<string, unknown>) {
  (globalThis as unknown as { chrome: unknown }).chrome = {
    storage: {
      local: {
        get: vi.fn(async (keys: string | string[]) => {
          const list = Array.isArray(keys) ? keys : [keys];
          return Object.fromEntries(list.filter((key) => key in store).map((key) => [key, store[key]]));
        }),
        set: vi.fn(async (values: Record<string, unknown>) => Object.assign(store, values)),
      },
    },
    windows: { getCurrent: vi.fn(async () => ({ id: 1 })) },
  };
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })),
  });
}

let container: HTMLDivElement;
let root: Root;

async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    await Promise.resolve();
  });
}

async function mountShell(broker: ReturnType<typeof makeBroker>) {
  await act(async () => {
    root.render(<WorkspaceShell broker={broker as never} />);
  });
  await settle();
  await settle();
}

function setupPage() {
  return container.querySelector("[data-testid=setup-page]") as HTMLElement | null;
}

async function openWorkspaceView(view: string) {
  const trigger = container.querySelector("[data-testid=workspace-views-menu]") as HTMLButtonElement | null;
  if (!trigger) throw new Error("workspace views menu is not rendered");
  await act(async () => {
    trigger.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
    trigger.click();
  });
  await settle();
  const item = document.querySelector(`[data-testid=view-menu-${view}]`) as HTMLElement | null;
  if (!item) throw new Error(`workspace view ${view} is not in the menu`);
  await act(async () => {
    item.click();
  });
  await settle();
}

async function finishSetupLater() {
  await act(async () => {
    (container.querySelector("[data-testid=setup-finish-later]") as HTMLButtonElement | null)?.click();
  });
  await settle();
  await settle();
}

function buttonWithText(text: string) {
  return [...container.querySelectorAll("button")].find((button) => button.textContent?.trim() === text) as
    | HTMLButtonElement
    | undefined;
}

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
  window.history.replaceState(null, "", "/");
  vi.restoreAllMocks();
});

async function connectedShell(next: SetupNext, options: { later?: boolean; project?: boolean } = {}) {
  const store: Record<string, unknown> = {
    "openbrowser.setup": { started: true, later: options.later === true, finished: false, tourSeen: false },
  };
  installChrome(store);
  const broker = makeBroker("connected");
  broker.handlers.set("setup.status", () => setupStatus(next, options.project === true));
  broker.handlers.set("thread.list", () => ({ threads: [] }));
  broker.handlers.set("project.list", () => ({ projects: [] }));
  broker.handlers.set("capabilities.get", () => ({ protocol: 1, host: null, harnesses: [], providers: {} }));
  broker.handlers.set("settings.get", () => ({ preferences: {} }));
  broker.handlers.set("orchestrator.list", () => ({ orchestrators: [] }));
  broker.handlers.set("approval.list", () => ({ approvals: [] }));
  broker.handlers.set("run.list", () => ({ runs: [] }));
  await mountShell(broker);
  return { broker, store };
}

describe("WorkspaceShell setup flow", () => {
  it("setup_loading_shows_a_spinner_until_setup_state_is_read", async () => {
    installChrome({});
    let release: (value: Record<string, unknown>) => void = () => {};
    const pending = new Promise<Record<string, unknown>>((resolve) => {
      release = resolve;
    });
    const chromeGlobal = (globalThis as unknown as { chrome: { storage: { local: { get: (keys: unknown) => Promise<unknown> } } } }).chrome;
    chromeGlobal.storage.local.get = vi.fn(() => pending);
    const broker = makeBroker("connected");
    broker.handlers.set("setup.status", () => setupStatus("agents"));
    await mountShell(broker);
    const loading = container.querySelector("[data-testid=setup-loading]") as HTMLElement | null;
    expect(loading).not.toBeNull();
    expect(loading?.querySelector(".spinner")).not.toBeNull();
    expect(loading?.textContent).toContain("Loading OpenBrowser");
    expect(setupPage()).toBeNull();
    await act(async () => {
      release({});
      await pending;
    });
    await settle();
    await settle();
    expect(container.querySelector("[data-testid=setup-loading]")).toBeNull();
  });

  it("shows the setup page without an activity rail or optional workspace navigation", async () => {
    await connectedShell("agents");
    const page = setupPage();
    expect(page).not.toBeNull();
    expect(page?.getAttribute("data-step")).toBe("agents");
    expect(container.querySelector(".activity-rail")).toBeNull();
    expect(container.querySelector("[data-testid=workspace-views-menu]")).toBeNull();
    expect(container.querySelector(".topbar")).toBeNull();
  });

  it("returns to onboarding when a new thread is requested before setup finishes", async () => {
    await connectedShell("agents");
    expect(setupPage()?.getAttribute("data-step")).toBe("agents");
    await finishSetupLater();
    expect(setupPage()).toBeNull();
    await openWorkspaceView("history");
    expect(container.querySelector(".view-header h1")?.textContent).toBe("History");

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "O", ctrlKey: true, shiftKey: true, bubbles: true }));
    });
    await settle();
    expect(setupPage()?.getAttribute("data-step")).toBe("agents");
  });

  it("new_thread_send_choose_folder_and_the_shortcut_open_the_unfinished_step", async () => {
    for (const next of ["agents", "sign_in", "project"] as const) {
      const { broker } = await connectedShell(next);
      expect(setupPage()?.getAttribute("data-step")).toBe(next);

      // The New thread shortcut returns to the step even while onboarding is open.
      await act(async () => {
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "O", ctrlKey: true, shiftKey: true, bubbles: true }));
      });
      await settle();
      expect(setupPage()?.getAttribute("data-step")).toBe(next);

      // Finish later shows the reminder; Send returns to the step.
      await finishSetupLater();
      expect(setupPage()).toBeNull();
      expect(container.querySelector("[data-testid=setup-todo]")).not.toBeNull();
      await act(async () => {
        (container.querySelector("[data-testid=setup-send]") as HTMLButtonElement | null)?.click();
      });
      await settle();
      expect(setupPage()?.getAttribute("data-step")).toBe(next);
      expect(broker.status).toBe("connected");

      await act(async () => {
        root.render(<div />);
      });
      await settle();
    }
  });

  it("new_thread_opens_the_unfinished_step_when_the_runtime_is_missing", async () => {
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: false, tourSeen: false },
    };
    installChrome(store);
    const broker = makeBroker("disconnected");
    broker.handlers.set("thread.list", () => ({ threads: [] }));
    broker.handlers.set("project.list", () => ({ projects: [] }));
    await mountShell(broker);
    expect(setupPage()?.getAttribute("data-step")).toBe("install");
    expect(container.querySelector("[data-testid=workspace-views-menu]")).toBeNull();

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "O", ctrlKey: true, shiftKey: true, bubbles: true }));
    });
    await settle();
    expect(setupPage()?.getAttribute("data-step")).toBe("install");
    expect(container.textContent).not.toContain("Connect the runtime first");
  });

  it("setup_finishing_switches_to_the_installed_agent_harness", async () => {
    useWorkspaceStore.setState({ capabilities: null, selection: null });
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: false, tourSeen: false },
    };
    installChrome(store);
    const broker = makeBroker("connected");
    broker.handlers.set("setup.status", () => setupStatus(null, true));
    broker.handlers.set("thread.list", () => ({ threads: [] }));
    broker.handlers.set("project.list", () => ({ projects: [] }));
    broker.handlers.set("settings.get", () => ({ preferences: {} }));
    broker.handlers.set("orchestrator.list", () => ({ orchestrators: [] }));
    broker.handlers.set("approval.list", () => ({ approvals: [] }));
    broker.handlers.set("run.list", () => ({ runs: [] }));
    const notesOnly: HarnessCapability = {
      id: "openbrowser-code",
      name: "OpenBrowser Code",
      kind: "control-plane-adapter",
      available: true,
      models: [{ id: "gemini-2.5-flash", name: "Gemini 2.5 Flash", provider: "google", efforts: [{ id: "provider-default", name: "Provider default" }], image_support: false }],
      permission_modes: [{ id: "supervised", name: "Supervised", terminal: "approval-required" }],
      supports: { agent_run: false },
      rate_limits: {},
    };
    const codex: HarnessCapability = {
      id: "codex",
      name: "Codex",
      kind: "local",
      available: true,
      models: [{ id: "gpt-5.6-sol", name: "GPT 5.6 Sol", provider: "openai", efforts: [{ id: "minimal", name: "Minimal" }], image_support: false }],
      permission_modes: [{ id: "supervised", name: "Supervised", terminal: "approval-required" }],
      supports: { agent_run: true },
      rate_limits: {},
    };
    let harnesses: HarnessCapability[] = [notesOnly];
    broker.handlers.set("capabilities.get", () => ({ protocol: 1, host: null, harnesses, providers: {} }) as unknown as Capabilities);

    await mountShell(broker);
    expect(setupPage()?.getAttribute("data-step")).toBe("example");
    expect(useWorkspaceStore.getState().selection?.harness_id).toBe("openbrowser-code");

    harnesses = [codex, notesOnly];
    await act(async () => {
      (container.querySelector("[data-testid=setup-first-chat]") as HTMLButtonElement | null)?.click();
    });
    await settle();
    await settle();
    expect(setupPage()).toBeNull();
    expect(useWorkspaceStore.getState().selection?.harness_id).toBe("codex");
    const harnessSets = broker.request.mock.calls.filter(([method]) => method === "selection.set");
    expect(harnessSets.at(-1)?.[1]).toMatchObject({ harness_id: "codex" });
  });

  it("finish_later_shows_one_card_with_one_button", async () => {
    await connectedShell("agents");
    await act(async () => {
      (container.querySelector("[data-testid=setup-finish-later]") as HTMLButtonElement).click();
    });
    await settle();
    const card = container.querySelector("[data-testid=setup-todo]") as HTMLElement | null;
    expect(card).not.toBeNull();
    expect(card?.textContent).toContain("Setup is not finished");
    expect(card?.querySelectorAll("button")).toHaveLength(1);
    expect(card?.querySelector("button")?.textContent?.trim()).toBe("Finish setup");
    await act(async () => {
      (card!.querySelector("button") as HTMLButtonElement).click();
    });
    await settle();
    expect(setupPage()?.getAttribute("data-step")).toBe("agents");
  });

  it("reconnect_shows_a_spinner_while_the_connection_is_reconnecting", async () => {
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: true, finished: false, tourSeen: true },
    };
    installChrome(store);
    const broker = makeBroker("reconnecting");
    installBaseHandlers(broker);
    await mountShell(broker);
    const reconnect = buttonWithText("Connect again");
    expect(reconnect).toBeDefined();
    expect(reconnect?.disabled).toBe(true);
    expect(reconnect?.querySelector(".spinner")).not.toBeNull();
    const stop = buttonWithText("Stop");
    expect(stop?.querySelector(".spinner") ?? null).toBeNull();
  });
});

const FIRST_PROJECT = {
  id: "p1",
  name: "My first project",
  path: "/tmp/my-first-project",
  branch: "main",
  head: "abc",
  dirty: false,
  changed_files: 0,
  is_default: false,
};

const READY_AGENTS: SetupAgent[] = [
  { ...AGENTS[0], ready: true },
  AGENTS[1],
];

function readyThread(project: string) {
  return {
    thread_id: "thread-1",
    title: "My first project thread",
    project,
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
    updated_at_ms: 1,
    pending_queue_count: 0,
    draft: false,
  };
}

const RUNNABLE_CODEX: HarnessCapability = {
  id: "codex",
  name: "Codex",
  kind: "local",
  available: true,
  models: [
    {
      id: "gpt-5-codex",
      name: "GPT-5 Codex",
      provider: "openai",
      efforts: [{ id: "high", name: "High" }],
      image_support: false,
    },
  ],
  permission_modes: [{ id: "supervised", name: "Supervised", terminal: "approval-required" }],
  supports: { agent_run: true, subagents: true },
  rate_limits: {},
};

function installBaseHandlers(broker: ReturnType<typeof makeBroker>) {
  broker.handlers.set("thread.list", () => ({ threads: [] }));
  broker.handlers.set("thread.get", () => ({ messages: [] }));
  broker.handlers.set("run.list", () => ({ runs: [] }));
  broker.handlers.set("audit.list", () => ({ events: [] }));
  broker.handlers.set("thread.queue.list", () => ({ queue: null }));
  broker.handlers.set("capabilities.get", () => ({ protocol: 1, host: null, harnesses: [RUNNABLE_CODEX], providers: {} }));
  broker.handlers.set("settings.get", () => ({ preferences: {} }));
  broker.handlers.set("orchestrator.list", () => ({ orchestrators: [] }));
  broker.handlers.set("approval.list", () => ({ approvals: [] }));
  broker.handlers.set("project.list", () => ({ projects: [] }));
}

async function settleTwice() {
  await settle();
  await settle();
}

describe("the example, the tour and settings", () => {
  it("start_my_first_chat_creates_the_first_thread_in_the_chosen_project_and_starts_the_tour", async () => {
    useWorkspaceStore.setState({ capabilities: null, selection: null });
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: false, tourSeen: false },
    };
    installChrome(store);
    const broker = makeBroker("connected");
    installBaseHandlers(broker);
    let createdProject: typeof FIRST_PROJECT | null = null;
    const createdThread = readyThread(FIRST_PROJECT.path);
    broker.handlers.set("setup.status", () => ({
      agents: READY_AGENTS,
      git: true,
      project: createdProject !== null,
      next: createdProject ? null : "project",
    }));
    broker.handlers.set("project.list", () => ({ projects: createdProject ? [createdProject] : [] }));
    broker.handlers.set("project.add_source.commit", () => {
      createdProject = FIRST_PROJECT;
      return { project: FIRST_PROJECT };
    });
    broker.handlers.set("thread.create", () => createdThread);
    broker.handlers.set("thread.list", () => ({ threads: [createdThread] }));

    await mountShell(broker);
    expect(setupPage()?.getAttribute("data-step")).toBe("project");

    await act(async () => {
      (container.querySelector("[data-testid=setup-project-new]") as HTMLButtonElement).click();
    });
    await settle();
    const input = container.querySelector("[data-testid=setup-project-name]") as HTMLInputElement;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    await act(async () => {
      setter?.call(input, "My first project");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => {
      container.querySelector("form")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    });
    await settleTwice();

    expect(setupPage()?.getAttribute("data-step")).toBe("example");
    expect(container.textContent).toContain("Codex can split a big task");
    expect(container.textContent).toContain("This is an example.");
    expect(broker.request.mock.calls.filter(([method]) => method === "thread.create")).toHaveLength(0);

    await act(async () => {
      (container.querySelector("[data-testid=setup-first-chat]") as HTMLButtonElement).click();
    });
    await settleTwice();

    const threadCreates = broker.request.mock.calls.filter(([method]) => method === "thread.create");
    expect(threadCreates).toHaveLength(1);
    expect(threadCreates[0]?.[1]).toMatchObject({ project: FIRST_PROJECT.path });
    expect(setupPage()).toBeNull();
    expect(container.querySelector("[data-testid=tour]")).not.toBeNull();
    expect(container.querySelector("[role=dialog] h2")?.textContent?.trim()).toBe("Write what you want");
  });

  it("the_tour_runs_once", async () => {
    useWorkspaceStore.setState({ capabilities: null, selection: null });
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: false, tourSeen: true },
    };
    installChrome(store);
    const broker = makeBroker("connected");
    installBaseHandlers(broker);
    const createdThread = readyThread(FIRST_PROJECT.path);
    broker.handlers.set("setup.status", () => ({ agents: READY_AGENTS, git: true, project: true, next: null }));
    broker.handlers.set("project.list", () => ({ projects: [FIRST_PROJECT] }));
    broker.handlers.set("thread.create", () => createdThread);
    broker.handlers.set("thread.list", () => ({ threads: [createdThread] }));

    await mountShell(broker);
    expect(setupPage()?.getAttribute("data-step")).toBe("example");
    await act(async () => {
      (container.querySelector("[data-testid=setup-first-chat]") as HTMLButtonElement).click();
    });
    await settleTwice();
    expect(broker.request.mock.calls.filter(([method]) => method === "thread.create")).toHaveLength(1);
    expect(setupPage()).toBeNull();
    expect(container.querySelector("[data-testid=tour]")).toBeNull();
  });

  it("show_the_tour_again_starts_it_from_settings", async () => {
    useWorkspaceStore.setState({ capabilities: null, selection: null });
    window.history.replaceState(null, "", "/?view=threads&thread=thread-1");
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: true, tourSeen: true },
    };
    installChrome(store);
    const broker = makeBroker("connected");
    installBaseHandlers(broker);
    const thread = readyThread(FIRST_PROJECT.path);
    broker.handlers.set("thread.list", () => ({ threads: [thread] }));

    await mountShell(broker);
    expect(setupPage()).toBeNull();

    await act(async () => {
      (container.querySelector("[data-testid=topbar-settings-modal]") as HTMLButtonElement).click();
    });
    await settle();
    const button = container.querySelector("[data-testid=settings-show-tour]") as HTMLButtonElement | null;
    expect(button?.textContent?.trim()).toBe("Show the tour again");
    await act(async () => {
      button?.click();
    });
    await settleTwice();
    expect(container.querySelector("[data-testid=tour]")).not.toBeNull();
    expect(container.querySelector("[role=dialog] h2")?.textContent?.trim()).toBe("Write what you want");
  });

  it("keeps one modal overlay at a time and blocks shell shortcuts behind a modal", async () => {
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    Element.prototype.scrollIntoView = vi.fn();
    useWorkspaceStore.setState({ capabilities: null, selection: null });
    window.history.replaceState(null, "", "/?view=threads&thread=thread-1");
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: true, tourSeen: true },
    };
    installChrome(store);
    const broker = makeBroker("connected");
    installBaseHandlers(broker);
    const thread = readyThread(FIRST_PROJECT.path);
    broker.handlers.set("thread.list", () => ({ threads: [thread] }));

    await mountShell(broker);
    expect(setupPage()).toBeNull();

    await act(async () => {
      (container.querySelector("[data-testid=topbar-settings-modal]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=settings-modal]")).not.toBeNull();

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true, bubbles: true }));
    });
    await settle();
    expect(document.querySelector(".command-dialog")).toBeNull();
    expect(container.querySelector("[data-testid=settings-modal]")).not.toBeNull();

    const threadCreates = () => broker.request.mock.calls.filter((call) => call[0] === "thread.create").length;
    const before = threadCreates();
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "O", ctrlKey: true, shiftKey: true, bubbles: true }));
    });
    await settle();
    expect(threadCreates()).toBe(before);

    await act(async () => {
      (container.querySelector("[data-testid=settings-modal-close]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=settings-modal]")).toBeNull();

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true, bubbles: true }));
    });
    await settle();
    expect(document.querySelector(".command-dialog")).not.toBeNull();
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true, bubbles: true }));
    });
    await settle();
    expect(document.querySelector(".command-dialog")).toBeNull();
  });

  it("opens and closes parts of the workspace with shortcuts, also from a text field", async () => {
    await connectedShell("agents");
    await finishSetupLater();
    const field = container.querySelector<HTMLElement>("input, textarea")!;
    const press = async (key: string, init: KeyboardEventInit = { ctrlKey: true }) => {
      const event = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true, ...init });
      await act(async () => { field.dispatchEvent(event); });
      await settle();
      return event.defaultPrevented;
    };
    const body = () => container.querySelector<HTMLElement>(".ide-body")!.dataset;

    const before = body().threadList;
    expect(await press("b")).toBe(true);
    expect(body().threadList).not.toBe(before);
    await press("b");
    expect(body().threadList).toBe(before);

    await press("j");
    expect(body().inspector).toBe("open");
    expect(container.querySelector("[role=tab][aria-selected=true]")?.textContent).toContain("Terminal");
    await press("j");
    expect(body().inspector).toBe("closed");

    expect(await press("b", { altKey: true })).toBe(false);
    expect(await press("N", { ctrlKey: true, shiftKey: true })).toBe(false);

    await press("/");
    expect(container.querySelector("[data-testid=settings-shortcuts-pane]")).not.toBeNull();
  });

  it("shows a sidebar pin spinner while the thread update is in flight and clears it after a failure", async () => {
    useWorkspaceStore.setState({ capabilities: null, selection: null });
    window.history.replaceState(null, "", "/?view=threads&thread=thread-1");
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: true, tourSeen: true },
    };
    installChrome(store);
    const broker = makeBroker("connected");
    installBaseHandlers(broker);
    const thread = readyThread(FIRST_PROJECT.path);
    broker.handlers.set("thread.list", () => ({ threads: [thread] }));
    let rejectPin: (error: Error) => void = () => undefined;
    broker.handlers.set("thread.update", () => new Promise((_, reject) => {
      rejectPin = reject;
    }));

    await mountShell(broker);
    const pin = container.querySelector(`[data-testid=thread-pin-${thread.thread_id}]`) as HTMLButtonElement;
    expect(pin).not.toBeNull();
    await act(async () => {
      pin.click();
    });
    await settle();
    const pending = container.querySelector(`[data-testid=thread-pin-${thread.thread_id}]`) as HTMLButtonElement;
    expect(pending.disabled).toBe(true);
    expect(pending.querySelector(".spinner")).not.toBeNull();

    await act(async () => {
      rejectPin(new Error("pin denied"));
      await Promise.resolve();
    });
    await settleTwice();
    const settledPin = container.querySelector(`[data-testid=thread-pin-${thread.thread_id}]`) as HTMLButtonElement;
    expect(settledPin.disabled).toBe(false);
    expect(settledPin.querySelector(".spinner")).toBeNull();
  });

  it("system_appearance_follows_the_os_color_scheme_and_explicit_choices_stop_following_it", async () => {
    useWorkspaceStore.setState({ capabilities: null, selection: null });
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: true, tourSeen: true },
      "openbrowser.theme": "system",
    };
    installChrome(store);
    let prefersLight = true;
    const mediaListeners = new Set<() => void>();
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      value: vi.fn().mockImplementation((query: string) => {
        if (query === "(prefers-color-scheme: light)") {
          return {
            get matches() {
              return prefersLight;
            },
            media: query,
            addEventListener: (_: string, listener: () => void) => mediaListeners.add(listener),
            removeEventListener: (_: string, listener: () => void) => mediaListeners.delete(listener),
          };
        }
        return { matches: false, media: query, addEventListener: vi.fn(), removeEventListener: vi.fn() };
      }),
    });
    const broker = makeBroker("connected");
    installBaseHandlers(broker);
    await mountShell(broker);
    expect(document.documentElement.dataset.theme).toBe("light");

    prefersLight = false;
    await act(async () => {
      for (const listener of mediaListeners) listener();
    });
    expect(document.documentElement.dataset.theme).toBe("dark");

    await act(async () => {
      (container.querySelector("[data-testid=topbar-settings-modal]") as HTMLButtonElement).click();
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-appearance]") as HTMLButtonElement).click();
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=settings-theme-light]") as HTMLButtonElement).click();
    });
    await settle();
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(store["openbrowser.theme"]).toBe("light");

    prefersLight = false;
    await act(async () => {
      for (const listener of mediaListeners) listener();
    });
    expect(document.documentElement.dataset.theme).toBe("light");
    delete document.documentElement.dataset.theme;
  });

  it("keeps a theme picked with the button in the top bar when the settings load again", async () => {
    const { broker } = await connectedShell("agents", { later: true });
    broker.handlers.set("settings.get", () => ({ preferences: { theme: "dark" } }));
    const toggle = () => container.querySelector<HTMLButtonElement>("[data-testid=topbar-theme]")!;
    await act(async () => broker.setStatus("connected"));
    await settle();
    const before = document.documentElement.dataset.theme;
    await act(async () => toggle().click());
    await settle();
    const chosen = document.documentElement.dataset.theme;
    expect(chosen).not.toBe(before);
    await act(async () => broker.setStatus("reconnecting"));
    await act(async () => broker.setStatus("connected"));
    await settle();
    await settle();
    expect(document.documentElement.dataset.theme).toBe(chosen);
    delete document.documentElement.dataset.theme;
  });
});
