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
  return Object.assign(broker, { handlers });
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

function railButton(view: string) {
  return container.querySelector(`.activity-rail [data-view="${view}"]`) as HTMLButtonElement | null;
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
  it("shows the setup page on the threads view and keeps all 14 rail icons", async () => {
    await connectedShell("agents");
    const page = setupPage();
    expect(page).not.toBeNull();
    expect(page?.getAttribute("data-step")).toBe("agents");
    expect(container.querySelectorAll(".activity-rail [data-view]")).toHaveLength(14);
    expect(container.querySelector(".topbar")).toBeNull();
  });

  it("an_icon_opens_its_page_and_new_thread_returns_to_the_step", async () => {
    await connectedShell("agents");
    expect(setupPage()?.getAttribute("data-step")).toBe("agents");

    await act(async () => {
      railButton("projects")?.click();
    });
    await settle();
    expect(setupPage()).toBeNull();
    expect(container.querySelector("[data-testid=choose-project-view]")).not.toBeNull();

    await act(async () => {
      buttonWithText("New thread")?.click();
    });
    await settle();
    expect(setupPage()?.getAttribute("data-step")).toBe("agents");
  });

  it("new_thread_send_choose_folder_and_the_shortcut_open_the_unfinished_step", async () => {
    for (const next of ["agents", "sign_in", "project"] as const) {
      const { broker } = await connectedShell(next);
      expect(setupPage()?.getAttribute("data-step")).toBe(next);

      // New thread from another page returns to the step.
      await act(async () => {
        railButton("projects")?.click();
      });
      await settle();
      await act(async () => {
        buttonWithText("New thread")?.click();
      });
      await settle();
      expect(setupPage()?.getAttribute("data-step")).toBe(next);

      // The New thread shortcut returns to the step.
      await act(async () => {
        railButton("projects")?.click();
      });
      await settle();
      await act(async () => {
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "N", ctrlKey: true, shiftKey: true, bubbles: true }));
      });
      await settle();
      expect(setupPage()?.getAttribute("data-step")).toBe(next);

      // Finish later shows the reminder; Send returns to the step.
      await act(async () => {
        (container.querySelector("[data-testid=setup-finish-later]") as HTMLButtonElement | null)?.click();
      });
      await settle();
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

  it("choose_a_folder_opens_the_unfinished_step_when_the_runtime_is_missing", async () => {
    const store: Record<string, unknown> = {
      "openbrowser.setup": { started: true, later: false, finished: false, tourSeen: false },
    };
    installChrome(store);
    const broker = makeBroker("disconnected");
    broker.handlers.set("thread.list", () => ({ threads: [] }));
    broker.handlers.set("project.list", () => ({ projects: [] }));
    await mountShell(broker);
    expect(setupPage()?.getAttribute("data-step")).toBe("install");

    await act(async () => {
      railButton("projects")?.click();
    });
    await settle();
    expect(setupPage()).toBeNull();

    await act(async () => {
      (container.querySelector("[data-testid=choose-project-pick-folder]") as HTMLButtonElement | null)?.click();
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
});
