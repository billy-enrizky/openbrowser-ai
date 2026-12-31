import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, HarnessCapability } from "../lib/protocol";
import { modelsForProfile, selectionForProfile } from "../lib/protocol";
import { AutomationsView, ProjectsView } from "./Views";

function makeBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>, status = "connected"): BrokerClient {
  return {
    status,
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _op: string, params?: Record<string, unknown>) => handler(method, params)),
    onStatus: vi.fn(() => () => undefined),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient;
}

function setNativeValue(el: HTMLInputElement | HTMLTextAreaElement, value: string) {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

function automationRecord(overrides: Record<string, unknown> = {}) {
  return {
    automation_id: "auto-1",
    name: "Nightly audit",
    prompt: "Check the fixture",
    argv: ["printf", "automation-ok"],
    cwd: "/tmp",
    interval_seconds: 60,
    enabled: true,
    created_at_ms: 1,
    last_run_at_ms: null,
    next_run_at_ms: 2,
    ...overrides,
  };
}

describe("Workspace views schema resilience", () => {
  let container: HTMLDivElement;
  let root: Root;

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
  });

  it("renders ProjectsView even when project.head or worktrees are omitted", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "project.list") {
        return {
          projects: [
            {
              id: "default",
              name: "openbrowser",
              path: "/tmp/openbrowser",
              branch: "main",
              dirty: true,
              is_default: true,
            },
          ],
        };
      }
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      return {};
    });

    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} />);
    });

    expect(container.textContent).toContain("Choose a project");
    expect(container.textContent).toContain("openbrowser");
    expect(container.textContent).toContain("0 changed");
    expect(container.querySelector("[data-testid=choose-project-pick-folder]")).not.toBeNull();
    expect(container.querySelector("[data-testid=project-source-validate]")).toBeNull();
  });

  it("supports Choose Project via file manager picker without manual validation", async () => {
    const onSelectProject = vi.fn();
    const broker = makeBroker(async (method, params) => {
      if (method === "project.list") return { projects: [] };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "project.pick_folder") {
        return { cancelled: false, path: "/tmp/picked-repo", name: "picked-repo", is_git_repo: true, branch: "main" };
      }
      if (method === "project.add_source.commit") {
        return {
          project: {
            id: "proj-picked",
            name: String(params?.name ?? "picked-repo"),
            path: String(params?.target ?? "/tmp/picked-repo"),
            branch: "main",
            source_kind: "local_folder",
            worktrees: [],
          },
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} onSelectProject={onSelectProject} />);
    });

    expect(container.textContent).not.toContain("Validate source");

    await act(async () => {
      (container.querySelector("[data-testid=choose-project-pick-folder]") as HTMLButtonElement).click();
    });

    expect((broker.request as any)).toHaveBeenCalledWith("project.pick_folder", expect.any(Object), 3_600_000);
    expect((broker.request as any)).toHaveBeenCalledWith(
      "project.add_source.commit",
      expect.objectContaining({
        source_kind: "local_folder",
        target: "/tmp/picked-repo",
        confirmed: true,
      }),
    );
    expect(onSelectProject).toHaveBeenCalledWith(expect.objectContaining({ path: "/tmp/picked-repo" }));
  });

  it("cascades harness -> profile -> model -> effort cleanly with selectionForProfile", () => {
    const codex: HarnessCapability = {
      id: "codex",
      name: "Codex",
      kind: "local-code-agent",
      profiles: [
        {
          id: "default",
          name: "Default (gateway)",
          model_provider: "gateway",
          env_key: "CODEX_GATEWAY_API_KEY",
          env_key_detected: true,
          default_model: "gpt-6.1-sol",
          default_effort: "low",
          is_default: true,
          models: [
            { id: "gpt-6.1-sol", name: "GPT-6.1 Sol", provider: "codex", efforts: [{ id: "low", name: "Low" }, { id: "high", name: "High" }], image_support: false },
          ],
        },
        {
          id: "litellm-team",
          name: "litellm-team",
          model_provider: "litellm",
          env_key: "LITELLM_API_KEY",
          env_key_detected: true,
          default_model: "team/example-large",
          default_effort: "max",
          is_default: false,
          models: [
            { id: "team/example-large", name: "Example Large", provider: "codex", efforts: [{ id: "high", name: "High" }, { id: "max", name: "Max" }], image_support: false },
            { id: "team/example-small", name: "GLM-5.3", provider: "codex", efforts: [{ id: "medium", name: "Medium" }], image_support: false },
          ],
        },
      ],
      models: [
        { id: "gpt-6.1-sol", name: "GPT-6.1 Sol", provider: "codex", efforts: [{ id: "low", name: "Low" }], image_support: false },
        { id: "team/example-large", name: "Example Large", provider: "codex", efforts: [{ id: "high", name: "High" }, { id: "max", name: "Max" }], image_support: false },
      ],
      permission_modes: [
        { id: "supervised", name: "Read-only", terminal: "cli-read-only" },
        { id: "full-access", name: "Full access", terminal: "no-approval" },
      ],
      supports: { agent_run: true, profiles: true },
      rate_limits: {},
    };

    const defSel = selectionForProfile(codex);
    expect(defSel.profile_id).toBe("default");
    expect(defSel.model_id).toBe("gpt-6.1-sol");
    expect(defSel.effort_id).toBe("low");

    const litellmSel = selectionForProfile(codex, "litellm-team", "full-access");
    expect(litellmSel.profile_id).toBe("litellm-team");
    expect(litellmSel.model_id).toBe("team/example-large");
    expect(litellmSel.effort_id).toBe("max");
    expect(litellmSel.permission_mode).toBe("full-access");

    expect(modelsForProfile(codex, "litellm-team").map((m) => m.id)).toEqual([
      "team/example-large",
      "team/example-small",
    ]);
  });

  it("auto-validates a typed project path and creates the project with no manual validate control", async () => {
    const onSelectProject = vi.fn();
    const broker = makeBroker(async (method, params) => {
      if (method === "project.list") return { projects: [] };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "project.add_source.preview") {
        return {
          source_kind: "new_project",
          target: String(params?.target ?? ""),
          resolved_path: String(params?.target ?? ""),
          name: "e2e-typed-project",
          valid: true,
          will_create: true,
          exists: false,
          prerequisites: [],
          requires_confirmation: false,
        };
      }
      if (method === "project.add_source.commit") {
        return {
          project: {
            id: "proj-typed",
            name: "e2e-typed-project",
            path: String(params?.target ?? ""),
            branch: "main",
            source_kind: "new_project",
            worktrees: [],
          },
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} onSelectProject={onSelectProject} />);
    });

    expect(container.textContent).not.toContain("Validate source");
    const input = container.querySelector("[data-testid=choose-project-input]") as HTMLInputElement;
    expect(input).not.toBeNull();
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    await act(async () => {
      setter?.call(input, "/tmp/e2e-typed-project");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 320));
    });
    expect(broker.request).toHaveBeenCalledWith("project.add_source.preview", {
      source_kind: "auto",
      target: "/tmp/e2e-typed-project",
    });
    const preview = container.querySelector("[data-testid=choose-project-preview]");
    expect(preview?.textContent).toContain("/tmp/e2e-typed-project");
    expect(container.textContent).toContain("Will create new project folder");

    await act(async () => {
      (container.querySelector("[data-testid=choose-project-submit]") as HTMLButtonElement).click();
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 40));
    });
    expect(broker.request).toHaveBeenCalledWith(
      "project.add_source.commit",
      expect.objectContaining({
        source_kind: "new_project",
        target: "/tmp/e2e-typed-project",
        confirmed: true,
      }),
    );
    expect(onSelectProject).toHaveBeenCalledWith(expect.objectContaining({ path: "/tmp/e2e-typed-project" }));
  });

  it("renders AutomationsView with an inline load error and Retry that preserves the loaded automations", async () => {
    let attempts = 0;
    const broker = makeBroker(async (method) => {
      if (method === "automation.list") {
        attempts += 1;
        if (attempts === 1) return { automations: [automationRecord()] };
        if (attempts === 2) throw new Error("automation.list unavailable");
        return { automations: [] };
      }
      return {};
    });

    await act(async () => {
      root.render(<AutomationsView broker={broker} />);
    });
    await settle();
    expect(container.textContent).toContain("Nightly audit");

    await act(async () => {
      (container.querySelector("[data-testid=automations-refresh]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")?.textContent).toContain("automation.list unavailable");
    expect(container.querySelector("[data-testid=automations-retry]")).not.toBeNull();
    expect(container.textContent).toContain("Nightly audit");

    await act(async () => {
      (container.querySelector("[data-testid=automations-retry]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")).toBeNull();
    expect(container.textContent).toContain("No automations");
  });

  it("shows the AutomationsView disconnected state and an inline error after Refresh", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "automation.list") throw new Error("Broker is not connected.");
      return {};
    }, "disconnected");

    await act(async () => {
      root.render(<AutomationsView broker={broker} />);
    });
    await settle();
    expect(container.textContent).toContain("Connect the runtime to load automations");
    expect(broker.request).not.toHaveBeenCalled();

    await act(async () => {
      (container.querySelector("[data-testid=automations-refresh]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")?.textContent?.toLowerCase()).toContain("not connected");
    expect(container.querySelector("[data-testid=automations-retry]")).not.toBeNull();
    expect(broker.request).toHaveBeenCalledWith("automation.list");
  });

  it("keeps the form draft and shows a dismissible inline action error when automation create fails", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "automation.list") return { automations: [] };
      if (method === "automation.create") throw new Error("interval must be at least 5 seconds");
      return {};
    });

    await act(async () => {
      root.render(<AutomationsView broker={broker} />);
    });
    await settle();

    await act(async () => {
      setNativeValue(container.querySelector("#automation-name") as HTMLInputElement, "Nightly audit");
    });
    const createButton = [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === "Create automation") as HTMLButtonElement;
    await act(async () => {
      createButton.click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")?.textContent).toContain("interval must be at least 5 seconds");
    expect(container.querySelector("[data-testid=automations-error-dismiss]")).not.toBeNull();
    expect((container.querySelector("#automation-name") as HTMLInputElement).value).toBe("Nightly audit");

    await act(async () => {
      (container.querySelector("[data-testid=automations-error-dismiss]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=automations-error]")).toBeNull();
  });

  it("shows an inline action error and keeps the card when automation delete fails", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "automation.list") return { automations: [automationRecord()] };
      if (method === "automation.delete") throw new Error("automation.delete unavailable");
      return {};
    });

    await act(async () => {
      root.render(<AutomationsView broker={broker} />);
    });
    await settle();
    const deleteButton = [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === "Delete") as HTMLButtonElement;
    await act(async () => {
      deleteButton.click();
    });
    await settle();
    expect(container.querySelector("[data-testid=automations-error]")?.textContent).toContain("automation.delete unavailable");
    expect(container.querySelector("[data-testid=automations-error-dismiss]")).not.toBeNull();
    expect(container.textContent).toContain("Nightly audit");
  });

  it("shows a spinner on AutomationsView refresh while the list request is pending", async () => {
    let release!: () => void;
    let calls = 0;
    const broker = makeBroker(async (method) => {
      if (method === "automation.list") {
        calls += 1;
        if (calls === 1) return { automations: [automationRecord()] };
        await new Promise<void>((resolve) => { release = resolve; });
        return { automations: [automationRecord()] };
      }
      return {};
    });
    await act(async () => {
      root.render(<AutomationsView broker={broker} />);
    });
    await settle();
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
    expect(refresh.disabled).toBe(false);
    expect(refresh.querySelector(".spinner")).toBeNull();
  });

  it("shows the ProjectsView disconnected state instead of an empty project list", async () => {
    const broker = makeBroker(async () => ({}), "disconnected");
    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} />);
    });
    await settle();
    expect(container.textContent).toContain("Connect the runtime to load projects");
    expect(container.textContent).not.toContain("No projects yet");
  });

});
