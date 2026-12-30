import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, HarnessCapability } from "../lib/protocol";
import { modelsForProfile, selectionForProfile } from "../lib/protocol";
import { ActivityRail } from "./ActivityRail";
import { AutomationsView, ConnectorsView, ImportsView, ProjectsView, SearchView, SettingsView, SkillsView } from "./Views";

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

  it("removes Home from ActivityRail and supports Choose Project via file manager picker without manual validation", async () => {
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
      root.render(
        <>
          <ActivityRail active="projects" onChange={vi.fn()} />
          <ProjectsView broker={broker} onOpenProject={vi.fn()} onSelectProject={onSelectProject} />
        </>,
      );
    });

    expect(container.querySelector('[data-view="home"]')).toBeNull();
    expect(container.querySelector('[data-view="projects"]')).toBeNull();
    expect(container.querySelector('[data-view="threads"]')).not.toBeNull();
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

  it("renders SkillsView with minimal Rust inventory lacking targets or path", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "skills.inventory") {
        return {
          source_root: "/tmp/skills",
          target_roots: ["/tmp/.codex/skills"],
          skills: [{ name: "setup", source_path: "/tmp/skills/setup", frontmatter_valid: true }],
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<SkillsView broker={broker} />);
    });

    expect(container.textContent).toContain("OpenBrowser CLI and MCP skills");
    expect(container.textContent).toContain("/tmp/.codex/skills");
    expect(container.textContent).toContain("setup/SKILL.md");
  });

  it("renders SearchView cleanly when projects and skills keys are omitted", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "search.query") return { threads: [] };
      return {};
    });

    await act(async () => {
      root.render(<SearchView broker={broker} query="demo" onQueryChange={vi.fn()} onOpenThread={vi.fn()} />);
    });

    expect(container.textContent).toContain("No results");
  });

  it("renders ImportsView when a reply has only some fields", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "imports.discover") {
        return {
          harnesses: [{ id: "codex", name: "codex", installed: true, enabled: true, session_files: 3 }],
        };
      }
      if (method === "imports.status") return { auto_import: false };
      if (method === "imports.sessions") return { sessions: [] };
      return {};
    });

    await act(async () => {
      root.render(<ImportsView broker={broker} />);
    });

    expect(container.textContent).toContain("codex");
    expect(container.textContent).toContain("3 sessions");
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

  it("shows an inline load error with Retry in SkillsView and recovers the inventory", async () => {
    let attempts = 0;
    const broker = makeBroker(async (method) => {
      if (method === "skills.inventory") {
        attempts += 1;
        if (attempts === 1) throw new Error("skills.inventory unavailable");
        return { source_root: "/tmp/skills", skills: [{ name: "setup", source_path: "/tmp/skills/setup", frontmatter_valid: true }] };
      }
      return {};
    });

    await act(async () => {
      root.render(<SkillsView broker={broker} />);
    });
    await settle();
    expect(container.querySelector("[data-testid=skills-error]")?.textContent).toContain("skills.inventory unavailable");
    await act(async () => {
      (container.querySelector("[data-testid=skills-retry]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=skills-error]")).toBeNull();
    expect(container.textContent).toContain("setup/SKILL.md");
  });

  it("shows the SkillsView disconnected empty state without calling the broker", async () => {
    const broker = makeBroker(async () => ({}), "disconnected");

    await act(async () => {
      root.render(<SkillsView broker={broker} />);
    });
    await settle();
    expect(container.textContent).toContain("Connect the runtime to load skill inventory");
    expect(broker.request).not.toHaveBeenCalled();
  });

  it("shows a dismissible inline action error when skill install fails and keeps the inventory", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "skills.inventory") {
        return { source_root: "/tmp/skills", skills: [{ name: "setup", source_path: "/tmp/skills/setup", frontmatter_valid: true }] };
      }
      if (method === "skills.install") throw new Error("skill installation failed");
      return {};
    });

    await act(async () => {
      root.render(<SkillsView broker={broker} />);
    });
    await settle();
    const installButton = [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === "Install or refresh") as HTMLButtonElement;
    expect(installButton.disabled).toBe(false);
    await act(async () => {
      installButton.click();
    });
    await settle();
    expect(container.querySelector("[data-testid=skills-error]")?.textContent).toContain("skill installation failed");
    expect(container.querySelector("[data-testid=skills-error-dismiss]")).not.toBeNull();
    expect(container.textContent).toContain("setup/SKILL.md");
    await act(async () => {
      (container.querySelector("[data-testid=skills-error-dismiss]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=skills-error]")).toBeNull();
  });

  it("shows an inline load error with Retry in ConnectorsView and keeps the loaded connectors", async () => {
    let attempts = 0;
    const connector = { id: "github", name: "GitHub", auth: "api_key", configured: true, verified: true, config: {} };
    const broker = makeBroker(async (method) => {
      if (method === "connector.list") {
        attempts += 1;
        if (attempts === 1) return { connectors: [connector] };
        if (attempts === 2) throw new Error("connector.list unavailable");
        return { connectors: [] };
      }
      return {};
    });

    await act(async () => {
      root.render(<ConnectorsView broker={broker} />);
    });
    await settle();
    expect(container.textContent).toContain("GitHub");

    await act(async () => {
      (container.querySelector("[data-testid=connectors-refresh]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=connectors-error]")?.textContent).toContain("connector.list unavailable");
    expect(container.querySelector("[data-testid=connectors-retry]")).not.toBeNull();
    expect(container.textContent).toContain("GitHub");

    await act(async () => {
      (container.querySelector("[data-testid=connectors-retry]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=connectors-error]")).toBeNull();
    expect(container.textContent).toContain("No connectors");
  });

  it("says the key was not saved when GitHub cannot check it, and keeps the typed key", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "connector.list") return { connectors: [] };
      if (method === "connector.configure") {
        return { connector_id: "github", configured: false, verified: false, retryable: true, error: "GitHub returned 500" };
      }
      return {};
    });
    await act(async () => {
      root.render(<ConnectorsView broker={broker} />);
    });
    await settle();
    const field = container.querySelector("#connector-secret") as HTMLInputElement;
    await act(async () => setNativeValue(field, "typed-key"));
    const save = [...container.querySelectorAll("button")].find((button) => button.textContent?.includes("Save connector"));
    await act(async () => save?.click());
    await settle();
    expect(container.querySelector("[data-testid=connectors-error]")?.textContent).toContain("Your key was not saved. GitHub returned 500.");
    expect(field.value).toBe("typed-key");
  });

  it("reports a webhook that answered with an error status", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "connector.list") return { connectors: [{ id: "webhooks", name: "Webhooks", auth: "webhook", configured: true, verified: false, config: {} }] };
      if (method === "connector.test_webhook") return { delivered: false, status: 302 };
      return {};
    });
    await act(async () => {
      root.render(<ConnectorsView broker={broker} />);
    });
    await settle();
    const select = container.querySelector("#connector-id") as HTMLSelectElement;
    await act(async () => {
      select.value = "webhooks";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    const send = [...container.querySelectorAll("button")].find((button) => button.textContent?.includes("Send test"));
    await act(async () => send?.click());
    await settle();
    expect(container.querySelector("[data-testid=connectors-error]")?.textContent).toContain("The webhook answered with status 302.");
  });

  it("shows the ConnectorsView disconnected state and an inline error after Refresh", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "connector.list") throw new Error("Broker is not connected.");
      return {};
    }, "disconnected");

    await act(async () => {
      root.render(<ConnectorsView broker={broker} />);
    });
    await settle();
    expect(container.textContent).toContain("Connect the runtime to load connectors");
    expect(broker.request).not.toHaveBeenCalled();

    await act(async () => {
      (container.querySelector("[data-testid=connectors-refresh]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=connectors-error]")?.textContent?.toLowerCase()).toContain("not connected");
    expect(container.querySelector("[data-testid=connectors-retry]")).not.toBeNull();
  });

  it("shows a dismissible inline action error when connector save fails and keeps the secret draft", async () => {
    const connector = { id: "github", name: "GitHub", auth: "api_key", configured: false, verified: false, config: {} };
    const broker = makeBroker(async (method) => {
      if (method === "connector.list") return { connectors: [connector] };
      if (method === "connector.configure") throw new Error("invalid GitHub token");
      return {};
    });

    await act(async () => {
      root.render(<ConnectorsView broker={broker} />);
    });
    await settle();
    await act(async () => {
      setNativeValue(container.querySelector("#connector-secret") as HTMLInputElement, "ghp_bad_token");
    });
    const saveButton = [...container.querySelectorAll("button")].find((item) => item.textContent?.trim() === "Save connector") as HTMLButtonElement;
    expect(saveButton.disabled).toBe(false);
    await act(async () => {
      saveButton.click();
    });
    await settle();
    expect(container.querySelector("[data-testid=connectors-error]")?.textContent).toContain("invalid GitHub token");
    expect(container.querySelector("[data-testid=connectors-error-dismiss]")).not.toBeNull();
    expect((container.querySelector("#connector-secret") as HTMLInputElement).value).toBe("ghp_bad_token");
    await act(async () => {
      (container.querySelector("[data-testid=connectors-error-dismiss]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=connectors-error]")).toBeNull();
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

  it("shows the SearchView disconnected state and an inline error with Retry after a failed search", async () => {
    let fail = true;
    const broker = makeBroker(async (method) => {
      if (method === "search.query") {
        if (fail) {
          fail = false;
          throw new Error("Broker is not connected.");
        }
        return { threads: [{ thread_id: "thread-1", title: "Safari checkout", branch: "main", project: "repo" }], projects: [], skills: [] };
      }
      return {};
    }, "disconnected");

    await act(async () => {
      root.render(<SearchView broker={broker} query="Safari" onQueryChange={vi.fn()} onOpenThread={vi.fn()} />);
    });
    await settle();
    expect(container.textContent).toContain("Connect the runtime to search");
    expect(broker.request).not.toHaveBeenCalled();

    const searchButton = container.querySelector(".search-bar button") as HTMLButtonElement;
    await act(async () => {
      searchButton.click();
    });
    await settle();
    expect(container.querySelector("[data-testid=search-error]")?.textContent?.toLowerCase()).toContain("not connected");
    expect(container.textContent).not.toContain("No results");

    await act(async () => {
      (container.querySelector("[data-testid=search-retry]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=search-error]")).toBeNull();
    expect(container.textContent).toContain("Safari checkout");
  });

  it("keeps the newest SearchView reply when an earlier search settles last", async () => {
    const resolvers: Record<string, (value: any) => void> = {};
    const broker = makeBroker(async (method, params) => {
      if (method === "search.query") {
        return await new Promise((resolve) => {
          resolvers[String(params?.query)] = resolve;
        });
      }
      return {};
    });

    function Harness() {
      const [query, setQuery] = useState("");
      return <SearchView broker={broker} query={query} onQueryChange={setQuery} onOpenThread={vi.fn()} />;
    }

    await act(async () => {
      root.render(<Harness />);
    });
    await settle();
    const input = container.querySelector('[aria-label="Global search"]') as HTMLInputElement;
    const pressEnter = async () => {
      await act(async () => {
        input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      });
      await settle();
    };
    await act(async () => {
      setNativeValue(input, "first");
    });
    await pressEnter();
    await act(async () => {
      setNativeValue(input, "second");
    });
    await pressEnter();
    await act(async () => {
      resolvers["second"]({ threads: [{ thread_id: "t2", title: "Second result", branch: "main", project: "repo" }], projects: [], skills: [] });
    });
    await settle();
    await act(async () => {
      resolvers["first"]({ threads: [{ thread_id: "t1", title: "First result", branch: "main", project: "repo" }], projects: [], skills: [] });
    });
    await settle();
    expect(container.textContent).toContain("Second result");
    expect(container.textContent).not.toContain("First result");
  });

  it("shows the SettingsView runtime settings empty state instead of null while disconnected", async () => {
    const broker = makeBroker(async () => ({}), "disconnected");
    await act(async () => {
      root.render(<SettingsView broker={broker} theme="dark" setTheme={vi.fn()} />);
    });
    await settle();
    expect(container.textContent).toContain("Connect the runtime to load runtime settings");
    expect(container.querySelector("pre.receipt-inline")).toBeNull();
  });

  it("shows a SettingsView runtime error with Retry and then the runtime settings receipt", async () => {
    let fail = true;
    const broker = makeBroker(async (method) => {
      if (method === "settings.get") {
        if (fail) {
          fail = false;
          throw new Error("settings.get unavailable");
        }
        return { theme: "dark", synced: true };
      }
      return {};
    });

    await act(async () => {
      root.render(<SettingsView broker={broker} theme="dark" setTheme={vi.fn()} />);
    });
    await settle();
    expect(container.querySelector("[data-testid=settings-runtime-error]")?.textContent).toContain("settings.get unavailable");
    expect(container.querySelector("pre.receipt-inline")).toBeNull();
    await act(async () => {
      (container.querySelector("[data-testid=settings-runtime-retry]") as HTMLButtonElement).click();
    });
    await settle();
    expect(container.querySelector("[data-testid=settings-runtime-error]")).toBeNull();
    expect(container.querySelector("pre.receipt-inline")?.textContent).toContain('"synced": true');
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

  it("shows the ImportsView disconnected state instead of an empty agent list", async () => {
    const broker = makeBroker(async () => ({}), "disconnected");
    await act(async () => {
      root.render(<ImportsView broker={broker} />);
    });
    await settle();
    expect(container.textContent).toContain("Connect the runtime to load local sessions");
    expect(container.textContent).not.toContain("No supported agents found");
  });
});
