import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient, HarnessCapability } from "../lib/protocol";
import { modelsForProfile, selectionForProfile } from "../lib/protocol";
import { ImportsView, ProjectsView, SearchView, SkillsView } from "./Views";

function makeBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>): BrokerClient {
  return {
    status: "connected",
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _op: string, params?: Record<string, unknown>) => handler(method, params)),
    onStatus: vi.fn(() => () => undefined),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient;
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

    expect(container.textContent).toContain("Projects and worktrees");
    expect(container.textContent).toContain("openbrowser");
    expect(container.textContent).toContain("0 changed");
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

  it("renders ImportsView cleanly with Rust discover payload fields", async () => {
    const broker = makeBroker(async (method) => {
      if (method === "imports.discover") {
        return {
          harnesses: [{ harness_id: "codex", root: "/tmp/.codex", detected: true, enabled: true, imported_count: 3 }],
        };
      }
      if (method === "imports.status") return { auto_import: false };
      if (method === "imports.sessions") return { sessions: [] };
      return {};
    });

    await act(async () => {
      root.render(<ImportsView broker={broker} onOpenThread={vi.fn()} onRefreshThreads={vi.fn()} />);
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
          name: "Default (ica)",
          model_provider: "ica",
          env_key: "CODEX_ICA_API_KEY",
          env_key_detected: true,
          default_model: "gpt-6.1-sol",
          default_effort: "low",
          is_default: true,
          models: [
            { id: "gpt-6.1-sol", name: "GPT-6.1 Sol", provider: "codex", efforts: [{ id: "low", name: "Low" }, { id: "high", name: "High" }], image_support: false },
          ],
        },
        {
          id: "litellm-ergo",
          name: "litellm-ergo",
          model_provider: "litellm",
          env_key: "LITELLM_API_KEY",
          env_key_detected: true,
          default_model: "rits/Amazon-FMR/Ergo",
          default_effort: "max",
          is_default: false,
          models: [
            { id: "rits/Amazon-FMR/Ergo", name: "Ergo", provider: "codex", efforts: [{ id: "high", name: "High" }, { id: "max", name: "Max" }], image_support: false },
            { id: "rits/zai-org/glm-5-3", name: "GLM-5.3", provider: "codex", efforts: [{ id: "medium", name: "Medium" }], image_support: false },
          ],
        },
      ],
      models: [
        { id: "gpt-6.1-sol", name: "GPT-6.1 Sol", provider: "codex", efforts: [{ id: "low", name: "Low" }], image_support: false },
        { id: "rits/Amazon-FMR/Ergo", name: "Ergo", provider: "codex", efforts: [{ id: "high", name: "High" }, { id: "max", name: "Max" }], image_support: false },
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

    const litellmSel = selectionForProfile(codex, "litellm-ergo", "full-access");
    expect(litellmSel.profile_id).toBe("litellm-ergo");
    expect(litellmSel.model_id).toBe("rits/Amazon-FMR/Ergo");
    expect(litellmSel.effort_id).toBe("max");
    expect(litellmSel.permission_mode).toBe("full-access");

    expect(modelsForProfile(codex, "litellm-ergo").map((m) => m.id)).toEqual([
      "rits/Amazon-FMR/Ergo",
      "rits/zai-org/glm-5-3",
    ]);
  });
});
