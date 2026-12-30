import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import type { Project } from "../lib/workspace-types";
import { NewThreadModal } from "./NewThreadModal";

function makeBroker(handler: (method: string, params?: Record<string, unknown>) => unknown): BrokerClient {
  return {
    status: "connected",
    request: vi.fn(async (method: string, params?: Record<string, unknown>) => handler(method, params)),
    requestWithOperation: vi.fn(async (method: string, _op: string, params?: Record<string, unknown>) => handler(method, params)),
    onStatus: vi.fn(() => () => undefined),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient;
}

function setSelect(el: HTMLSelectElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function setInput(el: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 20) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const WORKTREE = {
  id: "wt-1",
  slug: "fix-auth",
  path: "/tmp/alpha-fix-auth",
  branch: "agent/fix-auth",
  owned: true,
  pushed: false,
  pr_url: null,
  created_at_ms: 1,
};

const PROJECT: Project = {
  id: "p1",
  name: "Alpha",
  path: "/tmp/alpha",
  branch: "main",
  head: "abc123",
  dirty: false,
  changed_files: 0,
  is_default: true,
  worktrees: [WORKTREE],
};

describe("NewThreadModal", () => {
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

  async function renderModal(overrides: Partial<Parameters<typeof NewThreadModal>[0]> = {}) {
    const onClose = vi.fn();
    const onProjectsChanged = vi.fn();
    const onStart = vi.fn(async () => undefined);
    await act(async () => {
      root.render(
        <NewThreadModal
          open
          onClose={onClose}
          broker={makeBroker(() => ({ projects: [PROJECT] }))}
          onProjectsChanged={onProjectsChanged}
          onStart={onStart}
          {...overrides}
        />,
      );
    });
    await settle();
    return { onClose, onProjectsChanged, onStart };
  }

  it("lists projects and worktrees and starts a thread with the chosen worktree", async () => {
    const { onStart, onClose } = await renderModal();
    const projectSelect = container.querySelector("[data-testid=new-thread-project-select]") as HTMLSelectElement;
    expect(projectSelect).not.toBeNull();
    expect(projectSelect.value).toBe("p1");
    const worktreeSelect = container.querySelector("[data-testid=new-thread-worktree-select]") as HTMLSelectElement;
    expect([...worktreeSelect.options].map((option) => option.textContent)).toEqual([
      "Project root · main",
      "fix-auth · agent/fix-auth",
    ]);
    await act(async () => {
      setSelect(worktreeSelect, "wt-1");
    });
    await act(async () => {
      (container.querySelector("[data-testid=new-thread-start]") as HTMLButtonElement).click();
    });
    await settle();
    expect(onStart).toHaveBeenCalledWith(PROJECT, WORKTREE);
    expect(onClose).toHaveBeenCalled();
  });

  it("creates a project from the modal when the workspace has none", async () => {
    let projects: Project[] = [];
    const broker = makeBroker((method, params) => {
      if (method === "project.list") return { projects };
      if (method === "project.add_source.preview") {
        return { valid: true, source_kind: "new_project", resolved_path: String(params?.target ?? ""), will_create: true, name: "fresh-app", target: params?.target };
      }
      if (method === "project.add_source.commit") {
        const added: Project = {
          id: "p2",
          name: "fresh-app",
          path: "/tmp/fresh-app",
          branch: "main",
          head: "",
          dirty: false,
          changed_files: 0,
          is_default: false,
          worktrees: [],
        };
        projects = [added];
        return { project: added };
      }
      return {};
    });
    const onStart = vi.fn(async () => undefined);
    await act(async () => {
      root.render(<NewThreadModal open onClose={vi.fn()} broker={broker} onStart={onStart} />);
    });
    await settle();
    expect(container.querySelector("[data-testid=new-thread-project-form]")).not.toBeNull();
    const input = container.querySelector("[data-testid=new-thread-project-input]") as HTMLInputElement;
    await act(async () => {
      setInput(input, "fresh-app");
    });
    await settle(220);
    expect(container.querySelector("[data-testid=new-thread-project-preview]")?.textContent).toContain("fresh-app");
    await act(async () => {
      (container.querySelector("[data-testid=new-thread-create-project]") as HTMLButtonElement).click();
    });
    await settle();
    const projectSelect = container.querySelector("[data-testid=new-thread-project-select]") as HTMLSelectElement;
    expect(projectSelect.value).toBe("p2");
    await act(async () => {
      (container.querySelector("[data-testid=new-thread-start]") as HTMLButtonElement).click();
    });
    await settle();
    expect(onStart).toHaveBeenCalledWith(expect.objectContaining({ id: "p2" }), null);
  });

  it("creates a worktree inside the modal and selects it", async () => {
    let listed: Project[] = [{ ...PROJECT, worktrees: [] }];
    let created = false;
    const broker = makeBroker((method, params) => {
      if (method === "project.list") return { projects: listed };
      if (method === "worktree.create") {
        created = true;
        expect(params).toMatchObject({ name: "fix-auth", branch: "agent/fix-auth", base: "HEAD", project_id: "p1" });
        listed = [PROJECT];
        return { worktree: WORKTREE };
      }
      return {};
    });
    const onStart = vi.fn(async () => undefined);
    await act(async () => {
      root.render(<NewThreadModal open onClose={vi.fn()} broker={broker} initialProjectId="p1" onStart={onStart} />);
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=new-thread-toggle-worktree]") as HTMLButtonElement).click();
    });
    await act(async () => {
      setInput(container.querySelector("[data-testid=new-thread-worktree-name]") as HTMLInputElement, "fix-auth");
      setInput(container.querySelector("[data-testid=new-thread-worktree-branch]") as HTMLInputElement, "agent/fix-auth");
    });
    await act(async () => {
      (container.querySelector("[data-testid=new-thread-create-worktree]") as HTMLButtonElement).click();
    });
    await settle();
    expect(created).toBe(true);
    const worktreeSelect = container.querySelector("[data-testid=new-thread-worktree-select]") as HTMLSelectElement;
    expect(worktreeSelect.value).toBe("wt-1");
    await act(async () => {
      (container.querySelector("[data-testid=new-thread-start]") as HTMLButtonElement).click();
    });
    await settle();
    expect(onStart).toHaveBeenCalledWith(PROJECT, WORKTREE);
  });

  it("closes on Escape", async () => {
    const onClose = vi.fn();
    await renderModal({ onClose });
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(onClose).toHaveBeenCalled();
  });
});
