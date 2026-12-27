import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import type { Project, Worktree } from "../lib/workspace-types";
import { ProjectsView } from "./Views";

function makeBroker(
  handler: (method: string, params?: Record<string, unknown>) => unknown,
  status = "connected",
): BrokerClient {
  return {
    status,
    request: vi.fn(async (method: string, params?: Record<string, unknown>) => handler(method, params)),
    requestWithOperation: vi.fn(async (method: string, _op: string, params?: Record<string, unknown>) => handler(method, params)),
    onStatus: vi.fn(() => () => undefined),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient;
}

async function settle(ms = 15) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

function wt(overrides: Partial<Worktree> = {}): Worktree {
  return {
    id: "wt-1",
    slug: "task-one",
    path: "/tmp/sample-project/.worktrees/task-one",
    branch: "agent/task-one",
    owned: true,
    pushed: false,
    pr_url: null,
    created_at_ms: 1,
    available: true,
    detached: false,
    head: "1111111111111111111111111111111111111111",
    dirty: false,
    changed_files: 0,
    has_upstream: false,
    ahead: 0,
    behind: 0,
    status_error: null,
    ...overrides,
  };
}

function projectWith(worktrees: Worktree[]): Project {
  return {
    id: "proj-1",
    name: "sample-project",
    path: "/tmp/sample-project",
    branch: "main",
    head: "abcdef1234567890",
    dirty: false,
    changed_files: 0,
    is_default: false,
    worktrees,
  };
}

function projectBroker(project: Project, extra?: (method: string, params?: Record<string, unknown>) => unknown) {
  let listCalls = 0;
  const broker = makeBroker((method, params) => {
    if (method === "project.list") {
      listCalls += 1;
      return { projects: [project] };
    }
    if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
    return extra ? extra(method, params) : {};
  });
  return { broker, listCalls: () => listCalls };
}

describe("WorktreeCard", () => {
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
    document.querySelectorAll(".worktree-menu").forEach((node) => node.remove());
  });

  it("defaults dirty cards expanded and clean cards collapsed with branch, ahead, behind, and change state", async () => {
    const dirty = wt({
      dirty: true,
      changed_files: 3,
      has_upstream: true,
      ahead: 2,
      behind: 1,
      pushed: true,
      pr_url: "https://example.test/pr/2",
    });
    const clean = wt({
      id: "wt-2",
      slug: "task-two",
      path: "/tmp/sample-project/.worktrees/task-two",
      branch: "agent/task-two",
      dirty: false,
      changed_files: 0,
    });
    const { broker } = projectBroker(projectWith([dirty, clean]));
    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} />);
    });
    await settle();

    const dirtyToggle = container.querySelector("[data-testid=worktree-toggle-task-one]") as HTMLButtonElement;
    const cleanToggle = container.querySelector("[data-testid=worktree-toggle-task-two]") as HTMLButtonElement;
    expect(dirtyToggle.getAttribute("aria-expanded")).toBe("true");
    expect(cleanToggle.getAttribute("aria-expanded")).toBe("false");
    expect(container.querySelector("[data-testid=worktree-diff-task-one]")).not.toBeNull();
    expect(container.querySelector("[data-testid=worktree-diff-task-two]")).toBeNull();

    const cardText = container.querySelector("[data-testid=worktree-card-task-one]")?.textContent ?? "";
    expect(cardText).toContain("sample-project");
    expect(cardText).toContain("task-one");
    expect(cardText).toContain("agent/task-one");
    expect(cardText).toContain("Pushed");
    expect(container.querySelector("[data-testid=worktree-ahead]")?.textContent).toContain("2");
    expect(container.querySelector("[data-testid=worktree-behind]")?.textContent).toContain("1");
    expect(container.querySelector("[data-testid=worktree-ahead]")?.getAttribute("aria-label")).toContain("ahead");
    const cleanText = container.querySelector("[data-testid=worktree-card-task-two]")?.textContent ?? "";
    expect(cleanText).toContain("Not pushed");
    expect(cleanText).toContain("agent/task-two");
    expect(container.querySelector("[data-testid=worktree-card-task-one] a[href=\"https://example.test/pr/2\"]")).not.toBeNull();
  });

  it("preserves a user collapse across a status refresh and shows the collapsed change count", async () => {
    const dirty = wt({ dirty: true, changed_files: 3, has_upstream: true, ahead: 1 });
    const { broker, listCalls } = projectBroker(projectWith([dirty]));
    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} />);
    });
    await settle();
    const toggle = container.querySelector("[data-testid=worktree-toggle-task-one]") as HTMLButtonElement;
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    await act(async () => {
      toggle.click();
    });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(container.querySelector("[data-testid=worktree-diff-task-one]")).toBeNull();
    expect(container.querySelector("[data-testid=worktree-change-count]")?.textContent).toContain("3 changes");

    const callsBefore = listCalls();
    const refresh = [...container.querySelectorAll("button")].find((button) => button.textContent?.trim() === "Refresh") as HTMLButtonElement;
    await act(async () => {
      refresh.click();
    });
    await settle();
    expect(listCalls()).toBeGreaterThan(callsBefore);
    expect((container.querySelector("[data-testid=worktree-toggle-task-one]") as HTMLButtonElement).getAttribute("aria-expanded")).toBe("false");
  });

  it("renders Detached HEAD and an Unavailable state with retry", async () => {
    const detached = wt({ id: "wt-d", slug: "detached-wt", branch: "agent/detached", detached: true, dirty: false });
    const missing = wt({
      id: "wt-m",
      slug: "missing-wt",
      path: "/tmp/sample-project/.worktrees/missing-wt",
      branch: "agent/missing",
      available: false,
      dirty: null,
      changed_files: null,
      status_error: "worktree_path_missing",
    });
    const { broker, listCalls } = projectBroker(projectWith([detached, missing]));
    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} />);
    });
    await settle();

    const detachedCard = container.querySelector("[data-testid=worktree-card-detached-wt]");
    expect(detachedCard?.textContent).toContain("Detached HEAD");
    const missingCard = container.querySelector("[data-testid=worktree-card-missing-wt]");
    expect(missingCard?.textContent).toContain("Unavailable");
    expect(container.querySelector("[data-testid=worktree-toggle-missing-wt]")?.getAttribute("aria-expanded")).toBe("false");

    await act(async () => {
      (container.querySelector("[data-testid=worktree-toggle-missing-wt]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=worktree-unavailable-detail]")?.textContent).toContain("worktree_path_missing");
    const callsBefore = listCalls();
    await act(async () => {
      (container.querySelector("[data-testid=worktree-retry-missing-wt]") as HTMLButtonElement).click();
    });
    await settle();
    expect(listCalls()).toBeGreaterThan(callsBefore);
  });

  it("targets the exact worktree for open, files, diff, pull request, and open editor", async () => {
    const dirty = wt({ dirty: true, changed_files: 1 });
    const clean = wt({ id: "wt-2", slug: "task-two", path: "/tmp/sample-project/.worktrees/task-two", branch: "agent/task-two" });
    const onOpenProject = vi.fn();
    const onSelectProject = vi.fn();
    const { broker } = projectBroker(projectWith([dirty, clean]), (method) => {
      if (method === "project.environment") return { editors_available: ["zed", "code"] };
      if (method === "project.open_editor") return { spawned: true, editor: "zed" };
      return {};
    });
    await act(async () => {
      root.render(
        <ProjectsView broker={broker} onOpenProject={onOpenProject} onSelectProject={onSelectProject} />,
      );
    });
    await settle();

    await act(async () => {
      (container.querySelector("[data-testid=worktree-open-task-two]") as HTMLButtonElement).click();
    });
    expect(onSelectProject).toHaveBeenCalledWith(expect.objectContaining({ id: "proj-1" }), expect.objectContaining({ id: "wt-2", slug: "task-two" }));

    await act(async () => {
      (container.querySelector("[data-testid=worktree-files-task-one]") as HTMLButtonElement).click();
    });
    expect(onOpenProject).toHaveBeenLastCalledWith(expect.objectContaining({ id: "proj-1" }), "files", expect.objectContaining({ id: "wt-1" }));

    await act(async () => {
      (container.querySelector("[data-testid=worktree-diff-task-one]") as HTMLButtonElement).click();
    });
    expect(onOpenProject).toHaveBeenLastCalledWith(expect.objectContaining({ id: "proj-1" }), "diff", expect.objectContaining({ id: "wt-1" }));

    await act(async () => {
      (container.querySelector("[data-testid=worktree-editor-task-one]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("project.environment", { project_id: "proj-1", worktree_id: "wt-1" });
    expect(broker.request).toHaveBeenCalledWith("project.open_editor", { project_id: "proj-1", worktree_id: "wt-1", editor: "zed" });

    // The overflow menu targets the same exact worktree for pull request and diff.
    await act(async () => {
      (container.querySelector("[data-testid=worktree-menu-trigger-task-two]") as HTMLButtonElement).click();
    });
    await settle();
    const menu = document.querySelector("[data-testid=worktree-menu-task-two]");
    expect(menu).not.toBeNull();
    await act(async () => {
      (document.querySelector("[data-testid=worktree-menu-pr-task-two]") as HTMLElement).click();
    });
    expect(onOpenProject).toHaveBeenLastCalledWith(expect.objectContaining({ id: "proj-1" }), "pull-request", expect.objectContaining({ id: "wt-2" }));

    await act(async () => {
      (container.querySelector("[data-testid=worktree-menu-trigger-task-two]") as HTMLButtonElement).click();
    });
    await settle();
    await act(async () => {
      (document.querySelector("[data-testid=worktree-menu-diff-task-two]") as HTMLElement).click();
    });
    expect(onOpenProject).toHaveBeenLastCalledWith(expect.objectContaining({ id: "proj-1" }), "diff", expect.objectContaining({ id: "wt-2" }));
  });

  it("requires explicit confirmation before cleaning up the exact worktree and reports errors", async () => {
    const dirty = wt({ dirty: true, changed_files: 2 });
    const { broker } = projectBroker(projectWith([dirty]), (method) => {
      if (method === "worktree.cleanup") return { archive: "/tmp/archive/task-one" };
      return {};
    });
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} />);
    });
    await settle();

    const cleanup = container.querySelector("[data-testid=worktree-cleanup-task-one]") as HTMLButtonElement;
    await act(async () => {
      cleanup.click();
    });
    expect(confirm).toHaveBeenCalled();
    expect(String(confirm.mock.calls[0][0])).toContain("task-one");
    expect(String(confirm.mock.calls[0][0])).toContain("agent/task-one");
    expect(broker.requestWithOperation).not.toHaveBeenCalled();

    confirm.mockReturnValue(true);
    await act(async () => {
      cleanup.click();
    });
    await settle();
    expect(broker.requestWithOperation).toHaveBeenCalledWith(
      "worktree.cleanup",
      "worktree.cleanup:proj-1:wt-1",
      expect.objectContaining({ project_id: "proj-1", path: "/tmp/sample-project/.worktrees/task-one" }),
    );
    confirm.mockRestore();
  });

  it("opens the overflow menu from the keyboard, highlights items, and closes on Escape", async () => {
    const dirty = wt({ dirty: true, changed_files: 1 });
    const onOpenProject = vi.fn();
    const { broker } = projectBroker(projectWith([dirty]));
    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={onOpenProject} />);
    });
    await settle();

    const trigger = container.querySelector("[data-testid=worktree-menu-trigger-task-one]") as HTMLButtonElement;
    trigger.focus();
    // A native button activates on Enter/Space by dispatching click; jsdom does not synthesize that click.
    await act(async () => {
      trigger.click();
    });
    await settle();
    const menu = document.querySelector("[data-testid=worktree-menu-task-one]");
    expect(menu).not.toBeNull();

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }));
    });
    await settle();
    const highlighted = document.querySelector("[data-testid=worktree-menu-files-task-one]");
    expect(highlighted?.getAttribute("data-highlighted")).not.toBeNull();

    await act(async () => {
      (document.activeElement ?? (highlighted as HTMLElement)).dispatchEvent(
        new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
      );
    });
    await settle();
    expect(document.querySelector("[data-testid=worktree-menu-task-one]")).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it("ignores a stale project.list response that resolves after a newer refresh", async () => {
    const dirty = wt({ dirty: true, changed_files: 1 });
    let resolveStale: (value: unknown) => void = () => undefined;
    let listCall = 0;
    const broker = makeBroker((method) => {
      if (method === "project.list") {
        listCall += 1;
        if (listCall === 1) {
          return new Promise((resolve) => {
            resolveStale = resolve;
          });
        }
        return { projects: [projectWith([dirty])] };
      }
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      return {};
    });
    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} />);
    });
    const refresh = [...container.querySelectorAll("button")].find((button) => button.textContent?.trim() === "Refresh") as HTMLButtonElement;
    await act(async () => {
      refresh.click();
    });
    await settle();
    expect(container.querySelector("[data-testid=worktree-card-task-one]")).not.toBeNull();
    await act(async () => {
      resolveStale({ projects: [projectWith([])] });
    });
    await settle();
    expect(container.querySelector("[data-testid=worktree-card-task-one]")).not.toBeNull();
    expect(container.textContent).toContain("task-one");
  });

  it("surfaces project list errors and retries from the header Refresh button", async () => {
    const dirty = wt({ dirty: true, changed_files: 1 });
    let fail = true;
    const broker = makeBroker((method) => {
      if (method === "project.list") {
        if (fail) throw new Error("broker offline");
        return { projects: [projectWith([dirty])] };
      }
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      return {};
    });
    await act(async () => {
      root.render(<ProjectsView broker={broker} onOpenProject={vi.fn()} />);
    });
    await settle();
    expect(container.textContent).toContain("broker offline");
    fail = false;
    const refresh = [...container.querySelectorAll("button")].find((button) => button.textContent?.trim() === "Refresh") as HTMLButtonElement;
    await act(async () => {
      refresh.click();
    });
    await settle();
    expect(container.querySelector("[data-testid=worktree-card-task-one]")).not.toBeNull();
    expect(container.textContent).not.toContain("broker offline");
  });
});
