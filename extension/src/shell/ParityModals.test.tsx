import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { EnvironmentPopover } from "./EnvironmentPopover";
import { ParityWorkbenchPanel } from "./ParityViews";
import { ProjectSourceSheet } from "./ProjectSourceSheet";
import { SettingsModal } from "./SettingsModal";

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>) {
  return {
    status: "connected",
    request: vi.fn(handler),
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

describe("Parity modals and workbench surfaces", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    vi.stubGlobal("chrome", {
      storage: {
        local: {
          get: vi.fn(async () => ({})),
          set: vi.fn(async () => undefined),
        },
      },
    });
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.unstubAllGlobals();
  });

  it("renders SettingsModal searchable rail, honest Voice/People NA, and MCP redacted diff with Escape close", async () => {
    const onClose = vi.fn();
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") {
        return {
          preferences: {
            appearance_theme: "dark",
            diff_layout: "split",
            remote_opt_in: false,
            max_parallel_workers: 4,
            snapshots_enabled: true,
          },
          usage: { measured_runs: 2, billing_api_status: "unavailable_no_provider_billing_api" },
        };
      }
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "mcp.inspect") return { targets: [] };
      if (method === "mcp.diff") {
        return {
          harness_id: "claude-code",
          relative_path: ".claude.json",
          base_sha256: "abc123",
          next_sha256: "def456",
          preserved_unknown_keys: ["preservedUserOption"],
          redacted_after: { preservedUserOption: true, mcpServers: { openbrowser: { command: "openbrowser-ai" } } },
          changed: true,
        };
      }
      return {};
    });

    await act(async () => {
      root.render(
        <SettingsModal
          open
          onClose={onClose}
          broker={broker}
          theme="dark"
          onThemeChange={vi.fn()}
        />,
      );
    });

    expect(container.querySelector("[data-testid=settings-modal]")).not.toBeNull();

    const voiceBtn = container.querySelector("[data-testid=settings-section-voice]") as HTMLButtonElement;
    await act(async () => {
      voiceBtn.click();
    });
    expect(container.querySelector("[data-testid=settings-voice-na]")?.textContent).toContain("no microphone permission");

    const peopleBtn = container.querySelector("[data-testid=settings-section-people]") as HTMLButtonElement;
    await act(async () => {
      peopleBtn.click();
    });
    expect(container.querySelector("[data-testid=settings-people-na]")?.textContent).toContain("single-user local broker");

    const mcpBtn = container.querySelector("[data-testid=settings-section-mcp]") as HTMLButtonElement;
    await act(async () => {
      mcpBtn.click();
    });
    const previewBtn = container.querySelector("[data-testid=mcp-preview-diff]") as HTMLButtonElement;
    await act(async () => {
      previewBtn.click();
    });
    expect(container.querySelector("[data-testid=mcp-diff-output]")?.textContent).toContain("preservedUserOption");

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("traps focus inside SettingsModal and restores focus to the trigger on close", async () => {
    const trigger = document.createElement("button");
    trigger.textContent = "open settings";
    document.body.appendChild(trigger);
    trigger.focus();
    expect(document.activeElement).toBe(trigger);
    const broker = makeMockBroker(async () => ({}));
    const onClose = vi.fn();

    await act(async () => {
      root.render(<SettingsModal open onClose={onClose} broker={broker} theme="dark" onThemeChange={vi.fn()} />);
    });
    const search = container.querySelector("[data-testid=settings-modal-search]") as HTMLInputElement;
    expect(document.activeElement).toBe(search);

    const modal = container.querySelector("[data-testid=settings-modal]") as HTMLElement;
    const focusables = Array.from(
      modal.querySelectorAll<HTMLElement>(
        'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
      ),
    );
    expect(focusables.length).toBeGreaterThan(1);

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", shiftKey: true }));
    });
    expect(document.activeElement).toBe(focusables[focusables.length - 1]);

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab" }));
    });
    expect(document.activeElement).toBe(focusables[0]);

    await act(async () => {
      root.render(<SettingsModal open={false} onClose={onClose} broker={broker} theme="dark" onThemeChange={vi.fn()} />);
    });
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });

  it("loads EnvironmentPopover metadata and closes on Escape", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "project.environment") {
        return {
          project_id: "p1",
          name: "openbrowser",
          path: "/tmp/openbrowser",
          branch: "feat/extension-agent-workspace",
          host: "mac-local",
          worktree_count: 2,
          editors_available: ["code"],
          can_add_project_script: true,
        };
      }
      return {};
    });

    await act(async () => {
      root.render(<EnvironmentPopover broker={broker} />);
    });

    const trigger = container.querySelector("[data-testid=collapsed-environment-trigger]") as HTMLButtonElement;
    await act(async () => {
      trigger.click();
    });
    const popover = container.querySelector("[data-testid=collapsed-environment-popover]");
    expect(popover?.textContent).toContain("2 worktrees");
    expect(popover?.textContent).toContain("Host: mac-local");

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    expect(container.querySelector("[data-testid=collapsed-environment-popover]")).toBeNull();
  });

  it("invokes the allowlisted open-editor RPC from EnvironmentPopover", async () => {
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.environment") {
        return {
          project_id: "p1",
          name: "openbrowser",
          path: "/tmp/openbrowser",
          branch: "main",
          host: "mac-local",
          worktree_count: 1,
          editors_available: ["code"],
          can_add_project_script: true,
        };
      }
      if (method === "project.open_editor") return { spawned: true, editor: params?.editor, pid: 42 };
      return {};
    });

    await act(async () => {
      root.render(<EnvironmentPopover broker={broker} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=collapsed-environment-trigger]") as HTMLButtonElement).click();
    });
    const openBtn = container.querySelector("[data-testid=env-open-editor-code]") as HTMLButtonElement;
    expect(openBtn).not.toBeNull();
    await act(async () => {
      openBtn.click();
    });
    expect(broker.request).toHaveBeenCalledWith("project.open_editor", { project_id: "p1", editor: "code" });
  });

  it("refreshes EnvironmentPopover reactively when broker connects while open and exposes Auto-connect when disconnected", async () => {
    const statusListeners = new Set<(status: string) => void>();
    const broker = {
      status: "disconnected",
      lastAutoConnectError: "Specified native messaging host not found.",
      onStatus: vi.fn((listener: (status: string) => void) => {
        statusListeners.add(listener);
        return () => statusListeners.delete(listener);
      }),
      autoConnect: vi.fn(async () => {
        broker.status = "connected";
        broker.lastAutoConnectError = null;
        for (const fn of statusListeners) fn("connected");
        return { connected: true, method: "native", started: true };
      }),
      request: vi.fn(async (method: string) => {
        if (method === "project.environment") {
          return {
            project_id: "p1",
            name: "openbrowser",
            path: "/tmp/openbrowser",
            branch: "main",
            host: "mac-local",
            worktree_count: 1,
            editors_available: ["code"],
            can_add_project_script: true,
          };
        }
        if (method === "env.get") {
          return {
            platform: "darwin",
            shell: "/bin/zsh",
            sources_loaded: ["~/.zshrc"],
            variable_count: 24,
            path_entries_count: 8,
            provider_keys: ["openai"],
          };
        }
        return {};
      }),
    } as unknown as BrokerClient;

    await act(async () => {
      root.render(<EnvironmentPopover broker={broker} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=collapsed-environment-trigger]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=env-autoconnect-reason]")?.textContent).toContain("native messaging host");
    const autoBtn = container.querySelector("[data-testid=env-auto-connect]") as HTMLButtonElement;
    expect(autoBtn).not.toBeNull();

    await act(async () => {
      autoBtn.click();
    });
    const popover = container.querySelector("[data-testid=collapsed-environment-popover]");
    expect(popover?.textContent).toContain("Host: mac-local");
    expect(popover?.textContent).toContain("~/.zshrc");
  });

  it("renders ProjectSourceSheet four sources, previews local folder, and supports Escape back navigation", async () => {
    const onClose = vi.fn();
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.add_source.preview") {
        return { source_kind: params?.source_kind, resolved_path: "/tmp/repo", ready: true };
      }
      return {};
    });

    await act(async () => {
      root.render(<ProjectSourceSheet open onClose={onClose} broker={broker} />);
    });

    const sheet = container.querySelector("[data-testid=project-source-sheet]");
    expect(sheet?.textContent).toContain("New project");
    expect(sheet?.textContent).toContain("Local folder");
    expect(sheet?.textContent).toContain("Git URL");
    expect(sheet?.textContent).toContain("GitHub repository");
    expect(sheet?.textContent).toContain("Setup Required");

    const localBtn = container.querySelector("[data-testid=project-source-local_folder]") as HTMLButtonElement;
    await act(async () => {
      localBtn.click();
    });
    expect(container.querySelector("[data-testid=project-source-target]")).not.toBeNull();

    // Backspace outside a text input returns to the source list without closing the sheet
    await act(async () => {
      document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Backspace", bubbles: true }));
    });
    expect(onClose).not.toHaveBeenCalled();
    expect(container.querySelector("[data-testid=project-source-search]")).not.toBeNull();

    await act(async () => {
      (container.querySelector("[data-testid=project-source-local_folder]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=project-source-target]")).not.toBeNull();

    // First Escape returns to source list rather than closing modal
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    expect(onClose).not.toHaveBeenCalled();
    expect(container.querySelector("[data-testid=project-source-search]")).not.toBeNull();

    // Second Escape closes modal
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("reverts optimistic board layout move when broker persistence fails (EX36)", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "boards.get") {
        return {
          board: {
            workspace_id: "default",
            columns: { backlog: ["task-1"], in_progress: [], review: [], done: [] },
            version: 1,
          },
        };
      }
      if (method === "boards.layout.set") {
        throw new Error("simulated conflict");
      }
      return {};
    });

    await act(async () => {
      root.render(<ParityWorkbenchPanel broker={broker} />);
    });

    const moveBtn = container.querySelector('button[aria-label="Move task-1 to in_progress"]') as HTMLButtonElement;
    expect(moveBtn).not.toBeNull();

    await act(async () => {
      moveBtn.click();
    });

    // Card must revert back to backlog after save failure
    expect(container.textContent).toContain("backlog (1)");
    expect(container.textContent).toContain("in_progress (0)");
  });
});
