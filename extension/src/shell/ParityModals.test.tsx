import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { EnvironmentPopover } from "./EnvironmentPopover";
import { ParityWorkbenchPanel } from "./ParityViews";
import { ProjectSourceSheet } from "./ProjectSourceSheet";
import { DiffPanel, PullRequestPanel } from "./RightInspector";
import { SettingsModal } from "./SettingsModal";
import { ThreadList } from "./ThreadList";
import { ThreadsView } from "./Views";
import { useWorkspaceStore } from "../state/store";
import type { Capabilities, HarnessCapability, Selection } from "../lib/protocol";
import type { AgentRun, Project, Thread as WorkspaceThread, ThreadQueueState } from "../lib/workspace-types";


function setNativeValue(el: HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement, value: string) {
  const proto =
    el instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : el instanceof HTMLSelectElement
        ? HTMLSelectElement.prototype
        : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>) {
  return {
    status: "connected",
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _key: string, params?: Record<string, unknown>) => handler(method, params)),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn>; requestWithOperation: ReturnType<typeof vi.fn> };
}

async function settle(ms = 10) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const testHarness: HarnessCapability = {
  id: "codex",
  name: "Codex CLI",
  kind: "local",
  available: true,
  models: [
    { id: "gpt-5-codex", name: "GPT-5 Codex", provider: "openai", efforts: [{ id: "high", name: "High" }], image_support: false },
  ],
  permission_modes: [
    { id: "supervised", name: "Supervised", terminal: "supervised" },
    { id: "full-access", name: "Full access", terminal: "full-access" },
  ],
  supports: { agent_run: true },
  rate_limits: {},
};

const testCapabilities: Capabilities = {
  protocol: 1,
  host: { id: "host-1", name: "test-host", platform: "darwin", release: "test", pid: 1, default_cwd: "/tmp", broker_rss_bytes: 1 },
  harnesses: [testHarness],
  providers: {},
};

const testSelection: Selection = {
  harness_id: "codex",
  model_id: "gpt-5-codex",
  effort_id: "high",
  permission_mode: "supervised",
  provider_id: "openai",
};

function makeThread(overrides: Partial<WorkspaceThread> = {}): WorkspaceThread {
  return {
    thread_id: "t-1",
    title: "Fix queue drain",
    project: "openbrowser",
    branch: "feat/queue",
    worktree: "/tmp/worktrees/queue",
    pr_url: "",
    harness_id: "codex",
    model_id: "gpt-5-codex",
    effort_id: "high",
    permission_mode: "supervised",
    status: "working",
    pinned: false,
    snoozed_until_ms: null,
    archived: false,
    created_at_ms: 1,
    updated_at_ms: Date.now() - 60_000,
    pending_queue_count: 0,
    draft: false,
    ...overrides,
  };
}

const activeRunFixture: AgentRun = {
  run_id: "r-1",
  thread_id: "t-1",
  harness_id: "codex",
  model_id: "gpt-5-codex",
  effort_id: "high",
  permission_mode: "supervised",
  provider_id: "openai",
  cwd: "/tmp",
  prompt_sha256: "0".repeat(64),
  prompt_chars: 5,
  provenance: {},
  command_preview: [],
  status: "streaming",
  created_at_ms: 1,
  updated_at_ms: 2,
  started_at_ms: 1,
  finished_at_ms: null,
  terminal_id: "term-1",
  pid: 100,
  pgid: 100,
  exit_code: null,
  assistant_text: "",
  assistant_chars: 0,
  assistant_sha256: null,
  raw_output: "",
  output_truncated: false,
  tools: [],
  subagents: [],
  usage: {},
  harness_session_id: null,
  error: null,
  receipt: null,
  assistant_message_id: null,
};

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
    useWorkspaceStore.setState({ status: "disconnected", capabilities: null, selection: null, host: null, preferences: {} });
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("renders SettingsModal searchable rail, honest Voice/People NA, and the MCP pane with Escape close", async () => {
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
    await settle();
    expect(container.querySelector("[data-testid=settings-mcp-pane]")?.textContent).toContain("No MCP configuration targets");

    const chatBtn = container.querySelector("[data-testid=settings-section-chat]") as HTMLButtonElement;
    await act(async () => {
      chatBtn.click();
    });
    expect(container.querySelector("[data-testid=settings-chat-pane]")).not.toBeNull();
    expect(container.querySelector("[data-testid=settings-followup-mode]")).toBeNull();
    expect(
      Array.from(container.querySelectorAll("option")).some((option) => /steer/i.test(option.textContent ?? "")),
    ).toBe(false);
    expect(container.querySelector("[data-testid=settings-chat-pane]")?.textContent?.toLowerCase()).not.toContain("steer");

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("refuses duplicate keybinding chords and saves a normalized chord when unique", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") return { preferences: {}, usage: {} };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "mcp.inspect") return { targets: [] };
      if (method === "settings.patch") return { preferences: {} };
      return {};
    });
    await act(async () => {
      root.render(
        <SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" onThemeChange={vi.fn()} />,
      );
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-keybindings]") as HTMLButtonElement).click();
    });
    const newThread = container.querySelector("[data-testid=keybinding-input-newThread]") as HTMLInputElement;
    expect(newThread).not.toBeNull();
    await act(async () => {
      setNativeValue(newThread, "Alt+B");
    });
    await act(async () => {
      (container.querySelector("[data-testid=keybindings-save]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).not.toHaveBeenCalledWith("settings.patch", expect.objectContaining({ keybindings: expect.anything() }));

    await act(async () => {
      setNativeValue(newThread, "shift+mod+j");
    });
    await act(async () => {
      (container.querySelector("[data-testid=keybindings-save]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("settings.patch", {
      keybindings: expect.objectContaining({ newThread: "Mod+Shift+J" }),
    });
  });

  it("shows a saving spinner in the settings header while a preference patch is pending", async () => {
    let release: () => void = () => undefined;
    const pending = new Promise<Record<string, unknown>>((resolve) => {
      release = () => resolve({ preferences: { theme: "light" } });
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") return { preferences: {}, usage: {} };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "mcp.inspect") return { targets: [] };
      if (method === "settings.patch") return pending;
      return {};
    });
    await act(async () => {
      root.render(
        <SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" onThemeChange={vi.fn()} />,
      );
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-appearance]") as HTMLButtonElement).click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-theme-light]") as HTMLButtonElement).click();
    });
    const saving = container.querySelector("[data-testid=settings-saving]") as HTMLElement | null;
    expect(saving).not.toBeNull();
    expect(saving?.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
      await pending;
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
    expect(container.querySelector("[data-testid=settings-saving]")).toBeNull();
  });

  it("offers system, light, and dark appearance choices and patches the broker preference", async () => {
    const onThemeChange = vi.fn();
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") return { preferences: {}, usage: {} };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "mcp.inspect") return { targets: [] };
      return {};
    });
    await act(async () => {
      root.render(
        <SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" themePreference="system" onThemeChange={onThemeChange} />,
      );
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-appearance]") as HTMLButtonElement).click();
    });
    await settle();
    const system = container.querySelector("[data-testid=settings-theme-system]") as HTMLButtonElement | null;
    const light = container.querySelector("[data-testid=settings-theme-light]") as HTMLButtonElement | null;
    const dark = container.querySelector("[data-testid=settings-theme-dark]") as HTMLButtonElement | null;
    expect(system?.textContent?.trim()).toBe("System");
    expect(light?.textContent?.trim()).toBe("Light");
    expect(dark?.textContent?.trim()).toBe("Dark");
    expect(system?.getAttribute("aria-pressed")).toBe("true");
    expect(dark?.getAttribute("aria-pressed")).toBe("false");
    await act(async () => {
      dark?.click();
    });
    await settle();
    expect(onThemeChange).toHaveBeenCalledWith("dark");
    expect(broker.request).toHaveBeenCalledWith("settings.patch", { theme: "dark" });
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

  it("renders ProjectSourceSheet four sources, auto-validates without Validate source button, supports folder picker, and Escape back navigation", async () => {
    const onClose = vi.fn();
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.add_source.preview") {
        return { source_kind: params?.source_kind, target: params?.target, resolved_path: "/tmp/repo", valid: true };
      }
      if (method === "project.pick_folder") {
        return { cancelled: false, path: "/tmp/repo", name: "repo", is_git_repo: true, branch: "main" };
      }
      if (method === "project.add_source.commit") {
        return { project: { id: "p-1", name: "repo", path: "/tmp/repo", branch: "main" } };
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
    expect(container.querySelector("[data-testid=project-source-browse]")).not.toBeNull();
    expect(container.querySelector("[data-testid=project-source-validate]")).toBeNull();
    expect(container.textContent).not.toContain("Validate source");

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

  it("gives the folder window an hour and a git clone ten minutes", async () => {
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.pick_folder") {
        return { cancelled: false, path: "/tmp/picked-repo", name: "picked-repo", is_git_repo: true, branch: "main" };
      }
      if (method === "project.add_source.preview") {
        return { source_kind: params?.source_kind, target: params?.target, resolved_path: params?.target, valid: true };
      }
      if (method === "project.add_source.commit") {
        return { project: { id: "p-1", name: "picked-repo", path: "/tmp/picked-repo", branch: "main" } };
      }
      return {};
    });

    await act(async () => {
      root.render(<ProjectSourceSheet open onClose={vi.fn()} broker={broker} />);
    });

    await act(async () => {
      (container.querySelector("[data-testid=project-source-local_folder]") as HTMLButtonElement).click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=project-source-browse]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("project.pick_folder", expect.any(Object), 3_600_000);
    expect((container.querySelector("[data-testid=project-source-target]") as HTMLInputElement).value).toBe("/tmp/picked-repo");

    await act(async () => {
      Array.from(container.querySelectorAll("button")).find((button) => button.textContent?.trim() === "Back")?.click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=project-source-git_url]") as HTMLButtonElement).click();
    });
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=project-source-target]") as HTMLInputElement, "https://github.com/org/repo.git");
    });
    await settle(220);
    await act(async () => {
      (container.querySelector("[data-testid=project-source-commit]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith(
      "project.add_source.commit",
      expect.objectContaining({ source_kind: "git_url", target: "https://github.com/org/repo.git", confirmed: true }),
      600_000,
    );
  });

  it("traps Tab inside ProjectSourceSheet and returns focus to the opener on close", async () => {
    const onClose = vi.fn();
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.add_source.preview") {
        return { source_kind: params?.source_kind, target: params?.target, resolved_path: "/tmp/repo", valid: true };
      }
      return {};
    });
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.textContent = "Add project source";
    document.body.appendChild(trigger);
    trigger.focus();
    expect(document.activeElement).toBe(trigger);

    await act(async () => {
      root.render(<ProjectSourceSheet open onClose={onClose} broker={broker} />);
    });
    const sheet = container.querySelector<HTMLElement>("[data-testid=project-source-sheet]");
    expect(sheet).not.toBeNull();
    expect(sheet?.contains(document.activeElement)).toBe(true);

    const focusables = [
      ...(sheet?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])',
      ) ?? []),
    ];
    expect(focusables.length).toBeGreaterThan(1);
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    last.focus();
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab" }));
    });
    expect(document.activeElement).toBe(first);
    first.focus();
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", shiftKey: true }));
    });
    expect(document.activeElement).toBe(last);

    await act(async () => {
      root.render(<ProjectSourceSheet open={false} onClose={onClose} broker={broker} />);
    });
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });

  it("keeps Boards and Session Vault out of the workbench after moving them to rail destinations", async () => {
    const broker = makeMockBroker(async () => ({}));
    await act(async () => {
      root.render(<ParityWorkbenchPanel broker={broker} />);
    });
    expect(container.querySelector("[data-testid=parity-tab-orchestrator]")).not.toBeNull();
    expect(container.querySelector("[data-testid=parity-tab-notes]")).not.toBeNull();
    expect(container.querySelector("[data-testid=parity-tab-ports]")).not.toBeNull();
    expect(container.querySelector("[data-testid=parity-tab-board]")).toBeNull();
    expect(container.querySelector("[data-testid=parity-tab-vault]")).toBeNull();
    expect(container.querySelector("[data-testid=parity-tab-artifacts]")).toBeNull();
    expect(container.querySelector("[data-testid=parity-tab-plugins]")).toBeNull();
  });

  it("requires an explicit second confirmation before restoring a snapshot (EX33)", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") return { preferences: { snapshots_enabled: true } };
      if (method === "notes.list") return { notes: [] };
      if (method === "project.list") {
        return { projects: [{ id: "proj-1", name: "openbrowser", path: "/tmp/openbrowser" }] };
      }
      if (method === "snapshots.list") {
        return {
          snapshots: [
            {
              snapshot_id: "snap-1",
              project_id: "proj-1",
              label: "Before edit",
              digest_sha256: "1234567890abcdef",
              file_count: 1,
            },
          ],
          retention_limit: 20,
        };
      }
      if (method === "snapshots.restore") return { restored_files: 1 };
      return {};
    });

    await act(async () => {
      root.render(<ParityWorkbenchPanel broker={broker} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=parity-tab-notes]") as HTMLButtonElement).click();
    });
    expect((container.querySelector("[data-testid=snapshot-project-select]") as HTMLSelectElement).value).toBe("proj-1");
    expect(container.textContent).toContain("1 files");
    expect(container.textContent).toContain("Notes (0)");
    expect(container.textContent).toContain("Verified snapshots (1)");
    await act(async () => {
      (container.querySelector("[data-testid=snapshot-restore-snap-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.restore", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=snapshot-restore-confirm-snap-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).toHaveBeenCalledWith("snapshots.restore", {
      snapshot_id: "snap-1",
      project_id: "proj-1",
      approved: true,
    });
  });

  it("saves notes with the selected project and confirms note and snapshot deletion in the parity pane", async () => {
    const notes: any[] = [
      { note_id: "note-1", project_id: "proj-1", title: "Existing note", body: "Existing body" },
    ];
    const snapshots: any[] = [
      {
        snapshot_id: "snap-1",
        project_id: "proj-1",
        label: "Before edit",
        digest_sha256: "1234567890abcdef",
        file_count: 1,
      },
    ];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "settings.get") return { preferences: { snapshots_enabled: true } };
      if (method === "notes.list") return { notes: [...notes] };
      if (method === "snapshots.list") return { snapshots: [...snapshots], retention_limit: 20 };
      if (method === "project.list") return { projects: [{ id: "proj-1", name: "openbrowser" }] };
      if (method === "notes.save") {
        const saved = {
          note_id: "note-2",
          project_id: params?.project_id,
          title: params?.title,
          body: params?.body,
        };
        notes.unshift(saved);
        return { note: saved };
      }
      if (method === "notes.delete") {
        const payload = params as any;
        const index = notes.findIndex((note) => note.note_id === payload.note_id);
        if (index >= 0) notes.splice(index, 1);
        return { deleted: true };
      }
      if (method === "snapshots.delete") return { deleted: true };
      return {};
    });

    await act(async () => {
      root.render(<ParityWorkbenchPanel broker={broker} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=parity-tab-notes]") as HTMLButtonElement).click();
    });
    expect(container.textContent).toContain("Notes (1)");
    expect(container.textContent).toContain("Verified snapshots (1)");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=parity-note-title]") as HTMLInputElement, "Quick note");
      setNativeValue(container.querySelector("[data-testid=parity-note-body]") as HTMLInputElement, "Small detail");
    });
    await act(async () => {
      (container.querySelector("[data-testid=parity-note-save]") as HTMLButtonElement).click();
    });
    expect(broker.request).toHaveBeenCalledWith("notes.save", {
      project_id: "proj-1",
      title: "Quick note",
      body: "Small detail",
    });
    expect(container.querySelector("[data-testid=parity-note-row-note-2]")?.textContent).toContain("Quick note");

    await act(async () => {
      (container.querySelector("[data-testid=parity-note-delete-note-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith("notes.delete", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=parity-note-delete-confirm-note-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).toHaveBeenCalledWith("notes.delete", {
      note_id: "note-1",
      project_id: "proj-1",
      approved: true,
    });

    await act(async () => {
      (container.querySelector("[data-testid=snapshot-delete-snap-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.delete", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=snapshot-delete-confirm-snap-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).toHaveBeenCalledWith("snapshots.delete", {
      snapshot_id: "snap-1",
      project_id: "proj-1",
      approved: true,
    });
  });

  it("creates a settings snapshot for the selected project and restores only after explicit confirmation (EX33)", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") return { preferences: { snapshots_enabled: true }, usage: {} };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "project.list") {
        return {
          projects: [
            { id: "proj-1", name: "openbrowser" },
            { id: "proj-2", name: "other" },
          ],
        };
      }
      if (method === "snapshots.list") {
        return {
          snapshots: [
            {
              snapshot_id: "snap-1",
              project_id: "proj-1",
              label: "Before edit",
              digest_sha256: "1234567890abcdef",
              file_count: 2,
            },
          ],
          retention_limit: 12,
        };
      }
      if (method === "snapshots.create") return { snapshot: { snapshot_id: "snap-2", project_id: "proj-2" } };
      if (method === "snapshots.restore") return { restored_files: 2 };
      return {};
    });

    await act(async () => {
      root.render(<SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" onThemeChange={vi.fn()} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-snapshots]") as HTMLButtonElement).click();
    });
    const select = container.querySelector("[data-testid=settings-snapshot-project-select]") as HTMLSelectElement;
    expect(select.value).toBe("proj-1");
    expect(container.textContent).toContain("2 files");
    expect(container.textContent).toContain("digest 1234567890ab");
    expect(container.querySelector("[data-testid=settings-snapshot-retention]")?.textContent).toContain("12");
    await act(async () => {
      (container.querySelector("[data-testid=settings-snapshot-restore-snap-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.restore", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=settings-snapshot-restore-confirm-snap-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).toHaveBeenCalledWith("snapshots.restore", {
      snapshot_id: "snap-1",
      project_id: "proj-1",
      approved: true,
    });

    await act(async () => {
      setNativeValue(select, "proj-2");
    });
    expect(container.querySelector("[data-testid=settings-snapshot-row-snap-1]")).toBeNull();
    expect(container.textContent).toContain("No saved snapshots for this workspace.");
    await act(async () => {
      (container.querySelector("[data-testid=settings-create-snapshot]") as HTMLButtonElement).click();
    });
    expect(broker.request).toHaveBeenCalledWith(
      "snapshots.create",
      expect.objectContaining({ project_id: "proj-2" }),
    );
    expect(container.querySelector("[data-testid=settings-snapshot-row-snap-2]")).not.toBeNull();
  });

  it("keeps settings snapshot mutations single-flight with a targeted spinner and aria-busy", async () => {
    let resolveCreate!: (value: unknown) => void;
    const createPromise = new Promise((resolve) => {
      resolveCreate = resolve;
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") return { preferences: { snapshots_enabled: true }, usage: {} };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "project.list") {
        return {
          projects: [
            { id: "proj-1", name: "openbrowser" },
            { id: "proj-2", name: "other" },
          ],
        };
      }
      if (method === "snapshots.list") {
        return {
          snapshots: [
            {
              snapshot_id: "snap-1",
              project_id: "proj-1",
              label: "Before edit",
              digest_sha256: "1234567890abcdef",
              file_count: 2,
            },
          ],
          retention_limit: 12,
        };
      }
      if (method === "snapshots.create") return createPromise;
      if (method === "snapshots.restore") return { restored_files: 1 };
      return {};
    });

    await act(async () => {
      root.render(<SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" onThemeChange={vi.fn()} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-snapshots]") as HTMLButtonElement).click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-snapshot-restore-snap-1]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=settings-snapshot-restore-confirm-snap-1]")).not.toBeNull();

    await act(async () => {
      (container.querySelector("[data-testid=settings-create-snapshot]") as HTMLButtonElement).click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-create-snapshot]") as HTMLButtonElement).click();
      (container.querySelector("[data-testid=settings-snapshot-restore-confirm-snap-1]") as HTMLButtonElement).click();
    });

    const createButton = container.querySelector("[data-testid=settings-create-snapshot]") as HTMLButtonElement;
    const select = container.querySelector("[data-testid=settings-snapshot-project-select]") as HTMLSelectElement;
    const pane = container.querySelector("[data-testid=settings-snapshots-pane]") as HTMLDivElement;
    expect(broker.request.mock.calls.filter(([method]) => method === "snapshots.create")).toHaveLength(1);
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.restore", expect.anything());
    expect(broker.request).toHaveBeenCalledWith("snapshots.create", expect.objectContaining({ project_id: "proj-1" }));
    expect(createButton.disabled).toBe(true);
    expect(createButton.getAttribute("aria-busy")).toBe("true");
    expect(createButton.querySelector(".spinner")).not.toBeNull();
    expect(pane.getAttribute("aria-busy")).toBe("true");
    expect(select.disabled).toBe(true);
    expect((container.querySelector("[data-testid=settings-snapshot-restore-confirm-snap-1]") as HTMLButtonElement).disabled).toBe(true);
    expect((container.querySelector("[data-testid=settings-snapshot-delete-snap-1]") as HTMLButtonElement).disabled).toBe(true);

    await act(async () => {
      setNativeValue(select, "proj-2");
    });
    expect(select.value).toBe("proj-1");

    await act(async () => {
      resolveCreate({
        snapshot: {
          snapshot_id: "snap-2",
          project_id: "proj-1",
          label: "Checkpoint",
          file_count: 2,
          digest_sha256: "abcdef1234567890",
        },
      });
      await createPromise;
    });
    await settle();

    const settledCreate = container.querySelector("[data-testid=settings-create-snapshot]") as HTMLButtonElement;
    expect(settledCreate.disabled).toBe(false);
    expect(settledCreate.hasAttribute("aria-busy")).toBe(false);
    expect(settledCreate.querySelector(".spinner")).toBeNull();
    expect((container.querySelector("[data-testid=settings-snapshots-pane]") as HTMLDivElement).hasAttribute("aria-busy")).toBe(false);
    expect((container.querySelector("[data-testid=settings-snapshot-project-select]") as HTMLSelectElement).disabled).toBe(false);
    expect(container.querySelector("[data-testid=settings-snapshot-row-snap-2]")).not.toBeNull();
  });

  it("keeps parity notes mutations single-flight and locks the snapshot project select", async () => {
    let resolveSave!: (value: unknown) => void;
    const savePromise = new Promise((resolve) => {
      resolveSave = resolve;
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") return { preferences: { snapshots_enabled: true } };
      if (method === "notes.list") return { notes: [] };
      if (method === "snapshots.list") return { snapshots: [], retention_limit: 20 };
      if (method === "project.list") {
        return {
          projects: [
            { id: "proj-1", name: "openbrowser" },
            { id: "proj-2", name: "other" },
          ],
        };
      }
      if (method === "notes.save") return savePromise;
      if (method === "snapshots.create") return { snapshot: { snapshot_id: "snap-1", project_id: "proj-1" } };
      return {};
    });

    await act(async () => {
      root.render(<ParityWorkbenchPanel broker={broker} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=parity-tab-notes]") as HTMLButtonElement).click();
    });
    await settle();

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=parity-note-title]") as HTMLInputElement, "Single flight");
    });
    await act(async () => {
      (container.querySelector("[data-testid=parity-note-save]") as HTMLButtonElement).click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=parity-note-save]") as HTMLButtonElement).click();
      (container.querySelector("[data-testid=parity-snapshot-create]") as HTMLButtonElement).click();
    });

    const saveButton = container.querySelector("[data-testid=parity-note-save]") as HTMLButtonElement;
    const select = container.querySelector("[data-testid=snapshot-project-select]") as HTMLSelectElement;
    const pane = container.querySelector("[data-testid=parity-notes-pane]") as HTMLDivElement;
    expect(broker.request.mock.calls.filter(([method]) => method === "notes.save")).toHaveLength(1);
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.create", expect.anything());
    expect(saveButton.disabled).toBe(true);
    expect(saveButton.getAttribute("aria-busy")).toBe("true");
    expect(saveButton.querySelector(".spinner")).not.toBeNull();
    expect(pane.getAttribute("aria-busy")).toBe("true");
    expect(select.disabled).toBe(true);

    await act(async () => {
      setNativeValue(select, "proj-2");
    });
    expect(select.value).toBe("proj-1");

    await act(async () => {
      resolveSave({
        note: { note_id: "note-1", project_id: "proj-1", title: "Single flight", body: "" },
      });
      await savePromise;
    });
    await settle();

    const settled = container.querySelector("[data-testid=parity-note-save]") as HTMLButtonElement;
    expect(settled.disabled).toBe(false);
    expect(settled.hasAttribute("aria-busy")).toBe(false);
    expect(settled.querySelector(".spinner")).toBeNull();
    expect((container.querySelector("[data-testid=parity-notes-pane]") as HTMLDivElement).hasAttribute("aria-busy")).toBe(false);
    expect((container.querySelector("[data-testid=snapshot-project-select]") as HTMLSelectElement).disabled).toBe(false);
    expect(container.querySelector("[data-testid=parity-note-row-note-1]")?.textContent).toContain("Single flight");
  });

  it("shows disabled snapshot controls, reacts to the toggle immediately, and keeps delete available", async () => {
    let resolvePatch!: (value: unknown) => void;
    const patchPromise = new Promise((resolve) => {
      resolvePatch = resolve;
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "settings.get") return { preferences: { snapshots_enabled: false }, usage: {} };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "project.list") return { projects: [{ id: "proj-1", name: "openbrowser" }] };
      if (method === "snapshots.list") {
        return {
          snapshots: [
            {
              snapshot_id: "snap-1",
              project_id: "proj-1",
              label: "Before edit",
              digest_sha256: "1234567890abcdef",
              file_count: 1,
            },
          ],
          retention_limit: 5,
        };
      }
      if (method === "settings.patch") return patchPromise;
      return {};
    });

    await act(async () => {
      root.render(<SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" onThemeChange={vi.fn()} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-snapshots]") as HTMLButtonElement).click();
    });

    expect(container.querySelector("[data-testid=settings-snapshots-disabled]")?.textContent).toContain("Snapshots are disabled");
    expect(container.querySelector("[data-testid=settings-snapshot-retention]")?.textContent).toContain("5");
    expect((container.querySelector("[data-testid=settings-create-snapshot]") as HTMLButtonElement).disabled).toBe(true);
    expect((container.querySelector("[data-testid=settings-snapshot-restore-snap-1]") as HTMLButtonElement).disabled).toBe(true);
    expect((container.querySelector("[data-testid=settings-snapshot-delete-snap-1]") as HTMLButtonElement).disabled).toBe(false);

    const toggle = container.querySelector("[data-testid=snapshots-enabled-toggle]") as HTMLInputElement;
    await act(async () => {
      toggle.click();
    });
    expect(toggle.checked).toBe(true);
    expect(container.querySelector("[data-testid=settings-snapshots-disabled]")).toBeNull();
    expect((container.querySelector("[data-testid=settings-create-snapshot]") as HTMLButtonElement).disabled).toBe(false);
    expect((container.querySelector("[data-testid=settings-snapshot-restore-snap-1]") as HTMLButtonElement).disabled).toBe(false);

    await act(async () => {
      resolvePatch({ preferences: { snapshots_enabled: true } });
      await patchPromise;
    });
    expect(broker.request).toHaveBeenCalledWith("settings.patch", { snapshots_enabled: true });
  });

  it("cascades new-thread defaults from harness through profile, model, effort, and fallback model", async () => {
    const codexHarness: HarnessCapability = {
      ...testHarness,
      profiles: [
        {
          id: "default",
          name: "Default",
          is_default: true,
          default_model: "gpt-5-codex",
          default_effort: "high",
          models: [
            { id: "gpt-5-codex", name: "GPT-5 Codex", provider: "openai", efforts: [{ id: "high", name: "High" }, { id: "max", name: "Max" }], image_support: false },
            { id: "gpt-5-mini", name: "GPT-5 Mini", provider: "openai", efforts: [{ id: "minimal", name: "Minimal" }], image_support: false },
          ],
        },
        {
          id: "litellm-team",
          name: "litellm-team",
          default_model: "team/example-large",
          default_effort: "max",
          models: [
            { id: "team/example-large", name: "Example Large", provider: "codex", efforts: [{ id: "high", name: "High" }, { id: "max", name: "Max" }], image_support: false },
          ],
        },
      ],
    };
    const claudeHarness: HarnessCapability = {
      id: "claude-code",
      name: "Claude Code",
      kind: "local",
      available: true,
      models: [
        { id: "opus", name: "Opus", provider: "anthropic", efforts: [{ id: "high", name: "High" }], image_support: false },
      ],
      permission_modes: [{ id: "supervised", name: "Supervised", terminal: "supervised" }],
      supports: { agent_run: true },
      rate_limits: {},
    };
    const cascadeCapabilities: Capabilities = { ...testCapabilities, harnesses: [codexHarness, claudeHarness] };
    const patchCalls: Array<Record<string, unknown>> = [];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "settings.get") {
        return {
          preferences: {
            default_harness: "codex",
            default_profile: null,
            default_model: null,
            default_effort: null,
            fallback_model: null,
            max_parallel_workers: 4,
            default_permission_mode: "supervised",
          },
          usage: {},
        };
      }
      if (method === "snapshots.list") return { snapshots: [], retention_limit: 20 };
      if (method === "project.list") return { projects: [] };
      if (method === "settings.patch") {
        patchCalls.push((params ?? {}) as Record<string, unknown>);
        return { preferences: { ...params } };
      }
      return {};
    });

    await act(async () => {
      root.render(
        <SettingsModal
          open
          onClose={vi.fn()}
          broker={broker}
          capabilities={cascadeCapabilities}
          theme="dark"
          onThemeChange={vi.fn()}
        />,
      );
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-threads]") as HTMLButtonElement).click();
    });

    const harnessSelect = () => container.querySelector("[data-testid=threads-default-harness-select]") as HTMLSelectElement;
    const profileSelect = () => container.querySelector("[data-testid=threads-default-profile-select]") as HTMLSelectElement;
    const modelSelect = () => container.querySelector("[data-testid=threads-default-model-select]") as HTMLSelectElement;
    const effortSelect = () => container.querySelector("[data-testid=threads-default-effort-select]") as HTMLSelectElement;
    const fallbackSelect = () => container.querySelector("[data-testid=threads-fallback-model-select]") as HTMLSelectElement;

    expect([...harnessSelect().options].map((item) => item.value)).toEqual(["codex", "claude-code"]);
    expect([...profileSelect().options].map((item) => item.value)).toEqual(["", "default", "litellm-team"]);
    expect([...modelSelect().options].map((item) => item.value)).toEqual(["", "gpt-5-codex", "gpt-5-mini"]);
    expect([...effortSelect().options].map((item) => item.value)).toEqual(["", "high", "max"]);
    expect([...fallbackSelect().options].map((item) => item.value)).toEqual(["", "gpt-5-codex", "gpt-5-mini"]);

    await act(async () => {
      setNativeValue(profileSelect(), "litellm-team");
    });
    await settle();
    expect(patchCalls[0]).toEqual({
      default_profile: "litellm-team",
      default_model: null,
      default_effort: null,
      fallback_model: null,
    });
    expect([...modelSelect().options].map((item) => item.value)).toEqual(["", "team/example-large"]);

    await act(async () => {
      setNativeValue(modelSelect(), "team/example-large");
    });
    await settle();
    expect(patchCalls[1]).toEqual({ default_model: "team/example-large", default_effort: null });

    await act(async () => {
      setNativeValue(effortSelect(), "high");
    });
    await settle();
    expect(patchCalls[2]).toEqual({ default_effort: "high" });

    await act(async () => {
      setNativeValue(fallbackSelect(), "team/example-large");
    });
    await settle();
    expect(patchCalls[3]).toEqual({ fallback_model: "team/example-large" });

    await act(async () => {
      setNativeValue(harnessSelect(), "claude-code");
    });
    await settle();
    expect(patchCalls[4]).toEqual({
      default_harness: "claude-code",
      default_profile: null,
      default_model: null,
      default_effort: null,
      fallback_model: null,
    });
    expect([...modelSelect().options].map((item) => item.value)).toEqual(["", "opus"]);
    expect([...effortSelect().options].map((item) => item.value)).toEqual(["", "high"]);
  });

  it("serializes settings.patch and keeps the newest local edit over stale server snapshots (settings race)", async () => {
    let resolvePatch: Array<(value: any) => void> = [];
    const patchCalls: Array<Record<string, unknown>> = [];
    let listener: ((event: { event: string; payload?: unknown }) => void) | null = null;
    const broker = {
      status: "connected",
      request: vi.fn(async (method: string, params?: Record<string, unknown>) => {
        if (method === "settings.get") {
          return { preferences: { max_parallel_workers: 4, default_permission_mode: "supervised" }, usage: {} };
        }
        if (method === "snapshots.list") return { snapshots: [], retention_limit: 20 };
        if (method === "project.list") return { projects: [] };
        if (method === "settings.patch") {
          patchCalls.push(params ?? {});
          return await new Promise((resolve) => {
            resolvePatch.push(resolve);
          });
        }
        return {};
      }),
      onEvent: vi.fn((fn: (event: any) => void) => {
        listener = fn;
        return () => undefined;
      }),
    } as unknown as BrokerClient;

    await act(async () => {
      root.render(<SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" onThemeChange={vi.fn()} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-threads]") as HTMLButtonElement).click();
    });
    const workersInput = () => container.querySelector("[data-testid=orchestration-max-workers-input]") as HTMLInputElement;
    const permissionSelect = () => container.querySelector("[data-testid=threads-default-permission-select]") as HTMLSelectElement;
    expect(workersInput().value).toBe("4");

    await act(async () => {
      setNativeValue(permissionSelect(), "auto");
    });
    expect(patchCalls).toEqual([{ default_permission_mode: "auto" }]);

    await act(async () => {
      setNativeValue(workersInput(), "6");
    });
    expect(workersInput().value).toBe("6");
    expect(patchCalls).toHaveLength(1);

    await act(async () => {
      listener?.({ event: "settings.updated", payload: { default_permission_mode: "auto", max_parallel_workers: 4 } });
    });
    expect(workersInput().value).toBe("6");

    await act(async () => {
      resolvePatch[0]?.({ preferences: { default_permission_mode: "auto", max_parallel_workers: 4 } });
    });
    await settle();
    expect(workersInput().value).toBe("6");
    expect(patchCalls).toEqual([
      { default_permission_mode: "auto" },
      { max_parallel_workers: 6 },
    ]);

    await act(async () => {
      resolvePatch[1]?.({ preferences: { default_permission_mode: "auto", max_parallel_workers: 6 } });
    });
    await settle();
    expect(workersInput().value).toBe("6");

    await act(async () => {
      setNativeValue(workersInput(), "4");
    });
    await settle();
    expect(patchCalls).toHaveLength(3);
    expect(patchCalls[2]).toEqual({ max_parallel_workers: 4 });
    await act(async () => {
      resolvePatch[2]?.({ preferences: { default_permission_mode: "auto", max_parallel_workers: 4 } });
    });
    await settle();
    expect(workersInput().value).toBe("4");
  });

  it("reverts only the failed patch keys and keeps a newer pending edit (settings error path)", async () => {
    const patchSettlers: Array<{ resolve: (value: any) => void; reject: (error: Error) => void }> = [];
    const patchCalls: Array<Record<string, unknown>> = [];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "settings.get") {
        return { preferences: { max_parallel_workers: 4, default_permission_mode: "supervised" }, usage: {} };
      }
      if (method === "snapshots.list") return { snapshots: [], retention_limit: 20 };
      if (method === "project.list") return { projects: [] };
      if (method === "settings.patch") {
        patchCalls.push(params ?? {});
        return await new Promise((resolve, reject) => {
          patchSettlers.push({ resolve, reject });
        });
      }
      return {};
    });

    await act(async () => {
      root.render(<SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" onThemeChange={vi.fn()} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-threads]") as HTMLButtonElement).click();
    });
    const workersInput = () => container.querySelector("[data-testid=orchestration-max-workers-input]") as HTMLInputElement;
    const permissionSelect = () => container.querySelector("[data-testid=threads-default-permission-select]") as HTMLSelectElement;

    await act(async () => {
      setNativeValue(permissionSelect(), "auto");
    });
    await act(async () => {
      setNativeValue(workersInput(), "6");
    });
    expect(patchCalls).toHaveLength(1);
    expect(workersInput().value).toBe("6");

    await act(async () => {
      patchSettlers[0]?.reject(new Error("patch failed"));
    });
    await settle();
    expect(permissionSelect().value).toBe("supervised");
    expect(workersInput().value).toBe("6");
    expect(patchCalls).toEqual([
      { default_permission_mode: "auto" },
      { max_parallel_workers: 6 },
    ]);

    await act(async () => {
      patchSettlers[1]?.resolve({ preferences: { default_permission_mode: "supervised", max_parallel_workers: 6 } });
    });
    await settle();
    expect(permissionSelect().value).toBe("supervised");
    expect(workersInput().value).toBe("6");
  });

  it("requires confirmation before deleting a snapshot in Settings and sends the project id", async () => {
    const snapshots: any[] = [
      {
        snapshot_id: "snap-1",
        project_id: "proj-1",
        label: "Before edit",
        digest_sha256: "1234567890abcdef",
        file_count: 1,
      },
    ];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "settings.get") return { preferences: { snapshots_enabled: true }, usage: {} };
      if (method === "remote.hosts.list") return { remote_opt_in: false, hosts: [], devices: [] };
      if (method === "project.list") return { projects: [{ id: "proj-1", name: "openbrowser" }] };
      if (method === "snapshots.list") return { snapshots: [...snapshots], retention_limit: 20 };
      if (method === "snapshots.delete") {
        const payload = params as any;
        const index = snapshots.findIndex((snapshot) => snapshot.snapshot_id === payload.snapshot_id);
        if (index >= 0) snapshots.splice(index, 1);
        return { deleted: true, snapshot_id: payload.snapshot_id, project_id: payload.project_id };
      }
      return {};
    });

    await act(async () => {
      root.render(<SettingsModal open onClose={vi.fn()} broker={broker} theme="dark" onThemeChange={vi.fn()} />);
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-section-snapshots]") as HTMLButtonElement).click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=settings-snapshot-delete-snap-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.delete", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=settings-snapshot-delete-confirm-snap-1]") as HTMLButtonElement).click();
    });
    await settle();

    expect(broker.request).toHaveBeenCalledWith("snapshots.delete", {
      snapshot_id: "snap-1",
      project_id: "proj-1",
      approved: true,
    });
    expect(container.querySelector("[data-testid=settings-snapshot-row-snap-1]")).toBeNull();
  });

  it("gates worktree Git actions on an owned worktree, requires approval, and sends project and worktree ids (T3-GAP-08)", async () => {
    const project: Project = {
      id: "proj-1",
      path: "/tmp/openbrowser",
      name: "openbrowser",
      branch: "main",
      head: "abcdef0123456789",
      dirty: false,
      changed_files: 0,
      is_default: true,
      worktrees: [
        { id: "wt-1", slug: "task-one", path: "/tmp/openbrowser/.worktrees/task-one", branch: "agent/task-one", owned: true, pushed: false, pr_url: null, created_at_ms: 1 },
        { id: "wt-2", slug: "task-two", path: "/tmp/openbrowser/.worktrees/task-two", branch: "agent/task-two", owned: true, pushed: true, pr_url: "https://example.test/pr/2", created_at_ms: 2 },
      ],
    };
    const broker = makeMockBroker(async (method) => {
      if (method === "project.diff") return { diff: "diff --git a/a b/a" };
      if (method === "project.list") return { projects: [project] };
      if (method === "git.stage") return { staged: true };
      if (method === "git.pr.create") return { url: "https://example.test/pr/1" };
      return {};
    });
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(false);
    await act(async () => {
      root.render(<DiffPanel broker={broker} project={project} />);
    });
    const select = container.querySelector("[data-testid=diff-worktree-select]") as HTMLSelectElement;
    expect(select.value).toBe("wt-1");
    expect(container.querySelector("[data-testid=git-write-empty]")).toBeNull();
    expect((container.querySelector("[data-testid=git-stage-btn]") as HTMLButtonElement).disabled).toBe(false);
    expect((container.querySelector("[data-testid=git-pr-btn]") as HTMLButtonElement).disabled).toBe(true);
    await act(async () => {
      (container.querySelector("[data-testid=git-stage-btn]") as HTMLButtonElement).click();
    });
    expect(broker.requestWithOperation).not.toHaveBeenCalled();
    expect(confirmSpy).toHaveBeenCalled();
    confirmSpy.mockReturnValue(true);
    await act(async () => {
      (container.querySelector("[data-testid=git-stage-btn]") as HTMLButtonElement).click();
    });
    expect(broker.requestWithOperation).toHaveBeenCalledWith(
      "git.stage",
      expect.stringContaining("proj-1"),
      expect.objectContaining({ project_id: "proj-1", worktree_id: "wt-1", path: project.worktrees?.[0]?.path, approved: true }),
    );
    await act(async () => {
      (container.querySelector("[data-testid=git-push-btn]") as HTMLButtonElement).click();
    });
    expect(broker.requestWithOperation).toHaveBeenCalledWith(
      "git.push",
      expect.stringContaining("wt-1"),
      expect.objectContaining({ project_id: "proj-1", worktree_id: "wt-1", approved: true }),
      600_000,
    );
    await act(async () => {
      setNativeValue(select, "wt-2");
    });
    expect((container.querySelector("[data-testid=git-pr-btn]") as HTMLButtonElement).disabled).toBe(false);
    expect(container.querySelector("[data-testid=diff-target-meta]")?.textContent).toContain("Pushed");
    expect(container.querySelector("[data-testid=diff-target-meta] a")?.getAttribute("href")).toBe("https://example.test/pr/2");
    await act(async () => {
      (container.querySelector("[data-testid=git-pr-btn]") as HTMLButtonElement).click();
    });
    expect(broker.requestWithOperation).toHaveBeenCalledWith(
      "git.pr.create",
      expect.stringContaining("wt-2"),
      expect.objectContaining({ project_id: "proj-1", worktree_id: "wt-2", approved: true }),
      45_000,
    );
    await act(async () => {
      await Promise.resolve();
    });
    expect(container.querySelector("[data-testid=git-pr-url]")?.textContent).toContain("https://example.test/pr/1");
  });

  it("uses a fresh operation key after a timed-out push and a new commit", async () => {
    let head = "head-one";
    const makeProject = (): Project => ({
      id: "proj-op",
      path: "/tmp/openbrowser-op",
      name: "openbrowser",
      branch: "main",
      head: "abcdef0123456789",
      dirty: false,
      changed_files: 0,
      is_default: true,
      worktrees: [
        {
          id: "wt-op",
          slug: "task-op",
          path: "/tmp/openbrowser-op/.worktrees/task-op",
          branch: "agent/task-op",
          owned: true,
          pushed: false,
          pr_url: null,
          created_at_ms: 1,
          head,
        },
      ],
    });
    const project = makeProject();
    const operationCalls: Array<{ method: string; key: string }> = [];
    const broker = makeMockBroker(async (method) => {
      if (method === "project.diff") return { diff: "" };
      if (method === "project.list") return { projects: [makeProject()] };
      if (method === "git.commit") return { committed: true };
      return {};
    });
    let pushes = 0;
    broker.requestWithOperation = vi.fn(async (method: string, key: string, params?: Record<string, unknown>) => {
      operationCalls.push({ method, key });
      if (method === "git.push") {
        pushes += 1;
        if (pushes === 1) throw new Error("timed out");
        return { pushed: true };
      }
      if (method === "git.commit") {
        head = "head-two";
        return { committed: true };
      }
      return (broker.request as unknown as (method: string, params?: Record<string, unknown>) => Promise<unknown>)(method, params);
    }) as unknown as typeof broker.requestWithOperation;
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);
    await act(async () => {
      root.render(<DiffPanel broker={broker} project={project} />);
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=git-push-btn]") as HTMLButtonElement).click();
    });
    await settle();
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=git-commit-message]") as HTMLInputElement, "new commit");
    });
    await act(async () => {
      (container.querySelector("[data-testid=git-commit-btn]") as HTMLButtonElement).click();
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=git-push-btn]") as HTMLButtonElement).click();
    });
    await settle();
    expect(confirmSpy).toHaveBeenCalled();
    const pushCalls = operationCalls.filter((call) => call.method === "git.push");
    expect(pushCalls).toHaveLength(2);
    expect(pushCalls[0]?.key).toContain("head-one");
    expect(pushCalls[1]?.key).toContain("head-two");
    expect(pushCalls[1]?.key).not.toBe(pushCalls[0]?.key);
  });

  it("ignores a stale main-checkout diff response after worktree selection (T3-GAP-08)", async () => {
    const project: Project = {
      id: "proj-race",
      path: "/tmp/openbrowser-race",
      name: "openbrowser",
      branch: "main",
      head: "abcdef0123456789",
      dirty: false,
      changed_files: 0,
      is_default: true,
      worktrees: [
        { id: "wt-race", slug: "race-wt", path: "/tmp/openbrowser-race/.worktrees/race-wt", branch: "agent/race-wt", owned: true, pushed: false, pr_url: null, created_at_ms: 1 },
      ],
    };
    let resolveMain: (value: unknown) => void = () => undefined;
    let mainRequest: Promise<unknown> | null = null;
    const broker = makeMockBroker((method, params) => {
      if (method !== "project.diff") return Promise.resolve({});
      if (!(params as any)?.worktree_id) {
        mainRequest = new Promise((resolve) => {
          resolveMain = resolve;
        });
        return mainRequest;
      }
      return Promise.resolve({ diff: "diff --git a/README.md b/README.md\n+worktree change" });
    });
    await act(async () => {
      root.render(<DiffPanel broker={broker} project={project} />);
    });
    expect(mainRequest).not.toBeNull();
    await settle();
    expect(container.querySelector(".diff-view")?.textContent).toContain("worktree change");
    await act(async () => {
      resolveMain({ diff: "" });
      await Promise.resolve();
    });
    await settle();
    expect(container.querySelector(".diff-view")?.textContent).toContain("worktree change");
    expect(container.querySelector("[data-testid=diff-empty-view]")).toBeNull();
  });

  it("starts DiffPanel and PullRequestPanel on the exact worktree chosen from a worktree card", async () => {
    const project: Project = {
      id: "proj-select",
      path: "/tmp/openbrowser-select",
      name: "openbrowser",
      branch: "main",
      head: "abcdef0123456789",
      dirty: false,
      changed_files: 0,
      is_default: true,
      worktrees: [
        { id: "wt-1", slug: "task-one", path: "/tmp/openbrowser-select/.worktrees/task-one", branch: "agent/task-one", owned: true, pushed: false, pr_url: null, created_at_ms: 1 },
        { id: "wt-2", slug: "task-two", path: "/tmp/openbrowser-select/.worktrees/task-two", branch: "agent/task-two", owned: true, pushed: true, pr_url: "https://example.test/pr/2", created_at_ms: 2 },
      ],
    };
    const diffPayloads: Array<Record<string, unknown>> = [];
    const prPayloads: Array<Record<string, unknown>> = [];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.diff") {
        diffPayloads.push(params ?? {});
        return { diff: "diff --git a/a b/a" };
      }
      if (method === "project.pull_request") {
        prPayloads.push(params ?? {});
        return { available: false, reason: "no pull request" };
      }
      if (method === "git.pr.checks") return { checks: [], state: "ok", stale: false, error: null };
      if (method === "links.list") return { items: [], state: "ok", stale: false, error: null };
      if (method === "issues.list") return { items: [], state: "ok", stale: false, error: null };
      if (method === "workflow_runs.list") return { runs: [], state: "ok", stale: false, error: null };
      return {};
    });
    await act(async () => {
      root.render(<DiffPanel broker={broker} project={project} initialWorktreeId="wt-2" />);
    });
    await settle();
    expect((container.querySelector("[data-testid=diff-worktree-select]") as HTMLSelectElement).value).toBe("wt-2");
    expect(diffPayloads.some((payload) => payload.worktree_id === "wt-2")).toBe(true);
    expect(diffPayloads.every((payload) => payload.worktree_id !== "wt-1")).toBe(true);

    await act(async () => {
      root.render(<PullRequestPanel broker={broker} project={project} initialWorktreeId="wt-1" />);
    });
    await settle();
    expect((container.querySelector("[data-testid=pr-worktree-select]") as HTMLSelectElement).value).toBe("wt-1");
    expect(prPayloads.some((payload) => payload.worktree_id === "wt-1")).toBe(true);
    expect(prPayloads.every((payload) => payload.worktree_id !== "wt-2")).toBe(true);
  });

  it("ignores a stale main-checkout pull request response after worktree selection (T3-GAP-07)", async () => {
    const project: Project = {
      id: "proj-pr-race",
      path: "/tmp/openbrowser-pr-race",
      name: "openbrowser",
      branch: "main",
      head: "abcdef0123456789",
      dirty: false,
      changed_files: 0,
      is_default: true,
      worktrees: [
        { id: "wt-pr", slug: "pr-wt", path: "/tmp/openbrowser-pr-race/.worktrees/pr-wt", branch: "agent/pr-wt", owned: true, pushed: true, pr_url: "https://example.test/pr/2", created_at_ms: 1 },
      ],
    };
    let resolveMain: (value: unknown) => void = () => undefined;
    let mainRequest: Promise<unknown> | null = null;
    const pr = (number: number) => ({
      available: true,
      pull_request: { number, title: `Worktree PR ${number}`, state: "OPEN", headRefName: "agent/pr-wt", baseRefName: "main", url: `https://example.test/pr/${number}`, statusCheckRollup: [] },
    });
    const broker = makeMockBroker((method, params) => {
      if (method === "project.pull_request") {
        if (!(params as any)?.worktree_id) {
          mainRequest = new Promise((resolve) => {
            resolveMain = resolve;
          });
          return mainRequest;
        }
        return Promise.resolve(pr(2));
      }
      if (method === "git.pr.checks") return Promise.resolve({ checks: [], state: "ok", stale: false, error: null });
      if (method === "links.list") return Promise.resolve({ items: [], state: "ok", stale: false, error: null });
      if (method === "issues.list") return Promise.resolve({ items: [], state: "ok", stale: false, error: null });
      if (method === "workflow_runs.list") return Promise.resolve({ runs: [], state: "ok", stale: false, error: null });
      return Promise.resolve({});
    });
    await act(async () => {
      root.render(<PullRequestPanel broker={broker} project={project} />);
    });
    expect(mainRequest).not.toBeNull();
    await settle();
    expect(container.querySelector("[data-testid=pr-card]")?.textContent).toContain("#2 Worktree PR 2");
    await act(async () => {
      resolveMain(pr(1));
      await Promise.resolve();
    });
    await settle();
    expect(container.querySelector("[data-testid=pr-card]")?.textContent).toContain("#2 Worktree PR 2");
    expect(container.querySelector("[data-testid=pr-card]")?.textContent).not.toContain("#1");
  });

  it("keeps the main checkout read-only when no worktree is selected (T3-GAP-08)", async () => {
    const project: Project = {
      id: "proj-1",
      path: "/tmp/openbrowser",
      name: "openbrowser",
      branch: "main",
      head: "abcdef0123456789",
      dirty: false,
      changed_files: 0,
      is_default: true,
      worktrees: [],
    };
    const broker = makeMockBroker(async (method) => (method === "project.diff" ? { diff: "" } : {}));
    await act(async () => {
      root.render(<DiffPanel broker={broker} project={project} />);
    });
    expect((container.querySelector("[data-testid=diff-worktree-select]") as HTMLSelectElement).value).toBe("");
    expect((container.querySelector("[data-testid=git-write-empty]") as HTMLElement).textContent).toContain("No worktree yet");
    for (const id of ["git-stage-btn", "git-commit-btn", "git-push-btn", "git-pr-btn"]) {
      expect((container.querySelector(`[data-testid=${id}]`) as HTMLButtonElement).disabled).toBe(true);
    }
  });

  it("renders pull request, checks, linked threads, linked issues, and workflow runs with stale notes (T3-GAP-07)", async () => {
    const project: Project = {
      id: "proj-1",
      path: "/tmp/openbrowser",
      name: "openbrowser",
      branch: "main",
      head: "abcdef0123456789",
      dirty: false,
      changed_files: 0,
      is_default: true,
      worktrees: [
        { id: "wt-2", slug: "task-two", path: "/tmp/openbrowser/.worktrees/task-two", branch: "agent/task-two", owned: true, pushed: true, pr_url: "https://example.test/pr/2", created_at_ms: 2 },
      ],
    };
    const broker = makeMockBroker(async (method) => {
      if (method === "project.pull_request") {
        return {
          available: true,
          pull_request: { number: 2, title: "Add agent workspace", state: "OPEN", headRefName: "agent/task-two", baseRefName: "main", url: "https://example.test/pr/2", statusCheckRollup: [] },
        };
      }
      if (method === "git.pr.checks") {
        return {
          checks: [{ id: "c1", name: "unit-tests", status: "completed", conclusion: "success", url: "https://example.test/check/1" }],
          state: "ok",
          stale: false,
          error: null,
        };
      }
      if (method === "links.list") {
        return { items: [{ id: "t-1", title: "Agent workspace thread", status: "working" }], state: "ok", stale: false, error: null };
      }
      if (method === "issues.list") {
        return { items: [{ number: 7, title: "Worktree cleanup", state: "open", url: "https://example.test/issues/7" }], state: "stale", stale: true, error: "gh unavailable: rate limited" };
      }
      if (method === "workflow_runs.list") {
        return { runs: [{ id: "r-1", name: "Tests", status: "completed", conclusion: "success", url: "https://example.test/runs/1" }], state: "ok", stale: false, error: null };
      }
      return {};
    });
    await act(async () => {
      root.render(<PullRequestPanel broker={broker} project={project} />);
    });
    expect(container.querySelector("[data-testid=pr-card]")?.textContent).toContain("#2 Add agent workspace");
    expect(container.querySelector("[data-testid=pr-checks-card]")?.textContent).toContain("unit-tests");
    expect(container.querySelector("[data-testid=pr-links-card]")?.textContent).toContain("Agent workspace thread");
    expect(container.querySelector("[data-testid=pr-issues-card]")?.textContent).toContain("Worktree cleanup");
    expect(container.querySelector("[data-testid=pr-issues-note]")?.textContent).toContain("Stale: gh unavailable");
    expect(container.querySelector("[data-testid=pr-runs-card]")?.textContent).toContain("Tests");
    expect((container.querySelector("[data-testid=pr-worktree-select]") as HTMLSelectElement).value).toBe("wt-2");
  });

  it("shows thread list loading, empty, no-results, and error states with retry (T3-GAP-05)", async () => {
    const onSearch = vi.fn();
    const onRetry = vi.fn();
    const base = {
      threads: [] as WorkspaceThread[],
      activeThreadId: null,
      query: "",
      onSelect: vi.fn(),
      onCreate: vi.fn(),
      onSearch,
      onTogglePin: vi.fn(),
      onDropFile: vi.fn(),
      approvalThreadIds: new Set<string>(),
      hidden: false,
      width: 280,
      onWidthChange: vi.fn(),
    };

    await act(async () => {
      root.render(<ThreadList {...base} loading />);
    });
    expect(container.querySelector("[data-testid=thread-list-skeleton]")).not.toBeNull();
    expect(container.querySelector("[data-testid=thread-list-empty]")).toBeNull();

    await act(async () => {
      root.render(<ThreadList {...base} loading={false} />);
    });
    expect(container.querySelector("[data-testid=thread-list-empty]")?.textContent).toContain("No threads yet");

    await act(async () => {
      root.render(<ThreadList {...base} loading={false} query="zzz-no-match" />);
    });
    expect(container.querySelector("[data-testid=thread-list-no-results]")?.textContent).toContain("zzz-no-match");
    await act(async () => {
      (container.querySelector("[data-testid=thread-list-no-results] button") as HTMLButtonElement).click();
    });
    expect(onSearch).toHaveBeenCalledWith("");

    await act(async () => {
      root.render(<ThreadList {...base} loading={false} error="Could not load threads" onRetry={onRetry} />);
    });
    const alert = container.querySelector("[data-testid=thread-list-error]");
    expect(alert?.getAttribute("role")).toBe("alert");
    await act(async () => {
      (container.querySelector("[data-testid=thread-list-retry]") as HTMLButtonElement).click();
    });
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("shows targeted spinners for thread pin, attachment, and non-empty thread refresh", async () => {
    const thread = makeThread();
    const base = {
      broker: makeMockBroker(async () => ({})),
      threads: [thread],
      activeThreadId: null,
      query: "",
      onSelect: vi.fn(),
      onCreate: vi.fn(),
      onSearch: vi.fn(),
      onTogglePin: vi.fn(),
      onDropFile: vi.fn(),
      approvalThreadIds: new Set<string>(),
      hidden: false,
      width: 280,
      onWidthChange: vi.fn(),
    };

    await act(async () => {
      root.render(<ThreadList {...base} busyAction={{ kind: "pin", threadId: thread.thread_id }} />);
    });
    const pin = container.querySelector(`[data-testid=thread-pin-${thread.thread_id}]`) as HTMLButtonElement;
    expect(pin).not.toBeNull();
    expect(pin.disabled).toBe(true);
    expect(pin.getAttribute("data-loading")).toBe("true");
    expect(pin.querySelector(".spinner")).not.toBeNull();
    expect(container.querySelector(`[data-testid=thread-attach-spinner-${thread.thread_id}]`)).toBeNull();

    await act(async () => {
      root.render(<ThreadList {...base} busyAction={{ kind: "attach", threadId: thread.thread_id }} />);
    });
    const row = container.querySelector("[data-testid=thread-row]") as HTMLElement;
    const attachSpinner = container.querySelector(`[data-testid=thread-attach-spinner-${thread.thread_id}]`) as HTMLElement | null;
    expect(row.getAttribute("aria-busy")).toBe("true");
    expect(attachSpinner?.classList.contains("spinner")).toBe(true);
    expect(container.querySelector(`[data-testid=thread-pin-${thread.thread_id}] .spinner`)).toBeNull();

    await act(async () => {
      root.render(<ThreadList {...base} loading busyAction={null} />);
    });
    expect(container.querySelector("[data-testid=thread-list-skeleton]")).toBeNull();
    const refreshSpinner = container.querySelector("[data-testid=thread-list-refresh-spinner]");
    expect(refreshSpinner?.classList.contains("spinner")).toBe(true);
    expect(container.querySelector("[data-testid=thread-row]")).not.toBeNull();
  });

  it("renders thread row metadata, resolved capability labels, draft badge, and queue badge (T3-GAP-05)", async () => {
    const onSelect = vi.fn();
    const thread = makeThread({
      draft: true,
      pending_queue_count: 2,
      pr_url: "https://github.com/example/repo/pull/9",
    });
    await act(async () => {
      root.render(
        <ThreadList
          threads={[thread]}
          activeThreadId="t-1"
          query=""
          onSelect={onSelect}
          onCreate={vi.fn()}
          onSearch={vi.fn()}
          onTogglePin={vi.fn()}
          onDropFile={vi.fn()}
          approvalThreadIds={new Set<string>()}
          hidden={false}
          width={280}
          onWidthChange={vi.fn()}
          capabilities={testCapabilities}
        />,
      );
    });
    const row = container.querySelector("[data-testid=thread-row]") as HTMLElement;
    expect(row.getAttribute("data-thread-id")).toBe("t-1");
    expect(row.getAttribute("data-queue-count")).toBe("2");
    expect(row.getAttribute("data-draft")).toBe("true");
    expect(row.className).toContain("selected");
    expect(container.querySelector("[data-testid=thread-project-group] .group-heading")?.textContent).toContain("openbrowser");
    const text = row.textContent ?? "";
    expect(text).toContain("feat/queue");
    expect(text).toContain("/tmp/worktrees/queue");
    expect(text).toContain("Codex CLI");
    expect(text).toContain("GPT-5 Codex");
    expect(text).toContain("High");
    expect(row.querySelector("[data-testid=thread-status-label]")?.textContent).toBe("working");
    expect(row.querySelector("[data-testid=thread-draft-badge]")?.textContent).toBe("Draft");
    expect(row.querySelector("[data-testid=thread-queue-badge]")?.textContent).toContain("2 queued");
    await act(async () => {
      row.click();
    });
    expect(onSelect).toHaveBeenCalledWith("t-1");
    await act(async () => {
      row.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });
    expect(onSelect).toHaveBeenCalledTimes(2);
  });

  it("groups threads under project folders and keeps archived threads separate", async () => {
    const threads = [
      makeThread({ thread_id: "t-1", project: "openbrowser", title: "Openbrowser working", updated_at_ms: 300 }),
      makeThread({ thread_id: "t-2", project: "openbrowser", title: "Openbrowser settled", updated_at_ms: 200, status: "settled" }),
      makeThread({ thread_id: "t-3", project: "docs-site", title: "Docs task", updated_at_ms: 400 }),
      makeThread({ thread_id: "t-4", project: "", title: "Loose task", updated_at_ms: 100 }),
      makeThread({ thread_id: "t-5", project: "openbrowser", title: "Old task", archived: true, updated_at_ms: 50 }),
    ];
    await act(async () => {
      root.render(
        <ThreadList
          threads={threads}
          activeThreadId={null}
          query=""
          onSelect={vi.fn()}
          onCreate={vi.fn()}
          onSearch={vi.fn()}
          onTogglePin={vi.fn()}
          onDropFile={vi.fn()}
          approvalThreadIds={new Set<string>()}
          hidden={false}
          width={280}
          onWidthChange={vi.fn()}
        />,
      );
    });
    const groups = [...container.querySelectorAll("[data-testid=thread-project-group]")];
    expect(groups.map((group) => group.getAttribute("data-project"))).toEqual(["docs-site", "openbrowser", null]);
    expect(groups.map((group) => group.querySelector(".group-label")?.textContent)).toEqual(["docs-site", "openbrowser", "No project"]);
    expect(groups.map((group) => group.querySelector(".group-count")?.textContent)).toEqual(["1", "2", "1"]);
    const openbrowser = groups[1];
    expect([...openbrowser.querySelectorAll("[data-testid=thread-row]")].map((row) => row.getAttribute("data-thread-id"))).toEqual(["t-1", "t-2"]);
    const archived = container.querySelector("[data-testid=thread-archived-group]") as HTMLElement;
    expect(archived.querySelector(".group-heading")?.getAttribute("aria-expanded")).toBe("false");
    expect(archived.querySelectorAll("[data-testid=thread-row]")).toHaveLength(0);
    await act(async () => {
      (archived.querySelector(".group-heading") as HTMLButtonElement).click();
    });
    expect(archived.querySelector(".group-heading")?.getAttribute("aria-expanded")).toBe("true");
    expect(archived.querySelector("[data-testid=thread-row]")?.textContent).toContain("Old task");
    expect(archived.querySelector("[data-testid=thread-row]")?.textContent).toContain("openbrowser");
  });

  it("shows readable project names for absolute paths and keeps the full project identity", async () => {
    const posix = "/Users/test/work/harbor";
    const windows = "C:\\work\\booking-desk-application";
    const threads = [
      makeThread({ thread_id: "t-posix", project: posix, title: "Harbor task", updated_at_ms: 300 }),
      makeThread({ thread_id: "t-windows", project: windows, title: "Desk task", updated_at_ms: 200 }),
      makeThread({ thread_id: "t-archived", project: posix, title: "Old harbor task", archived: true, updated_at_ms: 100 }),
    ];
    await act(async () => {
      root.render(
        <ThreadList
          threads={threads}
          activeThreadId={null}
          query=""
          onSelect={vi.fn()}
          onCreate={vi.fn()}
          onSearch={vi.fn()}
          onTogglePin={vi.fn()}
          onDropFile={vi.fn()}
          approvalThreadIds={new Set<string>()}
          hidden={false}
          width={280}
          onWidthChange={vi.fn()}
        />,
      );
    });
    const groups = [...container.querySelectorAll("[data-testid=thread-project-group]")];
    expect(groups.map((group) => group.getAttribute("data-project"))).toEqual([posix, windows]);
    expect(groups.map((group) => group.querySelector(".group-label")?.textContent)).toEqual([
      "harbor",
      "booking-desk-application",
    ]);
    expect(groups.map((group) => group.querySelector(".group-label")?.getAttribute("title"))).toEqual([posix, windows]);
    const archived = container.querySelector("[data-testid=thread-archived-group]") as HTMLElement;
    await act(async () => {
      (archived.querySelector(".group-heading") as HTMLButtonElement).click();
    });
    const archivedProject = archived.querySelector("[data-testid=thread-row] .thread-meta span") as HTMLElement;
    expect(archivedProject.textContent).toBe("harbor");
    expect(archivedProject.getAttribute("title")).toBe(posix);
  });

  it("renders the thread queue panel, blocks send while paused, and resumes or cancels queued messages (T3-SB-03)", async () => {
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: testCapabilities,
      selection: testSelection,
      host: testCapabilities.host,
    });
    const queue: ThreadQueueState = {
      thread_id: "t-1",
      state: "paused",
      active_run_id: null,
      active_permission_mode: null,
      paused: true,
      next_order_seq: 2,
      queue: [
        { queue_id: "q-1", thread_id: "t-1", prompt: "Run the tests", permission_mode: "supervised", order_seq: 1, created_at_ms: 1, status: "queued" },
      ],
      steers: [
        { steer_id: "s-1", run_id: "r-1", thread_id: "t-1", instruction: "Focus on parser", effective_permission_mode: "supervised", created_at_ms: 1 },
      ],
      draft: null,
    };
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue };
      if (method === "thread.queue.resume") return { resumed: true, run: null };
      if (method === "thread.queue.cancel") return { cancelled: { queue_id: "q-1" } };
      return {};
    });
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    await settle();

    const panel = container.querySelector("[data-testid=thread-queue-panel]") as HTMLElement;
    expect(panel).not.toBeNull();
    expect(panel.getAttribute("data-paused")).toBe("true");
    expect(panel.textContent).toContain("Run the tests");
    expect(panel.textContent).not.toContain("Focus on parser");
    expect(container.querySelector("[data-testid=thread-steer-item]")).toBeNull();
    expect(panel.textContent).toContain("Paused after stop");
    expect(container.querySelector("[data-testid=queue-paused-note]")).not.toBeNull();

    await act(async () => {
      setNativeValue(container.querySelector("#thread-composer") as HTMLTextAreaElement, "Another message");
    });
    expect((container.querySelector("[data-testid=send-message]") as HTMLButtonElement).disabled).toBe(true);

    await act(async () => {
      (container.querySelector("[data-testid=thread-queue-resume]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("thread.queue.resume", { thread_id: "t-1" });

    await act(async () => {
      (container.querySelector("[data-testid=thread-queue-cancel]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("thread.queue.cancel", { thread_id: "t-1", queue_id: "q-1" });
  });

  it("restores the server draft, debounces draft saves, and discards empty drafts (T3-SB-04)", async () => {
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: testCapabilities,
      selection: testSelection,
      host: testCapabilities.host,
    });
    let serverDraft = "Draft from server";
    const broker = makeMockBroker(async (method, params) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") {
        return {
          queue: {
            thread_id: "t-1",
            state: "idle",
            active_run_id: null,
            active_permission_mode: null,
            paused: false,
            next_order_seq: 1,
            queue: [],
            steers: [],
            draft: serverDraft ? { thread_id: "t-1", content: serverDraft, harness_id: "codex", model_id: "gpt-5-codex", effort_id: "high", permission_mode: "supervised", updated_at_ms: 1 } : null,
          },
        };
      }
      if (method === "thread.draft.save") {
        serverDraft = String(params?.content ?? "");
        return { draft: { thread_id: "t-1", content: serverDraft } };
      }
      if (method === "thread.draft.discard") {
        serverDraft = "";
        return { discarded: true };
      }
      return {};
    });
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    expect(textarea.value).toBe("Draft from server");
    expect(container.querySelector("[data-testid=thread-draft-status]")?.textContent).toBe("Draft saved");

    await act(async () => {
      setNativeValue(textarea, "Edited draft");
    });
    await settle(620);
    expect(broker.request).toHaveBeenCalledWith("thread.draft.save", {
      thread_id: "t-1",
      content: "Edited draft",
      harness_id: "codex",
      model_id: "gpt-5-codex",
      effort_id: "high",
      permission_mode: "supervised",
    });
    expect(container.querySelector("[data-testid=thread-draft-status]")?.textContent).toBe("Draft saved");

    await act(async () => {
      setNativeValue(textarea, "");
    });
    await settle(520);
    expect(broker.request).toHaveBeenCalledWith("thread.draft.discard", { thread_id: "t-1" });
    expect(container.querySelector("[data-testid=thread-draft-status]")).toBeNull();
  });

  it("shows a spinner on the draft status while the draft save is in flight", async () => {
    useWorkspaceStore.setState({ status: "connected", capabilities: testCapabilities, selection: testSelection, host: testCapabilities.host });
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "thread.draft.save") {
        await gate;
        return { draft: { thread_id: "t-1", content: "Draft in flight" } };
      }
      return {};
    });
    await act(async () => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "Draft in flight");
    });
    await settle(620);
    const status = container.querySelector("[data-testid=thread-draft-status]");
    expect(status?.textContent).toContain("Saving");
    expect(status?.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    await settle();
    expect(container.querySelector("[data-testid=thread-draft-status]")?.textContent).toBe("Draft saved");
  });

  it.each([
    { start: "succeeds", typed: "Next question", kept: "Next question" },
    { start: "fails", typed: "", kept: "First question" },
    { start: "fails", typed: "Next question", kept: "Next question" },
  ])("keeps the right text in the message box when a send $start and '$typed' was typed", async ({ start, typed, kept }) => {
    useWorkspaceStore.setState({ status: "connected", capabilities: testCapabilities, selection: testSelection, host: testCapabilities.host });
    let release: () => void = () => undefined;
    const answered = new Promise<void>((resolve) => { release = resolve; });
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "run.start") {
        await answered;
        if (start === "fails") throw new Error("Codex is not installed");
        return { run_id: "run-1", thread_id: "t-1", status: "running" };
      }
      return {};
    });
    await act(async () => {
      root.render(<ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />);
    });
    await settle();
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => { setNativeValue(textarea, "First question"); });
    await act(async () => { (container.querySelector("[data-testid=send-message]") as HTMLButtonElement).click(); });
    expect(textarea.value).toBe("");
    if (typed) await act(async () => { setNativeValue(textarea, typed); });
    await act(async () => { release(); });
    await settle();
    expect(textarea.value).toBe(kept);
  });

  it("saves a draft typed before the initial thread load resolves (T3-SB-04 race)", async () => {
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: testCapabilities,
      selection: testSelection,
      host: testCapabilities.host,
    });
    let releaseLoad: () => void = () => undefined;
    const loadGate = new Promise<void>((resolve) => {
      releaseLoad = resolve;
    });
    let serverDraft = "";
    const broker = makeMockBroker(async (method, params) => {
      if (method === "thread.get") {
        await loadGate;
        return { messages: [], queue: null };
      }
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "thread.draft.save") {
        serverDraft = String(params?.content ?? "");
        return { draft: { thread_id: "t-1", content: serverDraft } };
      }
      if (method === "thread.draft.discard") {
        serverDraft = "";
        return { discarded: true };
      }
      return {};
    });
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    expect(textarea).not.toBeNull();
    await act(async () => {
      setNativeValue(textarea, "Typed before load");
    });
    await act(async () => {
      releaseLoad();
      await loadGate;
    });
    await settle(620);
    expect(broker.request).toHaveBeenCalledWith(
      "thread.draft.save",
      expect.objectContaining({ thread_id: "t-1", content: "Typed before load" }),
    );
    expect(container.querySelector("[data-testid=thread-draft-status]")?.textContent).toBe("Draft saved");
  });

  it("queues the follow-up from Enter and the button while an agent works, even when the saved preference says steer (T3-SB-05, T3-SET-04)", async () => {
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: testCapabilities,
      selection: testSelection,
      host: testCapabilities.host,
      preferences: { followup_mode: "steer" },
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [activeRunFixture] };
      if (method === "run.get") return { run: activeRunFixture };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "thread.queue.add") return { queued: { queue_id: "q-1" } };
      if (method === "thread.draft.discard") return { discarded: true };
      return {};
    });
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    await settle();
    expect(container.querySelector("[data-testid=run-state]")?.getAttribute("data-status")).toBe("streaming");

    const steerControl = Array.from(container.querySelectorAll("button")).find(
      (button) => (button.textContent ?? "").trim() === "Steer",
    );
    expect(steerControl).toBeUndefined();

    const textarea = container.querySelector("#thread-composer") as HTMLTextAreaElement;
    await act(async () => {
      setNativeValue(textarea, "Follow up task");
    });
    const queueButton = container.querySelector("[data-testid=queue-followup]") as HTMLButtonElement;
    expect(queueButton).not.toBeNull();
    expect(container.querySelector("[data-testid=steer-run]")).toBeNull();
    expect(container.querySelector("[data-testid=send-message]")).toBeNull();
    await act(async () => {
      queueButton.click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("thread.queue.add", {
      thread_id: "t-1",
      prompt: "Follow up task",
      harness_id: "codex",
      model_id: "gpt-5-codex",
      effort_id: "high",
      permission_mode: "supervised",
    });

    await act(async () => {
      setNativeValue(textarea, "Enter queues");
    });
    await act(async () => {
      textarea.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("thread.queue.add", {
      thread_id: "t-1",
      prompt: "Enter queues",
      harness_id: "codex",
      model_id: "gpt-5-codex",
      effort_id: "high",
      permission_mode: "supervised",
    });

    await act(async () => {
      setNativeValue(textarea, "Modifier still queues");
    });
    await act(async () => {
      textarea.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", metaKey: true, bubbles: true }));
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("thread.queue.add", {
      thread_id: "t-1",
      prompt: "Modifier still queues",
      harness_id: "codex",
      model_id: "gpt-5-codex",
      effort_id: "high",
      permission_mode: "supervised",
    });
    expect(broker.request.mock.calls.some(([method]) => method === "thread.queue.steer")).toBe(false);
  });

  it("ignores Escape for stopping the active run while a dialog is open", async () => {
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: testCapabilities,
      selection: testSelection,
      host: testCapabilities.host,
      preferences: { followup_mode: "steer" },
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [activeRunFixture] };
      if (method === "run.get") return { run: activeRunFixture };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      if (method === "run.stop")
        return {
          ...activeRunFixture,
          status: "cancelled",
          finished_at_ms: 3,
          receipt: { process_group_alive: false, leader_alive: false },
        };
      return {};
    });
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    await settle();
    expect(container.querySelector("[data-testid=run-state]")?.getAttribute("data-status")).toBe("streaming");

    const dialog = document.createElement("div");
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    document.body.appendChild(dialog);
    try {
      await act(async () => {
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
      });
      await settle();
      expect(broker.request).not.toHaveBeenCalledWith("run.stop", expect.anything());
    } finally {
      dialog.remove();
    }

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("run.stop", { run_id: "r-1" });
  });

  it("renders live workers inline or as a Subagents inspector link from the stored Chat preference (T3-SET-04)", async () => {
    const runWithWorkers: AgentRun = {
      ...activeRunFixture,
      subagents: [
        {
          agent_id: "worker-tax",
          name: "tax-rules",
          harness_id: "codex",
          model_id: "gpt-5-codex",
          task: "Fix EU tax",
          status: "working",
          summary: "Inspecting",
          action: "spawn_agent",
          call_id: "call-1",
          permission_mode: "supervised",
          started_at_ms: 1,
          updated_at_ms: 2,
          finished_at_ms: null,
        },
      ],
    };
    const renderView = async (preference: "inline" | "side-panel") => {
      useWorkspaceStore.setState({
        status: "connected",
        capabilities: testCapabilities,
        selection: testSelection,
        host: testCapabilities.host,
        preferences: { subagent_surface: preference },
      });
      const broker = makeMockBroker(async (method) => {
        if (method === "thread.get") return { messages: [], queue: null };
        if (method === "run.list") return { runs: [runWithWorkers] };
        if (method === "run.get") return { run: runWithWorkers };
        if (method === "audit.list") return { events: [] };
        if (method === "thread.queue.list") return { queue: null };
        return {};
      });
      await act(async () => {
        root.render(
          <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={openWorkers} />,
        );
      });
      await settle();
    };
    const openWorkers = vi.fn();

    await renderView("side-panel");
    expect(container.querySelector("[data-testid=run-worker-worker-tax]")).toBeNull();
    const summary = container.querySelector("[data-testid=run-workers-open-inspector]") as HTMLButtonElement;
    expect(summary?.getAttribute("data-subagent-surface")).toBe("side-panel");
    expect(summary?.textContent).toContain("1 worker started");
    await act(async () => {
      summary.click();
    });
    expect(openWorkers).toHaveBeenCalledTimes(1);

    await act(async () => {
      root.unmount();
    });
    root = createRoot(container);
    await renderView("inline");
    expect(container.querySelector("[data-testid=run-workers-open-inspector]")).toBeNull();
    expect(container.querySelector("[data-testid=run-worker-worker-tax]")?.getAttribute("data-status")).toBe("working");
  });

  it("keeps the newest thread load when an older response resolves late (thread load race)", async () => {
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: testCapabilities,
      selection: testSelection,
      host: testCapabilities.host,
    });
    let resolveStale: ((value: any) => void) | null = null;
    let threadGetCalls = 0;
    const broker = makeMockBroker(async (method) => {
      if (method === "thread.get") {
        threadGetCalls += 1;
        if (threadGetCalls === 1) {
          return await new Promise((resolve) => {
            resolveStale = resolve;
          });
        }
        return {
          messages: [
            {
              message_id: "m-1",
              thread_id: "t-1",
              role: "assistant",
              kind: "chat",
              content: "Newest assistant reply",
              metadata: { run_id: "r-1" },
              ts: 1,
            },
          ],
          queue: null,
        };
      }
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread()} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    await settle();
    expect(container.textContent).toContain("Newest assistant reply");

    await act(async () => {
      resolveStale?.({ messages: [], queue: null });
    });
    await settle();
    expect(container.textContent).toContain("Newest assistant reply");
  });

  it("persists only the newest selection when choices change quickly (selection race)", async () => {
    const raceHarness: HarnessCapability = {
      ...testHarness,
      models: [
        { id: "gpt-5-codex", name: "GPT-5 Codex", provider: "openai", efforts: [{ id: "low", name: "Low" }, { id: "high", name: "High" }], image_support: false },
        { id: "gpt-5-mini", name: "GPT-5 Mini", provider: "openai", efforts: [{ id: "minimal", name: "Minimal" }, { id: "max", name: "Max" }], image_support: false },
      ],
    };
    const raceCapabilities: Capabilities = { ...testCapabilities, harnesses: [raceHarness] };
    useWorkspaceStore.setState({
      status: "connected",
      capabilities: raceCapabilities,
      selection: { harness_id: "codex", model_id: "gpt-5-codex", effort_id: "high", permission_mode: "supervised", provider_id: "openai" },
      host: raceCapabilities.host,
    });
    let resolveFirstSelectionSet: ((value: any) => void) | null = null;
    let selectionSetCalls = 0;
    const broker = makeMockBroker(async (method) => {
      if (method === "selection.set") {
        selectionSetCalls += 1;
        if (selectionSetCalls === 1) {
          return await new Promise((resolve) => {
            resolveFirstSelectionSet = resolve;
          });
        }
        return {};
      }
      if (method === "thread.get") return { messages: [], queue: null };
      if (method === "run.list") return { runs: [] };
      if (method === "audit.list") return { events: [] };
      if (method === "thread.queue.list") return { queue: null };
      return {};
    });
    await act(async () => {
      root.render(
        <ThreadsView broker={broker} thread={makeThread({ effort_id: "high" })} onRefresh={vi.fn()} onRunTerminal={vi.fn()} onOpenWorkers={vi.fn()} />,
      );
    });
    await settle();
    expect(selectionSetCalls).toBe(0);

    const modelSelect = container.querySelector("[data-testid=thread-model-select]") as HTMLSelectElement;
    const effortSelect = container.querySelector("[data-testid=thread-effort-select]") as HTMLSelectElement;
    await act(async () => {
      setNativeValue(modelSelect, "gpt-5-mini");
    });
    await act(async () => {
      setNativeValue(effortSelect, "max");
    });
    await act(async () => {
      resolveFirstSelectionSet?.({});
    });
    await settle();

    const updates = broker.request.mock.calls.filter(([method]) => method === "thread.update");
    expect(updates.length).toBeGreaterThan(0);
    expect(updates[updates.length - 1][1]).toMatchObject({
      thread_id: "t-1",
      patch: { model_id: "gpt-5-mini", effort_id: "max" },
    });
    expect(updates.some(([, params]) => (params as any).patch?.effort_id === "minimal")).toBe(false);
  });
});
