import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import type { McpApplyReceipt, McpDiffPreview, McpTarget } from "../lib/mcp";
import { McpSettingsPane } from "./McpSettingsPane";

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

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>, status = "connected") {
  return {
    status,
    request: vi.fn(handler),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

async function settle(ms = 20) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

const codexTarget: McpTarget = {
  harness_id: "codex",
  relative_path: ".codex/config.toml",
  label: "Codex",
  format: "toml",
  servers_key: "mcp_servers",
  command_style: "string_args",
  env_field: "env",
  headers_field: "headers",
  remote_url_field: "url",
  supports_remote: true,
  supports_enabled_toggle: false,
  exists: true,
  readable: true,
  safe_to_edit: true,
  server_count: 1,
  servers: [
    {
      name: "existing",
      transport: "stdio",
      enabled: true,
      command: "node",
      args: ["server.js", "--stdio"],
      url: null,
      url_field: null,
      env_keys: ["API_TOKEN"],
      header_keys: [],
      redacted_config: {
        command: "node",
        args: ["server.js", "--stdio"],
        env: { API_TOKEN: "[REDACTED]" },
      },
    },
  ],
};

const claudeTarget: McpTarget = {
  harness_id: "claude-code",
  relative_path: ".claude.json",
  label: "Claude Code",
  format: "json",
  servers_key: "mcpServers",
  command_style: "string_args",
  env_field: "env",
  headers_field: "headers",
  remote_url_field: "url",
  supports_remote: true,
  supports_enabled_toggle: false,
  exists: true,
  readable: true,
  safe_to_edit: true,
  server_count: 0,
  servers: [],
};

const openCodeTarget: McpTarget = {
  harness_id: "opencode",
  relative_path: ".config/opencode/opencode.json",
  label: "OpenCode",
  format: "json",
  servers_key: "mcp",
  command_style: "argv_array",
  env_field: "environment",
  headers_field: "http_headers",
  remote_url_field: "url",
  supports_remote: true,
  supports_enabled_toggle: true,
  exists: false,
  readable: false,
  safe_to_edit: true,
  server_count: 0,
  servers: [],
};

const unsafeTarget: McpTarget = {
  harness_id: "antigravity",
  relative_path: ".gemini/config/mcp_config.json",
  label: "Antigravity MCP config",
  format: "json",
  servers_key: "mcpServers",
  command_style: "string_args",
  env_field: "env",
  headers_field: "headers",
  remote_url_field: "serverUrl",
  supports_remote: true,
  supports_enabled_toggle: false,
  exists: true,
  readable: false,
  safe_to_edit: false,
  server_count: 0,
  servers: [],
  error_code: "config_path_escape",
  error_message: "config_path_escape: refusing symlinked MCP config",
};

function targetsFixture(): McpTarget[] {
  return [
    structuredClone(codexTarget),
    structuredClone(claudeTarget),
    structuredClone(openCodeTarget),
    structuredClone(unsafeTarget),
  ];
}

function diffPreview(overrides: Partial<McpDiffPreview> = {}): McpDiffPreview {
  return {
    harness_id: "claude-code",
    relative_path: ".claude.json",
    servers_key: "mcpServers",
    base_sha256: "a".repeat(64),
    next_sha256: "b".repeat(64),
    added_servers: [],
    updated_servers: [],
    removed_servers: [],
    preserved_unknown_keys: ["customUserSetting"],
    redacted_before: { servers_key: "mcpServers", servers: {}, preserved_unknown_keys: ["customUserSetting"] },
    redacted_after: { servers_key: "mcpServers", servers: {}, preserved_unknown_keys: ["customUserSetting"] },
    changed: true,
    ...overrides,
  };
}

function applyReceipt(overrides: Partial<McpApplyReceipt> = {}): McpApplyReceipt {
  return {
    applied: true,
    changed: true,
    harness_id: "claude-code",
    relative_path: ".claude.json",
    servers_key: "mcpServers",
    base_sha256: "a".repeat(64),
    next_sha256: "b".repeat(64),
    added_servers: [],
    updated_servers: [],
    removed_servers: [],
    preserved_unknown_keys: ["customUserSetting"],
    receipt_id: "receipt-1",
    applied_at_ms: 1_700_000_000_000,
    ...overrides,
  };
}

describe("McpSettingsPane", () => {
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
    vi.restoreAllMocks();
  });

  it("discovers canonical targets, shows redacted server summaries, and refuses unsafe targets", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "mcp.inspect") return { targets: targetsFixture() };
      return {};
    });

    await act(async () => {
      root.render(<McpSettingsPane broker={broker} active />);
    });
    await settle();

    expect(container.querySelector("[data-testid=settings-mcp-pane]")).not.toBeNull();
    expect(container.querySelector("[data-testid=mcp-target-codex-codex-config-toml]")).not.toBeNull();
    expect(container.querySelector("[data-testid=mcp-target-claude-code-claude-json]")).not.toBeNull();
    expect(container.querySelector("[data-testid=mcp-target-opencode-config-opencode-opencode-json]")).not.toBeNull();
    expect(container.querySelector("[data-testid=mcp-target-antigravity-gemini-config-mcp-config-json]")).not.toBeNull();
    expect(container.querySelector("[data-testid=mcp-server-existing]")?.textContent).toContain("node server.js --stdio");
    expect(container.querySelector("[data-testid=mcp-server-existing]")?.textContent).toContain("Env keys: API_TOKEN");
    expect(container.textContent).not.toContain("sk-canary-secret-value");

    await act(async () => {
      (container.querySelector("[data-testid=mcp-target-antigravity-gemini-config-mcp-config-json]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=mcp-target-error]")?.textContent).toContain("not safe to edit");

    await act(async () => {
      (container.querySelector("[data-testid=mcp-target-opencode-config-opencode-opencode-json]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=mcp-missing-notice]")?.textContent).toContain("creates .config/opencode/opencode.json");

    await act(async () => {
      (container.querySelector("[data-testid=mcp-target-claude-code-claude-json]") as HTMLButtonElement).click();
    });
    expect(container.textContent).toContain("No MCP servers in this config.");
  });

  it("adds a server through redacted review, explicit consent, and an apply receipt", async () => {
    let inspectCalls = 0;
    const broker = makeMockBroker(async (method, params) => {
      if (method === "mcp.inspect") {
        inspectCalls += 1;
        if (inspectCalls === 1) return { targets: targetsFixture() };
        const targets = targetsFixture();
        targets[1].server_count = 1;
        targets[1].servers = [
          {
            name: "openbrowser",
            transport: "stdio",
            enabled: true,
            command: "openbrowser-ai",
            args: ["--mcp"],
            url: null,
            url_field: null,
            env_keys: ["MODE"],
            header_keys: [],
            redacted_config: { command: "openbrowser-ai", args: ["--mcp"], env: { MODE: "[REDACTED]" } },
          },
        ];
        return { targets };
      }
      if (method === "mcp.diff") {
        expect(params).toEqual({
          harness_id: "claude-code",
          relative_path: ".claude.json",
          servers: { openbrowser: { command: "openbrowser-ai", args: ["--mcp"], env: { MODE: "strict" } } },
        });
        return diffPreview({ added_servers: ["openbrowser"] });
      }
      if (method === "mcp.apply") {
        expect(params).toMatchObject({
          harness_id: "claude-code",
          relative_path: ".claude.json",
          confirmed: true,
          base_sha256: "a".repeat(64),
          next_sha256: "b".repeat(64),
          servers: { openbrowser: { command: "openbrowser-ai", args: ["--mcp"], env: { MODE: "strict" } } },
        });
        return applyReceipt({ added_servers: ["openbrowser"], receipt_id: "receipt-add" });
      }
      return {};
    });

    await act(async () => {
      root.render(<McpSettingsPane broker={broker} active />);
    });
    await settle();

    await act(async () => {
      (container.querySelector("[data-testid=mcp-target-claude-code-claude-json]") as HTMLButtonElement).click();
      (container.querySelector("[data-testid=mcp-add-server]") as HTMLButtonElement).click();
    });
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=mcp-server-name]") as HTMLInputElement, "openbrowser");
      setNativeValue(container.querySelector("[data-testid=mcp-command-input]") as HTMLInputElement, "openbrowser-ai");
      setNativeValue(container.querySelector("[data-testid=mcp-args-input]") as HTMLTextAreaElement, "--mcp");
      setNativeValue(container.querySelector("[data-testid=mcp-env-input]") as HTMLTextAreaElement, "MODE=strict");
    });
    await act(async () => {
      (container.querySelector("[data-testid=mcp-preview-diff]") as HTMLButtonElement).click();
    });
    await settle();

    expect(container.querySelector("[data-testid=mcp-review-card]")?.textContent).toContain("Add: openbrowser");
    expect(container.querySelector("[data-testid=mcp-review-card]")?.textContent).toContain("Preserve top-level keys: customUserSetting");
    expect(container.querySelector("[data-testid=mcp-diff-output]")?.textContent).toContain('"changed": true');
    const applyButton = container.querySelector("[data-testid=mcp-apply-confirmed]") as HTMLButtonElement;
    expect(applyButton.disabled).toBe(true);

    await act(async () => {
      (container.querySelector("[data-testid=mcp-consent-checkbox]") as HTMLInputElement).click();
    });
    expect(applyButton.disabled).toBe(false);
    await act(async () => {
      applyButton.click();
    });
    await settle();

    expect(container.querySelector("[data-testid=mcp-apply-receipt]")?.textContent).toContain("receipt-add");
    expect(container.querySelector("[data-testid=mcp-apply-receipt]")?.textContent).toContain("Added: 1");
    expect(container.querySelector("[data-testid=mcp-review-card]")).toBeNull();
    expect(broker.request.mock.calls.filter(([method]) => method === "mcp.inspect").length).toBeGreaterThanOrEqual(2);
  });

  it("edits a server with a shallow patch that preserves hidden env values", async () => {
    const broker = makeMockBroker(async (method, params) => {
      if (method === "mcp.inspect") return { targets: targetsFixture() };
      if (method === "mcp.diff") {
        expect(params).toEqual({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          server_patches: { existing: { args: ["server.js", "--verbose"] } },
        });
        return diffPreview({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          servers_key: "mcp_servers",
          updated_servers: ["existing"],
          redacted_before: { servers_key: "mcp_servers", servers: { existing: { command: "node", args: ["server.js", "--stdio"], env: { API_TOKEN: "[REDACTED]" } } } },
          redacted_after: { servers_key: "mcp_servers", servers: { existing: { command: "node", args: ["server.js", "--verbose"], env: { API_TOKEN: "[REDACTED]" } } } },
        });
      }
      if (method === "mcp.apply") {
        expect(params).toMatchObject({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          confirmed: true,
          server_patches: { existing: { args: ["server.js", "--verbose"] } },
        });
        return applyReceipt({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          servers_key: "mcp_servers",
          updated_servers: ["existing"],
          receipt_id: "receipt-edit",
        });
      }
      return {};
    });

    await act(async () => {
      root.render(<McpSettingsPane broker={broker} active />);
    });
    await settle();

    await act(async () => {
      (container.querySelector("[data-testid=mcp-edit-existing]") as HTMLButtonElement).click();
    });
    const transport = container.querySelector("[data-testid=mcp-transport-select]") as HTMLSelectElement;
    expect(transport.disabled).toBe(true);
    const envInput = container.querySelector("[data-testid=mcp-env-input]") as HTMLTextAreaElement;
    expect(envInput.value).toBe("");
    expect(envInput.placeholder).toContain("preserve hidden values");
    expect(container.querySelector("[data-testid=mcp-redacted-config]")?.textContent).toContain("API_TOKEN");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=mcp-args-input]") as HTMLTextAreaElement, "server.js\n--verbose");
    });
    await act(async () => {
      (container.querySelector("[data-testid=mcp-preview-diff]") as HTMLButtonElement).click();
    });
    await settle();

    expect(container.querySelector("[data-testid=mcp-review-card]")?.textContent).toContain("Update: existing");
    expect(container.querySelector("[data-testid=mcp-diff-output]")?.textContent).toContain("[REDACTED]");
    expect(container.textContent).not.toContain("sk-canary-secret-value");

    await act(async () => {
      (container.querySelector("[data-testid=mcp-consent-checkbox]") as HTMLInputElement).click();
      (container.querySelector("[data-testid=mcp-apply-confirmed]") as HTMLButtonElement).click();
    });
    await settle();

    expect(container.querySelector("[data-testid=mcp-apply-receipt]")?.textContent).toContain("Updated: 1");
    expect(container.querySelector("[data-testid=mcp-apply-receipt]")?.textContent).toContain("receipt-edit");
  });

  it("removes a server only after reviewing the diff and granting consent", async () => {
    let inspectCalls = 0;
    const broker = makeMockBroker(async (method, params) => {
      if (method === "mcp.inspect") {
        inspectCalls += 1;
        if (inspectCalls === 1) return { targets: targetsFixture() };
        const targets = targetsFixture();
        targets[0].server_count = 0;
        targets[0].servers = [];
        return { targets };
      }
      if (method === "mcp.diff") {
        expect(params).toEqual({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          remove: ["existing"],
        });
        return diffPreview({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          servers_key: "mcp_servers",
          removed_servers: ["existing"],
          redacted_after: { servers_key: "mcp_servers", servers: {}, preserved_unknown_keys: ["customUserSetting"] },
        });
      }
      if (method === "mcp.apply") {
        expect(params).toMatchObject({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          confirmed: true,
          remove: ["existing"],
        });
        return applyReceipt({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          servers_key: "mcp_servers",
          removed_servers: ["existing"],
          receipt_id: "receipt-remove",
        });
      }
      return {};
    });

    await act(async () => {
      root.render(<McpSettingsPane broker={broker} active />);
    });
    await settle();

    await act(async () => {
      (container.querySelector("[data-testid=mcp-remove-existing]") as HTMLButtonElement).click();
    });
    await settle();

    expect(container.querySelector("[data-testid=mcp-review-card]")?.textContent).toContain("Remove: existing");
    expect((container.querySelector("[data-testid=mcp-apply-confirmed]") as HTMLButtonElement).disabled).toBe(true);
    await act(async () => {
      (container.querySelector("[data-testid=mcp-consent-checkbox]") as HTMLInputElement).click();
      (container.querySelector("[data-testid=mcp-apply-confirmed]") as HTMLButtonElement).click();
    });
    await settle();

    expect(container.querySelector("[data-testid=mcp-apply-receipt]")?.textContent).toContain("Removed: 1");
    expect(container.querySelector("[data-testid=mcp-server-existing]")).toBeNull();
  });

  it("disables argument editing when discovery truncated a long argument list", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "mcp.inspect") {
        const targets = targetsFixture();
        targets[0].servers[0].args = ["a", "b", "c", "d", "e", "f", "g", "h"];
        targets[0].servers[0].redacted_config = {
          command: "node",
          args: ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
        };
        return { targets };
      }
      return {};
    });

    await act(async () => {
      root.render(<McpSettingsPane broker={broker} active />);
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=mcp-edit-existing]") as HTMLButtonElement).click();
    });

    const argsInput = container.querySelector("[data-testid=mcp-args-input]") as HTMLTextAreaElement;
    expect(argsInput.disabled).toBe(true);
    expect(container.textContent).toContain("argument editing is disabled");
  });

  it("refuses an externally edited config, clears the stale review, and refreshes discovery", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "mcp.inspect") return { targets: targetsFixture() };
      if (method === "mcp.diff") {
        return diffPreview({
          harness_id: "codex",
          relative_path: ".codex/config.toml",
          servers_key: "mcp_servers",
          removed_servers: ["existing"],
        });
      }
      if (method === "mcp.apply") {
        throw new Error("conflict: target MCP config changed on disk since diff was computed");
      }
      return {};
    });

    await act(async () => {
      root.render(<McpSettingsPane broker={broker} active />);
    });
    await settle();

    await act(async () => {
      (container.querySelector("[data-testid=mcp-remove-existing]") as HTMLButtonElement).click();
    });
    await settle();
    await act(async () => {
      (container.querySelector("[data-testid=mcp-consent-checkbox]") as HTMLInputElement).click();
      (container.querySelector("[data-testid=mcp-apply-confirmed]") as HTMLButtonElement).click();
    });
    await settle();

    expect(container.querySelector("[data-testid=mcp-action-error]")?.textContent).toContain("changed on disk after the preview");
    expect(container.querySelector("[data-testid=mcp-review-card]")).toBeNull();
    expect(container.querySelector("[data-testid=mcp-apply-receipt]")).toBeNull();
    expect(broker.request.mock.calls.filter(([method]) => method === "mcp.inspect").length).toBeGreaterThanOrEqual(2);
  });

  it("recovers from an inspect failure through retry", async () => {
    let inspectCalls = 0;
    const broker = makeMockBroker(async (method) => {
      if (method === "mcp.inspect") {
        inspectCalls += 1;
        if (inspectCalls === 1) throw new Error("broker unavailable");
        return { targets: targetsFixture() };
      }
      return {};
    });

    await act(async () => {
      root.render(<McpSettingsPane broker={broker} active />);
    });
    await settle();

    expect(container.querySelector("[role=alert]")?.textContent).toContain("broker unavailable");
    await act(async () => {
      (container.querySelector("[data-testid=mcp-retry]") as HTMLButtonElement).click();
    });
    await settle();

    expect(container.querySelector("[data-testid=mcp-target-codex-codex-config-toml]")).not.toBeNull();
    expect(inspectCalls).toBe(2);
  });
});
