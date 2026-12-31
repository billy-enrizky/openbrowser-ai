import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import type { McpDiffPreview, McpTarget } from "../lib/mcp";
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

const q = <T extends HTMLElement>(container: HTMLElement, id: string) => container.querySelector(`[data-testid="${id}"]`) as T;

async function click(container: HTMLElement, id: string) {
  await act(async () => {
    q<HTMLButtonElement>(container, id).click();
  });
  await settle();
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

  async function open(handler: (method: string, params?: Record<string, unknown>) => Promise<any>) {
    const broker = makeMockBroker(async (method, params) => (method === "mcp.inspect" ? (await handler(method, params)) ?? { targets: targetsFixture() } : handler(method, params)));
    await act(async () => {
      root.render(<McpSettingsPane broker={broker} />);
    });
    await settle();
    return broker;
  }

  it("shows the servers of each agent, hides values and refuses a file it cannot change safely", async () => {
    await open(async () => undefined);
    const row = q(container, "mcp-server-existing").textContent;
    expect(row).toContain("node server.js --stdio");
    expect(row).toContain("Hidden values: API_TOKEN");
    expect(row).not.toContain("REDACTED");
    await click(container, "mcp-target-antigravity-gemini-config-mcp-config-json");
    expect(q(container, "mcp-target-error").textContent).toContain("cannot change this file safely");
    expect(q(container, "mcp-add-server")).toBeNull();
    await click(container, "mcp-target-claude-code-claude-json");
    expect(container.textContent).toContain("Claude Code has no servers.");
  });

  it("adds a server with one click on the button that names the agent", async () => {
    const servers = { notes: { command: "notes-server", args: ["--stdio"], env: { MODE: "strict" } } };
    const file = { harness_id: "claude-code", relative_path: ".claude.json" };
    const broker = await open(async (method) => (method === "mcp.diff" ? diffPreview({ added_servers: ["notes"] }) : undefined));
    await click(container, "mcp-target-claude-code-claude-json");
    await click(container, "mcp-add-server");
    await act(async () => {
      setNativeValue(q<HTMLInputElement>(container, "mcp-server-name"), "notes");
      setNativeValue(q<HTMLInputElement>(container, "mcp-command-input"), "notes-server");
      setNativeValue(q<HTMLTextAreaElement>(container, "mcp-args-input"), "--stdio");
      setNativeValue(q<HTMLTextAreaElement>(container, "mcp-env-input"), "MODE=strict");
    });
    expect(q(container, "mcp-save").textContent).toBe("Add to Claude Code");
    await click(container, "mcp-save");
    expect(broker.request).toHaveBeenCalledWith("mcp.diff", { ...file, servers });
    expect(broker.request).toHaveBeenCalledWith("mcp.apply", { ...file, confirmed: true, base_sha256: "a".repeat(64), next_sha256: "b".repeat(64), servers });
    expect(q(container, "mcp-form")).toBeNull();
  });

  it("adds OpenBrowser itself without a form", async () => {
    const broker = await open(async (method) => (method === "mcp.diff" ? diffPreview() : undefined));
    await click(container, "mcp-target-claude-code-claude-json");
    await click(container, "mcp-add-openbrowser");
    expect(broker.request).toHaveBeenCalledWith("mcp.apply", expect.objectContaining({ servers: { openbrowser: { command: "openbrowser-ai", args: ["--mcp"] } } }));
  });

  it("sends only what changed, so hidden values stay", async () => {
    const broker = await open(async (method) => (method === "mcp.diff" ? diffPreview({ updated_servers: ["existing"] }) : undefined));
    await click(container, "mcp-edit-existing");
    expect(q<HTMLInputElement>(container, "mcp-server-name").disabled).toBe(true);
    expect(q<HTMLTextAreaElement>(container, "mcp-env-input").value).toBe("");
    expect(q<HTMLTextAreaElement>(container, "mcp-env-input").placeholder).toBe("Saved values stay when this is empty");
    await act(async () => {
      setNativeValue(q<HTMLTextAreaElement>(container, "mcp-args-input"), "server.js\n--http");
    });
    await click(container, "mcp-save");
    expect(broker.request).toHaveBeenCalledWith("mcp.diff", {
      harness_id: "codex", relative_path: ".codex/config.toml", server_patches: { existing: { args: ["server.js", "--http"] } },
    });
  });

  it("asks before it removes a server", async () => {
    const broker = await open(async (method) => (method === "mcp.diff" ? diffPreview({ removed_servers: ["existing"] }) : undefined));
    await click(container, "mcp-remove-existing");
    expect(broker.request).not.toHaveBeenCalledWith("mcp.diff", expect.anything());
    expect(q(container, "mcp-remove-confirm-existing").textContent).toBe("Remove from Codex");
    await click(container, "mcp-remove-confirm-existing");
    expect(broker.request).toHaveBeenCalledWith("mcp.apply", expect.objectContaining({ remove: ["existing"], confirmed: true }));
  });

  it("does not let a person cut a list of arguments that is longer than shown", async () => {
    await open(async () => {
      const targets = targetsFixture();
      targets[0].servers[0].redacted_config = { command: "node", args: ["server.js", "--stdio", "third"] };
      return { targets };
    });
    await click(container, "mcp-edit-existing");
    expect(q<HTMLTextAreaElement>(container, "mcp-args-input").disabled).toBe(true);
  });

  it("says when the file changed in the meantime and loads it again", async () => {
    const broker = await open(async (method) => {
      if (method === "mcp.diff") return diffPreview();
      if (method === "mcp.apply") throw new Error("conflict: base_sha256 does not match");
      return undefined;
    });
    await click(container, "mcp-remove-existing");
    await click(container, "mcp-remove-confirm-existing");
    expect(q(container, "mcp-action-error").textContent).toBe("The file changed in the meantime. Nothing was saved. Try again.");
    expect(broker.request.mock.calls.filter(([method]) => method === "mcp.inspect")).toHaveLength(2);
  });

  it("offers another try when the list does not load", async () => {
    let calls = 0;
    await open(async (method) => {
      if (method === "mcp.inspect" && ++calls === 1) throw new Error("no answer");
      return undefined;
    });
    await click(container, "mcp-retry");
    expect(q(container, "mcp-server-existing")).not.toBeNull();
  });
});
