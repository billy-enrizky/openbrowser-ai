import { beforeAll, describe, expect, it } from "vitest";
import {
  initWasmCoreFromBytes,
  isWasmCoreReady,
  wasmApplyBoardMove,
  wasmAtomicHarnessSwitch,
  wasmMcpDiffPreview,
  wasmRedactValue,
  wasmSanitizeOrigin,
  wasmValidateBrokerUrl,
  wasmValidateRemoteRoute,
} from "./wasm-core";

describe("openbrowser_core.wasm Rust policy bridge", () => {
  beforeAll(async () => {
    const fsSpec: string = "node:fs";
    const pathSpec: string = "node:path";
    const fsModule = (await import(/* @vite-ignore */ fsSpec)) as {
      readFileSync: (path: string) => Uint8Array;
    };
    const pathModule = (await import(/* @vite-ignore */ pathSpec)) as {
      resolve: (...segments: string[]) => string;
    };
    const cwd = (globalThis as unknown as { process: { cwd: () => string } }).process.cwd();
    const wasmPath = pathModule.resolve(
      cwd,
      "../rust/target/wasm32-unknown-unknown/release/openbrowser_wasm.wasm",
    );
    const bytes = fsModule.readFileSync(wasmPath);
    const info = await initWasmCoreFromBytes(bytes);
    expect(info.engine).toBe("openbrowser-wasm-rust");
    expect(info.protocol_version).toBe(1);
    expect(info.state_machines).toBe("EX01-EX40");
    expect(isWasmCoreReady()).toBe(true);
  });

  it("enforces broker URL rules and rejects query tokens", async () => {
    await expect(wasmValidateBrokerUrl("ws://127.0.0.1:8765/")).resolves.toBe("ws://127.0.0.1:8765");
    await expect(wasmValidateBrokerUrl("ws://127.0.0.1:8765/?token=leak")).rejects.toThrow();
    await expect(wasmValidateBrokerUrl("wss://remote.example.com:8765", false)).rejects.toThrow();
    await expect(wasmValidateBrokerUrl("wss://remote.example.com:8765/", true)).resolves.toBe(
      "wss://remote.example.com:8765",
    );
  });

  it("atomically switches harness and clears stale model, effort, and permission", async () => {
    const harnesses = [
      {
        id: "codex",
        name: "Codex",
        kind: "local-code-agent",
        models: [
          {
            id: "gpt-5.6-luna",
            name: "GPT-5.6 Luna",
            provider: "codex",
            efforts: [{ id: "xhigh", name: "Extra high" }],
            image_support: false,
          },
        ],
        permission_modes: [
          { id: "supervised", name: "Read-only", terminal: "cli-read-only" },
          { id: "full-access", name: "Full access", terminal: "no-approval" },
        ],
        supports: { agent_run: true },
        rate_limits: {},
      },
      {
        id: "claude-code",
        name: "Claude Code",
        kind: "local-code-agent",
        models: [
          {
            id: "opus",
            name: "Opus",
            provider: "claude-code",
            efforts: [{ id: "high", name: "High" }],
            image_support: false,
          },
        ],
        permission_modes: [{ id: "supervised", name: "Manual", terminal: "cli-manual" }],
        supports: { agent_run: true },
        rate_limits: {},
      },
    ];
    const providers = {
      codex: { id: "codex", name: "Codex", auth: { oauth: { supported: false, configured: false }, api_key: { supported: false }, native: { supported: true } } },
      "claude-code": { id: "claude-code", name: "Claude Code", auth: { oauth: { supported: false, configured: false }, api_key: { supported: false }, native: { supported: true } } },
    };

    const switched = await wasmAtomicHarnessSwitch({
      harnesses,
      providers,
      previous: {
        harness_id: "codex",
        model_id: "gpt-5.6-luna",
        effort_id: "xhigh",
        permission_mode: "full-access",
        provider_id: "codex",
      },
      target_harness_id: "claude-code",
    });

    expect(switched.selection.harness_id).toBe("claude-code");
    expect(switched.selection.model_id).toBe("opus");
    expect(switched.selection.effort_id).toBe("high");
    expect(switched.selection.permission_mode).toBe("supervised");
    expect(switched.stale_fields_cleared).toContain("model_id");
    expect(switched.stale_fields_cleared).toContain("effort_id");
  });

  it("sanitizes tab origins, redacts secrets, enforces board parity, and previews MCP diffs", async () => {
    await expect(
      wasmSanitizeOrigin("https://user:pass@example.com:8443/private?token=abc#hash"),
    ).resolves.toBe("https://example.com:8443");
    await expect(wasmSanitizeOrigin("chrome://extensions")).resolves.toBeNull();

    const redacted = await wasmRedactValue(
      { log: "token sk-1234567890abcdef123456 and dtn_1234567890abcdef" },
      ["my-custom-secret-9999"],
    );
    expect(redacted.log).not.toContain("sk-1234567890abcdef123456");
    expect(redacted.log).not.toContain("dtn_1234567890abcdef");

    const board = {
      workspace_id: "ws-1",
      columns: { backlog: ["c1", "c2"], done: [] },
      cards: {
        c1: { card_id: "c1", title: "Review branch", kind: "worktree" as const, project_id: "project-1", branch: "feat/x" },
        c2: { card_id: "c2", title: "Triage runtime checks", kind: "task" as const, project_id: "project-2" },
      },
      group_by: "project",
      version: 1,
    };
    const byPointer = await wasmApplyBoardMove(board, {
      workspace_id: "ws-1",
      card_id: "c1",
      from_column: "backlog",
      to_column: "done",
      to_index: 0,
      input_source: "pointer",
    });
    const byKeyboard = await wasmApplyBoardMove(board, {
      workspace_id: "ws-1",
      card_id: "c1",
      from_column: "backlog",
      to_column: "done",
      to_index: 0,
      input_source: "keyboard",
    });
    expect(byPointer).toEqual(byKeyboard);
    expect(byPointer.columns.done).toEqual(["c1"]);
    expect(byPointer.cards.c1.title).toBe("Review branch");
    expect(byPointer.cards.c1.kind).toBe("worktree");
    expect(byPointer.cards.c1.project_id).toBe("project-1");
    expect(byPointer.cards.c1.branch).toBe("feat/x");
    expect(byPointer.group_by).toBe("project");
    expect(byPointer.version).toBe(2);

    const diff = await wasmMcpDiffPreview({
      harness_id: "claude-code",
      relative_path: ".claude.json",
      existing: { keepKey: true, mcpServers: { old: { env: { API_KEY: "sk-1234567890abcdef123456" } } } },
      updates: { openbrowser: { command: "openbrowser-ai", args: ["--mcp"] } },
    });
    expect(diff.preserved_unknown_keys).toEqual(["keepKey"]);
    expect(JSON.stringify(diff)).not.toContain("sk-1234567890abcdef123456");

    const pin = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    await expect(
      wasmValidateRemoteRoute({
        route_url: "wss://gpu.example.com:8765",
        tls_pin_sha256: pin,
        remote_opt_in: true,
        fallback_to_loopback: true,
      }),
    ).rejects.toThrow();
    await expect(
      wasmValidateRemoteRoute({
        route_url: "wss://gpu.example.com:8765",
        tls_pin_sha256: pin,
        remote_opt_in: true,
        fallback_to_loopback: false,
      }),
    ).resolves.toBe("wss://gpu.example.com:8765");
    await expect(
      wasmValidateRemoteRoute({
        route_url: "wss://gpu.example.com:8765",
        remote_opt_in: true,
        fallback_to_loopback: false,
      }),
    ).rejects.toThrow(/tls_pin_required/);
    await expect(
      wasmValidateRemoteRoute({
        route_url: "ws://127.0.0.1:8765",
        tls_pin_sha256: pin,
        remote_opt_in: false,
        fallback_to_loopback: false,
      }),
    ).rejects.toThrow(/tls_pin_requires_wss/);
  });

  it("delegates protocol.ts and tab-audit.ts helpers synchronously through compiled Rust WASM", async () => {
    const protocol = await import("./protocol");
    const tabAudit = await import("./tab-audit");

    expect(protocol.validateBrokerUrl("ws://127.0.0.1:8765/")).toBe("ws://127.0.0.1:8765");
    expect(() => protocol.validateBrokerUrl("wss://remote.example.com:8765")).toThrow(/loopback/);
    expect(protocol.brokerErrorGuidance("permission_denied").message).toContain("denied permission");
    expect(protocol.brokerErrorGuidance("folder_missing").message).toBe("OpenBrowser cannot find this folder.");
    expect(tabAudit.tabAuditOrigin("https://example.com:8443/path?secret=1#frag")).toBe("https://example.com:8443");
    expect(tabAudit.tabAuditOrigin("chrome://settings")).toBeNull();
  });
});
