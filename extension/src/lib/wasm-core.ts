/**
 * Thin Chrome MV3 WebAssembly bridge to the compiled Rust `openbrowser_core.wasm` binary.
 *
 * All extension-side policy validation, atomic harness-to-model switching,
 * tab scope & audit validation/sanitization, board layout move reduction,
 * MCP diff preview, secret redaction, and remote route validation execute inside
 * `openbrowser_core.wasm` (compiled from `rust/crates/openbrowser-broker-core`).
 */

import type {
  HarnessCapability,
  ProviderCapability,
  Selection,
} from "./protocol";
import type { McpDiffPreview } from "./mcp";

export type { McpDiffPreview };

interface WasmExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  ob_alloc: (len: number) => number;
  ob_dealloc: (ptr: number, len: number) => void;
  ob_dispatch: (ptr: number, len: number) => bigint;
}

export interface WasmCoreInfo {
  engine: string;
  protocol_version: number;
  crate_version: string;
  state_machines: string;
}

export interface AtomicSwitchResult {
  state: string;
  selection: Selection;
  harness: HarnessCapability;
  provider: ProviderCapability;
  stale_fields_cleared: string[];
}

export interface BoardCard {
  card_id: string;
  title: string;
  kind: "task" | "worktree";
  project_id?: string | null;
  worktree_id?: string | null;
  worktree?: string | null;
  branch?: string | null;
  thread_id?: string | null;
}

export interface BoardState {
  workspace_id: string;
  columns: Record<string, string[]>;
  cards: Record<string, BoardCard>;
  group_by: string;
  version: number;
}

export interface BoardMoveCommand {
  workspace_id: string;
  card_id: string;
  from_column: string;
  to_column: string;
  to_index: number;
  input_source: "pointer" | "keyboard";
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let instancePromise: Promise<WasmExports> | null = null;
let loadedExports: WasmExports | null = null;

async function loadWasmBytes(): Promise<ArrayBuffer> {
  if (typeof chrome !== "undefined" && chrome.runtime?.getURL) {
    const url = chrome.runtime.getURL("assets/openbrowser_core.wasm");
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Failed to fetch openbrowser_core.wasm: HTTP ${response.status}`);
    }
    return response.arrayBuffer();
  }
  // Browser preview / Vite dev fallback
  if (typeof fetch === "function" && typeof window !== "undefined" && window.location?.protocol?.startsWith("http")) {
    const response = await fetch("./assets/openbrowser_core.wasm");
    if (response.ok) return response.arrayBuffer();
  }
  throw new Error("openbrowser_core.wasm bytes must be supplied via initWasmCoreFromBytes in non-browser environments");
}

export async function initWasmCoreFromBytes(bytes: ArrayBuffer | Uint8Array): Promise<WasmCoreInfo> {
  const buffer: BufferSource = bytes instanceof Uint8Array
    ? (bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer)
    : bytes;
  const { instance } = await WebAssembly.instantiate(buffer, {});
  const exports = instance.exports as unknown as WasmExports;
  loadedExports = exports;
  instancePromise = Promise.resolve(exports);
  return wasmCall<WasmCoreInfo>("core.info", {});
}

export async function initWasmCore(): Promise<WasmCoreInfo> {
  if (!instancePromise) {
    instancePromise = loadWasmBytes().then(async (buf) => {
      const { instance } = await WebAssembly.instantiate(buf, {});
      const exports = instance.exports as unknown as WasmExports;
      loadedExports = exports;
      return exports;
    });
  }
  await instancePromise;
  return wasmCall<WasmCoreInfo>("core.info", {});
}

export function isWasmCoreReady(): boolean {
  return loadedExports !== null;
}

function dispatchSync(exports: WasmExports, op: string, params: unknown): unknown {
  const requestBytes = encoder.encode(JSON.stringify({ op, params }));
  const inPtr = exports.ob_alloc(requestBytes.length);
  try {
    new Uint8Array(exports.memory.buffer, inPtr, requestBytes.length).set(requestBytes);
    const packed = exports.ob_dispatch(inPtr, requestBytes.length);
    const outPtr = Number((packed >> 32n) & 0xffff_ffffn);
    const outLen = Number(packed & 0xffff_ffffn);
    try {
      const outBytes = new Uint8Array(exports.memory.buffer, outPtr, outLen);
      const parsed = JSON.parse(decoder.decode(outBytes)) as {
        ok: boolean;
        result?: unknown;
        error?: string;
      };
      if (!parsed.ok) {
        throw new Error(parsed.error ?? `WASM op ${op} failed`);
      }
      return parsed.result;
    } finally {
      exports.ob_dealloc(outPtr, outLen);
    }
  } finally {
    exports.ob_dealloc(inPtr, requestBytes.length);
  }
}

export async function wasmCall<T>(op: string, params: unknown = {}): Promise<T> {
  if (!loadedExports) {
    await initWasmCore();
  }
  if (!loadedExports) {
    throw new Error("openbrowser_core.wasm is not initialized");
  }
  return dispatchSync(loadedExports, op, params) as T;
}

export function wasmCallSync<T>(op: string, params: unknown = {}): T {
  if (!loadedExports) {
    throw new Error("openbrowser_core.wasm is not initialized");
  }
  return dispatchSync(loadedExports, op, params) as T;
}

export function wasmValidateBrokerUrlSync(url: string, allowRemoteWss = false): string {
  return wasmCallSync<string>("protocol.validate_broker_url", {
    url,
    allow_remote_wss: allowRemoteWss,
  });
}

export function wasmBrokerErrorGuidanceSync(code: string): { message: string; action: string } {
  return wasmCallSync<{ message: string; action: string }>("protocol.error_guidance", { code });
}

export function wasmSanitizeOriginSync(url: string | null | undefined): string | null {
  return wasmCallSync<string | null>("tab.sanitize_origin", { url: url ?? null });
}

export function wasmAtomicHarnessSwitchSync(params: {
  harnesses: HarnessCapability[];
  providers: Record<string, ProviderCapability>;
  previous: Selection | null;
  target_harness_id: string;
  preferred_profile?: string;
  preferred_model?: string;
  preferred_effort?: string;
  preferred_permission?: string;
  permission_ceiling?: string;
}): AtomicSwitchResult {
  return wasmCallSync<AtomicSwitchResult>("capabilities.atomic_switch", params);
}

export function wasmAtomicHarnessSwitch(params: {
  harnesses: HarnessCapability[];
  providers: Record<string, ProviderCapability>;
  previous: Selection | null;
  target_harness_id: string;
  preferred_model?: string;
  preferred_effort?: string;
  preferred_permission?: string;
  permission_ceiling?: string;
}): Promise<AtomicSwitchResult> {
  return wasmCall<AtomicSwitchResult>("capabilities.atomic_switch", params);
}

export function wasmValidateBrokerUrl(url: string, allowRemoteWss = false): Promise<string> {
  return wasmCall<string>("protocol.validate_broker_url", {
    url,
    allow_remote_wss: allowRemoteWss,
  });
}

export function wasmSanitizeOrigin(url: string | null | undefined): Promise<string | null> {
  return wasmCall<string | null>("tab.sanitize_origin", { url: url ?? null });
}

export function wasmApplyBoardMove(state: BoardState, command: BoardMoveCommand): Promise<BoardState> {
  return wasmCall<BoardState>("board.apply_move", { state, command });
}

export function wasmMcpDiffPreview(params: {
  harness_id: string;
  relative_path: string;
  existing: Record<string, unknown>;
  updates: Record<string, unknown>;
  remove?: string[];
}): Promise<McpDiffPreview> {
  return wasmCall<McpDiffPreview>("mcp.diff_preview", params);
}

export function wasmRedactValue<T>(value: T, secrets: string[] = []): Promise<T> {
  return wasmCall<T>("redaction.redact_value", { value, secrets });
}

export function wasmValidateRemoteRoute(params: {
  route_url: string;
  tls_pin_sha256?: string | null;
  remote_opt_in: boolean;
  fallback_to_loopback?: boolean;
}): Promise<string> {
  return wasmCall<string>("remote.validate_route", params);
}
