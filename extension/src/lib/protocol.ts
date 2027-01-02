import { nativeHostFailure } from "./native-host";
import {
  isWasmCoreReady,
  wasmBrokerErrorGuidanceSync,
  wasmValidateBrokerUrlSync,
} from "./wasm-core";

/** Failed resumes in a row before the page asks for a fresh program: 1 is a blip, 2 is a program that is gone. */
export const RESTART_AFTER_FAILED_RESUMES = 2;

export type BrokerStatus = "disconnected" | "connecting" | "connected" | "reconnecting" | "error";

export interface HostInfo {
  id: string;
  name: string;
  platform: string;
  release: string;
  pid: number;
  default_cwd: string;
  broker_rss_bytes: number;
}

export interface Effort {
  id: string;
  name: string;
}

export interface ModelCapability {
  id: string;
  name: string;
  provider: string;
  efforts: Effort[];
  image_support: boolean;
}

export interface PermissionMode {
  id: string;
  name: string;
  terminal: string;
}

export interface ProfileCapability {
  id: string;
  name: string;
  model_provider?: string | null;
  env_key?: string | null;
  env_key_detected?: boolean;
  default_model?: string | null;
  default_effort?: string | null;
  models: ModelCapability[];
  is_default?: boolean;
  source?: string | null;
}

export interface HarnessCapability {
  id: string;
  name: string;
  kind: string;
  available?: boolean;
  experimental?: boolean;
  verification?: Record<string, unknown>;
  profiles?: ProfileCapability[];
  models: ModelCapability[];
  permission_modes: PermissionMode[];
  supports: Record<string, boolean>;
  rate_limits: Record<string, string>;
  execution?: Record<string, string>;
  catalog?: Record<string, unknown>;
}

export interface EnvironmentSummary {
  platform: string;
  shell: string;
  sources_loaded: string[];
  probed_shell?: boolean;
  variable_count: number;
  path_entries_count: number;
  provider_keys: string[];
}

export interface Capabilities {
  protocol: number;
  /** What the program can do, sorted. A program from before the list sends none. */
  features?: string[];
  host: HostInfo;
  environment?: EnvironmentSummary;
  harnesses: HarnessCapability[];
}

export interface AutoConnectResult {
  connected: boolean;
  method: "session" | "native" | "none";
  started?: boolean;
  engine?: string;
  url?: string;
  reason?: string;
  code?: string;
}

export interface BrokerEvent {
  v: number;
  schema: number;
  type: "event";
  event: string;
  seq: number;
  ts: number;
  payload: Record<string, unknown>;
}

export interface Selection {
  harness_id: string;
  profile_id?: string | null;
  model_id: string;
  effort_id: string;
  permission_mode: string;
  provider_id: string;
}

function tokenCount(value: unknown): number | undefined {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 ? value : undefined;
}

export interface UsageBreakdown {
  input?: number;
  output?: number;
  total?: number;
  reported_total?: number;
}

export function usageBreakdown(usage: Record<string, unknown> | undefined): UsageBreakdown {
  if (!usage) return {};
  const input = tokenCount(usage.input_tokens ?? usage.input);
  const output = tokenCount(usage.output_tokens ?? usage.output);
  const reportedTotal = tokenCount(usage.total_tokens);
  const total = reportedTotal ?? (input !== undefined && output !== undefined ? input + output : undefined);
  return {
    ...(input !== undefined ? { input } : {}),
    ...(output !== undefined ? { output } : {}),
    ...(total !== undefined ? { total } : {}),
    ...(reportedTotal !== undefined ? { reported_total: reportedTotal } : {}),
  };
}

export function usageTotal(usage: Record<string, unknown> | undefined): number | undefined {
  return usageBreakdown(usage).total;
}

export function profilesForHarness(harness: HarnessCapability | undefined): ProfileCapability[] {
  if (!harness || !Array.isArray(harness.profiles)) return [];
  return harness.profiles;
}

export function activeProfileForHarness(
  harness: HarnessCapability | undefined,
  profileId?: string | null,
): ProfileCapability | undefined {
  const profiles = profilesForHarness(harness);
  if (profiles.length === 0) return undefined;
  if (profileId) {
    const exact = profiles.find((item) => item.id === profileId);
    if (exact) return exact;
  }
  return profiles.find((item) => item.is_default) ?? profiles[0];
}

export function modelsForProfile(
  harness: HarnessCapability | undefined,
  profileId?: string | null,
): ModelCapability[] {
  if (!harness) return [];
  const profile = activeProfileForHarness(harness, profileId);
  if (profile && Array.isArray(profile.models) && profile.models.length > 0) {
    return profile.models;
  }
  return harness.models;
}

export function selectionForProfile(
  harness: HarnessCapability,
  profileId?: string | null,
  preferredPermissionMode?: string | null,
): Selection {
  const profile = activeProfileForHarness(harness, profileId);
  const models = modelsForProfile(harness, profile?.id);
  const model =
    (profile?.default_model ? models.find((item) => item.id === profile.default_model) : undefined) ??
    models[0];
  if (!model) throw new Error(`Harness ${harness.id} has no models`);
  const effort =
    (profile?.default_effort ? model.efforts.find((item) => item.id === profile.default_effort) : undefined) ??
    model.efforts[0];
  if (!effort) throw new Error(`Model ${model.id} has no effort levels`);
  const mode =
    (preferredPermissionMode ? harness.permission_modes.find((item) => item.id === preferredPermissionMode) : undefined) ??
    harness.permission_modes.find((item) => item.id === "supervised") ??
    harness.permission_modes[0];
  if (!mode) throw new Error(`Harness ${harness.id} has no permission modes`);
  return {
    harness_id: harness.id,
    ...(profile ? { profile_id: profile.id } : {}),
    model_id: model.id,
    effort_id: effort.id,
    permission_mode: mode.id,
    provider_id: model.provider,
  };
}

export function defaultSelectionForHarness(harness: HarnessCapability): Selection {
  return selectionForProfile(harness);
}

/** The agent, model, effort and permission a new thread starts with: the choices in Settings, or
 * the first agent that can work when the chosen one cannot. */
export function startSelection(capabilities: Capabilities, prefs: Record<string, unknown>): Selection | null {
  const chosen = capabilities.harnesses.find((harness) => harness.id === prefs.default_harness);
  const harness = chosen?.supports.agent_run
    ? chosen
    : capabilities.harnesses.find((item) => item.supports.agent_run) ?? chosen ?? capabilities.harnesses[0];
  if (!harness) return null;
  const permission = typeof prefs.default_permission_mode === "string" ? prefs.default_permission_mode : null;
  const base = selectionForProfile(harness, typeof prefs.default_profile === "string" ? prefs.default_profile : null, permission);
  const models = modelsForProfile(harness, base.profile_id);
  const model = [prefs.default_model, prefs.fallback_model, base.model_id]
    .map((id) => models.find((item) => item.id === id))
    .find(Boolean);
  if (!model) return base;
  const effort = [prefs.default_effort, base.effort_id].map((id) => model.efforts.find((item) => item.id === id)).find(Boolean) ?? model.efforts[0];
  return { ...base, model_id: model.id, effort_id: effort?.id ?? base.effort_id, provider_id: model.provider };
}

export interface BrowserRequest {
  id: string;
  method: string;
  params: Record<string, unknown>;
}

export type BrowserRequestHandler = (method: string, params: Record<string, unknown>) => Promise<Record<string, unknown>>;
type BrokerEventListener = (event: BrokerEvent) => void | Promise<void>;

export const MAX_BROKER_MESSAGE_BYTES = 1_048_576;
export const MAX_ATTACHMENT_CONTENT_CHARS = 262_144 + 4_096;

/** The folder window stays open until the user picks a folder or closes it. */
export const PICK_FOLDER_TIMEOUT_MS = 60 * 60 * 1000;
/** Clone and push wait on the network, so the page waits as long as the broker does. */
export const GIT_NETWORK_TIMEOUT_MS = 10 * 60 * 1000;
/** The broker stops a GitHub CLI call after 30 seconds; the page waits a little longer. */
export const GITHUB_CLI_TIMEOUT_MS = 45 * 1000;

export type BrokerErrorCode = "permission_denied" | "invalid_request" | "folder_missing" | "hidden_keys" | "retryable" | "internal_error";

export interface BrokerErrorInit {
  message: string;
  code: string;
  method: string;
  request_id: string;
  retry_after_ms?: number;
}

export class BrokerError extends Error {
  readonly code: string;
  readonly method: string;
  readonly request_id: string;
  readonly retry_after_ms?: number;

  constructor(init: BrokerErrorInit) {
    super(init.message);
    this.name = "BrokerError";
    this.code = init.code;
    this.method = init.method;
    this.request_id = init.request_id;
    if (init.retry_after_ms !== undefined) this.retry_after_ms = init.retry_after_ms;
  }
}

export interface BrokerErrorGuidance {
  message: string;
  action: string;
}

const BROKER_ERROR_GUIDANCE: Record<BrokerErrorCode, BrokerErrorGuidance> = {
  permission_denied: {
    message: "OpenBrowser did not allow this.",
    action: "Allow it only when you want it.",
  },
  invalid_request: {
    message: "OpenBrowser could not read this request.",
    action: "Check what you typed, then try again.",
  },
  folder_missing: {
    message: "OpenBrowser cannot find this folder.",
    action: "Put it back, or add the project again.",
  },
  hidden_keys: {
    message: "OpenBrowser hides a key in this file.",
    action: "Change it in another program.",
  },
  retryable: {
    message: "This did not finish yet.",
    action: "Try again.",
  },
  internal_error: {
    message: "Something went wrong inside OpenBrowser.",
    action: "Try again. If it happens again, look in the log under Settings, Connection.",
  },
};

const GENERIC_BROKER_ERROR: BrokerErrorGuidance = {
  message: "OpenBrowser could not do this.",
  action: "Look in the log under Settings, Connection, then try again.",
};

/** What a person reads when OpenBrowser on this computer ends the connection. */
const CLOSE_MESSAGES: Record<string, string> = {
  "pairing denied": "That code is not right. Copy the code again.",
  "pairing code expired": "That code ran out. Copy the new code.",
  "resume denied": "OpenBrowser asks for the code again.",
};

function closeMessage(reason: unknown): string {
  return CLOSE_MESSAGES[String(reason ?? "").trim()] ?? "The connection to OpenBrowser on this computer closed.";
}

export function brokerErrorGuidance(error: BrokerError | string): BrokerErrorGuidance {
  const code = typeof error === "string" ? error : error.code;
  if (isWasmCoreReady()) {
    return wasmBrokerErrorGuidanceSync(code);
  }
  return BROKER_ERROR_GUIDANCE[code as BrokerErrorCode] ?? GENERIC_BROKER_ERROR;
}

const MAX_BROKER_DETAIL_CHARS = 240;

/// Broker detail is local runtime wording: keep the actionable reason visible,
/// but bound it to one line and scrub credential-shaped tokens before render.
export function brokerErrorDetail(message: string): string {
  const detail = message
    .replace(/\s+/g, " ")
    .replace(/^ ?[a-z]+(?:_[a-z]+)+: /, "")
    .replace(/(bearer\s+)[A-Za-z0-9._~+/=-]+/gi, "$1[redacted]")
    .replace(/([?&](?:access_token|api_key|key|secret|token)=)[^&\s]+/gi, "$1[redacted]")
    .trim();
  if (!detail) return "";
  return detail.length > MAX_BROKER_DETAIL_CHARS
    ? `${detail.slice(0, MAX_BROKER_DETAIL_CHARS - 1)}\u2026`
    : detail;
}

export function userErrorMessage(error: unknown, fallback = "Request failed."): string {
  if (error instanceof BrokerError) {
    const guidance = brokerErrorGuidance(error);
    const detail = brokerErrorDetail(error.message);
    if (!detail) return `${guidance.message} ${guidance.action}`;
    return `${guidance.message} ${detail} ${guidance.action}`;
  }
  return error instanceof Error ? error.message : fallback;
}

export function utf8ByteLength(value: string): number {
  return new TextEncoder().encode(value).byteLength;
}

interface Pending {
  resolve: (value: any) => void;
  reject: (reason: Error) => void;
  timer: ReturnType<typeof setTimeout>;
  method: string;
  requestId: string;
}

const SESSION_CLIENT = "openbrowser.broker.clientId";
const SESSION_RESUME = "openbrowser.broker.resumeToken";
const SESSION_HOST = "openbrowser.broker.hostId";
const SESSION_CURSOR = "openbrowser.broker.lastSeq";
const SESSION_OPERATION = "openbrowser.broker.operation";
const LOCAL_BROKER_URL = "openbrowser.broker.url";

export function validateBrokerUrl(raw: string): string {
  if (isWasmCoreReady()) {
    return wasmValidateBrokerUrlSync(raw, false);
  }
  const url = new URL(raw);
  const loopback = url.hostname === "127.0.0.1" || url.hostname === "localhost" || url.hostname === "::1";
  if (url.protocol !== "ws:" && url.protocol !== "wss:") throw new Error("Broker URL must use ws or wss.");
  if (url.username || url.password || url.search || url.hash) throw new Error("Broker URL must not contain credentials, query, or fragment data.");
  if (!loopback) throw new Error("Only loopback broker URLs are supported in this build.");
  return url.toString().replace(/\/$/, "");
}

export class BrokerClient {
  private socket: WebSocket | null = null;
  private pending = new Map<string, Pending>();
  private eventListeners = new Set<BrokerEventListener>();
  private listenerCursors = new WeakMap<BrokerEventListener, number>();
  private eventDispatch: Promise<void> = Promise.resolve();
  private statusListeners = new Set<(status: BrokerStatus, detail?: string) => void>();
  private browserRequestHandler: BrowserRequestHandler | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private resumePromise: Promise<void> | null = null;
  private resumeEpoch = -1;
  private reconnectAttempt = 0;
  /** Resumes that failed in a row. A program that went away is started again after this many. */
  private failedResumes = 0;
  private intentionalClose = false;
  private clientId: string | null = null;
  private resumeToken: string | null = null;
  private hostId: string | null = null;
  private lastSeq = 0;
  private cursorLoaded = false;
  private cursorRestorePromise: Promise<void> | null = null;
  private cursorWritePromise: Promise<void> = Promise.resolve();
  private connectionEpoch = 0;
  private currentUrl: string | null = null;
  private operationIds = new Map<string, Promise<string>>();
  status: BrokerStatus = "disconnected";
  lastAutoConnectError: string | null = null;

  /** URL of the active or last broker connection. Never includes credentials. */
  /** This page's own session with the local program. */
  get ownClientId(): string | null {
    return this.clientId;
  }

  get connectedUrl(): string | null {
    return this.currentUrl;
  }

  constructor(private readonly namespace = "default") {}

  private sessionKey(base: string): string {
    return `${base}.${this.namespace}`;
  }

  private operationStorageKey(operationKey: string): string {
    return `${SESSION_OPERATION}.${this.namespace}.${operationKey}`;
  }

  private cursorStorageKey(): string {
    return this.sessionKey(SESSION_CURSOR);
  }

  private restoreCursor(): Promise<void> {
    if (this.cursorLoaded) return Promise.resolve();
    if (this.cursorRestorePromise) return this.cursorRestorePromise;
    this.cursorRestorePromise = (async () => {
      const stored = await chrome.storage.session.get(this.cursorStorageKey());
      const value = stored[this.cursorStorageKey()] as { host_id?: unknown; seq?: unknown } | undefined;
      this.lastSeq = value && value.host_id === this.hostId && Number.isSafeInteger(value.seq) && Number(value.seq) >= 0
        ? Number(value.seq)
        : 0;
      this.cursorLoaded = true;
    })().finally(() => {
      this.cursorRestorePromise = null;
    });
    return this.cursorRestorePromise;
  }

  private persistCursor(): Promise<void> {
    const hostId = this.hostId;
    if (!hostId) return Promise.resolve();
    const sequence = this.lastSeq;
    this.cursorWritePromise = this.cursorWritePromise
      .catch(() => undefined)
      .then(() => chrome.storage.session.set({ [this.cursorStorageKey()]: { host_id: hostId, seq: sequence } }));
    return this.cursorWritePromise;
  }

  private isCurrentEpoch(epoch: number): boolean {
    return epoch === this.connectionEpoch;
  }

  private cancelReconnectTimer(): void {
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.reconnectTimer = null;
  }

  private resetListenerCursors(): void {
    for (const listener of this.eventListeners) this.listenerCursors.delete(listener);
  }

  private rejectPending(reason: Error): void {
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(reason);
    }
    this.pending.clear();
  }

  private beginManualConnection(): number {
    this.connectionEpoch += 1;
    this.cancelReconnectTimer();
    this.reconnectAttempt = 0;
    this.failedResumes = 0;
    this.intentionalClose = true;
    this.resumePromise = null;
    this.resumeEpoch = -1;
    this.resetListenerCursors();
    this.rejectPending(new Error("Connection attempt superseded."));
    const previous = this.socket;
    this.socket = null;
    if (previous && (previous.readyState === WebSocket.OPEN || previous.readyState === WebSocket.CONNECTING)) {
      try { previous.close(); } catch { /* ignore */ }
    }
    return this.connectionEpoch;
  }

  operationIdFor(operationKey: string): Promise<string> {
    const existing = this.operationIds.get(operationKey);
    if (existing) return existing;
    const pending = (async () => {
      const storageKey = this.operationStorageKey(operationKey);
      const stored = await chrome.storage.session.get(storageKey);
      const current = stored[storageKey];
      if (typeof current === "string" && current) return current;
      const operationId = crypto.randomUUID();
      await chrome.storage.session.set({ [storageKey]: operationId });
      return operationId;
    })();
    this.operationIds.set(operationKey, pending);
    void pending.catch(() => {
      if (this.operationIds.get(operationKey) === pending) this.operationIds.delete(operationKey);
    });
    return pending;
  }

  async clearOperationId(operationKey: string): Promise<void> {
    this.operationIds.delete(operationKey);
    await chrome.storage.session.remove(this.operationStorageKey(operationKey));
  }

  async requestWithOperation<T = any>(
    type: string,
    operationKey: string,
    payload: Record<string, unknown> = {},
    timeoutMs = 15000,
  ): Promise<T> {
    const operationId = await this.operationIdFor(operationKey);
    const result = await this.request(type, { ...payload, operation_id: operationId }, timeoutMs);
    await this.clearOperationId(operationKey);
    return result as T;
  }

  onEvent(listener: BrokerEventListener): () => void {
    this.eventListeners.add(listener);
    return () => this.eventListeners.delete(listener);
  }

  onStatus(listener: (status: BrokerStatus, detail?: string) => void): () => void {
    this.statusListeners.add(listener);
    return () => this.statusListeners.delete(listener);
  }

  setBrowserRequestHandler(handler: BrowserRequestHandler | null): () => void {
    this.browserRequestHandler = handler;
    return () => {
      if (this.browserRequestHandler === handler) this.browserRequestHandler = null;
    };
  }

  private setStatus(status: BrokerStatus, detail?: string) {
    this.status = status;
    for (const listener of this.statusListeners) listener(status, detail);
  }

  private async emit(event: BrokerEvent, epoch = this.connectionEpoch): Promise<boolean> {
    if (!this.isCurrentEpoch(epoch)) return false;
    if (event.v !== 1 || event.schema !== 1 || event.type !== "event") return false;
    if (!Number.isSafeInteger(event.seq) || event.seq <= this.lastSeq) return false;
    if (event.seq !== this.lastSeq + 1) {
      if (this.status === "connected") this.scheduleReconnect("Event sequence gap", epoch);
      return false;
    }
    try {
      for (const listener of this.eventListeners) {
        const listenerSeq = this.listenerCursors.get(listener) ?? 0;
        if (event.seq <= listenerSeq) continue;
        await listener(event);
        this.listenerCursors.set(listener, event.seq);
      }
    } catch {
      if (this.status === "connected") this.scheduleReconnect("Projection failed", epoch);
      return false;
    }
    this.lastSeq = event.seq;
    await this.persistCursor();
    return true;
  }

  private dispatchEvent(event: BrokerEvent, epoch = this.connectionEpoch): Promise<boolean> {
    const result = this.eventDispatch.then(() => this.emit(event, epoch));
    this.eventDispatch = result.then(() => undefined, () => undefined);
    return result;
  }

  async connect(rawUrl: string, pairingCode: string): Promise<void> {
    const url = validateBrokerUrl(rawUrl);
    const epoch = this.beginManualConnection();
    this.currentUrl = url;
    this.hostId = null;
    this.lastSeq = 0;
    this.cursorLoaded = true;
    await chrome.storage.session.remove([this.sessionKey(SESSION_HOST), this.cursorStorageKey()]);
    try {
      if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
      this.setStatus("connecting");
      await this.open(url, epoch);
      if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
      const payload = await this.request("pair", { secret: pairingCode, client_id: this.clientId ?? undefined });
      if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
      if (typeof payload.host_id !== "string" || !payload.host_id) throw new Error("Broker pairing response is missing host identity.");
      this.hostId = payload.host_id;
      this.clientId = payload.client_id;
      this.resumeToken = payload.resume_token;
      // The page loads the current state itself, so only later events count.
      if (Number.isSafeInteger(payload.next_seq) && payload.next_seq > this.lastSeq) this.lastSeq = payload.next_seq;
      await chrome.storage.session.set({
        [this.sessionKey(SESSION_CLIENT)]: this.clientId,
        [this.sessionKey(SESSION_RESUME)]: this.resumeToken,
        [this.sessionKey(SESSION_HOST)]: this.hostId,
      });
      await this.persistCursor();
      await chrome.storage.local.set({ [LOCAL_BROKER_URL]: url });
      if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
      this.reconnectAttempt = 0;
      this.failedResumes = 0;
      this.intentionalClose = false;
      this.setStatus("connected");
    } catch (error) {
      if (this.isCurrentEpoch(epoch)) this.setStatus("error", error instanceof Error ? error.message : "Could not connect to runtime");
      throw error;
    }
  }

  async restore(): Promise<boolean> {
    const stored = await chrome.storage.session.get([
      this.sessionKey(SESSION_CLIENT),
      this.sessionKey(SESSION_RESUME),
      this.sessionKey(SESSION_HOST),
    ]);
    const local = await chrome.storage.local.get([LOCAL_BROKER_URL]);
    const clientId = stored[this.sessionKey(SESSION_CLIENT)];
    const resumeToken = stored[this.sessionKey(SESSION_RESUME)];
    const hostId = stored[this.sessionKey(SESSION_HOST)];
    const url = local[LOCAL_BROKER_URL];
    if (typeof clientId !== "string" || typeof resumeToken !== "string" || typeof url !== "string") return false;
    this.clientId = clientId;
    this.resumeToken = resumeToken;
    this.hostId = typeof hostId === "string" ? hostId : null;
    this.currentUrl = validateBrokerUrl(url);
    this.intentionalClose = false;
    await this.restoreCursor();
    await this.resume();
    return true;
  }

  private async requestNativeBootstrap(preferredUrl?: string): Promise<Record<string, unknown> | null> {
    if (typeof chrome === "undefined" || !chrome.runtime) return null;
    if (typeof chrome.runtime.sendMessage === "function") {
      try {
        const reply = await new Promise<Record<string, unknown> | null>((resolve) => {
          let settled = false;
          const timer = setTimeout(() => {
            if (!settled) {
              settled = true;
              resolve(null);
            }
          }, 11_000);
          try {
            chrome.runtime.sendMessage(
              { type: "native.ensure_runtime", url: preferredUrl },
              (response: any) => {
                if (settled) return;
                settled = true;
                clearTimeout(timer);
                if (chrome.runtime.lastError || !response || typeof response !== "object") {
                  resolve(null);
                  return;
                }
                resolve(response as Record<string, unknown>);
              },
            );
          } catch {
            if (!settled) {
              settled = true;
              clearTimeout(timer);
              resolve(null);
            }
          }
        });
        if (reply) return reply;
      } catch {
        // Fall through to direct native messaging probe if available.
      }
    }
    if (typeof chrome.runtime.sendNativeMessage === "function") {
      return new Promise<Record<string, unknown> | null>((resolve) => {
        let settled = false;
        const timer = setTimeout(() => {
          if (!settled) {
            settled = true;
            resolve(null);
          }
        }, 10_000);
        try {
          chrome.runtime.sendNativeMessage(
            "com.openbrowser.broker",
            {
              v: 1,
              type: "native.ensure_runtime",
              id: crypto.randomUUID(),
              payload: {
                extension_id: chrome.runtime.id,
                ...(preferredUrl ? { url: preferredUrl } : {}),
              },
            },
            (reply: any) => {
              if (settled) return;
              settled = true;
              clearTimeout(timer);
              if (chrome.runtime.lastError) {
                resolve(nativeHostFailure(chrome.runtime.lastError.message));
                return;
              }
              if (!reply || typeof reply !== "object") {
                resolve(null);
                return;
              }
              if (reply.type === "native.ensure_runtime.ok" && reply.payload && typeof reply.payload === "object") {
                resolve({ ok: true, ...reply.payload });
                return;
              }
              resolve(reply as Record<string, unknown>);
            },
          );
        } catch {
          if (!settled) {
            settled = true;
            clearTimeout(timer);
            resolve(null);
          }
        }
      });
    }
    return null;
  }

  async autoConnect(preferredUrl?: string): Promise<AutoConnectResult> {
    if (this.status === "connected") {
      this.lastAutoConnectError = null;
      return { connected: true, method: "session", url: this.currentUrl ?? undefined };
    }
    try {
      const restored = await this.restore();
      if (restored) {
        this.lastAutoConnectError = null;
        return { connected: true, method: "session", url: this.currentUrl ?? undefined };
      }
    } catch {
      // Session token expired or broker restarted; continue to native host bootstrap.
    }
    let targetUrl = preferredUrl;
    if (!targetUrl && typeof chrome !== "undefined" && chrome.storage?.local) {
      try {
        const local = await chrome.storage.local.get([LOCAL_BROKER_URL]);
        if (typeof local[LOCAL_BROKER_URL] === "string" && local[LOCAL_BROKER_URL]) {
          targetUrl = local[LOCAL_BROKER_URL];
        }
      } catch {
        // Ignore storage read failure; native host uses default loopback port.
      }
    }
    const bootstrap = await this.requestNativeBootstrap(targetUrl);
    if (!bootstrap || bootstrap.ok !== true) {
      const failure = nativeHostFailure(typeof bootstrap?.error === "string" ? bootstrap.error : undefined);
      this.lastAutoConnectError = failure.error;
      return {
        connected: false,
        method: "none",
        reason: failure.error,
        code: typeof bootstrap?.code === "string" ? bootstrap.code : failure.code,
      };
    }
    const url = typeof bootstrap.url === "string" ? bootstrap.url : "";
    const pairingCode = typeof bootstrap.pairing_code === "string" ? bootstrap.pairing_code : "";
    if (!url || !pairingCode) {
      const reason = "Native host returned incomplete bootstrap credentials.";
      this.lastAutoConnectError = reason;
      return { connected: false, method: "none", reason };
    }
    try {
      await this.connect(url, pairingCode);
      this.lastAutoConnectError = null;
      return {
        connected: true,
        method: "native",
        started: bootstrap.started === true,
        engine: typeof bootstrap.engine === "string" ? bootstrap.engine : undefined,
        url,
      };
    } catch (error) {
      const reason = error instanceof Error ? error.message : "Automatic runtime pairing failed.";
      this.lastAutoConnectError = reason;
      return {
        connected: false,
        method: "none",
        reason,
      };
    }
  }

  async resume(): Promise<void> {
    const epoch = this.connectionEpoch;
    if (this.resumePromise && this.resumeEpoch === epoch) return this.resumePromise;
    const operation = this.performResume(epoch);
    this.resumePromise = operation;
    this.resumeEpoch = epoch;
    void operation.catch(() => undefined).then(() => {
      if (this.resumePromise === operation) this.resumePromise = null;
    });
    return operation;
  }

  private async performResume(epoch: number): Promise<void> {
    if (!this.currentUrl || !this.clientId || !this.resumeToken) throw new Error("No paired broker session.");
    await this.restoreCursor();
    if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
    this.setStatus(this.reconnectAttempt > 0 ? "reconnecting" : "connecting");
    await this.open(this.currentUrl, epoch);
    if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
    const payload = await this.request("resume", {
      client_id: this.clientId,
      resume_token: this.resumeToken,
      since: this.lastSeq,
    });
    if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
    if (typeof payload.host_id !== "string" || !payload.host_id) throw new Error("Broker resume response is missing host identity.");
    const hostChanged = payload.host_id !== this.hostId;
    if (hostChanged) {
      this.hostId = payload.host_id;
      this.lastSeq = 0;
      this.cursorLoaded = true;
      this.resetListenerCursors();
      await chrome.storage.session.set({ [this.sessionKey(SESSION_HOST)]: this.hostId });
    }
    if (typeof payload.resume_token === "string" && payload.resume_token) {
      this.resumeToken = payload.resume_token;
      await chrome.storage.session.set({ [this.sessionKey(SESSION_RESUME)]: this.resumeToken });
    }
    if (hostChanged) {
      let nextSince = 0;
      let hasMore = true;
      while (hasMore) {
        if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
        const page = await this.request("events.since", { since: nextSince, limit: 500 });
        for (const event of page.events ?? []) {
          if (event.seq <= this.lastSeq) continue;
          if (!await this.dispatchEvent(event, epoch)) throw new Error("Broker event sequence gap.");
        }
        hasMore = page.has_more === true;
        nextSince = Number(page.next_since ?? nextSince);
      }
    } else {
      for (const event of payload.events ?? []) {
        if (event.seq <= this.lastSeq) continue;
        if (!await this.emit(event, epoch)) throw new Error("Broker event sequence gap.");
      }
      let hasMore = payload.has_more === true;
      let nextSince = Number(payload.next_since ?? this.lastSeq);
      while (hasMore) {
        if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
        const page = await this.request("events.since", { since: nextSince, limit: 500 });
        for (const event of page.events ?? []) {
          if (event.seq <= this.lastSeq) continue;
          if (!await this.dispatchEvent(event, epoch)) throw new Error("Broker event sequence gap.");
        }
        hasMore = page.has_more === true;
        nextSince = Number(page.next_since ?? nextSince);
      }
    }
    if (!this.isCurrentEpoch(epoch)) throw new Error("Connection attempt superseded.");
    this.reconnectAttempt = 0;
    this.failedResumes = 0;
    this.setStatus("connected");
  }

  private open(url: string, epoch: number): Promise<void> {
    if (!this.isCurrentEpoch(epoch)) {
      return Promise.reject(new Error("Connection attempt superseded."));
    }
    return new Promise((resolve, reject) => {
      const previous = this.socket;
      const socket = new WebSocket(url);
      this.socket = socket;
      if (previous && previous !== socket && (previous.readyState === WebSocket.OPEN || previous.readyState === WebSocket.CONNECTING)) {
        try { previous.close(); } catch { /* ignore */ }
      }
      let settled = false;
      const resolveOpen = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve();
      };
      const rejectOpen = (error: Error) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(error);
      };
      const timer = setTimeout(() => {
        try { socket.close(); } catch { /* ignore */ }
        rejectOpen(new Error("OpenBrowser on this computer did not answer in time."));
      }, 10000);
      socket.onopen = () => {
        if (!this.isCurrentEpoch(epoch)) {
          try { socket.close(); } catch { /* ignore */ }
          rejectOpen(new Error("Connection attempt superseded."));
          return;
        }
        resolveOpen();
      };
      socket.onerror = () => {
        rejectOpen(new Error("Could not reach OpenBrowser on this computer."));
      };
      socket.onclose = (event) => {
        rejectOpen(new Error(closeMessage(event.reason)));
        if (this.socket !== socket) return;
        this.socket = null;
        this.rejectPending(new Error(closeMessage(event.reason)));
        if (!this.isCurrentEpoch(epoch)) return;
        if (this.intentionalClose) {
          this.setStatus("disconnected");
          return;
        }
        this.scheduleReconnect(event.reason || "Connection closed", epoch);
      };
      socket.onmessage = (event) => {
        if (this.socket !== socket || !this.isCurrentEpoch(epoch)) return;
        this.handleMessage(String(event.data), socket);
      };
    });
  }

  private handleMessage(raw: string, sourceSocket?: WebSocket) {
    let message: any;
    try {
      message = JSON.parse(raw);
    } catch {
      return;
    }
    if (!message || typeof message !== "object") return;
    const pending = typeof message.id === "string" ? this.pending.get(message.id) : undefined;
    if (message.v !== 1) {
      if (pending) {
        clearTimeout(pending.timer);
        this.pending.delete(pending.requestId);
        pending.reject(new BrokerError({
          message: "Unsupported broker protocol version.",
          code: "invalid_request",
          method: pending.method,
          request_id: pending.requestId,
        }));
      }
      return;
    }
    if (message.type === "event") {
      if (message.schema !== 1) return;
      void this.dispatchEvent(message as BrokerEvent);
      return;
    }
    if (message.type === "browser.request") {
      void this.handleBrowserRequest(message as BrowserRequest, sourceSocket);
      return;
    }
    if (!pending) return;
    clearTimeout(pending.timer);
    this.pending.delete(pending.requestId);
    if (typeof message.type === "string" && message.type.endsWith(".error")) {
      const retryAfter = Number(message.retry_after_ms);
      pending.reject(new BrokerError({
        message: typeof message.error === "string" && message.error ? message.error : "Broker request failed.",
        code: typeof message.code === "string" && message.code ? message.code : "internal_error",
        method: pending.method,
        request_id: pending.requestId,
        ...(Number.isFinite(retryAfter) && retryAfter >= 0 ? { retry_after_ms: retryAfter } : {}),
      }));
      return;
    }
    const payload = message.payload ?? {};
    if (["pair", "resume", "capabilities.get"].includes(pending.method) && payload.protocol !== 1) {
      pending.reject(new BrokerError({
        message: "Broker response is missing protocol version 1.",
        code: "invalid_request",
        method: pending.method,
        request_id: pending.requestId,
      }));
      return;
    }
    pending.resolve(payload);
  }

  private async handleBrowserRequest(request: BrowserRequest, sourceSocket?: WebSocket): Promise<void> {
    const respond = (body: Record<string, unknown>) => {
      const socket = sourceSocket ?? this.socket;
      if (!socket || socket.readyState !== WebSocket.OPEN) return;
      socket.send(JSON.stringify({ v: 1, type: "browser.response", id: request.id, ...body }));
    };
    if (!this.browserRequestHandler) {
      respond({ error: "No browser capability handler is registered." });
      return;
    }
    try {
      const payload = await this.browserRequestHandler(request.method, request.params ?? {});
      respond({ payload });
    } catch (error) {
      respond({ error: error instanceof Error ? error.message : "Browser capability failed." });
    }
  }

  request(type: string, payload: object = {}, timeoutMs = 15000): Promise<any> {
    const socket = this.socket;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error("Broker is not connected."));
    }
    const id = crypto.randomUUID();
    const message = { v: 1, type, id, payload };
    const serialized = JSON.stringify(message);
    if (utf8ByteLength(serialized) > MAX_BROKER_MESSAGE_BYTES) {
      return Promise.reject(new Error(`Request exceeds ${MAX_BROKER_MESSAGE_BYTES} bytes.`));
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`${type} timed out.`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer, method: type, requestId: id });
      try {
        socket.send(serialized);
      } catch (error) {
        clearTimeout(timer);
        this.pending.delete(id);
        reject(error instanceof Error ? error : new Error("Broker send failed."));
      }
    });
  }

  private scheduleReconnect(detail: string, epoch = this.connectionEpoch) {
    if (!this.isCurrentEpoch(epoch) || this.reconnectTimer || this.intentionalClose) return;
    this.reconnectAttempt += 1;
    const delay = Math.min(1000 * 2 ** Math.min(this.reconnectAttempt - 1, 5), 30000);
    this.setStatus("reconnecting", detail);
    this.reconnectTimer = setTimeout(async () => {
      this.reconnectTimer = null;
      if (!this.isCurrentEpoch(epoch)) return;
      try {
        await this.resume();
        this.failedResumes = 0;
      } catch {
        if (!this.isCurrentEpoch(epoch)) return;
        this.failedResumes += 1;
        // The program may be gone, not slow: ask the native host to start one, once for each burst.
        if (this.failedResumes === RESTART_AFTER_FAILED_RESUMES) {
          try {
            const result = await this.autoConnect();
            if (result.connected) {
              this.failedResumes = 0;
              return;
            }
          } catch {
            // The next scheduled try goes on as before.
          }
          if (!this.isCurrentEpoch(epoch)) return;
        }
        this.scheduleReconnect("Reconnect failed", epoch);
      }
    }, delay);
  }

  async disconnect(): Promise<void> {
    this.intentionalClose = true;
    this.connectionEpoch += 1;
    this.cancelReconnectTimer();
    this.resumePromise = null;
    this.resumeEpoch = -1;
    this.rejectPending(new Error("Broker disconnected."));
    const socket = this.socket;
    this.socket = null;
    if (socket) {
      try { socket.close(); } catch { /* ignore */ }
    }
    this.clientId = null;
    this.resumeToken = null;
    this.hostId = null;
    this.lastSeq = 0;
    this.cursorLoaded = true;
    this.resetListenerCursors();
    this.cursorWritePromise = Promise.resolve();
    await chrome.storage.session.remove([
      this.sessionKey(SESSION_CLIENT),
      this.sessionKey(SESSION_RESUME),
      this.sessionKey(SESSION_HOST),
      this.cursorStorageKey(),
    ]);
    this.setStatus("disconnected");
  }

}
