import { vi } from "vitest";
import type { SetupAgent } from "../lib/workspace-types";
import type { UseSetupResult } from "./useSetup";

/** An agent and a setup state for tests. */
export function makeAgent(overrides: Partial<SetupAgent> & { id: string; name: string }): SetupAgent {
  return {
    installed: true,
    version: "1.0.0",
    ready: false,
    method: null,
    accounts: ["api_key", "bedrock", "vertex", "azure", "litellm"],
    install: "",
    sign_in: "",
    ...overrides,
  };
}

export function makeSetup(overrides: Partial<UseSetupResult> = {}): UseSetupResult {
  return {
    step: "start",
    agents: [],
    status: null,
    error: null,
    later: false,
    loading: false,
    tourSeen: false,
    progress: {},
    signInState: null,
    start: vi.fn(async () => {}),
    install: vi.fn(async () => {}),
    signIn: vi.fn(async () => {}),
    cancelSignIn: vi.fn(async () => {}),
    saveAccount: vi.fn(async () => []),
    createProject: vi.fn(async () => null),
    chooseFolder: vi.fn(async () => null),
    finishLater: vi.fn(async () => {}),
    resume: vi.fn(async () => {}),
    finish: vi.fn(async () => {}),
    refresh: vi.fn(async () => null),
    probe: vi.fn(async () => {}),
    showAgents: vi.fn(async () => null),
    clearAccount: vi.fn(async () => {}),
    markTourSeen: vi.fn(async () => {}),
    ...overrides,
  };
}
