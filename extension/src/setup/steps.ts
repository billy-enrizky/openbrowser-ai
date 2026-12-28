import type { SetupNext } from "../lib/workspace-types";

export type SetupStep = "start" | "install" | "agents" | "sign_in" | "project" | "example" | "done";

export interface SetupMemory {
  started: boolean;
  later: boolean;
  finished: boolean;
  tourSeen: boolean;
}

export const SETUP_MEMORY_KEY = "openbrowser.setup";

export function emptySetupMemory(): SetupMemory {
  return { started: false, later: false, finished: false, tourSeen: false };
}

export function normalizeSetupMemory(value: unknown): SetupMemory {
  const source = value && typeof value === "object" ? (value as Record<string, unknown>) : {};
  return {
    started: source.started === true,
    later: source.later === true,
    finished: source.finished === true,
    tourSeen: source.tourSeen === true,
  };
}

export function currentStep(input: {
  connected: boolean;
  missing: boolean;
  next: SetupNext;
  stored: SetupMemory;
}): SetupStep {
  const { connected, missing, next, stored } = input;
  if (stored.finished) return "done";
  if (!connected || missing) return stored.started ? "install" : "start";
  if (!stored.started) return next === null ? "done" : "start";
  if (next === "agents") return "agents";
  if (next === "sign_in") return "sign_in";
  if (next === "project") return "project";
  return "example";
}

export function showsStarBanner(input: {
  dismissed: boolean;
  step: SetupStep;
  later: boolean;
  firstAnswer: boolean;
}): boolean {
  if (input.dismissed) return false;
  if (input.step !== "done" && !input.later) return false;
  return input.firstAnswer;
}
