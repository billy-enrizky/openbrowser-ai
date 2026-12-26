export type FollowupMode = "queue" | "steer";

/// The stored Chat preference decides what Enter and the follow-up control do
/// while a run is active. A missing or unknown value falls back to steering.
export function followupModeFromPreferences(
  preferences: Record<string, unknown> | null | undefined,
): FollowupMode {
  return preferences?.followup_mode === "queue" ? "queue" : "steer";
}

export function alternateFollowupMode(mode: FollowupMode): FollowupMode {
  return mode === "queue" ? "steer" : "queue";
}

/// Holding Cmd or Ctrl on the composer swaps the configured follow-up mode for
/// one message, matching the T3 Code alternate dispatch.
export function resolveFollowupMode(mode: FollowupMode, alternate: boolean): FollowupMode {
  return alternate ? alternateFollowupMode(mode) : mode;
}

export function followupActionLabel(mode: FollowupMode): string {
  return mode === "queue" ? "Queue" : "Steer";
}

export function followupActionHint(mode: FollowupMode): string {
  return mode === "queue"
    ? "Queue this follow-up after the active run. Hold Cmd or Ctrl to steer it instead."
    : "Steer the active run. Hold Cmd or Ctrl to queue the follow-up instead.";
}
