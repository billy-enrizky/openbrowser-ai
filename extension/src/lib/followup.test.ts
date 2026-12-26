import { describe, expect, it } from "vitest";
import {
  alternateFollowupMode,
  followupActionHint,
  followupActionLabel,
  followupModeFromPreferences,
  resolveFollowupMode,
} from "./followup";

describe("follow-up mode helpers", () => {
  it("reads the stored Chat preference and falls back to steer", () => {
    expect(followupModeFromPreferences({ followup_mode: "queue" })).toBe("queue");
    expect(followupModeFromPreferences({ followup_mode: "steer" })).toBe("steer");
    expect(followupModeFromPreferences({ followup_mode: "bogus" })).toBe("steer");
    expect(followupModeFromPreferences({})).toBe("steer");
    expect(followupModeFromPreferences(null)).toBe("steer");
  });

  it("swaps the mode for one message with the alternate modifier", () => {
    expect(alternateFollowupMode("steer")).toBe("queue");
    expect(alternateFollowupMode("queue")).toBe("steer");
    expect(resolveFollowupMode("steer", false)).toBe("steer");
    expect(resolveFollowupMode("steer", true)).toBe("queue");
    expect(resolveFollowupMode("queue", false)).toBe("queue");
    expect(resolveFollowupMode("queue", true)).toBe("steer");
  });

  it("labels the follow-up control and names the alternate modifier", () => {
    expect(followupActionLabel("queue")).toBe("Queue");
    expect(followupActionLabel("steer")).toBe("Steer");
    expect(followupActionHint("queue")).toContain("Hold Cmd or Ctrl to steer");
    expect(followupActionHint("steer")).toContain("Hold Cmd or Ctrl to queue");
  });
});
