import { describe, expect, it } from "vitest";
import {
  chordFromKeyboardEvent,
  formatKeybinding,
  keybindingMatches,
  normalizeChord,
  normalizeKeybindings,
  resolveKeybindings,
} from "./keybindings";

function keyEvent(init: KeyboardEventInit): KeyboardEvent {
  return new KeyboardEvent("keydown", init);
}

describe("keybindings", () => {
  it("normalizes and rejects malformed chords", () => {
    expect(normalizeChord("shift+mod+n")).toBe("Mod+Shift+N");
    expect(normalizeChord("CommandOrControl+,")).toBe("Mod+,");
    expect(normalizeChord("Alt+Shift+K")).toBe("Alt+Shift+K");
    expect(normalizeChord("Mod+Ctrl+N")).toBeNull();
    expect(normalizeChord("Mod+")).toBeNull();
    expect(normalizeChord("not-a-chord")).toBeNull();
  });

  it("resolves defaults and filters unknown actions and invalid overrides", () => {
    const resolved = resolveKeybindings({ newThread: "Mod+Alt+T", unknown: "Mod+X", newTerminal: "Bad+Chord" });
    expect(resolved.newThread).toBe("Mod+Alt+T");
    expect(resolved.newTerminal).toBe("Alt+N");
    expect(normalizeKeybindings({ unknown: "Mod+X" })).toEqual({});
  });

  it("matches Mod on either platform modifier and preserves exact modifier checks", () => {
    expect(keybindingMatches(keyEvent({ key: "n", metaKey: true, shiftKey: true }), "Mod+Shift+N")).toBe(true);
    expect(keybindingMatches(keyEvent({ key: "n", ctrlKey: true, shiftKey: true }), "Mod+Shift+N")).toBe(true);
    expect(keybindingMatches(keyEvent({ key: "n", ctrlKey: true }), "Mod+Shift+N")).toBe(false);
    expect(keybindingMatches(keyEvent({ key: ",", ctrlKey: true }), "Mod+,")).toBe(true);
    expect(keybindingMatches(keyEvent({ key: " ", code: "Space", altKey: true }), "Alt+Space")).toBe(true);
  });

  it("captures a normalized chord from a keyboard event", () => {
    expect(chordFromKeyboardEvent(keyEvent({ key: "N", ctrlKey: true, shiftKey: true }))).toBe("Mod+Shift+N");
    expect(chordFromKeyboardEvent(keyEvent({ key: "k", metaKey: true, altKey: true }))).toBe("Mod+Alt+K");
    expect(chordFromKeyboardEvent(keyEvent({ key: "Tab" }))).toBeNull();
  });

  it("formats platform labels without changing stored chords", () => {
    expect(formatKeybinding("Mod+Shift+N", true)).toBe("Cmd+Shift+N");
    expect(formatKeybinding("Mod+Shift+N", false)).toBe("Ctrl+Shift+N");
  });
});
