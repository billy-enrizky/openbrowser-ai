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

  it("includes dedicated Artifacts and Plugins navigation defaults and overrides", () => {
    const resolved = resolveKeybindings({ openPlugins: "Mod+Shift+P" });
    expect(resolved.openArtifacts).toBe("Alt+R");
    expect(resolved.openPlugins).toBe("Mod+Shift+P");
    expect(keybindingMatches(keyEvent({ key: "r", altKey: true }), resolved.openArtifacts)).toBe(true);
    expect(keybindingMatches(keyEvent({ key: "p", metaKey: true, shiftKey: true }), resolved.openPlugins)).toBe(true);
  });

  it("includes dedicated Boards and Session Vault navigation defaults and overrides", () => {
    const resolved = resolveKeybindings({ openSessionVault: "Mod+Shift+V" });
    expect(resolved.openBoards).toBe("Alt+G");
    expect(resolved.openSessionVault).toBe("Mod+Shift+V");
    expect(keybindingMatches(keyEvent({ key: "g", altKey: true }), resolved.openBoards)).toBe(true);
    expect(keybindingMatches(keyEvent({ key: "v", metaKey: true, shiftKey: true }), resolved.openSessionVault)).toBe(true);
  });

  it("formats platform labels without changing stored chords", () => {
    expect(formatKeybinding("Mod+Shift+N", true)).toBe("Cmd+Shift+N");
    expect(formatKeybinding("Mod+Shift+N", false)).toBe("Ctrl+Shift+N");
  });

  it("matches Option shortcuts on a Mac, where Option changes the typed letter", () => {
    const press = (key: string, code: string) => new KeyboardEvent("keydown", { key, code, altKey: true });
    expect(keybindingMatches(press("\u00e5", "KeyA"), "Alt+A")).toBe(true);
    expect(keybindingMatches(press("\u00a1", "Digit1"), "Alt+1")).toBe(true);
    expect(keybindingMatches(press("\u00df", "KeyS"), "Alt+A")).toBe(false);
    expect(keybindingMatches(new KeyboardEvent("keydown", { key: "q", code: "KeyA" }), "A")).toBe(false);
  });

  it("leaves letters typed with Option in a text field alone", () => {
    const field = document.body.appendChild(document.createElement("textarea"));
    let matched = true;
    field.addEventListener("keydown", (event) => { matched = keybindingMatches(event, "Alt+A"); });
    field.dispatchEvent(new KeyboardEvent("keydown", { key: "\u0105", code: "KeyA", altKey: true }));
    field.remove();
    expect(matched).toBe(false);
  });
});
