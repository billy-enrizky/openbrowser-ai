import { describe, expect, it } from "vitest";
import {
  captureKeybinding,
  checkKeybinding,
  formatKeybinding,
  KEYBINDING_DEFAULTS,
  keybindingMatches,
  resolveKeybindings,
  type KeybindingAction,
} from "./keybindings";

const press = (key: string, init: KeyboardEventInit = {}) => new KeyboardEvent("keydown", { key, ...init });
const ACTIONS = Object.keys(KEYBINDING_DEFAULTS) as KeybindingAction[];

describe("the default shortcuts", () => {
  it.each([true, false])("pass our own rules (Mac: %s)", (mac) => {
    for (const action of ACTIONS) {
      expect(checkKeybinding(KEYBINDING_DEFAULTS[action], action, KEYBINDING_DEFAULTS, mac), action).toEqual({ ok: true });
    }
  });

  it("have a few actions and no Alt key", () => {
    expect(KEYBINDING_DEFAULTS).toEqual({
      commandPalette: "Mod+K",
      newThread: "Mod+Shift+O",
      openSettings: "Mod+,",
      toggleThreads: "Mod+B",
      toggleTerminal: "Mod+J",
      showShortcuts: "Mod+/",
    });
  });
});

describe("how a shortcut is shown", () => {
  it("uses the symbols of a Mac keyboard in Apple's order", () => {
    expect(formatKeybinding("Mod+Shift+O", true)).toBe("\u21e7\u2318O");
    expect(formatKeybinding("Mod+,", true)).toBe("\u2318,");
  });

  it("uses words on Windows and Linux", () => {
    expect(formatKeybinding("Mod+Shift+O", false)).toBe("Ctrl+Shift+O");
    expect(formatKeybinding("Mod+/", false)).toBe("Ctrl+/");
  });
});

describe("which key press counts", () => {
  it("wants Command on a Mac, because Control edits text there", () => {
    expect(keybindingMatches(press("k", { metaKey: true }), "Mod+K", true)).toBe(true);
    expect(keybindingMatches(press("k", { ctrlKey: true }), "Mod+K", true)).toBe(false);
    expect(keybindingMatches(press("k", { metaKey: true, ctrlKey: true }), "Mod+K", true)).toBe(false);
  });

  it("wants Ctrl on Windows and Linux", () => {
    expect(keybindingMatches(press("k", { ctrlKey: true }), "Mod+K", false)).toBe(true);
    expect(keybindingMatches(press("k", { metaKey: true }), "Mod+K", false)).toBe(false);
  });

  it("compares Shift and never accepts Alt", () => {
    expect(keybindingMatches(press("O", { ctrlKey: true, shiftKey: true }), "Mod+Shift+O", false)).toBe(true);
    expect(keybindingMatches(press("o", { ctrlKey: true }), "Mod+Shift+O", false)).toBe(false);
    expect(keybindingMatches(press("K", { ctrlKey: true, shiftKey: true }), "Mod+K", false)).toBe(false);
    expect(keybindingMatches(press("k", { ctrlKey: true, altKey: true }), "Mod+K", false)).toBe(false);
  });

  it("finds a sign that needs Shift on another keyboard, such as / on a German one", () => {
    expect(keybindingMatches(press("/", { ctrlKey: true, shiftKey: true, code: "Digit7" }), "Mod+/", false)).toBe(true);
  });

  it("uses the place of the key when the layout has no Latin letters", () => {
    expect(keybindingMatches(press("\u043b", { ctrlKey: true, code: "KeyK" }), "Mod+K", false)).toBe(true);
    expect(keybindingMatches(press("q", { ctrlKey: true, code: "KeyA" }), "Mod+A", false)).toBe(false);
  });
});

describe("choosing new keys", () => {
  const capture = (event: KeyboardEvent, mac = true) => captureKeybinding(event, "newThread", KEYBINDING_DEFAULTS, mac);

  it("waits while only modifier keys are down", () => {
    expect(capture(press("Meta", { metaKey: true }))).toEqual({ state: "waiting" });
    expect(capture(press("Shift", { metaKey: true, shiftKey: true }))).toEqual({ state: "waiting" });
  });

  it("takes free keys", () => {
    expect(capture(press("u", { metaKey: true }))).toEqual({ state: "ok", chord: "Mod+U" });
    expect(capture(press("U", { ctrlKey: true, shiftKey: true }), false)).toEqual({ state: "ok", chord: "Mod+Shift+U" });
    expect(capture(press("?", { metaKey: true, shiftKey: true }))).toEqual({ state: "ok", chord: "Mod+?" });
  });

  it("takes the keys the action already has", () => {
    expect(capture(press("o", { metaKey: true, shiftKey: true }))).toEqual({ state: "ok", chord: "Mod+Shift+O" });
  });

  it.each([
    ["no Command key", press("u"), "Hold \u2318 and press a letter, a number or a sign."],
    ["Option", press("u", { metaKey: true, altKey: true }), "Hold \u2318 and press a letter, a number or a sign."],
    ["Control on a Mac", press("u", { ctrlKey: true }), "Hold \u2318 and press a letter, a number or a sign."],
    ["an arrow key", press("ArrowUp", { metaKey: true }), "Hold \u2318 and press a letter, a number or a sign."],
    ["a new tab", press("t", { metaKey: true }), "Chrome uses \u2318T."],
    ["a new Incognito window", press("N", { metaKey: true, shiftKey: true }), "Chrome uses \u21e7\u2318N."],
    ["a tab number", press("3", { metaKey: true }), "Chrome uses \u23183."],
    ["quit", press("q", { metaKey: true }), "Your computer uses \u2318Q."],
    ["copy", press("c", { metaKey: true }), "Your computer uses \u2318C."],
    ["keys of another action", press("k", { metaKey: true }), "\u2318K is already used for \u201cSearch and commands\u201d."],
  ])("refuses %s and says why", (_name, event, reason) => {
    expect(capture(event)).toEqual({ state: "refused", reason });
  });

  it("names the keys of Windows and Linux", () => {
    expect(capture(press("u"), false)).toEqual({ state: "refused", reason: "Hold Ctrl and press a letter, a number or a sign." });
    expect(capture(press("w", { ctrlKey: true }), false)).toEqual({ state: "refused", reason: "Chrome uses Ctrl+W." });
    expect(capture(press("q", { ctrlKey: true }), false)).toEqual({ state: "ok", chord: "Mod+Q" });
  });
});

describe("saved shortcuts", () => {
  it("keeps a good one and drops unknown actions", () => {
    const resolved = resolveKeybindings({ newThread: "Mod+Shift+U", openBoards: "Alt+G" });
    expect(resolved).toEqual({ ...KEYBINDING_DEFAULTS, newThread: "Mod+Shift+U" });
  });

  it.each(["Mod+Shift+N", "Alt+N", "Mod+Alt+T", "Bad+Chord", "", 7, null, "Mod+"])("goes back to the default for %j", (saved) => {
    expect(resolveKeybindings({ newThread: saved }).newThread).toBe(KEYBINDING_DEFAULTS.newThread);
  });

  it("goes back to the default when two actions would share keys", () => {
    expect(resolveKeybindings({ newThread: "Mod+K" })).toEqual(KEYBINDING_DEFAULTS);
    expect(resolveKeybindings({ newThread: "Mod+U", openSettings: "Mod+U" })).toEqual(KEYBINDING_DEFAULTS);
  });

  it("allows two actions that changed places", () => {
    const swapped = { commandPalette: "Mod+J", toggleTerminal: "Mod+K" };
    expect(resolveKeybindings(swapped)).toEqual({ ...KEYBINDING_DEFAULTS, ...swapped });
  });
});
