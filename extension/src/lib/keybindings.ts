/** `Mod` is Command on a Mac and Ctrl on Windows and Linux. */
export const KEYBINDING_DEFAULTS = {
  commandPalette: "Mod+K",
  newThread: "Mod+Shift+O",
  openSettings: "Mod+,",
  toggleThreads: "Mod+B",
  toggleTerminal: "Mod+J",
  showShortcuts: "Mod+/",
} as const;

export type KeybindingAction = keyof typeof KEYBINDING_DEFAULTS;
export type Keybindings = Record<KeybindingAction, string>;

export const KEYBINDING_LABELS: Record<KeybindingAction, string> = {
  commandPalette: "Search and commands",
  newThread: "New thread",
  openSettings: "Settings",
  toggleThreads: "Show or hide threads",
  toggleTerminal: "Show or hide the terminal",
  showShortcuts: "All shortcuts",
};

export const KEYBINDING_ACTIONS = Object.keys(KEYBINDING_DEFAULTS) as KeybindingAction[];

/** The first four never reach a page (Chromium: kReservedCommandIds). The others work, but people need them. */
const CHROME_KEYS = [
  ..."TNW", "Shift+T", "Shift+N", "Shift+W",
  ..."123456789", ..."0+-=", ..."DFLPR", "Shift+R",
];
const TEXT_KEYS = [..."ACVXZ", "Shift+Z", "Shift+V"];
const COMPUTER_KEYS = { mac: [...TEXT_KEYS, ..."QHM", "Shift+Q"], other: [...TEXT_KEYS, "Y"] };

export function isMacPlatform(): boolean {
  if (typeof navigator === "undefined") return false;
  return /mac|iphone|ipad/i.test(`${navigator.platform ?? ""} ${navigator.userAgent ?? ""}`);
}

/** The letter, number or sign of a key press, or null for keys such as an arrow. */
function keyOf(event: KeyboardEvent): string | null {
  if (/^[!-~]$/.test(event.key)) return event.key.toUpperCase();
  // A layout without Latin letters gives its own letter. The place of the key still says which one is meant.
  return /^(?:Key|Digit)(.)$/.exec(event.code)?.[1] ?? null;
}

/** The person sees a sign such as `?` as one key, so Shift counts only for letters and numbers. */
function chordOf(event: KeyboardEvent, mac: boolean): string | null {
  const key = keyOf(event);
  const [wanted, other] = mac ? [event.metaKey, event.ctrlKey] : [event.ctrlKey, event.metaKey];
  if (!key || !wanted || other || event.altKey) return null;
  return `Mod+${event.shiftKey && /[A-Z0-9]/.test(key) ? "Shift+" : ""}${key}`;
}

export function keybindingMatches(event: KeyboardEvent, chord: string, mac = isMacPlatform()): boolean {
  return chordOf(event, mac) === chord;
}

export function formatKeybinding(chord: string, mac = isMacPlatform()): string {
  if (!mac) return chord.replace("Mod+", "Ctrl+");
  const key = chord.replace("Mod+", "").replace("Shift+", "");
  return `${chord.includes("Shift+") ? "\u21e7" : ""}\u2318${key}`;
}

type Check = { ok: true } | { ok: false; reason: string };

export function checkKeybinding(chord: string, action: KeybindingAction, current: Keybindings, mac = isMacPlatform()): Check {
  const keys = formatKeybinding(chord, mac);
  if (!/^Mod\+(?:Shift\+[A-Z0-9]|[!-`{-~])$/.test(chord)) {
    return { ok: false, reason: `Hold ${mac ? "\u2318" : "Ctrl"} and press a letter, a number or a sign.` };
  }
  const plain = chord.slice("Mod+".length);
  if (CHROME_KEYS.includes(plain)) return { ok: false, reason: `Chrome uses ${keys}.` };
  if ((mac ? COMPUTER_KEYS.mac : COMPUTER_KEYS.other).includes(plain)) return { ok: false, reason: `Your computer uses ${keys}.` };
  const user = KEYBINDING_ACTIONS.find((item) => item !== action && current[item] === chord);
  return user ? { ok: false, reason: `${keys} is already used for \u201c${KEYBINDING_LABELS[user]}\u201d.` } : { ok: true };
}

export type Capture = { state: "waiting" } | { state: "ok"; chord: string } | { state: "refused"; reason: string };

export function captureKeybinding(event: KeyboardEvent, action: KeybindingAction, current: Keybindings, mac = isMacPlatform()): Capture {
  if (["Shift", "Control", "Alt", "Meta", "CapsLock"].includes(event.key)) return { state: "waiting" };
  const chord = chordOf(event, mac) ?? "";
  const check = checkKeybinding(chord, action, current, mac);
  return check.ok ? { state: "ok", chord } : { state: "refused", reason: check.reason };
}

/** Saved keys that pass today's rules. Older versions saved keys that Chrome never sends to a page. */
export function resolveKeybindings(raw: unknown): Keybindings {
  const source = raw && typeof raw === "object" ? raw as Record<string, unknown> : {};
  const nobody = Object.fromEntries(KEYBINDING_ACTIONS.map((action) => [action, ""])) as Keybindings;
  const saved = new Map<KeybindingAction, string>();
  for (const action of KEYBINDING_ACTIONS) {
    const chord = source[action];
    if (typeof chord === "string" && checkKeybinding(chord, action, nobody).ok) saved.set(action, chord);
  }
  for (;;) {
    const resolved: Keybindings = { ...KEYBINDING_DEFAULTS, ...Object.fromEntries(saved) };
    const clash = KEYBINDING_ACTIONS.filter((action) => saved.has(action)
      && KEYBINDING_ACTIONS.some((other) => other !== action && resolved[other] === resolved[action]));
    if (!clash.length) return resolved;
    for (const action of clash) saved.delete(action);
  }
}
