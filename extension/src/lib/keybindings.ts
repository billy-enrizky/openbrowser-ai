export const KEYBINDING_DEFAULTS = {
  newThread: "Mod+Shift+N",
  newTerminal: "Alt+N",
  newBrowserTab: "Alt+B",
  reviewApproval: "Alt+A",
  stopActive: "Alt+S",
  searchWorkspace: "Mod+Shift+F",
  openArtifacts: "Alt+R",
  openPlugins: "Alt+P",
  openBoards: "Alt+G",
  openSessionVault: "Alt+V",
  openSettings: "Mod+,",
  commandPalette: "Mod+K",
} as const;

export type KeybindingAction = keyof typeof KEYBINDING_DEFAULTS;

export const KEYBINDING_LABELS: Record<KeybindingAction, string> = {
  newThread: "New thread",
  newTerminal: "New terminal request",
  newBrowserTab: "New browser tab",
  reviewApproval: "Review next approval",
  stopActive: "Stop active run",
  searchWorkspace: "Search workspace",
  openArtifacts: "Open artifacts",
  openPlugins: "Open plugins",
  openBoards: "Open boards",
  openSessionVault: "Open session vault",
  openSettings: "Open settings",
  commandPalette: "Open command palette",
};

const ACTION_IDS = Object.keys(KEYBINDING_DEFAULTS) as KeybindingAction[];
const MODIFIER_ORDER = ["Mod", "Ctrl", "Meta", "Alt", "Shift"] as const;
const MODIFIER_ALIASES: Record<string, (typeof MODIFIER_ORDER)[number]> = {
  mod: "Mod",
  commandorcontrol: "Mod",
  ctrl: "Ctrl",
  control: "Ctrl",
  meta: "Meta",
  cmd: "Meta",
  command: "Meta",
  alt: "Alt",
  option: "Alt",
  shift: "Shift",
};

export function isMacPlatform(): boolean {
  if (typeof navigator === "undefined") return false;
  const platform = `${navigator.platform ?? ""} ${navigator.userAgent ?? ""}`.toLowerCase();
  return platform.includes("mac") || platform.includes("iphone") || platform.includes("ipad");
}

/**
 * The key of an event. On a Mac, Option turns A into another character, so the physical key counts.
 * In a text field that character is what the person wants to type.
 */
function pressedKey(event: KeyboardEvent): string {
  const physical = /^(?:Key|Digit)(.)$/.exec(event.code);
  if (!event.altKey || !physical || /^[a-z0-9]$/i.test(event.key)) return event.key;
  const typing = event.target instanceof HTMLElement && event.target.matches("input, textarea, [contenteditable]");
  return typing ? event.key : physical[1];
}

export function normalizeKeyToken(raw: string): string | null {
  const token = raw.trim();
  if (!token) return null;
  if (/^f([1-9]|1[0-2])$/i.test(token)) return token.toUpperCase();
  const lower = token.toLowerCase();
  if (lower === "space" || token === " ") return "Space";
  if (lower === "comma") return ",";
  if (lower === "period") return ".";
  if (lower === "slash") return "/";
  if (lower === "plus") return "+";
  if (lower === "minus") return "-";
  if (lower === "equals") return "=";
  if (lower === "enter" || lower === "return") return "Enter";
  if (["escape", "esc", "tab", "backspace", "delete", "dead", "unidentified", "control", "shift", "alt", "meta"].includes(lower)) {
    return null;
  }
  if (Array.from(token).length === 1) return token.toUpperCase();
  return null;
}

export function normalizeChord(raw: string): string | null {
  if (typeof raw !== "string") return null;
  const value = raw.trim();
  if (!value || value.length > 64) return null;
  const pieces = value.split("+").map((piece) => piece.trim()).filter(Boolean);
  if (pieces.length === 0) return null;
  const modifiers = new Set<string>();
  let key: string | null = null;
  for (const piece of pieces) {
    const modifier = MODIFIER_ALIASES[piece.toLowerCase()];
    if (modifier) {
      modifiers.add(modifier);
      continue;
    }
    if (key !== null) return null;
    key = normalizeKeyToken(piece);
    if (!key) return null;
  }
  if (!key) return null;
  if (modifiers.has("Mod") && (modifiers.has("Ctrl") || modifiers.has("Meta"))) return null;
  const ordered = MODIFIER_ORDER.filter((modifier) => modifiers.has(modifier));
  return [...ordered, key].join("+");
}

export function normalizeKeybindings(raw: unknown): Partial<Record<KeybindingAction, string>> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const source = raw as Record<string, unknown>;
  const result: Partial<Record<KeybindingAction, string>> = {};
  for (const action of ACTION_IDS) {
    const candidate = source[action];
    if (typeof candidate !== "string") continue;
    const normalized = normalizeChord(candidate);
    if (normalized) result[action] = normalized;
  }
  return result;
}

export function resolveKeybindings(raw: unknown): Record<KeybindingAction, string> {
  const overrides = normalizeKeybindings(raw);
  const resolved = { ...KEYBINDING_DEFAULTS } as Record<KeybindingAction, string>;
  for (const action of ACTION_IDS) {
    if (overrides[action]) resolved[action] = overrides[action]!;
  }
  return resolved;
}

export function chordFromKeyboardEvent(event: KeyboardEvent): string | null {
  if (["Shift", "Control", "Alt", "Meta", "CapsLock"].includes(event.key)) return null;
  const key = normalizeKeyToken(pressedKey(event));
  if (!key) return null;
  const parts: string[] = [];
  if (event.metaKey && event.ctrlKey) {
    parts.push("Meta", "Ctrl");
  } else if (event.metaKey || event.ctrlKey) {
    parts.push("Mod");
  }
  if (event.altKey) parts.push("Alt");
  if (event.shiftKey) parts.push("Shift");
  parts.push(key);
  return normalizeChord(parts.join("+"));
}

export function keybindingMatches(event: KeyboardEvent, chord: string): boolean {
  const normalized = normalizeChord(chord);
  if (!normalized) return false;
  const parts = normalized.split("+");
  const targetKey = parts[parts.length - 1];
  const modifiers = new Set(parts.slice(0, -1));
  const hasMod = modifiers.has("Mod");
  const hasCtrl = modifiers.has("Ctrl");
  const hasMeta = modifiers.has("Meta");
  const hasAlt = modifiers.has("Alt");
  const hasShift = modifiers.has("Shift");

  if (hasMod) {
    if (!(event.metaKey || event.ctrlKey)) return false;
    if (hasCtrl && !event.ctrlKey) return false;
    if (hasMeta && !event.metaKey) return false;
  } else {
    if (hasCtrl !== event.ctrlKey) return false;
    if (hasMeta !== event.metaKey) return false;
  }
  if (hasAlt !== event.altKey) return false;
  if (hasShift !== event.shiftKey) return false;

  if (targetKey === "Space") return event.code === "Space" || event.key === " ";
  const pressed = normalizeKeyToken(pressedKey(event));
  return pressed !== null && pressed.toLowerCase() === targetKey.toLowerCase();
}

export function formatKeybinding(chord: string, mac = isMacPlatform()): string {
  const normalized = normalizeChord(chord) ?? chord;
  return normalized
    .split("+")
    .map((part) => {
      if (part === "Mod") return mac ? "Cmd" : "Ctrl";
      if (part === "Meta") return mac ? "Cmd" : "Meta";
      return part;
    })
    .join("+");
}
