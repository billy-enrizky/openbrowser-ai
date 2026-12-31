import { useState, type KeyboardEvent } from "react";
import { Button } from "../components/ui";
import {
  captureKeybinding,
  formatKeybinding,
  isMacPlatform,
  KEYBINDING_ACTIONS,
  KEYBINDING_DEFAULTS,
  KEYBINDING_LABELS,
  resolveKeybindings,
  type KeybindingAction,
} from "../lib/keybindings";

/** `null` brings back the default of an action. */
export type KeybindingChanges = Partial<Record<KeybindingAction, string | null>>;

export function ShortcutsPane({ saved, onChange, mac = isMacPlatform() }: {
  saved: unknown;
  onChange: (next: KeybindingChanges) => void;
  mac?: boolean;
}) {
  const [listening, setListening] = useState<KeybindingAction | null>(null);
  const [reason, setReason] = useState("");
  const current = resolveKeybindings(saved);
  const changed = KEYBINDING_ACTIONS.filter((action) => current[action] !== KEYBINDING_DEFAULTS[action]);
  const own = Object.fromEntries(changed.map((action) => [action, current[action]])) as KeybindingChanges;

  const stop = () => {
    setListening(null);
    setReason("");
  };
  const listen = (action: KeybindingAction) => {
    setListening(action);
    setReason("");
  };
  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, action: KeybindingAction) => {
    if (listening !== action || event.key === "Tab") return;
    // The keys are the new choice here, so nothing else may act on them.
    event.preventDefault();
    event.nativeEvent.stopImmediatePropagation();
    if (event.key === "Escape") {
      stop();
      return;
    }
    const result = captureKeybinding(event.nativeEvent, action, current, mac);
    if (result.state === "waiting") return;
    if (result.state === "refused") {
      setReason(result.reason);
      return;
    }
    stop();
    if (result.chord !== current[action]) {
      onChange({ ...own, [action]: result.chord === KEYBINDING_DEFAULTS[action] ? null : result.chord });
    }
  };

  return (
    <div className="shortcuts" data-testid="settings-shortcuts-pane">
      <p className="settings-note">Click a shortcut, then press the new keys.</p>
      <ul>
        {KEYBINDING_ACTIONS.map((action) => (
          <li key={action}>
            <span id={`shortcut-name-${action}`}>{KEYBINDING_LABELS[action]}</span>
            <button
              type="button"
              className="shortcut-keys"
              data-testid={`shortcut-${action}`}
              data-listening={listening === action || undefined}
              aria-labelledby={`shortcut-name-${action} shortcut-keys-${action}`}
              onClick={() => listen(action)}
              onBlur={stop}
              onKeyDown={(event) => onKeyDown(event, action)}
            >
              <kbd id={`shortcut-keys-${action}`}>{listening === action ? "Press the keys" : formatKeybinding(current[action], mac)}</kbd>
            </button>
            {listening === action ? <p role="status" className="shortcut-reason">{reason}</p> : null}
          </li>
        ))}
        <li>
          <span>Stop the agent</span>
          <kbd>Esc</kbd>
        </li>
      </ul>
      {changed.length ? (
        <Button
          variant="secondary"
          size="sm"
          data-testid="shortcuts-reset"
          onClick={() => onChange(Object.fromEntries(changed.map((action) => [action, null])) as KeybindingChanges)}
        >
          Reset all shortcuts
        </Button>
      ) : null}
    </div>
  );
}
