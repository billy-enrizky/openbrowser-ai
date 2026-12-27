import { Command } from "cmdk";
import { useEffect, useRef } from "react";
import { keybindingMatches } from "../lib/keybindings";

export interface CommandAction {
  id: string;
  label: string;
  keywords?: string;
  shortcut?: string;
  disabled?: boolean;
  run: () => void;
}

export function CommandPalette({
  open,
  onOpenChange,
  actions,
  shortcut = "Mod+K",
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  actions: CommandAction[];
  shortcut?: string;
}) {
  // cmdk's dialog has no Radix trigger, so its close auto-focus is a no-op.
  // Remember the focused element while closed and return focus to it on close.
  const openerRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (open) return;
    const remember = () => {
      const active = document.activeElement;
      if (active instanceof HTMLElement && active !== document.body && !active.closest(".command-dialog")) {
        openerRef.current = active;
      }
    };
    remember();
    document.addEventListener("focusin", remember);
    return () => document.removeEventListener("focusin", remember);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    return () => {
      const opener = openerRef.current;
      openerRef.current = null;
      if (opener && document.contains(opener)) opener.focus();
    };
  }, [open]);

  useEffect(() => {
    const listener = (event: KeyboardEvent) => {
      if (keybindingMatches(event, shortcut)) {
        event.preventDefault();
        onOpenChange(!open);
      }
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, [open, onOpenChange, shortcut]);

  return (
    <Command.Dialog open={open} onOpenChange={onOpenChange} label="OpenBrowser command palette" className="command-dialog">
      <Command.Input placeholder="Type a command or search" aria-label="Command" />
      <Command.List>
        <Command.Empty>No matching command.</Command.Empty>
        <Command.Group heading="Workspace">
          {actions.map((action) => (
            <Command.Item
              key={action.id}
              value={action.keywords ? `${action.label} ${action.keywords}` : action.label}
              disabled={action.disabled}
              onSelect={() => {
                onOpenChange(false);
                action.run();
              }}
            >
              <span>{action.label}</span>
              {action.shortcut ? <kbd>{action.shortcut}</kbd> : null}
            </Command.Item>
          ))}
        </Command.Group>
      </Command.List>
    </Command.Dialog>
  );
}
