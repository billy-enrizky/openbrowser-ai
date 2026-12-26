import { Command } from "cmdk";
import { useEffect } from "react";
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
