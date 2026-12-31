import { Command } from "cmdk";
import { useEffect, useRef, useState } from "react";
import { LoadingState } from "./ui";

export interface CommandAction {
  id: string;
  label: string;
  keywords?: string;
  shortcut?: string;
  /** What kind of thing this is, for something that was found. */
  hint?: string;
  disabled?: boolean;
  run: () => void;
}

export function CommandPalette({
  open,
  onOpenChange,
  actions,
  search,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  actions: CommandAction[];
  /** Finds more than the commands, such as a thread by its messages. */
  search?: (query: string) => Promise<CommandAction[]>;
}) {
  const [query, setQuery] = useState("");
  const [found, setFound] = useState<CommandAction[]>([]);
  const [searching, setSearching] = useState(false);
  const searchRef = useRef(search);
  searchRef.current = search;

  useEffect(() => {
    if (!open) setQuery("");
  }, [open]);

  useEffect(() => {
    const text = query.trim();
    setFound([]);
    setSearching(Boolean(text && searchRef.current));
    if (!text || !searchRef.current) return;
    let current = true;
    const timer = window.setTimeout(() => {
      void searchRef.current!(text).catch(() => []).then((items) => {
        if (!current) return;
        setFound(items);
        setSearching(false);
      });
    }, 200);
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [query]);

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

  const row = (action: CommandAction) => (
    <>
      <span>{action.label}</span>
      {action.shortcut ? <kbd>{action.shortcut}</kbd> : null}
      {action.hint ? <span className="muted">{action.hint}</span> : null}
    </>
  );
  const pick = (action: CommandAction) => {
    onOpenChange(false);
    action.run();
  };

  return (
    <Command.Dialog open={open} onOpenChange={onOpenChange} label="Search and commands" className="command-dialog">
      <Command.Input placeholder="Search threads, projects and commands" aria-label="Search and commands" value={query} onValueChange={setQuery} />
      <Command.List>
        {searching ? <LoadingState className="command-searching">Searching</LoadingState> : null}
        {!searching && !found.length ? <Command.Empty>Nothing found</Command.Empty> : null}
        <Command.Group>
          {actions.map((action) => (
            <Command.Item
              key={action.id}
              value={action.keywords ? `${action.label} ${action.keywords}` : action.label}
              disabled={action.disabled}
              onSelect={() => pick(action)}
            >
              {row(action)}
            </Command.Item>
          ))}
        </Command.Group>
        {found.length ? (
          <Command.Group heading="Found" forceMount>
            {found.map((action) => <Command.Item key={action.id} value={action.id} forceMount onSelect={() => pick(action)}>{row(action)}</Command.Item>)}
          </Command.Group>
        ) : null}
      </Command.List>
    </Command.Dialog>
  );
}
