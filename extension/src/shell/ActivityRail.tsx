import { ArchiveRestore, Blocks, Bot, BotMessageSquare, ChevronDown, ChevronUp, History, MessagesSquare, Package, Plug, Puzzle, Search, Settings, SquareKanban, StickyNote } from "lucide-react";
import { useState, type ReactNode } from "react";

export type ViewId = "projects" | "threads" | "bots" | "automations" | "connectors" | "artifacts" | "skills" | "plugins" | "boards" | "imports" | "session-vault" | "search" | "notes" | "settings";

interface RailItem {
  id: ViewId;
  label: string;
  icon: ReactNode;
  primary?: boolean;
}

const ITEMS: RailItem[] = [
  { id: "threads", label: "Threads and Tasks", icon: <MessagesSquare size={16} strokeWidth={1.75} />, primary: true },
  { id: "bots", label: "Bots", icon: <BotMessageSquare size={16} strokeWidth={1.75} /> },
  { id: "automations", label: "Automations and Bots", icon: <Bot size={16} strokeWidth={1.75} /> },
  { id: "connectors", label: "Connectors", icon: <Plug size={16} strokeWidth={1.75} /> },
  { id: "artifacts", label: "Artifacts", icon: <Package size={16} strokeWidth={1.75} /> },
  { id: "skills", label: "Skills, Extensions, Plugins", icon: <Blocks size={16} strokeWidth={1.75} /> },
  { id: "plugins", label: "Plugins", icon: <Puzzle size={16} strokeWidth={1.75} /> },
  { id: "boards", label: "Boards", icon: <SquareKanban size={16} strokeWidth={1.75} /> },
  { id: "imports", label: "Imports", icon: <History size={16} strokeWidth={1.75} /> },
  { id: "session-vault", label: "Session Vault", icon: <ArchiveRestore size={16} strokeWidth={1.75} /> },
  { id: "search", label: "Search", icon: <Search size={16} strokeWidth={1.75} /> },
  { id: "notes", label: "Notes and Snapshots", icon: <StickyNote size={16} strokeWidth={1.75} /> },
  { id: "settings", label: "Settings", icon: <Settings size={16} strokeWidth={1.75} /> },
];

const PRIMARY = ITEMS.filter((item) => item.primary);
const OPTIONAL = ITEMS.filter((item) => !item.primary);

function RailButton({
  item,
  active,
  onChange,
}: {
  item: RailItem;
  active: ViewId;
  onChange: (view: ViewId) => void;
}) {
  return (
    <button
      type="button"
      className={`rail-button ${active === item.id ? "active" : ""}`}
      aria-label={item.label}
      aria-current={active === item.id ? "page" : undefined}
      title={item.label}
      data-view={item.id}
      onClick={() => onChange(item.id)}
    >
      {item.icon}
      <span className="sr-only">{item.label}</span>
    </button>
  );
}

export function ActivityRail({
  active,
  onChange,
  locked = false,
}: {
  active: ViewId;
  onChange: (view: ViewId) => void;
  locked?: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  // While the setup page says OpenBrowser could not start, the optional views stay folded
  // and the more toggle cannot be pressed until startup succeeds.
  const open = expanded && !locked;
  const activeOptional = OPTIONAL.find((item) => item.id === active);
  return (
    <nav
      className="activity-rail"
      aria-label="Workspace sections"
      data-expanded={open ? "true" : "false"}
      data-locked={locked ? "true" : "false"}
    >
      {PRIMARY.map((item) => (
        <RailButton key={item.id} item={item} active={active} onChange={onChange} />
      ))}
      {!open && activeOptional && !locked ? <RailButton item={activeOptional} active={active} onChange={onChange} /> : null}
      <button
        type="button"
        className="rail-button rail-more"
        aria-label={open ? "Show fewer views" : "More views"}
        aria-expanded={open}
        aria-disabled={locked || undefined}
        disabled={locked}
        title={locked ? "Setup is not finished yet" : open ? "Show fewer views" : "More views"}
        data-testid="activity-rail-more"
        onClick={() => {
          if (locked) return;
          setExpanded((value) => !value);
        }}
      >
        {open ? <ChevronUp size={16} strokeWidth={1.75} /> : <ChevronDown size={16} strokeWidth={1.75} />}
        <span className="sr-only">{open ? "Show fewer views" : "More views"}</span>
      </button>
      {open
        ? OPTIONAL.map((item) => (
            <RailButton key={item.id} item={item} active={active} onChange={onChange} />
          ))
        : null}
    </nav>
  );
}
