import { ArchiveRestore, Blocks, Bot, BotMessageSquare, FolderGit2, History, MessagesSquare, Package, Plug, Puzzle, Search, Settings, SquareKanban, StickyNote } from "lucide-react";
import type { ReactNode } from "react";

export type ViewId = "projects" | "threads" | "bots" | "automations" | "connectors" | "artifacts" | "skills" | "plugins" | "boards" | "imports" | "session-vault" | "search" | "notes" | "settings";

const ITEMS: Array<{ id: ViewId; label: string; icon: ReactNode }> = [
  { id: "projects", label: "Choose Project", icon: <FolderGit2 size={16} strokeWidth={1.75} /> },
  { id: "threads", label: "Threads and Tasks", icon: <MessagesSquare size={16} strokeWidth={1.75} /> },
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

export function ActivityRail({ active, onChange }: { active: ViewId; onChange: (view: ViewId) => void }) {
  return (
    <nav className="activity-rail" aria-label="Workspace sections">
      {ITEMS.map((item) => (
        <button
          key={item.id}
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
      ))}
    </nav>
  );
}
