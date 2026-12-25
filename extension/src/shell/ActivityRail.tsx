import { Blocks, Bot, FolderGit2, History, Home, MessagesSquare, Plug, Search, Settings } from "lucide-react";
import type { ReactNode } from "react";

export type ViewId = "home" | "threads" | "projects" | "automations" | "connectors" | "skills" | "imports" | "search" | "settings";

const ITEMS: Array<{ id: ViewId; label: string; icon: ReactNode }> = [
  { id: "home", label: "Home", icon: <Home size={16} strokeWidth={1.75} /> },
  { id: "threads", label: "Threads and Tasks", icon: <MessagesSquare size={16} strokeWidth={1.75} /> },
  { id: "projects", label: "Workspaces and Projects", icon: <FolderGit2 size={16} strokeWidth={1.75} /> },
  { id: "automations", label: "Automations and Bots", icon: <Bot size={16} strokeWidth={1.75} /> },
  { id: "connectors", label: "Connectors", icon: <Plug size={16} strokeWidth={1.75} /> },
  { id: "skills", label: "Skills, Extensions, Plugins", icon: <Blocks size={16} strokeWidth={1.75} /> },
  { id: "imports", label: "Imports", icon: <History size={16} strokeWidth={1.75} /> },
  { id: "search", label: "Search", icon: <Search size={16} strokeWidth={1.75} /> },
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
