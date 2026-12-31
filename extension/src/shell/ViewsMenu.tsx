import { Menu } from "@base-ui/react/menu";
import {
  ArchiveRestore,
  Blocks,
  Bot,
  BotMessageSquare,
  FolderGit2,
  History,
  LayoutGrid,
  MessagesSquare,
  Package,
  Plug,
  Puzzle,
  Search,
  Settings,
  SquareKanban,
  type LucideIcon,
} from "lucide-react";
import type { ViewId } from "./view-types";

interface ViewMenuItem {
  id: ViewId;
  label: string;
  icon: LucideIcon;
  primary?: boolean;
}

const ITEMS: ViewMenuItem[] = [
  { id: "threads", label: "Threads", icon: MessagesSquare, primary: true },
  { id: "projects", label: "Projects", icon: FolderGit2, primary: true },
  { id: "search", label: "Search", icon: Search },
  { id: "automations", label: "Automations", icon: Bot },
  { id: "connectors", label: "Connectors", icon: Plug },
  { id: "artifacts", label: "Artifacts", icon: Package },
  { id: "skills", label: "Skills", icon: Blocks },
  { id: "plugins", label: "Plugins", icon: Puzzle },
  { id: "boards", label: "Boards", icon: SquareKanban },
  { id: "imports", label: "Imports", icon: History },
  { id: "session-vault", label: "Session Vault", icon: ArchiveRestore },
  { id: "bots", label: "Bots", icon: BotMessageSquare },
  { id: "settings", label: "Workspace settings", icon: Settings },
];

export function ViewsMenu({ active, onNavigate }: { active: ViewId; onNavigate: (view: ViewId) => void }) {
  const primary = ITEMS.filter((item) => item.primary);
  const optional = ITEMS.filter((item) => !item.primary);
  const renderItem = (item: ViewMenuItem) => {
    const Icon = item.icon;
    return (
      <Menu.Item
        key={item.id}
        className="worktree-menu__item"
        data-testid={`view-menu-${item.id}`}
        data-active={active === item.id ? "true" : undefined}
        onClick={() => onNavigate(item.id)}
      >
        <Icon size={14} aria-hidden="true" />
        <span>{item.label}</span>
      </Menu.Item>
    );
  };
  return (
    <Menu.Root>
      <Menu.Trigger
        type="button"
        className="button button-ghost button-icon topbar-views-menu"
        aria-label="Workspace views"
        title="Workspace views"
        data-testid="workspace-views-menu"
      >
        <LayoutGrid size={15} />
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Positioner sideOffset={6} align="start" className="worktree-menu-positioner">
          <Menu.Popup className="worktree-menu" data-testid="workspace-views-menu-popup" aria-label="Workspace views">
            {primary.map(renderItem)}
            <Menu.Separator className="worktree-menu__separator" />
            {optional.map(renderItem)}
          </Menu.Popup>
        </Menu.Positioner>
      </Menu.Portal>
    </Menu.Root>
  );
}
