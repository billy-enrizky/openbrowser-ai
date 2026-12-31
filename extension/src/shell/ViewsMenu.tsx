import { Menu } from "@base-ui/react/menu";
import { Clock3, FolderGit2, History, LayoutGrid, type LucideIcon } from "lucide-react";
import type { ViewId } from "./view-types";

const ITEMS: { id: ViewId; label: string; icon: LucideIcon }[] = [
  { id: "projects", label: "Projects", icon: FolderGit2 },
  { id: "automations", label: "Automations", icon: Clock3 },
  { id: "history", label: "History", icon: History },
];

export function ViewsMenu({ active, onNavigate }: { active: ViewId; onNavigate: (view: ViewId) => void }) {
  return (
    <Menu.Root>
      <Menu.Trigger
        type="button"
        className="button button-ghost button-icon topbar-views-menu"
        aria-label="Projects, automations and history"
        title="Projects, automations and history"
        data-testid="workspace-views-menu"
      >
        <LayoutGrid size={15} aria-hidden="true" />
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Positioner sideOffset={6} align="start" className="worktree-menu-positioner">
          <Menu.Popup className="worktree-menu" data-testid="workspace-views-menu-popup">
            {ITEMS.map(({ id, label, icon: Icon }) => (
              <Menu.Item
                key={id}
                className="worktree-menu__item"
                data-testid={`view-menu-${id}`}
                data-active={active === id ? "true" : undefined}
                onClick={() => onNavigate(id)}
              >
                <Icon size={14} aria-hidden="true" />
                <span>{label}</span>
              </Menu.Item>
            ))}
          </Menu.Popup>
        </Menu.Positioner>
      </Menu.Portal>
    </Menu.Root>
  );
}
