import { useState } from "react";
import { Menu } from "@base-ui/react/menu";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpRight,
  ChevronRight,
  Ellipsis,
  FileText,
  FolderGit2,
  GitBranch,
  GitCompareArrows,
  GitPullRequest,
  RefreshCw,
  SquarePen,
  Trash2,
} from "lucide-react";
import { Badge, Button } from "../components/ui";
import { ExternalLink } from "../components/ExternalLink";
import type { BrokerClient } from "../lib/protocol";
import type { Project, Worktree } from "../lib/workspace-types";

export interface WorktreeCardActions {
  onOpen: () => void;
  onOpenFiles: () => void;
  onOpenDiff: () => void;
  onOpenPullRequest: () => void;
  onOpenEditor: () => void;
  onRefresh: () => void;
  onCleanup: () => void;
}

function AheadBehind({ ahead, behind }: { ahead?: number; behind?: number }) {
  if (!ahead && !behind) return null;
  return (
    <span className="worktree-card__ahead-behind" data-testid="worktree-ahead-behind">
      {ahead ? (
        <span
          className="worktree-card__counter"
          data-testid="worktree-ahead"
          aria-label={`${ahead} commits ahead of upstream`}
          title={`${ahead} ahead of upstream`}
        >
          <ArrowUp size={12} aria-hidden="true" />
          <span aria-hidden="true">{ahead}</span>
        </span>
      ) : null}
      {behind ? (
        <span
          className="worktree-card__counter"
          data-testid="worktree-behind"
          aria-label={`${behind} commits behind upstream`}
          title={`${behind} behind upstream`}
        >
          <ArrowDown size={12} aria-hidden="true" />
          <span aria-hidden="true">{behind}</span>
        </span>
      ) : null}
    </span>
  );
}

function WorktreeMenu({
  slug,
  actions,
  busy,
}: {
  slug: string;
  actions: WorktreeCardActions;
  busy: boolean;
}) {
  return (
    <Menu.Root>
      <Menu.Trigger
        type="button"
        className="worktree-card__menu-trigger"
        aria-label="More source control actions"
        title="More source control actions"
        data-testid={`worktree-menu-trigger-${slug}`}
        disabled={busy}
      >
        <Ellipsis size={14} aria-hidden="true" />
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Positioner sideOffset={6} align="end" className="worktree-menu-positioner">
          <Menu.Popup
            className="worktree-menu"
            data-testid={`worktree-menu-${slug}`}
            aria-label="More source control actions"
          >
            <Menu.Item className="worktree-menu__item" data-testid={`worktree-menu-files-${slug}`} onClick={actions.onOpenFiles}>
              <FileText size={14} aria-hidden="true" />
              Files
            </Menu.Item>
            <Menu.Item className="worktree-menu__item" data-testid={`worktree-menu-diff-${slug}`} onClick={actions.onOpenDiff}>
              <GitCompareArrows size={14} aria-hidden="true" />
              Diff
            </Menu.Item>
            <Menu.Item className="worktree-menu__item" data-testid={`worktree-menu-pr-${slug}`} onClick={actions.onOpenPullRequest}>
              <GitPullRequest size={14} aria-hidden="true" />
              Pull request
            </Menu.Item>
            <Menu.Item className="worktree-menu__item" data-testid={`worktree-menu-editor-${slug}`} onClick={actions.onOpenEditor}>
              <SquarePen size={14} aria-hidden="true" />
              Open editor
            </Menu.Item>
            <Menu.Separator className="worktree-menu__separator" />
            <Menu.Item className="worktree-menu__item" data-testid={`worktree-menu-refresh-${slug}`} onClick={actions.onRefresh}>
              <RefreshCw size={14} aria-hidden="true" />
              Refresh
            </Menu.Item>
            <Menu.Separator className="worktree-menu__separator" />
            <Menu.Item
              className="worktree-menu__item worktree-menu__item--danger"
              data-testid={`cleanup-worktree-${slug}`}
              onClick={actions.onCleanup}
            >
              <Trash2 size={14} aria-hidden="true" />
              Cleanup worktree
            </Menu.Item>
          </Menu.Popup>
        </Menu.Positioner>
      </Menu.Portal>
    </Menu.Root>
  );
}

export function WorktreeCard({
  broker,
  project,
  worktree,
  actions,
  busy = false,
}: {
  broker: BrokerClient;
  project: Project;
  worktree: Worktree;
  actions: WorktreeCardActions;
  busy?: boolean;
}) {
  const statusKnown = worktree.available !== false && typeof worktree.dirty === "boolean";
  const defaultExpanded = statusKnown && worktree.dirty === true;
  const [expandedOverride, setExpandedOverride] = useState<boolean | null>(null);
  const expanded = expandedOverride ?? defaultExpanded;
  const unavailable = worktree.available === false;
  const detached = worktree.detached === true;
  const branchLabel = detached ? "Detached HEAD" : worktree.branch || "Detached HEAD";
  const showWorktreeName = Boolean(worktree.slug) && worktree.slug !== branchLabel && worktree.slug !== worktree.branch;
  const changeCount = typeof worktree.changed_files === "number" ? worktree.changed_files : 0;
  const dirty = worktree.dirty === true;
  const toggleLabel = [project.name, showWorktreeName ? worktree.slug : null, branchLabel]
    .filter(Boolean)
    .join(", ");

  return (
    <section
      className="worktree-card"
      data-testid={`worktree-card-${worktree.slug}`}
      data-worktree-id={worktree.id}
      data-expanded={expanded ? "true" : "false"}
      data-available={unavailable ? "false" : "true"}
      aria-label={`${project.name} worktree ${worktree.slug}`}
    >
      <div className="worktree-card__header">
        <span className="worktree-card__row">
          <button
            type="button"
            className="worktree-card__toggle"
            aria-expanded={expanded}
            aria-label={toggleLabel}
            title={toggleLabel}
            data-testid={`worktree-toggle-${worktree.slug}`}
            onClick={() => setExpandedOverride(!expanded)}
          >
            <FolderGit2 className="worktree-card__icon" size={14} aria-hidden="true" />
            <span className="worktree-card__repo" title={project.name}>{project.name}</span>
            {showWorktreeName ? (
              <span className="worktree-card__name" title={worktree.slug}>{worktree.slug}</span>
            ) : null}
            <ChevronRight
              size={12}
              aria-hidden="true"
              className={expanded ? "worktree-card__chevron worktree-card__chevron--open" : "worktree-card__chevron"}
            />
          </button>
          <button
            type="button"
            className="worktree-card__open"
            aria-label="Open this worktree"
            title="Open this worktree"
            data-testid={`worktree-open-${worktree.slug}`}
            onClick={actions.onOpen}
          >
            <ArrowUpRight size={13} aria-hidden="true" />
          </button>
          <span className="worktree-card__spacer" aria-hidden="true" />
          {expanded ? <AheadBehind ahead={worktree.ahead} behind={worktree.behind} /> : null}
          <WorktreeMenu slug={worktree.slug} actions={actions} busy={busy} />
        </span>
        <span className="worktree-card__summary">
          <span className="worktree-card__branch-pill" title={branchLabel} data-testid="worktree-branch">
            <GitBranch size={12} aria-hidden="true" />
            <span className="worktree-card__branch-text">{branchLabel}</span>
          </span>
          {!expanded ? <AheadBehind ahead={worktree.ahead} behind={worktree.behind} /> : null}
          {!expanded && changeCount > 0 ? (
            <span className="worktree-card__changes" data-testid="worktree-change-count">
              {changeCount} {changeCount === 1 ? "change" : "changes"}
            </span>
          ) : null}
          {unavailable ? (
            <span className="worktree-card__unavailable" data-testid="worktree-unavailable">Unavailable</span>
          ) : null}
          <span className="worktree-card__state">
            {worktree.pushed ? <Badge tone="success">Pushed</Badge> : <Badge tone="warning">Not pushed</Badge>}
            {worktree.pr_url ? <ExternalLink broker={broker} href={worktree.pr_url}>Pull request</ExternalLink> : null}
          </span>
        </span>
      </div>
      {expanded ? (
        <div className="worktree-card__body">
          {unavailable ? (
            <div className="worktree-card__error" role="status" data-testid="worktree-unavailable-detail">
              <span>This worktree folder is unavailable ({worktree.status_error || "path missing"}).</span>
              <Button size="sm" variant="secondary" data-testid={`worktree-retry-${worktree.slug}`} onClick={actions.onRefresh}>
                Retry
              </Button>
            </div>
          ) : (
            <>
              <p className="worktree-card__path machine-text" title={worktree.path}>{worktree.path}</p>
              {worktree.status_error ? (
                <p className="worktree-card__status error-text" role="status">{worktree.status_error}</p>
              ) : null}
              <div className="worktree-card__body-meta">
                {dirty ? (
                  <Badge tone="warning">{`${changeCount} ${changeCount === 1 ? "change" : "changes"}`}</Badge>
                ) : (
                  <span className="status-text status-success">Clean</span>
                )}
                {detached ? <span className="worktree-card__detached" data-testid="worktree-detached">Detached HEAD</span> : null}
                <span className="worktree-card__upstream">
                  {worktree.has_upstream ? "Tracking upstream" : "No upstream"}
                </span>
                {worktree.head ? (
                  <span className="machine-text" title={worktree.head}>{worktree.head.slice(0, 10)}</span>
                ) : null}
              </div>
              <div className="button-row">
                <Button size="sm" variant="secondary" data-testid={`worktree-files-${worktree.slug}`} onClick={actions.onOpenFiles}>
                  <FileText size={13} aria-hidden="true" /> Files
                </Button>
                <Button size="sm" variant="secondary" data-testid={`worktree-diff-${worktree.slug}`} onClick={actions.onOpenDiff}>
                  <GitCompareArrows size={13} aria-hidden="true" /> Diff
                </Button>
                <Button size="sm" variant="secondary" data-testid={`worktree-editor-${worktree.slug}`} onClick={actions.onOpenEditor}>
                  <SquarePen size={13} aria-hidden="true" /> Open editor
                </Button>
                <Button
                  size="sm"
                  variant="danger"
                  loading={busy}
                  data-testid={`worktree-cleanup-${worktree.slug}`}
                  onClick={actions.onCleanup}
                >
                  <Trash2 size={13} aria-hidden="true" /> Cleanup
                </Button>
              </div>
            </>
          )}
        </div>
      ) : null}
    </section>
  );
}
