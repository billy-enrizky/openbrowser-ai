import { useMemo, useState, type ReactNode } from "react";
import { CircleAlert, FileText, Focus, Globe, ListTree, Navigation, Pencil, Plus, ScrollText, X } from "lucide-react";
import { Badge, Button } from "../components/ui";
import type { BrowserTab } from "../lib/chrome";
import {
  normalizeTabActivity,
  tabActivityActionLabel,
  tabActivityActorLabel,
  tabActivityTimeLabel,
  type TabActivityAction,
  type TabActivityItem,
} from "../lib/tab-activity";

const ACTIVITY_PREVIEW = 6;
const ACTIVITY_EXPANDED = 24;

function actionIcon(action: TabActivityAction): ReactNode {
  switch (action) {
    case "focus": return <Focus size={13} aria-hidden="true" />;
    case "read": return <FileText size={13} aria-hidden="true" />;
    case "screenshot": return <ScrollText size={13} aria-hidden="true" />;
    case "create": return <Plus size={13} aria-hidden="true" />;
    case "close": return <X size={13} aria-hidden="true" />;
    case "rename": return <Pencil size={13} aria-hidden="true" />;
    case "navigate": return <Navigation size={13} aria-hidden="true" />;
    case "group": return <ListTree size={13} aria-hidden="true" />;
    case "list": return <Globe size={13} aria-hidden="true" />;
    default: return <CircleAlert size={13} aria-hidden="true" />;
  }
}

function ActivityRow({ item }: { item: TabActivityItem }) {
  const time = tabActivityTimeLabel(item.at_ms);
  const actor = tabActivityActorLabel(item.actor);
  const scopeLabel = item.scope === "current_run" ? "This run" : item.run_id ? "Earlier run" : null;
  return (
    <li
      className="thread-tab-activity-item"
      data-testid="thread-tab-activity-item"
      data-actor={item.actor}
      data-action={item.action}
      data-outcome={item.outcome}
      data-in-scope={item.in_scope === null ? "unknown" : item.in_scope ? "true" : "false"}
      data-run-bound={item.run_id ? "true" : "false"}
    >
      <span className={`thread-tab-actor thread-tab-actor-${item.actor}`}>{actor}</span>
      <span className={`thread-tab-action-icon thread-tab-action-${item.outcome}`} aria-hidden="true">
        {actionIcon(item.action)}
      </span>
      <span className="thread-tab-activity-copy">
        <strong>{tabActivityActionLabel(item)}</strong>
        <span className="thread-tab-activity-target">
          {item.label}
          {item.window_id !== null ? <span className="thread-tab-window">Window {item.window_id}</span> : null}
        </span>
        <span className="thread-tab-activity-meta">
          {item.in_scope === true ? <Badge tone="success">In scope</Badge> : null}
          {item.in_scope === false ? <Badge tone="warning">Out of scope</Badge> : null}
          {item.outcome === "rejected" ? <Badge tone="danger">Blocked</Badge> : null}
          {item.outcome === "failed" ? <Badge tone="danger">Failed</Badge> : null}
          {scopeLabel ? <span className="thread-tab-scope-tag">{scopeLabel}</span> : null}
          {item.origin ? <span className="thread-tab-origin">{item.origin}</span> : null}
          {item.error_code ? <code className="thread-tab-error-code">{item.error_code}</code> : null}
          {time ? <time dateTime={item.at_ms === null ? undefined : new Date(item.at_ms).toISOString()}>{time}</time> : null}
        </span>
      </span>
    </li>
  );
}

export function TabActivityPanel({
  tabs,
  actions,
  threadId,
  activeRunId,
  runActive = false,
  onOpenBrowser,
}: {
  tabs: BrowserTab[];
  actions: Array<Record<string, unknown>>;
  threadId: string | null;
  activeRunId: string | null;
  runActive?: boolean;
  onOpenBrowser?: () => void;
}) {
  const [showAllActivity, setShowAllActivity] = useState(false);

  const summary = useMemo(
    () => normalizeTabActivity(actions, { threadId, activeRunId, tabs }),
    [actions, threadId, activeRunId, tabs],
  );

  if (summary.items.length === 0) return null;

  const recentCapacity = showAllActivity ? ACTIVITY_EXPANDED : ACTIVITY_PREVIEW;
  const recent = summary.recent.slice(0, recentCapacity);
  const currentRun = summary.currentRun.slice(0, ACTIVITY_EXPANDED);
  const { counts } = summary;

  return (
    <section className="thread-tab-activity" data-testid="thread-tab-activity" aria-label="Browser activity">
      <header className="thread-tab-activity-head">
        <div className="thread-tab-activity-title">
          <span className="thread-tab-activity-mark" aria-hidden="true"><Globe size={14} /></span>
          <div>
            <strong>Browser activity</strong>
            <span data-testid="thread-tab-summary">
              {summary.items.length} {summary.items.length === 1 ? "activity" : "activities"}
            </span>
          </div>
        </div>
        {onOpenBrowser ? (
          <Button size="sm" variant="ghost" data-testid="thread-open-browser" onClick={onOpenBrowser}>
            Open Browser
          </Button>
        ) : null}
      </header>

      {counts.total > 0 ? (
        <div className="thread-tab-digest" data-testid="thread-tab-digest" role="group" aria-label="Browser activity totals">
          {counts.tabs > 0 ? (
            <span className="thread-tab-digest-total" data-testid="thread-tab-stat-tabs">
              across {counts.tabs} {counts.tabs === 1 ? "tab" : "tabs"}
            </span>
          ) : null}
          {counts.agent > 0 ? <span className="thread-tab-stat thread-tab-stat-agent" data-testid="thread-tab-stat-agent">Agent {counts.agent}</span> : null}
          {counts.user > 0 ? <span className="thread-tab-stat thread-tab-stat-user" data-testid="thread-tab-stat-user">You {counts.user}</span> : null}
          {counts.created > 0 ? <span className="thread-tab-stat thread-tab-stat-opened" data-testid="thread-tab-stat-opened">{counts.created} opened</span> : null}
          {counts.closed > 0 ? <span className="thread-tab-stat thread-tab-stat-closed" data-testid="thread-tab-stat-closed">{counts.closed} closed</span> : null}
          {counts.blocked > 0 ? <span className="thread-tab-stat thread-tab-stat-danger" data-testid="thread-tab-stat-blocked">{counts.blocked} blocked</span> : null}
          {counts.failed > 0 ? <span className="thread-tab-stat thread-tab-stat-danger" data-testid="thread-tab-stat-failed">{counts.failed} failed</span> : null}
        </div>
      ) : null}

      {currentRun.length > 0 ? (
        <div className="thread-tab-activity-group" data-testid="thread-tab-activity-current">
          <div className="thread-tab-activity-group-head">
            <strong>{runActive ? "This run" : "Last run"}</strong>
            <span>{currentRun.length}</span>
          </div>
          <ul className="thread-tab-activity-list">
            {currentRun.map((item) => <ActivityRow key={item.key} item={item} />)}
          </ul>
        </div>
      ) : null}

      {recent.length > 0 ? (
        <div className="thread-tab-activity-group" data-testid="thread-tab-activity-recent">
          <div className="thread-tab-activity-group-head">
            <strong>{currentRun.length > 0 ? "Other activity" : "Recent browser activity"}</strong>
            <span>{summary.recent.length}</span>
          </div>
          <ul className="thread-tab-activity-list">
            {recent.map((item) => <ActivityRow key={item.key} item={item} />)}
          </ul>
          {summary.recent.length > ACTIVITY_PREVIEW ? (
            <button
              type="button"
              className="thread-tab-more"
              data-testid="thread-tab-activity-show-all"
              onClick={() => setShowAllActivity((value) => !value)}
            >
              {showAllActivity ? "Show fewer activities" : `Show all ${summary.recent.length} activities`}
            </button>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
