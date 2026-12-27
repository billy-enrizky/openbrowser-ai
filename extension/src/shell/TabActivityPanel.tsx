import { useEffect, useMemo, useState, type ReactNode } from "react";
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

const LIVE_TAB_PREVIEW = 8;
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

function tabActionBreakdown(agent: number, user: number): string {
  const parts: string[] = [];
  if (agent > 0) parts.push(`${agent} agent ${agent === 1 ? "action" : "actions"}`);
  if (user > 0) parts.push(`${user} user ${user === 1 ? "action" : "actions"}`);
  return parts.join(", ");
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
  const [showAllTabs, setShowAllTabs] = useState(false);
  const [showAllActivity, setShowAllActivity] = useState(false);
  const [baseline, setBaseline] = useState<{ threadId: string | null; ids: Set<number> } | null>(null);
  const baselineTabs = baseline?.threadId === threadId ? baseline.ids : null;

  useEffect(() => {
    if (baselineTabs !== null || tabs.length === 0) return;
    setBaseline({ threadId, ids: new Set(tabs.map((tab) => tab.tab_id)) });
  }, [baselineTabs, threadId, tabs]);

  const summary = useMemo(
    () => normalizeTabActivity(actions, { threadId, activeRunId, tabs }),
    [actions, threadId, activeRunId, tabs],
  );

  const orderedTabs = useMemo(
    () => [...tabs].sort((left, right) => {
      if (left.active !== right.active) return left.active ? -1 : 1;
      if (left.in_scope !== right.in_scope) return left.in_scope ? -1 : 1;
      if (left.window_id !== right.window_id) return left.window_id - right.window_id;
      if (left.index !== right.index) return left.index - right.index;
      return left.tab_id - right.tab_id;
    }),
    [tabs],
  );

  if (tabs.length === 0 && summary.items.length === 0) return null;

  const visibleTabs = showAllTabs ? orderedTabs : orderedTabs.slice(0, LIVE_TAB_PREVIEW);
  const recentCapacity = showAllActivity ? ACTIVITY_EXPANDED : ACTIVITY_PREVIEW;
  const recent = summary.recent.slice(0, recentCapacity);
  const currentRun = summary.currentRun.slice(0, ACTIVITY_EXPANDED);
  const inScope = tabs.filter((tab) => tab.in_scope).length;
  const { counts } = summary;

  return (
    <section className="thread-tab-activity" data-testid="thread-tab-activity" aria-label="Browser tabs and tab activity">
      <header className="thread-tab-activity-head">
        <div className="thread-tab-activity-title">
          <span className="thread-tab-activity-mark" aria-hidden="true"><Globe size={14} /></span>
          <div>
            <strong>Browser tabs</strong>
            <span data-testid="thread-tab-summary">
              {tabs.length} live / {inScope} in scope
              {summary.items.length > 0 ? ` / ${summary.items.length} ${summary.items.length === 1 ? "activity" : "activities"}` : ""}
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

      {orderedTabs.length > 0 ? (
        <>
          <ul className="thread-live-tabs" data-testid="thread-live-tabs" aria-label="Live browser tabs">
            {visibleTabs.map((tab) => {
              const latest = summary.latestByTab.get(tab.tab_id);
              const stats = summary.tabStats.get(tab.tab_id);
              const createdBy = summary.createdByTab.get(tab.tab_id);
              const isNew = baselineTabs !== null && !baselineTabs.has(tab.tab_id);
              const label = tab.alias || tab.title || `Tab ${tab.tab_id}`;
              const latestLabel = latest ? tabActivityActionLabel(latest) : null;
              return (
                <li
                  key={tab.tab_id}
                  className="thread-live-tab"
                  data-testid={`thread-live-tab-${tab.tab_id}`}
                  data-in-scope={tab.in_scope ? "true" : "false"}
                  data-active={tab.active ? "true" : "false"}
                  data-new={isNew ? "true" : "false"}
                  data-created-by={createdBy ?? "none"}
                  data-actions={stats?.total ?? 0}
                >
                  <span className={`thread-live-tab-dot ${tab.active ? "thread-live-tab-dot-active" : ""}`} aria-hidden="true" />
                  <span className="thread-live-tab-copy">
                    <strong title={label}>{label}</strong>
                    {tab.alias && tab.title ? <span title={tab.title}>{tab.title}</span> : null}
                  </span>
                  <span className="thread-live-tab-meta">
                    <span className="thread-tab-window">Window {tab.window_id}</span>
                    {tab.active ? <Badge tone="success">Active</Badge> : null}
                    <span className={`thread-tab-chip ${tab.in_scope ? "thread-tab-chip-scope" : ""}`}>
                      {tab.in_scope ? "In scope" : "Out of scope"}
                    </span>
                    {isNew && !createdBy ? <span className="thread-tab-chip thread-tab-chip-new">New</span> : null}
                    {createdBy ? (
                      <span
                        className={`thread-tab-chip thread-tab-chip-created thread-tab-chip-${createdBy}`}
                        data-testid={`thread-live-tab-created-${tab.tab_id}`}
                      >
                        {createdBy === "agent" ? "Agent opened" : "You opened"}
                      </span>
                    ) : null}
                    {stats && stats.total > 1 ? (
                      <span
                        className="thread-tab-chip thread-tab-chip-count"
                        data-testid={`thread-live-tab-actions-${tab.tab_id}`}
                        title={tabActionBreakdown(stats.agent, stats.user)}
                      >
                        {stats.total} actions
                      </span>
                    ) : null}
                    {latest && latestLabel ? (
                      <span className={`thread-tab-chip thread-tab-chip-${latest.actor}`} data-testid={`thread-live-tab-last-${tab.tab_id}`}>
                        {latest.actor === "agent" ? "Agent" : "You"}: {latestLabel}
                      </span>
                    ) : null}
                  </span>
                </li>
              );
            })}
          </ul>
          {orderedTabs.length > LIVE_TAB_PREVIEW ? (
            <button
              type="button"
              className="thread-tab-more"
              data-testid="thread-live-tabs-show-all"
              onClick={() => setShowAllTabs((value) => !value)}
            >
              {showAllTabs ? "Show fewer tabs" : `Show all ${orderedTabs.length} tabs`}
            </button>
          ) : null}
        </>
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
