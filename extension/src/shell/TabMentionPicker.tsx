import { useEffect, useId, useState } from "react";
import { LoaderCircle } from "lucide-react";
import type { BrowserTab } from "../lib/chrome";
import { filterTabMentions, tabMentionLabel, tabMentionOrigin } from "../lib/tab-mentions";

export function TabMentionPicker({
  id,
  tabs,
  query,
  loading = false,
  activeIndex,
  onActiveIndexChange,
  onSelect,
}: {
  id: string;
  tabs: BrowserTab[];
  query: string;
  loading?: boolean;
  activeIndex?: number;
  onActiveIndexChange?: (index: number) => void;
  onSelect: (tab: BrowserTab) => void;
}) {
  const listId = useId();
  const [internalActive, setInternalActive] = useState(0);
  const filtered = filterTabMentions(tabs, query);
  const active = Math.min(Math.max(activeIndex ?? internalActive, 0), Math.max(filtered.length - 1, 0));
  const setActive = onActiveIndexChange ?? setInternalActive;

  useEffect(() => {
    if (activeIndex === undefined) setInternalActive(0);
  }, [query, tabs.length, activeIndex]);

  return (
    <div id={id} className="tab-mention-panel" data-testid={id} role="dialog" aria-label="Mention a browser tab">
      {loading && filtered.length === 0 ? (
        <div className="tab-mention-empty" role="status"><LoaderCircle className="spin" size={14} /> Loading tabs</div>
      ) : null}
      {!loading && filtered.length === 0 ? (
        <div className="tab-mention-empty" data-testid="tab-mention-empty" role="status">No matching tabs</div>
      ) : null}
      <div id={listId} className="tab-mention-list" role="listbox" aria-label="Open browser tabs">
        {filtered.map((tab, index) => (
          <button
            key={tab.tab_id}
            id={`${id}-option-${tab.tab_id}`}
            type="button"
            role="option"
            aria-selected={index === active}
            className={`tab-mention-option ${index === active ? "active" : ""}`}
            data-testid={`tab-mention-option-${tab.tab_id}`}
            onMouseDown={(event) => event.preventDefault()}
            onMouseEnter={() => setActive(index)}
            onClick={() => onSelect(tab)}
          >
            <span className="tab-mention-copy">
              <strong>{tabMentionLabel(tab)}</strong>
              <span>{tabMentionOrigin(tab)} / Window {tab.window_id}</span>
            </span>
            <span className="tab-mention-meta">
              {tab.alias ? <span className="tab-mention-badge">Renamed</span> : null}
              <span className="tab-mention-badge">{tab.in_scope ? "Shared" : "Reads on send"}</span>
            </span>
          </button>
        ))}
      </div>
      <p className="tab-mention-hint">Up and Down to move, Enter to mention, Esc to close. Sending reads every mentioned tab: a bounded snapshot of title, origin, and visible text attaches to the message, and the debugger detaches after the read.</p>
    </div>
  );
}
