import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { AtSign, LoaderCircle } from "lucide-react";
import type { BrowserTab } from "../lib/chrome";
import { filterTabMentions, tabMentionLabel, tabMentionOrigin } from "../lib/tab-mentions";

export function TabMentionPicker({
  id,
  tabs,
  query,
  onQueryChange,
  loading = false,
  showSearch = false,
  activeIndex,
  onActiveIndexChange,
  onSelect,
  onClose,
  searchPlaceholder = "Search tabs by name, site, or window",
}: {
  id: string;
  tabs: BrowserTab[];
  query: string;
  onQueryChange?: (query: string) => void;
  loading?: boolean;
  showSearch?: boolean;
  activeIndex?: number;
  onActiveIndexChange?: (index: number) => void;
  onSelect: (tab: BrowserTab) => void;
  onClose: () => void;
  searchPlaceholder?: string;
}) {
  const listId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [internalActive, setInternalActive] = useState(0);
  const filtered = filterTabMentions(tabs, query);
  const active = Math.min(Math.max(activeIndex ?? internalActive, 0), Math.max(filtered.length - 1, 0));
  const setActive = onActiveIndexChange ?? setInternalActive;

  useEffect(() => {
    if (activeIndex === undefined) setInternalActive(0);
  }, [query, tabs.length, activeIndex]);

  useEffect(() => {
    if (showSearch) inputRef.current?.focus();
  }, [showSearch]);

  const onSearchKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      onClose();
      return;
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (filtered.length) setActive((active + 1) % filtered.length);
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      if (filtered.length) setActive((active - 1 + filtered.length) % filtered.length);
      return;
    }
    if ((event.key === "Enter" || event.key === "Tab") && filtered[active]) {
      event.preventDefault();
      onSelect(filtered[active]);
    }
  };

  return (
    <div id={id} className="tab-mention-panel" data-testid={id} role="dialog" aria-label="Mention a browser tab">
      {showSearch ? (
        <div className="tab-mention-search">
          <AtSign size={13} aria-hidden="true" />
          <input
            ref={inputRef}
            value={query}
            onChange={(event) => onQueryChange?.(event.target.value)}
            onKeyDown={onSearchKeyDown}
            placeholder={searchPlaceholder}
            aria-label="Search tabs to mention"
            aria-controls={listId}
            aria-activedescendant={filtered[active] ? `${id}-option-${filtered[active].tab_id}` : undefined}
            autoComplete="off"
          />
        </div>
      ) : null}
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
              <span className="tab-mention-badge">{tab.in_scope ? "In scope" : "Not scoped"}</span>
            </span>
          </button>
        ))}
      </div>
      <p className="tab-mention-hint">Up and Down to move, Enter to mention, Esc to close. Only the tab id, origin, and scope state are attached to the run.</p>
    </div>
  );
}
