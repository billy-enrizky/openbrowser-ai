import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ChevronDown, ChevronRight } from "lucide-react";
import { Button, EmptyState, Input, LoadingState, Select, ShowMore, Skeleton } from "../components/ui";
import { relativeTime } from "../lib/ago";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import type { ImportedHarness, ImportedSession, ImportStatus } from "../lib/workspace-types";
import { SessionMessages } from "./SessionMessages";

const PAGE = 50;
const TYPING_PAUSE_MS = 250;

interface Opened {
  key: string;
  messages?: { role: string; content: string }[];
  hasEarlier?: boolean;
  error?: string;
}

const keyOf = (session: ImportedSession) => `${session.source}:${session.session_id}`;

export function HistoryView({ broker, onOpenThread, initialQuery = "" }: { broker: BrokerClient; onOpenThread: (threadId: string) => void; initialQuery?: string }) {
  const connected = broker.status === "connected";
  const [agents, setAgents] = useState<ImportedHarness[]>([]);
  const [status, setStatus] = useState<ImportStatus | null>(null);
  const [sessions, setSessions] = useState<ImportedSession[] | null>(null);
  const [nextOffset, setNextOffset] = useState<number | null>(null);
  const [typed, setTyped] = useState(initialQuery);
  const [query, setQuery] = useState(initialQuery);
  const [source, setSource] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [opened, setOpened] = useState<Opened | null>(null);
  const [removing, setRemoving] = useState<string | null>(null);
  const newest = useRef(0);

  useEffect(() => {
    const timer = window.setTimeout(() => setQuery(typed.trim()), TYPING_PAUSE_MS);
    return () => window.clearTimeout(timer);
  }, [typed]);

  const loadPage = useCallback(async (offset: number) => {
    const turn = ++newest.current;
    try {
      const page = await broker.request("imports.sessions", { query, ...(source ? { source } : {}), limit: PAGE, offset });
      if (turn !== newest.current) return;
      const found = (page?.sessions ?? []) as ImportedSession[];
      setSessions((current) => {
        const before = offset ? current ?? [] : [];
        const seen = new Set(before.map(keyOf));
        return [...before, ...found.filter((session) => !seen.has(keyOf(session)))];
      });
      setNextOffset(page?.has_more ? Number(page.next_offset ?? offset + found.length) : null);
      setError(null);
    } catch (caught) {
      if (turn === newest.current) setError(userErrorMessage(caught, "Could not load your conversations."));
    }
  }, [broker, query, source]);

  const loadAgents = useCallback(async () => {
    try {
      const [found, current] = await Promise.all([broker.request("imports.discover"), broker.request("imports.status")]);
      setAgents(((found?.harnesses ?? []) as ImportedHarness[]).filter((agent) => agent.installed));
      setStatus(current);
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not find your agents."));
    }
  }, [broker]);

  useEffect(() => {
    if (connected) void loadAgents();
  }, [connected, loadAgents]);
  useEffect(() => {
    if (!connected) return;
    // A new search has its own first page. Until it arrives, the old "Show more" must not ask for the old offset again.
    setNextOffset(null);
    void loadPage(0);
  }, [connected, loadPage]);

  /** One action at a time, with its spinner and its error on the page. */
  const act = async (name: string, work: () => Promise<void>) => {
    if (busy) return;
    setBusy(name);
    try {
      await work();
      setError(null);
    } catch (caught) {
      setError(userErrorMessage(caught, "That did not work."));
    } finally {
      setBusy(null);
    }
  };

  const toggle = async (session: ImportedSession) => {
    const key = keyOf(session);
    setRemoving(null);
    if (opened?.key === key) {
      setOpened(null);
      return;
    }
    setOpened({ key });
    const put = (more: Omit<Opened, "key">) => setOpened((current) => (current?.key === key ? { key, ...more } : current));
    try {
      const detail = await broker.request("agent_sessions.open", { source: session.source, session_id: session.session_id });
      put({ messages: detail?.messages ?? [], hasEarlier: Boolean(detail?.has_earlier) });
    } catch (caught) {
      put({ error: userErrorMessage(caught, "Could not open this conversation.") });
    }
  };

  const goOn = (session: ImportedSession) => act("continue", async () => {
    const thread = await broker.request("history.continue", { source: session.source, session_id: session.session_id });
    onOpenThread(String(thread.thread_id));
  });

  const remove = (session: ImportedSession) => act("remove", async () => {
    await broker.request("agent_sessions.delete", { kind: "session", source: session.source, session_id: session.session_id, approved: true });
    setSessions((current) => (current ?? []).filter((item) => keyOf(item) !== keyOf(session)));
    setOpened(null);
    setRemoving(null);
  });

  const look = () => act("look", async () => {
    const result = await broker.request("imports.run", { reimport: true });
    if (result?.error) throw new Error(String(result.error));
    const count = Number(result?.newly_imported ?? 0);
    toast.success(count ? `Found ${count} new ${count === 1 ? "conversation" : "conversations"}` : "Nothing new");
    await loadPage(0);
  });

  const setAuto = (enabled: boolean) => act("auto", async () => {
    await broker.request("imports.auto.set", { enabled });
    setStatus((current) => (current ? { ...current, auto_import: enabled } : current));
  });

  const setAgent = (agent: ImportedHarness, enabled: boolean) => act(`agent-${agent.id}`, async () => {
    await broker.request("imports.harness.set", { harness_id: agent.id, enabled });
    await Promise.all([loadAgents(), loadPage(0)]);
  });

  const nameOf = (id: string) => agents.find((agent) => agent.id === id)?.name ?? id;

  if (!connected) {
    return (
      <div className="view-stack">
        <header className="view-header"><h1>History</h1></header>
        <EmptyState title="OpenBrowser is not connected" />
      </div>
    );
  }
  return (
    <div className="view-stack history" data-testid="history-view">
      <header className="view-header">
        <h1>History</h1>
        <Button variant="secondary" loading={busy === "look"} onClick={() => void look()}>Look for new conversations</Button>
      </header>
      <div className="history-find">
        <Input type="search" aria-label="Search your conversations" placeholder="Search your conversations" data-testid="history-search" value={typed} onChange={(event) => setTyped(event.target.value)} />
        <Select aria-label="Agent" data-testid="history-agent" value={source} onChange={(event) => setSource(event.target.value)}>
          <option value="">All agents</option>
          {agents.map((agent) => <option key={agent.id} value={agent.id}>{agent.name}</option>)}
        </Select>
      </div>
      {error ? (
        <div className="resource-state resource-state-error" role="alert">
          <span>{error}</span>
          <Button variant="secondary" size="sm" onClick={() => { setError(null); void loadAgents(); void loadPage(0); }}>Try again</Button>
        </div>
      ) : null}
      {sessions === null && !error ? <Skeleton rows={6} label="Loading your conversations" /> : null}
      {sessions?.length === 0 ? <EmptyState title={query || source ? "Nothing found" : "No earlier conversations"} /> : null}
      {sessions?.length ? (
        <ul className="history-list">
          {sessions.map((session) => {
            const key = keyOf(session);
            const isOpen = opened?.key === key;
            return (
              <li key={key} data-testid={`history-item-${session.session_id}`}>
                <button type="button" className="history-row" aria-expanded={isOpen} onClick={() => void toggle(session)}>
                  {isOpen ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
                  <span className="history-title">{session.title}</span>
                  <span className="history-meta">{nameOf(session.source)}</span>
                  <span className="history-meta">{session.project}</span>
                  <time className="history-meta">{session.updated_at_ms ? relativeTime(session.updated_at_ms) : ""}</time>
                </button>
                {isOpen ? (
                  <div className="history-detail">
                    {opened.error ? <p className="error-text" role="alert">{opened.error}</p> : null}
                    {!opened.error && !opened.messages ? <LoadingState>Loading messages</LoadingState> : null}
                    {opened.messages ? (
                      <>
                        <div className="history-messages"><SessionMessages messages={opened.messages} hasEarlier={Boolean(opened.hasEarlier)} /></div>
                        <div className="button-row">
                          {session.can_continue ? <Button size="sm" variant="primary" loading={busy === "continue"} onClick={() => void goOn(session)}>Continue</Button> : null}
                          {removing === key ? (
                            <>
                              <span className="muted">{nameOf(session.source)} keeps its own copy.</span>
                              <Button size="sm" variant="danger" loading={busy === "remove"} onClick={() => void remove(session)}>Remove from History</Button>
                              <Button size="sm" variant="ghost" onClick={() => setRemoving(null)}>Cancel</Button>
                            </>
                          ) : <Button size="sm" variant="ghost" onClick={() => setRemoving(key)}>Remove</Button>}
                        </div>
                      </>
                    ) : null}
                  </div>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : null}
      {nextOffset !== null ? <ShowMore loading={busy === "more"} onClick={() => void act("more", () => loadPage(nextOffset))} /> : null}
      {agents.length ? (
        <fieldset className="history-sources">
          <legend>What this page shows</legend>
          <label className="toggle-row">
            <input type="checkbox" checked={status?.auto_import ?? false} disabled={busy === "auto"} onChange={(event) => void setAuto(event.target.checked)} />
            Add new conversations by itself
          </label>
          {agents.map((agent) => (
            <label key={agent.id} className="toggle-row">
              <input type="checkbox" checked={agent.enabled} disabled={busy === `agent-${agent.id}`} onChange={(event) => void setAgent(agent, event.target.checked)} />
              {agent.name}
            </label>
          ))}
          {status?.last_error ? <p className="error-text">{status.last_error}</p> : null}
        </fieldset>
      ) : null}
    </div>
  );
}
