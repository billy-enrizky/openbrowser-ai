import { useEffect, useState } from "react";
import { Button, Card, CardHeader, ShowMore, Skeleton } from "../components/ui";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import { eventLabel } from "../lib/workspace-types";
import { useWorkspaceStore } from "../state/store";

const STEP = 50;

/** What OpenBrowser did, newest first. */
export function ActivityLog({ broker }: { broker: BrokerClient }) {
  const local = useWorkspaceStore((state) => state.log);
  const [events, setEvents] = useState<{ seq: number; event: string }[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [limit, setLimit] = useState(STEP);
  const load = async () => {
    setLoading(true);
    try {
      const result = await broker.request("audit.list", { limit: 200 });
      setEvents(Array.isArray(result?.events) ? result.events : []);
      setError(null);
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not load the log."));
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    if (broker.status !== "connected") return;
    void load();
    return broker.onEvent((event) => {
      if (event.event.startsWith("browser.tab.")) void load();
    });
  }, [broker.status]);
  const rows = [
    ...local.map((text, index) => ({ key: `local-${index}`, text })),
    ...(events ?? []).map((event) => ({ key: `event-${event.seq}`, text: eventLabel(event.event) })),
  ].reverse();
  return (
    <Card>
      <CardHeader title="Log" action={<Button size="sm" variant="secondary" loading={loading} onClick={() => void load()} data-testid="logs-refresh">Refresh</Button>} />
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="logs-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="logs-retry" loading={loading} onClick={() => void load()}>Try again</Button>
        </div>
      ) : null}
      {loading && rows.length === 0 ? <Skeleton rows={6} label="Loading the log" /> : null}
      {!loading && !error && rows.length === 0 ? <p className="muted" role="status" data-testid="logs-empty">Nothing yet</p> : null}
      <div className="log" data-testid="logs-list">{rows.slice(0, limit).map((row) => <p key={row.key}>{row.text}</p>)}</div>
      {limit < rows.length ? <ShowMore onClick={() => setLimit((value) => value + STEP)} /> : null}
    </Card>
  );
}
