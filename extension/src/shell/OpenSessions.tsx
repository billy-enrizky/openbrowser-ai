import { useCallback, useEffect, useState } from "react";
import { Button, EmptyState, Skeleton } from "../components/ui";
import { relativeTime } from "../lib/ago";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import type { HostSession } from "../lib/workspace-types";

/** Browsers that may talk to the local program. */
export function OpenSessions({ broker }: { broker: BrokerClient }) {
  const [sessions, setSessions] = useState<HostSession[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const connected = broker.status === "connected";
  const load = useCallback(async () => {
    try {
      const result = await broker.request("sessions.list");
      setSessions(Array.isArray(result?.sessions) ? result.sessions : []);
      setError(null);
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not load the browsers."));
    }
  }, [broker]);
  useEffect(() => {
    if (connected) void load();
  }, [connected, load]);
  const signOut = async (session: HostSession) => {
    setBusy(session.client_id);
    try {
      await broker.request("sessions.revoke", { client_id: session.client_id });
      await load();
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not sign this browser out."));
    } finally {
      setBusy(null);
    }
  };
  if (!connected) return <EmptyState title="OpenBrowser is not connected" />;
  return (
    <div className="settings-pane-stack" data-testid="settings-devices-pane">
      <p className="settings-note">Browsers that can use OpenBrowser on this computer.</p>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="sessions-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="sessions-retry" onClick={() => void load()}>Try again</Button>
        </div>
      ) : null}
      {sessions === null && !error ? <Skeleton rows={2} label="Loading the browsers" /> : null}
      <ul className="session-list">
        {sessions?.map((session) => (
          <li key={session.client_id} data-testid={`session-${session.client_id}`}>
            <span>
              {session.client_id === broker.ownClientId ? "This browser" : "Another browser"}
              <span className="muted">{session.connected ? "Connected" : `Last used ${relativeTime(session.last_seen_at_ms)}`}</span>
            </span>
            <Button size="sm" variant="secondary" loading={busy === session.client_id} onClick={() => void signOut(session)}>Sign out</Button>
          </li>
        ))}
      </ul>
    </div>
  );
}
