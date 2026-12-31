import { useEffect, useRef, useState } from "react";
import { Button, Card, CardHeader } from "../components/ui";
import { userErrorMessage, type BrokerClient } from "../lib/protocol";
import { approvalPending, type ApprovalRequest } from "../lib/workspace-types";

/** Commands of agents and automations that wait for the person. Shows nothing when none waits. */
export function PendingApprovals({ broker, focusRequestId, skipRequestId }: {
  broker: BrokerClient;
  focusRequestId?: string | null;
  /** The command the person typed in the terminal has its own buttons there. */
  skipRequestId?: string | null;
}) {
  const [requests, setRequests] = useState<ApprovalRequest[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const cards = useRef(new Map<string, HTMLDivElement>());

  const load = async () => {
    try {
      const result = await broker.request("approval.list");
      setRequests(((result?.approvals ?? []) as ApprovalRequest[]).filter(approvalPending));
      setError(null);
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not load the commands that wait for you."));
    }
  };
  useEffect(() => {
    if (broker.status !== "connected") return;
    void load();
    return broker.onEvent((event) => {
      if (event.event.startsWith("approval.") || event.event === "automation.fired") void load();
    });
  }, [broker.status]);
  useEffect(() => {
    const card = focusRequestId ? cards.current.get(focusRequestId) : undefined;
    card?.scrollIntoView({ block: "nearest" });
    card?.focus({ preventScroll: true });
  }, [focusRequestId, requests]);

  const decide = async (request: ApprovalRequest, decision: "approved" | "declined") => {
    const which = { request_id: request.request_id, command_hash: request.command_hash };
    setBusy(`${request.request_id}:${decision}`);
    try {
      await broker.request("approval.decide", { ...which, decision });
      if (decision === "approved") await broker.request("terminal.start", which);
      await load();
    } catch (caught) {
      setError(userErrorMessage(caught, "That did not work."));
    } finally {
      setBusy(null);
    }
  };

  return (
    <>
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="approval-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="approval-error-retry" onClick={() => void load()}>Try again</Button>
        </div>
      ) : null}
      {requests.filter((request) => request.request_id !== skipRequestId).map((request) => (
        <div
          key={request.request_id}
          ref={(node) => {
            if (node) cards.current.set(request.request_id, node);
            else cards.current.delete(request.request_id);
          }}
          tabIndex={-1}
          data-approval-request={request.request_id}
          data-testid={`approval-pending-${request.request_id}`}
        >
          <Card>
            <CardHeader title="A command waits for you" />
            <pre className="approval-command">{request.argv.join(" ")}</pre>
            <p className="muted">It runs in {request.cwd}</p>
            <div className="button-row">
              <Button size="sm" variant="primary" disabled={busy !== null} loading={busy === `${request.request_id}:approved`} onClick={() => void decide(request, "approved")} data-testid={`approval-approve-${request.request_id}`}>Run it</Button>
              <Button size="sm" variant="secondary" disabled={busy !== null} loading={busy === `${request.request_id}:declined`} onClick={() => void decide(request, "declined")} data-testid={`approval-decline-${request.request_id}`}>Do not run it</Button>
            </div>
          </Card>
        </div>
      ))}
    </>
  );
}
