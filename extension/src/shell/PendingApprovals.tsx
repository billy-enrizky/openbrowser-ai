import { useEffect, useRef, useState } from "react";
import { Button, Card, CardHeader } from "../components/ui";
import { BrokerError, brokerErrorDetail, userErrorMessage, type BrokerClient } from "../lib/protocol";
import { approvalPending, type ApprovalRequest } from "../lib/workspace-types";

/** Why a command asks first, in the person's words. Null when the plain title says enough. */
export function whyItAsks(provenance: Record<string, unknown> | undefined): string | null {
  if (provenance?.kind === "automation") return "An automation wants to run this.";
  if (provenance?.kind === "page") return "The text came from a web page, so it always asks first.";
  return null;
}

/** A command belongs to the open chat when it names that thread, or names none. */
/** The reason a command did not start, in the broker's words. */
export function whyItDidNotStart(caught: unknown): string {
  if (caught instanceof BrokerError) return brokerErrorDetail(caught.message);
  return caught instanceof Error ? caught.message : "";
}

export function belongsToChat(request: ApprovalRequest, threadId: string | null): boolean {
  return !request.thread_id || request.thread_id === threadId;
}

/**
 * Commands that wait for the person, shown above the text box of their chat. Shows nothing when none waits.
 * Approve and Decline are buttons and nothing else approves: Enter in the text box sends a message.
 */
export function PendingApprovals({ broker, threadId, focusRequestId }: {
  broker: BrokerClient;
  /** The open chat. Commands of other chats stay hidden here, they wait in their own chat. */
  threadId: string | null;
  focusRequestId?: string | null;
}) {
  const [requests, setRequests] = useState<ApprovalRequest[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  // An approved command whose program did not start and that the broker does not hold any more.
  // The approval is used up, so nothing is left to show but this card, which stays until the person closes it.
  const [notStarted, setNotStarted] = useState<Array<{ request: ApprovalRequest; reason: string }>>([]);
  const cards = useRef(new Map<string, HTMLDivElement>());
  const focusedFor = useRef<string | null>(null);

  /** The commands that wait now, or null when the broker could not say. */
  const load = async (): Promise<ApprovalRequest[] | null> => {
    try {
      const result = await broker.request("approval.list");
      const waiting = ((result?.approvals ?? []) as ApprovalRequest[]).filter(approvalPending);
      setRequests(waiting);
      setError(null);
      return waiting;
    } catch (caught) {
      setError(userErrorMessage(caught, "Could not load the commands that wait for you."));
      return null;
    }
  };
  useEffect(() => {
    if (broker.status !== "connected") return;
    void load();
    return broker.onEvent((event) => {
      if (event.event.startsWith("approval.") || event.event === "automation.fired") void load();
    });
  }, [broker.status]);
  // Go to the asked-for command once. Later changes must not pull focus out of the text box.
  useEffect(() => {
    const card = focusRequestId ? cards.current.get(focusRequestId) : undefined;
    if (!card || focusedFor.current === focusRequestId) return;
    focusedFor.current = focusRequestId ?? null;
    card.scrollIntoView?.({ block: "nearest" });
    card.focus({ preventScroll: true });
  }, [focusRequestId, requests]);

  const decide = async (request: ApprovalRequest, decision: "approved" | "declined") => {
    const which = { request_id: request.request_id, command_hash: request.command_hash };
    setBusy(`${request.request_id}:${decision}`);
    try {
      await broker.request("approval.decide", { ...which, decision });
    } catch (caught) {
      setError(userErrorMessage(caught, "That did not work."));
      setBusy(null);
      return;
    }
    let refused: string | null = null;
    if (decision === "approved") {
      try {
        await broker.request("terminal.start", which);
      } catch (caught) {
        refused = whyItDidNotStart(caught);
      }
    }
    const waiting = await load();
    // A chat that was busy sends the command back to waiting: its own card is back, with both buttons.
    // A program that could not start has used the approval up, so only this card can still say so.
    if (refused !== null && !waiting?.some((item) => item.request_id === request.request_id)) {
      setNotStarted((current) => [...current, { request, reason: refused }]);
    }
    setBusy(null);
  };

  const shown = requests.filter((request) => belongsToChat(request, threadId));
  const failed = notStarted.filter((item) => belongsToChat(item.request, threadId));
  if (!error && shown.length === 0 && failed.length === 0) return null;
  return (
    <section className="thread-approvals" aria-label="Commands that wait for you" data-testid="thread-approvals">
      {error ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="approval-error">
          <span>{error}</span>
          <Button variant="secondary" size="sm" data-testid="approval-error-retry" onClick={() => void load()}>Try again</Button>
        </div>
      ) : null}
      {failed.map(({ request, reason }) => (
        <div key={`failed-${request.request_id}`} data-testid={`approval-failed-${request.request_id}`} data-approval-request={request.request_id}>
          <Card>
            <CardHeader title="It did not start" />
            <pre className="approval-command">{request.argv.join(" ")}</pre>
            {reason ? <p className="muted">{reason}</p> : null}
            <div className="button-row">
              <Button size="sm" variant="secondary" onClick={() => setNotStarted((current) => current.filter((item) => item.request.request_id !== request.request_id))} data-testid={`approval-close-${request.request_id}`}>Close</Button>
            </div>
          </Card>
        </div>
      ))}
      {shown.map((request) => (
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
            {whyItAsks(request.provenance) ? <p className="muted">{whyItAsks(request.provenance)}</p> : null}
            <p className="muted">It runs in {request.cwd}</p>
            <div className="button-row">
              <Button size="sm" variant="primary" disabled={busy !== null} loading={busy === `${request.request_id}:approved`} onClick={() => void decide(request, "approved")} data-testid={`approval-approve-${request.request_id}`}>Run it</Button>
              <Button size="sm" variant="secondary" disabled={busy !== null} loading={busy === `${request.request_id}:declined`} onClick={() => void decide(request, "declined")} data-testid={`approval-decline-${request.request_id}`}>Do not run it</Button>
            </div>
          </Card>
        </div>
      ))}
    </section>
  );
}
