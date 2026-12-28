interface SessionMessage {
  role: string;
  content: string;
}

/// The newest messages of a session that an agent keeps on this computer.
export function SessionMessages({ messages, hasEarlier }: { messages: SessionMessage[]; hasEarlier: boolean }) {
  if (messages.length === 0) return <p className="muted">This session has no messages.</p>;
  return (
    <div data-testid="session-messages">
      {hasEarlier ? <p className="muted">Only the newest messages are shown.</p> : null}
      {messages.map((message, index) => (
        <div key={index} className="resource-row">
          <div className="resource-row-meta">{message.role === "user" ? "You" : "Agent"}</div>
          <div style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{message.content}</div>
        </div>
      ))}
    </div>
  );
}
