import { Check, LoaderCircle, TriangleAlert } from "lucide-react";
import { endWords, succeeded } from "../lib/typed-command";
import type { ThreadMessage } from "../lib/workspace-types";

/** What the person typed after "!", shown the way a message from them is. */
export function CommandTurn({ command }: { command: ThreadMessage }) {
  return (
    <article className="chat-turn chat-user" data-testid="command-turn">
      <div className="user-bubble command-line">
        <span className="command-prompt" aria-hidden="true">$</span>
        <code>{command.content}</code>
      </div>
    </article>
  );
}

/** What the command printed, and how it ended. The agent reads the same text in the next message. */
export function CommandResultTurn({ command, result }: { command: ThreadMessage; result: ThreadMessage | null }) {
  const output = result?.content.trimEnd() ?? "";
  const cut = result?.metadata?.output_cut === true;
  const good = result ? succeeded(result) : false;
  return (
    <article className="chat-turn command-result-turn" data-testid="command-result" data-state={result ? (good ? "done" : "failed") : "running"}>
      <div className="command-result">
        <div className="command-status" role={result ? undefined : "status"}>
          {result ? (
            good ? <Check size={13} aria-hidden="true" /> : <TriangleAlert size={13} aria-hidden="true" />
          ) : (
            <LoaderCircle size={13} className="spin" aria-hidden="true" />
          )}
          <span>{result ? endWords(result) : "Running"}</span>
        </div>
        {result ? (
          <pre className="command-output" aria-label={`Output of ${command.content}`}>
            {cut ? "The start of the output is left out.\n" : ""}
            {output || "No output"}
          </pre>
        ) : null}
      </div>
    </article>
  );
}
