import { useState } from "react";
import { Button, LoadingState } from "../components/ui";

const ROWS = [
  { key: "measured_runs", label: "Answers" },
  { key: "input_tokens", label: "Tokens read" },
  { key: "output_tokens", label: "Tokens written" },
  { key: "total_tokens", label: "All tokens" },
  { key: "cost_usd", label: "Cost" },
] as const;

function shown(key: string, value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "Not reported";
  return key === "cost_usd" ? `$${value.toFixed(4)}` : value.toLocaleString();
}

/** What the agents reported about their own use on this computer. */
export function UsagePane({
  usage,
  loading,
  onRefresh,
}: {
  usage: Record<string, unknown> | null | undefined;
  loading?: boolean;
  onRefresh: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  return (
    <div data-testid="settings-usage-pane">
      <p className="settings-note">Counted by your agents, in OpenBrowser only. Your plan and bill are on the page of each agent.</p>
      {usage ? (
        ROWS.map((row) => (
          <div className="settings-row" key={row.key}>
            <span>{row.label}</span>
            <strong data-testid={`usage-${row.key.replaceAll("_", "-")}`}>{shown(row.key, usage[row.key])}</strong>
          </div>
        ))
      ) : loading ? <LoadingState>Loading the numbers</LoadingState> : <p className="settings-note">No numbers yet.</p>}
      <div className="row-actions">
        <Button
          variant="secondary"
          size="sm"
          loading={busy}
          data-testid="usage-refresh"
          onClick={() => {
            setBusy(true);
            void onRefresh().finally(() => setBusy(false));
          }}
        >
          Refresh
        </Button>
      </div>
    </div>
  );
}
