import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";
import { isWasmCoreReady, wasmApplyBoardMove, type BoardState } from "../lib/wasm-core";

const BOARD_COLUMN_ORDER: readonly string[] = ["backlog", "in_progress", "review", "done"];

/**
 * EX34 Artifacts, EX35 Plugins, EX36 Boards (pointer + keyboard shared WASM reducer),
 * EX32 Orchestrator & Parallel Workers, EX33 Notes & Snapshots, and Session Vault panels.
 */
export function ParityWorkbenchPanel({ broker }: { broker: BrokerClient }) {
  const [tab, setTab] = useState<"board" | "orchestrator" | "artifacts" | "plugins" | "notes" | "vault" | "ports">("board");
  const [board, setBoard] = useState<BoardState>({
    workspace_id: "default",
    columns: { backlog: ["task-1", "task-2"], in_progress: [], review: [], done: [] },
    version: 1,
  });
  const [orchestrators, setOrchestrators] = useState<any[]>([]);
  const [artifacts, setArtifacts] = useState<any[]>([]);
  const [plugins, setPlugins] = useState<any[]>([]);
  const [notes, setNotes] = useState<any[]>([]);
  const [snapshots, setSnapshots] = useState<any[]>([]);
  const [vault, setVault] = useState<any>(null);
  const [ports, setPorts] = useState<any[]>([]);
  const [noteTitle, setNoteTitle] = useState("");
  const [noteBody, setNoteBody] = useState("");
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    if (broker.status !== "connected") return;
    setError(null);
    try {
      if (tab === "board") {
        const res = await broker.request("boards.get", { workspace_id: "default" });
        if (res.board) setBoard(res.board);
      } else if (tab === "orchestrator") {
        const res = await broker.request("worker.list");
        setOrchestrators(res.workers ?? []);
      } else if (tab === "artifacts") {
        const res = await broker.request("artifacts.list");
        setArtifacts(res.artifacts ?? []);
      } else if (tab === "plugins") {
        const res = await broker.request("plugins.list");
        setPlugins(res.plugins ?? []);
      } else if (tab === "notes") {
        const [n, s] = await Promise.all([
          broker.request("notes.list"),
          broker.request("snapshots.list"),
        ]);
        setNotes(n.notes ?? []);
        setSnapshots(s.snapshots ?? []);
      } else if (tab === "vault") {
        const res = await broker.request("agent_sessions.list");
        setVault(res);
      } else if (tab === "ports") {
        const res = await broker.request("ports.list");
        setPorts(res.ports ?? []);
      }
    } catch (err) {
      setError(userErrorMessage(err, "Failed to load panel"));
    }
  }, [broker, tab]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const moveCard = async (
    cardId: string,
    fromCol: string,
    toCol: string,
    inputSource: "pointer" | "keyboard",
  ) => {
    const previous = board;
    const command = {
      workspace_id: board.workspace_id,
      card_id: cardId,
      from_column: fromCol,
      to_column: toCol,
      to_index: (board.columns[toCol] ?? []).length,
      input_source: inputSource,
    };
    try {
      const optimistic = isWasmCoreReady() ? await wasmApplyBoardMove(board, command) : board;
      setBoard(optimistic);
      if (broker.status === "connected") {
        const saved = await broker.request("boards.layout.set", {
          workspace_id: board.workspace_id,
          move: command,
        });
        if (saved.board) setBoard(saved.board);
      }
    } catch (err) {
      // EX36: revert optimistic state on save failure
      setBoard(previous);
      toast.error(userErrorMessage(err, "Card move reverted"));
    }
  };

  const saveNote = async () => {
    try {
      await broker.request("notes.save", { title: noteTitle || "Workspace note", body: noteBody });
      setNoteTitle("");
      setNoteBody("");
      toast.success("Note saved to broker store");
      await refresh();
    } catch (err) {
      toast.error(userErrorMessage(err, "Could not save note"));
    }
  };

  const createSnapshot = async () => {
    try {
      await broker.request("snapshots.create", { label: `Snapshot ${new Date().toISOString()}` });
      toast.success("Verified snapshot created");
      await refresh();
    } catch (err) {
      toast.error(userErrorMessage(err, "Snapshot failed"));
    }
  };

  const colNames = [
    ...BOARD_COLUMN_ORDER.filter((name) => name in board.columns),
    ...Object.keys(board.columns).filter((name) => !BOARD_COLUMN_ORDER.includes(name)).sort(),
  ];

  return (
    <section data-testid="parity-workbench" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div role="tablist" aria-label="Workspace parity tools" style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {(
          [
            ["board", "Boards"],
            ["orchestrator", "Workers"],
            ["artifacts", "Artifacts"],
            ["plugins", "Plugins"],
            ["notes", "Notes & Snapshots"],
            ["vault", "Session Vault"],
            ["ports", "Ports"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            data-testid={`parity-tab-${id}`}
            onClick={() => setTab(id)}
            style={{
              padding: "4px 10px",
              borderRadius: 6,
              border: "1px solid var(--border)",
              background: tab === id ? "var(--surface-raised, rgba(128,128,128,0.18))" : "transparent",
              color: "inherit",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {error && <div role="alert" style={{ color: "#ef4444", fontSize: 12 }}>{error}</div>}

      {tab === "board" && (
        <div data-testid="parity-board-grid" style={{ display: "grid", gridTemplateColumns: `repeat(${Math.max(1, colNames.length)}, minmax(0, 1fr))`, gap: 8 }}>
          {colNames.map((col, idx) => {
            const nextCol = colNames[(idx + 1) % colNames.length];
            return (
              <div key={col} style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 8, display: "flex", flexDirection: "column", gap: 6 }}>
                <strong style={{ fontSize: 12 }}>{col} ({board.columns[col].length})</strong>
                {board.columns[col].length === 0 ? (
                  <span style={{ fontSize: 11, opacity: 0.6 }}>Empty</span>
                ) : (
                  board.columns[col].map((card) => (
                    <div key={card} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "4px 6px", border: "1px solid var(--border)", borderRadius: 6, fontSize: 12 }}>
                      <span>{card}</span>
                      <button
                        type="button"
                        aria-label={`Move ${card} to ${nextCol}`}
                        onClick={() => void moveCard(card, col, nextCol, "keyboard")}
                        style={{ fontSize: 11, padding: "2px 6px", cursor: "pointer" }}
                      >
                        Move -&gt; {nextCol}
                      </button>
                    </div>
                  ))
                )}
              </div>
            );
          })}
        </div>
      )}

      {tab === "orchestrator" && (
        <div data-testid="parity-orchestrator-pane" style={{ fontSize: 12, display: "flex", flexDirection: "column", gap: 6 }}>
          {orchestrators.length === 0 ? (
            <div style={{ opacity: 0.7 }}>No parallel orchestrator workers active.</div>
          ) : (
            orchestrators.map((w: any) => (
              <div key={w.worker_id} style={{ border: "1px solid var(--border)", borderRadius: 6, padding: 8 }}>
                <strong>{w.worker_id}</strong> ({w.status}) - {w.harness_id}/{w.model_id} [{w.permission_mode}] worktree: {w.worktree_slug}
              </div>
            ))
          )}
        </div>
      )}

      {tab === "artifacts" && (
        <div data-testid="parity-artifacts-pane" style={{ fontSize: 12 }}>
          {artifacts.length === 0 ? (
            <div style={{ opacity: 0.7 }}>No verified artifacts stored yet.</div>
          ) : (
            artifacts.map((a: any) => (
              <div key={a.artifact_id} style={{ padding: "6px 0", borderBottom: "1px solid var(--border)" }}>
                <strong>{a.name}</strong> ({a.mime_type}, {a.bytes} B, sha256 {String(a.sha256).slice(0, 12)}) [{a.state}]
              </div>
            ))
          )}
        </div>
      )}

      {tab === "plugins" && (
        <div data-testid="parity-plugins-pane" style={{ fontSize: 12 }}>
          {plugins.length === 0 ? (
            <div style={{ opacity: 0.7 }}>No declarative broker plugins installed.</div>
          ) : (
            plugins.map((p: any) => (
              <div key={p.plugin_id} style={{ padding: "6px 0", borderBottom: "1px solid var(--border)" }}>
                <strong>{p.name}</strong> v{p.version} [{p.state}] sha256 {String(p.pinned_sha256).slice(0, 12)}
              </div>
            ))
          )}
        </div>
      )}

      {tab === "notes" && (
        <div data-testid="parity-notes-pane" style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 12 }}>
          <div style={{ display: "flex", gap: 6 }}>
            <input placeholder="Note title" value={noteTitle} onChange={(e) => setNoteTitle(e.target.value)} />
            <input placeholder="Note body (kept in broker notes store)" value={noteBody} onChange={(e) => setNoteBody(e.target.value)} style={{ flex: 1 }} />
            <button type="button" onClick={() => void saveNote()}>Save note</button>
            <button type="button" onClick={() => void createSnapshot()}>Create snapshot</button>
          </div>
          <div>Notes ({notes.length}) | Verified snapshots ({snapshots.length})</div>
          {notes.map((n: any) => (
            <div key={n.note_id} style={{ border: "1px solid var(--border)", borderRadius: 6, padding: 6 }}>
              <strong>{n.title}</strong>: {n.body}
            </div>
          ))}
        </div>
      )}

      {tab === "vault" && (
        <div data-testid="parity-vault-pane" style={{ fontSize: 12 }}>
          <div>Threads: {vault?.threads?.length ?? 0} | Imported sessions: {vault?.imported_sessions?.length ?? 0} | Runs: {vault?.runs?.length ?? 0}</div>
        </div>
      )}

      {tab === "ports" && (
        <div data-testid="parity-ports-pane" style={{ fontSize: 12 }}>
          {ports.length === 0 ? (
            <div style={{ opacity: 0.7 }}>No local listening TCP ports reported.</div>
          ) : (
            ports.map((p: any, i: number) => (
              <div key={`${p.pid}-${i}`} style={{ padding: "4px 0", borderBottom: "1px solid var(--border)" }}>
                {p.command} (pid {p.pid}) listening on {p.address}
              </div>
            ))
          )}
        </div>
      )}
    </section>
  );
}
