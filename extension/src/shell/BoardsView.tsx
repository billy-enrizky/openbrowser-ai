import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Badge, Button, LoadingState } from "../components/ui";
import type { BrokerClient } from "../lib/protocol";
import { userErrorMessage } from "../lib/protocol";
import { isWasmCoreReady, wasmApplyBoardMove, type BoardCard, type BoardState } from "../lib/wasm-core";

const BOARD_COLUMN_ORDER: readonly string[] = ["backlog", "in_progress", "review", "done"];
const GROUP_BY_OPTIONS: ReadonlyArray<{ id: string; label: string }> = [
  { id: "none", label: "No grouping" },
  { id: "project", label: "Group by project" },
  { id: "worktree", label: "Group by worktree" },
  { id: "kind", label: "Group by kind" },
];
const CARD_TITLE_MAX = 80;
const CARD_FIELD_MAX = 200;

interface DragState {
  cardId: string;
  fromColumn: string;
  group: string;
}

type BoardAction =
  | { kind: "add" }
  | { kind: "group" }
  | { kind: "move"; cardId: string; toColumn: string };

function emptyBoard(workspaceId = "default"): BoardState {
  return {
    workspace_id: workspaceId,
    columns: { backlog: [], in_progress: [], review: [], done: [] },
    cards: {},
    group_by: "none",
    version: 1,
  };
}

function textValue(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function normalizeCard(cardId: string, raw: unknown): BoardCard {
  const record = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const kind = textValue(record.kind) === "worktree" ? "worktree" : "task";
  return {
    card_id: textValue(record.card_id) || cardId,
    title: textValue(record.title) || cardId,
    kind,
    project_id: textValue(record.project_id) || null,
    worktree_id: textValue(record.worktree_id) || null,
    worktree: textValue(record.worktree) || null,
    branch: textValue(record.branch) || null,
    thread_id: textValue(record.thread_id) || null,
  };
}

function normalizeBoard(raw: unknown): BoardState {
  const record = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const base = emptyBoard(textValue(record.workspace_id) || "default");
  const columns: Record<string, string[]> = {};
  const rawColumns = record.columns && typeof record.columns === "object" ? (record.columns as Record<string, unknown>) : {};
  for (const column of BOARD_COLUMN_ORDER) {
    const list = Array.isArray(rawColumns[column]) ? rawColumns[column] : [];
    columns[column] = list.map((id) => String(id));
  }
  for (const [column, list] of Object.entries(rawColumns)) {
    if (column in columns || !Array.isArray(list)) continue;
    columns[column] = list.map((id) => String(id));
  }
  const rawCards = record.cards && typeof record.cards === "object" ? (record.cards as Record<string, unknown>) : {};
  const cards: Record<string, BoardCard> = {};
  for (const [cardId, card] of Object.entries(rawCards)) {
    cards[cardId] = normalizeCard(cardId, card);
  }
  // Upgrade legacy string-only boards so every visible card has metadata.
  for (const list of Object.values(columns)) {
    for (const cardId of list) {
      if (!cards[cardId]) cards[cardId] = normalizeCard(cardId, undefined);
    }
  }
  const groupBy = GROUP_BY_OPTIONS.some((option) => option.id === record.group_by) ? textValue(record.group_by) : "none";
  const version = typeof record.version === "number" && Number.isFinite(record.version) && record.version > 0 ? Math.trunc(record.version) : 1;
  return { ...base, columns, cards, group_by: groupBy, version };
}

function slug(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "group";
}

function cardGroupKey(card: BoardCard, groupBy: string): string {
  if (groupBy === "project") return (card.project_id ?? "").trim() || "No project";
  if (groupBy === "worktree") return (card.worktree ?? card.worktree_id ?? "").trim() || "No worktree";
  if (groupBy === "kind") return card.kind || "task";
  return "all";
}

function isConflictError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? "");
  return message.includes("board_version_conflict");
}

function friendlyBoardError(error: unknown, fallback: string): string {
  const message = userErrorMessage(error, fallback).trim();
  const raw = (error instanceof Error ? error.message.trim() : "") || message;
  if (raw.startsWith("board_version_conflict")) return "This board changed elsewhere. The latest board was reloaded.";
  if (raw.startsWith("duplicate_card_on_board")) return "That card is already on the board.";
  if (raw.startsWith("invalid_board_layout")) return raw.replace("invalid_board_layout:", "Check the card:").trim();
  return raw || message || fallback;
}

export function BoardsView({ broker }: { broker: BrokerClient }) {
  const [loading, setLoading] = useState(() => broker.status === "connected");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [board, setBoard] = useState<BoardState>(() => emptyBoard());
  const [boardAction, setBoardAction] = useState<BoardAction | null>(null);
  const boardActionRef = useRef<BoardAction | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const [dropColumn, setDropColumn] = useState<string | null>(null);
  const [dropGroup, setDropGroup] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [projectFilter, setProjectFilter] = useState("all");

  const [newTitle, setNewTitle] = useState("");
  const [newKind, setNewKind] = useState<"task" | "worktree">("task");
  const [newProject, setNewProject] = useState("");
  const [newBranch, setNewBranch] = useState("");
  const [newWorktree, setNewWorktree] = useState("");

  const connected = broker.status === "connected";
  const boardBusy = boardAction !== null;

  const beginBoardAction = useCallback((next: BoardAction): boolean => {
    if (boardActionRef.current) return false;
    boardActionRef.current = next;
    setBoardAction(next);
    return true;
  }, []);

  const finishBoardAction = useCallback(() => {
    boardActionRef.current = null;
    setBoardAction(null);
  }, []);

  const refresh = useCallback(async () => {
    if (!connected) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setLoadError(null);
    try {
      const res = await broker.request("boards.get", { workspace_id: board.workspace_id });
      setBoard(normalizeBoard(res?.board));
    } catch (err) {
      setLoadError(userErrorMessage(err, "Failed to load the board"));
    } finally {
      setLoading(false);
    }
  }, [board.workspace_id, broker, connected]);

  useEffect(() => {
    void refresh();
    // Refresh when the connection changes; workspace is fixed for this view.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connected]);

  const colNames = useMemo(
    () => [
      ...BOARD_COLUMN_ORDER.filter((name) => name in board.columns),
      ...Object.keys(board.columns)
        .filter((name) => !BOARD_COLUMN_ORDER.includes(name))
        .sort(),
    ],
    [board.columns],
  );

  const totalCards = useMemo(
    () => colNames.reduce((count, column) => count + (board.columns[column]?.length ?? 0), 0),
    [board.columns, colNames],
  );

  const projectOptions = useMemo(() => {
    const values = new Set<string>();
    for (const card of Object.values(board.cards)) {
      const project = (card.project_id ?? "").trim();
      if (project) values.add(project);
    }
    return [...values].sort((a, b) => a.localeCompare(b));
  }, [board.cards]);

  const matchesFilters = useCallback(
    (card: BoardCard): boolean => {
      if (projectFilter !== "all" && (card.project_id ?? "").trim() !== projectFilter) return false;
      const needle = query.trim().toLowerCase();
      if (!needle) return true;
      return [card.card_id, card.title, card.kind, card.project_id, card.branch, card.worktree, card.worktree_id, card.thread_id]
        .some((value) => String(value ?? "").toLowerCase().includes(needle));
    },
    [projectFilter, query],
  );

  const located = useMemo(() => {
    const positions = new Map<string, string>();
    for (const column of colNames) {
      for (const cardId of board.columns[column] ?? []) positions.set(cardId, column);
    }
    return positions;
  }, [board.columns, colNames]);

  const groups = useMemo(() => {
    const visible: BoardCard[] = [];
    for (const column of colNames) {
      for (const cardId of board.columns[column] ?? []) {
        const card = board.cards[cardId] ?? normalizeCard(cardId, undefined);
        if (matchesFilters(card)) visible.push(card);
      }
    }
    if (board.group_by === "none") {
      return [{ id: "all", label: "All cards", cards: visible }];
    }
    const byGroup = new Map<string, BoardCard[]>();
    for (const card of visible) {
      const key = cardGroupKey(card, board.group_by);
      const list = byGroup.get(key) ?? [];
      list.push(card);
      byGroup.set(key, list);
    }
    return [...byGroup.entries()]
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([id, cards]) => ({ id, label: id, cards }));
  }, [board.cards, board.columns, board.group_by, colNames, matchesFilters]);

  const visibleCount = useMemo(() => groups.reduce((count, group) => count + group.cards.length, 0), [groups]);

  const groupOfCard = useCallback(
    (cardId: string): string => {
      const card = board.cards[cardId] ?? normalizeCard(cardId, undefined);
      return cardGroupKey(card, board.group_by);
    },
    [board.cards, board.group_by],
  );

  const handleFailure = useCallback(
    async (err: unknown, fallback: string) => {
      if (isConflictError(err)) {
        setActionError("This board changed elsewhere. The latest board was reloaded.");
        toast.error("Board changed elsewhere. Reloading the latest board.");
        await refresh();
        return;
      }
      const message = friendlyBoardError(err, fallback);
      setActionError(message);
      toast.error(message);
    },
    [refresh],
  );

  const moveCard = useCallback(
    async (cardId: string, fromColumn: string, toColumn: string, inputSource: "pointer" | "keyboard", targetGroup?: string) => {
      if (fromColumn === toColumn) return;
      if (targetGroup && targetGroup !== groupOfCard(cardId)) {
        const message = "Cards cannot move into a different group. Change the card project, worktree, or kind instead.";
        setActionError(message);
        toast.error(message);
        return;
      }
      if (!beginBoardAction({ kind: "move", cardId, toColumn })) return;
      const previous = board;
      setActionError(null);
      const command = {
        workspace_id: board.workspace_id,
        card_id: cardId,
        from_column: fromColumn,
        to_column: toColumn,
        to_index: (board.columns[toColumn] ?? []).length,
        input_source: inputSource,
      };
      try {
        const optimistic = isWasmCoreReady() ? await wasmApplyBoardMove(board, command) : board;
        setBoard(optimistic);
        if (connected) {
          const saved = await broker.request("boards.layout.set", { workspace_id: board.workspace_id, move: command });
          if (saved?.board) setBoard(normalizeBoard(saved.board));
        }
      } catch (err) {
        setBoard(previous);
        await handleFailure(err, "Card move reverted");
      } finally {
        finishBoardAction();
      }
    },
    [beginBoardAction, board, broker, connected, finishBoardAction, groupOfCard, handleFailure],
  );

  useEffect(() => {
    if (!drag) return;
    const targetAt = (x: number, y: number): { column: string; group: string } | null => {
      const el = typeof document.elementFromPoint === "function" ? document.elementFromPoint(x, y) : null;
      const column = el?.closest?.("[data-board-column]") as HTMLElement | null;
      if (!column?.dataset.boardColumn) return null;
      return { column: column.dataset.boardColumn, group: column.dataset.boardGroup ?? "all" };
    };
    const onMove = (ev: PointerEvent) => {
      const target = targetAt(ev.clientX, ev.clientY);
      setDropColumn(target?.column ?? null);
      setDropGroup(target?.group ?? null);
    };
    const onUp = (ev: PointerEvent) => {
      const target = targetAt(ev.clientX, ev.clientY);
      const active = drag;
      setDrag(null);
      setDropColumn(null);
      setDropGroup(null);
      if (!target) return;
      if (target.group !== active.group) {
        const message = "Cards cannot move into a different group. Change the card project, worktree, or kind instead.";
        setActionError(message);
        toast.error(message);
        return;
      }
      if (target.column !== active.fromColumn) {
        void moveCard(active.cardId, active.fromColumn, target.column, "pointer", target.group);
      }
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setDrag(null);
        setDropColumn(null);
        setDropGroup(null);
      }
    };
    document.addEventListener("pointermove", onMove);
    document.addEventListener("pointerup", onUp);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointermove", onMove);
      document.removeEventListener("pointerup", onUp);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [drag, moveCard]);

  const addCard = async () => {
    if (!connected) {
      toast.error("Connect to the broker to edit the board");
      return;
    }
    const title = newTitle.trim();
    if (!title) {
      toast.error("Enter a card title");
      return;
    }
    if (title.length > CARD_TITLE_MAX) {
      toast.error(`Card titles are limited to ${CARD_TITLE_MAX} characters`);
      return;
    }
    const optional = [newProject.trim(), newBranch.trim(), newWorktree.trim()];
    if (optional.some((value) => value.length > CARD_FIELD_MAX)) {
      toast.error(`Card fields are limited to ${CARD_FIELD_MAX} characters`);
      return;
    }
    const cardId = title;
    if (board.cards[cardId] || Object.values(board.columns).some((cards) => cards.includes(cardId))) {
      toast.error("That card is already on the board");
      return;
    }
    const card: BoardCard = {
      card_id: cardId,
      title,
      kind: newKind,
      project_id: newProject.trim() || null,
      branch: newBranch.trim() || null,
      worktree: newWorktree.trim() || null,
      worktree_id: newKind === "worktree" ? newWorktree.trim() || title : null,
      thread_id: null,
    };
    if (!beginBoardAction({ kind: "add" })) return;
    const previous = board;
    const next: BoardState = {
      ...board,
      columns: { ...board.columns, backlog: [...(board.columns.backlog ?? []), cardId] },
      cards: { ...board.cards, [cardId]: card },
      version: board.version + 1,
    };
    setBoard(next);
    setNewTitle("");
    setActionError(null);
    try {
      const saved = await broker.request("boards.layout.set", { workspace_id: board.workspace_id, board: next });
      if (saved?.board) setBoard(normalizeBoard(saved.board));
    } catch (err) {
      setBoard(previous);
      setNewTitle(title);
      await handleFailure(err, "Could not add the card");
    } finally {
      finishBoardAction();
    }
  };

  const changeGroupBy = async (nextGroup: string) => {
    if (nextGroup === board.group_by) return;
    const previous = board;
    const next: BoardState = { ...board, group_by: nextGroup, version: board.version + 1 };
    setBoard(next);
    setActionError(null);
    if (!connected) return;
    if (!beginBoardAction({ kind: "group" })) return;
    try {
      const saved = await broker.request("boards.layout.set", { workspace_id: board.workspace_id, board: next });
      if (saved?.board) setBoard(normalizeBoard(saved.board));
    } catch (err) {
      setBoard(previous);
      await handleFailure(err, "Could not change board grouping");
    } finally {
      finishBoardAction();
    }
  };

  return (
    <section className="resource-page" data-testid="boards-view">
      <header className="resource-page-header">
        <div className="resource-page-heading">
          <h1>Boards</h1>
          <p className="resource-page-description">
            Organize task and worktree cards. Pointer drag and keyboard moves share one Rust reducer, card metadata survives every move, and the board persists on the broker.
          </p>
        </div>
        <div className="resource-page-count" aria-live="polite">
          {totalCards} {totalCards === 1 ? "card" : "cards"}
        </div>
      </header>

      {!connected ? (
        <div className="resource-state" role="status" data-testid="boards-disconnected">
          Connect to the broker to load and edit the board.
        </div>
      ) : null}

      {loading ? (
        <LoadingState className="resource-state" data-testid="boards-loading">Loading board...</LoadingState>
      ) : loadError ? (
        <div className="resource-state resource-state-error" role="alert" data-testid="boards-error">
          <span>{loadError}</span>
          <Button variant="secondary" size="sm" data-testid="boards-retry" loading={loading} onClick={() => void refresh()}>
            Retry
          </Button>
        </div>
      ) : (
        <>
          {actionError ? (
            <div className="resource-state resource-state-error" role="alert" data-testid="boards-action-error">
              {actionError}
            </div>
          ) : null}

          <section className="resource-section" aria-labelledby="board-add-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="board-add-heading">Add card</h2>
                <span className="resource-section-meta">Workspace {board.workspace_id}, board version {board.version}. Duplicate cards and stale versions are refused.</span>
              </div>
            </div>
            <div className="resource-form-grid">
              <label className="resource-field">
                <span>Title</span>
                <input
                  className="resource-input"
                  data-testid="board-new-card"
                  aria-label="New board card"
                  placeholder="New card title"
                  maxLength={CARD_TITLE_MAX}
                  value={newTitle}
                  onChange={(event) => setNewTitle(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") void addCard();
                  }}
                />
              </label>
              <label className="resource-field">
                <span>Kind</span>
                <select
                  className="resource-input"
                  data-testid="board-new-kind"
                  aria-label="New card kind"
                  value={newKind}
                  onChange={(event) => setNewKind(event.target.value === "worktree" ? "worktree" : "task")}
                >
                  <option value="task">Task</option>
                  <option value="worktree">Worktree</option>
                </select>
              </label>
              <label className="resource-field">
                <span>Project</span>
                <input
                  className="resource-input"
                  data-testid="board-new-project"
                  aria-label="New card project"
                  placeholder="project id"
                  maxLength={CARD_FIELD_MAX}
                  value={newProject}
                  onChange={(event) => setNewProject(event.target.value)}
                />
              </label>
              <label className="resource-field">
                <span>Branch</span>
                <input
                  className="resource-input"
                  data-testid="board-new-branch"
                  aria-label="New card branch"
                  placeholder="branch"
                  maxLength={CARD_FIELD_MAX}
                  value={newBranch}
                  onChange={(event) => setNewBranch(event.target.value)}
                />
              </label>
              <label className="resource-field">
                <span>Worktree</span>
                <input
                  className="resource-input"
                  data-testid="board-new-worktree"
                  aria-label="New card worktree"
                  placeholder="worktree id"
                  maxLength={CARD_FIELD_MAX}
                  value={newWorktree}
                  onChange={(event) => setNewWorktree(event.target.value)}
                />
              </label>
            </div>
            <div className="resource-row-actions">
              <Button
                variant="primary"
                size="sm"
                data-testid="board-add-card"
                disabled={!connected || boardBusy}
                loading={boardAction?.kind === "add"}
                onClick={() => void addCard()}
              >
                Add card
              </Button>
              <Button
                variant="secondary"
                size="sm"
                data-testid="boards-refresh"
                disabled={!connected || boardBusy}
                onClick={() => void refresh()}
              >
                Refresh board
              </Button>
            </div>
          </section>

          <section className="resource-section" aria-labelledby="board-grid-heading">
            <div className="resource-section-header">
              <div className="resource-section-title-group">
                <h2 id="board-grid-heading">Board</h2>
                <span className="resource-section-meta">Drag a card to move it, or use its move button. Cards cannot cross into another group.</span>
              </div>
              <div className="resource-row-actions">
                <input
                  className="resource-input resource-search"
                  data-testid="boards-search"
                  aria-label="Search board cards"
                  placeholder="Search title, project, branch, worktree"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                />
                <select
                  className="resource-input"
                  data-testid="boards-project-filter"
                  aria-label="Filter board cards by project"
                  value={projectFilter}
                  onChange={(event) => setProjectFilter(event.target.value)}
                >
                  <option value="all">All projects</option>
                  {projectOptions.map((project) => (
                    <option key={project} value={project}>
                      {project}
                    </option>
                  ))}
                </select>
                <select
                  className="resource-input"
                  data-testid="boards-group-by"
                  aria-label="Group board cards"
                  value={board.group_by}
                  disabled={!connected || boardBusy}
                  onChange={(event) => void changeGroupBy(event.target.value)}
                >
                  {GROUP_BY_OPTIONS.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.label}
                    </option>
                  ))}
                </select>
                {boardAction?.kind === "group" ? (
                  <span className="spinner" role="status" aria-label="Saving board grouping" data-testid="boards-group-spinner" />
                ) : null}
              </div>
            </div>

            <div data-testid="boards-pane" data-board-busy={boardBusy ? "true" : "false"}>
              {totalCards === 0 ? (
                <div className="resource-empty" role="status" data-testid="boards-empty">
                  No board cards yet. Add a task or worktree card to begin.
                </div>
              ) : null}
              {visibleCount === 0 && totalCards > 0 ? (
                <div className="resource-empty" role="status" data-testid="boards-no-results">
                  No cards match the current search or project filter.
                </div>
              ) : null}
              {board.group_by === "none" || groups.length > 0 ? (
                <div data-testid="boards-grid" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  {groups.map((group) => (
                    <section key={group.id} data-testid={`board-group-${slug(group.id)}`} data-board-group={group.id} aria-label={`Group ${group.label}`}>
                      {board.group_by !== "none" ? (
                        <h3 style={{ fontSize: 12, margin: "0 0 6px" }}>
                          {group.label} ({group.cards.length})
                        </h3>
                      ) : null}
                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: `repeat(${Math.max(1, colNames.length)}, minmax(0, 1fr))`,
                          gap: 8,
                        }}
                      >
                        {colNames.map((column) => {
                          const nextColumn = colNames[(colNames.indexOf(column) + 1) % colNames.length];
                          const cards = group.cards.filter((card) => located.get(card.card_id) === column);
                          const dropTarget = dropColumn === column && dropGroup === group.id;
                          return (
                            <div
                              key={`${group.id}-${column}`}
                              data-board-column={column}
                              data-board-group={group.id}
                              data-testid={group.id === "all" ? `board-column-${column}` : `board-column-${slug(group.id)}-${column}`}
                              style={{
                                border: `1px solid ${dropTarget ? "var(--accent, #3b82f6)" : "var(--border)"}`,
                                borderRadius: 8,
                                padding: 8,
                                display: "flex",
                                flexDirection: "column",
                                gap: 6,
                                minHeight: 80,
                              }}
                            >
                              <strong style={{ fontSize: 12 }}>
                                {column} ({cards.length})
                              </strong>
                              {cards.length === 0 ? (
                                <span style={{ fontSize: 11, opacity: 0.6 }}>Empty</span>
                              ) : (
                                cards.map((card) => (
                                  <div
                                    key={card.card_id}
                                    data-testid={group.id === "all" ? `board-card-${card.card_id}` : `board-card-${slug(group.id)}-${card.card_id}`}
                                    data-board-card={card.card_id}
                                    onPointerDown={(event) => {
                                      if (event.button !== 0) return;
                                      if ((event.target as HTMLElement).closest("button")) return;
                                      setDrag({ cardId: card.card_id, fromColumn: column, group: group.id });
                                    }}
                                    style={{
                                      display: "flex",
                                      flexDirection: "column",
                                      gap: 4,
                                      padding: "6px 8px",
                                      border: "1px solid var(--border)",
                                      borderRadius: 6,
                                      fontSize: 12,
                                      cursor: "grab",
                                      opacity: drag?.cardId === card.card_id ? 0.65 : 1,
                                    }}
                                  >
                                    <span style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                                      <span>{card.title}</span>
                                      <Badge tone={card.kind === "worktree" ? "success" : "warning"}>{card.kind}</Badge>
                                    </span>
                                    {card.project_id || card.branch || card.worktree || card.thread_id ? (
                                      <span style={{ fontSize: 11, opacity: 0.72 }}>
                                        {[card.project_id, card.branch, card.worktree ?? card.worktree_id, card.thread_id]
                                          .filter(Boolean)
                                          .join(" - ")}
                                      </span>
                                    ) : null}
                                    <span>
                                      <Button
                                        type="button"
                                        variant="secondary"
                                        size="sm"
                                        className="board-move-button"
                                        aria-label={`Move ${card.title} to ${nextColumn}`}
                                        onClick={() => void moveCard(card.card_id, column, nextColumn, "keyboard", group.id)}
                                        disabled={boardBusy || nextColumn === column}
                                        loading={boardAction?.kind === "move" && boardAction.cardId === card.card_id}
                                      >
                                        Move -&gt; {nextColumn}
                                      </Button>
                                    </span>
                                  </div>
                                ))
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </section>
                  ))}
                </div>
              ) : null}
            </div>
          </section>
        </>
      )}
    </section>
  );
}
