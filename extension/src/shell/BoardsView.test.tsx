import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { initWasmCoreFromBytes } from "../lib/wasm-core";
import { BoardsView } from "./BoardsView";

function setNativeValue(el: HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement, value: string) {
  const proto =
    el instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : el instanceof HTMLSelectElement
        ? HTMLSelectElement.prototype
        : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function makeMockBroker(
  handler: (method: string, params?: Record<string, unknown>) => Promise<any>,
  status = "connected",
) {
  return {
    status,
    request: vi.fn(handler),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as BrokerClient & { request: ReturnType<typeof vi.fn> };
}

function emptyBoard() {
  return {
    workspace_id: "default",
    columns: { backlog: [], in_progress: [], review: [], done: [] },
    cards: {},
    group_by: "none",
    version: 1,
  };
}

function boardWithCards() {
  return {
    workspace_id: "default",
    columns: { backlog: ["Card A", "Card B"], in_progress: [], review: [], done: [] },
    cards: {
      "Card A": {
        card_id: "Card A",
        title: "Card A",
        kind: "task",
        project_id: "project-1",
        branch: "feat/a",
        worktree: null,
        thread_id: "thread-a",
      },
      "Card B": {
        card_id: "Card B",
        title: "Card B",
        kind: "worktree",
        project_id: "project-2",
        branch: "feat/b",
        worktree: "wt-b",
        thread_id: null,
      },
    },
    group_by: "project",
    version: 4,
  };
}

describe("BoardsView", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(async () => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    if (!(globalThis as unknown as { __obWasmReady?: boolean }).__obWasmReady) {
      const fsSpec: string = "node:fs";
      const pathSpec: string = "node:path";
      const fsModule = (await import(/* @vite-ignore */ fsSpec)) as { readFileSync: (path: string) => Uint8Array };
      const pathModule = (await import(/* @vite-ignore */ pathSpec)) as { resolve: (...segments: string[]) => string };
      const cwd = (globalThis as unknown as { process: { cwd: () => string } }).process.cwd();
      const wasmPath = pathModule.resolve(cwd, "../rust/target/wasm32-unknown-unknown/release/openbrowser_wasm.wasm");
      await initWasmCoreFromBytes(fsModule.readFileSync(wasmPath));
      (globalThis as unknown as { __obWasmReady?: boolean }).__obWasmReady = true;
    }
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  it("loads the broker board, adds a metadata card, and persists keyboard and pointer moves", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    let board: any = emptyBoard();
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "boards.get") return { board };
      if (method === "boards.layout.set") {
        const payload = params as any;
        if (payload.board) {
          board = JSON.parse(JSON.stringify(payload.board));
        } else if (payload.move) {
          const next = JSON.parse(JSON.stringify(board));
          const from = next.columns[payload.move.from_column] as string[];
          const index = from.indexOf(payload.move.card_id);
          from.splice(index, 1);
          (next.columns[payload.move.to_column] as string[]).push(payload.move.card_id);
          next.version += 1;
          board = next;
        }
        return { board };
      }
      return {};
    });

    await act(async () => {
      root.render(<BoardsView broker={broker} />);
    });

    expect(container.querySelector("[data-testid=boards-view]")).not.toBeNull();
    expect(container.querySelector("[data-testid=boards-empty]")).not.toBeNull();
    expect(container.textContent).toContain("backlog (0)");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=board-new-card]") as HTMLInputElement, "Triage runtime checks");
      setNativeValue(container.querySelector("[data-testid=board-new-kind]") as HTMLSelectElement, "worktree");
      setNativeValue(container.querySelector("[data-testid=board-new-project]") as HTMLInputElement, "project-1");
      setNativeValue(container.querySelector("[data-testid=board-new-branch]") as HTMLInputElement, "feat/x");
      setNativeValue(container.querySelector("[data-testid=board-new-worktree]") as HTMLInputElement, "wt-1");
    });
    await act(async () => {
      (container.querySelector("[data-testid=board-add-card]") as HTMLButtonElement).click();
    });

    expect(container.textContent).toContain("Triage runtime checks");
    expect(container.textContent).toContain("worktree");
    expect(container.textContent).toContain("project-1 - feat/x - wt-1");
    const addCall = calls.find((call) => call.method === "boards.layout.set" && Boolean((call.params as any)?.board));
    const addedBoard = (addCall?.params as any)?.board;
    expect(addedBoard?.columns?.backlog).toEqual(["Triage runtime checks"]);
    expect(addedBoard?.cards?.["Triage runtime checks"]).toMatchObject({
      kind: "worktree",
      project_id: "project-1",
      branch: "feat/x",
      worktree: "wt-1",
    });

    await act(async () => {
      (
        container.querySelector('button[aria-label="Move Triage runtime checks to in_progress"]') as HTMLButtonElement
      ).click();
    });
    expect(container.textContent).toContain("backlog (0)");
    expect(container.textContent).toContain("in_progress (1)");
    expect(container.textContent).toContain("project-1 - feat/x - wt-1");

    const card = container.querySelector("[data-testid='board-card-Triage runtime checks']") as HTMLElement;
    const target = container.querySelector("[data-testid=board-column-backlog]") as HTMLElement;
    const originalElementFromPoint = (document as any).elementFromPoint;
    (document as any).elementFromPoint = () => target;
    const PointerEvt: typeof MouseEvent = (globalThis as any).PointerEvent ?? MouseEvent;
    await act(async () => {
      card.dispatchEvent(new PointerEvt("pointerdown", { bubbles: true, button: 0, clientX: 10, clientY: 10 }));
    });
    await act(async () => {
      document.dispatchEvent(new PointerEvt("pointermove", { bubbles: true, clientX: 20, clientY: 20 }));
      document.dispatchEvent(new PointerEvt("pointerup", { bubbles: true, clientX: 20, clientY: 20 }));
    });
    (document as any).elementFromPoint = originalElementFromPoint;

    expect(container.textContent).toContain("backlog (1)");
    expect(container.textContent).toContain("in_progress (0)");
    const moveCalls = calls.filter((call) => call.method === "boards.layout.set" && Boolean((call.params as any)?.move));
    expect(moveCalls.map((call) => (call.params as any).move.input_source)).toEqual(["keyboard", "pointer"]);
    expect((board as any).cards["Triage runtime checks"].branch).toBe("feat/x");
  });

  it("reverts an optimistic move when persistence fails and reloads on a stale version conflict", async () => {
    let getCalls = 0;
    const broker = makeMockBroker(async (method) => {
      if (method === "boards.get") {
        getCalls += 1;
        return {
          board: {
            workspace_id: "default",
            columns: { backlog: ["task-1"], in_progress: [], review: [], done: [] },
            cards: {
              "task-1": { card_id: "task-1", title: "task-1", kind: "task", project_id: "project-1" },
            },
            group_by: "none",
            version: 2,
          },
        };
      }
      if (method === "boards.layout.set") {
        throw new Error("board_version_conflict: expected version 3, got 2");
      }
      return {};
    });

    await act(async () => {
      root.render(<BoardsView broker={broker} />);
    });

    const moveBtn = container.querySelector('button[aria-label="Move task-1 to in_progress"]') as HTMLButtonElement;
    expect(moveBtn).not.toBeNull();
    await act(async () => {
      moveBtn.click();
    });

    expect(container.textContent).toContain("backlog (1)");
    expect(container.textContent).toContain("in_progress (0)");
    expect(container.querySelector("[data-testid=boards-action-error]")?.textContent).toContain("changed elsewhere");
    expect(getCalls).toBeGreaterThanOrEqual(2);
  });

  it("groups cards by project, refuses a cross-group drop, and refuses duplicate cards", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "boards.get") return { board: boardWithCards() };
      if (method === "boards.layout.set") return { board: boardWithCards() };
      return {};
    });

    await act(async () => {
      root.render(<BoardsView broker={broker} />);
    });

    expect(container.querySelector('[data-board-group="project-1"]')).not.toBeNull();
    expect(container.querySelector('[data-board-group="project-2"]')).not.toBeNull();
    expect(container.textContent).toContain("Card A");
    expect(container.textContent).toContain("Card B");

    const card = container.querySelector("[data-testid='board-card-project-1-Card A']") as HTMLElement;
    const targetColumn = container.querySelector('[data-board-group="project-2"] [data-board-column="in_progress"]') as HTMLElement;
    expect(card).not.toBeNull();
    expect(targetColumn).not.toBeNull();
    const originalElementFromPoint = (document as any).elementFromPoint;
    (document as any).elementFromPoint = () => targetColumn;
    const PointerEvt: typeof MouseEvent = (globalThis as any).PointerEvent ?? MouseEvent;
    await act(async () => {
      card.dispatchEvent(new PointerEvt("pointerdown", { bubbles: true, button: 0, clientX: 10, clientY: 10 }));
    });
    await act(async () => {
      document.dispatchEvent(new PointerEvt("pointermove", { bubbles: true, clientX: 20, clientY: 20 }));
      document.dispatchEvent(new PointerEvt("pointerup", { bubbles: true, clientX: 20, clientY: 20 }));
    });
    (document as any).elementFromPoint = originalElementFromPoint;

    expect(container.querySelector("[data-testid=boards-action-error]")?.textContent).toContain("different group");
    const moveCalls = calls.filter((call) => call.method === "boards.layout.set" && Boolean((call.params as any)?.move));
    expect(moveCalls.length).toBe(0);

    // Keyboard move stays inside the group and persists through the shared reducer.
    await act(async () => {
      (
        container.querySelector('button[aria-label="Move Card A to in_progress"]') as HTMLButtonElement
      ).click();
    });
    const keyboardMove = calls.find((call) => call.method === "boards.layout.set" && Boolean((call.params as any)?.move));
    expect(keyboardMove).toBeTruthy();
    const keyboardParams = (keyboardMove?.params ?? {}) as { move?: { from_column?: string } };
    expect(keyboardParams.move?.from_column).toBe("backlog");

    // Duplicate card title is refused before any broker write.
    const before = calls.filter((call) => call.method === "boards.layout.set").length;
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=board-new-card]") as HTMLInputElement, "Card A");
    });
    await act(async () => {
      (container.querySelector("[data-testid=board-add-card]") as HTMLButtonElement).click();
    });
    expect(calls.filter((call) => call.method === "boards.layout.set").length).toBe(before);
  });

  it("filters by project and search, and persists a grouping change", async () => {
    const calls: Array<{ method: string; params?: Record<string, unknown> }> = [];
    const broker = makeMockBroker(async (method, params) => {
      calls.push({ method, params });
      if (method === "boards.get") return { board: boardWithCards() };
      if (method === "boards.layout.set") {
        return { board: { ...boardWithCards(), group_by: "kind", version: 5 } };
      }
      return {};
    });

    await act(async () => {
      root.render(<BoardsView broker={broker} />);
    });

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=boards-project-filter]") as HTMLSelectElement, "project-2");
    });
    expect(container.textContent).toContain("Card B");
    expect(container.textContent).not.toContain("Card A");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=boards-project-filter]") as HTMLSelectElement, "all");
      setNativeValue(container.querySelector("[data-testid=boards-search]") as HTMLInputElement, "feat/a");
    });
    expect(container.textContent).toContain("Card A");
    expect(container.textContent).not.toContain("Card B");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=boards-search]") as HTMLInputElement, "nothing-matches");
    });
    expect(container.querySelector("[data-testid=boards-no-results]")).not.toBeNull();

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=boards-group-by]") as HTMLSelectElement, "kind");
    });
    const groupCall = calls.find((call) => call.method === "boards.layout.set" && Boolean((call.params as any)?.board));
    expect((groupCall?.params as any)?.board?.group_by).toBe("kind");
  });

  it("shows spinners only on the pending board action", async () => {
    let releaseAdd: () => void = () => undefined;
    let releaseGroup: () => void = () => undefined;
    let releaseMove: () => void = () => undefined;
    let gate: Promise<void> | null = null;
    const broker = makeMockBroker(async (method, params) => {
      if (method === "boards.get") {
        return {
          board: {
            workspace_id: "default",
            columns: { backlog: ["Card A", "Card B"], in_progress: [], review: [], done: [] },
            cards: {
              "Card A": { card_id: "Card A", title: "Card A", kind: "task", project_id: "project-1" },
              "Card B": { card_id: "Card B", title: "Card B", kind: "task", project_id: "project-1" },
            },
            group_by: "none",
            version: 2,
          },
        };
      }
      if (method === "boards.layout.set") {
        const payload = params as any;
        if (gate) await gate;
        if (payload?.board) return { board: payload.board };
        if (payload?.move) {
          return {
            board: {
              ...emptyBoard(),
              columns: { backlog: ["Card B"], in_progress: ["Card A"], review: [], done: [] },
              cards: {
                "Card A": { card_id: "Card A", title: "Card A", kind: "task", project_id: "project-1" },
                "Card B": { card_id: "Card B", title: "Card B", kind: "task", project_id: "project-1" },
              },
              version: 3,
            },
          };
        }
      }
      return {};
    });

    await act(async () => {
      root.render(<BoardsView broker={broker} />);
    });

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=board-new-card]") as HTMLInputElement, "Card C");
    });
    gate = new Promise<void>((resolve) => {
      releaseAdd = resolve;
    });
    await act(async () => {
      (container.querySelector("[data-testid=board-add-card]") as HTMLButtonElement).click();
    });
    expect((container.querySelector("[data-testid=board-add-card]") as HTMLButtonElement).querySelector(".spinner")).not.toBeNull();
    expect((container.querySelector("[data-testid=boards-refresh]") as HTMLButtonElement).querySelector(".spinner")).toBeNull();
    expect((container.querySelector('button[aria-label="Move Card A to in_progress"]') as HTMLButtonElement).querySelector(".spinner")).toBeNull();
    await act(async () => {
      releaseAdd();
      gate = null;
    });

    gate = new Promise<void>((resolve) => {
      releaseGroup = resolve;
    });
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=boards-group-by]") as HTMLSelectElement, "project");
    });
    expect(container.querySelector("[data-testid=boards-group-spinner]")).not.toBeNull();
    await act(async () => {
      releaseGroup();
      gate = null;
    });

    gate = new Promise<void>((resolve) => {
      releaseMove = resolve;
    });
    await act(async () => {
      (container.querySelector('button[aria-label="Move Card A to in_progress"]') as HTMLButtonElement).click();
    });
    const moved = container.querySelector('[data-testid="board-card-project-1-Card A"] button') as HTMLButtonElement;
    expect(moved.querySelector(".spinner")).not.toBeNull();
    expect((container.querySelector('button[aria-label="Move Card B to in_progress"]') as HTMLButtonElement).querySelector(".spinner")).toBeNull();
    await act(async () => {
      releaseMove();
      gate = null;
    });
  });

  it("shows a load error with retry and recovers to the broker board", async () => {
    let fail = true;
    const broker = makeMockBroker(async (method) => {
      if (method === "boards.get") {
        if (fail) throw new Error("broker unavailable");
        return { board: emptyBoard() };
      }
      return {};
    });

    await act(async () => {
      root.render(<BoardsView broker={broker} />);
    });
    expect(container.querySelector("[data-testid=boards-error]")?.textContent).toContain("broker unavailable");

    fail = false;
    await act(async () => {
      (container.querySelector("[data-testid=boards-retry]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=boards-empty]")).not.toBeNull();
    expect(container.querySelector("[data-testid=boards-error]")).toBeNull();
  });
});
