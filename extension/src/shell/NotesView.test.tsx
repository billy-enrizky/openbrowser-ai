import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BrokerClient } from "../lib/protocol";
import { NotesView } from "./NotesView";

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

type MockBroker = BrokerClient & {
  request: ReturnType<typeof vi.fn>;
  requestWithOperation: ReturnType<typeof vi.fn>;
  fire: (event: string, payload: Record<string, unknown>) => void;
};

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>): MockBroker {
  const listeners = new Set<(event: { event: string; payload: Record<string, unknown> }) => void>();
  const request = vi.fn(handler);
  const broker = {
    status: "connected",
    request,
    requestWithOperation: vi.fn(async (method: string, _key: string, params?: Record<string, unknown>) => handler(method, params)),
    onEvent: vi.fn((listener: (event: { event: string; payload: Record<string, unknown> }) => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    }),
    fire(event: string, payload: Record<string, unknown>) {
      for (const listener of listeners) listener({ event, payload });
    },
  };
  return broker as unknown as MockBroker;
}

async function settle(ms = 10) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

describe("NotesView", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    vi.stubGlobal("chrome", {
      storage: {
        local: {
          get: vi.fn(async () => ({})),
          set: vi.fn(async () => undefined),
        },
      },
    });
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("creates, edits, and confirms deletion of notes with exact workspace ids", async () => {
    const notes: any[] = [
      {
        note_id: "note-1",
        project_id: "proj-1",
        title: "Launch plan",
        body: "Initial body",
        sha256: "abcdef1234567890",
        updated_at_ms: 1,
      },
    ];
    let nextNoteId = 2;
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.list") {
        return {
          projects: [
            { id: "proj-1", name: "OpenBrowser" },
            { id: "proj-2", name: "Other workspace" },
          ],
        };
      }
      if (method === "settings.get") return { preferences: { snapshots_enabled: true } };
      if (method === "notes.list") {
        const projectId = params?.project_id;
        return {
          notes: notes.filter((note) => !projectId || note.project_id === projectId),
        };
      }
      if (method === "snapshots.list") return { snapshots: [], retention_limit: 8 };
      if (method === "notes.save") {
        const payload = params as any;
        if (payload.note_id) {
          const index = notes.findIndex((note) => note.note_id === payload.note_id);
          notes[index] = {
            ...notes[index],
            title: String(payload.title ?? "").trim() || "Untitled note",
            body: String(payload.body ?? ""),
            sha256: "updated1234567890",
          };
          return { note: notes[index] };
        }
        const created = {
          note_id: `note-${nextNoteId++}`,
          project_id: payload.project_id,
          title: String(payload.title ?? "").trim() || "Untitled note",
          body: String(payload.body ?? ""),
          sha256: "created1234567890",
          updated_at_ms: 2,
        };
        notes.unshift(created);
        return { note: created };
      }
      if (method === "notes.delete") {
        const payload = params as any;
        const index = notes.findIndex((note) => note.note_id === payload.note_id);
        if (index >= 0) notes.splice(index, 1);
        return { deleted: true, note_id: payload.note_id, project_id: payload.project_id };
      }
      return {};
    });

    await act(async () => {
      root.render(<NotesView broker={broker} onOpenSettings={vi.fn()} />);
    });
    await settle();

    const projectSelect = container.querySelector("[data-testid=notes-project-select]") as HTMLSelectElement;
    expect(projectSelect.value).toBe("proj-1");
    expect(container.querySelector("[data-testid=notes-snapshot-retention]")?.textContent).toContain("8");
    expect(container.querySelector("[data-testid=note-row-note-1]")?.textContent).toContain("Launch plan");

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=notes-new-title]") as HTMLInputElement, "Release checklist");
    });
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=notes-new-body]") as HTMLTextAreaElement, "Verify extension");
    });
    await act(async () => {
      (container.querySelector("[data-testid=notes-save]") as HTMLButtonElement).click();
    });
    await settle();

    expect(broker.request).toHaveBeenCalledWith("notes.save", {
      project_id: "proj-1",
      title: "Release checklist",
      body: "Verify extension",
    });
    expect(container.querySelector("[data-testid=note-row-note-2]")?.textContent).toContain("Release checklist");

    await act(async () => {
      (container.querySelector("[data-testid=note-edit-note-1]") as HTMLButtonElement).click();
    });
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=note-edit-title-note-1]") as HTMLInputElement, "Launch plan revised");
    });
    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=note-edit-body-note-1]") as HTMLTextAreaElement, "Updated body");
    });
    await act(async () => {
      (container.querySelector("[data-testid=note-edit-save-note-1]") as HTMLButtonElement).click();
    });
    await settle();

    expect(broker.request).toHaveBeenCalledWith("notes.save", {
      note_id: "note-1",
      project_id: "proj-1",
      title: "Launch plan revised",
      body: "Updated body",
    });
    expect(container.querySelector("[data-testid=note-row-note-1]")?.textContent).toContain("Launch plan revised");

    await act(async () => {
      (container.querySelector("[data-testid=note-delete-note-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith("notes.delete", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=note-delete-confirm-note-1]") as HTMLButtonElement).click();
    });
    await settle();

    expect(broker.request).toHaveBeenCalledWith("notes.delete", {
      note_id: "note-1",
      project_id: "proj-1",
      approved: true,
    });
    expect(container.querySelector("[data-testid=note-row-note-1]")).toBeNull();

    await act(async () => {
      setNativeValue(projectSelect, "proj-2");
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("notes.list", { project_id: "proj-2" });
    expect(container.textContent).toContain("No notes in this workspace yet.");
    expect(container.textContent).toContain("No snapshots for this workspace yet.");
  });

  it("shows honest loading and error states, then retries into loaded content", async () => {
    let resolveProjects!: (value: unknown) => void;
    const projectsPromise = new Promise((resolve) => {
      resolveProjects = resolve;
    });
    let failNotes = true;
    const broker = makeMockBroker(async (method) => {
      if (method === "project.list") return projectsPromise;
      if (method === "settings.get") return { preferences: { snapshots_enabled: false } };
      if (method === "notes.list") {
        if (failNotes) throw new Error("storage unavailable");
        return {
          notes: [{ note_id: "note-1", project_id: "proj-1", title: "Recovered note", body: "Loaded after retry" }],
        };
      }
      if (method === "snapshots.list") return { snapshots: [], retention_limit: 20 };
      return {};
    });

    await act(async () => {
      root.render(<NotesView broker={broker} />);
    });
    expect(container.querySelector("[role=status]")?.textContent).toContain("Loading notes and snapshots");

    await act(async () => {
      resolveProjects({ projects: [{ id: "proj-1", name: "OpenBrowser" }] });
      await projectsPromise;
    });
    await settle();

    const error = container.querySelector("[data-testid=notes-error]");
    expect(error?.getAttribute("role")).toBe("alert");
    expect(error?.textContent).toContain("storage unavailable");
    expect(container.querySelector("[data-testid=notes-retry]")).not.toBeNull();

    failNotes = false;
    await act(async () => {
      (container.querySelector("[data-testid=notes-retry]") as HTMLButtonElement).click();
    });
    await settle();

    expect(container.querySelector("[data-testid=notes-error]")).toBeNull();
    expect(container.querySelector("[data-testid=note-row-note-1]")?.textContent).toContain("Recovered note");
  });

  it("blocks create and restore while disabled, keeps delete available, and confirms snapshot lifecycle actions", async () => {
    const onOpenSettings = vi.fn();
    const snapshots: any[] = [
      {
        snapshot_id: "snap-1",
        project_id: "proj-1",
        label: "Old checkpoint",
        file_count: 1,
        digest_sha256: "1111111111112222",
        created_at_ms: 1,
      },
      {
        snapshot_id: "snap-2",
        project_id: "proj-1",
        label: "Before edit",
        file_count: 2,
        digest_sha256: "2222222222223333",
        created_at_ms: 2,
      },
    ];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.list") return { projects: [{ id: "proj-1", name: "OpenBrowser" }] };
      if (method === "settings.get") return { preferences: { snapshots_enabled: false } };
      if (method === "notes.list") return { notes: [] };
      if (method === "snapshots.list") return { snapshots: [...snapshots], retention_limit: 6 };
      if (method === "snapshots.create") {
        const payload = params as any;
        return {
          snapshot: {
            snapshot_id: "snap-3",
            project_id: payload.project_id,
            label: payload.label,
            file_count: 3,
            digest_sha256: "3333333333334444",
            created_at_ms: 3,
          },
          pruned_snapshot_ids: [],
          retention_limit: 4,
        };
      }
      if (method === "snapshots.restore") return { restored_files: 2 };
      if (method === "snapshots.delete") {
        const payload = params as any;
        const index = snapshots.findIndex((snapshot) => snapshot.snapshot_id === payload.snapshot_id);
        if (index >= 0) snapshots.splice(index, 1);
        return { deleted: true };
      }
      return {};
    });

    await act(async () => {
      root.render(<NotesView broker={broker} onOpenSettings={onOpenSettings} />);
    });
    await settle();

    expect(container.querySelector("[data-testid=snapshot-enabled-notice]")?.textContent).toContain("Snapshots are disabled");
    expect(container.querySelector("[data-testid=notes-snapshot-retention]")?.textContent).toContain("6");
    expect((container.querySelector("[data-testid=snapshot-create]") as HTMLButtonElement).disabled).toBe(true);
    expect((container.querySelector("[data-testid=notes-snapshot-restore-snap-2]") as HTMLButtonElement).disabled).toBe(true);
    expect((container.querySelector("[data-testid=notes-snapshot-delete-snap-1]") as HTMLButtonElement).disabled).toBe(false);

    await act(async () => {
      (container.querySelector("[data-testid=snapshot-open-settings]") as HTMLButtonElement).click();
    });
    expect(onOpenSettings).toHaveBeenCalledTimes(1);

    await act(async () => {
      (container.querySelector("[data-testid=notes-snapshot-delete-snap-1]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.delete", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=notes-snapshot-delete-confirm-snap-1]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("snapshots.delete", {
      snapshot_id: "snap-1",
      project_id: "proj-1",
      approved: true,
    });
    expect(container.querySelector("[data-testid=notes-snapshot-row-snap-1]")).toBeNull();

    await act(async () => {
      broker.fire("settings.updated", { snapshots_enabled: true });
    });
    expect(container.querySelector("[data-testid=snapshot-enabled-notice]")).toBeNull();
    expect((container.querySelector("[data-testid=snapshot-create]") as HTMLButtonElement).disabled).toBe(false);
    expect((container.querySelector("[data-testid=notes-snapshot-restore-snap-2]") as HTMLButtonElement).disabled).toBe(false);

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=snapshot-label]") as HTMLInputElement, "Before deploy");
    });
    await act(async () => {
      (container.querySelector("[data-testid=snapshot-create]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("snapshots.create", {
      project_id: "proj-1",
      label: "Before deploy",
    });
    expect(container.querySelector("[data-testid=notes-snapshot-row-snap-3]")?.textContent).toContain("Before deploy");
    expect(container.querySelector("[data-testid=notes-snapshot-retention]")?.textContent).toContain("4");

    await act(async () => {
      (container.querySelector("[data-testid=notes-snapshot-restore-snap-2]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.restore", expect.anything());
    await act(async () => {
      (container.querySelector("[data-testid=notes-snapshot-restore-confirm-snap-2]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("snapshots.restore", {
      snapshot_id: "snap-2",
      project_id: "proj-1",
      approved: true,
    });
    expect(container.querySelector("[data-testid=notes-snapshot-row-snap-2]")).not.toBeNull();

    await act(async () => {
      (container.querySelector("[data-testid=notes-snapshot-delete-snap-2]") as HTMLButtonElement).click();
    });
    expect(broker.request).not.toHaveBeenCalledWith(
      "snapshots.delete",
      expect.objectContaining({ snapshot_id: "snap-2" }),
    );
    await act(async () => {
      (container.querySelector("[data-testid=notes-snapshot-delete-confirm-snap-2]") as HTMLButtonElement).click();
    });
    await settle();
    expect(broker.request).toHaveBeenCalledWith("snapshots.delete", {
      snapshot_id: "snap-2",
      project_id: "proj-1",
      approved: true,
    });
    expect(container.querySelector("[data-testid=notes-snapshot-row-snap-2]")).toBeNull();
  });

  it("keeps one mutation in flight, locks the workspace select, and clears busy after the save settles", async () => {
    let resolveSave!: (value: unknown) => void;
    const savePromise = new Promise((resolve) => {
      resolveSave = resolve;
    });
    const listCalls: Array<Record<string, unknown> | undefined> = [];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.list") {
        return {
          projects: [
            { id: "proj-1", name: "OpenBrowser" },
            { id: "proj-2", name: "Second workspace" },
          ],
        };
      }
      if (method === "settings.get") return { preferences: { snapshots_enabled: true } };
      if (method === "notes.list") {
        listCalls.push(params);
        return {
          notes: [
            { note_id: "note-1", project_id: "proj-1", title: "Existing note", body: "Body" },
          ],
        };
      }
      if (method === "snapshots.list") {
        return {
          snapshots: [
            {
              snapshot_id: "snap-1",
              project_id: "proj-1",
              label: "Before edit",
              file_count: 1,
              digest_sha256: "1111111111112222",
            },
          ],
          retention_limit: 20,
        };
      }
      if (method === "notes.save") return savePromise;
      if (method === "snapshots.delete") return { deleted: true };
      return {};
    });

    await act(async () => {
      root.render(<NotesView broker={broker} onOpenSettings={vi.fn()} />);
    });
    await settle();

    await act(async () => {
      setNativeValue(container.querySelector("[data-testid=notes-new-title]") as HTMLInputElement, "Single flight");
    });
    await act(async () => {
      (container.querySelector("[data-testid=notes-snapshot-delete-snap-1]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=notes-snapshot-delete-confirm-snap-1]")).not.toBeNull();

    await act(async () => {
      (container.querySelector("[data-testid=notes-save]") as HTMLButtonElement).click();
    });
    await act(async () => {
      (container.querySelector("[data-testid=notes-save]") as HTMLButtonElement).click();
      (container.querySelector("[data-testid=notes-snapshot-delete-confirm-snap-1]") as HTMLButtonElement).click();
    });

    const pendingSave = container.querySelector("[data-testid=notes-save]") as HTMLButtonElement;
    const pendingSelect = container.querySelector("[data-testid=notes-project-select]") as HTMLSelectElement;
    const pendingView = container.querySelector("[data-testid=notes-view]") as HTMLDivElement;
    expect(broker.request.mock.calls.filter(([method]) => method === "notes.save")).toHaveLength(1);
    expect(broker.request).not.toHaveBeenCalledWith("snapshots.delete", expect.anything());
    expect(pendingSave.disabled).toBe(true);
    expect(pendingSave.getAttribute("aria-busy")).toBe("true");
    expect(pendingSave.querySelector(".spinner")).not.toBeNull();
    expect(pendingView.getAttribute("aria-busy")).toBe("true");
    expect(pendingSelect.disabled).toBe(true);
    expect((container.querySelector("[data-testid=notes-snapshot-delete-confirm-snap-1]") as HTMLButtonElement).disabled).toBe(true);
    expect((container.querySelector("[data-testid=snapshot-create]") as HTMLButtonElement).disabled).toBe(true);
    expect((container.querySelector("[data-testid=note-edit-note-1]") as HTMLButtonElement).disabled).toBe(true);

    await act(async () => {
      setNativeValue(pendingSelect, "proj-2");
    });
    expect(pendingSelect.value).toBe("proj-1");
    expect(listCalls.filter((params) => params?.project_id === "proj-2")).toHaveLength(0);

    await act(async () => {
      resolveSave({
        note: {
          note_id: "note-2",
          project_id: "proj-1",
          title: "Single flight",
          body: "",
        },
      });
      await savePromise;
    });
    await settle();

    const settledSave = container.querySelector("[data-testid=notes-save]") as HTMLButtonElement;
    expect(settledSave.disabled).toBe(false);
    expect(settledSave.hasAttribute("aria-busy")).toBe(false);
    expect(settledSave.querySelector(".spinner")).toBeNull();
    expect((container.querySelector("[data-testid=notes-view]") as HTMLDivElement).hasAttribute("aria-busy")).toBe(false);
    expect((container.querySelector("[data-testid=notes-project-select]") as HTMLSelectElement).disabled).toBe(false);
    expect((container.querySelector("[data-testid=snapshot-create]") as HTMLButtonElement).disabled).toBe(false);
    expect(container.querySelector("[data-testid=note-row-note-2]")?.textContent).toContain("Single flight");
  });
});
