import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { toast } from "sonner";
import { BrokerError, type BrokerClient } from "../lib/protocol";
import type { Project } from "../lib/workspace-types";
import { FilesPanel } from "./RightInspector";

vi.mock("sonner", () => ({
  toast: { success: vi.fn(), error: vi.fn() },
}));

const project: Project = {
  id: "project-1",
  path: "/workspace/openbrowser",
  name: "OpenBrowser",
  branch: "main",
  head: "abc123",
  dirty: false,
  changed_files: 0,
  is_default: true,
};

function byteLength(value: string): number {
  return new TextEncoder().encode(value).byteLength;
}

const initialContent = "hello";
const initialSha = "sha-initial-111";
const readmeEntry = { name: "README.md", path: "README.md", type: "file", bytes: byteLength(initialContent) };

function readPayload(content: string, sha256: string) {
  return {
    project_id: project.id,
    path: "README.md",
    content,
    sha256,
    bytes: byteLength(content),
    binary: false,
  };
}

type MockBroker = BrokerClient & {
  request: ReturnType<typeof vi.fn>;
};

function makeMockBroker(handler: (method: string, params?: Record<string, unknown>) => Promise<any>): MockBroker {
  return {
    status: "connected",
    request: vi.fn(handler),
    requestWithOperation: vi.fn(async (method: string, _key: string, params?: Record<string, unknown>) => handler(method, params)),
    onEvent: vi.fn(() => () => undefined),
  } as unknown as MockBroker;
}

function setNativeValue(el: HTMLTextAreaElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set;
  setter?.call(el, value);
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

async function settle(ms = 10) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

describe("FilesPanel inline editor approval and recovery", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    vi.spyOn(window, "confirm").mockReturnValue(true);
    vi.mocked(toast.success).mockClear();
    vi.mocked(toast.error).mockClear();
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  async function renderFiles(broker: MockBroker) {
    await act(async () => {
      root.render(<FilesPanel broker={broker} project={project} />);
    });
    await settle();
  }

  async function openReadme() {
    const row = container.querySelector<HTMLButtonElement>('button.file-row[title="README.md"]');
    expect(row).not.toBeNull();
    await act(async () => {
      row!.click();
    });
    await settle();
    expect(container.querySelector(".editor-path")?.textContent).toBe("README.md");
  }

  async function startEditing(content: string) {
    const toggle = container.querySelector<HTMLButtonElement>("[data-testid=file-edit-toggle]");
    expect(toggle?.textContent).toBe("Edit");
    await act(async () => {
      toggle!.click();
    });
    expect(container.querySelector("[data-testid=file-edit-toggle]")?.textContent).toBe("Cancel");
    expect(container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")?.disabled).toBe(true);
    const textarea = container.querySelector<HTMLTextAreaElement>("[data-testid=file-editor-textarea]");
    expect(textarea).not.toBeNull();
    await act(async () => {
      setNativeValue(textarea!, content);
    });
  }

  /** One click on Save writes. There is no card to confirm. */
  async function clickSave() {
    const save = container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]");
    expect(save).not.toBeNull();
    expect(save!.disabled).toBe(false);
    await act(async () => {
      save!.click();
    });
    await settle();
  }

  it("writes nothing while the person types, and Save asks nothing more", async () => {
    const broker = makeMockBroker(async (method) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry] };
      if (method === "project.read") return readPayload(initialContent, initialSha);
      if (method === "project.write") return { sha256: "sha-after", bytes: byteLength("local draft"), state: "saved" };
      return {};
    });

    await renderFiles(broker);
    await openReadme();
    await startEditing("local draft");

    expect(container.querySelector("[data-testid=file-editor-dirty]")?.textContent).toContain("Unsaved changes");
    expect(container.querySelector("[data-testid=file-editor-save]")?.textContent).toBe("Save");
    expect(container.querySelector("[data-testid=file-editor-approval]")).toBeNull();
    expect(broker.request.mock.calls.filter(([method]) => method === "project.write")).toHaveLength(0);

    await clickSave();
    expect(container.querySelector("[data-testid=file-editor-approval]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-approve-save]")).toBeNull();
    expect(broker.request.mock.calls.filter(([method]) => method === "project.write")).toHaveLength(1);
    expect(window.confirm).not.toHaveBeenCalled();
  });

  it("sends one write when Save is pressed twice while the first write is still running", async () => {
    let release: (() => void) | null = null;
    const broker = makeMockBroker(async (method) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry] };
      if (method === "project.read") return readPayload(initialContent, initialSha);
      if (method === "project.write") {
        await new Promise<void>((resolve) => {
          release = resolve;
        });
        return { sha256: "sha-after", bytes: byteLength("slow draft"), state: "saved" };
      }
      return {};
    });

    await renderFiles(broker);
    await openReadme();
    await startEditing("slow draft");
    const save = container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")!;
    await act(async () => {
      save.click();
    });
    expect(container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")?.disabled).toBe(true);
    await act(async () => {
      container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")!.click();
    });
    expect(broker.request.mock.calls.filter(([method]) => method === "project.write")).toHaveLength(1);
    await act(async () => {
      release?.();
    });
    await settle();
    expect(broker.request.mock.calls.filter(([method]) => method === "project.write")).toHaveLength(1);
  });

  it("save sends the typed intent and refreshes digest plus read-only preview", async () => {
    const updatedContent = "approved content\n";
    const updatedSha = "sha-saved-222";
    const broker = makeMockBroker(async (method) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry] };
      if (method === "project.read") return readPayload(initialContent, initialSha);
      if (method === "project.write") return { sha256: updatedSha, bytes: byteLength(updatedContent), state: "saved" };
      return {};
    });

    await renderFiles(broker);
    await openReadme();
    await startEditing(updatedContent);
    expect(container.querySelector("[data-testid=file-editor-dirty]")).not.toBeNull();
    await clickSave();

    expect(broker.request).toHaveBeenCalledWith("project.write", {
      project_id: project.id,
      root: project.path,
      path: "README.md",
      content: updatedContent,
      base_sha256: initialSha,
      approved: true,
    });
    expect(container.querySelector("[data-testid=file-editor-textarea]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-approval]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-conflict]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-error]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-dirty]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-preview]")?.textContent).toBe(updatedContent);
    // The digest still guards the next save (base_sha256 above), but it is not shown to the person.
    expect(container.querySelector("[data-testid=file-editor-digest]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-bytes]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor]")?.textContent).not.toMatch(/SHA-256|\d+ B\b/);
    expect(container.querySelector("[data-testid=file-edit-toggle]")?.textContent).toBe("Edit");
    expect(container.querySelector("[data-testid=file-editor-footer]")?.textContent).toBe("Select Edit, New file, or Delete.");
    expect(toast.success).toHaveBeenCalledWith("Saved README.md");
    expect(window.confirm).not.toHaveBeenCalled();
  });

  it("preserves edits on a stale base, reloads from disk, then retries with the refreshed base sha", async () => {
    let diskContent = initialContent;
    let diskSha = initialSha;
    let readCount = 0;
    const writePayloads: Array<Record<string, unknown>> = [];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry] };
      if (method === "project.read") {
        readCount += 1;
        return readPayload(diskContent, diskSha);
      }
      if (method === "project.write") {
        const payload = params as Record<string, unknown>;
        writePayloads.push(payload);
        if (writePayloads.length === 1) {
          diskContent = "external disk content";
          diskSha = "sha-refreshed-333";
          throw new BrokerError({
            message: `overwrite_external_edit: file changed externally (expected ${String(payload.base_sha256)}, actual ${diskSha})`,
            code: "invalid_request",
            method: "project.write",
            request_id: "req-conflict",
          });
        }
        diskContent = String(payload.content);
        diskSha = "sha-merged-444";
        return { sha256: diskSha, bytes: byteLength(diskContent), state: "saved" };
      }
      return {};
    });

    await renderFiles(broker);
    await openReadme();
    await startEditing("local draft");
    await clickSave();

    expect(writePayloads).toHaveLength(1);
    expect(writePayloads[0]?.base_sha256).toBe(initialSha);
    const conflict = container.querySelector<HTMLElement>("[data-testid=file-editor-conflict]");
    expect(conflict).not.toBeNull();
    expect(conflict?.getAttribute("role")).toBe("alert");
    expect(conflict?.textContent).toContain("preserved");
    expect(conflict?.textContent).toContain("reload");
    expect(container.querySelector("[data-testid=file-editor-error]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-approval]")).toBeNull();
    expect(container.querySelector<HTMLTextAreaElement>("[data-testid=file-editor-textarea]")?.value).toBe("local draft");
    expect(container.querySelector("[data-testid=file-editor-dirty]")).not.toBeNull();
    expect(container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")?.disabled).toBe(true);
    expect(container.querySelector("[data-testid=file-editor-footer]")?.textContent).toBe("Reload from disk before saving or deleting again.");
    expect(document.activeElement).toBe(container.querySelector("[data-testid=file-editor-reload]"));

    const reloadButton = container.querySelector<HTMLButtonElement>("[data-testid=file-editor-reload]");
    await act(async () => {
      reloadButton!.click();
    });
    await settle();

    expect(readCount).toBe(2);
    expect(broker.request).toHaveBeenCalledWith("project.read", {
      project_id: project.id,
      root: project.path,
      path: "README.md",
    });
    expect(writePayloads).toHaveLength(1);
    expect(container.querySelector("[data-testid=file-editor-conflict]")).toBeNull();
    const refreshedTextarea = container.querySelector<HTMLTextAreaElement>("[data-testid=file-editor-textarea]");
    expect(refreshedTextarea?.value).toBe("external disk content");
    expect(container.querySelector("[data-testid=file-editor-dirty]")).toBeNull();
    expect(container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")?.disabled).toBe(true);
    expect(container.querySelector("[data-testid=file-editor-footer]")?.textContent).toBe("Editing. Save writes the file.");

    await act(async () => {
      setNativeValue(refreshedTextarea!, "merged content");
    });
    await clickSave();

    expect(writePayloads).toHaveLength(2);
    expect(writePayloads[1]).toEqual({
      project_id: project.id,
      root: project.path,
      path: "README.md",
      content: "merged content",
      base_sha256: "sha-refreshed-333",
      approved: true,
    });
    expect(container.querySelector("[data-testid=file-editor-preview]")?.textContent).toBe("merged content");
    expect(container.querySelector("[data-testid=file-editor-digest]")).toBeNull();
    expect(window.confirm).not.toHaveBeenCalled();
  });

  it("clears editing state when navigating back and selecting another file", async () => {
    const notesEntry = { name: "NOTES.md", path: "NOTES.md", type: "file", bytes: byteLength("notes") };
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry, notesEntry] };
      if (method === "project.read") {
        const path = String(params?.path ?? "");
        const content = path === "NOTES.md" ? "notes" : initialContent;
        return {
          project_id: project.id,
          path,
          content,
          sha256: path === "NOTES.md" ? "sha-notes" : initialSha,
          bytes: byteLength(content),
          binary: false,
        };
      }
      return {};
    });

    await renderFiles(broker);
    await openReadme();
    await startEditing("local draft");

    await act(async () => {
      (container.querySelector("button[aria-label='Back to files']") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=file-editor-approval]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor]")).toBeNull();

    const notesRow = container.querySelector<HTMLButtonElement>('button.file-row[title="NOTES.md"]');
    expect(notesRow).not.toBeNull();
    await act(async () => {
      notesRow!.click();
    });
    await settle();

    expect(container.querySelector(".editor-path")?.textContent).toBe("NOTES.md");
    expect(container.querySelector("[data-testid=file-edit-toggle]")?.textContent).toBe("Edit");
    expect(container.querySelector("[data-testid=file-editor-approval]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-conflict]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-error]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-textarea]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-footer]")?.textContent).toBe("Select Edit, New file, or Delete.");

    await act(async () => {
      (container.querySelector("[data-testid=file-edit-toggle]") as HTMLButtonElement).click();
    });
    const textarea = container.querySelector<HTMLTextAreaElement>("[data-testid=file-editor-textarea]");
    expect(textarea?.value).toBe("notes");
    await act(async () => {
      setNativeValue(textarea!, "notes changed");
    });
    expect(container.querySelector("[data-testid=file-editor-dirty]")).not.toBeNull();
    await act(async () => {
      (container.querySelector("[data-testid=file-edit-toggle]") as HTMLButtonElement).click();
    });
    expect(container.querySelector("[data-testid=file-editor-textarea]")).toBeNull();
    expect(container.querySelector("[data-testid=file-edit-toggle]")?.textContent).toBe("Edit");
    expect(container.querySelector("[data-testid=file-editor-footer]")?.textContent).toBe("Select Edit, New file, or Delete.");
    expect(window.confirm).not.toHaveBeenCalled();
  });

  it.each([
    {
      name: "path traversal refusal",
      raw: "path_traversal_save: resolved path escapes the project root",
      shown: "That path leaves the project folder. Pick a file inside the project.",
      makeError: () => new Error("path_traversal_save: resolved path escapes the project root"),
    },
    {
      name: "secret refusal",
      raw: "permission_denied: refusing to write secret-named file via editor",
      shown: "OpenBrowser does not save files that hold keys or passwords, such as .env.",
      makeError: () =>
        new BrokerError({
          message: "permission_denied: refusing to write secret-named file via editor",
          code: "permission_denied",
          method: "project.write",
          request_id: "req-secret",
        }),
    },
    {
      name: "refusal to create a secret file",
      raw: "permission_denied: refusing to create secret-named file via editor",
      shown: "OpenBrowser does not save files that hold keys or passwords, such as .env.",
      makeError: () => new Error("permission_denied: refusing to create secret-named file via editor"),
    },
    {
      name: "refusal to leave the project folder",
      raw: "permission_denied: path escapes project root",
      shown: "That path leaves the project folder. Pick a file inside the project.",
      makeError: () => new Error("permission_denied: path escapes project root"),
    },
  ])("shows $name inline in plain words without discarding the edited text", async ({ raw, shown, makeError }) => {
    const broker = makeMockBroker(async (method) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry] };
      if (method === "project.read") return readPayload(initialContent, initialSha);
      if (method === "project.write") throw makeError();
      return {};
    });

    await renderFiles(broker);
    await openReadme();
    await startEditing("keep this draft");
    await clickSave();

    const errorPanel = container.querySelector<HTMLElement>("[data-testid=file-editor-error]");
    expect(errorPanel).not.toBeNull();
    expect(errorPanel?.getAttribute("role")).toBe("alert");
    expect(errorPanel?.textContent).toContain(shown);
    expect(errorPanel?.textContent).not.toContain(raw);
    expect(errorPanel?.textContent).not.toMatch(/[a-z]+_[a-z_]+:/);
    expect(container.querySelector("[data-testid=file-editor-conflict]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-approval]")).toBeNull();
    expect(container.querySelector<HTMLTextAreaElement>("[data-testid=file-editor-textarea]")?.value).toBe("keep this draft");
    expect(container.querySelector("[data-testid=file-editor-dirty]")).not.toBeNull();
    expect(container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")?.disabled).toBe(false);
    expect(container.querySelector("[data-testid=file-editor-footer]")?.textContent).toBe("Editing. Save writes the file.");
    expect(toast.error).not.toHaveBeenCalled();
    expect(window.confirm).not.toHaveBeenCalled();
  });

  it("does not offer editing when the broker hides a key in the file", async () => {
    const hidden = { ...readPayload("key = [REDACTED_API_KEY]", initialSha), hidden_keys: true };
    const broker = makeMockBroker(async (method) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry] };
      if (method === "project.read") return hidden;
      if (method === "project.write") throw new Error("unexpected project.write");
      return {};
    });

    await renderFiles(broker);
    await openReadme();

    expect(container.querySelector("[data-testid=file-edit-toggle]")).toBeNull();
    expect(container.querySelector("[data-testid=file-editor-hidden-keys]")?.textContent).toBe(
      "This file holds a key. OpenBrowser hides it, so the file cannot be changed here.",
    );
    expect(container.querySelector("[data-testid=file-editor-preview]")?.textContent).toBe("key = [REDACTED_API_KEY]");
  });

  it("scopes files, read, and write RPCs to the selected worktree and shows its context", async () => {
    const worktreeProject: Project = {
      ...project,
      worktrees: [
        {
          id: "wt-files",
          slug: "files-wt",
          path: "/workspace/openbrowser/.worktrees/files-wt",
          branch: "agent/files-wt",
          owned: true,
          pushed: false,
          pr_url: null,
          created_at_ms: 1,
          available: true,
          dirty: true,
          changed_files: 1,
        },
      ],
    };
    const broker = makeMockBroker(async (method) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry], worktree_id: "wt-files" };
      if (method === "project.read") return readPayload(initialContent, initialSha);
      if (method === "project.write") {
        return { sha256: "sha-wt", bytes: byteLength("worktree content"), state: "saved", worktree_id: "wt-files" };
      }
      return {};
    });
    await act(async () => {
      root.render(<FilesPanel broker={broker} project={worktreeProject} worktreeId="wt-files" />);
    });
    await settle();
    expect(container.querySelector("[data-testid=files-worktree-context]")?.textContent).toContain("files-wt");
    await openReadme();
    await startEditing("worktree content");
    await clickSave();
    expect(broker.request).toHaveBeenCalledWith("project.files", expect.objectContaining({ worktree_id: "wt-files" }));
    expect(broker.request).toHaveBeenCalledWith("project.read", expect.objectContaining({ worktree_id: "wt-files" }));
    expect(broker.request).toHaveBeenCalledWith("project.write", {
      project_id: project.id,
      root: project.path,
      worktree_id: "wt-files",
      path: "README.md",
      content: "worktree content",
      base_sha256: initialSha,
      approved: true,
    });
  });
  it("shows a spinner on the file row while the file is loading", async () => {
    let release: () => void = () => undefined;
    const pending = new Promise<Record<string, unknown>>((resolve) => {
      release = () => resolve(readPayload(initialContent, initialSha));
    });
    const broker = makeMockBroker(async (method) => {
      if (method === "project.files") return { path: "", entries: [readmeEntry] };
      if (method === "project.read") return pending;
      return {};
    });
    await renderFiles(broker);
    const row = container.querySelector<HTMLButtonElement>('button.file-row[title="README.md"]');
    expect(row).not.toBeNull();
    await act(async () => {
      row!.click();
    });
    const busyRow = container.querySelector<HTMLButtonElement>('button.file-row[title="README.md"]');
    expect(busyRow?.disabled).toBe(true);
    expect(busyRow?.getAttribute("aria-busy")).toBe("true");
    expect(busyRow?.querySelector(".spinner")).not.toBeNull();
    expect(container.querySelector("[data-testid=file-loading]")).not.toBeNull();

    await act(async () => {
      release();
      await pending;
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
    expect(container.querySelector(".editor-path")?.textContent).toBe("README.md");
    expect(container.querySelector("[data-testid=file-loading]")).toBeNull();
  });

  it("creates a new file through the approval flow and refreshes the listing", async () => {
    let entries = [readmeEntry];
    const broker = makeMockBroker(async (method, params) => {
      if (method === "project.files") return { path: "", entries: [...entries] };
      if (method === "project.create") {
        entries = [...entries, { name: "NOTES.md", path: "NOTES.md", type: "file", bytes: byteLength(String(params?.content ?? "")) }];
        return { sha256: "sha-created", bytes: byteLength("new note"), state: "created" };
      }
      if (method === "project.write") throw new Error("unexpected project.write");
      return {};
    });

    await renderFiles(broker);
    const newButton = container.querySelector<HTMLButtonElement>("[data-testid=file-new]");
    expect(newButton).not.toBeNull();
    await act(async () => {
      newButton!.click();
    });
    expect(container.querySelector("[data-testid=file-create-form]")).not.toBeNull();
    expect(document.activeElement).toBe(container.querySelector("[data-testid=file-new-path]"));

    const pathInput = container.querySelector<HTMLInputElement>("[data-testid=file-new-path]")!;
    const inputSetter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    await act(async () => {
      inputSetter?.call(pathInput, "NOTES.md");
      pathInput.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => {
      container.querySelector<HTMLButtonElement>("[data-testid=file-new-open]")!.click();
    });
    expect(container.querySelector(".editor-path")?.textContent).toBe("NOTES.md");
    expect(container.querySelector("[data-testid=file-editor-new]")).not.toBeNull();
    expect(container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")?.textContent).toBe("Create");

    const textarea = container.querySelector<HTMLTextAreaElement>("[data-testid=file-editor-textarea]")!;
    await act(async () => {
      setNativeValue(textarea, "new note");
    });
    const save = container.querySelector<HTMLButtonElement>("[data-testid=file-editor-save]")!;
    expect(save.disabled).toBe(false);
    expect(broker.request.mock.calls.filter(([method]) => method === "project.create")).toHaveLength(0);
    await act(async () => {
      save.click();
    });
    await settle();
    expect(container.querySelector("[data-testid=file-editor-approval]")).toBeNull();

    const createCall = broker.request.mock.calls.find(([method]) => method === "project.create");
    expect(createCall?.[1]).toEqual({
      project_id: project.id,
      root: project.path,
      path: "NOTES.md",
      content: "new note",
      approved: true,
    });
    expect(toast.success).toHaveBeenCalledWith("Created NOTES.md");
    expect(container.querySelector("[data-testid=file-editor-textarea]")).toBeNull();
    expect(container.querySelector(".editor-path")?.textContent).toBe("NOTES.md");
    expect(broker.request.mock.calls.filter(([method]) => method === "project.files").length).toBeGreaterThan(1);
  });

  it("deletes a file after explicit approval and refuses silent deletion when cancelled", async () => {
    let entries = [readmeEntry];
    const broker = makeMockBroker(async (method) => {
      if (method === "project.files") return { path: "", entries: [...entries] };
      if (method === "project.read") return readPayload(initialContent, initialSha);
      if (method === "project.delete") {
        entries = [];
        return { path: "README.md", deleted: true, state: "deleted" };
      }
      return {};
    });

    await renderFiles(broker);
    await openReadme();

    const deleteButton = container.querySelector<HTMLButtonElement>("[data-testid=file-delete]");
    expect(deleteButton).not.toBeNull();
    await act(async () => {
      deleteButton!.click();
    });
    const approval = container.querySelector<HTMLElement>("[data-testid=file-delete-approval]");
    expect(approval).not.toBeNull();
    expect(approval?.textContent).toContain("README.md");
    expect(document.activeElement).toBe(container.querySelector("[data-testid=file-delete-approve]"));
    expect(broker.request.mock.calls.filter(([method]) => method === "project.delete")).toHaveLength(0);

    await act(async () => {
      container.querySelector<HTMLButtonElement>("[data-testid=file-delete-cancel]")!.click();
    });
    expect(container.querySelector("[data-testid=file-delete-approval]")).toBeNull();
    expect(broker.request.mock.calls.filter(([method]) => method === "project.delete")).toHaveLength(0);

    await act(async () => {
      container.querySelector<HTMLButtonElement>("[data-testid=file-delete]")!.click();
    });
    await act(async () => {
      container.querySelector<HTMLButtonElement>("[data-testid=file-delete-approve]")!.click();
    });
    await settle();

    expect(broker.request).toHaveBeenCalledWith("project.delete", {
      project_id: project.id,
      root: project.path,
      path: "README.md",
      base_sha256: initialSha,
      approved: true,
    });
    expect(toast.success).toHaveBeenCalledWith("Deleted README.md");
    expect(container.querySelector("[data-testid=file-editor]")).toBeNull();
    expect(container.querySelector('button.file-row[title="README.md"]')).toBeNull();
    expect(window.confirm).not.toHaveBeenCalled();
  });
});
