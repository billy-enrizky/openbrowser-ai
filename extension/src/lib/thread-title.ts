import { projectDisplayLabel } from "./project-label";

/** The broker keeps at most this many characters of a thread title. */
export const THREAD_TITLE_LIMIT = 200;

/** A first message longer than this is cut at a word and ended with an ellipsis. */
const AUTO_TITLE_LIMIT = 48;

/**
 * The name OpenBrowser gives a brand new thread: "<project> thread", or
 * "<slug> · <project> thread" for a worktree, or "New thread" without a project.
 * A title that still matches one of these was never chosen by the person.
 */
export function isGeneratedThreadTitle(title: string, project: string | null | undefined): boolean {
  const text = title.trim();
  if (!text || text === "New thread") return true;
  const name = projectDisplayLabel(project);
  if (name === "No project") return false;
  return text === `${name} thread` || text.endsWith(` · ${name} thread`);
}

/** One short line taken from the first message, or an empty text when it has no words. */
export function titleFromPrompt(prompt: string): string {
  const line = prompt
    .replace(/```[\s\S]*?```/g, " ")
    .split(/\r?\n/)
    .map((part) => part.trim())
    .find(Boolean);
  if (!line) return "";
  const flat = line.replace(/^[#>*\-\s]+/, "").replace(/\s+/g, " ").trim();
  if (!flat) return "";
  const first = flat[0]!.toUpperCase() + flat.slice(1);
  if (first.length <= AUTO_TITLE_LIMIT) return first.replace(/[.:;,\s]+$/, "");
  const cut = first.slice(0, AUTO_TITLE_LIMIT);
  const space = cut.lastIndexOf(" ");
  const head = space > AUTO_TITLE_LIMIT / 2 ? cut.slice(0, space) : cut;
  return `${head.replace(/[.:;,\s]+$/, "")}...`;
}

/** The text a rename would save, or null when nothing changes or the text is empty. */
export function cleanRename(next: string, current: string): string | null {
  const text = next.replace(/\s+/g, " ").trim().slice(0, THREAD_TITLE_LIMIT);
  if (!text || text === current.trim()) return null;
  return text;
}
