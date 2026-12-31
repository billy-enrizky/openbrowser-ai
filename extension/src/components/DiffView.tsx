import { useMemo } from "react";

export interface DiffLine {
  kind: "add" | "remove" | "same" | "gap";
  before: number | null;
  after: number | null;
  text: string;
}

export interface DiffFile {
  name: string;
  /** Set when the file only moved, is new, is gone, or holds no text. */
  note: string | null;
  added: number;
  removed: number;
  lines: DiffLine[];
}

const NOTES: [RegExp, string][] = [
  [/^new file mode/, "New file"],
  [/^deleted file mode/, "Deleted"],
  [/^rename from /, "Renamed"],
  [/^Binary files /, "Not a text file"],
];

function pathOf(raw: string): string {
  const path = raw.trim().replace(/^"(.*)"$/, "$1");
  return path.replace(/^[abciow]\//, "");
}

/** Reads the output of `git diff` into files and numbered lines. */
export function parseDiff(text: string): DiffFile[] {
  const files: DiffFile[] = [];
  let file: DiffFile | null = null;
  let before = 0;
  let after = 0;
  let inside = false;
  for (const raw of text.replace(/\n$/, "").split("\n")) {
    if (raw.startsWith("diff --git ")) {
      const names = raw.slice(11);
      file = { name: pathOf(names.slice(names.length / 2)), note: null, added: 0, removed: 0, lines: [] };
      files.push(file);
      inside = false;
      continue;
    }
    if (!file) continue;
    const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(raw);
    if (hunk) {
      if (file.lines.length > 0) file.lines.push({ kind: "gap", before: null, after: null, text: "" });
      before = Number(hunk[1]);
      after = Number(hunk[2]);
      inside = true;
      continue;
    }
    if (!inside) {
      if (raw.startsWith("+++ ") && !raw.startsWith("+++ /dev/null")) file.name = pathOf(raw.slice(4));
      file.note = NOTES.find(([pattern]) => pattern.test(raw))?.[1] ?? file.note;
      continue;
    }
    if (raw.startsWith("\\")) continue;
    if (raw.startsWith("+")) {
      file.lines.push({ kind: "add", before: null, after: after++, text: raw.slice(1) });
      file.added += 1;
    } else if (raw.startsWith("-")) {
      file.lines.push({ kind: "remove", before: before++, after: null, text: raw.slice(1) });
      file.removed += 1;
    } else {
      file.lines.push({ kind: "same", before: before++, after: after++, text: raw.slice(1) });
    }
  }
  return files;
}

/** Puts a removed line next to the added line that takes its place. */
export function pairLines(lines: DiffLine[]): [DiffLine | null, DiffLine | null][] {
  const pairs: [DiffLine | null, DiffLine | null][] = [];
  let open = 0;
  for (const line of lines) {
    if (line.kind === "remove") {
      pairs.push([line, null]);
      open += 1;
    } else if (line.kind === "add") {
      if (open > 0) pairs[pairs.length - open--][1] = line;
      else pairs.push([null, line]);
    } else {
      open = 0;
      pairs.push([line, line]);
    }
  }
  return pairs;
}

const SIGN = { add: "+", remove: "-", same: "", gap: "" } as const;

function Cell({ line, side }: { line: DiffLine | null; side: "before" | "after" }) {
  return (
    <>
      <span className="diff-number" data-kind={line?.kind ?? "none"}>{line?.[side] ?? ""}</span>
      <code className="diff-text" data-kind={line?.kind ?? "none"}>{line?.text ?? ""}</code>
    </>
  );
}

/** The changes of each file, in one column or side by side. */
export function DiffView({ text, layout, wrap }: { text: string; layout: "unified" | "split"; wrap: boolean }) {
  const files = useMemo(() => parseDiff(text), [text]);
  return (
    <div className="diff" data-testid="diff-view" data-layout={layout} data-wrap={wrap}>
      {files.map((file) => (
        <details key={file.name} open={files.length <= 20} className="diff-file" data-testid="diff-file">
          <summary>
            <span className="diff-name">{file.name}</span>
            {file.note ? <span className="muted">{file.note}</span> : null}
            <span className="diff-added" aria-label={`${file.added} added`}>+{file.added}</span>
            <span className="diff-removed" aria-label={`${file.removed} removed`}>-{file.removed}</span>
          </summary>
          <div className="diff-lines">
            {layout === "split"
              ? pairLines(file.lines).map(([left, right], index) => (
                  <div key={index} className="diff-row" data-kind={left?.kind === "gap" ? "gap" : undefined}>
                    <Cell line={left} side="before" />
                    <Cell line={right} side="after" />
                  </div>
                ))
              : file.lines.map((line, index) => (
                  <div key={index} className="diff-row" data-kind={line.kind}>
                    <span className="diff-number">{line.after ?? line.before ?? ""}</span>
                    <span className="diff-sign" aria-hidden="true">{SIGN[line.kind]}</span>
                    <code className="diff-text">{line.text}</code>
                  </div>
                ))}
          </div>
        </details>
      ))}
    </div>
  );
}
