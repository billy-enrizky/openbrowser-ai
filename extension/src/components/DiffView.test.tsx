import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { DiffView, pairLines, parseDiff } from "./DiffView";

const DIFF = `diff --git a/docs/a b.md b/docs/a b.md
index 1..2 100644
--- a/docs/a b.md
+++ b/docs/a b.md
@@ -1,3 +1,3 @@
 title
-old one
--- old two
+new one
 end
@@ -10 +10,2 @@ part
 ten
+eleven
\\ No newline at end of file
diff --git a/gone.txt b/gone.txt
deleted file mode 100644
--- a/gone.txt
+++ /dev/null
@@ -1 +0,0 @@
-bye
diff --git a/pic.png b/pic.png
new file mode 100644
Binary files /dev/null and b/pic.png differ
`;

describe("DiffView", () => {
  it("reads files, counts and line numbers, also when a line looks like a header", () => {
    const [first, gone, picture] = parseDiff(DIFF);
    expect(first).toMatchObject({ name: "docs/a b.md", added: 2, removed: 2 });
    expect(first.lines.map((line) => [line.kind, line.before, line.after, line.text])).toEqual([
      ["same", 1, 1, "title"],
      ["remove", 2, null, "old one"],
      ["remove", 3, null, "-- old two"],
      ["add", null, 2, "new one"],
      ["same", 4, 3, "end"],
      ["gap", null, null, ""],
      ["same", 10, 10, "ten"],
      ["add", null, 11, "eleven"],
    ]);
    expect(gone).toMatchObject({ name: "gone.txt", note: "Deleted", removed: 1 });
    expect(picture).toMatchObject({ name: "pic.png", note: "Not a text file", lines: [] });
  });

  it("puts what was removed next to what was added", () => {
    const pairs = pairLines(parseDiff(DIFF)[0].lines).map(([left, right]) => [left?.text ?? null, right?.text ?? null]);
    expect(pairs.slice(0, 4)).toEqual([["title", "title"], ["old one", "new one"], ["-- old two", null], ["end", "end"]]);
  });

  it("follows the choices in Settings", () => {
    expect(renderToStaticMarkup(<DiffView text={DIFF} layout="split" wrap={false} />)).toContain('data-layout="split" data-wrap="false"');
    expect(renderToStaticMarkup(<DiffView text={DIFF} layout="unified" wrap />)).toContain('data-layout="unified" data-wrap="true"');
  });
});
