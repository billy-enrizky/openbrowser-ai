import { describe, expect, it } from "vitest";
import {
  CHART_LIMITS,
  RICH_LIMITS,
  formatRichValue,
  isRichText,
  parseChartSpec,
  parseInline,
  parseRichText,
  parseUiSpec,
  safeHref,
  tokenizeCode,
} from "./rich-text";

describe("rich text safety bounds", () => {
  it("allows only bounded HTTP and HTTPS links without credentials", () => {
    expect(safeHref("https://example.com/docs?q=1#top")).toBe("https://example.com/docs?q=1#top");
    expect(safeHref("http://localhost:8080/health")).toBe("http://localhost:8080/health");
    expect(safeHref("javascript:alert(1)")).toBeNull();
    expect(safeHref("data:text/html,<script>alert(1)</script>")).toBeNull();
    expect(safeHref("file:///home/user/secret.txt")).toBeNull();
    expect(safeHref("mailto:billy@example.com")).toBeNull();
    expect(safeHref("//example.com/path")).toBeNull();
    expect(safeHref("https://")).toBeNull();
    expect(safeHref("https://user:pass@example.com/path")).toBeNull();
    expect(safeHref("https://user@example.com/path")).toBeNull();
    expect(safeHref("java\nscript:alert(1)")).toBeNull();
    expect(safeHref(`https://example.com/${"a".repeat(2048)}`)).toBeNull();
  });

  it("keeps unsafe links as inert label text", () => {
    const tokens = parseInline("safe [docs](https://example.com) and [bad](javascript:alert(1))");
    expect(tokens.some((token) => token.type === "link" && token.href === "https://example.com/")).toBe(true);
    expect(tokens.some((token) => token.type === "link" && token.href.includes("javascript"))).toBe(false);
    expect(tokens.map((token) => ("text" in token ? token.text : "")).join("")).toContain("bad");
  });

  it("rejects malformed and oversized chart specifications", () => {
    expect(parseChartSpec("not json")).toBeNull();
    expect(parseChartSpec(JSON.stringify({ type: "pie", labels: ["a"], series: [{ name: "s", values: [1] }] }))).toBeNull();
    expect(parseChartSpec(JSON.stringify({ type: "line", stacked: true, labels: ["a"], series: [{ name: "s", values: [1] }] }))).toBeNull();
    expect(parseChartSpec(JSON.stringify({ type: "bar", labels: [], series: [] }))).toBeNull();
    expect(parseChartSpec(JSON.stringify({ type: "bar", labels: ["a"], series: [{ name: "s", values: [Number.NaN] }] }))).toBeNull();
    expect(
      parseChartSpec(
        JSON.stringify({
          type: "bar",
          labels: Array.from({ length: CHART_LIMITS.points + 1 }, (_, index) => `p${index}`),
          series: [{ name: "s", values: [1] }],
        }),
      ),
    ).toBeNull();
    expect(
      parseChartSpec(
        JSON.stringify({
          type: "bar",
          labels: ["a"],
          series: Array.from({ length: CHART_LIMITS.series + 1 }, (_, index) => ({ name: `s${index}`, values: [1] })),
        }),
      ),
    ).toBeNull();
  });

  it("parses bounded chart specifications with up to eight series", () => {
    const spec = parseChartSpec(
      JSON.stringify({
        id: "revenue",
        type: "bar",
        title: "Revenue",
        description: "Quarterly",
        unit: "USD",
        stacked: true,
        labels: ["Q1", "Q2"],
        series: [
          { name: "Core", values: [10, 12] },
          { name: "Cloud", values: [4, 6] },
        ],
      }),
    );
    expect(spec).toEqual({
      id: "revenue",
      kind: "bar",
      title: "Revenue",
      description: "Quarterly",
      unit: "USD",
      stacked: true,
      labels: ["Q1", "Q2"],
      series: [
        { name: "Core", values: [10, 12] },
        { name: "Cloud", values: [4, 6] },
      ],
    });
  });

  it("rejects malformed interactive UI specifications", () => {
    expect(parseUiSpec("not json")).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "unknown" }))).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "cards", cards: [] }))).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "cards", cards: Array.from({ length: RICH_LIMITS.uiCards + 1 }, () => ({ label: "x", value: "1" })) }))).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "checklist", items: [] }))).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "counter", label: "Count", min: 10, max: 0, step: 1 }))).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "slider", label: "Bad", min: 0, max: 100, step: 0 }))).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "slider", label: "Tiny", min: 0, max: 1000, step: 0.01 }))).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "counter", label: "Count", value: 101, min: 0, max: 100, step: 1 }))).toBeNull();
    expect(parseUiSpec(JSON.stringify({ kind: "tabs", tabs: [] }))).toBeNull();
  });

  it("parses every interactive block kind with bounded values", () => {
    const cards = parseUiSpec(JSON.stringify({
      kind: "cards",
      title: "Summary",
      columns: 2,
      cards: [{ label: "Latency", value: 42, detail: "ms", tone: "success" }],
    }));
    expect(cards?.kind).toBe("cards");
    expect(cards?.cards[0]).toMatchObject({ label: "Latency", value: "42", detail: "ms", tone: "success" });

    const checklist = parseUiSpec(JSON.stringify({ kind: "checklist", items: [{ label: "A", checked: true }, { label: "B" }] }));
    expect(checklist?.items).toEqual([{ label: "A", checked: true }, { label: "B", checked: false }]);

    const counter = parseUiSpec(JSON.stringify({ kind: "counter", label: "Retries", value: 2, min: 0, max: 5, step: 1, unit: "tries" }));
    expect(counter).toMatchObject({ kind: "counter", value: 2, min: 0, max: 5, step: 1, unit: "tries" });

    const slider = parseUiSpec(JSON.stringify({ kind: "slider", label: "Budget", value: 25, min: 0, max: 100, step: 5, unit: "%" }));
    expect(slider).toMatchObject({ kind: "slider", value: 25, unit: "%" });

    const tabs = parseUiSpec(JSON.stringify({ kind: "tabs", tabs: [{ label: "One", text: "First" }, { label: "Two", text: "Second" }] }));
    expect(tabs?.tabs).toEqual([{ label: "One", text: "First" }, { label: "Two", text: "Second" }]);
  });
});

describe("rich markdown parsing", () => {
  it("parses headings, paragraphs, quotes, rules, and inline styles", () => {
    const blocks = parseRichText("# Title\n\nA **bold**, *em*, `code`, ==mark== paragraph.\n\n> quoted\n\n---");
    expect(blocks).toEqual([
      { type: "heading", level: 1, text: "Title" },
      { type: "paragraph", text: "A **bold**, *em*, `code`, ==mark== paragraph." },
      { type: "quote", text: "quoted" },
      { type: "rule" },
    ]);
    const inline = parseInline("A **bold**, *em*, `code`, ==mark== paragraph.");
    expect(inline.map((token) => token.type)).toEqual(["text", "strong", "text", "em", "text", "code", "text", "mark", "text"]);
  });

  it("parses nested bullets, numbered sub-numbering, and task items", () => {
    const blocks = parseRichText([
      "2. First numbered",
      "   1. Nested one",
      "   2. Nested two",
      "3. Second numbered",
      "   - Bullet child",
      "     - Deep bullet",
      "     - [x] Done task",
      "     - [ ] Open task",
    ].join("\n"));
    expect(blocks).toHaveLength(1);
    const list = blocks[0];
    expect(list.type).toBe("list");
    if (list.type !== "list") return;
    expect(list.items.map((item) => [item.depth, item.marker, item.ordered, item.checked, item.text])).toEqual([
      [0, "2.", true, null, "First numbered"],
      [1, "2.1.", true, null, "Nested one"],
      [1, "2.2.", true, null, "Nested two"],
      [0, "3.", true, null, "Second numbered"],
      [1, "\u25E6", false, null, "Bullet child"],
      [2, "\u25AA", false, null, "Deep bullet"],
      [2, "\u25AA", false, true, "Done task"],
      [2, "\u25AA", false, false, "Open task"],
    ]);
  });

  it("numbers ordered sub-lists under bullets without empty segments", () => {
    const blocks = parseRichText([
      "- Primary bullet",
      "  - Nested bullet",
      "    1. Ordered sub-item",
      "    2. Ordered sub-item two",
      "- Second primary bullet",
    ].join("\n"));
    expect(blocks).toHaveLength(1);
    const list = blocks[0];
    expect(list.type).toBe("list");
    if (list.type !== "list") return;
    expect(list.items.map((item) => [item.depth, item.marker])).toEqual([
      [0, "\u2022"],
      [1, "\u25E6"],
      [2, "1."],
      [2, "2."],
      [0, "\u2022"],
    ]);
  });

  it("parses fenced code, valid chart and UI blocks, and falls back to code for invalid specs", () => {
    const text = [
      "```js",
      "const answer = 42;",
      "```",
      "",
      "```chart",
      JSON.stringify({ type: "line", labels: ["Mon", "Tue"], series: [{ name: "Visits", values: [3, 5] }] }),
      "```",
      "",
      "```ui",
      JSON.stringify({ kind: "counter", label: "Count", value: 1, min: 0, max: 10, step: 1 }),
      "```",
      "",
      "```chart",
      "{not json}",
      "```",
    ].join("\n");
    const blocks = parseRichText(text);
    expect(blocks.map((block) => block.type)).toEqual(["code", "chart", "ui", "code"]);
    expect(blocks[0]).toMatchObject({ type: "code", lang: "js", text: "const answer = 42;" });
    expect(blocks[3]).toMatchObject({ type: "code", lang: "chart", text: "{not json}" });
  });

  it("closes an unterminated fence at the end of a streaming message", () => {
    const blocks = parseRichText("Before\n\n```python\nprint('partial')");
    expect(blocks).toEqual([
      { type: "paragraph", text: "Before" },
      { type: "code", lang: "python", text: "print('partial')" },
    ]);
  });

  it("parses tables with alignment and bounds rows and columns", () => {
    const rows = Array.from({ length: RICH_LIMITS.tableRows + 2 }, (_, index) => `| row ${index} | value ${index} |`);
    const blocks = parseRichText(["| Name | Value |", "| :--- | ---: |", ...rows].join("\n"));
    expect(blocks[0]).toMatchObject({ type: "table", header: ["Name", "Value"], align: ["left", "right"], truncated: true });
    if (blocks[0]?.type === "table") expect(blocks[0].rows).toHaveLength(RICH_LIMITS.tableRows);
  });

  it("bounds block and list counts for hostile input", () => {
    const blocks = parseRichText(Array.from({ length: 450 }, (_, index) => `## Heading ${index}`).join("\n"));
    expect(blocks.length).toBeLessThanOrEqual(RICH_LIMITS.blocks + 1);
    const listParagraph = `- ${"item ".repeat(100)}`;
    const list = parseRichText(Array.from({ length: 520 }, () => listParagraph).join("\n"));
    const totalItems = list.reduce((sum, block) => sum + (block.type === "list" ? block.items.length : 0), 0);
    expect(totalItems).toBeLessThanOrEqual(RICH_LIMITS.listItems);
  });

  it("gates rich rendering only when rich syntax is present", () => {
    expect(isRichText("Hello world, ordinary prose.")).toBe(false);
    expect(isRichText("**bold** prose")).toBe(true);
    expect(isRichText("# Heading")).toBe(true);
    expect(isRichText("- bullet")).toBe(true);
    expect(isRichText("```js\nconst x = 1;\n```")).toBe(true);
    expect(isRichText("$x^2$")).toBe(true);
    expect(isRichText("\\(a + b\\)")).toBe(true);
    expect(isRichText("$$\nx\n$$")).toBe(true);
    expect(isRichText("It costs $5 and $10.")).toBe(false);
    expect(isRichText("ordinary $5.00 prose")).toBe(false);
  });
});

describe("rich math parsing", () => {
  it("parses inline dollar, paren, bracket, and display delimiters", () => {
    expect(parseInline("Energy $E = mc^2$ and \\(a^2 + b^2 = c^2\\).")).toEqual([
      { type: "text", text: "Energy " },
      { type: "math", tex: "E = mc^2", display: false },
      { type: "text", text: " and " },
      { type: "math", tex: "a^2 + b^2 = c^2", display: false },
      { type: "text", text: "." },
    ]);
    expect(parseInline("$$\\frac{1}{2}$$")).toEqual([
      { type: "math", tex: "\\frac{1}{2}", display: true },
    ]);
    expect(parseInline("\\[\\sqrt{x}\\]")).toEqual([
      { type: "math", tex: "\\sqrt{x}", display: true },
    ]);
  });

  it("keeps currency and malformed delimiters as plain text", () => {
    expect(parseInline("It costs $5 and $10 today.")).toEqual([{ type: "text", text: "It costs $5 and $10 today." }]);
    expect(parseInline("Prices: $5.00, $10.00")).toEqual([{ type: "text", text: "Prices: $5.00, $10.00" }]);
    expect(parseInline("$ x$ is not math")).toEqual([{ type: "text", text: "$ x$ is not math" }]);
    expect(parseInline("$x $ is not math")).toEqual([{ type: "text", text: "$x $ is not math" }]);
    expect(parseInline("$x is unterminated")).toEqual([{ type: "text", text: "$x is unterminated" }]);
    expect(parseInline("x$y$ is not math")).toEqual([{ type: "text", text: "x$y$ is not math" }]);
  });

  it("keeps escaped dollars literal and code spans ahead of math", () => {
    expect(parseInline("Cost is \\$5 exactly")).toEqual([{ type: "text", text: "Cost is $5 exactly" }]);
    expect(parseInline("Use `$x$` and $y$")).toEqual([
      { type: "text", text: "Use " },
      { type: "code", text: "$x$" },
      { type: "text", text: " and " },
      { type: "math", tex: "y", display: false },
    ]);
  });

  it("bounds inline math count and length", () => {
    const long = "$" + "x".repeat(RICH_LIMITS.mathChars + 5) + "$";
    expect(parseInline(long)).toEqual([{ type: "text", text: long }]);
    const many = Array.from({ length: RICH_LIMITS.mathNodes + 3 }, (_, index) => `$x_${index}$`).join(" ");
    const tokens = parseInline(many);
    expect(tokens.filter((token) => token.type === "math")).toHaveLength(RICH_LIMITS.mathNodes);
  });

  it("parses block math with dollar, bracket, environment, and fence delimiters", () => {
    expect(parseRichText("$$\nE = mc^2\n$$")).toEqual([{ type: "math", tex: "E = mc^2" }]);
    expect(parseRichText("$$\\frac{a}{b}$$")).toEqual([{ type: "math", tex: "\\frac{a}{b}" }]);
    expect(parseRichText("\\[\na^2 + b^2 = c^2\n\\]")).toEqual([{ type: "math", tex: "a^2 + b^2 = c^2" }]);
    expect(parseRichText("\\begin{align}\na &= b \\\\\nc &= d\n\\end{align}")).toEqual([
      { type: "math", tex: "\\begin{align}\na &= b \\\\\nc &= d\n\\end{align}" },
    ]);
    expect(parseRichText("\\begin{alignat}{2}\na &= b \\\\\nc &= d\n\\end{alignat}")).toEqual([
      { type: "math", tex: "\\begin{alignat}{2}\na &= b \\\\\nc &= d\n\\end{alignat}" },
    ]);
    expect(parseRichText("```math\n\\sum_{i=1}^n i\n```")).toEqual([{ type: "math", tex: "\\sum_{i=1}^n i" }]);
  });

  it("keeps text after a closing display delimiter", () => {
    const blocks = parseRichText("$$\nx^2\n$$ after the equation");
    expect(blocks[0]).toEqual({ type: "math", tex: "x^2" });
    expect(blocks[1]).toEqual({ type: "paragraph", text: "after the equation" });
  });

  it("keeps ordered numbering after mixed bullet and ordered parents", () => {
    const blocks = parseRichText([
      "1. Root numbered",
      "   - Bullet sibling",
      "     1. Ordered under bullet",
      "     2. Ordered under bullet two",
      "   - Second bullet",
      "2. Root numbered two",
    ].join("\n"));
    expect(blocks).toHaveLength(1);
    const list = blocks[0];
    expect(list.type).toBe("list");
    if (list.type !== "list") return;
    expect(list.items.map((item) => [item.depth, item.marker])).toEqual([
      [0, "1."],
      [1, "\u25E6"],
      [2, "1."],
      [2, "2."],
      [1, "\u25E6"],
      [0, "2."],
    ]);
  });

  it("parses math inside tables, lists, and emphasis", () => {
    const table = parseRichText("| Formula | Value |\n| --- | ---: |\n| $x^2$ | 4 |");
    expect(table[0]?.type).toBe("table");
    if (table[0]?.type === "table") {
      expect(parseInline(table[0].rows[0][0])).toEqual([{ type: "math", tex: "x^2", display: false }]);
    }
    const list = parseRichText("- Solve $x^2 = 4$\n- Done");
    expect(list[0]?.type).toBe("list");
    if (list[0]?.type === "list") {
      expect(parseInline(list[0].items[0].text)).toEqual([
        { type: "text", text: "Solve " },
        { type: "math", tex: "x^2 = 4", display: false },
      ]);
    }
    expect(parseInline("**$x$**")).toEqual([{ type: "strong", text: "$x$" }]);
  });
});

describe("code tokenization and number formatting", () => {
  it("tokenizes supported language families without executing code", () => {
    const js = tokenizeCode("// note\nconst answer = 'ok' + 42;", "js");
    expect(js.map((token) => token.type)).toContain("com");
    expect(js.map((token) => token.type)).toContain("kw");
    expect(js.map((token) => token.type)).toContain("str");
    expect(js.map((token) => token.type)).toContain("num");
    expect(tokenizeCode("def f():\n    return True", "python").some((token) => token.type === "bool")).toBe(true);
    expect(tokenizeCode("fn main() { println!(\"hi\"); }", "rust").some((token) => token.type === "fn")).toBe(true);
    expect(tokenizeCode("echo \"$HOME\"", "shell").some((token) => token.type === "kw")).toBe(true);
    expect(tokenizeCode("{\"a\": true}", "json").some((token) => token.type === "bool")).toBe(true);
    expect(tokenizeCode("raw words", "unknown")).toEqual([{ type: "plain", text: "raw words" }]);
  });

  it("formats numbers and units without inventing precision", () => {
    expect(formatRichValue(1234.567, "")).toBe("1,234.57");
    expect(formatRichValue(42, "%")).toBe("42%");
    expect(formatRichValue(7, "ms")).toBe("7 ms");
  });
});
