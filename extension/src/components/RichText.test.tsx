import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChartBlock } from "./ChartBlock";
import { RichText } from "./RichText";
import { CHART_PALETTE, RICH_LIMITS, parseChartSpec } from "../lib/rich-text";

function chartText(overrides: Record<string, unknown> = {}): string {
  return JSON.stringify({
    type: "bar",
    title: "Release checks",
    description: "Exact counts",
    unit: "checks",
    labels: ["Draft", "Review", "Shipped"],
    series: [
      { name: "Passed", values: [4, 8, 12] },
      { name: "Failed", values: [1, 0, 2] },
      { name: "Skipped", values: [0, 1, 0] },
    ],
    ...overrides,
  });
}

function uiText(spec: Record<string, unknown>): string {
  return JSON.stringify(spec);
}

describe("RichText rendering", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  async function render(text: string) {
    await act(async () => {
      root.render(<RichText text={text} />);
    });
  }

  it("renders headings, nested lists, task items, inline styles, tables, quotes, rules, and code without raw HTML", async () => {
    await render([
      "# Release report",
      "",
      "A **bold** and *italic* line with `inline` and ==highlight== plus [safe](https://example.com/docs) and [unsafe](javascript:alert(1)).",
      "",
      "2. First numbered",
      "   1. Sub one",
      "   2. Sub two",
      "3. Second numbered",
      "   - [x] Done task",
      "   - [ ] Open task",
      "",
      "| Check | Result |",
      "| :--- | ---: |",
      "| Tests | 15 |",
      "| Build | pass |",
      "",
      "> Quoted note",
      "",
      "---",
      "",
      "```js",
      "const answer = 42;",
      "```",
      "",
      "<script>window.__openbrowserPwned = true</script>",
    ].join("\n"));

    expect(container.querySelectorAll("[data-testid=rich-heading]")).toHaveLength(1);
    expect(container.querySelector(".rich-heading-1")?.textContent).toBe("Release report");
    expect(container.querySelector(".rich-strong")?.textContent).toBe("bold");
    expect(container.querySelector(".rich-em")?.textContent).toBe("italic");
    expect(container.querySelector(".rich-inline-code")?.textContent).toBe("inline");
    expect(container.querySelector(".rich-mark")?.textContent).toBe("highlight");
    const links = Array.from(container.querySelectorAll("a.rich-link"));
    expect(links).toHaveLength(1);
    expect(links[0].getAttribute("href")).toBe("https://example.com/docs");
    expect(container.textContent).toContain("unsafe");
    expect(container.querySelector("a[href^='javascript']")).toBeNull();

    const outer = container.querySelector("ol.rich-list[data-ordered='true']");
    expect(outer?.getAttribute("start")).toBe("2");
    const markers = Array.from(container.querySelectorAll(".rich-list-marker")).map((node) => node.textContent);
    expect(markers).toEqual(["2.", "2.1.", "2.2.", "3."]);
    const tasks = Array.from(container.querySelectorAll("[data-testid=rich-task-item]"));
    expect(tasks).toHaveLength(2);
    expect(tasks[0].getAttribute("data-checked")).toBe("true");
    expect(tasks[1].getAttribute("data-checked")).toBe("false");

    const table = container.querySelector("[data-testid=rich-table]");
    expect(table?.querySelectorAll("tbody tr")).toHaveLength(2);
    expect(table?.querySelector("th")?.textContent).toBe("Check");
    expect(container.querySelector("[data-testid=rich-quote]")?.textContent).toContain("Quoted note");
    expect(container.querySelector(".rich-rule")).not.toBeNull();

    const code = container.querySelector("[data-testid=rich-code-block]");
    expect(code?.getAttribute("data-lang")).toBe("js");
    expect(code?.querySelector(".rich-code-lang")?.textContent).toBe("js");
    expect(code?.querySelector(".rich-token-kw")?.textContent).toBe("const");
    expect(code?.querySelector(".rich-token-num")?.textContent).toBe("42");

    expect(container.querySelector("script")).toBeNull();
    expect((window as unknown as { __openbrowserPwned?: boolean }).__openbrowserPwned).toBeUndefined();
    expect(container.textContent).toContain("<script>");
  });

  it("renders inline and display LaTeX through bundled KaTeX in prose, tables, lists, and emphasis", async () => {
    await render([
      "Inline $E = mc^2$ and \\(\\frac{a}{b}\\) and **bold $x$**.",
      "",
      "$$",
      "\\int_0^1 x^2 dx",
      "$$",
      "",
      "| Formula | Note |",
      "| --- | --- |",
      "| $\\sqrt{x}$ | root |",
      "",
      "- Solve $x^2 = 4$",
    ].join("\n"));
    expect(container.querySelectorAll(".katex").length).toBeGreaterThanOrEqual(5);
    const inline = container.querySelector("[data-testid=rich-math]");
    expect(inline?.getAttribute("data-display")).toBe("false");
    expect(inline?.textContent).toContain("E = mc^2");
    expect(container.querySelectorAll("[data-testid=rich-math]").length).toBe(5);
    expect(container.querySelector("[data-testid=rich-math-block] .katex-display")).not.toBeNull();
    expect(container.querySelector("[data-testid=rich-table] .katex")).not.toBeNull();
    expect(container.querySelector("[data-testid=rich-list] .katex")).not.toBeNull();
    expect(container.querySelector("[data-testid=rich-math-fallback]")).toBeNull();
  });

  it("falls back to source text for invalid or oversized LaTeX without throwing", async () => {
    await render("Broken $\\frac{1}{$ end");
    expect(container.querySelector(".katex")).toBeNull();
    const fallback = container.querySelector("[data-testid=rich-math-fallback]");
    expect(fallback?.textContent).toContain("\\frac{1}{");
    expect(container.querySelector("[data-testid=rich-math]")?.getAttribute("data-math-failed")).toBe("true");
    const huge = "$$" + "x+".repeat(RICH_LIMITS.mathChars) + "x$$";
    await render(huge);
    expect(container.querySelector(".katex")).toBeNull();
    expect(container.querySelectorAll("[data-testid=rich-math-fallback]")).toHaveLength(1);
    expect(container.querySelector("[data-testid=rich-math-block]")?.getAttribute("data-math-failed")).toBe("true");
  });

  it("never renders links or raw HTML from untrusted LaTeX commands", async () => {
    await render([
      "$\\href{javascript:alert(1)}{click}$",
      "$\\htmlClass{pwned}{x}$",
      "$\\htmlStyle{color:red}{x}$",
      "$\\includegraphics{x.png}$",
      "$\\url{javascript:alert(1)}$",
      "$<img src=x onerror=alert(1)>$",
    ].join(" and "));
    expect(container.querySelector("a")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector(".pwned")).toBeNull();
    expect(container.querySelector('[style*="color:red"]')).toBeNull();
    expect((window as unknown as { __openbrowserPwned?: boolean }).__openbrowserPwned).toBeUndefined();
    expect(container.querySelectorAll(".katex").length).toBe(6);
  });

  it("renders supported AMS display environments without fallback", async () => {
    await render([
      "\\begin{equation}",
      "E = mc^2",
      "\\end{equation}",
      "",
      "\\begin{alignat}{2}",
      "a &= b",
      "\\end{alignat}",
    ].join("\n"));
    expect(container.querySelectorAll("[data-testid=rich-math-block] .katex-display")).toHaveLength(2);
    expect(container.querySelector("[data-testid=rich-math-fallback]")).toBeNull();
  });

  it("keeps display math during streamed suffix updates", async () => {
    await render("$$\nE = mc^2");
    expect(container.querySelector("[data-testid=rich-math-block] .katex")).not.toBeNull();
    await render("$$\nE = mc^2\n$$\n\nAfter the equation the reply continues.");
    expect(container.querySelector("[data-testid=rich-math-block] .katex-display")).not.toBeNull();
    expect(container.querySelector("[data-testid=rich-math-fallback]")).toBeNull();
    expect(container.textContent).toContain("After the equation the reply continues.");
  });

  it("copies fenced code through the clipboard button and updates its label", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    await render("```python\nprint('ok')\n```");
    const button = container.querySelector<HTMLButtonElement>("[data-testid=rich-code-copy]");
    expect(button?.textContent).toBe("Copy");
    await act(async () => {
      button?.click();
    });
    expect(writeText).toHaveBeenCalledWith("print('ok')");
    expect(button?.textContent).toBe("Copied");
  });

  it("renders a multi-series chart with legend toggles, keyboard inspection, and a data table", async () => {
    await render(`\`\`\`chart\n${chartText()}\n\`\`\``);
    const chart = container.querySelector("[data-testid=rich-chart]");
    expect(chart).not.toBeNull();
    expect(chart?.getAttribute("data-chart-kind")).toBe("bar");
    expect(container.querySelector(".rich-chart-title")?.textContent).toBe("Release checks");
    expect(container.querySelectorAll("[data-testid^=rich-chart-series-]")).toHaveLength(3);
    const bars = Array.from(container.querySelectorAll("[data-testid=rich-chart-bar]"));
    expect(bars).toHaveLength(9);
    const fills = new Set(bars.map((bar) => bar.getAttribute("fill")));
    expect(fills.has(CHART_PALETTE[0])).toBe(true);
    expect(fills.has(CHART_PALETTE[1])).toBe(true);
    expect(fills.has(CHART_PALETTE[2])).toBe(true);
    expect(container.querySelectorAll("[data-testid=rich-chart-point]")).toHaveLength(0);

    const failedToggle = container.querySelector<HTMLButtonElement>("[data-testid=rich-chart-series-1]");
    await act(async () => {
      failedToggle?.click();
    });
    expect(failedToggle?.getAttribute("aria-pressed")).toBe("false");
    expect(container.querySelectorAll("[data-testid=rich-chart-bar]")).toHaveLength(6);

    const canvas = container.querySelector<HTMLDivElement>("[data-testid=rich-chart-canvas]");
    await act(async () => {
      canvas?.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    });
    expect(container.querySelector("[data-testid=rich-chart-readout]")?.textContent).toContain("Review");
    expect(container.querySelector("[data-testid=rich-chart-readout]")?.textContent).toContain("8 checks");
    expect(container.querySelector("[data-testid=rich-chart-readout]")?.textContent).not.toContain("Failed");

    const table = container.querySelector(".rich-chart-table");
    expect(table?.querySelectorAll("tbody tr")).toHaveLength(3);
    expect(table?.querySelector("tbody tr:nth-child(2) td:nth-child(2)")?.textContent).toBe("8 checks");
  });

  it("renders a line chart with palette colors and point markers", async () => {
    const spec = parseChartSpec(chartText({ type: "line" }));
    expect(spec).not.toBeNull();
    await act(async () => {
      root.render(<ChartBlock spec={spec!} blockIndex={0} />);
    });
    expect(container.querySelectorAll("[data-testid=rich-chart-point]")).toHaveLength(9);
    expect(container.querySelectorAll("[data-testid=rich-chart-bar]")).toHaveLength(0);
    const paths = Array.from(container.querySelectorAll(".rich-chart-svg path"));
    expect(paths).toHaveLength(3);
    expect(new Set(paths.map((path) => path.getAttribute("stroke"))).size).toBe(3);
  });

  it("renders cards with distinct tones", async () => {
    await render(`\`\`\`ui\n${uiText({ kind: "cards", title: "Checks", columns: 2, cards: [{ label: "Tests", value: 15, tone: "success", detail: "all passing" }, { label: "Failures", value: 0, tone: "danger" }] })}\n\`\`\``);
    expect(container.querySelectorAll("[data-testid=rich-ui-card]")).toHaveLength(2);
    expect(container.querySelector(".rich-ui-card-tone-success .rich-ui-card-value")?.textContent).toBe("15");
    expect(container.querySelector(".rich-ui-card-tone-danger .rich-ui-card-value")?.textContent).toBe("0");
  });

  it("toggles checklist items and updates exact progress text", async () => {
    await render(`\`\`\`ui\n${uiText({ kind: "checklist", title: "Plan", items: [{ label: "One", checked: false }, { label: "Two", checked: true }] })}\n\`\`\``);
    const progress = container.querySelector("[data-testid=rich-ui-checklist-progress]");
    expect(progress?.textContent).toBe("1 of 2 done");
    const inputs = container.querySelectorAll<HTMLInputElement>("[data-testid=rich-ui-checklist-item] input");
    await act(async () => {
      inputs[0].click();
    });
    expect(progress?.textContent).toBe("2 of 2 done");
    await act(async () => {
      inputs[1].click();
    });
    expect(progress?.textContent).toBe("1 of 2 done");
  });

  it("increments, decrements, clamps, and resets a counter", async () => {
    await render(`\`\`\`ui\n${uiText({ kind: "counter", title: "Retries", label: "Attempts", value: 1, min: 0, max: 2, step: 1, unit: "tries" })}\n\`\`\``);
    const value = container.querySelector("[data-testid=rich-ui-counter-value]");
    expect(value?.textContent).toBe("1 tries");
    const inc = container.querySelector<HTMLButtonElement>("[data-testid=rich-ui-counter-inc]")!;
    const dec = container.querySelector<HTMLButtonElement>("[data-testid=rich-ui-counter-dec]")!;
    const reset = container.querySelector<HTMLButtonElement>("[data-testid=rich-ui-counter-reset]")!;
    expect(reset.disabled).toBe(true);
    await act(async () => { inc.click(); });
    expect(value?.textContent).toBe("2 tries");
    expect(inc.disabled).toBe(true);
    await act(async () => { dec.click(); dec.click(); });
    expect(value?.textContent).toBe("0 tries");
    expect(dec.disabled).toBe(true);
    await act(async () => { reset.click(); });
    expect(value?.textContent).toBe("1 tries");
  });

  it("moves a slider and resets it to its declared value", async () => {
    await render(`\`\`\`ui\n${uiText({ kind: "slider", label: "Budget", value: 20, min: 0, max: 100, step: 10, unit: "%" })}\n\`\`\``);
    const slider = container.querySelector<HTMLInputElement>("[data-testid=rich-ui-slider] input[type=range]")!;
    expect(container.querySelector("[data-testid=rich-ui-slider-value]")?.textContent).toBe("20%");
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    await act(async () => {
      setter?.call(slider, "70");
      slider.dispatchEvent(new Event("input", { bubbles: true }));
      slider.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(container.querySelector("[data-testid=rich-ui-slider-value]")?.textContent).toBe("70%");
    const reset = Array.from(container.querySelectorAll<HTMLButtonElement>(".rich-ui-button")).find((button) => button.textContent === "Reset")!;
    await act(async () => { reset.click(); });
    expect(container.querySelector("[data-testid=rich-ui-slider-value]")?.textContent).toBe("20%");
  });

  it("switches tabs by click and arrow keys and renders nested rich content", async () => {
    const tabsSpec = uiText({ kind: "tabs", title: "Details", tabs: [{ label: "Summary", text: "**First** tab" }, { label: "Data", text: "- Alpha\n- Beta" }] });
    await render(`\`\`\`ui\n${tabsSpec}\n\`\`\``);
    const first = container.querySelector<HTMLButtonElement>("[data-testid=rich-ui-tab-0]")!;
    const second = container.querySelector<HTMLButtonElement>("[data-testid=rich-ui-tab-1]")!;
    expect(first.getAttribute("aria-selected")).toBe("true");
    expect(container.querySelector("[data-testid=rich-ui-tabpanel] strong")?.textContent).toBe("First");
    await act(async () => { second.click(); });
    expect(second.getAttribute("aria-selected")).toBe("true");
    expect(container.querySelectorAll("[data-testid=rich-ui-tabpanel] [data-testid=rich-list] li")).toHaveLength(2);
    await act(async () => {
      second.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
    });
    expect(first.getAttribute("aria-selected")).toBe("true");
    expect(document.activeElement).toBe(first);
  });

  it("keeps task, checklist, and tab state across streamed suffix updates", async () => {
    const prefix = "```ui\n" + uiText({ kind: "checklist", items: [{ label: "Stable", checked: false }] }) + "\n```\n";
    await render(prefix);
    const checkbox = container.querySelector<HTMLInputElement>("[data-testid=rich-ui-checklist-item] input")!;
    await act(async () => { checkbox.click(); });
    expect(checkbox.checked).toBe(true);
    await render(prefix + "streamed suffix");
    const after = container.querySelector<HTMLInputElement>("[data-testid=rich-ui-checklist-item] input")!;
    expect(after.checked).toBe(true);
    expect(container.textContent).toContain("streamed suffix");
  });

  it("shows a spinner on the code copy button while the clipboard write is pending", async () => {
    let release!: () => void;
    const writeText = vi.fn(() => new Promise<void>((resolve) => { release = resolve; }));
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    await render("```python\nprint('pending')\n```");
    const button = container.querySelector<HTMLButtonElement>("[data-testid=rich-code-copy]")!;
    await act(async () => {
      button.click();
    });
    expect(button.disabled).toBe(true);
    expect(button.querySelector(".spinner")).not.toBeNull();
    await act(async () => {
      release();
    });
    expect(button.disabled).toBe(false);
    expect(button.querySelector(".spinner")).toBeNull();
    expect(button.textContent).toBe("Copied");
  });

  it("renders a mermaid flowchart as a local accessible SVG with source details", async () => {
    await render(
      ["```mermaid", "flowchart TD", "  A[Client] -->|request| B{Server}", "  B --> C((Done))", "```"].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-nodes")).toBe("3");
    expect(figure?.getAttribute("data-diagram-edges")).toBe("2");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg).not.toBeNull();
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid flowchart");
    expect(svg?.querySelector("desc")?.textContent).toContain("no remote resources");
    expect(svg?.textContent).toContain("Client");
    expect(svg?.textContent).toContain("Server");
    expect(svg?.textContent).toContain("request");
    expect(svg?.querySelectorAll("[data-node-id]")).toHaveLength(3);
    expect(svg?.querySelectorAll("[data-edge-id]")).toHaveLength(2);
    const details = figure?.querySelector("details.rich-diagram-source");
    expect(details?.querySelector("pre")?.textContent).toContain("flowchart TD");
  });

  it("renders a mermaid class diagram with members and relation markers as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "classDiagram",
        "  class Animal {",
        "    +eat()",
        "  }",
        "  class Duck",
        "  Animal <|-- Duck : inherits",
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-nodes")).toBe("2");
    expect(figure?.getAttribute("data-diagram-edges")).toBe("1");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid class diagram");
    expect(svg?.textContent).toContain("Animal");
    expect(svg?.textContent).toContain("+eat()");
    expect(svg?.textContent).toContain("inherits");
    expect(svg?.querySelector(".rich-diagram-detail")).not.toBeNull();
    expect(svg?.querySelector(".rich-diagram-divider")).not.toBeNull();
    const marker = svg?.querySelector("marker#diagram-triangle") ?? svg?.querySelector("marker");
    expect(marker).not.toBeNull();
    expect(svg?.querySelector("line.rich-diagram-edge")?.getAttribute("marker-end") ?? svg?.innerHTML).toContain("diagram-triangle");
  });

  it("renders a mermaid ER diagram with entity attributes and cardinality labels as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "erDiagram",
        "  CUSTOMER ||--o{ ORDER : places",
        "  CUSTOMER {",
        "    string email PK",
        "  }",
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-nodes")).toBe("2");
    expect(figure?.getAttribute("data-diagram-edges")).toBe("1");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid ER diagram");
    expect(svg?.textContent).toContain("CUSTOMER");
    expect(svg?.textContent).toContain("ORDER");
    expect(svg?.textContent).toContain("string email PK");
    expect(svg?.textContent).toContain("places (1 to 0..n)");
    expect(svg?.querySelector(".rich-diagram-detail")).not.toBeNull();
  });

  it("renders a mermaid pie chart with slice percentages and a legend as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "pie showData title Pets adopted",
        '  "Dogs" : 50',
        '  "Cats" : 30',
        '  "Rats" : 20',
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-slices")).toBe("3");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid pie chart");
    expect(svg?.textContent).toContain("Pets adopted");
    expect(svg?.textContent).toContain("Dogs");
    expect(svg?.textContent).toContain("50%");
    expect(svg?.querySelectorAll(".rich-diagram-pie-slice")).toHaveLength(3);
    expect(svg?.querySelectorAll(".rich-diagram-pie-legend-row")).toHaveLength(3);
    expect(svg?.querySelector(".rich-diagram-pie")?.getAttribute("data-show-data")).toBe("true");
  });

  it("renders a mermaid xychart with bars, a line, axis labels, and points as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "xychart-beta",
        '  title "Sales Revenue"',
        '  x-axis "Month" [jan, feb, mar]',
        '  y-axis "Revenue" 4000 --> 11000',
        "  bar [5000, 6000, 7500]",
        "  line [5200, 6400, 7000]",
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-xy-points")).toBe("6");
    expect(figure?.getAttribute("data-diagram-xy-series")).toBe("2");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid xychart");
    expect(svg?.textContent).toContain("Sales Revenue");
    expect(svg?.textContent).toContain("Month");
    expect(svg?.textContent).toContain("Revenue");
    expect(svg?.textContent).toContain("jan");
    expect(svg?.textContent).toContain("Bar");
    expect(svg?.textContent).toContain("Line");
    expect(svg?.querySelectorAll(".rich-diagram-xy-bar")).toHaveLength(3);
    expect(svg?.querySelectorAll(".rich-diagram-xy-line")).toHaveLength(1);
    expect(svg?.querySelectorAll(".rich-diagram-xy-point")).toHaveLength(3);
    expect(svg?.querySelectorAll(".rich-diagram-xy-legend-label")).toHaveLength(2);
  });

  it("renders a mermaid gantt chart with sections, bars, and a milestone as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "gantt",
        '  title "Release plan"',
        "  dateFormat YYYY-MM-DD",
        "  section Build",
        "  Draft plan :done, d1, 2026-01-05, 2d",
        "  Build :active, b1, after d1, 4d",
        "  section Ship",
        "  Announce :milestone, m1, 2026-01-12, 0d",
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-gantt-tasks")).toBe("3");
    expect(figure?.getAttribute("data-diagram-gantt-sections")).toBe("2");
    expect(figure?.textContent).toContain("3 tasks · 2 sections");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid Gantt chart");
    expect(svg?.textContent).toContain("Release plan");
    expect(svg?.textContent).toContain("Build");
    expect(svg?.textContent).toContain("Ship");
    expect(svg?.textContent).toContain("Draft plan");
    expect(svg?.querySelectorAll(".rich-diagram-gantt-bar")).toHaveLength(2);
    expect(svg?.querySelectorAll(".rich-diagram-gantt-milestone")).toHaveLength(1);
    expect(svg?.querySelectorAll(".rich-diagram-gantt-section")).toHaveLength(2);
    expect(svg?.querySelectorAll(".rich-diagram-gantt-tick").length).toBeGreaterThanOrEqual(2);
  });

  it("renders a mermaid timeline with sections, periods, and events as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "timeline",
        '  title "Release history"',
        "  section 2025",
        "    Q1 : Kickoff : Draft plan",
        "    Q2 : Beta",
        "  section 2026",
        "    Q1 : Launch",
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-timeline-periods")).toBe("3");
    expect(figure?.getAttribute("data-diagram-timeline-events")).toBe("4");
    expect(figure?.getAttribute("data-diagram-timeline-sections")).toBe("2");
    expect(figure?.textContent).toContain("3 periods · 4 events · 2 sections");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid timeline");
    expect(svg?.textContent).toContain("Release history");
    expect(svg?.textContent).toContain("Kickoff");
    expect(svg?.textContent).toContain("Launch");
    expect(svg?.querySelectorAll(".rich-diagram-timeline-row")).toHaveLength(3);
    expect(svg?.querySelectorAll(".rich-diagram-timeline-marker")).toHaveLength(3);
    expect(svg?.querySelectorAll(".rich-diagram-timeline-event")).toHaveLength(4);
    expect(svg?.querySelectorAll(".rich-diagram-timeline-section")).toHaveLength(2);
  });

  it("renders a mermaid journey with sections, scores, and actors as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "journey",
        '  title "Checkout flow"',
        "  section Discover",
        "    Search product: 4: Shopper",
        "    Compare prices: 3: Shopper, Reviewer",
        "  section Checkout",
        "    Enter address: 2: Shopper",
        "    Pay: 5: Shopper",
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-journey-steps")).toBe("4");
    expect(figure?.getAttribute("data-diagram-journey-sections")).toBe("2");
    expect(figure?.getAttribute("data-diagram-journey-actors")).toBe("2");
    expect(figure?.textContent).toContain("4 steps · 2 sections · 2 actors");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid journey");
    expect(svg?.textContent).toContain("Checkout flow");
    expect(svg?.textContent).toContain("Search product");
    expect(svg?.textContent).toContain("Shopper");
    expect(svg?.querySelectorAll(".rich-diagram-journey-step")).toHaveLength(4);
    expect(svg?.querySelectorAll(".rich-diagram-journey-dot")).toHaveLength(4);
    expect(svg?.querySelectorAll(".rich-diagram-journey-section")).toHaveLength(2);
    expect(svg?.querySelectorAll(".rich-diagram-journey-section-band")).toHaveLength(2);
    expect(svg?.querySelectorAll(".rich-diagram-journey-axis-tick")).toHaveLength(5);
    expect(svg?.querySelectorAll(".rich-diagram-journey-line")).toHaveLength(1);
  });

  it("renders a mermaid quadrant chart with axes, quadrants, and points as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "quadrantChart",
        '  title "Campaign reach"',
        "  x-axis Low Reach --> High Reach",
        "  y-axis Low Engagement --> High Engagement",
        "  quadrant-1 We should expand",
        "  quadrant-2 Need to promote",
        "  quadrant-3 Re-evaluate",
        "  quadrant-4 May be improved",
        "  Campaign A: [0.3, 0.6]",
        "  Campaign B: [0.75, 0.8]",
        "  Campaign C: [0.45, 0.23]",
        "  Campaign D: [0.8, 0.2]",
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-quadrant-points")).toBe("4");
    expect(figure?.getAttribute("data-diagram-quadrant-quadrants")).toBe("4");
    expect(figure?.textContent).toContain("4 points · 4 quadrants");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid quadrant chart");
    expect(svg?.textContent).toContain("Campaign reach");
    expect(svg?.textContent).toContain("Low Reach");
    expect(svg?.textContent).toContain("High Reach");
    expect(svg?.textContent).toContain("We should expand");
    expect(svg?.textContent).toContain("Campaign A");
    expect(svg?.querySelectorAll(".rich-diagram-quadrant-point")).toHaveLength(4);
    expect(svg?.querySelectorAll(".rich-diagram-quadrant-point-label")).toHaveLength(4);
    expect(svg?.querySelectorAll(".rich-diagram-quadrant-label")).toHaveLength(4);
    expect(svg?.querySelectorAll(".rich-diagram-quadrant-cell")).toHaveLength(4);
    expect(svg?.querySelectorAll(".rich-diagram-quadrant-axis-label")).toHaveLength(4);
  });

  it("renders a mermaid git graph with branches, commits, merge lines, and tags as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "gitGraph",
        '  title "Release flow"',
        '  commit id: "alpha"',
        '  commit id: "beta" tag: "v1.0"',
        "  branch develop",
        '  commit id: "gamma" type: HIGHLIGHT',
        "  checkout main",
        '  commit id: "delta"',
        '  merge develop id: "merge-dev" tag: "v1.1"',
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-gitgraph-commits")).toBe("5");
    expect(figure?.getAttribute("data-diagram-gitgraph-branches")).toBe("2");
    expect(figure?.textContent).toContain("5 commits · 2 branches");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid git graph");
    expect(svg?.textContent).toContain("Release flow");
    expect(svg?.textContent).toContain("develop");
    expect(svg?.textContent).toContain("alpha");
    expect(svg?.textContent).toContain("v1.0");
    expect(svg?.querySelectorAll(".rich-diagram-gitgraph-commit")).toHaveLength(5);
    expect(svg?.querySelectorAll(".rich-diagram-gitgraph-branch")).toHaveLength(2);
    expect(svg?.querySelectorAll(".rich-diagram-gitgraph-edge")).toHaveLength(4);
    expect(svg?.querySelectorAll(".rich-diagram-gitgraph-merge")).toHaveLength(1);
    expect(svg?.querySelectorAll(".rich-diagram-gitgraph-tag")).toHaveLength(2);
    expect(svg?.querySelectorAll(".rich-diagram-gitgraph-ring")).toHaveLength(1);
  });

  it("renders a mermaid mindmap with nested nodes and edges as a local SVG", async () => {
    await render(
      [
        "```mermaid",
        "mindmap",
        "  root((Agent workspace))",
        "    Research",
        "      Sources",
        "      Notes",
        "    Build",
        "      ext[Extension]",
        "        mm{{Mindmap}}",
        "    sh(Ship)",
        "```",
      ].join("\n"),
    );
    const figure = container.querySelector<HTMLElement>("[data-testid=rich-diagram]");
    expect(figure).not.toBeNull();
    expect(figure?.getAttribute("data-diagram-kind")).toBe("mermaid");
    expect(figure?.getAttribute("data-diagram-mindmap-nodes")).toBe("8");
    expect(figure?.getAttribute("data-diagram-mindmap-levels")).toBe("4");
    expect(figure?.textContent).toContain("8 nodes · 4 levels");
    const svg = figure?.querySelector("svg[role=img]");
    expect(svg?.querySelector("title")?.textContent).toContain("Mermaid mindmap");
    expect(svg?.textContent).toContain("Agent workspace");
    expect(svg?.textContent).toContain("Extension");
    expect(svg?.textContent).toContain("Mindmap");
    expect(svg?.querySelectorAll(".rich-diagram-mindmap-node")).toHaveLength(8);
    expect(svg?.querySelectorAll(".rich-diagram-mindmap-label")).toHaveLength(8);
    expect(svg?.querySelectorAll(".rich-diagram-mindmap-edge")).toHaveLength(7);
    expect(svg?.querySelectorAll(".rich-diagram-mindmap-root")).toHaveLength(1);
  });

  it("renders drawio and excalidraw fences through the same safe diagram path", async () => {
    const drawio = `<mxGraphModel><root><mxCell id="a" value="Start" vertex="1" parent="1"><mxGeometry x="10" y="10" width="120" height="50" as="geometry"/></mxCell></root></mxGraphModel>`;
    await render(["```drawio", drawio, "```"].join("\n"));
    expect(container.querySelector("[data-testid=rich-diagram]")?.getAttribute("data-diagram-kind")).toBe("drawio");

    const excalidraw = JSON.stringify({
      elements: [
        { id: "r1", type: "rectangle", x: 10, y: 10, width: 120, height: 60 },
        { id: "t1", type: "text", x: 30, y: 20, width: 60, height: 20, text: "Node", containerId: "r1" },
      ],
    });
    await render(["```excalidraw", excalidraw, "```"].join("\n"));
    expect(container.querySelector("[data-testid=rich-diagram]")?.getAttribute("data-diagram-kind")).toBe("excalidraw");
    expect(container.querySelector("[data-testid=rich-diagram] svg")?.textContent).toContain("Node");
  });

  it("falls back to bounded source for malformed diagrams without injecting HTML", async () => {
    const payload = ["```mermaid", "not a diagram <img src=x onerror=alert(1)>", "```"].join("\n");
    await render(payload);
    expect(container.querySelector("[data-testid=rich-diagram]")).toBeNull();
    const fallback = container.querySelector<HTMLElement>("[data-testid=rich-diagram-fallback]");
    expect(fallback).not.toBeNull();
    expect(fallback?.textContent).toContain("Diagram could not be rendered");
    expect(fallback?.querySelector("pre")?.textContent).toContain("not a diagram");
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("script")).toBeNull();
    expect(window.document.querySelector("img[onerror]")).toBeNull();
  });

  it("strips hostile markup from diagram labels", async () => {
    await render(["```mermaid", 'flowchart TD', '  A["<script>window.__pwned=1</script>Safe label"] --> B', "```"].join("\n"));
    const svg = container.querySelector("[data-testid=rich-diagram] svg");
    expect(svg?.textContent).toContain("Safe label");
    expect(svg?.querySelector("script")).toBeNull();
    expect(svg?.innerHTML).not.toContain("<script");
  });
});
