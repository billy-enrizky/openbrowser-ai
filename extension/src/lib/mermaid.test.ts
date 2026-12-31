import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { renderMermaid, sanitizeSvg } from "./mermaid";

// jsdom has no canvas. Without one the library measures text with its own table.
beforeAll(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});
afterAll(() => vi.restoreAllMocks());

async function draw(source: string): Promise<{ svg: SVGSVGElement; texts: string[]; edges: number }> {
  const result = await renderMermaid(source);
  if (!result.ok) throw new Error(result.error);
  const svg = new DOMParser().parseFromString(result.svg, "image/svg+xml").documentElement as unknown as SVGSVGElement;
  const texts = [...svg.querySelectorAll("text")].map((item) => (item.textContent ?? "").trim()).filter(Boolean);
  return { svg, texts, edges: svg.querySelectorAll(".pele-edge").length };
}

/** One line of a flowchart, the box names it must show, and how many arrows it has. */
const FLOWCHART_LINES: Array<[string, string[], number]> = [
  ["A-->B", ["A", "B"], 1],
  ["A --> B", ["A", "B"], 1],
  ["A & B --> C", ["A", "B", "C"], 2],
  ["A -.-> B", ["A", "B"], 1],
  ["A ==> B", ["A", "B"], 1],
  ["A -. text .-> B", ["A", "B", "text"], 1],
  ["A:::x --> B\n  classDef x fill:#f9f", ["A", "B"], 1],
  ["A[Start]:::x --> B", ["Start", "B"], 1],
  ["A --> B\n  classDef x fill:#f9f\n  class A x", ["A", "B"], 1],
  ["A -- no --> B", ["A", "B", "no"], 1],
  ["A --- B", ["A", "B"], 1],
  ["A <--> B", ["A", "B"], 1],
  ["A --o B", ["A", "B"], 1],
  ["A ---> B", ["A", "B"], 1],
  ["A[x]-->B[y];", ["x", "y"], 1],
  ["A[(DB)] --> B", ["DB", "B"], 1],
  ["A[[Sub]] --> B", ["Sub", "B"], 1],
  ["A([Stadium]) --> B", ["Stadium", "B"], 1],
  ["A{{Hex}} --> B", ["Hex", "B"], 1],
  ["my-node[One] --> other-node[Two]", ["One", "Two"], 1],
  ["a.b --> c.d", ["a.b", "c.d"], 1],
];

const SEQUENCE_LINES: Array<[string, string[]]> = [
  ["U->>B: go\n  B-->>U: yes", ["go", "yes"]],
  ["U->>+B: go\n  B-->>-U: yes", ["go", "yes"]],
  ["U->>U: self", ["self"]],
  ["alt fine\n    B-->>U: yes\n  else bad\n    B-->>U: no\n  end", ["yes", "no"]],
  ["U->>B: go\n  Note over U,B: info", ["go", "info"]],
  ["U-xB: lost", ["lost"]],
  ["U-)B: async", ["async"]],
];

const WHOLE_DIAGRAMS: Record<string, string> = {
  "a comment first": "%% a comment\nflowchart LR\n  A --> B",
  "a theme line first": "%%{init: {'theme':'dark'}}%%\nflowchart LR\n  A --> B",
  "a title block first": "---\ntitle: Hello\n---\nflowchart LR\n  A --> B",
  "one line": "flowchart TD; A-->B; B-->C",
  "arrows between groups": "flowchart TD\n  subgraph one\n    A --> B\n  end\n  subgraph two\n    C --> D\n  end\n  one --> two",
  state: "stateDiagram-v2\n  [*] --> Idle\n  Idle --> Run: start\n  state Run {\n    [*] --> A\n    A --> B\n  }\n  Run --> [*]",
  class: "classDiagram\n  class Animal {\n    +eat()\n  }\n  Animal <|-- Duck",
  er: "erDiagram\n  CUSTOMER ||--o{ ORDER : places",
  gantt: "gantt\n  title X\n  dateFormat YYYY-MM-DD\n  excludes weekends\n  section A\n  T1 :a1, 2026-01-01, 3d\n  T2 :after a1, 2d",
  pie: 'pie title P\n  "A" : 30\n  "B" : 70',
  journey: "journey\n  title D\n  section G\n    Make tea: 5: Me",
  gitGraph: "gitGraph\n  commit\n  branch dev\n  commit\n  checkout main\n  merge dev",
  timeline: "timeline\n  title H\n  2002 : LinkedIn\n  2004 : Facebook",
  quadrant: "quadrantChart\n  x-axis Low --> High\n  y-axis Low --> High\n  A: [0.3, 0.6]",
  xychart: 'xychart-beta\n  x-axis [a, b]\n  y-axis "n" 0 --> 10\n  bar [3, 7]',
  mindmap: "mindmap\n  root((mind))\n    A\n      B\n    C",
  sankey: "sankey-beta\nA,B,10\nB,C,5",
  block: "block-beta\n  columns 2\n  a b",
  architecture: "architecture-beta\n  service db(database)[DB]\n  service s(server)[S]\n  db:L -- R:s",
  c4: 'C4Context\n  Person(a, "User")\n  System(b, "Sys")\n  Rel(a, b, "uses")',
  requirement: "requirementDiagram\n  requirement r {\n    id: 1\n    text: t\n  }",
  kanban: "kanban\n  Todo\n    [Task]",
};

describe("Mermaid drawing", () => {
  it.each(FLOWCHART_LINES)("draws every box and arrow of %s", async (line, names, arrows) => {
    const { texts, edges } = await draw(`flowchart TD\n  ${line}`);
    for (const name of names) expect(texts).toContain(name);
    expect(edges).toBe(arrows);
  });

  it.each(SEQUENCE_LINES)("draws every message of %s", async (lines, messages) => {
    const { texts } = await draw(`sequenceDiagram\n  ${lines}`);
    for (const message of messages) expect(texts).toContain(message);
  });

  it.each(Object.entries(WHOLE_DIAGRAMS))("draws %s", async (_name, source) => {
    const { svg } = await draw(source);
    expect(svg.tagName).toBe("svg");
    expect(svg.querySelectorAll("path, rect, circle, line, polygon, ellipse").length).toBeGreaterThan(0);
  });
});

describe("Mermaid mistakes", () => {
  it("names the line of a mistake", async () => {
    const result = await renderMermaid("flowchart LR\n  A --> B\n  ]] C");
    expect(result).toMatchObject({ ok: false, line: 3 });
  });

  it("says when the kind of diagram is unknown", async () => {
    const result = await renderMermaid("not a diagram\n  A --> B");
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error).not.toBe("");
  });

  it("refuses a source that is too long", async () => {
    const result = await renderMermaid(`flowchart LR\n${"  A --> B\n".repeat(12_000)}`);
    expect(result.ok).toBe(false);
  });
});

describe("Mermaid safety", () => {
  const HOSTILE = [
    'flowchart LR\n  A["<img src=x onerror=alert(1)>hi"] --> B',
    'flowchart LR\n  A --> B\n  click A href "javascript:alert(1)"',
    'flowchart LR\n  A --> B\n  click A href "data:text/html,<script>alert(1)</script>"',
    'flowchart LR\n  A["<script>alert(1)</script>"] --> B',
    'flowchart LR\n  A@{ img: "https://example.com/track.png", label: "x" }\n  A --> B',
    'flowchart LR\n  A --> B\n  style A fill:url(https://example.com/track)',
  ];

  it.each(HOSTILE)("keeps scripts, events and requests out of %s", async (source) => {
    const result = await renderMermaid(source);
    if (!result.ok) return;
    const doc = new DOMParser().parseFromString(result.svg, "image/svg+xml");
    expect(doc.querySelectorAll("script, foreignObject, image, iframe, style").length).toBe(0);
    for (const element of doc.querySelectorAll("*")) {
      for (const attribute of element.attributes) {
        expect(attribute.name.toLowerCase().startsWith("on")).toBe(false);
        expect(attribute.value).not.toMatch(/javascript:|data:|url\(\s*['"]?\s*(?!#)/i);
      }
    }
  });

  it.each([
    ['<script>alert(1)</script>', "script"],
    ['<foreignObject><p>x</p></foreignObject>', "foreignObject"],
    ['<image href="https://example.com/track.png"/>', "image"],
    ['<style>@import "https://example.com/x.css"</style>', "style"],
    ['<animate attributeName="href" to="javascript:alert(1)"/>', "animate"],
  ])("takes %s out of a drawing", (markup, element) => {
    const svg = sanitizeSvg(`<svg xmlns="http://www.w3.org/2000/svg">${markup}<rect width="1" height="1"/></svg>`);
    expect(svg).toContain("<rect");
    expect(svg).not.toContain(`<${element}`);
  });

  it.each([
    'onclick="alert(1)"',
    'fill="url(https://example.com/a)"',
    'style="fill:url(https://example.com/a)"',
    'style="fill:u\\72l(https://example.com/a)"',
    'style="background:image-set(\'https://example.com/a\' 1x)"',
  ])("takes the attribute %s off a shape", (attribute) => {
    const svg = sanitizeSvg(`<svg xmlns="http://www.w3.org/2000/svg"><rect ${attribute} width="1"/></svg>`);
    expect(svg).toContain('width="1"');
    expect(svg).not.toMatch(/example|alert/);
  });

  it("keeps a reference inside the drawing", () => {
    const svg = sanitizeSvg('<svg xmlns="http://www.w3.org/2000/svg"><path marker-end="url(#arrow)" d="M0,0"/></svg>');
    expect(svg).toContain("url(#arrow)");
  });

  it("gives nothing for text that is not a drawing", () => {
    expect(sanitizeSvg("<p>hello</p>")).toBeNull();
    expect(sanitizeSvg("<svg")).toBeNull();
  });

  it("opens a web link in a new tab", async () => {
    const { svg } = await draw('flowchart LR\n  A --> B\n  click B href "https://example.com/docs"');
    const link = svg.querySelector("a");
    expect(link?.getAttribute("href")).toBe("https://example.com/docs");
    expect(link?.getAttribute("target")).toBe("_blank");
    expect(link?.getAttribute("rel")).toBe("noopener noreferrer");
  });
});
