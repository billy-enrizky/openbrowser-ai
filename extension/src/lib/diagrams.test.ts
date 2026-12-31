import { describe, expect, it } from "vitest";
import {
  DIAGRAM_LIMITS,
  diagramKindForLang,
  parseDiagram,
  sanitizeDiagramColor,
} from "./diagrams";

describe("diagram parsing limits and colors", () => {
  it("maps only supported fence languages", () => {
    expect(diagramKindForLang("mermaid")).toBe("mermaid");
    expect(diagramKindForLang("drawio")).toBe("drawio");
    expect(diagramKindForLang("draw.io")).toBe("drawio");
    expect(diagramKindForLang("excalidraw")).toBe("excalidraw");
    expect(diagramKindForLang("svg")).toBeNull();
    expect(diagramKindForLang("html")).toBeNull();
  });

  it("accepts only hex colors and rejects scriptable values", () => {
    expect(sanitizeDiagramColor("#abc")).toBe("#abc");
    expect(sanitizeDiagramColor("#112233")).toBe("#112233");
    expect(sanitizeDiagramColor("url(javascript:alert(1))")).toBeUndefined();
    expect(sanitizeDiagramColor("red; background:url(https://evil.example)")).toBeUndefined();
    expect(sanitizeDiagramColor("rgb(0,0,0)")).toBeUndefined();
    expect(sanitizeDiagramColor(42)).toBeUndefined();
  });

  it("rejects empty, oversized, and unknown diagram sources", () => {
    expect(parseDiagram("mermaid", "")).toBeNull();
    expect(parseDiagram("mermaid", "   ")).toBeNull();
    expect(parseDiagram("mermaid", "pie title Pets")).toBeNull();
    const huge = `flowchart TD\n${"A --> B\n".repeat(DIAGRAM_LIMITS.sourceChars)}`;
    expect(huge.length).toBeGreaterThan(DIAGRAM_LIMITS.sourceChars);
    expect(parseDiagram("mermaid", huge)).toBeNull();
  });

  it("rejects diagrams over the node and edge limits", () => {
    const nodes = Array.from({ length: DIAGRAM_LIMITS.nodes + 2 }, (_, i) => `n${i}[Node ${i}]`).join("\n");
    expect(parseDiagram("mermaid", `flowchart TD\n${nodes}`)).toBeNull();
    const edges = Array.from({ length: DIAGRAM_LIMITS.edges + 2 }, (_, i) => `a --> b${i}`).join("\n");
    expect(parseDiagram("mermaid", `flowchart LR\n${edges}`)).toBeNull();
  });
});

describe("mermaid parsing", () => {
  it("parses a flowchart with shapes, chained edges, labels, and layout bounds", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "flowchart TD",
        "  A[Start here] --> B{Is it ready?}",
        "  B -->|yes| C((Ship it))",
        "  B -.->|no| D(Wait)",
        "  C --> D",
        "  %% a comment",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.kind).toBe("mermaid");
    expect(spec!.nodes.map((node) => node.id)).toEqual(["A", "B", "C", "D"]);
    expect(spec!.nodes.find((node) => node.id === "A")?.shape).toBe("rect");
    expect(spec!.nodes.find((node) => node.id === "B")?.shape).toBe("diamond");
    expect(spec!.nodes.find((node) => node.id === "C")?.shape).toBe("ellipse");
    expect(spec!.nodes.find((node) => node.id === "D")?.shape).toBe("round");
    expect(spec!.nodes.find((node) => node.id === "A")?.label).toBe("Start here");
    const labelled = spec!.edges.find((edge) => edge.label === "yes");
    expect(labelled?.dashed).toBe(false);
    expect(spec!.edges.find((edge) => edge.label === "no")?.dashed).toBe(true);
    // Edges point from the source node center towards the target node center.
    const a = spec!.nodes.find((node) => node.id === "A")!;
    const b = spec!.nodes.find((node) => node.id === "B")!;
    const ab = spec!.edges.find((edge) => edge.label === "");
    expect(ab?.x1).toBe(a.x + a.w / 2);
    expect(ab?.y2).toBe(b.y + b.h / 2);
    expect(b.y).toBeGreaterThan(a.y);
    expect(spec!.width).toBeLessThanOrEqual(DIAGRAM_LIMITS.canvas);
    expect(spec!.height).toBeLessThanOrEqual(DIAGRAM_LIMITS.canvas);
  });

  it("lays out left-to-right graphs and keeps cycles inside the bounded canvas", () => {
    const spec = parseDiagram("mermaid", "flowchart LR\n  A --> B --> C\n  C --> A\n  C --> D");
    expect(spec).not.toBeNull();
    const byId = new Map(spec!.nodes.map((node) => [node.id, node]));
    expect(byId.get("B")!.x).toBeGreaterThan(byId.get("A")!.x);
    expect(byId.get("C")!.x).toBeGreaterThan(byId.get("B")!.x);
    for (const node of spec!.nodes) {
      expect(node.x).toBeGreaterThanOrEqual(0);
      expect(node.y).toBeGreaterThanOrEqual(0);
      expect(node.x + node.w).toBeLessThanOrEqual(DIAGRAM_LIMITS.canvas);
      expect(node.y + node.h).toBeLessThanOrEqual(DIAGRAM_LIMITS.canvas);
    }
  });

  it("parses sequence diagrams with participants and messages", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "sequenceDiagram",
        "  participant C as Client",
        "  participant S as Server",
        "  C->>S: GET /tabs",
        "  S-->>C: 200 ok",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.nodes.map((node) => node.label)).toEqual(["Client", "Server"]);
    expect(spec!.edges.map((edge) => edge.label)).toEqual(["GET /tabs", "200 ok"]);
    expect(spec!.edges[0].dashed).toBe(false);
    expect(spec!.edges[1].dashed).toBe(true);
    expect(spec!.edges[0].y1).toBeLessThan(spec!.edges[1].y1);
  });

  it("parses state diagrams including [*] start and end markers", () => {
    const spec = parseDiagram(
      "mermaid",
      ["stateDiagram-v2", "  [*] --> Idle", "  Idle --> Running: start", "  Running --> [*]"].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.nodes.map((node) => node.id)).toEqual(["__start", "Idle", "Running", "__end"]);
    expect(spec!.nodes.find((node) => node.id === "__start")?.shape).toBe("ellipse");
    expect(spec!.edges.map((edge) => edge.label)).toEqual(["", "start", ""]);
  });

  it("parses class diagrams with members, annotations, relations, and labels", () => {
    const source = [
      "classDiagram",
      "  class Animal {",
      "    +String name",
      "    +eat()",
      "  }",
      "  class Duck",
      "  <<interface>> Swimmer",
      "  Animal <|-- Duck : inherits",
      "  Animal *-- Leg",
      "  Animal o-- Wing",
      "  Duck --> Pond : swims",
      "  Swimmer ..> Duck",
      "  Animal : +mating()",
      '  note for Animal "ignored note"',
    ].join("\n");
    const spec = parseDiagram("mermaid", source);
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid class diagram");
    const ids = spec!.nodes.map((node) => node.id);
    expect(ids).toEqual(expect.arrayContaining(["Animal", "Duck", "Swimmer", "Leg", "Wing", "Pond"]));
    expect(ids).not.toContain("note");
    const animal = spec!.nodes.find((node) => node.id === "Animal")!;
    expect(animal.detail).toEqual(["+String name", "+eat()", "+mating()"]);
    expect(animal.h).toBe(32 + 3 * 14 + 8);
    expect(spec!.nodes.find((node) => node.id === "Swimmer")?.detail).toEqual(["<<interface>>"]);
    expect(spec!.nodes.find((node) => node.id === "Duck")?.detail).toBeUndefined();

    const center = (id: string) => {
      const node = spec!.nodes.find((item) => item.id === id)!;
      return { x: node.x + node.w / 2, y: node.y + node.h / 2 };
    };
    const inheritance = spec!.edges.find((edge) => edge.label === "inherits")!;
    expect(inheritance.marker).toBe("triangle");
    expect(inheritance.dashed).toBe(false);
    expect(inheritance.x1).toBeCloseTo(center("Duck").x);
    expect(inheritance.x2).toBeCloseTo(center("Animal").x);

    const composition = spec!.edges.find((edge) => edge.marker === "filledDiamond")!;
    expect(composition.x1).toBeCloseTo(center("Leg").x);
    expect(composition.x2).toBeCloseTo(center("Animal").x);

    expect(spec!.edges.find((edge) => edge.marker === "diamond")!.x1).toBeCloseTo(center("Wing").x);

    const association = spec!.edges.find((edge) => edge.label === "swims")!;
    expect(association.marker).toBe("arrow");
    expect(association.dashed).toBe(false);
    expect(association.x1).toBeCloseTo(center("Duck").x);

    const dependency = spec!.edges.find((edge) => edge.dashed && edge.label === "")!;
    expect(dependency.marker).toBe("arrow");
    expect(dependency.x1).toBeCloseTo(center("Swimmer").x);
    expect(dependency.x2).toBeCloseTo(center("Duck").x);

    expect(spec!.edges).toHaveLength(5);
    for (const node of spec!.nodes) {
      expect(node.x).toBeGreaterThanOrEqual(0);
      expect(node.y).toBeGreaterThanOrEqual(0);
      expect(node.x + node.w).toBeLessThanOrEqual(spec!.width);
      expect(node.y + node.h).toBeLessThanOrEqual(spec!.height);
    }
  });

  it("caps class member rows and the class node count", () => {
    const members = Array.from({ length: 30 }, (_, i) => `    +member${i}()`);
    const many = Array.from({ length: 80 }, (_, i) => `  class C${i}`);
    const source = ["classDiagram", "  class Big {", ...members, "  }", ...many].join("\n");
    const spec = parseDiagram("mermaid", source);
    expect(spec).not.toBeNull();
    expect(spec!.nodes.find((node) => node.id === "Big")?.detail).toHaveLength(12);
    expect(spec!.nodes.length).toBeLessThanOrEqual(DIAGRAM_LIMITS.nodes);
  });

  it("rejects an empty class diagram and strips hostile member markup", () => {
    expect(parseDiagram("mermaid", "classDiagram")).toBeNull();
    const spec = parseDiagram(
      "mermaid",
      ["classDiagram", "  class A {", "    +<script>window.__pwned=1</script>safe()", "  }"].join("\n"),
    );
    expect(spec).not.toBeNull();
    const detail = spec!.nodes[0].detail ?? [];
    expect(detail.join(" ")).toContain("safe()");
    expect(detail.join(" ")).not.toContain("<script");
  });

  it("parses ER diagrams with entities, attribute rows, aliases, and cardinality-labelled relations", () => {
    const source = [
      "erDiagram",
      "  CUSTOMER ||--o{ ORDER : places",
      "  ORDER ||--|{ LINE_ITEM : contains",
      "  CUSTOMER }|..o| ADDRESS : has",
      "  p[Person] {",
      "    string name PK",
      "    int age",
      "  }",
      '  note for CUSTOMER "ignored note"',
    ].join("\n");
    const spec = parseDiagram("mermaid", source);
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid ER diagram");
    const ids = spec!.nodes.map((node) => node.id);
    expect(ids).toEqual(expect.arrayContaining(["CUSTOMER", "ORDER", "LINE_ITEM", "ADDRESS", "p"]));
    expect(ids).not.toContain("note");
    const person = spec!.nodes.find((node) => node.id === "p")!;
    expect(person.label).toBe("Person");
    expect(person.detail).toEqual(["string name PK", "int age"]);
    expect(person.h).toBe(32 + 2 * 14 + 8);

    const places = spec!.edges.find((edge) => edge.label.startsWith("places"))!;
    expect(places.label).toBe("places (1 to 0..n)");
    expect(places.dashed).toBe(false);
    expect(places.marker).toBe("none");
    expect(spec!.edges.find((edge) => edge.label.startsWith("contains"))?.label).toBe("contains (1 to 1..n)");
    const has = spec!.edges.find((edge) => edge.label.startsWith("has"))!;
    expect(has.label).toBe("has (1..n to 0..1)");
    expect(has.dashed).toBe(true);
    expect(spec!.edges).toHaveLength(3);
    for (const node of spec!.nodes) {
      expect(node.x).toBeGreaterThanOrEqual(0);
      expect(node.y).toBeGreaterThanOrEqual(0);
      expect(node.x + node.w).toBeLessThanOrEqual(spec!.width);
      expect(node.y + node.h).toBeLessThanOrEqual(spec!.height);
    }
  });

  it("caps ER attribute rows and the entity node count", () => {
    const attributes = Array.from({ length: 30 }, (_, i) => `    string col${i}`);
    const many = Array.from({ length: 80 }, (_, i) => `  E${i}`);
    const source = ["erDiagram", "  Big {", ...attributes, "  }", ...many].join("\n");
    const spec = parseDiagram("mermaid", source);
    expect(spec).not.toBeNull();
    expect(spec!.nodes.find((node) => node.id === "Big")?.detail).toHaveLength(12);
    expect(spec!.nodes.length).toBeLessThanOrEqual(DIAGRAM_LIMITS.nodes);
  });

  it("rejects an empty ER diagram and strips hostile attribute markup", () => {
    expect(parseDiagram("mermaid", "erDiagram")).toBeNull();
    const spec = parseDiagram(
      "mermaid",
      ["erDiagram", "  A {", "    string <script>window.__pwned=1</script>name", "  }"].join("\n"),
    );
    expect(spec).not.toBeNull();
    const detail = spec!.nodes[0].detail ?? [];
    expect(detail.join(" ")).toContain("name");
    expect(detail.join(" ")).not.toContain("<script");
  });

  it("parses pie charts with slices, percentages, angles, colors, and showData", () => {
    const source = [
      "pie showData title Pets adopted",
      '  "Dogs" : 50',
      '  "Cats" : 30',
      '  "Rats" : 20',
      "  %% comment",
    ].join("\n");
    const spec = parseDiagram("mermaid", source);
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid pie chart");
    expect(spec!.nodes).toHaveLength(0);
    expect(spec!.edges).toHaveLength(0);
    const pie = spec!.pie!;
    expect(pie.title).toBe("Pets adopted");
    expect(pie.showData).toBe(true);
    expect(pie.slices.map((slice) => [slice.label, slice.value, slice.percent])).toEqual([
      ["Dogs", 50, 50],
      ["Cats", 30, 30],
      ["Rats", 20, 20],
    ]);
    expect(pie.slices[0].startAngle).toBeCloseTo(-Math.PI / 2, 5);
    expect(pie.slices[2].endAngle).toBeCloseTo(Math.PI * 1.5, 5);
    expect(new Set(pie.slices.map((slice) => slice.color)).size).toBe(3);
    expect(pie.radius).toBeGreaterThan(0);
    expect(pie.cx - pie.radius).toBeGreaterThanOrEqual(0);
    expect(pie.cx + pie.radius).toBeLessThanOrEqual(spec!.width);
    expect(spec!.width).toBeLessThanOrEqual(DIAGRAM_LIMITS.canvas);
    expect(spec!.height).toBeLessThanOrEqual(DIAGRAM_LIMITS.canvas);
  });

  it("supports plain pie headers, fractional values, and unquoted labels", () => {
    const spec = parseDiagram("mermaid", ["pie", '"Only": 12.5', "Other : 3.5"].join("\n"));
    expect(spec).not.toBeNull();
    const pie = spec!.pie!;
    expect(pie.title).toBe("");
    expect(pie.showData).toBe(false);
    expect(pie.slices.map((slice) => slice.label)).toEqual(["Only", "Other"]);
    expect(pie.slices[0].value).toBe(12.5);
    expect(pie.slices.map((slice) => slice.percent)).toEqual([78.1, 21.9]);
    expect(pie.slices[1].endAngle).toBeCloseTo(Math.PI * 1.5, 5);
  });

  it("rejects empty pie charts and caps the slice count", () => {
    expect(parseDiagram("mermaid", "pie")).toBeNull();
    expect(parseDiagram("mermaid", 'pie title Empty\n  "None" : 0')).toBeNull();
    const slices = Array.from({ length: DIAGRAM_LIMITS.pieSlices + 1 }, (_, i) => `  "S${i}" : 1`);
    expect(parseDiagram("mermaid", ["pie", ...slices].join("\n"))).toBeNull();
    const capped = Array.from({ length: DIAGRAM_LIMITS.pieSlices }, (_, i) => `  "S${i}" : 1`);
    expect(parseDiagram("mermaid", ["pie", ...capped].join("\n"))?.pie?.slices).toHaveLength(DIAGRAM_LIMITS.pieSlices);
  });

  it("strips hostile markup from pie labels", () => {
    const spec = parseDiagram("mermaid", ["pie", '  "<script>window.__pwned=1</script>Dogs" : 5'].join("\n"));
    expect(spec).not.toBeNull();
    expect(spec!.pie!.slices[0].label).toBe("Dogs");
    expect(spec!.pie!.slices[0].label).not.toContain("<script");
  });

  it("parses xychart-beta with title, labelled axes, categories, and bar and line series", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "xychart-beta",
        '  title "Sales Revenue"',
        '  x-axis "Month" [jan, feb, mar]',
        '  y-axis "Revenue" 4000 --> 11000',
        "  bar [5000, 6000, 7500]",
        "  line [5200, 6400, 7000]",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid xychart");
    expect(spec!.nodes).toHaveLength(0);
    expect(spec!.edges).toHaveLength(0);
    const chart = spec!.xyChart!;
    expect(chart.title).toBe("Sales Revenue");
    expect(chart.xLabel).toBe("Month");
    expect(chart.yLabel).toBe("Revenue");
    expect(chart.categories).toEqual(["jan", "feb", "mar"]);
    expect(chart.series.map((series) => [series.kind, series.name, series.values])).toEqual([
      ["bar", "Bar", [5000, 6000, 7500]],
      ["line", "Line", [5200, 6400, 7000]],
    ]);
    expect(chart.min).toBe(4000);
    expect(chart.max).toBe(11000);
    expect(chart.horizontal).toBe(false);
    expect(new Set(chart.series.map((series) => series.color)).size).toBe(2);
  });

  it("supports horizontal xychart, inferred categories, and derived bounds", () => {
    const spec = parseDiagram("mermaid", ["xychart-beta horizontal", "bar [4, 8, 6]", "line [5, 7, 6]"].join("\n"));
    expect(spec).not.toBeNull();
    const chart = spec!.xyChart!;
    expect(chart.horizontal).toBe(true);
    expect(chart.categories).toEqual(["1", "2", "3"]);
    expect(chart.min).toBe(0);
    expect(chart.max).toBeGreaterThanOrEqual(8);
    expect(chart.series).toHaveLength(2);
  });

  it("rejects invalid xychart input and caps categories and series", () => {
    expect(parseDiagram("mermaid", "xychart-beta")).toBeNull();
    expect(parseDiagram("mermaid", ["xychart-beta", "x-axis [a, b]", "bar [1, 2, 3]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["xychart-beta", "x-axis [a, b]", "bar [1, nope]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["xychart-beta", "y-axis 5 --> 5", "x-axis [a]", "bar [5]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["xychart-beta horizontal wide", "bar [1]"].join("\n"))).toBeNull();
    const many = Array.from({ length: DIAGRAM_LIMITS.xyCategories + 1 }, (_, index) => `c${index}`).join(", ");
    const manyValues = Array.from({ length: DIAGRAM_LIMITS.xyCategories + 1 }, () => "1").join(", ");
    expect(parseDiagram("mermaid", ["xychart-beta", `x-axis [${many}]`, `bar [${manyValues}]`].join("\n"))).toBeNull();
    const fiveSeries = ["xychart-beta", "x-axis [a]", ...Array.from({ length: DIAGRAM_LIMITS.xySeries + 1 }, () => "bar [1]")].join("\n");
    expect(parseDiagram("mermaid", fiveSeries)).toBeNull();
    const categories = Array.from({ length: DIAGRAM_LIMITS.xyCategories }, (_, index) => `c${index}`).join(", ");
    const values = Array.from({ length: DIAGRAM_LIMITS.xyCategories }, () => "1").join(", ");
    const capped = parseDiagram(
      "mermaid",
      ["xychart-beta", `x-axis [${categories}]`, ...Array.from({ length: DIAGRAM_LIMITS.xySeries }, () => `bar [${values}]`)].join("\n"),
    );
    expect(capped?.xyChart?.series).toHaveLength(DIAGRAM_LIMITS.xySeries);
    expect(capped?.xyChart?.series.reduce((sum, series) => sum + series.values.length, 0)).toBe(DIAGRAM_LIMITS.xyPoints);
  });

  it("strips hostile markup from xychart labels", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "xychart-beta",
        '  title "<script>window.__pwned=1</script>Latency"',
        "  x-axis [<img src=x onerror=alert(1)>Jan, Feb]",
        "  bar [1, 2]",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.xyChart!.title).toBe("Latency");
    expect(spec!.xyChart!.categories[0]).toBe("Jan");
    expect(spec!.xyChart!.categories.join(" ")).not.toContain("<");
  });

  it("parses gantt charts with sections, dependencies, durations, and milestones", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "gantt",
        '  title "Release plan"',
        "  dateFormat YYYY-MM-DD",
        "  section Build",
        "  Draft plan :done, d1, 2026-01-05, 2d",
        "  Build :active, b1, after d1, 4d",
        "  section Ship",
        "  Announce :milestone, m1, 2026-01-12, 0d",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid Gantt chart");
    const chart = spec!.gantt!;
    expect(chart.title).toBe("Release plan");
    expect(chart.sections).toEqual(["Build", "Ship"]);
    expect(chart.span).toBe(7);
    expect(chart.tasks.map((task) => [task.id, task.start, task.end, task.status, task.milestone])).toEqual([
      ["d1", 0, 2, "done", false],
      ["b1", 2, 6, "active", false],
      ["m1", 7, 7, "normal", true],
    ]);
    expect(new Set(chart.tasks.map((task) => task.color)).size).toBe(2);
    expect(spec!.nodes).toHaveLength(0);
    expect(spec!.edges).toHaveLength(0);
  });

  it("supports default dates, previous-task chaining, and ungrouped gantt tasks", () => {
    const spec = parseDiagram(
      "mermaid",
      ["gantt", "  Task A : 2026-02-01, 3d", "  Task B : 2d", "  Task C : 1w"].join("\n"),
    );
    expect(spec).not.toBeNull();
    const chart = spec!.gantt!;
    expect(chart.sections).toEqual([]);
    expect(chart.span).toBe(12);
    expect(chart.tasks.map((task) => [task.start, task.end])).toEqual([
      [0, 3],
      [3, 5],
      [5, 12],
    ]);
  });

  it("rejects invalid gantt input and caps tasks, sections, and span", () => {
    expect(parseDiagram("mermaid", "gantt")).toBeNull();
    expect(parseDiagram("mermaid", ["gantt", "  Task : 2026-02-31, 2d"].join("\n"))).toBeNull();
    expect(
      parseDiagram("mermaid", ["gantt", "  dateFormat DD-MM-YYYY", "  Task : 01-02-2026, 2d"].join("\n")),
    ).toBeNull();
    expect(
      parseDiagram("mermaid", ["gantt", "  A : a1, 2026-02-01, 3d", "  B : after missing, 2d"].join("\n")),
    ).toBeNull();
    expect(
      parseDiagram("mermaid", ["gantt", "  A : a1, 2026-02-01, 3d", "  B : a1, 2026-02-05, 1d"].join("\n")),
    ).toBeNull();
    expect(
      parseDiagram("mermaid", ["gantt", "  A : 2000-01-01, 1d", "  B : 2020-01-01, 1d"].join("\n")),
    ).toBeNull();
    const many = Array.from(
      { length: DIAGRAM_LIMITS.ganttTasks + 1 },
      (_, index) => `  T${index} : t${index}, 2026-01-01, 1d`,
    );
    expect(parseDiagram("mermaid", ["gantt", ...many].join("\n"))).toBeNull();
    const allowed = many.slice(0, DIAGRAM_LIMITS.ganttTasks);
    expect(parseDiagram("mermaid", ["gantt", ...allowed].join("\n"))?.gantt?.tasks).toHaveLength(
      DIAGRAM_LIMITS.ganttTasks,
    );
    const sections = Array.from({ length: DIAGRAM_LIMITS.ganttSections + 1 }, (_, index) => `  section S${index}`);
    expect(
      parseDiagram("mermaid", ["gantt", ...sections, "  Task : 2026-01-01, 1d"].join("\n")),
    ).toBeNull();
  });

  it("strips hostile markup from gantt labels", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "gantt",
        '  title "<script>window.__pwned=1</script>Plan"',
        "  section <img src=x onerror=alert(1)>Build",
        "  Task <b>Name</b> : 2026-01-01, 1d",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.gantt!.title).toBe("Plan");
    expect(spec!.gantt!.sections[0]).toBe("Build");
    expect(spec!.gantt!.tasks[0].name).toBe("Task Name");
    expect(spec!.gantt!.sections.join(" ")).not.toContain("<");
  });

  it("parses mermaid timelines with sections, periods, and multiple events", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "timeline",
        '  title "Release history"',
        "  section 2025",
        "    Q1 : Kickoff : Draft plan",
        "    Q2 : Beta",
        "  section 2026",
        "    Q1 : Launch",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid timeline");
    const timeline = spec!.timeline!;
    expect(timeline.title).toBe("Release history");
    expect(timeline.sections).toEqual(["2025", "2026"]);
    expect(timeline.periods.map((period) => [period.label, period.section, period.events])).toEqual([
      ["Q1", "2025", ["Kickoff", "Draft plan"]],
      ["Q2", "2025", ["Beta"]],
      ["Q1", "2026", ["Launch"]],
    ]);
    expect(new Set(timeline.periods.map((period) => period.color)).size).toBe(3);
    expect(spec!.nodes).toHaveLength(0);
    expect(spec!.edges).toHaveLength(0);
  });

  it("parses ungrouped timelines and assigns the Other section when sections mix", () => {
    const spec = parseDiagram(
      "mermaid",
      ["timeline", "  2002 : LinkedIn", "  2004 : Facebook : Google", "  section Later", "  2020 : Remote work"].join(
        "\n",
      ),
    );
    expect(spec).not.toBeNull();
    const timeline = spec!.timeline!;
    expect(timeline.sections).toEqual(["Later", "Other"]);
    expect(timeline.periods.map((period) => [period.label, period.section, period.events.length])).toEqual([
      ["2002", "Other", 1],
      ["2004", "Other", 2],
      ["2020", "Later", 1],
    ]);
  });

  it("rejects invalid timeline input and caps periods, sections, and events per period", () => {
    expect(parseDiagram("mermaid", "timeline")).toBeNull();
    expect(parseDiagram("mermaid", ["timeline", "  no colon here"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["timeline", "  2002 :"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["timeline", "   : LinkedIn"].join("\n"))).toBeNull();
    const tooManyEvents = `  2002 : ${Array.from(
      { length: DIAGRAM_LIMITS.timelineEventsPerPeriod + 1 },
      (_, index) => `E${index}`,
    ).join(" : ")}`;
    expect(parseDiagram("mermaid", ["timeline", tooManyEvents].join("\n"))).toBeNull();
    const manyPeriods = Array.from({ length: DIAGRAM_LIMITS.timelinePeriods + 1 }, (_, index) => `  P${index} : E`);
    expect(parseDiagram("mermaid", ["timeline", ...manyPeriods].join("\n"))).toBeNull();
    const allowed = manyPeriods.slice(0, DIAGRAM_LIMITS.timelinePeriods);
    expect(parseDiagram("mermaid", ["timeline", ...allowed].join("\n"))?.timeline?.periods).toHaveLength(
      DIAGRAM_LIMITS.timelinePeriods,
    );
    const sections = Array.from({ length: DIAGRAM_LIMITS.timelineSections + 1 }, (_, index) => `  section S${index}`);
    expect(parseDiagram("mermaid", ["timeline", ...sections, "  P1 : E"].join("\n"))).toBeNull();
  });

  it("strips hostile markup from timeline labels", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "timeline",
        '  title "<script>window.__pwned=1</script>History"',
        "  section <img src=x onerror=alert(1)>Era",
        "  <b>Q1</b> : <i>Event</i>",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.timeline!.title).toBe("History");
    expect(spec!.timeline!.sections[0]).toBe("Era");
    expect(spec!.timeline!.periods[0].label).toBe("Q1");
    expect(spec!.timeline!.periods[0].events[0]).toBe("Event");
    expect(spec!.timeline!.periods[0].label).not.toContain("<");
  });

  it("parses mermaid journeys with sections, scores, actors, and colons in labels", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "journey",
        '  title "Checkout flow"',
        "  section Discover",
        "    Search product: 4: Shopper",
        "    Compare prices: 3: Shopper, Reviewer",
        "    Find: refine results: 4: Shopper",
        "  section Checkout",
        "    Enter address: 2: Shopper",
        "    Pay: 5: Shopper",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid journey");
    const journey = spec!.journey!;
    expect(journey.title).toBe("Checkout flow");
    expect(journey.sections).toEqual(["Discover", "Checkout"]);
    expect(journey.actors).toEqual(["Shopper", "Reviewer"]);
    expect(journey.steps.map((step) => [step.label, step.section, step.score, step.actors])).toEqual([
      ["Search product", "Discover", 4, ["Shopper"]],
      ["Compare prices", "Discover", 3, ["Shopper", "Reviewer"]],
      ["Find: refine results", "Discover", 4, ["Shopper"]],
      ["Enter address", "Checkout", 2, ["Shopper"]],
      ["Pay", "Checkout", 5, ["Shopper"]],
    ]);
    expect(journey.steps.map((step) => step.color)).toEqual([
      "#4f8fe8",
      "#8a8a2e",
      "#4f8fe8",
      "#c58a2a",
      "#3fa76b",
    ]);
    expect(spec!.nodes).toHaveLength(0);
    expect(spec!.edges).toHaveLength(0);
  });

  it("parses ungrouped journeys and assigns the Other section when sections mix", () => {
    const spec = parseDiagram(
      "mermaid",
      ["journey", "  Open app: 5: User", "  section Checkout", "  Pay: 4: User"].join("\n"),
    );
    expect(spec).not.toBeNull();
    const journey = spec!.journey!;
    expect(journey.sections).toEqual(["Checkout", "Other"]);
    expect(journey.steps.map((step) => [step.label, step.section])).toEqual([
      ["Open app", "Other"],
      ["Pay", "Checkout"],
    ]);
  });

  it("rejects invalid journey input and caps steps, sections, and actors", () => {
    expect(parseDiagram("mermaid", "journey")).toBeNull();
    expect(parseDiagram("mermaid", ["journey", "  no score here"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["journey", "  Task: 6: User"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["journey", "  Task: 0: User"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["journey", "  Task: 4.5: User"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["journey", "  Task: 4:"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["journey", "  : 4: User"].join("\n"))).toBeNull();
    const tooManyActors = `  Task: 4: ${Array.from(
      { length: DIAGRAM_LIMITS.journeyActorsPerStep + 1 },
      (_, index) => `Actor${index}`,
    ).join(", ")}`;
    expect(parseDiagram("mermaid", ["journey", tooManyActors].join("\n"))).toBeNull();
    const manySteps = Array.from({ length: DIAGRAM_LIMITS.journeySteps + 1 }, (_, index) => `  Step ${index}: 3: User`);
    expect(parseDiagram("mermaid", ["journey", ...manySteps].join("\n"))).toBeNull();
    const allowed = manySteps.slice(0, DIAGRAM_LIMITS.journeySteps);
    expect(parseDiagram("mermaid", ["journey", ...allowed].join("\n"))?.journey?.steps).toHaveLength(
      DIAGRAM_LIMITS.journeySteps,
    );
    const sections = Array.from({ length: DIAGRAM_LIMITS.journeySections + 1 }, (_, index) => `  section S${index}`);
    expect(parseDiagram("mermaid", ["journey", ...sections, "  Step: 3: User"].join("\n"))).toBeNull();
    const manyActors = Array.from(
      { length: DIAGRAM_LIMITS.journeyActors + 1 },
      (_, index) => `  Step ${index}: 3: Actor${index}`,
    );
    expect(parseDiagram("mermaid", ["journey", ...manyActors].join("\n"))).toBeNull();
  });

  it("strips hostile markup from journey labels", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "journey",
        '  title "<script>window.__pwned=1</script>Flow"',
        "  section <img src=x onerror=alert(1)>Start",
        "  <b>Open app</b>: 4: <i>User</i>",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.journey!.title).toBe("Flow");
    expect(spec!.journey!.sections[0]).toBe("Start");
    expect(spec!.journey!.steps[0].label).toBe("Open app");
    expect(spec!.journey!.steps[0].actors[0]).toBe("User");
    expect(spec!.journey!.steps[0].label).not.toContain("<");
  });

  it("parses mermaid quadrant charts with axes, quadrant labels, and bounded points", () => {
    const spec = parseDiagram(
      "mermaid",
      [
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
        "  Campaign: enterprise: [0.2, 0.1]",
        "  Campaign C: [0.8, 0.2]",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid quadrant chart");
    const quadrant = spec!.quadrant!;
    expect(quadrant.title).toBe("Campaign reach");
    expect([quadrant.xLow, quadrant.xHigh, quadrant.yLow, quadrant.yHigh]).toEqual([
      "Low Reach",
      "High Reach",
      "Low Engagement",
      "High Engagement",
    ]);
    expect(quadrant.quadrants).toEqual([
      "We should expand",
      "Need to promote",
      "Re-evaluate",
      "May be improved",
    ]);
    expect(quadrant.points.map((point) => [point.label, point.x, point.y, point.quadrant, point.color])).toEqual([
      ["Campaign A", 0.3, 0.6, 2, "#c58a2a"],
      ["Campaign B", 0.75, 0.8, 1, "#3fa76b"],
      ["Campaign: enterprise", 0.2, 0.1, 3, "#d45f57"],
      ["Campaign C", 0.8, 0.2, 4, "#4f8fe8"],
    ]);
    expect(spec!.nodes).toHaveLength(0);
    expect(spec!.edges).toHaveLength(0);
  });

  it("parses quadrant boundaries and optional axis and quadrant labels", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "quadrantChart",
        "  Center: [0.5, 0.5]",
        "  Top left: [0.49, 0.5]",
        "  Bottom right: [0.5, 0.49]",
        "  Bottom left: [0.49, 0.49]",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    const quadrant = spec!.quadrant!;
    expect(quadrant.quadrants).toEqual(["", "", "", ""]);
    expect([quadrant.xLow, quadrant.xHigh, quadrant.yLow, quadrant.yHigh]).toEqual(["", "", "", ""]);
    expect(quadrant.points.map((point) => [point.label, point.quadrant])).toEqual([
      ["Center", 1],
      ["Top left", 2],
      ["Bottom right", 4],
      ["Bottom left", 3],
    ]);
  });

  it("rejects invalid quadrant input and caps points", () => {
    expect(parseDiagram("mermaid", "quadrantChart")).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  No brackets"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  Bad: [1.1, 0.5]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  Bad: [-0.1, 0.5]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  Bad: [abc, 0.5]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  Bad: [0.5]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  Bad: [0.5, 0.5, 0.9]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  : [0.5, 0.5]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  x-axis Low High", "  Point: [0.5, 0.5]"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["quadrantChart", "  quadrant-1", "  Point: [0.5, 0.5]"].join("\n"))).toBeNull();
    const manyPoints = Array.from(
      { length: DIAGRAM_LIMITS.quadrantPoints + 1 },
      (_, index) => `  Point ${index}: [0.5, 0.5]`,
    );
    expect(parseDiagram("mermaid", ["quadrantChart", ...manyPoints].join("\n"))).toBeNull();
    const allowed = manyPoints.slice(0, DIAGRAM_LIMITS.quadrantPoints);
    expect(parseDiagram("mermaid", ["quadrantChart", ...allowed].join("\n"))?.quadrant?.points).toHaveLength(
      DIAGRAM_LIMITS.quadrantPoints,
    );
  });

  it("strips hostile markup from quadrant labels", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "quadrantChart",
        '  title "<script>window.__pwned=1</script>Reach"',
        "  x-axis <img src=x onerror=alert(1)>Low --> High",
        "  quadrant-1 <b>Expand</b>",
        "  <i>Campaign A</i>: [0.3, 0.6]",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.quadrant!.title).toBe("Reach");
    expect(spec!.quadrant!.xLow).toBe("Low");
    expect(spec!.quadrant!.quadrants[0]).toBe("Expand");
    expect(spec!.quadrant!.points[0].label).toBe("Campaign A");
    expect(spec!.quadrant!.points[0].label).not.toContain("<");
  });

  it("parses mermaid git graphs with branches, merges, tags, and commit types", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "gitGraph",
        '  title "Release flow"',
        '  commit id: "alpha"',
        '  commit id: "beta" tag: "v1.0"',
        "  branch develop",
        '  commit id: "gamma" type: HIGHLIGHT',
        "  checkout main",
        '  commit id: "delta"',
        '  merge develop id: "merge-dev" tag: "v1.1"',
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid git graph");
    const graph = spec!.gitGraph!;
    expect(graph.title).toBe("Release flow");
    expect(graph.branches.map((branch) => [branch.name, branch.lane, branch.color])).toEqual([
      ["main", 0, "#4f8fe8"],
      ["develop", 1, "#3fa76b"],
    ]);
    expect(
      graph.commits.map((commit) => [
        commit.id,
        commit.branch,
        commit.lane,
        commit.parent,
        commit.mergeParent,
        commit.tag,
        commit.type,
      ]),
    ).toEqual([
      ["alpha", "main", 0, null, null, "", "normal"],
      ["beta", "main", 0, 0, null, "v1.0", "normal"],
      ["gamma", "develop", 1, 1, null, "", "highlight"],
      ["delta", "main", 0, 1, null, "", "normal"],
      ["merge-dev", "main", 0, 3, 2, "v1.1", "normal"],
    ]);
    expect(spec!.nodes).toHaveLength(0);
    expect(spec!.edges).toHaveLength(0);
    expect(spec!.width).toBe(760);
    expect(spec!.height).toBe(152);
    expect(graph.columnWidth).toBe(128);
  });

  it("parses git graph switch, cherry-pick, and generated commit ids", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "gitGraph",
        "  commit",
        "  branch feature",
        '  commit id: "feat-1"',
        "  switch main",
        '  cherry-pick id: "feat-1" tag: "picked"',
        "  commit",
      ].join("\n"),
    );
    const graph = spec!.gitGraph!;
    expect(graph.commits.map((commit) => [commit.id, commit.branch, commit.lane, commit.parent, commit.tag])).toEqual([
      ["#1", "main", 0, null, ""],
      ["feat-1", "feature", 1, 0, ""],
      ["feat-1", "main", 0, 0, "picked"],
      ["#4", "main", 0, 2, ""],
    ]);
  });

  it("rejects invalid git graph input and caps commits and branches", () => {
    expect(parseDiagram("mermaid", "gitGraph")).toBeNull();
    expect(parseDiagram("mermaid", ["gitGraph", "  commit bogus"].join("\n"))).toBeNull();
    expect(
      parseDiagram("mermaid", ["gitGraph", '  commit id: "a"', '  commit id: "a"'].join("\n")),
    ).toBeNull();
    expect(parseDiagram("mermaid", ["gitGraph", "  checkout nope", "  commit"].join("\n"))).toBeNull();
    expect(
      parseDiagram("mermaid", ["gitGraph", "  branch dev", "  branch dev", "  commit"].join("\n")),
    ).toBeNull();
    expect(
      parseDiagram("mermaid", ["gitGraph", '  commit id: "a" type: SIDEWAYS'].join("\n")),
    ).toBeNull();
    expect(parseDiagram("mermaid", ["gitGraph", "  commit", "  merge main"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["gitGraph", "  commit", "  merge other"].join("\n"))).toBeNull();
    expect(
      parseDiagram("mermaid", ["gitGraph", '  commit id: "a"', '  cherry-pick id: "zzz"'].join("\n")),
    ).toBeNull();
    expect(
      parseDiagram("mermaid", ["gitGraph", '  commit id: "a"', '  cherry-pick id: "a" parent: "zzz"'].join("\n")),
    ).toBeNull();
    const manyCommits = Array.from({ length: DIAGRAM_LIMITS.gitgraphCommits + 1 }, (_, index) => `  commit id: "c${index}"`);
    expect(parseDiagram("mermaid", ["gitGraph", ...manyCommits].join("\n"))).toBeNull();
    const allowedCommits = manyCommits.slice(0, DIAGRAM_LIMITS.gitgraphCommits);
    expect(
      parseDiagram("mermaid", ["gitGraph", ...allowedCommits].join("\n"))?.gitGraph?.commits,
    ).toHaveLength(DIAGRAM_LIMITS.gitgraphCommits);
    const branches = Array.from(
      { length: DIAGRAM_LIMITS.gitgraphBranches },
      (_, index) => `  branch b${index}`,
    );
    expect(parseDiagram("mermaid", ["gitGraph", "  commit", ...branches].join("\n"))).toBeNull();
    expect(
      parseDiagram("mermaid", ["gitGraph", "  commit", ...branches.slice(0, -1)].join("\n"))?.gitGraph?.branches,
    ).toHaveLength(DIAGRAM_LIMITS.gitgraphBranches);
  });

  it("sizes git graph width by commit count and strips hostile markup", () => {
    const four = Array.from({ length: 4 }, (_, index) => `  commit id: "c${index}"`);
    const small = parseDiagram("mermaid", ["gitGraph", ...four].join("\n"))!;
    expect(small.width).toBe(760);
    expect(small.gitGraph!.columnWidth).toBe(160);
    const twelve = Array.from({ length: 12 }, (_, index) => `  commit id: "c${index}"`);
    const medium = parseDiagram("mermaid", ["gitGraph", ...twelve].join("\n"))!;
    expect(medium.gitGraph!.columnWidth).toBe(56);
    expect(medium.width).toBe(792);
    const forty = Array.from({ length: 40 }, (_, index) => `  commit id: "c${index}"`);
    const large = parseDiagram("mermaid", ["gitGraph", ...forty].join("\n"))!;
    expect(large.gitGraph!.columnWidth).toBe(56);
    expect(large.width).toBe(2360);
    const hostile = parseDiagram(
      "mermaid",
      [
        "gitGraph",
        '  title "<script>window.__pwned=1</script>Flow"',
        '  commit id: "<b>alpha</b>" tag: "<i>v1</i>"',
        '  branch "<img src=x onerror=alert(1)>dev"',
      ].join("\n"),
    )!;
    expect(hostile.gitGraph!.title).toBe("Flow");
    expect(hostile.gitGraph!.commits[0].id).toBe("alpha");
    expect(hostile.gitGraph!.commits[0].tag).toBe("v1");
    expect(hostile.gitGraph!.branches[1].name).toBe("dev");
    expect(JSON.stringify(hostile)).not.toContain("<");
  });

  it("parses mermaid mindmaps with indentation, shapes, and branch colors", () => {
    const spec = parseDiagram(
      "mermaid",
      [
        "mindmap",
        "  root((Agent workspace))",
        "    Research",
        "      Sources",
        "      ::icon(fa fa-book)",
        "      Notes",
        "    Build",
        "      ext[Extension]",
        "        mm{{Mindmap}}",
        "      br)Broker(",
        "    sh(Ship)",
        "  %% a comment",
      ].join("\n"),
    );
    expect(spec).not.toBeNull();
    expect(spec!.title).toBe("Mermaid mindmap");
    const mindmap = spec!.mindmap!;
    expect(mindmap.nodes.map((node) => [node.label, node.depth, node.parent])).toEqual([
      ["Agent workspace", 0, null],
      ["Research", 1, 0],
      ["Sources", 2, 1],
      ["Notes", 2, 1],
      ["Build", 1, 0],
      ["Extension", 2, 4],
      ["Mindmap", 3, 5],
      ["Broker", 2, 4],
      ["Ship", 1, 0],
    ]);
    expect(mindmap.levels).toBe(4);
    expect(mindmap.nodes[0].color).toBe("#4f8fe8");
    expect(mindmap.nodes[1].color).toBe("#3fa76b");
    expect(mindmap.nodes[2].color).toBe("#3fa76b");
    expect(mindmap.nodes[4].color).toBe("#c58a2a");
    expect(mindmap.nodes[8].color).toBe("#b05fc4");
    expect(mindmap.nodes[1].x).toBeLessThan(mindmap.nodes[2].x);
    expect(mindmap.nodes[2].y).toBe(29);
    expect(mindmap.nodes[1].y).toBe(46);
    expect(mindmap.nodes[3].y).toBe(63);
    expect(spec!.nodes).toHaveLength(0);
    expect(spec!.edges).toHaveLength(0);
    expect(spec!.width).toBe(716);
    expect(spec!.height).toBe(214);
    const hostile = parseDiagram(
      "mermaid",
      [
        "mindmap",
        "  root(<img src=x onerror=alert(1)>Root)",
        "    <script>window.__pwned=1</script>Child",
      ].join("\n"),
    );
    expect(hostile?.mindmap?.nodes[0].label).toBe("Root");
    expect(hostile?.mindmap?.nodes[1].label).toBe("Child");
    expect(JSON.stringify(hostile)).not.toContain("<");
  });

  it("rejects invalid mindmap input and caps nodes and depth", () => {
    expect(parseDiagram("mermaid", "mindmap")).toBeNull();
    expect(parseDiagram("mermaid", ["mindmap", "  root", "  second root"].join("\n"))).toBeNull();
    expect(parseDiagram("mermaid", ["mindmap", "  root", "    x[]"].join("\n"))).toBeNull();
    const many = Array.from({ length: DIAGRAM_LIMITS.mindmapNodes }, (_, index) => `    n${index}`);
    expect(parseDiagram("mermaid", ["mindmap", "  root", ...many].join("\n"))).toBeNull();
    expect(
      parseDiagram("mermaid", ["mindmap", "  root", ...many.slice(0, -1)].join("\n"))?.mindmap?.nodes,
    ).toHaveLength(DIAGRAM_LIMITS.mindmapNodes);
    const chain = (depth: number) => {
      const lines = ["mindmap", "  root"];
      for (let i = 1; i <= depth; i += 1) lines.push(`${"  ".repeat(i + 1)}level ${i}`);
      return lines.join("\n");
    };
    expect(parseDiagram("mermaid", chain(DIAGRAM_LIMITS.mindmapDepth + 1))).toBeNull();
    expect(parseDiagram("mermaid", chain(DIAGRAM_LIMITS.mindmapDepth))?.mindmap?.levels).toBe(
      DIAGRAM_LIMITS.mindmapDepth + 1,
    );
  });

  it("strips tags and caps long labels", () => {
    const long = "x".repeat(400);
    const spec = parseDiagram("mermaid", `flowchart TD\n  A["<script>alert(1)</script>${long}"]`);
    expect(spec).not.toBeNull();
    const label = spec!.nodes[0].label;
    expect(label).not.toContain("<");
    expect(label.length).toBeLessThanOrEqual(DIAGRAM_LIMITS.labelChars);
  });
});

describe("draw.io parsing", () => {
  const validXml = `<mxGraphModel><root>
    <mxCell id="start" value="Start" style="rounded=1;fillColor=#dae8fc;strokeColor=#6c8ebf;" vertex="1" parent="1"><mxGeometry x="40" y="40" width="120" height="50" as="geometry"/></mxCell>
    <mxCell id="check" value="&lt;b&gt;Check&lt;/b&gt; it" style="rhombus;fillColor=url(javascript:alert(1));" vertex="1" parent="1"><mxGeometry x="240" y="40" width="140" height="70" as="geometry"/></mxCell>
    <mxCell id="edge1" value="pass" style="dashed=1;" edge="1" parent="1" source="start" target="check"><mxGeometry relative="1" as="geometry"/></mxCell>
  </root></mxGraphModel>`;

  it("parses vertices, edges, labels, and safe colors", () => {
    const spec = parseDiagram("drawio", validXml);
    expect(spec).not.toBeNull();
    expect(spec!.nodes).toHaveLength(2);
    const start = spec!.nodes.find((node) => node.id === "start")!;
    expect(start.shape).toBe("round");
    expect(start.fill).toBe("#dae8fc");
    const check = spec!.nodes.find((node) => node.id === "check")!;
    expect(check.shape).toBe("diamond");
    expect(check.label).toBe("Check it");
    expect(check.fill).toBeUndefined();
    expect(spec!.edges).toHaveLength(1);
    expect(spec!.edges[0].label).toBe("pass");
    expect(spec!.edges[0].dashed).toBe(true);
    expect(spec!.nodes.every((node) => node.x >= 0 && node.y >= 0)).toBe(true);
  });

  it("rejects DOCTYPE, ENTITY, malformed XML, and non-diagrams", () => {
    expect(parseDiagram("drawio", `<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]>${validXml}`)).toBeNull();
    expect(parseDiagram("drawio", "<mxGraphModel><root>")).toBeNull();
    expect(parseDiagram("drawio", "<svg><rect/></svg>")).toBeNull();
    expect(parseDiagram("drawio", JSON.stringify({ hello: "world" }))).toBeNull();
  });
});

describe("excalidraw parsing", () => {
  it("parses shapes, bound labels, arrows, and skips deleted elements", () => {
    const source = JSON.stringify({
      type: "excalidraw",
      elements: [
        { id: "box1", type: "rectangle", x: 100, y: 60, width: 160, height: 80, strokeColor: "#1e1e1e", backgroundColor: "#a5d8ff", roundness: { type: 3 } },
        { id: "label1", type: "text", x: 120, y: 80, width: 100, height: 20, text: "API", containerId: "box1" },
        { id: "box2", type: "ellipse", x: 360, y: 60, width: 140, height: 80, strokeColor: "#1e1e1e", backgroundColor: "transparent" },
        { id: "arrow1", type: "arrow", x: 260, y: 100, points: [[0, 0], [100, 0]], startBinding: { elementId: "box1" }, endBinding: { elementId: "box2" }, strokeStyle: "dashed" },
        { id: "gone", type: "rectangle", x: 0, y: 0, width: 10, height: 10, isDeleted: true },
      ],
    });
    const spec = parseDiagram("excalidraw", source);
    expect(spec).not.toBeNull();
    expect(spec!.nodes.map((node) => node.id)).toEqual(["box1", "box2"]);
    expect(spec!.nodes[0].label).toBe("API");
    expect(spec!.nodes[0].shape).toBe("round");
    expect(spec!.nodes[0].fill).toBe("#a5d8ff");
    expect(spec!.nodes[1].shape).toBe("ellipse");
    expect(spec!.nodes[1].fill).toBeUndefined();
    expect(spec!.edges).toHaveLength(1);
    expect(spec!.edges[0].dashed).toBe(true);
    // Bound arrow snaps to shape centers.
    expect(spec!.edges[0].x1).toBe(spec!.nodes[0].x + spec!.nodes[0].w / 2);
    expect(spec!.edges[0].x2).toBe(spec!.nodes[1].x + spec!.nodes[1].w / 2);
  });

  it("rejects malformed JSON, missing elements, and oversized documents", () => {
    expect(parseDiagram("excalidraw", "{nope")).toBeNull();
    expect(parseDiagram("excalidraw", "[]")).toBeNull();
    expect(parseDiagram("excalidraw", JSON.stringify({ elements: "nope" }))).toBeNull();
    const many = { elements: Array.from({ length: DIAGRAM_LIMITS.elements + 5 }, (_, i) => ({ id: `n${i}`, type: "rectangle", x: 0, y: 0, width: 10, height: 10 })) };
    expect(parseDiagram("excalidraw", JSON.stringify(many))).toBeNull();
  });

  it("rejects elements outside the bounded canvas", () => {
    const source = JSON.stringify({
      elements: [{ id: "far", type: "rectangle", x: 99999, y: 0, width: 10, height: 10 }],
    });
    expect(parseDiagram("excalidraw", source)).toBeNull();
  });
});
