import { describe, expect, it } from "vitest";
import { checkBlock } from "./ui-check";

const chart = (over: Record<string, unknown> = {}) =>
  JSON.stringify({ type: "bar", title: "Sales", labels: ["A", "B"], series: [{ name: "2025", values: [1, 2] }], ...over });

describe("checkBlock: chart", () => {
  it("accepts a chart the page can draw and says what it holds", async () => {
    const result = await checkBlock("chart", chart());
    expect(result).toEqual({ ok: true, summary: "bar chart, 2 labels, 1 series" });
  });

  it("names the series that has more values than labels", async () => {
    const result = await checkBlock("chart", chart({ series: [{ name: "a", values: [1, 2] }, { name: "b", values: [1, 2, 3] }] }));
    expect(result).toMatchObject({ ok: false });
    expect((result as { error: string }).error).toContain("series 2");
    expect((result as { error: string }).error).toContain("3 values");
    expect((result as { error: string }).error).toContain("2 labels");
  });

  it("names a type that is not bar or line", async () => {
    const result = await checkBlock("chart", chart({ type: "pie" }));
    expect((result as { error: string }).error).toContain('"pie"');
    expect((result as { error: string }).error).toContain("bar");
  });

  it("names a value that is not a finite number", async () => {
    const result = await checkBlock("chart", chart({ series: [{ name: "a", values: [1, "x"] }] }));
    expect((result as { error: string }).error).toContain("series 1");
    expect((result as { error: string }).error).toContain("value 2");
  });

  it("says where the JSON breaks", async () => {
    const result = await checkBlock("chart", '{"type":"bar",}');
    expect(result).toMatchObject({ ok: false });
    expect((result as { error: string }).error).toMatch(/JSON/);
  });

  it("refuses more than eight series with the limit in the words", async () => {
    const series = Array.from({ length: 9 }, (_, index) => ({ name: `s${index}`, values: [1, 2] }));
    const result = await checkBlock("chart", chart({ series }));
    expect((result as { error: string }).error).toContain("8");
  });

  it("refuses a stacked line chart", async () => {
    const result = await checkBlock("chart", chart({ type: "line", stacked: true }));
    expect((result as { error: string }).error).toContain("stacked");
  });
});

describe("checkBlock: ui", () => {
  it("accepts a checklist", async () => {
    const result = await checkBlock("ui", JSON.stringify({ kind: "checklist", items: [{ label: "One", checked: true }] }));
    expect(result).toEqual({ ok: true, summary: "checklist, 1 item" });
  });

  it("names a kind that does not exist and lists the five that do", async () => {
    const result = await checkBlock("ui", JSON.stringify({ kind: "table" }));
    const error = (result as { error: string }).error;
    expect(error).toContain('"table"');
    for (const kind of ["cards", "checklist", "counter", "slider", "tabs"]) expect(error).toContain(kind);
  });

  it("names the card that has a tone that does not exist", async () => {
    const result = await checkBlock("ui", JSON.stringify({ kind: "cards", cards: [{ label: "a", value: 1 }, { label: "b", value: 2, tone: "pink" }] }));
    const error = (result as { error: string }).error;
    expect(error).toContain("card 2");
    expect(error).toContain('"pink"');
  });

  it("names a slider whose value is outside its range", async () => {
    const result = await checkBlock("ui", JSON.stringify({ kind: "slider", label: "x", min: 0, max: 10, value: 11 }));
    const error = (result as { error: string }).error;
    expect(error).toContain("value");
    expect(error).toContain("0");
    expect(error).toContain("10");
  });

  it("names a counter with no range", async () => {
    const result = await checkBlock("ui", JSON.stringify({ kind: "counter", label: "x", min: 5, max: 5 }));
    expect((result as { error: string }).error).toContain("min");
  });

  it("refuses nine cards with the limit in the words", async () => {
    const cards = Array.from({ length: 9 }, (_, index) => ({ label: `c${index}`, value: index }));
    const result = await checkBlock("ui", JSON.stringify({ kind: "cards", cards }));
    expect((result as { error: string }).error).toContain("8");
  });
});

describe("checkBlock: diagrams", () => {
  it("accepts a flowchart through the real drawing code", async () => {
    const result = await checkBlock("mermaid", "flowchart LR\n  A --> B");
    expect(result).toMatchObject({ ok: true });
    expect((result as { summary: string }).summary).toContain("diagram");
  });

  it("returns the line of a mistake in a diagram", async () => {
    const result = await checkBlock("mermaid", "flowchart LR\n  A --> \n  B[oops");
    expect(result).toMatchObject({ ok: false });
  });

  it("says when the kind of diagram is unknown", async () => {
    const result = await checkBlock("mermaid", "this is not a diagram");
    expect(result).toMatchObject({ ok: false });
  });

  it("accepts a draw.io file and refuses one with no shapes", async () => {
    const good = '<mxfile><diagram name="p"><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/><mxCell id="2" value="Hi" vertex="1" parent="1"><mxGeometry x="0" y="0" width="80" height="40" as="geometry"/></mxCell></root></mxGraphModel></diagram></mxfile>';
    expect(await checkBlock("drawio", good)).toMatchObject({ ok: true });
    expect(await checkBlock("drawio", "<mxfile></mxfile>")).toMatchObject({ ok: false });
  });

  it("accepts an excalidraw file and refuses text that is not one", async () => {
    const good = JSON.stringify({ type: "excalidraw", elements: [{ id: "a", type: "rectangle", x: 0, y: 0, width: 50, height: 30 }] });
    expect(await checkBlock("excalidraw", good)).toMatchObject({ ok: true });
    expect(await checkBlock("excalidraw", "nope")).toMatchObject({ ok: false });
  });
});

describe("checkBlock: kinds", () => {
  it("names the kinds that exist when the kind is unknown", async () => {
    const result = await checkBlock("html", "<b>x</b>");
    const error = (result as { error: string }).error;
    for (const kind of ["mermaid", "drawio", "excalidraw", "chart", "ui"]) expect(error).toContain(kind);
  });

  it("refuses a block that is too long", async () => {
    const result = await checkBlock("chart", "x".repeat(300_000));
    expect((result as { error: string }).error).toContain("longer");
  });
});
