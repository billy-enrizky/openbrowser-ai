import declaration from "../../node_modules/pele/dist/detect.d.ts?raw";
import { describe, expect, it } from "vitest";
import { UI_GUIDE, UI_GUIDE_EXAMPLES, uiGuideText } from "./ui-guide";
import { BLOCK_KINDS, checkBlock } from "./ui-check";

describe("the guide that agents read", () => {
  it("names every kind of block the page draws", () => {
    const text = uiGuideText();
    for (const kind of BLOCK_KINDS) expect(text).toContain("```" + kind);
  });

  it("gives an example for each kind that the page really accepts", async () => {
    expect(UI_GUIDE_EXAMPLES.length).toBeGreaterThanOrEqual(9);
    for (const example of UI_GUIDE_EXAMPLES) {
      const result = await checkBlock(example.kind, example.source);
      expect(result, `${example.name}: ${JSON.stringify(result)}`).toMatchObject({ ok: true });
    }
  });

  it("covers all five ui kinds, both chart types and the three diagram languages", () => {
    const names = UI_GUIDE_EXAMPLES.map((example) => example.name);
    for (const name of ["ui cards", "ui checklist", "ui counter", "ui slider", "ui tabs", "chart bar", "chart line", "mermaid", "drawio", "excalidraw"]) expect(names).toContain(name);
  });

  it("lists diagram types of the drawing library by name", () => {
    const text = uiGuideText();
    for (const type of ["flowchart", "sequence", "class", "state", "er", "gantt", "mindmap", "timeline", "pie", "xychart", "sankey", "architecture"]) expect(text).toContain(type);
  });

  it("names every diagram type that the installed drawing library knows", () => {
    const union = /export type DiagramType = ([^;]+);/.exec(declaration)?.[1] ?? "";
    const types = [...union.matchAll(/'([A-Za-z]+)'/g)].map((match) => match[1]);
    expect(types.length).toBeGreaterThan(20);
    for (const type of types) expect(uiGuideText(), type).toContain(type);
  });

  it("tells the agent to call ui_check and what the answer holds", () => {
    const text = uiGuideText();
    expect(text).toContain("ui_check");
    expect(text).toMatch(/line/);
  });

  it("stays short enough to read in one call", () => {
    expect(UI_GUIDE.length).toBeLessThan(9000);
  });

  it("has no em dash and no emoji", () => {
    expect(uiGuideText()).not.toMatch(/\u2014|\u2013/);
    expect(uiGuideText()).not.toMatch(/\p{Extended_Pictographic}/u);
  });
});
