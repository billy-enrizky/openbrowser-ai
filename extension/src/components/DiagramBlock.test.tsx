import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DiagramBlock } from "./DiagramBlock";
import type { DiagramKind } from "../lib/rich-text";

const DRAWIO = (label: string) => `<mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/><mxCell id="a" value="${label}" vertex="1" parent="1"><mxGeometry x="0" y="0" width="120" height="60" as="geometry"/></mxCell><mxCell id="b" value="Server" vertex="1" parent="1"><mxGeometry x="300" y="0" width="120" height="60" as="geometry"/></mxCell><mxCell id="e" value="calls" edge="1" source="a" target="b" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell></root></mxGraphModel>`;

describe("diagrams in an answer", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
    Reflect.deleteProperty(navigator, "clipboard");
  });

  const query = <T extends Element = HTMLElement>(id: string) => container.querySelector<T>(`[data-testid=${id}]`);
  const show = (kind: DiagramKind, source: string) => act(async () => root.render(<DiagramBlock kind={kind} source={source} />));
  const until = (check: () => void) => vi.waitFor(async () => {
    await act(async () => undefined);
    check();
  }, { timeout: 3000 });
  const click = (id: string) => act(async () => query<HTMLButtonElement>(id)!.click());

  it("shows a spinner, then the Mermaid drawing with its boxes and arrows", async () => {
    // Without an await in between, the drawing cannot be ready before this look at the page.
    act(() => root.render(<DiagramBlock kind="mermaid" source={"flowchart LR\n  A-->B\n  B-->C"} />));
    expect(container.querySelector(".spinner")).not.toBeNull();
    await until(() => expect(query("rich-diagram-drawing")).not.toBeNull());
    const figure = query("rich-diagram")!;
    expect(container.querySelector(".spinner")).toBeNull();
    expect(figure.dataset).toMatchObject({ diagramKind: "mermaid", diagramNodes: "3", diagramEdges: "2" });
    expect(query("rich-diagram-drawing")?.getAttribute("role")).toBe("img");
    expect(query("rich-diagram-drawing")?.getAttribute("aria-label")).toBe("Mermaid diagram");
  });

  it("names the line of a mistake and shows the code", async () => {
    await show("mermaid", "flowchart LR\n  A --> B\n  ]] C");
    await until(() => expect(query("rich-diagram-fallback")).not.toBeNull());
    expect(query("rich-diagram-fallback")?.textContent).toContain("This diagram has a mistake in line 3.");
    expect(query("rich-diagram-code")?.textContent).toContain("]] C");
    expect(query("rich-diagram-drawing")).toBeNull();
  });

  it("keeps the last drawing while the agent is still writing", async () => {
    await show("mermaid", "flowchart LR\n  A --> B");
    await until(() => expect(query("rich-diagram-drawing")).not.toBeNull());
    await show("mermaid", "flowchart LR\n  A --> B\n  B --");
    expect(query("rich-diagram-drawing")).not.toBeNull();
    expect(query("rich-diagram-fallback")).toBeNull();
    await show("mermaid", "flowchart LR\n  A --> B\n  B --> C");
    await until(() => expect(query("rich-diagram")?.dataset.diagramNodes).toBe("3"));
  });

  it("switches between the drawing and its code, and copies the code", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    await show("mermaid", "flowchart LR\n  A --> B");
    await until(() => expect(query("rich-diagram-drawing")).not.toBeNull());
    expect(query("rich-diagram-toggle")?.textContent).toBe("Show code");
    await click("rich-diagram-toggle");
    expect(query("rich-diagram-code")?.textContent).toBe("flowchart LR\n  A --> B");
    expect(query("rich-diagram-toggle")?.textContent).toBe("Show diagram");
    await click("rich-diagram-copy");
    expect(writeText).toHaveBeenCalledWith("flowchart LR\n  A --> B");
    expect(query("rich-diagram-copy")?.textContent).toBe("Copied");
  });

  it("draws a draw.io file with readable text on a filled box", async () => {
    await show("drawio", DRAWIO("Client").replace('value="Client"', 'value="Client" style="fillColor=#dae8fc;"'));
    await until(() => expect(query("rich-diagram-drawing")).not.toBeNull());
    expect(query("rich-diagram")?.dataset).toMatchObject({ diagramKind: "drawio", diagramNodes: "2", diagramEdges: "1" });
    const texts = [...container.querySelectorAll<SVGTextElement>("svg text")];
    expect(texts.map((text) => text.textContent)).toEqual(expect.arrayContaining(["Client", "Server", "calls"]));
    expect(texts.find((text) => text.textContent === "Client")?.style.fill).toBe("#1b1b1b");
    expect(container.querySelector("svg [marker-end]")).not.toBeNull();
  });

  it("keeps the title of a draw.io box at its top edge", async () => {
    await show("drawio", DRAWIO("Cloud").replace('value="Cloud"', 'value="Cloud" style="verticalAlign=top;"'));
    await until(() => expect(query("rich-diagram-drawing")).not.toBeNull());
    const y = (label: string) => Number([...container.querySelectorAll("svg text")].find((text) => text.textContent === label)?.getAttribute("y"));
    expect(y("Server") - y("Cloud")).toBeGreaterThan(10);
  });

  it("shows one button for each page of a draw.io file", async () => {
    await show("drawio", `<mxfile><diagram name="Now">${DRAWIO("Old")}</diagram><diagram name="Later">${DRAWIO("New")}</diagram></mxfile>`);
    await until(() => expect(container.querySelectorAll("[role=tab]")).toHaveLength(2));
    const [now, later] = container.querySelectorAll<HTMLButtonElement>("[role=tab]");
    expect([now.textContent, later.textContent]).toEqual(["Now", "Later"]);
    expect(query("rich-diagram-drawing")?.textContent).toContain("Old");
    await act(async () => later.click());
    expect(later.getAttribute("aria-selected")).toBe("true");
    expect(query("rich-diagram-drawing")?.textContent).toContain("New");
  });

  it("draws an Excalidraw stroke", async () => {
    await show("excalidraw", JSON.stringify({ elements: [{ id: "f", type: "freedraw", x: 0, y: 0, points: [[0, 0], [10, 20], [50, 50]] }] }));
    await until(() => expect(query("rich-diagram-drawing")).not.toBeNull());
    expect(container.querySelector("svg path[d^=M]")).not.toBeNull();
  });

  it("says what is wrong with a file it cannot read", async () => {
    await show("excalidraw", "{");
    await until(() => expect(query("rich-diagram-fallback")).not.toBeNull());
    expect(query("rich-diagram-fallback")?.textContent).toContain("The Excalidraw file is not complete JSON.");
  });

  it("opens the drawing larger and closes it again", async () => {
    HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) { this.open = true; });
    HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) { this.open = false; });
    await show("mermaid", "flowchart LR\n  A --> B");
    await until(() => expect(query("rich-diagram-drawing")).not.toBeNull());
    await click("rich-diagram-enlarge");
    expect(query<HTMLDialogElement>("rich-diagram-dialog")?.open).toBe(true);
    await click("rich-diagram-dialog-close");
    expect(query<HTMLDialogElement>("rich-diagram-dialog")?.open).toBe(false);
  });
});
