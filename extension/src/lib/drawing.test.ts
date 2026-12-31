import { describe, expect, it } from "vitest";
import { labelLines, parseDrawing, type DrawingPage, type DrawingShape } from "./drawing";

async function pages(kind: "drawio" | "excalidraw", source: string): Promise<DrawingPage[]> {
  const result = await parseDrawing(kind, source);
  if (!result.ok) throw new Error(result.error);
  return result.pages;
}

function shape(page: DrawingPage, label: string): DrawingShape {
  const found = page.shapes.find((item) => item.label === label);
  if (!found) throw new Error(`no shape ${label}`);
  return found;
}

const cell = (attributes: string, geometry = "") => `<mxCell ${attributes}>${geometry}</mxCell>`;
const box = (x: number, y: number, w = 120, h = 60) => `<mxGeometry x="${x}" y="${y}" width="${w}" height="${h}" as="geometry"/>`;
const model = (cells: string) => `<mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>${cells}</root></mxGraphModel>`;
const TWO = model(
  cell('id="a" value="Client" vertex="1" parent="1"', box(40, 40)) +
    cell('id="b" value="Server" vertex="1" parent="1"', box(260, 40)) +
    cell('id="e" value="calls" edge="1" source="a" target="b" parent="1"', '<mxGeometry relative="1" as="geometry"/>'),
);

async function pack(text: string): Promise<string> {
  const input = new ReadableStream<BufferSource>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(text));
      controller.close();
    },
  });
  const packed = new Uint8Array(await new Response(input.pipeThrough(new CompressionStream("deflate-raw"))).arrayBuffer());
  let binary = "";
  for (const byte of packed) binary += String.fromCharCode(byte);
  return btoa(binary);
}
const packed = (xml: string) => pack(encodeURIComponent(xml));

describe("draw.io files", () => {
  it("draws boxes and an arrow that stops at the edge of both boxes", async () => {
    const [page] = await pages("drawio", TWO);
    const client = shape(page, "Client");
    const server = shape(page, "Server");
    expect(page.lines).toHaveLength(1);
    const [line] = page.lines;
    expect(line.label).toBe("calls");
    expect(line.points[0]).toEqual([client.x + client.w, client.y + client.h / 2]);
    expect(line.points.at(-1)).toEqual([server.x, server.y + server.h / 2]);
    expect(line.endArrow).toBe(true);
    expect(line.startArrow).toBe(false);
  });

  it("opens a compressed file", async () => {
    const [page] = await pages("drawio", `<mxfile><diagram name="Flow">${await packed(TWO)}</diagram></mxfile>`);
    expect(page.name).toBe("Flow");
    expect(page.shapes.map((item) => item.label)).toEqual(["Client", "Server"]);
  });

  it("gives every page of a file", async () => {
    const file = `<mxfile><diagram name="One">${TWO}</diagram><diagram name="Two">${await packed(TWO)}</diagram></mxfile>`;
    expect((await pages("drawio", file)).map((page) => page.name)).toEqual(["One", "Two"]);
  });

  it("places a box inside its group", async () => {
    const [page] = await pages("drawio", model(
      cell('id="g" value="Group" vertex="1" parent="1"', box(100, 100, 300, 200)) +
        cell('id="c" value="Child" vertex="1" parent="g"', box(20, 30)),
    ));
    expect(shape(page, "Child").x - shape(page, "Group").x).toBe(20);
    expect(shape(page, "Child").y - shape(page, "Group").y).toBe(30);
  });

  it("puts a label where the file wants it", async () => {
    const [page] = await pages("drawio", model(
      cell('id="g" value="Cloud" style="dashed=1;verticalAlign=top;" vertex="1" parent="1"', box(0, 0, 300, 200)) +
        cell('id="s" value="Lane" style="swimlane;startSize=30;" vertex="1" parent="1"', box(400, 0, 300, 200)) +
        cell('id="i" value="Lambda function" style="shape=mxgraph.aws4.resourceIcon;verticalLabelPosition=bottom;verticalAlign=top;" vertex="1" parent="1"', box(800, 140, 60, 60)) +
        cell('id="p" value="Plain" vertex="1" parent="1"', box(1000, 0)),
    ));
    expect(["Cloud", "Lane", "Lambda function", "Plain"].map((label) => shape(page, label).labelAt)).toEqual(["top", "top", "below", "middle"]);
    const icon = shape(page, "Lambda function");
    expect(page.height).toBeGreaterThan(icon.y + icon.h + icon.fontSize);
  });

  it("follows the corners of a line", async () => {
    const [page] = await pages("drawio", model(
      cell('id="a" value="A" vertex="1" parent="1"', box(0, 0)) +
        cell('id="b" value="B" vertex="1" parent="1"', box(300, 200)) +
        cell('id="e" edge="1" source="a" target="b" parent="1"', '<mxGeometry relative="1" as="geometry"><Array as="points"><mxPoint x="200" y="30"/><mxPoint x="200" y="230"/></Array></mxGeometry>'),
    ));
    expect(page.lines[0].points).toHaveLength(4);
  });

  it("reads shapes, line styles, colors and labels with markup", async () => {
    const [page] = await pages("drawio", model(
      cell('id="a" value="&lt;b&gt;One&lt;/b&gt;&lt;br&gt;Two" style="ellipse;fillColor=#dae8fc;strokeColor=#6c8ebf;" vertex="1" parent="1"', box(0, 0)) +
        cell('id="b" value="DB" style="shape=cylinder3;fillColor=url(x);" vertex="1" parent="1"', box(200, 0)) +
        cell('id="c" value="Ask" style="rhombus;" vertex="1" parent="1"', box(400, 0)) +
        cell('id="e" style="dashed=1;endArrow=none;startArrow=classic;" edge="1" source="a" target="b" parent="1"', '<mxGeometry relative="1" as="geometry"/>'),
    ));
    expect(shape(page, "One\nTwo")).toMatchObject({ kind: "ellipse", fill: "#dae8fc", stroke: "#6c8ebf" });
    expect(shape(page, "DB").kind).toBe("cylinder");
    expect(shape(page, "DB").fill).toBeUndefined();
    expect(shape(page, "Ask").kind).toBe("diamond");
    expect(page.lines[0]).toMatchObject({ dashed: true, startArrow: true, endArrow: false });
  });

  it.each([
    ["a document type", `<!DOCTYPE x [<!ENTITY a "b">]>${TWO}`],
    ["broken markup", "<mxGraphModel><root>"],
    ["a file without shapes", model("")],
    ["damaged compression", "<mxfile><diagram>@@@@</diagram></mxfile>"],
  ])("refuses %s with a reason", async (_name, source) => {
    const result = await parseDrawing("drawio", source);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error).toMatch(/\.$/);
  });
});

describe("draw.io limits", () => {
  it("stops unpacking a file that grows too large", async () => {
    const result = await parseDrawing("drawio", `<mxfile><diagram>${await pack("a".repeat(20_000_000))}</diagram></mxfile>`);
    expect(result).toEqual({ ok: false, error: "The draw.io file is too large." });
  });
});

describe("Excalidraw files", () => {
  const file = (elements: object[]) => JSON.stringify({ type: "excalidraw", version: 2, elements });

  it("draws boxes with their texts and an arrow", async () => {
    const [page] = await pages("excalidraw", file([
      { id: "r1", type: "rectangle", x: 0, y: 0, width: 120, height: 60, backgroundColor: "#a5d8ff", strokeColor: "#1971c2" },
      { id: "t1", type: "text", x: 10, y: 20, width: 80, height: 20, text: "Client", containerId: "r1" },
      { id: "r2", type: "ellipse", x: 240, y: 0, width: 120, height: 60 },
      { id: "t2", type: "text", x: 250, y: 20, width: 80, height: 20, text: "Server", containerId: "r2" },
      { id: "a1", type: "arrow", x: 124, y: 30, width: 112, height: 0, points: [[0, 0], [112, 0]], startBinding: { elementId: "r1" }, endBinding: { elementId: "r2" }, endArrowhead: "arrow" },
      { id: "t3", type: "text", x: 150, y: 10, width: 40, height: 20, text: "calls", containerId: "a1" },
    ]));
    expect(shape(page, "Client")).toMatchObject({ kind: "rect", fill: "#a5d8ff", stroke: "#1971c2" });
    expect(shape(page, "Server").kind).toBe("ellipse");
    expect(page.lines[0]).toMatchObject({ label: "calls", endArrow: true, startArrow: false });
    const [[x1], [x2]] = [page.lines[0].points[0], page.lines[0].points[1]];
    expect(x2 - x1).toBe(112);
  });

  it("keeps the line breaks of the file and adds none", async () => {
    const [page] = await pages("excalidraw", JSON.stringify({ elements: [
      { id: "r", type: "rectangle", x: 0, y: 0, width: 60, height: 60 },
      { id: "t", type: "text", x: 0, y: 0, width: 60, height: 40, text: "A label\nin two lines", containerId: "r" },
    ] }));
    expect(labelLines(page.shapes[0])).toEqual(["A label", "in two lines"]);
  });

  it("draws freehand strokes and plain lines without any box", async () => {
    const [page] = await pages("excalidraw", file([
      { id: "f", type: "freedraw", x: 10, y: 10, width: 50, height: 50, points: [[0, 0], [10, 20], [50, 50]] },
      { id: "l", type: "line", x: 0, y: 80, width: 90, height: 0, points: [[0, 0], [45, -10], [90, 0]] },
    ]));
    expect(page.lines.map((line) => line.points.length)).toEqual([3, 3]);
    expect(page.lines.every((line) => !line.endArrow && !line.startArrow)).toBe(true);
    expect(page.lines[0].smooth).toBe(true);
  });

  it("keeps the turn of a shape and skips deleted ones", async () => {
    const [page] = await pages("excalidraw", file([
      { id: "r", type: "diamond", x: 0, y: 0, width: 100, height: 100, angle: Math.PI / 2 },
      { id: "d", type: "rectangle", x: 0, y: 0, width: 100, height: 100, isDeleted: true },
    ]));
    expect(page.shapes).toHaveLength(1);
    expect(page.shapes[0]).toMatchObject({ kind: "diamond", angle: 90 });
  });

  it("fits a drawing that lies far from the start", async () => {
    const [page] = await pages("excalidraw", file([{ id: "r", type: "rectangle", x: -90_000, y: 70_000, width: 100, height: 50 }]));
    expect(page.width).toBeLessThan(200);
    expect(page.shapes[0].x).toBeGreaterThanOrEqual(0);
  });

  it.each([
    ["text that is not JSON", "{"],
    ["a file without elements", "{}"],
    ["an empty drawing", file([])],
    ["numbers that are not numbers", file([{ id: "r", type: "rectangle", x: "a", y: null, width: 1, height: 1 }])],
  ])("refuses %s with a reason", async (_name, source) => {
    const result = await parseDrawing("excalidraw", source);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error).toMatch(/\.$/);
  });
});
