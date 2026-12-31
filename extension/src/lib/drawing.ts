/** Reads draw.io and Excalidraw files into plain shapes and lines that the page can draw. */

export type DrawingKind = "drawio" | "excalidraw";
export type DrawingShapeKind = "rect" | "round" | "ellipse" | "diamond" | "cylinder" | "text";
export type Point = [number, number];

export interface DrawingShape {
  id: string;
  kind: DrawingShapeKind;
  x: number;
  y: number;
  w: number;
  h: number;
  /** Degrees around the center. */
  angle: number;
  label: string;
  labelAt: "top" | "middle" | "bottom" | "below";
  /** Excalidraw saves its labels with the line breaks it shows. */
  brokenByFile?: boolean;
  fontSize: number;
  dashed: boolean;
  fill?: string;
  stroke?: string;
}

export interface DrawingLine {
  id: string;
  points: Point[];
  label: string;
  dashed: boolean;
  smooth: boolean;
  startArrow: boolean;
  endArrow: boolean;
  stroke?: string;
}

export interface DrawingPage {
  name: string;
  width: number;
  height: number;
  shapes: DrawingShape[];
  lines: DrawingLine[];
}

export type DrawingResult = { ok: true; pages: DrawingPage[] } | { ok: false; error: string };

export const DRAWING_LIMITS = {
  sourceChars: 1_000_000,
  unpackedBytes: 8_000_000,
  elements: 3000,
  points: 20_000,
  pages: 20,
  labelChars: 400,
} as const;

const PADDING = 24;

class DrawingError extends Error {}

const round = (value: number) => Math.round(value * 100) / 100;

function number(value: unknown): number | null {
  const parsed = typeof value === "string" && value.trim() ? Number(value) : value;
  return typeof parsed === "number" && Number.isFinite(parsed) ? parsed : null;
}

function hex(value: unknown): string | undefined {
  const match = typeof value === "string" ? /#[0-9a-f]{6}\b|#[0-9a-f]{3}\b/i.exec(value) : null;
  return match?.[0].toLowerCase();
}

/** 0 is black, 1 is white. */
export function brightness(color: string): number {
  const full = color.length === 4 ? color.replace(/[0-9a-f]/gi, "$&$&") : color;
  const [r, g, b] = [1, 3, 5].map((at) => Number.parseInt(full.slice(at, at + 2), 16) / 255);
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

/** Black ink and white paper follow the theme, so a drawing can be read in the dark. */
const ink = (value: unknown) => {
  const color = hex(value);
  return color && brightness(color) > 0.15 ? color : undefined;
};
const paper = (value: unknown) => {
  const color = hex(value);
  return color && brightness(color) < 0.985 ? color : undefined;
};

function clip(text: string): string {
  const clean = text.replace(/[ \t]+/g, " ").replace(/ ?\n ?/g, "\n").replace(/\n{2,}/g, "\n").trim();
  return clean.length > DRAWING_LIMITS.labelChars ? `${clean.slice(0, DRAWING_LIMITS.labelChars - 1)}…` : clean;
}

/** draw.io labels are HTML. Only their text is used. */
function htmlText(value: string): string {
  if (!/[<&]/.test(value)) return clip(value);
  const doc = new DOMParser().parseFromString(value.replace(/<br\s*\/?>|<\/(?:div|p|li|h\d)>/gi, "\n"), "text/html");
  for (const element of doc.querySelectorAll("script, style")) element.remove();
  return clip(doc.body.textContent ?? "");
}

export function wrapLabel(label: string, width: number, fontSize: number): string[] {
  const perLine = Math.max(4, Math.floor(width / (fontSize * 0.56)));
  return label.split("\n").flatMap((paragraph) => {
    const lines: string[] = [];
    let line = "";
    for (const word of paragraph.split(" ")) {
      if (line && line.length + 1 + word.length > perLine) {
        lines.push(line);
        line = word;
      } else {
        line = line ? `${line} ${word}` : word;
      }
    }
    return [...lines, line];
  });
}

/** A label under an icon may be wider than the icon. */
const labelWidthBelow = (shape: DrawingShape) => Math.max(shape.w, 120);

export function labelLines(shape: DrawingShape): string[] {
  if (shape.brokenByFile) return shape.label.split("\n");
  const width = shape.labelAt === "below" ? labelWidthBelow(shape) : shape.kind === "diamond" ? shape.w * 0.6 : shape.w - 8;
  return wrapLabel(shape.label, width, shape.fontSize);
}

function finish(name: string, shapes: DrawingShape[], lines: DrawingLine[]): DrawingPage {
  const xs: number[] = [];
  const ys: number[] = [];
  for (const shape of shapes) {
    const { x, y, w, h, angle } = shape;
    const turn = (angle * Math.PI) / 180;
    const halfW = (Math.abs(w * Math.cos(turn)) + Math.abs(h * Math.sin(turn))) / 2;
    const halfH = (Math.abs(w * Math.sin(turn)) + Math.abs(h * Math.cos(turn))) / 2;
    xs.push(x + w / 2 - halfW, x + w / 2 + halfW);
    ys.push(y + h / 2 - halfH, y + h / 2 + halfH);
    if (shape.labelAt === "below" && shape.label) {
      const width = labelWidthBelow(shape);
      xs.push(x + w / 2 - width / 2, x + w / 2 + width / 2);
      ys.push(y + h + 4 + labelLines(shape).length * shape.fontSize * 1.25);
    }
  }
  for (const line of lines) {
    for (const [x, y] of line.points) {
      xs.push(x);
      ys.push(y);
    }
  }
  const low = (values: number[]) => values.reduce((a, b) => Math.min(a, b), Infinity);
  const high = (values: number[]) => values.reduce((a, b) => Math.max(a, b), -Infinity);
  const dx = PADDING - low(xs);
  const dy = PADDING - low(ys);
  return {
    name,
    width: Math.ceil(high(xs) + dx + PADDING),
    height: Math.ceil(high(ys) + dy + PADDING),
    shapes: shapes.map((shape) => ({ ...shape, x: round(shape.x + dx), y: round(shape.y + dy) })),
    lines: lines.map((line) => ({ ...line, points: line.points.map(([x, y]): Point => [round(x + dx), round(y + dy)]) })),
  };
}

/* draw.io */

type Box = Pick<DrawingShape, "x" | "y" | "w" | "h" | "kind">;

const center = (box: Box): Point => [box.x + box.w / 2, box.y + box.h / 2];

/** Where the way from the center of a box to `to` leaves the box. */
function edgePoint(box: Box, to: Point): Point {
  const [cx, cy] = center(box);
  const dx = to[0] - cx;
  const dy = to[1] - cy;
  if (!dx && !dy) return [cx, cy];
  const across = Math.abs(dx) / (box.w / 2);
  const down = Math.abs(dy) / (box.h / 2);
  const part = box.kind === "ellipse" ? Math.hypot(across, down) : box.kind === "diamond" ? across + down : Math.max(across, down);
  return part <= 1 ? [cx, cy] : [cx + dx / part, cy + dy / part];
}

/** A line with right angles between two boxes that stand beside or below each other. */
function elbow(from: Box, to: Box): Point[] | null {
  const [fx, fy] = center(from);
  const [tx, ty] = center(to);
  if (from.x + from.w < to.x || to.x + to.w < from.x) {
    const start: Point = [tx > fx ? from.x + from.w : from.x, fy];
    const end: Point = [tx > fx ? to.x : to.x + to.w, ty];
    const middle = (start[0] + end[0]) / 2;
    return fy === ty ? [start, end] : [start, [middle, fy], [middle, ty], end];
  }
  if (from.y + from.h < to.y || to.y + to.h < from.y) {
    const start: Point = [fx, ty > fy ? from.y + from.h : from.y];
    const end: Point = [tx, ty > fy ? to.y : to.y + to.h];
    const middle = (start[1] + end[1]) / 2;
    return fx === tx ? [start, end] : [start, [fx, middle], [tx, middle], end];
  }
  return null;
}

function styleOf(cell: Element): Map<string, string> {
  const parts = (cell.getAttribute("style") ?? "").split(";").map((part) => part.trim()).filter(Boolean);
  return new Map(parts.map((part): [string, string] => {
    const at = part.indexOf("=");
    return at < 0 ? [part, "1"] : [part.slice(0, at), part.slice(at + 1)];
  }));
}

function drawioShapeKind(style: Map<string, string>): DrawingShapeKind {
  const name = style.get("shape") ?? "";
  if (style.has("ellipse") || name === "ellipse" || name === "doubleEllipse") return "ellipse";
  if (style.has("rhombus") || name === "rhombus") return "diamond";
  if (/cylinder|datastore/i.test(name)) return "cylinder";
  if (style.has("text")) return "text";
  return style.get("rounded") === "1" ? "round" : "rect";
}

function drawioLabelAt(style: Map<string, string>): DrawingShape["labelAt"] {
  if (style.get("verticalLabelPosition") === "bottom") return "below";
  const align = style.get("verticalAlign") ?? (style.has("swimlane") || style.get("shape") === "swimlane" ? "top" : "middle");
  return align === "top" || align === "bottom" ? align : "middle";
}

function readModel(name: string, root: Element): DrawingPage | null {
  const cells = [...root.getElementsByTagName("mxCell")];
  if (cells.length > DRAWING_LIMITS.elements) throw new DrawingError(`The drawing has more than ${DRAWING_LIMITS.elements} parts.`);
  const wrapperOf = (cell: Element) => (cell.parentElement && /^(UserObject|object)$/.test(cell.parentElement.tagName) ? cell.parentElement : null);
  const idOf = (cell: Element) => cell.getAttribute("id") ?? wrapperOf(cell)?.getAttribute("id") ?? "";
  const labelOf = (cell: Element) => htmlText(cell.getAttribute("value") ?? wrapperOf(cell)?.getAttribute("label") ?? "");
  const byId = new Map(cells.map((cell) => [idOf(cell), cell]));
  const geometryOf = (cell: Element) => [...cell.children].find((child) => child.tagName === "mxGeometry");
  const isBox = (cell: Element) => cell.getAttribute("vertex") === "1";

  const offsets = new Map<string, Point>();
  const offsetInside = (id: string | null, depth = 0): Point => {
    const parent = id ? byId.get(id) : undefined;
    if (!id || !parent || !isBox(parent) || depth > 50) return [0, 0];
    const known = offsets.get(id);
    if (known) return known;
    const outer = offsetInside(parent.getAttribute("parent"), depth + 1);
    const geometry = geometryOf(parent);
    const here: Point = [outer[0] + (number(geometry?.getAttribute("x")) ?? 0), outer[1] + (number(geometry?.getAttribute("y")) ?? 0)];
    offsets.set(id, here);
    return here;
  };

  const shapes: DrawingShape[] = [];
  const lineLabels = new Map<string, string>();
  for (const cell of cells.filter(isBox)) {
    const parent = cell.getAttribute("parent");
    if (parent && byId.get(parent)?.getAttribute("edge") === "1") {
      lineLabels.set(parent, clip([lineLabels.get(parent), labelOf(cell)].filter(Boolean).join("\n")));
      continue;
    }
    const style = styleOf(cell);
    const geometry = geometryOf(cell);
    const [dx, dy] = offsetInside(parent);
    const kind = drawioShapeKind(style);
    shapes.push({
      id: idOf(cell),
      kind,
      x: dx + (number(geometry?.getAttribute("x")) ?? 0),
      y: dy + (number(geometry?.getAttribute("y")) ?? 0),
      w: Math.max(1, number(geometry?.getAttribute("width")) ?? 120),
      h: Math.max(1, number(geometry?.getAttribute("height")) ?? 60),
      angle: number(style.get("rotation")) ?? 0,
      label: labelOf(cell),
      labelAt: drawioLabelAt(style),
      fontSize: Math.min(72, Math.max(6, number(style.get("fontSize")) ?? 12)),
      dashed: style.get("dashed") === "1",
      ...(kind === "text" ? {} : { fill: paper(style.get("fillColor")), stroke: ink(style.get("strokeColor")) }),
    });
  }

  const boxes = new Map(shapes.map((shape) => [shape.id, shape]));
  const lines: DrawingLine[] = [];
  for (const cell of cells.filter((item) => item.getAttribute("edge") === "1")) {
    const style = styleOf(cell);
    const geometry = geometryOf(cell);
    const [dx, dy] = offsetInside(cell.getAttribute("parent"));
    const pointsIn = (parent: Element | undefined, name?: string) => [...(parent?.children ?? [])]
      .filter((child) => child.tagName === "mxPoint" && (!name || child.getAttribute("as") === name))
      .map((child): Point => [dx + (number(child.getAttribute("x")) ?? 0), dy + (number(child.getAttribute("y")) ?? 0)]);
    const corners = pointsIn([...(geometry?.children ?? [])].find((child) => child.tagName === "Array" && child.getAttribute("as") === "points"));
    const from = boxes.get(cell.getAttribute("source") ?? "");
    const to = boxes.get(cell.getAttribute("target") ?? "");
    const fixed = (box: Box | undefined, x: string, y: string): Point | null => {
      const [px, py] = [number(style.get(x)), number(style.get(y))];
      return box && px !== null && py !== null ? [box.x + px * box.w, box.y + py * box.h] : null;
    };
    const firstFree = from ? null : pointsIn(geometry, "sourcePoint")[0];
    const lastFree = to ? null : pointsIn(geometry, "targetPoint")[0];
    if ((!from && !firstFree) || (!to && !lastFree)) continue;
    const start = fixed(from, "exitX", "exitY") ?? firstFree;
    const end = fixed(to, "entryX", "entryY") ?? lastFree;
    const straight = (): Point[] => {
      const first = start ?? edgePoint(from!, corners[0] ?? end ?? center(to!));
      const last = end ?? edgePoint(to!, corners.at(-1) ?? start ?? center(from!));
      return [first, ...corners, last];
    };
    const angled = !corners.length && !start && !end && from && to && /orthogonal|elbow/i.test(style.get("edgeStyle") ?? "") ? elbow(from, to) : null;
    const id = idOf(cell);
    lines.push({
      id,
      points: angled ?? straight(),
      label: clip([labelOf(cell), lineLabels.get(id)].filter(Boolean).join("\n")),
      dashed: style.get("dashed") === "1",
      smooth: style.get("curved") === "1",
      startArrow: (style.get("startArrow") ?? "none") !== "none",
      endArrow: (style.get("endArrow") ?? "classic") !== "none",
      stroke: ink(style.get("strokeColor")),
    });
  }
  return shapes.length || lines.length ? finish(name, shapes, lines) : null;
}

function readXml(source: string): Document {
  if (/<!DOCTYPE|<!ENTITY/i.test(source)) throw new DrawingError("The draw.io file has a part that is not allowed (DOCTYPE).");
  const doc = new DOMParser().parseFromString(source, "application/xml");
  if (doc.getElementsByTagName("parsererror").length > 0) throw new DrawingError("The draw.io file is not complete or is damaged.");
  return doc;
}

/** draw.io packs a page as URI text, deflate and base64. */
async function unpack(packed: string): Promise<string> {
  try {
    const bytes = Uint8Array.from(atob(packed.trim()), (character) => character.charCodeAt(0));
    const input = new ReadableStream<BufferSource>({
      start(controller) {
        controller.enqueue(bytes);
        controller.close();
      },
    });
    const reader = input.pipeThrough(new DecompressionStream("deflate-raw")).getReader();
    const decoder = new TextDecoder();
    let text = "";
    for (let read = await reader.read(); !read.done; read = await reader.read()) {
      text += decoder.decode(read.value, { stream: true });
      if (text.length > DRAWING_LIMITS.unpackedBytes) {
        await reader.cancel();
        throw new DrawingError("The draw.io file is too large.");
      }
    }
    return decodeURIComponent(text);
  } catch (error) {
    throw error instanceof DrawingError ? error : new DrawingError("The draw.io file is damaged and cannot be unpacked.");
  }
}

async function parseDrawio(source: string): Promise<DrawingPage[]> {
  const doc = readXml(source);
  const diagrams = [...doc.getElementsByTagName("diagram")].slice(0, DRAWING_LIMITS.pages);
  if (!diagrams.length) {
    const page = readModel("", doc.documentElement);
    return page ? [page] : [];
  }
  const pages: DrawingPage[] = [];
  for (const [index, diagram] of diagrams.entries()) {
    const plain = diagram.getElementsByTagName("mxGraphModel")[0];
    const packed = diagram.textContent ?? "";
    if (!plain && !packed.trim()) continue;
    const root = plain ?? readXml(await unpack(packed)).documentElement;
    const page = readModel(diagram.getAttribute("name") || `Page ${index + 1}`, root);
    if (page) pages.push(page);
  }
  return pages;
}

/* Excalidraw */

type Raw = Record<string, unknown>;

const EXCALIDRAW_SHAPES: Record<string, DrawingShapeKind> = {
  rectangle: "rect", ellipse: "ellipse", diamond: "diamond", text: "text", frame: "rect", magicframe: "rect", image: "rect", embeddable: "rect", iframe: "rect",
};

function parseExcalidraw(source: string): DrawingPage[] {
  let file: unknown;
  try {
    file = JSON.parse(source);
  } catch {
    throw new DrawingError("The Excalidraw file is not complete JSON.");
  }
  const elements = (file as Raw | null)?.elements;
  if (!Array.isArray(elements)) throw new DrawingError("The Excalidraw file has no elements.");
  if (elements.length > DRAWING_LIMITS.elements) throw new DrawingError(`The drawing has more than ${DRAWING_LIMITS.elements} parts.`);
  const live = elements.filter((item): item is Raw => Boolean(item) && typeof item === "object" && (item as Raw).isDeleted !== true);

  const labels = new Map<string, string>();
  for (const item of live) {
    if (item.type === "text" && typeof item.containerId === "string" && typeof item.text === "string") labels.set(item.containerId, clip(item.text));
  }

  const shapes: DrawingShape[] = [];
  const lines: DrawingLine[] = [];
  let points = 0;
  for (const [index, item] of live.entries()) {
    const id = typeof item.id === "string" ? item.id : `part-${index}`;
    const [x, y] = [number(item.x), number(item.y)];
    if (x === null || y === null) continue;
    const dashed = item.strokeStyle === "dashed" || item.strokeStyle === "dotted";
    if (item.type === "arrow" || item.type === "line" || item.type === "freedraw") {
      const path = (Array.isArray(item.points) ? item.points : []).flatMap((point): Point[] => {
        const [px, py] = Array.isArray(point) ? [number(point[0]), number(point[1])] : [null, null];
        return px === null || py === null ? [] : [[x + px, y + py]];
      });
      points += path.length;
      if (points > DRAWING_LIMITS.points) throw new DrawingError("The drawing has too many points.");
      if (path.length < 2) continue;
      lines.push({
        id,
        points: path,
        label: labels.get(id) ?? "",
        dashed,
        smooth: item.type === "freedraw" || Boolean(item.roundness),
        startArrow: Boolean(item.startArrowhead),
        endArrow: item.endArrowhead === undefined ? item.type === "arrow" : Boolean(item.endArrowhead),
        stroke: ink(item.strokeColor),
      });
      continue;
    }
    const kind = EXCALIDRAW_SHAPES[String(item.type)];
    if (!kind || (kind === "text" && typeof item.containerId === "string")) continue;
    const own = kind === "text" ? item.text : item.type === "image" ? "Picture" : item.name;
    const label = labels.get(id) ?? (typeof own === "string" ? clip(own) : "");
    if (kind === "text" && !label) continue;
    shapes.push({
      id,
      kind: kind === "rect" && item.roundness ? "round" : kind,
      x,
      y,
      w: Math.max(1, number(item.width) ?? 120),
      h: Math.max(1, number(item.height) ?? 60),
      angle: round(((number(item.angle) ?? 0) * 180) / Math.PI),
      label,
      labelAt: item.type === "frame" || item.type === "magicframe" ? "top" : "middle",
      brokenByFile: true,
      fontSize: Math.min(96, Math.max(6, number(item.fontSize) ?? 16)),
      dashed,
      ...(kind === "text" ? { stroke: ink(item.strokeColor) } : { fill: paper(item.backgroundColor), stroke: ink(item.strokeColor) }),
    });
  }
  return shapes.length || lines.length ? [finish("", shapes, lines)] : [];
}

export async function parseDrawing(kind: DrawingKind, source: string): Promise<DrawingResult> {
  const name = kind === "drawio" ? "draw.io" : "Excalidraw";
  try {
    if (source.length > DRAWING_LIMITS.sourceChars) throw new DrawingError(`The ${name} file is too large.`);
    const pages = kind === "drawio" ? await parseDrawio(source) : parseExcalidraw(source);
    if (!pages.length) throw new DrawingError(`The ${name} file has nothing to draw.`);
    return { ok: true, pages };
  } catch (error) {
    return { ok: false, error: error instanceof DrawingError ? error.message : `The ${name} file could not be read.` };
  }
}
