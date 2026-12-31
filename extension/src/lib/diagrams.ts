export type DiagramKind = "mermaid" | "drawio" | "excalidraw";

export type DiagramNodeShape = "rect" | "round" | "diamond" | "ellipse" | "text";

export interface DiagramNode {
  id: string;
  label: string;
  x: number;
  y: number;
  w: number;
  h: number;
  shape: DiagramNodeShape;
  fill?: string;
  stroke?: string;
  detail?: string[];
}

export type DiagramEdgeMarker = "arrow" | "triangle" | "diamond" | "filledDiamond" | "none";

export interface DiagramEdge {
  id: string;
  label: string;
  dashed: boolean;
  marker?: DiagramEdgeMarker;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface DiagramPieSlice {
  label: string;
  value: number;
  percent: number;
  startAngle: number;
  endAngle: number;
  color: string;
}

export interface DiagramPie {
  title: string;
  showData: boolean;
  cx: number;
  cy: number;
  radius: number;
  slices: DiagramPieSlice[];
}

export interface DiagramXYSeries {
  kind: "bar" | "line";
  name: string;
  values: number[];
  color: string;
}

export interface DiagramXYChart {
  title: string;
  xLabel: string;
  yLabel: string;
  categories: string[];
  series: DiagramXYSeries[];
  min: number;
  max: number;
  horizontal: boolean;
}

export type DiagramGanttStatus = "normal" | "done" | "active" | "crit";

export interface DiagramGanttTask {
  id: string;
  name: string;
  section: string;
  start: number;
  end: number;
  milestone: boolean;
  status: DiagramGanttStatus;
  color: string;
}

export interface DiagramGantt {
  title: string;
  startDay: number;
  span: number;
  sections: string[];
  tasks: DiagramGanttTask[];
}

export interface DiagramTimelinePeriod {
  label: string;
  section: string;
  events: string[];
  color: string;
}

export interface DiagramTimeline {
  title: string;
  sections: string[];
  periods: DiagramTimelinePeriod[];
}

export interface DiagramJourneyStep {
  label: string;
  section: string;
  score: number;
  actors: string[];
  color: string;
}

export interface DiagramJourney {
  title: string;
  sections: string[];
  actors: string[];
  steps: DiagramJourneyStep[];
}

export interface DiagramQuadrantPoint {
  label: string;
  x: number;
  y: number;
  quadrant: 1 | 2 | 3 | 4;
  color: string;
}

export interface DiagramQuadrant {
  title: string;
  xLow: string;
  xHigh: string;
  yLow: string;
  yHigh: string;
  quadrants: [string, string, string, string];
  points: DiagramQuadrantPoint[];
}

export type DiagramGitCommitType = "normal" | "reverse" | "highlight";

export interface DiagramGitCommit {
  index: number;
  id: string;
  branch: string;
  lane: number;
  tag: string;
  type: DiagramGitCommitType;
  parent: number | null;
  mergeParent: number | null;
}

export interface DiagramGitBranch {
  name: string;
  lane: number;
  color: string;
}

export interface DiagramGitGraph {
  title: string;
  branches: DiagramGitBranch[];
  commits: DiagramGitCommit[];
  columnWidth: number;
}

export interface DiagramMindmapNode {
  index: number;
  label: string;
  depth: number;
  parent: number | null;
  x: number;
  y: number;
  color: string;
}

export interface DiagramMindmap {
  nodes: DiagramMindmapNode[];
  levels: number;
}

export interface DiagramSpec {
  kind: DiagramKind;
  title: string;
  width: number;
  height: number;
  nodes: DiagramNode[];
  edges: DiagramEdge[];
  pie?: DiagramPie;
  xyChart?: DiagramXYChart;
  gantt?: DiagramGantt;
  timeline?: DiagramTimeline;
  journey?: DiagramJourney;
  quadrant?: DiagramQuadrant;
  gitGraph?: DiagramGitGraph;
  mindmap?: DiagramMindmap;
}

export const GANTT_METRICS = {
  width: 760,
  labelWidth: 200,
  padRight: 16,
  top: 44,
  rowHeight: 22,
  sectionHeight: 22,
  axisHeight: 28,
  barHeight: 12,
} as const;

export const TIMELINE_METRICS = {
  width: 760,
  top: 44,
  bottom: 16,
  axisX: 116,
  labelGap: 12,
  eventIndent: 18,
  eventLineHeight: 20,
  periodGap: 10,
  sectionHeight: 26,
} as const;

export const JOURNEY_METRICS = {
  width: 760,
  top: 44,
  bottom: 16,
  labelX: 16,
  labelWidth: 196,
  plotX: 236,
  plotWidth: 320,
  actorX: 572,
  actorWidth: 172,
  sectionHeight: 26,
  rowHeight: 40,
  dotRadius: 5.5,
} as const;

export const JOURNEY_SCORE_COLORS = ["#d45f57", "#c58a2a", "#8a8a2e", "#4f8fe8", "#3fa76b"] as const;

export const QUADRANT_METRICS = {
  width: 760,
  height: 540,
  top: 58,
  bottom: 62,
  left: 64,
  plotWidth: 600,
  plotHeight: 420,
  pointRadius: 4.5,
} as const;

export const QUADRANT_COLORS = ["#3fa76b", "#c58a2a", "#d45f57", "#4f8fe8"] as const;

export const GITGRAPH_METRICS = {
  width: 760,
  left: 96,
  right: 24,
  top: 56,
  bottom: 28,
  laneHeight: 34,
  minColumnWidth: 56,
  dotRadius: 6,
} as const;

export const MINDMAP_METRICS = {
  columnWidth: 176,
  rowHeight: 34,
  nodeWidth: 148,
  nodeHeight: 24,
  padLeft: 20,
  padRight: 20,
  padTop: 24,
  padBottom: 20,
} as const;

export const DIAGRAM_LIMITS = {
  sourceChars: 16000,
  nodes: 60,
  edges: 120,
  elements: 200,
  pieSlices: 24,
  xyCategories: 24,
  xySeries: 4,
  xyPoints: 96,
  ganttTasks: 60,
  ganttSections: 20,
  ganttSpanDays: 3660,
  timelinePeriods: 30,
  timelineSections: 12,
  timelineEventsPerPeriod: 4,
  journeySteps: 40,
  journeySections: 12,
  journeyActorsPerStep: 6,
  journeyActors: 16,
  quadrantPoints: 40,
  gitgraphCommits: 40,
  gitgraphBranches: 8,
  mindmapNodes: 60,
  mindmapDepth: 8,
  labelChars: 120,
  canvas: 3200,
} as const;

export const DIAGRAM_PALETTE = [
  "#4f8fe8",
  "#3fa76b",
  "#c58a2a",
  "#b05fc4",
  "#d45f57",
  "#2b9cb0",
  "#8a8a2e",
  "#6f6fd0",
] as const;

const XY_PALETTE = [
  "#4f8fe8",
  "#c58a2a",
  "#3fa76b",
  "#b05fc4",
] as const;

const HEX_COLOR = /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/;

export function sanitizeDiagramColor(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  if (!HEX_COLOR.test(trimmed)) return undefined;
  return trimmed;
}

export function diagramKindForLang(lang: string): DiagramKind | null {
  switch (lang.toLowerCase()) {
    case "mermaid":
      return "mermaid";
    case "drawio":
    case "draw.io":
    case "mxgraph":
      return "drawio";
    case "excalidraw":
      return "excalidraw";
    default:
      return null;
  }
}

function cleanLabel(raw: unknown, fallback = ""): string {
  if (typeof raw !== "string") return fallback;
  const stripped = raw
    .replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi, "")
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/<[^>]*>/g, "")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'")
    .replace(/\s+/g, " ")
    .trim();
  const value = stripped || fallback;
  return value.length > DIAGRAM_LIMITS.labelChars
    ? `${value.slice(0, DIAGRAM_LIMITS.labelChars - 1)}…`
    : value;
}

function finiteNumber(value: unknown, fallback = 0): number {
  const n = typeof value === "number" ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function fitCanvas(spec: DiagramSpec): DiagramSpec {
  const maxExtent = DIAGRAM_LIMITS.canvas;
  const width = Math.max(1, spec.width);
  const height = Math.max(1, spec.height);
  const factor = Math.min(1, maxExtent / width, maxExtent / height);
  if (factor >= 1) {
    return { ...spec, width: Math.ceil(width), height: Math.ceil(height) };
  }
  const scale = (value: number) => Math.round(value * factor * 100) / 100;
  return {
    ...spec,
    width: Math.ceil(width * factor),
    height: Math.ceil(height * factor),
    nodes: spec.nodes.map((node) => ({
      ...node,
      x: scale(node.x),
      y: scale(node.y),
      w: Math.max(8, scale(node.w)),
      h: Math.max(8, scale(node.h)),
    })),
    edges: spec.edges.map((edge) => ({
      ...edge,
      x1: scale(edge.x1),
      y1: scale(edge.y1),
      x2: scale(edge.x2),
      y2: scale(edge.y2),
    })),
    ...(spec.pie
      ? {
          pie: {
            ...spec.pie,
            cx: scale(spec.pie.cx),
            cy: scale(spec.pie.cy),
            radius: Math.max(8, scale(spec.pie.radius)),
          },
        }
      : {}),
  };
}

/* ------------------------------------------------------------------ */
/* Mermaid flowchart / stateDiagram                                    */
/* ------------------------------------------------------------------ */

interface DraftNode {
  id: string;
  label: string;
  shape: DiagramNodeShape;
  fill?: string;
  stroke?: string;
}

interface DraftEdge {
  from: string;
  to: string;
  label: string;
  dashed: boolean;
}

function parseFlowNodeAt(
  text: string,
  start: number,
): { node: DraftNode; next: number } | null {
  const slice = text.slice(start);
  const idMatch = /^[A-Za-z0-9_][A-Za-z0-9_-]*/.exec(slice);
  if (!idMatch) return null;
  const id = idMatch[0];
  let next = start + id.length;
  let label = id;
  let shape: DiagramNodeShape = "rect";
  const rest = text.slice(next);

  const readWrapped = (open: string, close: string): string | null => {
    if (!rest.startsWith(open)) return null;
    const end = rest.indexOf(close, open.length);
    if (end < 0) return null;
    return rest.slice(open.length, end);
  };

  let inner: string | null = null;
  let consumed = 0;
  if (rest.startsWith("((")) {
    inner = readWrapped("((", "))");
    if (inner !== null) {
      shape = "ellipse";
      consumed = inner.length + 4;
    }
  } else if (rest.startsWith("([")) {
    inner = readWrapped("([", "])");
    if (inner !== null) {
      shape = "round";
      consumed = inner.length + 4;
    }
  } else if (rest.startsWith("[")) {
    inner = readWrapped("[", "]");
    if (inner !== null) {
      shape = "rect";
      consumed = inner.length + 2;
    }
  } else if (rest.startsWith("(")) {
    inner = readWrapped("(", ")");
    if (inner !== null) {
      shape = "round";
      consumed = inner.length + 2;
    }
  } else if (rest.startsWith("{")) {
    inner = readWrapped("{", "}");
    if (inner !== null) {
      shape = "diamond";
      consumed = inner.length + 2;
    }
  } else if (rest.startsWith(">")) {
    inner = readWrapped(">", "]");
    if (inner !== null) {
      shape = "rect";
      consumed = inner.length + 2;
    }
  }

  if (inner !== null) {
    let trimmed = inner.trim();
    if (
      trimmed.length >= 2 &&
      ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
        (trimmed.startsWith("'") && trimmed.endsWith("'")))
    ) {
      trimmed = trimmed.slice(1, -1);
    }
    label = cleanLabel(trimmed, id);
    next += consumed;
  }
  return { node: { id, label, shape }, next };
}

const ARROW_PATTERNS: Array<{ re: RegExp; dashed: boolean }> = [
  { re: /^-\.\s*([^.\n]+?)\s*\.->/, dashed: true },
  { re: /^-\.->\s*\|([^|\n]*)\|/, dashed: true },
  { re: /^-\.->/, dashed: true },
  { re: /^--\s+([^\n]+?)\s+-->/, dashed: false },
  { re: /^==>\s*\|([^|\n]*)\|/, dashed: false },
  { re: /^-->\s*\|([^|\n]*)\|/, dashed: false },
  { re: /^-->/, dashed: false },
  { re: /^==>/, dashed: false },
  { re: /^---/, dashed: false },
  { re: /^==/, dashed: false },
];

function matchArrow(
  text: string,
  start: number,
): { label: string; dashed: boolean; next: number } | null {
  const raw = text.slice(start);
  const trimmedStart = raw.trimStart();
  const skipped = raw.length - trimmedStart.length;
  for (const pattern of ARROW_PATTERNS) {
    const match = pattern.re.exec(trimmedStart);
    if (match) {
      return {
        label: cleanLabel(match[1] ?? ""),
        dashed: pattern.dashed,
        next: start + skipped + match[0].length,
      };
    }
  }
  return null;
}

function parseFlowLines(lines: string[]): { nodes: DraftNode[]; edges: DraftEdge[] } | null {
  const nodes = new Map<string, DraftNode>();
  const edges: DraftEdge[] = [];
  const skip = /^(%%|subgraph\b|end\b|direction\b|classDef\b|class\b|linkStyle\b|style\b|click\b)/;

  for (const rawLine of lines) {
    const line = rawLine.replace(/;+\s*$/, "").trim();
    if (!line || skip.test(line)) continue;
    let cursor = 0;
    let previous: DraftNode | null = null;
    let pending: { label: string; dashed: boolean } | null = null;
    let guard = 0;
    while (cursor < line.length && guard < 400) {
      guard += 1;
      while (cursor < line.length && /[\s&]/.test(line[cursor])) cursor += 1;
      if (cursor >= line.length) break;
      const parsed = parseFlowNodeAt(line, cursor);
      if (!parsed) return null;
      const existing = nodes.get(parsed.node.id);
      if (existing) {
        if (parsed.node.label !== parsed.node.id) {
          existing.label = parsed.node.label;
          existing.shape = parsed.node.shape;
        }
      } else {
        if (nodes.size >= DIAGRAM_LIMITS.nodes) return null;
        nodes.set(parsed.node.id, parsed.node);
      }
      if (previous && pending) {
        if (edges.length >= DIAGRAM_LIMITS.edges) return null;
        edges.push({
          from: previous.id,
          to: parsed.node.id,
          label: pending.label,
          dashed: pending.dashed,
        });
      }
      previous = nodes.get(parsed.node.id)!;
      cursor = parsed.next;
      const arrow = matchArrow(line, cursor);
      if (!arrow) break;
      pending = { label: arrow.label, dashed: arrow.dashed };
      cursor = arrow.next;
    }
  }
  return { nodes: [...nodes.values()], edges };
}

function layoutFlow(
  kind: DiagramKind,
  title: string,
  drafts: DraftNode[],
  edges: DraftEdge[],
  direction: "TD" | "LR",
): DiagramSpec | null {
  if (!drafts.length) return null;
  const index = new Map(drafts.map((node, i) => [node.id, i]));
  const outgoing: number[][] = drafts.map(() => []);
  const incoming: number[] = drafts.map(() => 0);
  for (const edge of edges) {
    const from = index.get(edge.from);
    const to = index.get(edge.to);
    if (from === undefined || to === undefined || from === to) continue;
    outgoing[from].push(to);
    incoming[to] += 1;
  }
  const layers = Array.from<number>({ length: drafts.length }).fill(-1);
  const queue: number[] = [];
  for (let i = 0; i < drafts.length; i += 1) {
    if (incoming[i] === 0) {
      layers[i] = 0;
      queue.push(i);
    }
  }
  if (!queue.length) {
    layers[0] = 0;
    queue.push(0);
  }
  while (queue.length) {
    const current = queue.shift()!;
    for (const next of outgoing[current]) {
      if (layers[next] === -1) {
        layers[next] = layers[current] + 1;
        queue.push(next);
      }
    }
  }
  // Any node left unvisited (cycle reachable only through other cycles).
  let extra = 0;
  for (let i = 0; i < drafts.length; i += 1) {
    if (layers[i] === -1) {
      layers[i] = extra % 6;
      extra += 1;
    }
  }

  const layerCount = Math.max(...layers) + 1;
  const columns: number[][] = Array.from({ length: layerCount }, () => []);
  for (let i = 0; i < drafts.length; i += 1) columns[layers[i]].push(i);

  const nodeW = 164;
  const nodeH = 48;
  const gapAlong = 56;
  const gapAcross = 44;
  const margin = 28;
  const positions = Array.from({ length: drafts.length }, () => ({ x: 0, y: 0 }));

  let totalW = 0;
  let totalH = 0;
  if (direction === "TD") {
    const layerWidths = columns.map((column) => column.length * nodeW + Math.max(0, column.length - 1) * gapAlong);
    totalW = Math.max(...layerWidths, 0);
    totalH = layerCount * nodeH + Math.max(0, layerCount - 1) * gapAcross;
    columns.forEach((column, layer) => {
      const width = layerWidths[layer];
      const offset = margin + (totalW - width) / 2;
      column.forEach((nodeIndex, row) => {
        positions[nodeIndex] = {
          x: offset + row * (nodeW + gapAlong),
          y: margin + layer * (nodeH + gapAcross),
        };
      });
    });
  } else {
    const layerHeights = columns.map((column) => column.length * nodeH + Math.max(0, column.length - 1) * gapAcross);
    totalH = Math.max(...layerHeights, 0);
    totalW = layerCount * nodeW + Math.max(0, layerCount - 1) * gapAlong;
    columns.forEach((column, layer) => {
      const height = layerHeights[layer];
      const offset = margin + (totalH - height) / 2;
      column.forEach((nodeIndex, row) => {
        positions[nodeIndex] = {
          x: margin + layer * (nodeW + gapAlong),
          y: offset + row * (nodeH + gapAcross),
        };
      });
    });
  }

  const nodes: DiagramNode[] = drafts.map((draft, i) => ({
    id: draft.id,
    label: draft.label,
    x: positions[i].x,
    y: positions[i].y,
    w: nodeW,
    h: nodeH,
    shape: draft.shape,
    ...(draft.fill ? { fill: draft.fill } : {}),
    ...(draft.stroke ? { stroke: draft.stroke } : {}),
  }));

  const byId = new Map(nodes.map((node) => [node.id, node]));
  const laidOutEdges: DiagramEdge[] = [];
  edges.forEach((edge, i) => {
    const from = byId.get(edge.from);
    const to = byId.get(edge.to);
    if (!from || !to) return;
    if (from.id === to.id) {
      laidOutEdges.push({
        id: `edge-${i}`,
        label: edge.label,
        dashed: edge.dashed,
        x1: from.x + from.w,
        y1: from.y + from.h / 2,
        x2: from.x + from.w + 20,
        y2: from.y + from.h / 2,
      });
      return;
    }
    laidOutEdges.push({
      id: `edge-${i}`,
      label: edge.label,
      dashed: edge.dashed,
      x1: from.x + from.w / 2,
      y1: from.y + from.h / 2,
      x2: to.x + to.w / 2,
      y2: to.y + to.h / 2,
    });
  });

  return fitCanvas({
    kind,
    title,
    width: totalW + margin * 2,
    height: totalH + margin * 2,
    nodes,
    edges: laidOutEdges,
  });
}

function parseMermaidFlowchart(lines: string[]): DiagramSpec | null {
  const head = lines[0];
  const direction: "TD" | "LR" = /\b(?:LR|RL)\b/i.test(head) ? "LR" : "TD";
  const parsed = parseFlowLines(lines.slice(1));
  if (!parsed) return null;
  return layoutFlow("mermaid", "Mermaid flowchart", parsed.nodes, parsed.edges, direction);
}

function parseMermaidSequence(lines: string[]): DiagramSpec | null {
  const participants: Array<{ id: string; label: string }> = [];
  const order = new Map<string, number>();
  const messages: Array<{ from: string; to: string; label: string; dashed: boolean }> = [];
  const ensure = (id: string, label?: string) => {
    if (order.has(id)) {
      if (label) participants[order.get(id)!].label = label;
      return;
    }
    if (participants.length >= DIAGRAM_LIMITS.nodes) return;
    order.set(id, participants.length);
    participants.push({ id, label: label ?? id });
  };
  const skip = /^(%%|autonumber\b|activate\b|deactivate\b|loop\b|alt\b|else\b|end\b|opt\b|par\b|and\b|rect\b|critical\b|break\b|box\b|note\b)/i;
  const messageRe = /^([A-Za-z0-9_]+)\s*(-->>|->>|-->|->|--x|-x|--\)|-\))\s*([A-Za-z0-9_]+)\s*:\s*(.*)$/;

  for (const raw of lines) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || skip.test(line)) continue;
    const participant = /^(?:participant|actor)\s+([A-Za-z0-9_]+)(?:\s+as\s+(.+))?$/i.exec(line);
    if (participant) {
      ensure(participant[1], participant[2] ? cleanLabel(participant[2], participant[1]) : undefined);
      continue;
    }
    const message = messageRe.exec(line);
    if (message) {
      const from = message[1];
      const to = message[3];
      ensure(from);
      ensure(to);
      if (messages.length >= DIAGRAM_LIMITS.edges) return null;
      messages.push({
        from,
        to,
        label: cleanLabel(message[4]),
        dashed: message[2].startsWith("--"),
      });
    }
  }
  if (!participants.length) return null;
  if (participants.length > DIAGRAM_LIMITS.nodes) return null;

  const nodeW = 148;
  const nodeH = 42;
  const gap = 48;
  const margin = 24;
  const step = 46;
  const firstMessageY = margin + nodeH + 42;
  const width = margin * 2 + participants.length * nodeW + (participants.length - 1) * gap;
  const nodes: DiagramNode[] = participants.map((participant, i) => ({
    id: participant.id,
    label: participant.label,
    x: margin + i * (nodeW + gap),
    y: margin,
    w: nodeW,
    h: nodeH,
    shape: "round",
  }));
  const center = new Map(participants.map((participant, i) => [participant.id, margin + i * (nodeW + gap) + nodeW / 2]));
  const edges: DiagramEdge[] = messages.map((message, i) => {
    const y = firstMessageY + i * step;
    const x1 = center.get(message.from) ?? margin;
    const x2 = center.get(message.to) ?? margin;
    return {
      id: `message-${i}`,
      label: message.label,
      dashed: message.dashed,
      x1,
      y1: y,
      x2: message.from === message.to ? x1 + 44 : x2,
      y2: y,
    };
  });
  const height = firstMessageY + messages.length * step + margin;

  // Lifelines are drawn as thin dashed edges with no label would be noisy; keep participants + messages.
  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid sequence diagram",
    width,
    height,
    nodes,
    edges,
  });
}

function parseMermaidState(lines: string[]): DiagramSpec | null {
  const drafts = new Map<string, DraftNode>();
  const edges: DraftEdge[] = [];
  const addState = (id: string, label?: string, shape: DiagramNodeShape = "round") => {
    const existing = drafts.get(id);
    if (existing) {
      if (label) existing.label = label;
      return;
    }
    if (drafts.size >= DIAGRAM_LIMITS.nodes) return;
    drafts.set(id, { id, label: label ?? id, shape });
  };
  const transition = /^(\[\*\]|[A-Za-z0-9_]+)\s*-->\s*(\[\*\]|[A-Za-z0-9_]+)(?:\s*:\s*(.*))?$/;
  const skip = /^(%%|direction\b|classDef\b|class\b|note\b|end\b|state\s+\S+\s*\{)/;
  for (const raw of lines) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || skip.test(line)) continue;
    const transitionMatch = transition.exec(line);
    if (transitionMatch) {
      const from = transitionMatch[1] === "[*]" ? "__start" : transitionMatch[1];
      const to = transitionMatch[2] === "[*]" ? "__end" : transitionMatch[2];
      addState(from, from === "__start" ? "" : undefined, from === "__start" ? "ellipse" : "round");
      addState(to, to === "__end" ? "" : undefined, to === "__end" ? "ellipse" : "round");
      if (edges.length >= DIAGRAM_LIMITS.edges) return null;
      edges.push({
        from,
        to,
        label: cleanLabel(transitionMatch[3] ?? ""),
        dashed: false,
      });
      continue;
    }
    const declaration = /^state\s+"([^"]+)"\s+as\s+([A-Za-z0-9_]+)/.exec(line);
    if (declaration) {
      addState(declaration[2], cleanLabel(declaration[1], declaration[2]));
      continue;
    }
  }
  if (!drafts.size) return null;
  return layoutFlow("mermaid", "Mermaid state diagram", [...drafts.values()], edges, "TD");
}

/* ------------------------------------------------------------------ */
/* Mermaid classDiagram                                                */
/* ------------------------------------------------------------------ */

interface ClassDraft {
  id: string;
  label: string;
  detail: string[];
}

const CLASS_NAME = /[A-Za-z_][A-Za-z0-9_]*/;
const CLASS_ARROW_RE = /(<\|--|--\|>|<\|\.\.|\.\.\|>|\*--|--\*|o--|--o|-->|<--|\.\.>|<\.\.|--|\.\.)/;
const CLASS_CARDINALITY = String.raw`(?:"[^"]*"|[0-9]+(?:\.[.*0-9]+)*|\*)`;

function classIdBefore(text: string): string | null {
  const cleaned = text
    .trim()
    .replace(new RegExp(String.raw`\s+${CLASS_CARDINALITY}\s*$`), "")
    .trim();
  const match = new RegExp(`(${CLASS_NAME.source})$`).exec(cleaned);
  return match ? match[1] : null;
}

function classIdAfter(text: string): string | null {
  const cleaned = text
    .trim()
    .replace(new RegExp(String.raw`^\s*${CLASS_CARDINALITY}\s+`), "")
    .trim();
  const match = new RegExp(`^${CLASS_NAME.source}`).exec(cleaned);
  return match ? match[0] : null;
}

function classEdgeStyle(arrow: string): { dashed: boolean; marker: DiagramEdgeMarker; reverse: boolean } {
  const dashed = arrow.includes("..");
  const reverse = /^[<*o]/.test(arrow);
  if (arrow.includes("|")) return { dashed, marker: "triangle", reverse };
  if (arrow.includes("*")) return { dashed, marker: "filledDiamond", reverse };
  if (arrow.includes("o")) return { dashed, marker: "diamond", reverse };
  if (arrow.includes("<") || arrow.includes(">")) return { dashed, marker: "arrow", reverse };
  return { dashed, marker: "none", reverse };
}

function layoutEntityDiagram(
  title: string,
  drafts: ClassDraft[],
  edges: Array<{ from: string; to: string; label: string; dashed: boolean; marker: DiagramEdgeMarker }>,
): DiagramSpec | null {
  if (!drafts.length) return null;
  const index = new Map(drafts.map((node, i) => [node.id, i]));
  const outgoing: number[][] = drafts.map(() => []);
  const incoming: number[] = drafts.map(() => 0);
  for (const edge of edges) {
    const from = index.get(edge.from);
    const to = index.get(edge.to);
    if (from === undefined || to === undefined || from === to) continue;
    outgoing[from].push(to);
    incoming[to] += 1;
  }
  const layers = Array.from<number>({ length: drafts.length }).fill(-1);
  const queue: number[] = [];
  for (let i = 0; i < drafts.length; i += 1) {
    if (incoming[i] === 0) {
      layers[i] = 0;
      queue.push(i);
    }
  }
  if (!queue.length) {
    layers[0] = 0;
    queue.push(0);
  }
  while (queue.length) {
    const current = queue.shift()!;
    for (const next of outgoing[current]) {
      if (layers[next] === -1) {
        layers[next] = layers[current] + 1;
        queue.push(next);
      }
    }
  }
  let extra = 0;
  for (let i = 0; i < drafts.length; i += 1) {
    if (layers[i] === -1) {
      layers[i] = extra % 6;
      extra += 1;
    }
  }
  const layerCount = Math.max(...layers) + 1;
  const columns: number[][] = Array.from({ length: layerCount }, () => []);
  for (let i = 0; i < drafts.length; i += 1) columns[layers[i]].push(i);

  const nodeW = 224;
  const gapX = 44;
  const gapY = 48;
  const margin = 28;
  const detailLineH = 14;
  const heights = drafts.map((draft) => 32 + Math.min(draft.detail.length, 12) * detailLineH + 8);

  const layerWidths = columns.map((column) => column.length * nodeW + Math.max(0, column.length - 1) * gapX);
  const totalW = Math.max(...layerWidths, 0);
  const layerHeights = columns.map((column) => Math.max(...column.map((i) => heights[i])));
  const totalH = layerHeights.reduce((sum, h) => sum + h, 0) + Math.max(0, layerCount - 1) * gapY;

  const positions = Array.from({ length: drafts.length }, () => ({ x: 0, y: 0 }));
  let cursorY = margin;
  columns.forEach((column, layer) => {
    const offsetX = margin + (totalW - layerWidths[layer]) / 2;
    column.forEach((nodeIndex, row) => {
      const h = heights[nodeIndex];
      positions[nodeIndex] = {
        x: offsetX + row * (nodeW + gapX),
        y: cursorY + (layerHeights[layer] - h) / 2,
      };
    });
    cursorY += layerHeights[layer] + gapY;
  });

  const nodes: DiagramNode[] = drafts.map((draft, i) => ({
    id: draft.id,
    label: draft.label,
    x: positions[i].x,
    y: positions[i].y,
    w: nodeW,
    h: heights[i],
    shape: "rect",
    ...(draft.detail.length ? { detail: draft.detail } : {}),
  }));
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const laidOutEdges: DiagramEdge[] = [];
  edges.forEach((edge, i) => {
    const from = byId.get(edge.from);
    const to = byId.get(edge.to);
    if (!from || !to || from.id === to.id) return;
    laidOutEdges.push({
      id: `edge-${i}`,
      label: edge.label,
      dashed: edge.dashed,
      marker: edge.marker,
      x1: from.x + from.w / 2,
      y1: from.y + from.h / 2,
      x2: to.x + to.w / 2,
      y2: to.y + to.h / 2,
    });
  });

  return fitCanvas({
    kind: "mermaid",
    title,
    width: totalW + margin * 2,
    height: totalH + margin * 2,
    nodes,
    edges: laidOutEdges,
  });
}

function parseMermaidClass(lines: string[]): DiagramSpec | null {
  const drafts = new Map<string, ClassDraft>();
  const edges: Array<{ from: string; to: string; label: string; dashed: boolean; marker: DiagramEdgeMarker }> = [];
  let current: ClassDraft | null = null;

  const ensure = (id: string): ClassDraft | null => {
    const existing = drafts.get(id);
    if (existing) return existing;
    if (drafts.size >= DIAGRAM_LIMITS.nodes) return null;
    const created: ClassDraft = { id, label: id, detail: [] };
    drafts.set(id, created);
    return created;
  };
  const addDetail = (draft: ClassDraft, value: string) => {
    const line = value.replace(/\s+/g, " ").trim().slice(0, DIAGRAM_LIMITS.labelChars);
    if (!line || draft.detail.includes(line) || draft.detail.length >= 12) return;
    draft.detail.push(line);
  };
  const skip = /^(?:%%|direction\b|note\b|link\b|click\b|cssClass\b|classDef\b|style\b)/i;

  for (const raw of lines) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line) continue;
    if (current) {
      if (line === "}") {
        current = null;
        continue;
      }
      if (/^<<.*>>$/.test(line)) {
        addDetail(current, `<<${line.replace(/^<<|>>$/g, "").replace(/[<>]/g, "").slice(0, 40)}>>`);
        continue;
      }
      addDetail(current, cleanLabel(line));
      continue;
    }
    if (skip.test(line)) continue;

    const block = /^class\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{\s*$/.exec(line);
    if (block) {
      current = ensure(block[1]);
      continue;
    }

    const annotation = /^<<\s*(.+?)\s*>>\s*([A-Za-z_][A-Za-z0-9_]*)?$/.exec(line);
    if (annotation) {
      const label = `<<${annotation[1].replace(/[<>]/g, "").slice(0, 40)}>>`;
      if (annotation[2]) {
        const draft = ensure(annotation[2]);
        if (draft) addDetail(draft, label);
      }
      continue;
    }

    const colon = line.indexOf(":");
    const body = colon >= 0 ? line.slice(0, colon).trim() : line;
    const rest = colon >= 0 ? line.slice(colon + 1).trim() : "";

    const arrow = CLASS_ARROW_RE.exec(body);
    if (arrow) {
      const fromId = classIdBefore(body.slice(0, arrow.index));
      const toId = classIdAfter(body.slice(arrow.index + arrow[0].length));
      if (fromId && toId) {
        if (edges.length >= DIAGRAM_LIMITS.edges) return null;
        const style = classEdgeStyle(arrow[0]);
        ensure(fromId);
        ensure(toId);
        edges.push({
          from: style.reverse ? toId : fromId,
          to: style.reverse ? fromId : toId,
          label: cleanLabel(rest),
          dashed: style.dashed,
          marker: style.marker,
        });
        continue;
      }
    }

    if (rest) {
      const memberClass = /^([A-Za-z_][A-Za-z0-9_]*)$/.exec(body);
      if (memberClass) {
        const draft = ensure(memberClass[1]);
        if (draft) addDetail(draft, cleanLabel(rest));
        continue;
      }
    }

    const declaration = /^class\s+([A-Za-z_][A-Za-z0-9_]*)\b/.exec(line);
    if (declaration) {
      ensure(declaration[1]);
    }
  }

  if (!drafts.size) return null;
  return layoutEntityDiagram("Mermaid class diagram", [...drafts.values()], edges);
}

/* ------------------------------------------------------------------ */
/* Mermaid erDiagram                                                  */
/* ------------------------------------------------------------------ */

const ER_NAME = String.raw`[A-Za-z_][A-Za-z0-9_-]*`;
const ER_ENTITY_RE = new RegExp(String.raw`^(${ER_NAME})(?:\[([^\]]*)\])?$`);
const ER_BLOCK_RE = new RegExp(String.raw`^(${ER_NAME})(?:\[([^\]]*)\])?\s*\{\s*$`);
const ER_RELATION_RE = new RegExp(
  String.raw`^(${ER_NAME})(?:\[[^\]]*\])?\s+(\|\||\|o|\}o|\}\|)\s*(--|\.\.)\s*(\|\||o\||o\{|\|\{)\s+(${ER_NAME})(?:\[[^\]]*\])?\s*(?::\s*(.*))?$`,
);

function erCardinality(card: string): string {
  if (card === "||") return "1";
  if (card === "|o" || card === "o|") return "0..1";
  if (card === "}|" || card === "|{") return "1..n";
  if (card === "}o" || card === "o{") return "0..n";
  return card;
}

function parseMermaidEr(lines: string[]): DiagramSpec | null {
  const drafts = new Map<string, ClassDraft>();
  const edges: Array<{ from: string; to: string; label: string; dashed: boolean; marker: DiagramEdgeMarker }> = [];
  let current: ClassDraft | null = null;

  const ensure = (id: string, alias?: string): ClassDraft | null => {
    const existing = drafts.get(id);
    if (existing) {
      if (alias) {
        const label = cleanLabel(alias);
        if (label) existing.label = label;
      }
      return existing;
    }
    if (drafts.size >= DIAGRAM_LIMITS.nodes) return null;
    const label = (alias && cleanLabel(alias)) || id;
    const created: ClassDraft = { id, label, detail: [] };
    drafts.set(id, created);
    return created;
  };
  const addDetail = (draft: ClassDraft, value: string) => {
    const line = value.replace(/\s+/g, " ").trim().slice(0, DIAGRAM_LIMITS.labelChars);
    if (!line || draft.detail.includes(line) || draft.detail.length >= 12) return;
    draft.detail.push(line);
  };
  const skip = /^(?:%%|direction\b|title\b|accTitle\b|accDescr\b|classDef\b|class\b|style\b)/i;

  for (const raw of lines) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line) continue;
    if (current) {
      if (line === "}") {
        current = null;
        continue;
      }
      addDetail(current, cleanLabel(line));
      continue;
    }
    if (skip.test(line)) continue;

    const block = ER_BLOCK_RE.exec(line);
    if (block) {
      current = ensure(block[1], block[2]);
      continue;
    }

    const relation = ER_RELATION_RE.exec(line);
    if (relation) {
      if (edges.length >= DIAGRAM_LIMITS.edges) return null;
      ensure(relation[1]);
      ensure(relation[5]);
      const leftCard = erCardinality(relation[2]);
      const rightCard = erCardinality(relation[4]);
      const relationLabel = cleanLabel(relation[6] ?? "");
      edges.push({
        from: relation[1],
        to: relation[5],
        label: relationLabel ? `${relationLabel} (${leftCard} to ${rightCard})` : `${leftCard} to ${rightCard}`,
        dashed: relation[3] === "..",
        marker: "none",
      });
      continue;
    }

    const entity = ER_ENTITY_RE.exec(line);
    if (entity) ensure(entity[1], entity[2]);
  }

  if (!drafts.size) return null;
  return layoutEntityDiagram("Mermaid ER diagram", [...drafts.values()], edges);
}

function parseMermaidPie(lines: string[]): DiagramSpec | null {
  const header = lines[0].trim();
  let tail = header.replace(/^pie\b/i, "").trim();
  let showData = false;
  let title = "";
  if (/^showData\b/i.test(tail)) {
    showData = true;
    tail = tail.replace(/^showData\b/i, "").trim();
  }
  if (/^title\b/i.test(tail)) {
    title = cleanLabel(tail.replace(/^title\b/i, ""));
    tail = "";
  }
  if (tail) return null;

  const drafts: Array<{ label: string; value: number }> = [];
  for (const raw of lines.slice(1)) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || line.startsWith("%%")) continue;
    if (/^showData\b/i.test(line)) {
      showData = true;
      continue;
    }
    if (/^title\b/i.test(line)) {
      if (!title) title = cleanLabel(line.replace(/^title\b/i, ""));
      continue;
    }
    const match = /^(?:"([^"]*)"|([^:]+?))\s*:\s*(-?\d+(?:\.\d+)?)$/.exec(line);
    if (!match) continue;
    const value = Number(match[3]);
    if (!Number.isFinite(value) || value <= 0) continue;
    if (drafts.length >= DIAGRAM_LIMITS.pieSlices) return null;
    drafts.push({
      label: cleanLabel(match[1] ?? match[2] ?? "", `Slice ${drafts.length + 1}`),
      value,
    });
  }
  if (!drafts.length) return null;
  const total = drafts.reduce((sum, draft) => sum + draft.value, 0);
  if (!(total > 0)) return null;

  const rowHeight = 28;
  const margin = 24;
  const radius = 104;
  const titleBand = title ? 30 : 0;
  const width = 720;
  const height = Math.max(252, titleBand + margin * 2 + drafts.length * rowHeight);
  const cx = margin + radius + 16;
  const cy = titleBand + (height - titleBand) / 2;
  let angle = -Math.PI / 2;
  const slices: DiagramPieSlice[] = drafts.map((draft, index) => {
    const fraction = draft.value / total;
    const startAngle = angle;
    const endAngle = angle + fraction * Math.PI * 2;
    angle = endAngle;
    return {
      label: draft.label,
      value: draft.value,
      percent: Math.round(fraction * 1000) / 10,
      startAngle,
      endAngle,
      color: DIAGRAM_PALETTE[index % DIAGRAM_PALETTE.length],
    };
  });

  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid pie chart",
    width,
    height,
    nodes: [],
    edges: [],
    pie: { title, showData, cx, cy, radius, slices },
  });
}

function unquoteXYLabel(value: string): string {
  const trimmed = value.trim();
  if (
    trimmed.length >= 2 &&
    ((trimmed.startsWith('"') && trimmed.endsWith('"')) || (trimmed.startsWith("'") && trimmed.endsWith("'")))
  ) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

function parseXYList(raw: string): string[] | null {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("[") || !trimmed.endsWith("]")) return null;
  const inner = trimmed.slice(1, -1).trim();
  if (!inner) return [];
  const parts: string[] = [];
  let current = "";
  let quote: string | null = null;
  for (let index = 0; index < inner.length; index += 1) {
    const char = inner[index];
    if (quote) {
      if (char === "\\" && index + 1 < inner.length) {
        current += inner[index + 1];
        index += 1;
      } else if (char === quote) {
        quote = null;
      } else {
        current += char;
      }
    } else if (char === '"' || char === "'") {
      quote = char;
    } else if (char === ",") {
      parts.push(current.trim());
      current = "";
    } else {
      current += char;
    }
  }
  if (quote) return null;
  parts.push(current.trim());
  if (!parts.length || parts.some((part) => !part)) return null;
  return parts;
}

function parseMermaidXYChart(lines: string[]): DiagramSpec | null {
  const header = lines[0].trim();
  const headerMatch = /^xychart(?:-beta)?\b/i.exec(header);
  if (!headerMatch) return null;
  let horizontal = false;
  const headerTail = header.slice(headerMatch[0].length).trim();
  if (headerTail) {
    if (!/^horizontal\s*$/i.test(headerTail)) return null;
    horizontal = true;
  }

  let title = "";
  let xLabel = "";
  let yLabel = "";
  let categories: string[] = [];
  let explicitMin: number | null = null;
  let explicitMax: number | null = null;
  let pointCount = 0;
  const drafts: Array<{ kind: "bar" | "line"; values: number[] }> = [];

  for (const raw of lines.slice(1)) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || line.startsWith("%%")) continue;
    if (/^horizontal\s*$/i.test(line)) {
      horizontal = true;
      continue;
    }
    if (/^title\b/i.test(line)) {
      const value = line.replace(/^title\b/i, "").trim();
      if (!value) return null;
      title = cleanLabel(unquoteXYLabel(value));
      continue;
    }
    if (/^x-axis\b/i.test(line)) {
      let rest = line.replace(/^x-axis\b/i, "").trim();
      if (rest.startsWith('"') || rest.startsWith("'")) {
        const quote = rest[0];
        const close = rest.indexOf(quote, 1);
        if (close < 0) return null;
        xLabel = cleanLabel(rest.slice(1, close));
        rest = rest.slice(close + 1).trim();
      }
      const values = parseXYList(rest);
      if (!values || values.length === 0 || values.length > DIAGRAM_LIMITS.xyCategories) return null;
      categories = values.map((value, index) => cleanLabel(unquoteXYLabel(value), String(index + 1)));
      continue;
    }
    if (/^y-axis\b/i.test(line)) {
      let rest = line.replace(/^y-axis\b/i, "").trim();
      if (rest.startsWith('"') || rest.startsWith("'")) {
        const quote = rest[0];
        const close = rest.indexOf(quote, 1);
        if (close < 0) return null;
        yLabel = cleanLabel(rest.slice(1, close));
        rest = rest.slice(close + 1).trim();
      }
      if (rest) {
        const bounds = /^(-?(?:\d+(?:\.\d+)?|\.\d+))\s*-->\s*(-?(?:\d+(?:\.\d+)?|\.\d+))$/.exec(rest);
        if (!bounds) return null;
        const low = Number(bounds[1]);
        const high = Number(bounds[2]);
        if (!Number.isFinite(low) || !Number.isFinite(high) || high <= low) return null;
        if (Math.abs(low) > 1e12 || Math.abs(high) > 1e12) return null;
        explicitMin = low;
        explicitMax = high;
      }
      continue;
    }
    const seriesMatch = /^(bar|line)\b(.*)$/i.exec(line);
    if (seriesMatch) {
      const kind: "bar" | "line" = seriesMatch[1].toLowerCase() === "bar" ? "bar" : "line";
      const parts = parseXYList(seriesMatch[2]);
      if (!parts || parts.length === 0 || parts.length > DIAGRAM_LIMITS.xyCategories) return null;
      const values = parts.map((part) => Number(part));
      if (values.some((value) => !Number.isFinite(value) || Math.abs(value) > 1e12)) return null;
      if (drafts.length >= DIAGRAM_LIMITS.xySeries) return null;
      pointCount += values.length;
      if (pointCount > DIAGRAM_LIMITS.xyPoints) return null;
      drafts.push({ kind, values });
    }
  }

  if (!drafts.length) return null;
  const maxValues = Math.max(...drafts.map((draft) => draft.values.length));
  if (categories.length === 0) {
    categories = Array.from({ length: maxValues }, (_, index) => String(index + 1));
  }
  if (maxValues > categories.length) return null;

  let barCount = 0;
  let lineCount = 0;
  const series: DiagramXYSeries[] = drafts.map((draft, index) => {
    let name: string;
    if (draft.kind === "bar") {
      barCount += 1;
      name = barCount === 1 ? "Bar" : `Bar ${barCount}`;
    } else {
      lineCount += 1;
      name = lineCount === 1 ? "Line" : `Line ${lineCount}`;
    }
    return {
      kind: draft.kind,
      name,
      values: draft.values,
      color: XY_PALETTE[index % XY_PALETTE.length],
    };
  });

  let min = 0;
  let max = 1;
  if (explicitMin === null || explicitMax === null) {
    const allValues = series.flatMap((item) => item.values);
    const hasBar = series.some((item) => item.kind === "bar");
    if (hasBar) {
      const low = Math.min(0, Math.min(...allValues));
      const high = Math.max(0, Math.max(...allValues));
      if (low === 0 && high === 0) {
        min = 0;
        max = 1;
      } else if (low === 0) {
        min = 0;
        max = high * 1.08;
      } else if (high === 0) {
        min = low * 1.08;
        max = 0;
      } else {
        const pad = (high - low) * 0.08;
        min = low - pad;
        max = high + pad;
      }
    } else {
      let low = Math.min(...allValues);
      let high = Math.max(...allValues);
      if (low === high) {
        low -= 1;
        high += 1;
      }
      const pad = (high - low) * 0.08;
      min = low - pad;
      max = high + pad;
    }
  } else {
    min = explicitMin;
    max = explicitMax;
  }
  if (!(max > min)) return null;

  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid xychart",
    width: 720,
    height: 300,
    nodes: [],
    edges: [],
    xyChart: { title, xLabel, yLabel, categories, series, min, max, horizontal },
  });
}

const GANTT_DATE = /^(\d{4})-(\d{2})-(\d{2})$/;
const GANTT_DURATION = /^(\d+(?:\.\d+)?)\s*(d|w|h|m)$/i;
const GANTT_AFTER = /^after\s+([A-Za-z0-9_.-]+)$/i;
const GANTT_DIRECTIVE =
  /^(?:excludes|includes|axisformat|tickinterval|todaymarker|weekday|inclusiveenddates|topaxis|displaymode|acctitle|accdescr|click|classdef|class|style)\b/i;
const GANTT_CRIT_COLOR = "#d45f57";

function parseGanttDate(text: string): number | null {
  const match = GANTT_DATE.exec(text.trim());
  if (!match) return null;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (year < 1900 || year > 2200 || month < 1 || month > 12 || day < 1 || day > 31) return null;
  const ms = Date.UTC(year, month - 1, day);
  const date = new Date(ms);
  if (date.getUTCFullYear() !== year || date.getUTCMonth() !== month - 1 || date.getUTCDate() !== day) return null;
  return Math.round(ms / 86400000);
}

function parseGanttDurationDays(text: string): number | null {
  const match = GANTT_DURATION.exec(text.trim());
  if (!match) return null;
  const amount = Number(match[1]);
  if (!Number.isFinite(amount) || amount < 0 || amount > DIAGRAM_LIMITS.ganttSpanDays) return null;
  switch (match[2].toLowerCase()) {
    case "d":
      return amount;
    case "w":
      return amount * 7;
    case "h":
      return amount / 24;
    default:
      return amount / 1440;
  }
}

function parseMermaidGantt(lines: string[]): DiagramSpec | null {
  let title = "";
  let currentSection = "";
  const sectionOrder: string[] = [];
  const seenIds = new Set<string>();
  const drafts: Array<{
    id: string;
    name: string;
    section: string;
    milestone: boolean;
    status: DiagramGanttStatus;
    startDay: number | null;
    afterId: string | null;
    endDay: number | null;
    duration: number | null;
  }> = [];

  for (const raw of lines.slice(1)) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || line.startsWith("%%")) continue;
    if (/^dateformat\b/i.test(line)) {
      if (!/^dateformat\s+yyyy-mm-dd\s*$/i.test(line)) return null;
      continue;
    }
    if (/^title\b/i.test(line) && !line.includes(":")) {
      const value = unquoteXYLabel(line.replace(/^title\b/i, "").trim());
      if (value) title = cleanLabel(value);
      continue;
    }
    if (/^section\b/i.test(line)) {
      const name = cleanLabel(
        line.replace(/^section\b/i, "").trim(),
        `Section ${sectionOrder.length + 1}`,
      );
      currentSection = name;
      if (!sectionOrder.includes(name)) {
        if (sectionOrder.length >= DIAGRAM_LIMITS.ganttSections) return null;
        sectionOrder.push(name);
      }
      continue;
    }
    if (GANTT_DIRECTIVE.test(line)) continue;
    const colon = line.indexOf(":");
    if (colon < 0) continue;

    const name = cleanLabel(unquoteXYLabel(line.slice(0, colon)), `Task ${drafts.length + 1}`);
    let fields = line
      .slice(colon + 1)
      .split(",")
      .map((part) => part.trim());
    let milestone = false;
    let done = false;
    let active = false;
    let crit = false;
    while (fields.length && /^(?:done|active|crit|milestone)$/i.test(fields[0])) {
      const tag = fields[0].toLowerCase();
      if (tag === "done") done = true;
      else if (tag === "active") active = true;
      else if (tag === "crit") crit = true;
      else milestone = true;
      fields.shift();
    }
    fields = fields.filter((part) => part !== "").slice(0, 4);
    if (fields.length < 1 || fields.length > 3) return null;

    const isStartToken = (token: string) => parseGanttDate(token) !== null || GANTT_AFTER.test(token);
    let id: string | null = null;
    let startToken: string | null = null;
    let endToken: string | null = null;
    if (fields.length === 3) {
      id = fields[0];
      startToken = fields[1];
      endToken = fields[2];
      if (!isStartToken(startToken)) return null;
    } else if (fields.length === 2) {
      if (isStartToken(fields[0])) {
        startToken = fields[0];
        endToken = fields[1];
      } else {
        id = fields[0];
        endToken = fields[1];
      }
    } else {
      const single = fields[0];
      if (parseGanttDurationDays(single) !== null) {
        endToken = single;
      } else if (isStartToken(single)) {
        startToken = single;
        endToken = single;
      } else {
        return null;
      }
    }

    let startDay: number | null = null;
    let afterId: string | null = null;
    if (startToken !== null) {
      const date = parseGanttDate(startToken);
      if (date !== null) {
        startDay = date;
      } else {
        const after = GANTT_AFTER.exec(startToken);
        if (!after) return null;
        afterId = after[1];
      }
    }

    let endDay: number | null = null;
    let duration: number | null = null;
    if (endToken !== null) {
      const date = parseGanttDate(endToken);
      if (date !== null) {
        endDay = date;
      } else {
        duration = parseGanttDurationDays(endToken);
        if (duration === null) return null;
      }
    }
    if (startDay === null && afterId === null && duration === null && endDay !== null) {
      // A lone end date is the start of a one-day task.
      startDay = endDay;
    }

    let taskId: string;
    if (id !== null) {
      taskId = id;
    } else {
      let counter = drafts.length;
      do {
        taskId = `t${counter}`;
        counter += 1;
      } while (seenIds.has(taskId));
    }
    if (!/^[A-Za-z0-9_.-]+$/.test(taskId) || taskId.length > 64) return null;
    if (seenIds.has(taskId)) return null;
    seenIds.add(taskId);

    if (drafts.length >= DIAGRAM_LIMITS.ganttTasks) return null;
    drafts.push({
      id: taskId,
      name,
      section: currentSection,
      milestone,
      status: crit ? "crit" : active ? "active" : done ? "done" : "normal",
      startDay,
      afterId,
      endDay,
      duration,
    });
  }

  if (!drafts.length) return null;

  let sections: string[] = [];
  if (sectionOrder.length > 0) {
    for (const draft of drafts) if (!draft.section) draft.section = "Other";
    if (drafts.some((draft) => draft.section === "Other") && !sectionOrder.includes("Other")) {
      if (sectionOrder.length >= DIAGRAM_LIMITS.ganttSections) return null;
      sectionOrder.push("Other");
    }
    sections = sectionOrder.filter((name) => drafts.some((draft) => draft.section === name));
  }

  const resolved = new Map<string, { start: number; end: number }>();
  const rawTasks: Array<{ draft: (typeof drafts)[number]; start: number; end: number }> = [];
  let previousEnd: number | null = null;
  for (const draft of drafts) {
    let start: number | null;
    if (draft.afterId !== null) {
      const reference = resolved.get(draft.afterId);
      if (!reference) return null;
      start = reference.end;
    } else if (draft.startDay !== null) {
      start = draft.startDay;
    } else {
      start = previousEnd;
    }
    if (start === null) return null;
    let end = draft.endDay;
    if (end === null && draft.duration !== null) end = start + draft.duration;
    if (end === null) end = draft.milestone ? start : start + 1;
    if (end < start) return null;
    resolved.set(draft.id, { start, end });
    previousEnd = end;
    rawTasks.push({ draft, start, end });
  }

  const minDay = Math.min(...rawTasks.map((task) => task.start));
  const maxDay = Math.max(...rawTasks.map((task) => task.end));
  const span = maxDay - minDay;
  if (!Number.isFinite(span) || span > DIAGRAM_LIMITS.ganttSpanDays) return null;
  const chartSpan = Math.max(span, 1);

  const tasks: DiagramGanttTask[] = rawTasks.map(({ draft, start, end }, index) => {
    const sectionIndex = sections.indexOf(draft.section);
    const color =
      draft.status === "crit"
        ? GANTT_CRIT_COLOR
        : sections.length > 0
          ? DIAGRAM_PALETTE[Math.max(0, sectionIndex) % DIAGRAM_PALETTE.length]
          : DIAGRAM_PALETTE[index % DIAGRAM_PALETTE.length];
    return {
      id: draft.id,
      name: draft.name,
      section: draft.section,
      start: start - minDay,
      end: end - minDay,
      milestone: draft.milestone,
      status: draft.status,
      color,
    };
  });

  const height =
    GANTT_METRICS.top +
    (sections.length > 0 ? sections.length * GANTT_METRICS.sectionHeight : 0) +
    tasks.length * GANTT_METRICS.rowHeight +
    GANTT_METRICS.axisHeight;

  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid Gantt chart",
    width: GANTT_METRICS.width,
    height,
    nodes: [],
    edges: [],
    gantt: { title, startDay: minDay, span: chartSpan, sections, tasks },
  });
}

function parseMermaidTimeline(lines: string[]): DiagramSpec | null {
  let title = "";
  let currentSection = "";
  const sectionOrder: string[] = [];
  const drafts: Array<{ label: string; section: string; events: string[] }> = [];

  for (const raw of lines.slice(1)) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || line.startsWith("%%")) continue;
    if (/^title\b/i.test(line) && !line.includes(":")) {
      const value = unquoteXYLabel(line.replace(/^title\b/i, "").trim());
      if (value) title = cleanLabel(value);
      continue;
    }
    if (/^section\b/i.test(line)) {
      const name = cleanLabel(line.replace(/^section\b/i, "").trim(), `Section ${sectionOrder.length + 1}`);
      currentSection = name;
      if (!sectionOrder.includes(name)) {
        if (sectionOrder.length >= DIAGRAM_LIMITS.timelineSections) return null;
        sectionOrder.push(name);
      }
      continue;
    }
    const colon = line.indexOf(":");
    if (colon < 0) return null;
    const label = cleanLabel(unquoteXYLabel(line.slice(0, colon)), "");
    if (!label) return null;
    const events = line
      .slice(colon + 1)
      .split(":")
      .map((part) => cleanLabel(part, ""))
      .filter(Boolean);
    if (!events.length) return null;
    if (events.length > DIAGRAM_LIMITS.timelineEventsPerPeriod) return null;
    if (drafts.length >= DIAGRAM_LIMITS.timelinePeriods) return null;
    drafts.push({ label, section: currentSection, events });
  }
  if (!drafts.length) return null;

  let sections: string[] = [];
  if (sectionOrder.length > 0) {
    for (const draft of drafts) if (!draft.section) draft.section = "Other";
    if (drafts.some((draft) => draft.section === "Other") && !sectionOrder.includes("Other")) {
      if (sectionOrder.length >= DIAGRAM_LIMITS.timelineSections) return null;
      sectionOrder.push("Other");
    }
    sections = sectionOrder.filter((name) => drafts.some((draft) => draft.section === name));
  }

  const periods: DiagramTimelinePeriod[] = drafts.map((draft, index) => ({
    label: draft.label,
    section: draft.section,
    events: draft.events,
    color: DIAGRAM_PALETTE[index % DIAGRAM_PALETTE.length],
  }));

  const height =
    TIMELINE_METRICS.top +
    sections.length * TIMELINE_METRICS.sectionHeight +
    periods.reduce(
      (sum, period) =>
        sum + Math.max(1, period.events.length) * TIMELINE_METRICS.eventLineHeight + TIMELINE_METRICS.periodGap,
      0,
    ) +
    TIMELINE_METRICS.bottom;

  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid timeline",
    width: TIMELINE_METRICS.width,
    height,
    nodes: [],
    edges: [],
    timeline: { title, sections, periods },
  });
}

function parseMermaidJourney(lines: string[]): DiagramSpec | null {
  let title = "";
  let currentSection = "";
  const sectionOrder: string[] = [];
  const actorOrder: string[] = [];
  const drafts: Array<{ label: string; section: string; score: number; actors: string[] }> = [];

  for (const raw of lines.slice(1)) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || line.startsWith("%%")) continue;
    if (/^section\b/i.test(line)) {
      const name = cleanLabel(line.replace(/^section\b/i, "").trim(), `Section ${sectionOrder.length + 1}`);
      currentSection = name;
      if (!sectionOrder.includes(name)) {
        if (sectionOrder.length >= DIAGRAM_LIMITS.journeySections) return null;
        sectionOrder.push(name);
      }
      continue;
    }
    const stepMatch = /^(.*)\s*:\s*([1-5])\s*:\s*(.+)$/.exec(line);
    if (!stepMatch) {
      if (/^title\b/i.test(line)) {
        const value = unquoteXYLabel(line.replace(/^title\b/i, "").trim());
        if (value) title = cleanLabel(value);
        continue;
      }
      return null;
    }
    const label = cleanLabel(unquoteXYLabel(stepMatch[1]), "");
    if (!label) return null;
    const score = Number(stepMatch[2]);
    const actors = stepMatch[3]
      .split(",")
      .map((part) => cleanLabel(part, ""))
      .filter(Boolean);
    if (!actors.length || actors.length > DIAGRAM_LIMITS.journeyActorsPerStep) return null;
    for (const actor of actors) {
      if (!actorOrder.includes(actor)) {
        if (actorOrder.length >= DIAGRAM_LIMITS.journeyActors) return null;
        actorOrder.push(actor);
      }
    }
    if (drafts.length >= DIAGRAM_LIMITS.journeySteps) return null;
    drafts.push({ label, section: currentSection, score, actors });
  }
  if (!drafts.length) return null;

  let sections: string[] = [];
  if (sectionOrder.length > 0) {
    for (const draft of drafts) if (!draft.section) draft.section = "Other";
    if (drafts.some((draft) => draft.section === "Other") && !sectionOrder.includes("Other")) {
      if (sectionOrder.length >= DIAGRAM_LIMITS.journeySections) return null;
      sectionOrder.push("Other");
    }
    sections = sectionOrder.filter((name) => drafts.some((draft) => draft.section === name));
  }

  const steps: DiagramJourneyStep[] = drafts.map((draft) => ({
    label: draft.label,
    section: draft.section,
    score: draft.score,
    actors: draft.actors,
    color: JOURNEY_SCORE_COLORS[draft.score - 1],
  }));

  const height =
    JOURNEY_METRICS.top +
    sections.length * JOURNEY_METRICS.sectionHeight +
    steps.length * JOURNEY_METRICS.rowHeight +
    JOURNEY_METRICS.bottom;

  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid journey",
    width: JOURNEY_METRICS.width,
    height,
    nodes: [],
    edges: [],
    journey: { title, sections, actors: actorOrder, steps },
  });
}

function parseMermaidQuadrant(lines: string[]): DiagramSpec | null {
  let title = "";
  let xLow = "";
  let xHigh = "";
  let yLow = "";
  let yHigh = "";
  const quadrants: [string, string, string, string] = ["", "", "", ""];
  const drafts: Array<{ label: string; x: number; y: number }> = [];

  const parseAxis = (line: string, prefix: RegExp): { low: string; high: string } | null => {
    const rest = line.replace(prefix, "").trim();
    const arrow = rest.indexOf("-->");
    if (arrow < 0) return null;
    const low = cleanLabel(unquoteXYLabel(rest.slice(0, arrow)), "");
    const high = cleanLabel(unquoteXYLabel(rest.slice(arrow + 3)), "");
    if (!low || !high) return null;
    return { low, high };
  };

  for (const raw of lines.slice(1)) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || line.startsWith("%%")) continue;
    if (/^title\b/i.test(line)) {
      const value = unquoteXYLabel(line.replace(/^title\b/i, "").trim());
      if (!value) return null;
      title = cleanLabel(value);
      continue;
    }
    if (/^x-axis\b/i.test(line)) {
      const axis = parseAxis(line, /^x-axis\b/i);
      if (!axis) return null;
      xLow = axis.low;
      xHigh = axis.high;
      continue;
    }
    if (/^y-axis\b/i.test(line)) {
      const axis = parseAxis(line, /^y-axis\b/i);
      if (!axis) return null;
      yLow = axis.low;
      yHigh = axis.high;
      continue;
    }
    const quadrantMatch = /^quadrant-([1-4])\b(.*)$/i.exec(line);
    if (quadrantMatch) {
      const label = cleanLabel(unquoteXYLabel(quadrantMatch[2]), "");
      if (!label) return null;
      quadrants[Number(quadrantMatch[1]) - 1] = label;
      continue;
    }
    const pointMatch =
      /^(.*)\s*:\s*\[\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*,\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*\]\s*$/.exec(
        line,
      );
    if (!pointMatch) return null;
    const label = cleanLabel(unquoteXYLabel(pointMatch[1]), "");
    if (!label) return null;
    const x = Number(pointMatch[2]);
    const y = Number(pointMatch[3]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) return null;
    if (drafts.length >= DIAGRAM_LIMITS.quadrantPoints) return null;
    drafts.push({ label, x, y });
  }
  if (!drafts.length) return null;

  const points: DiagramQuadrantPoint[] = drafts.map((draft) => {
    const quadrant: 1 | 2 | 3 | 4 =
      draft.y >= 0.5 ? (draft.x >= 0.5 ? 1 : 2) : draft.x >= 0.5 ? 4 : 3;
    return {
      ...draft,
      quadrant,
      color: QUADRANT_COLORS[quadrant - 1],
    };
  });

  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid quadrant chart",
    width: QUADRANT_METRICS.width,
    height: QUADRANT_METRICS.height,
    nodes: [],
    edges: [],
    quadrant: { title, xLow, xHigh, yLow, yHigh, quadrants, points },
  });
}

function parseMermaidGitGraph(lines: string[]): DiagramSpec | null {
  let title = "";
  const branchNames: string[] = ["main"];
  const branchLanes = new Map<string, number>([["main", 0]]);
  const tips = new Map<string, number | null>([["main", null]]);
  const commits: DiagramGitCommit[] = [];
  const explicitIds = new Map<string, number>();
  let current = "main";

  const parseAttrs = (text: string) => {
    const attrs: { id?: string; tag?: string; type?: DiagramGitCommitType; parent?: string } = {};
    let rest = text.trim();
    const attrRe = /^(id|tag|type|msg|parent)\s*:\s*(?:"([^"]*)"|'([^']*)'|([^\s]+))\s*/i;
    while (rest) {
      const match = attrRe.exec(rest);
      if (!match) return null;
      const key = match[1].toLowerCase();
      const value = match[2] ?? match[3] ?? match[4] ?? "";
      if (key === "type") {
        const lower = value.toLowerCase();
        if (lower !== "normal" && lower !== "reverse" && lower !== "highlight") return null;
        attrs.type = lower;
      } else if (key === "id") {
        const id = cleanLabel(value, "");
        if (!id) return null;
        attrs.id = id;
      } else if (key === "tag") {
        const tag = cleanLabel(value, "");
        if (!tag) return null;
        attrs.tag = tag;
      } else if (key === "parent") {
        const parent = cleanLabel(value, "");
        if (!parent) return null;
        attrs.parent = parent;
      }
      rest = rest.slice(match[0].length).trim();
    }
    return attrs;
  };

  for (const raw of lines.slice(1)) {
    const line = raw.trim().replace(/;+\s*$/, "");
    if (!line || line.startsWith("%%")) continue;
    if (/^title\b/i.test(line)) {
      const value = unquoteXYLabel(line.replace(/^title\b/i, "").trim());
      if (!value) return null;
      title = cleanLabel(value);
      continue;
    }
    if (/^showCommitLabel\b/i.test(line)) continue;
    if (/^commit\b/i.test(line)) {
      const attrs = parseAttrs(line.replace(/^commit\b/i, ""));
      if (!attrs) return null;
      if (commits.length >= DIAGRAM_LIMITS.gitgraphCommits) return null;
      const index = commits.length;
      if (attrs.id) {
        if (explicitIds.has(attrs.id)) return null;
        explicitIds.set(attrs.id, index);
      }
      commits.push({
        index,
        id: attrs.id ?? `#${index + 1}`,
        branch: current,
        lane: branchLanes.get(current) ?? 0,
        tag: attrs.tag ?? "",
        type: attrs.type ?? "normal",
        parent: tips.get(current) ?? null,
        mergeParent: null,
      });
      tips.set(current, index);
      continue;
    }
    if (/^branch\b/i.test(line)) {
      const rawName = line
        .replace(/^branch\b/i, "")
        .replace(/\s+order\s*:\s*\d+\s*$/i, "")
        .trim();
      const name = cleanLabel(unquoteXYLabel(rawName), "");
      if (!name || branchLanes.has(name)) return null;
      if (branchNames.length >= DIAGRAM_LIMITS.gitgraphBranches) return null;
      branchNames.push(name);
      branchLanes.set(name, branchNames.length - 1);
      tips.set(name, tips.get(current) ?? null);
      current = name;
      continue;
    }
    if (/^(?:checkout|switch)\b/i.test(line)) {
      const name = cleanLabel(unquoteXYLabel(line.replace(/^(?:checkout|switch)\b/i, "").trim()), "");
      if (!name || !branchLanes.has(name)) return null;
      current = name;
      continue;
    }
    if (/^merge\b/i.test(line)) {
      const mergeMatch = /^(?:"([^"]+)"|'([^']+)'|([^\s]+))(.*)$/.exec(line.replace(/^merge\b/i, "").trim());
      if (!mergeMatch) return null;
      const name = cleanLabel(unquoteXYLabel(mergeMatch[1] ?? mergeMatch[2] ?? mergeMatch[3] ?? ""), "");
      if (!name || !branchLanes.has(name) || name === current) return null;
      const otherTip = tips.get(name) ?? null;
      if (otherTip === null) return null;
      const attrs = parseAttrs(mergeMatch[4] ?? "");
      if (!attrs) return null;
      if (commits.length >= DIAGRAM_LIMITS.gitgraphCommits) return null;
      const index = commits.length;
      if (attrs.id) {
        if (explicitIds.has(attrs.id)) return null;
        explicitIds.set(attrs.id, index);
      }
      commits.push({
        index,
        id: attrs.id ?? `#${index + 1}`,
        branch: current,
        lane: branchLanes.get(current) ?? 0,
        tag: attrs.tag ?? "",
        type: attrs.type ?? "normal",
        parent: tips.get(current) ?? null,
        mergeParent: otherTip,
      });
      tips.set(current, index);
      continue;
    }
    if (/^cherry-pick\b/i.test(line)) {
      const attrs = parseAttrs(line.replace(/^cherry-pick\b/i, ""));
      if (!attrs || !attrs.id) return null;
      const sourceIndex = explicitIds.get(attrs.id);
      if (sourceIndex === undefined) return null;
      if (attrs.parent && !explicitIds.has(attrs.parent)) return null;
      if (commits.length >= DIAGRAM_LIMITS.gitgraphCommits) return null;
      const index = commits.length;
      commits.push({
        index,
        id: attrs.id,
        branch: current,
        lane: branchLanes.get(current) ?? 0,
        tag: attrs.tag ?? "",
        type: attrs.type ?? commits[sourceIndex].type,
        parent: tips.get(current) ?? null,
        mergeParent: null,
      });
      tips.set(current, index);
      continue;
    }
    return null;
  }
  if (!commits.length) return null;

  const branches: DiagramGitBranch[] = branchNames.map((name, lane) => ({
    name,
    lane,
    color: DIAGRAM_PALETTE[lane % DIAGRAM_PALETTE.length],
  }));
  const usable = Math.max(
    commits.length * GITGRAPH_METRICS.minColumnWidth,
    GITGRAPH_METRICS.width - GITGRAPH_METRICS.left - GITGRAPH_METRICS.right,
  );
  const columnWidth = usable / commits.length;
  const width = Math.ceil(GITGRAPH_METRICS.left + usable + GITGRAPH_METRICS.right);
  const height = GITGRAPH_METRICS.top + branches.length * GITGRAPH_METRICS.laneHeight + GITGRAPH_METRICS.bottom;

  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid git graph",
    width,
    height,
    nodes: [],
    edges: [],
    gitGraph: { title, branches, commits, columnWidth },
  });
}

function mindmapNodeLabel(raw: string): string | null {
  const text = raw.trim().replace(/:::[A-Za-z0-9_-]+$/, "").trim();
  if (!text) return null;
  const shapes = [
    /^[^\s()[\]{}]+\(\((.*)\)\)$/,
    /^[^\s()[\]{}]+\)\)(.*)\(\($/,
    /^[^\s()[\]{}]+\{\{(.*)\}\}$/,
    /^[^\s()[\]{}]+\[(.*)\]$/,
    /^[^\s()[\]{}]+\((.*)\)$/,
    /^[^\s()[\]{}]+\)(.*)\($/,
  ];
  let inner = text;
  for (const shape of shapes) {
    const match = shape.exec(text);
    if (match) {
      inner = match[1];
      break;
    }
  }
  const label = cleanLabel(unquoteXYLabel(inner));
  return label || null;
}

function parseMermaidMindmap(rawLines: string[]): DiagramSpec | null {
  const drafts: Array<{ label: string; depth: number; parent: number | null; branch: number }> = [];
  const stack: Array<{ indent: number; index: number }> = [];
  let started = false;
  let maxDepth = 0;
  let depthOneCount = 0;

  for (const rawLine of rawLines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;
    if (!started) {
      if (/^mindmap\b/i.test(trimmed)) {
        started = true;
        continue;
      }
      return null;
    }
    if (trimmed.startsWith("%%") || trimmed.startsWith("::")) continue;
    if (/^(?:classDef|class)\b/.test(trimmed)) continue;
    const indent = rawLine.length - rawLine.trimStart().length;
    while (stack.length && indent <= stack[stack.length - 1].indent) stack.pop();
    const parent = stack.length ? stack[stack.length - 1].index : null;
    if (parent === null && drafts.length > 0) return null;
    if (drafts.length >= DIAGRAM_LIMITS.mindmapNodes) return null;
    const label = mindmapNodeLabel(trimmed);
    if (!label) return null;
    const depth = parent === null ? 0 : drafts[parent].depth + 1;
    if (depth > DIAGRAM_LIMITS.mindmapDepth) return null;
    let branch = 0;
    if (depth === 1) {
      depthOneCount += 1;
      branch = depthOneCount;
    } else if (parent !== null) {
      branch = drafts[parent].branch;
    }
    const index = drafts.length;
    drafts.push({ label, depth, parent, branch });
    stack.push({ indent, index });
    if (depth > maxDepth) maxDepth = depth;
  }
  if (!started || !drafts.length) return null;

  const children: number[][] = drafts.map(() => []);
  drafts.forEach((draft, index) => {
    if (draft.parent !== null) children[draft.parent].push(index);
  });
  const rowOf = drafts.map(() => 0);
  let nextRow = 0;
  const assignRows = (index: number): void => {
    const kids = children[index];
    if (!kids.length) {
      rowOf[index] = nextRow;
      nextRow += 1;
      return;
    }
    for (const child of kids) assignRows(child);
    rowOf[index] = (rowOf[kids[0]] + rowOf[kids[kids.length - 1]]) / 2;
  };
  assignRows(0);

  const { columnWidth, rowHeight, nodeWidth, nodeHeight, padLeft, padRight, padTop, padBottom } = MINDMAP_METRICS;
  const nodes: DiagramMindmapNode[] = drafts.map((draft, index) => ({
    index,
    label: draft.label,
    depth: draft.depth,
    parent: draft.parent,
    x: padLeft + draft.depth * columnWidth,
    y: padTop + rowOf[index] * rowHeight + (rowHeight - nodeHeight) / 2,
    color: DIAGRAM_PALETTE[draft.branch % DIAGRAM_PALETTE.length],
  }));
  const width = padLeft + maxDepth * columnWidth + nodeWidth + padRight;
  const height = padTop + nextRow * rowHeight + padBottom;

  return fitCanvas({
    kind: "mermaid",
    title: "Mermaid mindmap",
    width,
    height,
    nodes: [],
    edges: [],
    mindmap: { nodes, levels: maxDepth + 1 },
  });
}

function parseMermaid(source: string): DiagramSpec | null {
  const lines = source
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (!lines.length) return null;
  if (/^(?:flowchart|graph)\b/i.test(lines[0])) return parseMermaidFlowchart(lines);
  if (/^sequenceDiagram\b/.test(lines[0])) return parseMermaidSequence(lines.slice(1));
  if (/^stateDiagram(?:-v2)?\b/.test(lines[0])) return parseMermaidState(lines.slice(1));
  if (/^classDiagram\b/.test(lines[0])) return parseMermaidClass(lines.slice(1));
  if (/^erDiagram\b/.test(lines[0])) return parseMermaidEr(lines.slice(1));
  if (/^pie\b/i.test(lines[0])) return parseMermaidPie(lines);
  if (/^xychart\b/i.test(lines[0])) return parseMermaidXYChart(lines);
  if (/^gantt\b/i.test(lines[0])) return parseMermaidGantt(lines);
  if (/^timeline\b/i.test(lines[0])) return parseMermaidTimeline(lines);
  if (/^journey\b/i.test(lines[0])) return parseMermaidJourney(lines);
  if (/^quadrantChart\b/i.test(lines[0])) return parseMermaidQuadrant(lines);
  if (/^gitGraph\b/i.test(lines[0])) return parseMermaidGitGraph(lines);
  if (/^mindmap\b/i.test(lines[0])) return parseMermaidMindmap(source.split(/\r?\n/));
  return null;
}

/* ------------------------------------------------------------------ */
/* draw.io / mxGraph XML                                              */
/* ------------------------------------------------------------------ */

function parseStyle(style: string): Map<string, string> {
  const map = new Map<string, string>();
  for (const part of style.split(";")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const eq = trimmed.indexOf("=");
    if (eq < 0) {
      map.set(trimmed, "1");
    } else {
      map.set(trimmed.slice(0, eq).trim(), trimmed.slice(eq + 1).trim());
    }
  }
  return map;
}

function parseDrawio(source: string): DiagramSpec | null {
  if (/<!DOCTYPE|<!ENTITY/i.test(source)) return null;
  if (typeof DOMParser === "undefined") return null;
  let doc: Document;
  try {
    doc = new DOMParser().parseFromString(source, "application/xml");
  } catch {
    return null;
  }
  if (!doc || doc.getElementsByTagName("parsererror").length > 0) return null;

  const cells = Array.from(doc.getElementsByTagName("mxCell")).slice(0, DIAGRAM_LIMITS.elements);
  if (!cells.length) return null;

  const drafts = new Map<string, DraftNode>();
  const geometryById = new Map<string, { x: number; y: number; w: number; h: number }>();
  const rawEdges: Array<{ id: string; from: string; to: string; label: string; dashed: boolean }> = [];

  for (const cell of cells) {
    const id = cell.getAttribute("id");
    if (!id) continue;
    let value = cell.getAttribute("value") ?? "";
    const wrapper = cell.parentElement;
    if (
      wrapper &&
      wrapper !== doc.documentElement &&
      wrapper.tagName.toLowerCase() !== "root" &&
      wrapper.getAttribute("label") &&
      !value
    ) {
      value = wrapper.getAttribute("label") ?? "";
    }
    const style = parseStyle(cell.getAttribute("style") ?? "");
    const isVertex = cell.getAttribute("vertex") === "1";
    const isEdge = cell.getAttribute("edge") === "1";

    if (isVertex) {
      if (drafts.size >= DIAGRAM_LIMITS.nodes) return null;
      const geometry = Array.from(cell.children).find((child) => child.tagName === "mxGeometry");
      const x = finiteNumber(geometry?.getAttribute("x"), 0);
      const y = finiteNumber(geometry?.getAttribute("y"), 0);
      const w = clamp(finiteNumber(geometry?.getAttribute("width"), 120), 16, 900);
      const h = clamp(finiteNumber(geometry?.getAttribute("height"), 56), 16, 900);
      if (Math.abs(x) > DIAGRAM_LIMITS.canvas || Math.abs(y) > DIAGRAM_LIMITS.canvas) return null;
      let shape: DiagramNodeShape = "rect";
      if (style.has("ellipse") || style.get("shape") === "ellipse") shape = "ellipse";
      else if (style.has("rhombus") || style.get("shape") === "rhombus") shape = "diamond";
      else if (style.get("rounded") === "1" || style.get("shape") === "round") shape = "round";
      else if (style.get("text") === "1") shape = "text";
      const fill = sanitizeDiagramColor(style.get("fillColor"));
      const stroke = sanitizeDiagramColor(style.get("strokeColor"));
      drafts.set(id, {
        id,
        label: cleanLabel(value),
        shape,
        ...(fill ? { fill } : {}),
        ...(stroke ? { stroke } : {}),
      });
      // Geometry is attached to drafts through a side map.
      geometryById.set(id, { x, y, w, h });
      continue;
    }

    if (isEdge) {
      const from = cell.getAttribute("source");
      const to = cell.getAttribute("target");
      if (!from || !to) continue;
      if (rawEdges.length >= DIAGRAM_LIMITS.edges) return null;
      rawEdges.push({
        id,
        from,
        to,
        label: cleanLabel(value),
        dashed: style.get("dashed") === "1" || Boolean(style.get("dashPattern")),
      });
    }
  }

  const draftsList = [...drafts.values()];
  if (!draftsList.length) return null;

  let minX = Infinity;
  let minY = Infinity;
  for (const draft of draftsList) {
    const g = geometryById.get(draft.id)!;
    minX = Math.min(minX, g.x);
    minY = Math.min(minY, g.y);
  }
  const shiftX = 24 - minX;
  const shiftY = 24 - minY;
  let maxX = 0;
  let maxY = 0;

  const nodes: DiagramNode[] = draftsList.map((draft) => {
    const g = geometryById.get(draft.id)!;
    const x = clamp(g.x + shiftX, 0, DIAGRAM_LIMITS.canvas - g.w);
    const y = clamp(g.y + shiftY, 0, DIAGRAM_LIMITS.canvas - g.h);
    maxX = Math.max(maxX, x + g.w);
    maxY = Math.max(maxY, y + g.h);
    return {
      id: draft.id,
      label: draft.label,
      x,
      y,
      w: g.w,
      h: g.h,
      shape: draft.shape,
      ...(draft.fill ? { fill: draft.fill } : {}),
      ...(draft.stroke ? { stroke: draft.stroke } : {}),
    };
  });
  const byId = new Map(nodes.map((node) => [node.id, node]));

  const edges: DiagramEdge[] = [];
  rawEdges.forEach((edge, i) => {
    const from = byId.get(edge.from);
    const to = byId.get(edge.to);
    if (!from || !to) return;
    edges.push({
      id: `edge-${edge.id || i}`,
      label: edge.label,
      dashed: edge.dashed,
      x1: from.x + from.w / 2,
      y1: from.y + from.h / 2,
      x2: to.x + to.w / 2,
      y2: to.y + to.h / 2,
    });
  });

  return fitCanvas({
    kind: "drawio",
    title: "draw.io diagram",
    width: maxX + 24,
    height: maxY + 24,
    nodes,
    edges,
  });
}

/* ------------------------------------------------------------------ */
/* Excalidraw JSON                                                    */
/* ------------------------------------------------------------------ */

interface ExcalidrawElement {
  id?: unknown;
  type?: unknown;
  x?: unknown;
  y?: unknown;
  width?: unknown;
  height?: unknown;
  text?: unknown;
  strokeColor?: unknown;
  backgroundColor?: unknown;
  strokeStyle?: unknown;
  isDeleted?: unknown;
  containerId?: unknown;
  points?: unknown;
  startBinding?: unknown;
  endBinding?: unknown;
  roundness?: unknown;
}

function parseExcalidraw(source: string): DiagramSpec | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(source);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;
  const record = parsed as { elements?: unknown };
  if (!Array.isArray(record.elements)) return null;
  if (record.elements.length > DIAGRAM_LIMITS.elements) return null;

  const elements = record.elements as ExcalidrawElement[];
  const live = elements.filter((element) => element && typeof element === "object" && element.isDeleted !== true);

  const shapeTypes = new Set(["rectangle", "ellipse", "diamond"]);
  const drafts = new Map<string, DraftNode>();
  const geometryById = new Map<string, { x: number; y: number; w: number; h: number }>();
  const labelsByContainer = new Map<string, string>();
  const rawEdges: Array<{ id: string; from?: string; to?: string; x1: number; y1: number; x2: number; y2: number; label: string; dashed: boolean }> = [];

  for (const element of live) {
    const id = typeof element.id === "string" ? element.id : "";
    if (!id) continue;
    const type = typeof element.type === "string" ? element.type : "";
    const x = finiteNumber(element.x, NaN);
    const y = finiteNumber(element.y, NaN);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (Math.abs(x) > DIAGRAM_LIMITS.canvas || Math.abs(y) > DIAGRAM_LIMITS.canvas) return null;

    if (shapeTypes.has(type)) {
      if (drafts.size >= DIAGRAM_LIMITS.nodes) return null;
      const w = clamp(finiteNumber(element.width, 120), 8, 900);
      const h = clamp(finiteNumber(element.height, 56), 8, 900);
      const shape: DiagramNodeShape =
        type === "ellipse" ? "ellipse" : type === "diamond" ? "diamond" : element.roundness ? "round" : "rect";
      const fill = sanitizeDiagramColor(element.backgroundColor);
      const stroke = sanitizeDiagramColor(element.strokeColor);
      drafts.set(id, {
        id,
        label: "",
        shape,
        ...(fill ? { fill } : {}),
        ...(stroke ? { stroke } : {}),
      });
      geometryById.set(id, { x, y, w, h });
      continue;
    }

    if (type === "text") {
      const text = cleanLabel(element.text);
      if (!text) continue;
      const container = typeof element.containerId === "string" ? element.containerId : "";
      if (container) {
        labelsByContainer.set(container, text);
        continue;
      }
      if (drafts.size >= DIAGRAM_LIMITS.nodes) return null;
      const w = clamp(finiteNumber(element.width, 120), 24, 900);
      const h = clamp(finiteNumber(element.height, 28), 16, 300);
      drafts.set(id, { id, label: text, shape: "text" });
      geometryById.set(id, { x, y, w, h });
      continue;
    }

    if (type === "arrow" || type === "line") {
      const points = Array.isArray(element.points)
        ? (element.points as Array<[unknown, unknown]>).filter(
            (point) => Array.isArray(point) && point.length >= 2,
          )
        : [];
      const first = points[0] ?? [0, 0];
      const last = points[points.length - 1] ?? [0, 0];
      const startBinding =
        element.startBinding && typeof element.startBinding === "object"
          ? (element.startBinding as { elementId?: unknown }).elementId
          : undefined;
      const endBinding =
        element.endBinding && typeof element.endBinding === "object"
          ? (element.endBinding as { elementId?: unknown }).elementId
          : undefined;
      if (rawEdges.length >= DIAGRAM_LIMITS.edges) return null;
      rawEdges.push({
        id,
        from: typeof startBinding === "string" ? startBinding : undefined,
        to: typeof endBinding === "string" ? endBinding : undefined,
        x1: x + finiteNumber(first[0], 0),
        y1: y + finiteNumber(first[1], 0),
        x2: x + finiteNumber(last[0], 0),
        y2: y + finiteNumber(last[1], 0),
        label: labelsByContainer.get(id) ?? "",
        dashed: element.strokeStyle === "dashed" || element.strokeStyle === "dotted",
      });
    }
  }

  if (!drafts.size) return null;

  const draftsList = [...drafts.values()];
  let minX = Infinity;
  let minY = Infinity;
  for (const draft of draftsList) {
    const g = geometryById.get(draft.id)!;
    minX = Math.min(minX, g.x);
    minY = Math.min(minY, g.y);
  }
  const shiftX = 24 - Math.min(0, minX);
  const shiftY = 24 - Math.min(0, minY);
  let maxX = 0;
  let maxY = 0;
  const nodes: DiagramNode[] = draftsList.map((draft) => {
    const g = geometryById.get(draft.id)!;
    const x = clamp(g.x + shiftX, 0, DIAGRAM_LIMITS.canvas - g.w);
    const y = clamp(g.y + shiftY, 0, DIAGRAM_LIMITS.canvas - g.h);
    maxX = Math.max(maxX, x + g.w);
    maxY = Math.max(maxY, y + g.h);
    return {
      id: draft.id,
      label: draft.label || labelsByContainer.get(draft.id) || "",
      x,
      y,
      w: g.w,
      h: g.h,
      shape: draft.shape,
      ...(draft.fill ? { fill: draft.fill } : {}),
      ...(draft.stroke ? { stroke: draft.stroke } : {}),
    };
  });
  const byId = new Map(nodes.map((node) => [node.id, node]));

  const edges: DiagramEdge[] = [];
  rawEdges.forEach((edge, i) => {
    const from = edge.from ? byId.get(edge.from) : undefined;
    const to = edge.to ? byId.get(edge.to) : undefined;
    const x1 = from ? from.x + from.w / 2 : clamp(edge.x1 + shiftX, 0, DIAGRAM_LIMITS.canvas);
    const y1 = from ? from.y + from.h / 2 : clamp(edge.y1 + shiftY, 0, DIAGRAM_LIMITS.canvas);
    const x2 = to ? to.x + to.w / 2 : clamp(edge.x2 + shiftX, 0, DIAGRAM_LIMITS.canvas);
    const y2 = to ? to.y + to.h / 2 : clamp(edge.y2 + shiftY, 0, DIAGRAM_LIMITS.canvas);
    maxX = Math.max(maxX, x1, x2);
    maxY = Math.max(maxY, y1, y2);
    edges.push({
      id: `edge-${edge.id || i}`,
      label: edge.label,
      dashed: edge.dashed,
      x1,
      y1,
      x2,
      y2,
    });
  });

  return fitCanvas({
    kind: "excalidraw",
    title: "Excalidraw diagram",
    width: maxX + 24,
    height: maxY + 24,
    nodes,
    edges,
  });
}

export function parseDiagram(kind: DiagramKind, source: string): DiagramSpec | null {
  if (typeof source !== "string") return null;
  if (!source.trim()) return null;
  if (source.length > DIAGRAM_LIMITS.sourceChars) return null;
  if (kind === "mermaid") return parseMermaid(source);
  if (kind === "drawio") return parseDrawio(source);
  if (kind === "excalidraw") return parseExcalidraw(source);
  return null;
}
