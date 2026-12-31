export type DiagramKind = "mermaid" | "drawio" | "excalidraw";

const DIAGRAM_LANGUAGES: Record<string, DiagramKind> = { mermaid: "mermaid", drawio: "drawio", "draw.io": "drawio", mxgraph: "drawio", excalidraw: "excalidraw" };

export type RichInline =
  | { type: "text"; text: string }
  | { type: "strong"; text: string }
  | { type: "em"; text: string }
  | { type: "code"; text: string }
  | { type: "mark"; text: string }
  | { type: "link"; text: string; href: string }
  | { type: "math"; tex: string; display: boolean };

export interface RichChartSeries {
  name: string;
  values: number[];
}

export interface RichChartSpec {
  id: string;
  kind: "bar" | "line";
  title: string;
  description: string;
  labels: string[];
  series: RichChartSeries[];
  unit: string;
  stacked: boolean;
}

export interface RichListItem {
  depth: number;
  marker: string;
  text: string;
  ordered: boolean;
  checked: boolean | null;
}

export type RichUiTone = "neutral" | "info" | "success" | "warning" | "danger" | "accent";

export interface RichUiCard {
  label: string;
  value: string;
  detail: string;
  tone: RichUiTone;
}

export interface RichUiChecklistItem {
  label: string;
  checked: boolean;
}

export interface RichUiTab {
  label: string;
  text: string;
}

export interface RichUiSpec {
  id: string;
  kind: "cards" | "checklist" | "counter" | "slider" | "tabs";
  title: string;
  description: string;
  cards: RichUiCard[];
  columns: number;
  items: RichUiChecklistItem[];
  tabs: RichUiTab[];
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
}

export type TableAlign = "left" | "center" | "right";

export type RichBlock =
  | { type: "heading"; level: 1 | 2 | 3 | 4; text: string }
  | { type: "paragraph"; text: string }
  | { type: "list"; items: RichListItem[] }
  | { type: "code"; lang: string; text: string }
  | { type: "math"; tex: string }
  | { type: "chart"; spec: RichChartSpec }
  | { type: "ui"; spec: RichUiSpec }
  | { type: "diagram"; kind: DiagramKind; source: string }
  | { type: "table"; header: string[]; rows: string[][]; align: TableAlign[]; truncated: boolean }
  | { type: "quote"; text: string }
  | { type: "rule" };

export interface CodeToken {
  type: "plain" | "kw" | "str" | "num" | "com" | "fn" | "punct" | "bool";
  text: string;
}

export const CHART_LIMITS = {
  series: 8,
  points: 64,
  labelChars: 60,
  titleChars: 120,
  descriptionChars: 240,
  nameChars: 40,
  unitChars: 12,
  valueAbs: 1_000_000_000_000,
} as const;

export const RICH_LIMITS = {
  blocks: 400,
  listItems: 500,
  tableRows: 120,
  tableCols: 16,
  uiCards: 8,
  uiChecklistItems: 40,
  uiTabs: 6,
  uiLabelChars: 240,
  uiTextChars: 6000,
  uiNumberAbs: 1_000_000_000,
  mathChars: 2000,
  mathNodes: 200,
} as const;

export const CHART_PALETTE = [
  "#4f8fe8",
  "#3fa76b",
  "#c58a2a",
  "#b05fc4",
  "#d45f57",
  "#2b9cb0",
  "#8a8a2e",
  "#6f6fd0",
] as const;

const MAX_HREF_CHARS = 2048;
const MAX_LIST_DEPTH = 4;
const MAX_UI_RANGE_STEPS = 10_000;
const UI_TONES = new Set<RichUiTone>(["neutral", "info", "success", "warning", "danger", "accent"]);

function isControlCode(code: number): boolean {
  return code <= 0x1f || code === 0x7f;
}

function isBidiControlCode(code: number): boolean {
  return (code >= 0x202a && code <= 0x202e) || (code >= 0x2066 && code <= 0x2069);
}

function hasControlChars(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    if (isControlCode(value.charCodeAt(index))) return true;
  }
  return false;
}

function cleanText(value: string): string {
  let clean = "";
  for (const character of value) {
    const code = character.codePointAt(0) ?? 0;
    if (isControlCode(code)) clean += " ";
    else if (!isBidiControlCode(code)) clean += character;
  }
  return clean;
}

function cleanRichBody(value: string): string {
  let clean = "";
  for (const character of value.replace(/\r\n?/g, "\n")) {
    const code = character.codePointAt(0) ?? 0;
    if (code === 0x0a) clean += "\n";
    else if (code === 0x09) clean += "  ";
    else if (isControlCode(code)) clean += " ";
    else if (!isBidiControlCode(code)) clean += character;
  }
  return clean;
}

export function safeHref(raw: string): string | null {
  const value = raw.trim();
  if (!value || value.length > MAX_HREF_CHARS) return null;
  if (hasControlChars(value)) return null;
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    return null;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
  if (parsed.username || parsed.password || !parsed.hostname) return null;
  return parsed.href;
}

function cleanLabel(value: unknown, max: number): string | null {
  if (typeof value !== "string") return null;
  const text = cleanText(value).trim();
  if (!text) return null;
  return text.slice(0, max);
}

function optionalLabel(value: unknown, max: number): string {
  if (typeof value !== "string") return "";
  return cleanText(value).trim().slice(0, max);
}

function cleanId(value: unknown): string {
  if (typeof value !== "string") return "";
  return /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/.test(value) ? value : "";
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function finiteNumber(value: unknown, maxAbs: number): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || Math.abs(value) > maxAbs) return null;
  return value;
}

export function formatRichNumber(value: number): string {
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);
}

export function formatRichValue(value: number, unit: string): string {
  const number = formatRichNumber(value);
  if (!unit) return number;
  return unit === "%" ? `${number}%` : `${number} ${unit}`;
}

export function parseChartSpec(raw: string): RichChartSpec | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!isPlainObject(parsed)) return null;
  const kindRaw = parsed.type ?? parsed.kind;
  if (kindRaw !== "bar" && kindRaw !== "line") return null;
  if (!Array.isArray(parsed.labels) || parsed.labels.length < 1 || parsed.labels.length > CHART_LIMITS.points) return null;
  const labels: string[] = [];
  for (const item of parsed.labels) {
    const label = cleanLabel(item, CHART_LIMITS.labelChars);
    if (label === null) return null;
    labels.push(label);
  }
  if (!Array.isArray(parsed.series) || parsed.series.length < 1 || parsed.series.length > CHART_LIMITS.series) return null;
  const series: RichChartSeries[] = [];
  for (const item of parsed.series) {
    if (!isPlainObject(item)) return null;
    const name = cleanLabel(item.name, CHART_LIMITS.nameChars);
    if (name === null) return null;
    if (!Array.isArray(item.values) || item.values.length < 1 || item.values.length > labels.length) return null;
    const values: number[] = [];
    for (const value of item.values) {
      const number = finiteNumber(value, CHART_LIMITS.valueAbs);
      if (number === null) return null;
      values.push(number);
    }
    series.push({ name, values });
  }
  if (parsed.stacked !== undefined && typeof parsed.stacked !== "boolean") return null;
  if (kindRaw === "line" && parsed.stacked === true) return null;
  return {
    id: cleanId(parsed.id),
    kind: kindRaw,
    title: optionalLabel(parsed.title, CHART_LIMITS.titleChars),
    description: optionalLabel(parsed.description, CHART_LIMITS.descriptionChars),
    labels,
    series,
    unit: optionalLabel(parsed.unit, CHART_LIMITS.unitChars),
    stacked: parsed.stacked === true,
  };
}

function requiredNumber(obj: Record<string, unknown>, key: string, fallback?: number): number | null {
  const raw = obj[key];
  if (raw === undefined && fallback !== undefined) return fallback;
  return finiteNumber(raw, RICH_LIMITS.uiNumberAbs);
}

function parsePositiveInt(value: unknown, min: number, max: number): number | null {
  if (typeof value !== "number" || !Number.isInteger(value) || value < min || value > max) return null;
  return value;
}

export function parseUiSpec(raw: string): RichUiSpec | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!isPlainObject(parsed)) return null;
  const kind = parsed.kind;
  if (kind !== "cards" && kind !== "checklist" && kind !== "counter" && kind !== "slider" && kind !== "tabs") return null;
  const spec: RichUiSpec = {
    id: cleanId(parsed.id),
    kind,
    title: optionalLabel(parsed.title, CHART_LIMITS.titleChars),
    description: optionalLabel(parsed.description, CHART_LIMITS.descriptionChars),
    cards: [],
    columns: 3,
    items: [],
    tabs: [],
    label: optionalLabel(parsed.label, 120),
    value: 0,
    min: 0,
    max: 100,
    step: 1,
    unit: optionalLabel(parsed.unit, 16),
  };
  if (kind === "cards") {
    if (!Array.isArray(parsed.cards) || parsed.cards.length < 1 || parsed.cards.length > RICH_LIMITS.uiCards) return null;
    for (const entry of parsed.cards) {
      if (!isPlainObject(entry)) return null;
      const label = cleanLabel(entry.label, 80);
      const rawValue = entry.value;
      const valueText = typeof rawValue === "number" && Number.isFinite(rawValue) && Math.abs(rawValue) <= RICH_LIMITS.uiNumberAbs
        ? formatRichNumber(rawValue)
        : cleanLabel(rawValue, 80);
      if (label === null || valueText === null) return null;
      const tone = entry.tone === undefined ? "neutral" : entry.tone;
      if (typeof tone !== "string" || !UI_TONES.has(tone as RichUiTone)) return null;
      spec.cards.push({
        label,
        value: valueText,
        detail: optionalLabel(entry.detail, 240),
        tone: tone as RichUiTone,
      });
    }
    if (parsed.columns !== undefined) {
      const columns = parsePositiveInt(parsed.columns, 1, 4);
      if (columns === null) return null;
      spec.columns = columns;
    } else {
      spec.columns = Math.min(Math.max(spec.cards.length, 1), 3);
    }
    return spec;
  }
  if (kind === "checklist") {
    if (!Array.isArray(parsed.items) || parsed.items.length < 1 || parsed.items.length > RICH_LIMITS.uiChecklistItems) return null;
    for (const entry of parsed.items) {
      if (!isPlainObject(entry)) return null;
      const label = cleanLabel(entry.label, RICH_LIMITS.uiLabelChars);
      if (label === null) return null;
      if (entry.checked !== undefined && typeof entry.checked !== "boolean") return null;
      spec.items.push({ label, checked: entry.checked === true });
    }
    return spec;
  }
  if (kind === "counter" || kind === "slider") {
    const min = requiredNumber(parsed, "min", 0);
    const max = requiredNumber(parsed, "max", 100);
    const step = requiredNumber(parsed, "step", 1);
    const value = requiredNumber(parsed, "value", min ?? undefined);
    if (min === null || max === null || step === null || value === null) return null;
    if (min >= max || step <= 0 || (max - min) / step > MAX_UI_RANGE_STEPS) return null;
    if (value < min || value > max) return null;
    spec.min = min;
    spec.max = max;
    spec.step = step;
    spec.value = value;
    if (!spec.label) spec.label = spec.title;
    if (!spec.label) return null;
    return spec;
  }
  if (!Array.isArray(parsed.tabs) || parsed.tabs.length < 1 || parsed.tabs.length > RICH_LIMITS.uiTabs) return null;
  for (const entry of parsed.tabs) {
    if (!isPlainObject(entry)) return null;
    const label = cleanLabel(entry.label, 60);
    if (label === null) return null;
    if (entry.text !== undefined && typeof entry.text !== "string") return null;
    const text = typeof entry.text === "string" ? cleanRichBody(entry.text).slice(0, RICH_LIMITS.uiTextChars) : "";
    spec.tabs.push({ label, text });
  }
  return spec;
}

const INLINE_PATTERN = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(__[^_\n]+__)|(==[^=\n]+==)|(\*[^*\s][^*\n]*\*)|(_[^_\s][^_\n]*_)|(\[[^\]\n]+\]\([^()\s]+\))/g;

interface MathSpan {
  index: number;
  end: number;
  tex: string;
  display: boolean;
}

function isWordCode(code: number): boolean {
  return (code >= 0x30 && code <= 0x39) || (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

function findClosingDelimiter(text: string, from: number, delimiter: string): number {
  let cursor = from;
  while (cursor < text.length) {
    const found = text.indexOf(delimiter, cursor);
    if (found < 0) return -1;
    let slashes = 0;
    let back = found - 1;
    while (back >= 0 && text[back] === "\\") {
      slashes += 1;
      back -= 1;
    }
    if (slashes % 2 === 1) {
      cursor = found + delimiter.length;
      continue;
    }
    return found;
  }
  return -1;
}

function findNextMath(text: string, from: number): MathSpan | null {
  let cursor = from;
  while (cursor < text.length) {
    const character = text[cursor];
    if (character === "`") {
      const close = text.indexOf("`", cursor + 1);
      if (close > cursor + 1 && !text.slice(cursor + 1, close).includes("\n")) {
        cursor = close + 1;
        continue;
      }
      cursor += 1;
      continue;
    }
    if (character === "\\") {
      const next = text[cursor + 1];
      if (next === "\\" || next === "$" || next === ")" || next === "]") {
        cursor += 2;
        continue;
      }
      if (next === "(" || next === "[") {
        const closer = next === "(" ? "\\)" : "\\]";
        const close = findClosingDelimiter(text, cursor + 2, closer);
        if (close >= 0) {
          const tex = text.slice(cursor + 2, close);
          if (tex.trim() && tex.length <= RICH_LIMITS.mathChars) {
            return { index: cursor, end: close + 2, tex, display: next === "[" };
          }
          cursor = close + 2;
          continue;
        }
      }
      cursor += next === "(" || next === "[" ? 2 : 1;
      continue;
    }
    if (character === "$") {
      const next = text[cursor + 1];
      if (next === "$") {
        const close = findClosingDelimiter(text, cursor + 2, "$$");
        if (close >= 0) {
          const tex = text.slice(cursor + 2, close).trim();
          if (tex && tex.length <= RICH_LIMITS.mathChars) {
            return { index: cursor, end: close + 2, tex, display: true };
          }
          cursor = close + 2;
          continue;
        }
        cursor += 2;
        continue;
      }
      const previous = cursor > 0 ? text.charCodeAt(cursor - 1) : 0;
      if (next !== undefined && !/\s/.test(next) && (cursor === 0 || !isWordCode(previous))) {
        let probe = cursor + 1;
        while (probe < text.length) {
          const candidate = text[probe];
          if (candidate === "\n") break;
          if (candidate === "\\") {
            probe += 2;
            continue;
          }
          if (candidate === "$") {
            const before = text[probe - 1];
            const after = text[probe + 1];
            const afterDigit = after !== undefined && after >= "0" && after <= "9";
            if (!/\s/.test(before) && !afterDigit) {
              const tex = text.slice(cursor + 1, probe);
              if (tex.length <= RICH_LIMITS.mathChars) return { index: cursor, end: probe + 1, tex, display: false };
              break;
            }
          }
          probe += 1;
        }
      }
      cursor += 1;
      continue;
    }
    cursor += 1;
  }
  return null;
}

export function parseInline(text: string): RichInline[] {
  if (!text) return [];
  const tokens: RichInline[] = [];
  let cursor = 0;
  let mathCount = 0;
  const pushText = (value: string) => {
    if (!value) return;
    const unescaped = value.replace(/\\\$/g, "$");
    const last = tokens[tokens.length - 1];
    if (last && last.type === "text") last.text += unescaped;
    else tokens.push({ type: "text", text: unescaped });
  };
  while (cursor < text.length) {
    INLINE_PATTERN.lastIndex = cursor;
    const match = INLINE_PATTERN.exec(text);
    const math = mathCount < RICH_LIMITS.mathNodes ? findNextMath(text, cursor) : null;
    if (math && (match === null || math.index < match.index)) {
      if (math.index > cursor) pushText(text.slice(cursor, math.index));
      tokens.push({ type: "math", tex: math.tex, display: math.display });
      mathCount += 1;
      cursor = math.end;
      continue;
    }
    if (!match) break;
    if (match.index > cursor) pushText(text.slice(cursor, match.index));
    const raw = match[0];
    if (raw.startsWith("`")) {
      tokens.push({ type: "code", text: raw.slice(1, -1) });
    } else if (raw.startsWith("**") || raw.startsWith("__")) {
      tokens.push({ type: "strong", text: raw.slice(2, -2) });
    } else if (raw.startsWith("==")) {
      tokens.push({ type: "mark", text: raw.slice(2, -2) });
    } else if (raw.startsWith("*") || raw.startsWith("_")) {
      tokens.push({ type: "em", text: raw.slice(1, -1) });
    } else if (raw.startsWith("[")) {
      const link = /^\[([^\]]+)\]\(([^()\s]+)\)$/.exec(raw);
      const label = link ? link[1] : raw;
      const href = link ? safeHref(link[2]) : null;
      if (href) tokens.push({ type: "link", text: label, href });
      else pushText(label);
    } else {
      pushText(raw);
    }
    cursor = match.index + raw.length;
  }
  if (cursor < text.length) pushText(text.slice(cursor));
  return tokens;
}

const FENCE_RE = /^\s{0,3}(`{3,}|~{3,})\s*([A-Za-z0-9_+.-]*)\s*$/;
const HEADING_RE = /^\s{0,3}(#{1,4})\s+(.*)$/;
const RULE_RE = /^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/;
const LIST_RE = /^(\s*)([-*+]|\d{1,4}[.)])\s+(.*)$/;
const TASK_RE = /^\[([ xX])\]\s+(.*)$/;
const TABLE_SEP_RE = /^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$/;

function splitTableRow(line: string): string[] {
  let text = line.trim();
  if (text.startsWith("|")) text = text.slice(1);
  if (text.endsWith("|") && !text.endsWith("\\|")) text = text.slice(0, -1);
  const cells: string[] = [];
  let current = "";
  let inCode = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (character === "\\" && text[index + 1] === "|") {
      current += "|";
      index += 1;
      continue;
    }
    if (character === "`") {
      inCode = !inCode;
      current += character;
      continue;
    }
    if (character === "|" && !inCode) {
      cells.push(current.trim());
      current = "";
      continue;
    }
    current += character;
  }
  cells.push(current.trim());
  return cells;
}

function tableAlignments(line: string, columns: number): TableAlign[] {
  const cells = splitTableRow(line);
  const align: TableAlign[] = [];
  for (let index = 0; index < columns; index += 1) {
    const cell = (cells[index] ?? "").trim();
    if (cell.startsWith(":") && cell.endsWith(":")) align.push("center");
    else if (cell.endsWith(":")) align.push("right");
    else align.push("left");
  }
  return align;
}

function isTableStart(lines: string[], index: number): boolean {
  const line = lines[index];
  const next = lines[index + 1];
  if (line === undefined || next === undefined) return false;
  if (!line.includes("|") || !next.includes("|")) return false;
  return TABLE_SEP_RE.test(next);
}

const MATH_BLOCK_START_RE = /^\s{0,3}(?:\$\$|\\\[|\\begin\{(?:equation|align|alignat|gather|multline|eqnarray|displaymath)\*?\})/;
const MATH_ENV_RE = /^\s{0,3}\\begin\{(equation\*?|align\*?|alignat\*?|gather\*?|multline\*?|eqnarray\*?|displaymath)\}/;

interface MathBlockScan {
  tex: string;
  next: number;
}

function scanDollarMathBlock(lines: string[], index: number): MathBlockScan | null {
  const opener = /^\s{0,3}\$\$(.*)$/.exec(lines[index] ?? "");
  if (!opener) return null;
  const rest = opener[1];
  const sameLine = findClosingDelimiter(rest, 0, "$$");
  if (sameLine >= 0) {
    const tail = rest.slice(sameLine + 2).trim();
    if (tail) lines.splice(index + 1, 0, tail);
    return { tex: rest.slice(0, sameLine).trim(), next: index + 1 };
  }
  const body: string[] = [rest];
  let cursor = index + 1;
  while (cursor < lines.length) {
    const candidate = lines[cursor];
    const close = findClosingDelimiter(candidate, 0, "$$");
    if (close >= 0) {
      const tail = candidate.slice(close + 2).trim();
      if (tail) lines.splice(cursor + 1, 0, tail);
      return { tex: [...body, candidate.slice(0, close)].join("\n").trim(), next: cursor + 1 };
    }
    body.push(candidate);
    cursor += 1;
  }
  const tex = body.join("\n").trim();
  return tex ? { tex, next: cursor } : null;
}

function scanBracketMathBlock(lines: string[], index: number): MathBlockScan | null {
  const opener = /^\s{0,3}\\\[(.*)$/.exec(lines[index] ?? "");
  if (!opener) return null;
  const rest = opener[1];
  const sameLine = findClosingDelimiter(rest, 0, "\\]");
  if (sameLine >= 0) {
    const tail = rest.slice(sameLine + 2).trim();
    if (tail) lines.splice(index + 1, 0, tail);
    return { tex: rest.slice(0, sameLine).trim(), next: index + 1 };
  }
  const body: string[] = [rest];
  let cursor = index + 1;
  while (cursor < lines.length) {
    const candidate = lines[cursor];
    const close = findClosingDelimiter(candidate, 0, "\\]");
    if (close >= 0) {
      const tail = candidate.slice(close + 2).trim();
      if (tail) lines.splice(cursor + 1, 0, tail);
      return { tex: [...body, candidate.slice(0, close)].join("\n").trim(), next: cursor + 1 };
    }
    body.push(candidate);
    cursor += 1;
  }
  const tex = body.join("\n").trim();
  return tex ? { tex, next: cursor } : null;
}

function scanEnvironmentMathBlock(lines: string[], index: number): MathBlockScan | null {
  const opener = MATH_ENV_RE.exec(lines[index] ?? "");
  if (!opener) return null;
  const closer = `\\end{${opener[1]}}`;
  let cursor = index;
  while (cursor < lines.length) {
    const close = lines[cursor].indexOf(closer);
    if (close >= 0) {
      const tail = lines[cursor].slice(close + closer.length).trim();
      if (tail) lines.splice(cursor + 1, 0, tail);
      const body = lines.slice(index, cursor + 1);
      const last = body[body.length - 1];
      body[body.length - 1] = last.slice(0, close + closer.length);
      const tex = body.join("\n").trim();
      return tex ? { tex, next: cursor + 1 } : null;
    }
    cursor += 1;
  }
  return null;
}

function scanMathBlock(lines: string[], index: number): MathBlockScan | null {
  return scanDollarMathBlock(lines, index) ?? scanBracketMathBlock(lines, index) ?? scanEnvironmentMathBlock(lines, index);
}

function isBlockStart(lines: string[], index: number): boolean {
  const line = lines[index];
  if (line === undefined) return false;
  return (
    FENCE_RE.test(line) ||
    MATH_BLOCK_START_RE.test(line) ||
    HEADING_RE.test(line) ||
    RULE_RE.test(line) ||
    LIST_RE.test(line) ||
    /^\s{0,3}>/.test(line) ||
    isTableStart(lines, index)
  );
}

export function parseRichText(text: string): RichBlock[] {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const blocks: RichBlock[] = [];
  let index = 0;
  while (index < lines.length) {
    if (blocks.length >= RICH_LIMITS.blocks) {
      const remaining = lines.slice(index).join("\n");
      if (remaining.trim()) blocks.push({ type: "paragraph", text: remaining });
      break;
    }
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }
    const fence = FENCE_RE.exec(line);
    if (fence) {
      const marker = fence[1].slice(0, 3);
      const lang = (fence[2] || "text").toLowerCase();
      const body: string[] = [];
      index += 1;
      while (index < lines.length) {
        const candidate = lines[index];
        const trimmed = candidate.trim();
        if (trimmed.startsWith(marker) && trimmed.replace(/[`~]/g, "").trim() === "") {
          index += 1;
          break;
        }
        body.push(candidate);
        index += 1;
      }
      const raw = body.join("\n");
      if (lang === "chart" || lang === "chart-json") {
        const spec = parseChartSpec(raw);
        if (spec) {
          blocks.push({ type: "chart", spec });
          continue;
        }
      }
      if (lang === "ui" || lang === "ui-json") {
        const spec = parseUiSpec(raw);
        if (spec) {
          blocks.push({ type: "ui", spec });
          continue;
        }
      }
      if (lang === "math" || lang === "latex" || lang === "katex") {
        if (raw.trim()) {
          blocks.push({ type: "math", tex: raw.trim() });
          continue;
        }
      }
      const diagramKind = DIAGRAM_LANGUAGES[lang.toLowerCase()];
      if (diagramKind && raw.trim()) {
        blocks.push({ type: "diagram", kind: diagramKind, source: raw });
        continue;
      }
      blocks.push({ type: "code", lang: lang === "text" ? "" : lang, text: raw });
      continue;
    }
    const mathBlock = scanMathBlock(lines, index);
    if (mathBlock) {
      if (mathBlock.tex) blocks.push({ type: "math", tex: mathBlock.tex });
      index = mathBlock.next;
      continue;
    }
    const heading = HEADING_RE.exec(line);
    if (heading) {
      blocks.push({ type: "heading", level: heading[1].length as 1 | 2 | 3 | 4, text: heading[2].trim() });
      index += 1;
      continue;
    }
    if (RULE_RE.test(line)) {
      blocks.push({ type: "rule" });
      index += 1;
      continue;
    }
    if (isTableStart(lines, index)) {
      let header = splitTableRow(line);
      const truncatedCols = header.length > RICH_LIMITS.tableCols;
      header = header.slice(0, RICH_LIMITS.tableCols);
      const align = tableAlignments(lines[index + 1], header.length);
      index += 2;
      const rows: string[][] = [];
      let truncated = truncatedCols;
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        if (rows.length >= RICH_LIMITS.tableRows) {
          truncated = true;
          index += 1;
          continue;
        }
        const cells = splitTableRow(lines[index]);
        if (cells.length > RICH_LIMITS.tableCols) truncated = true;
        const row = header.map((_, cellIndex) => cells[cellIndex] ?? "");
        rows.push(row);
        index += 1;
      }
      blocks.push({ type: "table", header, rows, align, truncated });
      continue;
    }
    if (/^\s{0,3}>/.test(line)) {
      const quoted: string[] = [];
      while (index < lines.length && /^\s{0,3}>/.test(lines[index])) {
        quoted.push(lines[index].replace(/^\s{0,3}>\s?/, ""));
        index += 1;
      }
      blocks.push({ type: "quote", text: quoted.join("\n") });
      continue;
    }
    const listMatch = LIST_RE.exec(line);
    if (listMatch) {
      const items: RichListItem[] = [];
      const counters: number[] = [];
      const orderedAtDepth: Array<boolean | undefined> = [];
      const paths: Array<number[] | undefined> = [];
      while (index < lines.length) {
        if (items.length >= RICH_LIMITS.listItems) break;
        const current = lines[index];
        const m = LIST_RE.exec(current);
        if (!m) {
          if (!current.trim() && index + 1 < lines.length && LIST_RE.test(lines[index + 1])) {
            index += 1;
            continue;
          }
          break;
        }
        const indent = m[1].replace(/\t/g, "  ").length;
        const depth = Math.min(MAX_LIST_DEPTH, Math.floor(indent / 2));
        const markerRaw = m[2];
        const ordered = /\d/.test(markerRaw);
        let body = m[3];
        let checked: boolean | null = null;
        if (!ordered) {
          const task = TASK_RE.exec(body);
          if (task) {
            checked = task[1].toLowerCase() === "x";
            body = task[2];
          }
        }
        let marker: string;
        if (ordered) {
          if (orderedAtDepth[depth] !== true) counters[depth] = Number.parseInt(markerRaw, 10) - 1;
          orderedAtDepth[depth] = true;
          orderedAtDepth.length = depth + 1;
          counters[depth] = (counters[depth] ?? 0) + 1;
          counters.length = depth + 1;
          const parentPath = depth > 0 && orderedAtDepth[depth - 1] === true ? paths[depth - 1] : undefined;
          const path = parentPath ? [...parentPath, counters[depth]] : [counters[depth]];
          paths[depth] = path;
          paths.length = depth + 1;
          marker = `${path.join(".")}.`;
        } else {
          orderedAtDepth[depth] = false;
          orderedAtDepth.length = depth + 1;
          counters.length = Math.min(counters.length, depth);
          paths.length = Math.min(paths.length, depth);
          marker = depth === 0 ? "\u2022" : depth === 1 ? "\u25E6" : "\u25AA";
        }
        items.push({ depth, marker, text: body.trim(), ordered, checked });
        index += 1;
      }
      blocks.push({ type: "list", items });
      if (index < lines.length && LIST_RE.test(lines[index])) {
        blocks.push({ type: "paragraph", text: lines.slice(index).join("\n") });
        index = lines.length;
      }
      continue;
    }
    const paragraph: string[] = [line];
    index += 1;
    while (index < lines.length && lines[index].trim() && !isBlockStart(lines, index)) {
      paragraph.push(lines[index]);
      index += 1;
    }
    blocks.push({ type: "paragraph", text: paragraph.join("\n") });
  }
  return blocks;
}

export function isRichText(text: string): boolean {
  if (
    /(^|\n)\s{0,3}(#{1,4}\s|`{3,}|~{3,}|[-*+]\s|\d{1,4}[.)]\s|>\s?|\||\$\$|\\\[|\\begin\{(?:equation|align|gather|multline|eqnarray|displaymath)\*?\})/.test(text) ||
    /(\*\*[^*\n]+\*\*)|(__[^_\n]+__)|(==[^=\n]+==)|(`[^`\n]+`)|(\[[^\]\n]+\]\([^()\s]+\))|(\*[^*\s][^*\n]*\*)/.test(text)
  ) {
    return true;
  }
  if (!text.includes("$") && !text.includes("\\(") && !text.includes("\\[")) return false;
  return parseInline(text).some((token) => token.type === "math");
}

const JS_KEYWORDS = new Set([
  "const", "let", "var", "function", "return", "if", "else", "for", "while", "new", "class", "extends",
  "import", "from", "export", "default", "async", "await", "typeof", "instanceof", "try", "catch",
  "finally", "throw", "switch", "case", "break", "continue", "interface", "type", "enum", "in", "of",
  "as", "readonly", "implements", "public", "private", "protected", "static", "void",
]);
const JS_BOOLS = new Set(["true", "false", "null", "undefined", "NaN", "Infinity"]);
const PY_KEYWORDS = new Set([
  "def", "class", "import", "from", "return", "if", "elif", "else", "for", "while", "in", "not", "and",
  "or", "is", "async", "await", "try", "except", "finally", "with", "as", "lambda", "pass", "break",
  "continue", "raise", "yield", "global", "nonlocal", "assert", "del", "match", "case",
]);
const PY_BOOLS = new Set(["None", "True", "False"]);
const RUST_KEYWORDS = new Set([
  "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "use", "mod", "match", "if", "else",
  "for", "while", "loop", "return", "async", "await", "self", "Self", "const", "static", "ref", "move",
  "where", "type", "crate", "super", "unsafe", "extern",
]);
const RUST_BOOLS = new Set(["true", "false"]);
const SHELL_KEYWORDS = new Set([
  "if", "then", "elif", "else", "fi", "for", "do", "done", "case", "esac", "function", "export",
  "local", "echo", "cd", "set", "unset", "source", "while", "until",
]);

function languageFamily(lang: string): "js" | "python" | "rust" | "shell" | "json" | "plain" {
  const value = lang.toLowerCase();
  if (["js", "jsx", "ts", "tsx", "javascript", "typescript", "mjs", "cjs"].includes(value)) return "js";
  if (["py", "python"].includes(value)) return "python";
  if (["rs", "rust"].includes(value)) return "rust";
  if (["sh", "bash", "zsh", "shell", "console"].includes(value)) return "shell";
  if (["json", "jsonc"].includes(value)) return "json";
  return "plain";
}

export function tokenizeCode(text: string, lang: string): CodeToken[] {
  const family = languageFamily(lang);
  if (family === "plain") return text ? [{ type: "plain", text }] : [];
  const keywords =
    family === "js" ? JS_KEYWORDS : family === "python" ? PY_KEYWORDS : family === "rust" ? RUST_KEYWORDS : family === "shell" ? SHELL_KEYWORDS : new Set<string>();
  const bools = family === "js" ? JS_BOOLS : family === "python" ? PY_BOOLS : family === "rust" ? RUST_BOOLS : new Set<string>();
  const lineComment = family === "js" || family === "rust" ? "//" : "#";
  const blockComments = family === "js" || family === "rust";
  const quotes = family === "js" ? "\"'`" : "\"'";
  const tokens: CodeToken[] = [];
  const push = (type: CodeToken["type"], value: string) => {
    if (!value) return;
    const last = tokens[tokens.length - 1];
    if (last && last.type === type && type === "plain") last.text += value;
    else tokens.push({ type, text: value });
  };
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (text.startsWith(lineComment, i)) {
      const end = text.indexOf("\n", i);
      const stop = end === -1 ? text.length : end;
      push("com", text.slice(i, stop));
      i = stop;
      continue;
    }
    if (blockComments && ch === "/" && text[i + 1] === "*") {
      const end = text.indexOf("*/", i + 2);
      const stop = end === -1 ? text.length : end + 2;
      push("com", text.slice(i, stop));
      i = stop;
      continue;
    }
    if (quotes.includes(ch)) {
      let j = i + 1;
      while (j < text.length) {
        if (text[j] === "\\") {
          j += 2;
          continue;
        }
        if (text[j] === ch) {
          j += 1;
          break;
        }
        if (text[j] === "\n" && ch !== "`") break;
        j += 1;
      }
      push("str", text.slice(i, j));
      i = j;
      continue;
    }
    if (/[0-9]/.test(ch)) {
      const match = /^\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?/.exec(text.slice(i));
      const value = match ? match[0] : ch;
      push("num", value);
      i += value.length;
      continue;
    }
    if (/[A-Za-z_$]/.test(ch)) {
      const match = /^[A-Za-z_$][A-Za-z0-9_$]*/.exec(text.slice(i));
      const value = match ? match[0] : ch;
      const rest = text.slice(i + value.length);
      let type: CodeToken["type"] = "plain";
      if (keywords.has(value)) type = "kw";
      else if (bools.has(value) || (family === "json" && (value === "true" || value === "false" || value === "null"))) type = "bool";
      else if (/^\s*\(/.test(rest)) type = "fn";
      push(type, value);
      i += value.length;
      continue;
    }
    if (/[{}[\]()<>.,;:=+\-*/%!&|^~?]/.test(ch)) {
      push("punct", ch);
      i += 1;
      continue;
    }
    push("plain", ch);
    i += 1;
  }
  return tokens;
}
