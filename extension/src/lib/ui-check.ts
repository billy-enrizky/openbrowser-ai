import { parseDrawing } from "./drawing";
import { renderMermaid } from "./mermaid";
import { CHART_LIMITS, RICH_LIMITS, parseChartSpec, parseUiSpec } from "./rich-text";

export type BlockCheck = { ok: true; summary: string } | { ok: false; error: string; line?: number };

export const BLOCK_KINDS = ["mermaid", "drawio", "excalidraw", "chart", "ui"] as const;
export type BlockKind = (typeof BLOCK_KINDS)[number];
const UI_KINDS = ["cards", "checklist", "counter", "slider", "tabs"];
const UI_TONES = ["neutral", "info", "success", "warning", "danger", "accent"];
const BLOCK_LIMIT = 200_000;

const fail = (error: string, line?: number): BlockCheck => (line ? { ok: false, error, line } : { ok: false, error });
const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

/** The first thing wrong in a chart, in words that name the place. The real parser has the last word. */
function chartMistake(parsed: Record<string, unknown>): string | null {
  const kind = parsed.type ?? parsed.kind;
  if (kind !== "bar" && kind !== "line") return `type is ${JSON.stringify(kind)}. Use "bar" or "line".`;
  if (!Array.isArray(parsed.labels) || parsed.labels.length < 1) return "labels must be a list with at least 1 label.";
  if (parsed.labels.length > CHART_LIMITS.points) return `labels has ${parsed.labels.length} entries. The most is ${CHART_LIMITS.points}.`;
  const labelCount = parsed.labels.length;
  if (!Array.isArray(parsed.series) || parsed.series.length < 1) return "series must be a list with at least 1 series.";
  if (parsed.series.length > CHART_LIMITS.series) return `series has ${parsed.series.length} entries. The most is ${CHART_LIMITS.series}.`;
  for (const [index, entry] of parsed.series.entries()) {
    const place = `series ${index + 1}`;
    if (!isObject(entry)) return `${place} must be an object with name and values.`;
    if (typeof entry.name !== "string" || !entry.name.trim()) return `${place} needs a name.`;
    if (!Array.isArray(entry.values) || entry.values.length < 1) return `${place} needs a list of values.`;
    if (entry.values.length > labelCount) return `${place} has ${plural(entry.values.length, "value")} for ${plural(labelCount, "label")}. Use at most one value for each label.`;
    for (const [at, value] of entry.values.entries()) {
      if (!isNumber(value) || Math.abs(value) > CHART_LIMITS.valueAbs) return `${place}, value ${at + 1} must be a finite number. It is ${JSON.stringify(value)}.`;
    }
  }
  if (parsed.stacked !== undefined && typeof parsed.stacked !== "boolean") return "stacked must be true or false.";
  if (kind === "line" && parsed.stacked === true) return 'A line chart cannot be stacked. Remove "stacked" or use "bar".';
  return null;
}

function uiMistake(parsed: Record<string, unknown>): string | null {
  const kind = parsed.kind;
  if (typeof kind !== "string" || !UI_KINDS.includes(kind)) return `kind is ${JSON.stringify(kind)}. The kinds are ${UI_KINDS.join(", ")}.`;
  if (kind === "cards") {
    const cards = parsed.cards;
    if (!Array.isArray(cards) || cards.length < 1) return "cards must be a list with at least 1 card.";
    if (cards.length > RICH_LIMITS.uiCards) return `cards has ${cards.length} entries. The most is ${RICH_LIMITS.uiCards}.`;
    for (const [index, card] of cards.entries()) {
      const place = `card ${index + 1}`;
      if (!isObject(card)) return `${place} must be an object with label and value.`;
      if (typeof card.label !== "string" || !card.label.trim()) return `${place} needs a label.`;
      if (card.value === undefined || (typeof card.value !== "string" && !isNumber(card.value))) return `${place} needs a value, text or a number.`;
      if (card.tone !== undefined && (typeof card.tone !== "string" || !UI_TONES.includes(card.tone))) return `${place} has tone ${JSON.stringify(card.tone)}. The tones are ${UI_TONES.join(", ")}.`;
    }
    if (parsed.columns !== undefined && (!Number.isInteger(parsed.columns) || (parsed.columns as number) < 1 || (parsed.columns as number) > 4)) return "columns must be a whole number from 1 to 4.";
  }
  if (kind === "checklist") {
    const items = parsed.items;
    if (!Array.isArray(items) || items.length < 1) return "items must be a list with at least 1 item.";
    if (items.length > RICH_LIMITS.uiChecklistItems) return `items has ${items.length} entries. The most is ${RICH_LIMITS.uiChecklistItems}.`;
    for (const [index, item] of items.entries()) {
      if (!isObject(item) || typeof item.label !== "string" || !item.label.trim()) return `item ${index + 1} needs a label.`;
      if (item.checked !== undefined && typeof item.checked !== "boolean") return `item ${index + 1}: checked must be true or false.`;
    }
  }
  if (kind === "counter" || kind === "slider") {
    for (const key of ["min", "max", "step", "value"]) {
      if (parsed[key] !== undefined && !isNumber(parsed[key])) return `${key} must be a number.`;
    }
    const min = (parsed.min as number | undefined) ?? 0;
    const max = (parsed.max as number | undefined) ?? 100;
    const step = (parsed.step as number | undefined) ?? 1;
    const value = (parsed.value as number | undefined) ?? min;
    if (min >= max) return `min (${min}) must be less than max (${max}).`;
    if (step <= 0) return "step must be more than 0.";
    if (value < min || value > max) return `value (${value}) must be from min (${min}) to max (${max}).`;
    if (typeof parsed.label !== "string" && typeof parsed.title !== "string") return "A label or a title is needed.";
  }
  if (kind === "tabs") {
    const tabs = parsed.tabs;
    if (!Array.isArray(tabs) || tabs.length < 1) return "tabs must be a list with at least 1 tab.";
    if (tabs.length > RICH_LIMITS.uiTabs) return `tabs has ${tabs.length} entries. The most is ${RICH_LIMITS.uiTabs}.`;
    for (const [index, tab] of tabs.entries()) {
      if (!isObject(tab) || typeof tab.label !== "string" || !tab.label.trim()) return `tab ${index + 1} needs a label.`;
    }
  }
  return null;
}

function parseJson(source: string): { value: Record<string, unknown> } | { error: string } {
  let value: unknown;
  try {
    value = JSON.parse(source);
  } catch (error) {
    return { error: `The JSON does not parse: ${error instanceof Error ? error.message : "unknown error"}. Use one JSON object with no comments and no trailing commas.` };
  }
  if (!isObject(value)) return { error: "The block must be one JSON object." };
  return { value };
}

const GENERIC = "The page cannot draw this block. Check the shape against ui_guide.";

/** Checks one block the way the page draws it, and says what is wrong in words. */
export async function checkBlock(kind: string, source: string): Promise<BlockCheck> {
  if (!(BLOCK_KINDS as readonly string[]).includes(kind)) return fail(`The kind is ${JSON.stringify(kind)}. The kinds are ${BLOCK_KINDS.join(", ")}.`);
  if (source.length > BLOCK_LIMIT) return fail(`The block is longer than ${BLOCK_LIMIT} characters.`);

  if (kind === "mermaid") {
    const result = await renderMermaid(source, "check");
    if (!result.ok) return fail(result.error, result.line ?? undefined);
    return { ok: true, summary: `diagram drawn at ${Math.round(result.width)} by ${Math.round(result.height)}` };
  }
  if (kind === "drawio" || kind === "excalidraw") {
    const result = await parseDrawing(kind, source);
    if (!result.ok) return fail(result.error);
    const shapes = result.pages.reduce((sum, page) => sum + page.shapes.length, 0);
    return { ok: true, summary: `${kind} drawing, ${plural(result.pages.length, "page")}, ${plural(shapes, "shape")}` };
  }

  const json = parseJson(source);
  if ("error" in json) return fail(json.error);
  if (kind === "chart") {
    const mistake = chartMistake(json.value);
    if (mistake) return fail(mistake);
    const spec = parseChartSpec(source);
    if (!spec) return fail(GENERIC);
    return { ok: true, summary: `${spec.kind} chart, ${plural(spec.labels.length, "label")}, ${plural(spec.series.length, "series")}` };
  }
  const mistake = uiMistake(json.value);
  if (mistake) return fail(mistake);
  const spec = parseUiSpec(source);
  if (!spec) return fail(GENERIC);
  const count = spec.kind === "cards" ? plural(spec.cards.length, "card") : spec.kind === "checklist" ? plural(spec.items.length, "item") : spec.kind === "tabs" ? plural(spec.tabs.length, "tab") : "";
  return { ok: true, summary: count ? `${spec.kind}, ${count}` : spec.kind };
}
