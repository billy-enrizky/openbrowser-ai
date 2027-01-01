/** The most characters of page text that one call gives back. */
export const PAGE_TEXT_MAX_CHARS = 20000;
/** The most characters read from a page, so one page cannot make the browser build a huge string. */
export const PAGE_TEXT_READ_CAP = 2_000_000;

export function clampWindow(offset: unknown, limit: unknown): { offset: number; limit: number } {
  const wholeOffset = typeof offset === "number" && Number.isSafeInteger(offset) && offset >= 0 ? offset : 0;
  const wholeLimit = typeof limit === "number" && Number.isSafeInteger(limit) && limit >= 1 ? Math.min(limit, PAGE_TEXT_MAX_CHARS) : PAGE_TEXT_MAX_CHARS;
  return { offset: wholeOffset, limit: wholeLimit };
}

/** A window of text by characters, not by code units. The size is the size after NUL removal. */
export function windowOfText(raw: string, offset: number, limit: number): { text: string; total: number } {
  const characters = Array.from(raw.split("\u0000").join(""));
  return { text: characters.slice(offset, offset + limit).join(""), total: characters.length };
}

/** One fixed read-only expression for the debugger. It holds two numbers and nothing from a page or an agent. */
export function pageTextExpression(offset: number, limit: number): string {
  if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(limit)) throw new Error("The window of text needs whole numbers.");
  return `(() => {
  const body = document.body;
  const raw = String(body ? (body.innerText || body.textContent || "") : "").slice(0, ${PAGE_TEXT_READ_CAP});
  return { text: raw, offset: ${offset}, limit: ${limit} };
})()`;
}
