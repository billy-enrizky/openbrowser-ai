import type { DiagramType } from "pele/lazy";

/** What a drawn Mermaid diagram gives back. `line` counts from 1. */
export type MermaidResult =
  | { ok: true; svg: string; width: number; height: number }
  | { ok: false; error: string; line: number | null };

type Pele = typeof import("pele/lazy");

export const MERMAID_SOURCE_LIMIT = 100_000;

const FONT = '"Geist", ui-sans-serif, system-ui, sans-serif';
const FONT_MONO = 'ui-monospace, "SFMono-Regular", Consolas, monospace';

const ALLOWED_ELEMENTS = new Set([
  "svg", "g", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "tspan", "textPath",
  "title", "desc", "defs", "marker", "clipPath", "mask", "pattern", "linearGradient", "radialGradient", "stop", "use", "a",
]);

let loading: Promise<Pele> | null = null;

function loadPele(): Promise<Pele> {
  loading ??= import("pele/lazy").catch((error: unknown) => {
    loading = null;
    throw error;
  });
  return loading;
}

/** The library already escapes labels. This second check keeps the promise when the library changes. */
function isUnsafeValue(value: string): boolean {
  // A backslash can spell `url(` in CSS without the letters, and no drawing needs one.
  return /javascript:|vbscript:|data:|\\|image-set\(|image\(|src\(|@import/i.test(value) || /url\((?!\s*['"]?\s*#)/i.test(value);
}

export function sanitizeSvg(markup: string): string | null {
  const doc = new DOMParser().parseFromString(markup, "image/svg+xml");
  const root = doc.documentElement;
  if (root.localName !== "svg") return null;
  for (const element of root.querySelectorAll("*")) {
    if (!ALLOWED_ELEMENTS.has(element.localName)) element.remove();
  }
  for (const element of [root, ...root.querySelectorAll("*")]) {
    // Names first: the list of attributes changes while attributes are removed.
    for (const name of element.getAttributeNames()) {
      const value = element.getAttribute(name) ?? "";
      const plain = name.toLowerCase();
      if (plain.startsWith("on") || (plain !== "xmlns" && !plain.startsWith("xmlns:") && isUnsafeValue(value))) {
        element.removeAttribute(name);
      }
    }
    const href = element.getAttribute("href") ?? element.getAttribute("xlink:href");
    if (element.localName === "a" && href && /^https?:\/\//i.test(href)) {
      element.setAttribute("target", "_blank");
      element.setAttribute("rel", "noopener noreferrer");
    } else if (href && !href.startsWith("#")) {
      element.removeAttribute("href");
      element.removeAttribute("xlink:href");
    }
  }
  return new XMLSerializer().serializeToString(root);
}

function firstLine(message: string): string {
  return message.split("\n", 1)[0].trim();
}

export async function renderMermaid(source: string, idPrefix = "diagram"): Promise<MermaidResult> {
  if (source.length > MERMAID_SOURCE_LIMIT) {
    return { ok: false, error: `The diagram is longer than ${MERMAID_SOURCE_LIMIT} characters.`, line: null };
  }
  let pele: Pele;
  try {
    pele = await loadPele();
  } catch {
    return { ok: false, error: "The drawing part of OpenBrowser could not be loaded. Reload this page.", line: null };
  }
  try {
    const type: DiagramType | null = pele.detectType(source);
    if (!type) return { ok: false, error: "This kind of diagram is unknown.", line: 1 };
    await pele.load(type);
    const drawn = await pele.renderAsync(source, {
      idPrefix,
      fontFamily: FONT,
      fontFamilyMono: FONT_MONO,
      fontSize: 13,
      images: false,
      linkSchemes: ["http", "https"],
    });
    const svg = sanitizeSvg(drawn.svg);
    if (!svg) return { ok: false, error: "The diagram could not be drawn.", line: null };
    return { ok: true, svg, width: drawn.width, height: drawn.height };
  } catch (error) {
    if (error instanceof pele.PeleError) {
      return { ok: false, error: firstLine(error.message), line: error.line > 0 ? error.line : null };
    }
    return { ok: false, error: "The diagram could not be drawn.", line: null };
  }
}
