export type BrowserOpenIntent = "open_url" | "open_search";

export interface BrowserAddressTarget {
  intent: BrowserOpenIntent;
  url: string;
}

// Mirrors the T3 Code browser search templates in packages/shared/src/preview.ts.
const SEARCH_TEMPLATES: Record<string, string> = {
  duckduckgo: "https://duckduckgo.com/?q=%s",
  google: "https://www.google.com/search?q=%s",
  bing: "https://www.bing.com/search?q=%s",
  brave: "https://search.brave.com/search?q=%s",
  kagi: "https://kagi.com/search?q=%s",
  ecosia: "https://www.ecosia.org/search?q=%s",
};

const SEARCH_ENGINE_ALIASES: Record<string, string> = {
  duckduckgo: "duckduckgo",
  "duck duck go": "duckduckgo",
  ddg: "duckduckgo",
  google: "google",
  bing: "bing",
  brave: "brave",
  kagi: "kagi",
  ecosia: "ecosia",
};

const SCHEME_PATTERN = /^[a-z][a-z0-9+.-]*:\/\//i;
const LOCALHOST_PATTERN = /^localhost(?::\d+)?(?:[/?#].*)?$/i;
const IPV4_PATTERN = /^(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:[/?#].*)?$/;
const IPV6_PATTERN = /^\[[0-9a-f:]+\](?::\d+)?(?:[/?#].*)?$/i;
const DOMAIN_PATTERN = /^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?::\d+)?(?:[/?#].*)?$/i;

function fillTemplate(template: string, query: string): string {
  return template.replaceAll("%s", encodeURIComponent(query));
}

/// A custom search template must be http(s) and keep `%s` out of the authority,
/// so two different queries always reach the same site (same rule as T3 Code).
export function isValidSearchTemplate(template: string): boolean {
  if (!template.includes("%s")) return false;
  try {
    const first = new URL(fillTemplate(template, "a"));
    const second = new URL(fillTemplate(template, "b"));
    const authority = (url: URL) => `${url.username}:${url.password}@${url.host}`;
    return (
      (first.protocol === "http:" || first.protocol === "https:") &&
      authority(first) === authority(second)
    );
  } catch {
    return false;
  }
}

/** The names a person can choose. */
export const SEARCH_ENGINES = ["DuckDuckGo", "Google", "Bing", "Brave", "Kagi", "Ecosia"] as const;

/** The name behind a saved choice, or null when it is the address of another page. */
export function searchEngineName(preference: unknown): string | null {
  const raw = typeof preference === "string" ? preference.trim() : "";
  if (raw.includes("%s") && isValidSearchTemplate(raw)) return null;
  const engine = SEARCH_ENGINE_ALIASES[raw.toLowerCase().replace(/\s+/g, " ")] ?? "duckduckgo";
  return SEARCH_ENGINES.find((name) => name.toLowerCase() === engine) ?? SEARCH_ENGINES[0];
}

export function searchTemplateFromPreference(preference: unknown): string {
  const raw = typeof preference === "string" ? preference.trim() : "";
  if (raw) {
    if (raw.includes("%s") && isValidSearchTemplate(raw)) return raw;
    const engine = SEARCH_ENGINE_ALIASES[raw.toLowerCase().replace(/\s+/g, " ")];
    if (engine) return SEARCH_TEMPLATES[engine];
  }
  return SEARCH_TEMPLATES.duckduckgo;
}

export function searchUrlFor(query: string, preference: unknown): string {
  return fillTemplate(searchTemplateFromPreference(preference), query);
}

export function looksLikeAddress(input: string): boolean {
  const trimmed = input.trim();
  if (!trimmed) return false;
  if (SCHEME_PATTERN.test(trimmed)) return true;
  if (LOCALHOST_PATTERN.test(trimmed)) return true;
  if (IPV4_PATTERN.test(trimmed)) return true;
  if (IPV6_PATTERN.test(trimmed)) return true;
  return DOMAIN_PATTERN.test(trimmed);
}

/// Turn an address bar entry into an audited tab target: a URL opens directly,
/// anything else becomes a search through the stored search engine preference.
export function resolveBrowserAddress(
  raw: string,
  preference: unknown,
): BrowserAddressTarget | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (looksLikeAddress(trimmed)) {
    return {
      intent: "open_url",
      url: SCHEME_PATTERN.test(trimmed) ? trimmed : `https://${trimmed}`,
    };
  }
  return { intent: "open_search", url: searchUrlFor(trimmed, preference) };
}
