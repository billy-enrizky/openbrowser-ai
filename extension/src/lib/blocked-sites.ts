/**
 * Sites an agent may never see or change through the tab tools. A site on the list covers
 * every address below it: `paypal.com` also covers `www.paypal.com`.
 */

export const MAX_BLOCKED_SITES = 500;

/** Password managers, sign-in and account security pages, banks, payment services, crypto. Mail and chat are left out on purpose. */
export const DEFAULT_BLOCKED_SITES: readonly string[] = [
  // Password managers
  "1password.com",
  "bitwarden.com",
  "lastpass.com",
  "dashlane.com",
  "keepersecurity.com",
  "nordpass.com",
  "roboform.com",
  "pass.proton.me",
  // Sign-in and account security
  "accounts.google.com",
  "myaccount.google.com",
  "login.microsoftonline.com",
  "login.live.com",
  "account.live.com",
  "account.microsoft.com",
  "appleid.apple.com",
  "idmsa.apple.com",
  "signin.aws.amazon.com",
  "okta.com",
  "auth0.com",
  // Payments
  "paypal.com",
  "venmo.com",
  "cash.app",
  "wise.com",
  "dashboard.stripe.com",
  // Banks
  "chase.com",
  "bankofamerica.com",
  "wellsfargo.com",
  "citi.com",
  "capitalone.com",
  "americanexpress.com",
  "usbank.com",
  "td.com",
  "rbcroyalbank.com",
  "scotiabank.com",
  "bmo.com",
  "cibc.com",
  "hsbc.com",
  "barclays.co.uk",
  // Crypto exchanges and wallets
  "coinbase.com",
  "binance.com",
  "kraken.com",
  "gemini.com",
  "crypto.com",
  "kucoin.com",
  "blockchain.com",
  "ledger.com",
  "trezor.io",
];

const LABEL = /^[a-z0-9]([a-z0-9-]*[a-z0-9])?$/;

function hostOf(address: string): string | null {
  try {
    const url = new URL(address);
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    return url.hostname.toLowerCase().replace(/\.$/, "") || null;
  } catch {
    return null;
  }
}

/** True when the address is a web page on a listed site or below it. */
export function isBlockedAddress(address: string, sites: readonly string[]): boolean {
  if (sites.length === 0) return false;
  const host = hostOf(address);
  if (!host) return false;
  return sites.some((site) => host === site || host.endsWith(`.${site}`));
}

/** What a person typed (a site name or a whole address) as one site name, or null when it is not a site. */
export function normalizeBlockedSite(input: string): string | null {
  let text = input.trim().toLowerCase();
  if (!text || /\s/.test(text)) return null;
  const scheme = /^([a-z][a-z0-9+.-]*):\/\//.exec(text);
  if (scheme && scheme[1] !== "http" && scheme[1] !== "https") return null;
  if (!scheme && text.includes(":") && !/^[^/]*:\d+(\/|$)/.test(text)) return null;
  text = text.replace(/^\*\./, "");
  const candidate = scheme ? text : `http://${text}`;
  let host: string;
  try {
    host = new URL(candidate).hostname.toLowerCase().replace(/\.$/, "");
  } catch {
    return null;
  }
  host = host.replace(/^www\./, "");
  if (!host || host.length > 253) return null;
  const labels = host.split(".");
  if (!labels.every((label) => label.length <= 63 && LABEL.test(label))) return null;
  if (labels.length === 1 && host !== "localhost") return null;
  return host;
}

export interface SitesChange {
  sites: string[];
  note?: string;
}

/** The list after a person adds one site. A site that is on the list already, or is not a site, changes nothing. */
export function sitesAfterAdding(sites: readonly string[], input: string): SitesChange {
  const site = normalizeBlockedSite(input);
  if (!site) return { sites: [...sites], note: "Write the name of a site, such as example.com." };
  if (sites.includes(site)) return { sites: [...sites], note: `${site} is on the list already.` };
  if (sites.length >= MAX_BLOCKED_SITES) return { sites: [...sites], note: `The list holds ${MAX_BLOCKED_SITES} sites at most.` };
  return { sites: [...sites, site] };
}

/**
 * The saved list, or the default one when nothing valid was saved. An empty list is a real choice and
 * stays empty. A list that holds entries but no valid site is damage, not a choice, so it gives the
 * defaults: a broken value must never open every site to the agents.
 */
export function savedBlockedSites(saved: unknown): string[] {
  if (!Array.isArray(saved)) return [...DEFAULT_BLOCKED_SITES];
  if (saved.length === 0) return [];
  const sites: string[] = [];
  for (const item of saved) {
    const site = typeof item === "string" ? normalizeBlockedSite(item) : null;
    if (site && !sites.includes(site)) sites.push(site);
  }
  return sites.length === 0 ? [...DEFAULT_BLOCKED_SITES] : sites.slice(0, MAX_BLOCKED_SITES);
}
