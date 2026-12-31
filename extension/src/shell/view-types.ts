export const VIEW_IDS = [
  "threads",
  "projects",
  "search",
  "automations",
  "connectors",
  "artifacts",
  "skills",
  "plugins",
  "boards",
  "imports",
  "session-vault",
  "bots",
  "settings",
] as const;

export type ViewId = (typeof VIEW_IDS)[number];

export function isViewId(value: string | null): value is ViewId {
  return Boolean(value && (VIEW_IDS as readonly string[]).includes(value));
}
