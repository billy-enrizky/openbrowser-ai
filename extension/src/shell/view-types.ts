export const VIEW_IDS = ["threads", "projects", "automations", "history"] as const;

export type ViewId = (typeof VIEW_IDS)[number];

export function isViewId(value: string | null): value is ViewId {
  return Boolean(value && (VIEW_IDS as readonly string[]).includes(value));
}
