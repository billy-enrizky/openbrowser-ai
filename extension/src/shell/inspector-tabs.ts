export const INSPECTOR_TABS = ["Browser", "Files", "Changes", "Terminal", "Workers", "Side chat"] as const;

export type InspectorTab = (typeof INSPECTOR_TABS)[number];

export function inspectorSlug(tab: InspectorTab): string {
  return tab.toLowerCase().replaceAll(" ", "-");
}

/** Links from before the sidebar got fewer tabs. Logs and devices are in Settings now. */
const MOVED: Record<string, InspectorTab> = {
  diff: "Changes",
  "pull-request": "Changes",
  subagents: "Workers",
  approvals: "Terminal",
};

export function inspectorTabOf(slug: string | null): InspectorTab | null {
  return INSPECTOR_TABS.find((tab) => inspectorSlug(tab) === slug) ?? MOVED[slug ?? ""] ?? null;
}
