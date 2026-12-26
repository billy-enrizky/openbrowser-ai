export type BrokerSurface = "workspace" | "sidepanel";

export async function surfaceBrokerNamespace(surface: BrokerSurface): Promise<string> {
  const api = globalThis.chrome;
  if (!api) return surface;
  try {
    if (surface === "workspace") {
      const tab = await api.tabs?.getCurrent?.();
      if (typeof tab?.id === "number") return `workspace:${tab.id}`;
    } else {
      const current = await api.windows?.getCurrent?.();
      if (typeof current?.id === "number") return `sidepanel:${current.id}`;
    }
  } catch {
    // Browser contexts without tab or window APIs keep the surface fallback.
  }
  return surface;
}
