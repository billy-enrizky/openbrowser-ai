export async function surfaceBrokerNamespace(): Promise<string> {
  const api = globalThis.chrome;
  if (!api) return "workspace";
  try {
    const tab = await api.tabs?.getCurrent?.();
    if (typeof tab?.id === "number") return `workspace:${tab.id}`;
  } catch {
    // Browser contexts without a current tab keep the workspace fallback.
  }
  return "workspace";
}
