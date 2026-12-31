/** Tabs an agent used a moment ago. They show a mark in the Browser list, then the mark goes away by itself. */
export const MARK_SECONDS = 8;

const until = new Map<number, number>();
const timers = new Map<number, ReturnType<typeof setTimeout>>();
const listeners = new Set<() => void>();
let snapshot: ReadonlySet<number> = new Set();

function publish() {
  snapshot = new Set(until.keys());
  for (const listener of listeners) listener();
}

export function tabsInUse(): ReadonlySet<number> {
  return snapshot;
}

export function markTabsInUse(tabIds: readonly number[]): void {
  let changed = false;
  for (const id of tabIds) {
    if (!Number.isSafeInteger(id) || id < 1) continue;
    const old = timers.get(id);
    if (old) clearTimeout(old);
    if (!until.has(id)) changed = true;
    until.set(id, Date.now() + MARK_SECONDS * 1000);
    timers.set(
      id,
      setTimeout(() => {
        until.delete(id);
        timers.delete(id);
        publish();
      }, MARK_SECONDS * 1000),
    );
  }
  if (changed) publish();
}

export function subscribeMarks(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function resetMarks(): void {
  for (const timer of timers.values()) clearTimeout(timer);
  timers.clear();
  until.clear();
  snapshot = new Set();
}
