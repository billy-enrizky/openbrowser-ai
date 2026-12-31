import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MARK_SECONDS, markTabsInUse, tabsInUse, subscribeMarks, resetMarks } from "./agent-tab-marks";

beforeEach(() => {
  vi.useFakeTimers();
  resetMarks();
});
afterEach(() => vi.useRealTimers());

describe("tabs in use by an agent", () => {
  it("marks a tab and clears the mark after 8 seconds", () => {
    expect(MARK_SECONDS).toBe(8);
    markTabsInUse([4, 5]);
    expect([...tabsInUse()].sort()).toEqual([4, 5]);
    vi.advanceTimersByTime(7999);
    expect(tabsInUse().has(4)).toBe(true);
    vi.advanceTimersByTime(2);
    expect(tabsInUse().size).toBe(0);
  });

  it("starts the 8 seconds again when the same tab is used again", () => {
    markTabsInUse([4]);
    vi.advanceTimersByTime(6000);
    markTabsInUse([4]);
    vi.advanceTimersByTime(6000);
    expect(tabsInUse().has(4)).toBe(true);
    vi.advanceTimersByTime(2100);
    expect(tabsInUse().has(4)).toBe(false);
  });

  it("tells a listener when the set changes, and not after it stops listening", () => {
    const seen: number[] = [];
    const stop = subscribeMarks(() => seen.push(tabsInUse().size));
    markTabsInUse([1]);
    markTabsInUse([2]);
    stop();
    markTabsInUse([3]);
    expect(seen).toEqual([1, 2]);
  });

  it("ignores ids that are not whole positive numbers", () => {
    markTabsInUse([0, -1, 1.5, Number.NaN]);
    expect(tabsInUse().size).toBe(0);
  });
});
