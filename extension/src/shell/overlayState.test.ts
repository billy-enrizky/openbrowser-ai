import { describe, expect, it } from "vitest";
import { initialOverlayState, overlayBlocksShortcuts, overlayReducer } from "./overlayState";

describe("workspace overlay state", () => {
  it("opens one overlay and replaces it when another opens", () => {
    let state = initialOverlayState();
    state = overlayReducer(state, { type: "open", overlay: "settings" });
    expect(state.overlay).toBe("settings");
    state = overlayReducer(state, { type: "open", overlay: "project-source" });
    expect(state.overlay).toBe("project-source");
  });

  it("toggles the palette only when no other overlay is open", () => {
    let state = initialOverlayState();
    state = overlayReducer(state, { type: "toggle-palette" });
    expect(state.overlay).toBe("palette");
    state = overlayReducer(state, { type: "toggle-palette" });
    expect(state.overlay).toBe("none");

    let settings = overlayReducer(initialOverlayState(), { type: "open", overlay: "settings" });
    settings = overlayReducer(settings, { type: "toggle-palette" });
    expect(settings.overlay).toBe("settings");
  });

  it("blocks shell shortcuts while any overlay is open and clears on close", () => {
    let state = initialOverlayState();
    expect(overlayBlocksShortcuts(state)).toBe(false);
    state = overlayReducer(state, { type: "open", overlay: "tour" });
    expect(overlayBlocksShortcuts(state)).toBe(true);
    state = overlayReducer(state, { type: "close" });
    expect(state.overlay).toBe("none");
    expect(overlayBlocksShortcuts(state)).toBe(false);
  });
});
