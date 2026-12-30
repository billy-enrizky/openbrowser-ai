export type WorkspaceOverlay = "none" | "palette" | "settings" | "tour" | "project-source" | "new-thread";

export interface OverlayState {
  overlay: WorkspaceOverlay;
}

export type OverlayAction =
  | { type: "open"; overlay: Exclude<WorkspaceOverlay, "none"> }
  | { type: "toggle-palette" }
  | { type: "close" };

export function initialOverlayState(): OverlayState {
  return { overlay: "none" };
}

/**
 * The workspace shows at most one modal overlay at a time.
 * Opening another overlay replaces the current one; the palette shortcut never stacks on top of a modal.
 */
export function overlayReducer(state: OverlayState, action: OverlayAction): OverlayState {
  switch (action.type) {
    case "open":
      return state.overlay === action.overlay ? state : { overlay: action.overlay };
    case "toggle-palette":
      if (state.overlay === "palette") return { overlay: "none" };
      if (state.overlay === "none") return { overlay: "palette" };
      return state;
    case "close":
      return state.overlay === "none" ? state : { overlay: "none" };
  }
}

export function overlayIsOpen(state: OverlayState, overlay: Exclude<WorkspaceOverlay, "none">): boolean {
  return state.overlay === overlay;
}

export function overlayBlocksShortcuts(state: OverlayState): boolean {
  return state.overlay !== "none";
}
