import { Activity, Bot, Pencil, ShieldAlert, ShieldCheck, SquareTerminal, Zap, type LucideIcon } from "lucide-react";

/*
 * Marks for the coding agents OpenBrowser can run. They identify which agent a
 * choice belongs to and stay the property of their owners.
 * Claude Code, Cursor and OpenCode: Simple Icons 16.42.0 (CC0 1.0).
 * Codex: LobeHub Icons 1.107.0 (MIT License, Copyright (c) LobeHub).
 * Every mark is drawn in the current text colour so it follows the theme.
 */
const BRAND_PATHS: Record<string, { path: string; evenodd?: boolean }> = {
  "codex": { path: "M8.086.457a6.105 6.105 0 013.046-.415c1.333.153 2.521.72 3.564 1.7a.117.117 0 00.107.029c1.408-.346 2.762-.224 4.061.366l.063.03.154.076c1.357.703 2.33 1.77 2.918 3.198.278.679.418 1.388.421 2.126a5.655 5.655 0 01-.18 1.631.167.167 0 00.04.155 5.982 5.982 0 011.578 2.891c.385 1.901-.01 3.615-1.183 5.14l-.182.22a6.063 6.063 0 01-2.934 1.851.162.162 0 00-.108.102c-.255.736-.511 1.364-.987 1.992-1.199 1.582-2.962 2.462-4.948 2.451-1.583-.008-2.986-.587-4.21-1.736a.145.145 0 00-.14-.032c-.518.167-1.04.191-1.604.185a5.924 5.924 0 01-2.595-.622 6.058 6.058 0 01-2.146-1.781c-.203-.269-.404-.522-.551-.821a7.74 7.74 0 01-.495-1.283 6.11 6.11 0 01-.017-3.064.166.166 0 00.008-.074.115.115 0 00-.037-.064 5.958 5.958 0 01-1.38-2.202 5.196 5.196 0 01-.333-1.589 6.915 6.915 0 01.188-2.132c.45-1.484 1.309-2.648 2.577-3.493.282-.188.55-.334.802-.438.286-.12.573-.22.861-.304a.129.129 0 00.087-.087A6.016 6.016 0 015.635 2.31C6.315 1.464 7.132.846 8.086.457zm-.804 7.85a.848.848 0 00-1.473.842l1.694 2.965-1.688 2.848a.849.849 0 001.46.864l1.94-3.272a.849.849 0 00.007-.854l-1.94-3.393zm5.446 6.24a.849.849 0 000 1.695h4.848a.849.849 0 000-1.696h-4.848z", evenodd: true },
  "claude-code": { path: "M21 10.5h3v3h-3v3h-1.5v3H18v-3h-1.5v3H15v-3H9v3H7.5v-3H6v3H4.5v-3H3v-3H0v-3h3v-6h18Zm-15 0h1.5v-3H6Zm10.5 0H18v-3h-1.5z" },
  "cursor": { path: "M11.503.131 1.891 5.678a.84.84 0 0 0-.42.726v11.188c0 .3.162.575.42.724l9.609 5.55a1 1 0 0 0 .998 0l9.61-5.55a.84.84 0 0 0 .42-.724V6.404a.84.84 0 0 0-.42-.726L12.497.131a1.01 1.01 0 0 0-.996 0M2.657 6.338h18.55c.263 0 .43.287.297.515L12.23 22.918c-.062.107-.229.064-.229-.06V12.335a.59.59 0 0 0-.295-.51l-9.11-5.257c-.109-.063-.064-.23.061-.23" },
  "opencode": { path: "M22 24H2V0h20zM17 4.8H7v14.4h10z" },
};

const LUCIDE_FOR: Record<string, LucideIcon> = {
  "openbrowser-code": Activity,
  "local-terminal": SquareTerminal,
};

/* The marks differ in weight: OpenCode is a thick box, Claude Code a wide and short shape.
   Each is scaled around the centre of its box so they look the same size side by side. */
const OPTICAL_SCALE: Record<string, number> = {
  opencode: 0.86,
  "claude-code": 1.08,
};

export function AgentIcon({ harnessId, size = 14 }: { harnessId: string; size?: number }) {
  const brand = BRAND_PATHS[harnessId];
  if (brand) {
    const scale = OPTICAL_SCALE[harnessId] ?? 1;
    return (
      <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" focusable="false" className="agent-icon">
        <path
          d={brand.path}
          transform={scale === 1 ? undefined : `translate(12 12) scale(${scale}) translate(-12 -12)`}
          fillRule={brand.evenodd ? "evenodd" : undefined}
          clipRule={brand.evenodd ? "evenodd" : undefined}
        />
      </svg>
    );
  }
  const Icon = LUCIDE_FOR[harnessId] ?? Bot;
  return <Icon size={size} aria-hidden="true" className="agent-icon" />;
}

export function FullAccessIcon({ size = 14 }: { size?: number }) {
  return <ShieldAlert size={size} aria-hidden="true" className="agent-icon agent-icon--warning" />;
}

const PERMISSION_ICONS: Record<string, LucideIcon> = {
  supervised: ShieldCheck,
  "auto-accept-edits": Pencil,
  auto: Zap,
};

/** One picture per access level, the same in every agent, so the list reads at a glance. */
export function PermissionIcon({ modeId, size = 14 }: { modeId: string; size?: number }) {
  if (modeId === "full-access") return <FullAccessIcon size={size} />;
  const Icon = PERMISSION_ICONS[modeId] ?? ShieldCheck;
  return <Icon size={size} aria-hidden="true" className="agent-icon" />;
}
