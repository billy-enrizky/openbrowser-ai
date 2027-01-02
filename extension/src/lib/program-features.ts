/*
 * What the page needs from the OpenBrowser program on this computer, and what it says when the
 * program is too old. The page and the program are installed apart and updated apart, so a new
 * page can meet an old program. The program lists its features in the capabilities answer. A
 * program that lists none is older than the list, and that is too old by definition.
 */

/** A feature of the program that a part of the page cannot work without. */
export interface NeededFeature {
  /** The name that the program lists in `features`. */
  id: string;
  /** What stops working without it, in the words of the person. */
  lost: string;
  /** Another feature that this one builds on. When that one is missing too, this loss is not listed: the bigger loss says it. */
  builtOn?: string;
}

/** Newest first. Add a line here when the page starts to depend on something new in the program. */
export const NEEDED_FEATURES: readonly NeededFeature[] = [
  { id: "agent_tabs", lost: "Agents cannot list, group or close your tabs." },
  { id: "typed_command", lost: "A command that starts with ! cannot run." },
  { id: "shell_bash", lost: "A command that starts with ! runs in a simpler shell.", builtOn: "typed_command" },
];

export interface FeatureReport {
  /** True when every needed feature is listed. */
  current: boolean;
  /** What is lost, one sentence each, in the order of NEEDED_FEATURES. */
  lost: string[];
}

/** Compares what the program lists with what the page needs. A program with no list is too old. */
export function checkProgramFeatures(listed: unknown, needed: readonly NeededFeature[] = NEEDED_FEATURES): FeatureReport {
  const names = new Set(Array.isArray(listed) ? listed.filter((item): item is string => typeof item === "string") : []);
  const lost = needed
    .filter((feature) => !names.has(feature.id) && !(feature.builtOn && !names.has(feature.builtOn)))
    .map((feature) => feature.lost);
  return { current: lost.length === 0, lost };
}

/** The one line that tells the person the program is too old. What is lost goes in its own lines. */
export const TOO_OLD_TITLE = "The OpenBrowser program on this computer is older than this page.";

/** The same text as one sentence, for a place that has room for one line. */
export function tooOldMessage(report: FeatureReport): string {
  return `${TOO_OLD_TITLE} ${report.lost.slice(0, 3).join(" ")}`;
}
