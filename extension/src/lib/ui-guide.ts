import type { BlockKind } from "./ui-check";

export interface GuideExample {
  name: string;
  kind: BlockKind;
  source: string;
}

/** Every example is run through `checkBlock` by a test, so the guide cannot show a block the page cannot draw. */
export const UI_GUIDE_EXAMPLES: GuideExample[] = [
  { name: "mermaid", kind: "mermaid", source: 'flowchart LR\n  A["Load (all)"] --> B[Check]\n  B --> C[Save]' },
  {
    name: "drawio",
    kind: "drawio",
    source:
      '<mxfile><diagram name="Page 1"><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/><mxCell id="2" value="Start" vertex="1" parent="1"><mxGeometry x="0" y="0" width="80" height="40" as="geometry"/></mxCell></root></mxGraphModel></diagram></mxfile>',
  },
  {
    name: "excalidraw",
    kind: "excalidraw",
    source: '{"type":"excalidraw","elements":[{"id":"a","type":"rectangle","x":0,"y":0,"width":120,"height":60}]}',
  },
  {
    name: "chart bar",
    kind: "chart",
    source: '{"type":"bar","title":"Tabs by window","labels":["Work","Home"],"series":[{"name":"Open","values":[12,5]}],"unit":"tabs"}',
  },
  {
    name: "chart line",
    kind: "chart",
    source: '{"type":"line","title":"Builds a day","labels":["Mon","Tue","Wed"],"series":[{"name":"Passed","values":[4,6,5]},{"name":"Failed","values":[1,0,2]}]}',
  },
  {
    name: "ui cards",
    kind: "ui",
    source: '{"kind":"cards","title":"Summary","columns":2,"cards":[{"label":"Tabs","value":17,"tone":"info"},{"label":"Blocked","value":2,"tone":"warning","detail":"Sites you blocked"}]}',
  },
  { name: "ui checklist", kind: "ui", source: '{"kind":"checklist","title":"Before release","items":[{"label":"Tests pass","checked":true},{"label":"Write notes"}]}' },
  { name: "ui counter", kind: "ui", source: '{"kind":"counter","title":"Retries","label":"Retries","min":0,"max":10,"step":1,"value":3}' },
  { name: "ui slider", kind: "ui", source: '{"kind":"slider","title":"Speed","label":"Speed","min":0,"max":100,"step":5,"value":50,"unit":"%"}' },
  { name: "ui tabs", kind: "ui", source: '{"kind":"tabs","title":"Notes","tabs":[{"label":"Overview","text":"Plain **Markdown** text."},{"label":"Details","text":"More text."}]}' },
];

/** The diagram types of the drawing library. A test compares this list with the installed library. */
const DIAGRAM_TYPES =
  "flowchart, sequence, class, state, er, pie, gantt, gitGraph, mindmap, timeline, journey, xychart, quadrantChart, requirement, c4, sankey, block, packet, kanban, architecture, radar, treemap, info, agentflow, usecase, railroad, treeView, venn, cynefin, wardley, swimlane, ishikawa, eventmodeling";

const SECTIONS: { title: string; when: string; names: string[] }[] = [
  { title: "Diagram in text", when: "Steps, architecture, sequences, states, data models, plans, timelines, mind maps, shares.", names: ["mermaid"] },
  { title: "Diagram from a file", when: "A draw.io file or an Excalidraw file that already exists.", names: ["drawio", "excalidraw"] },
  { title: "Chart", when: "Numbers to compare or follow over time. One bar or line chart, 1 to 8 series, 1 to 64 labels.", names: ["chart bar", "chart line"] },
  { title: "Small interface", when: "A summary, a list to tick, a value to adjust, or short texts in tabs.", names: ["ui cards", "ui checklist", "ui counter", "ui slider", "ui tabs"] },
];

function buildGuide(): string {
  const lines: string[] = [
    "OpenBrowser draws these blocks in your final answer. Put each one in a fenced code block with the language shown. Never draw with text characters.",
    "",
    `Mermaid diagram types: ${DIAGRAM_TYPES}. Quote a label that holds brackets or punctuation: A["Load (all)"].`,
    "",
    "The chart and ui blocks are one JSON object each, with no comments, no trailing commas, no HTML and no scripts. Use only data that is in the conversation or in tool results.",
    "",
    "Before you send a block, call ui_check with its kind and its source. It answers with what is wrong and, for a diagram, the line. Fix it and check again.",
  ];
  for (const section of SECTIONS) {
    lines.push("", `## ${section.title}`, section.when);
    for (const name of section.names) {
      const example = UI_GUIDE_EXAMPLES.find((item) => item.name === name);
      if (!example) continue;
      lines.push("", "```" + example.kind, example.source, "```");
    }
  }
  return lines.join("\n");
}

export const UI_GUIDE = buildGuide();

export function uiGuideText(): string {
  return UI_GUIDE;
}
