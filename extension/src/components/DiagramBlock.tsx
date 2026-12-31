import { useId, useMemo } from "react";
import {
  DIAGRAM_LIMITS,
  parseDiagram,
  type DiagramEdge,
  type DiagramKind,
  type DiagramNode,
  type DiagramPie,
  type DiagramPieSlice,
  type DiagramSpec,
} from "../lib/diagrams";

const SOURCE_PREVIEW_CHARS = 4000;
const LABEL_LINE_CHARS = 22;
const LABEL_MAX_LINES = 4;

function wrapLabel(label: string, perLine = LABEL_LINE_CHARS, maxLines = LABEL_MAX_LINES): string[] {
  const words = label.split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const lines: string[] = [];
  let current = "";
  for (const word of words) {
    if (!current) {
      current = word;
    } else if (current.length + 1 + word.length <= perLine) {
      current = `${current} ${word}`;
    } else {
      lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);
  if (lines.length > maxLines) {
    const cut = lines.slice(0, maxLines);
    cut[maxLines - 1] = `${cut[maxLines - 1].slice(0, Math.max(1, perLine - 1))}…`;
    return cut;
  }
  return lines;
}

function labelLines(node: DiagramNode): string[] {
  const lines = node.label
    .split(/\n/)
    .flatMap((part) => wrapLabel(part.trim()));
  return lines.slice(0, LABEL_MAX_LINES);
}

function edgeLabelPosition(edge: DiagramEdge): { x: number; y: number; anchor: "start" | "middle" } {
  const vertical = Math.abs(edge.x2 - edge.x1) < 6;
  if (vertical) {
    return { x: Math.max(edge.x1, edge.x2) + 8, y: (edge.y1 + edge.y2) / 2, anchor: "start" };
  }
  return { x: (edge.x1 + edge.x2) / 2, y: (edge.y1 + edge.y2) / 2 - 6, anchor: "middle" };
}

function DiagramNodeShape({ node }: { node: DiagramNode }) {
  const cx = node.x + node.w / 2;
  const cy = node.y + node.h / 2;
  const style = {
    ...(node.fill ? { fill: node.fill } : {}),
    ...(node.stroke ? { stroke: node.stroke } : {}),
  };
  const lines = labelLines(node);
  const lineHeight = 14;
  const firstY = cy - ((lines.length - 1) * lineHeight) / 2;

  const label = lines.length ? (
    <text
      className={`rich-diagram-label${node.shape === "text" ? " rich-diagram-label-free" : ""}`}
      x={cx}
      y={firstY}
      textAnchor="middle"
      dominantBaseline="central"
      aria-hidden="true"
    >
      {lines.map((line, index) => (
        <tspan key={`${node.id}-line-${index}`} x={cx} dy={index === 0 ? 0 : lineHeight}>
          {line}
        </tspan>
      ))}
    </text>
  ) : null;

  const detail = (node.detail ?? []).slice(0, 12);
  const hasDetail = detail.length > 0 && node.shape !== "text" && node.shape !== "ellipse" && node.shape !== "diamond";
  const classHeader = hasDetail ? (
    <text
      className="rich-diagram-label rich-diagram-label-header"
      x={cx}
      y={node.y + 18}
      textAnchor="middle"
      dominantBaseline="central"
      aria-hidden="true"
    >
      {node.label.length > 30 ? `${node.label.slice(0, 29)}…` : node.label}
    </text>
  ) : null;
  const classDetail = hasDetail ? (
    <>
      <line
        className="rich-diagram-divider"
        x1={node.x}
        y1={node.y + 30}
        x2={node.x + node.w}
        y2={node.y + 30}
      />
      <text className="rich-diagram-detail" x={node.x + 10} y={node.y + 44} aria-hidden="true">
        {detail.map((line, index) => (
          <tspan key={`${node.id}-detail-${index}`} x={node.x + 10} dy={index === 0 ? 0 : 14}>
            {line.length > 40 ? `${line.slice(0, 39)}…` : line}
          </tspan>
        ))}
      </text>
    </>
  ) : null;

  if (node.shape === "text") {
    return (
      <g className="rich-diagram-node" data-node-id={node.id} data-node-shape="text">
        {label}
      </g>
    );
  }
  if (node.shape === "ellipse") {
    return (
      <g className="rich-diagram-node" data-node-id={node.id} data-node-shape="ellipse">
        <ellipse className="rich-diagram-shape" cx={cx} cy={cy} rx={node.w / 2} ry={node.h / 2} style={style} />
        {label}
      </g>
    );
  }
  if (node.shape === "diamond") {
    return (
      <g className="rich-diagram-node" data-node-id={node.id} data-node-shape="diamond">
        <polygon
          className="rich-diagram-shape"
          points={`${cx},${node.y} ${node.x + node.w},${cy} ${cx},${node.y + node.h} ${node.x},${cy}`}
          style={style}
        />
        {label}
      </g>
    );
  }
  return (
    <g className="rich-diagram-node" data-node-id={node.id} data-node-shape={node.shape}>
      <rect
        className="rich-diagram-shape"
        x={node.x}
        y={node.y}
        width={node.w}
        height={node.h}
        rx={node.shape === "round" ? 12 : 5}
        style={style}
      />
      {hasDetail ? (
        <>
          {classHeader}
          {classDetail}
        </>
      ) : (
        label
      )}
    </g>
  );
}

function piePoint(cx: number, cy: number, radius: number, angle: number): { x: number; y: number } {
  return { x: cx + radius * Math.cos(angle), y: cy + radius * Math.sin(angle) };
}

function pieSlicePath(pie: DiagramPie, slice: DiagramPieSlice): string {
  const span = slice.endAngle - slice.startAngle;
  if (span >= Math.PI * 2 - 1e-6) {
    const top = piePoint(pie.cx, pie.cy, pie.radius, -Math.PI / 2);
    const bottom = piePoint(pie.cx, pie.cy, pie.radius, Math.PI / 2);
    return `M ${pie.cx} ${pie.cy} L ${top.x} ${top.y} A ${pie.radius} ${pie.radius} 0 1 1 ${bottom.x} ${bottom.y} A ${pie.radius} ${pie.radius} 0 1 1 ${top.x} ${top.y} Z`;
  }
  const start = piePoint(pie.cx, pie.cy, pie.radius, slice.startAngle);
  const end = piePoint(pie.cx, pie.cy, pie.radius, slice.endAngle);
  const largeArc = span > Math.PI ? 1 : 0;
  return `M ${pie.cx} ${pie.cy} L ${start.x} ${start.y} A ${pie.radius} ${pie.radius} 0 ${largeArc} 1 ${end.x} ${end.y} Z`;
}

function formatPieNumber(value: number): string {
  return Number.isInteger(value) ? String(value) : String(Math.round(value * 100) / 100);
}

function DiagramPieChart({ pie }: { pie: DiagramPie }) {
  const labelX = pie.cx + pie.radius + 44;
  const valueX = 696;
  const rowHeight = 28;
  const firstRowY = Math.max(48, pie.cy - ((pie.slices.length - 1) * rowHeight) / 2);
  return (
    <g className="rich-diagram-pie" data-show-data={pie.showData ? "true" : "false"}>
      {pie.title ? (
        <text className="rich-diagram-pie-title" x={pie.cx} y={18} textAnchor="middle" aria-hidden="true">
          {pie.title.length > 48 ? `${pie.title.slice(0, 47)}…` : pie.title}
        </text>
      ) : null}
      <g className="rich-diagram-pie-slices">
        {pie.slices.map((slice, index) => {
          const span = slice.endAngle - slice.startAngle;
          const mid = (slice.startAngle + slice.endAngle) / 2;
          const labelPoint = piePoint(pie.cx, pie.cy, pie.radius * 0.62, mid);
          const showPercent = span >= Math.PI * 2 * 0.05;
          return (
            <g key={`pie-slice-${index}`} data-slice-index={index}>
              {span > 1e-6 ? (
                <path
                  className="rich-diagram-pie-slice"
                  d={pieSlicePath(pie, slice)}
                  fill={slice.color}
                  data-slice-label={slice.label}
                  data-slice-value={formatPieNumber(slice.value)}
                />
              ) : null}
              {showPercent ? (
                <text
                  className="rich-diagram-pie-percent"
                  x={labelPoint.x}
                  y={labelPoint.y}
                  textAnchor="middle"
                  dominantBaseline="central"
                  aria-hidden="true"
                >
                  {`${Math.round(slice.percent)}%`}
                </text>
              ) : null}
            </g>
          );
        })}
      </g>
      <g className="rich-diagram-pie-legend">
        {pie.slices.map((slice, index) => {
          const y = firstRowY + index * rowHeight;
          const detail = pie.showData
            ? `${slice.percent}% · ${formatPieNumber(slice.value)}`
            : `${slice.percent}%`;
          return (
            <g key={`pie-legend-${index}`} className="rich-diagram-pie-legend-row" data-slice-index={index}>
              <rect
                className="rich-diagram-pie-swatch"
                x={labelX}
                y={y - 8}
                width={12}
                height={12}
                rx={3}
                fill={slice.color}
              />
              <text className="rich-diagram-pie-legend-label" x={labelX + 20} y={y + 1} aria-hidden="true">
                {slice.label.length > 28 ? `${slice.label.slice(0, 27)}…` : slice.label}
              </text>
              <text className="rich-diagram-pie-legend-value" x={valueX} y={y + 1} textAnchor="end" aria-hidden="true">
                {detail}
              </text>
            </g>
          );
        })}
      </g>
    </g>
  );
}

function DiagramCanvas({ spec }: { spec: DiagramSpec }) {
  const idBase = useId().replace(/[^A-Za-z0-9_-]/g, "");
  const titleId = `diagram-title-${idBase}`;
  const descId = `diagram-desc-${idBase}`;
  const markerId = `diagram-arrow-${idBase}`;
  const markerIds = {
    arrow: markerId,
    triangle: `diagram-triangle-${idBase}`,
    diamond: `diagram-diamond-${idBase}`,
    filledDiamond: `diagram-filled-diamond-${idBase}`,
  } as const;
  const title = spec.pie
    ? `${spec.title}: ${spec.pie.slices.length} ${spec.pie.slices.length === 1 ? "slice" : "slices"}`
    : `${spec.title}: ${spec.nodes.length} nodes, ${spec.edges.length} edges`;
  const description = spec.pie
    ? `Pie chart rendered locally from a bounded ${spec.kind} source with no remote resources.`
    : `Diagram rendered locally from a bounded ${spec.kind} source with no remote resources.`;

  return (
    <svg
      className="rich-diagram-svg"
      viewBox={`0 0 ${spec.width} ${spec.height}`}
      role="img"
      aria-labelledby={`${titleId} ${descId}`}
      preserveAspectRatio="xMidYMin meet"
      data-testid="rich-diagram-svg"
    >
      <title id={titleId}>{title}</title>
      <desc id={descId}>{description}</desc>
      <defs>
        <marker
          id={markerId}
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="7"
          markerHeight="7"
          orient="auto-start-reverse"
        >
          <path className="rich-diagram-arrowhead" d="M 0 0 L 10 5 L 0 10 z" />
        </marker>
        <marker
          id={markerIds.triangle}
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="9"
          markerHeight="9"
          orient="auto-start-reverse"
        >
          <path className="rich-diagram-arrowhead rich-diagram-arrowhead-hollow" d="M 0 0 L 10 5 L 0 10 z" />
        </marker>
        <marker
          id={markerIds.diamond}
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="9"
          markerHeight="9"
          orient="auto-start-reverse"
        >
          <path className="rich-diagram-arrowhead rich-diagram-arrowhead-hollow" d="M 0 5 L 5 0 L 10 5 L 5 10 z" />
        </marker>
        <marker
          id={markerIds.filledDiamond}
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="9"
          markerHeight="9"
          orient="auto-start-reverse"
        >
          <path className="rich-diagram-arrowhead" d="M 0 5 L 5 0 L 10 5 L 5 10 z" />
        </marker>
      </defs>
      {spec.pie ? (
        <DiagramPieChart pie={spec.pie} />
      ) : (
        <>
          <g className="rich-diagram-edges">
            {spec.edges.map((edge) => {
              const label = edgeLabelPosition(edge);
              const marker = edge.marker ?? "arrow";
              return (
                <g key={edge.id} className="rich-diagram-edge-group" data-edge-id={edge.id}>
                  <line
                    className="rich-diagram-edge"
                    x1={edge.x1}
                    y1={edge.y1}
                    x2={edge.x2}
                    y2={edge.y2}
                    strokeDasharray={edge.dashed ? "6 4" : undefined}
                    markerEnd={marker === "none" ? undefined : `url(#${markerIds[marker]})`}
                  />
                  {edge.label ? (
                    <text
                      className="rich-diagram-edge-label"
                      x={label.x}
                      y={label.y}
                      textAnchor={label.anchor}
                      dominantBaseline="central"
                    >
                      {edge.label.length > 40 ? `${edge.label.slice(0, 39)}…` : edge.label}
                    </text>
                  ) : null}
                </g>
              );
            })}
          </g>
          <g className="rich-diagram-nodes">
            {spec.nodes.map((node) => (
              <DiagramNodeShape key={node.id} node={node} />
            ))}
          </g>
        </>
      )}
    </svg>
  );
}

export function DiagramBlock({ kind, source }: { kind: DiagramKind; source: string }) {
  const spec = useMemo(() => parseDiagram(kind, source), [kind, source]);
  const boundedSource =
    source.length > SOURCE_PREVIEW_CHARS
      ? `${source.slice(0, SOURCE_PREVIEW_CHARS)}\n… source truncated after ${SOURCE_PREVIEW_CHARS} of ${source.length} characters`
      : source;
  const kindLabel = kind === "drawio" ? "draw.io" : kind === "excalidraw" ? "Excalidraw" : "Mermaid";

  if (!spec) {
    return (
      <div
        className="rich-diagram rich-diagram-fallback"
        data-testid="rich-diagram-fallback"
        data-diagram-kind={kind}
        role="note"
      >
        <div className="rich-diagram-fallback-head">
          <span>Diagram could not be rendered. Showing the source.</span>
          <span className="rich-diagram-kind">{kindLabel}</span>
        </div>
        <pre className="rich-diagram-source-pre" tabIndex={0} aria-label={`${kindLabel} source`}>
          {boundedSource}
        </pre>
      </div>
    );
  }

  const oversized = source.length > DIAGRAM_LIMITS.sourceChars;
  return (
    <figure
      className="rich-diagram"
      data-testid="rich-diagram"
      data-diagram-kind={kind}
      data-diagram-nodes={spec.nodes.length}
      data-diagram-edges={spec.edges.length}
      data-diagram-slices={spec.pie ? spec.pie.slices.length : 0}
    >
      <figcaption className="rich-diagram-head">
        <span className="rich-diagram-kind">{kindLabel}</span>
        <span className="rich-diagram-meta">
          {spec.pie
            ? `${spec.pie.slices.length} ${spec.pie.slices.length === 1 ? "slice" : "slices"}`
            : `${spec.nodes.length} ${spec.nodes.length === 1 ? "node" : "nodes"} · ${spec.edges.length} ${
                spec.edges.length === 1 ? "edge" : "edges"
              }`}
        </span>
      </figcaption>
      <DiagramCanvas spec={spec} />
      <details className="rich-diagram-source">
        <summary>Source</summary>
        <pre className="rich-diagram-source-pre" tabIndex={0} aria-label={`${kindLabel} source`}>
          {boundedSource}
        </pre>
      </details>
      {oversized ? <span className="rich-diagram-note">Source preview is bounded.</span> : null}
    </figure>
  );
}
