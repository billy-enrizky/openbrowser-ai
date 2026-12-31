import { useId, useMemo } from "react";
import {
  DIAGRAM_LIMITS,
  DIAGRAM_PALETTE,
  GANTT_METRICS,
  GITGRAPH_METRICS,
  JOURNEY_METRICS,
  MINDMAP_METRICS,
  QUADRANT_COLORS,
  QUADRANT_METRICS,
  TIMELINE_METRICS,
  parseDiagram,
  type DiagramEdge,
  type DiagramGantt,
  type DiagramGanttTask,
  type DiagramGitGraph,
  type DiagramJourney,
  type DiagramJourneyStep,
  type DiagramMindmap,
  type DiagramKind,
  type DiagramNode,
  type DiagramPie,
  type DiagramPieSlice,
  type DiagramQuadrant,
  type DiagramSpec,
  type DiagramTimeline,
  type DiagramTimelinePeriod,
  type DiagramXYChart,
  type DiagramXYSeries,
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

function roundXY(value: number): number {
  return Math.round(value * 100) / 100;
}

function formatXYNumber(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `${roundXY(value / 1_000_000)}M`;
  if (abs >= 10_000) return `${roundXY(value / 1_000)}K`;
  return String(roundXY(value));
}

function shortXYLabel(value: string): string {
  return value.length > 14 ? `${value.slice(0, 13)}…` : value;
}

function shortXYAxisLabel(value: string): string {
  return value.length > 28 ? `${value.slice(0, 27)}…` : value;
}

function DiagramXYChartView({ chart, width, height }: { chart: DiagramXYChart; width: number; height: number }) {
  const top = chart.title ? 42 : 24;
  const margin = { left: 58, right: 24, top, bottom: 46 };
  const plotWidth = Math.max(40, width - margin.left - margin.right);
  const plotHeight = Math.max(40, height - margin.top - margin.bottom);
  const categoryCount = Math.max(chart.categories.length, 1);
  const band = (chart.horizontal ? plotHeight : plotWidth) / categoryCount;
  const range = chart.max - chart.min;
  const clampValue = (value: number) => Math.min(chart.max, Math.max(chart.min, value));
  const valueToX = (value: number) => margin.left + plotWidth * ((clampValue(value) - chart.min) / range);
  const valueToY = (value: number) => margin.top + plotHeight * (1 - (clampValue(value) - chart.min) / range);
  const categoryCenter = (index: number) =>
    chart.horizontal ? margin.top + band * (index + 0.5) : margin.left + band * (index + 0.5);
  const baseline = clampValue(0);
  const ticks = Array.from({ length: 5 }, (_, index) => chart.min + (range * index) / 4);
  const barSeries = chart.series.filter((item) => item.kind === "bar");
  const barGroupSize = Math.max(1, barSeries.length);
  const labelEvery = Math.max(1, Math.ceil(categoryCount / 10));
  const perCategoryBarColor = barSeries.length === 1 && chart.series.length === 1;
  const pointCount = chart.series.reduce((sum, item) => sum + item.values.length, 0);
  const legendOffsets: number[] = [];
  let legendWidth = 0;
  if (chart.series.length > 1) {
    for (const series of chart.series) {
      legendOffsets.push(legendWidth);
      legendWidth += 26 + series.name.length * 6.4;
    }
  }

  const seriesPath = (series: DiagramXYSeries): string => {
    let path = "";
    let started = false;
    series.values.forEach((value, index) => {
      if (index >= chart.categories.length) {
        started = false;
        return;
      }
      const x = chart.horizontal ? valueToX(value) : categoryCenter(index);
      const y = chart.horizontal ? categoryCenter(index) : valueToY(value);
      path += `${started ? "L" : "M"} ${roundXY(x)} ${roundXY(y)} `;
      started = true;
    });
    return path.trim();
  };

  return (
    <g
      className="rich-diagram-xy"
      data-xy-horizontal={chart.horizontal ? "true" : "false"}
      data-xy-points={pointCount}
      data-xy-series={chart.series.length}
    >
      {chart.title ? (
        <text className="rich-diagram-xy-title" x={width / 2} y={18} textAnchor="middle" aria-hidden="true">
          {chart.title.length > 56 ? `${chart.title.slice(0, 55)}…` : chart.title}
        </text>
      ) : null}
      {chart.series.length > 1 ? (
        <g className="rich-diagram-xy-legend" transform={`translate(${Math.max(margin.left, width - margin.right - legendWidth)} ${chart.title ? 28 : 10})`}>
          {chart.series.map((series, index) => (
            <g key={`xy-legend-${index}`} transform={`translate(${legendOffsets[index]} 0)`}>
              <rect className="rich-diagram-xy-swatch" x={0} y={0} width={10} height={10} rx={2} fill={series.color} />
              <text className="rich-diagram-xy-legend-label" x={15} y={5} dominantBaseline="central" aria-hidden="true">
                {series.name}
              </text>
            </g>
          ))}
        </g>
      ) : null}
      <g className="rich-diagram-xy-grid">
        {ticks.map((tick, index) => {
          const x = chart.horizontal ? valueToX(tick) : margin.left;
          const y = chart.horizontal ? margin.top : valueToY(tick);
          return (
            <g key={`xy-tick-${index}`}>
              <line
                className="rich-diagram-xy-gridline"
                x1={x}
                y1={y}
                x2={chart.horizontal ? x : margin.left + plotWidth}
                y2={chart.horizontal ? margin.top + plotHeight : y}
              />
              <text
                className="rich-diagram-xy-tick"
                x={chart.horizontal ? x : margin.left - 8}
                y={chart.horizontal ? height - margin.bottom + 16 : y}
                textAnchor={chart.horizontal ? "middle" : "end"}
                dominantBaseline="central"
                aria-hidden="true"
              >
                {formatXYNumber(tick)}
              </text>
            </g>
          );
        })}
      </g>
      <g className="rich-diagram-xy-bars">
        {chart.categories.map((category, categoryIndex) => {
          if (categoryIndex % labelEvery !== 0) return null;
          return (
            <text
              key={`xy-category-${categoryIndex}`}
              className="rich-diagram-xy-label"
              x={chart.horizontal ? margin.left - 8 : categoryCenter(categoryIndex)}
              y={chart.horizontal ? categoryCenter(categoryIndex) : height - margin.bottom + 18}
              textAnchor={chart.horizontal ? "end" : "middle"}
              dominantBaseline="central"
              aria-hidden="true"
            >
              {shortXYLabel(category)}
            </text>
          );
        })}
        {barSeries.map((series, seriesIndex) => {
          const groupExtent = band * 0.68;
          const slotExtent = groupExtent / barGroupSize;
          const slotThickness = Math.max(2, slotExtent - 1.5);
          return (
            <g key={`xy-bar-series-${seriesIndex}`} className="rich-diagram-xy-bar-series">
              {series.values.map((value, categoryIndex) => {
                if (categoryIndex >= chart.categories.length) return null;
                const color = perCategoryBarColor
                  ? DIAGRAM_PALETTE[categoryIndex % DIAGRAM_PALETTE.length]
                  : series.color;
                const groupStart = categoryCenter(categoryIndex) - groupExtent / 2;
                const slotStart = groupStart + seriesIndex * slotExtent + (slotExtent - slotThickness) / 2;
                if (chart.horizontal) {
                  const start = valueToX(baseline);
                  const end = valueToX(value);
                  return (
                    <rect
                      key={`xy-bar-${seriesIndex}-${categoryIndex}`}
                      className="rich-diagram-xy-bar"
                      x={Math.min(start, end)}
                      y={slotStart}
                      width={Math.max(1, Math.abs(end - start))}
                      height={slotThickness}
                      rx={2}
                      fill={color}
                      data-category={chart.categories[categoryIndex]}
                      data-value={roundXY(value)}
                    />
                  );
                }
                const start = valueToY(baseline);
                const end = valueToY(value);
                return (
                  <rect
                    key={`xy-bar-${seriesIndex}-${categoryIndex}`}
                    className="rich-diagram-xy-bar"
                    x={slotStart}
                    y={Math.min(start, end)}
                    width={slotThickness}
                    height={Math.max(1, Math.abs(end - start))}
                    rx={2}
                    fill={color}
                    data-category={chart.categories[categoryIndex]}
                    data-value={roundXY(value)}
                  />
                );
              })}
            </g>
          );
        })}
      </g>
      <g className="rich-diagram-xy-lines">
        {chart.series
          .filter((series) => series.kind === "line")
          .map((series, seriesIndex) => (
            <g key={`xy-line-series-${seriesIndex}`} className="rich-diagram-xy-line-series">
              <path className="rich-diagram-xy-line" d={seriesPath(series)} fill="none" stroke={series.color} />
              {series.values.map((value, categoryIndex) => {
                if (categoryIndex >= chart.categories.length) return null;
                const x = chart.horizontal ? valueToX(value) : categoryCenter(categoryIndex);
                const y = chart.horizontal ? categoryCenter(categoryIndex) : valueToY(value);
                return (
                  <circle
                    key={`xy-point-${seriesIndex}-${categoryIndex}`}
                    className="rich-diagram-xy-point"
                    cx={roundXY(x)}
                    cy={roundXY(y)}
                    r={4}
                    fill={series.color}
                    data-category={chart.categories[categoryIndex]}
                    data-value={roundXY(value)}
                  />
                );
              })}
            </g>
          ))}
      </g>
      {chart.horizontal ? (
        <>
          {chart.xLabel ? (
            <text
              className="rich-diagram-xy-axis-label"
              transform={`translate(14 ${margin.top + plotHeight / 2}) rotate(-90)`}
              textAnchor="middle"
              aria-hidden="true"
            >
              {shortXYAxisLabel(chart.xLabel)}
            </text>
          ) : null}
          {chart.yLabel ? (
            <text
              className="rich-diagram-xy-axis-label"
              x={margin.left + plotWidth / 2}
              y={height - 6}
              textAnchor="middle"
              aria-hidden="true"
            >
              {shortXYAxisLabel(chart.yLabel)}
            </text>
          ) : null}
        </>
      ) : (
        <>
          {chart.xLabel ? (
            <text
              className="rich-diagram-xy-axis-label"
              x={margin.left + plotWidth / 2}
              y={height - 6}
              textAnchor="middle"
              aria-hidden="true"
            >
              {shortXYAxisLabel(chart.xLabel)}
            </text>
          ) : null}
          {chart.yLabel ? (
            <text
              className="rich-diagram-xy-axis-label"
              transform={`translate(14 ${margin.top + plotHeight / 2}) rotate(-90)`}
              textAnchor="middle"
              aria-hidden="true"
            >
              {shortXYAxisLabel(chart.yLabel)}
            </text>
          ) : null}
        </>
      )}
    </g>
  );
}

const GANTT_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function shortGanttLabel(value: string): string {
  return value.length > 28 ? `${value.slice(0, 27)}…` : value;
}

function formatGanttDay(day: number, span: number): string {
  const date = new Date(day * 86400000);
  const month = GANTT_MONTHS[date.getUTCMonth()] ?? "Jan";
  if (span > 400) return `${date.getUTCFullYear()}-${String(date.getUTCMonth() + 1).padStart(2, "0")}`;
  return `${month} ${date.getUTCDate()}`;
}

function ganttTickStep(span: number): number {
  const target = span / 5;
  const steps = [1, 2, 3, 5, 7, 14, 30, 60, 90, 180, 365, 730, 1825];
  for (const step of steps) if (step >= target) return step;
  return 3650;
}

function DiagramGanttView({ chart, width, height }: { chart: DiagramGantt; width: number; height: number }) {
  const { labelWidth, padRight, top, rowHeight, sectionHeight, axisHeight, barHeight } = GANTT_METRICS;
  const plotLeft = labelWidth;
  const plotRight = Math.max(plotLeft + 40, width - padRight);
  const plotWidth = plotRight - plotLeft;
  const axisTop = height - axisHeight;
  const span = Math.max(chart.span, 1);
  const xFor = (offset: number) =>
    plotLeft + (Math.min(span, Math.max(0, offset)) / span) * plotWidth;

  const groups = (chart.sections.length > 0 ? chart.sections : [""])
    .map((section) => ({ name: section, tasks: chart.tasks.filter((task) => task.section === section) }))
    .filter((group) => group.tasks.length > 0);
  const showHeaders = groups.some((group) => group.name.length > 0);

  const step = ganttTickStep(span);
  const ticks: number[] = [];
  for (let offset = 0; offset <= span + 0.001; offset += step) ticks.push(offset);
  const lastTick = ticks[ticks.length - 1] ?? 0;
  if (span - lastTick >= step * 0.45) ticks.push(span);

  type GanttRow =
    | { kind: "section"; name: string; y: number }
    | { kind: "task"; task: DiagramGanttTask; y: number };
  const rows: GanttRow[] = [];
  let cursor = top;
  for (const group of groups) {
    if (showHeaders) {
      rows.push({ kind: "section", name: group.name, y: cursor });
      cursor += sectionHeight;
    }
    for (const task of group.tasks) {
      rows.push({ kind: "task", task, y: cursor });
      cursor += rowHeight;
    }
  }

  return (
    <g
      className="rich-diagram-gantt"
      data-gantt-tasks={chart.tasks.length}
      data-gantt-sections={chart.sections.length}
      data-gantt-span={Math.round(span * 100) / 100}
    >
      {chart.title ? (
        <text className="rich-diagram-gantt-title" x={width / 2} y={18} textAnchor="middle" aria-hidden="true">
          {chart.title.length > 64 ? `${chart.title.slice(0, 63)}…` : chart.title}
        </text>
      ) : null}
      <g className="rich-diagram-gantt-grid">
        {ticks.map((tick, index) => {
          const x = roundXY(xFor(tick));
          return (
            <g key={`gantt-tick-${index}`}>
              <line className="rich-diagram-gantt-gridline" x1={x} y1={top - 6} x2={x} y2={axisTop} />
              <text
                className="rich-diagram-gantt-tick"
                x={x}
                y={axisTop + 16}
                textAnchor={index === 0 ? "start" : index === ticks.length - 1 ? "end" : "middle"}
                aria-hidden="true"
              >
                {formatGanttDay(chart.startDay + tick, span)}
              </text>
            </g>
          );
        })}
      </g>
      <line className="rich-diagram-gantt-separator" x1={plotLeft} y1={top - 6} x2={plotLeft} y2={axisTop} />
      <line className="rich-diagram-gantt-axis" x1={plotLeft} y1={axisTop} x2={plotRight} y2={axisTop} />
      <g className="rich-diagram-gantt-rows">
        {rows.map((row, index) => {
          if (row.kind === "section") {
            return (
              <text
                key={`gantt-section-${index}`}
                className="rich-diagram-gantt-section"
                x={12}
                y={row.y + sectionHeight / 2}
                dominantBaseline="central"
                aria-hidden="true"
              >
                {shortGanttLabel(row.name)}
              </text>
            );
          }
          const { task } = row;
          const centerY = row.y + rowHeight / 2;
          const startX = roundXY(xFor(task.start));
          const endX = roundXY(xFor(task.end));
          const label = (
            <text className="rich-diagram-gantt-label" x={12} y={centerY} dominantBaseline="central" aria-hidden="true">
              {shortGanttLabel(task.name)}
            </text>
          );
          if (task.milestone) {
            const size = 6;
            return (
              <g
                key={`gantt-task-${task.id}`}
                className="rich-diagram-gantt-row"
                data-task-id={task.id}
                data-status={task.status}
              >
                {label}
                <path
                  className="rich-diagram-gantt-milestone"
                  d={`M ${startX} ${centerY - size} L ${startX + size} ${centerY} L ${startX} ${centerY + size} L ${startX - size} ${centerY} Z`}
                  fill={task.color}
                >
                  <title>{`${task.name} (milestone)`}</title>
                </path>
              </g>
            );
          }
          const barX = startX;
          const barWidth = Math.max(2, roundXY(endX - startX));
          const barY = roundXY(centerY - barHeight / 2);
          return (
            <g
              key={`gantt-task-${task.id}`}
              className="rich-diagram-gantt-row"
              data-task-id={task.id}
              data-status={task.status}
            >
              {label}
              <rect
                className="rich-diagram-gantt-bar"
                x={barX}
                y={barY}
                width={barWidth}
                height={barHeight}
                rx={3}
                fill={task.color}
              >
                <title>{`${task.name}: ${formatGanttDay(chart.startDay + task.start, span)} to ${formatGanttDay(chart.startDay + task.end, span)}`}</title>
              </rect>
            </g>
          );
        })}
      </g>
    </g>
  );
}

function shortTimelineLabel(value: string, max: number): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

function DiagramTimelineView({
  timeline,
  width,
  height,
}: {
  timeline: DiagramTimeline;
  width: number;
  height: number;
}) {
  const { top, bottom, axisX, labelGap, eventIndent, eventLineHeight, periodGap, sectionHeight } = TIMELINE_METRICS;
  const groups = (timeline.sections.length > 0 ? timeline.sections : [""])
    .map((section) => ({
      name: section,
      periods: timeline.periods.filter((period) => period.section === section),
    }))
    .filter((group) => group.periods.length > 0);
  const showHeaders = groups.some((group) => group.name.length > 0);
  const totalEvents = timeline.periods.reduce((sum, period) => sum + period.events.length, 0);

  type TimelineRow =
    | { kind: "section"; name: string; y: number }
    | { kind: "period"; period: DiagramTimelinePeriod; index: number; y: number };

  const rows: TimelineRow[] = [];
  let cursor = top;
  let periodIndex = 0;
  for (const group of groups) {
    if (showHeaders) {
      rows.push({ kind: "section", name: group.name, y: cursor });
      cursor += sectionHeight;
    }
    for (const period of group.periods) {
      rows.push({ kind: "period", period, index: periodIndex, y: cursor });
      periodIndex += 1;
      cursor += Math.max(1, period.events.length) * eventLineHeight + periodGap;
    }
  }

  return (
    <g
      className="rich-diagram-timeline"
      data-timeline-periods={timeline.periods.length}
      data-timeline-events={totalEvents}
      data-timeline-sections={timeline.sections.length}
    >
      {timeline.title ? (
        <text className="rich-diagram-timeline-title" x={width / 2} y={18} textAnchor="middle" aria-hidden="true">
          {shortTimelineLabel(timeline.title, 64)}
        </text>
      ) : null}
      <line
        className="rich-diagram-timeline-axis"
        x1={axisX}
        y1={top - 8}
        x2={axisX}
        y2={height - bottom + 4}
      />
      <g className="rich-diagram-timeline-rows">
        {rows.map((row) => {
          if (row.kind === "section") {
            return (
              <text
                key={`timeline-section-${row.name}`}
                className="rich-diagram-timeline-section"
                x={12}
                y={row.y + sectionHeight / 2}
                dominantBaseline="central"
                aria-hidden="true"
              >
                {shortTimelineLabel(row.name, 48)}
              </text>
            );
          }
          const { period, index } = row;
          const centerY = row.y + eventLineHeight / 2;
          return (
            <g
              key={`timeline-period-${index}`}
              className="rich-diagram-timeline-row"
              data-period-index={index}
              data-period-label={period.label}
            >
              <circle className="rich-diagram-timeline-marker" cx={axisX} cy={centerY} r={5} fill={period.color}>
                <title>{`${period.label}: ${period.events.join(", ")}`}</title>
              </circle>
              <text
                className="rich-diagram-timeline-label"
                x={axisX - labelGap}
                y={centerY}
                textAnchor="end"
                dominantBaseline="central"
                fill={period.color}
              >
                {shortTimelineLabel(period.label, 14)}
              </text>
              <line
                className="rich-diagram-timeline-connector"
                x1={axisX + 6}
                y1={centerY}
                x2={axisX + eventIndent - 4}
                y2={centerY}
                stroke={period.color}
              />
              {period.events.map((event, eventIndex) => {
                const eventY = centerY + eventIndex * eventLineHeight;
                return (
                  <g key={`timeline-event-${index}-${eventIndex}`} className="rich-diagram-timeline-event-row">
                    <circle
                      className="rich-diagram-timeline-dot"
                      cx={axisX + eventIndent + 3}
                      cy={eventY}
                      r={2.4}
                      fill={period.color}
                    />
                    <text
                      className="rich-diagram-timeline-event"
                      x={axisX + eventIndent + 12}
                      y={eventY}
                      dominantBaseline="central"
                    >
                      {shortTimelineLabel(event, 84)}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
      </g>
    </g>
  );
}

function shortJourneyLabel(value: string, max: number): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

function DiagramJourneyView({
  journey,
  width,
  height,
}: {
  journey: DiagramJourney;
  width: number;
  height: number;
}) {
  const { top, bottom, labelX, labelWidth, plotX, plotWidth, actorX, sectionHeight, rowHeight, dotRadius } =
    JOURNEY_METRICS;
  const groups = (journey.sections.length > 0 ? journey.sections : [""])
    .map((section) => ({
      name: section,
      steps: journey.steps.filter((step) => step.section === section),
    }))
    .filter((group) => group.steps.length > 0);
  const showHeaders = groups.some((group) => group.name.length > 0);
  const scoreX = (score: number) => plotX + ((score - 1) / 4) * plotWidth;

  type JourneyRow =
    | { kind: "section"; name: string; y: number }
    | { kind: "step"; step: DiagramJourneyStep; index: number; y: number };

  const rows: JourneyRow[] = [];
  let cursor = top;
  let stepIndex = 0;
  for (const group of groups) {
    if (showHeaders) {
      rows.push({ kind: "section", name: group.name, y: cursor });
      cursor += sectionHeight;
    }
    for (const step of group.steps) {
      rows.push({ kind: "step", step, index: stepIndex, y: cursor });
      stepIndex += 1;
      cursor += rowHeight;
    }
  }

  const points = rows
    .filter((row): row is Extract<JourneyRow, { kind: "step" }> => row.kind === "step")
    .map((row) => `${scoreX(row.step.score)},${row.y + rowHeight / 2}`)
    .join(" ");

  return (
    <g
      className="rich-diagram-journey"
      data-journey-steps={journey.steps.length}
      data-journey-sections={journey.sections.length}
      data-journey-actors={journey.actors.length}
    >
      {journey.title ? (
        <text className="rich-diagram-journey-title" x={width / 2} y={18} textAnchor="middle" aria-hidden="true">
          {shortJourneyLabel(journey.title, 64)}
        </text>
      ) : null}
      {[1, 2, 3, 4, 5].map((score) => (
        <g key={`journey-axis-${score}`} className="rich-diagram-journey-axis-tick">
          <line
            className="rich-diagram-journey-grid"
            x1={scoreX(score)}
            y1={top - 8}
            x2={scoreX(score)}
            y2={height - bottom}
          />
          <text
            className="rich-diagram-journey-score"
            x={scoreX(score)}
            y={top - 14}
            textAnchor="middle"
            aria-hidden="true"
          >
            {score}
          </text>
        </g>
      ))}
      <polyline className="rich-diagram-journey-line" points={points} />
      <g className="rich-diagram-journey-rows">
        {rows.map((row) => {
          if (row.kind === "section") {
            return (
              <g key={`journey-section-${row.name}`} className="rich-diagram-journey-section-row">
                <rect
                  className="rich-diagram-journey-section-band"
                  x={8}
                  y={row.y}
                  width={width - 16}
                  height={sectionHeight - 4}
                  rx={6}
                />
                <text
                  className="rich-diagram-journey-section"
                  x={18}
                  y={row.y + (sectionHeight - 4) / 2}
                  dominantBaseline="central"
                  aria-hidden="true"
                >
                  {shortJourneyLabel(row.name, 48)}
                </text>
              </g>
            );
          }
          const { step, index } = row;
          const centerY = row.y + rowHeight / 2;
          const labelLines = wrapLabel(step.label, 26, 2);
          return (
            <g
              key={`journey-step-${index}`}
              className="rich-diagram-journey-step"
              data-step-index={index}
              data-step-score={step.score}
            >
              {labelLines.map((textLine, lineIndex) => (
                <text
                  key={`journey-step-label-${index}-${lineIndex}`}
                  className="rich-diagram-journey-label"
                  x={labelX}
                  y={centerY + (lineIndex - (labelLines.length - 1) / 2) * 14}
                  dominantBaseline="central"
                >
                  {textLine}
                </text>
              ))}
              <line
                className="rich-diagram-journey-stem"
                x1={labelX + labelWidth}
                y1={centerY}
                x2={scoreX(step.score) - dotRadius - 2}
                y2={centerY}
                stroke={step.color}
              />
              <circle
                className="rich-diagram-journey-dot"
                cx={scoreX(step.score)}
                cy={centerY}
                r={dotRadius}
                fill={step.color}
              >
                <title>{`${step.label}: ${step.score}/5 (${step.actors.join(", ")})`}</title>
              </circle>
              <text className="rich-diagram-journey-actor" x={actorX} y={centerY} dominantBaseline="central">
                {shortJourneyLabel(step.actors.join(", "), 28)}
              </text>
            </g>
          );
        })}
      </g>
    </g>
  );
}

function shortQuadrantLabel(value: string, max: number): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

function DiagramQuadrantView({
  quadrant,
  width,
  height,
}: {
  quadrant: DiagramQuadrant;
  width: number;
  height: number;
}) {
  const { top, bottom, left, plotWidth, plotHeight, pointRadius } = QUADRANT_METRICS;
  const plotRight = left + plotWidth;
  const plotBottom = height - bottom;
  const midX = left + plotWidth / 2;
  const midY = top + plotHeight / 2;
  const labelCount = quadrant.quadrants.filter(Boolean).length;
  const cells = [
    {
      number: 2 as const,
      x: left,
      y: top,
      color: QUADRANT_COLORS[1],
      labelX: left + 10,
      labelY: top + 18,
      anchor: "start" as const,
    },
    {
      number: 1 as const,
      x: midX,
      y: top,
      color: QUADRANT_COLORS[0],
      labelX: plotRight - 10,
      labelY: top + 18,
      anchor: "end" as const,
    },
    {
      number: 3 as const,
      x: left,
      y: midY,
      color: QUADRANT_COLORS[2],
      labelX: left + 10,
      labelY: plotBottom - 18,
      anchor: "start" as const,
    },
    {
      number: 4 as const,
      x: midX,
      y: midY,
      color: QUADRANT_COLORS[3],
      labelX: plotRight - 10,
      labelY: plotBottom - 18,
      anchor: "end" as const,
    },
  ];

  return (
    <g
      className="rich-diagram-quadrant"
      data-quadrant-points={quadrant.points.length}
      data-quadrant-quadrants={labelCount}
    >
      {quadrant.title ? (
        <text className="rich-diagram-quadrant-title" x={width / 2} y={20} textAnchor="middle" aria-hidden="true">
          {shortQuadrantLabel(quadrant.title, 70)}
        </text>
      ) : null}
      <g className="rich-diagram-quadrant-cells">
        {cells.map((cell) => (
          <rect
            key={`quadrant-cell-${cell.number}`}
            className="rich-diagram-quadrant-cell"
            data-quadrant={cell.number}
            x={cell.x}
            y={cell.y}
            width={plotWidth / 2}
            height={plotHeight / 2}
            fill={cell.color}
          />
        ))}
      </g>
      <line className="rich-diagram-quadrant-axis" x1={left} y1={top} x2={left} y2={plotBottom} />
      <line className="rich-diagram-quadrant-axis" x1={left} y1={plotBottom} x2={plotRight} y2={plotBottom} />
      <line className="rich-diagram-quadrant-grid" x1={midX} y1={top} x2={midX} y2={plotBottom} />
      <line className="rich-diagram-quadrant-grid" x1={left} y1={midY} x2={plotRight} y2={midY} />
      {quadrant.xLow ? (
        <text
          className="rich-diagram-quadrant-axis-label"
          x={left}
          y={plotBottom + 24}
          textAnchor="start"
          aria-hidden="true"
        >
          {shortQuadrantLabel(quadrant.xLow, 42)}
        </text>
      ) : null}
      {quadrant.xHigh ? (
        <text
          className="rich-diagram-quadrant-axis-label"
          x={plotRight}
          y={plotBottom + 24}
          textAnchor="end"
          aria-hidden="true"
        >
          {shortQuadrantLabel(quadrant.xHigh, 42)}
        </text>
      ) : null}
      {quadrant.yLow ? (
        <text
          className="rich-diagram-quadrant-axis-label"
          x={left - 12}
          y={plotBottom}
          textAnchor="end"
          dominantBaseline="central"
          aria-hidden="true"
        >
          {shortQuadrantLabel(quadrant.yLow, 18)}
        </text>
      ) : null}
      {quadrant.yHigh ? (
        <text
          className="rich-diagram-quadrant-axis-label"
          x={left - 12}
          y={top}
          textAnchor="end"
          dominantBaseline="central"
          aria-hidden="true"
        >
          {shortQuadrantLabel(quadrant.yHigh, 18)}
        </text>
      ) : null}
      {cells.map((cell) => {
        const label = quadrant.quadrants[cell.number - 1];
        if (!label) return null;
        const lines = wrapLabel(label, 22, 2);
        return (
          <text
            key={`quadrant-label-${cell.number}`}
            className="rich-diagram-quadrant-label"
            data-quadrant={cell.number}
            x={cell.labelX}
            y={cell.labelY}
            textAnchor={cell.anchor}
            aria-hidden="true"
          >
            {lines.map((textLine, index) => (
              <tspan key={`quadrant-label-${cell.number}-${index}`} x={cell.labelX} dy={index === 0 ? 0 : 14}>
                {textLine}
              </tspan>
            ))}
          </text>
        );
      })}
      <g className="rich-diagram-quadrant-points">
        {quadrant.points.map((point, index) => {
          const px = left + point.x * plotWidth;
          const py = top + (1 - point.y) * plotHeight;
          const onRight = point.x > 0.62;
          const anchor = onRight ? "end" : "start";
          const labelX = px + (onRight ? -8 : 8);
          return (
            <g
              key={`quadrant-point-${index}`}
              className="rich-diagram-quadrant-point-group"
              data-quadrant={point.quadrant}
            >
              <circle className="rich-diagram-quadrant-point" cx={px} cy={py} r={pointRadius} fill={point.color}>
                <title>{`${point.label}: (${point.x.toFixed(2)}, ${point.y.toFixed(2)}) Q${point.quadrant}`}</title>
              </circle>
              <text
                className="rich-diagram-quadrant-point-label"
                x={labelX}
                y={py}
                textAnchor={anchor}
                dominantBaseline="central"
                aria-hidden="true"
              >
                {shortQuadrantLabel(point.label, 24)}
              </text>
            </g>
          );
        })}
      </g>
    </g>
  );
}

function shortGitGraphLabel(value: string, max: number): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

function DiagramGitGraphView({ graph, width }: { graph: DiagramGitGraph; width: number }) {
  const { left, top, laneHeight, dotRadius, right } = GITGRAPH_METRICS;
  const laneY = (lane: number) => top + lane * laneHeight + laneHeight / 2;
  const commitX = (index: number) => left + index * graph.columnWidth + graph.columnWidth / 2;
  const colorByBranch = new Map(graph.branches.map((branch) => [branch.name, branch.color]));
  const branchColor = (name: string) => colorByBranch.get(name) ?? DIAGRAM_PALETTE[0];

  return (
    <g
      className="rich-diagram-gitgraph"
      data-gitgraph-commits={graph.commits.length}
      data-gitgraph-branches={graph.branches.length}
    >
      {graph.title ? (
        <text className="rich-diagram-gitgraph-title" x={width / 2} y={20} textAnchor="middle" aria-hidden="true">
          {shortGitGraphLabel(graph.title, 70)}
        </text>
      ) : null}
      <g className="rich-diagram-gitgraph-lanes">
        {graph.branches.map((branch) => (
          <line
            key={`gitgraph-lane-${branch.name}`}
            className="rich-diagram-gitgraph-lane"
            x1={left - 8}
            y1={laneY(branch.lane)}
            x2={width - right}
            y2={laneY(branch.lane)}
            stroke={branch.color}
          />
        ))}
      </g>
      <g className="rich-diagram-gitgraph-branch-labels">
        {graph.branches.map((branch) => (
          <text
            key={`gitgraph-branch-${branch.name}`}
            className="rich-diagram-gitgraph-branch"
            x={left - 14}
            y={laneY(branch.lane)}
            textAnchor="end"
            dominantBaseline="central"
            aria-hidden="true"
          >
            {shortGitGraphLabel(branch.name, 16)}
          </text>
        ))}
      </g>
      <g className="rich-diagram-gitgraph-edges">
        {graph.commits.map((commit) => (
          <g key={`gitgraph-links-${commit.index}`}>
            {commit.parent !== null ? (
              <line
                className="rich-diagram-gitgraph-edge"
                x1={commitX(graph.commits[commit.parent].index)}
                y1={laneY(graph.commits[commit.parent].lane)}
                x2={commitX(commit.index)}
                y2={laneY(commit.lane)}
                stroke={branchColor(commit.branch)}
              />
            ) : null}
            {commit.mergeParent !== null ? (
              <line
                className="rich-diagram-gitgraph-merge"
                x1={commitX(graph.commits[commit.mergeParent].index)}
                y1={laneY(graph.commits[commit.mergeParent].lane)}
                x2={commitX(commit.index)}
                y2={laneY(commit.lane)}
                stroke={branchColor(graph.commits[commit.mergeParent].branch)}
              />
            ) : null}
          </g>
        ))}
      </g>
      <g className="rich-diagram-gitgraph-commits">
        {graph.commits.map((commit) => {
          const color = branchColor(commit.branch);
          const cx = commitX(commit.index);
          const cy = laneY(commit.lane);
          return (
            <g
              key={`gitgraph-commit-${commit.index}`}
              className="rich-diagram-gitgraph-commit-group"
              data-branch={commit.branch}
            >
              {commit.type === "highlight" ? (
                <circle className="rich-diagram-gitgraph-ring" cx={cx} cy={cy} r={dotRadius + 4} stroke={color} />
              ) : null}
              <circle
                className={`rich-diagram-gitgraph-commit rich-diagram-gitgraph-commit-${commit.type}`}
                cx={cx}
                cy={cy}
                r={dotRadius}
                fill={commit.type === "reverse" ? "var(--surface)" : color}
                stroke={color}
              >
                <title>{`${commit.id}: ${commit.branch}${commit.tag ? ` (${commit.tag})` : ""}`}</title>
              </circle>
              <text
                className="rich-diagram-gitgraph-label"
                x={cx}
                y={cy + dotRadius + 13}
                textAnchor="middle"
                aria-hidden="true"
              >
                {shortGitGraphLabel(commit.id, 14)}
              </text>
              {commit.tag ? (
                <text
                  className="rich-diagram-gitgraph-tag"
                  x={cx}
                  y={cy - dotRadius - 9}
                  textAnchor="middle"
                  aria-hidden="true"
                >
                  {shortGitGraphLabel(commit.tag, 14)}
                </text>
              ) : null}
            </g>
          );
        })}
      </g>
    </g>
  );
}

function shortMindmapLabel(value: string, max: number): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

function DiagramMindmapView({ mindmap }: { mindmap: DiagramMindmap }) {
  const { nodeWidth, nodeHeight } = MINDMAP_METRICS;
  return (
    <g
      className="rich-diagram-mindmap"
      data-mindmap-nodes={mindmap.nodes.length}
      data-mindmap-levels={mindmap.levels}
    >
      <g className="rich-diagram-mindmap-edges">
        {mindmap.nodes.map((node) => {
          if (node.parent === null) return null;
          const parent = mindmap.nodes[node.parent];
          const x1 = parent.x + nodeWidth;
          const y1 = parent.y + nodeHeight / 2;
          const x2 = node.x;
          const y2 = node.y + nodeHeight / 2;
          const mid = Math.max(14, (x2 - x1) / 2);
          return (
            <path
              key={`mindmap-edge-${node.index}`}
              className="rich-diagram-mindmap-edge"
              d={`M ${x1} ${y1} C ${x1 + mid} ${y1}, ${x2 - mid} ${y2}, ${x2} ${y2}`}
              fill="none"
              stroke={node.color}
            />
          );
        })}
      </g>
      <g className="rich-diagram-mindmap-nodes">
        {mindmap.nodes.map((node) => (
          <g
            key={`mindmap-node-${node.index}`}
            className={`rich-diagram-mindmap-node-group${node.depth === 0 ? " rich-diagram-mindmap-root" : ""}`}
            data-depth={node.depth}
          >
            <rect
              className="rich-diagram-mindmap-node"
              x={node.x}
              y={node.y}
              width={nodeWidth}
              height={nodeHeight}
              rx={node.depth === 0 ? 12 : 8}
              fill={node.depth === 0 ? node.color : "var(--surface)"}
              stroke={node.color}
            />
            <text
              className="rich-diagram-mindmap-label"
              x={node.x + nodeWidth / 2}
              y={node.y + nodeHeight / 2}
              textAnchor="middle"
              dominantBaseline="central"
              aria-hidden="true"
            >
              {shortMindmapLabel(node.label, 20)}
            </text>
            <title>{node.label}</title>
          </g>
        ))}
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
  const xyPointCount = spec.xyChart
    ? spec.xyChart.series.reduce((sum, series) => sum + series.values.length, 0)
    : 0;
  const timelinePeriodCount = spec.timeline ? spec.timeline.periods.length : 0;
  const gitgraphCommitCount = spec.gitGraph ? spec.gitGraph.commits.length : 0;
  const title = spec.pie
    ? `${spec.title}: ${spec.pie.slices.length} ${spec.pie.slices.length === 1 ? "slice" : "slices"}`
    : spec.xyChart
      ? `${spec.title}: ${xyPointCount} ${xyPointCount === 1 ? "point" : "points"}`
      : spec.gantt
        ? `${spec.title}: ${spec.gantt.tasks.length} ${spec.gantt.tasks.length === 1 ? "task" : "tasks"}`
        : spec.timeline
          ? `${spec.title}: ${timelinePeriodCount} ${timelinePeriodCount === 1 ? "period" : "periods"}`
          : spec.journey
            ? `${spec.title}: ${spec.journey.steps.length} ${spec.journey.steps.length === 1 ? "step" : "steps"}`
            : spec.quadrant
              ? `${spec.title}: ${spec.quadrant.points.length} ${spec.quadrant.points.length === 1 ? "point" : "points"}`
              : spec.gitGraph
                ? `${spec.title}: ${gitgraphCommitCount} ${gitgraphCommitCount === 1 ? "commit" : "commits"}`
                : spec.mindmap
                  ? `${spec.title}: ${spec.mindmap.nodes.length} ${spec.mindmap.nodes.length === 1 ? "node" : "nodes"}`
                  : `${spec.title}: ${spec.nodes.length} nodes, ${spec.edges.length} edges`;
  const description = spec.pie
    ? `Pie chart rendered locally from a bounded ${spec.kind} source with no remote resources.`
    : spec.xyChart
      ? `Chart rendered locally from a bounded ${spec.kind} source with no remote resources.`
      : spec.gantt
        ? `Gantt chart rendered locally from a bounded ${spec.kind} source with no remote resources.`
        : spec.timeline
          ? `Timeline rendered locally from a bounded ${spec.kind} source with no remote resources.`
          : spec.journey
            ? `User journey rendered locally from a bounded ${spec.kind} source with no remote resources.`
            : spec.quadrant
              ? `Quadrant chart rendered locally from a bounded ${spec.kind} source with no remote resources.`
              : spec.gitGraph
                ? `Git graph rendered locally from a bounded ${spec.kind} source with no remote resources.`
                : spec.mindmap
                  ? `Mind map rendered locally from a bounded ${spec.kind} source with no remote resources.`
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
      ) : spec.xyChart ? (
        <DiagramXYChartView chart={spec.xyChart} width={spec.width} height={spec.height} />
      ) : spec.gantt ? (
        <DiagramGanttView chart={spec.gantt} width={spec.width} height={spec.height} />
      ) : spec.timeline ? (
        <DiagramTimelineView timeline={spec.timeline} width={spec.width} height={spec.height} />
      ) : spec.journey ? (
        <DiagramJourneyView journey={spec.journey} width={spec.width} height={spec.height} />
      ) : spec.quadrant ? (
        <DiagramQuadrantView quadrant={spec.quadrant} width={spec.width} height={spec.height} />
      ) : spec.gitGraph ? (
        <DiagramGitGraphView graph={spec.gitGraph} width={spec.width} />
      ) : spec.mindmap ? (
        <DiagramMindmapView mindmap={spec.mindmap} />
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
      data-diagram-xy-points={spec.xyChart ? spec.xyChart.series.reduce((sum, series) => sum + series.values.length, 0) : 0}
      data-diagram-xy-series={spec.xyChart ? spec.xyChart.series.length : 0}
      data-diagram-gantt-tasks={spec.gantt ? spec.gantt.tasks.length : 0}
      data-diagram-gantt-sections={spec.gantt ? spec.gantt.sections.length : 0}
      data-diagram-timeline-periods={spec.timeline ? spec.timeline.periods.length : 0}
      data-diagram-timeline-events={
        spec.timeline ? spec.timeline.periods.reduce((sum, period) => sum + period.events.length, 0) : 0
      }
      data-diagram-timeline-sections={spec.timeline ? spec.timeline.sections.length : 0}
      data-diagram-journey-steps={spec.journey ? spec.journey.steps.length : 0}
      data-diagram-journey-sections={spec.journey ? spec.journey.sections.length : 0}
      data-diagram-journey-actors={spec.journey ? spec.journey.actors.length : 0}
      data-diagram-quadrant-points={spec.quadrant ? spec.quadrant.points.length : 0}
      data-diagram-quadrant-quadrants={spec.quadrant ? spec.quadrant.quadrants.filter(Boolean).length : 0}
      data-diagram-gitgraph-commits={spec.gitGraph ? spec.gitGraph.commits.length : 0}
      data-diagram-gitgraph-branches={spec.gitGraph ? spec.gitGraph.branches.length : 0}
      data-diagram-mindmap-nodes={spec.mindmap ? spec.mindmap.nodes.length : 0}
      data-diagram-mindmap-levels={spec.mindmap ? spec.mindmap.levels : 0}
    >
      <figcaption className="rich-diagram-head">
        <span className="rich-diagram-kind">{kindLabel}</span>
        <span className="rich-diagram-meta">
          {spec.pie
            ? `${spec.pie.slices.length} ${spec.pie.slices.length === 1 ? "slice" : "slices"}`
            : spec.xyChart
              ? `${spec.xyChart.series.reduce((sum, series) => sum + series.values.length, 0)} points · ${spec.xyChart.series.length} series`
              : spec.gantt
                ? `${spec.gantt.tasks.length} ${spec.gantt.tasks.length === 1 ? "task" : "tasks"}${
                    spec.gantt.sections.length > 0 ? ` · ${spec.gantt.sections.length} sections` : ""
                  }`
                : spec.timeline
                  ? `${spec.timeline.periods.length} ${spec.timeline.periods.length === 1 ? "period" : "periods"} · ${spec.timeline.periods.reduce(
                      (sum, period) => sum + period.events.length,
                      0,
                    )} ${spec.timeline.periods.reduce((sum, period) => sum + period.events.length, 0) === 1 ? "event" : "events"}${
                      spec.timeline.sections.length > 0 ? ` · ${spec.timeline.sections.length} sections` : ""
                    }`
                  : spec.journey
                    ? `${spec.journey.steps.length} ${spec.journey.steps.length === 1 ? "step" : "steps"}${
                        spec.journey.sections.length > 0 ? ` · ${spec.journey.sections.length} sections` : ""
                      }${spec.journey.actors.length > 0 ? ` · ${spec.journey.actors.length} actors` : ""}`
                    : spec.quadrant
                      ? `${spec.quadrant.points.length} ${spec.quadrant.points.length === 1 ? "point" : "points"} · ${
                          spec.quadrant.quadrants.filter(Boolean).length
                        } ${spec.quadrant.quadrants.filter(Boolean).length === 1 ? "quadrant" : "quadrants"}`
                      : spec.gitGraph
                        ? `${spec.gitGraph.commits.length} ${spec.gitGraph.commits.length === 1 ? "commit" : "commits"} · ${
                            spec.gitGraph.branches.length
                          } ${spec.gitGraph.branches.length === 1 ? "branch" : "branches"}`
                        : spec.mindmap
                          ? `${spec.mindmap.nodes.length} ${spec.mindmap.nodes.length === 1 ? "node" : "nodes"} · ${
                              spec.mindmap.levels
                            } ${spec.mindmap.levels === 1 ? "level" : "levels"}`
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
