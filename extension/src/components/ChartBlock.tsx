import { useMemo, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { CHART_PALETTE, formatRichNumber, formatRichValue, type RichChartSpec } from "../lib/rich-text";

const CHART_WIDTH = 720;
const CHART_HEIGHT = 270;
const MARGIN = { top: 18, right: 18, bottom: 40, left: 56 };
const INNER_WIDTH = CHART_WIDTH - MARGIN.left - MARGIN.right;
const INNER_HEIGHT = CHART_HEIGHT - MARGIN.top - MARGIN.bottom;

interface PlotSeries {
  index: number;
  name: string;
  values: number[];
  color: string;
}

function seriesColor(index: number): string {
  return CHART_PALETTE[index % CHART_PALETTE.length];
}

function compactTick(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 1_000_000_000) return `${formatRichNumber(value / 1_000_000_000)}B`;
  if (abs >= 1_000_000) return `${formatRichNumber(value / 1_000_000)}M`;
  if (abs >= 10_000) return `${formatRichNumber(value / 1_000)}K`;
  return formatRichNumber(Math.round(value * 100) / 100);
}

function shortLabel(value: string): string {
  return value.length > 16 ? `${value.slice(0, 14)}...` : value;
}

function domainFor(series: PlotSeries[], labels: string[], stacked: boolean): { min: number; max: number } {
  const values = series.flatMap((item) => item.values.slice(0, labels.length));
  if (values.length === 0) return { min: 0, max: 1 };
  if (stacked) {
    let max = 0;
    let min = 0;
    for (let point = 0; point < labels.length; point += 1) {
      let positive = 0;
      let negative = 0;
      for (const item of series) {
        const value = item.values[point];
        if (value === undefined) continue;
        if (value >= 0) positive += value;
        else negative += value;
      }
      max = Math.max(max, positive);
      min = Math.min(min, negative);
    }
    if (max === min) return { min: min - 1, max: max + 1 };
    const span = max - min;
    return { min: min - span * 0.08, max: max + span * 0.08 };
  }
  let rawMin = Math.min(...values);
  let rawMax = Math.max(...values);
  rawMin = Math.min(0, rawMin);
  rawMax = Math.max(0, rawMax);
  if (rawMin === rawMax) return { min: rawMin - 1, max: rawMax + 1 };
  const span = rawMax - rawMin;
  return { min: rawMin - span * 0.08, max: rawMax + span * 0.08 };
}

function pointIndexFromPointer(event: MouseEvent<HTMLDivElement>, count: number): number | null {
  if (count < 1) return null;
  const rect = event.currentTarget.getBoundingClientRect();
  if (rect.width <= 0) return null;
  const x = ((event.clientX - rect.left) / rect.width) * CHART_WIDTH;
  const bandWidth = INNER_WIDTH / count;
  const raw = Math.floor((x - MARGIN.left) / bandWidth);
  return Math.max(0, Math.min(count - 1, raw));
}

export function ChartBlock({ spec, blockIndex }: { spec: RichChartSpec; blockIndex: number }) {
  const [hidden, setHidden] = useState<Record<number, boolean>>({});
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const visible = useMemo<PlotSeries[]>(
    () =>
      spec.series
        .map((series, index): PlotSeries => ({ index, name: series.name, values: series.values, color: seriesColor(index) }))
        .filter((series) => !hidden[series.index]),
    [spec.series, hidden],
  );
  const scaleSeries = visible.length > 0
    ? visible
    : spec.series.map((series, index): PlotSeries => ({ index, name: series.name, values: series.values, color: seriesColor(index) }));
  const domain = useMemo(() => domainFor(scaleSeries, spec.labels, spec.stacked), [scaleSeries, spec.labels, spec.stacked]);
  const bandWidth = INNER_WIDTH / Math.max(spec.labels.length, 1);
  const xFor = (index: number) => MARGIN.left + bandWidth * (index + 0.5);
  const yFor = (value: number) => MARGIN.top + INNER_HEIGHT * (1 - (value - domain.min) / (domain.max - domain.min));
  const zeroY = Math.max(MARGIN.top, Math.min(MARGIN.top + INNER_HEIGHT, yFor(0)));
  const ticks = useMemo(
    () => Array.from({ length: 5 }, (_, index) => domain.min + ((domain.max - domain.min) * index) / 4),
    [domain.min, domain.max],
  );
  const safeActive = activeIndex !== null && activeIndex < spec.labels.length ? activeIndex : null;
  const allHidden = visible.length === 0;
  const chartName = spec.title || `${spec.kind === "bar" ? "Bar" : "Line"} chart`;
  const xLabelEvery = Math.max(1, Math.ceil(spec.labels.length / 9));
  const groupedVisible = visible.length;
  const groupWidth = bandWidth * 0.7;
  const singleBarWidth = Math.max(2, Math.min(34, groupWidth));
  const groupedBarWidth = groupedVisible > 0 ? Math.max(2, (groupWidth - 2 * Math.max(0, groupedVisible - 1)) / groupedVisible) : 2;

  const toggleSeries = (index: number) => {
    setHidden((previous) => ({ ...previous, [index]: !previous[index] }));
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      setActiveIndex((current) => {
        const start = current ?? 0;
        if (event.key === "Home") return 0;
        if (event.key === "End") return spec.labels.length - 1;
        if (event.key === "ArrowLeft") return Math.max(0, start - 1);
        return Math.min(spec.labels.length - 1, start + 1);
      });
    }
  };

  const activeValues = safeActive === null
    ? []
    : visible
        .map((series) => ({ name: series.name, color: series.color, value: series.values[safeActive] }))
        .filter((item): item is { name: string; color: string; value: number } => item.value !== undefined);

  const renderBars = (): ReactNode[] => {
    const nodes: ReactNode[] = [];
    if (spec.stacked) {
      for (let point = 0; point < spec.labels.length; point += 1) {
        let positiveBase = 0;
        let negativeBase = 0;
        for (const series of visible) {
          const value = series.values[point];
          if (value === undefined) continue;
          const color = spec.series.length === 1 ? CHART_PALETTE[point % CHART_PALETTE.length] : series.color;
          let from = 0;
          let to = 0;
          if (value >= 0) {
            from = positiveBase;
            to = positiveBase + value;
            positiveBase = to;
          } else {
            from = negativeBase;
            to = negativeBase + value;
            negativeBase = to;
          }
          const yA = yFor(from);
          const yB = yFor(to);
          const top = Math.min(yA, yB);
          const height = Math.max(Math.abs(yB - yA), value === 0 ? 0 : 1);
          nodes.push(
            <rect
              key={`bar-${point}-${series.index}`}
              data-testid="rich-chart-bar"
              data-series={series.index}
              data-point={point}
              x={xFor(point) - singleBarWidth / 2}
              y={top}
              width={singleBarWidth}
              height={height}
              rx={2}
              fill={color}
            />,
          );
        }
      }
      return nodes;
    }
    for (let point = 0; point < spec.labels.length; point += 1) {
      const groupLeft = xFor(point) - groupWidth / 2;
      visible.forEach((series, visibleIndex) => {
        const value = series.values[point];
        if (value === undefined) return;
        const color = spec.series.length === 1 ? CHART_PALETTE[point % CHART_PALETTE.length] : series.color;
        const x = visible.length === 1 ? xFor(point) - singleBarWidth / 2 : groupLeft + visibleIndex * (groupedBarWidth + 2);
        const y = yFor(value);
        const top = Math.min(y, zeroY);
        const height = Math.max(Math.abs(zeroY - y), value === 0 ? 0 : 1);
        nodes.push(
          <rect
            key={`bar-${point}-${series.index}`}
            data-testid="rich-chart-bar"
            data-series={series.index}
            data-point={point}
            x={x}
            y={top}
            width={visible.length === 1 ? singleBarWidth : groupedBarWidth}
            height={height}
            rx={2}
            fill={color}
          />,
        );
      });
    }
    return nodes;
  };

  const renderLines = () =>
    visible.map((series) => {
      let path = "";
      let drawing = false;
      series.values.forEach((value, point) => {
        if (point >= spec.labels.length) return;
        const x = xFor(point);
        const y = yFor(value);
        path += `${drawing ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)} `;
        drawing = true;
      });
      return (
        <g key={`line-${series.index}`} data-series={series.index}>
          <path
            d={path.trim()}
            fill="none"
            stroke={series.color}
            strokeWidth={2.4}
            strokeLinecap="round"
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
          />
          {series.values.map((value, point) => {
            if (point >= spec.labels.length) return null;
            const color = spec.series.length === 1 ? CHART_PALETTE[point % CHART_PALETTE.length] : series.color;
            return (
              <circle
                key={`point-${series.index}-${point}`}
                data-testid="rich-chart-point"
                data-series={series.index}
                data-point={point}
                cx={xFor(point)}
                cy={yFor(value)}
                r={safeActive === point ? 5 : 3.4}
                fill={color}
                stroke="var(--canvas)"
                strokeWidth={1.5}
              />
            );
          })}
        </g>
      );
    });

  return (
    <section
      className="rich-chart"
      data-testid="rich-chart"
      data-chart-kind={spec.kind}
      data-chart-index={blockIndex}
      aria-label={`${chartName} interactive chart`}
    >
      <header className="rich-chart-head">
        <div className="rich-chart-heading">
          <div className="rich-chart-title-row">
            <strong className="rich-chart-title">{chartName}</strong>
            <span className="rich-chart-kind">{spec.kind === "bar" ? (spec.stacked ? "Stacked bars" : "Bars") : "Lines"}</span>
            {spec.unit ? <span className="rich-chart-unit">Unit: {spec.unit}</span> : null}
          </div>
          {spec.description ? <p className="rich-chart-description">{spec.description}</p> : null}
        </div>
        <div className="rich-chart-legend" role="group" aria-label="Chart series">
          {spec.series.map((series, index) => (
            <button
              key={`legend-${index}`}
              type="button"
              className="rich-chart-legend-item"
              data-testid={`rich-chart-series-${index}`}
              aria-pressed={!hidden[index]}
              aria-label={`${hidden[index] ? "Show" : "Hide"} ${series.name}`}
              onClick={() => toggleSeries(index)}
            >
              <span
                className="rich-chart-swatch"
                aria-hidden="true"
                data-hidden={hidden[index] ? "true" : "false"}
                style={{ background: seriesColor(index) }}
              />
              <span>{series.name}</span>
            </button>
          ))}
        </div>
      </header>
      <div
        className="rich-chart-canvas"
        data-testid="rich-chart-canvas"
        tabIndex={0}
        role="group"
        aria-roledescription="interactive chart"
        aria-label={allHidden ? `${chartName}. All series are hidden. Toggle a series to show data.` : `${chartName}. Use left and right arrow keys or move the pointer to inspect data.`}
        onKeyDown={onKeyDown}
        onMouseMove={(event) => {
          setActiveIndex(pointIndexFromPointer(event, spec.labels.length));
        }}
        onMouseLeave={() => setActiveIndex(null)}
        onFocus={() => setActiveIndex((current) => current ?? 0)}
        onBlur={() => setActiveIndex(null)}
      >
        <svg
          className="rich-chart-svg"
          viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
          role="presentation"
          aria-hidden="true"
          focusable="false"
        >
          <title>{chartName}</title>
          {ticks.map((tick, index) => {
            const y = yFor(tick);
            return (
              <g key={`tick-${index}`}>
                <line
                  className="rich-chart-grid"
                  x1={MARGIN.left}
                  x2={CHART_WIDTH - MARGIN.right}
                  y1={y}
                  y2={y}
                />
                <text className="rich-chart-axis-label" x={MARGIN.left - 10} y={y + 4} textAnchor="end">
                  {compactTick(tick)}
                </text>
              </g>
            );
          })}
          <line
            className="rich-chart-baseline"
            x1={MARGIN.left}
            x2={CHART_WIDTH - MARGIN.right}
            y1={zeroY}
            y2={zeroY}
          />
          {safeActive !== null ? (
            <rect
              className="rich-chart-band-highlight"
              data-testid="rich-chart-active-band"
              x={MARGIN.left + bandWidth * safeActive}
              y={MARGIN.top}
              width={bandWidth}
              height={INNER_HEIGHT}
            />
          ) : null}
          {!allHidden ? (spec.kind === "bar" ? renderBars() : renderLines()) : null}
          {spec.labels.map((label, index) =>
            index % xLabelEvery === 0 || index === spec.labels.length - 1 ? (
              <text
                key={`label-${index}`}
                className="rich-chart-axis-label rich-chart-x-label"
                x={xFor(index)}
                y={CHART_HEIGHT - 14}
                textAnchor="middle"
              >
                {shortLabel(label)}
              </text>
            ) : null,
          )}
          {allHidden ? (
            <text className="rich-chart-empty" x={CHART_WIDTH / 2} y={MARGIN.top + INNER_HEIGHT / 2} textAnchor="middle">
              All series hidden
            </text>
          ) : null}
        </svg>
      </div>
      <div className="rich-chart-readout" data-testid="rich-chart-readout" aria-live="polite">
        {safeActive === null ? (
          <span>Hover, tap, or focus the chart and use arrow keys to inspect values.</span>
        ) : (
          <>
            <strong>{spec.labels[safeActive]}</strong>
            {activeValues.length > 0 ? (
              activeValues.map((item) => (
                <span key={item.name} className="rich-chart-readout-item">
                  <span className="rich-chart-swatch" aria-hidden="true" style={{ background: item.color }} />
                  {item.name}: <b>{formatRichValue(item.value, spec.unit)}</b>
                </span>
              ))
            ) : (
              <span>No visible series for this point.</span>
            )}
          </>
        )}
      </div>
      <details className="rich-chart-table">
        <summary>Data table</summary>
        <div className="rich-table-wrap">
          <table className="rich-table">
            <caption className="sr-only">{chartName} data table</caption>
            <thead>
              <tr>
                <th scope="col">Label</th>
                {spec.series.map((series, index) => (
                  <th key={`head-${index}`} scope="col">{series.name}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {spec.labels.map((label, point) => (
                <tr key={`row-${point}`}>
                  <th scope="row">{label}</th>
                  {spec.series.map((series, index) => {
                    const value = series.values[point];
                    return (
                      <td key={`cell-${point}-${index}`}>
                        {value === undefined ? "" : formatRichValue(value, spec.unit)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}
