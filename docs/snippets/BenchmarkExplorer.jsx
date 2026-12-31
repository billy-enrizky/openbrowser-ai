import { benchmarkData } from "/snippets/benchmark-data.jsx";

const LANES = benchmarkData.lanes;

function formatNonZero(value, minimumDecimals) {
  if (value === 0) return value.toFixed(minimumDecimals);
  for (let decimals = minimumDecimals; decimals <= 12; decimals += 1) {
    const formatted = value.toFixed(decimals);
    if (Number(formatted) !== 0) return formatted;
  }
  return value.toExponential(3);
}

function formatValue(value, kind) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "n/a";
  if (kind === "seconds") return formatNonZero(value, 3);
  if (kind === "mib") return formatNonZero(value, 1);
  if (kind === "count") return Math.round(value).toLocaleString("en-US");
  if (value === 0) return "0.00";
  if (value >= 100) return formatNonZero(value, 0);
  if (value >= 10) return formatNonZero(value, 1);
  if (value >= 1) return formatNonZero(value, 2);
  if (value >= 0.1) return formatNonZero(value, 3);
  if (value >= 0.01) return formatNonZero(value, 4);
  if (value >= 0.001) return formatNonZero(value, 5);
  return formatNonZero(value, 6);
}

function geometricMean(values) {
  const positive = values.filter((value) => typeof value === "number" && Number.isFinite(value) && value > 0);
  if (!positive.length) return null;
  return Math.exp(positive.reduce((total, value) => total + Math.log(value), 0) / positive.length);
}

function arithmeticMean(values) {
  const finite = values.filter((value) => typeof value === "number" && Number.isFinite(value));
  if (!finite.length) return null;
  return finite.reduce((total, value) => total + value, 0) / finite.length;
}

function summaryMethod(values) {
  const finite = values.filter((value) => typeof value === "number" && Number.isFinite(value));
  return finite.some((value) => value <= 0) ? "arithmetic" : "geometric";
}

function summaryMean(values, method) {
  return method === "arithmetic" ? arithmeticMean(values) : geometricMean(values);
}

function multiplier(value, best, kind, unit) {
  if (!Number.isFinite(value) || !Number.isFinite(best)) return "n/a";
  if (best > 0) {
    const ratio = value / best;
    return `${ratio < 10 ? ratio.toFixed(1) : ratio.toFixed(0)}x`;
  }
  const delta = value - best;
  return `${delta > 0 ? "+" : ""}${formatValue(delta, kind)} ${unit}`;
}

function axisScale(best, worst) {
  if (Number.isFinite(best) && best > 0 && Number.isFinite(worst) && worst > best) {
    const maximum = worst / best;
    if (Number.isFinite(maximum)) return { kind: "ratio", base: best, maximum };
  }
  if (Number.isFinite(worst) && worst > 0) return { kind: "linear", base: 0, maximum: worst };
  return { kind: "flat", base: 0, maximum: 1 };
}

function scalePosition(value, scale) {
  if (scale.kind === "flat" || !Number.isFinite(value)) return 100;
  const normalized =
    scale.kind === "ratio" ? Math.log(value / scale.base) / Math.log(scale.maximum) : value / scale.maximum;
  return 4 + 96 * Math.max(0, Math.min(1, normalized));
}

function barPosition(value, best, worst) {
  return scalePosition(value, axisScale(best, worst));
}

function formatTick(value) {
  if (value >= 10) return Math.round(value).toString();
  return value.toFixed(1).replace(/\.0$/, "");
}

function formatAbsoluteTick(value) {
  if (!(value > 0)) return "0";
  const rounded = value >= 100 ? Math.round(value) : value >= 10 ? Number(value.toFixed(1)) : Number(value.toFixed(2));
  if (rounded >= 1000) return rounded.toLocaleString("en-US");
  return rounded.toString();
}

function thinRatioTicks(ticks, maximumTicks = 6) {
  if (ticks.length <= maximumTicks) return ticks;
  const first = ticks[0];
  const last = ticks[ticks.length - 1];
  const minimumGap = Math.log(last / first) / (maximumTicks - 1);
  const kept = [first];
  for (const tick of ticks.slice(1, -1)) {
    if (Math.log(tick / kept[kept.length - 1]) >= minimumGap) kept.push(tick);
  }
  if (kept.length > 1 && Math.log(last / kept[kept.length - 1]) < minimumGap) kept.pop();
  kept.push(last);
  return kept;
}

function axisTicks(best, worst) {
  const scale = axisScale(best, worst);
  if (scale.kind === "flat") return [];
  if (scale.kind === "linear") {
    return [0, 0.25, 0.5, 0.75, 1].map((fraction) => {
      const value = scale.maximum * fraction;
      return { value, label: formatAbsoluteTick(value) };
    });
  }
  const candidates = [1, 2, 3, 5, 10, 20, 30, 50, 100, 300, 1000, 3000, 10000];
  const ticks = candidates.filter((tick) => tick <= scale.maximum * 1.05);
  if (ticks.length === 1 && scale.maximum > 1.5) ticks.push(scale.maximum);
  return thinRatioTicks(ticks).map((tick) => ({ value: scale.base * tick, label: `${formatTick(tick)}x` }));
}

export function BenchmarkExplorer({ defaultLane = "cold", only = null } = {}) {
  const visibleLanes = only ? LANES.filter((entry) => only.split(",").includes(entry.id)) : LANES;
  const [laneId, setLaneId] = useState(defaultLane);
  const lane = visibleLanes.find((entry) => entry.id === laneId) ?? visibleLanes[0] ?? LANES[0];
  const [metricId, setMetricId] = useState(lane.metrics[0].id);
  const metric = lane.metrics.find((entry) => entry.id === metricId) ?? lane.metrics[0];
  const [pinnedArm, setPinnedArm] = useState(null);
  const [hoverArm, setHoverArm] = useState(null);
  const activeArm = hoverArm ?? pinnedArm;
  const subject = lane.subject ?? "Interfaces";
  const bestLabel =
    metric.id === "cpu"
      ? "lowest"
      : metric.unit === "ms" || metric.unit === "s"
        ? "fastest"
        : metric.unit === "requests"
          ? "fewest"
          : "smallest";

  const summary = useMemo(() => {
    const values = lane.tasks.flatMap((task) => lane.arms.map((arm) => metric.rows[task.id]?.[arm.id]));
    const method = summaryMethod(values);
    return { method, label: method === "arithmetic" ? "arithmetic mean" : "geometric mean" };
  }, [lane, metric]);

  const rankedArms = useMemo(() => {
    const armOrder = new Map(lane.arms.map((arm, index) => [arm.id, index]));
    return lane.arms
      .map((arm) => ({
        ...arm,
        mean: summaryMean(
          lane.tasks.map((task) => metric.rows[task.id]?.[arm.id]),
          summary.method,
        ),
      }))
      .filter((arm) => arm.mean !== null)
      .sort((left, right) => left.mean - right.mean || armOrder.get(left.id) - armOrder.get(right.id));
  }, [lane, metric, summary]);

  const taskRows = useMemo(() => {
    const armOrder = new Map(lane.arms.map((arm, index) => [arm.id, index]));
    return lane.tasks.map((task) => {
      const rows = lane.arms
        .map((arm) => ({ arm, value: metric.rows[task.id]?.[arm.id] }))
        .filter((row) => typeof row.value === "number" && Number.isFinite(row.value))
        .sort((left, right) => left.value - right.value || armOrder.get(left.arm.id) - armOrder.get(right.arm.id));
      return {
        task,
        rows,
        best: rows.length ? rows[0].value : null,
        worst: rows.length ? rows[rows.length - 1].value : null,
      };
    });
  }, [lane, metric]);

  function chooseLane(nextLane) {
    setLaneId(nextLane.id);
    setMetricId(nextLane.metrics[0].id);
    setPinnedArm(null);
    setHoverArm(null);
  }

  function chooseMetric(nextMetric) {
    setMetricId(nextMetric.id);
    setPinnedArm(null);
    setHoverArm(null);
  }

  function chipHandlers(armId) {
    return {
      onClick: () => setPinnedArm(pinnedArm === armId ? null : armId),
      onMouseEnter: () => setHoverArm(armId),
      onMouseLeave: () => setHoverArm(null),
      onFocus: () => setHoverArm(armId),
      onBlur: () => setHoverArm(null),
    };
  }

  return (
    <div className="not-prose mt-6 mb-8 min-w-0" data-benchmark-explorer data-lane={lane.id} data-metric={metric.id}>
      <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center sm:gap-3">
        {visibleLanes.length > 1 ? <div role="group" aria-label="Benchmark lane" className="flex w-full gap-1 rounded-xl bg-gray-100 p-1 dark:bg-gray-800 sm:inline-flex sm:w-auto">
          {visibleLanes.map((entry) => (
            <button
              key={entry.id}
              type="button"
              aria-pressed={entry.id === lane.id}
              onClick={() => chooseLane(entry)}
              className={`min-w-0 flex-1 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 sm:flex-none sm:px-3 sm:text-sm ${
                entry.id === lane.id
                  ? "bg-white text-gray-900 shadow-sm dark:bg-gray-950 dark:text-gray-100"
                  : "text-gray-600 hover:text-gray-900 dark:text-gray-400 dark:hover:text-gray-100"
              }`}
            >
              {entry.label}
            </button>
          ))}
        </div> : null}
        <div role="group" aria-label="Benchmark metric" className="flex w-full flex-wrap gap-1 rounded-xl bg-gray-100 p-1 dark:bg-gray-800 sm:inline-flex sm:w-auto">
          {lane.metrics.map((entry) => (
            <button
              key={entry.id}
              type="button"
              aria-pressed={entry.id === metric.id}
              onClick={() => chooseMetric(entry)}
              className={`shrink-0 whitespace-nowrap rounded-lg px-3 py-2 text-[13px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 sm:px-3 sm:py-1.5 sm:text-sm ${
                entry.id === metric.id
                  ? "bg-white text-gray-900 shadow-sm dark:bg-gray-950 dark:text-gray-100"
                  : "text-gray-600 hover:text-gray-900 dark:text-gray-400 dark:hover:text-gray-100"
              }`}
            >
              {entry.label}
            </button>
          ))}
        </div>
      </div>

      <p className="mt-4 text-[11px] font-medium uppercase tracking-wide text-gray-500 dark:text-gray-400 sm:text-xs">
        {subject}, best to lowest by {summary.label} {metric.label.toLowerCase()}. Hover, focus, or click one to spotlight it across tasks.
      </p>
      <div className="mt-2 flex flex-wrap gap-1.5 sm:gap-2">
        {rankedArms.map((arm) => (
          <button
            key={arm.id}
            type="button"
            data-chip={arm.id}
            aria-pressed={pinnedArm === arm.id}
            {...chipHandlers(arm.id)}
            className={`inline-flex max-w-full items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 sm:gap-2 sm:px-3 sm:py-1.5 sm:text-sm ${
              activeArm === arm.id
                ? "border-sky-500 bg-sky-50 text-gray-900 dark:bg-sky-950 dark:text-white"
                : "border-gray-200 text-gray-700 hover:border-gray-300 dark:border-gray-800 dark:text-gray-300"
            }`}
          >
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: arm.color }} />
            <span className="font-medium">{arm.label}</span>
            <span className="tabular-nums text-gray-500 dark:text-gray-400">
              {formatValue(arm.mean, metric.kind)} {metric.unit}
            </span>
          </button>
        ))}
      </div>

      <div className="mt-5 space-y-4">
        {taskRows.map(({ task, rows, best, worst }) => {
          const scale = axisScale(best, worst);
          const ticks = axisTicks(best, worst);
          return (
            <section key={task.id} data-task={task.id} className="rounded-xl border border-gray-200 p-3 dark:border-gray-800 sm:p-4">
              <div className="flex flex-wrap items-center gap-2 sm:gap-3">
                <p className="text-base font-semibold text-gray-900 dark:text-gray-100 sm:text-lg">{task.label}</p>
                {task.badge ? (
                  <span className="rounded-full bg-gray-100 px-2 py-0.5 text-[10px] font-medium text-gray-700 dark:bg-gray-800 dark:text-gray-300 sm:text-[11px]">
                    {task.badge}
                  </span>
                ) : null}
                <span className="ml-auto text-[11px] text-gray-500 dark:text-gray-400 sm:text-xs">Lower is better</span>
              </div>
              <div className="mt-2 overflow-x-auto">
                <div className="md:min-w-[900px]">
                  <div className="hidden items-end gap-3 text-[11px] tabular-nums text-gray-500 dark:text-gray-400 md:flex" aria-hidden="true">
                    <span className="w-36 shrink-0 sm:w-60" />
                    <span className="relative h-4 min-w-0 flex-1">
                      {ticks.map((tick, index) => {
                        const position = barPosition(tick.value, best, worst);
                        const translate = position < 10 ? "translateX(0)" : position > 90 ? "translateX(-100%)" : "translateX(-50%)";
                        const label =
                          scale.kind === "linear" && index === ticks.length - 1
                            ? `${tick.label} ${metric.unit}`
                            : tick.label;
                        return (
                          <span key={tick.label} className="absolute bottom-0 whitespace-nowrap" style={{ left: `${position}%`, transform: translate }}>
                            {label}
                          </span>
                        );
                      })}
                    </span>
                    <span className="w-24 shrink-0" />
                    <span className="w-20 shrink-0 text-right">vs best</span>
                    <span className="w-16 shrink-0" />
                  </div>
                  <div className="mt-1">
                {rows.map(({ arm, value }) => {
                  const isBest = value === best;
                  const dimmed = activeArm !== null && activeArm !== arm.id;
                  return (
                    <div
                      key={arm.id}
                      data-arm={arm.id}
                      className={`grid grid-cols-2 items-center gap-x-3 gap-y-1.5 py-2 transition-opacity sm:flex sm:items-center sm:gap-3 sm:py-1 ${dimmed ? "opacity-40" : ""}`}
                    >
                      <span className="order-1 flex min-w-0 items-center gap-2 text-sm font-medium text-gray-900 dark:text-gray-100 sm:order-1 sm:w-60 sm:shrink-0">
                        <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: arm.color }} />
                        <span className="min-w-0 whitespace-normal break-words leading-snug">{arm.label}</span>
                      </span>
                      <span className="order-2 whitespace-nowrap text-sm font-medium tabular-nums text-gray-900 dark:text-gray-100 sm:order-3 sm:w-24 sm:shrink-0 sm:text-right">
                        {formatValue(value, metric.kind)} {metric.unit}
                      </span>
                      <span className="relative order-3 col-span-2 h-4 min-w-0 overflow-hidden rounded bg-gray-100 dark:bg-gray-800 sm:order-2 sm:h-5 sm:flex-1">
                        <span
                          className="block h-full rounded ring-1 ring-black/10 dark:ring-white/10"
                          style={{ width: `${barPosition(value, best, worst)}%`, backgroundColor: arm.color }}
                        />
                      </span>
                      <span className="order-4 text-left text-[11px] tabular-nums text-gray-500 dark:text-gray-400 sm:order-4 sm:w-20 sm:shrink-0 sm:text-right sm:text-xs">
                        <span className="sr-only">vs best: </span>
                        {multiplier(value, best, metric.kind, metric.unit)}
                      </span>
                      <span className="order-5 justify-self-end text-right sm:order-5 sm:w-16 sm:shrink-0">
                        {isBest ? (
                          <span className="whitespace-nowrap rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700 dark:bg-emerald-950 dark:text-emerald-400 sm:text-[11px]">
                            {bestLabel}
                          </span>
                        ) : null}
                      </span>
                    </div>
                  );
                })}
                  </div>
                </div>
              </div>
            </section>
          );
        })}
      </div>

      {lane.note ? <p className="mt-3 text-xs text-gray-500 dark:text-gray-400">{lane.note}</p> : null}
      <p className="mt-3 text-xs text-gray-500 dark:text-gray-400">
        Per-task p50 and p95 values are computed from the scored samples. The summary chips use a geometric mean across task medians, or an arithmetic mean when a metric includes a zero task median. Bar length uses a logarithmic scale from the task best, with a linear scale from zero when the task best is zero. The multiplier column shows the multiple of the task best, or the absolute difference from the best in the metric unit when the task best is zero. Axis ticks thin to at most six labels so they never overlap. Source values are exact; displayed values are rounded.
      </p>
    </div>
  );
}
