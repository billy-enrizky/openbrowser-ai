import { benchmarkData } from "/snippets/benchmark-data.jsx";

const LANES = benchmarkData.lanes;

function formatValue(value, kind) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "n/a";
  if (kind === "seconds") return value.toFixed(3);
  if (kind === "mib") return value.toFixed(1);
  if (kind === "count") return Math.round(value).toLocaleString("en-US");
  if (value >= 100) return value.toFixed(0);
  if (value >= 10) return value.toFixed(1);
  return value.toFixed(2);
}

function geometricMean(values) {
  const positive = values.filter((value) => typeof value === "number" && Number.isFinite(value) && value > 0);
  if (!positive.length) return null;
  return Math.exp(positive.reduce((total, value) => total + Math.log(value), 0) / positive.length);
}

function multiplier(value, best) {
  const ratio = best > 0 ? value / best : 1;
  return `${ratio < 10 ? ratio.toFixed(1) : ratio.toFixed(0)}x`;
}

function barPosition(value, best, worst) {
  if (worst <= best) return 100;
  const position = Math.log(value / best) / Math.log(worst / best);
  return 4 + 96 * Math.max(0, Math.min(1, position));
}

function formatTick(value) {
  if (value >= 10) return Math.round(value).toString();
  return value.toFixed(1).replace(/\.0$/, "");
}

function axisTicks(best, worst) {
  const maximum = worst > best ? worst / best : 1;
  const candidates = [1, 2, 3, 5, 10, 20, 30, 50, 100, 300, 1000, 3000, 10000];
  const ticks = candidates.filter((tick) => tick <= maximum * 1.05);
  if (ticks.length === 1 && maximum > 1.5) ticks.push(maximum);
  return ticks;
}

/**
 * The axis labels thin to the labels that fit the measured plot width. A log axis packs 20x and 50x
 * close together, and the card's plot is narrow between the label column and the value column on a
 * tablet. The first and last ticks always stay; intermediate ticks are kept only when they are at
 * least 42 px from the previous label. The axis is hidden below md, where the task cards stack.
 */
function TaskAxis({ ticks, best, worst }) {
  const ref = useRef(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const element = ref.current;
    if (!element) return undefined;
    const measure = () => setWidth(element.getBoundingClientRect().width);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const shown = useMemo(() => {
    if (width < 90) return [];
    const minimum = 42;
    const position = (tick) => (barPosition(tick, 1, worst / best) / 100) * width;
    const last = ticks[ticks.length - 1];
    const kept = [];
    for (const tick of ticks) {
      if (!kept.length) {
        kept.push(tick);
        continue;
      }
      if (position(tick) - position(kept[kept.length - 1]) >= minimum) kept.push(tick);
    }
    if (kept[kept.length - 1] !== last) {
      if (kept.length > 1 && position(last) - position(kept[kept.length - 1]) < minimum) kept.pop();
      kept.push(last);
    }
    return kept;
  }, [ticks, width, best, worst]);

  return (
    <span ref={ref} className="relative h-4 min-w-0 flex-1">
      {shown.map((tick) => {
        const position = barPosition(tick, 1, worst / best);
        const translate = position < 10 ? "translateX(0)" : position > 90 ? "translateX(-100%)" : "translateX(-50%)";
        return (
          <span key={tick} className="absolute bottom-0 whitespace-nowrap" style={{ left: `${position}%`, transform: translate }}>
            {formatTick(tick)}x
          </span>
        );
      })}
    </span>
  );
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

  const rankedArms = useMemo(() => {
    return lane.arms
      .map((arm) => ({
        ...arm,
        mean: geometricMean(lane.tasks.map((task) => metric.rows[task.id]?.[arm.id])),
      }))
      .filter((arm) => arm.mean !== null)
      .sort((left, right) => left.mean - right.mean);
  }, [lane, metric]);

  const taskRows = useMemo(() => {
    return lane.tasks.map((task) => {
      const rows = lane.arms
        .map((arm) => ({ arm, value: metric.rows[task.id]?.[arm.id] }))
        .filter((row) => typeof row.value === "number" && Number.isFinite(row.value))
        .sort((left, right) => left.value - right.value);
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
        {subject}, best to lowest by geometric mean {metric.label.toLowerCase()}. Hover, focus, or click one to spotlight it across tasks.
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
                ? "border-sky-500 bg-sky-50 text-gray-900 dark:bg-sky-950 dark:text-gray-100"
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
              <div className="mt-2 hidden items-end gap-3 text-[11px] tabular-nums text-gray-500 dark:text-gray-400 md:flex" aria-hidden="true">
                <span className="w-36 shrink-0 sm:w-60" />
                <TaskAxis ticks={ticks} best={best} worst={worst} />
                <span className="w-24 shrink-0" />
                <span className="w-12 shrink-0" />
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
                      <span className="order-4 text-left text-[11px] tabular-nums text-gray-500 dark:text-gray-400 sm:order-4 sm:w-12 sm:shrink-0 sm:text-right sm:text-xs">
                        {multiplier(value, best)}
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
            </section>
          );
        })}
      </div>

      {lane.note ? <p className="mt-3 text-xs text-gray-500 dark:text-gray-400">{lane.note}</p> : null}
      <p className="mt-3 text-xs text-gray-500 dark:text-gray-400">
        Per-task p50 and p95 values are computed from the scored samples. The summary chips use a geometric mean across task medians. Bar length uses a logarithmic scale from the task best, so small and large values stay readable. Source values are exact; displayed values are rounded.
      </p>
    </div>
  );
}
