import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { BrokerClient } from "../lib/protocol";
import {
  CHART_PALETTE,
  RICH_LIMITS,
  formatRichValue,
  parseInline,
  parseRichText,
  tokenizeCode,
  type RichBlock,
  type RichListItem,
  type RichUiCard,
  type RichUiSpec,
  type TableAlign,
} from "../lib/rich-text";
import { ChartBlock } from "./ChartBlock";
import { ExternalLink } from "./ExternalLink";
import { DiagramBlock } from "./DiagramBlock";

export interface RichTextProps {
  text: string;
  broker?: BrokerClient;
  variant?: "assistant" | "user" | "tab" | "panel";
  interactiveDepth?: number;
  className?: string;
}

interface RenderContext {
  broker?: BrokerClient;
  interactiveDepth: number;
}

const KATEX_OPTIONS = {
  throwOnError: true,
  trust: false,
  strict: "ignore",
  maxExpand: 200,
  maxSize: 20,
  errorColor: "inherit",
} as const;

function RichMath({ tex, display }: { tex: string; display: boolean }) {
  const nodeRef = useRef<HTMLSpanElement | null>(null);
  const [failed, setFailed] = useState(false);
  useLayoutEffect(() => {
    const node = nodeRef.current;
    if (!node) return;
    node.replaceChildren();
    if (!tex.trim() || tex.length > RICH_LIMITS.mathChars) {
      setFailed(true);
      return;
    }
    try {
      katex.render(tex, node, { ...KATEX_OPTIONS, displayMode: display });
      setFailed(false);
    } catch {
      node.replaceChildren();
      setFailed(true);
    }
  }, [tex, display]);
  return (
    <span
      className={display ? "rich-math rich-math-block" : "rich-math"}
      data-testid={display ? "rich-math-block" : "rich-math"}
      data-display={display ? "true" : "false"}
      data-math-failed={failed ? "true" : "false"}
      role={display ? "region" : undefined}
      aria-label={display ? "Math equation" : undefined}
      tabIndex={display ? 0 : undefined}
    >
      {failed ? (
        <code className="rich-math-fallback" data-testid="rich-math-fallback">
          {display ? `$$${tex}$$` : `$${tex}$`}
        </code>
      ) : null}
      <span ref={nodeRef} className="rich-math-node" />
    </span>
  );
}

function renderInline(text: string, broker?: BrokerClient): ReactNode[] {
  return parseInline(text).map((token, index) => {
    if (token.type === "text") return token.text;
    if (token.type === "strong") {
      return <strong key={`strong-${index}`} className="rich-strong">{renderInline(token.text, broker)}</strong>;
    }
    if (token.type === "em") {
      return <em key={`em-${index}`} className="rich-em">{renderInline(token.text, broker)}</em>;
    }
    if (token.type === "code") return <code key={`code-${index}`} className="rich-inline-code">{token.text}</code>;
    if (token.type === "mark") {
      return <mark key={`mark-${index}`} className="rich-mark">{renderInline(token.text, broker)}</mark>;
    }
    if (token.type === "math") {
      return <RichMath key={`math-${index}`} tex={token.tex} display={token.display} />;
    }
    if (broker) {
      return (
        <ExternalLink key={`link-${index}`} broker={broker} href={token.href} className="rich-link">
          {token.text}
        </ExternalLink>
      );
    }
    return (
      <a key={`link-${index}`} href={token.href} target="_blank" rel="noreferrer" className="rich-link">
        {token.text}
      </a>
    );
  });
}

function CodeBlock({ text, lang }: { text: string; lang: string }) {
  const [copied, setCopied] = useState(false);
  const [copying, setCopying] = useState(false);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const tokens = useMemo(() => tokenizeCode(text, lang), [text, lang]);
  useEffect(() => () => {
    if (timerRef.current) clearTimeout(timerRef.current);
  }, []);
  const copy = async () => {
    if (copying) return;
    setCopying(true);
    try {
      if (!navigator.clipboard?.writeText) return;
      await navigator.clipboard.writeText(text);
      setCopied(true);
      if (timerRef.current) clearTimeout(timerRef.current);
      timerRef.current = setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    } finally {
      setCopying(false);
    }
  };
  return (
    <div className="rich-code" data-testid="rich-code-block" data-lang={lang || "text"}>
      <div className="rich-code-head">
        <span className="rich-code-lang">{lang || "Code"}</span>
        <button
          type="button"
          className="rich-code-copy"
          data-testid="rich-code-copy"
          aria-label="Copy code"
          disabled={copying}
          onClick={() => void copy()}
        >
          {copying ? <span className="spinner" aria-hidden="true" /> : null}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="rich-code-pre" tabIndex={0} aria-label={`${lang || "code"} block`}>
        <code>
          {tokens.map((token, index) => (
            <span key={`tok-${index}`} className={`rich-token rich-token-${token.type}`}>{token.text}</span>
          ))}
        </code>
      </pre>
    </div>
  );
}

interface ListNode {
  item: RichListItem;
  path: string;
  children: ListNode[];
}

function buildListTree(items: RichListItem[]): ListNode[] {
  const roots: ListNode[] = [];
  const stack: ListNode[] = [];
  items.forEach((item, index) => {
    const node: ListNode = { item, path: `${index}-${item.depth}`, children: [] };
    while (stack.length > 0 && stack[stack.length - 1].item.depth >= item.depth) stack.pop();
    if (stack.length > 0) stack[stack.length - 1].children.push(node);
    else roots.push(node);
    stack.push(node);
  });
  return roots;
}

function TaskCheckRow({ checked, children }: { checked: boolean; children: ReactNode }) {
  const [value, setValue] = useState(checked);
  return (
    <label className="rich-task" data-testid="rich-task-item" data-checked={value ? "true" : "false"}>
      <input
        type="checkbox"
        className="rich-task-input"
        checked={value}
        onChange={(event) => setValue(event.target.checked)}
      />
      <span className="rich-task-box" aria-hidden="true" />
      <span className="rich-list-text">{children}</span>
    </label>
  );
}

function RichListNode({ node, broker }: { node: ListNode; broker?: BrokerClient }) {
  const { item, children } = node;
  const childList = children.length > 0 ? (
    <RichListGroups nodes={children} broker={broker} nested />
  ) : null;
  const content = renderInline(item.text, broker);
  if (item.checked !== null) {
    return (
      <li className="rich-list-item rich-list-task-item" data-depth={item.depth}>
        <TaskCheckRow checked={item.checked}>{content}</TaskCheckRow>
        {childList}
      </li>
    );
  }
  const markerColor = CHART_PALETTE[item.depth % CHART_PALETTE.length];
  return (
    <li className="rich-list-item" data-depth={item.depth} data-ordered={item.ordered ? "true" : "false"}>
      <span className="rich-list-marker" aria-hidden={item.ordered ? undefined : true} style={{ borderLeftColor: markerColor }}>{item.marker}</span>
      <span className="rich-list-text">{content}</span>
      {childList}
    </li>
  );
}

function RichListGroups({ nodes, broker, nested = false }: { nodes: ListNode[]; broker?: BrokerClient; nested?: boolean }) {
  const groups = useMemo(() => {
    const result: Array<{ ordered: boolean; nodes: ListNode[] }> = [];
    for (const node of nodes) {
      const last = result[result.length - 1];
      if (last && last.ordered === node.item.ordered) last.nodes.push(node);
      else result.push({ ordered: node.item.ordered, nodes: [node] });
    }
    return result;
  }, [nodes]);
  return (
    <>
      {groups.map((group, index) => {
        const marker = group.nodes[0]?.item.marker ?? "1.";
        const startMatch = /(\d+)\.$/.exec(marker);
        const startNumber = startMatch ? Number.parseInt(startMatch[1], 10) : 1;
        const key = `${group.ordered ? "ol" : "ul"}-${index}`;
        return group.ordered ? (
          <ol
            key={key}
            className={nested ? "rich-list rich-list-nested" : "rich-list"}
            data-testid="rich-list"
            data-ordered="true"
            start={Number.isFinite(startNumber) ? startNumber : 1}
          >
            {group.nodes.map((node) => <RichListNode key={node.path} node={node} broker={broker} />)}
          </ol>
        ) : (
          <ul key={key} className={nested ? "rich-list rich-list-nested" : "rich-list"} data-testid="rich-list" data-ordered="false">
            {group.nodes.map((node) => <RichListNode key={node.path} node={node} broker={broker} />)}
          </ul>
        );
      })}
    </>
  );
}

function RichList({ items, broker }: { items: RichListItem[]; broker?: BrokerClient }) {
  const nodes = useMemo(() => buildListTree(items), [items]);
  return <RichListGroups nodes={nodes} broker={broker} />;
}

function alignStyle(align: TableAlign): CSSProperties {
  return { textAlign: align };
}

function RichTable({ header, rows, align, truncated, broker }: {
  header: string[];
  rows: string[][];
  align: TableAlign[];
  truncated: boolean;
  broker?: BrokerClient;
}) {
  return (
    <>
      <div className="rich-table-wrap" role="region" aria-label="Scrollable table" tabIndex={0}>
        <table className="rich-table" data-testid="rich-table">
          <caption className="sr-only">Response table</caption>
          <thead>
            <tr>
              {header.map((cell, index) => (
                <th key={`h-${index}`} scope="col" style={alignStyle(align[index] ?? "left")}>
                  {renderInline(cell, broker)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rowIndex) => (
              <tr key={`r-${rowIndex}`}>
                {row.map((cell, cellIndex) => (
                  <td key={`c-${rowIndex}-${cellIndex}`} style={alignStyle(align[cellIndex] ?? "left")}>
                    {renderInline(cell, broker)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {truncated ? <p className="rich-table-note">Additional table cells or rows are not shown in the rich view.</p> : null}
    </>
  );
}

function toneClass(card: RichUiCard): string {
  return `rich-ui-card-tone-${card.tone}`;
}

function RichUiHeader({ spec }: { spec: RichUiSpec }) {
  if (!spec.title && !spec.description) return null;
  return (
    <header className="rich-ui-head">
      {spec.title ? <strong className="rich-ui-title">{spec.title}</strong> : null}
      {spec.description ? <p className="rich-ui-description">{spec.description}</p> : null}
    </header>
  );
}

function CardsBlock({ spec }: { spec: RichUiSpec }) {
  return (
    <>
      <RichUiHeader spec={spec} />
      <div className="rich-ui-card-grid" data-columns={spec.columns}>
        {spec.cards.map((card, index) => (
          <article key={`${card.label}-${index}`} className={`rich-ui-card ${toneClass(card)}`} data-testid="rich-ui-card">
            <span className="rich-ui-card-label">{card.label}</span>
            <strong className="rich-ui-card-value">{card.value}</strong>
            {card.detail ? <span className="rich-ui-card-detail">{card.detail}</span> : null}
          </article>
        ))}
      </div>
    </>
  );
}

function ChecklistBlock({ spec }: { spec: RichUiSpec }) {
  const [checked, setChecked] = useState<boolean[]>(() => spec.items.map((item) => item.checked));
  const values = spec.items.map((item, index) => checked[index] ?? item.checked);
  const done = values.filter(Boolean).length;
  const total = spec.items.length;
  const percent = total > 0 ? Math.round((done / total) * 100) : 0;
  return (
    <>
      <RichUiHeader spec={spec} />
      <div className="rich-ui-progress-row">
        <div
          className="rich-ui-progress"
          role="progressbar"
          aria-label="Checklist progress"
          aria-valuemin={0}
          aria-valuemax={total}
          aria-valuenow={done}
        >
          <span className="rich-ui-progress-fill" style={{ width: `${percent}%` }} />
        </div>
        <span className="rich-ui-progress-text" data-testid="rich-ui-checklist-progress">{done} of {total} done</span>
      </div>
      <div className="rich-ui-checklist" data-testid="rich-ui-checklist">
        {spec.items.map((item, index) => (
          <label key={`${item.label}-${index}`} className="rich-ui-check" data-testid="rich-ui-checklist-item" data-checked={values[index] ? "true" : "false"}>
            <input
              type="checkbox"
              checked={values[index]}
              onChange={(event) => {
                const nextValue = event.target.checked;
                setChecked((previous) => {
                  const next = spec.items.map((entry, itemIndex) => previous[itemIndex] ?? entry.checked);
                  next[index] = nextValue;
                  return next;
                });
              }}
            />
            <span className="rich-ui-check-box" aria-hidden="true" />
            <span className="rich-ui-check-label">{item.label}</span>
          </label>
        ))}
      </div>
    </>
  );
}

function stepPrecision(step: number): number {
  const text = String(step);
  const decimal = text.indexOf(".");
  return decimal >= 0 ? Math.min(6, text.length - decimal - 1) : 0;
}

function clampStep(value: number, spec: RichUiSpec): number {
  const bounded = Math.min(spec.max, Math.max(spec.min, value));
  const precision = stepPrecision(spec.step);
  return Number(bounded.toFixed(precision));
}

function CounterBlock({ spec }: { spec: RichUiSpec }) {
  const [value, setValue] = useState(spec.value);
  const decrease = () => setValue((current) => clampStep(current - spec.step, spec));
  const increase = () => setValue((current) => clampStep(current + spec.step, spec));
  const reset = () => setValue(spec.value);
  return (
    <>
      <RichUiHeader spec={spec} />
      <div className="rich-ui-control" data-testid="rich-ui-counter">
        <span className="rich-ui-control-label">{spec.label}</span>
        <output className="rich-ui-metric" data-testid="rich-ui-counter-value" aria-live="polite">
          {formatRichValue(value, spec.unit)}
        </output>
        <div className="rich-ui-control-actions">
          <button
            type="button"
            className="rich-ui-button"
            data-testid="rich-ui-counter-dec"
            aria-label={`Decrease ${spec.label}`}
            disabled={value <= spec.min}
            onClick={decrease}
          >
            -
          </button>
          <button
            type="button"
            className="rich-ui-button"
            data-testid="rich-ui-counter-inc"
            aria-label={`Increase ${spec.label}`}
            disabled={value >= spec.max}
            onClick={increase}
          >
            +
          </button>
          <button
            type="button"
            className="rich-ui-button rich-ui-button-ghost"
            data-testid="rich-ui-counter-reset"
            aria-label={`Reset ${spec.label}`}
            disabled={value === spec.value}
            onClick={reset}
          >
            Reset
          </button>
        </div>
      </div>
    </>
  );
}

function SliderBlock({ spec }: { spec: RichUiSpec }) {
  const [value, setValue] = useState(spec.value);
  const display = formatRichValue(value, spec.unit);
  return (
    <>
      <RichUiHeader spec={spec} />
      <div className="rich-ui-control" data-testid="rich-ui-slider">
        <div className="rich-ui-slider-head">
          <span className="rich-ui-control-label">{spec.label}</span>
          <output className="rich-ui-metric" data-testid="rich-ui-slider-value" aria-live="polite">{display}</output>
        </div>
        <input
          type="range"
          className="rich-ui-range"
          aria-label={spec.label}
          aria-valuetext={display}
          min={spec.min}
          max={spec.max}
          step={spec.step}
          value={value}
          onChange={(event) => setValue(clampStep(Number(event.target.value), spec))}
        />
        <div className="rich-ui-range-bounds" aria-hidden="true">
          <span>{formatRichValue(spec.min, spec.unit)}</span>
          <span>{formatRichValue(spec.max, spec.unit)}</span>
        </div>
        <div className="rich-ui-control-actions">
          <button
            type="button"
            className="rich-ui-button rich-ui-button-ghost"
            aria-label={`Reset ${spec.label}`}
            disabled={value === spec.value}
            onClick={() => setValue(spec.value)}
          >
            Reset
          </button>
        </div>
      </div>
    </>
  );
}

function TabsBlock({ spec, context, blockIndex }: { spec: RichUiSpec; context: RenderContext; blockIndex: number }) {
  const [active, setActive] = useState(0);
  const refs = useRef<Array<HTMLButtonElement | null>>([]);
  const baseId = useId().replace(/[^A-Za-z0-9_-]/g, "");
  const current = Math.min(active, spec.tabs.length - 1);
  const currentTab = spec.tabs[current];
  const onTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let next = index;
    if (event.key === "ArrowRight") next = (index + 1) % spec.tabs.length;
    else if (event.key === "ArrowLeft") next = (index - 1 + spec.tabs.length) % spec.tabs.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = spec.tabs.length - 1;
    else return;
    event.preventDefault();
    setActive(next);
    refs.current[next]?.focus();
  };
  const nested = currentTab ? parseRichText(currentTab.text) : [];
  return (
    <>
      <RichUiHeader spec={spec} />
      <div className="rich-ui-tabs" data-testid="rich-ui-tabs">
        <div className="rich-ui-tablist" role="tablist" aria-label={spec.title || "Content tabs"}>
          {spec.tabs.map((tab, index) => (
            <button
              key={`${tab.label}-${index}`}
              ref={(element) => { refs.current[index] = element; }}
              type="button"
              role="tab"
              id={`${baseId}-tab-${index}`}
              className="rich-ui-tab"
              data-testid={`rich-ui-tab-${index}`}
              aria-selected={index === current}
              aria-controls={`${baseId}-panel-${index}`}
              tabIndex={index === current ? 0 : -1}
              onClick={() => setActive(index)}
              onKeyDown={(event) => onTabKeyDown(event, index)}
            >
              {tab.label}
            </button>
          ))}
        </div>
        <div
          className="rich-ui-tabpanel"
          role="tabpanel"
          id={`${baseId}-panel-${current}`}
          aria-labelledby={`${baseId}-tab-${current}`}
          tabIndex={0}
          data-testid="rich-ui-tabpanel"
        >
          {currentTab?.text.trim() ? (
            context.interactiveDepth > 0 ? (
              <p className="rich-paragraph">{renderInline(currentTab.text, context.broker)}</p>
            ) : (
              <RichBlocks blocks={nested} context={{ ...context, interactiveDepth: context.interactiveDepth + 1 }} baseIndex={blockIndex * 100} />
            )
          ) : (
            <p className="rich-paragraph rich-muted-copy">No content in this tab.</p>
          )}
        </div>
      </div>
    </>
  );
}

function InteractiveBlock({ spec, context, blockIndex }: { spec: RichUiSpec; context: RenderContext; blockIndex: number }) {
  return (
    <section
      className="rich-ui"
      data-testid="rich-ui"
      data-ui-kind={spec.kind}
      data-ui-id={spec.id || undefined}
      data-ui-index={blockIndex}
    >
      {spec.kind === "cards" ? <CardsBlock spec={spec} /> : null}
      {spec.kind === "checklist" ? <ChecklistBlock spec={spec} /> : null}
      {spec.kind === "counter" ? <CounterBlock spec={spec} /> : null}
      {spec.kind === "slider" ? <SliderBlock spec={spec} /> : null}
      {spec.kind === "tabs" ? <TabsBlock spec={spec} context={context} blockIndex={blockIndex} /> : null}
    </section>
  );
}

function renderBlock(block: RichBlock, index: number, context: RenderContext): ReactNode {
  const key = `${block.type}-${index}`;
  if (block.type === "heading") {
    return (
      <h2 key={key} className={`rich-heading rich-heading-${block.level}`} data-testid="rich-heading">
        {renderInline(block.text, context.broker)}
      </h2>
    );
  }
  if (block.type === "paragraph") {
    return <p key={key} className="rich-paragraph">{renderInline(block.text, context.broker)}</p>;
  }
  if (block.type === "list") {
    return <RichList key={key} items={block.items} broker={context.broker} />;
  }
  if (block.type === "code") {
    return <CodeBlock key={key} text={block.text} lang={block.lang} />;
  }
  if (block.type === "math") {
    return <RichMath key={key} tex={block.tex} display />;
  }
  if (block.type === "chart") {
    return <ChartBlock key={key} spec={block.spec} blockIndex={index} />;
  }
  if (block.type === "ui") {
    return <InteractiveBlock key={key} spec={block.spec} context={context} blockIndex={index} />;
  }
  if (block.type === "diagram") {
    return <DiagramBlock key={key} kind={block.kind} source={block.source} />;
  }
  if (block.type === "table") {
    return (
      <RichTable
        key={key}
        header={block.header}
        rows={block.rows}
        align={block.align}
        truncated={block.truncated}
        broker={context.broker}
      />
    );
  }
  if (block.type === "quote") {
    return (
      <blockquote key={key} className="rich-quote" data-testid="rich-quote">
        {block.text.split("\n").map((line, lineIndex) => (
          <p key={`q-${lineIndex}`}>{renderInline(line, context.broker)}</p>
        ))}
      </blockquote>
    );
  }
  return <hr key={key} className="rich-rule" />;
}

function RichBlocks({ blocks, context, baseIndex = 0 }: { blocks: RichBlock[]; context: RenderContext; baseIndex?: number }) {
  return <>{blocks.map((block, index) => renderBlock(block, baseIndex + index, context))}</>;
}

export function RichText({
  text,
  broker,
  variant = "assistant",
  interactiveDepth = 0,
  className,
}: RichTextProps) {
  const blocks = useMemo(() => parseRichText(text), [text]);
  const context: RenderContext = { broker, interactiveDepth };
  return (
    <div
      className={`rich-text rich-text-${variant}${className ? ` ${className}` : ""}`}
      data-testid="rich-text"
      data-rich-variant={variant}
    >
      <RichBlocks blocks={blocks} context={context} />
    </div>
  );
}
