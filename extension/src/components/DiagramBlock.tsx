import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { Copy, Maximize2, X } from "lucide-react";
import { brightness, labelWidthBelow, parseDrawing, wrapLabel, type DrawingLine, type DrawingPage, type DrawingShape, type Point } from "../lib/drawing";
import { renderMermaid } from "../lib/mermaid";
import type { DiagramKind } from "../lib/rich-text";

type Picture =
  | { kind: "svg"; svg: string; nodes: number; edges: number }
  | { kind: "pages"; pages: DrawingPage[] };

interface Mistake {
  message: string;
  detail: string;
}

const NAMES: Record<DiagramKind, string> = { mermaid: "Mermaid diagram", drawio: "draw.io diagram", excalidraw: "Excalidraw drawing" };

/** An answer arrives piece by piece. A mistake counts only when the source stopped changing for this long. */
const SETTLE_MS = 500;

async function draw(kind: DiagramKind, source: string, idPrefix: string): Promise<Picture | Mistake> {
  if (kind === "mermaid") {
    const result = await renderMermaid(source, idPrefix);
    if (result.ok) return { kind: "svg", svg: result.svg, nodes: count(result.svg, "pele-node"), edges: count(result.svg, "pele-edge") };
    return {
      message: result.line ? `This diagram has a mistake in line ${result.line}.` : "This diagram could not be drawn.",
      detail: result.error,
    };
  }
  const result = await parseDrawing(kind, source);
  return result.ok ? { kind: "pages", pages: result.pages } : { message: "This diagram could not be drawn.", detail: result.error };
}

function count(svg: string, name: string): number {
  return svg.match(new RegExp(`class="${name}[ "]`, "g"))?.length ?? 0;
}

function useDiagram(kind: DiagramKind, source: string): { picture: Picture | null; mistake: Mistake | null } {
  const idPrefix = `d${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const [picture, setPicture] = useState<Picture | null>(null);
  const [mistake, setMistake] = useState<Mistake | null>(null);
  useEffect(() => {
    let current = true;
    let timer: number | undefined;
    void draw(kind, source, idPrefix).then((result) => {
      if (!current) return;
      if ("kind" in result) {
        setPicture(result);
        setMistake(null);
        return;
      }
      timer = window.setTimeout(() => {
        setPicture(null);
        setMistake(result);
      }, SETTLE_MS);
    });
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [kind, source, idPrefix]);
  return { picture, mistake };
}

function Label({ lines, x, y, fontSize, fill, className }: { lines: string[]; x: number; y: number; fontSize: number; fill?: string; className: string }) {
  const step = fontSize * 1.25;
  const first = y - ((lines.length - 1) * step) / 2;
  return (
    <>
      {lines.map((line, index) => (
        <text key={index} className={className} x={x} y={first + index * step} fontSize={fontSize} style={{ fill }} textAnchor="middle" dominantBaseline="central">
          {line}
        </text>
      ))}
    </>
  );
}

function Shape({ shape }: { shape: DrawingShape }) {
  const { x, y, w, h, kind, fill, stroke } = shape;
  const paint = { className: "drawing-shape", style: { fill, stroke }, strokeDasharray: shape.dashed ? "6 4" : undefined };
  const cx = x + w / 2;
  const cy = y + h / 2;
  const cap = Math.min(h / 5, 16);
  const body = kind === "ellipse" ? <ellipse {...paint} cx={cx} cy={cy} rx={w / 2} ry={h / 2} />
    : kind === "diamond" ? <path {...paint} d={`M${cx},${y}L${x + w},${cy}L${cx},${y + h}L${x},${cy}Z`} />
      : kind === "cylinder" ? (
        <>
          <path {...paint} d={`M${x},${y + cap}A${w / 2},${cap} 0 0 1 ${x + w},${y + cap}V${y + h - cap}A${w / 2},${cap} 0 0 1 ${x},${y + h - cap}Z`} />
          <path {...paint} style={{ fill: "none", stroke }} d={`M${x},${y + cap}A${w / 2},${cap} 0 0 0 ${x + w},${y + cap}`} />
        </>
      )
        : kind === "text" ? null
          : <rect {...paint} x={x} y={y} width={w} height={h} rx={kind === "round" ? Math.min(12, h / 4) : 2} />;
  const { labelAt, fontSize } = shape;
  // Text on a colored box needs its own color, because the theme does not know the box.
  const ink = kind === "text" ? stroke : fill && labelAt !== "below" ? (brightness(fill) > 0.55 ? "#1b1b1b" : "#ffffff") : undefined;
  const lines = wrapLabel(shape.label, labelAt === "below" ? labelWidthBelow(shape) : kind === "diamond" ? w * 0.6 : w - 8, fontSize);
  const half = (lines.length * fontSize * 1.25) / 2;
  const middle = kind === "cylinder" ? cy + cap / 2 : cy;
  const labelY = { top: y + 8 + half, middle, bottom: y + h - 8 - half, below: y + h + 4 + half }[labelAt];
  return (
    <g transform={shape.angle ? `rotate(${shape.angle} ${cx} ${cy})` : undefined}>
      {body}
      {shape.label ? <Label className="drawing-label" lines={lines} x={cx} y={labelY} fontSize={fontSize} fill={ink} /> : null}
    </g>
  );
}

function pathOf({ points, smooth }: DrawingLine): string {
  const at = ([x, y]: Point) => `${x},${y}`;
  if (!smooth || points.length < 3) return `M${points.map(at).join("L")}`;
  const middles = points.slice(1, -1).map(([x, y], index) => {
    const next = points[index + 2];
    const end: Point = index === points.length - 3 ? next : [(x + next[0]) / 2, (y + next[1]) / 2];
    return `Q${at([x, y])} ${at(end)}`;
  });
  return `M${at(points[0])}${middles.join("")}`;
}

function middleOf(points: Point[]): Point {
  const lengths = points.slice(1).map((point, index) => Math.hypot(point[0] - points[index][0], point[1] - points[index][1]));
  let left = lengths.reduce((sum, length) => sum + length, 0) / 2;
  for (const [index, length] of lengths.entries()) {
    if (left <= length && length > 0) {
      const part = left / length;
      const [from, to] = [points[index], points[index + 1]];
      return [from[0] + (to[0] - from[0]) * part, from[1] + (to[1] - from[1]) * part];
    }
    left -= length;
  }
  return points[0];
}

function Drawing({ page }: { page: DrawingPage }) {
  const marker = `arrow-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  return (
    <svg viewBox={`0 0 ${page.width} ${page.height}`} width={page.width} height={page.height}>
      <defs>
        <marker id={marker} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0L10,5L0,10Z" fill="context-stroke" />
        </marker>
      </defs>
      {page.shapes.map((shape) => <Shape key={shape.id} shape={shape} />)}
      {page.lines.map((line) => (
        <path
          key={line.id}
          className="drawing-line"
          d={pathOf(line)}
          style={{ stroke: line.stroke }}
          strokeDasharray={line.dashed ? "6 4" : undefined}
          markerStart={line.startArrow ? `url(#${marker})` : undefined}
          markerEnd={line.endArrow ? `url(#${marker})` : undefined}
        />
      ))}
      {page.lines.filter((line) => line.label).map((line) => {
        const [x, y] = middleOf(line.points);
        return <Label key={line.id} className="drawing-label drawing-line-label" lines={wrapLabel(line.label, 180, 12)} x={x} y={y} fontSize={12} />;
      })}
    </svg>
  );
}

function PictureView({ picture, page, name }: { picture: Picture; page: number; name: string }) {
  const common = { className: "rich-diagram-drawing", role: "img", "aria-label": name };
  if (picture.kind === "svg") return <div {...common} data-testid="rich-diagram-drawing" dangerouslySetInnerHTML={{ __html: picture.svg }} />;
  return <div {...common} data-testid="rich-diagram-drawing"><Drawing page={picture.pages[page]} /></div>;
}

export function DiagramBlock({ kind, source }: { kind: DiagramKind; source: string }) {
  const { picture, mistake } = useDiagram(kind, source);
  const [codeOpen, setCodeOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [chosenPage, setChosenPage] = useState(0);
  const dialog = useRef<HTMLDialogElement>(null);
  const [enlarged, setEnlarged] = useState(false);
  const name = NAMES[kind];

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1600);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const pages = picture?.kind === "pages" ? picture.pages : [];
  const page = Math.min(chosenPage, Math.max(0, pages.length - 1));
  const counts = useMemo(() => {
    if (!picture) return { nodes: 0, edges: 0 };
    return picture.kind === "svg" ? picture : { nodes: picture.pages[page].shapes.length, edges: picture.pages[page].lines.length };
  }, [picture, page]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(source);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };
  const movePage = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const next = (page + step + pages.length) % pages.length;
    setChosenPage(next);
    event.currentTarget.querySelectorAll<HTMLButtonElement>("[role=tab]")[next]?.focus();
  };

  const showCode = codeOpen || mistake !== null;
  return (
    <figure
      className="rich-diagram"
      data-testid={mistake ? "rich-diagram-fallback" : "rich-diagram"}
      data-diagram-kind={kind}
      data-diagram-nodes={counts.nodes}
      data-diagram-edges={counts.edges}
    >
      <figcaption className="rich-diagram-head">
        <span className="rich-diagram-name">{name}</span>
        {picture && !mistake ? (
          <>
            <button type="button" className="rich-code-copy" data-testid="rich-diagram-toggle" onClick={() => setCodeOpen((open) => !open)}>
              {codeOpen ? "Show diagram" : "Show code"}
            </button>
            <button
              type="button"
              className="rich-code-copy"
              data-testid="rich-diagram-enlarge"
              aria-label="Enlarge"
              title="Enlarge"
              onClick={() => {
                setEnlarged(true);
                dialog.current?.showModal();
              }}
            >
              <Maximize2 size={13} aria-hidden="true" />
            </button>
          </>
        ) : null}
        <button type="button" className="rich-code-copy" data-testid="rich-diagram-copy" aria-label="Copy code" onClick={() => void copy()}>
          {copied ? "Copied" : <Copy size={13} aria-hidden="true" />}
        </button>
      </figcaption>
      {pages.length > 1 && !showCode ? (
        <div className="rich-diagram-pages" role="tablist" aria-label="Pages" onKeyDown={movePage}>
          {pages.map((item, index) => (
            <button key={index} type="button" role="tab" aria-selected={index === page} tabIndex={index === page ? 0 : -1} onClick={() => setChosenPage(index)}>
              {item.name}
            </button>
          ))}
        </div>
      ) : null}
      {mistake ? (
        <p className="rich-diagram-mistake" role="note">
          <strong>{mistake.message}</strong> {mistake.detail}
        </p>
      ) : null}
      {!picture && !mistake ? (
        <p className="rich-diagram-wait" role="status"><span className="spinner" aria-hidden="true" /> Drawing the diagram</p>
      ) : null}
      {picture && !showCode ? <PictureView picture={picture} page={page} name={name} /> : null}
      {showCode ? <pre className="rich-diagram-code" data-testid="rich-diagram-code" tabIndex={0} aria-label={`${name} code`}>{source}</pre> : null}
      {picture ? (
        <dialog
          ref={dialog}
          className="rich-diagram-dialog"
          data-testid="rich-diagram-dialog"
          aria-label={name}
          onClose={() => setEnlarged(false)}
          onClick={(event) => {
            if (event.target === event.currentTarget) dialog.current?.close();
          }}
        >
          <button type="button" className="button button-ghost button-icon" data-testid="rich-diagram-dialog-close" aria-label="Close" onClick={() => dialog.current?.close()}>
            <X size={16} aria-hidden="true" />
          </button>
          {enlarged ? <PictureView picture={picture} page={page} name={name} /> : null}
        </dialog>
      ) : null}
    </figure>
  );
}
