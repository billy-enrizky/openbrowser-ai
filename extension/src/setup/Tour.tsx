import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { Button } from "../components/ui";
import "./setup.css";

export interface TourStop {
  target: string;
  title: string;
  text: string;
}

export const TOUR_STOPS: TourStop[] = [
  {
    target: ".composer",
    title: "Write what you want",
    text: "Use your own words. The agent works in your project.",
  },
  {
    target: "#at",
    title: "Show it a tab",
    text: "Type @ and pick an open tab.",
  },
  {
    target: "#many",
    title: "Use several agents",
    text: "Turn this on for a big task. The agents work at the same time.",
  },
  {
    target: "#nt",
    title: "Start something new",
    text: "Each thread is its own chat. Several can work at the same time.",
  },
];

const HOLE_PADDING = 6;
const TIP_GAP = 18;
const VIEWPORT_MARGIN = 16;
const TIP_WIDTH = 340;

function visibleTarget(selector: string): HTMLElement | null {
  if (typeof document === "undefined") return null;
  const element = document.querySelector(selector);
  if (!(element instanceof HTMLElement)) return null;
  if (element.closest("[hidden]")) return null;
  if (element.closest('[aria-hidden="true"]')) return null;
  const style = window.getComputedStyle(element);
  if (style.display === "none" || style.visibility === "hidden") return null;
  return element;
}

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => setReduced(query.matches);
    query.addEventListener?.("change", onChange);
    return () => query.removeEventListener?.("change", onChange);
  }, []);
  return reduced;
}

export function Tour({ stops, onDone }: { stops: TourStop[]; onDone: () => void }) {
  const [index, setIndex] = useState<number | null>(null);
  const [rect, setRect] = useState<DOMRect | null>(null);
  const [tipHeight, setTipHeight] = useState(0);
  const [closed, setClosed] = useState(false);
  const tipRef = useRef<HTMLDivElement>(null);
  const primaryRef = useRef<HTMLButtonElement>(null);
  const previousFocus = useRef<HTMLElement | null>(null);
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;
  const doneRef = useRef(false);
  const titleId = useId();
  const reducedMotion = useReducedMotion();

  const finish = useCallback(() => {
    if (doneRef.current) return;
    doneRef.current = true;
    setClosed(true);
    onDoneRef.current();
  }, []);

  const nextVisible = useCallback(
    (from: number): number => {
      for (let position = from; position < stops.length; position += 1) {
        if (visibleTarget(stops[position].target)) return position;
      }
      return -1;
    },
    [stops],
  );

  const advance = useCallback(
    (from: number) => {
      const found = nextVisible(from);
      if (found === -1) finish();
      else setIndex(found);
    },
    [finish, nextVisible],
  );

  useEffect(() => {
    previousFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    return () => {
      const previous = previousFocus.current;
      if (previous && previous.isConnected) previous.focus();
    };
  }, []);

  useEffect(() => {
    if (closed) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        finish();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [closed, finish]);

  useLayoutEffect(() => {
    if (closed || index !== null) return;
    advance(0);
  }, [advance, closed, index]);

  useLayoutEffect(() => {
    if (closed || index === null) return;
    const stop = stops[index];
    if (!stop) {
      advance(index + 1);
      return;
    }
    const element = visibleTarget(stop.target);
    if (!element) {
      advance(index + 1);
      return;
    }
    const measure = () => {
      const current = visibleTarget(stop.target);
      if (!current) {
        advance(index + 1);
        return;
      }
      setRect(current.getBoundingClientRect());
    };
    measure();
    window.addEventListener("resize", measure);
    window.addEventListener("scroll", measure, true);
    let observer: ResizeObserver | undefined;
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(measure);
      observer.observe(element);
    }
    return () => {
      window.removeEventListener("resize", measure);
      window.removeEventListener("scroll", measure, true);
      observer?.disconnect();
    };
  }, [advance, closed, index, stops]);

  useEffect(() => {
    if (closed || index === null) return;
    primaryRef.current?.focus();
  }, [closed, index]);

  useLayoutEffect(() => {
    if (closed || index === null) return;
    const height = tipRef.current?.offsetHeight ?? 0;
    if (height !== tipHeight) setTipHeight(height);
  }, [closed, index, rect, tipHeight]);

  if (closed || index === null) return null;
  const stop = stops[index];
  if (!stop) return null;

  const last = nextVisible(index + 1) === -1;
  const viewportWidth = typeof window === "undefined" ? 1280 : window.innerWidth;
  const viewportHeight = typeof window === "undefined" ? 800 : window.innerHeight;
  const holeStyle = rect
    ? {
        left: `${rect.left - HOLE_PADDING}px`,
        top: `${rect.top - HOLE_PADDING}px`,
        width: `${rect.width + HOLE_PADDING * 2}px`,
        height: `${rect.height + HOLE_PADDING * 2}px`,
        transition: reducedMotion ? "none" : undefined,
      }
    : { transition: reducedMotion ? "none" : undefined };
  const tipStyle = rect
    ? (() => {
        const below = rect.bottom + TIP_GAP + tipHeight < viewportHeight;
        const top = below ? rect.bottom + TIP_GAP : Math.max(VIEWPORT_MARGIN, rect.top - TIP_GAP - tipHeight);
        const maxLeft = Math.max(VIEWPORT_MARGIN, viewportWidth - TIP_WIDTH - VIEWPORT_MARGIN);
        const left = Math.min(Math.max(VIEWPORT_MARGIN, rect.left), maxLeft);
        return { top: `${top}px`, left: `${left}px`, transition: reducedMotion ? "none" : undefined };
      })()
    : { top: "0px", left: "0px", transition: reducedMotion ? "none" : undefined };

  return (
    <div className="tour" data-testid="tour" data-reduced-motion={reducedMotion ? "true" : "false"}>
      <div className="tour-shade" aria-hidden="true" />
      <div className="tour-hole" data-testid="tour-hole" aria-hidden="true" style={holeStyle} />
      <div
        className="tour-tip"
        data-testid="tour-tip"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        ref={tipRef}
        style={tipStyle}
      >
        <h2 id={titleId}>{stop.title}</h2>
        <p>{stop.text}</p>
        <div className="tour-actions">
          <Button ref={primaryRef} variant="primary" data-testid="tour-next" onClick={() => advance(index + 1)}>
            {last ? "Done" : "Next"}
          </Button>
          {last ? null : (
            <button type="button" className="tour-skip" data-testid="tour-skip" onClick={finish}>
              Skip the tour
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
