import { act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it } from "vitest";
import { BrandGlyph } from "./BrandGlyph";

describe("BrandGlyph", () => {
  it("draws an open ring with a dot in the current text colour and hides from screen readers", async () => {
    const container = document.createElement("div");
    const root = createRoot(container);
    await act(async () => {
      root.render(<BrandGlyph size={20} />);
    });
    const svg = container.querySelector("svg") as SVGElement;
    expect(svg.getAttribute("width")).toBe("20");
    expect(svg.getAttribute("aria-hidden")).toBe("true");
    const ring = svg.querySelector("path") as SVGPathElement;
    expect(ring.getAttribute("stroke")).toBe("currentColor");
    expect(ring.getAttribute("fill")).toBe("none");
    expect(ring.getAttribute("stroke-linecap")).toBe("round");
    const dot = svg.querySelector("circle") as SVGCircleElement;
    expect(dot.getAttribute("fill")).toBe("currentColor");
    expect(svg.querySelectorAll("path, circle, rect")).toHaveLength(2);
    await act(async () => root.unmount());
  });
});
