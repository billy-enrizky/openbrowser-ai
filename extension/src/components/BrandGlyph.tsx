/*
 * The OpenBrowser mark without its tile: an open ring with a dot inside. It is the same
 * shape as icons/icon.svg, drawn in the current text colour so it follows the theme.
 * Geometry is the icon's 100 unit box, centred on 50, 50.
 */
export function BrandGlyph({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="16 16 68 68" aria-hidden="true" focusable="false" className="brand-glyph">
      <path
        d="M75.61 45.49A26 26 0 1 1 54.51 24.39"
        fill="none"
        stroke="currentColor"
        strokeWidth="12"
        strokeLinecap="round"
      />
      <circle cx="50" cy="50" r="11" fill="currentColor" />
    </svg>
  );
}
