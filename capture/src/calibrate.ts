export const CARD_WIDTH_MM = 85.6;

/** Pixel width of a rectangle matched to a credit card -> CSS px per mm. */
export function pxPerMmFromCardWidth(widthPx: number): number {
  if (!(widthPx > 0)) throw new Error('width must be positive');
  return widthPx / CARD_WIDTH_MM;
}

/** Canvas ruling in CSS px derived from settings and canvas size. */
export function rulingFor(widthPx: number, heightPx: number, pxPerMm: number, spacingMm: number) {
  const line_spacing_px = Math.round(spacingMm * pxPerMm * 10) / 10;
  return {
    width_px: Math.round(widthPx),
    height_px: Math.round(heightPx),
    line_spacing_px,
    first_line_y_px: Math.round(line_spacing_px * 1.1 * 10) / 10,
    margin_left_px: Math.round(10 * pxPerMm * 10) / 10,
  };
}
