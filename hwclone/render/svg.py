"""SVG output (viewBox in mm)."""

from __future__ import annotations

from pathlib import Path

from hwclone.render.common import (
    GRID_RGB,
    MARGIN_RGB,
    PAPERS,
    RULE_RGB,
    paper_lines,
    stroke_runs,
)
from hwclone.render.pen import CENTRE_FILL, INK, PAPER, footprint, pen_core
from hwclone.types import InkDocument


def _hex(rgb) -> str:
    r, g, b = (int(round(max(0.0, min(1.0, v)) * 255)) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _pts(a) -> str:
    return " ".join(f"{x:.3f},{y:.3f}" for x, y in a)


def render_svg(
    doc: InkDocument,
    path: str | Path | None = None,
    *,
    page: int = 0,
    paper: str = "ruled",
    pen_width_mm: float = 0.45,
    pressure_to_width: bool = True,
    centre_fill: float = CENTRE_FILL,
    ink: tuple[float, float, float] = INK,
) -> str:
    """Render one page of ``doc`` as an SVG string (and write it to ``path`` if given)."""
    if paper not in PAPERS:
        raise ValueError(f"paper must be one of {PAPERS}")
    pg = doc.pages[page]
    W, H = pg.width_mm, pg.height_mm
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}mm" height="{H:g}mm" '
        f'viewBox="0 0 {W:g} {H:g}">',
        f'<rect x="0" y="0" width="{W:g}" height="{H:g}" fill="{_hex(PAPER)}"/>',
    ]
    hs, vs, margin = paper_lines(pg, paper)
    if hs or vs:
        col = _hex(GRID_RGB if paper == "grid" else RULE_RGB)
        out.append(f'<g stroke="{col}" stroke-width="0.15" fill="none">')
        out += [f'<line x1="0" y1="{y:.3f}" x2="{W:g}" y2="{y:.3f}"/>' for y in hs]
        out += [f'<line x1="{x:.3f}" y1="0" x2="{x:.3f}" y2="{H:g}"/>' for x in vs]
        out.append("</g>")
    if margin is not None:
        out.append(
            f'<line x1="{margin:.3f}" y1="0" x2="{margin:.3f}" y2="{H:g}" '
            f'stroke="{_hex(MARGIN_RGB)}" stroke-width="0.2"/>'
        )
    out.append(
        f'<g fill="none" stroke="{_hex(ink)}" stroke-linecap="round" stroke-linejoin="round">'
    )
    for s in pg.strokes:
        if pressure_to_width:
            mark = footprint(s, pen_width_mm, ink)
            if mark is not None:
                pts, colour = mark
                out.append(f'<polygon points="{_pts(pts)}" stroke="none" fill="{_hex(colour)}"/>')
                core = pen_core(s, pen_width_mm, colour, centre_fill)
                if core is not None:
                    xy, thickness, tint = core
                    out.append(
                        f'<polyline points="{_pts(xy)}" stroke="{_hex(tint)}" '
                        f'stroke-width="{thickness:.3f}"/>'
                    )
            continue
        for pts, w in stroke_runs(s, pen_width_mm, False):
            coords = _pts(pts)
            if len(pts) == 1:
                coords += f" {pts[0][0] + 1e-3:.3f},{pts[0][1]:.3f}"
            out.append(f'<polyline points="{coords}" stroke-width="{w:.3f}"/>')
    out += ["</g>", "</svg>"]
    text = "\n".join(out)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text
