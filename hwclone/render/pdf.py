"""Vector PDF output (reportlab)."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from hwclone.render.common import (
    GRID_RGB,
    MARGIN_RGB,
    PAPERS,
    RULE_RGB,
    paper_lines,
    stroke_runs,
)
from hwclone.render.pen import CENTRE_FILL, INK, PAPER, footprint, pen_core
from hwclone.types import InkDocument, PenStroke


def draw_pen(
    c: canvas.Canvas, stroke: PenStroke, width: float, ink=INK, centre_fill=CENTRE_FILL
) -> None:
    """Draw a ballpoint stroke in top-left millimetre coordinates."""
    mark = footprint(stroke, width, ink)
    if mark is None:
        return
    points, colour = mark
    c.setFillColorRGB(*colour)
    path = c.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    path.close()
    c.drawPath(path, stroke=0, fill=1, fillMode=1)
    core = pen_core(stroke, width, colour, centre_fill)
    if core is not None:
        xy, thickness, tint = core
        c.setLineWidth(thickness)
        c.setStrokeColorRGB(*tint)
        path = c.beginPath()
        path.moveTo(*xy[0])
        for point in xy[1:]:
            path.lineTo(*point)
        c.drawPath(path, stroke=1, fill=0)


def render_pdf(
    doc: InkDocument,
    path: str | Path,
    *,
    paper: str = "ruled",
    pen_width_mm: float = 0.45,
    pressure_to_width: bool = True,
    centre_fill: float = CENTRE_FILL,
    ink: tuple[float, float, float] = INK,
) -> Path:
    """Write ``doc`` as a multi-page vector PDF (one page per InkPage, mm page sizes, y flipped)."""
    if paper not in PAPERS:
        raise ValueError(f"paper must be one of {PAPERS}")
    path = Path(path)
    pages = doc.pages or []
    if not pages:
        raise ValueError("document has no pages")
    c = canvas.Canvas(str(path), pagesize=(pages[0].width_mm * mm, pages[0].height_mm * mm))
    c.setTitle("hwclone")
    for pg in pages:
        c.setPageSize((pg.width_mm * mm, pg.height_mm * mm))
        c.saveState()
        c.translate(0, pg.height_mm * mm)
        c.scale(mm, -mm)  # now: user units = mm, origin top-left, y down
        c.setFillColorRGB(*PAPER)
        c.rect(0, 0, pg.width_mm, pg.height_mm, stroke=0, fill=1)
        c.setLineCap(1)
        c.setLineJoin(1)
        hs, vs, margin = paper_lines(pg, paper)
        if hs or vs:
            c.setStrokeColorRGB(*(GRID_RGB if paper == "grid" else RULE_RGB))
            c.setLineWidth(0.15)
            for y in hs:
                c.line(0, float(y), pg.width_mm, float(y))
            for x in vs:
                c.line(float(x), 0, float(x), pg.height_mm)
        if margin is not None:
            c.setStrokeColorRGB(*MARGIN_RGB)
            c.setLineWidth(0.2)
            c.line(margin, 0, margin, pg.height_mm)
        c.setStrokeColorRGB(*ink)
        for s in pg.strokes:
            if pressure_to_width:
                draw_pen(c, s, pen_width_mm, ink, centre_fill)
                continue
            for pts, w in stroke_runs(s, pen_width_mm, pressure_to_width):
                c.setLineWidth(w)
                p = c.beginPath()
                p.moveTo(float(pts[0, 0]), float(pts[0, 1]))
                if len(pts) == 1:
                    p.lineTo(float(pts[0, 0]) + 1e-3, float(pts[0, 1]))  # dot (round cap)
                for q in pts[1:]:
                    p.lineTo(float(q[0]), float(q[1]))
                c.drawPath(p, stroke=1, fill=0)
        c.restoreState()
        c.showPage()
    c.save()
    return path
