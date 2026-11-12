"""Shared render helpers: stroke -> constant-width runs, paper geometry."""

from __future__ import annotations

import numpy as np

from hwclone.types import InkPage, PenStroke, Ruling

PAPERS = ("ruled", "plain", "grid")
RULE_RGB = (0.68, 0.80, 0.93)
MARGIN_RGB = (0.90, 0.45, 0.45)
GRID_RGB = (0.80, 0.86, 0.92)
GRID_MM = 5.0
WIDTH_QUANT = 0.02  # mm; widths are quantised to this to merge runs


def width_for_pressure(p: np.ndarray | float, pen_width_mm: float) -> np.ndarray | float:
    return pen_width_mm * (0.6 + 0.8 * np.asarray(p, dtype=float))


def stroke_runs(
    s: PenStroke, pen_width_mm: float, pressure_to_width: bool = True
) -> list[tuple[np.ndarray, float]]:
    """Split a stroke into ``(points (M,2), width_mm)`` runs of (quantised) equal width.

    No pressure, or ``pressure_to_width`` False -> one run at ``pen_width_mm``. Pressure that
    does not vary beyond one quantum -> one run at the mean-pressure width. Otherwise segments are
    merged while their quantised width is equal (adjacent runs share an endpoint).
    """
    pts = np.asarray(s.points, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return []
    if s.pressure is None or not pressure_to_width or len(pts) < 2:
        w = pen_width_mm
        if s.pressure is not None and pressure_to_width and len(s.pressure):
            w = float(width_for_pressure(float(np.nanmean(s.pressure)), pen_width_mm))
        return [(pts, w)]
    p = np.nan_to_num(np.asarray(s.pressure, dtype=float), nan=0.5)
    if len(p) != len(pts):
        p = np.full(len(pts), float(p.mean()) if len(p) else 0.5)
    seg_w = width_for_pressure((p[:-1] + p[1:]) / 2, pen_width_mm)
    q = np.round(seg_w / WIDTH_QUANT).astype(int)
    if q.min() == q.max():
        return [(pts, float(q[0] * WIDTH_QUANT))]
    runs = []
    start = 0
    for i in range(1, len(q) + 1):
        if i == len(q) or q[i] != q[start]:
            runs.append((pts[start : i + 1], float(q[start] * WIDTH_QUANT)))
            start = i
    return runs


def paper_lines(page: InkPage, paper: str):
    """Return (horizontal y list, vertical x list, margin x or None) in mm for the paper style."""
    if paper == "plain":
        return [], [], None
    if paper == "grid":
        hs = list(np.arange(0.0, page.height_mm + 1e-6, GRID_MM))
        vs = list(np.arange(0.0, page.width_mm + 1e-6, GRID_MM))
        return hs, vs, None
    r = page.ruling or Ruling()
    sp = max(r.line_spacing_mm, 1.0)
    y = r.first_line_y_mm % sp
    hs = list(np.arange(y if y > 1e-6 else sp, page.height_mm, sp))
    return hs, [], r.margin_left_mm - 3.0
