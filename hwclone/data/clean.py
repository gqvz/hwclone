"""Raw capture strokes (CSS px, y down) -> cleaned strokes in mm (y down)."""

from __future__ import annotations

import numpy as np

from hwclone.schema import Sample, Session
from hwclone.schema.models import Stroke

DOT_MAX_MM = 1.0  # taps with total extent below this are kept as dots


def clean_stroke(
    points_px: np.ndarray, *, min_points: int = 2, dedupe_eps_px: float = 0.3
) -> np.ndarray | None:
    """Drop consecutive near-duplicate points of a raw ``(N,4)`` ``[x_px, y_px, t_ms, p]`` stroke.

    The first and last point are always kept. Returns ``None`` when fewer than ``min_points``
    points remain. Geometry stays in px (unit conversion is done in :func:`clean_sample`).
    """
    pts = np.asarray(points_px, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return None
    if pts.shape[1] < 4:
        pts = np.hstack([pts, np.full((len(pts), 4 - pts.shape[1]), np.nan)])
    n = len(pts)
    keep = [0]
    for i in range(1, n - 1):
        if np.hypot(*(pts[i, :2] - pts[keep[-1], :2])) >= dedupe_eps_px:
            keep.append(i)
    if n > 1:
        close = np.hypot(*(pts[-1, :2] - pts[keep[-1], :2])) < dedupe_eps_px
        if not close:
            keep.append(n - 1)
        elif len(keep) > 1:
            keep[-1] = n - 1  # keep the true endpoint
    out = pts[keep]
    if len(out) < min_points:
        return None
    return out


def _is_palm(stroke: Stroke, session: Session) -> bool:
    pr = session.palm_rejection
    if not pr.enabled or stroke.pointer_type != "touch":
        return False
    w = stroke.contact_w_px or 0.0
    h = stroke.contact_h_px or 0.0
    return max(w, h) > pr.max_contact_px


def _clean_one(stroke: Stroke, session: Session) -> np.ndarray | None:
    if not stroke.points or _is_palm(stroke, session):
        return None
    raw = np.asarray(stroke.points, dtype=np.float64)
    ppm = session.device.px_per_mm
    cleaned = clean_stroke(raw, min_points=2, dedupe_eps_px=0.3)
    if cleaned is None:
        # tap (or a stroke that collapsed to one spot): keep as a dot if tiny
        ext = np.ptp(raw[:, :2], axis=0).max() / ppm
        if ext >= DOT_MAX_MM:
            return None
        cleaned = raw[:1].copy()
        cleaned[0, :2] = raw[:, :2].mean(axis=0)
        cleaned[0, 3] = raw[:, 3].mean()
        cleaned = cleaned.reshape(1, 4)
    out = cleaned.copy()
    out[:, 0] = cleaned[:, 0] / ppm
    out[:, 1] = cleaned[:, 1] / ppm
    out[:, 2] = cleaned[:, 2] / 1000.0
    if not stroke.pressure_reported:
        out[:, 3] = np.nan
    return out


def clean_strokes_by_id(sample: Sample, session: Session) -> dict[int, np.ndarray]:
    """Cleaned strokes keyed by ``Stroke.id`` (drawing order kept); see :func:`clean_sample`."""
    if sample.status != "ok":
        return {}
    out: dict[int, np.ndarray] = {}
    for s in sample.strokes:
        c = _clean_one(s, session)
        if c is not None:
            out[s.id] = c
    return out


def clean_sample(sample: Sample, session: Session) -> list[np.ndarray]:
    """Cleaned strokes of a sample as ``(N,4)`` ``[x_mm, y_mm, t_s, p]`` (y down, mm).

    - ``touch`` strokes are dropped when palm rejection is enabled and the contact size exceeds
      ``palm_rejection.max_contact_px``;
    - near-duplicate points are removed; taps with extent < 1 mm are kept as single-point dots
      (shape ``(1,4)``), longer 1-point strokes are dropped;
    - ``t_s`` is seconds since the sample start; pressure is NaN unless ``pressure_reported``
      (DECISIONS D-10).
    """
    return list(clean_strokes_by_id(sample, session).values())
