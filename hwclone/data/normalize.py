"""Geometry normalisation: resampling, slant, baseline / x-height, canonical space.

Conventions: :func:`estimate_slant`, :func:`deslant` and :func:`estimate_baseline_and_xheight`
work on strokes with **y up** by default (``y_up=True``). ``normalize_line`` takes mm with
**y down** (capture/page convention) and returns canonical space (y up, baseline 0, x-height 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

MAX_SLANT_RAD = np.deg2rad(35.0)


@dataclass
class NormInfo:
    """How a line was mapped to canonical space (all in the original mm / y-down frame)."""

    scale_mm: float  # x-height in mm == one canonical unit
    slant_rad: float  # removed slant, positive = right-leaning
    baseline_mm: float  # y (down) of the baseline in the input
    x0_mm: float  # x of the left ink edge in the input


def resample(stroke: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a stroke ``(N,C)`` to (approximately) uniform arc-length ``spacing``.

    All columns are linearly interpolated (all-NaN columns stay NaN). End points are kept.
    Strokes with fewer than 2 points or zero length are returned unchanged.
    """
    s = np.asarray(stroke, dtype=np.float64)
    if len(s) < 2 or spacing <= 0:
        return s.copy()
    seg = np.hypot(*np.diff(s[:, :2], axis=0).T)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = arc[-1]
    if total <= 1e-12:
        return s[:1].copy() if len(s) else s.copy()
    n = max(2, int(np.ceil(total / spacing)) + 1)
    grid = np.linspace(0.0, total, n)
    out = np.empty((n, s.shape[1]))
    for c in range(s.shape[1]):
        col = s[:, c]
        ok = ~np.isnan(col)
        if ok.sum() == 0:
            out[:, c] = np.nan
        elif ok.all():
            out[:, c] = np.interp(grid, arc, col)
        else:
            out[:, c] = np.interp(grid, arc[ok], col[ok])
    return out


def _flip(strokes: list[np.ndarray], y_up: bool) -> list[np.ndarray]:
    if y_up:
        return [np.asarray(s, dtype=np.float64) for s in strokes]
    out = []
    for s in strokes:
        t = np.array(s, dtype=np.float64)
        t[:, 1] = -t[:, 1]
        out.append(t)
    return out


def _scale_ref(strokes: list[np.ndarray]) -> float:
    ys = np.concatenate([s[:, 1] for s in strokes])
    return max(1e-6, float(np.percentile(ys, 95) - np.percentile(ys, 5)))


def estimate_slant(strokes: list[np.ndarray], *, y_up: bool = True) -> float:
    """Dominant slant in radians (positive = leaning right), from near-vertical stroke segments.

    Strokes are resampled, every segment within 45 degrees of vertical is oriented upward, and the
    length-weighted histogram of its angle from vertical (1 degree bins, Gaussian-smoothed) is
    maximised; the result is the weighted mean within 8 degrees of the peak. Clamped to +-35 deg.
    Returns 0 for degenerate input.
    """
    strokes = [s for s in _flip(strokes, y_up) if len(s) >= 2]
    if not strokes:
        return 0.0
    spacing = _scale_ref(strokes) / 25.0
    angles, weights = [], []
    for s in strokes:
        r = resample(s, spacing)
        d = np.diff(r[:, :2], axis=0)
        flip = d[:, 1] < 0
        d[flip] *= -1.0
        ln = np.hypot(d[:, 0], d[:, 1])
        ang = np.arctan2(d[:, 0], d[:, 1])  # from vertical, + = right
        ok = (ln > 1e-9) & (np.abs(ang) < np.deg2rad(45.0))
        angles.append(ang[ok])
        weights.append(ln[ok])
    ang = np.concatenate(angles)
    w = np.concatenate(weights)
    if len(ang) < 3:
        return 0.0
    deg = np.rad2deg(ang)
    hist, edges = np.histogram(deg, bins=90, range=(-45, 45), weights=w)
    sm = gaussian_filter1d(hist, 1.5)
    centers = 0.5 * (edges[:-1] + edges[1:])
    peak = centers[int(np.argmax(sm))]
    near = np.abs(deg - peak) <= 8.0
    est = float(np.average(deg[near], weights=w[near])) if near.any() else float(peak)
    return float(np.clip(np.deg2rad(est), -MAX_SLANT_RAD, MAX_SLANT_RAD))


def deslant(
    strokes: list[np.ndarray], angle: float, *, origin_y: float = 0.0, y_up: bool = True
) -> list[np.ndarray]:
    """Shear strokes horizontally by ``-angle`` about ``y == origin_y`` (removes a right lean)."""
    out = []
    k = np.tan(angle)
    for s in strokes:
        t = np.array(s, dtype=np.float64)
        dy = t[:, 1] - origin_y
        t[:, 0] -= k * (dy if y_up else -dy)
        out.append(t)
    return out


def estimate_baseline_and_xheight(
    strokes: list[np.ndarray], *, y_up: bool = True
) -> tuple[float, float]:
    """Return ``(baseline_y, x_height)`` in the input units / orientation.

    Uses the arc-length-weighted y-density of the ink: the body of lowercase text is the densest
    band, bounded by sharp density drops at the baseline and x-height; ascenders/descenders and
    dots contribute little density. The density is clipped at 1.5x its median (flat letter tops
    would otherwise dominate) and the band is the contiguous region around the peak above half
    of the clip level. Falls back to 10/90 percentiles for tiny inputs.
    """
    strokes = [s for s in _flip(strokes, y_up) if len(s)]
    if not strokes:
        return 0.0, 1.0
    allp = np.concatenate([s[:, 1] for s in strokes])
    lo, hi = float(np.percentile(allp, 2)), float(np.percentile(allp, 98))
    rng = hi - lo
    if rng < 1e-9 or len(allp) < 8:
        b = float(np.percentile(allp, 10))
        h = max(1e-6, float(np.percentile(allp, 90)) - b)
        return (b, h) if y_up else (-b, h)
    spacing = _scale_ref(strokes) / 60.0
    ys = []
    for s in strokes:
        r = resample(s, spacing) if len(s) > 1 else s
        ys.append(r[:, 1])
    ys_all = np.concatenate(ys)
    nb = 120
    hist, edges = np.histogram(ys_all, bins=nb, range=(float(ys_all.min()), float(ys_all.max())))
    sm = gaussian_filter1d(hist.astype(float), 1.5)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # clip spikes (flat tops/bottoms of letters) so the body band is not defined by one bin
    clip = 1.5 * float(np.median(sm[sm > 0.1 * sm.max()]))
    sm = np.minimum(sm, clip)
    k = int(np.argmax(sm))
    thr = 0.5 * clip
    a = k
    while a > 0 and sm[a - 1] >= thr:
        a -= 1
    b = k
    while b < nb - 1 and sm[b + 1] >= thr:
        b += 1
    bw = edges[1] - edges[0]
    base = float(centers[a] - 0.5 * bw)
    top = float(centers[b] + 0.5 * bw)
    xh = max(top - base, 1e-6)
    return (base, xh) if y_up else (-base, xh)


def normalize_line(
    strokes_mm: list[np.ndarray], *, do_deslant: bool = True
) -> tuple[list[np.ndarray], NormInfo]:
    """Map a line (mm, y down, ``(N,4)`` strokes) to canonical space.

    y is flipped to y-up, the baseline moves to 0 and the x-height scales to 1, the slant is
    removed (about the baseline) when ``do_deslant``, x starts at 0 and time starts at 0.
    Pressure is untouched. Returns ``(canonical_strokes, NormInfo)``.
    """
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes_mm if len(s)]
    if not strokes:
        return [], NormInfo(1.0, 0.0, 0.0, 0.0)
    up = _flip(strokes, y_up=False)
    base, xh = estimate_baseline_and_xheight(up)
    slant = estimate_slant(up) if do_deslant else 0.0
    if do_deslant and slant != 0.0:
        up = deslant(up, slant, origin_y=base)
    x0 = min(float(s[:, 0].min()) for s in up)
    t_all = [s[:, 2] for s in up if s.shape[1] > 2 and not np.all(np.isnan(s[:, 2]))]
    t0 = min(float(np.nanmin(t)) for t in t_all) if t_all else 0.0
    out = []
    for s in up:
        c = s.copy()
        if c.shape[1] < 4:
            c = np.hstack([c, np.full((len(c), 4 - c.shape[1]), np.nan)])
        c[:, 0] = (c[:, 0] - x0) / xh
        c[:, 1] = (c[:, 1] - base) / xh
        c[:, 2] = c[:, 2] - t0
        out.append(c)
    # input x0 in original frame equals x0 (x is not flipped)
    return out, NormInfo(scale_mm=xh, slant_rad=slant, baseline_mm=-base, x0_mm=x0)
