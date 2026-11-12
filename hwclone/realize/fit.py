"""Geometry helpers: canonical -> page fitting, speed/pressure synthesis (pure numpy)."""

from __future__ import annotations

import math

import numpy as np

from hwclone.types import Box, PenStroke


def to4(strokes) -> list[np.ndarray]:
    """Normalise any (N,2)/(N,4) stroke list to float64 (N,4) arrays [x, y, t, p] (NaN padded)."""
    out = []
    for s in strokes or []:
        a = np.asarray(s, dtype=float)
        if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] < 2:
            continue
        if a.shape[1] == 2:
            a = np.column_stack([a, np.full(len(a), np.nan), np.full(len(a), np.nan)])
        elif a.shape[1] == 3:
            a = np.column_stack([a, np.full(len(a), np.nan)])
        out.append(a[:, :4].copy())
    return out


def bbox(strokes: list[np.ndarray]) -> tuple[float, float, float, float]:
    allp = np.vstack([s[:, :2] for s in strokes])
    return (
        float(allp[:, 0].min()),
        float(allp[:, 1].min()),
        float(allp[:, 0].max()),
        float(allp[:, 1].max()),
    )


def core_bbox(strokes: list[np.ndarray], min_frac: float = 0.05):
    """bbox ignoring stray strokes shorter than ``min_frac`` of the total ink length."""
    lens = [
        float(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1).sum()) if len(s) > 1 else 0.0
        for s in strokes
    ]
    total = sum(lens)
    keep = [s for s, n in zip(strokes, lens, strict=True) if n >= min_frac * total]
    return bbox(keep or strokes)


def fit_text(strokes, *, x0, baseline_y, x_height_mm, box_w, slant_rad=0.0) -> list[np.ndarray]:
    """Word/symbol fit (Unit contract): x-height -> x_height_mm, baseline -> baseline_y,
    left edge -> x0,
    x compression when natural width exceeds box_w by >10 %. Slant = shear about the baseline."""
    k = math.tan(slant_rad) if slant_rad else 0.0
    sh = []
    for s in strokes:
        a = s.copy()
        a[:, 0] = a[:, 0] + k * a[:, 1]
        sh.append(a)
    xmin, _, xmax, _ = bbox(sh)
    width = (xmax - xmin) * x_height_mm
    sx = box_w / width if (box_w > 0 and width > 1.1 * box_w) else 1.0
    out = []
    for a in sh:
        b = a.copy()
        b[:, 0] = x0 + (a[:, 0] - xmin) * x_height_mm * sx
        b[:, 1] = baseline_y - a[:, 1] * x_height_mm
        out.append(b)
    return out


def fit_symbol(strokes, box: Box, *, x_height_mm, baseline_y, slant_rad=0.0) -> list[np.ndarray]:
    """Symbol fit to the layout ``box`` (D-55), independent of the source's canonical scale.

    Normal glyphs: uniform scale so ink height == box.h, ink bottom on box bottom, centred
    horizontally; width capped at 1.3 box.w (uniform down-scale). Flat boxes (box.h < 0.35
    x-height, e.g. '-', '=') fit by width and are centred vertically. Tiny glyphs (canonical ink
    height < 0.3: '.', ',', quote marks) keep the x-height/baseline placement."""
    k = math.tan(slant_rad) if slant_rad else 0.0
    sh = []
    for s in strokes:
        a = s.copy()
        a[:, 0] = a[:, 0] + k * a[:, 1]
        sh.append(a)
    xmin, ymin, xmax, ymax = core_bbox(sh)
    w, h = xmax - xmin, ymax - ymin
    if box.w <= 0 or box.h <= 0 or (h < 0.3 and box.h >= 0.35 * x_height_mm):
        return fit_text(
            strokes,
            x0=box.x,
            baseline_y=baseline_y,
            x_height_mm=x_height_mm,
            box_w=box.w,
            slant_rad=slant_rad,
        )
    flat = box.h < 0.35 * x_height_mm
    if flat:
        sc = box.w / w if w > 1e-6 else box.h / max(h, 1e-6)
    else:
        sc = box.h / max(h, 1e-6)
        if w * sc > 1.3 * box.w and w > 1e-6:
            sc = 1.3 * box.w / w
    cx = box.x + box.w / 2 - (xmin + xmax) / 2 * sc
    cy = box.y + box.h / 2 + (ymin + ymax) / 2 * sc if flat else box.y1 + ymin * sc
    out = []
    for a in sh:
        b = a.copy()
        b[:, 0] = cx + a[:, 0] * sc
        b[:, 1] = cy - a[:, 1] * sc
        out.append(b)
    return out


def fit_box(strokes, box: Box, max_aspect: float = 1.25) -> list[np.ndarray]:
    """Non-uniform scale so the ink bbox fills ``box``; aspect change limited to ``max_aspect``
    (the glyph is then centred in the box along the unconstrained axis)."""
    xmin, ymin, xmax, ymax = bbox(strokes)
    w, h = xmax - xmin, ymax - ymin
    eps = 1e-6
    sx = box.w / w if w > eps else None
    sy = box.h / h if h > eps else None
    if sx is None and sy is None:
        sx = sy = 1.0
    elif sx is None:
        sx = sy
    elif sy is None:
        sy = sx
    else:
        r = sx / sy
        if r > max_aspect:
            sx = max_aspect * sy
        elif r < 1.0 / max_aspect:
            sy = sx * max_aspect
    cx = box.x + box.w / 2 - (xmin + xmax) / 2 * sx
    cy = box.y + box.h / 2 + (ymin + ymax) / 2 * sy
    out = []
    for a in strokes:
        b = a.copy()
        b[:, 0] = cx + a[:, 0] * sx
        b[:, 1] = cy - a[:, 1] * sy
        out.append(b)
    return out


def _apply_complex(strokes, a: complex, b: complex, flip_y: bool = True) -> list[np.ndarray]:
    out = []
    for s in strokes:
        z = s[:, 0] + 1j * (-s[:, 1] if flip_y else s[:, 1])
        w = a * z + b
        t = s.copy()
        t[:, 0], t[:, 1] = w.real, w.imag
        out.append(t)
    return out


def place_two_terminal(strokes, start, end) -> list[np.ndarray]:
    """Canonical (0,0)->start, (1,0)->end; canonical 'up' becomes the left-hand normal of start->end
    as seen on the page (y down). A proper similarity (no reflection as seen on the page)."""
    s = complex(*start)
    e = complex(*end)
    d = e - s
    # canonical y up == page -y: use flip_y so z = x - i*y, then w = d*z + s.
    return _apply_complex(strokes, d, s, flip_y=True)


def fit_similarity(src: dict[str, tuple[float, float]], dst: dict[str, tuple[float, float]]):
    """Best-fit complex similarity w = a z + b between named anchor sets (canonical y flipped)."""
    names = [n for n in src if n in dst]
    if len(names) < 2:
        return None
    z = np.array([complex(src[n][0], -src[n][1]) for n in names])
    w = np.array([complex(*dst[n]) for n in names])
    zm, wm = z.mean(), w.mean()
    den = float(np.sum(np.abs(z - zm) ** 2))
    if den < 1e-12:
        return None
    a = np.sum(np.conj(z - zm) * (w - wm)) / den
    return a, wm - a * zm


def place_multi(
    strokes, frame, anchors, box: Box, rotation_deg: float, target_anchors
) -> list[np.ndarray]:
    """Multi-terminal part: best-fit similarity from canonical anchors to ``target_anchors``
    (>=2 common
    names), else uniform fit of the canonical frame, rotated counter-clockwise (as seen on
    the page) by ``rotation_deg`` about the box centre,
    into ``box`` (box = footprint after rotation)."""
    if target_anchors:
        fit = fit_similarity(anchors, {k: tuple(v) for k, v in target_anchors.items()})
        if fit is not None:
            return _apply_complex(strokes, *fit)
    W, H = frame
    th = math.radians(rotation_deg)
    # ``box`` is the page footprint *after* rotation: fit the rotated frame extents into it
    ew = W * abs(math.cos(th)) + H * abs(math.sin(th))
    eh = W * abs(math.sin(th)) + H * abs(math.cos(th))
    sc = min(box.w / ew if box.w > 0 else math.inf, box.h / eh if box.h > 0 else math.inf)
    if not math.isfinite(sc):
        sc = max(box.w, box.h, 1.0) / max(ew, eh)
    rot = complex(math.cos(th), -math.sin(th))
    centre = complex(box.x + box.w / 2, box.y + box.h / 2)
    c0 = complex(W / 2, -H / 2)
    a = sc * rot
    return _apply_complex(strokes, a, centre - a * c0)


# ----------------------------------------------------------------------------- speed / pressure
def _smooth(v: np.ndarray, k: int = 5) -> np.ndarray:
    if len(v) < 3 or k < 2:
        return v
    pad = np.pad(v, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")[: len(v)]


def speed_and_pressure(
    a: np.ndarray,
    *,
    base_speed: float,
    speed_std: float,
    rng: np.random.Generator,
    has_pressure: bool = False,
    pressure_mean: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-point speed (mm/s) and pressure for a page-space (N,4) stroke [x, y, t_s, p].

    Speed: from finite canonical timing (distance / dt, smoothed, clipped to [3, 400]) else
    ``base_speed`` * per-stroke lognormal factor * curvature slowdown * start/end ramps.
    Pressure: canonical p if finite; otherwise synthesized: slower = heavier,
    p = clip(centre - 0.3 * (speed / base - 1), 0.35, 0.8) with centre 0.575 (no real pressure data)
    or ``pressure_mean`` (has_pressure; clipped to [0.1, 1]).
    """
    pts = a[:, :2]
    n = len(pts)
    t, p = a[:, 2], a[:, 3]
    if n < 2:
        speed = np.full(n, base_speed)
    else:
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if np.all(np.isfinite(t)) and t[-1] - t[0] > 1e-6:
            v = seg / np.maximum(np.diff(t), 1e-3)
            v = np.clip(v, 3.0, 400.0)
            speed = _smooth(np.concatenate([[v[0]], v]))
        else:
            rel = min(speed_std / max(base_speed, 1e-6), 0.6)
            fac = math.exp(rng.normal(0.0, 0.5 * rel))
            ang = np.zeros(n)
            if n >= 3:
                d = np.diff(pts, axis=0)
                h = np.arctan2(d[:, 1], d[:, 0])
                turn = np.abs((np.diff(h) + math.pi) % (2 * math.pi) - math.pi)
                ang[1:-1] = turn
            slow = 1.0 - 0.55 * np.clip(_smooth(ang, 3) / (math.pi / 2), 0.0, 1.0)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            L = s[-1]
            ramp = max(min(1.5, L / 3), 1e-6)
            r = 0.4 + 0.6 * np.clip(np.minimum(s, L - s) / ramp, 0.0, 1.0)
            speed = np.maximum(base_speed * fac * slow * r, 3.0)
    if n and np.all(np.isfinite(p)):
        pr = np.clip(p, 0.0, 1.0)
    else:
        ratio = speed / max(base_speed, 1e-6)
        if has_pressure:
            pr = np.clip(pressure_mean - 0.3 * (ratio - 1.0), 0.1, 1.0)
        else:
            pr = np.clip(0.575 - 0.3 * (ratio - 1.0), 0.35, 0.8)
        if n and np.any(np.isfinite(p)):
            pr = np.where(np.isfinite(p), np.clip(p, 0, 1), pr)
    return speed, pr


def make_pen(a: np.ndarray, unit_id: str | None, **kw) -> PenStroke:
    speed, pr = speed_and_pressure(a, **kw)
    return PenStroke(points=a[:, :2].copy(), pressure=pr, speed=speed, unit_id=unit_id)


def complete_pen(ps: PenStroke, unit_id: str | None, **kw) -> PenStroke:
    """Fill missing speed / pressure of a stroke returned by a LineStyler."""
    pts = np.asarray(ps.points, float).reshape(-1, 2)
    a = np.column_stack([pts, np.full(len(pts), np.nan), np.full(len(pts), np.nan)])
    if ps.pressure is not None and len(ps.pressure) == len(pts):
        a[:, 3] = ps.pressure
    speed, pr = speed_and_pressure(a, **kw)
    if ps.speed is not None and len(ps.speed) == len(pts):
        speed = np.asarray(ps.speed, float)
    return PenStroke(points=pts, pressure=pr, speed=speed, unit_id=unit_id)
