"""Handwriting realism: layout perturbations (before stroke generation) and fatigue (after)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, fields

import numpy as np

from hwclone.types import Page, PenStroke, StyleStats, Unit

_MODE_NOISE = {"neat": 0.6, "normal": 1.0, "rushed": 1.5}


@dataclass
class RealismParams:
    x_height_mm: float = 2.6
    pen_speed_mm_s: float = 35.0
    pen_speed_std_mm_s: float = 12.0
    slant_rad_mean: float = 0.10
    slant_rad_std: float = 0.04
    baseline_drift_mm_std: float = 0.35
    baseline_tilt_rad_std: float = 0.008
    word_gap_mm: float = 2.4
    word_gap_std_mm: float = 0.6
    size_jitter: float = 0.015  # relative std, clipped to +-3 %
    misalign_mm: float = 0.15  # per math symbol
    figure_shift_mm: float = 0.3  # per figure group (circuit / plot)
    max_baseline_offset_mm: float = 1.2
    has_pressure: bool = False
    pressure_mean: float = 0.5
    pressure_std: float = 0.0
    fatigue_strength: float = 0.5
    mode: str = "normal"

    @classmethod
    def from_stats(cls, stats: StyleStats, mode: str = "normal") -> RealismParams:
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in vars(stats).items() if k in names and k != "per_mode"}
        p = cls(**kw)
        p.mode = mode
        k = _MODE_NOISE.get(mode, 1.0)
        # mode scales the noise amplitudes unless per_mode overrides provide explicit values
        over = stats.per_mode.get(mode, {}) if stats.per_mode else {}
        for name in (
            "baseline_drift_mm_std",
            "baseline_tilt_rad_std",
            "slant_rad_std",
            "word_gap_std_mm",
            "size_jitter",
            "misalign_mm",
        ):
            setattr(p, name, getattr(p, name) * (1.0 if name in over else k))
        p.pen_speed_mm_s *= (
            {"neat": 0.85, "normal": 1.0, "rushed": 1.3}.get(mode, 1.0)
            if "pen_speed_mm_s" not in over
            else 1.0
        )
        for name, val in over.items():
            if name in names:
                setattr(p, name, float(val))
        p.fatigue_strength = float(over.get("fatigue_strength", 0.5 * k))
        # clamp stats-derived values: a messy recording must not produce wild handwriting
        p.slant_rad_std = min(p.slant_rad_std, 0.04)
        p.slant_rad_mean = float(np.clip(p.slant_rad_mean, -0.35, 0.35))
        p.baseline_drift_mm_std = min(p.baseline_drift_mm_std, 0.6)
        p.baseline_tilt_rad_std = min(p.baseline_tilt_rad_std, 0.012)
        p.word_gap_std_mm = min(p.word_gap_std_mm, 1.0)
        p.size_jitter = min(p.size_jitter, 0.04)
        return p


# ----------------------------------------------------------------------------- layout realism
def _shift_unit(u: Unit, dx: float, dy: float) -> None:
    u.box.x += dx
    u.box.y += dy
    if u.baseline_y is not None:
        u.baseline_y += dy
    if u.path is not None:
        u.path = np.asarray(u.path, float) + np.array([dx, dy])
    for key in ("start", "end"):
        if key in u.attrs and u.attrs[key] is not None:
            x, y = u.attrs[key]
            u.attrs[key] = (x + dx, y + dy)
    if u.attrs.get("anchors"):
        u.attrs["anchors"] = {n: (x + dx, y + dy) for n, (x, y) in u.attrs["anchors"].items()}


def _is_text(u: Unit) -> bool:
    return u.kind == "word" and (u.group or "").startswith("text")


def apply_layout_realism(page: Page, params: RealismParams, rng: np.random.Generator) -> Page:
    """Return a perturbed deep copy of ``page`` (the input is not modified)."""
    pg = copy.deepcopy(page)
    text_units = [u for u in pg.units if _is_text(u)]
    right_limit = max([u.box.x1 for u in text_units], default=pg.width_mm)

    lines: dict[str, list[Unit]] = {}
    for u in text_units:
        lines.setdefault(u.group or "text", []).append(u)
    cap = params.max_baseline_offset_mm
    rho = 0.92
    for _, units in sorted(lines.items()):
        units.sort(key=lambda u: u.box.x)
        tilt = rng.normal(0.0, params.baseline_tilt_rad_std)
        x_left = units[0].box.x
        walk = rng.normal(0.0, params.baseline_drift_mm_std)
        shift = 0.0
        last_x1 = None
        for u in units:
            walk = rho * walk + math.sqrt(1 - rho * rho) * rng.normal(
                0.0, params.baseline_drift_mm_std
            )
            dy = float(np.clip(walk + tilt * (u.box.x - x_left), -cap, cap))
            # word-gap jitter: cumulative shift of subsequent words
            if last_x1 is not None:
                gap = u.box.x - last_x1
                inc = rng.normal(0.0, params.word_gap_std_mm * 0.5)
                lo = -(gap - 0.5) if gap > 0.5 else 0.0
                shift += float(np.clip(inc, lo, 1.5))
            last_x1 = u.box.x1
            dx = shift
            if u.box.x1 + dx > right_limit:
                dx = max(right_limit - u.box.x1, min(0.0, shift))
            # size and slant
            jit = float(np.clip(rng.normal(0.0, params.size_jitter), -0.03, 0.03))
            xh = u.attrs.get("x_height_mm", params.x_height_mm)
            u.attrs["x_height_mm"] = xh * (1.0 + jit)
            u.attrs["slant_rad"] = float(
                params.slant_rad_mean + rng.normal(0.0, params.slant_rad_std)
            )
            _shift_unit(u, dx, dy)

    # math symbols: independent small misalignment; figures: one shift per group
    group_shift: dict[str, tuple[float, float]] = {}
    for u in pg.units:
        if _is_text(u):
            continue
        g = u.group or ""
        if g.startswith(("circuit", "plot", "fig")):
            if g not in group_shift:
                group_shift[g] = tuple(rng.normal(0.0, params.figure_shift_mm, 2))
            _shift_unit(u, *group_shift[g])
        elif u.kind in ("symbol", "word"):
            dx, dy = rng.normal(0.0, params.misalign_mm, 2)
            _shift_unit(u, float(dx), float(dy))
            xh = u.attrs.get("x_height_mm", params.x_height_mm)
            jit = float(np.clip(rng.normal(0.0, params.size_jitter), -0.03, 0.03))
            u.attrs["x_height_mm"] = xh * (1.0 + jit)
            u.attrs["slant_rad"] = float(
                params.slant_rad_mean + rng.normal(0.0, params.slant_rad_std)
            )
    return pg


def tilt_sign(paths: list[np.ndarray], rng: np.random.Generator, mode: str) -> None:
    """Rotate a nearly level operator about its centre, preserving natural slants."""
    if not paths:
        return
    bar = max(paths, key=lambda p: np.ptp(p[:, 0]))
    dx, dy = bar[-1, :2] - bar[0, :2]
    if abs(dx) < 1e-6 or abs(dy / dx) > 0.05:
        return
    target = rng.choice([-1, 1]) * rng.uniform(0.055, 0.095) * _MODE_NOISE[mode]
    angle = target - math.atan(dy / dx)
    c, s = math.cos(angle), math.sin(angle)
    xy = np.vstack(paths)[:, :2]
    centre = (xy.min(0) + xy.max(0)) / 2
    for path in paths:
        path[:, :2] = (path[:, :2] - centre) @ [[c, s], [-s, c]] + centre


def freehand_curve(
    xy: np.ndarray, rng: np.random.Generator, mode: str, axes: list[tuple[int, float]]
) -> np.ndarray:
    """Vary the sweep between fixed endpoints, extrema and axis crossings (mm)."""
    if len(xy) < 3:
        return xy
    delta = np.diff(xy, axis=0)
    arc = np.r_[0, np.cumsum(np.linalg.norm(delta, axis=1))]
    fixed = np.zeros(len(xy), dtype=bool)
    fixed[[0, -1]] = True
    fixed[1:-1] = delta[:-1, 1] * delta[1:, 1] <= 0
    for dim, value in axes:
        d = xy[:, dim] - value
        crossing = d[:-1] * d[1:] <= 0
        fixed[:-1] |= crossing
        fixed[1:] |= crossing
    # Ease into each anchor rather than creating a kink at the grid.
    before = np.maximum.accumulate(np.where(fixed, arc, 0))
    after = np.minimum.accumulate(np.where(fixed, arc, arc[-1])[::-1])[::-1]
    t = np.minimum(1, np.minimum(arc - before, after - arc) / 8)
    phase = rng.uniform(0, 2 * np.pi, 3)
    drift = 0.78 * np.sin(arc / 7 + phase[0]) + 0.36 * np.sin(arc / 3.6 + phase[1])
    drift += 0.12 * np.sin(arc / 1.8 + phase[2])
    normal = np.gradient(xy, axis=0)[:, ::-1] * [-1, 1]
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    # Keep a levelling-off curve from acquiring conspicuous extra peaks.
    drift *= np.clip(0.18 + 1.5 * np.abs(normal[:, 0]), 0, 1)
    return xy + normal * (drift * t**2 * (3 - 2 * t) * _MODE_NOISE[mode])[:, None]


def prose_rhythm(
    words: list[list[np.ndarray]],
    baseline: float,
    xh: float,
    pitch: float,
    params: RealismParams,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray] | None:
    """Adjust finished word paths in place (y down). Return an optional pen false start.

    Work on ink bounds after fitting/decoding: layout boxes do not predict the
    visible gaps. Keep both line ends fixed and borrow any correction space
    from the other gaps rather than overwriting text.
    """
    if len(words) < 2 or xh <= 0 or pitch <= 0:
        return None
    ink = [np.vstack(w) for w in words]
    left = np.array([p[:, 0].min() for p in ink])
    right = np.array([p[:, 0].max() for p in ink])
    gaps = left[1:] - right[:-1]
    if np.any(gaps <= 0):
        return None

    # A moving baseline follows the hand across multiple letters, not one
    # independent translation per glyph. Leave headroom for adjacent lines.
    strength = min(0.26, 1.35 * params.baseline_drift_mm_std / max(params.x_height_mm, 0.01))
    knots = np.arange(left[0], right[-1] + 5 * xh, 5 * xh)
    drift = np.clip(rng.normal(0, strength, len(knots)), -0.32, 0.32) * xh
    spread = min(0.5, 1.8 * params.word_gap_std_mm / max(params.word_gap_mm, 0.01))
    weights = rng.lognormal(0, spread, len(gaps))
    # Bound the cumulative shift by redistributing only the available whitespace.
    mean = gaps.mean()
    nominal = min(1.2 * mean, xh * params.word_gap_mm / max(params.x_height_mm, 0.01))
    floor = min(0.85 * mean, max(0.53 * nominal, 0.56 * mean))
    ceiling = max(1.15 * mean, min(1.94 * nominal, 1.82 * mean))
    target = gaps * weights
    target *= gaps.sum() / target.sum()
    target = np.clip(target, floor, ceiling)
    residual = gaps.sum() - target.sum()
    slack = ceiling - target if residual > 0 else target - floor
    target += residual * slack / slack.sum()
    rate = {"neat": 0.0, "normal": 0.005, "rushed": 0.012}[params.mode]
    correction = None
    if len(gaps) >= 6 and pitch >= 2 * xh and rng.random() < 1 - (1 - rate) ** len(gaps):
        i = int(np.argmax(target))
        spare = np.maximum(0, target - floor)
        spare[i] = 0
        reserve = max(0, 3.35 * xh - target[i])
        if spare.sum() > reserve:
            target -= spare * (reserve / spare.sum())
            target[i] += reserve
            correction = i + 1

    offsets = np.r_[0, np.cumsum(target - gaps)]
    mark = None
    for i, (paths, points) in enumerate(zip(words, ink, strict=True)):
        jitter = rng.normal(0, 0.53 * strength) * xh
        delta = np.interp(points[:, 0], knots, drift) + jitter
        # Limit vertical excursions without flattening individual strokes.
        y = points[:, 1] - baseline
        low = min(0, -0.66 * pitch - y.min())
        high = max(0, 0.30 * pitch - y.max())
        delta *= min(1, low / min(-1e-9, delta.min()), high / max(1e-9, delta.max()))
        start = 0
        for path in paths:
            path[:, 0] += offsets[i]
            path[:, 1] += delta[start : start + len(path)]
            start += len(path)
        if i == correction:
            # A short looping cross-out, advancing and then returning across itself.
            t = np.linspace(0, 1, 65)
            phase = t * rng.uniform(5, 9) * math.pi
            x = 2.44 - 1.55 * np.abs(2 * t - 1) + 0.31 * np.sin(phase)
            y = 0.46 + 0.46 * np.cos(phase + 2 * t) + 0.17 * t
            x = np.r_[x, 2.78, 0.53]
            y = np.r_[y, 0.21, 0.78]
            mark = np.array([left[i] + offsets[i], baseline]) - xh * np.column_stack([x, y])
    return None if correction is None or mark is None else (correction, mark)


# ----------------------------------------------------------------------------- fatigue
def _smooth_noise(n: int, rng: np.random.Generator, k: int = 7) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, (n + 2 * k, 2))
    ker = np.ones(k) / k
    out = np.column_stack([np.convolve(raw[:, i], ker, mode="same") for i in range(2)])[k:-k]
    return out * math.sqrt(k)


def apply_fatigue(
    strokes: list[PenStroke], progress: float, params: RealismParams, rng: np.random.Generator
) -> list[PenStroke]:
    """Return fatigued copies of ``strokes``. ``progress`` in [0, 1] (document position).

    At progress 1 (with strength 1): ink 4 % larger (about the group centroid), +0.06 rad slant
    about the lowest ink, 0.06 mm smooth wobble, 0.25 mm baseline sag and 25 % faster pen speed.
    Noise realisations do not depend on ``progress``, so every effect is monotone in it.
    """
    if not strokes:
        return []
    prog = float(np.clip(progress, 0.0, 1.0)) * params.fatigue_strength
    allp = np.vstack([np.asarray(s.points, float) for s in strokes])
    c = allp.mean(axis=0)
    base_y = float(np.percentile(allp[:, 1], 85))
    scale = 1.0 + 0.04 * prog
    shear = math.tan(0.06 * prog)
    out = []
    for s in strokes:
        pts = np.asarray(s.points, float)
        noise = _smooth_noise(len(pts), rng) * 0.06 * prog
        q = (pts - c) * scale + c
        q[:, 0] += shear * (base_y - q[:, 1])
        q[:, 1] += 0.25 * prog
        q = q + noise
        spd = None if s.speed is None else np.asarray(s.speed, float) * (1.0 + 0.25 * prog)
        out.append(PenStroke(points=q, pressure=s.pressure, speed=spd, unit_id=s.unit_id))
    return out
