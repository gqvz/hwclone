"""Optional, seeded edits to generated prose. Coordinates are page mm, y down."""

from dataclasses import dataclass

import numpy as np

from hwclone.types import PenStroke


@dataclass(frozen=True)
class Messiness:
    corrections: int = 0
    drift: int = 0
    speed: int = 0
    ink: int = 0

    def __post_init__(self) -> None:
        if any(type(v) is not int or not 0 <= v <= 3 for v in vars(self).values()):
            raise ValueError("Messiness levels must be integers from 0 to 3.")


def scribble(rng: np.random.Generator, kind: str | None = None) -> np.ndarray:
    """One pen-down erasure within a unit rectangle."""
    kind = kind or str(rng.choice(["loops", "zigzag", "fill", "ovals"]))
    cycles = rng.uniform(3, 6)
    t = np.linspace(0, 1, 96)
    if kind == "zigzag":
        t = np.linspace(0, 1, rng.integers(9, 19))
        x = t + rng.normal(0, 0.037, len(t))
        y = np.arange(len(t)) % 2 + rng.normal(0, 0.11, len(t))
    elif kind == "fill":
        t = np.linspace(0, 1, rng.integers(17, 31))
        x = np.arange(len(t)) % 2 + rng.normal(0, 0.055, len(t))
        y = t + rng.normal(0, 0.08, len(t))
    else:
        angle = 2 * np.pi * t * cycles + rng.uniform(0, 6)
        if kind == "ovals":
            x = np.cos(angle) * (1 - 0.38 * t) + 0.18 * t
        else:
            x = t + rng.uniform(0.08, 0.22) * np.cos(angle)
        y = np.sin(angle) * (1 + 0.23 * np.sin(10 * t)) + 0.38 * t
    x *= rng.choice([-1, 1])
    y += rng.uniform(-0.23, 0.23) * x
    xy = np.column_stack((x, y))
    return (xy - xy.min(0)) / np.ptp(xy, axis=0)


def _bounds(word: list[PenStroke]) -> tuple[np.ndarray, np.ndarray]:
    xy = np.vstack([s.points for s in word])
    return xy.min(0), xy.max(0)


def _stroke(xy: np.ndarray, uid: str | None) -> PenStroke:
    return PenStroke(xy, np.full(len(xy), 0.63), np.full(len(xy), 46.0), uid)


def _insert(words, bounds, i, base, h, top, rng, *, explicit=False) -> bool:
    """Close the missing word's slot, then write above a normal word space."""
    lo, hi = bounds[i]
    width, height = hi - lo
    gap = min(rng.uniform(0.74, 0.98) * h, width * 0.41)
    if explicit:
        gap = max(gap, 0.48 * h)
    left = bounds[i - 1][1][0] if i else lo[0]
    shift = bounds[i + 1][0][0] - left - gap if i + 1 < len(words) else 0
    centre = left + gap / 2
    scale = rng.uniform(0.64, 0.75) if explicit else rng.uniform(0.55, 0.71)
    # Check actual ascenders on both sides after closing the gap. The
    # insertion can overhang both neighbours but must not touch their ink.
    bottom = base - 0.99 * h
    for j, other in enumerate(words):
        if j == i:
            continue
        for s in other:
            x, y = s.points.T
            near = np.abs(x - (shift if j > i else 0) - centre) < scale * width / 2 + 0.22 * h
            if near.any():
                bottom = min(bottom, y[near].min() - 0.19 * h)
    scale = min(scale, (bottom - top) / max(height, 0.01))
    if not explicit and (scale < 0.46 or gap < 0.55 * h):
        return False
    if explicit:
        scale = max(0.42, scale)
    for other in words[i + 1 :]:
        for s in other:
            s.points[:, 0] -= shift
    word = words[i]
    start = np.clip(centre - width * scale / 2, bounds[0][0][0], bounds[-1][1][0] - width * scale)
    for s in word:
        s.points = (s.points - lo) * scale + [start, bottom - height * scale]
    v = rng.uniform(0.27, 0.36)
    caret = np.array(
        [[-v, 0], [rng.uniform(-0.1, 0.1), -rng.uniform(0.54, 0.79)], [v, rng.uniform(-0.12, 0.09)]]
    )
    if rng.random() < 0.6:
        caret = np.vstack(([-v - 0.06, -0.05], caret, [v + 0.08, -0.02]))
    if rng.random() < 0.5:
        caret = caret[::-1]
    word.insert(0, _stroke(caret * [gap, h] + [centre, base], word[0].unit_id))
    return True


def _edit(words: list[list[PenStroke]], base: float, h: float, pitch: float, rng) -> str | None:
    """Fit a false start or a caret into a line, keeping the intended word intact."""
    bounds = [_bounds(w) for w in words]
    left, right = bounds[0][0][0], bounds[-1][1][0]
    if right - left < 10 * h or pitch < 2.3 * h:
        return None
    placement = rng.choice(["after", "above", "caret"], p=[0.46, 0.28, 0.26])
    i = int(rng.integers(1, len(words) - 1))
    word = words[i]
    uid = word[0].unit_id
    lo, hi = bounds[i]
    width, height = hi - lo
    if min(width, height) < 0.3 * h:
        return None
    gap = lo[0] - bounds[i - 1][1][0]
    if gap < 0.24 * h or bounds[i + 1][0][0] < hi[0]:
        return None
    # The inserted word and its mark share one line's vertical allowance.
    top = max(0.5, base - 0.68 * pitch)
    if placement == "caret":
        if width <= 6 * h and _insert(words, bounds, i, base, h, top, rng):
            return "caret"
        placement = "after"
    scale = min(rng.uniform(0.56, 0.74), (base - 1.18 * h - top) / height)
    if scale < 0.46 or width < 1.2 * h or width > 6 * h:
        placement = "after"
    if placement == "after":
        # Reserve a small slot by compressing the line, not by covering the next word.
        slot = min(rng.uniform(2.6, 4.2) * h, 0.075 * (right - left))
        if slot < 1.9 * h:
            return None
        for j, other in enumerate(words):
            for s in other:
                x = s.points[:, 0]
                x -= (x - left) * slot / (right - left)
                if j >= i:
                    x += slot
        x0 = lo[0] - (lo[0] - left) * slot / (right - left)
        span = slot - 0.42 * h
    else:
        x0, span = lo[0], width
        offset = rng.uniform(0.19, 0.81) * (1 - scale) * width
        rise = rng.uniform(-0.07, 0.07)
        for s in word:
            s.points = (s.points - lo) * scale + [x0 + offset, base - 1.18 * h - height * scale]
            s.points[:, 1] += np.clip(
                (s.points[:, 0] - x0 - width / 2) * rise,
                top - (base - 1.18 * h - height * scale),
                0.09 * h,
            )

    # Prefer a similar-sized word from this line to avoid squashing tall letters.
    candidates = [j for j in range(len(words)) if j != i]
    donor = words[min(candidates, key=lambda j: abs(bounds[j][1][0] - bounds[j][0][0] - span))]
    start, end = _bounds(donor)
    size = np.maximum(end - start, 0.01)
    extent = np.array([span * 0.9, h * rng.uniform(0.79, 1.03)])
    origin = [x0 + span * 0.05, base - extent[1]]
    rejected = [_stroke((s.points - start) / size * extent + origin, uid) for s in donor]
    kind = rng.choice(
        ["strike", "loops", "zigzag", "fill", "ovals"], p=[0.4, 0.16, 0.16, 0.12, 0.16]
    )
    mark = _crossout(kind, rng)
    word[:0] = rejected + [_stroke(mark * [span, h] + [x0, base - h], uid)]
    return f"{kind}_{placement}"


def _crossout(kind, rng):
    if kind == "strike":
        x = np.linspace(0, 1, 13)
        y = rng.uniform(0.36, 0.62) + rng.uniform(-0.36, 0.26) * (x - 0.5)
        y += rng.uniform(-0.1, 0.1) * np.sin(np.pi * x) + rng.normal(0, 0.015, len(x))
        mark = np.column_stack((x, y))
        if rng.random() < 0.35:
            mark = mark[::-1]
    else:
        mark = scribble(rng, kind)
    return mark


def marked_edits(words, units, base, h, rng, counts):
    """Apply author-specified marks to fitted words without inventing extra text."""
    for i, unit in enumerate(units):
        action = unit.attrs.get("edit")
        if not action:
            continue
        if action == "insert":
            top = max(0.5, base - unit.attrs["headroom_mm"])
            _insert(words, [_bounds(w) for w in words], i, base, h, top, rng, explicit=True)
        else:
            lo, hi = _bounds(words[i])
            kind = None if action == "scribble" else "strike"
            mark = _crossout(kind, rng)
            if action != "scribble":
                # Cross the letter bodies rather than just the tall ascenders.
                mark[:, 1] = np.clip(mark[:, 1] + 0.09, 0.25, 0.77)
            words[i].append(_stroke(lo + mark * (hi - lo), unit.id))
        counts[action] = counts.get(action, 0) + 1


def _join(word: list[PenStroke], h: float, pace: float, rng) -> int:
    """Join nearby rightward exits and entries, excluding dots and crossbars."""
    result = [word[0]]
    for s in word[1:]:
        prev = result[-1]
        a, b = prev.points[-1], s.points[0]
        dx, dy = (b - a) / h
        if not (0.04 < dx < 0.67 and abs(dy) < 0.67 and rng.random() < pace):
            result.append(s)
            continue
        if min(np.ptp(p.points[:, 1]) for p in (prev, s)) < 0.38 * h:
            result.append(s)
            continue
        t = np.linspace(0, 1, 7)[1:-1, None]
        bridge = a + t * (b - a) + t * (1 - t) * [0, rng.uniform(0.17, 0.54) * h]
        for key, default in (("pressure", 0.52), ("speed", 35.0)):
            v, w = getattr(prev, key), getattr(s, key)
            if v is None:
                v = np.full(len(prev.points), default)
            if w is None:
                w = np.full(len(s.points), default)
            middle = (1 - t[:, 0]) * v[-1] + t[:, 0] * w[0]
            setattr(prev, key, np.concatenate([v, middle, w]))
        prev.points = np.vstack([prev.points, bridge, s.points])
    count = len(word) - len(result)
    word[:] = result
    return count


def roughen_line(
    words: list[list[PenStroke]],
    base: float,
    h: float,
    pitch: float,
    progress: float,
    levels: Messiness,
    rng: np.random.Generator,
    counts: dict[str, int],
) -> None:
    if h <= 0 or pitch <= 0:
        return
    pace = levels.speed / 3 * (0.15 + 0.85 * progress)
    amount = levels.drift / 3
    # Changing pen speed must not re-roll the kinds of corrections on a line.
    join_rng, edit_rng, ink_rng = [
        np.random.default_rng(seed) for seed in rng.integers(2**32, size=3)
    ]
    phase = rng.uniform(0, 2 * np.pi, 3)
    shift = rng.uniform(-0.085, 0.085) * pitch * amount
    for word in words:
        if pace:
            joined = _join(word, h, pace, join_rng)
            counts["joins"] = counts.get("joins", 0) + joined
        if not (pace or amount):
            continue
        lo, hi = _bounds(word)
        for s in word:
            x, y = s.points.T
            z = x / h
            size = 1 + (0.13 * amount + 0.06 * pace) * np.sin(z * 1.7 + phase[0])
            slant = 0.15 * amount * np.cos(z * 0.83 + phase[1]) + 0.12 * pace
            wave = (0.21 * amount + 0.14 * pace) * h * np.sin(z / 3 + phase[2])
            x += slant * (base - y)
            y[:] = base + (y - base) * size + shift + wave
            if pace and s.speed is not None:
                s.speed = s.speed * (1 + 0.55 * pace)
        # Keep original word gaps and fit excursions between adjacent lines.
        a, b = _bounds(word)
        lower = np.array([lo[0], min(lo[1], base - 0.68 * pitch)])
        upper = np.array([hi[0], max(hi[1], base + 0.28 * pitch)])
        factor = np.minimum(1, (upper - lower) / np.maximum(b - a, 1e-8))
        origin = np.clip(a, lower, upper - (b - a) * factor)
        for s in word:
            s.points = (s.points - a) * factor + origin
    rate = (0, 0.008, 0.024, 0.061)[levels.corrections]
    if len(words) >= 3 and edit_rng.random() < 1 - (1 - rate) ** len(words):
        edit = _edit(words, base, h, pitch, edit_rng)
        if edit:
            counts[edit] = counts.get(edit, 0) + 1
    elif levels.corrections and edit_rng.random() < rate * len(words) * 0.45:
        # Recorded whole words have no letter boundaries. Double back over
        # part of an existing stroke instead of guessing where to cut it.
        word = words[int(edit_rng.integers(len(words)))]
        s = max(word, key=lambda stroke: len(stroke.points))
        if len(s.points) >= 6:
            start = int(edit_rng.integers(0, len(s.points) // 2))
            length = max(3, int(edit_rng.uniform(0.28, 0.5) * len(s.points)))
            part = s.points[start : start + length]
            delta = np.linspace([0, 0], edit_rng.uniform(-0.09, 0.09, 2), len(part)) * h
            trace = part + delta
            word.append(_stroke(trace if edit_rng.random() < 0.5 else trace[::-1], s.unit_id))
            counts["retrace"] = counts.get("retrace", 0) + 1
    if levels.ink:
        for word in words:
            bias = ink_rng.uniform(-0.25, 0.25)
            for s in word:
                arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.points, axis=0), axis=1))]
                load = (
                    bias
                    + ink_rng.uniform(-0.11, 0.11)
                    + 0.17 * np.sin(arc / h * 3 + ink_rng.uniform(0, 6))
                )
                p = 0.55 if s.pressure is None else s.pressure
                s.pressure = np.clip(p + levels.ink / 3 * load, 0.08, 1)
