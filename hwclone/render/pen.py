"""A shared ballpoint footprint for vector exports and the Studio preview.

Coordinates are page millimetres, y down. Only the deposited ink changes;
the recorded and plotter paths remain centre lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hwclone.types import PenStroke

INK = (0.05, 0.10, 0.35)
PAPER = (0.992, 0.992, 0.973)


@dataclass(frozen=True)
class Pen:
    angle_deg: float = -32.0
    aspect: float = 0.74
    release_mm: float = 1.15
    grain: float = 0.075


BALLPOINT = Pen()
CENTRE_FILL = 0.95


def pen_core(stroke: PenStroke, width: float, colour, fill: float):
    """Lay ink along the centreline even where a doubled-back outline cancels."""
    xy = stroke.points
    if len(xy) < 2:
        return None
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if arc[-1] < width:
        return None
    # Keep the fine entry and lift-off clear of the rounded centre stroke.
    lo, hi = width * 0.24, arc[-1] - min(0.32 * arc[-1], width * 0.85)
    samples = np.r_[lo, arc[(arc > lo) & (arc < hi)], hi]
    path = np.column_stack([np.interp(samples, arc, v) for v in xy.T])
    tint = tuple(c * fill + paper * (1 - fill) for c, paper in zip(colour, PAPER, strict=True))
    return path, width * 0.38, tint


def _samples(values: np.ndarray | None, keep: np.ndarray, default: float) -> np.ndarray:
    if values is None or len(values) != len(keep):
        return np.full(keep.sum(), default)
    return np.nan_to_num(np.asarray(values, float)[keep], nan=default)


def footprint(
    stroke: PenStroke,
    width: float,
    ink: tuple[float, float, float] = INK,
    pen: Pen = BALLPOINT,
) -> tuple[np.ndarray, tuple[float, float, float]] | None:
    """Return a nonzero-fill outline and ink colour, or None for an empty stroke."""
    xy = np.asarray(stroke.points, float).reshape(-1, 2)
    if not len(xy):
        return None
    distances = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    keep = np.r_[True, distances > 1e-7]
    xy = xy[keep]
    pressure = np.clip(_samples(stroke.pressure, keep, 0.55), 0, 1)
    if len(xy) == 1:
        theta = np.arange(12) * (np.pi / 6)
        radius = width * (0.27 + 0.25 * pressure[0])
        return xy + radius * np.column_stack((np.cos(theta), np.sin(theta))), ink

    arc = np.r_[0.0, distances[keep[1:]].cumsum()]
    length = arc[-1]
    # Subdivide long segments so even a two-point crossbar
    # can lose contact gradually. Extra samples at the tips resolve short flicks.
    s = np.unique(np.r_[arc, np.arange(0.18, length, 0.18), length * np.array([0.1, 0.4, 0.8])])
    p = np.interp(s, arc, pressure)
    speed = np.interp(s, arc, _samples(stroke.speed, keep, 35.0))
    # Average over the contact patch rather than a fixed number of tablet
    # samples. Shrink the window at the tips to preserve their exact positions.
    window = np.minimum(np.minimum(s, length - s), 0.45 * width)

    def at(position: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(position, arc, v) for v in xy.T])

    before, after = at(s - window), at(s + window)
    pts = 0.5 * at(s) + 0.25 * (before + after)
    tangent = after - before
    tangent[0], tangent[-1] = xy[1] - xy[0], xy[-1] - xy[-2]
    direction = np.arctan2(tangent[:, 1], tangent[:, 0])
    normal = np.column_stack((-np.sin(direction), np.cos(direction)))
    phase = float(xy[0] @ [7.13, 13.61] + length * 2.3)
    angle = np.deg2rad(pen.angle_deg) + 0.09 * np.sin(phase + s * 0.36)
    # Project an elliptical contact patch onto the normal of the stroke.
    nib = np.hypot(np.sin(direction - angle), pen.aspect * np.cos(direction - angle))
    load = (0.47 + 0.68 * p) * np.clip(1.08 - speed * 0.0024, 0.8, 1.08)
    load *= 1 + 0.07 * np.sin(phase + s * 1.8) + 0.05 * np.cos(phase * 2)
    # Short taps and dots stay round. A pen lifts more gradually than it lands.
    contact = np.clip((length - 0.18) / 0.85, 0, 1)
    flick = np.clip((speed[-1] - 35) / 65 + 0.45 * np.sin(phase), -1, 1)
    release = min(length * 0.46, pen.release_mm * (1 + 0.45 * flick))
    lift = np.clip((length - s) / release, 0, 1)
    load *= 1 - contact * (0.74 + 0.16 * flick + 0.07 * np.cos(phase)) * (1 - lift) ** 1.45
    load *= 1 - contact * 0.38 * np.maximum(0, 1 - s / min(length * 0.25, 0.48)) ** 2
    radius = 0.5 * width * nib * load
    # Small independent edge fluctuations suggest the tooth of the paper.
    left = pts + normal * (radius * (1 + pen.grain * np.sin(phase + 21 * s)))[:, None]
    right = pts - normal * (radius * (1 + pen.grain * np.cos(phase - 26 * s)))[:, None]

    def cap(i: int) -> np.ndarray:
        theta = direction[i] + np.linspace(-np.pi / 2, np.pi / 2, 7)[1:-1]
        return pts[i] + (1 if i == -1 else -1) * radius[i] * np.column_stack(
            (np.cos(theta), np.sin(theta))
        )

    outline = np.vstack((right, cap(-1), left[::-1], cap(0)))
    fade = float(np.clip(0.105 - 0.09 * p.mean() + 0.055 * np.sin(phase), 0, 0.19))
    r, g, b = ink
    return outline, (r + fade * (1 - r), g + fade * (1 - g), b + fade * (1 - b))
