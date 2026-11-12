"""Stroke <-> offsets conversion (IAM/Graves format)."""

from __future__ import annotations

import numpy as np


def strokes_to_offsets(strokes: list[np.ndarray]) -> np.ndarray:
    """``float32 (T,3)`` rows ``[dx, dy, eos]``; ``eos=1`` on the last point of every stroke.

    The first row is the offset from (0,0). Empty strokes are skipped. Single-point strokes
    (dots) yield one row with ``eos=1``.
    """
    pts, eos = [], []
    for s in strokes:
        s = np.asarray(s, dtype=np.float64)
        if len(s) == 0:
            continue
        pts.append(s[:, :2])
        e = np.zeros(len(s))
        e[-1] = 1.0
        eos.append(e)
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    p = np.concatenate(pts)
    d = np.diff(p, axis=0, prepend=np.zeros((1, 2)))
    return np.column_stack([d, np.concatenate(eos)]).astype(np.float32)


def offsets_to_points(offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Absolute points ``(T,2)`` float64 and the eos flags ``(T,)`` bool."""
    off = np.asarray(offsets)
    if len(off) == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=bool)
    return np.cumsum(off[:, :2].astype(np.float64), axis=0), off[:, 2] > 0.5


def offsets_to_strokes(off: np.ndarray) -> list[np.ndarray]:
    """Inverse of :func:`strokes_to_offsets`: list of ``(N,2)`` float64 strokes."""
    p, eos = offsets_to_points(off)
    out, start = [], 0
    for i in np.flatnonzero(eos):
        out.append(p[start : i + 1])
        start = i + 1
    if start < len(p):  # trailing points without eos
        out.append(p[start:])
    return out
