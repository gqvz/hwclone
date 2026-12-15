"""OCR-independent measures for matched, y-down vector handwriting samples."""

from __future__ import annotations

import numpy as np

from hwclone.model.bank import resample_stroke


def _profile(paths: list) -> tuple[np.ndarray, float]:
    """Arc-weighted direction and turning-angle distributions at a common scale."""
    strokes = [np.asarray(s, dtype=float)[:, :2] for s in paths if len(s)]
    if not strokes:
        raise ValueError("Expected nonempty pen paths")
    w, h = np.ptp(np.vstack(strokes), axis=0)
    if not np.isfinite(w + h) or min(w, h) <= 0:
        raise ValueError("Expected a finite word with positive width and height")
    direction = np.zeros(16)
    turn = np.zeros(8)
    for s in strokes:
        length = np.linalg.norm(np.diff(s, axis=0), axis=1).sum() / h
        if length < 0.02:
            continue
        points = resample_stroke(s, min(4096, max(2, round(length * 12) + 1)))
        dx, dy = np.diff(points, axis=0).T
        angle = np.arctan2(dy, dx)
        bins = angle * len(direction) / (2 * np.pi)
        lo = np.floor(bins).astype(int)
        for index, weight in ((lo, 1 - (bins - lo)), (lo + 1, bins - lo)):
            np.add.at(direction, index % len(direction), weight * np.hypot(dx, dy) / h)
        turns = np.abs(np.diff(np.unwrap(angle)))
        turn += np.histogram(turns, bins=len(turn), range=(0, np.pi))[0]
    for hist in (direction, turn):
        hist /= max(hist.sum(), 1e-12)
    return np.concatenate([direction, turn]), float(np.log(w / h))


def compare_style(rows: list) -> dict[str, float]:
    """Mean per-word total variation distances, proportions and lift-count error."""
    if not rows:
        raise ValueError("No matched words")
    values = []
    for row in rows:
        reference, generated = row[-2:]
        a, ratio_a = _profile(reference)
        b, ratio_b = _profile(generated)
        tv = np.abs(a - b) / 2
        values.append(
            [
                tv[:16].sum(),
                tv[16:].sum(),
                abs(ratio_a - ratio_b),
                abs(len(reference) - len(generated)),
            ]
        )
    keys = ["direction_tv", "turn_tv", "log_aspect_error", "lift_count_error"]
    return dict(zip(keys, map(float, np.mean(values, axis=0)), strict=True))
