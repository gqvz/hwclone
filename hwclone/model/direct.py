"""Experimental text-to-line sampling. No font or recorded-word fallback."""

from __future__ import annotations

import numpy as np

from hwclone.data.offsets import offsets_to_strokes
from hwclone.model.synthesis import SynthesisModel
from hwclone.types import InkDocument, InkPage, PenStroke


def generate_lines(model: SynthesisModel, lines: list[str], seed: int = 0) -> InkDocument:
    """Sample each complete line once, fitting uniformly into an A4 row."""
    pages: list[InkPage] = []
    for index, text in enumerate(lines):
        row = index % 19
        if row == 0:
            pages.append(InkPage(210, 297))
        if not text.strip():
            continue
        offsets, _ = model.sample(text, seed=seed + index, bias=0.6)
        strokes = offsets_to_strokes(offsets)
        if not strokes or not np.isfinite(offsets).all():
            raise ValueError(f"Invalid trajectory for line {index + 1}")
        xy = np.vstack(strokes)
        width, height = np.ptp(xy, axis=0)
        scale = min(178 / max(width, 1e-6), 11 / max(height, 1e-6))
        origin = [xy[:, 0].min(), xy[:, 1].max()]
        for stroke in strokes:
            points = (stroke - origin) * [scale, -scale] + [16, 15 + 14 * row]
            pages[-1].strokes.append(PenStroke(points, unit_id=f"line:{index}"))
    return InkDocument(pages, {"seed": seed, "lines": len(lines)})
