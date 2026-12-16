"""Universal polyline drawing blocks and named geometry guides."""

from __future__ import annotations

import json
import math

import numpy as np

from hwclone.align.geometry import reference
from hwclone.layout._geom import line_unit, word_unit
from hwclone.layout.config import LayoutConfig
from hwclone.layout.text import TextMetrics
from hwclone.types import Unit


class DrawingError(ValueError):
    """Invalid drawing block data."""


def layout_drawing(
    src: str, cfg: LayoutConfig, metrics: TextMetrics | None = None
) -> tuple[list[Unit], float, float]:
    """Build local-mm geometry and labels from a guide name or a JSON object."""
    metrics = metrics or TextMetrics()
    src = src.strip()
    try:
        if src.startswith("<"):
            from hwclone.layout.svg import svg_geometry

            paths, labels = svg_geometry(src, cfg, metrics)
        elif src.startswith("{"):
            data = json.loads(src)
            if not isinstance(data, dict) or set(data) - {"paths", "labels"}:
                raise DrawingError("drawing JSON must contain paths and optional labels")
            paths = data.get("paths", [])
            labels = data.get("labels", [])
        else:
            elements = reference(src)
            paths = [p for element in elements for p in element["paths"]]
            labels = []
    except (json.JSONDecodeError, ValueError) as e:
        if isinstance(e, DrawingError):
            raise
        raise DrawingError(f"invalid drawing: {e}") from e

    if not isinstance(paths, list) or not paths:
        raise DrawingError("drawing paths must be a non-empty list")
    units: list[Unit] = []
    points: list[np.ndarray] = []
    for path in paths:
        try:
            p = np.asarray(path, dtype=float)
        except (TypeError, ValueError):
            raise DrawingError("each path must contain numeric [x, y] points") from None
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
            raise DrawingError("each path must contain at least two finite [x, y] points")
        points.append(p)
        u = line_unit(p, "drawing")
        if len(p) > 2:
            u.kind = "curve"
        units.append(u)

    if not isinstance(labels, list):
        raise DrawingError("labels must be a list")
    xh = cfg.x_height_mm * cfg.label_scale
    for item in labels:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise DrawingError("each label requires text, x, and y")
        try:
            x, y = float(item["x"]), float(item["y"])
        except (KeyError, TypeError, ValueError):
            raise DrawingError("each label requires numeric x and y") from None
        if not math.isfinite(x) or not math.isfinite(y) or not item["text"]:
            raise DrawingError("label coordinates must be finite and text non-empty")
        text = item["text"]
        width = metrics.word_width_mm(text, xh)
        units.append(word_unit(text, x, y + 1.5 * xh, width, xh))
        points.append(np.array([[x, y], [x + width, y + 2.1 * xh]]))

    all_points = np.concatenate(points)
    x0, y0 = all_points.min(axis=0)
    x1, y1 = all_points.max(axis=0)
    pad = 1.0
    # Normalize origin here; engine's figure() performs final aspect-preserving page fit.
    from hwclone.layout._geom import transform_units

    transform_units(units, 1.0, pad - float(x0), pad - float(y0))
    return units, float(x1 - x0) + 2 * pad, float(y1 - y0) + 2 * pad
