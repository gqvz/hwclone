"""Turn inline, static SVG geometry into pen paths, never browser content."""

import math
from io import StringIO
from xml.etree import ElementTree as ET

import numpy as np
from svgelements import SVG, Close, Line, Move, Path, Point, Shape, Text

from hwclone.layout.config import LayoutConfig
from hwclone.layout.text import TextMetrics

_TAGS = {
    "svg",
    "g",
    "path",
    "line",
    "rect",
    "circle",
    "ellipse",
    "polygon",
    "polyline",
    "text",
    "title",
    "desc",
}


def svg_geometry(src: str, cfg: LayoutConfig, metrics: TextMetrics) -> tuple[list, list]:
    if len(src) > 1_000_000 or "<!DOCTYPE" in src or "<!ENTITY" in src:
        raise ValueError("Use a static SVG without a DTD, up to 1 MB.")
    try:
        root = ET.fromstring(src)
    except ET.ParseError as e:
        raise ValueError(f"Invalid SVG XML: {e}") from e
    if root.tag.split("}")[-1] != "svg":
        raise ValueError("Expected an <svg> root.")
    for node in root.iter():
        tag = node.tag.split("}")[-1]
        if tag not in _TAGS:
            raise ValueError(f"Unsupported SVG element <{tag}>. Expand it to paths first.")
        if any(k.split("}")[-1].lower().startswith(("href", "on")) for k in node.attrib):
            raise ValueError("SVG links and event handlers are not supported.")
    drawing = SVG.parse(StringIO(src), on_error="raise")
    paths: list[list[tuple[float, float]]] = []
    texts = []
    total = 0
    for item in drawing.elements():
        if isinstance(item, Text) and item.text.strip():
            at = Point(item.x, item.y) * item.transform
            texts.append((item.text.strip(), at, item.anchor))
        elif isinstance(item, Shape):
            path: list[tuple[float, float]] = []
            for segment in Path(item):
                if isinstance(segment, Move):
                    path = []
                    continue
                if not path:
                    path.append(tuple(segment.start))
                    paths.append(path)
                # Each moveto is a pen lift. Sample curves in parameter space;
                # straight segments keep their exact endpoints.
                n = 1 if isinstance(segment, (Line, Close)) else 32
                total += n
                if total > 150_000 or len(paths) > 5000:
                    raise ValueError("Simplify the SVG before inserting it.")
                for j in range(1, n + 1):
                    point = tuple(segment.point(j / n))
                    if point != path[-1]:
                        path.append(point)
    paths = [p for p in paths if len(p) >= 2]
    if not paths:
        raise ValueError("SVG needs at least one drawable path.")
    points = np.vstack(paths)
    if not np.isfinite(points).all() or np.abs(points).max() > 1e9:
        raise ValueError("Invalid SVG coordinates.")
    origin = points.min(0)
    width, height = np.ptp(points, axis=0)
    scale = min(min(110, cfg.text_width_mm) / max(width, 1e-6), 85 / max(height, 1e-6))
    xh = cfg.x_height_mm * cfg.label_scale
    labels = []
    for text, at, anchor in texts:
        x, y = (np.array([at.x, at.y]) - origin) * scale
        if not math.isfinite(x + y):
            raise ValueError("Invalid SVG label coordinates.")
        x -= {"middle": 0.5, "end": 1}.get(anchor, 0) * metrics.word_width_mm(text, xh)
        labels.append({"x": x, "y": y - 1.5 * xh, "text": text})
    return [(np.asarray(p) - origin) * scale for p in paths], labels
