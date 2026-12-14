"""Prompt-to-ink matching for simple geometric drawing guides."""

from __future__ import annotations

import json

import numpy as np

from hwclone.schema import Stroke, Tag


def _sample_curve(points: list[tuple[float, float]], count: int = 48) -> list[tuple[float, float]]:
    """Catmull-Rom interpolation through the guide's deliberately sparse anchors."""
    p = np.asarray(points, dtype=float)
    extended = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(len(p) - 1):
        p0, p1, p2, p3 = extended[i : i + 4]
        for t in np.linspace(0.0, 1.0, max(2, count // (len(p) - 1)), endpoint=False):
            t2, t3 = t * t, t * t * t
            q = 0.5 * (
                2 * p1
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            out.append((float(q[0]), float(q[1])))
    out.append((float(p[-1, 0]), float(p[-1, 1])))
    return out


def _el(kind: str, identity: str, *paths: list[tuple[float, float]]) -> dict:
    return {
        "kind": kind,
        "identity": identity,
        "paths": [[list(p) for p in path] for path in paths],
    }


def reference(name: str) -> list[dict]:
    """Return idealized geometry guides in an 800x450 canvas."""
    if name.lstrip().startswith("{"):
        data = json.loads(name)
        if not isinstance(data, dict) or set(data) != {"paths"} or not data["paths"]:
            raise ValueError('A custom guide needs {"paths": [[[x,y], ...], ...]}.')
        elements = []
        for i, points in enumerate(data["paths"]):
            path = np.asarray(points, dtype=float)
            if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
                raise ValueError("Each path needs at least two finite coordinate pairs.")
            elements.append(
                _el("line" if len(path) == 2 else "curve", f"path-{i + 1}", path.tolist())
            )
        return elements
    if name == "Free body":
        return [
            _el("curve", "body", [(340, 185), (460, 185), (460, 305), (340, 305), (340, 185)]),
            _el("line", "force-right", [(460, 245), (625, 245)]),
            _el("line", "force-right-head", [(625, 245), (597, 230)]),
            _el("line", "force-right-head", [(625, 245), (597, 260)]),
            _el("line", "force-left", [(340, 245), (175, 245)]),
            _el("line", "force-left-head", [(175, 245), (203, 230)]),
            _el("line", "force-left-head", [(175, 245), (203, 260)]),
            _el("line", "weight", [(400, 305), (400, 390)]),
            _el("line", "weight-head", [(400, 390), (385, 362)]),
            _el("line", "weight-head", [(400, 390), (415, 362)]),
            _el("line", "ground", [(300, 410), (500, 410)]),
            _el("line", "ground-hatch", [(315, 410), (300, 425)]),
            _el("line", "ground-hatch", [(350, 410), (335, 425)]),
            _el("line", "ground-hatch", [(385, 410), (370, 425)]),
            _el("line", "ground-hatch", [(420, 410), (405, 425)]),
            _el("line", "ground-hatch", [(455, 410), (440, 425)]),
            _el("line", "ground-hatch", [(490, 410), (475, 425)]),
        ]
    if name == "State machine":
        return [
            _el(
                "curve",
                "state-A",
                _sample_curve(
                    [
                        (135, 225),
                        (145, 195),
                        (180, 180),
                        (225, 190),
                        (250, 225),
                        (235, 255),
                        (190, 270),
                        (150, 250),
                        (135, 225),
                    ]
                ),
            ),
            _el(
                "curve",
                "state-B",
                _sample_curve(
                    [
                        (550, 225),
                        (560, 195),
                        (595, 180),
                        (640, 190),
                        (665, 225),
                        (650, 255),
                        (605, 270),
                        (565, 250),
                        (550, 225),
                    ]
                ),
            ),
            _el("line", "transition", [(250, 225), (550, 225)]),
            _el("line", "transition-head", [(550, 225), (525, 213)]),
            _el("line", "transition-head", [(550, 225), (525, 237)]),
        ]
    if name == "Flowchart":
        return [
            _el("curve", "start", [(300, 60), (500, 60), (500, 120), (300, 120), (300, 60)]),
            _el("curve", "process", [(300, 270), (500, 270), (500, 330), (300, 330), (300, 270)]),
            _el("curve", "decision", [(400, 155), (500, 200), (400, 245), (300, 200), (400, 155)]),
            _el("line", "connector", [(400, 120), (400, 155)]),
            _el("line", "connector", [(400, 245), (400, 270)]),
            _el("line", "down-arrow", [(400, 330), (400, 390)]),
            _el("line", "down-arrow-head", [(400, 390), (388, 365)]),
            _el("line", "down-arrow-head", [(400, 390), (412, 365)]),
        ]
    if name == "Organic":
        return [
            _el(
                "curve",
                "wave",
                _sample_curve(
                    [
                        (90, 270),
                        (175, 205),
                        (260, 215),
                        (350, 300),
                        (435, 335),
                        (520, 295),
                        (605, 205),
                        (700, 200),
                        (745, 255),
                    ]
                ),
            ),
            _el(
                "curve",
                "loop",
                _sample_curve(
                    [
                        (210, 120),
                        (230, 85),
                        (275, 75),
                        (320, 95),
                        (340, 135),
                        (325, 175),
                        (285, 195),
                        (240, 180),
                        (215, 150),
                        (210, 120),
                    ]
                ),
            ),
            _el(
                "curve",
                "leaf",
                _sample_curve(
                    [
                        (455, 135),
                        (490, 95),
                        (545, 78),
                        (600, 95),
                        (625, 130),
                        (605, 170),
                        (555, 190),
                        (500, 175),
                        (470, 155),
                        (455, 135),
                    ]
                ),
            ),
        ]
    if name == "Primitives":
        return [
            _el("line", "horizontal", [(100, 110), (270, 110)]),
            _el("line", "vertical", [(360, 70), (360, 180)]),
            _el("line", "diagonal", [(450, 170), (570, 70)]),
            _el(
                "curve",
                "circle",
                [
                    (700 + 50 * np.cos(t), 120 + 50 * np.sin(t))
                    for t in np.linspace(0, 2 * np.pi, 65)
                ],
            ),
            _el("curve", "arc", [(110, 300), (135, 265), (170, 250), (205, 265), (230, 300)]),
            _el("curve", "zigzag", [(320, 300), (355, 260), (390, 340), (425, 260), (460, 340)]),
        ]
    raise ValueError(f"unknown geometry reference: {name!r}")


def _resample(points: np.ndarray, count: int = 32) -> np.ndarray:
    if len(points) == 1:
        return np.repeat(points, count, axis=0)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if d[-1] < 1e-8:
        return np.repeat(points[:1], count, axis=0)
    sample_at = np.linspace(0, d[-1], count)
    return np.column_stack([np.interp(sample_at, d, points[:, k]) for k in range(2)])


def _shape_cost(ink: np.ndarray, ref: np.ndarray) -> float:
    """Best direct/reversed similarity-fit error, independent of translation and scale."""
    a, b = _resample(ink), _resample(ref)
    best = float("inf")
    for target in (b, b[::-1]):
        ac, bc = a.mean(axis=0), target.mean(axis=0)
        x, y = a - ac, target - bc
        denom = float(np.sum(x * x))
        if denom < 1e-9:
            continue
        # Translation and uniform scale only: rotation would make all lines identical.
        scale = max(0.0, float(np.sum(x * y) / denom))
        error = np.sqrt(np.mean(np.sum((scale * x - y) ** 2, axis=1)))
        norm = max(np.sqrt(np.mean(np.sum(y * y, axis=1))), 1e-6)
        best = min(best, float(error / norm))
    return best


def suggest_geometry(strokes: list[Stroke], name: str) -> list[Tag]:
    """Suggest one pending geometry tag per confidently matched ink stroke."""
    refs = reference(name)
    strokes = [s for s in strokes if len(s.points) >= 2]
    if not strokes:
        return []
    paths = [(element, np.asarray(p)) for element in refs for p in element["paths"]]
    ink = [np.asarray(s.points)[:, :2] for s in strokes]

    def frame(parts):
        xy = np.concatenate(parts)
        return (xy.max(axis=0) + xy.min(axis=0)) / 2, max(float(np.ptp(xy, axis=0).max()), 1e-6)

    # Distinguish repeated shapes (e.g. two states or parallel arrows) using
    # their location in the complete drawing, not their drawing order.
    center, scale = frame(ink)
    target, span = frame([p for _, p in paths])
    contextual = len(ink) >= max(3, len(paths) // 2)
    matches: dict[int, tuple[float, int]] = {}
    for j, xy in enumerate(ink):
        costs = []
        for i, (_, ref) in enumerate(paths):
            cost = _shape_cost(xy, ref)
            if contextual:
                a = (frame([xy])[0] - center) / scale
                b = (frame([ref])[0] - target) / span
                cost += float(np.linalg.norm(a - b))
            costs.append((cost, i))
        costs.sort()
        cost, i = costs[0]
        if cost > 0.28 or (len(costs) > 1 and costs[1][0] - cost < 0.025):
            continue
        # A retrace or extra mark must not duplicate a reference path.
        if i not in matches or cost < matches[i][0]:
            matches[i] = cost, j
    out = []
    for i, (cost, j) in sorted(matches.items(), key=lambda item: item[1][1]):
        stroke = strokes[j]
        element = paths[i][0]
        out.append(
            Tag(
                unit_type=element["kind"],
                identity=element["identity"],
                stroke_ids=[stroke.id],
                attrs={
                    "recognizer": "geometry",
                    "review": "pending",
                    "reference_path": str(i),
                    "reference": name,
                    "reference_identity": element["identity"],
                    "reference_kind": element["kind"],
                    "geometry_error": f"{cost:.4f}",
                },
            )
        )
    return out
