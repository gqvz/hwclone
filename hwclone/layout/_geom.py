"""Small helpers for moving/scaling lists of Units (figures are laid out in local coordinates)."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from hwclone.types import Box, Unit


def _pt(p, s: float, dx: float, dy: float):
    return (float(p[0]) * s + dx, float(p[1]) * s + dy)


def transform_units(
    units: Iterable[Unit], s: float = 1.0, dx: float = 0.0, dy: float = 0.0
) -> None:
    """In place: p' = s * p + (dx, dy) for every geometric field; x_height_mm scales by s."""
    for u in units:
        b = u.box
        u.box = Box(b.x * s + dx, b.y * s + dy, b.w * s, b.h * s)
        if u.baseline_y is not None:
            u.baseline_y = u.baseline_y * s + dy
        if u.path is not None:
            u.path = np.asarray(u.path, dtype=float) * s + np.array([dx, dy])
        a = u.attrs
        for k in ("start", "end"):
            if k in a:
                a[k] = _pt(a[k], s, dx, dy)
        if "anchors" in a:
            a["anchors"] = {k: _pt(v, s, dx, dy) for k, v in a["anchors"].items()}
        for k in ("x_height_mm", "thickness_mm"):
            if k in a:
                a[k] = a[k] * s


def bounds(units: Iterable[Unit]) -> tuple[float, float, float, float]:
    xs0, ys0, xs1, ys1 = [], [], [], []
    for u in units:
        xs0.append(u.box.x)
        ys0.append(u.box.y)
        xs1.append(u.box.x1)
        ys1.append(u.box.y1)
        if u.path is not None and len(u.path):
            p = np.asarray(u.path)
            xs0.append(float(p[:, 0].min()))
            xs1.append(float(p[:, 0].max()))
            ys0.append(float(p[:, 1].min()))
            ys1.append(float(p[:, 1].max()))
    if not xs0:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs0), min(ys0), max(xs1), max(ys1))


def line_unit(path, identity: str = "line", **attrs) -> Unit:
    p = np.asarray(path, dtype=float).reshape(-1, 2)
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    return Unit(
        id="", kind="line", identity=identity, box=Box(float(x0), float(y0), float(x1 - x0), float(y1 - y0)),  # noqa: E501
        path=p, attrs=dict(attrs),
    )  # fmt: skip


def word_unit(
    text: str, x: float, baseline: float, width: float, x_height_mm: float, **attrs
) -> Unit:
    asc, desc = 1.5 * x_height_mm, 0.6 * x_height_mm
    return Unit(
        id="", kind="word", identity=text, box=Box(x, baseline - asc, width, asc + desc),
        baseline_y=baseline, attrs={"x_height_mm": x_height_mm, **attrs},
    )  # fmt: skip
