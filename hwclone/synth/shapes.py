# ruff: noqa: E501
"""Geometric primitives: procedural math symbols (canonical space) and circuit components (px).

Everything here returns *ideal* polylines; the writer adds wobble, timing and noise.
Canonical glyph space: y up, baseline 0, x-height 1; math operators are centred near y=0.5.
"""

from __future__ import annotations

import math

import numpy as np

P = np.asarray


def _arc(cx, cy, rx, ry, a0, a1, n=16):
    a = np.linspace(a0, a1, n)
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], axis=1)


def _l(*pts):
    return P(pts, float)


# --------------------------------------------------------------------- procedural glyphs
def _glyph_table() -> dict[str, tuple[list[np.ndarray], float]]:
    m = 0.5  # math axis
    g: dict[str, tuple[list[np.ndarray], float]] = {}
    g["−"] = ([_l((0.1, m), (0.8, m))], 0.95)
    g["×"] = (
        [_l((0.15, m + 0.35), (0.75, m - 0.35)), _l((0.75, m + 0.35), (0.15, m - 0.35))],
        0.95,
    )
    g["⋅"] = ([_l((0.3, m), (0.33, m + 0.03), (0.36, m), (0.33, m - 0.03), (0.3, m))], 0.65)
    g["•"] = ([_arc(0.3, m, 0.12, 0.12, 0, 2 * math.pi, 10)], 0.7)
    g["÷"] = (
        [
            _l((0.1, m), (0.8, m)),
            _l((0.45, m + 0.3), (0.46, m + 0.31)),
            _l((0.45, m - 0.3), (0.46, m - 0.31)),
        ],
        0.95,
    )
    g["±"] = (
        [_l((0.1, m + 0.1), (0.8, m + 0.1)), _l((0.45, m + 0.45), (0.45, m - 0.25)),
         _l((0.1, m - 0.4), (0.8, m - 0.4))],
        0.95,
    )  # fmt: skip
    g["∓"] = (
        [_l((0.1, m - 0.1), (0.8, m - 0.1)), _l((0.45, m + 0.25), (0.45, m - 0.45)),
         _l((0.1, m + 0.4), (0.8, m + 0.4))],
        0.95,
    )  # fmt: skip
    g["≠"] = (
        [_l((0.1, m + 0.18), (0.8, m + 0.18)), _l((0.1, m - 0.18), (0.8, m - 0.18)),
         _l((0.6, m + 0.5), (0.3, m - 0.5))],
        0.95,
    )  # fmt: skip
    g["≤"] = (
        [_l((0.8, m + 0.4), (0.1, m + 0.05), (0.8, m - 0.3)), _l((0.1, m - 0.5), (0.8, m - 0.5))],
        0.95,
    )
    g["≥"] = (
        [_l((0.1, m + 0.4), (0.8, m + 0.05), (0.1, m - 0.3)), _l((0.1, m - 0.5), (0.8, m - 0.5))],
        0.95,
    )
    g["≈"] = (
        [np.column_stack([np.linspace(0.1, 0.8, 14), m + 0.22 + 0.1 * np.sin(np.linspace(0, 2 * math.pi, 14))]),
         np.column_stack([np.linspace(0.1, 0.8, 14), m - 0.12 + 0.1 * np.sin(np.linspace(0, 2 * math.pi, 14))])],
        0.95,
    )  # fmt: skip
    g["∼"] = (
        [np.column_stack([np.linspace(0.1, 0.8, 14), m + 0.1 * np.sin(np.linspace(0, 2 * math.pi, 14))])],
        0.95,
    )  # fmt: skip
    g["≡"] = (
        [_l((0.1, m + 0.3), (0.8, m + 0.3)), _l((0.1, m), (0.8, m)), _l((0.1, m - 0.3), (0.8, m - 0.3))],
        0.95,
    )  # fmt: skip
    g["→"] = (
        [_l((0.05, m), (1.0, m)), _l((0.75, m + 0.25), (1.0, m), (0.75, m - 0.25))],
        1.15,
    )
    g["←"] = (
        [_l((1.0, m), (0.05, m)), _l((0.3, m + 0.25), (0.05, m), (0.3, m - 0.25))],
        1.15,
    )
    g["↔"] = (
        [_l((0.05, m), (1.0, m)), _l((0.75, m + 0.25), (1.0, m), (0.75, m - 0.25)),
         _l((0.3, m + 0.25), (0.05, m), (0.3, m - 0.25))],
        1.15,
    )  # fmt: skip
    g["⇒"] = (
        [_l((0.05, m + 0.12), (0.95, m + 0.12)), _l((0.05, m - 0.12), (0.95, m - 0.12)),
         _l((0.7, m + 0.4), (1.0, m), (0.7, m - 0.4))],
        1.15,
    )  # fmt: skip
    g["∫"] = (
        [np.vstack([_arc(0.5, 1.45, 0.17, 0.17, 0.2, math.pi, 6),
                    _l((0.33, 1.45), (0.33, -0.45)),
                    _arc(0.16, -0.45, 0.17, 0.17, 0.0, -math.pi + 0.2, 6)[:, ::1]])],
        0.8,
    )  # fmt: skip
    g["∑"] = (
        [_l((0.9, 1.3), (0.1, 1.3), (0.55, 0.45), (0.1, -0.4), (0.9, -0.4))],
        1.05,
    )
    g["∏"] = (
        [_l((0.05, 1.2), (1.0, 1.2)), _l((0.25, 1.2), (0.25, -0.3)), _l((0.8, 1.2), (0.8, -0.3))],
        1.1,
    )
    t = np.linspace(0, 2 * math.pi, 30)
    g["∞"] = ([np.column_stack([0.5 + 0.45 * np.sin(t) / (1 + np.cos(t) ** 2) * 1.6, m + 0.4 * np.sin(t) * np.cos(t) / (1 + np.cos(t) ** 2) * 1.6])], 1.2)  # fmt: skip
    g["√"] = ([_l((0.0, 0.45), (0.15, 0.55), (0.4, -0.1), (0.8, 1.35))], 0.9)
    g["∂"] = ([np.vstack([_arc(0.4, 0.4, 0.3, 0.4, 0.0, 2 * math.pi, 16), _l((0.7, 0.4), (0.62, 1.05), (0.3, 1.35))])], 0.95)  # fmt: skip
    g["°"] = ([_arc(0.2, 1.1, 0.14, 0.14, 0, 2 * math.pi, 12)], 0.5)
    g["′"] = ([_l((0.2, 1.3), (0.1, 0.9))], 0.4)
    g["…"] = ([_l((0.1, 0.0), (0.12, 0.02)), _l((0.45, 0.0), (0.47, 0.02)), _l((0.8, 0.0), (0.82, 0.02))], 1.1)  # fmt: skip
    g["⋯"] = ([_l((0.1, m), (0.12, m + 0.02)), _l((0.45, m), (0.47, m + 0.02)), _l((0.8, m), (0.82, m + 0.02))], 1.1)  # fmt: skip
    g["∈"] = ([np.vstack([_l((0.8, 0.95), (0.4, 0.95)), _arc(0.4, 0.5, 0.0, 0.0, 0, 0, 1)[:0], _l((0.4, 0.95), (0.1, 0.5), (0.4, 0.05), (0.8, 0.05))]), _l((0.1, 0.5), (0.7, 0.5))], 0.95)  # fmt: skip
    g["∪"] = ([np.vstack([_l((0.15, 0.95), (0.15, 0.35)), _arc(0.45, 0.35, 0.3, 0.3, math.pi, 2 * math.pi, 10), _l((0.75, 0.35), (0.75, 0.95))])], 0.95)  # fmt: skip
    g["∩"] = ([np.vstack([_l((0.15, 0.05), (0.15, 0.65)), _arc(0.45, 0.65, 0.3, 0.3, math.pi, 0, 10), _l((0.75, 0.65), (0.75, 0.05))])], 0.95)  # fmt: skip
    g["∇"] = ([_l((0.05, 1.0), (0.85, 1.0), (0.45, 0.0), (0.05, 1.0))], 0.95)
    g["∝"] = ([np.vstack([_l((0.2, 0.1), (0.2, 0.9)), _l((0.2, 0.5), (0.4, 0.8), (0.8, 0.8), (0.9, 0.5), (0.8, 0.2), (0.4, 0.2), (0.2, 0.5))])], 1.0)  # fmt: skip
    g["ℏ"] = ([_l((0.2, 0.0), (0.2, 1.5)), _l((0.05, 1.2), (0.5, 1.2)), _l((0.2, 0.7), (0.4, 0.95), (0.7, 0.9), (0.8, 0.0))], 0.95)  # fmt: skip
    return g


_GLYPHS = _glyph_table()


def procedural_glyph(ch: str) -> tuple[list[np.ndarray], float] | None:
    g = _GLYPHS.get(ch)
    if g is None:
        return None
    return [s.copy() for s in g[0]], g[1]


def procedural_chars() -> list[str]:
    return list(_GLYPHS)


# --------------------------------------------------------------------- circuit components (px)
def _frame(p0, p1):
    p0 = P(p0, float)
    p1 = P(p1, float)
    d = p1 - p0
    L = float(np.hypot(*d))
    u = d / L if L > 0 else P([1.0, 0.0])
    n = P([-u[1], u[0]])
    return p0, u, n, L


def _pts(p0, u, n, coords):
    return np.array([p0 + u * a + n * b for a, b in coords], float)


def resistor(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    body = 0.5 * L
    a0 = (L - body) / 2
    k = 6
    zz = [(0, 0), (a0, 0)]
    for i in range(k):
        zz.append((a0 + body * (i + 0.5) / k, (-1) ** i * 0.12 * L))
    zz += [(a0 + body, 0), (L, 0)]
    return [_pts(p0, u, n, zz)]


def capacitor(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    g = 0.07 * L
    h = 0.22 * L
    return [
        _pts(p0, u, n, [(0, 0), (L / 2 - g, 0)]),
        _pts(p0, u, n, [(L / 2 - g, -h), (L / 2 - g, h)]),
        _pts(p0, u, n, [(L / 2 + g, -h), (L / 2 + g, h)]),
        _pts(p0, u, n, [(L / 2 + g, 0), (L, 0)]),
    ]


def inductor(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    body = 0.6 * L
    a0 = (L - body) / 2
    k = 4
    t = np.linspace(math.pi, 0, 14)
    coords = [(0, 0), (a0, 0)]
    w = body / k
    for i in range(k):
        for a in t:
            coords.append((a0 + w * i + w * (0.5 + 0.5 * math.cos(a)), 0.16 * L * math.sin(a)))
    coords += [(a0 + body, 0), (L, 0)]
    return [_pts(p0, u, n, coords)]


def diode(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    a, b, h = 0.35 * L, 0.65 * L, 0.2 * L
    return [
        _pts(p0, u, n, [(0, 0), (a, 0)]),
        _pts(p0, u, n, [(a, -h), (a, h), (b, 0), (a, -h)]),
        _pts(p0, u, n, [(b, -h), (b, h)]),
        _pts(p0, u, n, [(b, 0), (L, 0)]),
    ]


def led(p0, p1):
    strokes = diode(p0, p1)
    p0a, u, n, L = _frame(p0, p1)
    for off in (0.0, 0.14):
        s = (0.42 + off) * L
        strokes.append(_pts(p0a, u, n, [(s, -0.3 * L), (s + 0.14 * L, -0.5 * L)]))
        strokes.append(
            _pts(
                p0a,
                u,
                n,
                [(s + 0.09 * L, -0.5 * L), (s + 0.14 * L, -0.5 * L), (s + 0.14 * L, -0.4 * L)],
            )
        )
    return strokes


def _circle_pts(c, r, n=28):
    a = np.linspace(0.0, 2 * math.pi, n)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], axis=1)


def vsource(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    r = 0.3 * L
    c = p0 + u * L / 2
    plus_c = c - u * r * 0.45
    minus_c = c + u * r * 0.45
    return [
        _pts(p0, u, n, [(0, 0), (L / 2 - r, 0)]),
        _circle_pts(c, r),
        _pts(p0, u, n, [(L / 2 + r, 0), (L, 0)]),
        np.array([plus_c - n * r * 0.18, plus_c + n * r * 0.18]),
        np.array([plus_c - u * r * 0.18, plus_c + u * r * 0.18]),
        np.array([minus_c - n * r * 0.18, minus_c + n * r * 0.18]),
    ]


def isource(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    r = 0.3 * L
    c = p0 + u * L / 2
    return [
        _pts(p0, u, n, [(0, 0), (L / 2 - r, 0)]),
        _circle_pts(c, r),
        _pts(p0, u, n, [(L / 2 + r, 0), (L, 0)]),
        _pts(p0, u, n, [(L / 2 - 0.6 * r, 0), (L / 2 + 0.6 * r, 0)]),
        _pts(
            p0,
            u,
            n,
            [(L / 2 + 0.2 * r, -0.35 * r), (L / 2 + 0.6 * r, 0), (L / 2 + 0.2 * r, 0.35 * r)],
        ),
    ]


def battery(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    g = 0.06 * L
    return [
        _pts(p0, u, n, [(0, 0), (L / 2 - g, 0)]),
        _pts(p0, u, n, [(L / 2 - g, -0.25 * L), (L / 2 - g, 0.25 * L)]),
        _pts(p0, u, n, [(L / 2 + g, -0.14 * L), (L / 2 + g, 0.14 * L)]),
        _pts(p0, u, n, [(L / 2 + g, 0), (L, 0)]),
    ]


def switch(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    return [
        _pts(p0, u, n, [(0, 0), (0.3 * L, 0)]),
        _pts(p0, u, n, [(0.3 * L, 0), (0.7 * L, 0.25 * L)]),
        _pts(p0, u, n, [(0.7 * L, 0), (L, 0)]),
    ]


def lamp(p0, p1):
    p0, u, n, L = _frame(p0, p1)
    r = 0.3 * L
    c = p0 + u * L / 2
    return [
        _pts(p0, u, n, [(0, 0), (L / 2 - r, 0)]),
        _circle_pts(c, r),
        _pts(p0, u, n, [(L / 2 + r, 0), (L, 0)]),
        np.array([c - u * r * 0.7 - n * r * 0.7, c + u * r * 0.7 + n * r * 0.7]),
        np.array([c - u * r * 0.7 + n * r * 0.7, c + u * r * 0.7 - n * r * 0.7]),
    ]


TWO_TERMINAL = {
    "resistor": resistor,
    "capacitor": capacitor,
    "capacitor_polar": capacitor,
    "inductor": inductor,
    "diode": diode,
    "zener": diode,
    "led": led,
    "vsource": vsource,
    "vsource_ac": vsource,
    "isource": isource,
    "battery": battery,
    "switch": switch,
    "lamp": lamp,
}


def ground(p, size):
    """One-terminal ground hanging downward from p (y down in px). Returns strokes."""
    x, y = p
    s = size
    return [
        np.array([[x, y], [x, y + 0.5 * s]]),
        np.array([[x - 0.5 * s, y + 0.5 * s], [x + 0.5 * s, y + 0.5 * s]]),
        np.array([[x - 0.32 * s, y + 0.75 * s], [x + 0.32 * s, y + 0.75 * s]]),
        np.array([[x - 0.14 * s, y + 1.0 * s], [x + 0.14 * s, y + 1.0 * s]]),
    ]


def junction(p, r=3.0):
    return _circle_pts(p, r, 9)


def curve_points(kind: str, x0: float, y0: float, w: float, h: float, n: int = 60) -> np.ndarray:
    """A curve inside the box (x0,y0)-(x0+w,y0+h) px (y down), e.g. for a graph."""
    t = np.linspace(0, 1, n)
    if kind == "sin":
        y = 0.5 - 0.4 * np.sin(2 * math.pi * t)
    elif kind == "parabola":
        y = 0.9 - 3.2 * (t - 0.5) ** 2 * 1.0
    elif kind == "exp":
        y = 0.9 - 0.8 * (np.exp(2.5 * t) - 1) / (math.exp(2.5) - 1)
    else:  # line
        y = 0.85 - 0.7 * t
    return np.stack([x0 + w * t, y0 + h * y], axis=1)
