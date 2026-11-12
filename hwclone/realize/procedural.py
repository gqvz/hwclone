"""Procedural canonical drawings for components and math symbols (fallback of last resort).

Component frames (canonical, y up):
- Two-terminal parts: terminals at (0, 0) and (1, 0); leads included; body centred at x=0.5,
  about
  0.3-0.45 tall.
- Multi-terminal parts live in a frame ``(W, H)`` with y up; anchors documented in ``ANCHORS``.
  Mapping to the page is done by ``realize.realize`` (see docs/realize_render.md).

Every function returns a list of float64 (N, 2) arrays; callers pad to (N, 4).
"""

from __future__ import annotations

import math

import numpy as np

Strokes = list[np.ndarray]


def _a(pts) -> np.ndarray:
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def _arc(cx, cy, r, a0, a1, n=24, ry=None) -> np.ndarray:
    t = np.linspace(a0, a1, n)
    return np.column_stack([cx + r * np.cos(t), cy + (r if ry is None else ry) * np.sin(t)])


def _circle(cx, cy, r, n=36) -> np.ndarray:
    return _arc(cx, cy, r, 0.0, 2 * math.pi, n)


def _arrow_head(tip, direction, size=0.07, spread=0.45) -> np.ndarray:
    d = np.asarray(direction, float)
    d = d / (np.linalg.norm(d) or 1.0)
    back = -d * size
    c, s = math.cos(spread), math.sin(spread)
    lft = np.array([c * back[0] - s * back[1], s * back[0] + c * back[1]])
    r = np.array([c * back[0] + s * back[1], -s * back[0] + c * back[1]])
    tip = np.asarray(tip, float)
    return _a([tip + lft, tip, tip + r])


def _plus(cx, cy, r) -> Strokes:
    return [_a([(cx - r, cy), (cx + r, cy)]), _a([(cx, cy - r), (cx, cy + r)])]


def _minus(cx, cy, r) -> Strokes:
    return [_a([(cx - r, cy), (cx + r, cy)])]


# ----------------------------------------------------------------------------- two-terminal
def _resistor() -> Strokes:
    xs = np.linspace(0.25, 0.75, 7)
    ys = [0, 0.11, -0.11, 0.11, -0.11, 0.11, 0]
    zig = np.column_stack([xs, ys])
    return [np.vstack([[0, 0], zig, [1, 0]])]


def _capacitor() -> Strokes:
    return [
        _a([(0, 0), (0.44, 0)]),
        _a([(0.44, -0.2), (0.44, 0.2)]),
        _a([(0.56, -0.2), (0.56, 0.2)]),
        _a([(0.56, 0), (1, 0)]),
    ]


def _capacitor_polar() -> Strokes:
    curve = _arc(0.72, 0, 0.2, math.pi * 0.78, math.pi * 1.22, 16)
    return [
        _a([(0, 0), (0.44, 0)]),
        _a([(0.44, -0.2), (0.44, 0.2)]),
        curve,
        _a([(curve[len(curve) // 2][0], 0), (1, 0)]),
    ] + _plus(0.33, 0.17, 0.05)


def _inductor() -> Strokes:
    pts = [_a([(0, 0), (0.2, 0)])]
    bumps = []
    r = 0.075
    for k in range(4):
        cx = 0.2 + r + 2 * r * k
        bumps.append(_arc(cx, 0, r, math.pi, 0.0, 12, ry=r * 1.2))
    body = np.vstack([pts[0]] + bumps + [_a([(0.8, 0), (1, 0)])])
    return [body]


def _diode_core(bar_x=0.62) -> Strokes:
    tri = _a([(0.38, 0.16), (0.38, -0.16), (bar_x, 0), (0.38, 0.16)])
    return [
        _a([(0, 0), (0.38, 0)]),
        tri,
        _a([(bar_x, -0.16), (bar_x, 0.16)]),
        _a([(bar_x, 0), (1, 0)]),
    ]


def _led() -> Strokes:
    out = _diode_core()
    for dx in (0.0, 0.1):
        a, b = (0.46 + dx, 0.24), (0.58 + dx, 0.4)
        out.append(_a([a, b]))
        out.append(_arrow_head(b, (b[0] - a[0], b[1] - a[1]), 0.05))
    return out


def _zener() -> Strokes:
    out = _diode_core()
    out[2] = _a([(0.57, -0.2), (0.62, -0.16), (0.62, 0.16), (0.67, 0.2)])
    return out


def _vsource() -> Strokes:
    """Circle with '+' near the start terminal (0,0) and '-' near the end terminal (1,0).

    SPICE ``V1 a b``: node a (first / start) is the positive terminal."""
    return (
        [_a([(0, 0), (0.3, 0)]), _circle(0.5, 0, 0.2), _a([(0.7, 0), (1, 0)])]
        + _plus(0.41, 0, 0.065)
        + _minus(0.59, 0, 0.065)
    )


def _isource() -> Strokes:
    return [
        _a([(0, 0), (0.3, 0)]),
        _circle(0.5, 0, 0.2),
        _a([(0.7, 0), (1, 0)]),
        _a([(0.38, 0), (0.62, 0)]),
        _arrow_head((0.63, 0), (1, 0), 0.07),
    ]


def _vsource_ac() -> Strokes:
    t = np.linspace(0, 2 * math.pi, 24)
    sine = np.column_stack([0.5 + 0.12 * (t / math.pi - 1), 0.07 * np.sin(t)])
    return [_a([(0, 0), (0.3, 0)]), _circle(0.5, 0, 0.2), _a([(0.7, 0), (1, 0)]), sine]


def _battery() -> Strokes:
    return [
        _a([(0, 0), (0.42, 0)]),
        _a([(0.42, -0.2), (0.42, 0.2)]),
        _a([(0.52, -0.11), (0.52, 0.11)]),
        _a([(0.62, -0.2), (0.62, 0.2)]),
        _a([(0.72, -0.11), (0.72, 0.11)]),
        _a([(0.72, 0), (1, 0)]),
    ]


def _switch() -> Strokes:
    return [_a([(0, 0), (0.28, 0)]), _a([(0.28, 0), (0.68, 0.2)]), _a([(0.72, 0), (1, 0)])]


def _lamp() -> Strokes:
    d = 0.2 * math.cos(math.pi / 4)
    return [
        _a([(0, 0), (0.3, 0)]),
        _circle(0.5, 0, 0.2),
        _a([(0.7, 0), (1, 0)]),
        _a([(0.5 - d, -d), (0.5 + d, d)]),
        _a([(0.5 - d, d), (0.5 + d, -d)]),
    ]


# ----------------------------------------------------------------------------- multi-terminal
def _npn(pnp=False) -> Strokes:
    emitter = _a([(0.35, 0.38), (0.8, 0.12), (0.8, 0.0)])
    if pnp:
        head = _arrow_head((0.35 + 0.06, 0.38 - 0.034), (-0.45, 0.26), 0.07)
    else:
        head = _arrow_head((0.8, 0.12), (0.45, -0.26), 0.07)
    return [
        _a([(0, 0.5), (0.35, 0.5)]),
        _a([(0.35, 0.25), (0.35, 0.75)]),
        _a([(0.35, 0.62), (0.8, 0.88), (0.8, 1.0)]),
        emitter,
        head,
    ]


def _nmos() -> Strokes:
    return [
        _a([(0, 0.5), (0.3, 0.5)]),
        _a([(0.3, 0.22), (0.3, 0.78)]),
        _a([(0.4, 0.78), (0.4, 0.62)]),
        _a([(0.4, 0.56), (0.4, 0.44)]),
        _a([(0.4, 0.38), (0.4, 0.22)]),
        _a([(0.4, 0.7), (0.85, 0.7), (0.85, 1.0)]),
        _a([(0.4, 0.3), (0.85, 0.3), (0.85, 0.0)]),
        _a([(0.85, 0.5), (0.4, 0.5)]),
        _arrow_head((0.4, 0.5), (-1, 0), 0.07),
    ]


def _opamp() -> Strokes:
    tri = _a([(0.2, 0.05), (0.2, 0.95), (1.0, 0.5), (0.2, 0.05)])
    return (
        [
            tri,
            _a([(0, 0.75), (0.2, 0.75)]),
            _a([(0, 0.25), (0.2, 0.25)]),
            _a([(1.0, 0.5), (1.2, 0.5)]),
        ]
        + _plus(0.31, 0.75, 0.05)
        + _minus(0.31, 0.25, 0.05)
    )


def _ground() -> Strokes:
    return [
        _a([(0.5, 1.0), (0.5, 0.62)]),
        _a([(0.12, 0.62), (0.88, 0.62)]),
        _a([(0.28, 0.4), (0.72, 0.4)]),
        _a([(0.42, 0.18), (0.58, 0.18)]),
    ]


def _junction() -> Strokes:
    return [_circle(0.5, 0.5, 0.2, 20), _circle(0.5, 0.5, 0.1, 14), _a([(0.5, 0.5), (0.5, 0.5)])]


def _wire() -> Strokes:
    return [_a([(0, 0), (1, 0)])]


TWO_TERMINAL = {
    "resistor": _resistor,
    "capacitor": _capacitor,
    "capacitor_polar": _capacitor_polar,
    "inductor": _inductor,
    "diode": _diode_core,
    "led": _led,
    "zener": _zener,
    "vsource": _vsource,
    "isource": _isource,
    "vsource_ac": _vsource_ac,
    "battery": _battery,
    "switch": _switch,
    "lamp": _lamp,
    "wire": _wire,
}
# id -> (builder, (W, H), {anchor: (x, y)})
MULTI_TERMINAL = {
    "npn": (_npn, (1.0, 1.0), {"base": (0, 0.5), "collector": (0.8, 1.0), "emitter": (0.8, 0.0)}),
    "pnp": (
        lambda: _npn(True),
        (1.0, 1.0),
        {"base": (0, 0.5), "collector": (0.8, 1.0), "emitter": (0.8, 0.0)},
    ),
    "nmos": (_nmos, (1.0, 1.0), {"gate": (0, 0.5), "drain": (0.85, 1.0), "source": (0.85, 0.0)}),
    "opamp": (_opamp, (1.2, 1.0), {"in1": (0, 0.75), "in2": (0, 0.25), "out": (1.2, 0.5)}),
    "ground": (_ground, (1.0, 1.0), {"top": (0.5, 1.0)}),
    "junction": (_junction, (1.0, 1.0), {"center": (0.5, 0.5)}),
}


def component_ids() -> list[str]:
    return list(TWO_TERMINAL) + list(MULTI_TERMINAL)


def is_two_terminal(identity: str) -> bool:
    return identity in TWO_TERMINAL


def two_terminal(identity: str) -> Strokes:
    return TWO_TERMINAL[identity]()


def multi_terminal(
    identity: str,
) -> tuple[Strokes, tuple[float, float], dict[str, tuple[float, float]]]:
    fn, frame, anchors = MULTI_TERMINAL[identity]
    return fn(), frame, dict(anchors)


# ----------------------------------------------------------------------------- symbols
def _integral(contour=False) -> Strokes:
    """Tall S-curve, canonical height ~1.8 (-0.37 .. 1.37): hook bottom-left, hook top-right."""
    bottom = _arc(
        0.18, -0.25, 0.12, math.pi, 2 * math.pi, 10
    )  # (0.06,-.25) -> bottom -> (0.30,-.25)
    top = _arc(0.42, 1.25, 0.12, math.pi, 0.0, 10)  # (0.30,1.25) -> over -> (0.54,1.25)
    st = [np.vstack([bottom, top])]
    if contour:
        st.append(_circle(0.3, 0.5, 0.18, 20))
    return st


def _sum() -> Strokes:
    return [_a([(0.8, 1.4), (0.0, 1.4), (0.45, 0.5), (0.0, -0.4), (0.8, -0.4)])]


def _prod() -> Strokes:
    return [
        _a([(0.0, 1.4), (0.8, 1.4)]),
        _a([(0.15, 1.4), (0.15, -0.4)]),
        _a([(0.65, 1.4), (0.65, -0.4)]),
    ]


def _sqrt() -> Strokes:
    return [_a([(0.0, 0.5), (0.1, 0.55), (0.3, -0.2), (0.6, 1.3), (1.2, 1.3)])]


def _infty() -> Strokes:
    t = np.linspace(0, 2 * math.pi, 40)
    return [np.column_stack([0.5 * np.sin(t), 0.5 + 0.28 * np.sin(2 * t)]) + [0.5, 0.0]]


def _partial() -> Strokes:
    loop = _arc(0.35, 0.45, 0.25, math.pi * 0.2, math.pi * 2.0 + math.pi * 0.2, 24, ry=0.45)
    stem = _a([(0.6, 0.9), (0.55, 1.2), (0.35, 1.4), (0.25, 1.35)])
    return [np.vstack([loop, _a([(0.58, 0.55), (0.62, 0.9)]), stem[1:]])]


def _nabla() -> Strokes:
    return [_a([(0.0, 1.4), (0.8, 1.4), (0.4, 0.0), (0.0, 1.4)])]


def _eq_lines(n=2, y0=0.35, gap=0.3, w=0.8) -> Strokes:
    return [_a([(0, y0 + i * gap), (w, y0 + i * gap)]) for i in range(n)]


def _arrow_r() -> Strokes:
    return [_a([(0, 0.5), (1.0, 0.5)]), _arrow_head((1.0, 0.5), (1, 0), 0.25, 0.5)]


def _arrow_l() -> Strokes:
    return [_a([(0, 0.5), (1.0, 0.5)]), _arrow_head((0.0, 0.5), (-1, 0), 0.25, 0.5)]


def _arrow_u() -> Strokes:
    return [_a([(0.4, -0.1), (0.4, 1.1)]), _arrow_head((0.4, 1.1), (0, 1), 0.25, 0.5)]


def _arrow_d() -> Strokes:
    return [_a([(0.4, -0.1), (0.4, 1.1)]), _arrow_head((0.4, -0.1), (0, -1), 0.25, 0.5)]


def _dots(n: int, y: float = 0.1) -> Strokes:
    return [_a([(0.3 * i, y), (0.3 * i + 0.01, y)]) for i in range(n)]


def _symbols() -> dict[str, callable]:
    return {
        "−": lambda: [_a([(0, 0.45), (0.8, 0.45)])],
        "⋅": lambda: [_a([(0.0, 0.45), (0.02, 0.45)])],
        "•": lambda: [_circle(0.5, 0.5, 0.35, 16), _circle(0.5, 0.5, 0.18, 10)],
        "×": lambda: [_a([(0.0, 0.1), (0.8, 0.9)]), _a([(0.0, 0.9), (0.8, 0.1)])],
        "÷": lambda: [
            _a([(0, 0.5), (0.8, 0.5)]),
            _a([(0.4, 0.85), (0.41, 0.85)]),
            _a([(0.4, 0.15), (0.41, 0.15)]),
        ],
        "±": lambda: [
            _a([(0, 0.0), (0.8, 0.0)]),
            _a([(0, 0.55), (0.8, 0.55)]),
            _a([(0.4, 0.25), (0.4, 0.85)]),
        ],
        "∓": lambda: [
            _a([(0, 0.9), (0.8, 0.9)]),
            _a([(0, 0.35), (0.8, 0.35)]),
            _a([(0.4, 0.05), (0.4, 0.65)]),
        ],
        "≠": lambda: _eq_lines() + [_a([(0.15, 0.0), (0.65, 0.95)])],
        "≤": lambda: [_a([(0.8, 0.9), (0.0, 0.55), (0.8, 0.2)]), _a([(0.0, -0.05), (0.8, -0.05)])],
        "≥": lambda: [_a([(0.0, 0.9), (0.8, 0.55), (0.0, 0.2)]), _a([(0.0, -0.05), (0.8, -0.05)])],
        "≈": lambda: [
            np.column_stack(
                [np.linspace(0, 0.8, 16), 0.65 + 0.1 * np.sin(np.linspace(0, 2 * math.pi, 16))]
            ),
            np.column_stack(
                [np.linspace(0, 0.8, 16), 0.3 + 0.1 * np.sin(np.linspace(0, 2 * math.pi, 16))]
            ),
        ],
        "≡": lambda: _eq_lines(3, 0.2, 0.28),
        "∼": lambda: [
            np.column_stack(
                [np.linspace(0, 0.8, 16), 0.5 + 0.12 * np.sin(np.linspace(0, 2 * math.pi, 16))]
            )
        ],
        "∝": lambda: [
            np.vstack([_arc(0.2, 0.4, 0.2, 0.0, 2 * math.pi, 16), _a([(0.4, 0.4), (0.8, 0.4)])])
        ],
        "∫": _integral,
        "∮": lambda: _integral(True),
        "∑": _sum,
        "∏": _prod,
        "√": _sqrt,
        "∞": _infty,
        "∂": _partial,
        "∇": _nabla,
        "→": _arrow_r,
        "←": _arrow_l,
        "↑": _arrow_u,
        "↓": _arrow_d,
        "↔": lambda: [
            _a([(0, 0.5), (1.0, 0.5)]),
            _arrow_head((1.0, 0.5), (1, 0), 0.2, 0.5),
            _arrow_head((0.0, 0.5), (-1, 0), 0.2, 0.5),
        ],
        "⇒": lambda: [
            _a([(0, 0.62), (0.9, 0.62)]),
            _a([(0, 0.38), (0.9, 0.38)]),
            _arrow_head((1.0, 0.5), (1, 0), 0.3, 0.6),
        ],
        "⇔": lambda: [
            _a([(0.1, 0.62), (0.9, 0.62)]),
            _a([(0.1, 0.38), (0.9, 0.38)]),
            _arrow_head((1.0, 0.5), (1, 0), 0.3, 0.6),
            _arrow_head((0.0, 0.5), (-1, 0), 0.3, 0.6),
        ],
        "↦": lambda: [
            _a([(0, 0.2), (0, 0.8)]),
            _a([(0, 0.5), (1.0, 0.5)]),
            _arrow_head((1.0, 0.5), (1, 0), 0.2, 0.5),
        ],
        "°": lambda: [_circle(0.2, 1.1, 0.15, 14)],
        "′": lambda: [_a([(0.15, 1.4), (0.05, 0.95)])],
        "…": lambda: _dots(3),
        "⋯": lambda: [_a([(0.3 * i, 0.45), (0.3 * i + 0.01, 0.45)]) for i in range(3)],
        "∈": lambda: [
            np.vstack(
                [
                    _a([(0.8, 0.9)]),
                    _arc(0.45, 0.45, 0.45, math.pi * 0.35, math.pi * 1.65, 18, ry=0.45),
                    _a([(0.8, 0.0)]),
                ]
            ),
            _a([(0.1, 0.45), (0.8, 0.45)]),
        ],
        "∪": lambda: [
            np.vstack(
                [
                    _a([(0.0, 0.9)]),
                    _arc(0.4, 0.4, 0.4, math.pi, 2 * math.pi, 16, ry=0.5),
                    _a([(0.8, 0.9)]),
                ]
            )
        ],
        "∩": lambda: [
            np.vstack(
                [_a([(0.0, 0.0)]), _arc(0.4, 0.5, 0.4, math.pi, 0.0, 16, ry=0.5), _a([(0.8, 0.0)])]
            )
        ],
        "⊂": lambda: [
            np.vstack(
                [
                    _a([(0.8, 0.9)]),
                    _arc(0.5, 0.45, 0.45, math.pi * 0.5, math.pi * 1.5, 16),
                    _a([(0.8, 0.0)]),
                ]
            )
        ],
        "∀": lambda: [_a([(0.0, 1.0), (0.4, 0.0), (0.8, 1.0)]), _a([(0.15, 0.5), (0.65, 0.5)])],
        "∃": lambda: [
            _a([(0.0, 1.0), (0.8, 1.0), (0.8, 0.0), (0.0, 0.0)]),
            _a([(0.0, 0.5), (0.8, 0.5)]),
        ],
        "⟨": lambda: [_a([(0.3, 1.3), (0.0, 0.5), (0.3, -0.3)])],
        "⟩": lambda: [_a([(0.0, 1.3), (0.3, 0.5), (0.0, -0.3)])],
        "‖": lambda: [_a([(0.0, 1.3), (0.0, -0.3)]), _a([(0.2, 1.3), (0.2, -0.3)])],
        "ℏ": lambda: [
            _a([(0.1, 1.4), (0.1, 0.0)]),
            _a([(0.0, 1.0), (0.3, 1.0)]),
            _a([(0.1, 0.6), (0.3, 0.9), (0.5, 0.6), (0.5, 0.0)]),
        ],
        "µ": lambda: [
            _a([(0.0, 0.9), (0.0, -0.4)]),
            _a([(0.0, 0.3), (0.2, 0.0), (0.45, 0.0), (0.5, 0.2), (0.5, 0.9)]),
            _a([(0.5, 0.2), (0.6, 0.0)]),
        ],
    }


SYMBOLS = _symbols()


def symbol_strokes(ch: str) -> Strokes | None:
    fn = SYMBOLS.get(ch)
    return None if fn is None else [np.asarray(s, float) for s in fn()]


def box_strokes() -> Strokes:
    """Placeholder glyph for unknown symbols (a simple box)."""
    return [_a([(0.05, 0.0), (0.75, 0.0), (0.75, 1.0), (0.05, 1.0), (0.05, 0.0)])]
