"""Plot DSL -> axes, ticks, labels and curves as Units (local mm, y down, origin top-left).

DSL (PLAN §4): ``;`` or newline separated ``key: value`` with ``y = expr`` (repeatable),
``x: a..b``, ``y: a..b`` (optional), ``xlabel``, ``ylabel``, ``title``, ``grid: on|off``,
``ticks: n``.  Expressions are evaluated by a whitelist AST walker (no ``eval``).
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field

import numpy as np

from hwclone.layout._geom import line_unit, word_unit
from hwclone.layout.config import LayoutConfig
from hwclone.layout.text import TextMetrics
from hwclone.types import Unit


class PlotError(ValueError):
    pass


# ------------------------------------------------------------------------------ safe evaluator
_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log, "ln": np.log,
    "sqrt": np.sqrt, "abs": np.abs, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
}  # fmt: skip
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_MAX_NODES = 200


def compile_expr(src: str):
    """Parse ``src`` into a callable ``f(x: ndarray) -> ndarray``. Raises PlotError if unsafe."""
    src = src.strip().replace("^", "**")
    if not src or len(src) > 300:
        raise PlotError("empty or too long expression")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise PlotError(f"bad expression {src!r}: {e.msg}") from None
    count = 0

    def check(node: ast.AST) -> None:
        nonlocal count
        count += 1
        if count > _MAX_NODES:
            raise PlotError("expression too complex")
        if isinstance(node, ast.Expression):
            check(node.body)
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise PlotError(f"operator {type(node.op).__name__} not allowed")
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd)):
                raise PlotError("operator not allowed")
            check(node.operand)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise PlotError("only numeric constants allowed")
        elif isinstance(node, ast.Name):
            if node.id != "x" and node.id not in _CONSTS:
                raise PlotError(f"unknown name {node.id!r}")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise PlotError("only calls to sin cos tan exp log sqrt abs sinh cosh tanh allowed")
            if node.keywords or len(node.args) != 1:
                raise PlotError("functions take exactly one positional argument")
            check(node.args[0])
        else:
            raise PlotError(f"{type(node).__name__} not allowed in expressions")

    check(tree)

    def ev(node: ast.AST, x: np.ndarray) -> np.ndarray:
        if isinstance(node, ast.Expression):
            return ev(node.body, x)
        if isinstance(node, ast.Constant):
            return np.full_like(x, float(node.value))
        if isinstance(node, ast.Name):
            return x if node.id == "x" else np.full_like(x, _CONSTS[node.id])
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand, x)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left, x), ev(node.right, x)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            return np.power(a, b)
        if isinstance(node, ast.Call):
            return _FUNCS[node.func.id](ev(node.args[0], x))  # type: ignore[union-attr]
        raise PlotError("unreachable")

    def f(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            y = ev(tree, x)
        y = np.asarray(y, dtype=float)
        y[~np.isfinite(y)] = np.nan
        return y

    return f


def eval_const(src: str) -> float:
    v = compile_expr(src)(np.array([0.0]))
    if not np.isfinite(v[0]):
        raise PlotError(f"{src!r} is not a finite constant")
    return float(v[0])


# ------------------------------------------------------------------------------ DSL parsing
@dataclass
class PlotSpec:
    curves: list[str] = field(default_factory=list)
    x_range: tuple[float, float] = (0.0, 1.0)
    y_range: tuple[float, float] | None = None
    xlabel: str = ""
    ylabel: str = ""
    title: str = ""
    grid: bool = False
    ticks: int = 5


def parse_plot(src: str) -> PlotSpec:
    spec = PlotSpec()
    have_x = False
    for raw in src.replace("\n", ";").split(";"):
        stmt = raw.strip()
        if not stmt or stmt.startswith("#"):
            continue
        # y = expr (but not "y: a..b")
        if "=" in stmt and (":" not in stmt or stmt.index("=") < stmt.index(":")):
            lhs, rhs = stmt.split("=", 1)
            if lhs.strip().lower() not in ("y", "y(x)", "f(x)"):
                raise PlotError(f"unsupported assignment {stmt!r}")
            compile_expr(rhs)  # validate now
            spec.curves.append(rhs.strip())
            continue
        if ":" not in stmt:
            raise PlotError(f"cannot parse plot statement {stmt!r}")
        key, val = (s.strip() for s in stmt.split(":", 1))
        key = key.lower()
        if key in ("x", "y"):
            if ".." not in val:
                raise PlotError(f"range expected 'a..b', got {val!r}")
            a, b = val.split("..", 1)
            lo, hi = eval_const(a), eval_const(b)
            if not hi > lo:
                raise PlotError(f"empty range {val!r}")
            if key == "x":
                spec.x_range, have_x = (lo, hi), True
            else:
                spec.y_range = (lo, hi)
        elif key in ("xlabel", "ylabel", "title"):
            setattr(spec, key, val)
        elif key == "grid":
            spec.grid = val.lower() in ("on", "true", "yes", "1")
        elif key == "ticks":
            spec.ticks = max(2, min(15, int(float(val))))
        else:
            raise PlotError(f"unknown plot key {key!r}")
    if not spec.curves:
        raise PlotError("plot has no 'y = expr' curve")
    if not have_x:
        spec.x_range = (-5.0, 5.0)
    return spec


# ------------------------------------------------------------------------------ numerics
def nice_step(span: float, n: int) -> float:
    raw = span / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag * 1.0001:
            return m * mag
    return 10 * mag


def nice_ticks(lo: float, hi: float, n: int) -> list[float]:
    step = nice_step(hi - lo, n)
    first = math.ceil(lo / step - 1e-9)
    last = math.floor(hi / step + 1e-9)
    return [round(k * step, 10) for k in range(first, last + 1)]


def fmt_tick(v: float) -> str:
    if abs(v) < 1e-12:
        return "0"
    s = f"{v:.4g}"
    return s.replace("e+0", "e").replace("e-0", "e-") if "e" in s else s


def sample_curve(
    f, x0: float, x1: float, *, aspect: float = 1.5, n0: int = 240, max_pts: int = 4000,
    yscale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Adaptive sampling: refine intervals next to sharp turns, jumps and NaN boundaries.

    ``aspect`` is plot width/height in mm; the turning angle is measured in a normalized space
    where x spans ``aspect`` and y spans 1 (``yscale`` = the y span used for normalization).
    """
    xs = np.linspace(x0, x1, n0)
    ys = f(xs)
    if yscale is None:
        fin = ys[np.isfinite(ys)]
        yscale = float(np.ptp(fin)) if fin.size > 1 and np.ptp(fin) > 0 else 1.0
    for _ in range(8):
        if len(xs) >= max_pts:
            break
        px = (xs - x0) / (x1 - x0) * aspect
        py = np.where(np.isfinite(ys), ys / yscale, np.nan)
        refine = np.zeros(len(xs) - 1, dtype=bool)
        fin = np.isfinite(py)
        refine |= fin[:-1] != fin[1:]  # NaN boundary (domain edge / pole)
        dx, dy = np.diff(px), np.diff(py)
        ang = np.arctan2(dy, dx)
        turn = np.abs(np.diff(ang))
        turn = np.minimum(turn, 2 * np.pi - turn)
        bad = np.nan_to_num(turn, nan=0.0) > 0.12
        refine[:-1] |= bad
        refine[1:] |= bad
        # large jumps between neighbours
        with np.errstate(invalid="ignore"):
            refine |= np.nan_to_num(np.abs(dy), nan=0.0) > 0.08
        refine &= np.diff(xs) > (x1 - x0) * 1e-7
        if not refine.any():
            break
        if refine.sum() + len(xs) > max_pts:
            idx = np.flatnonzero(refine)[: max_pts - len(xs)]
            refine[:] = False
            refine[idx] = True
        mids = (xs[:-1] + xs[1:])[refine] / 2
        xs = np.sort(np.concatenate([xs, mids]))
        ys = f(xs)
    return xs, ys


def auto_y_range(ys_list: list[np.ndarray]) -> tuple[float, float]:
    fin = np.concatenate([y[np.isfinite(y)] for y in ys_list]) if ys_list else np.array([])
    if fin.size == 0:
        return (-1.0, 1.0)
    lo, hi = float(fin.min()), float(fin.max())
    q_lo, q_hi = (float(v) for v in np.percentile(fin, [8, 92]))
    span = q_hi - q_lo
    if (hi - lo) > 4 * max(span, 1e-12):  # poles / blow-ups: robust range
        lo, hi = max(lo, q_lo - 0.6 * span), min(hi, q_hi + 0.6 * span)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    pad = 0.06 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    step = nice_step(hi - lo, 5)
    return (math.floor(lo / step) * step, math.ceil(hi / step) * step)


def clip_polylines(
    xs: np.ndarray, ys: np.ndarray, lo: float, hi: float, jump: float
) -> list[np.ndarray]:
    """Split at NaNs/jumps and clip to [lo, hi] (crossing points interpolated)."""
    out: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []

    def end() -> None:
        nonlocal cur
        if len(cur) >= 2:
            out.append(cur)
        cur = []

    for i in range(len(xs) - 1):
        xa, ya, xb, yb = xs[i], ys[i], xs[i + 1], ys[i + 1]
        if not (np.isfinite(ya) and np.isfinite(yb)):
            end()
            continue
        if abs(yb - ya) > jump:
            end()
            continue
        # clip segment parametrically to lo<=y<=hi
        t0, t1 = 0.0, 1.0
        dy = yb - ya
        if dy == 0:
            if not lo <= ya <= hi:
                end()
                continue
        else:
            ta, tb = (lo - ya) / dy, (hi - ya) / dy
            if ta > tb:
                ta, tb = tb, ta
            t0, t1 = max(0.0, ta), min(1.0, tb)
            if t0 >= t1:
                end()
                continue
        p0 = (xa + t0 * (xb - xa), ya + t0 * dy)
        p1 = (xa + t1 * (xb - xa), ya + t1 * dy)
        if (
            t0 > 0
            or not cur
            or cur
            and (abs(cur[-1][0] - p0[0]) > 1e-12 or abs(cur[-1][1] - p0[1]) > 1e-12)
        ):
            end()
            cur = [p0]
        cur.append(p1)
        if t1 < 1.0:
            end()
    end()
    return [np.array(p) for p in out]


# ------------------------------------------------------------------------------ layout
def layout_plot(
    src: str, cfg: LayoutConfig, metrics: TextMetrics | None = None,
    size_mm: tuple[float, float] | None = None,
) -> tuple[list[Unit], float, float]:  # fmt: skip
    """Return (units, width_mm, height_mm) in local coordinates (origin top-left, y down)."""
    metrics = metrics or TextMetrics()
    spec = parse_plot(src)
    W, H = size_mm or cfg.plot_size_mm
    lab_xh = cfg.x_height_mm * cfg.label_scale
    name_xh = cfg.x_height_mm * 0.9
    ml = 13.0
    mr = 6.0 if not spec.xlabel else 5.5 + metrics.word_width_mm(spec.xlabel, name_xh)
    mt = 10.0 + (7.5 if spec.title else 0.0)
    mb = 4.0 + 2.1 * lab_xh + 3.0
    pw, ph = W - ml - mr, H - mt - mb
    x0, x1 = spec.x_range

    f_list = [compile_expr(c) for c in spec.curves]
    samples = [sample_curve(f, x0, x1, aspect=pw / ph, yscale=None) for f in f_list]
    uniform = np.linspace(x0, x1, 400)
    y0, y1 = spec.y_range if spec.y_range else auto_y_range([f(uniform) for f in f_list])
    if spec.y_range:
        samples = [sample_curve(f, x0, x1, aspect=pw / ph, yscale=y1 - y0) for f in f_list]

    def px(x: float) -> float:
        return ml + (x - x0) / (x1 - x0) * pw

    def py(y: float) -> float:
        return mt + (y1 - y) / (y1 - y0) * ph

    # axes cross at the origin when it is inside the range, otherwise along the lower/left edge
    ax_y = py(0.0) if y0 <= 0 <= y1 else py(y0)  # y of x-axis
    ax_x = px(0.0) if x0 <= 0 <= x1 else px(x0)  # x of y-axis
    arrow = 1.6
    units: list[Unit] = []
    groups: dict[str, list[Unit]] = {
        k: [] for k in ("axes", "grid", "ticks", "tlabels", "labels", "curves")
    }

    def add(group: str, u: Unit) -> None:
        groups[group].append(u)

    xa0, xa1 = ml - 1.0, ml + pw + 2.5
    ya0, ya1 = mt + ph + 1.0, mt - 2.5
    add("axes", line_unit([[xa0, ax_y], [xa1, ax_y]], "axis-x"))
    add(
        "axes",
        line_unit(
            [[xa1 - arrow, ax_y - arrow * 0.5], [xa1, ax_y], [xa1 - arrow, ax_y + arrow * 0.5]],
            "line",
            role="arrowhead",
        ),
    )
    add("axes", line_unit([[ax_x, ya0], [ax_x, ya1]], "axis-y"))
    add(
        "axes",
        line_unit(
            [[ax_x - arrow * 0.5, ya1 + arrow], [ax_x, ya1], [ax_x + arrow * 0.5, ya1 + arrow]],
            "line",
            role="arrowhead",
        ),
    )

    xt = nice_ticks(x0, x1, spec.ticks)
    yt = nice_ticks(y0, y1, spec.ticks)
    tick = 1.2

    def lab(
        text: str,
        cx: float,
        top: float,
        group: str = "tlabels",
        xh: float = lab_xh,
        anchor: str = "c",
    ) -> None:
        w = metrics.word_width_mm(text, xh)
        x = cx - w / 2 if anchor == "c" else cx - w if anchor == "r" else cx
        add(group, word_unit(text, x, top + 1.5 * xh, w, xh))

    zero_both = x0 <= 0 <= x1 and y0 <= 0 <= y1
    for t in xt:
        X = px(t)
        if spec.grid:
            add("grid", line_unit([[X, mt], [X, mt + ph]], "grid"))
        add("ticks", line_unit([[X, ax_y - tick / 2], [X, ax_y + tick / 2]], "tick"))
        if abs(t) < 1e-12 and zero_both:
            continue
        lab(fmt_tick(t), X, ax_y + 1.8)
    for t in yt:
        Y = py(t)
        if spec.grid:
            add("grid", line_unit([[ml, Y], [ml + pw, Y]], "grid"))
        add("ticks", line_unit([[ax_x - tick / 2, Y], [ax_x + tick / 2, Y]], "tick"))
        if abs(t) < 1e-12 and zero_both:
            continue
        lab(fmt_tick(t), ax_x - 1.8, Y - 1.05 * lab_xh, anchor="r")
    if spec.xlabel:  # right of the x arrow tip, centred on the axis
        lab(spec.xlabel, xa1 + 1.5, ax_y - 1.05 * name_xh, "labels", name_xh, "l")
    if spec.ylabel:  # above the y arrow tip
        w = metrics.word_width_mm(spec.ylabel, name_xh)
        lab(spec.ylabel, max(ax_x, w / 2), ya1 - 1.5 - 2.1 * name_xh, "labels", name_xh, "c")
    if spec.title:
        lab(spec.title, ml + pw / 2, 0.8, "labels", cfg.x_height_mm * 1.1)

    jump = 0.5 * (y1 - y0)
    for xs, ys in samples:
        for poly in clip_polylines(xs, ys, y0, y1, jump):
            path = np.column_stack([[px(a) for a in poly[:, 0]], [py(b) for b in poly[:, 1]]])
            add("curves", _curve(path))

    for g in groups.values():
        units.extend(g)
    return units, W, H


def _curve(path: np.ndarray) -> Unit:
    u = line_unit(path, "curve")
    u.kind = "curve"
    return u


__all__ = ["PlotError", "PlotSpec", "compile_expr", "layout_plot", "parse_plot", "sample_curve"]
