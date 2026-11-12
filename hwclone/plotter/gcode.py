"""InkDocument -> GRBL G-code.

Pipeline per page: page mm -> machine mm (bounds-checked) -> drop degenerate strokes -> group by
``unit_id`` -> reorder groups to shorten pen-up travel (strokes inside a group keep their order and
direction) -> emit G-code with per-stroke feed rates derived from ``PenStroke.speed``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hwclone.types import InkDocument, PenStroke

from .machine import MachineConfig

EPS = 1e-6


class BoundsError(ValueError):
    """A coordinate falls outside the machine bed."""


@dataclass
class PlotOptions:
    feed_scale: float = 1.0
    optimize_travel: bool = True
    page: int = 0
    two_opt_passes: int = 40  # upper bound on 2-opt improvement passes
    dot_mm: float = 0.2  # strokes shorter than this are drawn as a dot (pen down, tiny move, up)
    speed_split_ratio: float = 0.25  # split a stroke into F runs when speed deviates by more
    comments: bool = True


def num(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


# --------------------------------------------------------------------------- pen macros
class PenMacros:
    """Renders the configured pen-lift templates (shared with patterns.py)."""

    def __init__(self, machine: MachineConfig):
        self.m = machine
        self.p = machine.pen
        self.dwell = f"G4 P{num(self.p.settle_ms / 1000.0)}" if self.p.settle_ms > 0 else None

    def _fmt(self, tpl: str, **kw: float) -> list[str]:
        vals = {"s": 0, "z": 0.0, "f": self.p.z_feed, "dwell_s": self.p.settle_ms / 1000.0}
        vals.update(kw)
        for k in ("s", "z", "f", "dwell_s"):
            vals[k] = num(float(vals[k]))  # type: ignore[assignment]
        return [ln.strip() for ln in tpl.format(**vals).splitlines() if ln.strip()]

    def up(self) -> list[str]:
        out = self._fmt(self.p.up_gcode, s=self.p.servo_s_up, z=self.p.z_up)
        return out + ([self.dwell] if self.dwell else [])

    def down(self, z: float | None = None, s: float | None = None) -> list[str]:
        out = self._fmt(
            self.p.down_gcode,
            s=self.p.servo_s_down if s is None else s,
            z=self.p.z_down_min if z is None else z,
        )
        return out + ([self.dwell] if self.dwell else [])

    def z_for_pressure(self, pressure: float) -> float:
        if not np.isfinite(pressure):
            pressure = 0.5
        p = min(1.0, max(0.0, float(pressure)))
        return self.p.z_down_min + p * (self.p.z_down_max - self.p.z_down_min)


# --------------------------------------------------------------------------- internal strokes
@dataclass
class _Stroke:
    pts: np.ndarray  # (N,2) machine mm
    feeds: list[tuple[int, float]]  # (first segment index, F mm/min) runs
    z: np.ndarray | None  # per-point Z (follow-pressure) or None
    z_mean: float  # stroke Z depth (for per-stroke mode)
    unit_id: str | None


def _runs(speeds: np.ndarray | None, n_seg: int, machine: MachineConfig, opts: PlotOptions):
    f = machine.feed
    lo, hi = f.draw_min, f.draw_max

    def clamp(v: float) -> float:
        return float(min(hi, max(lo, round(v))))

    if speeds is None or n_seg < 1:
        return [(0, clamp(f.draw_default * opts.feed_scale))]
    seg = np.asarray(speeds, float)[-n_seg:] if len(speeds) > n_seg else np.asarray(speeds, float)
    if len(seg) < n_seg:  # speed array shorter than expected: pad
        seg = np.concatenate([seg, np.full(n_seg - len(seg), np.nan)])
    ok = np.isfinite(seg) & (seg > 0)
    if not ok.any():
        return [(0, clamp(f.draw_default * opts.feed_scale))]
    fill = float(np.median(seg[ok]))
    seg = np.where(ok, seg, fill)
    runs: list[tuple[int, list[float]]] = [(0, [seg[0]])]
    for i in range(1, n_seg):
        ref = float(np.mean(runs[-1][1]))
        if abs(seg[i] - ref) / ref > opts.speed_split_ratio:
            runs.append((i, [seg[i]]))
        else:
            runs[-1][1].append(seg[i])
    return [(i, clamp(float(np.median(v)) * 60.0 * opts.feed_scale)) for i, v in runs]


def _prepare(doc: InkDocument, machine: MachineConfig, opts: PlotOptions) -> list[_Stroke]:
    if not 0 <= opts.page < len(doc.pages):
        raise IndexError(f"page {opts.page} out of range (document has {len(doc.pages)})")
    page = doc.pages[opts.page]
    macros = PenMacros(machine)
    follow = machine.pen.variant == "zaxis" and machine.pen.z_follow_pressure
    out: list[_Stroke] = []
    W, H = machine.bed.width_mm, machine.bed.height_mm
    for si, s in enumerate(page.strokes):
        P = np.asarray(s.points, float).reshape(-1, 2)
        if len(P) == 0:
            continue
        mx = np.empty(len(P))
        my = np.empty(len(P))
        for k, (x, y) in enumerate(P):
            mx[k], my[k] = machine.page_to_machine(x, y)
        M = np.column_stack([mx, my])
        bad = (M[:, 0] < -EPS) | (M[:, 0] > W + EPS) | (M[:, 1] < -EPS) | (M[:, 1] > H + EPS)
        if bad.any():
            k = int(np.argmax(bad))
            raise BoundsError(
                f"stroke {si} (unit {s.unit_id}) point {k}: page ({P[k, 0]:.2f}, {P[k, 1]:.2f}) mm "
                f"-> machine ({M[k, 0]:.2f}, {M[k, 1]:.2f}) outside bed {W:g}x{H:g} mm"
            )
        M = np.round(np.clip(M, 0, [W, H]), 3)
        pr = None if s.pressure is None else np.asarray(s.pressure, float).reshape(-1)
        if pr is not None and len(pr) != len(P):
            pr = None
        sp = None if s.speed is None else np.asarray(s.speed, float).reshape(-1)
        if sp is not None and len(sp) != len(P):
            sp = None
        # drop consecutive duplicates
        keep = np.ones(len(M), bool)
        keep[1:] = np.any(np.abs(np.diff(M, axis=0)) > 1e-9, axis=1)
        L = 0.0 if len(M) == 1 else float(np.linalg.norm(np.diff(M, axis=0), axis=1).sum())
        if L < 1e-9 and len(M) != 1:
            continue  # zero-length stroke
        M2 = M[keep]
        pr2 = None if pr is None else pr[keep]
        sp2 = None if sp is None else sp[keep]
        if len(M2) == 1 or opts.dot_mm > L:  # dot: pen down, minimal move, pen up
            p0 = M2[0]
            step = 0.1
            end = p0 + np.array([step, 0.0])
            if end[0] > W:
                end = p0 - np.array([step, 0.0])
            M2 = np.vstack([p0, end]) if len(M2) == 1 else np.vstack([M2[0], M2[-1]])
            if np.allclose(M2[0], M2[1]):
                M2[1] = end
            pr2 = None if pr2 is None else pr2[:1].repeat(2)
            sp2 = None
        zmean = macros.z_for_pressure(
            float(np.nanmean(pr2)) if pr2 is not None and np.isfinite(pr2).any() else 0.5
        )
        zpts = None
        if follow:
            base = pr2 if pr2 is not None else np.full(len(M2), 0.5)
            zpts = np.array([macros.z_for_pressure(v) for v in base])
        out.append(_Stroke(M2, _runs(sp2, len(M2) - 1, machine, opts), zpts, zmean, s.unit_id))
    return out


# --------------------------------------------------------------------------- travel optimisation
def _group(strokes: list[_Stroke]) -> list[list[_Stroke]]:
    groups: dict[str, list[_Stroke]] = {}
    order: list[list[_Stroke]] = []
    for s in strokes:
        if s.unit_id is None:
            order.append([s])
        elif s.unit_id in groups:
            groups[s.unit_id].append(s)
        else:
            groups[s.unit_id] = [s]
            order.append(groups[s.unit_id])
    return order


def travel_length(groups: list[list[_Stroke]], start=(0.0, 0.0)) -> float:
    """Total pen-up distance when drawing the groups in order (incl. intra-group hops)."""
    pos = np.asarray(start, float)
    total = 0.0
    for g in groups:
        for s in g:
            total += float(np.linalg.norm(s.pts[0] - pos))
            pos = s.pts[-1]
    return total


def _optimize(groups: list[list[_Stroke]], start, passes: int) -> list[list[_Stroke]]:
    n = len(groups)
    if n < 2:
        return groups
    entry = np.array([g[0].pts[0] for g in groups])
    exit_ = np.array([g[-1].pts[-1] for g in groups])
    start = np.asarray(start, float)
    # greedy nearest neighbour
    left = set(range(n))
    cur = start
    order: list[int] = []
    while left:
        idx = np.fromiter(left, int)
        d = np.linalg.norm(entry[idx] - cur, axis=1)
        k = int(idx[int(np.argmin(d))])
        order.append(k)
        left.remove(k)
        cur = exit_[k]

    # 2-opt with fixed group direction (segment reversal), vectorised over j
    def dist(a, b):
        return np.linalg.norm(a - b, axis=-1)

    for _ in range(passes):
        o = np.array(order)
        ent, ex = entry[o], exit_[o]
        fwd = np.concatenate([[0.0], np.cumsum(dist(ex[:-1], ent[1:]))])
        rev = np.concatenate([[0.0], np.cumsum(dist(ex[1:], ent[:-1]))])
        improved = False
        for i in range(n - 1):
            prev = start if i == 0 else ex[i - 1]
            js = np.arange(i + 1, n)
            nxt_valid = js + 1 < n
            nxt_ent = ent[np.minimum(js + 1, n - 1)]
            old = (
                dist(prev, ent[i])
                + (fwd[js] - fwd[i])
                + np.where(nxt_valid, dist(ex[js], nxt_ent), 0.0)
            )
            new = (
                dist(prev, ent[js])
                + (rev[js] - rev[i])
                + np.where(nxt_valid, dist(ex[i], nxt_ent), 0.0)
            )
            gain = old - new
            k = int(np.argmax(gain))
            if gain[k] > 1e-9:
                j = int(js[k])
                order[i : j + 1] = order[i : j + 1][::-1]
                improved = True
                break
        if not improved:
            break
    return [groups[i] for i in order]


# --------------------------------------------------------------------------- emission
def generate_gcode(
    doc: InkDocument, machine: MachineConfig, opts: PlotOptions | None = None
) -> str:
    opts = opts or PlotOptions()
    strokes = _prepare(doc, machine, opts)
    groups = _group(strokes)
    naive = travel_length(groups)
    if opts.optimize_travel:
        groups = _optimize(groups, (0.0, 0.0), opts.two_opt_passes)
    macros = PenMacros(machine)
    zax = machine.pen.variant == "zaxis"
    follow = zax and machine.pen.z_follow_pressure
    fd = machine.feed
    L: list[str] = []
    pc = machine.pen
    L.append(  # D-58: pen-state rules for the simulator (written even with comments off)
        f"; hwclone-machine: variant={pc.variant} z_up={num(pc.z_up)} "
        f"z_down_min={num(pc.z_down_min)} servo_s_up={num(pc.servo_s_up)} "
        f"servo_s_down={num(pc.servo_s_down)} bed={num(machine.bed.width_mm)}x"
        f"{num(machine.bed.height_mm)}"
    )
    if opts.comments:
        L += [
            f"; hwclone plot, page {opts.page + 1}/{len(doc.pages)}",
            f"; machine: {machine.name} ({machine.pen.variant}), bed "
            f"{num(machine.bed.width_mm)}x{num(machine.bed.height_mm)} mm",
            f"; strokes: {sum(len(g) for g in groups)}, units: {len(groups)}, "
            f"travel naive/optimised: {naive:.0f}/{travel_length(groups):.0f} mm",
        ]
    L += ["G21", "G90", "G17"] + macros.up()
    pos = (0.0, 0.0)
    last_f: float | None = None
    for g in groups:
        if opts.comments and g[0].unit_id is not None:
            L.append(f"; unit {g[0].unit_id}")
        for s in g:
            x0, y0 = float(s.pts[0, 0]), float(s.pts[0, 1])
            if (x0, y0) != pos:
                if fd.use_g0:
                    L.append(f"G0 X{num(x0)} Y{num(y0)}")
                else:
                    L.append(f"G1 X{num(x0)} Y{num(y0)} F{num(fd.travel)}")
                    last_f = fd.travel
            z0 = float(s.z[0]) if follow and s.z is not None else s.z_mean
            L += macros.down(z=z0) if zax else macros.down()
            runs = s.feeds
            ri = 0
            for k in range(1, len(s.pts)):
                while ri + 1 < len(runs) and k - 1 >= runs[ri + 1][0]:
                    ri += 1
                f = runs[ri][1]
                word = f"G1 X{num(s.pts[k, 0])} Y{num(s.pts[k, 1])}"
                if follow and s.z is not None:
                    word += f" Z{num(s.z[k])}"
                if f != last_f:
                    word += f" F{num(f)}"
                    last_f = f
                L.append(word)
            L += macros.up()
            pos = (float(s.pts[-1, 0]), float(s.pts[-1, 1]))
    L += ["G0 X0 Y0", "M2"]
    return "\n".join(L) + "\n"


def generate_all(
    doc: InkDocument, machine: MachineConfig, opts: PlotOptions | None = None
) -> list[str]:
    """One G-code program per page."""
    opts = opts or PlotOptions()
    out = []
    for i in range(len(doc.pages)):
        o = PlotOptions(**{**opts.__dict__, "page": i})
        out.append(generate_gcode(doc, machine, o))
    return out


__all__ = [
    "BoundsError",
    "PenMacros",
    "PenStroke",
    "PlotOptions",
    "generate_all",
    "generate_gcode",
    "num",
    "travel_length",
]
