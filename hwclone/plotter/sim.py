"""G-code parser and plotter simulator.

Supported: G0 G1 G4 G17 G20(rejected) G21 G90 G91 G92 M2 M3 M5 M30, F/S/X/Y/Z words, ``;`` and
``( )`` comments, GRBL ``$`` lines (ignored).

Time model (documented simplification): contiguous motion blocks (broken by dwells, spindle
commands and program end) are planned GRBL-style with a trapezoidal profile per segment.
Junction speed = min(v_i, v_{i+1}) * (1 + cos(theta)) / 2 where theta is the turn angle (a cheap
stand-in for GRBL's junction-deviation model), followed by forward/backward acceleration-limit
passes. Rapids run at ``feed.travel`` (GRBL really uses $110/$111; set travel to your max rate).
Acceleration is one scalar for all moves (``accel_mm_s2``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .machine import MachineConfig, default_machine

_WORD = re.compile(r"([A-Za-z])\s*([-+]?(?:\d+\.?\d*|\.\d+))")


class GcodeError(ValueError):
    pass


@dataclass
class Move:
    line_no: int
    cmd: str  # "G0" "G1" "G4" "M3" "M5" "M2"
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    feed: float  # mm/min (effective; travel feed for G0)
    pen_down: bool  # pen state at the end of the command
    pen_was_down: bool
    dwell_s: float = 0.0
    spindle: float | None = None
    raw: str = ""

    @property
    def xy_len(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)

    @property
    def is_draw(self) -> bool:
        return self.cmd == "G1" and self.xy_len > 0 and self.pen_down and self.pen_was_down


@dataclass
class SimResult:
    moves: list[Move]
    draw_mm: float
    travel_mm: float
    est_time_s: float
    pen_state_errors: list[str] = field(default_factory=list)
    bounds_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    machine: MachineConfig | None = None
    page_size_mm: tuple[float, float] = (210.0, 297.0)
    pen_lifts: int = 0

    @property
    def errors(self) -> list[str]:
        return self.pen_state_errors + self.bounds_errors

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        t = self.est_time_s
        h, rem = divmod(int(round(t)), 3600)
        m, s = divmod(rem, 60)
        lines = [
            f"moves: {len(self.moves)}, pen lifts: {self.pen_lifts}",
            f"draw: {self.draw_mm:.1f} mm, travel: {self.travel_mm:.1f} mm",
            f"estimated time: {h:d}h {m:02d}m {s:02d}s ({t:.1f} s)",
            f"errors: {len(self.errors)}, warnings: {len(self.warnings)}",
        ]
        lines += [f"  ERROR {e}" for e in self.errors[:10]]
        if len(self.errors) > 10:
            lines.append(f"  ... {len(self.errors) - 10} more")
        return "\n".join(lines)


def strip_comments(line: str) -> str:
    line = re.sub(r"\([^)]*\)", "", line)
    return line.split(";", 1)[0].strip()


def _pen_state_servo(m: MachineConfig, s: float) -> bool:
    p = m.pen
    return abs(s - p.servo_s_down) < abs(s - p.servo_s_up)


def parse_gcode(text: str, machine: MachineConfig | None = None) -> list[Move]:
    """Parse G-code into Moves, tracking pen state per the machine's pen variant."""
    return _run(text, machine or default_machine())[0]


def _run(text: str, machine: MachineConfig):
    zax = machine.pen.variant == "zaxis"
    pos = [0.0, 0.0, machine.pen.z_up if zax else 0.0]
    offset = [0.0, 0.0, 0.0]
    absolute = True
    motion = "G0"
    feed = 0.0
    pen_down = False
    moves: list[Move] = []
    warnings: list[str] = []
    ended = False
    for ln, raw in enumerate(text.splitlines(), 1):
        line = strip_comments(raw)
        if not line or line.startswith("$") or ended:
            continue
        words = [(m.group(1).upper(), float(m.group(2))) for m in _WORD.finditer(line)]
        g_codes = [w[1] for w in words if w[0] == "G"]
        m_codes = [int(w[1]) for w in words if w[0] == "M"]
        args = {w[0]: w[1] for w in words if w[0] in "XYZFSP"}
        for g in g_codes:
            gi = round(g * 10) / 10
            if gi == 20:
                raise GcodeError(f"line {ln}: inches (G20) not supported")
            if gi == 90:
                absolute = True
            elif gi == 91:
                absolute = False
            elif gi in (0, 1):
                motion = f"G{int(gi)}"
            elif gi not in (17, 21, 4, 92, 94, 54):
                warnings.append(f"line {ln}: unsupported G{g:g} ignored")
        if "F" in args:
            feed = args["F"]
        if 4.0 in g_codes:
            moves.append(
                Move(
                    ln,
                    "G4",
                    tuple(pos),
                    tuple(pos),
                    feed,
                    pen_down,
                    pen_down,  # type: ignore[arg-type]
                    dwell_s=args.get("P", 0.0),
                    raw=raw,
                )
            )
            continue
        if 92.0 in g_codes:
            for i, a in enumerate("XYZ"):
                if a in args:
                    offset[i] = pos[i] - args[a]
            continue
        has_axis = any(a in args for a in "XYZ")
        if has_axis:
            tgt = list(pos)
            for i, a in enumerate("XYZ"):
                if a in args:
                    tgt[i] = (args[a] + offset[i]) if absolute else pos[i] + args[a]
            was = pen_down
            if zax and tgt[2] != pos[2]:
                pen_down = tgt[2] < machine.pen.z_threshold
            if motion == "G1" and feed <= 0:
                warnings.append(f"line {ln}: G1 without feed rate")
            eff = machine.feed.travel if motion == "G0" else feed
            moves.append(Move(ln, motion, tuple(pos), tuple(tgt), eff, pen_down, was, raw=raw))  # type: ignore[arg-type]
            pos = tgt
        for mc in m_codes:
            if mc == 3:
                s = args.get("S", 0.0)
                was = pen_down
                if not zax:
                    pen_down = _pen_state_servo(machine, s)
                moves.append(
                    Move(
                        ln,
                        "M3",
                        tuple(pos),
                        tuple(pos),
                        feed,
                        pen_down,
                        was,  # type: ignore[arg-type]
                        spindle=s,
                        raw=raw,
                    )
                )
            elif mc == 5:
                was = pen_down
                if not zax:
                    pen_down = False
                moves.append(Move(ln, "M5", tuple(pos), tuple(pos), feed, pen_down, was, raw=raw))  # type: ignore[arg-type]
            elif mc in (2, 30):
                moves.append(
                    Move(ln, "M2", tuple(pos), tuple(pos), feed, pen_down, pen_down, raw=raw)
                )  # type: ignore[arg-type]
                ended = True
            else:
                warnings.append(f"line {ln}: unsupported M{mc} ignored")
    return moves, warnings


def _block_time(segs: list[tuple[float, float, tuple[float, float, float]]], a: float) -> float:
    """segs: (length mm, vmax mm/s, unit direction). Trapezoid with junction speeds."""
    n = len(segs)
    if n == 0:
        return 0.0
    v = [0.0] * (n + 1)
    for k in range(1, n):
        (_, v0, d0), (_, v1, d1) = segs[k - 1], segs[k]
        cos = max(-1.0, min(1.0, sum(x * y for x, y in zip(d0, d1, strict=True))))
        v[k] = min(v0, v1) * (1.0 + cos) / 2.0
    for k in range(n - 1, -1, -1):  # backward pass
        v[k] = min(v[k], math.sqrt(v[k + 1] ** 2 + 2 * a * segs[k][0]))
    for k in range(n):  # forward pass
        v[k + 1] = min(v[k + 1], math.sqrt(v[k] ** 2 + 2 * a * segs[k][0]))
    t = 0.0
    for k, (length, vmax, _) in enumerate(segs):
        v0, v1 = v[k], v[k + 1]
        vp = min(vmax, math.sqrt(max((2 * a * length + v0 * v0 + v1 * v1) / 2.0, 0.0)))
        vp = max(vp, v0, v1, 1e-9)
        t += (vp - v0) / a + (vp - v1) / a
        cruise = length - (vp * vp - v0 * v0) / (2 * a) - (vp * vp - v1 * v1) / (2 * a)
        t += max(cruise, 0.0) / vp
    return t


_HEADER = re.compile(r"^\s*;\s*hwclone-machine:\s*(.*)$", re.M)


def infer_machine(text: str) -> MachineConfig | None:
    """Machine with pen/bed settings read from the ``; hwclone-machine:`` header (D-58), or None."""
    m = _HEADER.search(text)
    if not m:
        return None
    kv = dict(t.split("=", 1) for t in m.group(1).split() if "=" in t)
    mach = default_machine()
    try:
        if kv.get("variant") in ("servo", "zaxis"):
            mach.pen.variant = kv["variant"]  # type: ignore[assignment]
        for k in ("z_up", "z_down_min", "servo_s_up", "servo_s_down"):
            if k in kv:
                setattr(mach.pen, k, float(kv[k]))
        if "bed" in kv:
            w, h = kv["bed"].split("x")
            mach.bed.width_mm, mach.bed.height_mm = float(w), float(h)
    except ValueError:
        return None
    return mach


def simulate(
    text: str,
    machine: MachineConfig | None = None,
    page_size_mm: tuple[float, float] = (210.0, 297.0),
) -> SimResult:
    """Simulate; without an explicit machine, infer pen rules from the G-code header (D-58)."""
    machine = machine or infer_machine(text) or default_machine()
    moves, warnings = _run(text, machine)
    W, H = machine.bed.width_mm, machine.bed.height_mm
    pen_errs: list[str] = []
    bound_errs: list[str] = []
    draw = travel = 0.0
    total_t = 0.0
    block: list[tuple[float, float, tuple[float, float, float]]] = []
    lifts = 0
    for mv in moves:
        if mv.cmd in ("G0", "G1"):
            x, y, z = mv.end
            if not (-1e-6 <= x <= W + 1e-6 and -1e-6 <= y <= H + 1e-6):
                bound_errs.append(
                    f"line {mv.line_no}: ({x:.2f}, {y:.2f}) outside bed {W:g}x{H:g} mm"
                )
            if mv.cmd == "G0" and (mv.pen_down or mv.pen_was_down) and mv.xy_len > 0:
                pen_errs.append(f"line {mv.line_no}: G0 rapid with pen down: {mv.raw.strip()}")
            L = mv.length
            if L > 0:
                v = max(mv.feed, 1e-6) / 60.0
                d = tuple((e - s) / L for s, e in zip(mv.start, mv.end, strict=True))
                block.append((L, v, d))  # type: ignore[arg-type]
            if mv.xy_len > 0:
                if mv.is_draw:
                    draw += mv.xy_len
                else:
                    travel += mv.xy_len
        else:
            total_t += _block_time(block, machine.accel_mm_s2)
            block = []
            if mv.cmd == "G4":
                total_t += mv.dwell_s
        if mv.pen_was_down and not mv.pen_down:
            lifts += 1
    total_t += _block_time(block, machine.accel_mm_s2)
    if moves and moves[-1].pen_down:
        pen_errs.append("program ends with pen down")
    return SimResult(
        moves, draw, travel, total_t, pen_errs, bound_errs, warnings, machine, page_size_mm, lifts
    )


# --------------------------------------------------------------------------- rendering
def _polylines(res: SimResult):
    """Yield (is_draw, [(x, y), ...]) runs."""
    run: list[tuple[float, float]] = []
    kind: bool | None = None
    for mv in res.moves:
        if mv.cmd not in ("G0", "G1") or mv.xy_len == 0:
            continue
        d = mv.is_draw
        if kind is None or d != kind or (run and run[-1] != mv.start[:2]):
            if run and kind is not None:
                yield kind, run
            run = [mv.start[:2]]
            kind = d
        run.append(mv.end[:2])
    if run and kind is not None:
        yield kind, run


def sim_to_svg(res: SimResult, path: str | Path | None = None, scale: float = 3.0) -> str:
    m = res.machine or default_machine()
    W, H = m.bed.width_mm, m.bed.height_mm

    def pt(p):
        return f"{p[0]:.2f},{H - p[1]:.2f}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 -2 {W + 4:g} {H + 4:g}" '
        f'width="{(W + 4) * scale:g}" height="{(H + 4) * scale:g}">',
        '<rect x="-2" y="-2" width="100%" height="100%" fill="white"/>',
        f'<rect x="0" y="0" width="{W:g}" height="{H:g}" fill="none" '
        'stroke="#888" stroke-width="0.4"/>',
    ]
    pw, ph = res.page_size_mm
    corners = [m.page_to_machine(x, y) for x, y in ((0, 0), (pw, 0), (pw, ph), (0, ph))]
    parts.append(
        f'<polygon points="{" ".join(pt(c) for c in corners)}" fill="none" stroke="#2a6" '
        'stroke-width="0.3" stroke-dasharray="4 2"/>'
    )
    draw_d, trav_d = [], []
    for is_draw, run in _polylines(res):
        d = "M" + " L".join(pt(p) for p in run)
        (draw_d if is_draw else trav_d).append(d)
    if trav_d:
        parts.append(
            f'<path d="{" ".join(trav_d)}" fill="none" stroke="#e99" '
            'stroke-width="0.2" stroke-dasharray="1.5 1.5" class="travel"/>'
        )
    if draw_d:
        parts.append(
            f'<path d="{" ".join(draw_d)}" fill="none" stroke="black" '
            'stroke-width="0.35" stroke-linecap="round" stroke-linejoin="round" class="draw"/>'
        )
    parts.append("</svg>")
    svg = "\n".join(parts)
    if path is not None:
        Path(path).write_text(svg)
    return svg


def sim_to_png(res: SimResult, path: str | Path, px_per_mm: float = 4.0) -> None:
    from PIL import Image, ImageDraw

    m = res.machine or default_machine()
    W, H = m.bed.width_mm, m.bed.height_mm
    img = Image.new("RGB", (int(W * px_per_mm) + 1, int(H * px_per_mm) + 1), "white")
    dr = ImageDraw.Draw(img)

    def px(p):
        return (p[0] * px_per_mm, (H - p[1]) * px_per_mm)

    dr.rectangle([0, 0, W * px_per_mm, H * px_per_mm], outline=(136, 136, 136))
    pw, ph = res.page_size_mm
    corners = [px(m.page_to_machine(x, y)) for x, y in ((0, 0), (pw, 0), (pw, ph), (0, ph))]
    dr.polygon(corners, outline=(34, 170, 102))
    for is_draw, run in _polylines(res):
        pts = [px(p) for p in run]
        if is_draw:
            dr.line(pts, fill=(0, 0, 0), width=max(1, round(0.35 * px_per_mm)), joint="curve")
        else:
            for a, b in zip(pts, pts[1:], strict=False):  # dashed
                L = math.dist(a, b)
                n = max(1, int(L / 6))
                for i in range(0, n, 2):
                    p0 = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
                    p1 = (a[0] + (b[0] - a[0]) * (i + 1) / n, a[1] + (b[1] - a[1]) * (i + 1) / n)
                    dr.line([p0, p1], fill=(238, 153, 153), width=1)
    img.save(path)
