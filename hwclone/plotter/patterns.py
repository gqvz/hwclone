"""Calibration G-code patterns: ``python -m hwclone.plotter.patterns hardware/patterns``.

Patterns are placed in *page* coordinates (A4, origin top-left) through the machine config, so
they land on the paper exactly like a real plot. They use the pen macros of each machine variant.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

from .gcode import PenMacros, num
from .machine import MachineConfig, load_machine
from .sim import simulate

Poly = list[tuple[float, float]]


class _Pen:
    def __init__(self, m: MachineConfig, title: str, feed: float = 1500.0):
        self.m = m
        self.mac = PenMacros(m)
        self.feed = feed
        self.out = [f"; {title}", f"; machine {m.name}", "G21", "G90", "G17", *self.mac.up()]
        self.pos: tuple[float, float] | None = None

    def pt(self, x: float, y: float) -> tuple[float, float]:
        return self.m.page_to_machine(x, y)

    def stroke(self, pts: Poly, s: float | None = None, z: float | None = None) -> None:
        mp = [self.pt(*p) for p in pts]
        if mp[0] != self.pos:
            self.out.append(f"G0 X{num(mp[0][0])} Y{num(mp[0][1])}")
        self.out += self.mac.down(z=z, s=s)
        for i, (x, y) in enumerate(mp[1:]):
            self.out.append(f"G1 X{num(x)} Y{num(y)}" + (f" F{num(self.feed)}" if i == 0 else ""))
        self.out += self.mac.up()
        self.pos = mp[-1]

    def finish(self) -> str:
        return "\n".join([*self.out, "G0 X0 Y0", "M2"]) + "\n"


def square_150(m: MachineConfig) -> str:
    """150 mm square plus both diagonals (compare diagonals for squareness)."""
    p = _Pen(m, "150 mm square + diagonals: measure sides (150) and diagonals (212.13)")
    x0, y0, s = 30.0, 60.0, 150.0
    p.stroke([(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s), (x0, y0)])
    p.stroke([(x0, y0), (x0 + s, y0 + s)])
    p.stroke([(x0 + s, y0), (x0, y0 + s)])
    return p.finish()


def lines_100mm(m: MachineConfig) -> str:
    """One 100 mm X line and one 100 mm Y line for steps/mm calibration."""
    p = _Pen(m, "100 mm lines: measure and correct steps/mm")
    p.stroke([(40, 40), (140, 40)])
    p.stroke([(40, 60), (40, 160)])
    return p.finish()


def ruler(m: MachineConfig) -> str:
    """200 mm ruler along X (ticks 1/5/10 mm) and 250 mm along Y."""
    p = _Pen(m, "ruler: 1 mm ticks short, 5 mm medium, 10 mm long")
    p.stroke([(5, 20), (205, 20)])
    for i in range(0, 201):
        L = 6.0 if i % 10 == 0 else 4.0 if i % 5 == 0 else 2.0
        p.stroke([(5 + i, 20), (5 + i, 20 + L)])
    p.stroke([(5, 40), (5, 290)])
    for i in range(0, 251):
        L = 6.0 if i % 10 == 0 else 4.0 if i % 5 == 0 else 2.0
        p.stroke([(5, 40 + i), (5 + L, 40 + i)])
    return p.finish()


def backlash_comb(m: MachineConfig) -> str:
    """Paired ticks aimed at the same coordinate from opposite directions.

    X rows: tick A is reached moving +x, tick B moving -x, both at x=60 (stacked 5 mm apart in y).
    Y columns: same with +y / -y at y=60. Any lateral shift between A and B is the backlash.
    """
    p = _Pen(m, "backlash comb: shift between paired ticks = backlash (X rows, then Y columns)")
    for i in range(10):
        y = 40.0 + i * 12
        p.stroke([(48, y), (60, y), (60, y + 4)])  # arrive moving +x
        p.stroke([(72, y + 5), (60, y + 5), (60, y + 9)])  # arrive moving -x
    for i in range(10):
        x = 100.0 + i * 12 * 0.75
        p.stroke([(x, 48), (x, 60), (x + 4, 60)])  # arrive moving +y (page y down)
        p.stroke([(x + 5, 72), (x + 5, 60), (x + 9, 60)])  # arrive moving -y
    return p.finish()


def servo_sweep(m: MachineConfig) -> str:
    """Servo S sweep: 11 lines, S from s_up..s_down. Pick the lightest value that marks reliably."""
    p = _Pen(m, "servo sweep: row 0 = servo_s_up ... row 10 = servo_s_down")
    a, b = m.pen.servo_s_up, m.pen.servo_s_down
    for i in range(11):
        s = a + (b - a) * i / 10
        p.out.append(f"; row {i}: S{num(s)}")
        p.stroke([(40, 50 + i * 10), (140, 50 + i * 10)], s=s)
    return p.finish()


def zaxis_depth_sweep(m: MachineConfig) -> str:
    """Z depth sweep: 11 lines from z_down_min (pressure 0) to z_down_max (pressure 1)."""
    p = _Pen(m, "z depth sweep: row 0 = z_down_min ... row 10 = z_down_max")
    a, b = m.pen.z_down_min, m.pen.z_down_max
    for i in range(11):
        z = a + (b - a) * i / 10
        p.out.append(f"; row {i}: Z{num(z)}")
        p.stroke([(40, 50 + i * 10), (140, 50 + i * 10)], z=z)
    return p.finish()


COMMON: dict[str, Callable[[MachineConfig], str]] = {
    "square_150": square_150,
    "lines_100mm": lines_100mm,
    "ruler": ruler,
    "backlash_comb": backlash_comb,
}


def write_patterns(outdir: str | Path, hardware_dir: str | Path | None = None) -> list[Path]:
    hw = Path(hardware_dir) if hardware_dir else Path(__file__).resolve().parents[2] / "hardware"
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    servo = load_machine(hw / "machine.example.toml")
    zax = load_machine(hw / "machine.zaxis.toml")
    jobs: list[tuple[str, MachineConfig, Callable[[MachineConfig], str]]] = []
    for name, fn in COMMON.items():
        jobs.append((name, servo, fn))
        jobs.append((f"zaxis_{name}", zax, fn))
    jobs.append(("servo_sweep", servo, servo_sweep))
    jobs.append(("zaxis_depth_sweep", zax, zaxis_depth_sweep))
    for name, mach, fn in jobs:
        text = fn(mach)
        res = simulate(text, mach)
        if not res.ok:
            raise RuntimeError(f"pattern {name} invalid: {res.errors[:3]}")
        path = out / f"{name}.gcode"
        path.write_text(text)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    outdir = argv[0] if argv else "hardware/patterns"
    for p in write_patterns(outdir):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
