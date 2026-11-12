"""Machine configuration for the plotter (bed, page placement, pen lift, feeds).

Machine space: GRBL work coordinates in mm, origin at the homed corner, x right, y away from the
operator ("y up" when looking at a plan view). Page space (PLAN §1) is y-down with its origin at the
page's top-left; ``page_origin_mm`` is where that point sits in machine space.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal


class MachineConfigError(ValueError):
    """Raised when a machine configuration is invalid."""


@dataclass
class BedConfig:
    width_mm: float = 230.0  # travel along X
    height_mm: float = 320.0  # travel along Y


@dataclass
class PageConfig:
    """Placement of the page in machine space."""

    origin_mm: tuple[float, float] = (10.0, 308.5)  # machine coords of page top-left
    flip_x: bool = False  # True: page +x maps to machine -x
    flip_y: bool = True  # True: page +y (down) maps to machine -y (default, y-up machine)


@dataclass
class PenConfig:
    variant: Literal["servo", "zaxis"] = "servo"
    # G-code templates. Fields: {s} servo value, {z} Z height (mm), {f} Z feed (mm/min),
    # {dwell_s} settle time in seconds. Several lines may be joined with "\n".
    up_gcode: str = "M3 S{s}"
    down_gcode: str = "M3 S{s}"
    settle_ms: float = 150.0  # G4 dwell emitted after every pen up / pen down
    # servo variant
    servo_s_up: float = 100.0
    servo_s_down: float = 400.0
    # Z variant: Z is up-positive; deeper = more negative
    z_up: float = 3.0
    z_down_min: float = 0.0  # lightest touch (pressure 0)
    z_down_max: float = -1.5  # deepest (pressure 1)
    z_follow_pressure: bool = False  # per-point Z moves instead of one Z per stroke
    z_feed: float = 600.0  # mm/min for Z plunges

    @property
    def z_threshold(self) -> float:
        """Z below this counts as 'pen down' (used by the simulator)."""
        return 0.5 * (self.z_up + self.z_down_min)


@dataclass
class FeedConfig:
    draw_min: float = 600.0  # mm/min
    draw_max: float = 4500.0
    draw_default: float = 2100.0  # used when a stroke carries no speed
    travel: float = 9000.0
    use_g0: bool = True  # False: travel as "G1 F<travel>"


@dataclass
class MachineConfig:
    name: str = "hwclone-corexy-servo"
    bed: BedConfig = field(default_factory=BedConfig)
    page: PageConfig = field(default_factory=PageConfig)
    pen: PenConfig = field(default_factory=PenConfig)
    feed: FeedConfig = field(default_factory=FeedConfig)
    accel_mm_s2: float = 800.0

    @property
    def width_mm(self) -> float:
        return self.bed.width_mm

    @property
    def height_mm(self) -> float:
        return self.bed.height_mm

    def page_to_machine(self, x: float, y: float) -> tuple[float, float]:
        ox, oy = self.page.origin_mm
        mx = ox - x if self.page.flip_x else ox + x
        my = oy - y if self.page.flip_y else oy + y
        return mx, my

    def validate(self) -> MachineConfig:
        def bad(msg: str) -> None:
            raise MachineConfigError(msg)

        b, p, f = self.bed, self.pen, self.feed
        if b.width_mm <= 0 or b.height_mm <= 0:
            bad("bed width/height must be positive")
        ox, oy = self.page.origin_mm
        if not (0 <= ox <= b.width_mm and 0 <= oy <= b.height_mm):
            bad(f"page origin {self.page.origin_mm} lies outside the bed")
        if min(f.draw_min, f.draw_max, f.draw_default, f.travel) <= 0:
            bad("feeds must be positive")
        if f.draw_min > f.draw_max:
            bad("feed.draw_min must be <= feed.draw_max")
        if not f.draw_min <= f.draw_default <= f.draw_max:
            bad("feed.draw_default must lie within [draw_min, draw_max]")
        if self.accel_mm_s2 <= 0:
            bad("accel_mm_s2 must be positive")
        if p.variant not in ("servo", "zaxis"):
            bad(f"pen.variant must be 'servo' or 'zaxis', got {p.variant!r}")
        if p.settle_ms < 0:
            bad("pen.settle_ms must be >= 0")
        if not p.up_gcode.strip() or not p.down_gcode.strip():
            bad("pen.up_gcode / pen.down_gcode must not be empty")
        if p.variant == "servo":
            if p.servo_s_up == p.servo_s_down:
                bad("servo_s_up and servo_s_down must differ")
            if min(p.servo_s_up, p.servo_s_down) < 0:
                bad("servo S values must be >= 0")
        else:
            if not p.z_up > p.z_down_min >= p.z_down_max:
                bad("need z_up > z_down_min >= z_down_max")
            if p.z_feed <= 0:
                bad("pen.z_feed must be positive")
        return self


def _build(cls: type, data: dict[str, Any], where: str) -> Any:
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise MachineConfigError(f"unknown key(s) in [{where}]: {sorted(unknown)}")
    return cls(**data)


def machine_from_dict(d: dict[str, Any]) -> MachineConfig:
    d = dict(d)
    top = {k: v for k, v in d.items() if k not in ("bed", "page", "pen", "feed")}
    unknown = set(top) - {"name", "accel_mm_s2"}
    if unknown:
        raise MachineConfigError(f"unknown top-level key(s): {sorted(unknown)}")
    page = dict(d.get("page", {}))
    if "origin_mm" in page:
        o = page["origin_mm"]
        if len(o) != 2:
            raise MachineConfigError("page.origin_mm needs two numbers")
        page["origin_mm"] = (float(o[0]), float(o[1]))
    try:
        cfg = MachineConfig(
            bed=_build(BedConfig, d.get("bed", {}), "bed"),
            page=_build(PageConfig, page, "page"),
            pen=_build(PenConfig, d.get("pen", {}), "pen"),
            feed=_build(FeedConfig, d.get("feed", {}), "feed"),
            **top,
        )
    except TypeError as e:  # wrong types for dataclass kwargs
        raise MachineConfigError(str(e)) from e
    # Zaxis variant defaults for the templates when the user did not override them.
    if cfg.pen.variant == "zaxis":
        pen_d = d.get("pen", {})
        if "up_gcode" not in pen_d:
            cfg.pen.up_gcode = "G0 Z{z}"
        if "down_gcode" not in pen_d:
            cfg.pen.down_gcode = "G1 Z{z} F{f}"
    return cfg.validate()


def load_machine(path: str | Path) -> MachineConfig:
    """Load and validate a machine TOML file."""
    with open(path, "rb") as fh:
        try:
            data = tomllib.load(fh)
        except tomllib.TOMLDecodeError as e:
            raise MachineConfigError(f"{path}: {e}") from e
    return machine_from_dict(data)


def default_machine() -> MachineConfig:
    return MachineConfig().validate()
