"""hwclone.plotter: InkDocument -> G-code, simulator, GRBL sender."""

from .gcode import BoundsError, PlotOptions, generate_all, generate_gcode
from .machine import MachineConfig, MachineConfigError, load_machine
from .sender import GrblAlarm, GrblError, GrblSender
from .sim import SimResult, parse_gcode, sim_to_png, sim_to_svg, simulate

__all__ = [
    "BoundsError",
    "GrblAlarm",
    "GrblError",
    "GrblSender",
    "MachineConfig",
    "MachineConfigError",
    "PlotOptions",
    "SimResult",
    "generate_all",
    "generate_gcode",
    "load_machine",
    "parse_gcode",
    "sim_to_png",
    "sim_to_svg",
    "simulate",
]
