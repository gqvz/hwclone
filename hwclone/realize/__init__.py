"""PageModel -> InkDocument (handwriting realization)."""

from hwclone.realize.realism import RealismParams, apply_fatigue, apply_layout_realism
from hwclone.realize.realize import RealizeConfig, Resources, realize

__all__ = [
    "RealismParams",
    "RealizeConfig",
    "Resources",
    "apply_fatigue",
    "apply_layout_realism",
    "realize",
]
