"""Recording schema: pydantic models, validation helpers and shared-resource location."""

from __future__ import annotations

import os
from pathlib import Path

from .models import (
    SCHEMA_VERSION,
    CanvasInfo,
    DeviceInfo,
    DiagramComponent,
    DiagramSpec,
    Export,
    PalmRejection,
    Prompt,
    Sample,
    Session,
    Stroke,
    Tag,
)
from .validate import SchemaError, dump_export, load_export


def shared_dir() -> Path:
    """Directory holding the shared JSON resources (DECISIONS D-11).

    Env ``HWCLONE_SHARED`` overrides; default is ``<repo root>/shared``.
    """
    env = os.environ.get("HWCLONE_SHARED")
    if env:
        return Path(env)
    import hwclone

    return Path(hwclone.__file__).resolve().parents[1] / "shared"


__all__ = [
    "SCHEMA_VERSION",
    "CanvasInfo",
    "DeviceInfo",
    "DiagramComponent",
    "DiagramSpec",
    "Export",
    "PalmRejection",
    "Prompt",
    "Sample",
    "SchemaError",
    "Session",
    "Stroke",
    "Tag",
    "dump_export",
    "load_export",
    "shared_dir",
]
