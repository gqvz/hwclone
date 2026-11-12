"""Load / dump recording exports with readable validation errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import SCHEMA_VERSION, Export


class SchemaError(ValueError):
    """Raised when an export file/dict does not satisfy the recording schema."""


def _fmt_loc(loc: tuple[Any, ...]) -> str:
    out = "$"
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else f".{part}"
    return out


def _major(version: str) -> int:
    try:
        return int(str(version).split(".")[0])
    except ValueError as e:
        raise SchemaError(f"$.schema_version: cannot parse version {version!r}") from e


def load_export(path_or_dict: str | Path | dict[str, Any]) -> Export:
    """Validate and return an :class:`Export`.

    Accepts any export whose schema major version equals ours (older or newer minor).
    Raises :class:`SchemaError` with the JSON path of every offending field (first 10).
    """
    src = "<dict>"
    if isinstance(path_or_dict, dict):
        data = path_or_dict
    else:
        p = Path(path_or_dict)
        src = str(p)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except OSError as e:
            raise SchemaError(f"{src}: cannot read file: {e}") from e
        except json.JSONDecodeError as e:
            raise SchemaError(f"{src}: invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise SchemaError(f"{src}: top-level JSON value must be an object")
    version = data.get("schema_version", SCHEMA_VERSION)
    if _major(str(version)) != _major(SCHEMA_VERSION):
        raise SchemaError(
            f"{src}: $.schema_version: unsupported major version {version!r} "
            f"(this build reads {SCHEMA_VERSION.split('.')[0]}.x)"
        )
    try:
        return Export.model_validate(data)
    except ValidationError as e:
        errs = e.errors()
        lines = [f"  {_fmt_loc(err['loc'])}: {err['msg']}" for err in errs[:10]]
        if len(errs) > 10:
            lines.append(f"  ... and {len(errs) - 10} more")
        raise SchemaError(f"{src}: {len(errs)} schema error(s)\n" + "\n".join(lines)) from e


def dump_export(export: Export, path: str | Path) -> None:
    """Write an export as JSON (UTF-8, indent 1)."""
    Path(path).write_text(export.model_dump_json(indent=1) + "\n", encoding="utf-8")
