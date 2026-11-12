"""Generate ``shared/recording.schema.json`` from the pydantic models.

Run: ``uv run python -m hwclone.schema.generate``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import shared_dir
from .models import SCHEMA_VERSION, Export

SCHEMA_ID = "https://hwclone.local/recording.schema.json"


def build_schema() -> dict[str, Any]:
    schema = Export.model_json_schema()
    schema["$id"] = SCHEMA_ID
    schema["title"] = "HwcloneExport"
    schema["x-schema-version"] = SCHEMA_VERSION
    return schema


def schema_text() -> str:
    return json.dumps(build_schema(), indent=2, ensure_ascii=False) + "\n"


def main(out: str | Path | None = None) -> Path:
    path = Path(out) if out else shared_dir() / "recording.schema.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema_text(), encoding="utf-8")
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
