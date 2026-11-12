"""Loading recording exports from disk."""

from __future__ import annotations

import glob
from collections.abc import Iterable
from pathlib import Path

from hwclone.schema import Export, load_export


def expand_paths(paths: Iterable[str | Path]) -> list[Path]:
    """Expand globs and directories (``*.json``, recursive) into a sorted unique file list."""
    out: list[Path] = []
    for item in paths:
        s = str(item)
        p = Path(s)
        if p.is_dir():
            out.extend(sorted(p.rglob("*.json")))
        elif p.exists():
            out.append(p)
        else:
            matches = sorted(glob.glob(s, recursive=True))
            if not matches:
                raise FileNotFoundError(f"no export files match {s!r}")
            out.extend(Path(m) for m in matches)
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in out:
        r = p.resolve()
        if r not in seen:
            seen.add(r)
            uniq.append(p)
    return uniq


def load_exports(paths: Iterable[str | Path]) -> list[Export]:
    """Load and validate every export matched by ``paths`` (files, dirs or globs)."""
    return [load_export(p) for p in expand_paths(paths)]
