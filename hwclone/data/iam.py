"""IAM-OnDB loader (lineStrokes XML + ascii transcripts)."""

from __future__ import annotations

import re
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from hwclone.data.normalize import normalize_line
from hwclone.data.offsets import strokes_to_offsets
from hwclone.types import LineSample

IAM_DOWNLOAD_INSTRUCTIONS = """\
IAM On-Line Handwriting Database (IAM-OnDB) - manual download
=============================================================
The database is free for non-commercial research but requires a (free) registration, so it cannot
be downloaded automatically.

1. Register / log in at
   https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database
2. Download these two archives from the "Download" section:
     lineStrokes-all.tar.gz   (pen trajectories, one XML file per text line)
     ascii-all.tar.gz         (transcriptions, one text file per form)
3. Extract both into one directory, e.g. ~/data/iam-ondb:
     tar xzf lineStrokes-all.tar.gz -C ~/data/iam-ondb
     tar xzf ascii-all.tar.gz       -C ~/data/iam-ondb
   Expected layout:
     <root>/lineStrokes/a01/a01-000/a01-000u-01.xml
     <root>/lineStrokes/a01/a01-000/a01-000u-02.xml ...
     <root>/ascii/a01/a01-000/a01-000u.txt           (transcript lines follow the "CSR:" marker)
4. Point hwclone at <root>:
     hwclone train pretrain --iam-root ~/data/iam-ondb --out runs/pre
"""

_LINE_ID = re.compile(r"^(?P<form>(?P<writer>[a-z]\d\d)-(?P<doc>\d+)[a-z]?)-(?P<n>\d+)$")


def _read_transcripts(path: Path) -> list[str]:
    """Lines after the ``CSR:`` marker of an ascii transcript file."""
    txt = path.read_text(encoding="latin-1", errors="replace").splitlines()
    for i, ln in enumerate(txt):
        if ln.strip() == "CSR:":
            return [x.strip() for x in txt[i + 1 :] if x.strip()]
    raise ValueError("no CSR: section")


def _read_strokes(path: Path) -> list[np.ndarray]:
    root = ET.parse(path).getroot()
    strokes = []
    for st in root.iter("Stroke"):
        pts = [
            (float(p.get("x")), float(p.get("y")), float(p.get("time", "nan")), np.nan)
            for p in st.iter("Point")
        ]
        if pts:
            strokes.append(np.array(pts, dtype=np.float64))
    return strokes


def load_iam_ondb(root: str | Path) -> Iterator[LineSample]:
    """Yield normalised :class:`LineSample` (``source="iam"``) for every readable line.

    ``root`` contains ``lineStrokes/`` and ``ascii/``. IAM coordinates are y-down; times are
    seconds; there is no pressure (NaN). Unreadable XML/transcripts are skipped with a warning.
    """
    root = Path(root)
    ls_dir, ascii_dir = root / "lineStrokes", root / "ascii"
    if not ls_dir.is_dir() or not ascii_dir.is_dir():
        raise FileNotFoundError(
            f"{root} does not look like IAM-OnDB (need lineStrokes/ and ascii/).\n"
            + IAM_DOWNLOAD_INSTRUCTIONS
        )
    transcripts: dict[str, list[str] | None] = {}

    def get_tr(form: str) -> list[str] | None:
        if form not in transcripts:
            cands = list(ascii_dir.rglob(f"{form}.txt"))
            if not cands:
                warnings.warn(f"IAM-OnDB: no transcript file for form {form}", stacklevel=2)
                transcripts[form] = None
            else:
                try:
                    transcripts[form] = _read_transcripts(cands[0])
                except Exception as e:
                    warnings.warn(f"IAM-OnDB: unreadable transcript {cands[0]}: {e}", stacklevel=2)
                    transcripts[form] = None
        return transcripts[form]

    for xml in sorted(ls_dir.rglob("*.xml")):
        m = _LINE_ID.match(xml.stem)
        if not m:
            warnings.warn(f"IAM-OnDB: unexpected file name {xml.name}", stacklevel=2)
            continue
        trs = get_tr(m["form"])
        if trs is None:
            continue
        n = int(m["n"])
        if not 1 <= n <= len(trs):
            warnings.warn(f"IAM-OnDB: no transcript line {n} for {xml.stem}", stacklevel=2)
            continue
        try:
            strokes = _read_strokes(xml)
        except Exception as e:
            warnings.warn(f"IAM-OnDB: unreadable {xml}: {e}", stacklevel=2)
            continue
        if sum(len(s) for s in strokes) < 8:
            warnings.warn(f"IAM-OnDB: too few points in {xml.name}", stacklevel=2)
            continue
        canon, _info = normalize_line(strokes)  # y-down input, like capture space
        yield LineSample(
            text=trs[n - 1],
            offsets=strokes_to_offsets(canon),
            mode="normal",
            writer_id="iam",
            source="iam",
            sample_id=xml.stem,
            scale_mm=None,
        )
