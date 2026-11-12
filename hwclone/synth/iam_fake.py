"""Write a fake IAM-OnDB-style directory tree (lineStrokes XML + ascii transcripts)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import texts
from .writer import SyntheticWriter

LINES_PER_FORM = 4


def _lines(n: int, rng: np.random.Generator) -> list[str]:
    out = []
    while len(out) < n:
        s = texts.SENTENCES[int(rng.integers(len(texts.SENTENCES)))]
        words = s.split()
        k = int(rng.integers(4, 9))
        out.append(" ".join(words[:k]))
    return out


def write_fake_iam(root: str | Path, n_lines: int = 10, seed: int = 0) -> Path:
    """Create ``root/lineStrokes/a01/a01-000/a01-000u-01.xml`` ... and ``root/ascii/...``.

    Coordinates are integer whiteboard units, y down, x-height ~ 40 units; times are seconds.
    Returns ``root``.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    w = SyntheticWriter(
        seed=seed,
        slant_rad=float(rng.uniform(0.0, 0.15)),
        size_mm=4.0,
        px_per_mm=10.0,  # 1 unit = 0.1 mm -> x-height 40 units
        speed_mm_s=float(rng.uniform(40, 70)),
        hz=100.0,
    )
    lines = _lines(n_lines, rng)
    n_forms = (n_lines + LINES_PER_FORM - 1) // LINES_PER_FORM
    for f in range(n_forms):
        form = f"a01-{f:03d}"
        chunk = lines[f * LINES_PER_FORM : (f + 1) * LINES_PER_FORM]
        stroke_dir = root / "lineStrokes" / "a01" / form
        ascii_dir = root / "ascii" / "a01" / form
        stroke_dir.mkdir(parents=True, exist_ok=True)
        ascii_dir.mkdir(parents=True, exist_ok=True)
        text_body = "\n".join(chunk)
        (ascii_dir / f"{form}u.txt").write_text(
            f"OCR:\n{text_body}\n\nCSR:\n{text_body}\n", encoding="latin-1", errors="replace"
        )
        for li, line in enumerate(chunk, start=1):
            w.begin_sample(start_delay_ms=float(rng.uniform(100, 600)))
            w.write_text(line, 200.0, 300.0 + float(rng.uniform(-10, 10)), width=2000)
            t0 = 700.0 + 40.0 * li + float(rng.uniform(0, 5))  # seconds, whiteboard clock
            all_t = [s.t_ms for s in w.strokes]
            parts = [
                "<?xml version='1.0' encoding='ISO-8859-1' standalone='yes'?>",
                "<WhiteboardCaptureSession>",
                "<WhiteboardDescription>",
                '<SensorLocation corner="top_left"/>',
                '<DiagonallyOppositeCoords x="6000" y="2000"/>',
                '<VerticallyOppositeCoords x="200" y="2000"/>',
                '<HorizontallyOppositeCoords x="6000" y="200"/>',
                "</WhiteboardDescription>",
                "<StrokeSet>",
            ]
            for s, t in zip(w.strokes, all_t, strict=True):
                st, en = t0 + t[0] / 1000.0, t0 + t[-1] / 1000.0
                parts.append(f'<Stroke colour="black" start_time="{st:.2f}" end_time="{en:.2f}">')
                for (x, y), tt in zip(s.xy, t, strict=True):
                    px, py, pt = int(round(x)), int(round(y)), t0 + tt / 1000.0
                    parts.append(f'<Point x="{px}" y="{py}" time="{pt:.2f}"/>')
                parts.append("</Stroke>")
            parts += ["</StrokeSet>", "</WhiteboardCaptureSession>"]
            (stroke_dir / f"{form}u-{li:02d}.xml").write_text("\n".join(parts) + "\n", "latin-1")
    return root
