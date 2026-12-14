"""Import Saber pen paths, transcribe lines, and assign words to original ink strokes.

The recognizer callback supplies text; :func:`hwclone.align.words.assign_tokens` supplies
the stroke grouping.  Keeping those separate means a stronger recognizer improves text
without having to reason about stroke IDs.  Tokens are words or single symbol characters;
symbols become ``unit_type="symbol"`` tags so operators and brackets are not folded into
neighbouring words.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from hwclone.align.words import (
    Token,
    assign_page_tokens,
    assign_tokens,
    tokenize_line,
)
from hwclone.data.lines import split_lines
from hwclone.schema import CanvasInfo, DeviceInfo, Export, Prompt, Sample, Session, Stroke, Tag

TROCR_MODEL = "microsoft/trocr-small-handwritten"
TROCR_REVISION = "b4648cfa171985a6745f37ddd637e98c0da958ac"
MAX_NOTE_BYTES = 64 * 1024 * 1024
# Beam scores are per-token averages, so long but clean lines fall well below 0.7.
# On the frozen 49-line benchmark every line scores >= 0.42 (small) / >= 0.59
# (large); a 0.7 cut dropped 12 and 8 readable lines respectively.  Keep a real
# floor for noise, but low enough not to filter by line length.
MIN_LINE_SCORE = 0.40
NON_TEXT_TOOLS = {"eraser", "highlighter", "shapepen"}


class HandwritingOCR:
    """Recognize one line at a time with the public TrOCR checkpoint."""

    def __init__(self, model: str = TROCR_MODEL, *, device: str = "cpu") -> None:
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as exc:
            raise RuntimeError("Install OCR dependencies with uv sync --extra saber") from exc

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch environment")
        revision = TROCR_REVISION if model == TROCR_MODEL else "main"
        self.processor = TrOCRProcessor.from_pretrained(model, use_fast=False, revision=revision)
        self.model = (
            VisionEncoderDecoderModel.from_pretrained(
                model, use_safetensors=False if model == TROCR_MODEL else None, revision=revision
            )
            .to(self.device)
            .eval()
        )

    def __call__(self, image: Image.Image) -> str:
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.inference_mode():
            result = self.model.generate(
                pixels,
                max_new_tokens=96,
                num_beams=3,
                return_dict_in_generate=True,
                output_scores=True,
            )
        if result.sequences_scores.exp().item() < MIN_LINE_SCORE:
            return ""
        text = self.processor.batch_decode(result.sequences, skip_special_tokens=True)[0]
        return " ".join(text.split())


def _read_note(path: Path) -> bytes:
    try:
        size = path.stat().st_size
        if size > MAX_NOTE_BYTES:
            raise ValueError("The Saber note exceeds the 64 MiB import limit")
        if path.suffix.lower() == ".sba":
            with ZipFile(path) as archive:
                try:
                    note = archive.getinfo("main.sbn2")
                except KeyError as exc:
                    raise ValueError("Saber archive is missing main.sbn2") from exc
                if note.file_size > MAX_NOTE_BYTES:
                    raise ValueError("The Saber note exceeds the 64 MiB import limit")
                return archive.read(note)
        return path.read_bytes()
    except (OSError, BadZipFile) as exc:
        raise ValueError(f"Cannot read Saber file {path}: {exc}") from exc


def _decode_note(raw: bytes, path: Path) -> dict:
    if path.suffix.lower() == ".sbn":
        try:
            note = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid legacy Saber JSON in {path}") from exc
    else:
        try:
            from bson import BSON
        except ImportError as exc:
            raise RuntimeError("Install Saber dependencies with uv sync --extra saber") from exc
        try:
            note = BSON(raw).decode()
        except Exception as exc:
            raise ValueError(f"Invalid Saber BSON in {path}: {exc}") from exc
    if not isinstance(note, dict):
        raise ValueError("Saber note root must be an object")
    return note


def _read_stroke(stroke_id: int, raw: dict) -> Stroke | None:
    points = raw.get("p") or []
    if not points:
        return None
    pressure_enabled = bool(raw.get("pe"))
    complete_pressure = pressure_enabled
    result = []
    for point in points:
        if isinstance(point, (list, tuple)) and len(point) in (2, 3, 4):
            values = [float(value) for value in point]
            x, y = values[:2]
            pressure = values[2] if pressure_enabled and len(values) >= 3 else None
        elif isinstance(point, bytes) and len(point) in (8, 12):
            x, y = struct.unpack_from("<ff", point)
            pressure = (
                struct.unpack_from("<f", point, 8)[0]
                if pressure_enabled and len(point) == 12
                else None
            )
        else:
            raise ValueError(f"Saber stroke {stroke_id + 1} has an unsupported point format")
        if not all(math.isfinite(value) for value in (x, y)) or (
            pressure is not None and not math.isfinite(pressure)
        ):
            raise ValueError(f"Saber stroke {stroke_id + 1} contains a non-finite coordinate")
        # Some archives mix coordinate-only and pressure-bearing points in one stroke.
        complete_pressure &= pressure is not None
        p = min(1.0, max(0.0, pressure)) if pressure is not None else 0.5
        result.append((x, y, 0.0, p))
    return Stroke(
        id=stroke_id,
        pointer_type="pen",
        points=result,
        pressure_reported=complete_pressure,
        contact_w_px=None,
        contact_h_px=None,
        telemetry=None,
    )


def _line_image(line: list[np.ndarray]) -> Image.Image:
    xy = np.concatenate(line, axis=0)
    origin = xy.min(axis=0)
    width, height = np.maximum(np.ptp(xy, axis=0), 1)
    scale = min(1400 / width, 180 / height)
    image = Image.new(
        "RGB", (math.ceil(width * scale) + 32, math.ceil(height * scale) + 32), "white"
    )
    draw = ImageDraw.Draw(image)
    pen = max(2, min(9, round(height * scale / 25)))
    for stroke in line:
        points = [tuple(point) for point in (stroke - origin) * scale + 16]
        if len(points) == 1:
            x, y = points[0]
            r = pen / 2
            draw.ellipse((x - r, y - r, x + r, y + r), fill="black")
        else:
            draw.line(points, fill="black", width=pen, joint="curve")
    return image


def _tag_words(
    strokes: list[Stroke],
    recognize: Callable[[Image.Image], str],
    *,
    text: str | list[str] | None = None,
) -> tuple[list[Tag], int]:
    arrays = [np.array(stroke.points)[:, :2] for stroke in strokes]
    id_by_array = {id(arr): stroke.id for arr, stroke in zip(arrays, strokes, strict=True)}
    lines = split_lines(arrays)
    known = text is not None
    assignments: list[list[tuple[Token, list[int]]]] = []
    unaligned = 0
    if text is not None:
        line_tokens = [tokenize_line(t) for t in ([text] if isinstance(text, str) else text)]
        # A page practising one stacked symbol (e.g. "=") can be split
        # into a line per bar. Reunite only a compact, overlapping stack.
        prompt = line_tokens[0] if len(line_tokens) == 1 else []
        if len(lines) > 1 and len(prompt) == 1 and prompt[0].kind == "symbol":
            ink = np.concatenate(arrays)
            if np.ptp(ink[:, 1]) > 2 * np.ptp(ink[:, 0]) or max(
                a[:, 0].min() for a in arrays
            ) > min(a[:, 0].max() for a in arrays):
                return [], len(lines)
            lines = [arrays]
        if len(line_tokens) == len(lines):
            for line, tokens in zip(lines, line_tokens, strict=True):
                assigned = assign_tokens(line, tokens) if tokens else []
                if tokens and len(assigned) != len(tokens):
                    unaligned += 1
                assignments.append(assigned)
        else:
            tokens = [token for group in line_tokens for token in group]
            assignments = assign_page_tokens(lines, tokens)
            if sum(map(len, assignments)) != len(tokens):
                unaligned += 1
    else:
        for line in lines:
            if sum(map(len, line)) < 5:
                unaligned += 1
                assignments.append([])
                continue
            tokens = tokenize_line(recognize(_line_image(line)))
            if not tokens:
                unaligned += 1
                assignments.append([])
                continue
            assigned = assign_tokens(line, tokens)
            if len(assigned) != len(tokens):
                unaligned += 1
            assignments.append(assigned)
    tags = []
    for line, assigned in zip(lines, assignments, strict=True):
        for token, group in assigned:
            tags.append(
                Tag(
                    unit_type=token.kind,
                    identity=token.text,
                    stroke_ids=sorted(id_by_array[id(line[i])] for i in group),
                    attrs={"recognizer": "prompt-text" if known else "trocr", "review": "pending"},
                )
            )
    return tags, unaligned


def import_saber(
    path: Path,
    recognize: Callable[[Image.Image], str],
    *,
    writer_id: str = "me",
    page_width_mm: float = 210.0,
    page_text: Mapping[int, str | list[str]] | None = None,
) -> tuple[Export, int]:
    """Read native paths and return a recording export plus the number of unaligned lines.

    ``page_text`` maps 1-based page numbers to the exact prompt the writer was given,
    either as one block or as the list of lines they were asked to follow.  When present,
    the text is aligned directly and ``recognize`` is not called for that page.
    """
    if not math.isfinite(page_width_mm) or page_width_mm <= 0:
        raise ValueError("Page width must be a positive number of millimeters")
    raw_note = _read_note(path)
    note = _decode_note(raw_note, path)
    pages = note.get("z")
    if not isinstance(pages, list):
        raise ValueError("Saber note has no page list")
    now = datetime.now(UTC).isoformat()
    file_id = hashlib.sha256(raw_note).hexdigest()
    sessions = []
    skipped_lines = 0
    for index, page in enumerate(pages):
        strokes = []
        text_strokes = []
        if not isinstance(page, dict):
            raise ValueError(f"Saber page {index + 1} must be an object")
        raw_strokes = page.get("s") or []
        if not isinstance(raw_strokes, list) or len(raw_strokes) > 1_000_000:
            raise ValueError(f"Saber page {index + 1} has an invalid or excessive stroke list")
        for stroke_id, raw in enumerate(raw_strokes):
            if not isinstance(raw, dict):
                raise ValueError(f"Saber page {index + 1} stroke {stroke_id + 1} must be an object")
            stroke = _read_stroke(stroke_id, raw)
            if stroke is None:
                continue
            strokes.append(stroke)
            if str(raw.get("ty", "")).lower() not in NON_TEXT_TOOLS and not raw.get("shape"):
                text_strokes.append(stroke)
        if not strokes:
            continue
        width = float(page.get("w") or 1000)
        height = float(page.get("h") or 1400)
        ppm = width / page_width_mm
        known_text = page_text.get(index + 1) if page_text is not None else None
        tags, skipped = (
            _tag_words(text_strokes, recognize, text=known_text)
            if page_text is None or known_text is not None
            else ([], 0)
        )
        skipped_lines += skipped
        key = f"hwclone:saber:{file_id}:{index}"
        if isinstance(known_text, list):
            prompt_text = " ".join(known_text)
            prompt_lines = known_text
        elif known_text is not None:
            prompt_text = known_text
            prompt_lines = None
        else:
            prompt_text = f"Saber import, page {index + 1}"
            prompt_lines = None
        prompt = Prompt(
            text=prompt_text,
            lines=prompt_lines,
            source="user",
            source_ref="saber-import",
            symbols=None,
        )
        sample = Sample(
            id=str(uuid5(NAMESPACE_URL, key + ":sample")),
            created_at=now,
            kind="free",
            reviewed=False,
            transcript=None,
            prompt=prompt,
            strokes=strokes,
            tags=tags,
        )
        sessions.append(
            Session(
                id=str(uuid5(NAMESPACE_URL, key + ":session")),
                started_at=now,
                writer_id=writer_id,
                device=DeviceInfo(
                    user_agent="hwclone Saber importer",
                    model="Saber",
                    screen_w_px=width,
                    screen_h_px=height,
                    device_pixel_ratio=1,
                    px_per_mm=ppm,
                ),
                stylus="other",
                posture="other",
                mode="normal",
                canvas=CanvasInfo(
                    width_px=width,
                    height_px=height,
                    line_spacing_px=12 * ppm,
                    first_line_y_px=0,
                ),
                notes=f"Saber • page {index + 1}",
                samples=[sample],
            )
        )
    if not sessions:
        raise ValueError("Saber note has no pen strokes")
    return Export(exported_at=now, app_version="0.1.0", sessions=sessions), skipped_lines
