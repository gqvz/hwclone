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
import os
import struct
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from hwclone.align.regions import annotate_row, diagram_like, ocr_rows
from hwclone.align.words import (
    Token,
    assign_page_tokens,
    assign_tokens,
    tokenize_line,
)
from hwclone.data.lines import split_lines
from hwclone.schema import CanvasInfo, DeviceInfo, Export, Prompt, Sample, Session, Stroke, Tag

TROCR_MODEL = "microsoft/trocr-small-handwritten"
BASE_MODEL = "microsoft/trocr-base-handwritten"
BASE_REVISION = "eaacaf452b06415df8f10bb6fad3a4c11e609406"
SECOND_MODEL = "microsoft/trocr-large-handwritten"
SECOND_REVISION = "e68501f437cd2587ae5d68ee457964cac824ddee"
TROCR_REVISION = "b4648cfa171985a6745f37ddd637e98c0da958ac"
MAX_NOTE_BYTES = 64 * 1024 * 1024
# Beam scores are per-token averages, so long but clean lines fall well below 0.7.
# On the frozen 49-line benchmark every line scores >= 0.42 (small) / >= 0.59
# (large); a 0.7 cut dropped 12 and 8 readable lines respectively.  Keep a real
# floor for noise, but low enough not to filter by line length.
MIN_LINE_SCORE = 0.40
MIN_WORD_SCORE = 0.80
NON_TEXT_TOOLS = {"eraser", "highlighter", "shapepen"}


class HandwritingOCR:
    """Recognize bounded batches of lines, preserving page order and confidence gates."""

    def __init__(self, model: str = TROCR_MODEL, *, device: str = "auto") -> None:
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as exc:
            raise RuntimeError("Install OCR dependencies with uv sync --extra saber") from exc

        self.torch = torch
        from hwclone.model.device import select_device

        self.device = torch.device(select_device(device))
        gpu = self.device.type == "cuda"
        modern = gpu and torch.cuda.get_device_capability(self.device)[0] >= 7
        default = 32 if modern else 8 if gpu else 1
        self.batch_size = max(1, min(64, int(os.getenv("HWCLONE_OCR_BATCH", str(default)))))
        self.dtype = torch.float16 if modern else torch.float32
        revision = {
            TROCR_MODEL: TROCR_REVISION,
            BASE_MODEL: BASE_REVISION,
            SECOND_MODEL: SECOND_REVISION,
        }.get(model, "main")
        self.checkpoint = f"{model}@{revision}"
        self.processor = TrOCRProcessor.from_pretrained(model, use_fast=False, revision=revision)
        self.model = (
            VisionEncoderDecoderModel.from_pretrained(
                model, use_safetensors=False if model == TROCR_MODEL else None, revision=revision
            )
            .to(device=self.device, dtype=self.dtype)
            .eval()
        )

    def __call__(self, image: Image.Image) -> str:
        return self.batch([image])[0]

    def batch(self, images: list[Image.Image]) -> list[str]:
        return [text for text, _ in self.scored_batch(images)]

    def scored_batch(self, images: list[Image.Image]) -> list[tuple[str, float]]:
        if not images:
            return []
        size = self.batch_size
        if len(images) > size:
            return [
                s
                for i in range(0, len(images), size)
                for s in self.scored_batch(images[i : i + size])
            ]
        try:
            return self._generate(images)
        except self.torch.cuda.OutOfMemoryError:
            if len(images) == 1:
                raise
        self.batch_size = len(images) // 2
        return self.scored_batch(images)

    def _generate(self, images: list[Image.Image]) -> list[tuple[str, float]]:
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(
            device=self.device, dtype=self.dtype
        )
        with self.torch.inference_mode():
            result = self.model.generate(
                pixels,
                max_new_tokens=96,
                num_beams=3,
                return_dict_in_generate=True,
                output_scores=True,
            )
        scores = result.sequences_scores.float().exp().tolist()
        texts = self.processor.batch_decode(result.sequences.cpu(), skip_special_tokens=True)
        return [
            (" ".join(text.split()) if score >= MIN_LINE_SCORE else "", score)
            for text, score in zip(texts, scores, strict=True)
        ]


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


def verify_words(export: Export, ocr: HandwritingOCR, second: HandwritingOCR | None = None) -> int:
    """Approve only pending Saber words corroborated by two isolated ink views."""
    if second is not None and ocr.checkpoint == second.checkpoint:
        raise ValueError("Cross-checking requires a different OCR checkpoint")
    pending: list[tuple[Tag, int | None]] = []
    images: list[Image.Image] = []

    def flush() -> int:
        readings = ocr.scored_batch(images)
        count = 0
        candidates = []
        for i, ((tag, drop), tight, padded) in enumerate(
            zip(pending, readings[::2], readings[1::2], strict=True)
        ):
            floor = 0.60 if second is not None and drop is None else MIN_WORD_SCORE
            if all(text == tag.identity and floor <= score <= 1 for text, score in (tight, padded)):
                candidates.append((i, tag, drop, tight[1], padded[1]))
        checks = (
            second.scored_batch([images[2 * i] for i, *_ in candidates])
            if second and candidates
            else []
        )
        for n, (_, tag, drop, tight_score, padded_score) in enumerate(candidates):
            if tag.attrs["review"] != "pending":
                continue
            if second is not None:
                word, score = checks[n]
                if word != tag.identity or not 0.70 <= score <= 1:
                    continue
                tag.attrs.update(second_checkpoint=second.checkpoint, second_score=str(score))
            if drop is not None:
                tag.stroke_ids.remove(drop)
                tag.attrs["excluded_edge_stroke"] = str(drop)
            tag.attrs.update(
                review="approved",
                auto_verifier="dual-crops-v1" if second else "two-crops-v1",
                checkpoint=ocr.checkpoint,
                tight_score=str(tight_score),
                padded_score=str(padded_score),
            )
            count += 1
        images.clear()
        pending.clear()
        return count

    approved = 0
    for session in export.sessions:
        for sample in session.samples:
            if (
                sample.prompt.source_ref != "saber-import"
                or sample.status != "ok"
                or sample.reviewed
                or sample.kind != "free"
            ):
                continue
            strokes = {stroke.id: np.asarray(stroke.points)[:, :2] for stroke in sample.strokes}
            for tag in (t for group in ocr_rows(sample.tags, strokes) for t in group):
                word = tag.identity
                if not (
                    tag.attrs.get("review") == "pending"
                    and tag.attrs.get("recognizer") == "trocr"
                    and tag.attrs.get("region") not in {"math", "diagram"}
                    and tag.unit_type == "word"
                    and len(word) >= 3
                    and word.isascii()
                    and word.isalpha()
                ):
                    continue
                paths = {i: strokes[i] for i in tag.stroke_ids}
                variants: list[int | None] = [None]
                if second is not None and len(paths) >= 3:
                    variants.extend(_edge_marks(paths))
                for drop in variants:
                    image = _line_image([a for i, a in paths.items() if i != drop])
                    pending.append((tag, drop))
                    images.extend([image, ImageOps.expand(image, (80, 16), fill="white")])
                if len(images) >= ocr.batch_size:
                    approved += flush()
    return approved + (flush() if pending else 0)


def _edge_marks(paths: dict[int, np.ndarray]) -> list[int]:
    """Retry a detached low punctuation mark, never a dot over a stem or interior ink."""
    xy = np.concatenate(list(paths.values()))
    height = np.ptp(xy[:, 1])
    order = sorted(paths, key=lambda i: paths[i][:, 0].mean())
    result = []
    for i in (order[0], order[-1]):
        mark = paths[i]
        if (
            np.ptp(mark, axis=0).max() > 0.30 * height
            or mark[:, 1].min() < xy[:, 1].max() - 0.35 * height
        ):
            continue
        rest = np.concatenate([a for j, a in paths.items() if i != j])
        gap = max(rest[:, 0].min() - mark[:, 0].max(), mark[:, 0].min() - rest[:, 0].max())
        if gap > 0.10 * height:
            result.append(i)
    return result


def _equals_bars(line: list[np.ndarray], group: list[int]) -> bool:
    """Recover a two-bar equals suggestion, excluding crossed and stacked marks."""
    if len(group) != 2:
        return False
    a, b = (line[i] for i in group)
    w, h = np.ptp(a, axis=0)
    v, r = np.ptp(b, axis=0)
    dx, dy = abs(a.mean(axis=0) - b.mean(axis=0))
    if not (
        min(w, v) > max(6, 0.74 * max(w, v))
        and max(h, r) < 0.16 * min(w, v)
        and dx < 0.18 * w
        and 0.20 * w < dy < 0.72 * w
    ):
        return False
    pair = np.concatenate([a, b])
    lo = pair.min(axis=0) - [0, dy * 1.1]
    hi = pair.max(axis=0) + [0, dy * 1.1]
    return not any(
        np.all(path.max(axis=0) >= lo) and np.all(path.min(axis=0) <= hi)
        for i, path in enumerate(line)
        if i not in group
    )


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
    line_scores: dict[int, float] = {}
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
        diagrams = {id(line) for line in lines if diagram_like(line)}

        def predictions():
            batch = getattr(recognize, "batch", None)
            scored = getattr(recognize, "scored_batch", None)

            def predict(images):
                if scored is not None:
                    yield from scored(images)
                else:
                    yield from ((text, None) for text in batch(images))

            pending = []
            for row in lines:
                if id(row) in diagrams or sum(map(len, row)) < 5:
                    continue
                if batch is None:
                    yield recognize(_line_image(row)), None
                else:
                    pending.append(_line_image(row))
                    if len(pending) >= getattr(recognize, "batch_size", 1):
                        yield from predict(pending)
                        pending.clear()
            if pending:
                yield from predict(pending)

        texts = predictions()
        for line in lines:
            if id(line) in diagrams or sum(map(len, line)) < 5:
                unaligned += 1
                assignments.append([])
                continue
            prediction, score = next(texts)
            if score is not None:
                line_scores[len(assignments)] = score
            tokens = tokenize_line(prediction)
            if not tokens:
                unaligned += 1
                assignments.append([])
                continue
            assigned = assign_tokens(line, tokens)
            if len(assigned) != len(tokens):
                unaligned += 1
            assignments.append(assigned)
    tags: list[Tag] = []
    for index, (line, assigned) in enumerate(zip(lines, assignments, strict=True)):
        first = len(tags)
        attrs = {"recognizer": "prompt-text" if known else "trocr", "review": "pending"}
        if index in line_scores:
            attrs["line_score"] = str(line_scores[index])
        drill = (
            known
            and len(assigned) >= 3
            and all(len(t.text) == 1 and t.text.isascii() and t.text.isalpha() for t, _ in assigned)
        )
        for token, group in assigned:
            evidence = attrs.copy()
            if not known and token.text in {"−", "#"} and _equals_bars(line, group):
                evidence.update(ocr_identity=token.text, correction="parallel-bars-v1")
                token = Token("=", "symbol")
            tags.append(
                Tag(
                    unit_type="char" if drill else token.kind,
                    identity=token.text,
                    stroke_ids=sorted(id_by_array[id(line[i])] for i in group),
                    attrs=evidence,
                )
            )
        if not known:
            annotate_row(tags[first:], {id_by_array[id(a)]: a for a in line}, index)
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
