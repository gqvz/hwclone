"""JSON worker for the GPUI desktop client, with optional persistent stdio."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from hwclone.schema import (
    CanvasInfo,
    DeviceInfo,
    Export,
    Prompt,
    Sample,
    Session,
    Stroke,
    Tag,
    load_export,
)


def _write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _summary(key: str, title: str, exp: Export) -> dict:
    samples = [s.samples[0] for s in exp.sessions]
    return {
        "key": key,
        "title": title,
        "writer": exp.sessions[0].writer_id,
        "pages": len(samples),
        "strokes": sum(len(s.strokes) for s in samples),
        "tags": sum(len(s.tags) for s in samples),
        "approved": sum(t.attrs.get("review") == "approved" for s in samples for t in s.tags),
        "verified": sum(s.reviewed for s in samples),
        "device": exp.sessions[0].device.model,
        "updated": exp.exported_at,
    }


def _library(root: Path) -> list[dict]:
    items = [json.loads(p.read_text()) for p in root.glob("notes/*/info.json")]
    return sorted(items, key=lambda item: item["updated"], reverse=True)


def _prompts(text: str) -> dict:
    """An ordinary prompt is one page. A line containing --- starts the next."""
    if re.match(r'^\s*\{\s*("\d+"\s*:|\})', text):
        data = json.loads(text)
        if not isinstance(data, dict) or not all(
            k.isdecimal()
            and int(k) > 0
            and (isinstance(v, str) or isinstance(v, list) and all(isinstance(t, str) for t in v))
            for k, v in data.items()
        ):
            raise ValueError("Use page numbers mapped to strings or lists of lines.")
        return {int(k): v for k, v in data.items()}
    return {
        i: page.strip().splitlines()
        for i, page in enumerate(re.split(r"(?m)^---[ \t]*$", text), 1)
        if page.strip()
    }


def _practice(root: Path, library: list[dict], writer: str, req: dict) -> str:
    """Prefer missing letter pairs or math symbols in this writer's reviewed data."""
    import textwrap

    from hwclone.align.words import tokenize_line
    from hwclone.data.coverage import contexts_for_text, coverage_report
    from hwclone.schema import shared_dir

    report = coverage_report(
        load_export(root / "notes" / item["key"] / "ink.json")
        for item in library
        if item["writer"] == writer
    )
    if req["category"] == "Letters":
        lower = "a b c d e f g h i\nj k l m n o p q r\ns t u v w x y z"
        return lower.upper() if req.get("previous") == lower else lower
    if req["category"] == "Joins":
        first = "th he in er an re on at\nen nd ti es or te of ed\ning tion and the"
        second = "co mo me ve so st ch sh\nou to it is al ar de se\nment ough all ive"
        return second if req.get("previous") == first else first
    if req["category"] == "Prose":
        corpus = json.loads((shared_dir() / "offline_prose.json").read_text())
        choices = [textwrap.fill(s, width=40) for s in corpus]
        counts = report.context_counts
        features = [set(contexts_for_text(s)) for s in choices]
    else:
        choices = (
            [
                "d(x,y) = 0 ⇔ x = y",
                "0 ≤ x ≤ 1",
                "F = m × a",
                "a² + b² = c²",
                "x ∈ [0, 1]",
                "x → ∞",
                "V = I × R",
                "f(x) = x² − 2",
                "∀ ε > 0",
            ]
            if req["category"] == "Math"
            else [
                "+  −  ×  ÷  ±",
                "=  ≠  ≤  ≥  ≈",
                "(  )  [  ]  {  }",
                "→  ←  ↔  ⇒  ⇔",
                "∫  ∑  ∂  ∇  √",
                "∈  ∪  ∩  ∀  ∃",
            ]
        )
        counts = report.symbol_counts
        features = [{t.text for t in tokenize_line(s) if t.kind == "symbol"} for s in choices]
    scores = {
        s: sum(1 / (1 + counts.get(k, 0)) for k in sorted(keys))
        for s, keys in zip(choices, features, strict=True)
        if s != req.get("previous")
    }
    return max(scores, key=scores.__getitem__)


def _suggest(sample: Sample, text: str, guide: str) -> None:
    from hwclone.saber import _tag_words

    sample.reviewed = False
    sample.transcript = None
    sample.kind = "diagram" if guide else "free"
    sample.prompt.text = guide or text
    sample.prompt.lines = text.splitlines() if text and not guide else None
    if guide:
        from hwclone.align.geometry import suggest_geometry

        sample.tags = suggest_geometry(sample.strokes, guide)
    else:
        sample.tags, _ = _tag_words(sample.strokes, lambda _: "", text=text.splitlines())


def _capture(req: dict, writer: str, now: str) -> Export:
    strokes = [Stroke.model_validate(s) for s in req["strokes"]]
    if not strokes or not all(s.points for s in strokes):
        raise ValueError("Draw something before saving.")
    sample = Sample(
        id=uuid4().hex,
        created_at=now,
        kind="free",
        strokes=strokes,
        transcript=None,
        reviewed=False,
        prompt=Prompt(
            text="", source="user", source_ref="desktop-capture", lines=None, symbols=None
        ),
    )
    _suggest(sample, req["text"], req.get("guide", ""))
    width, height = req["size"]
    ppm = float(req["ppm"])
    session = Session(
        id=uuid4().hex,
        started_at=now,
        writer_id=writer,
        device=DeviceInfo(
            user_agent="hwclone Studio • Linux",
            model=req["device"],
            screen_w_px=width,
            screen_h_px=height,
            device_pixel_ratio=1,
            px_per_mm=ppm,
            calibrated=req.get("calibrated", False),
        ),
        stylus="active_pen" if strokes[0].pointer_type == "pen" else "mouse",
        posture="desk",
        mode=req.get("mode", "normal"),
        canvas=CanvasInfo(
            width_px=width, height_px=height, line_spacing_px=12 * ppm, first_line_y_px=12 * ppm
        ),
        samples=[sample],
    )
    return Export(exported_at=now, app_version="3.0.0", sessions=[session])


def _edit(sample: Sample, req: dict) -> None:
    tags = [Tag.model_validate(t) for t in req["tags"]]
    valid_ids = {s.id for s in sample.strokes}
    used: set[int] = set()
    for tag in tags:
        if not tag.identity.strip() or tag.attrs.get("review") not in {"approved", "pending"}:
            raise ValueError("Each tag needs an identity and review status.")
        for sid in tag.stroke_ids:
            if sid not in valid_ids or sid in used:
                raise ValueError("A stroke can belong to only one tag on this page.")
            used.add(sid)
    sample.tags = tags
    sample.reviewed = req["verified"]
    if sample.reviewed and any(t.attrs["review"] != "approved" for t in tags):
        raise ValueError("Check the remaining suggestions first.")
    text = req["text"]
    if sample.reviewed and sample.kind != "diagram" and not text.strip():
        raise ValueError("Enter the complete transcript before verifying a prose page.")
    if (
        sample.reviewed
        and sample.kind != "diagram"
        and any(not line.strip() for line in text.splitlines())
    ):
        raise ValueError("Partial prompts can train approved tags, but not a full prose page.")
    if sample.kind != "diagram":
        sample.kind = "prose" if sample.reviewed else "free"
        sample.prompt.text = text
        sample.prompt.lines = text.splitlines() or None
        sample.transcript = text if sample.reviewed else None


@lru_cache(maxsize=1)
def _ocr():
    from hwclone.saber import HandwritingOCR

    return HandwritingOCR()


@lru_cache(maxsize=1)
def _second_ocr():
    from hwclone.saber import SECOND_MODEL, HandwritingOCR

    return HandwritingOCR(SECOND_MODEL)


@lru_cache(maxsize=1)
def _base_ocr(device: str):
    from hwclone.saber import BASE_MODEL, HandwritingOCR

    return HandwritingOCR(BASE_MODEL, device=device)


def _cached_base():
    """Use a provisioned GPU checkpoint without adding a download to local imports."""
    primary = _ocr()
    if getattr(getattr(primary, "device", None), "type", None) != "cuda":
        return None
    from huggingface_hub import try_to_load_from_cache

    from hwclone.saber import BASE_MODEL, BASE_REVISION

    if not any(
        isinstance(try_to_load_from_cache(BASE_MODEL, name, revision=BASE_REVISION), str)
        for name in ("model.safetensors", "pytorch_model.bin")
    ):
        return None
    cuda = primary.torch.cuda
    device = primary.device
    free, _ = cuda.mem_get_info(device)
    available = free + cuda.memory_reserved(device) - cuda.memory_allocated(device)
    if available < 3 * 1024**3:
        return None
    try:
        return _base_ocr(str(device))
    except (OSError, cuda.OutOfMemoryError):
        return None


@lru_cache(maxsize=2)
def _writer_context(writer: str, notes: tuple[tuple[Path, str], ...]):
    from collections import Counter

    from hwclone.model.symbol_context import ContextModel, examples

    rows = list(examples((load_export(p) for p, _ in notes), writer))
    counts = Counter(t for _, t in rows)
    if min(counts["0"], counts["θ"], counts["?"]) < 3:
        return None
    return ContextModel.fit(rows, writer)


@lru_cache(maxsize=2)
def _resources(model: Path):
    from hwclone.realize.realize import Resources

    return Resources.load(model)


def _bank(root: Path, paths: list[Path], writer: str, profile: str) -> tuple[Path, bool]:
    """Key by actual input bytes, not counts. Publish only completed banks."""
    from hwclone.cli import build_recording_bank

    h = hashlib.sha256(
        json.dumps(["bank-v2", writer, profile, os.getenv("HWCLONE_DEVICE", "auto")]).encode()
    )
    for path in paths:
        with path.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    cache = root / "cache" / h.hexdigest()
    if cache.is_dir():
        return cache, True
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        model = Path(tmp) / "model"
        build_recording_bank(paths, model, lettering=profile)
        try:
            model.rename(cache)
        except OSError:
            if not cache.is_dir():
                raise
    return cache, False


def _render(root: Path, req: dict, library: list[dict]) -> dict:
    from hwclone.cli import _build_ink, _page_path
    from hwclone.realize.messiness import Messiness
    from hwclone.render.pdf import render_pdf
    from hwclone.render.pen import CENTRE_FILL
    from hwclone.render.preview import raster_page
    from hwclone.render.scan import render_scan
    from hwclone.render.svg import render_svg

    writer = req["writer"]
    notes = [i for i in library if i["writer"] == writer and (i["approved"] or i["verified"])]
    if not notes:
        raise ValueError("Approve ink in Review before building a writer’s bank.")
    if not req["text"].strip():
        raise ValueError("Enter a document to render.")
    run = root / "output" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
    model = run / "model"
    paths = [root / "notes" / item["key"] / "ink.json" for item in notes]
    cached, hit = _bank(root, paths, writer, req.get("lettering", "letters"))
    shutil.copytree(cached, model)
    doc = run / "source.md"
    doc.write_text(req["text"], encoding="utf-8")
    effects = Messiness(**req.get("messiness", {}))
    centre_fill = float(req.get("centre_fill", CENTRE_FILL))
    if not 0 <= centre_fill <= 1:
        raise ValueError("Centre fill must be between 0 and 1.")
    ink, _, resources = _build_ink(
        doc,
        model,
        0,
        req.get("mode", "normal"),
        0.6,
        "ruled",
        resources=_resources(cached),
        messiness=effects,
    )
    if resources.units is None:
        raise ValueError("Unable to load the generated unit bank.")
    ballpoint = req.get("ballpoint", False) or bool(effects.ink)
    if req.get("scanned_copy", False):
        render_scan(
            ink,
            run / "document.pdf",
            run / "preview.png",
            ballpoint=ballpoint,
            centre_fill=centre_fill,
        )
    else:
        render_pdf(ink, run / "document.pdf", pressure_to_width=ballpoint, centre_fill=centre_fill)
        raster_page(ink.pages[0], ballpoint=ballpoint, centre_fill=centre_fill).save(
            run / "preview.png"
        )
    for i in range(len(ink.pages)):
        render_svg(
            ink,
            _page_path(run / "document.svg", i),
            page=i,
            pressure_to_width=ballpoint,
            centre_fill=centre_fill,
        )
    return {
        "output": str(run),
        "cache_hit": hit,
        "units": len(resources.units),
        "pages": len(ink.pages),
        "recorded_words": ink.meta["recorded_words"],
        "composed_words": ink.meta["composed_words"],
        "clusters": ink.meta["clusters"],
        "decoded_lines": ink.meta["decoded_lines"],
        "mixed_words": ink.meta["mixed_words"],
        "font_words": ink.meta["font_words"],
        "missing_letters": ink.meta["missing_letters"],
    }


def dispatch(root: Path, req: dict) -> dict:
    action = req["action"]
    library = _library(root)
    if action == "list":
        return {"library": library}
    if action == "guide":
        from hwclone.align.geometry import reference

        return {"paths": [p for element in reference(req["guide"]) for p in element["paths"]]}
    writer = req.get("writer", "me").strip() or "me"
    if action == "prompt":
        return {"text": _practice(root, library, writer, req)}
    if action == "render":
        return _render(root, {**req, "writer": writer}, library)
    key = req.get("key") or uuid4().hex
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("Invalid recording ID.")
    folder = root / "notes" / key
    path = folder / "ink.json"
    now = datetime.now(UTC).isoformat()
    index = req.get("index", 0)
    if action == "import":
        from hwclone.saber import import_saber

        source = Path(req["path"]).expanduser()
        if source.suffix.lower() not in {".sba", ".sbn2", ".sbn"}:
            raise ValueError("Choose a Saber note (.sba, .sbn2 or .sbn).")
        title = source.stem
        text = req.get("text", "")
        guide = req.get("guide", "")
        automatic = "ocr" not in req and not (text.strip() or guide)
        ocr = req.get("ocr", automatic)
        if ocr and (text.strip() or guide):
            raise ValueError("Choose either a supplied prompt or OCR.")
        exp, _ = import_saber(
            source,
            _ocr() if ocr else lambda _: "",
            writer_id=writer,
            page_text=None if ocr else {} if guide else _prompts(text),
        )
        if ocr and (automatic or req.get("context")):
            from hwclone.model.symbol_context import ContextModel, apply_context

            checkpoint = os.getenv("HWCLONE_CONTEXT_MODEL")
            notes = tuple(
                (root / "notes" / item["key"] / "ink.json", item["updated"])
                for item in library
                if item["writer"] == writer and item["approved"]
            )
            model = (
                ContextModel.load(Path(checkpoint).expanduser(), writer)
                if checkpoint
                else _writer_context(writer, notes)
            )
            if model is not None:
                apply_context(exp, model)
        if ocr and (automatic or req.get("auto_words")):
            from hwclone.saber import verify_words

            verify_words(exp, _ocr(), _second_ocr() if req.get("dual") else None)
            if automatic and (base := _cached_base()) is not None:
                # Only unresolved groups are retried; both Base crops must match the Small line.
                verify_words(exp, base)
        for session in exp.sessions:
            session.mode = req.get("mode", "normal")
            sample = session.samples[0]
            if guide:
                _suggest(sample, "", guide)
            elif sample.prompt.text.startswith("Saber import, page "):
                sample.prompt.text = ""
    elif action == "capture":
        exp = _capture(req, writer, now)
        title = req.get("guide") or (req["text"].strip() or "Free drawing").splitlines()[0][:56]
        if title.lstrip().startswith("{"):
            title = "Custom drawing"
    else:
        info = json.loads((folder / "info.json").read_text())
        title = info["title"]
        exp = load_export(path)
        sample = exp.sessions[index].samples[0]
        if action == "align":
            if not req["text"].strip() and not req.get("guide"):
                raise ValueError("Enter a transcript before realigning the page.")
            _suggest(sample, req["text"], req.get("guide", ""))
        elif action == "save":
            _edit(sample, req)
        elif action != "open":
            raise ValueError("Unknown studio operation.")
    if action != "open":
        exp.exported_at = now
        info = _summary(key, title, exp)
        _write(path, exp.model_dump_json())
        _write(folder / "info.json", json.dumps(info))
    session = exp.sessions[index]
    sample = session.samples[0]
    return {
        "library": _library(root),
        "info": info,
        "index": index,
        "note": session.notes or title,
        "size": [session.canvas.width_px, session.canvas.height_px],
        "tags": sample.tags,
        "verified": sample.reviewed,
        "diagram": sample.kind == "diagram",
        "text": "\n".join(sample.prompt.lines or [sample.prompt.text]),
        "strokes": [{"id": s.id, "points": [p[:2] for p in s.points]} for s in sample.strokes],
    }


def remote_dispatch(root: Path, req: dict) -> dict:
    """SSH transports the selected note and rendered files, never client paths."""
    if req["action"] == "import":
        name = Path(req["path"]).name
        if not name or name in {".", ".."}:
            raise ValueError("Missing archive filename")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(base64.b64decode(req.pop("archive"), validate=True))
            return dispatch(root, {**req, "path": str(path)})
    reply = dispatch(root, req)
    if req["action"] == "render":
        directory = Path(reply.pop("output"))
        reply["run"] = directory.name
        reply["files"] = {
            p.name: base64.b64encode(p.read_bytes()).decode("ascii")
            for p in directory.iterdir()
            if p.suffix in {".md", ".pdf", ".svg", ".png"}
        }
    return reply


if __name__ == "__main__":
    base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share") / "hwclone"
    root = Path(os.getenv("HWCLONE_STUDIO", base)).expanduser().resolve()
    if os.getenv("HWCLONE_SCRATCH") == "1":
        scratch = tempfile.TemporaryDirectory(prefix="hwclone-")
        root = Path(scratch.name)
    stream = "--stream" in sys.argv
    handle = remote_dispatch if "--remote" in sys.argv else dispatch
    for payload in sys.stdin if stream else [sys.stdin.read()]:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = handle(root, json.loads(payload))
            print(
                json.dumps(result, default=lambda obj: obj.model_dump(), allow_nan=False),
                flush=True,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if stream:
                print(json.dumps({"error": message}), flush=True)
            else:
                print(message, file=sys.stderr)
                raise SystemExit(1) from exc
