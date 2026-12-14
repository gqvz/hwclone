"""Local JSON worker for the GPUI desktop client. One request per process."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
from datetime import UTC, datetime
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


def _render(root: Path, req: dict, library: list[dict]) -> dict:
    from PIL import Image, ImageDraw

    from hwclone.cli import _build_ink, _page_path, build_recording_bank
    from hwclone.render.pdf import render_pdf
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
    build_recording_bank(paths, model)
    doc = run / "source.md"
    doc.write_text(req["text"], encoding="utf-8")
    ink, _, resources = _build_ink(doc, model, 0, req.get("mode", "normal"), 0.6, "ruled")
    if resources.units is None:
        raise ValueError("Unable to load the generated unit bank.")
    render_pdf(ink, run / "document.pdf")
    for i in range(len(ink.pages)):
        render_svg(ink, _page_path(run / "document.svg", i), page=i)
    page = ink.pages[0]
    im = Image.new("RGB", (round(page.width_mm * 6), round(page.height_mm * 6)), "#fffef8")
    pen = ImageDraw.Draw(im)
    for stroke in page.strokes:
        points = [(float(x) * 6, float(y) * 6) for x, y in stroke.points]
        if points:
            pen.line(points + [points[-1]], width=3, fill="#152458")
    im.save(run / "preview.png")
    return {
        "output": str(run),
        "units": len(resources.units),
        "pages": len(ink.pages),
        "recorded_words": ink.meta["recorded_words"],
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
        from hwclone.saber import HandwritingOCR, import_saber

        source = Path(req["path"]).expanduser()
        if source.suffix.lower() not in {".sba", ".sbn2", ".sbn"}:
            raise ValueError("Choose a Saber note (.sba, .sbn2 or .sbn).")
        title = source.stem
        ocr = req.get("ocr", False)
        guide = req.get("guide", "")
        if ocr and (req["text"].strip() or guide):
            raise ValueError("Choose either a supplied prompt or OCR.")
        exp, _ = import_saber(
            source,
            HandwritingOCR() if ocr else lambda _: "",
            writer_id=writer,
            page_text=None if ocr else {} if guide else _prompts(req["text"]),
        )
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


if __name__ == "__main__":
    base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share") / "hwclone"
    root = Path(os.getenv("HWCLONE_STUDIO", base)).expanduser().resolve()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = dispatch(root, json.load(sys.stdin))
        print(json.dumps(result, default=lambda obj: obj.model_dump(), allow_nan=False))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
