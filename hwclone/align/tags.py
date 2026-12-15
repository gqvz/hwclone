"""Tagged recordings (symbols, components, lines, labels) -> canonical UnitSamples."""

from __future__ import annotations

import numpy as np

from hwclone.data.clean import clean_strokes_by_id
from hwclone.data.gates import allow_tag
from hwclone.data.lines import split_lines
from hwclone.data.normalize import estimate_baseline_and_xheight
from hwclone.schema import Sample, Session, Tag
from hwclone.types import UnitSample

SYMBOL_HEIGHT = 1.4  # canonical height of a standalone-drill symbol
TEXT_TYPES = ("char", "word", "symbol", "label")


def _flip(ss: list[np.ndarray]) -> list[np.ndarray]:
    out = []
    for s in ss:
        t = np.array(s, dtype=np.float64)
        t[:, 1] = -t[:, 1]
        out.append(t)
    return out


def _bbox(ss: list[np.ndarray]) -> tuple[float, float, float, float]:
    a = np.concatenate([s[:, :2] for s in ss])
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())


def _finish(ss_xy: list[np.ndarray], src: list[np.ndarray]) -> list[np.ndarray]:
    """Attach t (relative to unit start) and p from the source strokes to transformed xy."""
    t0 = (
        np.nanmin([np.nanmin(s[:, 2]) for s in src])
        if any(not np.all(np.isnan(s[:, 2])) for s in src)
        else 0.0
    )
    out = []
    for xy, s in zip(ss_xy, src, strict=True):
        arr = np.empty((len(xy), 4))
        arr[:, :2] = xy
        arr[:, 2] = s[:, 2] - t0
        arr[:, 3] = s[:, 3]
        out.append(arr)
    return out


def _parse_terminals(attr: str | None, ppm: float) -> tuple[np.ndarray, np.ndarray] | None:
    if not attr:
        return None
    try:
        a, b = attr.split(";")
        p = np.array([float(v) for v in a.split(",")]) / ppm
        q = np.array([float(v) for v in b.split(",")]) / ppm
    except ValueError:
        return None
    p, q = p * [1.0, -1.0], q * [1.0, -1.0]  # to y-up like the flipped strokes
    return (p, q) if np.hypot(*(q - p)) > 1e-9 else None


def _frame_transform(
    ss_up: list[np.ndarray], p: np.ndarray, q: np.ndarray
) -> tuple[list[np.ndarray], float]:
    """Similarity mapping p -> (0,0), q -> (1,0) (y-up input)."""
    d = q - p
    dist = float(np.hypot(*d))
    ang = np.arctan2(d[1], d[0])
    c, s = np.cos(-ang), np.sin(-ang)
    rot = np.array([[c, -s], [s, c]])
    return [((t[:, :2] - p) @ rot.T) / dist for t in ss_up], dist


def _ruled_baselines_mm(session: Session) -> np.ndarray:
    cv, ppm = session.canvas, session.device.px_per_mm
    n = int(cv.height_px // max(cv.line_spacing_px, 1e-6)) + 2
    return (cv.first_line_y_px + cv.line_spacing_px * np.arange(-1, n)) / ppm


def _line_refs(
    cleaned: dict[int, np.ndarray],
) -> tuple[list[tuple[set[int], float, float]], tuple[float, float] | None]:
    """Per text line: (stroke ids, baseline_up, xh) plus a whole-sample fallback."""
    ids = list(cleaned.keys())
    arrs = [cleaned[i] for i in ids]
    out = []
    for ln in split_lines(arrs):
        members = {ids[k] for k, a in enumerate(arrs) if any(a is b for b in ln)}
        if sum(len(s) for s in ln) >= 20:
            b, h = estimate_baseline_and_xheight(_flip(ln))
            out.append((members, b, h))
    fb = None
    if sum(len(a) for a in arrs) >= 20:
        fb = estimate_baseline_and_xheight(_flip(arrs))
    return out, fb


def units_from_tags(
    sample: Sample, session: Session, *, clusters: bool = False
) -> list[UnitSample]:
    """One :class:`UnitSample` per usable tag of ``sample``.

    - ``symbol``/``char``/``word``/``label``: canonical hw space. In ``symbols`` (drill) samples
      the shared scale makes the median tag height 1.4 and each unit's baseline is its bbox
      bottom (or a ruled line within 25% of its height); in other samples the x-height and
      baseline of the text line holding the strokes are used (whole-sample estimate as fallback).
      Not deslanted (the bank keeps the writer's natural slant).
    - ``component``: horizontal frame with terminals at (0,0),(1,0) (from ``attrs["terminals"]``,
      px, "x1,y1;x2,y2"), else bbox-normalised to width 1 with y centred on 0.
    - ``line``/``curve``: chord frame (first point -> (0,0), last point -> (1,0)); closed shapes
      use the bbox width. ``scale_mm`` is the chord/bbox width in mm.
    With clusters enabled, also emit contiguous runs of up to four adjacent tagged letters.
    Contexts copy the tag attrs plus ``sample_kind``. Unit ``t_s`` starts at 0, pressure NaN unless
    reported. Tags whose strokes were all discarded are skipped.
    """
    ppm = session.device.px_per_mm
    eligible = [(k, tag) for k, tag in enumerate(sample.tags) if allow_tag(sample, tag)]
    if not eligible:
        return []
    cleaned = clean_strokes_by_id(sample, session)
    if not cleaned:
        return []
    line_refs, fallback = _line_refs(cleaned)
    drill = sample.kind == "symbols"
    tag_strokes: list[tuple[int, Tag, list[np.ndarray]]] = []
    for k, tag in eligible:
        ss = [cleaned[i] for i in tag.stroke_ids if i in cleaned]
        if ss:
            tag_strokes.append((k, tag, ss))
    drill_scale = None
    if drill:
        hs = [
            (_bbox(ss)[3] - _bbox(ss)[1]) for _, t, ss in tag_strokes if t.unit_type in TEXT_TYPES
        ]
        hs = [h for h in hs if h > 1e-6]
        if hs:
            mh = float(np.median(hs))
            keep = [h for h in hs if h >= 0.4 * mh]
            drill_scale = float(np.median(keep)) / SYMBOL_HEIGHT
    rule = _ruled_baselines_mm(session)
    out: list[UnitSample] = []
    letters = {}
    for k, tag, ss in tag_strokes:
        up = _flip(ss)
        ctx = dict(tag.attrs)
        ctx["sample_kind"] = sample.kind
        ctx["origin"] = "tag"
        scale_mm: float
        if tag.unit_type in TEXT_TYPES:
            x0, y0, x1, y1 = _bbox(up)
            if drill:
                scale_mm = drill_scale or max(y1 - y0, 0.3 * (x1 - x0), 1e-3) / SYMBOL_HEIGHT
                base = y0
                for r in -rule:  # rule is y-down mm; compare in y-up
                    if abs(r - y0) < 0.25 * (y1 - y0):
                        base = float(r)
                        break
            else:
                ref = None
                ids = set(tag.stroke_ids)
                best = 0
                for members, b, h in line_refs:
                    ov = len(members & ids)
                    if ov > best:
                        best, ref = ov, (b, h)
                if ref is None:
                    ref = fallback
                if ref is None:
                    ref = (y0, max(y1 - y0, 1e-3) / SYMBOL_HEIGHT)
                base, scale_mm = ref
            xy = [
                np.column_stack([(t[:, 0] - x0) / scale_mm, (t[:, 1] - base) / scale_mm])
                for t in up
            ]
        elif tag.unit_type == "component":
            term = _parse_terminals(tag.attrs.get("terminals"), ppm)
            if term is not None:
                xy, scale_mm = _frame_transform(up, *term)
            else:
                x0, y0, x1, y1 = _bbox(up)
                scale_mm = max(x1 - x0, 1e-6)
                xy = [
                    np.column_stack(
                        [(t[:, 0] - x0) / scale_mm, (t[:, 1] - 0.5 * (y0 + y1)) / scale_mm]
                    )
                    for t in up
                ]
        else:  # line / curve
            first, last = up[0][0, :2], up[-1][-1, :2]
            x0, y0, x1, y1 = _bbox(up)
            chord = float(np.hypot(*(last - first)))
            if chord < 0.25 * max(x1 - x0, y1 - y0, 1e-9):
                first = np.array([x0, 0.5 * (y0 + y1)])
                last = np.array([x1, 0.5 * (y0 + y1)])
            xy, scale_mm = _frame_transform(up, first, last)
        out.append(
            UnitSample(
                identity=tag.identity,
                unit_type=tag.unit_type,
                strokes=_finish(xy, ss),
                context=ctx,
                mode=session.mode,
                sample_id=f"{sample.id}#tag{k}",
                scale_mm=float(scale_mm),
            )
        )
        if (
            clusters
            and tag.unit_type == "char"
            and len(tag.identity) == 1
            and tag.identity.isalpha()
        ):
            letters[min(tag.stroke_ids)] = (tag, ss, out[-1])
    # Preserve runs of contiguous reviewed strokes only. Never bridge an
    # unreviewed stroke, a pen return, or a drill's inter-letter space.
    for tag, ss, unit in letters.values():
        if not unit.scale_mm:
            continue
        run = list(ss)
        text = tag.identity
        for _ in range(3):
            following = letters.get(max(tag.stroke_ids) + 1)
            if following is None:
                break
            nxt, paths, other = following
            x, y, r, b = _bbox(ss)
            nx, ny, nr, nb = _bbox(paths)
            height = min(b - y, nb - ny)
            if nx - r > 0.75 * height or nx <= x:
                other.context.setdefault("prev", "^")
                if len(text) == 1:
                    unit.context.setdefault("next", "$")
            if (
                height <= 0
                or not -0.35 * height <= nx - r <= 0.50 * height
                or nx <= x
                or nr <= r
                or min(b, nb) - max(y, ny) < 0.35 * height
            ):
                break
            other.context.setdefault("prev", tag.identity)
            if len(text) == 1:
                unit.context.setdefault("next", nxt.identity)
                unit.context["gap_mm"] = str(nx - r)
            run.extend(paths)
            text += nxt.identity
            up = _flip(run)
            left, bottom, _, _ = _bbox(up)
            xy = [(a[:, :2] - [left, bottom]) / unit.scale_mm for a in up]
            out.append(
                UnitSample(
                    identity=text,
                    unit_type="cluster",
                    strokes=_finish(xy, run),
                    context={"origin": "tag", "prev": unit.context.get("prev", "")},
                    mode=session.mode,
                    sample_id=unit.sample_id,
                    scale_mm=unit.scale_mm,
                )
            )
            tag, ss = nxt, paths
    return out
