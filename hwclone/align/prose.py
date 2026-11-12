"""Character alignment of handwritten lines and unit extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from scipy.ndimage import median_filter

from hwclone.data.lines import word_groups
from hwclone.data.offsets import offsets_to_points
from hwclone.types import LineSample, UnitSample

# Rough Hershey-like advance widths in x-height units (default for unlisted chars below).
CHAR_WIDTHS: dict[str, float] = {
    **dict.fromkeys("il", 0.45),
    **dict.fromkeys("jt", 0.6),
    **dict.fromkeys("fr", 0.75),
    **dict.fromkeys("acesvxyz", 1.0),
    **dict.fromkeys("bdghknopqu", 1.05),
    "m": 1.6,
    "w": 1.45,
    "I": 0.6,
    "M": 1.7,
    "W": 1.9,
    **dict.fromkeys("0123456789", 0.95),
    **dict.fromkeys(".,:;'!|", 0.4),
    **dict.fromkeys('-()[]"', 0.7),
}
DEFAULT_UPPER_WIDTH = 1.35
DEFAULT_WIDTH = 0.9


def char_width(ch: str) -> float:
    if ch in CHAR_WIDTHS:
        return CHAR_WIDTHS[ch]
    return DEFAULT_UPPER_WIDTH if ch.isupper() else DEFAULT_WIDTH


@dataclass
class CharSpan:
    """Half-open range ``[start, end)`` of rows of the line's offsets belonging to ``text[index]``.

    Spaces (and chars that received no ink) have ``start == end``.
    """

    index: int
    char: str
    start: int
    end: int


class AttentionModel(Protocol):
    """Duck type for :func:`align_with_model`: ``attention(text, offsets) -> phi (T, U)``
    (attention weight of each of the ``T`` pen points on each of the ``U >= len(text)`` chars)."""

    def attention(self, text: str, offsets: np.ndarray) -> np.ndarray: ...


# --------------------------------------------------------------------------- helpers
def _stroke_ranges(eos: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], 0
    for i in np.flatnonzero(eos):
        out.append((start, int(i) + 1))
        start = int(i) + 1
    if start < len(eos):
        out.append((start, len(eos)))
    return out


def _word_point_ranges(pts: np.ndarray, eos: np.ndarray, n_words: int) -> list[tuple[int, int]]:
    """Contiguous point ranges for ``n_words`` words (monotone in time)."""
    rng = _stroke_ranges(eos)
    strokes = [pts[a:b] for a, b in rng]
    groups = word_groups(strokes, 1.0, n_words=n_words)
    label = np.zeros(len(strokes), dtype=int)
    for w, g in enumerate(groups):
        for i in g:
            label[i] = w
    label = np.maximum.accumulate(label)  # delayed dots/crosses join the current word
    used = sorted(set(label.tolist()))
    out = []
    for w in used:
        idx = np.flatnonzero(label == w)
        out.append((rng[idx[0]][0], rng[idx[-1]][1]))
    return out


def _split_words(text: str) -> list[tuple[int, int]]:
    """(start, end) char index of each whitespace-delimited word."""
    out, i = [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < len(text) and not text[j].isspace():
            j += 1
        out.append((i, j))
        i = j
    return out


def _snap(
    b: int,
    lo: int,
    hi: int,
    xs: np.ndarray,
    target_x: float,
    eos: np.ndarray,
    speed: np.ndarray,
    tol: float,
) -> int:
    """Refine boundary ``b`` (first point of the next char) within ``(lo, hi)``."""
    cand = [i for i in range(lo + 1, hi) if eos[i - 1] and abs(xs[i] - target_x) <= tol]
    if cand:
        return min(cand, key=lambda i: abs(xs[i] - target_x))
    cand = [i for i in range(lo + 1, hi) if abs(xs[i] - target_x) <= tol]
    if cand:
        return min(cand, key=lambda i: (speed[i], abs(xs[i] - target_x)))
    return int(np.clip(b, lo + 1, hi - 1)) if hi - lo > 2 else b


# --------------------------------------------------------------------------- heuristic
def align_heuristic(line: LineSample) -> list[CharSpan]:
    """Assign pen points to characters without a model.

    Words come from x-gap clustering (forced to the transcript's word count using the largest
    gaps). Within a word, characters get x-intervals proportional to a built-in width table
    (Hershey-like); each boundary is then snapped to a nearby pen lift, else to the point of lowest
    local speed, and kept strictly increasing. Returns one :class:`CharSpan` per character
    (spaces are empty spans at the inter-word boundary).
    """
    text = line.text
    pts, eos = offsets_to_points(line.offsets)
    spans = [CharSpan(i, c, 0, 0) for i, c in enumerate(text)]
    words = _split_words(text)
    if len(pts) == 0 or not words:
        return spans
    ranges = _word_point_ranges(pts, eos, len(words))
    if len(ranges) < len(words):  # fewer ink clusters than words: split points by char share
        tot = sum(e - s for s, e in words) or 1
        cum = np.cumsum([0] + [e - s for s, e in words]) / tot
        cuts = np.round(cum * len(pts)).astype(int)
        # snap to stroke ends
        ends = np.flatnonzero(eos) + 1
        if len(ends):
            cuts = np.array(
                [ends[np.argmin(np.abs(ends - c))] if 0 < c < len(pts) else c for c in cuts]
            )
        ranges = [(int(cuts[i]), int(cuts[i + 1])) for i in range(len(words))]
    # make the word ranges tile [0, T)
    starts = [ranges[0][0] if k == 0 else ranges[k][0] for k in range(len(ranges))]
    starts[0] = 0
    ends_ = starts[1:] + [len(pts)]
    # x progress (running max, ignores delayed dots) and local speed
    speed = np.zeros(len(pts))
    speed[1:] = np.hypot(*np.diff(pts, axis=0).T)
    k = np.ones(5) / 5
    speed = np.convolve(speed, k, mode="same")
    for (cs, ce), s0, e0 in zip(words, starts, ends_, strict=True):
        chars = text[cs:ce]
        widths = np.array([char_width(c) for c in chars])
        frac = np.concatenate([[0], np.cumsum(widths)]) / widths.sum()
        seg = pts[s0:e0, 0]
        xs = np.maximum.accumulate(seg)
        xs_full = np.full(len(pts), np.nan)
        xs_full[s0:e0] = xs
        x_lo, x_hi = float(seg.min()), float(seg.max())
        if x_hi - x_lo < 1e-9 or e0 - s0 < len(chars):
            bounds = np.round(s0 + frac * (e0 - s0)).astype(int)
        else:
            bounds = np.empty(len(chars) + 1, dtype=int)
            bounds[0], bounds[-1] = s0, e0
            for j in range(1, len(chars)):
                tx = x_lo + frac[j] * (x_hi - x_lo)
                b = int(np.searchsorted(xs, tx)) + s0
                tol = 0.4 * min(widths[j - 1], widths[j]) / widths.sum() * (x_hi - x_lo)
                lo = int(bounds[j - 1])
                hi = e0 - (len(chars) - j)  # leave one point per remaining char
                bounds[j] = _snap(max(b, lo + 1), lo, max(hi, lo + 2), xs_full, tx, eos, speed, tol)
            bounds = np.maximum.accumulate(bounds)
        for j, ci in enumerate(range(cs, ce)):
            spans[ci] = CharSpan(ci, text[ci], int(bounds[j]), int(bounds[j + 1]))
    # spaces: empty span at the boundary after the previous word
    last_end = 0
    for ci, ch in enumerate(text):
        if ch.isspace():
            spans[ci] = CharSpan(ci, ch, last_end, last_end)
        else:
            last_end = spans[ci].end
    return spans


# --------------------------------------------------------------------------- model attention
def align_with_model(line: LineSample, model: Any) -> list[CharSpan]:
    """Align using a synthesis model's attention window.

    ``model`` is duck-typed: it must provide ``model.attention(text, offsets) -> phi`` with
    ``phi`` of shape ``(T, U)`` (T = len(offsets), U >= len(text); extra columns, e.g. an
    end-of-text slot, are clipped). Per timestep the argmax char is taken, median-filtered
    (width 5) and made monotonic (running maximum), then runs of equal index form the spans.
    Chars never selected get empty spans at their position.
    """
    text = line.text
    phi = np.asarray(model.attention(text, line.offsets))
    if phi.ndim != 2 or phi.shape[0] != len(line.offsets):
        raise ValueError(f"attention must be (T={len(line.offsets)}, U), got {phi.shape}")
    u = len(text)
    if len(text) == 0:
        return []
    idx = np.argmax(phi[:, :u], axis=1)
    if len(idx) >= 5:
        idx = median_filter(idx, size=5, mode="nearest")
    idx = np.maximum.accumulate(idx)
    spans = []
    for ci, ch in enumerate(text):
        where = np.flatnonzero(idx == ci)
        if len(where):
            s, e = int(where[0]), int(where[-1]) + 1
        else:
            s = e = int(np.searchsorted(idx, ci))
        spans.append(CharSpan(ci, ch, s, e))
    return spans


# --------------------------------------------------------------------------- units
def extract_units(
    line: LineSample,
    spans: list[CharSpan],
    level: Literal["word", "char"] = "word",
    origin: str = "align_heuristic",
) -> list[UnitSample]:
    """Cut the line into :class:`UnitSample` per word or per character.

    Strokes are split at span boundaries; a stroke continuing across a boundary shares the
    boundary point with the next unit. Coordinates stay in canonical space except that x is
    shifted so each unit starts at 0 (baseline/x-height untouched). ``t_s`` and ``p`` are NaN
    (offsets carry no timing). Context holds ``prev``/``next`` characters and ``origin``
    (``align_heuristic`` or ``align_model``; pass ``origin`` to say which aligner made ``spans``).
    """
    pts, eos = offsets_to_points(line.offsets)
    n = len(pts)
    text = line.text
    groups: list[list[CharSpan]] = []
    if level == "char":
        groups = [[s] for s in spans if not s.char.isspace()]
    else:
        cur: list[CharSpan] = []
        for s in spans:
            if s.char.isspace():
                if cur:
                    groups.append(cur)
                cur = []
            else:
                cur.append(s)
        if cur:
            groups.append(cur)
    out: list[UnitSample] = []
    for g in groups:
        a, b = g[0].start, g[-1].end
        if b <= a:
            continue
        strokes = []
        start = a
        for i in range(a, b):
            if eos[i] or i == b - 1:
                end = i + 1
                chunk = pts[start:end]
                if not eos[i] and end < n:  # stroke continues into the next unit
                    chunk = pts[start : end + 1]
                strokes.append(chunk)
                start = end
        x0 = min(float(s[:, 0].min()) for s in strokes)
        cs = []
        for s in strokes:
            arr = np.full((len(s), 4), np.nan)
            arr[:, 0] = s[:, 0] - x0
            arr[:, 1] = s[:, 1]
            cs.append(arr)
        i0, i1 = g[0].index, g[-1].index
        ident = text[i0 : i1 + 1]
        out.append(
            UnitSample(
                identity=ident,
                unit_type=level,
                strokes=cs,
                context={
                    "prev": text[i0 - 1] if i0 > 0 else "",
                    "next": text[i1 + 1] if i1 + 1 < len(text) else "",
                    "origin": origin,
                },
                mode=line.mode,
                sample_id=f"{line.sample_id}@{i0}" if line.sample_id else None,
                scale_mm=line.scale_mm,
            )
        )
    return out
