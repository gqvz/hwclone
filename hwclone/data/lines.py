"""Split a sample's strokes into text lines and attach transcripts."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter


def _bbox(s: np.ndarray) -> tuple[float, float, float, float]:
    return float(s[:, 0].min()), float(s[:, 1].min()), float(s[:, 0].max()), float(s[:, 1].max())


def _writing_rows(boxes, meds, heights, h_med):
    """Recover dense, drifting prose rows from repeated pen returns to the left.

    A single ascender can bridge two rows under vertical gap clustering. Only
    trust pen order for long, consistently left-to-right runs. Reattach late
    corrections and dots using the fitted baseline at their actual x.
    """
    if len(boxes) < 60:
        return None
    x = np.array([(b[0] + b[2]) / 2 for b in boxes])
    width = np.ptp(x)
    if width < 18 * h_med:
        return None
    # Ignore isolated excursions such as a delayed dot or correction. A
    # short final word on a row can still end in a substantial vertical jump.
    smooth_x = median_filter(x, size=5)
    smooth_y = median_filter(meds, size=5)
    cuts = (
        np.flatnonzero((np.diff(smooth_x) < -0.25 * width) | (np.diff(smooth_y) > 1.65 * h_med)) + 1
    )
    if len(cuts) < 2 or len(cuts) * len(x) > 2_000_000:
        return None
    fits = []
    for run in np.split(np.arange(len(x)), cuts):
        corrections = np.flatnonzero(np.diff(smooth_y[run]) < -1.65 * h_med)
        if len(corrections):
            run = run[: corrections[0] + 1]
        ids = run[(heights[run] >= 0.5 * h_med) & (heights[run] <= 2.5 * h_med)]
        if len(ids) < 4:
            continue
        if np.ptp(x[ids]) < 3 * h_med or np.median(np.diff(x[ids])) <= 0:
            return None
        if np.ptp(x[ids]) < 0.4 * width:
            fits.append(np.full_like(x, np.median(meds[ids])))
            continue
        # Estimate the initial slope robustly; a group of delayed strokes
        # at the far end would otherwise dominate least squares.
        left, _, right = np.array_split(ids[np.argsort(x[ids])], 3)
        span = np.median(x[right]) - np.median(x[left])
        if span < 3 * h_med:
            return None
        slope = (np.median(meds[right]) - np.median(meds[left])) / span
        offset = np.median(meds[ids] - slope * x[ids])
        ids = ids[np.abs(meds[ids] - slope * x[ids] - offset) < h_med]
        if len(ids) < 4 or np.ptp(x[ids]) < 3 * h_med:
            return None
        slope, offset = np.polyfit(x[ids], meds[ids], 1)
        if abs(slope) > 0.16:
            return None
        fits.append(slope * x + offset)
    if len(fits) < 3 or np.any(np.diff(fits, axis=0) < 1.2 * h_med):
        return None
    dist = np.abs(np.array(fits) - meds)
    if np.max(dist.min(axis=0)) > 1.8 * h_med:
        return None
    rows = [[] for _ in fits]
    for i, row in enumerate(dist.argmin(axis=0)):
        rows[row].append(i)
    return rows if all(rows) else None


def split_lines(strokes: list[np.ndarray]) -> list[list[np.ndarray]]:
    """Group strokes (mm, y down) into text lines, top to bottom.

    Try pen-return detection for dense prose. Otherwise:
    1. "Main" strokes (bbox height between 0.5x and 2.5x the median height) are clustered by their
       y-median using a gap threshold of one median stroke height; descenders/ascenders move a
       median by less than that, so they stay in their line.
    2. Small strokes (i/j dots, punctuation) are attached to the line whose main-stroke y-range
       contains them (nearest centre on ties). Tall strokes (underlines, brackets) are attached to
       the line they overlap most vertically (a tall stroke overlapping no line forms its own).
    Within a line the original drawing order is preserved.
    """
    strokes = [s for s in strokes if len(s)]
    if not strokes:
        return []
    boxes = [_bbox(s) for s in strokes]
    heights = np.array([b[3] - b[1] for b in boxes])
    meds = np.array([float(np.median(s[:, 1])) for s in strokes])
    positive = heights[heights > 1e-6]
    h_med = float(np.median(positive)) if len(positive) else 1.0
    rows = _writing_rows(boxes, meds, heights, h_med)
    if rows:
        return [[strokes[i] for i in row] for row in rows]
    main = [i for i, h in enumerate(heights) if 0.5 * h_med <= h <= 2.5 * h_med]
    if not main:
        main = list(range(len(strokes)))
    order = sorted(main, key=lambda i: meds[i])
    clusters: list[list[int]] = [[order[0]]]
    for a, b in zip(order[:-1], order[1:], strict=True):
        if meds[b] - meds[a] > h_med:
            clusters.append([])
        clusters[-1].append(b)
    if len(clusters) == 1 and len(main) == len(strokes):
        return [list(strokes)]
    ranges = [
        (min(boxes[i][1] for i in c), max(boxes[i][3] for i in c), float(np.median(meds[c])))
        for c in clusters
    ]
    members: list[list[int]] = [list(c) for c in clusters]
    main_set = set(main)
    for i in range(len(strokes)):
        if i in main_set:
            continue
        y0, y1 = boxes[i][1], boxes[i][3]
        if heights[i] > 2.5 * h_med:
            ov = [max(0.0, min(y1, r[1]) - max(y0, r[0])) for r in ranges]
            k = int(np.argmax(ov))
            if ov[k] <= 0.0:  # touches no text line: a figure-like stroke of its own
                members.append([i])
                continue
        else:
            m = meds[i]
            inside = [k for k, r in enumerate(ranges) if r[0] - 1e-9 <= m <= r[1] + 1e-9]
            cand = inside or list(range(len(ranges)))
            if inside:
                k = min(cand, key=lambda k: abs(m - ranges[k][2]))
            else:
                k = min(cand, key=lambda k: min(abs(m - ranges[k][0]), abs(m - ranges[k][1])))
        members[k].append(i)
    out = []
    for c in sorted(members, key=lambda c: float(np.median(meds[c]))):
        out.append([strokes[i] for i in sorted(c)])
    return out


def _x_intervals(strokes: list[np.ndarray]) -> list[tuple[float, float, list[int]]]:
    """Union of stroke x-extents as sorted ``(x0, x1, stroke_indices)`` intervals."""
    items = sorted(
        ((float(s[:, 0].min()), float(s[:, 0].max()), i) for i, s in enumerate(strokes)),
        key=lambda t: t[0],
    )
    out: list[tuple[float, float, list[int]]] = []
    for x0, x1, i in items:
        if out and x0 <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], x1), out[-1][2] + [i])
        else:
            out.append((x0, x1, [i]))
    return out


def word_gap_threshold(gaps: list[float], scale: float) -> float:
    """Threshold separating in-word from between-word gaps (``scale`` = x-height in same unit).

    Chooses the largest multiplicative jump in the sorted gap list (with a leading 0), accepting
    only splits whose upper gap is at least ``0.4 * scale``; otherwise nothing is a word gap
    (returns ``inf``) unless a gap exceeds ``0.8 * scale``.
    """
    if not gaps:
        return float("inf")
    g = np.array([0.0, *sorted(gaps)])
    eps = 0.05 * scale
    best, best_ratio = None, 0.0
    for i in range(len(g) - 1):
        if g[i + 1] < 0.4 * scale:
            continue
        ratio = (g[i + 1] + eps) / (g[i] + eps)
        if ratio > best_ratio:
            best, best_ratio = i, ratio
    if best is None or best_ratio < 1.8:
        return 0.8 * scale
    return float(0.5 * (g[best] + g[best + 1]))


def word_groups(
    strokes: list[np.ndarray], scale: float, n_words: int | None = None
) -> list[list[int]]:
    """Cluster the strokes of one line into words by x-gaps.

    Returns lists of stroke indices (left to right). ``scale`` is the x-height in the strokes'
    units. When ``n_words`` is given, the ``n_words-1`` largest gaps are used instead of the
    automatic threshold (fewer words are returned if there are not enough gaps).
    """
    if not strokes:
        return []
    iv = _x_intervals(strokes)
    gaps = [iv[k + 1][0] - iv[k][1] for k in range(len(iv) - 1)]
    if n_words is not None:
        k = max(0, min(n_words - 1, len(gaps)))
        cut = set(np.argsort(gaps)[::-1][:k].tolist()) if k else set()
    else:
        thr = word_gap_threshold(gaps, scale)
        cut = {k for k, g in enumerate(gaps) if g > thr}
    groups: list[list[int]] = [[]]
    for k, (_, _, idx) in enumerate(iv):
        groups[-1].extend(idx)
        if k in cut:
            groups.append([])
    return [sorted(g) for g in groups if g]


def assign_text(
    text_lines: list[str] | None, text: str, lines: list[list[np.ndarray]]
) -> list[str]:
    """Return one transcript per line in ``lines``.

    Uses ``text_lines`` when its length equals ``len(lines)``. Otherwise the words of ``text`` are
    distributed over the lines: by detected word counts if they sum to the number of text words,
    else proportionally to each line's ink width (by cumulative character count).
    """
    n = len(lines)
    if text_lines is not None and len(text_lines) == n:
        return list(text_lines)
    if n == 0:
        return []
    words = text.split()
    if n == 1:
        return [" ".join(words)]
    if not words:
        return [""] * n
    widths = []
    counts = []
    for ln in lines:
        if not ln:
            widths.append(0.0)
            counts.append(0)
            continue
        x0 = min(float(s[:, 0].min()) for s in ln)
        x1 = max(float(s[:, 0].max()) for s in ln)
        widths.append(x1 - x0)
        ys = np.concatenate([s[:, 1] for s in ln])
        scale = max(1e-6, 0.5 * float(np.percentile(ys, 90) - np.percentile(ys, 10)))
        counts.append(len(word_groups(ln, scale)))
    if sum(counts) == len(words):
        out, k = [], 0
        for c in counts:
            out.append(" ".join(words[k : k + c]))
            k += c
        return out
    total_w = sum(widths) or 1.0
    chars = np.cumsum([0] + [len(w) + 1 for w in words])  # cumulative chars before each word
    total_c = chars[-1]
    cum_w = np.cumsum(widths) / total_w
    out, k = [], 0
    for li in range(n):
        if li == n - 1:
            j = len(words)
        else:
            j = k
            while j < len(words) and (chars[j + 1]) / total_c <= cum_w[li] + 1e-9:
                j += 1
        out.append(" ".join(words[k:j]))
        k = j
    return out
