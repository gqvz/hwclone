"""Conservative row routing and two-dimensional notation hints for native ink."""

from __future__ import annotations

import numpy as np

from hwclone.schema import Tag


def ocr_rows(tags: list[Tag], paths: dict[int, np.ndarray]) -> list[list[Tag]]:
    """Reconstruct missing row metadata in old exports. Abstain on groups spanning rows."""
    from hwclone.data.lines import split_lines

    tags = [t for t in tags if t.attrs.get("recognizer") == "trocr"]
    groups: dict[int, list[Tag]] = {}
    if all("row" in t.attrs for t in tags):
        for t in tags:
            groups.setdefault(int(t.attrs["row"]), []).append(t)
    else:
        rows = split_lines(list(paths.values()))
        row_of = {id(a): i for i, row in enumerate(rows) for a in row}
        for t in tags:
            indices = {row_of.get(id(paths[h])) for h in t.stroke_ids}
            if len(indices) == 1 and None not in indices:
                groups.setdefault(row_of[id(paths[t.stroke_ids[0]])], []).append(t)
        for i, group in groups.items():
            annotate_row(group, paths, i)
    return list(groups.values())


def diagram_like(line: list[np.ndarray]) -> bool:
    """Look for a large frame/axes among smaller annotations, not a lone fraction bar."""
    if len(line) < 5:
        return False
    spans = np.array([np.ptp(s, axis=0) for s in line])
    scale = max(float(np.median(spans.max(axis=1))), 1e-5)
    w, h = spans.T
    return bool(
        np.any((w > 6 * scale) & (h > 6 * scale))
        or (np.any(w > 7 * scale) and np.any(h > 7 * scale))
    )


def stacked_fraction(tag: Tag, paths: dict[int, np.ndarray]) -> dict[str, str]:
    """Recover internal structure when x-overlap made a stacked fraction one OCR unit."""
    if not 3 <= len(tag.stroke_ids) <= 40:
        return {}
    ids = np.asarray(tag.stroke_ids)
    lo = np.array([paths[i].min(0) for i in tag.stroke_ids])
    hi = np.array([paths[i].max(0) for i in tag.stroke_ids])
    w, h = (hi - lo).T
    k = int(w.argmax())
    if w[k] <= max(8 * h[k], 0.75 * (hi[:, 0].max() - lo[:, 0].min())):
        return {}
    above = hi[:, 1] < lo[k, 1]
    below = lo[:, 1] > hi[k, 1]
    if not above.any() or not below.any() or (above | below).sum() != len(ids) - 1:
        return {}
    for part in (above, below):
        height = hi[part, 1].max() - lo[part, 1].min()
        center = (hi[part, 0].max() + lo[part, 0].min()) / 2
        if height < 0.10 * w[k] or abs(center - lo[k, 0] - w[k] / 2) > 0.28 * w[k]:
            return {}
    return {
        "position": "fraction",
        "bar_stroke": str(ids[k]),
        "numerator_strokes": ",".join(map(str, ids[above])),
        "denominator_strokes": ",".join(map(str, ids[below])),
    }


def annotate_row(tags: list[Tag], paths: dict[int, np.ndarray], index: int) -> str:
    """Label only machine suggestions. Keep relation references as page-local stroke IDs."""
    if not tags:
        return "unknown"
    ink = [np.concatenate([paths[i] for i in t.stroke_ids]) for t in tags]
    lo = np.array([a.min(0) for a in ink])
    hi = np.array([a.max(0) for a in ink])
    w, h = (hi - lo).T
    x, y = ((lo + hi) / 2).T
    words = sum(len(t.identity) >= 3 and t.identity.isalpha() for t in tags)
    if diagram_like([paths[i] for t in tags for i in t.stroke_ids]):
        region = "diagram"
    elif words >= 2 and 3 * words >= len(tags):
        region = "prose"
    elif any(
        t.unit_type == "symbol"
        or any(c.isdigit() for c in t.identity)
        or t.identity.lower() in {"sin", "cos", "tan", "θ"}
        for t in tags
    ):
        region = "math"
    else:
        region = "unknown"
    for k, tag in enumerate(tags):
        if tag.attrs.get("recognizer") != "trocr" or tag.attrs.get("review") != "pending":
            continue
        tag.attrs.update(region=region, row=str(index))
        if region in {"math", "unknown"}:
            fraction = stacked_fraction(tag, paths)
            if fraction:
                tag.attrs.update(fraction, region="math")
                continue
        if region != "math":
            continue
        if k and 0 < h[k] < 0.76 * h[k - 1] and abs(lo[k, 0] - hi[k - 1, 0]) < h[k - 1]:
            delta = (y[k] - y[k - 1]) / h[k - 1]
            if abs(delta) > 0.34:
                tag.attrs.update(
                    position="superscript" if delta < 0 else "subscript",
                    base_stroke=str(tags[k - 1].stroke_ids[0]),
                )
        if len(tag.stroke_ids) == 1 and w[k] > 5 * h[k] and w[k] > 0:
            above = (x >= lo[k, 0]) & (x <= hi[k, 0]) & (hi[:, 1] < y[k])
            below = (x >= lo[k, 0]) & (x <= hi[k, 0]) & (lo[:, 1] > y[k])
            if above.any() and below.any():
                tag.attrs["position"] = "fraction-bar"
                for mask, part in [(above, "numerator"), (below, "denominator")]:
                    for j in np.flatnonzero(mask):
                        other = tags[j]
                        if (
                            other.attrs.get("recognizer") == "trocr"
                            and other.attrs.get("review") == "pending"
                        ):
                            other.attrs.update(position=part, bar_stroke=str(tag.stroke_ids[0]))
    return region
