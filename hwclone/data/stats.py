"""Writer style statistics from recordings (feeds layout/realize realism)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import fields

import numpy as np

from hwclone.data.clean import clean_sample
from hwclone.data.gates import allow_full_sample
from hwclone.data.lines import split_lines, word_groups
from hwclone.data.normalize import (
    estimate_baseline_and_xheight,
    estimate_slant,
)
from hwclone.schema import Export
from hwclone.types import StyleStats

TEXT_KINDS = ("prose", "free")


class _Acc:
    def __init__(self) -> None:
        self.n = 0
        self.speeds: list[float] = []
        self.xh: list[float] = []
        self.slants: list[float] = []
        self.tilts: list[float] = []
        self.drifts: list[float] = []
        self.gaps: list[float] = []
        self.spacing: list[float] = []
        self.lifts: list[float] = []
        self.pressure: list[float] = []

    def merge(self, o: _Acc) -> None:
        for k in ("speeds", "xh", "slants", "tilts", "drifts", "gaps", "spacing", "lifts"):
            getattr(self, k).extend(getattr(o, k))

    def result(self) -> dict[str, float]:
        """Overrides for every statistic that has data."""
        r: dict[str, float] = {}
        if self.speeds:
            r["pen_speed_mm_s"] = float(np.median(self.speeds))
            r["pen_speed_std_mm_s"] = float(np.std(self.speeds))
        if self.xh:
            r["x_height_mm"] = float(np.median(self.xh))
        if self.slants:
            r["slant_rad_mean"] = float(np.mean(self.slants))
            if len(self.slants) > 1:
                r["slant_rad_std"] = float(np.std(self.slants))
        if len(self.tilts) > 1:
            r["baseline_tilt_rad_std"] = float(np.std(self.tilts))
        if self.drifts:
            r["baseline_drift_mm_std"] = float(np.mean(self.drifts))
        if self.gaps:
            r["word_gap_mm"] = float(np.mean(self.gaps))
            if len(self.gaps) > 1:
                r["word_gap_std_mm"] = float(np.std(self.gaps))
        if self.spacing:
            r["line_spacing_mm"] = float(np.median(self.spacing))
        if self.lifts:
            r["pen_lift_s"] = float(np.median(self.lifts))
        return r


def _path_len(s: np.ndarray) -> float:
    return float(np.hypot(*np.diff(s[:, :2], axis=0).T).sum()) if len(s) > 1 else 0.0


def _speeds_and_lifts(strokes: list[np.ndarray], xh: float, acc: _Acc) -> None:
    for s in strokes:
        if len(s) < 3 or np.isnan(s[:, 2]).any():
            continue
        dur = float(s[-1, 2] - s[0, 2])
        ln = _path_len(s)
        if dur > 0.03 and ln > 1.0:
            acc.speeds.append(ln / dur)
    for a, b in zip(strokes[:-1], strokes[1:], strict=True):
        ta, tb = a[-1, 2], b[0, 2]
        if np.isnan(ta) or np.isnan(tb):
            continue
        d = float(np.hypot(*(b[0, :2] - a[-1, :2])))
        if 0 < tb - ta < 1.0 and d < 1.5 * xh:
            acc.lifts.append(float(tb - ta))


def _flip(ss: list[np.ndarray]) -> list[np.ndarray]:
    out = []
    for s in ss:
        t = s.copy()
        t[:, 1] = -t[:, 1]
        out.append(t)
    return out


def _line_stats(line: list[np.ndarray], acc: _Acc) -> tuple[float, float] | None:
    """Accumulate per-line stats; returns ``(baseline_y_mm_down, xh_mm)`` or None."""
    if sum(len(s) for s in line) < 12:
        return None
    up = _flip(line)
    base_up, xh = estimate_baseline_and_xheight(up)
    acc.xh.append(xh)
    _speeds_and_lifts(line, xh, acc)
    words = word_groups(line, xh)
    cx, by = [], []
    for w in words:
        ws = [up[i] for i in w]
        if sum(_path_len(s) for s in ws) < 4 * xh:
            continue
        acc.slants.append(estimate_slant(ws))
        b, _ = estimate_baseline_and_xheight(ws)
        cx.append(float(np.mean([s[:, 0].mean() for s in ws])))
        by.append(b)
    for a, b in zip(words[:-1], words[1:], strict=True):
        ga = max(float(line[i][:, 0].max()) for i in a)
        gb = min(float(line[i][:, 0].min()) for i in b)
        if gb - ga > 0:
            acc.gaps.append(gb - ga)
    if len(cx) >= 3:
        slope, icpt = np.polyfit(cx, by, 1)
        resid = np.asarray(by) - (slope * np.asarray(cx) + icpt)
        acc.tilts.append(float(np.arctan(slope)))
        acc.drifts.append(float(np.std(resid)))
    return -base_up, xh


def compute_style_stats(exports: Iterable[Export]) -> StyleStats:
    """Aggregate :class:`StyleStats` over all ok samples (text samples drive line statistics).

    Pen speed / pen-lift come from every kind of sample; x-height, slant (per word), baseline
    drift & tilt, word gaps and line spacing come from prose/free lines. ``per_mode`` holds the
    same statistics computed per session writing mode. Missing statistics keep their defaults.
    """
    total = _Acc()
    modes: dict[str, _Acc] = defaultdict(_Acc)
    has_pressure = False
    for exp in exports:
        for session in exp.sessions:
            for sample in session.samples:
                if not allow_full_sample(sample):
                    continue
                strokes = clean_sample(sample, session)
                if not strokes:
                    continue
                for acc in (total, modes[session.mode]):
                    acc.n += 1
                for st in sample.strokes:
                    if st.pressure_reported and st.points:
                        p = [q[3] for q in st.points]
                        has_pressure = True
                        total.pressure.extend(p)
                        modes[session.mode].pressure.extend(p)
                tmp = _Acc()
                if sample.kind in TEXT_KINDS:
                    bases = []
                    for ln in split_lines(strokes):
                        r = _line_stats(ln, tmp)
                        if r:
                            bases.append(r[0])
                    if len(bases) >= 2:
                        tmp.spacing.extend(float(x) for x in np.diff(sorted(bases)))
                else:
                    _speeds_and_lifts(strokes, 2.6, tmp)
                total.merge(tmp)
                modes[session.mode].merge(tmp)
    out = StyleStats()
    if total.n == 0:
        return out
    out.n_samples = total.n
    for k, v in total.result().items():
        setattr(out, k, v)
    if has_pressure and total.pressure:
        out.has_pressure = True
        out.pressure_mean = float(np.mean(total.pressure))
        out.pressure_std = float(np.std(total.pressure))
    base = {f.name for f in fields(StyleStats)}
    for mode, acc in modes.items():
        res = {k: v for k, v in acc.result().items() if k in base}
        if res:
            out.per_mode[mode] = res
    return out
