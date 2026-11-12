"""Hand-drawn rendering of ideal line/curve geometry (`types.LineStyler`) and its fitting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from hwclone.types import PenStroke, UnitSample

DEFAULT_SCALE_MM = 2.6


def _clean(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)[:, :2]
    if len(p) < 2:
        return p
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    return p[keep]


def _arclen(p: np.ndarray) -> np.ndarray:
    if len(p) < 2:
        return np.zeros(len(p))
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def resample_path(p: np.ndarray, spacing: float, min_pts: int = 4) -> np.ndarray:
    """Uniform arc-length resample keeping both end points."""
    s = _arclen(p)
    n = max(min_pts, int(np.ceil(s[-1] / spacing)) + 1)
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], axis=1)


def _normals(p: np.ndarray) -> np.ndarray:
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return np.stack([-t[:, 1], t[:, 0]], axis=1)


@dataclass
class LineStyle:
    """Parameters of the hand-drawn line model.

    wobble: perpendicular noise with PSD ~ (1 + (f*L)^2)^(-gamma/2) (flat below 1/L, 1/f^gamma
        above; gamma=1.0 is "1/f-ish"), rms ``wobble_amp_mm``, correlation length L =
        ``wobble_corr_mm``; tapered to zero over the first/last 2 mm so ends stay near the ideal.
    overshoot: each end moves along its tangent by N(overshoot_bias_mm, overshoot_mm)
        (negative = undershoot).
    hooks: with prob ``hook_prob`` per end a small curl of size ``hook_size_mm`` turning 60-110 deg.
    breaks: long lines (kind "line", >30 mm) are split by Poisson(break_prob_per_100mm*len/100)
        pen lifts with a gap of ~``break_gap_mm``.
    speed: per segment bell profile, peak ``speed_peak_mm_s`` (reduced on short segments),
        floor ``speed_min_frac*peak`` at the ends, slowed where curvature is high.
    """

    wobble_amp_mm: float = 0.10
    wobble_corr_mm: float = 12.0
    wobble_gamma: float = 1.0
    curve_wobble_scale: float = 0.7
    overshoot_mm: float = 0.35
    overshoot_bias_mm: float = 0.0
    hook_prob: float = 0.12
    hook_size_mm: float = 0.6
    break_prob_per_100mm: float = 0.3
    break_gap_mm: float = 0.7
    speed_peak_mm_s: float = 60.0
    speed_min_frac: float = 0.2
    curvature_slowdown: float = 1.0
    spacing_mm: float = 0.25

    @classmethod
    def default(cls) -> LineStyle:
        return cls()

    # ---- (de)serialisation
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> LineStyle:
        d = json.loads(text)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path: str | Path) -> LineStyle:
        return cls.from_json(Path(path).read_text())

    # ---- noise
    def _wobble(self, n: int, rng: np.random.Generator, amp: float) -> np.ndarray:
        if n < 2 or amp <= 0:
            return np.zeros(n)
        m = int(2 ** np.ceil(np.log2(max(n, 8) * 2)))
        f = np.fft.rfftfreq(m, d=self.spacing_mm)
        shape = (1.0 + (f * self.wobble_corr_mm) ** 2) ** (-self.wobble_gamma / 4.0)  # amplitude
        shape[0] = 0.0  # zero mean
        spec = shape * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
        x = np.fft.irfft(spec, n=m)[:n]
        x -= np.linspace(x[0], x[-1], n)  # remove drift so ends are not pulled off
        sd = x.std()
        return x / sd * amp if sd > 1e-12 else np.zeros(n)

    # ---- render
    def render(
        self, path_mm: np.ndarray, *, rng: np.random.Generator, kind: str = "line"
    ) -> list[PenStroke]:
        p = _clean(path_mm)
        if len(p) < 2 or _arclen(p)[-1] < 1e-6:
            if len(p) == 0:
                return []
            pt = np.repeat(p[:1], 2, axis=0)
            return [
                PenStroke(points=pt, pressure=None, speed=np.full(2, 0.3 * self.speed_peak_mm_s))
            ]
        q = resample_path(p, self.spacing_mm)
        q = self._overshoot(q, rng)
        S = _arclen(q)
        total = S[-1]
        amp = self.wobble_amp_mm * (self.curve_wobble_scale if kind == "curve" else 1.0)
        taper_len = max(min(2.0, total / 4.0), 1e-6)
        taper = np.minimum(1.0, np.minimum(S, total - S) / taper_len)
        taper = np.sin(0.5 * np.pi * np.clip(taper, 0, 1)) ** 2
        q = q + _normals(q) * (self._wobble(len(q), rng, amp) * taper)[:, None]
        q = self._hooks(q, rng)
        S = _arclen(q)
        segs = self._split(q, S, rng, kind)
        out = []
        for seg in segs:
            if len(seg) < 2:
                continue
            out.append(PenStroke(points=seg, pressure=None, speed=self._speed(seg, rng)))
        if not out:
            out = [PenStroke(points=q, pressure=None, speed=self._speed(q, rng))]
        return out

    def _overshoot(self, q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        total = _arclen(q)[-1]
        for end in (0, 1):
            e = float(rng.normal(self.overshoot_bias_mm, self.overshoot_mm))
            e = float(np.clip(e, -0.25 * total, 3.0 * self.overshoot_mm + 1.0))
            if end == 0:
                q = q[::-1]  # work on the end of the array
            if e > 0:
                t = q[-1] - q[max(len(q) - 1 - 3, 0)]
                nt = np.linalg.norm(t)
                if nt > 1e-12:
                    k = max(1, int(np.ceil(e / self.spacing_mm)))
                    ext = q[-1] + (t / nt) * (e * np.arange(1, k + 1) / k)[:, None]
                    q = np.vstack([q, ext])
            elif e < 0:
                s = _arclen(q)
                keep = s <= s[-1] + e
                if keep.sum() >= 2:
                    last = q[keep][-1:]
                    tip = np.array(
                        [np.interp(s[-1] + e, s, q[:, 0]), np.interp(s[-1] + e, s, q[:, 1])]
                    )
                    q = (
                        np.vstack([q[keep], tip[None]])
                        if np.linalg.norm(last[0] - tip) > 1e-9
                        else q[keep]
                    )
            if end == 0:
                q = q[::-1]
        return q

    def _hooks(self, q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        for end in (0, 1):
            if rng.random() >= self.hook_prob or self.hook_size_mm <= 0:
                continue
            if end == 0:
                q = q[::-1]
            t = q[-1] - q[max(len(q) - 1 - 3, 0)]
            nt = np.linalg.norm(t)
            if nt < 1e-12:
                if end == 0:
                    q = q[::-1]
                continue
            h = np.arctan2(t[1], t[0])
            turn = np.deg2rad(rng.uniform(60, 110)) * rng.choice([-1, 1])
            size = self.hook_size_mm * rng.uniform(0.6, 1.4)
            k = 5
            pts, cur = [], q[-1].copy()
            for i in range(1, k + 1):
                a = h + turn * i / k
                cur = cur + (size / k) * np.array([np.cos(a), np.sin(a)])
                pts.append(cur.copy())
            q = np.vstack([q, np.array(pts)])
            if end == 0:
                q = q[::-1]
        return q

    def _split(self, q, S, rng, kind):
        total = S[-1]
        if kind != "line" or total < 30.0 or self.break_prob_per_100mm <= 0:
            return [q]
        nb = int(rng.poisson(self.break_prob_per_100mm * total / 100.0))
        if nb == 0:
            return [q]
        pos = np.sort(rng.uniform(0.2 * total, 0.8 * total, nb))
        cuts = []
        for b in pos:
            g = self.break_gap_mm * rng.uniform(0.5, 1.5)
            cuts.append((b - g / 2, b + g / 2))
        segs, start = [], -1.0
        for a, b in cuts:
            m = (start <= S) & (a >= S)
            if m.sum() >= 2:
                segs.append(q[m])
            start = b
        m = start <= S
        if m.sum() >= 2:
            segs.append(q[m])
        return segs or [q]

    def _speed(self, seg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(seg)
        S = _arclen(seg)
        L = max(S[-1], 1e-9)
        peak = (
            self.speed_peak_mm_s
            * (0.4 + 0.6 * min(1.0, L / 30.0))
            * float(np.exp(rng.normal(0, 0.08)))
        )
        x = S / L
        floor = float(np.clip(self.speed_min_frac, 0.01, 1.0))
        v = peak * (floor + (1 - floor) * np.sin(np.pi * x))
        if n >= 3 and self.curvature_slowdown > 0:
            hd = np.unwrap(np.arctan2(*np.diff(seg, axis=0).T[::-1]))
            ds = np.maximum(np.diff(S), 1e-9)
            curv = np.abs(np.diff(hd)) / ((ds[1:] + ds[:-1]) / 2)  # rad/mm at interior points
            curv = gaussian_filter1d(curv, 2.0) if len(curv) > 2 else curv
            c = np.concatenate([[curv[0]], curv, [curv[-1]]]) if len(curv) else np.zeros(n)
            v = v / (1.0 + self.curvature_slowdown * np.clip(c, 0, 5.0))
        return np.maximum(v, 2.0)


# =========================================================================== fitting
def _autocorr_len(r: np.ndarray, spacing: float) -> float:
    r = r - r.mean()
    if r.std() < 1e-12 or len(r) < 8:
        return float("nan")
    ac = np.correlate(r, r, mode="full")[len(r) - 1 :]
    ac = ac / ac[0]
    below = np.flatnonzero(ac < 1.0 / np.e)
    lag = below[0] if len(below) else len(r) // 2
    return float(lag * spacing)


def _stroke_speed(raw: np.ndarray, scale: float):
    if raw.shape[1] < 3:
        return None
    t = raw[:, 2]
    if not np.all(np.isfinite(t)) or len(t) < 6 or t[-1] - t[0] <= 0:
        return None
    dt = np.diff(t)
    if np.any(dt <= 0):
        return None
    v = np.linalg.norm(np.diff(raw[:, :2] * scale, axis=0), axis=1) / dt
    return gaussian_filter1d(v, 1.5) if len(v) > 3 else v


def clamp_line_style(st: LineStyle) -> LineStyle:
    """D-60: keep fitted parameters in a sane range so noisy data cannot make jagged wires."""
    d = LineStyle()
    st.wobble_amp_mm = float(np.clip(st.wobble_amp_mm, 0.0, 0.2))
    st.wobble_corr_mm = float(np.clip(st.wobble_corr_mm, 6.0, 30.0))
    st.hook_size_mm = float(np.clip(st.hook_size_mm, 0.0, 1.0))
    st.hook_prob = float(np.clip(st.hook_prob, 0.0, 0.25))
    st.overshoot_mm = float(np.clip(st.overshoot_mm, 0.0, 1.0))
    st.overshoot_bias_mm = float(np.clip(st.overshoot_bias_mm, -1.0, 1.0))
    st.break_prob_per_100mm = float(
        np.clip(st.break_prob_per_100mm, 0.0, 2 * d.break_prob_per_100mm)
    )
    return st


def fit_line_style(samples: list[UnitSample], scale_mm: float | None = None) -> LineStyle:
    """Fit a LineStyle from recorded line/curve UnitSamples (canonical units -> mm via
    ``sample.scale_mm`` or ``scale_mm`` or 2.6).  Parameters that cannot be estimated keep
    their defaults:

    - wobble amplitude / correlation length: rms and 1/e autocorrelation length of the
      perpendicular residual w.r.t. a PCA line ("line") or a Gaussian-smoothed path ("curve",
      sigma 8 mm), ends trimmed, over strokes >= 8 mm.
    - overshoot_mm: only if samples carry ``context["ideal_len_mm"]`` (std of half the length
      error); isolated strokes do not reveal the ideal end points.
    - hooks: fraction of stroke ends with a short (<3 mm) tail turning >40 deg from the body
      heading; hook size = median tail length.
    - breaks: for multi-stroke line samples, (strokes-1) per 100 mm of ink; gap = median gap
      between consecutive strokes (<= 5 mm).
    - speed: needs finite timestamps; peak = median of per-stroke 90th percentile speed,
      floor fraction from end speeds.
    """
    st = LineStyle.default()
    sp = st.spacing_mm
    amps, corrs, hook_flags, hook_sizes = [], [], [], []
    peaks, floors = [], []
    n_breaks = ink = 0.0
    gaps, len_err = [], []
    for u in samples:
        if u.unit_type not in ("line", "curve"):
            continue
        sc = u.scale_mm or scale_mm or DEFAULT_SCALE_MM
        strokes = [np.asarray(s, np.float64) for s in u.strokes if len(s) >= 2]
        for a, b in zip(strokes[:-1], strokes[1:], strict=False):
            g = float(np.linalg.norm(a[-1, :2] - b[0, :2])) * sc
            if g <= 5.0:
                gaps.append(g)
                n_breaks += 1
        for raw in strokes:
            xy = _clean(raw[:, :2] * sc)
            if len(xy) < 4:
                continue
            L = _arclen(xy)[-1]
            ink += L
            v = _stroke_speed(raw, sc)
            if v is not None and len(v) >= 6:
                pk = float(np.percentile(v, 90))
                if pk > 1:
                    peaks.append(pk)
                    k = max(1, len(v) // 10)
                    floors.append(float(np.clip((v[:k].mean() + v[-k:].mean()) / 2 / pk, 0.02, 1)))
            if L < 8.0:
                continue
            q = resample_path(xy, sp)
            if u.unit_type == "line":
                c = q.mean(0)
                _, _, vt = np.linalg.svd(q - c, full_matrices=False)
                nrm = np.array([-vt[0][1], vt[0][0]])
                res = (q - c) @ nrm
            else:
                sm = gaussian_filter1d(q, 8.0 / sp, axis=0, mode="nearest")
                res = np.einsum("ij,ij->i", q - sm, _normals(sm))
            trim = max(int(1.5 / sp), int(0.05 * len(res)))
            core = res[trim : len(res) - trim]
            if len(core) >= 16:
                amps.append(float(core.std()))
                cl = _autocorr_len(core, sp)
                if np.isfinite(cl):
                    corrs.append(cl)
            # hooks (both ends)
            for e in (q, q[::-1]):
                s_e = _arclen(e[::-1])  # distance from the end
                r = e[::-1]
                body = r[(s_e >= 5.0) & (s_e <= 12.0)]
                if len(body) < 3 or s_e[-1] < 12.0:
                    continue
                hb = body[-1] - body[0]
                ang_b = np.arctan2(hb[1], hb[0])  # heading of body going *away* from end
                tail_idx = np.flatnonzero(s_e <= 3.0)
                if len(tail_idx) < 3:
                    continue
                tl = r[tail_idx]
                th = tl[-1] - tl[0]
                ang_t = np.arctan2(th[1], th[0])
                dev = abs(np.angle(np.exp(1j * (ang_t - ang_b))))
                # body heading points away from the tip, tail also away: straight => dev ~ 0
                is_hook = dev > np.deg2rad(40)
                hook_flags.append(is_hook)
                if is_hook:
                    hook_sizes.append(float(_arclen(tl)[-1]))
        if "ideal_len_mm" in u.context and strokes:
            try:
                ideal = float(u.context["ideal_len_mm"])
                allp = np.concatenate([s[:, :2] for s in strokes]) * sc
                len_err.append((float(np.linalg.norm(allp[-1] - allp[0])) - ideal) / 2)
            except (TypeError, ValueError):
                pass

    if amps:
        st.wobble_amp_mm = float(np.clip(np.median(amps), 0.005, 2.0))
    if corrs:
        st.wobble_corr_mm = float(np.clip(np.median(corrs), 1.0, 60.0))
    if len(len_err) >= 3:
        st.overshoot_mm = float(np.clip(np.std(len_err), 0.02, 3.0))
        st.overshoot_bias_mm = float(np.clip(np.mean(len_err), -2.0, 2.0))
    if len(hook_flags) >= 6:
        st.hook_prob = float(np.mean(hook_flags))
        if hook_sizes:
            st.hook_size_mm = float(np.clip(np.median(hook_sizes), 0.2, 3.0))
    if ink > 100.0:
        st.break_prob_per_100mm = float(n_breaks / ink * 100.0)
        if gaps:
            st.break_gap_mm = float(np.clip(np.median(gaps), 0.1, 5.0))
    if peaks:
        st.speed_peak_mm_s = float(np.clip(np.median(peaks), 5.0, 300.0))
        st.speed_min_frac = float(np.clip(np.median(floors), 0.02, 1.0))
    return clamp_line_style(st)
