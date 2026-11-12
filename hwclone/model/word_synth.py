"""WordSynth implementations: the learned model wrapper and the Hershey fallback."""

from __future__ import annotations

import numpy as np

from hwclone.model.synthesis import SynthesisModel
from hwclone.types import LineSample, ModeT


class SynthesisFailed(RuntimeError):
    """Raised when no plausible strokes could be produced (caller falls back to Hershey)."""


def offsets_to_strokes_xy(offsets: np.ndarray) -> list[np.ndarray]:
    """Integrate (T,3) offsets into canonical (N,4) strokes [x, y, NaN, NaN] split at eos."""
    off = np.asarray(offsets, dtype=np.float64)
    if len(off) == 0:
        return []
    pos = np.cumsum(off[:, :2], axis=0)
    ends = np.flatnonzero(off[:, 2] > 0.5)
    bounds = [0, *(int(e) + 1 for e in ends)]
    if bounds[-1] != len(off):
        bounds.append(len(off))
    out = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=False):
        if b > a:
            s = np.full((b - a, 4), np.nan)
            s[:, :2] = pos[a:b]
            out.append(s)
    return out


def _mean_turn(strokes: list[np.ndarray]) -> float:
    """Mean absolute turning angle (rad) between consecutive non-degenerate segments."""
    turns: list[np.ndarray] = []
    for s in strokes:
        d = np.diff(np.asarray(s)[:, :2], axis=0)
        d = d[np.hypot(d[:, 0], d[:, 1]) > 1e-6]
        if len(d) < 2:
            continue
        a = np.arctan2(d[:, 1], d[:, 0])
        turns.append(np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi))
    return float(np.concatenate(turns).mean()) if turns else 0.0


def looks_plausible(strokes: list[np.ndarray], text: str) -> bool:
    """Garbage detector. Canonical units (x-height = 1).

    Rejects: empty / non-finite ink, ink width outside [0.12, 3.0]*n_chars(+1), ink height > 6
    (a runaway scribble), > 4 strokes per char, mean turning angle > 1 rad (random-walk
    jitter), and total ink extent < 0.05 (nothing visible).
    """
    n = len(text.strip())
    if n == 0:
        return True
    if not strokes:
        return False
    pts = np.concatenate([np.asarray(s)[:, :2] for s in strokes])
    if len(pts) < 2 or not np.all(np.isfinite(pts)):
        return False
    w = float(np.ptp(pts[:, 0]))
    h = float(np.ptp(pts[:, 1]))
    if max(w, h) < 0.05:
        return False
    if h > 6.0:
        return False
    # random-walk scribble (untrained model): many tiny strokes and jagged direction changes
    if len(strokes) > 4 * n + 2 or _mean_turn(strokes) > 1.0:
        return False
    return 0.12 * n <= w <= 3.0 * n + 1.0 or (n == 1 and w <= 4.0)


class ModelWordSynth:
    """`types.WordSynth` backed by a SynthesisModel.

    Time/pressure columns are NaN (the net does not model absolute time; realize derives
    speed from StyleStats). Output is shifted so min x = 0 and the baseline (15th percentile of
    y, which ignores descenders) sits at y = 0. Optionally primed with stored user lines of the
    requested mode (`primers`).
    """

    def __init__(
        self,
        model: SynthesisModel,
        primers: list[LineSample] | None = None,
        tries: int = 3,
        max_prime_points: int = 400,
    ):
        self.model = model
        self.primers = [p for p in (primers or []) if len(p.offsets)]
        self.tries = tries
        self.max_prime_points = max_prime_points

    def _pick_primer(self, mode: ModeT, rng: np.random.Generator) -> LineSample | None:
        cands = [
            p for p in self.primers if p.mode == mode and len(p.offsets) <= self.max_prime_points
        ]
        cands = cands or [p for p in self.primers if len(p.offsets) <= self.max_prime_points]
        return cands[int(rng.integers(len(cands)))] if cands else None

    def generate(
        self, text: str, *, mode: ModeT = "normal", bias: float = 0.6, rng: np.random.Generator
    ) -> list[np.ndarray]:
        for _ in range(self.tries):
            seed = int(rng.integers(0, 2**31 - 1))
            primer = self._pick_primer(mode, rng)
            off, _ = self.model.sample(text, mode=mode, bias=bias, prime=primer, seed=seed)
            strokes = offsets_to_strokes_xy(off)
            if looks_plausible(strokes, text):
                pts = np.concatenate([s[:, :2] for s in strokes])
                dx = -pts[:, 0].min()
                dy = -float(np.percentile(pts[:, 1], 15))
                for s in strokes:
                    s[:, 0] += dx
                    s[:, 1] += dy
                return strokes
        raise SynthesisFailed(f"no plausible output for {text!r} after {self.tries} tries")


class HersheyWordSynth:
    """Fallback: Hershey single-stroke font (hwclone.synth.hershey) + smooth jitter.

    ``jitter`` is the amplitude (x-height units) of low-frequency noise; "neat" uses half,
    "rushed" 1.6x plus a slight extra slant.
    """

    def __init__(self, jitter: float = 0.03, font_name: str = "futural", font=None):
        self.jitter = jitter
        self._font = font
        self.font_name = font_name

    @property
    def font(self):
        if self._font is None:
            from hwclone.synth.hershey import HersheyFont  # lazy

            self._font = HersheyFont(self.font_name)
        return self._font

    def generate(
        self, text: str, *, mode: ModeT = "normal", bias: float = 0.6, rng: np.random.Generator
    ) -> list[np.ndarray]:
        k = {"neat": 0.5, "normal": 1.0, "rushed": 1.6}.get(mode, 1.0)
        amp = self.jitter * k
        shear = rng.normal(0.0, 0.02) + (0.08 if mode == "rushed" else 0.0)
        out = []
        for s in self.font.text_strokes(text):
            s = np.asarray(s, dtype=np.float64)[:, :2]
            n = len(s)
            xy = s.copy()
            if amp > 0 and n > 1:
                ph = rng.uniform(0, 2 * np.pi, (2, 2))
                tt = np.linspace(0, 1, n)
                for a in range(2):
                    xy[:, a] += (
                        amp
                        * (
                            np.sin(2 * np.pi * tt + ph[a, 0])
                            + 0.5 * np.sin(4 * np.pi * tt + ph[a, 1])
                        )
                        / 1.5
                    )
                xy += rng.normal(0, amp * 0.3, 2)  # per-stroke offset
            xy[:, 0] += shear * xy[:, 1]
            arr = np.full((n, 4), np.nan)
            arr[:, :2] = xy
            out.append(arr)
        return out
