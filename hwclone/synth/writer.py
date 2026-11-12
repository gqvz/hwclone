# ruff: noqa: E501
"""Synthetic handwriting-like pen input in capture pixel space (y down).

``SyntheticWriter`` turns Hershey single-stroke glyphs into timed pointer-event-like strokes:
per-writer slant, wobble, per-glyph scale/rotation jitter, baseline drift, contextual variants,
random letter joins, corner-aware speed profiles with realistic sampling jitter, and pen-lift gaps.
It also draws simple diagram primitives and (approximate) math expressions with per-symbol tags.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import shapes
from .hershey import HersheyFont

LOWER = set("abcdefghijklmnopqrstuvwxyz")
JOINABLE = set("abcdefghimnoprsuvwxyz")  # letters that can be joined from/to their neighbour
ENTRY_LETTERS = set("acdegoqs")
BINARY_OPS = set("+−=×±∓≠≤≥≈<>→⇒∈∝÷∼≡")
FUNC_NAMES = {"sin", "cos", "tan", "log", "ln", "exp", "lim", "max", "min"}

MODE_FACTORS = {
    # speed, jitter, join prob, extra slant
    "neat": (0.8, 0.55, 0.12, -0.02),
    "normal": (1.0, 1.0, 0.28, 0.0),
    "rushed": (1.35, 1.6, 0.5, 0.05),
}


# --------------------------------------------------------------------- data classes
@dataclass
class PxStroke:
    xy: np.ndarray  # (N,2) px
    t_ms: np.ndarray  # (N,) ms from sample start
    pressure: np.ndarray  # (N,)
    pointer: str = "touch"
    contact_w: float | None = None
    contact_h: float | None = None
    palm: bool = False


@dataclass
class GlyphSpan:
    char: str
    first: int  # first stroke index (sample level); -1 if the glyph has no ink
    last: int
    x0: float
    x1: float


@dataclass
class TagSpec:
    unit_type: str
    identity: str
    stroke_ids: list[int]
    attrs: dict[str, str] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _vocab() -> dict:
    root = Path(os.environ.get("HWCLONE_SHARED", Path(__file__).resolve().parents[2] / "shared"))
    return json.loads((root / "vocab.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def vocab_symbol_ids() -> set[str]:
    return {s["id"] for s in _vocab()["symbols"]}


@lru_cache(maxsize=1)
def latex_to_symbol() -> dict[str, str]:
    out = {}
    for s in _vocab()["symbols"]:
        if s["latex"].startswith("\\") and re.fullmatch(r"\\[A-Za-z]+", s["latex"]):
            out.setdefault(s["latex"], s["id"])
    out.update({"\\cdot": "⋅", "\\ldots": "…", "\\to": "→", "\\mu": "μ"})
    return out


def _smooth_noise(rng: np.random.Generator, length: float, spacing: float, n: int, s: np.ndarray):
    k = max(int(length / spacing) + 2, 2)
    knots = rng.normal(size=k)
    return np.interp(s, np.linspace(0, length, k), knots)


# --------------------------------------------------------------------- the writer
class SyntheticWriter:
    def __init__(
        self,
        seed: int = 0,
        slant_rad: float = 0.12,
        size_mm: float = 4.0,
        speed_mm_s: float = 45.0,
        jitter: float = 1.0,
        *,
        px_per_mm: float = 3.9,
        hz: float | None = None,
        join_prob: float | None = None,
        mode: str = "normal",
        real_pressure: bool = False,
        pointer_type: str = "touch",
        font: str = "futural",
    ) -> None:
        sp, jt, jn, sl = MODE_FACTORS.get(mode, MODE_FACTORS["normal"])
        self.rng = np.random.default_rng(seed)
        self.px_per_mm = px_per_mm
        self.size_px = size_mm * px_per_mm
        self.speed_px_s = speed_mm_s * sp * px_per_mm
        self.jitter = jitter * jt
        self.slant = slant_rad + sl
        self.join_prob = jn if join_prob is None else join_prob
        self.hz = float(hz if hz is not None else self.rng.uniform(60, 120))
        self.real_pressure = real_pressure
        self.pointer_type = pointer_type
        self.mode = mode
        self.font = HersheyFont(font)
        self.contact = float(self.rng.uniform(5.5, 8.0))
        self.strokes: list[PxStroke] = []
        self.t_ms = 0.0
        self._line: dict | None = None
        self._speed_scale = 1.0
        self.begin_sample()

    # ------------------------------------------------------------------ timing
    def begin_sample(self, start_delay_ms: float | None = None) -> None:
        self.strokes = []
        self.t_ms = float(self.rng.uniform(400, 1400) if start_delay_ms is None else start_delay_ms)
        self._line = None

    def lift(self, kind: str = "glyph") -> None:
        med = {"stroke": 70.0, "glyph": 95.0, "word": 230.0, "line": 650.0, "unit": 420.0}[kind]
        med /= max(0.6, min(1.6, self.speed_px_s / (45.0 * self.px_per_mm)))
        gap = float(self.rng.lognormal(np.log(med), 0.35))
        if self.rng.random() < 0.02:
            gap += float(self.rng.uniform(300, 900))  # hesitation
        self.t_ms += min(gap, 3000.0)

    # ------------------------------------------------------------------ stroke emission
    def emit_path(
        self,
        path: np.ndarray,
        *,
        speed_scale: float = 1.0,
        wobble_px: float | None = None,
    ) -> int:
        """Resample an ideal polyline into timed points; append and return the stroke index."""
        rng = self.rng
        path = np.asarray(path, float).reshape(-1, 2)
        if len(path) == 1:
            path = np.vstack([path, path + [0.4, 0.2]])
        seg = np.hypot(*np.diff(path, axis=0).T)
        L = float(seg.sum())
        if L < 0.3:
            path = np.vstack([path[0], path[0] + [0.4, 0.2]])
            seg = np.hypot(*np.diff(path, axis=0).T)
            L = float(seg.sum())
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        step = 0.5
        n_d = max(int(L / step) + 1, 3)
        s_d = np.linspace(0, L, n_d)
        dense = np.stack([np.interp(s_d, cum, path[:, 0]), np.interp(s_d, cum, path[:, 1])], axis=1)

        # wobble: smooth perpendicular displacement
        wob = 0.03 * self.size_px * self.jitter if wobble_px is None else wobble_px
        tang = np.gradient(dense, axis=0)
        tn = np.hypot(*tang.T)
        tn[tn == 0] = 1.0
        normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1) / tn[:, None]
        noise = _smooth_noise(rng, L, 9.0, n_d, s_d) * wob
        fade = np.minimum(1.0, np.minimum(s_d, L - s_d) / max(2.0, 0.15 * L))
        dense = dense + normal * (noise * fade)[:, None]

        # speed profile
        ang = np.unwrap(np.arctan2(tang[:, 1], tang[:, 0]))
        dth = np.abs(np.gradient(ang))
        win = np.ones(5) / 5
        curv = np.convolve(np.pad(dth, 2, mode="edge"), win, mode="valid") / step  # rad/px
        kappa = curv * self.size_px
        curv_f = np.clip(1.0 / (1.0 + 0.12 * kappa), 0.25, 1.0)
        ramp_d = np.minimum(s_d, L - s_d) / max(3.0, 0.45 * self.size_px)
        ramp = 0.4 + 0.6 * np.clip(ramp_d, 0, 1) ** 0.7
        sp_noise = np.exp(0.12 * self.jitter * _smooth_noise(rng, L, 25.0, n_d, s_d))
        v = self.speed_px_s * self._speed_scale * speed_scale * curv_f * ramp * sp_noise
        v = np.maximum(v, 8.0)
        dt_nodes = step / v[1:]
        T = np.concatenate([[0.0], np.cumsum(dt_nodes)])  # seconds
        total = float(T[-1])

        base_dt = 1.0 / self.hz
        n_est = int(total / base_dt * 1.3) + 3
        dts = np.clip(base_dt * (1 + 0.08 * rng.normal(size=n_est)), 0.5 * base_dt, 1.6 * base_dt)
        ts = np.concatenate([[0.0], np.cumsum(dts)])
        ts = ts[ts < total]
        ts = np.concatenate([ts, [total]]) if len(ts) < 2 or total - ts[-1] > 1e-4 else ts
        if len(ts) < 2:
            ts = np.array([0.0, max(total, 0.01)])
        s_k = np.interp(ts, T, s_d)
        pts = np.stack([np.interp(s_k, s_d, dense[:, 0]), np.interp(s_k, s_d, dense[:, 1])], axis=1)
        pts = pts + rng.normal(0, 0.12, pts.shape)
        pts = np.round(pts, 2)
        t_ms = np.round(self.t_ms + ts * 1000.0, 2)
        # strictly non-decreasing timestamps
        t_ms = np.maximum.accumulate(t_ms)

        if self.real_pressure:
            u = np.interp(s_k, s_d, s_d / L)
            base = 0.55 + 0.1 * rng.normal()
            p = base * (0.5 + 0.5 * np.sin(np.pi * np.clip(u, 0.02, 0.98)) ** 0.5)
            p = p * (0.8 + 0.2 * np.interp(s_k, s_d, curv_f))
            p = np.clip(p + rng.normal(0, 0.02, len(p)), 0.05, 1.0)
            p = np.round(p, 3)
        else:
            p = np.full(len(pts), 0.5)

        cw = ch = None
        if self.pointer_type == "touch":
            cw = round(max(2.0, self.contact + float(rng.normal(0, 0.6))), 2)
            ch = round(max(2.0, self.contact + float(rng.normal(0, 0.6))), 2)
        self.strokes.append(PxStroke(pts, t_ms, p, self.pointer_type, cw, ch))
        self.t_ms = float(t_ms[-1])
        return len(self.strokes) - 1

    def add_palm(self, cx: float, cy: float) -> int:
        """A large-contact touch blob (should be rejected by palm rejection)."""
        rng = self.rng
        n = int(rng.integers(8, 20))
        ang = rng.uniform(-0.5, 0.5)
        L = rng.uniform(20, 70)
        s = np.linspace(0, 1, n)
        xy = np.stack([cx + L * s * np.cos(ang), cy + L * s * np.sin(ang)], axis=1)
        xy += rng.normal(0, 0.8, xy.shape)
        dt = rng.uniform(8, 17, n).cumsum()
        t = np.round(self.t_ms + dt - dt[0], 2)
        w = round(float(rng.uniform(55, 95)), 1)
        h = round(float(rng.uniform(55, 95)), 1)
        self.strokes.append(PxStroke(np.round(xy, 2), t, np.full(n, 0.5), "touch", w, h, palm=True))
        self.t_ms = float(t[-1]) + float(rng.uniform(60, 200))
        return len(self.strokes) - 1

    # ------------------------------------------------------------------ baseline model
    def begin_line(self, x0: float, baseline_y: float, width: float = 1000.0) -> None:
        rng = self.rng
        j = self.jitter
        nk = max(int(width / 90) + 2, 3)
        self._line = {
            "x0": x0,
            "y0": baseline_y,
            "tilt": float(rng.normal(0, 0.006 * j)),
            "knots_x": np.linspace(x0, x0 + width, nk),
            "knots_y": np.cumsum(rng.normal(0, 0.05 * self.size_px * j * 0.5, nk)),
            "wob_a": 0.05 * self.size_px * j,
            "wob_f": float(rng.uniform(0.004, 0.012)),
            "wob_p": float(rng.uniform(0, 2 * np.pi)),
        }

    def _baseline(self, x: float) -> float:
        ln = self._line
        if ln is None:
            return 0.0
        drift = float(np.interp(x, ln["knots_x"], ln["knots_y"]))
        drift -= float(ln["knots_y"][0])
        return (
            ln["y0"]
            + ln["tilt"] * (x - ln["x0"])
            + drift
            + ln["wob_a"] * np.sin(2 * np.pi * ln["wob_f"] * (x - ln["x0"]) + ln["wob_p"])
        )

    # ------------------------------------------------------------------ glyph handling
    def glyph_canonical(self, ch: str) -> tuple[list[np.ndarray], float] | None:
        if self.font.has(ch) and ch != " ":
            return self.font.glyph(ch), self.font.advance(ch)
        pg = shapes.procedural_glyph(ch)
        if pg is not None:
            return pg
        return None

    def has_glyph(self, ch: str) -> bool:
        return ch == " " or self.glyph_canonical(ch) is not None

    def _variant(self, ch: str, prev: str | None, nxt: str | None, word_end: bool):
        """Canonical strokes with contextual entry/exit tweaks and dot displacement."""
        g = self.glyph_canonical(ch)
        if g is None:
            return [], 0.6
        strokes, adv = g
        rng = self.rng
        j = self.jitter
        strokes = [s.copy() for s in strokes]
        if not strokes or ch not in LOWER:
            return strokes, adv
        # i / j dots wander
        if ch in "ij" and len(strokes) > 1:
            for k, s in enumerate(strokes):
                if np.ptp(s[:, 1]) < 0.3 and s[:, 1].mean() > 1.0:
                    s += [rng.normal(0.1 * j, 0.08 * j), rng.normal(0.05, 0.08 * j)]
                    strokes[k] = s
        # exit flick (towards the next letter), more likely at word end / before round letters
        p_exit = 0.55 if word_end else (0.35 if nxt and nxt in "aceogdqs" else 0.18)
        if rng.random() < p_exit:
            last = strokes[-1]
            if len(last) >= 2:
                d = last[-1] - last[-2]
                n = np.hypot(*d)
                if n > 1e-6:
                    d = d / n
                    d[1] = np.clip(d[1], -0.3, 0.9)
                    d[0] = max(d[0], 0.4)
                    ln = rng.uniform(0.12, 0.3) * (1.4 if word_end else 1.0)
                    e = last[-1]
                    strokes[-1] = np.vstack(
                        [last, e + d * ln * 0.5 + [0, 0.02], e + d * ln + [0, 0.08 * ln]]
                    )
        # entry lead-in before round letters following another letter
        if prev and prev in LOWER and ch in ENTRY_LETTERS and rng.random() < 0.4:
            first = strokes[0]
            b = first[0]
            strokes[0] = np.vstack(
                [[b[0] - rng.uniform(0.15, 0.3), b[1] - rng.uniform(0.0, 0.15)], first]
            )
        return strokes, adv

    def _place(self, strokes, x, base_y, scale, slant, rot):
        c, s = np.cos(rot), np.sin(rot)
        out = []
        for st in strokes:
            X = scale * (st[:, 0] + slant * st[:, 1])
            Y = -scale * st[:, 1]
            Xr = X * c - Y * s
            Yr = X * s + Y * c
            out.append(np.stack([x + Xr, base_y + Yr], axis=1))
        return out

    # ------------------------------------------------------------------ text
    def write_glyph(
        self, ch: str, x: float, baseline_y: float, scale: float = 1.0, *, jitter_scale: float = 1.0
    ) -> tuple[list[int], float]:
        """Write one glyph at an explicit position (no joins). Returns (stroke ids, advance px)."""
        rng = self.rng
        j = self.jitter * jitter_scale
        strokes, adv = self._variant(ch, None, None, False)
        sc = self.size_px * scale * (1 + rng.normal(0, 0.04 * j))
        sl = self.slant + rng.normal(0, 0.02 * j)
        rot = rng.normal(0, 0.02 * j)
        paths = self._place(
            strokes, x, baseline_y + rng.normal(0, 0.02 * self.size_px * j), sc, sl, rot
        )
        ids = []
        for k, p in enumerate(paths):
            if k:
                self.lift("stroke")
            ids.append(self.emit_path(p))
        return ids, adv * sc

    def write_word(
        self, word: str, x: float, *, scale: float = 1.0
    ) -> tuple[list[GlyphSpan], float]:
        rng = self.rng
        j = self.jitter
        word_slant = self.slant + rng.normal(0, 0.03 * j)
        cursor = x
        glyphs: list[dict] = []
        for i, ch in enumerate(word):
            prev = word[i - 1] if i else None
            nxt = word[i + 1] if i + 1 < len(word) else None
            if not self.has_glyph(ch):
                cursor += 0.6 * self.size_px * scale
                continue
            strokes, adv = self._variant(ch, prev, nxt, i == len(word) - 1)
            sc = self.size_px * scale * (1 + rng.normal(0, 0.05 * j))
            sl = word_slant + rng.normal(0, 0.025 * j)
            rot = rng.normal(0, 0.025 * j)
            by = self._baseline(cursor) + rng.normal(0, 0.04 * self.size_px * j)
            paths = self._place(strokes, cursor, by, sc, sl, rot)
            glyphs.append({"ch": ch, "paths": paths, "x0": cursor, "x1": cursor + adv * sc})
            cursor += adv * sc * (1 + rng.normal(-0.02, 0.04 * j))

        # joins between adjacent lowercase letters
        for a, b in zip(glyphs, glyphs[1:], strict=False):
            if (
                a["ch"] in JOINABLE
                and b["ch"] in JOINABLE
                and a["paths"]
                and b["paths"]
                and rng.random() < self.join_prob
            ):
                e = a["paths"][-1][-1]
                s0 = b["paths"][0][0]
                gap = float(np.hypot(*(s0 - e)))
                if gap < 0.9 * self.size_px:
                    d0 = (
                        a["paths"][-1][-1] - a["paths"][-1][-2]
                        if len(a["paths"][-1]) > 1
                        else np.array([1.0, 0])
                    )
                    n0 = np.hypot(*d0) or 1.0
                    c1 = e + d0 / n0 * gap * 0.35
                    c2 = s0 - np.array([gap * 0.35, 0.0])
                    t = np.linspace(0, 1, 7)[1:-1, None]
                    bez = (
                        (1 - t) ** 3 * e
                        + 3 * (1 - t) ** 2 * t * c1
                        + 3 * (1 - t) * t**2 * c2
                        + t**3 * s0
                    )
                    a["paths"][-1] = np.vstack([a["paths"][-1], bez, b["paths"][0]])
                    a["join_next"] = True
                    b["paths"] = b["paths"][1:]
                    b["joined_prev"] = True

        spans: list[GlyphSpan] = []
        for gi, g in enumerate(glyphs):
            first = last = -1
            for k, p in enumerate(g["paths"]):
                if k:
                    self.lift("stroke")
                idx = self.emit_path(p)
                first = idx if first < 0 else first
                last = idx
            if gi + 1 < len(glyphs) and not g.get("join_next"):
                self.lift("glyph")
            elif g.get("join_next"):
                self.t_ms += float(rng.uniform(3, 15))
            spans.append(GlyphSpan(g["ch"], first, last, g["x0"], g["x1"]))
        return spans, cursor

    def write_text(
        self, text: str, x: float, baseline_y: float, *, scale: float = 1.0, width: float = 1000.0
    ) -> list[GlyphSpan]:
        """Write one line of text starting at (x, baseline_y). Returns per-glyph spans."""
        rng = self.rng
        self.begin_line(x, baseline_y, width)
        spans: list[GlyphSpan] = []
        cursor = x
        words = text.split(" ")
        for wi, word in enumerate(words):
            if word:
                sp, cursor = self.write_word(word, cursor, scale=scale)
                spans += sp
            if wi + 1 < len(words):
                gap = (
                    self.font.advance(" ")
                    * self.size_px
                    * scale
                    * (1 + rng.normal(0.1, 0.18 * self.jitter))
                )
                cursor += max(gap, 0.3 * self.size_px)
                self.lift("word")
        return spans

    # ------------------------------------------------------------------ diagram primitives
    def draw_polyline(
        self, pts, *, speed_scale: float = 1.3, wobble_px: float | None = None
    ) -> int:
        return self.emit_path(np.asarray(pts, float), speed_scale=speed_scale, wobble_px=wobble_px)

    def draw_wire(self, p0, p1) -> int:
        d = float(np.hypot(*(np.asarray(p1, float) - np.asarray(p0, float))))
        return self.draw_polyline([p0, p1], wobble_px=min(0.9, 0.004 * d + 0.25) * self.jitter)

    def draw_component(self, kind: str, p0, p1) -> list[int]:
        """Draw a two-terminal component between p0 and p1 (long gaps are filled by leads)."""
        fn = shapes.TWO_TERMINAL.get(kind)
        if fn is None:
            raise ValueError(f"no drawing for component {kind!r}")
        p0 = np.asarray(p0, float)
        p1 = np.asarray(p1, float)
        L = float(np.hypot(*(p1 - p0)))
        body = min(L, 5.5 * self.size_px)
        u = (p1 - p0) / max(L, 1e-9)
        b0 = p0 + u * (L - body) / 2
        b1 = p1 - u * (L - body) / 2
        strokes = fn(b0, b1)
        if body < L - 1e-6:
            strokes[0] = np.vstack([p0, strokes[0]])
            d_end = [float(np.hypot(*(st[-1] - b1))) for st in strokes]
            k = int(np.argmin(d_end))
            strokes[k] = np.vstack([strokes[k], p1])
        ids = []
        for k, pts in enumerate(strokes):
            if k:
                self.lift("stroke")
            ids.append(self.draw_polyline(pts, speed_scale=1.0, wobble_px=0.5 * self.jitter))
        return ids

    def draw_ground(self, p, size: float) -> list[int]:
        ids = []
        for k, pts in enumerate(shapes.ground(p, size)):
            if k:
                self.lift("stroke")
            ids.append(self.draw_polyline(pts, speed_scale=1.0, wobble_px=0.4 * self.jitter))
        return ids

    def draw_junction(self, p) -> int:
        return self.emit_path(
            shapes.junction(p, 2.5 + self.rng.uniform(0, 1.0)), speed_scale=0.5, wobble_px=0.2
        )

    # ------------------------------------------------------------------ math
    def write_math(
        self, latex: str, x: float, baseline_y: float, *, display: bool = False
    ) -> tuple[float, list[TagSpec]]:
        items, width = _MathLayout(latex).run()
        size = self.size_px
        tags: list[TagSpec] = []
        syms = vocab_symbol_ids()
        self.begin_line(x, baseline_y, width * size + 10)
        self._line["tilt"] = 0.0  # keep math level
        for it in items:
            X = x + it["x"] * size
            Y = baseline_y - it["y"] * size
            ctx = it["ctx"] if it["ctx"] != "normal" else ("display" if display else "inline")
            if it["kind"] == "bar":
                x1 = x + it["x1"] * size
                idx = self.draw_polyline([[X, Y], [x1, Y + self.rng.normal(0, 0.5)]], wobble_px=0.5)
                tags.append(TagSpec("line", it["identity"], [idx], {"orientation": "h"}))
            else:
                ch = it["ch"]
                ids, _ = self.write_glyph(ch, X, Y, it["scale"] * (1.3 if ch in "∫∑∏" else 1.0))
                if not ids:
                    continue
                utype = "symbol" if ch in syms else "char"
                tags.append(TagSpec(utype, ch, ids, {"context": ctx}))
            self.lift("glyph")
        return x + width * size, tags


# --------------------------------------------------------------------- math layout
class _MathLayout:
    """Tiny LaTeX subset -> positioned glyph items (x-height units, y up from baseline)."""

    TOKEN = re.compile(r"\\[A-Za-z]+|\\.|\s+|.", re.S)

    def __init__(self, latex: str) -> None:
        self.toks = [t for t in self.TOKEN.findall(latex)]

    def run(self) -> tuple[list[dict], float]:
        items, w, _ = self.seq(0, 1.0, "normal", False)
        return items, w

    # advance of one glyph at unit scale
    @staticmethod
    def _adv(ch: str) -> float:
        f = _font()
        if f.has(ch):
            return f.advance(ch)
        pg = shapes.procedural_glyph(ch)
        return pg[1] if pg else 0.7

    def atom(self, i: int, scale: float, ctx: str):
        while i < len(self.toks) and self.toks[i].isspace():
            i += 1
        if i >= len(self.toks):
            return [], 0.0, i
        if self.toks[i] == "{":
            return self.seq(i + 1, scale, ctx, True)
        items, w, j = self.seq(i, scale, ctx, False, single=True)
        return items, w, j

    def seq(self, i: int, scale: float, ctx: str, until_brace: bool, single: bool = False):
        toks = self.toks
        items: list[dict] = []
        x = 0.0
        base_end = 0.0
        script_ext = 0.0
        n_atoms = 0

        def add_glyph(ch: str, ctx_: str = ctx):
            nonlocal x, base_end, script_ext
            pad = 0.22 * scale if ch in BINARY_OPS else 0.0
            x += pad
            items.append(
                {"kind": "glyph", "ch": ch, "x": x, "y": 0.0 + y_shift, "scale": scale, "ctx": ctx_}
            )
            x += self._adv(ch) * scale + pad
            base_end = x
            script_ext = 0.0

        y_shift = 0.0
        while i < len(toks):
            t = toks[i]
            if t == "}":
                if until_brace:
                    i += 1
                    break
                i += 1
                continue
            if t.isspace():
                x += 0.15 * scale
                i += 1
                continue
            if t == "{":
                sub, w, i = self.seq(i + 1, scale, ctx, True)
                for it in sub:
                    it["x"] += x
                items += sub
                x += w
                base_end, script_ext = x, 0.0
                n_atoms += 1
            elif t in "^_":
                sup = t == "^"
                sub, w, i = self.atom(i + 1, scale * 0.7, "superscript" if sup else "subscript")
                dy = 0.65 * scale if sup else -0.35 * scale
                for it in sub:
                    it["x"] += base_end
                    it["y"] += dy
                items += sub
                script_ext = max(script_ext, w + 0.04)
                x = base_end + script_ext
                continue
            elif t == "\\frac":
                num, wn, i = self.atom(i + 1, scale * 0.75, ctx)
                den, wd, i = self.atom(i, scale * 0.75, ctx)
                W = max(wn, wd) + 0.25
                for it in num:
                    it["x"] += x + (W - wn) / 2
                    it["y"] += 0.75 * scale
                for it in den:
                    it["x"] += x + (W - wd) / 2
                    it["y"] += -0.75 * scale
                items.append(
                    {
                        "kind": "bar",
                        "x": x,
                        "x1": x + W,
                        "y": 0.5 * scale,
                        "identity": "fraction-bar",
                        "scale": scale,
                        "ctx": ctx,
                    }
                )
                items += num + den
                x += W + 0.1
                base_end, script_ext = x, 0.0
                n_atoms += 1
            elif t == "\\sqrt":
                body, wb, i = self.atom(i + 1, scale, ctx)
                rad = self._adv("√") * scale
                items.append(
                    {"kind": "glyph", "ch": "√", "x": x, "y": 0.0, "scale": scale, "ctx": ctx}
                )
                for it in body:
                    it["x"] += x + rad
                items.append(
                    {
                        "kind": "bar",
                        "x": x + rad * 0.85,
                        "x1": x + rad + wb + 0.1,
                        "y": 1.4 * scale,
                        "identity": "vinculum",
                        "scale": scale,
                        "ctx": ctx,
                    }
                )
                items += body
                x += rad + wb + 0.15
                base_end, script_ext = x, 0.0
                n_atoms += 1
            elif t in ("\\left", "\\right"):
                i += 1
                if i < len(toks) and toks[i] == ".":
                    i += 1
                continue
            elif t in ("\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad", "\\ "):
                x += (0.0 if t == "\\!" else 0.3) * scale
                i += 1
                continue
            elif t == "\\text":
                body = []
                j = i + 1
                if j < len(toks) and toks[j] == "{":
                    j += 1
                    while j < len(toks) and toks[j] != "}":
                        body.append(toks[j])
                        j += 1
                    j += 1
                for c in "".join(body):
                    if c == " ":
                        x += 0.4 * scale
                    else:
                        add_glyph(c)
                i = j
                n_atoms += 1
            elif t.startswith("\\") and len(t) > 2 and t[1:] in FUNC_NAMES:
                for c in t[1:]:
                    add_glyph(c)
                x += 0.2 * scale
                i += 1
                n_atoms += 1
            elif t.startswith("\\"):
                ch = latex_to_symbol().get(t)
                if ch is None:
                    i += 1
                    continue
                add_glyph(ch)
                i += 1
                n_atoms += 1
            else:
                ch = "−" if t == "-" else t
                add_glyph(ch)
                i += 1
                n_atoms += 1
            if single:
                break
        return items, x, i


@lru_cache(maxsize=1)
def _font() -> HersheyFont:
    return HersheyFont("futural")
