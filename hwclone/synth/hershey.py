"""Hershey single-stroke font wrapper in canonical handwriting space.

Canonical space (PLAN §1): x right, y UP, baseline y=0, x-height = 1.0.
Hershey glyphs are y-DOWN with the baseline at ``base_line`` (9 for the standard fonts) and are
centred horizontally (``left_side`` is negative); we shift x so each glyph starts at x=0.
"""

from __future__ import annotations

import numpy as np

# Unicode Greek -> Latin key used by the Hershey greek fonts (keys a..x run through the alphabet).
_LOWER = "αβγδεζηθικλμνξοπρστυφχψω"
_UPPER = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
GREEK_MAP: dict[str, str] = {
    **{g: chr(ord("a") + i) for i, g in enumerate(_LOWER)},
    **{g: chr(ord("A") + i) for i, g in enumerate(_UPPER)},
    "ϵ": "e", "ϕ": "u", "µ": "l", "ϑ": "h",
}  # fmt: skip

_FONT_CACHE: dict[str, object] = {}


def _load_font(name: str):
    if name not in _FONT_CACHE:
        from HersheyFonts import HersheyFonts

        f = HersheyFonts()
        f.load_default_font(name)
        _FONT_CACHE[name] = f
    return _FONT_CACHE[name]


class HersheyFont:
    """Single-stroke font. ``glyph(ch)`` returns a list of (N,2) canonical polylines."""

    def __init__(self, name: str = "futural", greek_name: str = "greeks") -> None:
        self.name = name
        self.greek_name = greek_name
        self._cache: dict[str, tuple[list[np.ndarray], float]] = {}
        self._font = _load_font(name)
        self._greek = _load_font(greek_name)
        self._scale = {name: self._xheight(self._font), greek_name: self._xheight(self._greek)}
        self.space_advance = 0.9

    @staticmethod
    def _xheight(font) -> float:
        g = font.all_glyphs["x"]
        base = float(g.base_line)
        top = float(min(y for s in g.strokes for _, y in s))
        return base - top

    def _lookup(self, ch: str):
        """Return (font, key) or None."""
        if ch in GREEK_MAP:
            return self._greek, GREEK_MAP[ch], self.greek_name
        if len(ch) == 1 and ch in self._font.all_glyphs:
            return self._font, ch, self.name
        return None

    def has(self, ch: str) -> bool:
        if ch == " ":
            return True
        found = self._lookup(ch)
        return found is not None and found[1] in found[0].all_glyphs

    def _build(self, ch: str) -> tuple[list[np.ndarray], float]:
        if ch in self._cache:
            return self._cache[ch]
        if ch == " ":
            res: tuple[list[np.ndarray], float] = ([], self.space_advance)
        else:
            found = self._lookup(ch)
            if found is None:
                res = ([], 0.0)
            else:
                font, key, fname = found
                g = font.all_glyphs[key]
                h = self._scale[fname]
                base = float(g.base_line)
                left = float(g.left_side if hasattr(g, "left_side") else g.left_offset)
                strokes = []
                for s in g.strokes:
                    arr = np.array([((x - left) / h, (base - y) / h) for x, y in s], float)
                    if len(arr) >= 1:
                        strokes.append(arr)
                adv = float(g.char_width) / h
                res = (strokes, adv)
        self._cache[ch] = res
        return res

    def glyph(self, ch: str) -> list[np.ndarray]:
        """Strokes (N,2) canonical, glyph left edge at x=0. Empty list if unsupported/space."""
        return [s.copy() for s in self._build(ch)[0]]

    def advance(self, ch: str) -> float:
        adv = self._build(ch)[1]
        return adv if adv > 0 else 0.6

    def text_strokes(self, text: str) -> list[np.ndarray]:
        """Strokes for ``text`` laid out left to right using glyph advances."""
        out: list[np.ndarray] = []
        x = 0.0
        for ch in text:
            for s in self.glyph(ch):
                s = s.copy()
                s[:, 0] += x
                out.append(s)
            x += self.advance(ch)
        return out
