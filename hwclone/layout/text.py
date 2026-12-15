"""Text metrics and line breaking.

`TextMetrics.char_widths` are advances in x-height units. The built-in table approximates a
compact, cursive-ish hand (roughly Hershey "futural" proportions, narrowed); it only needs to be
close because realize compresses words in x when they exceed their box by >10%.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

_LOWER = dict(
    a=0.85, b=0.85, c=0.72, d=0.85, e=0.78, f=0.55, g=0.85, h=0.85, i=0.4, j=0.45, k=0.8,
    l=0.4, m=1.3, n=0.85, o=0.82, p=0.85, q=0.85, r=0.6, s=0.7, t=0.55, u=0.85, v=0.75,
    w=1.1, x=0.75, y=0.75, z=0.75,
)  # fmt: skip
_UPPER = {k.upper(): v * 1.25 for k, v in _LOWER.items()}
_UPPER.update(I=0.6, M=1.7, W=1.8, J=0.9, L=0.9)
_DIGITS = {str(d): 0.85 for d in range(10)}
_PUNCT = {
    ".": 0.35, ",": 0.35, ";": 0.4, ":": 0.4, "!": 0.4, "?": 0.75, "'": 0.3, '"': 0.6,
    "-": 0.6, "(": 0.55, ")": 0.55, "[": 0.55, "]": 0.55, "/": 0.6, "%": 1.1, "&": 1.1,
    "+": 0.9, "=": 0.9, "*": 0.6, "_": 0.8, "#": 1.0, "@": 1.2, "<": 0.9, ">": 0.9,
}  # fmt: skip
DEFAULT_WIDTHS: dict[str, float] = {**_LOWER, **_UPPER, **_DIGITS, **_PUNCT}


@dataclass
class TextMetrics:
    char_widths: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WIDTHS))
    default: float = 0.8

    def advance(self, ch: str) -> float:
        return self.char_widths.get(ch, self.default)

    def word_width(self, word: str) -> float:
        """Width in x-height units."""
        return sum(self.advance(c) for c in word)

    def word_width_mm(self, word: str, x_height_mm: float) -> float:
        return self.word_width(word) * x_height_mm

    @classmethod
    def from_bank(cls, bank, *, samples_per_char: int = 5, seed: int = 0) -> TextMetrics:
        """Median advance per character from a UnitBank-like object (duck-typed).

        Needs ``bank.identities()`` and ``bank.sample(identity, kind, context=None, rng=...)``
        returning canonical strokes. Anything missing/failing keeps the default table.
        """
        import numpy as np

        widths = dict(DEFAULT_WIDTHS)
        try:
            idents = list(bank.identities())
        except Exception:
            return cls(widths)
        rng = np.random.default_rng(seed)
        for ident in idents:
            kind = None
            if isinstance(ident, (tuple, list)):
                ident, kind = ident[0], (ident[1] if len(ident) > 1 else None)
            if not isinstance(ident, str) or len(ident) != 1:
                continue
            ws = []
            for _ in range(samples_per_char):
                strokes = None
                for k in [kind] if kind else ["char", "symbol"]:
                    try:
                        strokes = bank.sample(ident, k, context=None, rng=rng)
                    except Exception:
                        strokes = None
                    if strokes:
                        break
                if not strokes:
                    break
                xs = np.concatenate([np.asarray(s)[:, 0] for s in strokes])
                if xs.size:
                    ws.append(float(xs.max() - xs.min()) + 0.15)  # + side bearing
            if ws:
                widths[ident] = float(statistics.median(ws))
        if hasattr(bank, "tagged_widths"):
            widths.update(bank.tagged_widths())
        return cls(widths)


def word_width_mm(word: str, x_height_mm: float, metrics: TextMetrics | None = None) -> float:
    return (metrics or TextMetrics()).word_width_mm(word, x_height_mm)


def break_long_word(
    word: str, max_mm: float, x_height_mm: float, metrics: TextMetrics, hyphen: bool = True
) -> list[str]:
    """Split a word wider than a line into pieces that each fit (hyphenated at the break)."""
    if metrics.word_width_mm(word, x_height_mm) <= max_mm:
        return [word]
    hy = metrics.word_width_mm("-", x_height_mm) if hyphen else 0.0
    pieces: list[str] = []
    cur = ""
    for ch in word:
        w = metrics.word_width_mm(cur + ch, x_height_mm) + hy
        if cur and w > max_mm:
            pieces.append(cur + ("-" if hyphen else ""))
            cur = ch
        else:
            cur += ch
    if cur:
        pieces.append(cur)
    return pieces


def greedy_wrap(widths: list[float], max_width: float, gap: float) -> list[list[int]]:
    """Greedy line breaking: indices of atoms per line (an overlong atom gets its own line)."""
    lines: list[list[int]] = []
    cur: list[int] = []
    x = 0.0
    for i, w in enumerate(widths):
        need = w if not cur else x + gap + w
        if cur and need > max_width + 1e-9:
            lines.append(cur)
            cur = [i]
            x = w
        else:
            cur.append(i)
            x = need
    if cur:
        lines.append(cur)
    return lines
