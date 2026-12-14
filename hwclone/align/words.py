"""Assign words of a line transcript to groups of native pen strokes.

Given the strokes of one text line and a transcript (for example the output of an OCR
model), choose which strokes belong to which word.  The approach is a monotone dynamic
program over *ink units*:

* a unit is a set of strokes whose x-extents overlap (a letter or a small ligature),
  as produced by :func:`hwclone.data.lines._x_intervals`;
* words are assigned consecutive units, except that punctuation marks and isolated
  specks may be skipped;
* the cost balances a robust expected-width model (based on the number and kind of
  characters), the size of the gaps between words, and the width of the ink.

This is deliberately a *grouping* step only: the transcript supplies the text, the DP
supplies the stroke assignment.  A stronger recognizer therefore improves transcription
without being asked to reason about stroke IDs (a task vision models are unreliable at).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from hwclone.data.lines import _x_intervals


@dataclass(frozen=True)
class Token:
    """One transcript token: a word or a single symbol character."""

    text: str
    kind: Literal["word", "symbol"] = "word"


# Word tokens keep internal hyphens/apostrophes and decimal numbers, and drop trailing
# sentence punctuation.  ``’`` is normalised so "don’t" and "don't" tokenise alike.
_WORD = re.compile(r"[^\W_]+(?:[.,](?=\d)\d+x?|[-'’][^\W_]+)*")

# Characters that become ``unit_type="symbol"`` tags.  This mirrors the non-letter
# entries of shared/vocab.json: operators, brackets, arrows and math marks.  Sentence
# punctuation stays out because it is skipped rather than aligned.
_SYMBOLS = frozenset(
    "+−×÷⋅±∓=≠<>≤≥≈≡∝∼∈⊂∪∩∫∮∑∏√∂∇∞∀∃ℏ°′…⋯→←↔⇒⇔↑↓↦()[]{}|‖⟨⟩/%&#@*_$~^\\"
)
_PUNCTUATION = frozenset(".,;:!?'\"`´“”‘’")

# ASCII digraphs are normalised to the single character stored in shared/vocab.json, so
# "<=" and a written "≤" produce the same tag identity.
_SYMBOL_ALIASES = {
    "<=>": "⇔",
    "<->": "↔",
    "<=": "≤",
    ">=": "≥",
    "!=": "≠",
    "==": "=",
    "+-": "±",
    "-+": "±",
    "->": "→",
    "=>": "→",
    "<-": "←",
    "**": "*",
    "//": "/",
    "...": "…",
    "-": "−",
}


def _split_symbols(run: str) -> list[str]:
    """Turn a run of non-word characters into normalised symbol characters."""
    out: list[str] = []
    i = 0
    while i < len(run):
        matched = False
        for size in (3, 2):
            if i + size <= len(run):
                alias = _SYMBOL_ALIASES.get(run[i : i + size])
                if alias is not None:
                    out.append(alias)
                    i += size
                    matched = True
                    break
        if matched:
            continue
        char = run[i]
        if char in _SYMBOL_ALIASES:
            out.append(_SYMBOL_ALIASES[char])
        elif char in _SYMBOLS:
            out.append(char)
        # punctuation and unknown characters are ignored
        i += 1
    return out


def tokenize_line(text: str) -> list[Token]:
    """Split a transcript into ordered word and symbol tokens.

    Words keep spelling, hyphenated compounds and decimals.  Each mathematical character
    becomes a symbol token (``(``, ``[``, ``=`` ...), with common ASCII digraphs folded to
    the matching Unicode character (``<=`` -> ``≤``).  Sentence punctuation is dropped: it
    is skipped by the aligner rather than tagged.
    """
    text = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", text)
    tokens: list[Token] = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        word = _WORD.match(text, i)
        if word:
            value = word.group(0).replace(",", ".").replace("’", "'")
            tokens.append(Token(value, "word"))
            i = word.end()
            continue
        end = i
        while end < len(text) and not text[end].isspace() and not _WORD.match(text, end):
            end += 1
        tokens.extend(Token(sym, "symbol") for sym in _split_symbols(text[i:end]))
        i = end
    return tokens


def tokenize_words(text: str) -> list[str]:
    """Split a transcript into words, preserving hyphenated compounds and decimals.

    Spelling and case are kept for the tag identity; only a typographic apostrophe, the
    decimal comma, and spaces a recognizer inserts inside a decimal are normalised so that
    ink-width estimates and comparisons are consistent.  Symbol characters are dropped.
    """
    return [token.text for token in tokenize_line(text) if token.kind == "word"]


_NARROW = set("iIlL1.,:;!'`")
_WIDE = set("mwMW")
_SYMBOL_WIDTH = {
    "(": 0.35,
    ")": 0.35,
    "[": 0.35,
    "]": 0.35,
    "{": 0.35,
    "}": 0.35,
    "⟨": 0.4,
    "⟩": 0.4,
    "|": 0.25,
    "‖": 0.3,
    "−": 1.2,
    "=": 1.4,
    "≠": 1.5,
    "≤": 1.3,
    "≥": 1.3,
    "<": 1.0,
    ">": 1.0,
    "+": 1.1,
    "±": 1.4,
    "×": 1.0,
    "÷": 1.0,
    "→": 1.6,
    "←": 1.6,
    "↔": 1.7,
    "⇒": 1.7,
    "⇔": 1.7,
    "∞": 1.2,
    "√": 1.3,
    "∑": 1.3,
    "∏": 1.3,
    "∫": 1.2,
}


def _char_weight(char: str) -> float:
    if char in _SYMBOL_WIDTH:
        return _SYMBOL_WIDTH[char]
    if char in _WIDE:
        return 1.45
    if char in _NARROW:
        return 0.5
    return 1.0


def _token_weight(token: Token) -> float:
    """Approximate ink width of one token in character units (no trailing space)."""
    if token.kind == "symbol":
        return _SYMBOL_WIDTH.get(token.text, 1.0)
    return sum(_char_weight(char) for char in token.text)


# Extra cost charged for skipping an operator-like tile.  Operators are real ink, so
# leaving one unassigned should be less attractive than letting a symbol token consume it;
# otherwise a word/symbol could strand the second glyph of a stacked operator.
_SKIP_OPERATOR = 0.8


@dataclass(frozen=True)
class _TileInfo:
    x0: float
    x1: float
    y0: float
    y1: float
    height: float
    strokes: list[int]

    @property
    def width(self) -> float:
        return self.x1 - self.x0


def _tile_info(
    units: list[tuple[float, float, list[int]]], strokes: list[np.ndarray]
) -> list[_TileInfo]:
    out: list[_TileInfo] = []
    for x0, x1, idx in units:
        ys = np.concatenate([strokes[i][:, 1] for i in idx])
        out.append(
            _TileInfo(
                x0=float(x0),
                x1=float(x1),
                y0=float(ys.min()),
                y1=float(ys.max()),
                height=float(np.ptp(ys)),
                strokes=list(idx),
            )
        )
    return out


def _decorations(strokes: list[np.ndarray]) -> set[int]:
    """Indices of long, flat strokes that span the line (underlines, strikethroughs)."""
    if not strokes:
        return set()
    xs = np.concatenate([s[:, 0] for s in strokes])
    line_width = float(np.ptp(xs))
    if line_width <= 0:
        return set()
    out: set[int] = set()
    for i, s in enumerate(strokes):
        w = float(np.ptp(s[:, 0]))
        h = float(np.ptp(s[:, 1]))
        if w > 0.5 * line_width and h < 0.22 * w:
            out.add(i)
    # never discard every stroke of the line
    return out if len(out) < len(strokes) else set()


def _split_unit(unit: list[int], strokes: list[np.ndarray], threshold: float) -> list[list[int]]:
    """Split one x-overlapping unit at internal stroke gaps larger than ``threshold``."""
    if len(unit) < 2:
        return [unit]
    ordered = sorted(
        unit, key=lambda i: 0.5 * (float(strokes[i][:, 0].min()) + float(strokes[i][:, 0].max()))
    )
    pieces: list[list[int]] = [[ordered[0]]]
    right = float(strokes[ordered[0]][:, 0].max())
    for i in ordered[1:]:
        left = float(strokes[i][:, 0].min())
        if left - right > threshold:
            pieces.append([i])
        else:
            pieces[-1].append(i)
        right = max(right, float(strokes[i][:, 0].max()))
    return pieces


class _Geometry:
    """Robust, per-line geometry scales used by the alignment cost."""

    def __init__(self, tiles: list[_TileInfo]) -> None:
        heights = [t.height for t in tiles]
        widths = [t.width for t in tiles]
        self.height = float(np.median(heights)) if heights else 1.0
        self.width = float(np.median(widths)) if widths else 1.0
        self.baseline = float(np.median([t.y1 for t in tiles])) if tiles else 0.0
        gaps = [tiles[i].x0 - tiles[i - 1].x1 for i in range(1, len(tiles))]
        self.gap = float(np.median(gaps)) if gaps else 0.0
        # one character's advance, robust to a stray word far to the right
        self.pitch = max(1e-6, self.width + max(0.0, self.gap))


def _classify(
    tiles: list[_TileInfo], strokes: list[np.ndarray], geo: _Geometry
) -> tuple[set[int], set[int], set[int]]:
    """Return skippable prose ``(noise, punctuation, stray)`` tile indices."""
    noise: set[int] = set()
    punct: set[int] = set()
    stray: set[int] = set()
    n = len(tiles)
    for i, tile in enumerate(tiles):
        left_gap = tile.x0 - tiles[i - 1].x1 if i > 0 else float("inf")
        right_gap = tiles[i + 1].x0 - tile.x1 if i + 1 < n else float("inf")
        y_center = 0.5 * (tile.y0 + tile.y1)
        # an isolated mark far from the rest of the line (page number, spill-over)
        if (
            n > 1 and min(left_gap, right_gap) > max(8.0 * geo.gap, 4.0 * geo.width)
            and tile.width < 3.0 * geo.width
        ):
            stray.add(i)
            continue
        # a tiny speck attached to the edge of a letter, near the baseline
        if (
            tile.height < 0.4 * geo.height
            and tile.width < 0.55 * geo.width
            and min(left_gap, right_gap) < 2.5
            and y_center > geo.baseline - 0.6 * geo.height
        ):
            noise.add(i)
            continue
        # punctuation: a baseline dot, or a comma-like descender, and no tall letter stroke
        max_stroke_height = max(float(np.ptp(strokes[j][:, 1])) for j in tile.strokes)
        if (
            len(tile.strokes) <= 3
            and tile.width < 1.4 * geo.width
            and max_stroke_height < 1.3 * geo.height
        ):
            mark = False
            for j in tile.strokes:
                s = strokes[j]
                sh = float(np.ptp(s[:, 1]))
                sw = float(np.ptp(s[:, 0]))
                top = float(s[:, 1].min())
                bottom = float(s[:, 1].max())
                if (
                    sh < 0.5 * geo.height
                    and sw < 0.65 * geo.width
                    and (geo.baseline - 0.55 * geo.height)
                    < top
                    < (geo.baseline + 0.40 * geo.height)
                ):
                    mark = True
                if (
                    sh < 1.0 * geo.height
                    and sw < 0.35 * geo.width
                    and top > geo.baseline - 0.25 * geo.height
                    and bottom > geo.baseline + 0.40 * geo.height
                ):
                    mark = True
            if mark:
                punct.add(i)
                continue
    return noise, punct, stray


def _peel_tall(
    piece: list[int], strokes: list[np.ndarray], line_height: float
) -> list[list[int]]:
    """Split very tall, narrow strokes (brackets, bars) off a merged letter unit."""
    if len(piece) < 2 or line_height <= 0:
        return [piece]
    peeled: list[list[int]] = []
    remaining = list(piece)
    for index in piece:
        if len(remaining) < 2:
            break
        stroke = strokes[index]
        height = float(np.ptp(stroke[:, 1]))
        width = float(np.ptp(stroke[:, 0]))
        # A tall stem with a crossbar inside its x range (f, ∀, ∃) is one glyph.
        center = float(stroke[:, 0].min()) + width / 2
        if any(
            strokes[j][:, 0].min() <= center <= strokes[j][:, 0].max()
            and np.ptp(strokes[j][:, 1]) < 0.4 * height
            for j in piece if j != index
        ):
            continue
        if height >= 1.45 * line_height and width <= 0.5 * height:
            peeled.append([index])
            remaining.remove(index)
    return [*peeled, remaining] if remaining else peeled


def _order_units(units: list[list[int]], strokes: list[np.ndarray]) -> list[list[int]]:
    """Sort units left to right, keeping drawing order for x-overlapping pieces."""

    def extent(unit: list[int]) -> tuple[float, float, float]:
        x0 = min(float(strokes[i][:, 0].min()) for i in unit)
        x1 = max(float(strokes[i][:, 0].max()) for i in unit)
        return x0, x1, 0.5 * (x0 + x1)

    units.sort(key=lambda unit: extent(unit)[2])
    changed = True
    while changed:
        changed = False
        for i in range(len(units) - 1):
            a, b = units[i], units[i + 1]
            ax0, ax1, _ = extent(a)
            bx0, bx1, _ = extent(b)
            overlap = min(ax1, bx1) - max(ax0, bx0)
            if overlap <= 0.5 * min(ax1 - ax0, bx1 - bx0):
                continue
            if min(b) < min(a):
                units[i], units[i + 1] = b, a
                changed = True
    return units


def segment_units(strokes: list[np.ndarray], *, peel: bool = False) -> list[list[int]]:
    """Group line strokes into ordered ink units, ignoring line-spanning decorations.

    Returns lists of indices into ``strokes`` sorted left to right.  Units normally
    correspond to a letter or a small ligature; a unit with overlapping x extents but a
    clear internal gap is split further so that a merged word pair can still be aligned.
    With ``peel``, very tall narrow strokes are split off so a bracket or bar can become
    its own symbol unit instead of being glued to the letter it overlaps.
    """
    if not strokes:
        return []
    decorated = _decorations(strokes)
    keep = [i for i in range(len(strokes)) if i not in decorated]
    if not keep:
        return []
    local = [strokes[i] for i in keep]
    base = _x_intervals(local)
    widths = [x1 - x0 for x0, x1, _ in base]
    med = float(np.median(widths)) if widths else 1.0
    gaps = [base[i][0] - base[i - 1][1] for i in range(1, len(base))]
    pitch = med + (float(np.median(gaps)) if gaps else 0.0)
    threshold = 0.55 * pitch
    unit_heights = [
        max(float(np.ptp(local[i][:, 1])) for i in idx) for _, _, idx in base
    ]
    line_height = float(np.median(unit_heights)) if unit_heights else 1.0
    units: list[list[int]] = []
    for _, _, idx in base:
        for piece in _split_unit(list(idx), local, threshold):
            parts = _peel_tall(piece, local, line_height) if peel else [piece]
            for part in parts:
                units.append([keep[p] for p in part])
    return _order_units(units, strokes)


def _gap_cost(
    gap: float,
    pitch: float,
    *,
    alpha: float,
    scale: float,
    reward: float,
    allow_overlap: bool = False,
) -> float:
    # On symbol lines a negative gap means the next unit's x-extent overlaps the previous
    # one: that is normal for a bracket wrapping an expression or a stacked operator, so
    # it is neutral.  Word-only lines keep the original clamped-gap cost.
    if gap < 0 and allow_overlap:
        return 0.0
    reference = scale * pitch
    clamped = max(gap, 0.0)
    penalty = (
        0.0
        if clamped >= reference
        else alpha * math.log((reference + 1e-6) / (clamped + 1e-6))
    )
    bonus = reward * min(1.0, clamped / (2.0 * reference + 1e-6))
    return penalty - bonus


@dataclass
class _LineAlignment:
    """Result of aligning one line: tile spans, cost, and strokes to drop."""

    tiles: list[_TileInfo]
    drop: set[int]
    spans: list[list[int]]
    cost: float


def _math_marks(
    tiles: list[_TileInfo], strokes: list[np.ndarray], geo: _Geometry
) -> tuple[set[int], set[int]]:
    """Separate punctuation from parallel bars and tall, descending brackets."""
    mid = float(np.median([(t.y0 + t.y1) / 2 for t in tiles]))
    punctuation, operators = set(), set()
    for i, t in enumerate(tiles):
        low = t.y0 > mid or (t.y0 > mid - 0.3 * geo.height and t.y1 > geo.baseline)
        if len(t.strokes) == 1 and t.width < 0.5 * geo.width and low:
            # A dot or a descending comma, but not a closed subscript zero.
            path = strokes[t.strokes[0]]
            descent = abs(path[-1, 1] - path[0, 1])
            if max(t.height, t.width) < 0.25 * geo.height or (
                t.height < geo.height and descent > 0.6 * t.height
                and t.width > 0.1 * t.height
            ):
                punctuation.add(i)
                continue
        parallel = len(t.strokes) >= 2 and all(
            np.ptp(strokes[j][:, 0]) > 2 * np.ptp(strokes[j][:, 1]) for j in t.strokes
        )
        bracket = (
            1.3 * geo.height <= t.height <= 2.2 * geo.height
            and t.width <= 0.5 * geo.pitch
            and t.y0 < mid - 0.5 * geo.height
            and t.y1 >= geo.baseline + 0.2 * geo.height
        )
        if parallel or bracket:
            operators.add(i)
    return punctuation, operators


def _math_cost(token: Token, group: list[_TileInfo], geo: _Geometry) -> float:
    """Shape evidence for ambiguous cuts, in units of the line's glyph size."""
    first = group[0]
    if token.kind == "word" and len(token.text) == 1:
        # Splitting a two-stroke x is cheap geometrically, but it should not
        # consume an adjacent bracket or a pair of parallel horizontal bars.
        return sum(
            4.0 for t in group
            if (t.height > 1.5 * geo.height and t.width < 0.8 * geo.pitch)
            or (t.width > 0 and t.height < 0.4 * t.width)
        ) if len(group) > 1 else 0.0
    if token.text in "()[]{}|‖⟨⟩":
        return 4.0 if first.height < 1.5 * first.width else 0.0
    if token.text in "=−":
        return 4.0 if first.height > 0.85 * first.width else 0.0
    if token.text in "⇔↔⇒→←" and len(group) > 1:
        return 0.0 if any(t.height < 0.6 * t.width for t in group) else 5.0
    return 0.0


def _align_line(
    strokes: list[np.ndarray],
    tokens: list[Token],
    *,
    sigma: float = 0.6,
    symbol_sigma: float = 0.45,
    gap_alpha: float = 0.8,
    gap_scale: float = 0.65,
    gap_reward: float = 0.8,
) -> _LineAlignment | None:
    """Run the monotone token DP for one line and return tile spans plus their cost."""
    if not strokes or not tokens:
        return None
    symbolic = any(token.kind == "symbol" for token in tokens)
    # In isolation a crossbar spans the entire line. It is part of the
    # prompted glyph, not an underline. Require a single overlapping cluster.
    if symbolic and len(tokens) == 1 and len(_x_intervals(strokes)) == 1:
        units = [list(range(len(strokes)))]
    else:
        units = segment_units(strokes, peel=symbolic)
    if len(units) < len(tokens):
        return None
    tiles = _tile_info(
        [
            (min(strokes[i][:, 0].min() for i in u), max(strokes[i][:, 0].max() for i in u), u)
            for u in units
        ],
        strokes,
    )
    geo = _Geometry(tiles)
    if symbolic:
        hard_free, operator = _math_marks(tiles, strokes, geo)
        drop = hard_free
    else:
        noise, punct, stray = _classify(tiles, strokes, geo)
        drop = noise | stray
        hard_free = drop | punct
        operator = set()
    free = hard_free | operator

    n, m = len(tiles), len(tokens)
    weights = [_token_weight(token) for token in tokens]
    eps = 1e-6
    INF = float("inf")

    def effective_gap_after(k: int) -> float | None:
        j = k + 1
        while j < n and j in free:
            j += 1
        if j >= n:
            return None if symbolic else 0.0
        return tiles[j].x0 - tiles[k].x1

    dp = [[INF] * (n + 1) for _ in range(m + 1)]
    # predecessor entries are ("step", start, stop) or ("skip", -1, -1)
    back: list[list[tuple[str, int, int] | None]] = [[None] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0
    for j in range(n):
        if j in free and dp[0][j] < INF:
            step = dp[0][j] + (_SKIP_OPERATOR if j in operator else 0.0)
            if dp[0][j + 1] > step:
                dp[0][j + 1] = step
                back[0][j + 1] = ("skip", -1, -1)

    for i in range(1, m + 1):
        token = tokens[i - 1]
        expected = geo.pitch * weights[i - 1]
        scale = symbol_sigma if token.kind == "symbol" else sigma
        max_units = min(3, n) if token.kind == "symbol" else n
        for j in range(n):
            if dp[i - 1][j] == INF:
                continue
            for k in range(j + 1, min(n, j + max_units) + 1):
                # a word may not start or end on a hard skippable mark
                if j in hard_free or (k - 1) in hard_free:
                    continue
                # In a symbol line, symbol ink is reserved for symbol tokens: a word
                # never absorbs an operator or bracket, so its training ink stays clean.
                if token.kind == "word" and operator and any(
                    t in operator for t in range(j, k)
                ):
                    continue
                # A multi-unit symbol is a stack of operator glyphs such as "<" over
                # "="; it must not borrow a letter, digit or tall bracket from its
                # neighbours just to reach its expected width.
                if token.kind == "symbol" and k - j > 1:
                    if token.text not in "≤≥≠⇔↔⇒→←±":
                        continue
                    if not any(t in operator for t in range(j, k)):
                        continue
                    if any(tiles[t].height >= 1.5 * geo.height for t in range(j, k)):
                        continue
                span = tiles[k - 1].x1 - tiles[j].x0
                cost = dp[i - 1][j] + abs(math.log((span + eps) / (expected + eps))) / scale
                if symbolic:
                    cost += _math_cost(token, tiles[j:k], geo)
                if j > 0:
                    q = j - 1
                    while q >= 0 and q in hard_free:
                        q -= 1
                    if q >= 0:
                        cost += _gap_cost(
                            tiles[j].x0 - tiles[q].x1,
                            geo.pitch,
                            alpha=gap_alpha,
                            scale=gap_scale,
                            reward=gap_reward,
                            allow_overlap=symbolic,
                        )
                if k < n:
                    gap = effective_gap_after(k - 1)
                    if gap is not None:
                        cost += _gap_cost(
                            gap,
                            geo.pitch,
                            alpha=gap_alpha,
                            scale=gap_scale,
                            reward=gap_reward,
                            allow_overlap=symbolic,
                        )
                if cost < dp[i][k]:
                    dp[i][k] = cost
                    back[i][k] = ("step", j, k)
        # trailing punctuation/noise after this word
        for k in range(n):
            if dp[i][k] < INF and k in free:
                step = dp[i][k] + (_SKIP_OPERATOR if k in operator else 0.0)
                if dp[i][k + 1] > step:
                    dp[i][k + 1] = step
                    back[i][k + 1] = ("skip", -1, -1)

    # only end positions whose remaining tiles are all skippable are valid
    candidates = [k for k in range(n + 1) if dp[m][k] < INF and all(t in free for t in range(k, n))]
    if not candidates:
        return None
    end = min(candidates, key=lambda k: dp[m][k])

    spans: list[list[int]] = []
    i, j = m, end
    while i > 0:
        entry = back[i][j]
        if entry is None:
            return None
        kind, start, stop = entry
        if kind == "skip":
            j -= 1
            continue
        spans.append(list(range(start, stop)))
        i, j = i - 1, start
    spans.reverse()
    if len(spans) != m:
        return None
    return _LineAlignment(tiles=tiles, drop=drop, spans=spans, cost=dp[m][end])


def _stroke_groups(
    result: _LineAlignment, tokens: list[Token]
) -> list[tuple[Token, list[int]]]:
    """Map tile spans to ``(token, stroke indices)``, dropping specks and strays."""
    return [
        (token, [s for tile in span if tile not in result.drop for s in result.tiles[tile].strokes])
        for token, span in zip(tokens, result.spans, strict=True)
    ]


def assign_tokens(
    strokes: list[np.ndarray],
    tokens: list[Token],
    *,
    sigma: float = 0.6,
    symbol_sigma: float = 0.45,
    gap_alpha: float = 0.8,
    gap_scale: float = 0.65,
    gap_reward: float = 0.8,
) -> list[tuple[Token, list[int]]]:
    """Assign ``tokens`` to consecutive groups of ``strokes`` (indices into ``strokes``).

    Returns at most one ``(token, stroke indices)`` pair per input token, in order.  Tokens
    are omitted when the DP cannot place them all (an explicit abstention).  Operator-like
    ink that no token consumes is left unassigned instead of being glued to a word.
    """
    result = _align_line(
        strokes,
        tokens,
        sigma=sigma,
        symbol_sigma=symbol_sigma,
        gap_alpha=gap_alpha,
        gap_scale=gap_scale,
        gap_reward=gap_reward,
    )
    return [] if result is None else _stroke_groups(result, tokens)


def assign_words(
    strokes: list[np.ndarray],
    words: list[str],
    *,
    sigma: float = 0.6,
    gap_alpha: float = 0.8,
    gap_scale: float = 0.65,
    gap_reward: float = 0.8,
) -> list[tuple[str, list[int]]]:
    """Assign ``words`` to consecutive groups of ``strokes`` (indices into ``strokes``).

    Returns at most one ``(word, stroke indices)`` pair per input word, in order.  A word
    is omitted when the DP cannot place it (we prefer an explicit abstention to a wrong
    assignment).  Empty input yields an empty list.
    """
    tokens = [Token(word, "word") for word in words]
    assigned = assign_tokens(
        strokes,
        tokens,
        sigma=sigma,
        gap_alpha=gap_alpha,
        gap_scale=gap_scale,
        gap_reward=gap_reward,
    )
    return [(token.text, ids) for token, ids in assigned]


def _alloc_weight(token: Token) -> float:
    """Approximate ink width of one token in units, including its trailing space."""
    if token.kind == "symbol":
        return _SYMBOL_WIDTH.get(token.text, 1.0) + 0.5
    return sum(_char_weight(char) for char in token.text) + 0.75


def _allocate_tokens(tokens: list[Token], capacities: list[int]) -> list[tuple[int, int]] | None:
    """Choose a contiguous token range per line, matching each line's ink-unit capacity.

    Lines are in reading order and tokens keep their order, so this is a small DP with a
    squared fill penalty.  Empty lines are allowed; a line with no ink never receives words.
    """
    line_count, token_count = len(capacities), len(tokens)
    if line_count == 0:
        return []
    prefix = [0.0]
    for token in tokens:
        prefix.append(prefix[-1] + _alloc_weight(token))
    INF = float("inf")
    dp = [[INF] * (token_count + 1) for _ in range(line_count + 1)]
    back: list[list[int | None]] = [[None] * (token_count + 1) for _ in range(line_count + 1)]
    dp[0][0] = 0.0
    for line in range(1, line_count + 1):
        capacity = float(capacities[line - 1])
        scale = max(capacity, 4.0)
        for start in range(token_count + 1):
            if dp[line - 1][start] == INF:
                continue
            for stop in range(start, token_count + 1):
                weight = prefix[stop] - prefix[start]
                cost = dp[line - 1][start] + ((weight - capacity) / scale) ** 2
                if capacity <= 0 and stop > start:
                    cost += 100.0
                if cost < dp[line][stop]:
                    dp[line][stop] = cost
                    back[line][stop] = start
    if dp[line_count][token_count] == INF:
        return None
    groups: list[tuple[int, int]] = []
    stop = token_count
    for line in range(line_count, 0, -1):
        previous = back[line][stop]
        if previous is None:
            return None
        groups.append((previous, stop))
        stop = previous
    groups.reverse()
    return groups


def assign_page_tokens(
    lines: list[list[np.ndarray]],
    tokens: list[Token],
    *,
    sigma: float = 0.6,
    symbol_sigma: float = 0.45,
    gap_alpha: float = 0.8,
    gap_scale: float = 0.65,
    gap_reward: float = 0.8,
) -> list[list[tuple[Token, list[int]]]]:
    """Assign a known page transcript to detected lines, allowing arbitrary reflow.

    The prompt often has line breaks that differ from where the user's ink wrapped.  Tokens
    are first allocated to lines by ink capacity, then aligned inside each line with the
    same DP as :func:`assign_tokens`.  Returns one assignment list per input line; a line
    whose tokens cannot be placed is returned empty (an explicit abstention).
    """
    if not lines:
        return []
    if not tokens:
        return [[] for _ in lines]
    peel = any(token.kind == "symbol" for token in tokens)
    capacities = [len(segment_units(line, peel=peel)) for line in lines]
    groups = _allocate_tokens(tokens, capacities)
    if groups is None:
        groups = [(0, 0)] * len(lines)
        groups[-1] = (0, len(tokens))
    out: list[list[tuple[Token, list[int]]]] = []
    for line, (start, stop) in zip(lines, groups, strict=True):
        if start == stop:
            out.append([])
            continue
        result = _align_line(
            line,
            tokens[start:stop],
            sigma=sigma,
            symbol_sigma=symbol_sigma,
            gap_alpha=gap_alpha,
            gap_scale=gap_scale,
            gap_reward=gap_reward,
        )
        out.append([] if result is None else _stroke_groups(result, tokens[start:stop]))
    return out


def assign_page_words(
    lines: list[list[np.ndarray]],
    words: list[str],
    *,
    sigma: float = 0.6,
    gap_alpha: float = 0.8,
    gap_scale: float = 0.65,
    gap_reward: float = 0.8,
) -> list[list[tuple[str, list[int]]]]:
    """Assign a known page transcript to detected lines, allowing arbitrary reflow.

    Words-only wrapper around :func:`assign_page_tokens`; see there for the semantics.
    """
    tokens = [Token(word, "word") for word in words]
    assigned = assign_page_tokens(
        lines,
        tokens,
        sigma=sigma,
        gap_alpha=gap_alpha,
        gap_scale=gap_scale,
        gap_reward=gap_reward,
    )
    return [
        [(token.text, ids) for token, ids in group]
        for group in assigned
    ]
