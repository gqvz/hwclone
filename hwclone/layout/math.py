"""LaTeX -> positioned glyphs/rules via MathJax (Node), with a crude fallback.

Coordinates in :class:`MathLayout` are in em, origin at the formula's left edge on the baseline,
**y down** (negative = above the baseline) so they map straight onto page space.
Em -> mm: ``em_mm = x_height_mm / 0.442`` because the MathJax TeX font has x-height 0.442 em.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unicodedata
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from hwclone.types import Box, Unit

TEX_XHEIGHT_EM = 0.442
MATHJAX_DIR = Path(__file__).parent / "mathjax"
_BIG = set("∫∮∑∏√⋃⋂")
_BRACKETS = set("()[]{}⟨⟩|‖")
# glyph pieces of extensible delimiters -> the delimiter they build
_PIECES = {}
for _chars, _ident in [
    ("239B 239C 239D", "("), ("239E 239F 23A0", ")"), ("23A1 23A2 23A3", "["),
    ("23A4 23A5 23A6", "]"), ("23A7 23A8 23A9 23AA", "{"), ("23AB 23AC 23AD", "}"),
    ("23D0 2223", "|"), ("2225", "‖"),
]:  # fmt: skip
    for _c in _chars.split():
        _PIECES[int(_c, 16)] = _ident


class MathRenderError(RuntimeError):
    pass


@dataclass
class MathItem:
    kind: str  # "symbol" | "word" | "line"
    identity: str
    x0: float
    y0: float
    x1: float
    y1: float
    baseline: float = 0.0  # y (em) of the glyph's own baseline
    size: float = 1.0  # relative size (1 normal, 0.707 script, 0.5 scriptscript)
    fit_box: bool = False
    vertical: bool = False  # for rules: orientation
    nid: int = 0
    chain: str = ""


@dataclass
class MathLayout:
    latex: str
    display: bool
    width: float
    ascent: float
    depth: float
    items: list[MathItem] = field(default_factory=list)
    fallback: bool = False

    def height_mm(self, x_height_mm: float, scale: float = 1.0) -> float:
        return (self.ascent + self.depth) * x_height_mm / TEX_XHEIGHT_EM * scale

    def width_mm(self, x_height_mm: float, scale: float = 1.0) -> float:
        return self.width * x_height_mm / TEX_XHEIGHT_EM * scale

    def to_units(
        self, x_mm: float, baseline_y_mm: float, x_height_mm: float, scale: float = 1.0
    ) -> list[Unit]:
        """Units for this formula with its left edge at ``x_mm`` and baseline at ``baseline_y_mm``.

        ``id``/``group``/``order`` are left blank for the engine to fill.
        """
        import numpy as np

        em = x_height_mm / TEX_XHEIGHT_EM * scale
        out: list[Unit] = []
        for it in self.items:
            bx, by = x_mm + it.x0 * em, baseline_y_mm + it.y0 * em
            bw, bh = (it.x1 - it.x0) * em, (it.y1 - it.y0) * em
            if it.kind == "line":
                if it.vertical:
                    xm = bx + bw / 2
                    path = np.array([[xm, by], [xm, by + bh]])
                    thick = bw
                else:
                    ym = by + bh / 2
                    path = np.array([[bx, ym], [bx + bw, ym]])
                    thick = bh
                out.append(
                    Unit(
                        id="", kind="line", identity=it.identity, box=Box(bx, by, bw, bh), path=path,  # noqa: E501
                        attrs={"thickness_mm": thick},
                    )
                )  # fmt: skip
                continue
            attrs = {"x_height_mm": TEX_XHEIGHT_EM * em * it.size}
            if it.fit_box:
                attrs["fit"] = "box"
            out.append(
                Unit(
                    id="", kind=it.kind, identity=it.identity, box=Box(bx, by, bw, bh),
                    baseline_y=baseline_y_mm + it.baseline * em, attrs=attrs,
                )
            )  # fmt: skip
        return out


# ------------------------------------------------------------------------------ identity mapping
def glyph_char(hexcode: str) -> str:
    """MathJax ``data-c`` code point -> plain identity char (math alphanumerics -> ASCII/Greek)."""
    try:
        cp = int(hexcode.split("-")[0], 16)
    except ValueError:
        return hexcode
    ch = chr(cp)
    if cp >= 0x1D400 or 0x2100 <= cp <= 0x214F:
        dec = unicodedata.decomposition(ch)
        if dec.startswith("<font>"):
            return chr(int(dec.split()[1], 16))
    return ch


# ------------------------------------------------------------------------------ node plumbing
_state = {"warned": False}


def mathjax_available() -> bool:
    return bool(shutil.which("node")) and (MATHJAX_DIR / "node_modules" / "mathjax-full").is_dir()


def _run_node(reqs: list[dict]) -> list[dict]:
    proc = subprocess.run(
        ["node", str(MATHJAX_DIR / "render.mjs")],
        input=json.dumps(reqs), capture_output=True, text=True, cwd=MATHJAX_DIR, timeout=120,
    )  # fmt: skip
    if proc.returncode != 0:
        raise MathRenderError(proc.stderr.strip()[:500] or f"node exited {proc.returncode}")
    return json.loads(proc.stdout)


def _convert(raw: dict, latex: str, display: bool) -> MathLayout:
    items: list[MathItem] = []
    glyphs = [it for it in raw["items"] if it["t"] == "g"]
    rules = [it for it in raw["items"] if it["t"] == "r"]

    # group glyphs by mml node id to detect words (mtext / multi-letter mi) and stretchy assemblies
    by_nid: dict[int, list[dict]] = {}
    for g in glyphs:
        by_nid.setdefault(g["nid"], []).append(g)
    done: set[int] = set()
    order: list[tuple[int, MathItem]] = []  # (dom index, item)
    for idx, g in enumerate(glyphs):
        nid = g["nid"]
        group = by_nid[nid]
        if len(group) > 1 and g["mml"] == "mo":
            if nid in done:
                continue
            done.add(nid)
            ident = next((_PIECES[int(h["c"], 16)] for h in group if _is_piece(h["c"])), None)
            if ident is None:
                ident = glyph_char(group[0]["c"])
            order.append((idx, _box_item("symbol", ident, group, fit=True)))
            continue
        if len(group) > 1 and g["mml"] in ("mi", "mtext"):
            chars = [glyph_char(h["c"]) for h in group]
            if all(len(c) == 1 and c.isascii() and c.isalpha() for c in chars):
                if nid in done:
                    continue
                done.add(nid)
                order.append((idx, _box_item("word", "".join(chars), group)))
                continue
        ident = glyph_char(g["c"])
        h = g["y1"] - g["y0"]
        fit = ident == "√" or (ident in _BIG | _BRACKETS and h > 1.15)
        order.append((idx, _box_item("symbol", ident, [g], fit=fit)))

    items = [it for _, it in order]
    # a radical sign is written before its radicand (MathJax emits the radicand first)
    for it in [i for i in items if i.identity == "√" and i.chain.endswith(">mo")]:
        parent = it.chain[: -len(">mo")]
        first = next(
            (k for k, o in enumerate(items) if o is not it and o.chain.startswith(parent + ">")),
            None,
        )
        if first is not None and first < items.index(it):
            items.remove(it)
            items.insert(first, it)

    # rules -> line items; fraction bars are written between numerator and denominator
    pos = len(items)
    for r in rules:
        chain = r["chain"].split(">")
        if chain and chain[-1] == "merror":
            continue
        w, h = r["x1"] - r["x0"], r["y1"] - r["y0"]
        last = chain[-1] if chain else ""
        ident = (
            "fraction-bar"
            if last == "mfrac"
            else "vinculum"
            if last in ("msqrt", "mroot")
            else "line"
        )
        rit = MathItem("line", ident, r["x0"], r["y0"], r["x1"], r["y1"], vertical=h > w)
        if last == "mfrac":
            ymid = (r["y0"] + r["y1"]) / 2
            above = [i for i, g in enumerate(glyphs) if g["chain"].startswith(r["chain"] + ">")
                     and (g["y0"] + g["y1"]) / 2 < ymid]  # fmt: skip
            if above:
                # insert after the last numerator glyph's item
                tgt = glyphs[max(above)]
                for j, (gi, _) in enumerate(order):
                    if gi >= glyphs.index(tgt):
                        pos = j + 1
                        break
        items.insert(min(pos, len(items)), rit)
        pos = len(items)
    return MathLayout(latex, display, raw["width"], raw["ascent"], raw["depth"], items)


def _is_piece(c: str) -> bool:
    try:
        return int(c, 16) in _PIECES
    except ValueError:
        return False


def _box_item(kind: str, ident: str, group: list[dict], fit: bool = False) -> MathItem:
    return MathItem(
        kind, ident,
        min(h["x0"] for h in group), min(h["y0"] for h in group),
        max(h["x1"] for h in group), max(h["y1"] for h in group),
        baseline=group[0]["oy"], size=group[0]["sy"], fit_box=fit, nid=group[0]["nid"],
        chain=group[0]["chain"],
    )  # fmt: skip


# ------------------------------------------------------------------------------ fallback
@lru_cache(maxsize=1)
def _vocab_latex() -> dict[str, str]:
    import os

    root = Path(os.environ.get("HWCLONE_SHARED") or Path(__file__).parents[2] / "shared")
    out: dict[str, str] = {}
    try:
        for s in json.loads((root / "vocab.json").read_text())["symbols"]:
            lx = s.get("latex", "")
            if lx.startswith("\\") and re.fullmatch(r"\\[A-Za-z]+", lx):
                out.setdefault(lx, s["id"])
    except Exception:
        pass
    out.update({"\\le": "≤", "\\ge": "≥", "\\ne": "≠", "\\sqrt": "√", "\\infty": "∞", "\\to": "→"})
    return out


_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|[{}^_]|\s+|.", re.S)


def fallback_layout(latex: str, display: bool = False) -> MathLayout:
    """Crude linear layout of the LaTeX source: ^ and _ shrink/raise/lower the next token."""
    names = _vocab_latex()
    toks = [t for t in _TOKEN.findall(latex) if not t.isspace()]
    items: list[MathItem] = []
    x = 0.0
    i = 0

    def emit(ch: str, size: float, dy: float) -> None:
        nonlocal x
        w = 0.55 * size
        tall = ch.isdigit() or ch.isupper() or ch in "()[]{}|∫∑∏√/"
        h = (0.66 if tall else 0.44) * size
        items.append(
            MathItem("symbol", ch, x + 0.04, dy - h, x + w - 0.04, dy, baseline=dy, size=size)
        )
        x += w

    def atom(i: int) -> tuple[list[str], int]:
        if i >= len(toks):
            return [], i
        t = toks[i]
        if t == "{":
            depth, j, out = 1, i + 1, []
            while j < len(toks) and depth:
                if toks[j] == "{":
                    depth += 1
                elif toks[j] == "}":
                    depth -= 1
                    if not depth:
                        break
                out.append(toks[j])
                j += 1
            return out, j + 1
        return [t], i + 1

    def run(ts: list[str], size: float, dy: float) -> None:
        nonlocal x
        k = 0
        while k < len(ts):
            t = ts[k]
            if t in ("^", "_"):
                grp, k2 = atom_in(ts, k + 1)
                run(grp, size * 0.7, dy + (-0.36 * size if t == "^" else 0.2 * size))
                k = k2
                continue
            k += 1
            if t in "{}":
                continue
            if t.startswith("\\"):
                ch = names.get(t)
                if ch:
                    emit(ch, size, dy)
                continue  # \frac, \, etc: dropped
            emit(t, size, dy)

    def atom_in(ts: list[str], k: int) -> tuple[list[str], int]:
        if k >= len(ts):
            return [], k
        if ts[k] == "{":
            depth, j, out = 1, k + 1, []
            while j < len(ts) and depth:
                if ts[j] == "{":
                    depth += 1
                elif ts[j] == "}":
                    depth -= 1
                    if not depth:
                        break
                out.append(ts[j])
                j += 1
            return out, j + 1
        return [ts[k]], k + 1

    del atom, i
    run(toks, 1.0, 0.0)
    asc = max([-it.y0 for it in items] + [0.7])
    dep = max([it.y1 for it in items] + [0.0])
    return MathLayout(latex, display, max(x, 0.2), asc, dep, items, fallback=True)


# ------------------------------------------------------------------------------ public API
_cache: dict[tuple[str, bool], MathLayout] = {}


def render_latex_batch(items: list[tuple[str, bool]]) -> list[MathLayout]:
    """Lay out many formulas with a single Node invocation (results cached per process)."""
    todo = list(dict.fromkeys(k for k in items if k not in _cache))
    if todo:
        if mathjax_available():
            try:
                res = _run_node(
                    [{"id": i, "latex": lx, "display": d} for i, (lx, d) in enumerate(todo)]
                )
            except (
                MathRenderError,
                OSError,
                subprocess.SubprocessError,
                json.JSONDecodeError,
            ) as e:
                warnings.warn(
                    f"MathJax failed ({e}); using crude math fallback", RuntimeWarning, stacklevel=2
                )
                res = None
        else:
            if not _state["warned"]:
                warnings.warn(
                    "node/mathjax-full not found (run `npm install` in hwclone/layout/mathjax); "
                    "using crude linear math fallback",
                    RuntimeWarning, stacklevel=2,
                )  # fmt: skip
                _state["warned"] = True
            res = None
        for i, (lx, d) in enumerate(todo):
            if res is not None and res[i].get("ok"):
                _cache[(lx, d)] = _convert(res[i], lx, d)
            else:
                if res is not None:
                    warnings.warn(
                        f"MathJax could not parse {lx!r}: {res[i].get('error')}; using fallback",
                        RuntimeWarning, stacklevel=2,
                    )  # fmt: skip
                _cache[(lx, d)] = fallback_layout(lx, d)
    return [_cache[k] for k in items]


def render_latex(latex: str, display: bool = False) -> MathLayout:
    return render_latex_batch([(latex, display)])[0]
