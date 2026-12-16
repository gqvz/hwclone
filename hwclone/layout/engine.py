"""Document -> PageModel: flow, wrap, paginate, snap baselines to the ruling."""

from __future__ import annotations

import math as _m
import re
from dataclasses import dataclass, field

from hwclone.layout._geom import transform_units
from hwclone.layout.circuit import layout_circuit
from hwclone.layout.config import LayoutConfig
from hwclone.layout.drawing import layout_drawing
from hwclone.layout.math import MathLayout, render_latex_batch
from hwclone.layout.parser import (
    CircuitBlock,
    Document,
    DrawingBlock,
    Heading,
    MathBlock,
    MathRun,
    PageBreak,
    Paragraph,
    PlotBlock,
    TextRun,
)  # fmt: skip
from hwclone.layout.plot import layout_plot
from hwclone.layout.text import TextMetrics, break_long_word, greedy_wrap
from hwclone.types import Box, Page, PageModel, Ruling, Unit


@dataclass
class _Atom:
    edit: str = ""
    replacement: str = ""
    pieces: list[tuple[str, str | MathLayout]] = field(
        default_factory=list
    )  # ("text", str) | ("math", MathLayout)
    width: float = 0.0
    asc: float = 0.0
    desc: float = 0.0


def _atoms(runs, xh: float, em: float, metrics: TextMetrics, layouts, max_w: float) -> list[_Atom]:
    atoms: list[_Atom] = []
    cur = _Atom()

    def close() -> None:
        nonlocal cur
        if cur.pieces:
            atoms.append(cur)
        cur = _Atom()

    def add_text(w: str) -> None:
        cur.pieces.append(("text", w))
        cur.width += metrics.word_width_mm(w, xh)
        cur.asc = max(cur.asc, 1.5 * xh)
        cur.desc = max(cur.desc, 0.6 * xh)

    for r in runs:
        if isinstance(r, TextRun):
            for tok in re.split(r"(\s+)", r.text):
                if not tok:
                    continue
                if tok.isspace():
                    close()
                    continue
                mark = re.fullmatch(
                    r"\{\{(insert|strike|scribble|fix):([^{}|\s]+)(?:\|([^{}|\s]+))?\}\}([.,;:!?]*)",
                    tok,
                )
                if mark and not cur.pieces:
                    action, word, replacement, suffix = mark.groups()
                    if (action == "fix") != bool(replacement):
                        raise ValueError(
                            "Use {{fix:wrong|right}} or a single word for other edits."
                        )
                    cur.edit = action
                    add_text(word if replacement else word + suffix)
                    if replacement:
                        cur.replacement = replacement + suffix
                    continue
                pieces = break_long_word(tok, max_w, xh, metrics) if not cur.pieces else [tok]
                for k, w in enumerate(pieces):
                    add_text(w)
                    if k < len(pieces) - 1:
                        close()
        else:
            ml: MathLayout = layouts[(r.latex, False)]
            cur.pieces.append(("math", ml))
            cur.width += ml.width * em
            cur.asc = max(cur.asc, ml.ascent * em)
            cur.desc = max(cur.desc, ml.depth * em)
    close()
    return atoms


class _Flow:
    def __init__(self, cfg: LayoutConfig):
        self.cfg = cfg
        self.pages: list[Page] = []
        self.line = 0
        self.counter = 0
        self.groups = {"text": 0, "math": 0, "circuit": 0, "plot": 0, "drawing": 0}
        self.new_page()

    def new_page(self) -> None:
        c = self.cfg
        self.pages.append(Page(c.width_mm, c.height_mm, [], Ruling(
            "ruled" if c.ruled else "plain", c.line_spacing_mm, c.first_line_y_mm, c.margin_left)))  # fmt: skip  # noqa: E501
        self.line = 0

    @property
    def page(self) -> Page:
        return self.pages[-1]

    def baseline(self, k: int) -> float:
        return self.cfg.first_line_y_mm + k * self.cfg.line_spacing_mm

    def at_top(self) -> bool:
        return self.line == 0

    def ensure(self, lines: int) -> None:
        if self.line + lines > self.cfg.lines_per_page and self.line != 0:
            self.new_page()

    def emit(self, units: list[Unit], group: str) -> None:
        for u in units:
            u.id = f"u{self.counter}"
            u.group = group
            u.order = self.counter
            self.counter += 1
            self.page.units.append(u)


def layout_document(
    doc: Document, cfg: LayoutConfig | None = None, metrics: TextMetrics | None = None
) -> PageModel:
    cfg = cfg or LayoutConfig()
    metrics = metrics or TextMetrics()
    xh, em, ls = cfg.x_height_mm, cfg.em_mm, cfg.line_spacing_mm

    # one Node call for all formulas
    want: list[tuple[str, bool]] = []
    for b in doc.blocks:
        if isinstance(b, MathBlock):
            want.append((b.latex, True))
        elif isinstance(b, (Heading, Paragraph)):
            want += [(r.latex, False) for r in b.runs if isinstance(r, MathRun)]
    layouts = dict(zip(want, render_latex_batch(want), strict=True)) if want else {}

    fl = _Flow(cfg)
    avail = cfg.text_width_mm
    gaps_up = lambda asc: max(0, _m.ceil((asc - cfg.math_ascent_limit * ls) / ls - 1e-9))  # noqa: E731
    gaps_dn = lambda desc: max(0, _m.ceil((desc - cfg.math_descent_limit * ls) / ls - 1e-9))  # noqa: E731

    def blank(n: int) -> None:
        if n and not fl.at_top():
            fl.line += n
            if fl.line >= cfg.lines_per_page:
                fl.new_page()

    def text_block(runs, scale: float) -> None:
        sxh, sem = xh * scale, em * scale
        atoms = _atoms(runs, sxh, sem, metrics, layouts, avail)
        gap = cfg.word_gap_mm * scale
        for atom in atoms:
            if atom.replacement:
                atom.width += gap + metrics.word_width_mm(atom.replacement, sxh)
        for idxs in greedy_wrap([a.width for a in atoms], avail, gap):
            line_atoms = [atoms[i] for i in idxs]
            up = gaps_up(max(a.asc for a in line_atoms))
            if any(a.edit == "insert" for a in line_atoms) and ls < 3.45 * sxh and not fl.at_top():
                up = max(up, 1)
            dn = gaps_dn(max(a.desc for a in line_atoms))
            if fl.line + up + 1 + dn > cfg.lines_per_page:
                fl.new_page()
            fl.line += up
            by = fl.baseline(fl.line)
            total = sum(a.width for a in line_atoms) + gap * (len(line_atoms) - 1)
            k = min(1.0, avail / total) if total > 0 else 1.0
            x = cfg.margin_left
            units: list[Unit] = []
            for a in line_atoms:
                for kind, obj in a.pieces:
                    if kind == "text":
                        assert isinstance(obj, str)
                        w = metrics.word_width_mm(obj, sxh) * k
                        attrs: dict = {"x_height_mm": sxh * k}
                        if a.edit:
                            attrs["edit"] = a.edit
                            attrs["headroom_mm"] = by - 1 if fl.at_top() else (up + 0.69) * ls
                        units.append(Unit("", "word", obj, Box(x, by - 1.5 * sxh * k, w, 2.1 * sxh * k),  # noqa: E501
                                          baseline_y=by, attrs=attrs, group=None))  # fmt: skip  # noqa: E501
                        x += w
                        if a.replacement:
                            x += gap * k
                            w = metrics.word_width_mm(a.replacement, sxh) * k
                            units.append(
                                Unit(
                                    "",
                                    "word",
                                    a.replacement,
                                    Box(x, by - 1.5 * sxh * k, w, 2.1 * sxh * k),
                                    baseline_y=by,
                                    attrs={"x_height_mm": sxh * k},
                                )
                            )
                            x += w
                    else:
                        assert isinstance(obj, MathLayout)
                        mu = obj.to_units(x, by, sxh * k)
                        fl.groups["math"] += 1
                        for u in mu:
                            u.attrs["_g"] = f"math:{fl.groups['math'] - 1}"
                        units += mu
                        x += obj.width * sem * k
                x += gap * k
            fl.line += 1 + dn
            _emit_mixed(fl, units)

    def figure(units: list[Unit], w: float, h: float, gname: str) -> None:
        cap_h = cfg.lines_per_page * ls - cfg.figure_pad_mm
        s = min(1.0, avail / w, cap_h / h)
        w, h = w * s, h * s
        n = max(1, _m.ceil((h + cfg.figure_pad_mm) / ls - 1e-9))
        if not fl.at_top():
            blank(cfg.figure_gap_lines)
        if fl.line + n > cfg.lines_per_page:
            fl.new_page()
        top = fl.baseline(fl.line) - ls + (n * ls - h) / 2
        transform_units(units, s, cfg.margin_left + (avail - w) / 2, top)
        fl.emit(units, f"{gname}:{fl.groups[gname]}")
        fl.groups[gname] += 1
        fl.line += n
        if fl.line >= cfg.lines_per_page:
            fl.new_page()

    for b in doc.blocks:
        if isinstance(b, PageBreak):
            if not (len(fl.pages[-1].units) == 0 and fl.line == 0):
                fl.new_page()
        elif isinstance(b, Heading):
            blank(cfg.heading_gap_lines)
            text_block(b.runs, cfg.h1_scale if b.level == 1 else cfg.h2_scale)
        elif isinstance(b, Paragraph):
            blank(cfg.paragraph_gap_lines)
            text_block(b.runs, 1.0)
        elif isinstance(b, MathBlock):
            ml = layouts[(b.latex, True)]
            w, asc, dsc = ml.width * em, ml.ascent * em, ml.depth * em
            k = min(
                1.0, avail / w if w else 1.0, (cfg.lines_per_page * ls * 0.9) / max(asc + dsc, 1e-6)
            )
            up, dn = gaps_up(asc * k), gaps_dn(dsc * k)
            if fl.line + up + 1 + dn > cfg.lines_per_page:
                fl.new_page()
            fl.line += up
            by = fl.baseline(fl.line)
            units = ml.to_units(cfg.margin_left + (avail - w * k) / 2, by, xh, k)
            fl.emit(units, f"math:{fl.groups['math']}")
            fl.groups["math"] += 1
            fl.line += 1 + dn
            if fl.line >= cfg.lines_per_page:
                fl.new_page()
        elif isinstance(b, CircuitBlock):
            u, w, h = layout_circuit(b.src, cfg, metrics)
            figure(u, w, h, "circuit")
        elif isinstance(b, PlotBlock):
            u, w, h = layout_plot(b.src, cfg, metrics)
            figure(u, w, h, "plot")
        elif isinstance(b, DrawingBlock):
            u, w, h = layout_drawing(b.src, cfg, metrics)
            figure(u, w, h, "drawing")

    return PageModel(fl.pages, {"x_height_mm": xh, "line_spacing_mm": ls, "n_pages": len(fl.pages)})


def _emit_mixed(fl: _Flow, units: list[Unit]) -> None:
    """Emit one text line: words get group text:line:N, math glyphs math:N (one id per formula run)."""  # noqa: E501
    line_no = fl.groups["text"]
    fl.groups["text"] += 1
    for u in units:
        g = u.attrs.pop("_g", "text")
        fl.emit([u], f"text:line:{line_no}" if g == "text" else g)
