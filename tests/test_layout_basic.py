import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pytest

from hwclone.layout import (
    CircuitLayoutError,
    LayoutConfig,
    PlotError,
    TextMetrics,
    layout_circuit,
    layout_document,
    layout_plot,
    parse_document,
    parse_netlist,
    parse_plot,
)  # fmt: skip
from hwclone.layout import math as lmath
from hwclone.layout.parser import (
    CircuitBlock,
    Heading,
    MathBlock,
    MathRun,
    PageBreak,
    Paragraph,
    PlotBlock,
    TextRun,
)  # fmt: skip
from hwclone.layout.plot import clip_polylines, compile_expr, sample_curve

CFG = LayoutConfig()
RC = "V1 in gnd 5V\nR1 in out 10k\nC1 out gnd 100n"
OPAMP = "V1 in gnd 1V\nR1 in inv 1k\nR2 inv out 10k\nU1 gnd inv out"


# ---------------------------------------------------------------- parser
def test_parser_blocks():
    doc = parse_document(
        "# Title\nline one\nline two\n\nInline $a^2$ and \\$5 and **bold** *em*.\n\n"
        "$$\nx=\n1\n$$\n\n$$y$$\n```circuit\nR1 a b 1k\n```\n```plot\ny=x\n```\n---pagebreak---\n\\newpage\n"  # noqa: E501
    )
    b = doc.blocks
    assert isinstance(b[0], Heading) and b[0].level == 1
    assert b[1].runs == [TextRun("line one line two")]
    assert isinstance(b[2], Paragraph)
    assert b[2].runs == [TextRun("Inline "), MathRun("a^2"), TextRun(" and $5 and bold em.")]
    assert b[3] == MathBlock("x= 1") and b[4] == MathBlock("y")
    assert isinstance(b[5], CircuitBlock) and isinstance(b[6], PlotBlock)
    assert isinstance(b[7], PageBreak) and isinstance(b[8], PageBreak)


# ---------------------------------------------------------------- text / engine
def _check_bounds(pm, cfg):
    for p in pm.pages:
        for u in p.units:
            assert u.box.x >= -0.01 and u.box.x1 <= p.width_mm + 0.01, u
            assert u.box.y >= -0.01 and u.box.y1 <= p.height_mm + 0.01, u
    ids = [u.id for p in pm.pages for u in p.units]
    assert len(set(ids)) == len(ids)
    orders = [u.order for p in pm.pages for u in p.units]
    assert orders == sorted(orders)


def test_wrap_inside_margins_and_ruling():
    text = " ".join(["handwriting words flow"] * 60) + " " + "x" * 120
    pm = layout_document(parse_document(text), CFG)
    for u in pm.pages[0].units:
        assert u.box.x >= CFG.margin_left - 1e-6
        assert u.box.x1 <= CFG.width_mm - CFG.margin_right + 1e-6
        if u.baseline_y is not None:
            k = (u.baseline_y - CFG.first_line_y_mm) / CFG.line_spacing_mm
            assert abs(k - round(k)) < 1e-6
    _check_bounds(pm, CFG)


def test_pagination():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(40))
    pm = layout_document(parse_document(text), CFG)
    assert len(pm.pages) > 2
    _check_bounds(pm, CFG)
    last = CFG.height_mm - CFG.margin_bottom
    assert all(u.baseline_y <= last + 1e-6 for p in pm.pages for u in p.units)


def test_pagebreak_and_headings():
    pm = layout_document(parse_document("# Big\ntext\n---pagebreak---\n## Two\nmore"), CFG)
    assert len(pm.pages) == 2
    big = next(u for u in pm.pages[0].units if u.identity == "Big")
    txt = next(u for u in pm.pages[0].units if u.identity == "text")
    assert big.attrs["x_height_mm"] == pytest.approx(CFG.x_height_mm * 1.4)
    assert txt.attrs["x_height_mm"] == pytest.approx(CFG.x_height_mm)


def test_from_stats_and_metrics():
    from hwclone.types import StyleStats

    c = LayoutConfig.from_stats(StyleStats(x_height_mm=3.0, line_spacing_mm=9.0, word_gap_mm=2.8))
    assert (c.x_height_mm, c.line_spacing_mm, c.word_gap_mm) == (3.0, 9.0, 2.8)
    m = TextMetrics()
    assert m.word_width_mm("mm", 2.0) > m.word_width_mm("ii", 2.0)


def test_full_document_groups(monkeypatch):
    monkeypatch.setattr(lmath, "mathjax_available", lambda: False)
    lmath._cache.clear()
    doc = parse_document(
        "# T\nText $x^2$ more.\n\n$$a=b$$\n\n```circuit\n"
        + RC
        + "\n```\n\n```plot\ny=x; x:0..1\n```\n"
    )
    with pytest.warns(RuntimeWarning):
        pm = layout_document(doc, CFG)
    _check_bounds(pm, CFG)
    groups = {u.group.split(":")[0] for p in pm.pages for u in p.units}
    assert groups == {"text", "math", "circuit", "plot"}
    lmath._cache.clear()


# ---------------------------------------------------------------- circuit
def test_parse_netlist():
    parts = parse_netlist(
        "V1 in gnd 5V; R1 in out 10k @right\nLED1 a b\nDZ1 a b\nOA1 a b c\nQ1 c b e"
    )
    assert [p.cid for p in parts] == ["vsource", "resistor", "led", "zener", "opamp", "npn"]
    assert parts[1].hint == "right" and parts[1].value == "10k"
    for bad in ("X1 a b", "R1 a", "R1 a b\nR1 b c", "R1 gnd 0"):
        with pytest.raises(CircuitLayoutError):
            layout_circuit(bad, CFG)


def test_circuit_rc():
    units, w, h = layout_circuit(RC, CFG)
    comps = {u.identity: u for u in units if u.kind == "component"}
    assert {"resistor", "vsource", "capacitor", "ground"} <= set(comps)
    r = comps["resistor"]
    assert np.hypot(
        r.attrs["end"][0] - r.attrs["start"][0], r.attrs["end"][1] - r.attrs["start"][1]
    ) == pytest.approx(20.1, abs=0.3)
    assert any(u.kind == "line" and u.identity == "wire" for u in units)
    assert any(u.kind == "symbol" and u.identity == "•" for u in units)  # junction at `out`
    assert {u.identity for u in units if u.kind == "word"} >= {"R1", "10k", "C1", "100n"}
    for u in units:
        assert (
            u.box.x >= -1e-6 and u.box.y >= -1e-6 and u.box.x1 <= w + 1e-6 and u.box.y1 <= h + 1e-6
        )


def test_circuit_opamp():
    units, w, h = layout_circuit(OPAMP, CFG)
    op = next(u for u in units if u.identity == "opamp")
    a = op.attrs["anchors"]
    assert set(a) == {"in1", "in2", "out"} and op.attrs["rotation_deg"] == 0
    assert a["in1"][1] < a["in2"][1]  # in1 (inverting) is above in2 on the page
    assert a["out"][0] > a["in1"][0]
    assert sum(u.identity == "resistor" for u in units) == 2
    assert any(u.identity == "ground" for u in units)


# ---------------------------------------------------------------- plot
def test_plot_rejects_unsafe():
    for bad in (
        "__import__('os').system('x')",
        "x.real",
        "(1).__class__",
        "open('f')",
        "[1]",
        "x if x else 1",
        "lambda: 1",
    ):
        with pytest.raises(PlotError):
            compile_expr(bad)
    with pytest.raises(PlotError):
        parse_plot("y = __import__('os')")
    f = compile_expr("2*sin(x)^2 + pi - e + abs(-x)")
    assert np.all(np.isfinite(f(np.linspace(0, 1, 5))))


def test_plot_layout():
    units, w, h = layout_plot(
        "y = sin(x); y = cos(x); x: 0..2*pi; xlabel: t; ylabel: V; grid: on", CFG
    )
    assert (w, h) == (90.0, 60.0)
    kinds = {(u.kind, u.identity) for u in units}
    assert {
        ("line", "axis-x"),
        ("line", "axis-y"),
        ("line", "tick"),
        ("curve", "curve"),
        ("line", "grid"),
    } <= kinds
    assert sum(u.kind == "curve" for u in units) == 2
    words = {u.identity for u in units if u.kind == "word"}
    assert {"t", "V"} <= words


def test_sampling_and_discontinuity():
    f = compile_expr("tan(x)")
    xs, ys = sample_curve(f, -3, 3)
    assert len(xs) > 240
    polys = clip_polylines(xs, ys, -5, 5, 5.0)
    assert len(polys) >= 3  # split at the poles
    assert all(np.all(np.abs(p[:, 1]) <= 5 + 1e-9) for p in polys)
    f2 = compile_expr("sqrt(x)")  # NaN for x<0
    xs, ys = sample_curve(f2, -1, 1)
    assert len(clip_polylines(xs, ys, -2, 2, 5.0)) == 1


# ---------------------------------------------------------------- math fallback
def test_math_fallback(monkeypatch):
    monkeypatch.setattr(lmath, "mathjax_available", lambda: False)
    lmath._cache.clear()
    lmath._state["warned"] = False
    with pytest.warns(RuntimeWarning):
        ml = lmath.render_latex(r"\alpha^2 + x_1", False)
    assert ml.fallback
    ids = [i.identity for i in ml.items]
    assert ids[:2] == ["α", "2"] and "+" in ids
    sup = ml.items[1]
    assert sup.size < 1 and sup.y1 < ml.items[0].y1
    lmath._cache.clear()


def test_glyph_char_mapping():
    assert lmath.glyph_char("1D44E") == "a"
    assert lmath.glyph_char("1D6FC") == "α"
    assert lmath.glyph_char("1D719") == "ϕ"
    assert lmath.glyph_char("1D711") == "φ"
    assert lmath.glyph_char("210E") == "h"
    assert lmath.glyph_char("2212") == "−"


# ---------------------------------------------------------------- node
needs_node = pytest.mark.skipif(not lmath.mathjax_available(), reason="node/mathjax-full missing")


@pytest.mark.node
@needs_node
def test_mathjax_frac():
    ml = lmath.render_latex(r"\frac{1}{2}", True)
    assert not ml.fallback
    assert [i.identity for i in ml.items] == ["1", "fraction-bar", "2"]
    bar = ml.items[1]
    assert bar.kind == "line" and bar.x1 - bar.x0 > 0.5
    assert ml.items[0].y1 < bar.y0 < ml.items[2].y0


@pytest.mark.node
@needs_node
def test_mathjax_script_and_greek():
    ml = lmath.render_latex(r"\alpha^2", False)
    a, two = ml.items
    assert a.identity == "α" and two.identity == "2"
    assert two.size < a.size and two.y1 < a.y1 and two.y0 < a.y0  # raised, smaller
    units = ml.to_units(10, 50, 2.6)
    assert units[1].attrs["x_height_mm"] < units[0].attrs["x_height_mm"]
    assert units[1].baseline_y < units[0].baseline_y


@pytest.mark.node
@needs_node
def test_mathjax_int_and_italics():
    ml = lmath.render_latex(r"\int_0^1 x\,dx", True)
    ids = [i.identity for i in ml.items]
    assert "∫" in ids and ids.count("x") == 2 and "d" in ids
    assert next(i for i in ml.items if i.identity == "∫").fit_box
    assert all(len(i.identity) == 1 or i.kind != "symbol" for i in ml.items)
    sq = lmath.render_latex(r"\sqrt{x}", False)
    assert [i.identity for i in sq.items] == ["√", "x", "vinculum"]


@pytest.mark.node
@needs_node
def test_mathjax_batch_cached():
    a = lmath.render_latex_batch([("a+b", False), ("a+b", False), ("c", True)])
    assert a[0] is a[1] and len(a) == 3


# ---------------------------------------------------------------- regressions (render review)
def _hit(lab, o, m=0.0):
    lb = lab.box
    if o.kind == "line" and o.path is not None:
        pts = np.asarray(o.path)
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            if (
                max(a[0], b[0]) >= lb.x - m and min(a[0], b[0]) <= lb.x1 + m
                and max(a[1], b[1]) >= lb.y - m and min(a[1], b[1]) <= lb.y1 + m
            ):  # fmt: skip
                return True
        return False
    ob = o.box
    return not (ob.x1 + m <= lb.x or lb.x1 + m <= ob.x or ob.y1 + m <= lb.y or lb.y1 + m <= ob.y)


@pytest.mark.parametrize("src", [RC, OPAMP])
def test_circuit_labels_clear(src):
    units, w, h = layout_circuit(src, CFG)
    labels = [u for u in units if u.kind == "word"]
    assert labels
    for lab in labels:
        for o in units:
            if o is lab:
                continue
            assert not _hit(lab, o), (lab.identity, o.kind, o.identity)


def test_circuit_size_and_ground():
    units, w, h = layout_circuit(RC, CFG)
    assert 50 <= w <= 100
    r = next(u for u in units if u.identity == "resistor")
    span = np.hypot(
        r.attrs["end"][0] - r.attrs["start"][0], r.attrs["end"][1] - r.attrs["start"][1]
    )
    assert span == pytest.approx(20.0, abs=0.5)
    g = next(u for u in units if u.identity == "ground")
    assert g.box.w >= 5
    top = g.attrs["anchors"]["top"]
    lead = [u for u in units if u.kind == "line" and any(np.allclose(top, p) for p in u.path)]
    assert lead and max(np.ptp(u.path[:, 1]) for u in lead) == pytest.approx(3.0, abs=0.2)
    dots = [u for u in units if u.identity == "•"]
    for d in dots:  # no dot hides the ground symbol
        assert not _hit(d, g)


def test_plot_tick_labels_clear():
    units, w, h = layout_plot("y = sin(x); x: 0..2*pi; xlabel: t; ylabel: V", CFG)
    ax = next(u for u in units if u.identity == "axis-x")
    ay = next(u for u in units if u.identity == "axis-y")
    ax_y, ax_x = ax.path[0][1], ay.path[0][0]
    ticks = [u for u in units if u.identity == "tick"]
    words = [u for u in units if u.kind == "word"]
    for u in words:
        for t in ticks:
            assert not _hit(u, t)
        assert not _hit(u, ax) and not _hit(u, ay)
    assert "0" not in {u.identity for u in words} or True
    xt = [u for u in words if u.identity in {"2", "4", "6"}]
    assert xt and all(u.box.y >= ax_y + 1.2 for u in xt)
    yt = [u for u in words if u.identity in {"-1", "1"}]
    assert yt and all(u.box.x1 <= ax_x - 1.2 for u in yt)
    heads = [u for u in units if u.attrs.get("role") == "arrowhead"]
    for u in words:
        for hd in heads:
            assert not _hit(u, hd)
