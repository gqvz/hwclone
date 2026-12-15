import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from hwclone.realize import (
    RealismParams,
    RealizeConfig,
    Resources,
    apply_fatigue,
    apply_layout_realism,
    realize,
)
from hwclone.types import Box, Page, PageModel, PenStroke, Ruling, StyleStats, Unit

realize_mod = importlib.import_module(
    "hwclone.realize.realize"
)  # the package attr `realize` is the function
VOCAB = json.loads((Path(__file__).parents[1] / "shared" / "vocab.json").read_text())


class FakeWords:
    def __init__(self, fail=False, wide=1.0):
        self.fail, self.wide, self.calls = fail, wide, []

    def generate(self, text, *, mode, bias, rng):
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("boom")
        w = 0.6 * len(text) * self.wide
        n = 20
        x = np.linspace(0, w, n)
        t = np.linspace(0, 0.1 * len(text), n)
        # baseline stroke then an x-height hat so ink spans y in [0, 1]
        s1 = np.column_stack([x, np.zeros(n), t, np.full(n, np.nan)])
        s2 = np.column_stack([x, np.ones(n), t, np.full(n, np.nan)])
        return [s1, s2]


class FakeBank:
    def __init__(self):
        self.calls = []

    def has(self, identity, kind):
        return identity == "Q" and kind == "symbol"

    def sample(self, identity, kind, *, context, rng):
        self.calls.append((identity, kind, context))
        return [np.array([[0, 0], [1, 0], [1, 1.4], [0, 1.4]], float)]


class PassStyler:
    def __init__(self):
        self.calls = []

    def render(self, path_mm, *, rng, kind="line"):
        self.calls.append(kind)
        return [PenStroke(points=np.asarray(path_mm, float))]


def fake_hershey_word(text, rng, mode, bias):
    return [np.array([[0, 0], [0.5 * len(text), 0], [0.5 * len(text), 1.0]], float)]


def fake_hershey_glyph(ch):
    if ch == "x":
        return [np.array([[0, 0, np.nan, np.nan], [0.8, 1.0, np.nan, np.nan]])]
    return None


@pytest.fixture(autouse=True)
def patch_hershey(monkeypatch):
    monkeypatch.setattr(realize_mod, "_hershey_word", fake_hershey_word)
    monkeypatch.setattr(realize_mod, "_hershey_glyph", fake_hershey_glyph)


def res(**kw):
    d = dict(word_synth=FakeWords(), units=None, line_styler=PassStyler(), stats=StyleStats())
    d.update(kw)
    return Resources(**d)


def word(uid, text, x, base, w=20.0, xh=2.6, order=0, **attrs):
    return Unit(
        uid,
        "word",
        text,
        Box(x, base - 4, w, 6),
        baseline_y=base,
        attrs={"x_height_mm": xh, **attrs},
        group="text:line:0",
        order=order,
    )


def one_page(units, ruling=None):
    return PageModel([Page(210, 297, units, ruling or Ruling())])


def ink(doc, uid=None):
    pts = [s.points for s in doc.pages[0].strokes if uid is None or s.unit_id == uid]
    return np.vstack(pts)


def cfg(**kw):
    return RealizeConfig(**{"realism": False, **kw})


# ----------------------------------------------------------------------------- placement
def test_word_placement_and_scale():
    pm = one_page([word("w", "abc", 30.0, 50.0, w=40.0, xh=3.0)])
    p = ink(realize(pm, res(), cfg()))
    assert p[:, 0].min() == pytest.approx(30.0, abs=1e-6)
    assert p[:, 1].max() == pytest.approx(50.0, abs=1e-6)  # baseline
    assert p[:, 1].min() == pytest.approx(50.0 - 3.0, abs=1e-6)  # x-height scaling
    assert np.ptp(p[:, 0]) == pytest.approx(0.6 * 3 * 3.0, abs=1e-6)  # natural width kept


def test_word_compressed_when_too_wide():
    pm = one_page([word("w", "abcdefgh", 30.0, 50.0, w=10.0, xh=3.0)])  # natural 14.4 mm > 11
    p = ink(realize(pm, res(), cfg()))
    assert np.ptp(p[:, 0]) == pytest.approx(10.0, abs=1e-6)
    assert p[:, 1].min() == pytest.approx(47.0, abs=1e-6)  # height unchanged


def test_word_slightly_wide_not_compressed():
    pm = one_page([word("w", "abcd", 30.0, 50.0, w=7.0, xh=3.0)])  # natural 7.2 < 7.7
    p = ink(realize(pm, res(), cfg()))
    assert np.ptp(p[:, 0]) == pytest.approx(7.2, abs=1e-6)


def test_symbol_fit_box_aspect_limited():
    # glyph is 0.8 x 1.0; box 6 x 12 would need a 0.625 aspect change -> limited to 25 %, centred
    u = Unit(
        "s",
        "symbol",
        "x",
        Box(10, 20, 6, 12),
        baseline_y=30,
        attrs={"fit": "box", "x_height_mm": 2.6},
    )
    p = ink(realize(one_page([u]), res(), cfg()), "s")
    assert (p[:, 0].min(), p[:, 0].max()) == pytest.approx((10, 16))
    assert np.ptp(p[:, 1]) == pytest.approx(9.375, abs=1e-6)  # sx = 7.5, sy = sx / 0.8
    assert (p[:, 1].min() + p[:, 1].max()) / 2 == pytest.approx(26.0)


def test_symbol_fit_box_exact_when_aspect_ok():
    u = Unit("s", "symbol", "x", Box(10, 20, 9, 12), attrs={"fit": "box"})
    p = ink(realize(one_page([u]), res(), cfg()))
    assert (p[:, 0].min(), p[:, 0].max()) == pytest.approx((10, 19))
    assert (p[:, 1].min(), p[:, 1].max()) == pytest.approx((20, 32))


def test_symbol_from_bank_with_context_and_baseline():
    bank = FakeBank()
    u = Unit(
        "s",
        "symbol",
        "Q",
        Box(10, 20, 6, 6),
        baseline_y=30,
        attrs={"x_height_mm": 2.0, "context": {"prev": "a"}},
    )
    p = ink(realize(one_page([u]), res(units=bank), cfg()))
    assert bank.calls and bank.calls[0][2]["prev"] == "a"
    # D-55: ink fitted to the box, bottom on the box bottom, centred horizontally
    assert p[:, 1].max() == pytest.approx(26.0)
    assert p[:, 1].min() == pytest.approx(20.0)
    assert (p[:, 0].min() + p[:, 0].max()) / 2 == pytest.approx(13.0)


def test_unknown_symbol_gets_procedural_or_box():
    for ch in "∫∑√→∞±×÷≤≥≠≈∂∇":
        u = Unit("s", "symbol", ch, Box(10, 20, 6, 10), baseline_y=28, attrs={"x_height_mm": 2.6})
        assert len(realize(one_page([u]), res(), cfg()).pages[0].strokes) >= 1, ch
    with pytest.warns(UserWarning):
        u = Unit("s", "symbol", "Ж", Box(10, 20, 6, 10), baseline_y=28, attrs={"x_height_mm": 2.6})
        assert realize(one_page([u]), res(), cfg()).pages[0].strokes


def test_every_vocab_symbol_produces_ink():
    # fake Hershey knows nothing: everything must come from procedural drawings or the box + warning
    import warnings

    ids = [s["id"] for s in VOCAB["symbols"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ch in ids:
            u = Unit(
                "s", "symbol", ch, Box(10, 20, 6, 10), baseline_y=28, attrs={"x_height_mm": 2.6}
            )
            assert realize(one_page([u]), res(), cfg()).pages[0].strokes, ch


# ----------------------------------------------------------------------------- components
def comp_ids(n):
    return [c["id"] for c in VOCAB["components"] if c["terminals"] == n]


@pytest.mark.parametrize("cid", [c["id"] for c in VOCAB["components"]])
def test_every_vocab_component_non_empty(cid):
    t = next(c["terminals"] for c in VOCAB["components"] if c["id"] == cid)
    attrs = {"start": (20.0, 100.0), "end": (40.0, 100.0)} if t == 2 else {"rotation_deg": 0.0}
    u = Unit("c", "component", cid, Box(20, 90, 20, 20), attrs=attrs, group="circuit:0")
    doc = realize(one_page([u]), res(), cfg())
    strokes = doc.pages[0].strokes
    assert strokes and all(len(s.points) >= 1 for s in strokes)
    assert all(np.isfinite(s.points).all() for s in strokes)


@pytest.mark.parametrize("cid", comp_ids(2))
def test_two_terminal_terminals_land(cid):
    if cid == "wire":
        pytest.skip("wire is a line")
    start, end = (23.0, 71.0), (53.0, 41.0)
    u = Unit("c", "component", cid, Box(20, 40, 40, 40), attrs={"start": start, "end": end})
    p = ink(realize(one_page([u]), res(), cfg()))
    # leads reach the terminals: closest ink point within 0.3 mm
    for t in (start, end):
        assert np.min(np.linalg.norm(p - np.array(t), axis=1)) < 0.3, cid


def test_two_terminal_orientation_up_is_page_up():
    u = Unit(
        "c",
        "component",
        "diode",
        Box(0, 0, 10, 10),
        attrs={"start": (10.0, 50.0), "end": (30.0, 50.0)},
    )
    sts = realize(one_page([u]), res(), cfg()).pages[0].strokes
    # LED arrows are drawn above (canonical +y): check with led
    u = Unit(
        "c",
        "component",
        "led",
        Box(0, 0, 10, 10),
        attrs={"start": (10.0, 50.0), "end": (30.0, 50.0)},
    )
    p = ink(realize(one_page([u]), res(), cfg()))
    assert p[:, 1].min() < 50 - 5 and sts


def test_component_from_bank_used_when_available():
    class B:
        def has(self, i, k):
            return i == "resistor"

        def sample(self, i, k, *, context, rng):
            return [np.array([[0, 0], [1, 0]], float)]

    st = PassStyler()
    u = Unit(
        "c",
        "component",
        "resistor",
        Box(0, 0, 1, 1),
        attrs={"start": (0.0, 0.0), "end": (0.0, 10.0)},
    )
    doc = realize(one_page([u]), res(units=B(), line_styler=st), cfg())
    assert not st.calls  # learned drawing is not line-styled
    p = ink(doc)
    assert np.allclose(p, [[0, 0], [0, 10]])


def test_opamp_anchors_best_fit():
    anchors = {"in1": (50.0, 60.0), "in2": (50.0, 70.0), "out": (74.0, 65.0)}
    u = Unit("c", "component", "opamp", Box(50, 55, 30, 20), attrs={"anchors": anchors})
    p = ink(realize(one_page([u]), res(), cfg()))
    for pt in anchors.values():
        assert np.min(np.linalg.norm(p - np.array(pt), axis=1)) < 0.5


def test_opamp_rotation():
    box = Box(50, 50, 24, 20)
    p0 = ink(
        realize(
            one_page([Unit("c", "component", "opamp", box, attrs={"rotation_deg": 0})]),
            res(),
            cfg(),
        )
    )
    p90 = ink(
        realize(
            one_page([Unit("c", "component", "opamp", box, attrs={"rotation_deg": 90})]),
            res(),
            cfg(),
        )
    )
    w0, h0 = np.ptp(p0[:, 0]), np.ptp(p0[:, 1])
    w90, h90 = np.ptp(p90[:, 0]), np.ptp(p90[:, 1])
    assert w0 > h0 and h90 > w90  # extents swap
    assert w0 / h0 == pytest.approx(h90 / w90, rel=1e-6)  # same shape, rotated
    # 90 deg counter-clockwise: the output (right-pointing) ends up at the top
    out0 = p0[np.argmax(p0[:, 0])]
    c = p0.mean(axis=0)
    top = p90[np.argmin(p90[:, 1])]
    assert top[1] < c[1] - 5 and out0[0] > c[0]
    # stays within box (uniform fit, centred)
    assert p90[:, 0].min() >= box.x - 1e-6 and p90[:, 1].max() <= box.y1 + 1e-6


# ----------------------------------------------------------------------------- lines
def test_line_and_curve_go_through_styler():
    st = PassStyler()
    path = np.array([[10.0, 10.0], [50.0, 10.0]])
    units = [
        Unit("l", "line", "wire", Box(10, 10, 40, 0), path=path),
        Unit(
            "k", "curve", "curve", Box(10, 10, 40, 10), path=np.array([[0, 0], [5, 5], [10, 0.0]])
        ),
    ]
    doc = realize(one_page(units), res(line_styler=st), cfg())
    assert st.calls == ["line", "curve"]
    s0 = doc.pages[0].strokes[0]
    assert np.allclose(s0.points, path) and s0.unit_id == "l"
    assert s0.speed is not None and len(s0.speed) == len(s0.points)


def test_no_styler_passthrough():
    path = np.array([[10.0, 10.0], [50.0, 10.0]])
    u = Unit("l", "line", "wire", Box(10, 10, 40, 0), path=path)
    doc = realize(one_page([u]), res(line_styler=None), cfg())
    assert np.allclose(doc.pages[0].strokes[0].points, path)


# ----------------------------------------------------------------------------- determinism
def test_determinism_and_seed_sensitivity():
    units = [word(f"w{i}", "hello", 20 + 25 * i, 50.0, order=i) for i in range(5)]
    pm = one_page(units)
    a = realize(pm, res(), RealizeConfig(seed=3)).to_json()
    b = realize(pm, res(), RealizeConfig(seed=3)).to_json()
    c = realize(pm, res(), RealizeConfig(seed=4)).to_json()
    assert a == b and a != c


def test_unit_order_independent_subseeds():
    # without layout realism the per-unit streams only depend on (seed, unit id)
    u1, u2 = word("a", "one", 20, 50.0, order=0), word("b", "two", 60, 50.0, order=1)
    d1 = realize(one_page([u1, u2]), res(), cfg(seed=1))
    d2 = realize(one_page([u2, u1]), res(), cfg(seed=1))
    s1 = {s.unit_id: s.speed for s in d1.pages[0].strokes}
    s2 = {s.unit_id: s.speed for s in d2.pages[0].strokes}
    assert np.allclose(s1["a"], s2["a"]) and np.allclose(s1["b"], s2["b"])


# ----------------------------------------------------------------------------- realism
def test_layout_realism_bounded_and_nonzero():
    units = [word(f"w{i}", "word", 25 + 22 * i, 80.0, w=18.0, order=i) for i in range(8)]
    page = Page(210, 297, units, Ruling())
    params = RealismParams.from_stats(StyleStats(), "normal")
    rng = np.random.default_rng(0)
    out = apply_layout_realism(page, params, rng)
    assert out is not page and page.units[0].baseline_y == 80.0  # input untouched
    dy = np.array([o.baseline_y - 80.0 for o in out.units])
    assert 0 < np.abs(dy).max() < 1.5
    assert all("slant_rad" in o.attrs for o in out.units)
    right = max(u.box.x1 for u in units)
    assert max(o.box.x1 for o in out.units) <= right + 1e-9
    # box widths unchanged, size jitter within 3 %
    assert all(o.box.w == 18.0 for o in out.units)
    assert all(abs(o.attrs["x_height_mm"] / 2.6 - 1) <= 0.03 + 1e-9 for o in out.units)


def test_realism_off_changes_nothing():
    units = [word("w", "abc", 30.0, 50.0)]
    pm = one_page(units)
    d = realize(pm, res(), RealizeConfig(realism=False))
    p = ink(d)
    assert p[:, 1].max() == pytest.approx(50.0)
    assert "slant_rad" not in units[0].attrs


def test_realism_on_moves_but_stays_plausible():
    units = [word(f"w{i}", "word", 25 + 22 * i, 80.0, w=18.0, order=i) for i in range(8)]
    d = realize(one_page(units), res(), RealizeConfig(seed=2, realism=True))
    base = ink(d)[:, 1].max()
    assert abs(base - 80.0) < 2.0


def test_mode_scales_noise():
    n, r = (
        RealismParams.from_stats(StyleStats(), "neat"),
        RealismParams.from_stats(StyleStats(), "rushed"),
    )
    assert n.baseline_drift_mm_std < r.baseline_drift_mm_std and n.pen_speed_mm_s < r.pen_speed_mm_s
    s = StyleStats(per_mode={"rushed": {"baseline_drift_mm_std": 0.5}})
    assert RealismParams.from_stats(s, "rushed").baseline_drift_mm_std == 0.5


def test_prose_rhythm_preserves_line_extent_and_reserves_space_for_marks():
    from hwclone.realize.realism import prose_rhythm

    params = RealismParams.from_stats(StyleStats(), "rushed")
    rng = np.random.default_rng(12)
    starts = 0
    for _ in range(60):
        words = [[np.array([[x, 80.0], [x + 8, 80.0]])] for x in range(20, 170, 10)]
        mark = prose_rhythm(words, 80, 2.6, 8, params, rng)
        ink = np.array([w[0] for w in words])
        assert ink[0, 0, 0] == 20 and ink[-1, 1, 0] == pytest.approx(168)
        gaps = ink[1:, 0, 0] - ink[:-1, 1, 0]
        assert gaps.min() > 1 and np.ptp(gaps) > 0
        assert np.ptp(ink[:, :, 1]) > 0
        if mark is not None:
            starts += 1
            i, path = mark
            assert ink[i - 1, 1, 0] < path[:, 0].min() < path[:, 0].max() < ink[i, 0, 0]
    assert 0 < starts < 60


def test_neat_prose_has_no_false_starts():
    units = [word(str(i), "word", 20 + 10 * i, 80, w=7.6, order=i) for i in range(15)]
    doc = realize(one_page(units), res(), RealizeConfig(seed=5, mode="neat"))
    assert doc.meta["false_starts"] == 0
    assert len(doc.pages[0].strokes) == 2 * len(units)


def test_fatigue_monotone():
    t = np.linspace(0, 1, 40)
    base = [
        PenStroke(np.column_stack([10 + 20 * t, 50 + 2 * np.sin(6 * t)]), speed=np.full(40, 30.0))
    ]
    params = RealismParams.from_stats(StyleStats(), "normal")
    params.fatigue_strength = 1.0
    widths, speeds, heights = [], [], []
    for prog in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = apply_fatigue(base, prog, params, np.random.default_rng(5))
        p = out[0].points
        widths.append(np.ptp(p[:, 0]))
        heights.append(np.ptp(p[:, 1]))
        speeds.append(out[0].speed.mean())
    assert (
        np.all(np.diff(widths) > 0) and np.all(np.diff(heights) > 0) and np.all(np.diff(speeds) > 0)
    )
    first = apply_fatigue(base, 0.0, params, np.random.default_rng(5))[0].points
    assert np.allclose(first, base[0].points)
    assert apply_fatigue([], 0.5, params, np.random.default_rng(0)) == []


# ----------------------------------------------------------------------------- speed / pressure
def test_speed_pressure_arrays():
    units = [
        word("w", "hello", 30.0, 50.0),
        Unit(
            "l", "line", "wire", Box(0, 0, 1, 1), path=np.array([[10.0, 10], [30, 10], [30, 30.0]])
        ),
    ]
    d = realize(one_page(units), res(), cfg())
    for s in d.pages[0].strokes:
        assert len(s.speed) == len(s.points) == len(s.pressure)
        assert np.all(s.speed >= 3) and np.all(s.speed < 500)
        assert np.all(
            (s.pressure >= 0.35) & (s.pressure <= 0.8)
        )  # synthesized (has_pressure False)
        assert s.unit_id in {"w", "l"}


def test_speed_uses_canonical_timing():
    # FakeWords: dx = 0.6*5*2.6/19 per sample, dt = 0.5/19 -> speed = 0.6*5*2.6/0.5 = 15.6 mm/s
    d = realize(one_page([word("w", "hello", 30.0, 50.0)]), res(), cfg())
    assert np.median(d.pages[0].strokes[0].speed) == pytest.approx(15.6, rel=0.05)


def test_speed_from_stats_slows_at_corners_and_ramps():
    path = np.array([[10.0, 10], [30, 10], [30, 30.0]])
    pts = np.vstack([np.linspace(path[0], path[1], 20), np.linspace(path[1], path[2], 20)[1:]])
    u = Unit("l", "line", "wire", Box(0, 0, 1, 1), path=pts)
    d = realize(one_page([u]), res(), cfg())
    sp = d.pages[0].strokes[0].speed
    assert sp[0] < sp[len(sp) // 4] and sp[-1] < sp[3 * len(sp) // 4]
    assert sp[19] < sp[10]


def test_real_pressure_passthrough():
    class W(FakeWords):
        def generate(self, text, *, mode, bias, rng):
            s = super().generate(text, mode=mode, bias=bias, rng=rng)
            for a in s:
                a[:, 3] = np.linspace(0.1, 0.9, len(a))
            return s

    d = realize(one_page([word("w", "hi", 30.0, 50.0)]), res(word_synth=W()), cfg())
    pr = d.pages[0].strokes[0].pressure
    assert pr[0] == pytest.approx(0.1) and pr[-1] == pytest.approx(0.9)


# ----------------------------------------------------------------------------- fallbacks
def test_word_synth_failure_falls_back_to_hershey():
    ws = FakeWords(fail=True)
    d = realize(one_page([word("w", "hello", 30.0, 50.0, xh=2.0)]), res(word_synth=ws), cfg())
    p = ink(d)
    assert ws.calls == ["hello"]
    assert p[:, 0].min() == pytest.approx(30.0) and d.meta["fallbacks"]["word_hershey"] == 1


def test_garbage_word_falls_back():
    class Garbage(FakeWords):
        def generate(self, text, *, mode, bias, rng):
            return [np.array([[0, 0], [np.nan, 1.0]])]

    d = realize(one_page([word("w", "hello", 30.0, 50.0)]), res(word_synth=Garbage()), cfg())
    assert d.meta["fallbacks"]["word_hershey"] == 1 and d.pages[0].strokes


def test_hershey_glyph_symbol_fallback_is_line_styled():
    st = PassStyler()
    u = Unit("s", "symbol", "x", Box(10, 20, 12, 20), baseline_y=40, attrs={"x_height_mm": 2.6})
    realize(one_page([u]), res(line_styler=st), cfg())
    assert st.calls  # big glyph strokes are styled
    st2 = PassStyler()
    u = Unit("s", "symbol", "x", Box(10, 20, 3, 3), baseline_y=23, attrs={"x_height_mm": 2.6})
    realize(one_page([u]), res(line_styler=st2), cfg())
    assert not st2.calls  # glyph-sized strokes are never styled


def test_empty_word_skipped_and_pages_ruling():
    r = Ruling(line_spacing_mm=7.0)
    d = realize(one_page([word("sp", " ", 10, 50.0)], ruling=r), res(), cfg())
    assert d.pages[0].strokes == [] and d.pages[0].ruling == r
    assert d.meta["pen_width_mm"] == 0.45


def test_resources_load_missing_dir_defaults(tmp_path):
    pytest.importorskip("hwclone.model.word_synth")
    pytest.importorskip("hwclone.model.linestyle")
    r = Resources.load(tmp_path)
    assert r.units is None and r.stats == StyleStats()


# ----------------------------------------------------------------------------- regressions
def _chamfer(a, b):
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return max(d.min(axis=1).mean(), d.min(axis=0).mean())


def _dense(strokes, step=0.05):
    out = []
    for s in strokes:
        p = s.points
        for q0, q1 in zip(p[:-1], p[1:], strict=False):
            n = max(int(np.linalg.norm(q1 - q0) / step), 1)
            out.append(q0 + (q1 - q0) * np.linspace(0, 1, n + 1)[:, None])
        if len(p) == 1:
            out.append(p)
    return np.vstack(out)


@pytest.mark.parametrize("ch", ["e", "i", "2", "d"])
def test_symbol_path_matches_word_path(ch, monkeypatch):
    """Real Hershey + real default LineStyle: symbol path ink == word path ink for the same char."""
    monkeypatch.undo()
    pytest.importorskip("hwclone.model.linestyle")
    pytest.importorskip("hwclone.model.word_synth")
    r = Resources.default()
    xh = 2.6
    wu = Unit("w", "word", ch, Box(20, 40, 10, 6), baseline_y=46, attrs={"x_height_mm": xh})
    wink = realize(one_page([wu]), r, cfg()).pages[0].strokes
    wp = np.vstack([s.points for s in wink])
    box = Box(wp[:, 0].min(), wp[:, 1].min(), np.ptp(wp[:, 0]), np.ptp(wp[:, 1]))
    su = Unit("s", "symbol", ch, box, baseline_y=box.y1, attrs={"x_height_mm": xh})
    sink = realize(one_page([su]), r, cfg()).pages[0].strokes
    sp = np.vstack([s.points for s in sink])
    # orientation / bbox
    assert sp[:, 1].min() == pytest.approx(box.y, abs=0.25) and sp[:, 1].max() == pytest.approx(
        box.y1, abs=0.25
    )
    assert (sp[:, 0].min() + sp[:, 0].max()) / 2 == pytest.approx(box.x + box.w / 2, abs=0.3)
    # shape distance (mm) well below a quarter of the x-height, no wobble-mangling
    assert _chamfer(_dense(wink), _dense(sink)) < 0.25 * xh


def test_d55_symbol_fitted_to_box_independent_of_source_scale():
    class Big:
        def has(self, i, k):
            return k == "symbol"

        def sample(self, i, k, *, context, rng):
            return [np.array([[0, 5], [3, 5], [3, 9], [0, 9.0]])]  # wrong scale and baseline

    u = Unit("s", "symbol", "1", Box(10, 20, 2.0, 2.7), baseline_y=22.7, attrs={"x_height_mm": 2.6})
    p = ink(realize(one_page([u]), res(units=Big()), cfg()))
    assert p[:, 1].min() == pytest.approx(20.0) and p[:, 1].max() == pytest.approx(22.7)
    # width 3 * (2.7/4) = 2.0 -> centred in box
    assert (p[:, 0].min() + p[:, 0].max()) / 2 == pytest.approx(11.0)
    # superscript: raised because its box is raised, not because of source baseline
    u2 = Unit(
        "s", "symbol", "1", Box(10, 10, 2.0, 2.0), baseline_y=12.0, attrs={"x_height_mm": 2.6}
    )
    p2 = ink(realize(one_page([u2]), res(units=Big()), cfg()))
    assert p2[:, 1].max() == pytest.approx(12.0)


def test_d55_wide_glyph_capped_and_flat_glyph_by_width():
    class Wide:
        def has(self, i, k):
            return True

        def sample(self, i, k, *, context, rng):
            if i == "-":
                return [np.array([[0, 0.4], [1.0, 0.4]])]
            return [np.array([[0, 0], [4, 0], [4, 1.0]])]

    u = Unit("s", "symbol", "W", Box(10, 20, 2.0, 2.0), baseline_y=22.0, attrs={"x_height_mm": 2.6})
    p = ink(realize(one_page([u]), res(units=Wide()), cfg()))
    assert np.ptp(p[:, 0]) == pytest.approx(2.6)  # 1.3 * box.w
    assert p[:, 1].max() == pytest.approx(22.0)
    f = Unit("f", "symbol", "-", Box(10, 20, 3.0, 0.5), baseline_y=21.0, attrs={"x_height_mm": 2.6})
    p = ink(realize(one_page([f]), res(units=Wide()), cfg()))
    assert np.ptp(p[:, 0]) == pytest.approx(3.0)
    assert p[:, 1].mean() == pytest.approx(20.25)  # vertically centred in the box


def test_char_variant_used_for_ascii_alnum_symbols():
    class CharOnly:
        calls = []

        def has(self, i, k):
            return k == "char" and i == "e"

        def sample(self, i, k, *, context, rng):
            self.calls.append(k)
            return [np.array([[0, 0], [1, 1.0]])]

    b = CharOnly()
    u = Unit("s", "symbol", "e", Box(10, 20, 3, 3), baseline_y=23, attrs={"x_height_mm": 2.6})
    p = ink(realize(one_page([u]), res(units=b), cfg()))
    assert b.calls == ["char"]
    assert p[:, 1].min() == pytest.approx(20.0)  # diag stroke filled the box height, not Hershey


def test_slant_and_param_clamps():
    s = StyleStats(slant_rad_std=0.146, slant_rad_mean=0.9, baseline_drift_mm_std=2.0, per_mode={})
    p = RealismParams.from_stats(s, "rushed")
    assert p.slant_rad_std <= 0.04 and p.slant_rad_mean == pytest.approx(0.35)
    assert p.baseline_drift_mm_std <= 0.6 and p.size_jitter <= 0.04
    page = Page(
        210, 297, [word(f"w{i}", "word", 25 + 22 * i, 80.0, order=i) for i in range(8)], Ruling()
    )
    out = apply_layout_realism(page, p, np.random.default_rng(1))
    sl = np.array([u.attrs["slant_rad"] for u in out.units])
    assert np.abs(sl - 0.35).max() < 0.04 * 5


def test_word_gap_enforced_between_words():
    # second word's natural ink would touch the first (box 1.1x allowance): gap >= 0.5 word_gap
    w1 = word(
        "a", "abcdefgh", 20.0, 50.0, w=10.0, xh=2.6, order=0
    )  # compressed to 10 mm -> ends at 30
    w2 = word("b", "xy", 30.0, 50.0, w=10.0, xh=2.6, order=1)  # box starts right at the end
    st = StyleStats(word_gap_mm=2.4)
    d = realize(one_page([w1, w2]), res(stats=st), cfg())
    a = ink(d, "a")
    b = ink(d, "b")
    assert b[:, 0].min() - a[:, 0].max() >= 0.7 * 2.4 - 1e-6


def test_word_gap_respects_right_limit():
    w1 = word("a", "abcdefgh", 20.0, 50.0, w=10.0, order=0)
    w2 = word("b", "abcdefgh", 30.0, 50.0, w=10.0, order=1)  # last word, box ends at 40
    d = realize(one_page([w1, w2]), res(), cfg())
    assert ink(d, "b")[:, 0].max() <= 40.0 + 1e-6
    assert ink(d, "b")[:, 0].min() - ink(d, "a")[:, 0].max() >= 0.7 * 2.4 - 1e-6


def test_vsource_plus_near_start_and_marks_visible():
    from hwclone.realize import procedural

    strokes = procedural.two_terminal("vsource")
    marks = [s for s in strokes[3:]]
    plus_x = np.mean([p[:, 0].mean() for p in marks[:2]])
    minus_x = marks[2][:, 0].mean()
    assert plus_x < 0.5 < minus_x  # '+' toward start (SPICE a), '-' toward end
    assert max(np.ptp(s[:, 0]) + np.ptp(s[:, 1]) for s in marks) >= 0.13


def test_integral_is_tall_s_curve():
    from hwclone.realize import procedural

    (s,) = procedural.symbol_strokes("∫")
    assert np.ptp(s[:, 1]) > 2.5 * np.ptp(s[:, 0])
    top, bot = s[s[:, 1].argmax()], s[s[:, 1].argmin()]
    stem = s[:, 0].mean()
    assert top[0] > s[0, 0] and s[0, 0] < stem and s[-1, 0] > stem  # hook bottom-left, top-right
    assert bot[0] < stem + 0.2


class OriginBank:
    """Bank whose `e` char variants are heuristic-only unless `tagged`."""

    def __init__(self, tagged):
        self.tagged, self.calls = tagged, []

    def has(self, identity, kind, require=None):
        if identity != "e" or kind != "char":
            return False
        return (not require) or self.tagged

    def sample(self, identity, kind, *, context, rng, require=None):
        self.calls.append(require)
        return [np.array([[0, 0], [1, 0], [1, 1.0], [0, 1.0]], float)]


@pytest.mark.filterwarnings("ignore:no glyph")
def test_char_fallback_requires_tag_origin():
    u = Unit("s", "symbol", "e", Box(10, 20, 6, 6), baseline_y=30, attrs={"x_height_mm": 2.0})
    heur = OriginBank(tagged=False)
    realize(one_page([u]), res(units=heur), cfg())
    assert heur.calls == []  # heuristic-only chars never sampled (Hershey/procedural instead)
    tag = OriginBank(tagged=True)
    realize(one_page([u]), res(units=tag), cfg())
    assert tag.calls == [{"origin": "tag"}]


def test_word_ink_gaps_on_lines_with_heading_scale():
    """Consecutive words on a line keep an ink gap of 0.5-2x the (x-height scaled) word gap."""
    from hwclone.layout.config import LayoutConfig
    from hwclone.layout.engine import layout_document
    from hwclone.layout.parser import parse_document
    from hwclone.realize import RealizeConfig, Resources
    from hwclone.realize import realize as do_realize
    from hwclone.realize.realism import RealismParams

    md = (
        "# Handwriting demo\n\nThis page mixes prose and a few words. The quick brown fox "
        "jumps over the lazy dog again and again.\n"
    )
    pm = layout_document(parse_document(md), LayoutConfig())
    r = Resources.default()
    doc = do_realize(pm, r, RealizeConfig(seed=3))
    wg0 = RealismParams.from_stats(r.stats, "normal").word_gap_mm
    xh0 = RealismParams.from_stats(r.stats, "normal").x_height_mm
    checked = 0
    for page_m, page_i in zip(pm.pages, doc.pages, strict=True):
        span = {}
        for s in page_i.strokes:
            x = s.points[:, 0]
            lo, hi = span.get(s.unit_id, (np.inf, -np.inf))
            span[s.unit_id] = (min(lo, x.min()), max(hi, x.max()))
        lines = {}
        for u in page_m.units:
            if u.group and u.group.startswith("text") and u.id in span:
                lines.setdefault(u.group, []).append(u)
        for units in lines.values():
            units.sort(key=lambda u: u.order)
            for a, b in zip(units[:-1], units[1:], strict=False):
                if a.kind != "word" or b.kind != "word":
                    continue
                wg = wg0 * b.attrs["x_height_mm"] / xh0
                gap = span[b.id][0] - span[a.id][1]
                assert 0.5 * wg <= gap <= 2.0 * wg, (a.identity, b.identity, gap, wg)
                checked += 1
    assert checked > 8


def test_symbol_fit_ignores_stray_speck():
    from hwclone.realize import fit

    body = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    speck = np.array([[5, 9], [5.01, 9.0]], float)  # stray dot far away inflates the bbox
    out = fit.fit_symbol(fit.to4([body, speck]), Box(0, 0, 4, 4), x_height_mm=2.0, baseline_y=4.0)
    ys = out[0][:, 1]
    assert ys.max() - ys.min() == pytest.approx(4.0, rel=0.05)
